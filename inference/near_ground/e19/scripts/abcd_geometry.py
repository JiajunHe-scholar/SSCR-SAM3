"""Deterministic seed boxes and exact original-image mask coordinates.

Coordinate convention: image sizes are ``(width, height)`` and pixel boxes
are half-open ``[x0, y0, x1, y1]``. No function resizes an input mask, fills
holes, or changes the foreground to make candidate generation succeed.

Dependencies are NumPy and SciPy, both present in the recorded SAM3 virtual
environment. This module does not import SAM3, PyTorch, or CUDA.
"""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Any, Sequence

import numpy as np
from scipy import ndimage


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {result}")
    return result


def _real(value: Any, name: str, *, minimum: float = 0.0) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result) or result < minimum:
        raise ValueError(f"{name} must be finite and >= {minimum}, got {value!r}")
    return result


def _binary_mask(mask: Any, name: str = "mask") -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2 or array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"{name} must be a nonempty two-dimensional array; got {array.shape}")
    if array.dtype == np.bool_:
        return array
    if not (
        np.issubdtype(array.dtype, np.integer)
        or np.issubdtype(array.dtype, np.floating)
    ):
        raise ValueError(f"{name} must be Boolean or contain only binary values 0/1/255")
    if not np.all(np.isin(array, (0, 1, 255))):
        raise ValueError(
            f"{name} must contain only binary values 0/1/255; "
            "probabilities must be thresholded explicitly before calling"
        )
    return array != 0


def _size(original_size: Sequence[int]) -> tuple[int, int]:
    if not isinstance(original_size, (tuple, list, np.ndarray)) or len(original_size) != 2:
        raise ValueError("original_size must be (width, height)")
    return (
        _integer(original_size[0], "original width", minimum=1),
        _integer(original_size[1], "original height", minimum=1),
    )


def _pixel_box(xyxy: Sequence[int], width: int, height: int) -> tuple[int, int, int, int]:
    if not isinstance(xyxy, (tuple, list, np.ndarray)) or len(xyxy) != 4:
        raise ValueError("xyxy must contain four integer half-open pixel coordinates")
    x0, y0, x1, y1 = (
        _integer(value, f"xyxy[{index}]", minimum=0)
        for index, value in enumerate(xyxy)
    )
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(
            f"xyxy {[x0, y0, x1, y1]} must be nonempty and inside image {width}x{height}"
        )
    return x0, y0, x1, y1


def extract_component_boxes(
    mask: Any,
    min_area_px: int = 64,
    min_area_fraction: float = 0.0001,
    max_boxes: int = 5,
    padding_fraction: float = 0.05,
) -> dict[str, Any]:
    """Turn an existing binary union mask into positive box prompts.

    Components use 8-connectivity. The minimum accepted component area is
    ``max(min_area_px, ceil(min_area_fraction * width * height))``. Components
    are sorted by descending area, then top, left, bottom, right and label.
    Padding expands each edge by ``padding_fraction`` of the unpadded box
    width or height, with floor/ceil rounding and image-boundary clipping.

    Each returned ``cxcywh`` is normalized by this *input view's* width and
    height, suitable for the recorded SAM3 processor. It is not an
    original-image box when the input view is a crop. The dict contains only
    ordinary Python scalars/lists and is directly JSON serializable.

    Empty masks produce no boxes. If every component is below the area
    threshold, the function also returns no boxes; the caller must record
    that condition rather than fabricate a fallback prompt.
    """
    binary = _binary_mask(mask)
    height, width = binary.shape
    min_area_px = _integer(min_area_px, "min_area_px", minimum=1)
    max_boxes = _integer(max_boxes, "max_boxes", minimum=1)
    min_area_fraction = _real(min_area_fraction, "min_area_fraction")
    if min_area_fraction > 1:
        raise ValueError("min_area_fraction must not exceed 1")
    padding_fraction = _real(padding_fraction, "padding_fraction")
    threshold = max(min_area_px, int(math.ceil(min_area_fraction * width * height)))

    labels, num_components = ndimage.label(binary, structure=np.ones((3, 3), dtype=np.uint8))
    areas = np.bincount(labels.ravel(), minlength=num_components + 1)
    objects = ndimage.find_objects(labels, max_label=num_components)
    eligible: list[dict[str, Any]] = []
    for component_id, slices in enumerate(objects, start=1):
        if slices is None:
            continue
        area = int(areas[component_id])
        if area < threshold:
            continue
        y_slice, x_slice = slices
        raw = [int(x_slice.start), int(y_slice.start), int(x_slice.stop), int(y_slice.stop)]
        eligible.append({"component_id": int(component_id), "area": area, "raw_xyxy": raw})
    eligible.sort(
        key=lambda item: (
            -item["area"],
            item["raw_xyxy"][1],
            item["raw_xyxy"][0],
            item["raw_xyxy"][3],
            item["raw_xyxy"][2],
            item["component_id"],
        )
    )

    selected: list[dict[str, Any]] = []
    for item in eligible[:max_boxes]:
        x0, y0, x1, y1 = item["raw_xyxy"]
        pad_x = (x1 - x0) * padding_fraction
        pad_y = (y1 - y0) * padding_fraction
        expanded = [
            max(0, math.floor(x0 - pad_x)),
            max(0, math.floor(y0 - pad_y)),
            min(width, math.ceil(x1 + pad_x)),
            min(height, math.ceil(y1 + pad_y)),
        ]
        px0, py0, px1, py1 = expanded
        normalized = [
            (px0 + px1) / (2.0 * width),
            (py0 + py1) / (2.0 * height),
            (px1 - px0) / float(width),
            (py1 - py0) / float(height),
        ]
        selected.append({**item, "xyxy": expanded, "cxcywh": normalized})

    return {
        "boxes": selected,
        "image_size": [int(width), int(height)],
        "coordinate_convention": "half_open_xyxy",
        "normalization_frame": "input_view",
        "connectivity": 8,
        "num_components": int(num_components),
        "num_eligible": len(eligible),
        "num_selected": len(selected),
        "num_filtered_small": int(num_components) - len(eligible),
        "num_dropped_top_k": max(0, len(eligible) - max_boxes),
        "foreground_pixels": int(np.count_nonzero(binary)),
        "min_area_effective_px": int(threshold),
        "min_area_px": min_area_px,
        "min_area_fraction": min_area_fraction,
        "max_boxes": max_boxes,
        "padding_fraction": padding_fraction,
    }


def common_roi_mask(original_size: Sequence[int], xyxy: Sequence[int]) -> np.ndarray:
    """Return a Boolean original-resolution ROI with exclusive right/bottom edges."""
    width, height = _size(original_size)
    x0, y0, x1, y1 = _pixel_box(xyxy, width, height)
    roi = np.zeros((height, width), dtype=bool)
    roi[y0:y1, x0:x1] = True
    return roi


def lift_mask(
    mask: Any,
    original_size: Sequence[int],
    crop_xyxy: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Place a view-resolution mask in original coordinates and return its support.

    If ``crop_xyxy`` is omitted, the input must already have original image
    dimensions and support covers the full image. Otherwise its exact shape
    must be ``(y1-y0, x1-x0)``. Zero pixels outside the returned support mean
    *unobserved by this view*, not predicted non-water. No resizing or silent
    clipping is performed.
    """
    binary = _binary_mask(mask)
    width, height = _size(original_size)
    if crop_xyxy is None:
        if binary.shape != (height, width):
            raise ValueError(
                f"Full-view mask shape {binary.shape} does not match original {(height, width)}"
            )
        return binary.copy(), np.ones((height, width), dtype=bool)

    x0, y0, x1, y1 = _pixel_box(crop_xyxy, width, height)
    expected_shape = (y1 - y0, x1 - x0)
    if binary.shape != expected_shape:
        raise ValueError(f"Crop mask shape {binary.shape} does not match crop {expected_shape}")
    canvas = np.zeros((height, width), dtype=bool)
    canvas[y0:y1, x0:x1] = binary
    return canvas, common_roi_mask((width, height), (x0, y0, x1, y1))


def mask_stats(pred: Any, roi: Any) -> dict[str, Any]:
    """Summarize a prediction in a shared ROI; these are not accuracy metrics."""
    prediction = _binary_mask(pred, "pred")
    evaluation_roi = _binary_mask(roi, "roi")
    if prediction.shape != evaluation_roi.shape:
        raise ValueError(f"pred shape {prediction.shape} and roi shape {evaluation_roi.shape} differ")
    roi_pixels = int(np.count_nonzero(evaluation_roi))
    if roi_pixels == 0:
        raise ValueError("roi must contain at least one valid evaluation pixel")
    water_pixels = int(np.count_nonzero(prediction & evaluation_roi))
    return {
        "roi_pixels": roi_pixels,
        "water_pixels": water_pixels,
        "water_fraction": water_pixels / roi_pixels,
        "water_pixels_total": int(np.count_nonzero(prediction)),
        "empty_in_roi": water_pixels == 0,
    }
