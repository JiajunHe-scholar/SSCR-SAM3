"""Camera-independent image views and exact mask coordinates for E03.

Image sizes are ``(width, height)`` and boxes are half-open pixel coordinates
``[x0, y0, x1, y1]``.  View construction never examines predicted masks.
The module imports NumPy only; no SAM3, PyTorch, resizing, or GPU is needed.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Integral, Real

import numpy as np


def _int(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _size(original_size):
    if not isinstance(original_size, (tuple, list, np.ndarray)) or len(original_size) != 2:
        raise ValueError("original_size must be (width, height)")
    return (_int(original_size[0], "width", 1),
            _int(original_size[1], "height", 1))


def _box(xyxy, width, height):
    if not isinstance(xyxy, (tuple, list, np.ndarray)) or len(xyxy) != 4:
        raise ValueError("xyxy must contain four integer coordinates")
    x0, y0, x1, y1 = [_int(v, f"xyxy[{i}]") for i, v in enumerate(xyxy)]
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"Box {xyxy} must be nonempty and inside {width}x{height}")
    return x0, y0, x1, y1


def _binary(mask, name="mask"):
    value = np.asarray(mask)
    if value.ndim != 2 or min(value.shape) < 1:
        raise ValueError(f"{name} must be a nonempty 2D mask")
    if value.dtype == np.bool_:
        return value
    if not (np.issubdtype(value.dtype, np.integer) or
            np.issubdtype(value.dtype, np.floating)):
        raise ValueError(f"{name} must be Boolean or contain only 0/1/255")
    if not np.all(np.isin(value, (0, 1, 255))):
        raise ValueError(f"{name} is not binary; threshold probabilities explicitly")
    return value != 0


def generate_views(original_size, tile_fraction=0.6):
    """Return full plus a deterministic, overlapping 2x2 tile layout.

    A tile has ``ceil(tile_fraction*W)`` by ``ceil(tile_fraction*H)`` pixels.
    Its origins use the first/last legal horizontal and vertical positions.
    Fractions in [0.5, 1] guarantee complete coverage.  Duplicate *tile*
    coordinates are removed for tiny images, retaining the first TL/TR/BL/BR
    identifier.  A tile identical to full is retained as a separate family.

    Returns a list of ``{view_id, family, xyxy}`` dictionaries.  Both families
    cover the complete original image after their own predictions are merged.
    """
    width, height = _size(original_size)
    if (isinstance(tile_fraction, (bool, np.bool_)) or
            not isinstance(tile_fraction, Real) or
            not math.isfinite(float(tile_fraction)) or
            not 0.5 <= float(tile_fraction) <= 1.0):
        raise ValueError("tile_fraction must be finite and in [0.5, 1]")
    tile_width = min(width, math.ceil(float(tile_fraction) * width))
    tile_height = min(height, math.ceil(float(tile_fraction) * height))
    right, bottom = width - tile_width, height - tile_height
    views = [{"view_id": "full", "family": "full", "xyxy": [0, 0, width, height]}]
    seen = set()
    for name, x0, y0 in (("tile_tl", 0, 0), ("tile_tr", right, 0),
                         ("tile_bl", 0, bottom), ("tile_br", right, bottom)):
        xyxy = (x0, y0, x0 + tile_width, y0 + tile_height)
        if xyxy in seen:
            continue
        seen.add(xyxy)
        views.append({"view_id": name, "family": "tiles", "xyxy": list(xyxy)})
    return views


def aggregate_tiles(original_size, view_masks):
    """OR exact view masks into original coordinates, requiring full coverage.

    ``view_masks`` is an iterable of ``(xyxy, mask)`` pairs.  Returns
    ``(merged_bool, support_bool, coverage_count_uint16)``.  A zero prediction
    remains observed background if its view covers the pixel.  Missing spatial
    support, invalid dimensions, and out-of-bounds boxes fail explicitly.
    """
    width, height = _size(original_size)
    merged = np.zeros((height, width), dtype=bool)
    coverage = np.zeros((height, width), dtype=np.uint16)
    max_coverage = np.iinfo(np.uint16).max
    count = 0
    for pair in view_masks:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError("Each view_masks item must be (xyxy, mask)")
        xyxy, mask = pair
        x0, y0, x1, y1 = _box(xyxy, width, height)
        binary = _binary(mask)
        if binary.shape != (y1 - y0, x1 - x0):
            raise ValueError(f"Mask shape {binary.shape} differs from box {xyxy}; no resizing allowed")
        region = coverage[y0:y1, x0:x1]
        if np.any(region == max_coverage):
            raise ValueError("coverage_count would overflow uint16")
        merged[y0:y1, x0:x1] |= binary
        region += 1
        count += 1
    support = coverage > 0
    if count == 0 or not support.all():
        missing = int(np.count_nonzero(~support))
        raise ValueError(f"Incomplete image coverage: {missing} unobserved pixels")
    return merged, support, coverage


def mask_change(before, after, roi=None):
    """Describe prediction-set changes, not GT accuracy or verified improvement."""
    before = _binary(before, "before")
    after = _binary(after, "after")
    if before.shape != after.shape:
        raise ValueError("before and after must share the same original-coordinate shape")
    roi = np.ones_like(before, dtype=bool) if roi is None else _binary(roi, "roi")
    if roi.shape != before.shape or not roi.any():
        raise ValueError("roi must match the masks and contain observed pixels")
    a, b = before & roi, after & roi
    before_pixels, after_pixels = int(a.sum()), int(b.sum())
    added, removed = int((b & ~a).sum()), int((a & ~b).sum())
    net = added - removed
    return {
        "before_pixels": before_pixels,
        "after_pixels": after_pixels,
        "retained_pixels": int((a & b).sum()),
        "added_pixels": added,
        "removed_pixels": removed,
        "net_added_pixels": net,
        "relative_change_percent": net / before_pixels * 100.0 if before_pixels else None,
        "roi_pixels": int(roi.sum()),
    }


_OUTPUT_KEYS = {"masks", "masks_logits", "scores", "boxes"}


def _require_empty_geometry(geometry):
    # Inspect shapes without copying or converting GPU tensors into NumPy.
    for name in ("box_embeddings", "point_embeddings", "mask_embeddings"):
        value = getattr(geometry, name, None)
        if value is not None:
            shape = getattr(value, "shape", None)
            if shape is None or len(shape) < 1 or shape[0] != 0:
                raise ValueError(f"clone_text_state requires text-only state; {name} is nonempty")


def clone_text_state(state):
    """Fork a text-only state for independent tight/padded box experiments.

    Visual feature tensors are shared read-only, avoiding large tensor copies.
    The ``backbone_out`` mapping is copied so a branch's text-feature update
    cannot erase a sibling's language entries.  The verified SAM3 Prompt.clone
    copies its empty geometry fields.  Prediction arrays are deliberately not
    carried into the new state; capture any needed seed mask beforehand.
    """
    if not isinstance(state, Mapping) or not isinstance(state.get("backbone_out"), Mapping):
        raise ValueError("state requires a backbone_out mapping")
    if "language_features" not in state["backbone_out"]:
        raise ValueError("clone_text_state requires first-stage text features")
    geometry = state.get("geometric_prompt")
    if geometry is None or not callable(getattr(geometry, "clone", None)):
        raise ValueError("state requires a cloneable geometric_prompt")
    _require_empty_geometry(geometry)
    clone = {key: value for key, value in state.items()
             if key not in _OUTPUT_KEYS and key not in {"backbone_out", "geometric_prompt"}}
    clone["backbone_out"] = dict(state["backbone_out"])
    clone["geometric_prompt"] = geometry.clone()
    if clone["geometric_prompt"] is geometry:
        raise ValueError("geometric_prompt.clone() must return an independent object")
    _require_empty_geometry(clone["geometric_prompt"])
    assert "masks" not in clone
    return clone
