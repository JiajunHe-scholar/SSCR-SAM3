"""Thin adapter for the pinned official SAM3 image processor.

The installed SAM3 source and existing checkpoint are never modified here.
Torch is provided by the real runner so importing this file needs no GPU stack.
See docs/pinned_api_provenance.json for the audited source revision and hashes.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


PINNED_COMMIT = "f92a5efc4001ebfe9d050d43e61f6fb10e02d73c"


def _checked_cxcywh(boxes):
    if not isinstance(boxes, Sequence) or not boxes:
        raise ValueError("Second-stage refinement requires at least one automatic box")
    normalized = []
    for box in boxes:
        if not isinstance(box, Mapping) or "cxcywh" not in box:
            raise ValueError("Each automatic box must include normalized cxcywh")
        value = np.asarray(box["cxcywh"], dtype=np.float64)
        if value.shape != (4,) or not np.isfinite(value).all():
            raise ValueError("cxcywh must contain four finite numbers")
        cx, cy, width, height = value.tolist()
        if not (0 < width <= 1 and 0 < height <= 1):
            raise ValueError("Normalized box width and height must be in (0, 1]")
        # A normalized center in [0,1] alone does not ensure legal box edges.
        edges = (cx - width / 2, cy - height / 2,
                 cx + width / 2, cy + height / 2)
        if min(edges[:2]) < -1e-7 or max(edges[2:]) > 1 + 1e-7:
            raise ValueError("Normalized box extends outside the input view")
        normalized.append(value.tolist())
    return normalized


def refine_with_boxes(processor, state, boxes, torch_module, prompt):
    """Run exactly one further grounding pass with all positive auto boxes.

    ``state`` must be the state just returned by the first text-only pass.
    Its cached image features and fixed text are retained. Adding K boxes via
    the processor's public ``add_geometric_prompt`` K times would execute K
    further passes; instead append the complete prompt once, then invoke the
    public ``set_text_prompt`` once. That method preserves geometric prompts
    in the verified pinned source. Re-encoding the same text is part of the
    measured second-stage cost.

    Empty candidates are handled by the caller as an explicit skipped second
    stage; this adapter deliberately does not invent a fallback prompt.
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("The fixed text prompt must be nonempty")
    normalized = _checked_cxcywh(boxes)
    if "backbone_out" not in state or "language_features" not in state["backbone_out"]:
        raise ValueError("Refinement requires cached image and first-stage text features")
    geometry = state.get("geometric_prompt")
    if geometry is None or not callable(getattr(geometry, "append_boxes", None)):
        raise ValueError("First-stage geometric prompt is missing or incompatible")
    existing_boxes = getattr(geometry, "box_embeddings", None)
    if existing_boxes is not None and existing_boxes.shape[0] != 0:
        raise ValueError("Refinement must start from the text-only state, without prior boxes")
    n = len(normalized)
    tensor = torch_module.tensor(normalized, device=processor.device,
                                 dtype=torch_module.float32).view(n, 1, 4)
    labels = torch_module.ones((n, 1), device=processor.device,
                              dtype=torch_module.bool)
    padding = torch_module.zeros((1, n), device=processor.device,
                                dtype=torch_module.bool)
    geometry.append_boxes(tensor, labels, padding)
    result = processor.set_text_prompt(prompt=prompt, state=state)
    if result is not state:
        raise RuntimeError("Pinned SAM3 state identity contract changed")
    return result


def snapshot_output(output, torch_module, shape):
    """Copy union mask and instance metadata before SAM3 rewrites its state.

    ``shape`` is (height, width) of the actual input view. No interpolation,
    postprocessing, ROI clipping or fallback is performed here. Raw predicted
    boxes may extend outside the image and are preserved as model metadata;
    new geometric prompts are extracted separately from the binary union.
    """
    if not isinstance(shape, (tuple, list)) or len(shape) != 2:
        raise ValueError("Expected input-view shape (height, width)")
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v <= 0
           for v in shape):
        raise ValueError("Input-view height and width must be positive integers")
    height, width = (int(v) for v in shape)
    masks = output["masks"]
    if (masks.dtype != torch_module.bool or masks.ndim != 4 or
            masks.shape[1] != 1 or tuple(masks.shape[-2:]) != (height, width)):
        raise ValueError("Official SAM3 masks must be bool N x 1 x H x W at input-view size")
    count = int(masks.shape[0])
    scores = output["scores"]
    boxes = output["boxes"]
    if tuple(scores.shape) != (count,) or tuple(boxes.shape) != (count, 4):
        raise ValueError("SAM3 masks, scores and instance boxes have inconsistent counts")
    # .copy() is required even after cpu().numpy(): those operations can share
    # storage with CPU tensors and SAM3's returned dict is mutable in place.
    union = np.array(masks.any(dim=0)[0].cpu().numpy(), dtype=np.bool_, copy=True)
    score_values = scores.detach().float().cpu().tolist()
    box_values = boxes.detach().float().cpu().tolist()
    if (not np.isfinite(np.asarray(score_values)).all() or
            not np.isfinite(np.asarray(box_values)).all()):
        raise ValueError("SAM3 returned non-finite instance metadata")
    instances = {
        "num_instances": count,
        "scores": score_values,
        "boxes_xyxy_pixels": box_values,
        "score_definition": "class probability multiplied by presence; NOT pixel confidence or mask IoU",
    }
    return union, instances
