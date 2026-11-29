#!/usr/bin/env python3
"""Recompute Deepflood Table 3 and retrospective prompt-control summaries.

Inputs are filtered copies of the E16, E18, and E19 execution records. The
program aggregates pixel counts and per-image IoUs; it performs no inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
MEASURES = ["pooled_iou_pct", "mean_per_image_iou_pct", "precision_pct", "recall_pct", "f1_pct", "empty_predictions"]
TABLE3 = [
    ("SAM3 water 0.5", "e19", "Meta_water_c050_default", [83.91, 82.75, 94.77, 87.98, 91.25, 62]),
    ("water 0.3", "e16", "water_c030", [86.22, 85.29, 94.38, 90.89, 92.60, 30]),
    ("flood water 0.3", "e16", "flood_water_c030", [86.13, 85.20, 94.41, 90.76, 92.55, 39]),
    ("Text OR 0.3", "e16", "Text_OR_c030", [86.97, 86.16, 94.07, 92.02, 93.03, 26]),
    ("Two-stage Union 0.3", "e16", "Union_OR_c030", [87.20, 86.40, 93.81, 92.52, 93.16, 26]),
    ("SSCR-SAM3", "e16", "Union_OR_c030_empty_fallback_water_c010", [88.17, 87.66, 93.74, 93.69, 93.71, 10]),
    ("water 0.1", "e16", "water_c010", [84.31, 84.02, 89.11, 94.00, 91.49, 10]),
    ("flood water 0.1", "e16", "flood_water_c010", [87.13, 86.47, 93.41, 92.84, 93.12, 21]),
    ("Text OR 0.1", "e16", "Text_OR_c010", [84.32, 84.07, 88.73, 94.44, 91.50, 10]),
    ("U-Net, direct transfer", "unet", "published_unet_resnet50", [45.79, 45.38, 60.80, 64.97, 62.81, 0]),
    ("DeepLabV3+, direct transfer", "deeplab", "water_related", [64.48, 60.97, 90.48, 69.17, 78.40, 102]),
]


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def summarize(view):
    tp, fp, fn = (int(view[column].sum()) for column in ["tp", "fp", "fn"])
    return {
        "n_images": len(view), "tp": tp, "fp": fp, "fn": fn,
        "pooled_iou_pct": 100 * tp / (tp + fp + fn),
        "mean_per_image_iou_pct": float(view.iou.mean() * 100),
        "precision_pct": 100 * tp / (tp + fp) if tp + fp else np.nan,
        "recall_pct": 100 * tp / (tp + fn),
        "f1_pct": 200 * tp / (2 * tp + fp + fn),
        "empty_predictions": int((view.tp + view.fp).eq(0).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "deepflood")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "deepflood")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    e16 = pd.read_csv(args.data_dir / "e16_per_image.csv", encoding="utf-8-sig")
    e19 = pd.read_csv(args.data_dir / "e19_default_per_image.csv", encoding="utf-8-sig").rename(columns={"sid": "sample_id"})
    unet = pd.read_csv(args.data_dir / "e18_unet_per_image.csv", encoding="utf-8-sig")
    deeplab = pd.read_csv(args.data_dir / "e18_deeplab_per_image.csv", encoding="utf-8-sig")
    sources = {"e16": e16[e16.scope == "Deepflood_full1040"], "e19": e19, "unet": unet, "deeplab": deeplab}
    require(set(e19.dataset) == {"Deepflood"}, "Non-Deepflood records in the default-configuration input.")
    require(set(unet.dataset_id) == set(deeplab.dataset_id) == {"Deepflood"}, "Non-Deepflood transfer records.")
    require(e16.scope.str.startswith("Deepflood_").all(), "Unexpected E16 scope.")

    ids = set(sources["e16"].sample_id)
    require(len(ids) == 1040, "Expected 1040 unique Deepflood images.")
    ground_truth = sources["e16"][sources["e16"].method == "water_c030"].set_index("sample_id").sort_index()
    rows = []
    for label, source, method, expected in TABLE3:
        view = sources[source][sources[source].method == method].set_index("sample_id").sort_index()
        require(len(view) == 1040 and view.index.is_unique and set(view.index) == ids,
                f"Incomplete or duplicated image set for {label}.")
        require(np.array_equal(view.tp + view.fn, ground_truth.gt_pixels), f"GT area mismatch for {label}.")
        require((view[["tp", "fp", "fn", "tn"]] >= 0).all().all(), f"Negative count for {label}.")
        require(np.array_equal(view.tp + view.fp + view.fn + view.tn, ground_truth.total_pixels),
                f"Image-area mismatch for {label}.")
        require(np.allclose(view.iou, view.tp / (view.tp + view.fp + view.fn), rtol=0, atol=1e-12),
                f"IoU/count mismatch for {label}.")
        summary = summarize(view)
        actual = [round(summary[key], 2) for key in MEASURES]
        require(actual == expected, f"Rounded Table 3 values differ for {label}: {actual} != {expected}.")
        rows.append({"configuration": label, "source": source, "source_method": method, **summary})
    pd.DataFrame(rows).to_csv(args.output_dir / "deepflood_table3.csv", index=False, float_format="%.12g")

    # The 120-image prompt analysis is retrospective and is contained in the
    # full set. It is not an independent test or validation set.
    prompt = e16[e16.scope == "Deepflood_dev120_prompt_screen"]
    prompt_ids = set(prompt.sample_id)
    author_ids = set(e16[e16.scope == "Deepflood_author208_original_GT"].sample_id)
    require(len(prompt_ids) == 120 and len(author_ids) == 208, "Unexpected subset size.")
    require(prompt_ids.issubset(ids) and author_ids.issubset(ids), "Subset contains an unknown image.")
    require(prompt_ids.isdisjoint(author_ids), "Prompt subset overlaps the authors' 208-image list.")
    require(prompt.method.nunique() == 18, "Expected 18 retrospective candidate prompts.")
    prompt_rows = []
    for method, view in prompt.groupby("method", sort=True):
        require(len(view) == 120 and set(view.sample_id) == prompt_ids, f"Prompt image set mismatch: {method}.")
        prompt_rows.append({"prompt_configuration": method, **summarize(view)})
    pd.DataFrame(prompt_rows).to_csv(args.output_dir / "deepflood_prompt_screen_120.csv", index=False, float_format="%.12g")
    scopes = [{"scope": scope, "source_method": method, **summarize(view)}
              for (scope, method), view in e16.groupby(["scope", "method"], sort=True)]
    pd.DataFrame(scopes).to_csv(args.output_dir / "deepflood_scope_summaries.csv", index=False, float_format="%.12g")

    report = {
        "status": "passed", "table3_configurations": len(rows), "n_images_per_configuration": 1040,
        "table3_rounding": "Percentages checked at two decimal places; empty counts checked exactly.",
        "prompt_screen_images": 120, "prompt_candidates": 18, "author_list_images": 208,
        "prompt_analysis_scope": "Retrospective subset of the 1040 already-evaluated Deepflood images.",
        "prompt_and_author_list_disjoint": True,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.data_dir.glob("*.csv"))},
        "limitations": ["Numerical recomputation from archived records; no SAM3, U-Net, or DeepLab inference was performed.",
                        "The script checks counts and image-set alignment, not all original near-ground masks."],
    }
    (args.output_dir / "verification_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "table3_configurations": len(rows),
                      "output_dir": str(args.output_dir.resolve())}))


if __name__ == "__main__":
    main()
