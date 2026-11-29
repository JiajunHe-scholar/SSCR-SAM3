#!/usr/bin/env python3
"""Recalculate counts for the 1040 default and 1040 SSCR-SAM3 Deepflood masks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def load_binary(path):
    with Image.open(path) as image:
        array = np.asarray(image)
    require(array.ndim == 2 and np.isin(np.unique(array), [0, 255]).all(), f"Invalid binary mask: {path}.")
    return array > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=ROOT.parent / "archived_results" / "deepflood")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "deepflood_mask_verification")
    args = parser.parse_args()
    default = pd.read_csv(args.archive_root / "e19_default_per_image.csv").rename(columns={"sid": "sample_id"})
    e16 = pd.read_csv(args.archive_root / "e16_full1040_per_image.csv")
    full = e16[e16.method.eq("Union_OR_c030_empty_fallback_water_c010")]
    default = default.set_index("sample_id").sort_index()
    full = full.set_index("sample_id").sort_index()
    require(len(default) == len(full) == 1040 and default.index.is_unique and full.index.is_unique,
            "Expected 1040 unique images in each configuration.")
    require(default.index.equals(full.index), "Default and full-method image sets differ.")
    rows, gt_fingerprints = [], {}
    for sample_id in default.index:
        gt = load_binary(args.archive_root / "gt" / f"{sample_id}.png")
        digest = hashlib.sha256(gt.tobytes()).hexdigest()
        require(digest == default.loc[sample_id, "gt_binary_sha256"], f"Binary GT fingerprint mismatch: {sample_id}.")
        gt_fingerprints[sample_id] = digest
        for method, reference in [("Meta_water_c050_default", default.loc[sample_id]), ("SSCR-SAM3", full.loc[sample_id])]:
            path = args.archive_root / "masks" / method / f"{sample_id}.png"
            pred = load_binary(path)
            require(pred.shape == gt.shape, f"Mask/GT dimensions differ: {sample_id}, {method}.")
            tp = int(np.count_nonzero(pred & gt))
            fp = int(np.count_nonzero(pred & ~gt))
            fn = int(np.count_nonzero(~pred & gt))
            tn = int(np.count_nonzero(~pred & ~gt))
            require([tp, fp, fn, tn] == [reference.tp, reference.fp, reference.fn, reference.tn],
                    f"Mask/count mismatch: {sample_id}, {method}.")
            iou = tp / (tp + fp + fn)
            require(np.isclose(iou, reference.iou, rtol=0, atol=1e-12), f"Mask/IoU mismatch: {sample_id}, {method}.")
            rows.append({"sample_id": sample_id, "method": method, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                         "iou": iou, "mask_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "counts_match": True})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(args.output_dir / "recalculated_mask_counts.csv", index=False, float_format="%.12g")
    summaries = []
    for method, view in results.groupby("method"):
        tp, fp, fn = (int(view[field].sum()) for field in ["tp", "fp", "fn"])
        summaries.append({"method": method, "n_images": len(view), "pooled_iou_pct": 100 * tp / (tp + fp + fn),
                          "mean_per_image_iou_pct": float(view.iou.mean() * 100),
                          "empty_predictions": int((view.tp + view.fp).eq(0).sum())})
    report = {"status": "passed", "verified_prediction_masks": len(rows), "verified_ground_truth_masks": len(gt_fingerprints),
              "ground_truth_fingerprint": "SHA-256 of the decoded Boolean array bytes, matching the archived E19 field.",
              "count_fields": ["tp", "fp", "fn", "tn"], "configuration_summaries": summaries,
              "scope": "Saved default and full-method masks were evaluated. No model inference or timing was performed."}
    (args.output_dir / "verification_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "verified_prediction_masks": len(rows),
                      "output_dir": str(args.output_dir.resolve())}))


if __name__ == "__main__":
    main()
