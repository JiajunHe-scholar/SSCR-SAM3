#!/usr/bin/env python3
"""Verify all 940 aerial test masks against the 94 binary reference masks.

Accept either the packaged archived-results directory or the original E20 FIX1
ZIP. Counts are recalculated from decoded pixels, independently of the saved
metric values. No source files are modified.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parent
FULL = "Full_c030_empty_water_c010"
EXPECTED_METHODS = {
    "Meta_water_c050_default", "water_T_c030", "flood_water_T_c030", "Text_OR_c030",
    "Union_OR_c030", FULL, "water_B_c030", "water_U_c030", "flood_water_B_c030", "flood_water_U_c030",
}


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def decode_binary(data, description):
    with Image.open(io.BytesIO(data)) as image:
        array = np.asarray(image)
    require(array.ndim == 2, f"Expected a single-channel mask: {description}.")
    require(np.isin(np.unique(array), [0, 255]).all(), f"Unexpected binary-mask value: {description}.")
    return array > 0


def verify(read_bytes, csv_data, zipped, output_dir):
    table = pd.read_csv(io.BytesIO(csv_data), encoding="utf-8-sig")
    table = table[table["split"].eq("test")]
    require(len(table) == 940 and table.sample_id.nunique() == 94, "Expected 940 records for 94 images.")
    require(set(table.method) == EXPECTED_METHODS, "Unexpected method identifiers.")
    require(not table.duplicated(["sample_id", "method"]).any(), "Duplicate image-method records.")
    rows = []
    gt_digests = {}
    recovery_images = []
    unchanged_full_images = 0
    set_checks = 0

    for sample_id, block in table.groupby("sample_id", sort=True):
        suffix = sample_id.removeprefix("aiflood_")
        gt_name = f"run/prepared/gt_binary/test/{suffix}.png" if zipped else f"gt/{sample_id}.png"
        gt_bytes = read_bytes(gt_name)
        gt = decode_binary(gt_bytes, gt_name)
        gt_digest = hashlib.sha256(gt_bytes).hexdigest()
        gt_digests[sample_id] = gt_digest
        predictions = {}
        for record in block.itertuples(index=False):
            mask_name = f"masks/{record.method}/{sample_id}.png"
            if zipped:
                mask_name = "run/" + mask_name
            raw = read_bytes(mask_name)
            require(hashlib.sha256(raw).hexdigest() == record.mask_sha256, f"Mask hash mismatch: {mask_name}.")
            require(gt_digest == record.gt_sha256, f"Ground-truth file hash mismatch: {sample_id}.")
            pred = decode_binary(raw, mask_name)
            require(pred.shape == gt.shape, f"Mask/GT shape mismatch: {mask_name}.")
            tp = int(np.count_nonzero(pred & gt))
            fp = int(np.count_nonzero(pred & ~gt))
            fn = int(np.count_nonzero(~pred & gt))
            tn = int(np.count_nonzero(~pred & ~gt))
            actual = [tp, fp, fn, tn]
            expected = [record.tp, record.fp, record.fn, record.tn]
            require(actual == expected, f"Pixel-count mismatch: {sample_id}, {record.method}.")
            require(tp + fn == record.gt_pixels and tp + fp == record.predicted_pixels,
                    f"Area mismatch: {sample_id}, {record.method}.")
            require(tp + fp + fn + tn == record.total_pixels, f"Total-pixel mismatch: {sample_id}.")
            iou = tp / (tp + fp + fn)
            require(np.isclose(iou, record.iou, rtol=0, atol=1e-12), f"IoU mismatch: {mask_name}.")
            rows.append({"sample_id": sample_id, "method": record.method,
                         "tp": tp, "fp": fp, "fn": fn, "tn": tn, "iou": iou,
                         "mask_sha256": hashlib.sha256(raw).hexdigest(), "counts_match": True})
            predictions[record.method] = pred

        relations = [
            ("Text_OR_c030", "water_T_c030", "flood_water_T_c030"),
            ("water_U_c030", "water_T_c030", "water_B_c030"),
            ("flood_water_U_c030", "flood_water_T_c030", "flood_water_B_c030"),
            ("Union_OR_c030", "water_U_c030", "flood_water_U_c030"),
        ]
        for target, first, second in relations:
            require(np.array_equal(predictions[target], predictions[first] | predictions[second]),
                    f"Set-union mismatch: {sample_id}, {target}.")
            set_checks += 1
        if predictions["Union_OR_c030"].any():
            require(np.array_equal(predictions[FULL], predictions["Union_OR_c030"]),
                    f"Full output differs from nonempty regular union: {sample_id}.")
            unchanged_full_images += 1
        else:
            recovery_images.append(sample_id)

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_dir / "recalculated_mask_counts.csv", index=False, float_format="%.12g")
    report = {
        "status": "passed", "verified_prediction_masks": len(rows), "verified_ground_truth_masks": len(gt_digests),
        "verified_hash_fields": ["mask_sha256", "gt_sha256"], "count_fields": ["tp", "fp", "fn", "tn"],
        "pixelwise_union_checks": set_checks,
        "full_equals_nonempty_regular_union_images": unchanged_full_images,
        "empty_regular_union_images": recovery_images,
        "source_per_image_csv_sha256": hashlib.sha256(csv_data).hexdigest(),
        "ground_truth_sha256": gt_digests,
        "scope": "Checks saved mask pixels and records. It does not rerun model inference or reproduce recorded timings.",
    }
    (output_dir / "verification_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive-root", type=Path, help="Directory containing per_image.csv, masks/, and gt/.")
    source.add_argument("--zip", type=Path, help="Original E20 FIX1 feedback ZIP archive.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "mask_verification")
    args = parser.parse_args()
    if args.zip:
        with zipfile.ZipFile(args.zip) as archive:
            report = verify(archive.read, archive.read("run/per_image.csv"), True, args.output_dir)
    else:
        directory = args.archive_root or ROOT.parent / "archived_results" / "aifloodsense" / "test94"
        report = verify(lambda name: (directory / name).read_bytes(), (directory / "per_image.csv").read_bytes(), False, args.output_dir)
    print(json.dumps({"status": report["status"], "verified_prediction_masks": report["verified_prediction_masks"],
                      "pixelwise_union_checks": report["pixelwise_union_checks"],
                      "output_dir": str(args.output_dir.resolve())}))


if __name__ == "__main__":
    main()
