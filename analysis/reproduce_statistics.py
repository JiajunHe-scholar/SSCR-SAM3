#!/usr/bin/env python3
"""Recompute the aerial test-set statistics from archived per-image results.

This program does not run a segmentation model. It recomputes the reported
metrics, paired event-bootstrap intervals, semantic partitions, scene-group
results, and distribution summaries from the supplied CSV records.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT = "Meta_water_c050_default"
FULL = "Full_c030_empty_water_c010"
METHODS = [
    DEFAULT,
    "water_T_c030",
    "flood_water_T_c030",
    "Text_OR_c030",
    "Union_OR_c030",
    FULL,
]
SEED = 20261119
BOOTSTRAP_REPLICATES = 2000


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def match(actual, reference, message, atol=1e-9):
    require(np.allclose(actual, reference, rtol=0, atol=atol, equal_nan=True), message)


def read_table(directory, filename):
    return pd.read_csv(directory / filename, encoding="utf-8-sig")


def metrics(frame):
    tp, fp, fn = (int(frame[c].sum()) for c in ["tp", "fp", "fn"])
    return {
        "n_images": int(len(frame)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "pooled_iou_pct": 100 * tp / (tp + fp + fn),
        "pooled_precision_pct": 100 * tp / (tp + fp),
        "pooled_recall_pct": 100 * tp / (tp + fn),
        "pooled_f1_pct": 200 * tp / (2 * tp + fp + fn),
        "mean_per_image_iou_pct": float(frame.iou.mean() * 100),
        "empty_prediction_count": int(frame.predicted_pixels.eq(0).sum()),
        "mean_component_time_ms": float(frame.pipeline_ms.mean()),
    }


def write_csv(records, destination):
    pd.DataFrame(records).to_csv(destination, index=False, float_format="%.12g")


def reproduce(data_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    observations = read_table(data_dir, "Fig7_source_per_image.csv")
    counts = read_table(data_dir, "source_test_94_counts.csv")
    metadata = read_table(data_dir, "Fig6_source_paired.csv").set_index("sample_id").sort_index()
    points_ref = read_table(data_dir, "Fig7_source_points.csv").set_index("method")
    paired_ref = read_table(data_dir, "Fig3_Paired_Per_Image.csv").set_index("sample_id").sort_index()
    ci_ref = read_table(data_dir, "Fig3_Event_Cluster_CI.csv")
    partition_ref = read_table(data_dir, "Fig4_Pixel_Partition_By_Image.csv").set_index("sample_id").sort_index()
    composition_ref = read_table(data_dir, "Fig4_Pixel_Composition.csv")
    curve_ref = read_table(data_dir, "Fig4_Exceedance_Curves.csv")
    group_ref = read_table(data_dir, "Fig6_source_groups.csv")

    require(len(observations) == 564, "Expected 564 image-configuration records.")
    require(set(observations.method) == set(METHODS), "Unexpected configuration identifiers.")
    require(not observations.duplicated(["sample_id", "method"]).any(), "Duplicate image-configuration records.")
    require(len(metadata) == 94 and metadata.index.is_unique, "Expected 94 unique metadata records.")
    require(metadata.event_key.nunique() == 68, "Expected 68 event clusters.")
    require(not counts.duplicated(["sample_id", "method"]).any(), "Duplicate count records.")
    require((observations[["tp", "fp", "fn", "gt_pixels", "predicted_pixels"]] >= 0).all().all(),
            "Pixel counts must be nonnegative.")
    require(np.array_equal(observations.tp + observations.fp, observations.predicted_pixels),
            "Predicted area is inconsistent with TP + FP.")
    require(np.array_equal(observations.tp + observations.fn, observations.gt_pixels),
            "Ground-truth area is inconsistent with TP + FN.")
    match(observations.iou, observations.tp / (observations.tp + observations.fp + observations.fn),
          "Per-image IoU is inconsistent with the pixel counts.", atol=1e-14)
    match(counts.iou, counts.tp / (counts.tp + counts.fp + counts.fn),
          "Count-file IoU is inconsistent with the pixel counts.", atol=1e-14)

    views = {name: frame.set_index("sample_id").sort_index()
             for name, frame in observations.groupby("method")}
    count_views = {name: frame.set_index("sample_id").sort_index()
                   for name, frame in counts.groupby("method")}
    for name, view in views.items():
        require(view.index.equals(metadata.index), f"Image set mismatch for {name}.")
        require(np.array_equal(view.gt_pixels, metadata.gt_pixels), f"Ground-truth area mismatch for {name}.")
        if name in count_views:
            for field in ["tp", "fp", "fn", "gt_pixels", "predicted_pixels"]:
                require(np.array_equal(view[field], count_views[name][field]),
                        f"Count files disagree for {name}: {field}.")
            require(count_views[name].event_key.equals(metadata.event_key),
                    f"Event labels disagree for {name}.")

    method_rows, distribution_rows = [], []
    for name in METHODS:
        view = views[name]
        row = {"method": name, **metrics(view)}
        reference = points_ref.loc[name]
        match([row["pooled_iou_pct"], row["mean_component_time_ms"]],
              [reference.pooled_iou_pct, reference.mean_component_time_ms],
              f"Configuration summary differs from Figure 7 source: {name}.")
        require(row["empty_prediction_count"] == reference.empty_count,
                f"Empty-prediction count mismatch for {name}.")
        method_rows.append(row)
        for field, scale, label in [("iou", 100, "per_image_iou_pct"),
                                     ("pipeline_ms", 1, "component_time_ms")]:
            values = np.percentile(view[field].to_numpy() * scale, [0, 25, 50, 75, 100], method="linear")
            distribution_rows.append({"method": name, "measure": label,
                                      **dict(zip(["minimum", "q1", "median", "q3", "maximum"], values))})
    write_csv(method_rows, output_dir / "aerial_test_metrics.csv")
    write_csv(distribution_rows, output_dir / "figure7_distribution_summary.csv")

    full, default = views[FULL], views[DEFAULT]
    gains = (full.iou - default.iou) * 100
    categories = np.select(
        [gains.lt(0), gains.eq(0), default.iou.eq(0) & full.iou.gt(0)],
        ["Decrease", "Unchanged", "Zero-IoU to positive"], default="Other gain")
    paired = pd.DataFrame({
        "event_key": metadata.event_key,
        "default_iou": default.iou,
        "full_iou": full.iou,
        "gain_pp": gains,
        "category": categories,
    })
    match(paired.gain_pp, paired_ref.gain_pp, "Paired gains differ from the Figure 3 records.")
    require(np.array_equal(paired.category, paired_ref.category), "Paired-gain categories differ.")
    category_counts = {str(k): int(v) for k, v in paired.category.value_counts().items()}
    require(category_counts == {"Other gain": 58, "Zero-IoU to positive": 32, "Unchanged": 2, "Decrease": 2},
            "Paired-gain category counts differ from the manuscript.")
    paired.reset_index().sort_values(["gain_pp", "sample_id"], ascending=[False, True]).to_csv(
        output_dir / "figure3_paired_gains.csv", index=False, float_format="%.12g")

    ci_rows = []
    for reference in ci_ref.itertuples(index=False):
        require(reference.seed == SEED and reference.bootstrap_replicates == BOOTSTRAP_REPLICATES,
                "Bootstrap settings differ from the reported settings.")
        delta = full.iou - views[reference.baseline_id].iou
        table = pd.DataFrame({"delta": delta, "event_key": metadata.event_key})
        clusters = {key: block.delta.to_numpy() for key, block in table.groupby("event_key", sort=True)}
        keys = np.array(sorted(clusters))
        # Resample events, retain all images within a sampled event, and then
        # calculate an image-weighted mean. Reinitialize for each comparison.
        rng = np.random.default_rng(SEED)
        draws = np.empty(BOOTSTRAP_REPLICATES)
        for index in range(BOOTSTRAP_REPLICATES):
            selected = rng.choice(keys, size=len(keys), replace=True)
            draws[index] = np.concatenate([clusters[key] for key in selected]).mean() * 100
        lower, upper = np.quantile(draws, [0.025, 0.975], method="linear")
        mean = float(delta.mean() * 100)
        match([mean, lower, upper],
              [reference.mean_gain_pp, reference.ci95_lower_pp, reference.ci95_upper_pp],
              f"Bootstrap interval differs for {reference.baseline_id}.")
        ci_rows.append({"baseline": reference.baseline_id, "mean_gain_pp": mean,
                        "ci95_lower_pp": lower, "ci95_upper_pp": upper,
                        "n_images": 94, "n_event_clusters": len(keys),
                        "bootstrap_replicates": BOOTSTRAP_REPLICATES, "seed": SEED})
    write_csv(ci_rows, output_dir / "figure3_cluster_bootstrap.csv")

    water = count_views["water_T_c030"]
    flood = count_views["flood_water_T_c030"]
    union = count_views["Text_OR_c030"]
    partition = pd.DataFrame(index=metadata.index)
    partition["event_key"] = metadata.event_key
    partition["gt_water_pixels"] = metadata.gt_pixels
    composition_rows = []
    for outcome in ["TP", "FP"]:
        field = outcome.lower()
        # The union and two prompt counts determine the disjoint counts by
        # inclusion-exclusion; this does not re-evaluate the image masks.
        partition[f"shared_{outcome}"] = water[field] + flood[field] - union[field]
        partition[f"water_only_{outcome}"] = union[field] - flood[field]
        partition[f"flood_only_{outcome}"] = union[field] - water[field]
        total = int(union[field].sum())
        for category, prefix in [("shared", "shared"), ("water_only", "water_only"),
                                  ("flood_only", "flood_only")]:
            values = partition[f"{prefix}_{outcome}"]
            require((values >= 0).all(), f"Invalid set-partition count: {prefix} {outcome}.")
            require(np.array_equal(values, partition_ref[f"{prefix}_{outcome}"]),
                    f"Partition mismatch: {prefix} {outcome}.")
            pixels = int(values.sum())
            reference = composition_ref[(composition_ref.outcome == outcome) &
                                        (composition_ref.category == category)].iloc[0]
            match([pixels, total, 100 * pixels / total],
                  [reference.pixels, reference.outcome_total_pixels, reference.percentage_within_outcome],
                  f"Composition summary mismatch: {category} {outcome}.")
            composition_rows.append({"outcome": outcome, "category": category, "pixels": pixels,
                                     "outcome_total_pixels": total, "percentage_within_outcome": 100 * pixels / total})
    partition["union_FN"] = union.fn
    partition["water_only_TP_pct_GT"] = 100 * partition.water_only_TP / metadata.gt_pixels
    partition["flood_only_TP_pct_GT"] = 100 * partition.flood_only_TP / metadata.gt_pixels
    partition.reset_index().to_csv(output_dir / "figure4_pixel_partitions.csv", index=False, float_format="%.12g")
    write_csv(composition_rows, output_dir / "figure4_pixel_composition.csv")
    curve_rows = []
    coverage = {}
    for prompt, field in [("water", "water_only_TP_pct_GT"), ("flood water", "flood_only_TP_pct_GT")]:
        coverage[prompt] = int((partition[field] >= 1).sum())
        for reference in curve_ref[curve_ref.prompt_exclusive_contribution == prompt].itertuples(index=False):
            values = partition[field].to_numpy()
            # Thresholds include observed percentages. Treat values within
            # 1e-12 percentage points as equal after the CSV decimal round trip.
            meets = (values >= reference.threshold_pct_GT) | np.isclose(
                values, reference.threshold_pct_GT, rtol=0, atol=1e-12)
            count = int(meets.sum())
            require(count == reference.images_at_or_above_threshold, "Exclusive-coverage curve mismatch.")
            curve_rows.append({"prompt_exclusive_contribution": prompt, "threshold_pct_GT": reference.threshold_pct_GT,
                               "images_at_or_above_threshold": count, "fraction_of_images_pct": 100 * count / 94,
                               "denominator_images": 94, "threshold_rule": ">="})
    write_csv(curve_rows, output_dir / "figure4_exceedance_curves.csv")
    require(coverage == {"water": 29, "flood water": 56}, "One-percent coverage counts differ.")

    fraction = metadata.gt_pixels / metadata.total_pixels
    bins = np.where(fraction < 0.25, "<25%", np.where(fraction < 0.5, "25–<50%", "≥50%"))
    match(fraction, metadata.gt_fraction, "Ground-truth fractions differ.")
    require(np.array_equal(bins, metadata.gt_fraction_group), "Water-area group labels differ.")
    group_rows = []
    for reference in group_ref.itertuples(index=False):
        ids = metadata[metadata[reference.group_field] == reference.group].index
        view = views[reference.method].loc[ids]
        summary = metrics(view)
        match([len(view), summary["pooled_iou_pct"], summary["mean_per_image_iou_pct"]],
              [reference.n, reference.pooled_iou_pct, reference.mean_iou_pct], "Scene-group statistics differ.")
        values = np.percentile(view.iou.to_numpy() * 100, [0, 25, 50, 75, 100], method="linear")
        group_rows.append({"group_field": reference.group_field, "group": reference.group,
                           "method": reference.method, **summary,
                           **dict(zip(["min_iou_pct", "q1_iou_pct", "median_iou_pct", "q3_iou_pct", "max_iou_pct"], values))})
    write_csv(group_rows, output_dir / "figure6_group_statistics.csv")
    metadata.reset_index().to_csv(output_dir / "figure6_image_groups.csv", index=False, float_format="%.12g")

    method_map = {row["method"]: row for row in method_rows}
    report = {
        "status": "passed",
        "scope": "Archived AIFloodSense test-set numerical results; no model inference was performed.",
        "n_images": 94,
        "n_event_clusters": 68,
        "n_image_configuration_records": 564,
        "gain_categories": category_counts,
        "exclusive_tp_at_least_1pct_gt": coverage,
        "water_area_group_sizes": {str(k): int(v) for k, v in metadata.gt_fraction_group.value_counts().items()},
        "full_to_default_mean_component_time_ratio": method_map[FULL]["mean_component_time_ms"] /
                                                      method_map[DEFAULT]["mean_component_time_ms"],
        "timing_definition": "Recorded inference-component aggregate; not end-to-end wall-clock time.",
        "coverage_threshold_equality_tolerance_pp": 1e-12,
        "bootstrap": {"unit": "event", "estimand": "mean per-image paired IoU difference",
                      "replicates": BOOTSTRAP_REPLICATES, "seed": SEED,
                      "image_weighting": "equal weight per image in each sampled event collection"},
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in sorted(data_dir.glob("*.csv"))},
        "limitations": [
            "Counts and timing records were read from archived CSV files, not regenerated by inference.",
            "The analysis does not verify pixel-level spatial alignment for all images.",
            "Deepflood results, external transfer baselines, and full-dataset supplementary experiments are outside this component.",
        ],
    }
    (output_dir / "verification_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "statistics")
    args = parser.parse_args()
    report = reproduce(args.data_dir.resolve(), args.output_dir.resolve())
    print(json.dumps({"status": report["status"], "n_images": report["n_images"],
                      "n_event_clusters": report["n_event_clusters"], "output_dir": str(args.output_dir.resolve())}))


if __name__ == "__main__":
    main()
