#!/usr/bin/env python3
"""Recompute aerial ablations, supplementary tables, and sensitivity results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from reproduce_statistics import DEFAULT, FULL, METHODS, SEED, BOOTSTRAP_REPLICATES, require


ROOT = Path(__file__).resolve().parent
MEASURES = ["pooled_iou_pct", "mean_iou_pct", "precision_pct", "recall_pct", "f1_pct", "empty_predictions"]


def summary(view):
    tp, fp, fn = (int(view[field].sum()) for field in ["tp", "fp", "fn"])
    return {"n_images": len(view), "pooled_iou_pct": 100 * tp / (tp + fp + fn),
            "mean_iou_pct": float(view.iou.mean() * 100), "precision_pct": 100 * tp / (tp + fp),
            "recall_pct": 100 * tp / (tp + fn), "f1_pct": 200 * tp / (2 * tp + fp + fn),
            "empty_predictions": int((view.tp + view.fp).eq(0).sum())}


def bootstrap(delta, events):
    table = pd.DataFrame({"delta": delta, "event": events})
    clusters = {key: part.delta.to_numpy() for key, part in table.groupby("event", sort=True)}
    keys = np.array(sorted(clusters))
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([clusters[key] for key in rng.choice(keys, len(keys), replace=True)]).mean() * 100
             for _ in range(BOOTSTRAP_REPLICATES)]
    return np.quantile(draws, [0.025, 0.975], method="linear")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=ROOT.parent / "archived_results" / "aifloodsense")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "aerial_supplementary")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    records = pd.read_csv(args.archive_root / "all470_per_image.csv", encoding="utf-8-sig")
    test = pd.read_csv(args.archive_root / "test94" / "per_image.csv", encoding="utf-8-sig")
    require(len(records) == 4700 and records.sample_id.nunique() == 470, "Expected 4700 records for 470 images.")
    require(len(test) == 940 and test.sample_id.nunique() == 94, "Expected 940 test records.")
    require(set(test["split"]) == {"test"}, "Unexpected split in test records.")
    views = {method: frame.set_index("sample_id").sort_index() for method, frame in test.groupby("method")}
    cases = [
        ("Threshold", DEFAULT, "water_T_c030", [24.98, 22.45, 66, 25, 3]),
        ("Semantics", "water_T_c030", "Text_OR_c030", [3.87, 4.32, 85, 7, 2]),
        ("Semantics", "flood_water_T_c030", "Text_OR_c030", [1.54, 1.17, 81, 10, 3]),
        ("Spatial processing", "Text_OR_c030", "Union_OR_c030", [3.55, 3.70, 82, 6, 6]),
        ("Water foreground retention", "water_B_c030", "water_U_c030", [3.04, 2.67, 82, 10, 2]),
        ("Flood-water foreground retention", "flood_water_B_c030", "flood_water_U_c030", [2.38, 2.30, 86, 7, 1]),
        ("Conditional recovery", "Union_OR_c030", FULL, [2.85, 2.45, 4, 90, 0]),
    ]
    ablations, ci_rows = [], []
    for component, before, after, expected in cases:
        first, second = views[before], views[after]
        require(first.index.equals(second.index), "Paired image sets differ.")
        earlier, later = summary(first), summary(second)
        pooled = later["pooled_iou_pct"] - earlier["pooled_iou_pct"]
        mean = float((second.iou - first.iou).mean() * 100)
        # Compare rational IoUs using integer counts to retain exact ties.
        first_den = first.tp + first.fp + first.fn
        second_den = second.tp + second.fp + second.fn
        cross = second.tp * first_den - first.tp * second_den
        improved, unchanged, decreased = int((cross > 0).sum()), int((cross == 0).sum()), int((cross < 0).sum())
        require([round(pooled, 2), round(mean, 2), improved, unchanged, decreased] == expected,
                f"Table 5 mismatch: {component} ({before} to {after}).")
        ablations.append({"component": component, "before": before, "after": after,
                          "pooled_iou_gain_pp": pooled, "mean_iou_gain_pp": mean,
                          "improved_images": improved, "unchanged_images": unchanged, "decreased_images": decreased})
        if component in ["Spatial processing", "Conditional recovery"]:
            lower, upper = bootstrap(second.iou - first.iou, second.event_key)
            expected_ci = [2.47, 5.42] if component == "Spatial processing" else [0.16, 4.98]
            require([round(lower, 2), round(upper, 2)] == expected_ci, f"Paired interval mismatch: {component}.")
            ci_rows.append({"comparison": component, "mean_gain_pp": mean, "ci95_lower_pp": lower,
                            "ci95_upper_pp": upper, "bootstrap_replicates": BOOTSTRAP_REPLICATES, "seed": SEED})
    pd.DataFrame(ablations).to_csv(args.output_dir / "aerial_table5_ablation.csv", index=False, float_format="%.12g")
    pd.DataFrame(ci_rows).to_csv(args.output_dir / "spatial_and_recovery_cluster_intervals.csv", index=False, float_format="%.12g")

    expected_all = [
        [61.58, 61.05, 99.15, 61.91, 76.22, 104], [75.98, 75.75, 98.51, 76.86, 86.35, 37],
        [79.56, 78.71, 98.54, 80.50, 88.61, 29], [80.72, 79.98, 98.22, 81.91, 89.33, 21],
        [82.44, 81.79, 97.43, 84.27, 90.37, 21], [84.08, 83.50, 97.40, 86.02, 91.35, 10],
    ]
    all_rows = []
    for method, expected in zip(METHODS, expected_all):
        view = records[records.method.eq(method)]
        require(len(view) == 470 and view.sample_id.is_unique, f"Incomplete full-set records for {method}.")
        result = summary(view)
        require([round(result[field], 2) for field in MEASURES] == expected, f"Table S3 mismatch for {method}.")
        all_rows.append({"method": method, **result})
    pd.DataFrame(all_rows).to_csv(args.output_dir / "aerial_tableS3_all470.csv", index=False, float_format="%.12g")

    union, full = views["Union_OR_c030"], views[FULL]
    empty_ids = union[union.predicted_pixels.eq(0)].index
    require(list(empty_ids) == ["aiflood_142", "aiflood_220", "aiflood_313", "aiflood_406", "aiflood_422", "aiflood_439"],
            "Recovery-trigger image identifiers differ.")
    recovery = full.loc[empty_ids]
    recovery_rows = []
    expected_recovery = [[70.08, 99.87, 70.14, 82.41], [82.84, 99.33, 83.31, 90.61],
                         [0, None, 0, 0], [13.22, 99.85, 13.22, 23.35], [0, None, 0, 0], [63.87, 75.44, 80.63, 77.95]]
    for (sample_id, row), expected in zip(recovery.iterrows(), expected_recovery):
        tp, fp, fn = int(row.tp), int(row.fp), int(row.fn)
        values = [100 * tp / (tp + fp + fn), 100 * tp / (tp + fp) if tp + fp else None,
                  100 * tp / (tp + fn), 200 * tp / (2 * tp + fp + fn)]
        require([round(value, 2) if value is not None else None for value in values] == expected,
                f"Table S4 mismatch: {sample_id}.")
        recovery_rows.append({"sample_id": sample_id, "prediction_nonempty": tp + fp > 0,
                              **dict(zip(["iou_pct", "precision_pct", "recall_pct", "f1_pct"], values))})
    pd.DataFrame(recovery_rows).to_csv(args.output_dir / "aerial_tableS4_recovery.csv", index=False, float_format="%.12g")

    default_mean = float(views[DEFAULT].pipeline_ms.mean())
    times = []
    expected_times = [[222.15, 221.44, 1.00], [223.10, 221.90, 1.00], [223.31, 222.64, 1.01],
                      [446.48, 444.85, 2.01], [552.58, 558.68, 2.49], [566.98, 560.19, 2.55]]
    for method, expected in zip(METHODS, expected_times):
        values = views[method].pipeline_ms
        mean, median = float(values.mean()), float(values.median())
        ratio = mean / default_mean
        require([round(mean, 2), round(median, 2), round(ratio, 2)] == expected, f"Table S5 mismatch: {method}.")
        times.append({"configuration_or_component": method, "n_images": 94,
                      "mean_ms": mean, "median_ms": median, "relative_to_default": ratio})
    extra = full.pipeline_ms - union.pipeline_ms
    selected = extra.loc[empty_ids]
    require([round(selected.mean(), 2), round(selected.median(), 2)] == [225.74, 222.31], "Recovery timing mismatch.")
    require(np.allclose(extra.drop(empty_ids), 0, rtol=0, atol=1e-9), "Nonzero recovery time on untriggered images.")
    times.append({"configuration_or_component": "Recovery on triggered images", "n_images": len(selected),
                  "mean_ms": selected.mean(), "median_ms": selected.median(), "relative_to_default": np.nan})
    pd.DataFrame(times).to_csv(args.output_dir / "aerial_tableS5_timing.csv", index=False, float_format="%.12g")

    reduced = summary(full.drop("aiflood_468"))
    require(round(reduced["pooled_iou_pct"], 4) == 78.1017, "Near-duplicate sensitivity result differs.")
    train = records[records.method.eq(FULL) & records["split"].eq("train")]
    require(len(train) == 376 and round(summary(train)["pooled_iou_pct"], 2) == 85.41, "Training-portion descriptive result differs.")
    test_events = set(full.event_key)
    train_events = set(train.event_key)
    require(len(test_events) == 68 and len(test_events & train_events) == 34 and len(test_events | train_events) == 230,
            "Event-group counts differ.")
    report = {"status": "passed", "table5_comparisons": len(ablations), "tableS3_configurations": len(all_rows),
              "tableS4_recovery_images": len(recovery_rows), "tableS5_rows": len(times),
              "sensitivity_excluded_image": "aiflood_468", "sensitivity_result": reduced,
              "all_image_mean_recovery_cost_ms": float(extra.mean()),
              "additional_recovery_cost_relative_to_regular_union_pct": float(extra.mean() / union.pipeline_ms.mean() * 100),
              "n_test_events": 68, "n_events_shared_between_train_and_test": 34, "n_all_events": 230,
              "limitations": ["Statistics were recomputed from archived outputs, not from fresh model inference.",
                              "Published supervised comparisons in Table 6 are literature results and are not rerun here."]}
    (args.output_dir / "verification_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "table5_comparisons": len(ablations),
                      "output_dir": str(args.output_dir.resolve())}))


if __name__ == "__main__":
    main()
