"""CPU-only synthetic checks. All artificial images/results stay in TemporaryDirectory."""
import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_e20.py"
SPEC = importlib.util.spec_from_file_location("e20_summary", SCRIPT)
S = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(S)


class SummaryChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="e20_SYNTHETIC_unit_")
        self.root = Path(self.temp.name)
        self.out = self.root / "synthetic_output"
        self.out.mkdir()
        self.rows = []
        self.predictions = []
        self.ids = ["aiflood_101", "aiflood_102", "aiflood_103", "aiflood_104", "aiflood_105", "aiflood_468", "aiflood_395"]
        for index, sid in enumerate(self.ids):
            gt = np.zeros((12, 16), dtype=np.uint8)
            gt[:, :4+index] = 255
            image = np.zeros((12, 16, 3), dtype=np.uint8)
            image[:] = [51+index*5, 92, 123]
            Image.fromarray(image).save(self.root / (sid+".png"))
            Image.fromarray(gt).save(self.root / (sid+"_gt.png"))
            meta = dict(sample_id=sid, split="test" if index < 6 else "train",
                        image_path=sid+".png", gt_path=sid+"_gt.png", country="Synthetic",
                        environment="Urban/Peri-urban" if index % 2 else "Rural",
                        sky="With Sky" if index % 4 < 2 else "No Sky",
                        continent="Synthetic", event_key="Synthetic_event_"+str(index//2))
            self.rows.append(meta)
            for mindex, method in enumerate(S.METHODS):
                mask = gt.copy()
                if method != S.FULL:
                    mask[:, max(1, (4+index)//2 + (method == S.UNION)):] = 0
                fallback = index == 5
                if fallback and method != S.FULL:
                    mask[:] = 0
                pred = mask.astype(bool)
                target = gt.astype(bool)
                tp = int((pred & target).sum())
                fp = int((pred & ~target).sum())
                fn = int((~pred & target).sum())
                tn = int((~pred & ~target).sum())
                name = sid+"_"+str(mindex)+".png"
                Image.fromarray(mask).save(self.out/name)
                self.predictions.append(dict(sample_id=sid, split=meta["split"], method=method,
                    tp=tp, fp=fp, fn=fn, tn=tn, gt_pixels=int(target.sum()), predicted_pixels=int(pred.sum()),
                    total_pixels=gt.size, iou="0.123456", mask_path=name, mask_sha256="", pipeline_ms=2.0,
                    fallback_triggered=method == S.FULL and fallback, fallback_recovered=method == S.FULL and fallback))
        self.manifest = self.root/"manifest.csv"
        S.write_csv(self.manifest, self.rows, self.rows[0].keys())

    def tearDown(self):
        self.temp.cleanup()

    def save_results(self, rows=None):
        rows = self.predictions if rows is None else rows
        S.write_csv(self.out/"per_image.csv", rows, self.predictions[0].keys())

    def test_awaiting_inference_has_no_fake_zero_scores(self):
        result = S.run(self.manifest, self.out)
        self.assertEqual(result["status"], "awaiting_inference")
        self.assertEqual(result["n_cases"], 0)
        table = S.read_csv(self.out/"main_table.csv")
        self.assertTrue(all(row["pooled_water_iou"] == "" for row in table))
        self.assertIn("awaiting inference", (self.out/"report.html").read_text(encoding="utf-8"))
        self.assertTrue(all(not r.get("ci95_low") for r in S.read_csv(self.out/"paired_summary.csv")))

    def test_complete_counts_pairs_figures_and_binary_display(self):
        self.save_results()
        result = S.run(self.manifest, self.out)
        lookup = {(r["scope"], r["method"]): r for r in result["main_table"]}
        full = lookup["test", S.FULL]
        self.assertEqual(full["status"], "complete")
        self.assertEqual(full["pooled_water_iou"], 1)
        self.assertEqual(full["fallback_triggered"], 1)
        self.assertEqual(lookup["test_no_cross_split_neardup93", S.FULL]["n_expected"], 5)
        baseline = [r for r in self.predictions if r["split"] == "test" and r["method"] == S.DEFAULT]
        expected = sum(r["tp"] for r in baseline)/sum(r["tp"]+r["fp"]+r["fn"] for r in baseline)
        self.assertAlmostEqual(lookup["test", S.DEFAULT]["pooled_water_iou"], expected)
        self.assertNotAlmostEqual(lookup["test", S.DEFAULT]["pooled_water_iou"], lookup["test", S.DEFAULT]["mean_image_water_iou"])
        pairs = S.read_csv(self.out/"paired_summary.csv")
        self.assertTrue(all(r["status"] == "complete" for r in pairs))
        self.assertTrue(all(r["bootstrap_replicates"] == "2000" for r in pairs))
        self.assertGreaterEqual(result["n_cases"], 4)
        page = (self.out/"report.html").read_text(encoding="utf-8")
        self.assertIn("data:image/png;base64,", page)
        case = S.read_csv(self.out/"case_selection.csv")[0]
        with Image.open(self.out/"figures"/case["figure_path"]) as opened:
            self.assertAlmostEqual(opened.info["dpi"][0], 150, places=1)

    def test_partial_pairs_get_no_confidence_interval(self):
        self.save_results([r for r in self.predictions if r["sample_id"] == self.ids[0]])
        result = S.run(self.manifest, self.out)
        self.assertTrue(all(r["status"] == "partial" for r in result["main_table"] if r["scope"] in {"test", "all"}))
        summaries = S.read_csv(self.out/"paired_summary.csv")
        self.assertTrue(all(r["ci95_low"] == "" for r in summaries))
        self.assertTrue(all(r["status"] == "incomplete_pairs" for r in summaries))

    def test_duplicate_and_invalid_count_rows_fail(self):
        self.save_results(self.predictions + [self.predictions[0]])
        with self.assertRaisesRegex(ValueError, "Duplicate prediction"):
            S.run(self.manifest, self.out)
        invalid = dict(self.predictions[0], total_pixels=2)
        self.save_results([invalid])
        with self.assertRaisesRegex(ValueError, "total pixel counts"):
            S.run(self.manifest, self.out)

    def test_nonempty_false_positive_is_not_true_recovery(self):
        rows = [dict(row) for row in self.predictions]
        target = next(row for row in rows if row["sample_id"] == "aiflood_468" and row["method"] == S.FULL)
        target.update(tp=0, fp=1, fn=target["gt_pixels"], tn=target["total_pixels"]-target["gt_pixels"]-1,
                      predicted_pixels=1)
        mask = np.zeros((12, 16), dtype=np.uint8)
        mask[0, 15] = 255
        Image.fromarray(mask).save(self.out/target["mask_path"])
        self.save_results(rows)
        result = S.run(self.manifest, self.out)
        fallback = S.read_csv(self.out/"fallback_cases.csv")[0]
        self.assertEqual(fallback["fallback_recovered_nonempty"], "True")
        self.assertEqual(fallback["true_positive_restored"], "False")
        self.assertEqual(fallback["fp_only_recovery"], "True")
        full = next(r for r in result["main_table"] if r["scope"] == "test" and r["method"] == S.FULL)
        self.assertEqual(full["fallback_true_positive_restored"], 0)

    def test_cluster_bootstrap_is_deterministic_and_uses_image_mean(self):
        a = S.cluster_bootstrap([0, 0, 1], ["A", "A", "B"])
        b = S.cluster_bootstrap([0, 0, 1], ["A", "A", "B"])
        self.assertEqual(a, b)
        self.assertAlmostEqual(a[0], 1/3)
        self.assertEqual(a[3], 2)
        self.assertLessEqual(a[1], a[0])
        self.assertGreaterEqual(a[2], a[0])

    def test_multiclass_mask_cannot_be_displayed_as_binary(self):
        bad = self.root/"multiclass.png"
        Image.fromarray(np.full((2, 2), 85, dtype=np.uint8)).save(bad)
        with self.assertRaisesRegex(ValueError, "binary 0/255"):
            S.binary_image(bad)
        metrics = S.metric_counts(0, 0, 0, 10)
        self.assertIsNone(metrics["iou"])
        self.assertIsNone(metrics["precision"])


if __name__ == "__main__":
    unittest.main()
