#!/usr/bin/env python3
"""CPU control-flow and integrity tests. No SAM3 predictions or scientific results.

Fake masks are generated only in TemporaryDirectory fixtures and are explicitly
marked model_executed=False. The CLI has no fake-model option.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

import run_e20 as r


class FakeBackend:
    real_model_execution = False

    def __init__(self, shape=(32, 32), responses=None, refinements=None):
        self.shape = shape
        self.responses = responses or {}
        self.refinements = refinements or {}
        self.calls = []

    def text(self, image, prompt, threshold, official=False):
        key = (prompt, threshold, official)
        self.calls.append(('text', key))
        mask = self.responses.get(key, np.zeros(self.shape, dtype=bool)).copy()
        return mask, {'num_instances': int(mask.any())}, {'prompt': prompt}, {'total_ms': 1.0}

    def refine(self, state, prompt, boxes, shape):
        if state != {'prompt': prompt} or shape != self.shape:
            raise AssertionError('Prompt branches shared or mutated their state')
        self.calls.append(('refine', prompt, boxes))
        return self.refinements.get(prompt, np.zeros(shape, dtype=bool)).copy(), {}, {'total_ms': 2.0}


def rectangle(y0, y1, x0, x1, shape=(32, 32)):
    mask = np.zeros(shape, dtype=bool)
    mask[y0:y1, x0:x1] = True
    return mask


def make_manifest(folder):
    folder = Path(folder)
    rows = []
    for sid, split in (('train_a', 'train'), ('test_a', 'test'), ('train_b', 'train')):
        image = folder / (sid + '.jpg')
        label = folder / (sid + '_gt.png')
        Image.new('RGB', (32, 32), color=(120, 100, 90)).save(image)
        Image.fromarray(rectangle(2, 10, 2, 10).astype(np.uint8) * 255).save(label)
        rows.append({'sample_id': sid, 'split': split, 'image_path': image.name,
                     'gt_path': label.name, 'width': 32, 'height': 32})
    manifest = folder / 'all.csv'
    r.atomic_csv(manifest, rows, rows[0].keys())
    return manifest


class ControlFlowTests(unittest.TestCase):
    def test_independent_prompts_seed_keep_and_official_baseline(self):
        water = rectangle(2, 10, 2, 10)
        flood = rectangle(19, 28, 19, 28)
        extra_water = rectangle(12, 14, 12, 14)
        extra_flood = rectangle(29, 31, 29, 31)
        official = rectangle(0, 1, 0, 1)
        backend = FakeBackend(responses={('water', .5, True): official,
            ('water', .3, False): water, ('flood water', .3, False): flood},
            refinements={'water': extra_water, 'flood water': extra_flood})
        masks, event = r.run_methods(Image.new('RGB', (32, 32)), backend)
        np.testing.assert_array_equal(masks['Meta_water_c050_default'], official)
        np.testing.assert_array_equal(masks['Text_OR_c030'], water | flood)
        np.testing.assert_array_equal(masks['Union_OR_c030'], water | flood | extra_water | extra_flood)
        np.testing.assert_array_equal(masks['Full_c030_empty_water_c010'], masks['Union_OR_c030'])
        refines = [c for c in backend.calls if c[0] == 'refine']
        self.assertEqual(refines[0][2][0]['xyxy'], [2, 2, 10, 10])
        self.assertEqual(refines[1][2][0]['xyxy'], [19, 19, 28, 28])
        self.assertEqual(refines[0][2][0]['cxcywh'], [6/32, 6/32, 8/32, 8/32])
        self.assertFalse(event['fallback']['triggered'])
        self.assertFalse(event['real_model_prediction'])
        self.assertEqual(len(backend.calls), 5)

    def test_global_empty_triggers_exactly_one_lower_threshold_pass(self):
        recovered = rectangle(1, 4, 2, 7)
        backend = FakeBackend(responses={('water', .1, False): recovered})
        masks, event = r.run_methods(Image.new('RGB', (32, 32)), backend)
        self.assertEqual(backend.calls, [('text', ('water', .5, True)),
            ('text', ('water', .3, False)), ('text', ('flood water', .3, False)),
            ('text', ('water', .1, False))])
        self.assertTrue(event['fallback']['triggered'])
        self.assertTrue(event['fallback']['recovered_nonempty'])
        self.assertFalse(event['fallback']['gt_used_for_trigger'])
        np.testing.assert_array_equal(masks['Full_c030_empty_water_c010'], recovered)

    def test_tiny_seed_is_retained_without_box_or_empty_fallback(self):
        tiny = rectangle(1, 3, 1, 3)
        backend = FakeBackend(responses={('water', .3, False): tiny})
        masks, event = r.run_methods(Image.new('RGB', (32, 32)), backend)
        self.assertEqual(len(backend.calls), 3)
        self.assertFalse(event['fallback']['triggered'])
        self.assertEqual(event['branches']['water_B_c030']['stage2_status'], 'skipped_small_components')
        np.testing.assert_array_equal(masks['Full_c030_empty_water_c010'], tiny)

    def test_empty_fallback_may_remain_empty(self):
        masks, event = r.run_methods(Image.new('RGB', (32, 32)), FakeBackend())
        self.assertTrue(event['fallback']['triggered'])
        self.assertFalse(event['fallback']['recovered_nonempty'])
        self.assertFalse(masks['Full_c030_empty_water_c010'].any())


class IntegrityTests(unittest.TestCase):
    def test_confusion_counts_and_empty_convention(self):
        pred = np.array([[True, True], [False, False]])
        gt = np.array([[True, False], [True, False]])
        v = r.binary_metrics(pred, gt)
        self.assertEqual([v[k] for k in ('tp', 'fp', 'fn', 'tn')], [1, 1, 1, 1])
        self.assertEqual(v['iou'], 1/3)
        self.assertEqual(v['dice'], .5)
        self.assertEqual(r.binary_metrics(np.zeros_like(gt), gt)['iou'], 0)
        self.assertIsNone(r.binary_metrics(np.zeros_like(gt), np.zeros_like(gt))['iou'])

    def test_source_multiclass_masks_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix='e20_cpu_only_') as tmp:
            path = Path(tmp) / 'multiclass.png'
            Image.fromarray(np.array([[0, 85], [170, 255]], dtype=np.uint8)).save(path)
            with self.assertRaisesRegex(ValueError, 'multiclass'):
                r.read_binary(path)

    def test_subset_order_and_identity_stable_under_selection(self):
        with tempfile.TemporaryDirectory(prefix='e20_cpu_only_') as tmp:
            manifest = make_manifest(tmp)
            samples = r.load_manifest(manifest)
            identity = r.create_identity(samples)
            ids = Path(tmp) / 'smoke.csv'
            r.atomic_csv(ids, [{'sample_id': 'train_b'}], ['sample_id'])
            selected, stage = r.order_samples(r.select_samples(samples, 'all'), samples, ids)
            self.assertEqual([s['sample_id'] for s in selected], ['train_b', 'test_a', 'train_a'])
            self.assertEqual([stage[s['sample_id']] for s in selected],
                             ['smoke_train', 'official_test', 'train_extension'])
            self.assertEqual([s['sample_id'] for s in r.select_samples(samples, 'test')], ['test_a'])
            self.assertEqual([s['sample_id'] for s in r.select_samples(samples, 'smoke', ids)], ['train_b'])
            self.assertEqual(identity['signature'], r.create_identity(r.load_manifest(manifest))['signature'])
            limited, _ = r.order_samples(samples, samples, ids, 1)
            self.assertEqual(limited[0]['sample_id'], 'train_b')

    def test_official_test_ids_cannot_be_smoke_priority(self):
        with tempfile.TemporaryDirectory(prefix='e20_cpu_only_') as tmp:
            samples = r.load_manifest(make_manifest(tmp))
            ids = Path(tmp) / 'bad.csv'
            r.atomic_csv(ids, [{'sample_id': 'test_a'}], ['sample_id'])
            with self.assertRaisesRegex(ValueError, 'training'):
                r.order_samples(samples, samples, ids)

    def test_commits_mask_corruption_and_metrics_recalculation(self):
        with tempfile.TemporaryDirectory(prefix='e20_cpu_only_') as tmp:
            samples = r.load_manifest(make_manifest(tmp))
            identity = r.create_identity(samples)
            out = Path(tmp) / 'fixture_outputs_not_real'
            r.validate_output(out, identity, resume=False)
            masks, event = r.run_methods(Image.new('RGB', (32, 32)), FakeBackend())
            committed = r.commit_sample(out, samples[0], masks, event, identity)
            self.assertTrue(all(row['model_executed'] is False for row in committed['records']))
            complete = r.restore_commits(out, samples, identity)
            self.assertEqual(list(complete), ['train_a'])
            rows = r.export_records(out, samples, complete, recalculate=True)
            self.assertEqual(len(rows), 10)
            self.assertTrue(all(row['iou'] == 0 for row in rows))
            modified = out / committed['records'][0]['mask_path']
            modified.write_bytes(b'corrupted fixture')
            with self.assertRaisesRegex(ValueError, 'Changed or missing committed'):
                r.restore_commits(out, samples, identity)

    def test_changed_manifest_refuses_reuse_without_destroying_metrics(self):
        with tempfile.TemporaryDirectory(prefix='e20_cpu_only_') as tmp:
            samples = r.load_manifest(make_manifest(tmp))
            identity = r.create_identity(samples)
            out = Path(tmp) / 'fixture_outputs_not_real'
            r.validate_output(out, identity, resume=False)
            (out / 'per_image.csv').write_text('preserve this fixture', encoding='utf-8')
            changed = dict(identity, signature='different-dataset')
            with self.assertRaisesRegex(ValueError, 'identity differs'):
                r.validate_output(out, changed, resume=True)
            self.assertEqual((out / 'per_image.csv').read_text(), 'preserve this fixture')
            r.validate_output(out, identity, resume=True)
            with self.assertRaisesRegex(ValueError, '--resume'):
                r.validate_output(out, identity, resume=False)


if __name__ == '__main__':
    print('CPU SOFTWARE VERIFICATION ONLY: no SAM3 inference, no experiment metrics.', flush=True)
    unittest.main(verbosity=2)
