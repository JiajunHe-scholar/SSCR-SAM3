"""CPU software fixtures only: no fixture output is a scientific model result."""
import json
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_experiment as runner
from e14_io import binary, canonical_sha, load_samples
from e14_evaluation import counts, summarize, METHODS
import import_flood_data as importer


class FakeGeometry:
    def __init__(self, boxes=()):
        self.boxes = list(boxes); self.box_embeddings = np.zeros((len(boxes), 1, 4))
        self.point_embeddings = None; self.mask_embeddings = None
    def clone(self): return FakeGeometry(self.boxes)


class FakeTorch:
    bfloat16 = 'EXPLICIT_CPU_FIXTURE'
    def __init__(self):
        self.backends = SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)), cudnn=SimpleNamespace(allow_tf32=True, benchmark=True))
        self.cuda = SimpleNamespace(synchronize=lambda: None)
    def manual_seed(self, value): pass
    def inference_mode(self): return nullcontext()
    def autocast(self, *args, **kwargs): return nullcontext()


class FakeProcessor:
    def __init__(self, model, resolution, device, confidence_threshold):
        self.device = device; self.calls = []; self.encodes = []
    def set_confidence_threshold(self, threshold): assert threshold == 0.3
    def set_image(self, image):
        self.encodes.append(image.size)
        return {'original_height': image.height, 'original_width': image.width,
                'scenario': int(np.asarray(image)[0, 0, 0]), 'backbone_out': {'visual': object()}}
    def set_text_prompt(self, prompt, state):
        geometry = state.setdefault('geometric_prompt', FakeGeometry()); joint = bool(geometry.boxes)
        self.calls.append((prompt, joint, len(geometry.boxes), state['scenario']))
        state['backbone_out']['language_features'] = (prompt, object())
        mask = np.zeros((state['original_height'], state['original_width']), bool)
        if joint:
            for left, top, right, bottom in geometry.boxes:
                mask[top + 1:bottom - 1, left + 1:right - 1] = True
        elif state['scenario'] == 1:
            if prompt == 'water': mask[3:17, 5:19] = True
            else: mask[8:22, 22:36] = True
        state['fake_mask'] = mask
        return state


def fake_snapshot(state, torch, shape):
    assert state['fake_mask'].shape == shape
    return state['fake_mask'].copy(), {'num_instances': int(state['fake_mask'].any()), 'scores': [], 'boxes_xyxy_pixels': []}


def fake_refine(processor, state, boxes, torch, prompt):
    assert not state['geometric_prompt'].boxes
    state['geometric_prompt'] = FakeGeometry([box['xyxy'] for box in boxes])
    return processor.set_text_prompt(prompt, state)


class E14SoftwareIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='E14_EXPLICIT_SOFTWARE_FIXTURE_')
        self.root = Path(self.tmp.name); self.out = self.root / 'run'; self.specs = []
        for scenario in [1, 0]:
            sid = f'fixture_{scenario}'
            image = np.zeros((48, 80, 3), np.uint8); image[:, :, 0] = scenario
            im_path = self.root / (sid + '.png'); Image.fromarray(image).save(im_path)
            gt = np.zeros((48, 80), np.uint8)
            if scenario: gt[3:17, 5:19] = 255; gt[8:22, 22:36] = 255
            gt_path = self.root / (sid + '_gt.png'); Image.fromarray(gt).save(gt_path)
            self.specs.append(dict(id=sid, sample_id=sid, dataset_id='FIXTURE_POSITIVE' if scenario else 'FIXTURE_NEGATIVE',
                image_path=im_path.name, gt_path=gt_path.name, original_size=[80, 48], annotation_status='confirmed',
                source='EXPLICIT_CPU_SOFTWARE_FIXTURE'))
        self.manifest = self.root / 'samples_used.json'; self.manifest.write_text(json.dumps({'schema_version': 3, 'samples': self.specs}))
        self.processor = None
        def factory(*args, **kwargs): self.processor = FakeProcessor(*args, **kwargs); return self.processor
        self.runtime = lambda *_: (FakeTorch(), lambda **_: SimpleNamespace(eval=lambda: None), factory,
                                  Path('/EXPLICIT_UNUSED_CHECKPOINT'), {'runtime': 'EXPLICIT_CPU_SOFTWARE_TEST'})

    def tearDown(self): self.tmp.cleanup()

    def run_fake(self, *, resume=False, refiner=fake_refine):
        arguments = ['--project-root', str(self.root / 'unused_project'), '--samples', str(self.manifest), '--output', str(self.out)]
        if resume: arguments.append('--resume')
        with patch.object(runner, 'validate_runtime', self.runtime), patch.object(runner, 'snapshot_output', fake_snapshot), \
             patch.object(runner, 'refine_with_boxes', refiner), redirect_stdout(StringIO()):
            return runner.main(arguments)

    def test_complete_eight_masks_isolated_prompts_dataset_metrics(self):
        self.assertEqual(self.run_fake(), 0)
        records = json.loads((self.out / 'records.json').read_text()); meta = json.loads((self.out / 'run_metadata.json').read_text())
        self.assertEqual(len(records), 16); self.assertEqual(meta['image_encode_calls'], 4)
        self.assertEqual(meta['text_forward_calls'], 4); self.assertEqual(meta['joint_forward_calls'], 2)
        self.assertTrue(all(count == 0 for _, joint, count, _ in self.processor.calls if not joint))
        for sid in ['fixture_1', 'fixture_0']:
            group = {r['method']: r for r in records if r['sample_id'] == sid}
            masks = {method: binary(self.out / row['mask_path'], (48, 80)) for method, row in group.items()}
            for prompt in ['water', 'flood_water']:
                np.testing.assert_array_equal(masks[prompt + '_U'], masks[prompt + '_T'] | masks[prompt + '_B'])
                if sid == 'fixture_0':
                    self.assertEqual(group[prompt + '_B']['stage2_status'], 'skipped_empty_seed')
                    self.assertFalse(group[prompt + '_B']['stage2_model_executed'])
            np.testing.assert_array_equal(masks['Text_OR'], masks['water_T'] | masks['flood_water_T'])
            np.testing.assert_array_equal(masks['Union_OR'], masks['water_U'] | masks['flood_water_U'])
        summary = json.loads((self.out / 'metrics_summary.json').read_text())['datasets']
        self.assertEqual(set(summary), {'FIXTURE_POSITIVE', 'FIXTURE_NEGATIVE'})
        self.assertEqual(summary['FIXTURE_POSITIVE']['Union_OR']['positive_macro_iou'], 1.0)
        negative = summary['FIXTURE_NEGATIVE']['Union_OR']
        self.assertIsNone(negative['positive_macro_iou']); self.assertIsNone(negative['pooled_water_iou'])
        self.assertEqual(negative['negative_correct_empty_rate'], 1.0)
        self.assertEqual(negative['all_image_macro_iou_empty_equal_1'], 1.0)
        with zipfile.ZipFile(self.out.parent / (self.out.name + '_feedback.zip')) as z:
            self.assertIsNone(z.testzip()); self.assertIn('run/inputs/gt/fixture_1.png', z.namelist())
            self.assertIn('run/method_comparison.csv', z.namelist())

    def test_joint_failure_preserves_real_partial_no_fake_zero_then_resume(self):
        def fail_flood(processor, state, boxes, torch, prompt):
            if prompt == 'flood water': raise RuntimeError('EXPLICIT_CPU_INTERRUPTION_FIXTURE')
            return fake_refine(processor, state, boxes, torch, prompt)
        self.assertEqual(self.run_fake(refiner=fail_flood), 2)
        records = json.loads((self.out / 'records.json').read_text())
        self.assertEqual(len(records), 4)
        self.assertEqual({r['method'] for r in records}, {'water_T', 'water_B', 'water_U', 'flood_water_T'})
        self.assertFalse((self.out / 'masks_original/flood_water_B/fixture_1.png').exists())
        self.assertFalse(list((self.out / 'checkpoints').glob('*.json')))
        self.assertEqual(self.run_fake(resume=True), 0)
        meta = json.loads((self.out / 'run_metadata.json').read_text())
        self.assertEqual(meta['image_encode_calls'], 6); self.assertEqual(meta['text_forward_calls'], 6)
        self.assertEqual(meta['joint_forward_calls'], 3); self.assertEqual(meta['joint_forward_attempts'], 4)
        self.assertEqual(len(json.loads((self.out / 'records.json').read_text())), 16)
        self.assertEqual(len(meta['interrupted_inflight_calls']), 1)
        self.assertEqual(meta['run_status'], 'completed')
        self.assertNotIn('error', meta); self.assertNotIn('report_error', meta)
        self.assertFalse((self.out / 'error.txt').exists())
        recovery = meta['recovered_errors'][-1]
        self.assertIn('EXPLICIT_CPU_INTERRUPTION_FIXTURE', recovery['previous_messages']['error'])
        archived_trace = self.out / recovery['traceback_files']['error.txt']
        self.assertIn('EXPLICIT_CPU_INTERRUPTION_FIXTURE', archived_trace.read_text())

    def test_complete_resume_does_not_load_gpu_and_rejects_changed_mask(self):
        self.assertEqual(self.run_fake(), 0)
        arguments = ['--output', str(self.out), '--resume']
        with patch.object(runner, 'validate_runtime', side_effect=AssertionError('Completed resume must not load model')), redirect_stdout(StringIO()):
            self.assertEqual(runner.main(arguments), 0)
        meta = json.loads((self.out / 'run_metadata.json').read_text())
        self.assertEqual(meta['image_encode_calls'], 4)
        mask = self.out / 'masks_original/water_T/fixture_1.png'
        mask.write_bytes(mask.read_bytes() + b'EXPLICIT_CORRUPTION')
        with self.assertRaisesRegex(ValueError, 'missing or changed'):
            runner.main(arguments)

    def test_resume_retains_committed_first_image_when_second_image_fails(self):
        original = FakeProcessor.set_image
        def fail_on_negative(processor, image):
            if int(np.asarray(image)[0, 0, 0]) == 0:
                raise RuntimeError('EXPLICIT_SECOND_IMAGE_INTERRUPTION')
            return original(processor, image)
        with patch.object(FakeProcessor, 'set_image', fail_on_negative):
            self.assertEqual(self.run_fake(), 2)
        committed = self.out / 'checkpoints/fixture_1.json'
        saved = committed.read_bytes()
        self.assertEqual(self.run_fake(resume=True), 0)
        self.assertEqual(committed.read_bytes(), saved)
        metadata = json.loads((self.out / 'run_metadata.json').read_text())
        self.assertEqual(metadata['restored_complete_images'], 1)
        self.assertEqual(metadata['image_encode_calls'], 4)
        self.assertEqual(metadata['image_encode_attempts'], 5)
        self.assertEqual(metadata['text_forward_calls'], 4)
        self.assertEqual(len(json.loads((self.out / 'records.json').read_text())), 16)

    def test_changed_input_gt_or_incomplete_gt_fails_before_runtime(self):
        self.assertEqual(self.run_fake(), 0)
        gt = self.root / 'fixture_1_gt.png'; Image.fromarray(np.zeros((48, 80), np.uint8)).save(gt)
        with patch.object(runner, 'validate_runtime', side_effect=AssertionError('Must not load GPU')):
            with self.assertRaisesRegex(ValueError, 'differs'):
                runner.main(['--samples', str(self.manifest), '--output', str(self.out), '--resume'])
        invalid = dict(self.specs[0]); invalid.pop('gt_path')
        self.manifest.write_text(json.dumps({'samples': [invalid]}))
        with self.assertRaisesRegex(ValueError, 'missing gt_path'):
            load_samples(self.manifest)

    def test_all_empty_is_not_water_detection_score(self):
        zero = np.zeros((10, 10), bool); water = zero.copy(); water[1:3, 1:3] = True
        positive = counts(zero, water); negative = counts(zero, zero)
        result = summarize([positive, negative, negative, negative], 4)
        self.assertEqual(result['positive_macro_iou'], 0)
        self.assertEqual(result['pooled_water_iou'], 0)
        self.assertEqual(result['negative_correct_empty_rate'], 1)
        self.assertEqual(result['all_image_macro_iou_empty_equal_1'], 0.75)

    def test_actual_importer_manifest_flows_into_runner_with_both_gt_encodings(self):
        from io import BytesIO
        def encoded(array, fmt):
            stream = BytesIO(); Image.fromarray(array).save(stream, format=fmt); return stream.getvalue()
        water = np.zeros((48, 80), np.uint8); water[3:17, 5:19] = 1
        water[8:22, 22:36] = 1
        image = np.ones((48, 80, 3), np.uint8)
        archives = {}
        for key in ['deepflood', 'webcoos']:
            spec = importer.SPECS[key]; path = self.root / spec['archive']; archives[key] = path
            label = np.repeat(water[..., None], 3, axis=2) if key == 'deepflood' else water
            stem = 'Flood_1' if key == 'deepflood' else 'rosemontpeace2_20220930094000'
            with zipfile.ZipFile(path, 'w') as z:
                z.writestr(f"{spec['prefix']}/image/{stem}.jpg", encoded(image, 'JPEG'))
                z.writestr(f"{spec['prefix']}/mask/{stem}.png", encoded(label, 'PNG'))
        self.out.mkdir()
        with redirect_stdout(StringIO()):
            result = importer.prepare_import(self.out / 'inputs_prepared', **archives,
                strict_release=False, expected_counts={'deepflood': 1, 'webcoos': 1})
        self.manifest = Path(result['manifest'])
        source = load_samples(self.manifest)
        self.assertEqual(len(source), 2)
        self.assertTrue(all(s['gt_water_pixels'] == int(water.sum()) for s in source))
        self.assertEqual(self.run_fake(), 0)
        summary = json.loads((self.out / 'metrics_summary.json').read_text())['datasets']
        for dataset in ['hydroshare_deepflood_2024', 'hydroshare_webcoos_2024']:
            self.assertEqual(summary[dataset]['Union_OR']['positive_images'], 1)
            self.assertEqual(summary[dataset]['Union_OR']['positive_macro_iou'], 1.0)
        with zipfile.ZipFile(self.out.parent / (self.out.name + '_feedback.zip')) as z:
            self.assertFalse(any(n.startswith('run/inputs_prepared/inputs/images/') for n in z.namelist()))
            self.assertEqual(len([n for n in z.namelist() if n.startswith('run/preview_images/')]), 2)


if __name__ == '__main__': unittest.main(verbosity=2)
