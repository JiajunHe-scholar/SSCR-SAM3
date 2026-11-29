"""Synthetic CPU software tests only; these are not SAM3 accuracy experiments.

The fixture uses 8x8 generated images and a fake processor. It deliberately
never imports Torch, loads weights, or uses a GPU. Real runtime entry points
are replaced only inside these tests, never in the production runner.
"""
from pathlib import Path
from collections import Counter
import contextlib
import hashlib
import io
import json
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE/'scripts'))
import e16_protocol as p
from e14_io import dump, save_mask, canonical_sha, input_identity
from roadwater_runtime import sha256_file


def generated_prediction(image, prompt, threshold):
    """Deliberately varied deterministic predictions, including true empties."""
    k = int(image.getpixel((0, 0))[0]) + 256*int(image.getpixel((0, 0))[1])
    m = np.zeros((image.height, image.width), dtype=bool)
    if prompt == 'water' and threshold == .1:
        if k % 17: m[1:5, 1:5] = True
    elif prompt == 'flood water' and threshold == .1:
        m[1:5, 2:6] = True
    elif prompt == 'water on ground':
        pass
    elif prompt == 'water-filled depression':
        m[:, :] = True  # An intentionally poor candidate must not alter controls.
    else:
        m[2:4, 2:4] = True
    return m


class FakeProcessor:
    calls = 0
    fail_at = None
    states = []

    def __init__(self, *args, **kwargs):
        self.threshold = kwargs['confidence_threshold']

    def set_image(self, image):
        state = {'image': image.copy(), 'fresh': True}
        self.states.append(state)
        return state

    def set_confidence_threshold(self, value): self.threshold = value

    def set_text_prompt(self, *, prompt, state):
        assert state['fresh'] is True and 'prompt' not in state
        state['fresh'] = False
        state['prompt'] = prompt
        state['threshold'] = self.threshold
        FakeProcessor.calls += 1
        if FakeProcessor.calls == FakeProcessor.fail_at:
            raise RuntimeError('synthetic CPU interruption at text forward')
        state['mask'] = generated_prediction(state['image'], prompt, self.threshold)
        return state


def fake_runtime(project, cfg):
    torch = types.SimpleNamespace(
        manual_seed=lambda seed: None,
        bfloat16='synthetic_bf16',
        inference_mode=contextlib.nullcontext,
        autocast=lambda *args, **kwargs: contextlib.nullcontext(),
        cuda=types.SimpleNamespace(synchronize=lambda: None),
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
            cudnn=types.SimpleNamespace(allow_tf32=False, benchmark=False)))
    model = types.SimpleNamespace(eval=lambda: None)
    return torch, lambda **kwargs: model, FakeProcessor, Path('SYNTHETIC_NO_WEIGHTS'), {
        'software_fixture': True, 'gpu': 'NOT USED: synthetic CPU tests'}


def fake_snapshot(output, torch, shape):
    return output['mask'].copy(), {
        'num_instances': int(output['mask'].any()), 'software_fixture': True}


def build_sources(root, cfg):
    """Create complete E14 and E15 schemas at actual protocol cardinalities."""
    baseline = root/'e14'
    cache = root/'e15'
    baseline.mkdir()
    cache.mkdir()
    bc = {k: cfg[k] for k in p.MODEL_KEYS}
    bc.update(experiment_id='P1_E14_FIXED_FLOOD_VALIDATION', confidence_threshold=.3)
    samples = []
    records = []
    e15samples = []
    e15records = []
    variants = [('water_c010', 'water', .1), ('flood_water_c010', 'flood water', .1),
                ('puddle_c030', 'puddle', .3), ('standing_water_c030', 'standing water', .3),
                ('water_on_ground_c030', 'water on ground', .3)]
    for ds, n, prefix in [(p.DEEP, 1040, 'deepflood'), (p.WEB, 35, 'webcoos')]:
        for k in range(1, n+1):
            sid = f'{prefix}_{k:04d}'
            a = np.zeros((8, 8, 3), dtype=np.uint8)
            a[:, :, 0] = k % 256
            a[:, :, 1] = k // 256
            a[:, :, 2] = int(ds == p.WEB)
            ip = baseline/'inputs/images'/f'{sid}.png'
            ip.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(a).save(ip)
            gt = np.zeros((8, 8), bool)
            gt[1:5, 1:5] = True
            gp = f'inputs/gt/{sid}.png'
            save_mask(baseline, gp, gt)
            s = dict(sample_id=sid, dataset_id=ds, image_path=str(ip),
                     gt_path=str(baseline/gp), original_size=[8, 8],
                     image_sha256=sha256_file(ip), gt_sha256=sha256_file(baseline/gp),
                     decoded_sha256=hashlib.sha256(str((8, 8)).encode()+a.tobytes()).hexdigest())
            samples.append(s)
            empty = (ds == p.DEEP and k <= 26) or (ds == p.WEB and k <= 11)
            water = np.zeros((8, 8), bool)
            flood = np.zeros((8, 8), bool)
            boxes = np.zeros((8, 8), bool)
            if not empty:
                water[1:4, 1:5] = True
                flood[2:5, 1:5] = True
                boxes[6, 6] = True
            mm = {'water_T': water, 'water_B': boxes, 'water_U': water|boxes,
                  'flood_water_T': flood, 'flood_water_B': boxes, 'flood_water_U': flood|boxes,
                  'Text_OR': water|flood, 'Union_OR': water|flood|boxes}
            ckrecords = []
            hashes = {}
            for method, mask in mm.items():
                rel = f'masks_original/{method}/{sid}.png'
                save_mask(baseline, rel, mask)
                r = dict(sample_id=sid, dataset_id=ds, method=method, status='ok',
                         mask_path=rel, predicted_pixels=int(mask.sum()))
                records.append(r)
                ckrecords.append(r)
                hashes[rel] = sha256_file(baseline/rel)
            dump(baseline/f'checkpoints/{sid}.json', dict(sample_id=sid, complete=True,
                  records=ckrecords, file_sha256=hashes))
            e15samples.append(dict(s))
            if ds == p.WEB or empty:
                image = Image.fromarray(a)
                for vid, text, threshold in variants:
                    mask = generated_prediction(image, text, threshold)
                    rel = f'predictions/{vid}/{sid}.png'
                    save_mask(cache, rel, mask)
                    inst = f'instances/{vid}/{sid}.json'
                    dump(cache/inst, dict(num_instances=int(mask.any()), software_fixture=True))
                    r = dict(sample_id=sid, dataset_id=ds, variant_id=vid, prompt=text,
                             confidence_threshold=threshold, pixel_threshold=.5, status='ok',
                             mask_path=rel, predicted_pixels=int(mask.sum()), original_size=[8, 8],
                             output_kind='real_text_prediction', image_encode_ms=0,
                             text_forward_ms=0, stage2_model_executed=False,
                             software_fixture=True)
                    e15records.append(r)
                    dump(cache/f'checkpoints/{vid}/{sid}.json', dict(sample_id=sid,
                        variant_id=vid, complete=True, record=r,
                        file_sha256={rel:sha256_file(cache/rel),inst:sha256_file(cache/inst)}))
    dump(baseline/'samples_used.json', dict(samples=samples))
    dump(baseline/'records.json', records)
    dump(baseline/'config_used.json', bc)
    bi = dict(config_sha256=canonical_sha(bc), inputs_sha256=canonical_sha(input_identity(samples)),
              scripts_sha256=dict(p.SHARED_CODE))
    dump(baseline/'run_metadata.json', dict(experiment_id='P1_E14_FIXED_FLOOD_VALIDATION',
        run_status='completed', completed_images=1075, saved_mask_records=8600,
        identity=bi, software_fixture=True))
    ec = {k: cfg[k] for k in p.MODEL_KEYS}
    ec.update(experiment_id='P1_E15_SEED_DIAGNOSTIC',
              variants=[dict(id=i,prompt=t,confidence_threshold=c) for i,t,c in variants])
    dump(cache/'config_used.json', ec)
    dump(cache/'samples_used.json', dict(samples=e15samples))
    dump(cache/'records.json', e15records)
    dump(cache/'run_metadata.json', dict(experiment_id='P1_E15_SEED_DIAGNOSTIC',
        run_status='completed', saved_prediction_masks=305, model_executed=True,
        identity=dict(config_sha256=canonical_sha(ec), scripts_sha256=dict(p.SHARED_CODE), baseline=bi),
        software_fixture=True))
    return baseline, cache


class E16ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='e16_CPU_synthetic_')
        cls.root = Path(cls.tmp.name)
        cls.cfg = p.read(BUNDLE/'configs/experiment.json')
        cls.baseline, cls.cache = build_sources(cls.root, cls.cfg)
        cls.samples, cls.evidence, cls.bi = p.load_baseline(cls.baseline, cls.cfg)

    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_selection_fixed_hash_and_no_GT_dependence(self):
        authors = p.author_ids()
        dev = p.select_development(self.samples, authors)
        remaining = {s['sample_id'] for s in self.samples}-set(authors)
        expected = sorted(remaining, key=lambda sid:(hashlib.sha256(('20261115'+sid).encode()).hexdigest(),sid))[:120]
        self.assertEqual(dev, expected)
        self.assertEqual(len(set(dev)), 120)
        self.assertEqual(len(remaining), 832)
        self.assertFalse(set(dev)&set(authors))
        changed = [dict(s, gt_water_pixels=999999, arbitrary_IoU=1.0) for s in reversed(self.samples)]
        self.assertEqual(dev, p.select_development(changed, authors))
        jobs = p.expected_jobs(self.samples, dev)
        self.assertEqual(len(jobs), 4000)
        self.assertEqual(len({(j['sample_id'],j['variant_id']) for j in jobs}), 4000)
        self.assertEqual(Counter(j['confidence_threshold'] for j in jobs), {.1:2080,.3:1920})
        self.assertTrue(all(j['confidence_threshold']==.1 for j in jobs[:2080]))
        self.assertTrue(all(j['confidence_threshold']==.3 for j in jobs[2080:]))
        self.assertTrue(all(j['sample_id'].startswith('deepflood_') for j in jobs))
        self.assertEqual(len({j['sample_id'] for j in jobs if j['confidence_threshold']==.3}), 120)

    def test_strict_E15_cache_exact_52_and_tamper_rejection(self):
        cached, identity = p.load_e15_cache(self.cache, self.cfg, self.samples, self.evidence, self.bi)
        self.assertEqual(len(cached), 52)
        self.assertEqual({x['sample_id'] for x in cached}, {f'deepflood_{i:04d}' for i in range(1,27)})
        self.assertEqual(Counter(x['variant_id'] for x in cached), {'water_c010':26,'flood_water_c010':26})
        target = Path(cached[0]['mask_source'])
        original = target.read_bytes()
        try:
            target.write_bytes(b'synthetic deliberate cache corruption')
            with self.assertRaisesRegex(ValueError,'E15 cache hash changed'):
                p.load_e15_cache(self.cache, self.cfg, self.samples, self.evidence, self.bi)
        finally: target.write_bytes(original)

    def test_E14_original_and_mask_tamper_rejected(self):
        for target, message in [
            (self.baseline/'masks_original/Union_OR/deepflood_0001.png','E14 mask hash changed'),
            (Path(self.samples[0]['image_path']),'E14 original input changed')]:
            original = target.read_bytes()
            try:
                target.write_bytes(b'synthetic deliberate source corruption')
                with self.assertRaisesRegex(ValueError,message): p.load_baseline(self.baseline,self.cfg)
            finally: target.write_bytes(original)

    def test_original_input_manifest_and_E15_source_binding(self):
        target=self.baseline/'run_metadata.json';original=target.read_bytes()
        try:
            altered=p.read(target);altered['identity']['inputs_sha256']='0'*64;dump(target,altered)
            with self.assertRaisesRegex(ValueError,'input manifest identity changed'):
                p.load_baseline(self.baseline,self.cfg)
        finally:target.write_bytes(original)
        target=self.cache/'run_metadata.json';original=target.read_bytes()
        try:
            altered=p.read(target);altered['identity']['baseline']['inputs_sha256']='0'*64;dump(target,altered)
            with self.assertRaises(ValueError):
                p.load_e15_cache(self.cache,self.cfg,self.samples,self.evidence,self.bi)
        finally:target.write_bytes(original)

    def test_prompt_bank_fixed_and_candidates_inactive(self):
        bank=p.read(BUNDLE/'configs/prompt_bank.json')
        p.validate_config(self.cfg,bank)
        self.assertEqual(len(bank['prompts']),18)
        self.assertEqual(Counter(x['level'] for x in bank['prompts']),{1:1,2:7,3:10})
        changed=json.loads(json.dumps(bank));changed['prompts'][2]['deployment_status']='deployed'
        with self.assertRaisesRegex(ValueError,'remain inactive'):p.validate_config(self.cfg,changed)

    def test_metrics_known_counts_and_empty_predictions(self):
        import e16_evaluation as ev
        gt=np.array([[1,1,0],[1,0,0]],dtype=bool)
        pred=np.array([[1,0,1],[0,0,0]],dtype=bool)
        r=ev.metric('synthetic','fixture','fixed',gt,pred,'unused','synthetic')
        self.assertEqual(tuple(r[k] for k in ['tp','fp','fn','tn']),(1,1,2,2))
        self.assertEqual(r['iou'],.25)
        self.assertEqual(r['dice'],.4)
        empty=np.zeros_like(gt)
        miss=ev.metric('positive_empty','fixture','fixed',gt,empty,'unused','synthetic')
        negative=ev.metric('negative_empty','fixture','fixed',empty,empty,'unused','synthetic')
        self.assertEqual(miss['iou'],0.0)
        self.assertIsNone(negative['iou'])
        summary=ev.aggregate([r,miss,negative])
        self.assertEqual(summary['images'],3)
        self.assertEqual(summary['positive_images'],2)
        self.assertEqual(summary['positive_macro_iou'],.125)
        self.assertEqual(summary['positive_empty'],1)
        self.assertEqual(summary['negative_images'],1)
        self.assertEqual(summary['negative_false_positive_images'],0)

    def test_full_run_interruption_resume_metrics_and_report_only(self):
        import run_e16 as e
        out=self.root/'e16_complete_after_interruption'
        argv=['--baseline',str(self.baseline),'--cache-e15',str(self.cache),'--output',str(out)]
        FakeProcessor.calls=0;FakeProcessor.fail_at=3;FakeProcessor.states=[]

        def run(*extra):
            with patch.object(e,'validate_runtime',fake_runtime),patch.object(e,'snapshot_output',fake_snapshot):
                with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                    return e.main(argv+list(extra))

        self.assertEqual(run(),2)
        first=p.read(out/'run_metadata.json')
        self.assertEqual(first['text_forward_calls'],2)
        self.assertEqual(first['text_forward_attempts'],3)
        self.assertEqual(first['saved_prediction_masks'],54)
        self.assertEqual(first['reused_E15_prediction_masks'],52)
        self.assertFalse((out/'metrics_summary.json').exists())
        partial_records=p.read(out/'records.json')
        committed_hashes={r['mask_path']:sha256_file(out/r['mask_path']) for r in partial_records}
        FakeProcessor.fail_at=None
        self.assertEqual(run('--resume'),0)
        meta=p.read(out/'run_metadata.json')
        self.assertEqual(meta['run_status'],'completed')
        self.assertEqual(meta['text_forward_calls'],3948)
        self.assertEqual(meta['text_forward_attempts'],3949)
        self.assertEqual(meta['image_encode_calls'],3949)
        self.assertEqual(meta['saved_prediction_masks'],4000)
        self.assertEqual(meta['reused_E15_prediction_masks'],52)
        self.assertEqual(meta['cached_E14_mask_files'],4160)
        self.assertEqual(FakeProcessor.calls,3949)
        self.assertEqual(len(FakeProcessor.states),3949)
        self.assertEqual(len({id(s) for s in FakeProcessor.states}),3949)
        self.assertTrue(all(sha256_file(out/rel)==h for rel,h in committed_hashes.items()))
        self.assertTrue(all('prompt' in s and not s['fresh'] for s in FakeProcessor.states))
        self.assertEqual({s['threshold'] for s in FakeProcessor.states},{.1,.3})

        allrows=p.read(out/'metrics_per_image.json')
        self.assertEqual(len(allrows),13104)
        summaries=p.read(out/'metrics_summary.json')['scopes']
        expected={'Deepflood_full1040':(1040,8),'Deepflood_author208_original_GT':(208,8),
                  'Deepflood_dev120_fixed_controls':(120,8),'Deepflood_dev120_prompt_screen':(120,18)}
        for scope,(n,k) in expected.items():
            self.assertEqual(len(summaries[scope]),k)
            self.assertTrue(all(v['images']==n for v in summaries[scope].values()))
        full={(r['sample_id'],r['method']):r for r in allrows if r['scope']=='Deepflood_full1040'}
        for sid in [s['sample_id'] for s in self.samples]:
            fallback=full[(sid,'Union_OR_c030_empty_fallback_water_c010')]
            ref='water_c010' if int(sid[-4:])<=26 else 'Union_OR_c030'
            for key in ['tp','fp','fn','tn','iou','dice']:
                self.assertEqual(fallback[key],full[(sid,ref)][key])
        for row in allrows:
            if row['scope'] in ['Deepflood_author208_original_GT','Deepflood_dev120_fixed_controls']:
                ref=full[(row['sample_id'],row['method'])]
                self.assertEqual(tuple(row[k] for k in ['tp','fp','fn','tn','iou']),
                                 tuple(ref[k] for k in ['tp','fp','fn','tn','iou']))
        self.assertEqual(summaries['Deepflood_dev120_prompt_screen']['water_on_ground_c030']['positive_empty'],120)
        self.assertTrue(all('depression' not in r['method'] for r in allrows if r['scope']=='Deepflood_full1040'))
        deployed=p.read(out/'prompt_bank_results.json')['prompts']
        self.assertTrue(all(x['deployment_status']=='inactive_candidate' for x in deployed[2:]))

        # Report-only must do zero additional model work; all model loading is forbidden here.
        before=meta['text_forward_calls']
        with patch.object(e,'validate_runtime',side_effect=AssertionError('No GPU allowed for report-only')):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(e.main(argv+['--resume','--evaluate-only']),0)
        self.assertEqual(p.read(out/'run_metadata.json')['text_forward_calls'],before)
        self.assertTrue((out/'report.html').is_file())
        self.assertTrue(out.with_name(out.name+'_feedback.zip').is_file())

        # Committed empty predictions and populated predictions both have checked output hashes.
        record=p.read(out/'records.json')[0]
        target=out/record['mask_path'];saved=target.read_bytes()
        try:
            target.write_bytes(b'synthetic deliberate committed-output corruption')
            with self.assertRaises(ValueError):run('--resume')
        finally:target.write_bytes(saved)


if __name__ == '__main__': unittest.main(verbosity=2)
