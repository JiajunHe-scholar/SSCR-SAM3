#!/usr/bin/env python3
"""E20: fixed SAM3 pipeline on AIFloodSense. No installation or weight download.

All inference uses RGB inputs only. Ground-truth labels are read exclusively
for evaluation. Per-image atomic commits permit crash-safe resume. The complete
manifest and fixed method identity remain constant across smoke/test/all passes.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import traceback
import zipfile
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

from abcd_geometry import extract_component_boxes
from abcd_sam3_adapter import refine_with_boxes, snapshot_output
from roadwater_geometry import clone_text_state


PROJECT = Path.cwd()
PINNED_COMMIT = 'f92a5efc4001ebfe9d050d43e61f6fb10e02d73c'
PINNED_CHECKPOINT_BYTES = 3450062241
PINNED_CHECKPOINT_SHA256 = '9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e'
MAIN_METHODS = (
    'Meta_water_c050_default', 'water_T_c030', 'flood_water_T_c030',
    'Text_OR_c030', 'Union_OR_c030', 'Full_c030_empty_water_c010',
)
BRANCH_METHODS = ('water_B_c030', 'water_U_c030', 'flood_water_B_c030', 'flood_water_U_c030')
METHODS = MAIN_METHODS + BRANCH_METHODS
FIXED_CONFIG = {
    'experiment': 'E20_AIFloodSense_V1', 'model': 'SAM3',
    'implementation_revision': 'FIX1_explicit_cuda_model_placement',
    'sam3_commit': PINNED_COMMIT, 'checkpoint_sha256': PINNED_CHECKPOINT_SHA256,
    'resolution': 1008, 'precision': 'bfloat16', 'seed': 20261112,
    'text_prompts': ['water', 'flood water'], 'confidence_threshold': 0.3,
    'official_default_prompt': 'water', 'official_default_confidence': 0.5,
    'official_default_argument_omitted': True, 'max_boxes_per_prompt': 5,
    'min_area_px': 64, 'min_area_fraction': 0.0001, 'connectivity': 8,
    'padding_fraction': 0.0, 'seed_keep': True,
    'fallback_trigger': 'dual_prompt_seed_keep_union_is_empty',
    'fallback_prompt': 'water', 'fallback_confidence': 0.1,
    'view': 'original_rgb_full_image', 'compile': False,
    'label_decoding': 'prepared binary GT only; source Flood=255, Sky=170, Building=85, Background=0',
    'score_definition': 'official class sigmoid multiplied by presence sigmoid, no additional score filter',
    'empty_empty_iou': None, 'empty_empty_dice': None,
    'methods': list(METHODS), 'image_features_shared_between_prompt_branches': False,
}
SCENE_KEYS = ('environment', 'sky', 'continent', 'country', 'year', 'flood_name', 'event_key')
PER_IMAGE_FIELDS = (
    'sample_id', 'split', 'method', 'tp', 'fp', 'fn', 'tn', 'gt_pixels',
    'predicted_pixels', 'total_pixels', 'iou', 'dice', 'precision', 'recall',
    'mask_path', 'mask_sha256', 'pipeline_ms', 'n_boxes', 'fallback_triggered',
    'fallback_recovered', *SCENE_KEYS, 'image_path', 'gt_path',
    'image_sha256', 'gt_sha256', 'model_executed',
)


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha256_file(path, announce=False):
    h = hashlib.sha256()
    total = 0
    last_report = time.monotonic()
    size = Path(path).stat().st_size
    with Path(path).open('rb') as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b''):
            h.update(block)
            total += len(block)
            if announce and time.monotonic() - last_report > 10:
                print(f'Checkpoint fingerprint: {total / 1024**3:.2f}/{size / 1024**3:.2f} GiB', flush=True)
                last_report = time.monotonic()
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def atomic_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    with tmp.open('w', encoding='utf-8-sig', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def log_event(out, message, **fields):
    event = {'at': now(), 'message': message, **fields}
    with (Path(out) / 'progress.log').open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
    print(message, flush=True)


@contextlib.contextmanager
def heartbeat(label):
    """Only progress text; does not alter model execution or wait after completion."""
    stop = threading.Event()
    started = time.monotonic()
    def report():
        while not stop.wait(20):
            print(f'  {label}: still running ({time.monotonic()-started:.0f}s)', flush=True)
    worker = threading.Thread(target=report, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=0.2)


def read_binary(path, shape=None):
    with Image.open(path) as im:
        arr = np.asarray(im)
    if arr.ndim != 2 or not np.isin(arr, (0, 1, 255)).all():
        raise ValueError(f'Expected prepared binary 0/1/255 mask, not multiclass: {path}')
    if shape is not None and tuple(arr.shape) != tuple(shape):
        raise ValueError(f'Mask shape mismatch: {path}: {arr.shape} != {shape}')
    return arr != 0


def binary_metrics(pred, gt):
    pred, gt = np.asarray(pred), np.asarray(gt)
    if pred.dtype != np.bool_ or gt.dtype != np.bool_ or pred.ndim != 2 or pred.shape != gt.shape:
        raise ValueError('Metrics require matching two-dimensional boolean arrays')
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    tn = int(pred.size - tp - fp - fn)
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'gt_pixels': tp + fn, 'predicted_pixels': tp + fp, 'total_pixels': int(pred.size),
            'iou': tp / (tp + fp + fn) if tp + fp + fn else None,
            'dice': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
            'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None}


def save_mask(path, mask):
    arr = np.asarray(mask)
    if arr.dtype != np.bool_ or arr.ndim != 2:
        raise ValueError('Only bool HxW predictions may be saved')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    Image.fromarray(arr.astype(np.uint8) * 255).save(tmp, format='PNG', optimize=True)
    os.replace(tmp, path)
    return sha256_file(path)


def load_manifest(path):
    path = Path(path).resolve()
    with path.open(encoding='utf-8-sig', newline='') as fh:
        source = list(csv.DictReader(fh))
    if not source:
        raise ValueError('Manifest contains no samples')
    samples, seen = [], set()
    for raw in source:
        s = dict(raw)
        sid = s.get('sample_id', '')
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', sid) or sid in seen:
            raise ValueError(f'Unsafe or duplicate sample ID: {sid!r}')
        seen.add(sid)
        if s.get('split') not in ('train', 'test'):
            raise ValueError(f'Invalid official split for {sid}')
        for key in ('image_path', 'gt_path'):
            p = Path(s.get(key, ''))
            p = (path.parent / p).resolve() if not p.is_absolute() else p.resolve()
            if not p.is_file():
                raise FileNotFoundError(f'{sid}: {key} missing: {p}')
            s[key] = str(p)
        with Image.open(s['image_path']) as image:
            width, height = image.size
        if s.get('width') and int(s['width']) != width or s.get('height') and int(s['height']) != height:
            raise ValueError(f'Image dimensions disagree with manifest for {sid}')
        s.update(width=width, height=height)
        gt = read_binary(s['gt_path'], (height, width))
        s['gt_pixels'] = int(gt.sum())
        s['total_pixels'] = int(gt.size)
        s['image_sha256'] = sha256_file(s['image_path'])
        s['gt_sha256'] = sha256_file(s['gt_path'])
        s['gt_binary_sha256'] = hashlib.sha256(gt.astype(np.uint8).tobytes()).hexdigest()
        for key in SCENE_KEYS:
            s.setdefault(key, '')
        samples.append(s)
    return samples


def read_sample_ids(path):
    p = Path(path)
    if p.suffix.lower() == '.csv':
        with p.open(encoding='utf-8-sig', newline='') as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames or 'sample_id' not in reader.fieldnames:
                raise ValueError('Selection CSV must have a sample_id column')
            ids = [r['sample_id'].strip() for r in reader]
    else:
        ids = [x.strip() for x in p.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Empty or duplicate IDs in sample selection')
    return ids


def select_samples(samples, subset='test', sample_ids=None, limit=None):
    selected = list(samples)
    if subset == 'test':
        selected = [s for s in selected if s['split'] == 'test']
    elif subset == 'smoke':
        selected = [s for s in selected if s['split'] == 'train']
    elif subset != 'all':
        raise ValueError('Unknown subset')
    if sample_ids:
        ids = read_sample_ids(sample_ids)
        wanted = set(ids)
        available = {s['sample_id'] for s in selected}
        if wanted - available:
            raise ValueError(f'Selected IDs outside requested subset: {sorted(wanted - available)}')
        selected = [s for s in selected if s['sample_id'] in wanted]
    elif subset == 'smoke':
        selected = sorted(selected, key=lambda s: s['sample_id'])[:24]
    if limit is not None:
        if limit < 1:
            raise ValueError('--limit must be positive')
        selected = selected[:limit]
    if not selected:
        raise ValueError('Selected subset is empty')
    return selected


def order_samples(selected, full_samples, smoke_first=None, limit=None):
    """Order smoke train IDs, official test, remaining train without dropping IDs."""
    ordered = list(selected)
    smoke_ids = []
    if smoke_first:
        smoke_ids = read_sample_ids(smoke_first)
        train_ids = {s['sample_id'] for s in full_samples if s['split'] == 'train'}
        if set(smoke_ids) - train_ids:
            raise ValueError('--smoke-first must contain only official training sample IDs')
        rank = {sid: i for i, sid in enumerate(smoke_ids)}
        ordered = sorted(ordered, key=lambda s: (
            0 if s['sample_id'] in rank else 1 if s['split'] == 'test' else 2,
            rank.get(s['sample_id'], 0)))
    if limit is not None:
        if limit < 1:
            raise ValueError('--limit must be positive')
        ordered = ordered[:limit]
    stages = {s['sample_id']: (
        'smoke_train' if s['sample_id'] in set(smoke_ids) else
        'official_test' if s['split'] == 'test' else 'train_extension') for s in ordered}
    return ordered, stages


def inference_code_hashes():
    folder = Path(__file__).resolve().parent
    return {name: sha256_file(folder / name) for name in
            ('run_e20.py', 'abcd_geometry.py', 'abcd_sam3_adapter.py', 'roadwater_geometry.py')}


def create_identity(samples):
    inventory = [{k: s[k] for k in ('sample_id', 'split', 'width', 'height',
                  'image_sha256', 'gt_sha256', 'gt_binary_sha256', *SCENE_KEYS)} for s in samples]
    inventory.sort(key=lambda s: s['sample_id'])
    content = {'schema': 1, 'config': FIXED_CONFIG,
               'dataset_inventory': inventory, 'inference_code_sha256': inference_code_hashes()}
    return {'signature': canonical_hash(content), **content}


def validate_output(out, identity, resume, evaluate_only=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    identity_path = out / 'run_identity.json'
    if identity_path.exists():
        prior = load_json(identity_path)
        if prior.get('signature') != identity['signature']:
            raise ValueError('Run identity differs: data, algorithm or inference code changed. Use a new output directory.')
        if not resume and not evaluate_only:
            raise ValueError('Output already belongs to a run. Add --resume to continue the identical experiment.')
    else:
        if evaluate_only:
            raise ValueError('Evaluation needs an existing run_identity.json')
        if any(out.glob('checkpoints/*.json')) or (out / 'masks').exists():
            raise ValueError('Predictions exist without a run identity; refusing to reuse them')
        atomic_json(identity_path, identity)
        atomic_json(out / 'config_used.json', FIXED_CONFIG)


def restore_commits(out, samples, identity):
    lookup = {s['sample_id']: s for s in samples}
    completed = {}
    for p in sorted((Path(out) / 'checkpoints').glob('*.json')):
        d = load_json(p)
        sid = d.get('sample_id')
        if sid not in lookup or sid in completed or d.get('complete') is not True:
            raise ValueError(f'Invalid checkpoint: {p}')
        if d.get('run_signature') != identity['signature']:
            raise ValueError(f'Checkpoint identity mismatch: {sid}')
        records = d.get('records', [])
        if len(records) != len(METHODS) or {r['method'] for r in records} != set(METHODS):
            raise ValueError(f'Incomplete methods in checkpoint: {sid}')
        for row in records:
            rel = Path(row['mask_path'])
            if rel.is_absolute() or '..' in rel.parts:
                raise ValueError('Unsafe mask path in checkpoint')
            path = Path(out) / rel
            if not path.is_file() or sha256_file(path) != row['mask_sha256']:
                raise ValueError(f'Changed or missing committed prediction: {path}')
        ep = Path(out) / 'events' / f'{sid}.json'
        if not ep.is_file() or sha256_file(ep) != d.get('event_sha256'):
            raise ValueError(f'Changed or missing event record for {sid}')
        completed[sid] = d
    return completed


def place_and_check_model(model, torch_module, device):
    """Move parameters/buffers to the selected GPU without changing weight dtype.

    The pinned image builder moves only for the literal device='cuda'.  A
    processor accepting 'cuda:0' does not make that builder accept it.  Keep an
    explicit placement and verify registered tensors before any image forward.
    FP32 model weights remain FP32; existing CUDA bfloat16 autocast is unchanged.
    """
    target = torch_module.device(device)
    if target.type != 'cuda' or target.index is None:
        raise ValueError('Model placement requires an explicit CUDA device index')
    model = model.to(device=target)
    model.eval()
    devices, dtypes = Counter(), Counter()
    parameters = buffers = 0
    mismatches = []
    for kind, items in (('parameter', model.named_parameters()),
                        ('buffer', model.named_buffers())):
        for name, value in items:
            if kind == 'parameter':
                parameters += 1
            else:
                buffers += 1
            devices[str(value.device)] += 1
            dtypes[str(value.dtype)] += 1
            if value.device != target:
                mismatches.append(f'{kind}:{name}={value.device}')
    if not parameters:
        raise RuntimeError('Loaded model contains no registered parameters')
    if mismatches:
        raise RuntimeError('Model device placement failed before inference: ' + '; '.join(mismatches[:12]))
    return model, {'target_device': str(target), 'parameters_checked': parameters,
                   'buffers_checked': buffers, 'tensor_devices': dict(devices),
                   'tensor_dtypes': dict(dtypes), 'all_registered_tensors_on_target': True,
                   'weight_dtype_cast_requested': False}


class RealSam3Backend:
    """Thin real-model backend; intentionally no automatic downloads or fallback mocks."""

    def __init__(self, repo, checkpoint, device, out):
        device = 'cuda:0' if device == 'cuda' else device
        self.repo = Path(repo).resolve()
        self.checkpoint = Path(checkpoint).resolve()
        self.device = device
        self.out = Path(out)
        if not device.startswith('cuda'):
            raise RuntimeError('This locked E20 protocol requires CUDA+bfloat16; CPU mode is not substituted.')
        if not self.repo.is_dir() or not self.checkpoint.is_file():
            raise FileNotFoundError('Existing SAM3 repository or checkpoint is missing; no installation was attempted.')
        actual = subprocess.check_output(['git', '-C', str(self.repo), 'rev-parse', 'HEAD'], text=True, timeout=15).strip()
        dirty = subprocess.check_output(['git', '-C', str(self.repo), 'status', '--porcelain', '--untracked-files=no'], text=True, timeout=15).strip()
        if actual != PINNED_COMMIT or dirty:
            raise RuntimeError('SAM3 tracked source differs from the verified E14/E19 version; existing files were preserved.')
        sys.path.insert(0, str(self.repo))
        import torch
        import sam3
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        if not Path(sam3.__file__).resolve().is_relative_to(self.repo):
            raise RuntimeError('Imported SAM3 does not belong to --sam3-repo')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. No fabricated or empty predictions were produced.')
        torch.cuda.set_device(torch.device(device))
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError('GPU does not support the pinned bfloat16 protocol')
        if self.checkpoint.stat().st_size != PINNED_CHECKPOINT_BYTES:
            raise RuntimeError('Existing SAM3 checkpoint size differs from the verified weight')
        log_event(out, 'Checking existing SAM3 weight fingerprint; no download.')
        checkpoint_hash = sha256_file(self.checkpoint, announce=True)
        if checkpoint_hash != PINNED_CHECKPOINT_SHA256:
            raise RuntimeError('Existing SAM3 weight SHA256 differs from the verified E14/E19 weight')
        required = {'checkpoint_path', 'load_from_HF', 'enable_inst_interactivity', 'compile'}
        if not required.issubset(inspect.signature(build_sam3_image_model).parameters):
            raise RuntimeError('SAM3 builder API differs from verified version')
        torch.manual_seed(FIXED_CONFIG['seed'])
        np.random.seed(FIXED_CONFIG['seed'] % 2**32)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        self.torch = torch
        log_event(out, 'Loading the existing SAM3 image model.')
        started = time.perf_counter()
        with heartbeat('Loading SAM3 checkpoint'):
            # Pinned builder compares device exactly with the string 'cuda'.
            # torch.cuda.set_device above already chooses the concrete GPU.
            self.model = build_sam3_image_model(device='cuda', eval_mode=True,
                checkpoint_path=str(self.checkpoint), load_from_HF=False,
                enable_inst_interactivity=False, compile=False)
            self.model, placement = place_and_check_model(self.model, torch, device)
        log_event(out, f'MODEL DEVICE CHECK PASS: {placement["parameters_checked"]} parameters, '
                      f'{placement["buffers_checked"]} buffers on {device}; weight dtype preserved.',
                  placement=placement)
        # Omit threshold argument exactly as Meta's default invocation.
        self.meta = Sam3Processor(self.model, resolution=1008, device=device)
        if abs(float(self.meta.confidence_threshold) - 0.5) > 1e-8:
            raise RuntimeError('Verified official default is no longer 0.5')
        self.adapted = Sam3Processor(self.model, resolution=1008, device=device,
                                    confidence_threshold=0.3)
        torch.cuda.synchronize()
        info = {'created_at': now(), 'real_model_loaded': True, 'sam3_commit': actual,
                'tracked_source_dirty': bool(dirty), 'checkpoint_sha256': checkpoint_hash,
                'checkpoint_path': str(self.checkpoint), 'sam3_repo': str(self.repo),
                'python': sys.version, 'executable': sys.executable, 'torch': str(torch.__version__),
                'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(),
                'gpu_memory_bytes': torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory,
                'model_load_ms': (time.perf_counter() - started) * 1000,
                'builder_device_argument': 'cuda', 'processor_device': device,
                'model_placement': placement,
                'processor_default_threshold': float(self.meta.confidence_threshold),
                'source_file_sha256': {name: sha256_file(self.repo / name) for name in
                    ('sam3/model/sam3_image_processor.py', 'sam3/model/geometry_encoders.py', 'sam3/model_builder.py')}}
        prior_runtime = out / 'runtime.json'
        if prior_runtime.exists():
            prior = load_json(prior_runtime)
            for key in ('sam3_commit', 'checkpoint_sha256', 'torch', 'cuda', 'gpu', 'source_file_sha256'):
                if prior.get(key) != info.get(key):
                    raise RuntimeError(f'Runtime changed for {key}; use a new output directory instead of mixing results')
        atomic_json(out / 'runtime.json', info)
        self.real_model_execution = True

    @contextlib.contextmanager
    def context(self):
        with self.torch.inference_mode(), self.torch.autocast('cuda', dtype=self.torch.bfloat16):
            yield

    def timed(self, call, label):
        self.torch.cuda.synchronize()
        started = time.perf_counter()
        with heartbeat(label):
            value = call()
        self.torch.cuda.synchronize()
        return value, (time.perf_counter() - started) * 1000

    def text(self, image, prompt, threshold, official=False):
        p = self.meta if official else self.adapted
        if official:
            if prompt != 'water' or threshold != 0.5:
                raise ValueError('Official branch is fixed water@0.5')
        print(f'  text: {prompt!r}, confidence={threshold:.1f}' + (' [Meta default]' if official else ''), flush=True)
        with self.context():
            state, encode_ms = self.timed(lambda: p.set_image(image), 'Image encoding')
            if not official:
                p.set_confidence_threshold(threshold)
            output, text_ms = self.timed(lambda: p.set_text_prompt(prompt=prompt, state=state), 'Text grounding')
            started = time.perf_counter()
            mask, instances = snapshot_output(output, self.torch, (image.height, image.width))
            snapshot_ms = (time.perf_counter() - started) * 1000
        return mask, instances, state, {
            'image_encode_ms': encode_ms, 'text_forward_ms': text_ms,
            'snapshot_ms': snapshot_ms, 'total_ms': encode_ms + text_ms + snapshot_ms,
            'image_encode_calls': 1, 'text_forward_calls': 1, 'joint_forward_calls': 0,
        }

    def refine(self, state, prompt, boxes, shape):
        self.adapted.set_confidence_threshold(0.3)
        print(f'  spatial refinement: {prompt!r}, {len(boxes)} positive automatic boxes', flush=True)
        with self.context():
            branch = clone_text_state(state)
            output, joint_ms = self.timed(lambda: refine_with_boxes(
                self.adapted, branch, boxes, self.torch, prompt), 'Text-box joint grounding')
            began = time.perf_counter()
            mask, instances = snapshot_output(output, self.torch, shape)
            snapshot_ms = (time.perf_counter() - began) * 1000
        return mask, instances, {'joint_forward_ms': joint_ms, 'snapshot_ms': snapshot_ms,
                                  'total_ms': joint_ms + snapshot_ms, 'joint_forward_calls': 1}


def run_methods(image, backend):
    """Run the locked method without seeing GT or scene categories.

    A backend injection exists only for CPU control-flow tests. CLI always builds
    RealSam3Backend and has no fake inference mode.
    """
    masks, details, timings = {}, {}, {}
    shape = (image.height, image.width)
    meta, meta_instances, meta_state, meta_timing = backend.text(image, 'water', 0.5, official=True)
    masks['Meta_water_c050_default'] = meta.copy()
    details['Meta_water_c050_default'] = {'prompt': 'water', 'threshold': 0.5,
        'official_default': True, 'n_boxes': 0, 'instances': meta_instances,
        'pipeline_ms': meta_timing['total_ms'], 'calls': meta_timing}
    del meta_state
    for key, prompt in (('water', 'water'), ('flood_water', 'flood water')):
        seed, instances, state, text_timing = backend.text(image, prompt, 0.3)
        masks[key + '_T_c030'] = seed.copy()
        start = time.perf_counter()
        proposal = extract_component_boxes(seed, min_area_px=64,
            min_area_fraction=0.0001, max_boxes=5, padding_fraction=0.0)
        proposal_ms = (time.perf_counter() - start) * 1000
        boxes = proposal['boxes']
        if boxes:
            refined, joint_instances, joint_timing = backend.refine(state, prompt, boxes, shape)
            status = 'executed'
        else:
            refined, joint_instances = seed.copy(), dict(instances)
            joint_timing = {'total_ms': 0.0, 'joint_forward_calls': 0}
            status = 'skipped_empty_seed' if not seed.any() else 'skipped_small_components'
        del state
        if seed.dtype != np.bool_ or refined.dtype != np.bool_ or seed.shape != shape or refined.shape != shape:
            raise ValueError('Backend returned incorrect mask type or coordinates')
        start = time.perf_counter()
        keep = seed | refined
        fusion_ms = (time.perf_counter() - start) * 1000
        masks[key + '_B_c030'] = refined.copy()
        masks[key + '_U_c030'] = keep
        total_ms = text_timing['total_ms'] + proposal_ms + joint_timing['total_ms']
        details[key + '_T_c030'] = {'prompt': prompt, 'threshold': 0.3, 'n_boxes': 0,
            'pipeline_ms': text_timing['total_ms'], 'instances': instances, 'calls': text_timing}
        details[key + '_B_c030'] = {'prompt': prompt, 'threshold': 0.3, 'n_boxes': len(boxes),
            'pipeline_ms': total_ms, 'proposal': proposal, 'instances': joint_instances,
            'stage2_status': status, 'calls': joint_timing, 'proposal_ms': proposal_ms}
        details[key + '_U_c030'] = {'prompt': prompt, 'threshold': 0.3, 'n_boxes': len(boxes),
            'pipeline_ms': total_ms + fusion_ms, 'stage2_status': status,
            'added_vs_seed': int((keep & ~seed).sum()), 'removed_vs_seed': 0}
        timings[key] = {'text': text_timing['total_ms'], 'keep': total_ms + fusion_ms,
                        'n_boxes': len(boxes), 'text_calls': text_timing, 'joint_calls': joint_timing}
    for method, suffix, time_key in (
        ('Text_OR_c030', 'T_c030', 'text'), ('Union_OR_c030', 'U_c030', 'keep')):
        start = time.perf_counter()
        masks[method] = masks['water_' + suffix] | masks['flood_water_' + suffix]
        elapsed = (time.perf_counter() - start) * 1000
        details[method] = {'pipeline_ms': sum(timings[k][time_key] for k in timings) + elapsed,
                          'n_boxes': 0 if time_key == 'text' else sum(timings[k]['n_boxes'] for k in timings),
                          'source_methods': ['water_' + suffix, 'flood_water_' + suffix]}
    trigger = not masks['Union_OR_c030'].any()
    fallback = {'triggered': bool(trigger), 'recovered_nonempty': False,
                'trigger_rule': FIXED_CONFIG['fallback_trigger'], 'forward_ms': 0.0,
                'gt_used_for_trigger': False}
    if trigger:
        final, inst, fallback_state, fallback_time = backend.text(image, 'water', 0.1)
        del fallback_state
        fallback.update(recovered_nonempty=bool(final.any()), instances=inst, calls=fallback_time,
                        forward_ms=fallback_time['total_ms'])
    else:
        final = masks['Union_OR_c030'].copy()
    masks['Full_c030_empty_water_c010'] = final.copy()
    details['Full_c030_empty_water_c010'] = {
        'pipeline_ms': details['Union_OR_c030']['pipeline_ms'] + fallback['forward_ms'],
        'n_boxes': details['Union_OR_c030']['n_boxes'],
        'fallback_triggered': bool(trigger), 'fallback_recovered': fallback['recovered_nonempty']}
    if set(masks) != set(METHODS):
        raise AssertionError('Missing E20 outputs')
    return masks, {'branches': details, 'fallback': fallback, 'branch_timings': timings,
                   'real_model_prediction': bool(getattr(backend, 'real_model_execution', False))}


def commit_sample(out, sample, masks, event, identity):
    sid = sample['sample_id']
    gt = read_binary(sample['gt_path'], (sample['height'], sample['width']))
    records = []
    for method in METHODS:
        mask = masks[method]
        metrics = binary_metrics(mask, gt)
        relative = f'masks/{method}/{sid}.png'
        mask_hash = save_mask(Path(out) / relative, mask)
        detail = event['branches'][method]
        row = {'sample_id': sid, 'split': sample['split'], 'method': method, **metrics,
               'mask_path': relative, 'mask_sha256': mask_hash,
               'pipeline_ms': detail['pipeline_ms'], 'n_boxes': detail.get('n_boxes', 0),
               'fallback_triggered': detail.get('fallback_triggered', False),
               'fallback_recovered': detail.get('fallback_recovered', False),
               **{k: sample.get(k, '') for k in SCENE_KEYS},
               'image_path': sample['image_path'], 'gt_path': sample['gt_path'],
               'image_sha256': sample['image_sha256'], 'gt_sha256': sample['gt_sha256'],
               'model_executed': event.get('real_model_prediction') is True}
        records.append(row)
    event.update(sample_id=sid, split=sample['split'], finished_at=now(),
                 run_signature=identity['signature'],
                 gt_used_only_after_inference=True,
                 image_sha256=sample['image_sha256'], gt_sha256=sample['gt_sha256'])
    event_path = Path(out) / 'events' / f'{sid}.json'
    atomic_json(event_path, event)
    committed = {'sample_id': sid, 'complete': True, 'run_signature': identity['signature'],
                 'event_sha256': sha256_file(event_path), 'records': records}
    atomic_json(Path(out) / 'checkpoints' / f'{sid}.json', committed)
    return committed


def export_records(out, samples, completed, recalculate=False):
    all_rows, events = [], []
    for s in samples:
        sid = s['sample_id']
        if sid not in completed:
            continue
        gt = read_binary(s['gt_path'], (s['height'], s['width'])) if recalculate else None
        for source in completed[sid]['records']:
            row = dict(source)
            if recalculate:
                row.update(binary_metrics(read_binary(Path(out) / row['mask_path'], gt.shape), gt))
                row['image_path'], row['gt_path'] = s['image_path'], s['gt_path']
            all_rows.append(row)
        event = load_json(Path(out) / 'events' / f'{sid}.json')
        f = event['fallback']
        full = next(r for r in all_rows[-len(METHODS):] if r['method'] == 'Full_c030_empty_water_c010')
        events.append({'sample_id': sid, 'split': s['split'],
            'fallback_triggered': f['triggered'], 'fallback_recovered': f['recovered_nonempty'],
            'fallback_forward_ms': f['forward_ms'], 'final_iou': full['iou'],
            'final_gt_pixels': full['gt_pixels'], 'final_predicted_pixels': full['predicted_pixels'],
            'water_boxes': event['branch_timings']['water']['n_boxes'],
            'flood_water_boxes': event['branch_timings']['flood_water']['n_boxes'],
            **{k: s.get(k, '') for k in SCENE_KEYS}})
    atomic_csv(Path(out) / 'per_image.csv', all_rows, PER_IMAGE_FIELDS)
    atomic_csv(Path(out) / 'events.csv', events,
        ('sample_id', 'split', 'fallback_triggered', 'fallback_recovered', 'fallback_forward_ms',
         'final_iou', 'final_gt_pixels', 'final_predicted_pixels', 'water_boxes', 'flood_water_boxes', *SCENE_KEYS))
    return all_rows


def make_feedback(out):
    """Archive outputs only; never recursively include weights, original RGBs or archives."""
    out = Path(out).resolve()
    target = out.parent / (out.name + '_feedback.zip')
    temp = target.with_name(target.name + '.partial')
    allowed_suffixes = {'.json', '.csv', '.png', '.jpg', '.jpeg', '.html', '.txt', '.log'}
    count = 0
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(out.rglob('*')):
            if not p.is_file() or p.is_symlink() or p.suffix.lower() not in allowed_suffixes:
                continue
            rel = p.relative_to(out)
            if any(part in ('inputs', 'data', 'dataset', 'originals', 'weights') for part in rel.parts):
                continue
            z.write(p, str(Path('run') / rel))
            count += 1
    os.replace(temp, target)
    return {'path': str(target), 'file_count': count, 'bytes': target.stat().st_size,
            'sha256': sha256_file(target)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--project', type=Path, default=PROJECT,
                        help='Existing E14/E19 project; used to derive repository and checkpoint defaults')
    parser.add_argument('--sam3-repo', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--subset', choices=('smoke', 'test', 'all'), default='test')
    parser.add_argument('--sample-ids', type=Path, help='CSV with sample_id column or one ID per line')
    parser.add_argument('--smoke-first', type=Path,
                        help='Train IDs to execute first, then official test, then remaining train; does not filter')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--no-feedback', action='store_true')
    args = parser.parse_args(argv)
    args.sam3_repo = args.sam3_repo or args.project / 'third_party/sam3'
    args.checkpoint = args.checkpoint or args.project / 'checkpoints/sam3/sam3.pt'
    out = args.output.resolve()
    samples, completed, target = [], {}, []
    output_validated = False
    try:
        print('Verifying full manifest, labels and file fingerprints...', flush=True)
        samples = load_manifest(args.manifest)
        target = select_samples(samples, args.subset, args.sample_ids)
        target, stage_by_id = order_samples(target, samples, args.smoke_first, args.limit)
        identity = create_identity(samples)
        validate_output(out, identity, args.resume, args.evaluate_only)
        completed = restore_commits(out, samples, identity)
        if any(not row.get('model_executed') for d in completed.values() for row in d['records']):
            raise ValueError('Cached outputs are marked as test fixtures, not real SAM3 predictions')
        output_validated = True
        fields = sorted({k for s in samples for k in s})
        atomic_csv(out / 'manifest_used.csv', samples, fields)
        selected_ids = {s['sample_id'] for s in target}
        pending = [s for s in target if s['sample_id'] not in completed]
        log_event(out, f'E20 subset={args.subset}: requested={len(target)}, cached={len(target)-len(pending)}, pending={len(pending)}',
                  full_manifest_count=len(samples), run_signature=identity['signature'])
        if args.evaluate_only:
            if pending:
                raise ValueError(f'Evaluation requested but {len(pending)} selected images are not committed')
            export_records(out, samples, completed, recalculate=True)
        elif pending:
            backend = RealSam3Backend(args.sam3_repo, args.checkpoint, args.device, out)
            stage_names = list(dict.fromkeys(stage_by_id[s['sample_id']] for s in target))
            stage_ids = {name: [s['sample_id'] for s in target if stage_by_id[s['sample_id']] == name]
                         for name in stage_names}
            active_stage = None
            for index, s in enumerate(target, 1):
                sid = s['sample_id']
                stage = stage_by_id[sid]
                if stage != active_stage:
                    if active_stage is not None:
                        finished = sum(x in completed for x in stage_ids[active_stage])
                        log_event(out, f'STAGE COMPLETE: {active_stage} {finished}/{len(stage_ids[active_stage])}; '
                                  f'overall {sum(x in completed for x in selected_ids)}/{len(target)}',
                                  stage=active_stage, stage_completed=finished)
                        export_records(out, samples, completed)
                    active_stage = stage
                    cached_stage = sum(x in completed for x in stage_ids[stage])
                    log_event(out, f'STAGE START: {stage}; requested={len(stage_ids[stage])}, cached={cached_stage}',
                              stage=stage)
                if sid in completed:
                    continue
                stage_done = sum(x in completed for x in stage_ids[stage])
                atomic_json(out / 'progress.json', {'status': 'running', 'updated_at': now(),
                    'subset': args.subset, 'requested_images': len(target),
                    'completed_requested': sum(x in completed for x in selected_ids),
                    'completed_total': len(completed), 'full_manifest_images': len(samples),
                    'inflight_sample': sid, 'stage': stage, 'stage_completed': stage_done,
                    'stage_requested': len(stage_ids[stage])})
                log_event(out, f'[{index}/{len(target)} | {stage} {stage_done+1}/{len(stage_ids[stage])}] '
                          f'{sid}: starting real SAM3 inference', stage=stage)
                with Image.open(s['image_path']) as source:
                    image = source.convert('RGB')
                started = time.perf_counter()
                masks, event = run_methods(image, backend)
                if not event['real_model_prediction']:
                    raise RuntimeError('CLI requires real model predictions; test fixtures cannot be committed here')
                event['all_methods_wall_ms'] = (time.perf_counter() - started) * 1000
                event['execution_stage'] = stage
                completed[sid] = commit_sample(out, s, masks, event, identity)
                rows = completed[sid]['records']
                shown = [r for r in rows if r['method'] in ('Meta_water_c050_default', 'Full_c030_empty_water_c010')]
                scores = ' '.join(f'{r["method"]} IoU={r["iou"]:.4f}' if r['iou'] is not None else f'{r["method"]} IoU=NA' for r in shown)
                log_event(out, f'[{index}/{len(target)}] {sid}: committed; {scores}; fallback={event["fallback"]["triggered"]}',
                          completed_total=len(completed))
                if len(completed) % 10 == 0:
                    export_records(out, samples, completed)
                del image, masks, event
            if active_stage is not None:
                finished = sum(x in completed for x in stage_ids[active_stage])
                log_event(out, f'STAGE COMPLETE: {active_stage} {finished}/{len(stage_ids[active_stage])}; '
                          f'overall {sum(x in completed for x in selected_ids)}/{len(target)}',
                          stage=active_stage, stage_completed=finished)
        export_records(out, samples, completed, recalculate=args.evaluate_only)
        atomic_json(out / 'progress.json', {'status': 'completed_requested_subset', 'updated_at': now(),
            'subset': args.subset, 'requested_images': len(target),
            'completed_requested': sum(x['sample_id'] in completed for x in target),
            'completed_total': len(completed), 'full_manifest_images': len(samples),
            'full_manifest_complete': len(completed) == len(samples), 'inflight_sample': None,
            'evaluate_only': args.evaluate_only})
        log_event(out, f'E20 completed subset {args.subset}; {len(completed)}/{len(samples)} full-manifest images committed.')
        if not args.no_feedback:
            feedback = make_feedback(out)
            print('Feedback package: ' + feedback['path'], flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        stopped_status = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
        if output_validated:
            atomic_json(out / 'last_error.json', {'at': now(), 'error': str(exc),
                'traceback': traceback.format_exc(), 'completed_total': len(completed),
                'status': stopped_status, 'real_predictions_substituted': False})
            if samples:
                export_records(out, samples, completed)
            atomic_json(out / 'progress.json', {'status': stopped_status, 'updated_at': now(),
                'completed_total': len(completed), 'error': str(exc)})
        print('E20 stopped. Committed real predictions are preserved; fix the error and resume.\n' + traceback.format_exc(), file=sys.stderr)
        return 130 if stopped_status == 'interrupted' else 2


if __name__ == '__main__':
    raise SystemExit(main())
