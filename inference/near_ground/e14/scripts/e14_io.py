"""Atomic output and strict whole-image input handling; no model dependency."""
from __future__ import annotations
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from roadwater_runtime import sha256_file


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def save_mask(out, relative, mask):
    path = Path(out) / relative; path.parent.mkdir(parents=True, exist_ok=True)
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.ndim != 2: raise ValueError('Output mask must be Boolean H x W')
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        Image.fromarray(mask.astype(np.uint8) * 255).save(temporary, format='PNG')
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)
    return relative


def rgb(path):
    with Image.open(path) as im: return ImageOps.exif_transpose(im).convert('RGB')


def binary(path, shape):
    with Image.open(path) as im: array = np.asarray(im)
    if array.ndim != 2 or array.shape != tuple(shape) or not np.isin(array, [0, 1, 255]).all():
        raise ValueError(f'Expected binary original-sized PNG at {path}, got {array.shape}')
    return array != 0


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def load_samples(manifest):
    manifest = Path(manifest).resolve()
    obj = json.loads(manifest.read_text(encoding='utf-8'))
    entries = obj.get('samples') if isinstance(obj, dict) else obj
    if not isinstance(entries, list) or not entries: raise ValueError('Nonempty prepared samples manifest required')
    result = []; seen = set()
    for original in entries:
        row = dict(original); sid = row.get('sample_id', row.get('id'))
        if not isinstance(sid, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', sid) or sid in seen:
            raise ValueError(f'Unsafe/duplicate sample id: {sid}')
        seen.add(sid); row['sample_id'] = sid
        if not isinstance(row.get('dataset_id'), str) or not row['dataset_id']: raise ValueError(f'{sid}: missing dataset_id')
        for key in ['image_path', 'gt_path']:
            if not row.get(key): raise ValueError(f'{sid}: missing {key}; no unlabeled images silently accepted')
            p = Path(row[key]); p = p if p.is_absolute() else manifest.parent / p
            p = p.resolve()
            if not p.is_file(): raise FileNotFoundError(p)
            digest = sha256_file(p); hash_key = key.replace('_path', '_sha256')
            if row.get(hash_key) and row[hash_key] != digest: raise ValueError(f'{sid}: {key} hash changed')
            row[key] = str(p); row[hash_key] = digest
        im = rgb(row['image_path'])
        if row.get('original_size') and list(im.size) != row['original_size']: raise ValueError(f'{sid}: original size differs')
        row['original_size'] = list(im.size)
        decoded = hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()
        if row.get('decoded_sha256') and row['decoded_sha256'] != decoded: raise ValueError(f'{sid}: decoded image hash differs')
        row['decoded_sha256'] = decoded
        gt = binary(row['gt_path'], (im.height, im.width))
        row['gt_water_pixels'] = int(gt.sum())
        if row.get('ignore_path') or row.get('evaluation_roi_path'): raise ValueError('E14 evaluates all original pixels; no ROI/ignore masks permitted')
        result.append(row)
    return result


def input_identity(samples):
    return [{'sample_id': s['sample_id'], 'dataset_id': s['dataset_id'], 'image_sha256': s['image_sha256'],
             'gt_sha256': s['gt_sha256'], 'decoded_sha256': s['decoded_sha256'], 'original_size': s['original_size']} for s in samples]
