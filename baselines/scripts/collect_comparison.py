#!/usr/bin/env python3
"""CPU-only strict-image/GT comparison of real pretrained model outputs.

Missing methods remain pending. Partial runs never populate the full-set main table.
No model inference, training, download, per-image winner selection or GT editing.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import zipfile
import numpy as np
from PIL import Image

BUNDLE = Path(__file__).resolve().parents[1]
METRIC_KEYS = ('tp', 'fp', 'fn', 'tn', 'iou', 'dice', 'precision', 'recall')
NEW_METHODS = {
    'deeplab': {'water_related': 'DeepLabV3Plus_ADE20K_water_related',
                'literal_water': 'DeepLabV3Plus_ADE20K_literal_water'},
    'unet': {'published_unet_resnet50': 'UNet_published_resnet50'},
}
CVFD_METHODS = {
    'water_c030': 'SAM3_water_c030', 'flood_water_c030': 'SAM3_flood_water_c030',
    'water_c010': 'SAM3_water_c010', 'flood_water_c010': 'SAM3_flood_water_c010',
    'TextOR2_c030': 'SAM3_text_or2_c030', 'Full2Stage_c030': 'Ours_2stage_seed_keep2_c030',
    'Full2Stage_empty_water010': 'Ours_2stage_seed_keep2_empty_water010',
    'TextOR18_c030': 'SAM3_text_or18_c030',
}
# Original E17 screened458 identity set: sorted [ID, RGB SHA, GT SHA, width, height].
# Verified from public_cvfd/manifest_screened458.json; count alone is not identity.
CVFD458_IDENTITY_SET_SHA256 = '45f013ef9a834426888a01dcf25b85d2ebfca5117274adeee9e0bce1b9a270bc'


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def inside(root, relative):
    root = Path(root).resolve(); p = (root / relative).resolve()
    if not p.is_relative_to(root): raise ValueError('Result path escapes source directory')
    return p


def source_path(parent, path):
    p = Path(path)
    return p.resolve() if p.is_absolute() else (parent / p).resolve()


def gt_array(path, encoding, shape):
    with Image.open(path) as im: a = np.asarray(im)
    if a.ndim != 2 or a.shape != shape: raise ValueError('GT is not a native-size single-channel image')
    permitted, water = ((0, 1), 1) if encoding == 'zero_one' else ((0, 255), 255) if encoding == 'zero_255' else (None, None)
    if permitted is None or not np.isin(a, permitted).all(): raise ValueError(f'GT encoding mismatch: {encoding}')
    return a == water


def binary_hash(gt): return hashlib.sha256(np.ascontiguousarray(gt, dtype=np.uint8).tobytes(order='C')).hexdigest()


def counts(pred, gt):
    if pred.shape != gt.shape: raise ValueError('Prediction shape differs from native GT')
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum()); tn = int((~pred & ~gt).sum())
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'iou': tp/(tp+fp+fn) if tp+fp+fn else None,
            'dice': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
            'precision': tp/(tp+fp) if tp+fp else None,
            'recall': tp/(tp+fn) if tp+fn else None}


def pred_array(path, shape):
    with Image.open(path) as im: a = np.asarray(im)
    if a.ndim != 2 or a.shape != shape or not np.isin(a, (0, 255)).all():
        raise ValueError('Prediction is not a native-size 0/255 water mask')
    return a == 255


def validated_target(manifest_path):
    manifest_path = Path(manifest_path).resolve(); data = read(manifest_path)
    samples = data if isinstance(data, list) else data.get('samples', [])
    if not samples: raise ValueError('Target manifest is empty')
    targets = {}
    for s in samples:
        sid = s['sample_id']; dataset = s['dataset_id']; key = (dataset, sid)
        if key in targets: raise ValueError(f'Duplicate target sample: {key}')
        image = source_path(manifest_path.parent, s['image_path'])
        label = source_path(manifest_path.parent, s['gt_path'])
        if digest(image) != s['image_sha256'] or digest(label) != s['gt_sha256']:
            raise ValueError(f'Target image/GT source hash mismatch: {key}')
        with Image.open(image) as im:
            if im.size != (s['width'], s['height']): raise ValueError(f'Target image dimensions mismatch: {key}')
        gt = gt_array(label, s['gt_encoding'], (s['height'], s['width']))
        targets[key] = {**s, 'gt_binary_sha256': binary_hash(gt), '_gt': gt,
                        '_image': str(image), '_gt_path': str(label)}
    return data, targets


def clean_target(t): return {k: v for k, v in t.items() if not k.startswith('_')}


def validate_row_identity(row, target):
    if row['image_sha256'] != target['image_sha256']:
        raise ValueError('RGB SHA256 differs from target manifest')
    if row['gt_binary_sha256'] != target['gt_binary_sha256']:
        raise ValueError('GT water-membership SHA256 differs from target manifest')
    for key in ('tp', 'fp', 'fn', 'tn'):
        if not isinstance(row[key], int) or isinstance(row[key], bool) or row[key] < 0:
            raise ValueError('Confusion counts must be nonnegative integers')
    if sum(row[k] for k in ('tp', 'fp', 'fn', 'tn')) != target['width'] * target['height']:
        raise ValueError('Confusion counts do not cover the target full image')
    if row['tp'] + row['fn'] != int(target['_gt'].sum()):
        raise ValueError('GT-positive pixel count differs from target manifest')
    tp, fp, fn = row['tp'], row['fp'], row['fn']
    denominators = {'iou': tp+fp+fn, 'dice': 2*tp+fp+fn,
                    'precision': tp+fp, 'recall': tp+fn}
    for key, denominator in denominators.items():
        expected = ((2*tp if key == 'dice' else tp) / denominator) if denominator else None
        if row[key] != expected:
            raise ValueError(f'Cached {key} is inconsistent with its confusion counts')


def note(issues, source, sid, message, severity='pending'):
    issues.append({'source': source, 'sample_id': sid, 'severity': severity, 'message': str(message)})


def add_record(records, row, targets):
    key = (row['dataset_id'], row['sample_id'])
    validate_row_identity(row, targets[key])
    triple = (*key, row['method'])
    if triple in records:
        old = records[triple]
        if any(old[k] != row[k] for k in METRIC_KEYS): raise ValueError(f'Duplicate result differs: {triple}')
        return
    records[triple] = row


def load_cached_sam3(cache_path, targets, records, issues):
    cache = read(cache_path)
    for row in cache.get('records', []):
        key = (row['dataset_id'], row['sample_id'])
        if key not in targets: continue
        try:
            add_record(records, {**row, 'result_source': 'archived_SAM3_CPU_recomputed'}, targets)
        except (ValueError, KeyError) as exc:
            note(issues, 'SAM3_cache', row.get('sample_id'), exc, 'rejected')
    return cache


def read_new_run(path, kind, targets, records, issues):
    if path is None:
        note(issues, kind, None, 'Output directory not supplied; results pending')
        return {'status': 'pending', 'path': None}
    root = Path(path).resolve()
    if not root.is_dir():
        note(issues, kind, None, 'Output directory does not exist; results pending')
        return {'status': 'pending', 'path': str(root)}
    accepted = 0; rejected = 0
    meta = read(root / 'run_metadata.json') if (root / 'run_metadata.json').is_file() else {}
    for p in sorted((root / 'checkpoints').glob('*.json')):
        ck = read(p); sid = ck.get('sample_id'); key = (ck.get('dataset_id'), sid)
        if key not in targets: continue
        try:
            if ck.get('complete') is not True: raise ValueError('Image checkpoint not complete')
            t = targets[key]
            if ck.get('image_sha256') != t['image_sha256']: raise ValueError('Checkpoint RGB SHA differs')
            for rel, expected in ck.get('file_sha256', {}).items():
                if digest(inside(root, rel)) != expected: raise ValueError(f'Committed file changed: {rel}')
            image_rel = ck['saved_image_path']; gt_rel = ck['saved_gt_path']
            if image_rel not in ck.get('file_sha256', {}) or gt_rel not in ck.get('file_sha256', {}):
                raise ValueError('Saved source image/GT lack committed hashes')
            if digest(inside(root, image_rel)) != t['image_sha256']: raise ValueError('Saved RGB bytes differ')
            actual_gt = gt_array(inside(root, gt_rel), ck['gt_encoding'], (t['height'], t['width']))
            gh = binary_hash(actual_gt)
            if gh != t['gt_binary_sha256']: raise ValueError('Saved GT water pixels differ')
            if ck.get('gt_binary_sha256', gh) != gh: raise ValueError('Recorded binary GT hash differs from actual mask')
            for native_method, method in NEW_METHODS[kind].items():
                result = ck.get('methods', {}).get(native_method)
                if result is None:
                    note(issues, kind, sid, f'Missing fixed method {native_method}')
                    continue
                rel = result['mask_path']
                if rel not in ck['file_sha256']: raise ValueError('Prediction lacks committed SHA256')
                pred = pred_array(inside(root, rel), actual_gt.shape)
                calculated = counts(pred, actual_gt)
                if any(result.get('metrics', {}).get(k) != calculated[k] for k in METRIC_KEYS):
                    raise ValueError(f'Calculated metrics disagree with checkpoint: {native_method}')
                row = {'dataset_id': key[0], 'sample_id': sid, 'method': method, **calculated,
                       'image_sha256': t['image_sha256'], 'gt_binary_sha256': gh,
                       'width': t['width'], 'height': t['height'], 'result_source': kind,
                       'source_mask_path': str(inside(root, rel)), 'source_mask_sha256': ck['file_sha256'][rel],
                       'source_checkpoint_sha256': digest(p),
                       'model_sha256': meta.get('model_sha256', meta.get('checkpoint_sha256'))}
                add_record(records, row, targets); accepted += 1
        except (ValueError, KeyError, FileNotFoundError) as exc:
            # Reject the image as a whole if a committed input/mask was changed.
            for m in NEW_METHODS[kind].values(): records.pop((*key, m), None)
            note(issues, kind, sid, exc, 'rejected'); rejected += 1
    accepted = sum(r.get('result_source') == kind for r in records.values())
    return {'path': str(root), 'status': meta.get('status', 'unknown'),
            'accepted_method_records': accepted, 'rejected_image_checkpoints': rejected,
            'run_metadata': meta,
            'run_identity_sha256': digest(root / 'identity.json') if (root / 'identity.json').exists() else None}


def import_cvfd(path, targets, records, issues):
    if path is None: return None
    root = Path(path).resolve()
    if not (root / 'source_manifest.json').is_file():
        note(issues, 'CVFD', None, 'CVFD source_manifest.json unavailable; import pending')
        return {'path': str(root), 'status': 'pending'}
    src = read(root / 'source_manifest.json'); source_samples = src.get('samples', [])
    if not source_samples: raise ValueError('CVFD source manifest has no samples')
    ident = read(root / 'identity.json') if (root / 'identity.json').is_file() else {}
    identity_images = {s['sample_id']: s for s in ident.get('images', [])}
    expected_ids = []; available_gt = 0
    for s in source_samples:
        sid = s['sample_id']; key = ('CVFD', sid); expected_ids.append(sid)
        try:
            if sid not in identity_images: raise ValueError('ID absent from frozen run identity')
            image_hash = s.get('image_sha256', s.get('sha256'))
            if identity_images[sid].get('sha256') != image_hash: raise ValueError('Run identity RGB hash differs')
            ip = root / 'inputs/images' / (sid + Path(s['image_path']).suffix.lower())
            gp = root / 'evaluation_gt' / (sid + '.png')
            if not ip.is_file() or not gp.is_file():
                note(issues, 'CVFD', sid, 'Committed RGB/evaluation GT not yet present; pending')
                continue
            if digest(ip) != image_hash or digest(gp) != s['label_sha256']:
                raise ValueError('Saved CVFD input/GT differs from frozen source manifest')
            gt = gt_array(gp, 'zero_one', (s['height'], s['width']))
            t = {'sample_id': sid, 'dataset_id': 'CVFD', 'image_sha256': image_hash,
                 'gt_sha256': s['label_sha256'], 'gt_binary_sha256': binary_hash(gt),
                 'gt_encoding': 'zero_one', 'width': s['width'], 'height': s['height'],
                 'image_path': str(ip), 'gt_path': str(gp), '_image': str(ip), '_gt_path': str(gp), '_gt': gt}
            if key in targets:
                if targets[key]['image_sha256'] != image_hash or targets[key]['gt_binary_sha256'] != t['gt_binary_sha256']:
                    raise ValueError('CVFD entry differs from main target manifest')
            else: targets[key] = t
            available_gt += 1
            cp = root / 'checkpoints' / (sid + '.json')
            if not cp.exists():
                note(issues, 'CVFD', sid, 'Image checkpoint pending'); continue
            ck = read(cp)
            if ck.get('sample_id') != sid or ck.get('complete') is not True: raise ValueError('CVFD checkpoint incomplete or ID mismatch')
            for relative, expected in ck.get('file_sha256', {}).items():
                if digest(inside(root, relative)) != expected: raise ValueError(f'CVFD committed file changed: {relative}')
            by_method = {r['method']: r for r in ck.get('records', [])}
            if len(by_method) != len(ck.get('records', [])): raise ValueError('Duplicate CVFD method records')
            for old_method, new_method in CVFD_METHODS.items():
                r = by_method.get(old_method)
                if r is None:
                    note(issues, 'CVFD', sid, f'Method {old_method} pending'); continue
                if r.get('sample_id') != sid or r.get('input_image_sha256') != image_hash:
                    raise ValueError('CVFD record image identity differs')
                relative = r['mask_path']
                if relative not in ck['file_sha256']: raise ValueError('Unhashed CVFD prediction')
                pred = pred_array(inside(root, relative), gt.shape)
                if int(pred.sum()) != r['predicted_pixels']: raise ValueError('CVFD predicted pixel count differs')
                row = {'dataset_id': 'CVFD', 'sample_id': sid, 'method': new_method,
                       **counts(pred, gt), 'image_sha256': image_hash,
                       'gt_binary_sha256': t['gt_binary_sha256'], 'width': s['width'], 'height': s['height'],
                       'result_source': 'CVFD_E17_real_cache', 'source_mask_path': str(inside(root, relative)),
                       'source_mask_sha256': ck['file_sha256'][relative], 'source_checkpoint_sha256': digest(cp)}
                add_record(records, row, targets)
        except (ValueError, KeyError, FileNotFoundError) as exc:
            for m in CVFD_METHODS.values(): records.pop((*key, m), None)
            note(issues, 'CVFD', sid, exc, 'rejected')
    identity_set = sorted([[s['sample_id'], s.get('image_sha256', s.get('sha256')),
                            s['label_sha256'], s['width'], s['height']] for s in source_samples])
    identity_set_hash = hashlib.sha256(json.dumps(identity_set, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()
    return {'path': str(root), 'expected_ids': expected_ids, 'n_expected': len(expected_ids),
            'n_gt_available': available_gt, 'source_manifest_sha256': digest(root / 'source_manifest.json'),
            'scope': src.get('scope', src.get('prepared_scope')),
            'identity_set_sha256': identity_set_hash,
            'is_original_full458': identity_set_hash == CVFD458_IDENTITY_SET_SHA256,
            'run_identity_sha256': digest(root / 'identity.json') if (root / 'identity.json').exists() else None,
            'run_config': ident.get('config'), 'run_code_sha256': ident.get('code_sha256'),
            'source_mask_provenance': src.get('source_mask_provenance')}


def aggregate(rows):
    totals = {k: sum(r[k] for r in rows) for k in ('tp', 'fp', 'fn', 'tn')}
    tp, fp, fn = totals['tp'], totals['fp'], totals['fn']
    out = dict(count=len(rows), **totals)
    for key in ('iou', 'dice', 'precision', 'recall'):
        values = [r[key] for r in rows if r[key] is not None]
        out['mean_' + key] = sum(values)/len(values) if values else None
        out['mean_' + key + '_n'] = len(values)
    out.update(pooled_iou=tp/(tp+fp+fn) if tp+fp+fn else None,
               pooled_dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
               pooled_precision=tp/(tp+fp) if tp+fp else None,
               pooled_recall=tp/(tp+fn) if tp+fn else None)
    return out


def save_csv(path, rows, keys):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    os.replace(tmp, path)


def package_feedback(out, manifest, source_paths):
    files = {}
    for p in out.rglob('*'):
        if (p.is_file() and p.suffix in ('.json', '.csv', '.html', '.txt')
                and not p.name.endswith('.tmp') and p.name != 'feedback_package_info.json'):
            files['comparison/' + str(p.relative_to(out))] = p
    for sub in ('scripts', 'configs'):
        for p in (BUNDLE / sub).rglob('*'):
            if p.is_file() and p.suffix in ('.py', '.sh', '.json', '.txt'):
                files['package/' + str(p.relative_to(BUNDLE))] = p
    for p in BUNDLE.glob('*.sh'): files['package/' + p.name] = p
    files['manifests/target_manifest.json'] = Path(manifest)
    allowed_dirs = {'checkpoints', 'predictions', 'masks', 'class_maps', 'implementation'}
    allowed_top = {'identity.json', 'source_manifest.json', 'run_metadata.json', 'summary.json',
                   'evaluation.json', 'records.json', 'config_used.json', 'per_image_metrics.csv',
                   'method_comparison.csv', 'report.html', 'error.txt'}
    for tag, source in source_paths.items():
        if not source or not Path(source).is_dir(): continue
        root = Path(source).resolve()
        for p in root.rglob('*'):
            if not p.is_file() or p.name.endswith('.tmp'): continue
            rel = p.relative_to(root)
            if p.suffix not in ('.json', '.csv', '.html', '.txt', '.py', '.sh', '.png'): continue
            if (len(rel.parts) == 1 and p.name in allowed_top) or rel.parts[0] in allowed_dirs:
                files['new_model_outputs/' + tag + '/' + str(rel)] = p
    # Strict allow-list excludes original RGB/GT, venv, checkpoint binaries and nested ZIPs.
    zip_path = out / 'E18_pretrained_feedback.zip'; temp = zip_path.with_name(zip_path.name + '.tmp')
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, p in sorted(files.items()): z.write(p, name)
    with zipfile.ZipFile(temp) as z:
        bad = z.testzip()
        if bad: raise ValueError(f'Feedback ZIP failed CRC check: {bad}')
    os.replace(temp, zip_path)
    return {'path': str(zip_path), 'bytes': zip_path.stat().st_size,
            'sha256': digest(zip_path), 'files': len(files),
            'uncompressed_bytes': sum(p.stat().st_size for p in files.values()),
            'excluded': ['model weights', 'TensorFlow frozen graph', 'venv', 'original RGB images', 'GT image arrays', 'nested feedback ZIP files']}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--deeplab-out')
    ap.add_argument('--unet-out')
    ap.add_argument('--cvfd-run')
    ap.add_argument('--sam3-cache', default=str(BUNDLE / 'configs/sam3_existing_per_image.json'))
    ap.add_argument('--output', default=str(BUNDLE / 'results/comparison'))
    args = ap.parse_args(argv)
    manifest, targets = validated_target(args.manifest)
    records = {}; issues = []
    cache = load_cached_sam3(args.sam3_cache, targets, records, issues)
    cvfd = import_cvfd(args.cvfd_run, targets, records, issues)
    source_info = {}
    source_info['deeplab'] = read_new_run(args.deeplab_out, 'deeplab', targets, records, issues)
    source_info['unet'] = read_new_run(args.unet_out, 'unet', targets, records, issues)
    expected = defaultdict(set)
    for dataset, sid in targets: expected[dataset].add(sid)
    if cvfd and cvfd.get('expected_ids'): expected['CVFD'].update(cvfd['expected_ids'])
    grouped = defaultdict(list)
    for (dataset, sid, method), row in records.items(): grouped[(dataset, method)].append(row)
    method_sets = defaultdict(set)
    for method, meta in cache.get('methods', {}).items():
        for ds in meta.get('available_counts', {}):
            if ds in expected: method_sets[ds].add(method)
    for ds in expected:
        for mapping in NEW_METHODS.values(): method_sets[ds].update(mapping.values())
    if 'CVFD' in expected: method_sets['CVFD'].update(CVFD_METHODS.values())
    main_rows = []; missing = []; diagnostics = []
    for ds in sorted(expected):
        for method in sorted(method_sets[ds]):
            values = grouped[(ds, method)]; observed = {r['sample_id'] for r in values}
            missing_ids = sorted(expected[ds] - observed)
            status = 'complete' if not missing_ids else 'partial' if values else 'pending'
            ag = aggregate(values)
            row = {'dataset_id': ds, 'method': method, 'status': status,
                   'expected_count': len(expected[ds]), 'count': len(values), 'missing_count': len(missing_ids)}
            for key in ('mean_iou', 'pooled_iou', 'mean_dice', 'pooled_dice', 'mean_precision', 'pooled_precision', 'mean_recall', 'pooled_recall'):
                row[key] = ag[key] if status == 'complete' else None
            main_rows.append(row)
            if missing_ids: missing.append({'dataset_id': ds, 'method': method, 'status': status, 'missing_ids': missing_ids})
            diagnostics.append({'dataset_id': ds, 'method': method, 'status': status, 'available_only_metrics': ag})
    matched = []
    for ds in sorted(expected):
        baseline = {r['sample_id']: r for r in grouped[(ds, 'SAM3_water_c030')]}
        for method in [m for mapping in NEW_METHODS.values() for m in mapping.values()]:
            values = {r['sample_id']: r for r in grouped[(ds, method)]}
            common = sorted(set(values) & set(baseline))
            if not common: continue
            a = aggregate([baseline[s] for s in common]); b = aggregate([values[s] for s in common])
            matched.append({'dataset_id': ds, 'baseline': 'SAM3_water_c030', 'method': method,
                            'status': 'complete' if len(common) == len(expected[ds]) else 'partial_diagnostic_only',
                            'common_count': len(common), 'expected_count': len(expected[ds]),
                            'baseline_mean_iou': a['mean_iou'], 'method_mean_iou': b['mean_iou'],
                            'baseline_pooled_iou': a['pooled_iou'], 'method_pooled_iou': b['pooled_iou'],
                            'mean_iou_delta_pp': 100*(b['mean_iou']-a['mean_iou']) if b['mean_iou'] is not None and a['mean_iou'] is not None else None,
                            'sample_ids': common})
    out = Path(args.output).resolve(); out.mkdir(parents=True, exist_ok=True)
    main_keys = ['dataset_id','method','status','expected_count','count','missing_count','mean_iou','pooled_iou','mean_dice','pooled_dice','mean_precision','pooled_precision','mean_recall','pooled_recall']
    save_csv(out/'comparison_full_scope.csv', main_rows, main_keys)
    record_values = [records[k] for k in sorted(records)]
    save_csv(out/'per_image_verified.csv', record_values, ['dataset_id','sample_id','method',*METRIC_KEYS,'image_sha256','gt_binary_sha256','width','height','result_source','source_mask_sha256'])
    save_csv(out/'matched_native_comparison.csv', matched, ['dataset_id','baseline','method','status','common_count','expected_count','baseline_mean_iou','method_mean_iou','baseline_pooled_iou','method_pooled_iou','mean_iou_delta_pp'])
    write_json(out/'matched_native_comparison.json', matched)
    write_json(out/'comparison_manifest.json', {'source_manifest':str(Path(args.manifest).resolve()),'source_manifest_sha256':digest(args.manifest),'samples':[clean_target(targets[k]) for k in sorted(targets)]})
    scope = manifest.get('purpose', manifest.get('experiment', 'caller supplied target manifest')) if isinstance(manifest,dict) else 'caller supplied target manifest'
    status = {'schema_version':1,'created_at':datetime.now(timezone.utc).isoformat(), 'model_executed_by_collector':False,
              'target_scope':scope, 'dataset_expected_counts':{d:len(ids) for d,ids in expected.items()},
              'identity_rule':'Same dataset_id, sample_id, original RGB file SHA256, native GT binary-water-array SHA256 and full pixel count.',
              'new_output_validation':'Committed source and mask hashes checked; metrics recomputed from actual saved masks against target native GT.',
              'main_table_policy':'Incomplete groups remain pending/partial with null metrics; not zero. Available-only diagnostics are separate.',
              'same_sample_comparison_policy':'matched_native_comparison uses the identical common sample IDs for native SAM3 water@0.3 and each new model/mapping.',
              'gt_binary_sha256_spec':cache.get('gt_binary_sha256_spec'), 'method_definitions':cache.get('methods'),
              'new_model_definitions':{'DeepLabV3Plus_ADE20K_water_related':'Official Google frozen ADE20K water-related classes [22,27,61,110,114,129]; no new training; not Urban flood-trained reproduction.',
                                       'DeepLabV3Plus_ADE20K_literal_water':'Same fixed checkpoint; class22 only; always reported separately, never GT-selected.',
                                       'UNet_published_resnet50':'Author-published U-Net ResNet50 flood checkpoint, unchanged; see original run metadata for training data and overlap limitations.'},
              'sam3_cache_sha256':digest(args.sam3_cache),'sam3_source_runs':cache.get('source_runs'),
              'sam3_scope_notes':cache.get('scope_notes'), 'new_runs':source_info,'cvfd_import':cvfd,
              'missing_groups':missing,'issues':issues,'available_only_diagnostics':diagnostics}
    write_json(out/'comparison_status.json', status)
    def pct(v): return 'pending' if v is None else f'{100*v:.2f}%'
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E18预训练直接迁移公平对照</title>',
           '<style>body{font:15px/1.6 system-ui,sans-serif;max-width:1500px;margin:30px auto;padding:0 20px;color:#263746}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:8px;border-bottom:1px solid #ddd;text-align:left}th{background:#edf4f8}.note{background:#f3f6f9;padding:12px}.pending{color:#8a6800}</style>',
           '<h1>E18 公开预训练权重直接迁移对照</h1>',f'<p>目标范围：{html.escape(scope)}</p>',
           '<p class="note">所有接收结果均匹配原图文件SHA256与GT水域像素SHA256。各方法保持独立，不按GT挑选较优提示或类别映射。下面主表只有覆盖本清单完整范围才显示指标；未完成项显示pending，不能按0计分。原图和GT不缩放计分。</p>',
           '<p>Google DeepLab为ADE20K预训练直接迁移；作者发布U-Net按其训练来源单独说明；原SAM3使用已保存的真实文本输出。它们不是同一预训练数据预算。Sazara既有单water流程与Deepflood双词流程分别列名。</p>',
           '<p><a href="comparison_full_scope.csv">完整范围主表CSV</a> · <a href="per_image_verified.csv">已核对逐图成绩</a> · <a href="comparison_status.json">缺项和来源说明</a></p>',
           '<h2>完整范围主表</h2><table><tr><th>数据集</th><th>方法</th><th>完成/应有</th><th>状态</th><th>平均IoU</th><th>累计IoU</th><th>平均Dice</th><th>累计P</th><th>累计R</th></tr>']
    for r in main_rows:
        parts.append(f'<tr><td>{html.escape(r["dataset_id"])}</td><td>{html.escape(r["method"])}</td><td>{r["count"]}/{r["expected_count"]}</td><td>{r["status"]}</td><td>{pct(r["mean_iou"])}</td><td>{pct(r["pooled_iou"])}</td><td>{pct(r["mean_dice"])}</td><td>{pct(r["pooled_precision"])}</td><td>{pct(r["pooled_recall"])}</td></tr>')
    parts += ['</table><h2>相同共同样本诊断</h2><p>下面每行的两种方法严格使用相同图片。partial_diagnostic_only仅用于检查已完成部分，不代表完整数据集。技术试跑清单也不能当正式全量结果。</p><table><tr><th>数据集</th><th>新方法</th><th>共同/应有</th><th>状态</th><th>SAM3平均IoU</th><th>新方法平均IoU</th><th>差值/百分点</th></tr>']
    for r in matched:
        delta='N/A' if r['mean_iou_delta_pp'] is None else f'{r["mean_iou_delta_pp"]:+.2f}'
        parts.append(f'<tr><td>{html.escape(r["dataset_id"])}</td><td>{html.escape(r["method"])}</td><td>{r["common_count"]}/{r["expected_count"]}</td><td>{r["status"]}</td><td>{pct(r["baseline_mean_iou"])}</td><td>{pct(r["method_mean_iou"])}</td><td>{delta}</td></tr>')
    parts.append('</table><p><a href="matched_native_comparison.csv">共同样本表CSV</a></p>')
    if cvfd:
        parts.append(f'<h2>CVFD导入范围</h2><p>本次来源清单包含{cvfd.get("n_expected",0)}张，已获得{cvfd.get("n_gt_available",0)}张可核对GT。原完整扩展计划是458张；当前清单是否458：{cvfd.get("is_original_full458",False)}。源像素标签制作来源边界沿用E17记录。</p>')
    parts.append(f'<p>记录到{len(issues)}条缺项/拒绝说明，详见comparison_status.json。缺项不填零、不强行补齐。</p></html>')
    (out/'report.html').write_text('\n'.join(parts),encoding='utf-8')
    feedback = package_feedback(out,args.manifest,{'deeplab':args.deeplab_out,'unet':args.unet_out,'cvfd':args.cvfd_run})
    write_json(out/'feedback_package_info.json',feedback)
    print(json.dumps({'report':str(out/'report.html'),'full_scope_csv':str(out/'comparison_full_scope.csv'),
                      'verified_records':len(records),'issues':len(issues),'feedback':feedback},ensure_ascii=False,indent=2))
    return 0


if __name__ == '__main__':
    try: raise SystemExit(main())
    except (ValueError,FileNotFoundError,KeyError) as exc:
        print(f'COMPARISON VALIDATION ERROR: {exc}',file=__import__('sys').stderr)
        raise SystemExit(2)
