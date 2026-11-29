#!/usr/bin/env python3
"""Evaluate Google's frozen ADE20K DeepLab checkpoint without training/downloads.

Only --model-tar loads TensorFlow. --validate-only checks source bytes and GT on CPU.
Fixed, simultaneous label mappings are evaluated; GT never enters model inference.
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
import re
import shutil
import sys
import tarfile
import time
import traceback
import zipfile

import numpy as np
from PIL import Image, __version__ as PILLOW_VERSION

EXPECTED_TAR = 'deeplabv3_xception_ade20k_train_2018_05_29.tar.gz'
MODEL_ZOO = 'https://github.com/tensorflow/models/blob/master/research/deeplab/g3doc/model_zoo.md'
INPUT_TENSOR = 'ImageTensor:0'
OUTPUT_TENSOR = 'SemanticPredictions:0'
NUM_CLASSES = 151
INPUT_LONG_SIDE = 513
MAPPINGS = {
    'water_related': [22, 27, 61, 110, 114, 129],
    'literal_water': [22],
}
CLASS_NAMES = {22: 'water', 27: 'sea', 61: 'river', 110: 'swimming pool', 114: 'waterfall', 129: 'lake'}
SCHEMA_VERSION = 1


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def resolve_source(parent, path):
    p = Path(path)
    return p.resolve() if p.is_absolute() else (parent / p).resolve()


def inside(root, relative):
    root = Path(root).resolve()
    p = (root / relative).resolve()
    if not p.is_relative_to(root):
        raise ValueError(f'Output path escapes its directory: {relative}')
    return p


def load_gt(path, encoding, expected_wh):
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.ndim != 2 or a.shape != (expected_wh[1], expected_wh[0]):
        raise ValueError(f'GT must be a native-size single-channel mask: {path}')
    values = np.unique(a)
    if encoding == 'zero_one':
        permitted = (0, 1)
        water = 1
    elif encoding == 'zero_255':
        permitted = (0, 255)
        water = 255
    else:
        raise ValueError(f'Unsupported gt_encoding: {encoding}')
    if not np.isin(values, permitted).all():
        raise ValueError(f'Unexpected GT values {values.tolist()} for {encoding}: {path}')
    return a == water


def validate_manifest(path):
    path = Path(path).resolve()
    manifest = read_json(path)
    rows = manifest if isinstance(manifest, list) else manifest.get('samples')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Manifest must contain a nonempty samples list')
    required = ('sample_id', 'dataset_id', 'image_path', 'gt_path', 'image_sha256',
                'gt_sha256', 'gt_encoding', 'width', 'height')
    seen = set()
    samples = []
    datasets = defaultdict(int)
    for source in rows:
        if any(k not in source for k in required):
            raise ValueError(f'Missing manifest fields: {source.get("sample_id", "unknown")}')
        s = {k: source[k] for k in required}
        sid = s['sample_id']
        if not isinstance(sid, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', sid) or sid in seen:
            raise ValueError(f'Invalid or duplicate sample ID: {sid}')
        seen.add(sid)
        if not isinstance(s['dataset_id'], str) or not s['dataset_id']:
            raise ValueError(f'Invalid dataset_id: {sid}')
        if not isinstance(s['width'], int) or not isinstance(s['height'], int) or min(s['width'], s['height']) < 1:
            raise ValueError(f'Invalid image dimensions: {sid}')
        for key in ('image_sha256', 'gt_sha256'):
            if not isinstance(s[key], str) or not re.fullmatch(r'[0-9a-f]{64}', s[key]):
                raise ValueError(f'Expected lowercase SHA256 in {key}: {sid}')
        ip = resolve_source(path.parent, s['image_path'])
        gp = resolve_source(path.parent, s['gt_path'])
        if sha256(ip) != s['image_sha256']:
            raise ValueError(f'Image SHA256 mismatch: {sid}')
        if sha256(gp) != s['gt_sha256']:
            raise ValueError(f'GT SHA256 mismatch: {sid}')
        with Image.open(ip) as im:
            if im.size != (s['width'], s['height']):
                raise ValueError(f'Image dimensions mismatch: {sid}')
            im.verify()
        load_gt(gp, s['gt_encoding'], (s['width'], s['height']))
        s['_image'] = str(ip)
        s['_gt'] = str(gp)
        samples.append(s)
        datasets[s['dataset_id']] += 1
    return manifest, samples, dict(datasets)


def resize_for_model(rgb):
    if rgb.mode != 'RGB':
        rgb = rgb.convert('RGB')
    w, h = rgb.size
    ratio = INPUT_LONG_SIDE / max(w, h)
    target = (max(1, int(ratio * w)), max(1, int(ratio * h)))
    return rgb.resize(target, Image.Resampling.LANCZOS)


def original_class_map(segmentation, size):
    labels = np.asarray(segmentation)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError('Model output must be a 2D integer class map')
    if labels.size == 0 or labels.min() < 0 or labels.max() >= NUM_CLASSES:
        raise ValueError('Model class IDs are outside ADE20K 0..150')
    return np.asarray(Image.fromarray(labels.astype(np.uint8)).resize(size, Image.Resampling.NEAREST))


def map_water(class_map, method):
    return np.isin(class_map, MAPPINGS[method])


def count_metrics(pred, gt):
    if pred.dtype != np.bool_ or gt.dtype != np.bool_ or pred.ndim != 2 or pred.shape != gt.shape:
        raise ValueError('Metrics require same-size native boolean prediction and GT')
    tp = int(np.count_nonzero(pred & gt))
    fp = int(np.count_nonzero(pred & ~gt))
    fn = int(np.count_nonzero(~pred & gt))
    tn = int(np.count_nonzero(~pred & ~gt))
    return metrics_from_counts(tp, fp, fn, tn)


def metrics_from_counts(tp, fp, fn, tn):
    union = tp + fp + fn
    denom = 2 * tp + fp + fn
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'iou': tp / union if union else None,
            'dice': 2 * tp / denom if denom else None,
            'precision': tp / (tp + fp) if tp + fp else None,
            'recall': tp / (tp + fn) if tp + fn else None,
            'gt_water_pixels': tp + fn, 'predicted_water_pixels': tp + fp,
            'valid_pixels': tp + fp + fn + tn}


def save_png(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    Image.fromarray(array.astype(np.uint8)).save(tmp, format='PNG')
    os.replace(tmp, path)


def immutable_copy(source, destination, expected_hash):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        tmp = destination.with_name(destination.name + '.tmp')
        shutil.copyfile(source, tmp)
        os.replace(tmp, destination)
    if sha256(destination) != expected_hash:
        raise ValueError(f'Copied source bytes changed: {destination}')


def make_identity(samples, model_hash, model_basename, cpu):
    fields = ('sample_id', 'dataset_id', 'image_path', 'gt_path', 'image_sha256',
              'gt_sha256', 'gt_encoding', 'width', 'height')
    return {
        'schema_version': SCHEMA_VERSION,
        'samples': [{k: s[k] for k in fields} for s in samples],
        'model_sha256': model_hash,
        'model_archive_basename': model_basename,
        'script_sha256': sha256(__file__),
        'protocol': {'checkpoint_release': EXPECTED_TAR, 'source_model_zoo': MODEL_ZOO,
                     'input_tensor': INPUT_TENSOR, 'output_tensor': OUTPUT_TENSOR,
                     'num_classes': NUM_CLASSES, 'input_long_side': INPUT_LONG_SIDE,
                     'input_resize': 'PIL LANCZOS; int truncation per official demo',
                     'output_resize': 'PIL NEAREST to exact native image width/height',
                     'primary_mapping': 'water_related', 'mappings': MAPPINGS,
                     'class_names': CLASS_NAMES,
                     'gt_resampling': False, 'gt_used_for_inference': False,
                     'empty_gt_and_prediction_iou': None,
                     'undefined_precision_or_recall': None,
                     'pillow_version': PILLOW_VERSION, 'numpy_version': np.__version__,
                     'device_request': 'CPU' if cpu else 'TensorFlow default'},
    }


def prepare_output(out, identity, manifest):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lock = out / 'identity.json'
    # JSON canonicalization normalizes integer dictionary keys in CLASS_NAMES.
    identity = json.loads(json.dumps(identity))
    if lock.exists():
        if read_json(lock) != identity:
            raise ValueError('Resume identity differs. Use a new output directory; do not delete identity.json.')
    else:
        if any(out.iterdir()):
            raise ValueError('Output directory is nonempty without an identity lock')
        write_json(lock, identity)
        write_json(out / 'source_manifest.json', manifest)
        implementation = out / 'implementation' / Path(__file__).name
        immutable_copy(__file__, implementation, identity['script_sha256'])


def restore_completed(out, samples):
    known = {s['sample_id']: s for s in samples}
    complete = {}
    for path in sorted((out / 'checkpoints').glob('*.json')):
        ck = read_json(path)
        sid = ck.get('sample_id')
        if sid not in known or ck.get('complete') is not True:
            raise ValueError(f'Invalid committed image checkpoint: {path}')
        s = known[sid]
        if ck.get('image_sha256') != s['image_sha256'] or ck.get('gt_sha256') != s['gt_sha256']:
            raise ValueError(f'Checkpoint input identity differs: {sid}')
        if set(ck.get('methods', {})) != set(MAPPINGS):
            raise ValueError(f'Checkpoint mapping set is incomplete: {sid}')
        for relative, digest in ck.get('file_sha256', {}).items():
            if sha256(inside(out, relative)) != digest:
                raise ValueError(f'Committed file changed: {relative}')
        for required in ('class_map_path', 'saved_image_path', 'saved_gt_path'):
            if ck.get(required) not in ck.get('file_sha256', {}):
                raise ValueError(f'Missing hash for {required}: {sid}')
        with Image.open(inside(out, ck['class_map_path'])) as im:
            classes = np.asarray(im)
        if classes.shape != (s['height'], s['width']) or classes.ndim != 2 or classes.max() >= NUM_CLASSES:
            raise ValueError(f'Committed class map is invalid: {sid}')
        gt = load_gt(s['_gt'], s['gt_encoding'], (s['width'], s['height']))
        for method, rec in ck['methods'].items():
            if rec['mask_path'] not in ck['file_sha256']:
                raise ValueError(f'Unhashed water prediction: {sid}')
            with Image.open(inside(out, rec['mask_path'])) as im:
                mask = np.asarray(im)
            if mask.shape != classes.shape or not np.isin(mask, [0, 255]).all():
                raise ValueError(f'Committed water mask is invalid: {sid}')
            pred = mask == 255
            if not np.array_equal(pred, map_water(classes, method)):
                raise ValueError(f'Committed mask disagrees with fixed mapping: {sid}')
            if count_metrics(pred, gt) != rec['metrics']:
                raise ValueError(f'Committed metrics disagree with source GT: {sid}')
        complete[sid] = ck
    return complete


class FrozenADE20K:
    def __init__(self, archive, cpu=False):
        if cpu:
            os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise RuntimeError('TensorFlow is not installed in this interpreter. No installation attempted.') from exc
        self.tf_version = tf.__version__
        with tarfile.open(archive, mode='r:*') as tar:
            members = [m for m in tar.getmembers() if m.isfile() and Path(m.name).name == 'frozen_inference_graph.pb']
            if len(members) != 1:
                raise ValueError('Model tar must contain exactly one frozen_inference_graph.pb regular file')
            if members[0].size > 2 * 1024 ** 3:
                raise ValueError('Unexpectedly large frozen graph')
            with tar.extractfile(members[0]) as fp:
                graph_bytes = fp.read()
        self.graph_sha256 = hashlib.sha256(graph_bytes).hexdigest()
        graph_def = tf.compat.v1.GraphDef()
        graph_def.ParseFromString(graph_bytes)
        self.semantic_channels = []
        for node in graph_def.node:
            if 'logits/semantic' in node.name and node.op == 'Const' and 'value' in node.attr:
                shape = [d.size for d in node.attr['value'].tensor.tensor_shape.dim]
                if len(shape) == 4 and ('weights' in node.name or 'kernel' in node.name):
                    self.semantic_channels.append(int(shape[-1]))
        if self.semantic_channels and any(x != NUM_CLASSES for x in self.semantic_channels):
            raise ValueError(f'Frozen graph semantic head is not ADE20K 151 classes: {self.semantic_channels}')
        self.graph = tf.Graph()
        with self.graph.as_default():
            tf.import_graph_def(graph_def, name='')
        self.input = self.graph.get_tensor_by_name(INPUT_TENSOR)
        self.output = self.graph.get_tensor_by_name(OUTPUT_TENSOR)
        if self.input.dtype != tf.uint8 or not self.output.dtype.is_integer:
            raise ValueError('Frozen graph does not expose the official uint8 ImageTensor / integer SemanticPredictions interface')
        config = tf.compat.v1.ConfigProto()
        config.gpu_options.allow_growth = True
        if cpu:
            config.device_count['GPU'] = 0
        self.session = tf.compat.v1.Session(graph=self.graph, config=config)

    def infer(self, image):
        a = np.asarray(image, dtype=np.uint8)
        output = self.session.run(self.output, feed_dict={self.input: a[None, ...]})
        if output.ndim != 3 or output.shape[0] != 1:
            raise ValueError(f'Unexpected SemanticPredictions shape: {output.shape}')
        return output[0]

    def close(self):
        self.session.close()


def commit_image(out, sample, native_class_map, timings):
    sid = sample['sample_id']
    gt = load_gt(sample['_gt'], sample['gt_encoding'], (sample['width'], sample['height']))
    class_rel = f'class_maps/{sid}.png'
    image_rel = f'inputs/images/{sid}{Path(sample["_image"]).suffix.lower()}'
    gt_rel = f'inputs/gt/{sid}{Path(sample["_gt"]).suffix.lower()}'
    immutable_copy(sample['_image'], inside(out, image_rel), sample['image_sha256'])
    immutable_copy(sample['_gt'], inside(out, gt_rel), sample['gt_sha256'])
    save_png(inside(out, class_rel), native_class_map)
    ck = {'sample_id': sid, 'dataset_id': sample['dataset_id'], 'complete': True,
          'image_sha256': sample['image_sha256'], 'gt_sha256': sample['gt_sha256'],
          'gt_encoding': sample['gt_encoding'], 'width': sample['width'], 'height': sample['height'],
          'class_map_path': class_rel, 'saved_image_path': image_rel, 'saved_gt_path': gt_rel,
          'timings_seconds': timings, 'gt_used_for_inference': False, 'methods': {},
          'file_sha256': {class_rel: sha256(inside(out, class_rel)), image_rel: sample['image_sha256'], gt_rel: sample['gt_sha256']},
          'committed_at': now()}
    for method in MAPPINGS:
        mask = map_water(native_class_map, method)
        rel = f'predictions/{method}/{sid}.png'
        save_png(inside(out, rel), mask.astype(np.uint8) * 255)
        ck['methods'][method] = {'mask_path': rel, 'class_ids': MAPPINGS[method], 'metrics': count_metrics(mask, gt)}
        ck['file_sha256'][rel] = sha256(inside(out, rel))
    # This is the final atomic commit. An interrupted image without this record is rerun.
    write_json(out / 'checkpoints' / f'{sid}.json', ck)
    return ck


def aggregate(records):
    totals = {k: sum(x[k] for x in records) for k in ('tp', 'fp', 'fn', 'tn')}
    pooled = metrics_from_counts(**totals)
    means, counts = {}, {}
    for key in ('iou', 'dice', 'precision', 'recall'):
        values = [x[key] for x in records if x[key] is not None]
        means[key] = sum(values) / len(values) if values else None
        counts[key] = len(values)
    return {'n_images': len(records), 'n_gt_water_positive': sum(x['gt_water_pixels'] > 0 for x in records),
            'n_empty_predictions': sum(x['predicted_water_pixels'] == 0 for x in records),
            'n_empty_gt_and_prediction': sum(x['gt_water_pixels'] == 0 and x['predicted_water_pixels'] == 0 for x in records),
            'mean_per_image': means, 'mean_denominators': counts, 'pooled': pooled}


def save_reports(out, samples, complete, metadata):
    ordered = [complete[s['sample_id']] for s in samples if s['sample_id'] in complete]
    rows = []
    groups = defaultdict(list)
    for ck in ordered:
        for method, result in ck['methods'].items():
            row = {'sample_id': ck['sample_id'], 'dataset_id': ck['dataset_id'], 'method': method,
                   **result['metrics'], 'inference_seconds': ck['timings_seconds']['inference'],
                   'mask_path': result['mask_path'], 'class_map_path': ck['class_map_path']}
            rows.append(row)
            groups[(ck['dataset_id'], method)].append(result['metrics'])
    header = ['sample_id', 'dataset_id', 'method', 'tp', 'fp', 'fn', 'tn', 'iou', 'dice',
              'precision', 'recall', 'gt_water_pixels', 'predicted_water_pixels', 'valid_pixels',
              'inference_seconds', 'mask_path', 'class_map_path']
    tmp = out / 'per_image_metrics.csv.tmp'
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, out / 'per_image_metrics.csv')
    summary = {'schema_version': SCHEMA_VERSION, 'n_manifest': len(samples), 'n_completed': len(ordered),
               'complete': len(ordered) == len(samples), 'expected_class_maps': len(samples),
               'committed_class_maps': len(ordered), 'expected_binary_masks': 2 * len(samples),
               'committed_binary_masks': 2 * len(ordered), 'model_executed': bool(metadata.get('model_executed')),
               'primary_mapping': 'water_related', 'mappings': MAPPINGS,
               'evaluation_scope': 'Google frozen pretrained ADE20K checkpoint; cross-dataset evaluation without training. Not an Urban2024 flood-trained model reproduction.',
               'gt_used_for_inference': False, 'gt_resampling': False,
               'empty_policy': 'IoU/Dice undefined when both masks empty; precision undefined if prediction empty; recall undefined if GT empty. Nulls excluded from respective per-image mean; denominators reported.',
               'groups': [{'dataset_id': d, 'method': m, **aggregate(v)} for (d, m), v in sorted(groups.items())]}
    write_json(out / 'summary.json', summary)
    def pct(v):
        return 'N/A' if v is None else f'{100 * v:.2f}%'
    parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Official DeepLab ADE20K evaluation</title>',
             '<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1250px;margin:32px auto;padding:0 20px;color:#243447}table{border-collapse:collapse;width:100%;margin:20px 0}th,td{padding:9px 12px;border-bottom:1px solid #ddd;text-align:left}th{background:#edf4f8}code{background:#eee;padding:2px 5px}.note{background:#f4f7fa;padding:14px}a{color:#145d91}</style>',
             '<h1>Google DeepLab · ADE20K 公开预训练权重评价</h1>',
             f'<p>状态：{"完整" if summary["complete"] else "未完成"}；已提交 {len(ordered)} / {len(samples)} 张；每张两套固定类别映射。</p>',
             '<div class="note">直接使用Google发布的ADE20K冻结图；不训练、不微调、不修改结构。这里衡量ADE20K预训练模型的跨数据集水域响应，不能称为Urban论文水域训练模型的复现。GT仅用于计分，所有结果在原图尺寸计算；原始图像和标签字节保留。</div>',
             '<p>主映射 water_related：water、sea、river、swimming pool、waterfall、lake。辅映射 literal_water：仅water。两套同时固定输出，不能按GT挑选较优映射。</p>',
             '<p>原图长边缩放至513输入模型；原类别输出最近邻回填原尺寸。GT不重采样。二值预测PNG中0=背景、255=水，GT编码以每图清单记录为准。</p>',
             '<p>下表分别给出逐图平均IoU及累计像素IoU，两者不是同一统计。空GT且空预测不填100%，按N/A处理，均值分母见summary.json。</p>',
             '<table><tr><th>数据集</th><th>映射</th><th>张数</th><th>平均IoU</th><th>累计IoU</th><th>平均Dice</th><th>累计Precision</th><th>累计Recall</th></tr>']
    for g in summary['groups']:
        parts.append(f'<tr><td>{html.escape(g["dataset_id"])}</td><td>{g["method"]}</td><td>{g["n_images"]}</td><td>{pct(g["mean_per_image"]["iou"])}</td><td>{pct(g["pooled"]["iou"])}</td><td>{pct(g["mean_per_image"]["dice"])}</td><td>{pct(g["pooled"]["precision"])}</td><td>{pct(g["pooled"]["recall"])}</td></tr>')
    parts += ['</table><h2>逐图输出</h2><p><a href="per_image_metrics.csv">逐图指标CSV</a> · <a href="summary.json">汇总JSON</a> · <a href="identity.json">配置、输入与模型身份</a></p>',
              '<table><tr><th>样本</th><th>原图</th><th>原标签</th><th>原类别图</th><th>主映射IoU</th><th>仅water IoU</th></tr>']
    for ck in ordered:
        links = [f'<a href="{html.escape(ck[k])}">{label}</a>' for k, label in [('saved_image_path', 'RGB'), ('saved_gt_path', 'GT'), ('class_map_path', 'Class IDs')]]
        method_links = [f'<a href="{html.escape(ck["methods"][m]["mask_path"])}">{pct(ck["methods"][m]["metrics"]["iou"])}</a>' for m in MAPPINGS]
        parts.append('<tr><td>' + html.escape(ck['sample_id']) + '</td>' + ''.join('<td>' + v + '</td>' for v in links + method_links) + '</tr>')
    parts.append('</table></html>')
    tmp = out / 'report.html.tmp'
    tmp.write_text('\n'.join(parts), encoding='utf-8')
    os.replace(tmp, out / 'report.html')
    return summary


def make_feedback(out):
    path = out.parent / (out.name + '_feedback.zip')
    tmp = path.with_name(path.name + '.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and not p.name.endswith('.tmp'):
                z.write(p, Path('run') / p.relative_to(out))
    with zipfile.ZipFile(tmp) as z:
        bad = z.testzip()
        if bad is not None:
            raise ValueError(f'Feedback archive failed integrity check: {bad}')
    os.replace(tmp, path)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--model-tar')
    ap.add_argument('--output')
    ap.add_argument('--validate-only', action='store_true')
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args(argv)
    manifest, samples, datasets = validate_manifest(args.manifest)
    if args.validate_only:
        print(json.dumps({'images_validated': len(samples), 'labels_validated': len(samples),
                          'datasets': datasets, 'model_executed': False, 'tensorflow_imported': False,
                          'gt_resampling': False, 'mappings': MAPPINGS}, ensure_ascii=False))
        return 0
    if not args.model_tar or not args.output:
        ap.error('--model-tar and --output are required for model evaluation')
    archive = Path(args.model_tar).resolve()
    if not archive.is_file():
        raise FileNotFoundError(f'Official checkpoint tar is missing: {archive}. No download attempted.')
    out = Path(args.output).resolve()
    if archive.is_relative_to(out):
        raise ValueError('Keep the large model archive outside the result directory')
    identity = make_identity(samples, sha256(archive), archive.name, args.cpu)
    prepare_output(out, identity, manifest)
    complete = restore_completed(out, samples)
    metadata = read_json(out / 'run_metadata.json') if (out / 'run_metadata.json').exists() else {
        'created_at': now(), 'model_executed': False, 'training_executed': False,
        'checkpoint_source': MODEL_ZOO, 'checkpoint_release': EXPECTED_TAR,
        'model_sha256': identity['model_sha256'], 'gt_used_for_inference': False,
        'protocol': 'frozen ADE20K pretrained cross-dataset evaluation', 'python_version': sys.version,
        'forward_calls': 0}
    model = None
    try:
        if len(complete) < len(samples):
            metadata.update(status='loading_model', updated_at=now(), completed_images=len(complete))
            write_json(out / 'run_metadata.json', metadata)
            model = FrozenADE20K(archive, cpu=args.cpu)
            if metadata.get('tensorflow_version') not in (None, model.tf_version):
                raise ValueError('TensorFlow version changed during resume; use a new output directory')
            metadata.update(tensorflow_version=model.tf_version, graph_sha256=model.graph_sha256,
                            semantic_head_channels=model.semantic_channels)
        for index, sample in enumerate(samples, 1):
            sid = sample['sample_id']
            if sid in complete:
                continue
            metadata.update(status='inference', inflight_sample=sid, updated_at=now())
            write_json(out / 'run_metadata.json', metadata)
            t0 = time.perf_counter()
            with Image.open(sample['_image']) as im:
                resized = resize_for_model(im.convert('RGB'))
            t1 = time.perf_counter()
            metadata['forward_attempts'] = metadata.get('forward_attempts', 0) + 1
            write_json(out / 'run_metadata.json', metadata)
            semantic = model.infer(resized)
            t2 = time.perf_counter()
            metadata.update(model_executed=True, forward_calls=metadata.get('forward_calls', 0) + 1)
            write_json(out / 'run_metadata.json', metadata)
            native = original_class_map(semantic, (sample['width'], sample['height']))
            t3 = time.perf_counter()
            ck = commit_image(out, sample, native, {'preprocess': t1 - t0, 'inference': t2 - t1, 'postprocess_resize': t3 - t2})
            complete[sid] = ck
            metadata.update(inflight_sample=None, completed_images=len(complete), updated_at=now())
            write_json(out / 'run_metadata.json', metadata)
            primary = ck['methods']['water_related']['metrics']['iou']
            literal = ck['methods']['literal_water']['metrics']['iou']
            print(f'[{index}/{len(samples)} {sid}] real frozen-graph forward; water_related IoU={primary}; literal_water IoU={literal}; committed', flush=True)
        # Re-read every committed file before declaring completion or packaging.
        complete = restore_completed(out, samples)
        if len(complete) != len(samples):
            raise RuntimeError('Not all manifest images have complete verified checkpoints')
        metadata.update(status='complete', completed_images=len(complete), updated_at=now(), inflight_sample=None)
        write_json(out / 'run_metadata.json', metadata)
        summary = save_reports(out, samples, complete, metadata)
        archive_out = make_feedback(out)
        print(f'DONE: {summary["n_completed"]}/{summary["n_manifest"]} images; {summary["committed_class_maps"]} class maps; {summary["committed_binary_masks"]} binary masks.\nREPORT={out / "report.html"}\nFEEDBACK_ZIP={archive_out}\nRESUME_DIR={out}')
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        metadata.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                        error=str(exc), updated_at=now(), completed_images=len(complete))
        write_json(out / 'run_metadata.json', metadata)
        (out / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        # Partial reports are clearly marked incomplete; do not make a success claim.
        save_reports(out, samples, complete, metadata)
        print(f'RUN STOPPED: {exc}\nResume with the same manifest, model tar, output, and device option: {out}', file=sys.stderr)
        return 2
    finally:
        if model is not None:
            model.close()


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f'VALIDATION ERROR: {exc}', file=sys.stderr)
        raise SystemExit(2)
