#!/usr/bin/env python3
"""Frozen river-water U-Net author checkpoint evaluation, without any training.

Uses the published UNetResNet/resnet50/groupnorm model and the author's original
256px patch protocol. This is a published water-trained checkpoint transfer,
not a reproduction of U-Net's original microscopy task or an Urban paper model.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
from PIL import Image

from run_deeplab_official import (
    now, sha256, read_json, write_json, validate_manifest, load_gt,
    count_metrics, aggregate, save_png, immutable_copy, inside, make_feedback)

ROOT = Path(__file__).resolve().parents[1]
AUTHOR_ROOT = ROOT / 'third_party' / 'unet_author'
SHAPES_PATH = ROOT / 'specs' / 'unet_state_dict_shapes.json'
METHOD = 'published_unet_resnet50'
PATCH = 256
STRIDE = 250
PADDING = 3
BASE_SEED = 1729
MEAN = [0.381, 0.380, 0.373]
STD = [0.104, 0.103, 0.103]


def sample_seed(sample_id):
    return int.from_bytes(hashlib.sha256(f'{BASE_SEED}:{sample_id}'.encode()).digest()[:4], 'big')


def patch_starts(length):
    if length < PATCH:
        raise ValueError('Image smaller than the author 256px input; --small-images pad-reflect is an explicit compatibility adaptation')
    return list(range(0, length - PATCH, STRIDE)) + [length - PATCH]


def gaussian_weights():
    # Exact get_logits_weight('gauss') expression in the pinned author source.
    axis = np.linspace(-(PATCH - 1) / 2., (PATCH - 1) / 2., PATCH)
    g = np.exp(-0.5 * np.square(axis) / np.square(PATCH / 3))
    return np.round(np.outer(g, g) * 100, 0).astype(np.uint16)


def add_patch(logits_image, weighting_image, logits, y, x):
    # Exact author's SlidingImageCalculator binary branch, including border cuts.
    weight = gaussian_weights()[None, ...]
    y_end, x_end = y + PATCH, x + PATCH
    if y != 0: weight[:, :PADDING, :] = 0
    if y_end != logits_image.shape[1]: weight[:, -PADDING:, :] = 0
    if x != 0: weight[:, :, :PADDING] = 0
    if x_end != logits_image.shape[2]: weight[:, :, -PADDING:] = 0
    logits_image[:, y:y_end, x:x_end] += weight * logits
    weighting_image[:, y:y_end, x:x_end] += weight


def implementation_hashes():
    paths = [Path(__file__), Path(__file__).with_name('unet_safe_checkpoint.py'),
             Path(__file__).with_name('download_unet_checkpoint.py'),
             Path(__file__).with_name('run_deeplab_official.py'), SHAPES_PATH]
    paths += sorted(AUTHOR_ROOT.rglob('*.py'))
    paths.append(AUTHOR_ROOT / 'source_manifest.json')
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}


def make_identity(samples, checkpoint_hash, cpu, small_images):
    return {'schema_version': 1, 'method': METHOD, 'checkpoint_sha256': checkpoint_hash,
            'checkpoint_release': 'DiglisLock_fold1_best.pt',
            'source_doi': '10.5281/zenodo.18758987',
            'code_commit': 'cb8c337f2bd08767b9b19709e1283130a1550a65',
            'selection_rule': 'Alphabetically first source site, fold1, fixed before target GT.',
            'implementation_sha256': implementation_hashes(),
            'samples': [{k: s[k] for k in ('sample_id', 'dataset_id', 'image_sha256', 'gt_sha256', 'gt_encoding', 'width', 'height')} for s in samples],
            'protocol': {'architecture': 'UNetResNet', 'backbone': 'resnet50', 'normalization': 'gn',
                         'image_channels': 3, 'output_channels': 1, 'classes_checkpoint': 2,
                         'mean': MEAN, 'std': STD, 'patch': PATCH, 'nominal_overlap_percent': 0,
                         'effective_stride': STRIDE, 'nonboundary_patch_border_removed': PADDING,
                         'logit_aggregation': 'gauss; sigma=256/3; round(weights*100); float32 accumulation; uint16 weight counts',
                         'decode': 'torch.sigmoid(float32_logits) > 0.5',
                         'small_images': small_images, 'patch_batch_size': 1,
                         'eval_dropout': 'Original unconditional functional.dropout2d(p=0.2) preserved; one forward per patch, no MC averaging.',
                         'seed_rule': f'first4bytes_big_endian(SHA256("{BASE_SEED}:"+sample_id)); reset torch per image',
                         'gt_used_for_inference': False, 'gt_resampling': False, 'train': False,
                         'cpu': cpu}}


def prepare_output(out, identity, manifest):
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'identity.json').exists():
        if read_json(out / 'identity.json') != identity:
            raise ValueError('Resume identity differs; use a new output directory')
    else:
        if any(out.iterdir()):
            raise ValueError('Nonempty result directory without identity.json')
        write_json(out / 'identity.json', identity)
        write_json(out / 'source_manifest.json', manifest)
        for rel, digest in identity['implementation_sha256'].items():
            immutable_copy(ROOT / rel, out / 'implementation' / rel, digest)


def restore_completed(out, samples):
    known = {s['sample_id']: s for s in samples}
    completed = {}
    for path in sorted((out / 'checkpoints').glob('*.json')):
        ck = read_json(path)
        sid = ck.get('sample_id')
        if sid not in known or ck.get('complete') is not True:
            raise ValueError(f'Invalid committed image checkpoint: {path}')
        s = known[sid]
        for field in ('image_sha256', 'gt_sha256', 'gt_encoding', 'width', 'height', 'dataset_id'):
            if ck.get(field) != s[field]: raise ValueError(f'Image identity mismatch: {sid}/{field}')
        if ck.get('methods', {}).keys() != {METHOD} or ck.get('seed') != sample_seed(sid):
            raise ValueError(f'Wrong method/seed at resume: {sid}')
        for rel, digest in ck['file_sha256'].items():
            if sha256(inside(out, rel)) != digest: raise ValueError(f'Committed bytes changed: {rel}')
        rec = ck['methods'][METHOD]
        for rel in (rec['mask_path'], ck['saved_image_path'], ck['saved_gt_path']):
            if rel not in ck['file_sha256']: raise ValueError('Missing output hash')
        with Image.open(inside(out, rec['mask_path'])) as im: mask = np.asarray(im)
        if mask.shape != (s['height'], s['width']) or not np.isin(mask, [0, 255]).all():
            raise ValueError('Invalid committed binary mask')
        gt = load_gt(s['_gt'], s['gt_encoding'], (s['width'], s['height']))
        if count_metrics(mask == 255, gt) != rec['metrics']:
            raise ValueError('Committed metrics disagree with unchanged original GT')
        if hashlib.sha256(np.ascontiguousarray(gt, dtype=np.uint8).tobytes()).hexdigest() != ck['gt_binary_sha256']:
            raise ValueError('Committed GT binary hash changed')
        completed[sid] = ck
    return completed


class PublishedUNet:
    def __init__(self, checkpoint, cpu, small_images):
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        import torch
        import torchvision
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError('OpenCV is required for the author RGB decoder; install OpenCV in the selected PyTorch environment') from exc
        sys.path.insert(0, str(AUTHOR_ROOT))
        import pytorch_segmentation
        if not Path(pytorch_segmentation.__file__).resolve().is_relative_to(AUTHOR_ROOT):
            raise RuntimeError('An unrelated pytorch_segmentation package was imported')
        from pytorch_segmentation.dl_models.backward_compatibility.image.unet.unet_resnet import UNetResNet
        from unet_safe_checkpoint import convert_tensor_only
        clean, conversion = convert_tensor_only(checkpoint, torch, SHAPES_PATH)
        self.torch, self.cv2 = torch, cv2
        self.device = torch.device('cpu' if cpu else 'cuda')
        if not cpu and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable. Explicitly use --cpu; no silent device change.')
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if cpu: torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        self.model = UNetResNet(3, 2, 'resnet50', pretrained=False, normalization='gn')
        state = torch.load(clean, map_location='cpu', weights_only=True)
        expected = read_json(SHAPES_PATH)
        current = self.model.state_dict()
        if set(state) != set(expected) or set(current) != set(expected):
            raise ValueError('Constructed model/state keys differ from original checkpoint inventory')
        for k in expected:
            if list(current[k].shape) != expected[k]['shape'] or list(state[k].shape) != expected[k]['shape']:
                raise ValueError(f'Checkpoint/model shape mismatch: {k}')
        self.model.load_state_dict(state, strict=True)
        del state
        self.model.requires_grad_(False)
        self.model.to(self.device).eval()
        self.transform = torchvision.transforms.Compose([
            torchvision.transforms.ToTensor(), torchvision.transforms.Normalize(MEAN, STD)])
        self.small_images = small_images
        self.metadata = {'torch_version': torch.__version__, 'torchvision_version': torchvision.__version__,
                         'opencv_version': cv2.__version__, 'numpy_version': np.__version__,
                         'device': str(self.device), 'cuda_version': torch.version.cuda,
                         'tensor_only_sha256': conversion['tensor_only_sha256'],
                         'checkpoint_conversion': conversion,
                         'strict_state_dict_loaded': True, 'random_weights_used_for_prediction': False,
                         'dropout_preserved': True, 'amp': False, 'tf32': False}

    def infer(self, image_path, sample_id):
        # GT is deliberately not accepted by this API.
        torch = self.torch
        bgr = self.cv2.imread(str(image_path), self.cv2.IMREAD_COLOR)
        if bgr is None: raise ValueError(f'Could not decode RGB image: {image_path}')
        rgb = self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)
        native_h, native_w = rgb.shape[:2]
        pad_h, pad_w = max(0, PATCH - native_h), max(0, PATCH - native_w)
        top, left = pad_h // 2, pad_w // 2
        if pad_h or pad_w:
            if self.small_images != 'pad-reflect':
                raise ValueError(f'{sample_id}: source dimensions {native_w}x{native_h} below author input256; no resize performed')
            if min(native_h, native_w) < 2: raise ValueError('Cannot reflection-pad dimensions below2')
            rgb = np.pad(rgb, ((top, pad_h-top), (left,pad_w-left), (0,0)), mode='reflect')
        height, width = rgb.shape[:2]
        sums = np.zeros((1, height, width), dtype=np.float32)
        weights = np.zeros((1, height, width), dtype=np.uint16)
        torch.manual_seed(sample_seed(sample_id))
        if self.device.type == 'cuda': torch.cuda.manual_seed_all(sample_seed(sample_id))
        n_patches = 0
        with torch.no_grad():
            for y in patch_starts(height):
                for x in patch_starts(width):
                    tensor = self.transform(rgb[y:y+PATCH, x:x+PATCH]).unsqueeze(0).to(self.device)
                    logits = self.model(tensor)
                    if tuple(logits.shape) != (1, 1, PATCH, PATCH) or not torch.isfinite(logits).all():
                        raise ValueError('Unexpected/nonfinite model logits')
                    add_patch(sums, weights, logits[0].float().cpu().numpy(), y, x)
                    n_patches += 1
        if (weights == 0).any(): raise ValueError('Uncovered original pixel in patch recombination')
        averaged = np.divide(sums, weights)
        pred = (torch.sigmoid(torch.from_numpy(averaged.astype(np.float32))) > 0.5).numpy()[0]
        pred = pred[top:top+native_h, left:left+native_w]
        return pred, {'patches': n_patches, 'seed': sample_seed(sample_id),
                      'padding': {'top': top, 'bottom': pad_h-top, 'left': left, 'right': pad_w-left},
                      'compatibility_padding_used': bool(pad_h or pad_w)}


def commit_image(out, sample, mask, seconds, details):
    sid = sample['sample_id']
    gt = load_gt(sample['_gt'], sample['gt_encoding'], (sample['width'], sample['height']))
    if mask.shape != gt.shape: raise ValueError('Prediction is not at original GT dimensions')
    mask_rel = f'predictions/{METHOD}/{sid}.png'
    image_rel = f'inputs/images/{sid}{Path(sample["_image"]).suffix.lower()}'
    gt_rel = f'inputs/gt/{sid}{Path(sample["_gt"]).suffix.lower()}'
    immutable_copy(sample['_image'], inside(out, image_rel), sample['image_sha256'])
    immutable_copy(sample['_gt'], inside(out, gt_rel), sample['gt_sha256'])
    save_png(inside(out, mask_rel), mask.astype(np.uint8) * 255)
    ck = {'sample_id': sid, 'dataset_id': sample['dataset_id'], 'complete': True,
          'image_sha256': sample['image_sha256'], 'gt_sha256': sample['gt_sha256'],
          'gt_binary_sha256': hashlib.sha256(np.ascontiguousarray(gt,dtype=np.uint8).tobytes()).hexdigest(),
          'gt_encoding': sample['gt_encoding'], 'width': sample['width'], 'height': sample['height'],
          'saved_image_path': image_rel, 'saved_gt_path': gt_rel, 'seed': details['seed'],
          'inference_details': details, 'timings_seconds': {'inference': seconds},
          'gt_used_for_inference': False, 'model_executed': True,
          'methods': {METHOD: {'mask_path': mask_rel, 'metrics': count_metrics(mask, gt)}},
          'file_sha256': {mask_rel: sha256(inside(out, mask_rel)), image_rel: sample['image_sha256'], gt_rel: sample['gt_sha256']},
          'committed_at': now()}
    write_json(out / 'checkpoints' / f'{sid}.json', ck)
    return ck


def save_reports(out, samples, complete, metadata):
    ordered = [complete[s['sample_id']] for s in samples if s['sample_id'] in complete]
    groups = defaultdict(list)
    fields = ['sample_id','dataset_id','method','tp','fp','fn','tn','iou','dice','precision','recall',
              'gt_water_pixels','predicted_water_pixels','valid_pixels','inference_seconds','mask_path','patches','seed']
    tmp = out / 'per_image_metrics.csv.tmp'
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for ck in ordered:
            rec = ck['methods'][METHOD]
            groups[ck['dataset_id']].append(rec['metrics'])
            w.writerow({'sample_id':ck['sample_id'],'dataset_id':ck['dataset_id'],'method':METHOD,
                        **rec['metrics'],'inference_seconds':ck['timings_seconds']['inference'],
                        'mask_path':rec['mask_path'],'patches':ck['inference_details']['patches'],'seed':ck['seed']})
    os.replace(tmp,out/'per_image_metrics.csv')
    summary={'schema_version':1,'method':METHOD,'n_manifest':len(samples),'n_completed':len(ordered),
             'complete':len(samples)==len(ordered),'model_executed':bool(metadata.get('model_executed')),
             'committed_binary_masks':len(ordered),'gt_used_for_inference':False,'gt_resampling':False,
             'evaluation_scope':'Author-published river-water UNetResNet/resnet50/groupnorm checkpoint; frozen cross-source transfer. No training/fine-tuning/backbone replacement.',
             'empty_policy':'Empty GT+prediction IoU/Dice = null; no positive prediction precision=null; no positive GT recall=null. Means exclude respective null values; counts reported.',
             'groups':[{'dataset_id':d,'method':METHOD,**aggregate(v)} for d,v in sorted(groups.items())]}
    write_json(out/'summary.json',summary)
    def pct(v): return 'N/A' if v is None else f'{100*v:.2f}%'
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Published river-water U-Net</title>',
           '<style>body{font:16px/1.65 system-ui,sans-serif;max-width:1180px;margin:32px auto;padding:0 20px;color:#243447}table{border-collapse:collapse;width:100%;margin:20px 0}th,td{padding:9px;border-bottom:1px solid #ddd;text-align:left}th{background:#edf4f8}.note{background:#f4f7fa;padding:14px}a{color:#145d91}</style>',
           '<h1>作者公开水域U-Net · 冻结权重直接迁移评价</h1>',
           f'<p>状态：{"完整" if summary["complete"] else "未完成"}；{len(ordered)} / {len(samples)} 张。</p>',
           '<div class="note">固定使用Zenodo18758987的DiglisLock_fold1_best.pt。真实架构为UNetResNet、ResNet50骨干和GroupNorm；保留作者原模型，没有新增训练、微调或骨干替换。这里评价河流水域模型在目标数据上的迁移表现，不是Urban论文训练模型复现。</div>',
           '<p>原作者预处理：RGB→ToTensor→原均值方差；256像素滑窗、步长250，非边界窗去除3像素边缘，再按Gaussian加权平均logits，sigmoid&gt;0.5输出。GT保持原尺寸、仅用于评价。</p>',
           '<p>保留原源码eval时仍启用的dropout；每图固定种子、每窗一次前向、batch=1，没有额外MC平均。小于256的图仅在显式pad-reflect设置下作对称反射填充，逐图记录并裁回原尺寸。</p>',
           '<p>平均IoU为逐图平均；累计IoU为累计像素交并比，空值分母详见summary.json。</p>',
           '<table><tr><th>数据集</th><th>张数</th><th>平均IoU</th><th>累计IoU</th><th>累计Dice</th><th>累计Precision</th><th>累计Recall</th></tr>']
    for g in summary['groups']:
        vals=[g['dataset_id'],str(g['n_images']),pct(g['mean_per_image']['iou']),pct(g['pooled']['iou']),pct(g['pooled']['dice']),pct(g['pooled']['precision']),pct(g['pooled']['recall'])]
        parts.append('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in vals)+'</tr>')
    parts+=['</table><p><a href="per_image_metrics.csv">逐图CSV</a> · <a href="summary.json">汇总JSON</a> · <a href="identity.json">固定配置与身份</a></p>',
            '<table><tr><th>样本</th><th>原图</th><th>GT</th><th>预测</th><th>IoU</th><th>窗数</th></tr>']
    for ck in ordered:
        rec=ck['methods'][METHOD]
        links=[f'<a href="{html.escape(p)}">{label}</a>' for p,label in [(ck['saved_image_path'],'RGB'),(ck['saved_gt_path'],'GT'),(rec['mask_path'],'Mask')]]
        parts.append('<tr><td>'+html.escape(ck['sample_id'])+'</td>'+''.join('<td>'+v+'</td>' for v in links)+f'<td>{pct(rec["metrics"]["iou"])}</td><td>{ck["inference_details"]["patches"]}</td></tr>')
    parts.append('</table></html>')
    tmp=out/'report.html.tmp';tmp.write_text('\n'.join(parts),encoding='utf-8');os.replace(tmp,out/'report.html')
    return summary


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',required=True)
    ap.add_argument('--checkpoint')
    ap.add_argument('--output')
    ap.add_argument('--validate-only',action='store_true')
    ap.add_argument('--cpu',action='store_true')
    ap.add_argument('--small-images',choices=['error','pad-reflect'],default='error')
    args=ap.parse_args(argv)
    manifest,samples,datasets=validate_manifest(args.manifest)
    too_small=[s['sample_id'] for s in samples if min(s['width'],s['height'])<PATCH]
    if args.validate_only:
        print(json.dumps({'images_validated':len(samples),'datasets':datasets,'model_executed':False,
                          'torch_imported':False,'images_below_author_patch_size':too_small,
                          'small_images_policy':args.small_images},ensure_ascii=False));return 0
    if not args.checkpoint or not args.output: ap.error('--checkpoint and --output are required for inference')
    if too_small and args.small_images=='error':
        raise ValueError(f'{len(too_small)} images below256px. To use the documented compatibility adaptation, specify --small-images pad-reflect.')
    checkpoint=Path(args.checkpoint).resolve();out=Path(args.output).resolve()
    if not checkpoint.is_file(): raise FileNotFoundError(f'Author checkpoint missing: {checkpoint}')
    if checkpoint.is_relative_to(out): raise ValueError('Keep large checkpoint outside results directory')
    identity=make_identity(samples,sha256(checkpoint),args.cpu,args.small_images)
    prepare_output(out,identity,manifest)
    complete=restore_completed(out,samples)
    metadata=read_json(out/'run_metadata.json') if (out/'run_metadata.json').exists() else {
        'created_at':now(),'model_executed':False,'training_executed':False,'forward_calls':0,
        'checkpoint_sha256':identity['checkpoint_sha256'],'gt_used_for_inference':False,'method':METHOD,'python_version':sys.version}
    model=None
    try:
        if len(complete)<len(samples):
            metadata.update(status='loading_model',updated_at=now());write_json(out/'run_metadata.json',metadata)
            model=PublishedUNet(checkpoint,args.cpu,args.small_images)
            for key in ('torch_version','torchvision_version','opencv_version','numpy_version','device','tensor_only_sha256'):
                if key in metadata and metadata[key]!=model.metadata[key]:
                    raise ValueError(f'Runtime changed during resume: {key}. Use a new output directory.')
            metadata.update(model.metadata)
            write_json(out/'run_metadata.json',metadata)
        for index,s in enumerate(samples,1):
            sid=s['sample_id']
            if sid in complete: continue
            metadata.update(status='inference',inflight_sample=sid,updated_at=now());write_json(out/'run_metadata.json',metadata)
            start=time.perf_counter();mask,details=model.infer(s['_image'],sid);elapsed=time.perf_counter()-start
            ck=commit_image(out,s,mask,elapsed,details);complete[sid]=ck
            metadata.update(model_executed=True,forward_calls=metadata['forward_calls']+details['patches'],
                            inflight_sample=None,completed_images=len(complete),updated_at=now())
            write_json(out/'run_metadata.json',metadata)
            print(f'[{index}/{len(samples)} {sid}] real published U-Net forward; {details["patches"]} patches; IoU={ck["methods"][METHOD]["metrics"]["iou"]}; committed',flush=True)
        complete=restore_completed(out,samples)
        if len(complete)!=len(samples): raise ValueError('Incomplete verified image set')
        metadata.update(status='complete',completed_images=len(complete),updated_at=now());write_json(out/'run_metadata.json',metadata)
        summary=save_reports(out,samples,complete,metadata);feedback=make_feedback(out)
        print(f'DONE: {summary["n_completed"]}/{summary["n_manifest"]} images; frozen author water U-Net.\nREPORT={out / "report.html"}\nFEEDBACK_ZIP={feedback}\nRESUME_DIR={out}')
        return 0
    except (Exception,KeyboardInterrupt) as exc:
        metadata.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=str(exc),updated_at=now(),completed_images=len(complete))
        write_json(out/'run_metadata.json',metadata);(out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        save_reports(out,samples,complete,metadata)
        print(f'RUN STOPPED: {exc}\nResults preserved; resume with unchanged inputs/configuration: {out}',file=sys.stderr)
        return 2

if __name__=='__main__':
    try: raise SystemExit(main())
    except (ValueError,FileNotFoundError,KeyError) as exc:
        print(f'VALIDATION ERROR: {exc}',file=sys.stderr);raise SystemExit(2)
