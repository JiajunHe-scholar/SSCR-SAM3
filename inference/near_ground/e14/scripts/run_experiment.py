#!/usr/bin/env python3
"""E14: frozen two-prompt flood inference on complete prepared labeled datasets.

Reuses the existing SAM3 environment, source and checkpoint. No installation,
training, prompt selection, crop tuning or downloads are performed.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import shutil
import sys
import time
import traceback
import zipfile
from zoneinfo import ZoneInfo
import numpy as np
from abcd_geometry import extract_component_boxes
from abcd_sam3_adapter import refine_with_boxes, snapshot_output
from roadwater_geometry import clone_text_state
from roadwater_runtime import validate_runtime, sha256_file
from e14_io import dump, save_mask, rgb, binary, canonical_sha, load_samples, input_identity
from e14_evaluation import METHODS, MAIN, evaluate, preview_ids, write_report

BUNDLE = Path(__file__).resolve().parents[1]
PROJECT = Path.cwd()
PROMPTS = [('water', 'water'), ('flood_water', 'flood water')]
COUNTERS = ['image_encode_calls', 'text_forward_calls', 'joint_forward_calls',
            'image_encode_attempts', 'text_forward_attempts', 'joint_forward_attempts']


def now(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def validate_config(cfg):
    fixed = {'sam3_commit': 'f92a5efc4001ebfe9d050d43e61f6fb10e02d73c',
             'checkpoint': 'checkpoints/sam3/sam3.pt', 'checkpoint_bytes': 3450062241,
             'checkpoint_sha256': '9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e',
             'resolution': 1008, 'precision': 'bfloat16', 'seed': 20261112, 'compile': False,
             'confidence_threshold': 0.3, 'pixel_threshold': 0.5, 'view_strategy': 'full_image',
             'postprocessing': 'binary_union_only', 'evaluation_scope': 'full_original_image_all_pixels',
             'methods': METHODS, 'main_methods': MAIN,
             'prompts': [{'prompt_id': p, 'text': t} for p, t in PROMPTS],
             'proposal': {'min_area_px': 64, 'min_area_fraction': 0.0001,
                          'area_reference': 'original_image', 'connectivity': 8, 'max_boxes_per_view': 5}}
    for key, expected in fixed.items():
        if cfg.get(key) != expected: raise ValueError(f'E14 frozen configuration differs: {key}')


def code_identity():
    return {p.name: sha256_file(p) for p in sorted((BUNDLE / 'scripts').glob('*.py'))}


def prepare_outputs(out, samples, selected):
    """Copy all GT and only preselected RGB previews; full images remain local."""
    result = []
    for source in samples:
        row = dict(source); sid = row['sample_id']
        shape = tuple(reversed(row['original_size']))
        relative = f'inputs/gt/{sid}.png'
        save_mask(out, relative, binary(row['gt_path'], shape))
        row['source_gt_path'] = row['gt_path']; row['gt_path'] = str((out / relative).resolve())
        row['gt_sha256'] = sha256_file(out / relative)
        row['feedback_gt_path'] = relative
        if sid in selected:
            extension = Path(row['image_path']).suffix.lower()
            preview = f'preview_images/{sid}{extension}'
            target = out / preview; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(row['image_path'], target); row['preview_image_path'] = preview
        result.append(row)
    dump(out / 'samples_used.json', {'schema_version': 3,
         'feedback_note': 'All binary GT included. Full RGB inputs remain in inputs_prepared locally; only preselected RGB files are in feedback.',
         'samples': result})
    return result


def load_checkpoints(out, samples):
    records = []; completed = set()
    by_id = {s['sample_id']: s for s in samples}
    for path in sorted((out / 'checkpoints').glob('*.json')):
        checkpoint = json.loads(path.read_text(encoding='utf-8'))
        sid = checkpoint.get('sample_id')
        if sid not in by_id or sid in completed or checkpoint.get('complete') is not True:
            raise ValueError(f'Invalid committed checkpoint: {path.name}')
        group = checkpoint.get('records', [])
        if len(group) != len(METHODS) or {r.get('method') for r in group} != set(METHODS):
            raise ValueError(f'Incomplete committed method set: {sid}')
        hashes = checkpoint.get('file_sha256', {})
        shape = tuple(reversed(by_id[sid]['original_size']))
        for relative, digest in hashes.items():
            target = (out / relative).resolve()
            if not target.is_relative_to(out.resolve()) or not target.is_file() or sha256_file(target) != digest:
                raise ValueError(f'Committed file missing or changed: {sid}/{relative}')
        for record in group:
            if record.get('sample_id') != sid or record.get('status') != 'ok' or record.get('mask_path') not in hashes:
                raise ValueError(f'Invalid committed record: {sid}')
            pred = binary(out / record['mask_path'], shape)
            if int(pred.sum()) != record.get('predicted_pixels'): raise ValueError(f'Committed pixel count differs: {sid}')
        records.extend(group); completed.add(sid)
    return records, completed


def save_progress(out, metadata, records):
    metadata['saved_mask_records'] = len(records)
    metadata['grounding_forward_calls'] = metadata['text_forward_calls'] + metadata['joint_forward_calls']
    dump(out / 'records.json', records); dump(out / 'run_metadata.json', metadata)


def archive_recovered_errors(out, metadata):
    """Clear current failure markers only after a successful run/report.

    Preserve exact previous messages and traceback files in an explicit
    recovery history so completed runs cannot be mistaken for failed runs.
    """
    old_messages = {key: metadata[key] for key in ('error', 'report_error') if key in metadata}
    files = {}
    for name in ('error.txt', 'report_error.txt'):
        source = out / name
        if not source.is_file(): continue
        relative = f'history/recovered_errors/session_{len(metadata["sessions"]):04d}_{name}'
        target = out / relative; target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists(): raise ValueError(f'Recovery history already exists: {relative}')
        source.rename(target); files[name] = relative
    if old_messages or files:
        metadata.setdefault('recovered_errors', []).append({
            'recovered_at': now(), 'successful_session_index': len(metadata['sessions']) - 1,
            'previous_messages': old_messages, 'traceback_files': files,
        })
        for key in old_messages: metadata.pop(key)


def infer(project, out, samples, cfg, records, metadata, complete):
    pending = [s for s in samples if s['sample_id'] not in complete]
    if not pending: return
    torch, builder, Processor, checkpoint, info = validate_runtime(project, cfg)
    metadata.update(info, checkpoint_verified_in_this_session=True, run_status='loading_model')
    save_progress(out, metadata, records)
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'] % 2**32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False
    began = time.perf_counter()
    model = builder(device='cuda', eval_mode=True, checkpoint_path=str(checkpoint), load_from_HF=False,
                    enable_inst_interactivity=False, compile=False)
    model.eval()
    processor = Processor(model, resolution=cfg['resolution'], device='cuda', confidence_threshold=0.3)
    torch.cuda.synchronize()
    metadata['sessions'][-1]['model_load_ms'] = (time.perf_counter() - began) * 1000
    metadata['run_status'] = 'running'

    def forward(kind, call, sid, prompt):
        attempt_key = kind + '_attempts'; count_key = kind + '_calls'
        metadata[attempt_key] += 1
        metadata['inflight_call'] = {'kind': kind, 'sample_id': sid, 'prompt': prompt, 'started_at': now()}
        dump(out / 'run_metadata.json', metadata)
        torch.cuda.synchronize(); started = time.perf_counter()
        value = call(); torch.cuda.synchronize()
        elapsed = (time.perf_counter() - started) * 1000
        metadata[count_key] += 1; metadata['inflight_call'] = None
        metadata[kind + '_ms'] = metadata.get(kind + '_ms', 0.0) + elapsed
        if kind != 'image_encode': metadata['model_executed'] = True
        dump(out / 'run_metadata.json', metadata)
        return value, elapsed

    for index, sample in enumerate(samples, 1):
        sid = sample['sample_id']
        if sid in complete: continue
        original = rgb(sample['image_path']); shape = (original.height, original.width)
        minimum = max(64, math.ceil(0.0001 * original.width * original.height))
        image_records = []; image_hashes = {}; masks = {}; totals = {}

        def record_mask(method, mask, **extra):
            relative = save_mask(out, f'masks_original/{method}/{sid}.png', mask)
            row = dict(sample_id=sid, dataset_id=sample['dataset_id'], method=method, status='ok',
                mask_path=relative, predicted_pixels=int(mask.sum()), original_size=list(original.size),
                output_coordinates='original_image', **extra)
            image_records.append(row); records.append(row); masks[method] = mask
            image_hashes[relative] = sha256_file(out / relative)

        for prompt_id, prompt in PROMPTS:
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                # Same isolated image/text state as the verified E07 branch.
                state, encode_ms = forward('image_encode', lambda: processor.set_image(original), sid, prompt)
                processor.set_confidence_threshold(0.3)
                output, text_ms = forward('text_forward', lambda: processor.set_text_prompt(prompt=prompt, state=state), sid, prompt)
                snapshot_began = time.perf_counter()
                seed, seed_instances = snapshot_output(output, torch, shape)
                snapshot_ms = (time.perf_counter() - snapshot_began) * 1000
                text_relative = f'views/{sid}/{prompt_id}/text_instances.json'
                dump(out / text_relative, seed_instances); image_hashes[text_relative] = sha256_file(out / text_relative)
                record_mask(prompt_id + '_T', seed, prompt=prompt, prompt_id=prompt_id,
                    output_kind='text_prediction', stage2_status='not_applicable',
                    stage2_model_executed=False, pipeline_ms=encode_ms + text_ms + snapshot_ms,
                    confidence_threshold=0.3)
                proposal_began = time.perf_counter()
                proposal = extract_component_boxes(seed, min_area_px=minimum, min_area_fraction=0,
                                                   max_boxes=5, padding_fraction=0.0)
                for box in proposal['boxes']: box['xyxy_original'] = list(box['xyxy'])
                proposal.update(transform='identity', area_reference='original_image', confidence_threshold=0.3)
                proposal_ms = (time.perf_counter() - proposal_began) * 1000
                proposal_relative = f'views/{sid}/{prompt_id}/boxes.json'
                dump(out / proposal_relative, proposal); image_hashes[proposal_relative] = sha256_file(out / proposal_relative)
                number = len(proposal['boxes'])
                if number:
                    branch = clone_text_state(state)
                    output, joint_ms = forward('joint_forward', lambda: refine_with_boxes(processor, branch, proposal['boxes'], torch, prompt), sid, prompt)
                    snapshot_began = time.perf_counter()
                    refined, joint_instances = snapshot_output(output, torch, shape)
                    joint_snapshot_ms = (time.perf_counter() - snapshot_began) * 1000
                    stage2 = 'executed'; del branch
                else:
                    refined = seed.copy(); joint_instances = dict(seed_instances); joint_ms = joint_snapshot_ms = 0.0
                    stage2 = 'skipped_empty_seed' if not seed.any() else 'skipped_small_components'
                joint_relative = f'views/{sid}/{prompt_id}/joint_instances.json'
                dump(out / joint_relative, joint_instances); image_hashes[joint_relative] = sha256_file(out / joint_relative)
                total = encode_ms + text_ms + snapshot_ms + proposal_ms + joint_ms + joint_snapshot_ms
                record_mask(prompt_id + '_B', refined, prompt=prompt, prompt_id=prompt_id,
                    output_kind='joint_prediction' if number else 'explicit_skip_seed_copy', n_boxes=number,
                    stage2_status=stage2, stage2_model_executed=bool(number), pipeline_ms=total, confidence_threshold=0.3)
                fusion_began = time.perf_counter(); union = seed | refined
                fusion_ms = (time.perf_counter() - fusion_began) * 1000
                record_mask(prompt_id + '_U', union, prompt=prompt, prompt_id=prompt_id,
                    output_kind='deterministic_union', source_methods=[prompt_id + '_T', prompt_id + '_B'],
                    n_boxes=number, stage2_status=stage2, stage2_model_executed=bool(number),
                    added_vs_seed=int((union & ~seed).sum()), removed_vs_seed=0,
                    pipeline_ms=total + fusion_ms, confidence_threshold=0.3)
                totals[prompt_id] = {'T': encode_ms + text_ms + snapshot_ms, 'U': total + fusion_ms}
                print(f'[{index}/{len(samples)} {sid}] {prompt}: text/box/keep={int(seed.sum())}/{int(refined.sum())}/{int(union.sum())}; {number} boxes; {stage2}', flush=True)
                del output, state
        for method, suffix in [('Text_OR', 'T'), ('Union_OR', 'U')]:
            before = time.perf_counter(); fused = masks['water_' + suffix] | masks['flood_water_' + suffix]
            fusion_ms = (time.perf_counter() - before) * 1000
            record_mask(method, fused, output_kind='deterministic_union',
                source_methods=['water_' + suffix, 'flood_water_' + suffix],
                stage2_status='not_applicable', stage2_model_executed=False,
                pipeline_ms=totals['water'][suffix] + totals['flood_water'][suffix] + fusion_ms)
        dump(out / f'checkpoints/{sid}.json', {'sample_id': sid, 'complete': True,
              'records': image_records, 'file_sha256': image_hashes})
        complete.add(sid); metadata['completed_images'] = len(complete)
        # Per-image checkpoints are the authoritative recovery state. Avoid
        # rewriting an ever-growing records.json for every one of 8,600 masks.
        if len(complete) % 25 == 0 or len(complete) == len(samples):
            save_progress(out, metadata, records)
        else:
            metadata['saved_mask_records'] = len(records)
            dump(out / 'run_metadata.json', metadata)
        print(f'[{index}/{len(samples)}] committed 8 real/derived masks; complete images={len(complete)}', flush=True)


def collect(out, records):
    destination = out.parent / (out.name + '_feedback.zip')
    temporary = destination.with_suffix('.tmp.zip')
    selected_masks = {r['mask_path'] for r in records}
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(out.rglob('*')):
            if not path.is_file(): continue
            relative = path.relative_to(out).as_posix()
            if relative.startswith('inputs_prepared/inputs/images/') or relative.startswith('inputs_prepared/.'):
                continue
            if relative.startswith('masks_original/') and relative not in selected_masks: continue
            if '.tmp' in path.name: continue
            archive.write(path, 'run/' + relative)
        for folder in ['scripts', 'configs', 'tests', 'verification', 'docs']:
            for path in sorted((BUNDLE / folder).rglob('*')):
                if path.is_file() and '__pycache__' not in path.parts:
                    archive.write(path, 'implementation/' + path.relative_to(BUNDLE).as_posix())
        for name in ['README.txt', 'run_e14.sh']:
            if (BUNDLE / name).is_file(): archive.write(BUNDLE / name, 'implementation/' + name)
    temporary.replace(destination)
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=PROJECT)
    parser.add_argument('--samples', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=BUNDLE / 'configs/experiment.json')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--evaluate-only', action='store_true')
    args = parser.parse_args(argv)
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    old_path = out / 'run_metadata.json'
    if old_path.exists() and not (args.resume or args.evaluate_only):
        raise ValueError('Run already exists; use --resume with the same inputs/configuration')
    previous = json.loads(old_path.read_text(encoding='utf-8')) if old_path.exists() else None
    if args.evaluate_only and previous is None: raise ValueError('No existing prediction run to evaluate')
    manifest = (args.samples or (Path(previous['source_manifest']) if previous else out / 'inputs_prepared/samples_used.json')).resolve()
    cfg = json.loads(args.config.read_text(encoding='utf-8')); validate_config(cfg)
    source_samples = load_samples(manifest)
    identity = {'config_sha256': canonical_sha(cfg), 'inputs_sha256': canonical_sha(input_identity(source_samples)),
                'scripts_sha256': code_identity()}
    selected = preview_ids(source_samples, cfg['report_preview_max_images_per_dataset'])
    if previous:
        if previous['identity'] != identity: raise ValueError('Resume inputs/configuration/code differs; no existing result was modified')
        stored = json.loads((out / 'samples_used.json').read_text(encoding='utf-8'))['samples']
        # The run's copied GT is also guarded, independently of the source GT.
        for s in stored:
            if sha256_file(s['gt_path']) != s['gt_sha256']: raise ValueError('Saved run GT changed')
        samples = stored
        records, complete = load_checkpoints(out, samples)
        metadata = previous
        if metadata.get('inflight_call'):
            metadata.setdefault('interrupted_inflight_calls', []).append(metadata['inflight_call'])
            metadata['inflight_call'] = None
        metadata['restored_complete_images'] = len(complete)
        metadata['restored_mask_records'] = len(records)
        metadata['completed_images'] = len(complete)
    else:
        if list((out / 'checkpoints').glob('*.json')) or (out / 'masks_original').exists():
            raise ValueError('Unowned prior outputs exist; choose a new run output directory')
        samples = prepare_outputs(out, source_samples, set(selected)); records = []; complete = set()
        metadata = dict(experiment_id=cfg['experiment_id'], run_status='initializing', identity=identity,
            source_manifest=str(manifest), project_root=str(args.project_root.resolve()), started_at=now(),
            planned_images=len(samples), planned_outputs=8 * len(samples),
            dataset_image_counts=dict(Counter(s['dataset_id'] for s in samples)),
            planned_image_encodes=2 * len(samples), planned_text_forwards=2 * len(samples), maximum_joint_forwards=2 * len(samples),
            model_executed=False, completed_images=0, sessions=[], inflight_call=None,
            **{key: 0 for key in COUNTERS})
        dump(out / 'config_used.json', cfg)
        dump(out / 'preview_selection.json', {'rule': 'Equally spaced indices in each source manifest dataset, chosen before inference and independent of GT/prediction scores', 'sample_ids': selected})
    session_start = {key: metadata[key] for key in COUNTERS}
    metadata['sessions'].append({'started_at': now(), 'mode': 'evaluate_only' if args.evaluate_only else 'infer', 'restored_images': len(complete)})
    error = None; started = time.perf_counter()
    try:
        if not args.evaluate_only:
            infer(args.project_root, out, samples, cfg, records, metadata, complete)
        if len(complete) != len(samples): raise RuntimeError(f'Only {len(complete)}/{len(samples)} images have complete committed outputs')
        metadata['run_status'] = 'completed'
    except BaseException as exc:
        if isinstance(exc, (SystemExit, GeneratorExit)): raise
        error = exc; metadata.update(run_status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=f'{type(exc).__name__}: {exc}')
        (out / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
    metadata['sessions'][-1].update(finished_at=now(), compute_wall_seconds=time.perf_counter() - started,
        new_calls={key: metadata[key] - session_start[key] for key in COUNTERS})
    metadata['finished_at'] = now(); save_progress(out, metadata, records)
    try:
        evaluation_started = time.perf_counter()
        summary, metrics, comparisons = evaluate(out, samples, records)
        metadata['evaluation_seconds'] = time.perf_counter() - evaluation_started
        write_report(out, samples, records, metadata, summary, metrics, comparisons, selected)
    except Exception as exc:
        (out / 'report_error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        metadata['report_error'] = f'{type(exc).__name__}: {exc}'
        if error is None: error = exc; metadata['run_status'] = 'report_failed'
    if error is None and metadata['run_status'] == 'completed':
        archive_recovered_errors(out, metadata)
    save_progress(out, metadata, records)
    feedback = collect(out, records)
    print(f'FEEDBACK_ZIP={feedback}', flush=True)
    print(f'REPORT={out / "report.html"}', flush=True)
    print(f'RESUME_DIR={out}', flush=True)
    if error:
        print(f'NOT COMPLETE: {type(error).__name__}: {error}', file=sys.stderr)
        return 130 if isinstance(error, KeyboardInterrupt) else 2
    print(f'DONE: {len(samples)} images; {len(records)} masks; each dataset evaluated separately.', flush=True)
    return 0


if __name__ == '__main__':
    try: raise SystemExit(main())
    except Exception as exc:
        print(f'RUN STOPPED: {type(exc).__name__}: {exc}', file=sys.stderr)
        raise SystemExit(2)
