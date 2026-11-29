#!/usr/bin/env python3
"""E16 fixed fair baselines + three-level prompt screening, existing SAM3 only."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
import shutil
import sys
import time
import traceback
import zipfile
from zoneinfo import ZoneInfo
import numpy as np
from abcd_sam3_adapter import snapshot_output
from roadwater_runtime import validate_runtime,sha256_file
from e14_io import dump,save_mask,rgb,binary,canonical_sha
from e16_protocol import (BUNDLE,read,within,validate_config,author_ids,select_development,expected_jobs,
                          load_baseline,load_e15_cache,DEEP,E14_METHODS)
from e16_evaluation import evaluate

PROJECT=Path.cwd()
BASE_NAME='roadwater_e14_flood_20261115_130056_3951410'
CACHE_NAME='roadwater_e15_seed_20261115_162401_3975188'
COUNTERS=['image_encode_attempts','image_encode_calls','text_forward_attempts','text_forward_calls']

def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def code_identity():return {p.name:sha256_file(p) for p in sorted((BUNDLE/'scripts').glob('*.py'))}

def prepare(out,samples,evidence,cache,authors,development,jobs,cfg,bank):
    ev={r['sample_id']:r for r in evidence};local=[];hashes={}
    for s in samples:
        row=dict(s);sid=s['sample_id'];row['cached_masks']={}
        row['source_image_path']=s['image_path'];row['source_gt_path']=s['gt_path']
        files=[(f'inputs/images/{sid}{Path(s["image_path"]).suffix.lower()}',s['image_path'],'image_path'),
               (f'inputs/gt/{sid}.png',s['gt_path'],'gt_path')]
        for relative,source,key in files:
            p=out/relative;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,p)
            hashes[relative]=sha256_file(p);row[key]=relative
        for method in E14_METHODS:
            rel=f'cached_E14/{method}/{sid}.png';target=out/rel;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ev[sid]['paths'][method],target)
            if sha256_file(target)!=ev[sid]['hashes'][method]:raise ValueError('E14 cache copy differs')
            hashes[rel]=ev[sid]['hashes'][method];row['cached_masks'][method]=rel
        local.append(row)
    selection=dict(author208=sorted(authors),development120=development,
        selection_seed=cfg['selection_seed'],selection_key='SHA256(str(20261115)+sample_id), ascending digest; sample_id tie-break',
        candidate_count=832,development_count=120,author_subset_count=208,
        used_GT_scores=False,used_prediction_scores=False,all1040_previously_exposed=True,
        phase=cfg['phase'],automatic_winner_selection=False)
    dump(out/'samples_used.json',dict(samples=local,phase=cfg['phase']))
    dump(out/'selection.json',selection);dump(out/'baseline_index.json',evidence)
    dump(out/'e15_cache_index.json',cache);dump(out/'expected_jobs.json',jobs)
    dump(out/'config_used.json',cfg);dump(out/'prompt_bank_used.json',bank)
    for name in ['samples_used.json','selection.json','baseline_index.json','e15_cache_index.json',
                 'expected_jobs.json','config_used.json','prompt_bank_used.json']:
        hashes[name]=sha256_file(out/name)
    dump(out/'copied_input_hashes.json',hashes)
    return local,selection

def verify_saved_inputs(out):
    for rel,digest in read(out/'copied_input_hashes.json').items():
        if sha256_file(within(out,rel))!=digest:raise ValueError(f'Saved input changed: {rel}')
    if (out/'evaluation_hashes.json').exists():
        for rel,digest in read(out/'evaluation_hashes.json').items():
            if sha256_file(within(out,rel))!=digest:raise ValueError(f'Completed evaluation output changed: {rel}')

def commit(out,record,extra_files=()):
    sid=record['sample_id'];vid=record['variant_id']
    hashes={p:sha256_file(out/p) for p in [record['mask_path'],*extra_files]}
    dump(out/f'checkpoints/{vid}/{sid}.json',dict(sample_id=sid,variant_id=vid,complete=True,record=record,file_sha256=hashes))

def restore(out,samples,jobs,cache):
    wanted={(j['sample_id'],j['variant_id']):j for j in jobs};sm={s['sample_id']:s for s in samples}
    cm={(c['sample_id'],c['variant_id']):c for c in cache};records={}
    for p in sorted((out/'checkpoints').glob('*/*.json')):
        ck=read(p);key=(ck.get('sample_id'),ck.get('variant_id'))
        if key not in wanted or key in records or ck.get('complete') is not True:raise ValueError(f'Invalid E16 checkpoint: {p}')
        r=ck['record'];job=wanted[key];s=sm[key[0]]
        required=dict(sample_id=key[0],variant_id=key[1],dataset_id=DEEP,prompt=job['prompt'],
            confidence_threshold=job['confidence_threshold'],pixel_threshold=.5,status='ok',
            original_size=s['original_size'],input_image_sha256=s['image_sha256'],input_gt_sha256=s['gt_sha256'],stage2_model_executed=False)
        if any(r.get(k)!=v for k,v in required.items()):raise ValueError('E16 checkpoint record identity differs')
        kind=r.get('output_kind')
        if kind not in ['real_text_prediction','cached_E15_real_text_prediction']:raise ValueError('Invalid prediction provenance')
        if r['mask_path'] not in ck['file_sha256']:raise ValueError('Unhashed E16 prediction')
        for rel,digest in ck['file_sha256'].items():
            if sha256_file(within(out,rel))!=digest:raise ValueError(f'Committed E16 file changed: {rel}')
        if kind=='cached_E15_real_text_prediction':
            if key not in cm or ck['file_sha256'][r['mask_path']]!=cm[key]['mask_sha256']:
                raise ValueError('E16 reused cache differs from validated E15 source')
        elif key in cm:raise ValueError('Validated E15 cache was unexpectedly replaced by a new prediction')
        mask=binary(within(out,r['mask_path']),tuple(reversed(s['original_size'])))
        if int(mask.sum())!=r['predicted_pixels']:raise ValueError('Committed E16 mask pixel count differs')
        records[key]=r
    return records

def import_cache(out,samples,cache,records):
    sm={s['sample_id']:s for s in samples}
    for c in cache:
        key=(c['sample_id'],c['variant_id'])
        if key in records:continue
        sid,vid=key;s=sm[sid];r=c['record'];rel=f'predictions/{vid}/{sid}.png'
        p=out/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(c['mask_source'],p)
        if sha256_file(p)!=c['mask_sha256']:raise ValueError('E15 mask copy changed')
        rec=dict(sample_id=sid,dataset_id=DEEP,variant_id=vid,prompt=r['prompt'],
            confidence_threshold=r['confidence_threshold'],pixel_threshold=.5,status='ok',mask_path=rel,
            predicted_pixels=r['predicted_pixels'],original_size=s['original_size'],
            input_image_sha256=s['image_sha256'],input_gt_sha256=s['gt_sha256'],
            output_kind='cached_E15_real_text_prediction',source_mask_sha256=c['mask_sha256'],
            source_checkpoint_sha256=c['checkpoint_sha256'],stage2_model_executed=False)
        commit(out,rec);records[key]=rec

def update_counts(metadata,records):
    kinds=Counter(r['output_kind'] for r in records.values())
    metadata.update(saved_prediction_masks=len(records),reused_E15_prediction_masks=kinds['cached_E15_real_text_prediction'],
                    new_committed_prediction_masks=kinds['real_text_prediction'])

def infer(project,out,samples,jobs,cfg,metadata,records):
    sm={s['sample_id']:s for s in samples};wanted=[j for j in jobs if (j['sample_id'],j['variant_id']) not in records]
    if not wanted:return
    torch,builder,Processor,checkpoint,info=validate_runtime(project,cfg)
    metadata.update(info,checkpoint_verified_in_this_session=True,run_status='loading_model');dump(out/'run_metadata.json',metadata)
    torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']%2**32)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    model=builder(device='cuda',eval_mode=True,checkpoint_path=str(checkpoint),load_from_HF=False,enable_inst_interactivity=False,compile=False);model.eval()
    processor=Processor(model,resolution=cfg['resolution'],device='cuda',confidence_threshold=.3)
    metadata['run_status']='running'
    def forward(kind,call,sid,vid):
        metadata[kind+'_attempts']+=1;metadata['inflight_call']=dict(kind=kind,sample_id=sid,variant_id=vid,started_at=now())
        dump(out/'run_metadata.json',metadata);torch.cuda.synchronize();start=time.perf_counter()
        value=call();torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
        metadata[kind+'_calls']+=1;metadata['inflight_call']=None;metadata[kind+'_ms']=metadata.get(kind+'_ms',0)+ms
        if kind=='text_forward':metadata['model_executed']=True
        dump(out/'run_metadata.json',metadata);return value,ms
    for j in wanted:
        sid=j['sample_id'];vid=j['variant_id'];s=sm[sid];im=rgb(out/s['image_path'])
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            # Independent prompt/threshold requests always start from fresh image state.
            state,em=forward('image_encode',lambda:processor.set_image(im),sid,vid)
            processor.set_confidence_threshold(j['confidence_threshold'])
            result,tm=forward('text_forward',lambda:processor.set_text_prompt(prompt=j['prompt'],state=state),sid,vid)
            mask,instances=snapshot_output(result,torch,(im.height,im.width))
        rel=save_mask(out,f'predictions/{vid}/{sid}.png',mask);ip=f'instances/{vid}/{sid}.json';dump(out/ip,instances)
        rec=dict(sample_id=sid,dataset_id=DEEP,variant_id=vid,prompt=j['prompt'],confidence_threshold=j['confidence_threshold'],
            pixel_threshold=.5,status='ok',mask_path=rel,predicted_pixels=int(mask.sum()),original_size=s['original_size'],
            input_image_sha256=s['image_sha256'],input_gt_sha256=s['gt_sha256'],output_kind='real_text_prediction',
            image_encode_ms=em,text_forward_ms=tm,stage2_model_executed=False)
        commit(out,rec,[ip]);records[(sid,vid)]=rec;update_counts(metadata,records);dump(out/'run_metadata.json',metadata)
        print(f'[{len(records)}/4000; new {metadata["new_committed_prediction_masks"]}/3948] {sid} {j["prompt"]} @ {j["confidence_threshold"]}: {int(mask.sum())} pixels; real text forward; committed',flush=True)
        del state,result

def collect(out):
    target=out.parent/(out.name+'_feedback.zip');temp=target.with_suffix('.tmp.zip')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and '.tmp' not in p.name:z.write(p,'run/'+p.relative_to(out).as_posix())
        for p in sorted(BUNDLE.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and 'logs' not in p.parts and p.suffix!='.zip':
                z.write(p,'implementation/'+p.relative_to(BUNDLE).as_posix())
    temp.replace(target);return target

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project-root',type=Path,default=PROJECT)
    ap.add_argument('--baseline',type=Path);ap.add_argument('--cache-e15',type=Path);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--resume',action='store_true');ap.add_argument('--evaluate-only',action='store_true')
    ap.add_argument('--check-only',action='store_true',help='Read-only input/cache validation and exact workload; no GPU')
    args=ap.parse_args(argv);cfg=read(BUNDLE/'configs/experiment.json');bank=read(BUNDLE/'configs/prompt_bank.json');validate_config(cfg,bank)
    out=args.output.resolve();prev=read(out/'run_metadata.json') if (out/'run_metadata.json').is_file() else None
    if prev and not (args.resume or args.evaluate_only or args.check_only):raise ValueError('Output exists; use --resume')
    if (args.resume or args.evaluate_only) and prev is None:raise ValueError('Resume/evaluate-only requires existing run_metadata.json')
    baseline=(args.baseline or (Path(prev['baseline_dir']) if prev else args.project_root/'outputs'/BASE_NAME)).resolve()
    cache_dir=(args.cache_e15 or (Path(prev['e15_cache_dir']) if prev else args.project_root/'outputs'/CACHE_NAME)).resolve()
    samples,evidence,bi=load_baseline(baseline,cfg);cache,ci=load_e15_cache(cache_dir,cfg,samples,evidence,bi)
    authors=author_ids();dev=select_development(samples,authors,cfg['selection_seed'],cfg['development_count']);jobs=expected_jobs(samples,dev)
    if len(jobs)!=4000 or len(cache)!=52 or set(dev)&set(authors):raise ValueError('Fixed E16 workload/split differs')
    identity=dict(config_sha256=canonical_sha(cfg),prompt_bank_sha256=canonical_sha(bank),baseline=bi,e15_cache=ci,
        author_ids_sha256=canonical_sha(authors),development_ids_sha256=canonical_sha(dev),scripts_sha256=code_identity(),project_root=str(args.project_root.resolve()))
    if prev and prev['identity']!=identity:raise ValueError('Resume inputs/config/code/cache differs; no results changed')
    print('Validated: Deepflood1040; author208; retrospective dev120; E14 cached4160; E15 reused52; E16 fresh3948; no WebCOOS inference.',flush=True)
    if args.check_only:
        if prev:verify_saved_inputs(out);restore(out,read(out/'samples_used.json')['samples'],jobs,cache)
        print('CHECK_ONLY PASSED: no model loaded and no predictions generated.',flush=True);return 0
    if prev:
        verify_saved_inputs(out);local=read(out/'samples_used.json')['samples'];selection=read(out/'selection.json')
        records=restore(out,local,jobs,cache);metadata=prev
        if metadata.get('inflight_call'):metadata.setdefault('interrupted_inflight_calls',[]).append(metadata['inflight_call'])
        metadata['inflight_call']=None
    else:
        if out.exists() and any(out.iterdir()):raise ValueError('New output directory must be empty')
        out.mkdir(parents=True,exist_ok=True);local,selection=prepare(out,samples,evidence,cache,authors,dev,jobs,cfg,bank);records={}
        metadata=dict(experiment_id=cfg['experiment_id'],phase=cfg['phase'],identity=identity,baseline_dir=str(baseline),e15_cache_dir=str(cache_dir),
            project_root=str(args.project_root.resolve()),started_at=now(),run_status='initializing',model_executed=False,
            planned_images=1040,planned_prediction_records=4000,planned_new_text_forwards=3948,planned_reused_E15_masks=52,
            cached_E14_mask_files=4160,planned_development_prompt_scores=2160,automatic_winner_selection=False,
            joint_forward_calls=0,sessions=[],inflight_call=None,**{k:0 for k in COUNTERS})
    starts={k:metadata[k] for k in COUNTERS};metadata['sessions'].append(dict(started_at=now(),mode='evaluate_only' if args.evaluate_only else 'infer',restored_predictions=len(records)))
    dump(out/'run_metadata.json',metadata);start=time.perf_counter();error=None
    try:
        if not args.evaluate_only:
            import_cache(out,local,cache,records);update_counts(metadata,records);dump(out/'run_metadata.json',metadata)
            infer(args.project_root,out,local,jobs,cfg,metadata,records)
        if len(records)!=4000:raise RuntimeError(f'Only {len(records)}/4000 committed predictions; complete-scope evaluation withheld')
        update_counts(metadata,records)
        if metadata['reused_E15_prediction_masks']!=52 or metadata['new_committed_prediction_masks']!=3948:
            raise ValueError('Prediction provenance counts differ')
        evaluate(out,local,selection,cfg,bank,records,metadata);metadata['run_status']='completed'
        if 'error' in metadata:metadata.setdefault('recovered_errors',[]).append(dict(recovered_at=now(),error=metadata.pop('error')))
        if (out/'error.txt').exists():
            p=out/f'history/session_{len(metadata["sessions"]):04d}_error.txt';p.parent.mkdir(exist_ok=True);(out/'error.txt').rename(p)
    except BaseException as exc:
        if isinstance(exc,(SystemExit,GeneratorExit)):raise
        error=exc;metadata.update(run_status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=f'{type(exc).__name__}: {exc}')
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
    update_counts(metadata,records);metadata['finished_at']=now()
    metadata['sessions'][-1].update(finished_at=now(),wall_seconds=time.perf_counter()-start,new_calls={k:metadata[k]-starts[k] for k in COUNTERS})
    dump(out/'records.json',[records[k] for k in sorted(records)]);dump(out/'run_metadata.json',metadata)
    feedback=collect(out);print(f'FEEDBACK_ZIP={feedback}',flush=True);print(f'RESUME_DIR={out}',flush=True)
    if error:print(f'NOT COMPLETE: {type(error).__name__}: {error}',file=sys.stderr);return 130 if isinstance(error,KeyboardInterrupt) else 2
    print(f'DONE: 1040-image fair controls; 208-ID retrospective subset; 18 prompts on same120. REPORT={out/"report.html"}',flush=True);return 0

if __name__=='__main__':sys.exit(main())
