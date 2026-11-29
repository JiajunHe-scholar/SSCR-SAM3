#!/usr/bin/env python3
"""Fixed E15 development diagnostic. Reuses E14 inputs and cached masks.
No GT-driven selection, model training, installations, boxes, or automatic winner.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime
import html
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
import zipfile
from zoneinfo import ZoneInfo
import numpy as np
from abcd_sam3_adapter import snapshot_output
from roadwater_runtime import validate_runtime, sha256_file
from e14_io import dump, save_mask, rgb, binary, canonical_sha, load_samples, input_identity

BUNDLE = Path(__file__).resolve().parents[1]
PROJECT = Path.cwd()
BASE_NAME = 'roadwater_e14_flood_20261115_130056_3951410'
DEEP = 'hydroshare_deepflood_2024'
WEB = 'hydroshare_webcoos_2024'
VARIANTS = [('water_c010', 'water', .1), ('flood_water_c010', 'flood water', .1),
            ('puddle_c030', 'puddle', .3), ('standing_water_c030', 'standing water', .3),
            ('water_on_ground_c030', 'water on ground', .3)]
COUNTERS = ['image_encode_attempts', 'image_encode_calls', 'text_forward_attempts', 'text_forward_calls']
E14_METHODS = {'water_T','water_B','water_U','flood_water_T','flood_water_B','flood_water_U','Text_OR','Union_OR'}


def now(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def code_identity(): return {p.name: sha256_file(p) for p in sorted((BUNDLE/'scripts').glob('*.py'))}


def validate_config(cfg):
    fixed = dict(sam3_commit='f92a5efc4001ebfe9d050d43e61f6fb10e02d73c',
        checkpoint='checkpoints/sam3/sam3.pt', checkpoint_bytes=3450062241,
        checkpoint_sha256='9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e',
        resolution=1008, precision='bfloat16', seed=20261112, compile=False, pixel_threshold=.5,
        experiment_id='P1_E15_SEED_DIAGNOSTIC', phase='post_E14_development_diagnostic',
        view_strategy='full_image', evaluation_scope='all_original_pixels', baseline_confidence_threshold=.3,
        variants=[dict(id=i,prompt=p,confidence_threshold=t) for i,p,t in VARIANTS],
        expected_baseline_counts={DEEP:1040,WEB:35}, expected_selected_counts={DEEP:26,WEB:35},
        new_text_only=True, automatic_winner_selection=False)
    for key,value in fixed.items():
        if cfg.get(key)!=value: raise ValueError(f'Fixed E15 configuration differs: {key}')


def within(root, relative):
    p=(root/relative).resolve()
    if not p.is_relative_to(root.resolve()): raise ValueError(f'Unsafe relative path: {relative}')
    return p


def load_baseline(root, cfg):
    """Full input integrity and both cached masks; selection never reads GT metrics."""
    root=Path(root).resolve(); meta=read(root/'run_metadata.json'); bc=read(root/'config_used.json')
    if meta.get('run_status')!='completed' or meta.get('completed_images')!=1075 or meta.get('saved_mask_records')!=8600:
        raise ValueError('E15 requires the completed 1075-image/8600-mask E14 baseline')
    if meta.get('experiment_id')!='P1_E14_FIXED_FLOOD_VALIDATION': raise ValueError('Not the fixed E14 experiment')
    for key in ['sam3_commit','checkpoint_sha256','resolution','precision','pixel_threshold']:
        if bc.get(key)!=cfg[key]: raise ValueError(f'Baseline model configuration differs: {key}')
    if bc.get('confidence_threshold')!=.3: raise ValueError('Baseline confidence must be 0.3')
    if canonical_sha(bc)!=meta['identity']['config_sha256']: raise ValueError('Baseline configuration hash differs')
    samples=load_samples(root/'samples_used.json')
    if dict(Counter(s['dataset_id'] for s in samples))!=cfg['expected_baseline_counts']: raise ValueError('Baseline dataset counts differ')
    rr=read(root/'records.json'); index={(r['sample_id'],r['method']):r for r in rr}
    if len(rr)!=8600 or len(index)!=8600: raise ValueError('Baseline records incomplete or duplicate')
    evidence=[]; selected=[]
    for s in samples:
        sid=s['sample_id']; shape=tuple(reversed(s['original_size']))
        ck=read(root/'checkpoints'/f'{sid}.json')
        if ck.get('sample_id')!=sid or ck.get('complete') is not True: raise ValueError(f'Uncommitted baseline: {sid}')
        if {r['method'] for r in ck['records']}!=E14_METHODS or len(ck['records'])!=8: raise ValueError(f'Incomplete baseline method set: {sid}')
        ci={r['method']:r for r in ck['records']}; masks={}; hashes={}; paths={}
        for method in ['Text_OR','Union_OR']:
            r=index.get((sid,method)); c=ci[method]
            if r!=c or r.get('status')!='ok' or r.get('dataset_id')!=s['dataset_id']: raise ValueError(f'Baseline record differs: {sid}/{method}')
            relative=r['mask_path']; p=within(root,relative); expected=ck['file_sha256'].get(relative)
            if not expected or sha256_file(p)!=expected: raise ValueError(f'Baseline cached mask changed: {sid}/{method}')
            mask=binary(p,shape)
            if int(mask.sum())!=r['predicted_pixels']: raise ValueError(f'Baseline pixel count differs: {sid}/{method}')
            masks[method]=mask; hashes[method]=expected; paths[method]=str(p)
        if np.any(masks['Text_OR'] & ~masks['Union_OR']): raise ValueError(f'Baseline union lost text: {sid}')
        text_empty=not masks['Text_OR'].any()
        if text_empty and masks['Union_OR'].any(): raise ValueError(f'Unexpected baseline empty-seed branch: {sid}')
        is_selected=s['dataset_id']==WEB or (s['dataset_id']==DEEP and text_empty)
        if is_selected: selected.append(sid)
        evidence.append(dict(sample_id=sid,dataset_id=s['dataset_id'],text_empty=bool(text_empty),
            selected=is_selected,text_pixels=int(masks['Text_OR'].sum()),union_pixels=int(masks['Union_OR'].sum()),
            source_mask_paths=paths,source_mask_sha256=hashes))
    selected_counts=dict(Counter(s['dataset_id'] for s in samples if s['sample_id'] in set(selected)))
    if selected_counts!=cfg['expected_selected_counts']: raise ValueError(f'Prediction-selected counts differ: {selected_counts}; expected 26 Deepflood and 35 WebCOOS')
    identity=dict(baseline_dir=str(root),config_sha256=canonical_sha(bc),inputs_sha256=canonical_sha(input_identity(samples)),
        cached_mask_identity=canonical_sha(evidence))
    return samples, evidence, selected, identity


def prepare(out, samples, evidence, selected):
    selected=set(selected); ev={r['sample_id']:r for r in evidence}; copied={}; local=[]
    for s in samples:
        sid=s['sample_id']; row=dict(s)
        for relative, source in [(f'gt/{sid}.png',s['gt_path']), (f'baseline_union/{sid}.png',ev[sid]['source_mask_paths']['Union_OR'])]:
            target=out/relative; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,target)
            copied[relative]=sha256_file(target)
        row['source_gt_path']=s['gt_path']; row['gt_path']=f'gt/{sid}.png';row['baseline_union_path']=f'baseline_union/{sid}.png'
        row['selected_for_new_inference']=sid in selected
        if sid in selected:
            relative=f'selected_images/{sid}{Path(s["image_path"]).suffix.lower()}'
            target=out/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(s['image_path'],target)
            row['feedback_image_path']=relative;copied[relative]=sha256_file(target)
        local.append(row)
    dump(out/'samples_used.json',dict(samples=local,phase='post_E14_development_diagnostic'))
    dump(out/'baseline_index.json',evidence)
    dump(out/'selection.json',dict(rule='all WebCOOS + Deepflood where cached Text_OR is empty; selection uses prediction only',
        expected_new_images=61,expected_new_text_outputs=305,sample_ids=sorted(selected),dataset_counts=dict(Counter(s['dataset_id'] for s in samples if s['sample_id'] in selected)),
        used_ground_truth_scores=False,automatic_winner_selection=False))
    for relative in ['samples_used.json','baseline_index.json','selection.json']:
        copied[relative]=sha256_file(out/relative)
    dump(out/'copied_input_hashes.json',copied)
    return local


def restore(out, selected, cfg):
    wanted={(sid,v['id']) for sid in selected for v in cfg['variants']}; records={}
    for path in sorted((out/'checkpoints').glob('*/*.json')):
        ck=read(path); key=(ck.get('sample_id'),ck.get('variant_id'))
        if key not in wanted or key in records or ck.get('complete') is not True: raise ValueError(f'Invalid E15 checkpoint: {path}')
        r=ck['record']
        if (r['sample_id'],r['variant_id'])!=key or r.get('status')!='ok': raise ValueError('Checkpoint record identity differs')
        for relative,digest in ck['file_sha256'].items():
            if sha256_file(within(out,relative))!=digest: raise ValueError(f'Committed E15 file changed: {relative}')
        if r['mask_path'] not in ck['file_sha256']: raise ValueError('Unhashed prediction checkpoint')
        mask=binary(out/r['mask_path'],tuple(reversed(r['original_size'])))
        if int(mask.sum())!=r['predicted_pixels']: raise ValueError('Committed prediction pixels differ')
        records[key]=r
    return records


def infer(project,out,samples,selected,cfg,metadata,records):
    wanted=[(s,v) for s in samples if s['sample_id'] in selected for v in cfg['variants'] if (s['sample_id'],v['id']) not in records]
    if not wanted: return
    torch,builder,Processor,checkpoint,info=validate_runtime(project,cfg)
    metadata.update(info,checkpoint_verified_in_this_session=True,run_status='loading_model');dump(out/'run_metadata.json',metadata)
    torch.manual_seed(cfg['seed']);np.random.seed(cfg['seed']%2**32)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    model=builder(device='cuda',eval_mode=True,checkpoint_path=str(checkpoint),load_from_HF=False,enable_inst_interactivity=False,compile=False);model.eval()
    processor=Processor(model,resolution=1008,device='cuda',confidence_threshold=.3)
    metadata['run_status']='running'
    def forward(kind,call,sid,vid):
        metadata[kind+'_attempts']+=1
        metadata['inflight_call']=dict(kind=kind,sample_id=sid,variant_id=vid,started_at=now());dump(out/'run_metadata.json',metadata)
        torch.cuda.synchronize();t=time.perf_counter();value=call();torch.cuda.synchronize()
        ms=(time.perf_counter()-t)*1000;metadata[kind+'_calls']+=1;metadata['inflight_call']=None
        metadata[kind+'_ms']=metadata.get(kind+'_ms',0)+ms
        if kind=='text_forward': metadata['model_executed']=True
        dump(out/'run_metadata.json',metadata);return value,ms
    for s,v in wanted:
        sid=s['sample_id'];vid=v['id'];original=rgb(s['image_path'])
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            # A fresh image state for EVERY independent prompt and threshold.
            state,em=forward('image_encode',lambda:processor.set_image(original),sid,vid)
            processor.set_confidence_threshold(v['confidence_threshold'])
            output,tm=forward('text_forward',lambda:processor.set_text_prompt(prompt=v['prompt'],state=state),sid,vid)
            mask,instances=snapshot_output(output,torch,(original.height,original.width))
        relative=save_mask(out,f'predictions/{vid}/{sid}.png',mask)
        ip=f'instances/{vid}/{sid}.json';dump(out/ip,instances)
        r=dict(sample_id=sid,dataset_id=s['dataset_id'],variant_id=vid,prompt=v['prompt'],confidence_threshold=v['confidence_threshold'],
            pixel_threshold=.5,status='ok',mask_path=relative,predicted_pixels=int(mask.sum()),original_size=list(original.size),
            output_kind='real_text_prediction',image_encode_ms=em,text_forward_ms=tm,stage2_model_executed=False)
        dump(out/f'checkpoints/{vid}/{sid}.json',dict(sample_id=sid,variant_id=vid,complete=True,record=r,
            file_sha256={relative:sha256_file(out/relative),ip:sha256_file(out/ip)}))
        records[(sid,vid)]=r;metadata['saved_prediction_masks']=len(records);dump(out/'run_metadata.json',metadata)
        print(f'[{len(records)}/305 {sid}] {v["prompt"]} @ {v["confidence_threshold"]}: {int(mask.sum())} pixels; real text forward; committed',flush=True)
        del state,output


def metric(sid,ds,scope,method,gt,pred,source):
    tp=int((gt&pred).sum());fp=int((~gt&pred).sum());fn=int((gt&~pred).sum());tn=int((~gt&~pred).sum())
    return dict(sample_id=sid,dataset_id=ds,scope=scope,method=method,tp=tp,fp=fp,fn=fn,tn=tn,
        gt_pixels=int(gt.sum()),predicted_pixels=int(pred.sum()),iou=tp/(tp+fp+fn) if tp+fp+fn else None,
        dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,prediction_source=source)


def evaluate(out,samples,evidence,cfg,records):
    ev={r['sample_id']:r for r in evidence};metrics=[]
    for s in samples:
        sid=s['sample_id'];ds=s['dataset_id'];shape=tuple(reversed(s['original_size']))
        gt=binary(out/s['gt_path'],shape);base=binary(out/s['baseline_union_path'],shape)
        scope='WebCOOS_full35' if ds==WEB else 'Deepflood_full1040'
        metrics.append(metric(sid,ds,scope,'E14_Union_OR',gt,base,'cached_E14'))
        selected=s['selected_for_new_inference'];predictions={}
        if selected:
            for v in cfg['variants']:
                predictions[v['id']]=binary(out/records[(sid,v['id'])]['mask_path'],shape)
        for v in cfg['variants']:
            vid=v['id']
            fallback=predictions[vid] if ev[sid]['text_empty'] else base
            source='new_text_empty_seed_fallback' if ev[sid]['text_empty'] else 'cached_E14_unchanged'
            metrics.append(metric(sid,ds,scope,vid+'__empty_fallback',gt,fallback,source))
            if ds==WEB:
                metrics.append(metric(sid,ds,scope,vid+'__standalone',gt,predictions[vid],'new_text'))
                metrics.append(metric(sid,ds,scope,vid+'__baseline_OR_new',gt,base|predictions[vid],'deterministic_union_E14_and_new_text'))
            elif selected:
                metrics.append(metric(sid,ds,'Deepflood_empty26_diagnostic',vid+'__standalone',gt,predictions[vid],'new_text_targeted_diagnostic'))
        if ds==DEEP and selected: metrics.append(metric(sid,ds,'Deepflood_empty26_diagnostic','E14_Union_OR',gt,base,'cached_E14'))
    summary={}
    for scope in sorted({r['scope'] for r in metrics}):
        summary[scope]={}
        for method in sorted({r['method'] for r in metrics if r['scope']==scope}):
            rr=[r for r in metrics if r['scope']==scope and r['method']==method]
            tp,fp,fn,tn=[sum(r[k] for r in rr) for k in ['tp','fp','fn','tn']]
            summary[scope][method]=dict(images=len(rr),tp=tp,fp=fp,fn=fn,tn=tn,
                positive_macro_iou=float(np.mean([r['iou'] for r in rr if r['gt_pixels']>0])),
                positive_macro_dice=float(np.mean([r['dice'] for r in rr if r['gt_pixels']>0])),
                pooled_water_iou=tp/(tp+fp+fn) if tp+fp+fn else None,
                pooled_dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                positive_empty=sum(r['gt_pixels']>0 and r['predicted_pixels']==0 for r in rr),
                positive_zero_overlap=sum(r['gt_pixels']>0 and r['tp']==0 for r in rr))
    dump(out/'metrics_per_image.json',metrics)
    dump(out/'metrics_summary.json',dict(phase='post_E14_development_diagnostic',automatic_winner_selection=False,
        no_cross_dataset_headline=True,scopes=summary,
        scope_notes={'Deepflood_full1040':'Full original1040; only26 cached-empty images can change;1014 cached masks strictly unchanged.',
            'Deepflood_empty26_diagnostic':'Prediction-selected failure subset; not an independent test score.',
            'WebCOOS_full35':'All35; standalone, fixed OR, and prediction-empty fallback reported separately.'}))
    changed=[r for r in metrics if r['scope']=='Deepflood_full1040' and r['method']!='E14_Union_OR' and r['prediction_source']!='cached_E14_unchanged']
    if len(changed)!=26*5: raise ValueError('Deepflood fallback scope differs')
    baseline={(r['scope'],r['sample_id']):r for r in metrics if r['method']=='E14_Union_OR'};paired=[]
    for scope,methods in summary.items():
        for method in methods:
            if method=='E14_Union_OR':continue
            rr=[r for r in metrics if r['scope']==scope and r['method']==method]
            d=[r['iou']-baseline[(scope,r['sample_id'])]['iou'] for r in rr]
            paired.append(dict(scope=scope,method=method,baseline='E14_Union_OR',n=len(d),mean_delta=float(np.mean(d)),
                improved=sum(x>1e-12 for x in d),degraded=sum(x<-1e-12 for x in d),unchanged=sum(abs(x)<=1e-12 for x in d)))
    dump(out/'paired_changes.json',paired)
    html_rows=[]
    for scope,methods in summary.items():
        html_rows.append('<h2>'+html.escape(scope)+'</h2><table><tr><th>方法</th><th>图数</th><th>逐图水IoU</th><th>累计水IoU</th><th>空预测</th></tr>')
        for method,m in methods.items(): html_rows.append(f'<tr><td>{html.escape(method)}</td><td>{m["images"]}</td><td>{100*m["positive_macro_iou"]:.3f}%</td><td>{100*m["pooled_water_iou"]:.3f}%</td><td>{m["positive_empty"]}</td></tr>')
        html_rows.append('</table>')
    (out/'report.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E15 seed diagnostic</title><style>body{font:16px/1.8 sans-serif;max-width:1200px;margin:30px auto;padding:15px}table{border-collapse:collapse}th,td{border:1px solid #ccc;padding:8px}th{background:#eef4f7}</style><h1>E15 前景种子诊断</h1><p>这是查看E14结果后的开发诊断。固定五种配置；GT只参与评价；不自动按GT挑选每图结果。Deepflood全1040与空预测26张诊断子集分开报告。无水图误报不能由本批全正例数据估计。</p>'+''.join(html_rows)+'</html>',encoding='utf-8')
    return summary


def collect(out):
    target=out.parent/(out.name+'_feedback.zip');temp=target.with_suffix('.tmp.zip')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and '.tmp' not in p.name: z.write(p,'run/'+p.relative_to(out).as_posix())
        for p in sorted(BUNDLE.rglob('*')):
            if p.is_file() and p.parts[-2]!='logs' and '__pycache__' not in p.parts and p.suffix!='.zip':
                z.write(p,'implementation/'+p.relative_to(BUNDLE).as_posix())
    temp.replace(target);return target


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--project-root',type=Path,default=PROJECT)
    ap.add_argument('--baseline',type=Path);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--config',type=Path,default=BUNDLE/'configs/experiment.json')
    ap.add_argument('--resume',action='store_true');ap.add_argument('--evaluate-only',action='store_true');args=ap.parse_args(argv)
    cfg=read(args.config);validate_config(cfg);out=args.output.resolve();previous=read(out/'run_metadata.json') if (out/'run_metadata.json').is_file() else None
    if previous and not (args.resume or args.evaluate_only):raise ValueError('Output exists; use --resume')
    if args.evaluate_only and previous is None:raise ValueError('No existing run to evaluate')
    baseline=(args.baseline or (Path(previous['baseline_dir']) if previous else args.project_root/'outputs'/BASE_NAME)).resolve()
    samples,evidence,selected,bi=load_baseline(baseline,cfg)
    identity=dict(config_sha256=canonical_sha(cfg),baseline=bi,scripts_sha256=code_identity())
    if previous:
        if previous['identity']!=identity:raise ValueError('Resume inputs/config/code/baseline differs; no results changed')
        for relative,digest in read(out/'copied_input_hashes.json').items():
            if sha256_file(within(out,relative))!=digest:raise ValueError(f'Saved input changed: {relative}')
        local=read(out/'samples_used.json')['samples'];records=restore(out,selected,cfg);metadata=previous
        if metadata.get('inflight_call'):metadata.setdefault('interrupted_inflight_calls',[]).append(metadata.pop('inflight_call'))
        metadata['inflight_call']=None
    else:
        if out.exists() and any(out.iterdir()):raise ValueError('New output must be empty')
        out.mkdir(parents=True,exist_ok=True);local=prepare(out,samples,evidence,selected);records={}
        metadata=dict(experiment_id=cfg['experiment_id'],phase=cfg['phase'],baseline_dir=str(baseline),project_root=str(args.project_root.resolve()),
            identity=identity,started_at=now(),run_status='initializing',model_executed=False,planned_images=61,planned_prediction_masks=305,
            planned_image_encodes=305,planned_text_forwards=305,joint_forward_calls=0,saved_prediction_masks=0,sessions=[],inflight_call=None,**{k:0 for k in COUNTERS})
        dump(out/'config_used.json',cfg)
    starts={k:metadata[k] for k in COUNTERS};metadata['sessions'].append(dict(started_at=now(),mode='evaluate_only' if args.evaluate_only else 'infer',restored_predictions=len(records)))
    t=time.perf_counter();error=None
    try:
        if not args.evaluate_only:infer(args.project_root,out,samples,set(selected),cfg,metadata,records)
        if len(records)!=305:raise RuntimeError(f'Only{len(records)}/305 committed predictions; no complete-dataset score generated')
        evaluate(out,local,evidence,cfg,records);metadata['run_status']='completed'
        if 'error' in metadata:metadata.setdefault('recovered_errors',[]).append(dict(recovered_at=now(),error=metadata.pop('error')))
        if (out/'error.txt').exists():
            target=out/f'history/session_{len(metadata["sessions"]):04d}_error.txt';target.parent.mkdir(exist_ok=True);(out/'error.txt').rename(target)
    except BaseException as exc:
        if isinstance(exc,(SystemExit,GeneratorExit)):raise
        error=exc;metadata.update(run_status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=f'{type(exc).__name__}: {exc}')
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
    metadata['saved_prediction_masks']=len(records);metadata['finished_at']=now()
    metadata['sessions'][-1].update(finished_at=now(),wall_seconds=time.perf_counter()-t,new_calls={k:metadata[k]-starts[k] for k in COUNTERS})
    dump(out/'records.json',list(records.values()));dump(out/'run_metadata.json',metadata)
    feedback=collect(out);print(f'FEEDBACK_ZIP={feedback}',flush=True);print(f'REPORT={out/"report.html"}',flush=True);print(f'RESUME_DIR={out}',flush=True)
    if error:print(f'NOT COMPLETE: {type(error).__name__}: {error}',file=sys.stderr);return 130 if isinstance(error,KeyboardInterrupt) else 2
    print('DONE:305 real text predictions; WebCOOS35, Deepflood1040 and targeted26 reported separately.',flush=True);return 0

if __name__=='__main__':sys.exit(main())
