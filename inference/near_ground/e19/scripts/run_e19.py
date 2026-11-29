#!/usr/bin/env python3
"""E19: actual pinned SAM3 inference; no installer, downloads, label-derived prompts, or invented scores.

Modes:
  meta: Meta processor DEFAULT 0.5, short text 'water', no box / tuning.
  boxes: fixed 48 CVFD, flood water@0.3 seed and 0/5/10% padding × top 1/3 boxes.

GT is read for validation and evaluation, never to select model prompts or boxes.
"""
from __future__ import annotations
import argparse, csv, hashlib, html, json, os, sys, time, traceback, zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from PIL import Image
from abcd_geometry import extract_component_boxes
from abcd_sam3_adapter import refine_with_boxes, snapshot_output
from roadwater_geometry import clone_text_state
from roadwater_runtime import validate_runtime, sha256_file

ROOT=Path(__file__).resolve().parents[1]
PROJECT=Path.cwd()
CONFIG={'sam3_commit':'f92a5efc4001ebfe9d050d43e61f6fb10e02d73c',
 'checkpoint':'checkpoints/sam3/sam3.pt', 'checkpoint_bytes':3450062241,
 'checkpoint_sha256':'9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e',
 'precision':'bfloat16', 'resolution':1008, 'seed':20261112}


def dump(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); p=path.with_name(path.name+'.tmp')
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8'); os.replace(p,path)
def load(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def ensure_inside(root,rel):
    root=Path(root).resolve(); p=(root/rel).resolve()
    if not p.is_relative_to(root): raise ValueError(f'Input path escapes manifest directory: {rel}')
    return p


def load_manifest(path,datasets,selected):
    path=Path(path).resolve(); obj=load(path); entries=obj if isinstance(obj,list) else obj['samples']
    selected_map=None
    if selected:
        selected_list=load(selected)['selected']; selected_map={s['sample_id']:s for s in selected_list}
        if len(selected_map)!=48: raise ValueError('E19 fixed list must contain exactly48 different IDs')
    samples=[]; seen=set()
    for s in entries:
        ds=str(s.get('dataset_id',s.get('dataset','')))
        if ds.startswith('CVFD_'):ds='CVFD'
        if datasets and ds not in datasets: continue
        sid=s['sample_id']; key=(ds,sid)
        if selected_map is not None and sid not in selected_map: continue
        if key in seen: raise ValueError('Duplicate sample identifier '+str(key))
        seen.add(key)
        image=ensure_inside(path.parent,s['image_path'])
        gt=ensure_inside(path.parent,s.get('gt_path',s.get('label_path')))
        image_sha=s.get('image_sha256',s.get('sha256'))
        gt_sha=s.get('gt_sha256',s.get('label_sha256'))
        if not image_sha or not gt_sha: raise ValueError('Manifest needs image and GT SHA256')
        if selected_map is not None:
            fixed=selected_map[sid]
            if image_sha!=fixed['image_sha256'] or gt_sha!=fixed['gt_sha256']:
                raise ValueError('Fixed48 source identity mismatch: '+sid)
        if not image.is_file() or not gt.is_file(): raise FileNotFoundError(f'{sid}: missing RGB or source GT')
        if sha256_file(image)!=image_sha or sha256_file(gt)!=gt_sha:
            raise ValueError(f'{sid}: RGB/GT hash differs from pinned manifest')
        with Image.open(image) as im:
            if im.size!=(s['width'],s['height']):raise ValueError(f'{sid}: RGB dimensions differ')
        with Image.open(gt) as im: label=np.asarray(im)
        if label.shape!=(s['height'],s['width']):raise ValueError(f'{sid}: source GT dimensions differ')
        encoding=s.get('gt_encoding','zero_one')
        if encoding=='zero_one':
            if not np.isin(label,[0,1,255]).all(): raise ValueError(f'{sid}: invalid GT values')
            gt_water=1
            gt_ignore=(label==255)
        elif encoding=='zero_255':
            if not np.isin(label,[0,255]).all():raise ValueError(f'{sid}: invalid 0/255 GT')
            gt_water=255;gt_ignore=np.zeros_like(label,dtype=bool)
        else: raise ValueError('Unknown GT encoding: '+str(encoding))
        if (~gt_ignore).sum()==0: raise ValueError('GT has no valid pixels')
        samples.append({'sid':sid,'dataset':ds,'image':image,'gt':gt,'width':int(s['width']),
                        'height':int(s['height']),'image_sha256':image_sha,'gt_sha256':gt_sha,
                        'encoding':encoding,'gt_water_value':gt_water})
    if selected_map is not None and set(s['sid'] for s in samples)!=set(selected_map):
        raise ValueError('Fixed48 entries not all present in manifest')
    if not samples:raise ValueError('No eligible samples')
    samples.sort(key=lambda s:(s['dataset'],s['sid']))
    return samples


def read_gt(s):
    with Image.open(s['gt']) as im: a=np.asarray(im)
    return a==s['gt_water_value'],(a!=255 if s['encoding']=='zero_one' else np.ones_like(a,dtype=bool))

def metrics(pred,s):
    water,valid=read_gt(s)
    if pred.shape!=water.shape:raise ValueError('Pred/GT original coordinate size mismatch')
    tp=int((pred&water&valid).sum());fp=int((pred&~water&valid).sum())
    fn=int((~pred&water&valid).sum());tn=int((~pred&~water&valid).sum())
    den=tp+fp+fn
    return {'tp':tp,'fp':fp,'fn':fn,'tn':tn,'valid_pixels':int(valid.sum()),
      'gt_water_pixels':tp+fn,'pred_water_pixels':int((pred&valid).sum()),
      'iou':tp/den if den else None,'dice':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
      'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None}

def save_mask(p,m):
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.tmp')
    Image.fromarray((m.astype('uint8')*255)).save(temp,format='PNG')
    os.replace(temp,p)

def load_mask(p,s):
    with Image.open(p) as im:a=np.asarray(im)
    if a.shape!=(s['height'],s['width']) or not np.isin(a,[0,255]).all():
        raise ValueError(f'Invalid mask: {p}')
    return a==255


def methods(mode):
    if mode=='meta':return ['Meta_water_c050_default']
    ms=['flood_water_c030_seed']
    for pad in [0,5,10]:
        for k in [1,3]:
            code=f'k{k}_pad{pad:02d}'
            ms.extend([f'box_{code}',f'keep_{code}'])
    return ms


def identity(out,mode,samples):
    return {'experiment':'E19_CVFD_META_BASELINE_AND_BOX_SENSITIVITY',
      'mode':mode,'config':CONFIG,
      'default_baseline':{'prompt':'water','confidence_threshold':0.5,'sam3_processor_argument_omitted':True,'no_boxes':True},
      'box_sensitivity':{'prompt':'flood water','confidence_threshold':0.3,'max_boxes':[1,3],
          'padding_fraction':[0.0,0.05,0.10],'min_area_px':64,'min_area_fraction':0.0001},
      'methods':methods(mode),
      'samples':[{k:s[k] for k in ['sid','dataset','image_sha256','gt_sha256','width','height','encoding']} for s in samples],
      'runner_sha256':sha256_file(Path(__file__))}

def check_run(out,signature):
    out.mkdir(parents=True,exist_ok=True); p=out/'identity.json'
    if p.is_file():
        if load(p)!=signature:raise ValueError('Existing E19 output identity differs; use new --output folder')
    else:
        if list((out/'checkpoints').glob('*.json')):raise ValueError('Existing checkpoints without identity')
        dump(p,signature)

def restored(out,samples,mode):
    found={}; wanted=set(methods(mode)); lookup={s['sid']:s for s in samples}
    for ckpt in sorted((out/'checkpoints').glob('*.json')):
        d=load(ckpt);sid=d['sid']
        if sid not in lookup:raise ValueError(f'Unexpected checkpoint {sid}')
        if not d.get('complete'): raise ValueError('Partial checkpoint marked incomplete')
        rr=d['records']; s=lookup[sid]
        if len(rr)!=len(wanted) or {x['method'] for x in rr}!=wanted:raise ValueError(f'Incomplete checkpoint: {sid}')
        for r in rr:
            p=ensure_inside(out,r['mask']);
            if sha256_file(p)!=r['mask_sha256']:raise ValueError(f'Edited/missing mask {p}')
            if metrics(load_mask(p,s),s)!=r['metrics']:raise ValueError(f'Cached metric mismatch {sid}')
        found[sid]=rr
    return found


def run_gpu(mode,samples,project,out,completed):
    if len(completed)==len(samples):return
    torch,builder,Processor,checkpoint,info=validate_runtime(project,CONFIG)
    torch.manual_seed(CONFIG['seed']);np.random.seed(CONFIG['seed']%2**32)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    model=builder(device='cuda',eval_mode=True,checkpoint_path=str(checkpoint),load_from_HF=False,
                  enable_inst_interactivity=False,compile=False);model.eval()
    if mode=='meta':
        processor=Processor(model,resolution=1008,device='cuda') # Meta native default, NO threshold override
        if abs(float(processor.confidence_threshold)-0.5)>1e-8:
            raise RuntimeError('Pinned official default confidence is not 0.5')
    else:
        processor=Processor(model,resolution=1008,device='cuda',confidence_threshold=0.3)
    dump(out/'runtime.json',{**info,'real_model':True,'processor_default_confidence_0_5':mode=='meta',
       'actual_threshold':float(processor.confidence_threshold),'label_used_only_for_evaluation':True})
    for n,s in enumerate(samples,1):
        sid=s['sid']
        if sid in completed:continue
        with Image.open(s['image']) as im:image=im.convert('RGB')
        rowlist=[]; masks={}
        def record(method,mask,elapsed_ms=0.0,boxes=None,extra=None):
            p=out/'masks'/method/(sid+'.png')
            save_mask(p,mask); r={'dataset':s['dataset'],'sid':sid,'method':method,
                 'image_sha256':s['image_sha256'],'gt_sha256':s['gt_sha256'],
                 'mask':str(p.relative_to(out)),'mask_sha256':sha256_file(p),
                 'gt_binary_sha256':hashlib.sha256(np.ascontiguousarray(read_gt(s)[0],dtype=np.uint8).tobytes()).hexdigest(),
                 'metrics':metrics(mask,s),'forward_ms':round(elapsed_ms,3),
                 'n_boxes':len(boxes) if boxes is not None else 0}
            if extra:r.update(extra)
            rowlist.append(r);masks[method]=mask.copy()
        try:
            with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
                torch.cuda.synchronize(); begin=time.perf_counter()
                state=processor.set_image(image)
                torch.cuda.synchronize(); encode_ms=(time.perf_counter()-begin)*1000
                text='water' if mode=='meta' else 'flood water'
                torch.cuda.synchronize();begin=time.perf_counter()
                output=processor.set_text_prompt(prompt=text,state=state)
                torch.cuda.synchronize(); text_ms=(time.perf_counter()-begin)*1000
                seed,inst=snapshot_output(output,torch,(s['height'],s['width']))
                if mode=='meta':
                    record('Meta_water_c050_default',seed,encode_ms+text_ms,
                           extra={'prompt':'water','confidence':0.5,'official_default':True,'n_instances':inst['num_instances']})
                else:
                    record('flood_water_c030_seed',seed,encode_ms+text_ms,
                           extra={'prompt':'flood water','confidence':0.3,'stage':'text'})
                    box_descriptions={}
                    for pad in [0,5,10]:
                        for k in [1,3]:
                            code=f'k{k}_pad{pad:02d}'
                            proposal=extract_component_boxes(seed,min_area_px=64,min_area_fraction=.0001,
                                                             max_boxes=k,padding_fraction=pad/100.)
                            boxes=proposal['boxes'];box_descriptions[code]=proposal
                            if boxes:
                                fork=clone_text_state(state)
                                torch.cuda.synchronize();start=time.perf_counter()
                                result=refine_with_boxes(processor,fork,boxes,torch,'flood water')
                                torch.cuda.synchronize();elapsed_ms=(time.perf_counter()-start)*1000
                                refined,_=snapshot_output(result,torch,(s['height'],s['width']))
                                status='executed'
                                del fork,result
                            else:
                                refined=seed.copy();elapsed_ms=0.0
                                status='skipped_empty_seed' if not seed.any() else 'skipped_no_eligible_components'
                            record('box_'+code,refined,elapsed_ms,boxes,
                                   extra={'stage':'joint','status':status,'padding_fraction':pad/100.,'max_boxes':k})
                            record('keep_'+code,seed|refined,0.0,boxes,
                                   extra={'stage':'seed_union','status':status,'padding_fraction':pad/100.,'max_boxes':k,
                                          'added_water_pixels':int((refined&~seed).sum())})
                    dump(out/'boxes'/f'{sid}.json',box_descriptions)
            dump(out/'checkpoints'/f'{sid}.json',{'sid':sid,'complete':True,'records':rowlist})
            completed[sid]=rowlist
            print(f'[{n}/{len(samples)} {sid}] {mode}: '+ ' '.join(f'{r["method"]}={r["metrics"]["iou"]:.3f}' if r['metrics']['iou'] is not None else f'{r["method"]}=NA' for r in rowlist[:3]),flush=True)
            del image,state,output,seed,inst
        except Exception:
            # remove noncommitted masks before retry; checkpoint is written only after complete image
            for r in rowlist:
                (out/r['mask']).unlink(missing_ok=True)
            raise


def summarize(out,samples,completed,mode):
    records=[r for s in samples for r in completed.get(s['sid'],[])]
    fields=['dataset','sid','method','image_sha256','gt_sha256','gt_binary_sha256','iou','dice','precision','recall','tp','fp','fn','tn','gt_water_pixels','pred_water_pixels','forward_ms','n_boxes','status']
    with (out/'per_image.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in records:w.writerow({k:r.get('metrics',{}).get(k,r.get(k,'')) for k in fields})
    table=[]
    for ds in sorted({s['dataset'] for s in samples}):
        for m in methods(mode):
            rr=[r for r in records if r['dataset']==ds and r['method']==m]
            if not rr:continue
            mm=[r['metrics'] for r in rr];positive=[x for x in mm if x['gt_water_pixels']>0]
            po={k:sum(x[k] for x in mm) for k in ['tp','fp','fn','tn']}
            denom=po['tp']+po['fp']+po['fn']
            table.append({'dataset':ds,'method':m,'n_completed':len(rr),'n_expected':sum(s['dataset']==ds for s in samples),
               'positive_mean_iou':float(np.mean([x['iou'] for x in positive])) if positive else None,
               'pooled_iou':po['tp']/denom if denom else None,
               'precision':po['tp']/(po['tp']+po['fp']) if po['tp']+po['fp'] else None,
               'recall':po['tp']/(po['tp']+po['fn']) if po['tp']+po['fn'] else None,
               'tp':po['tp'],'fp':po['fp'],'fn':po['fn'],'tn':po['tn'],
               'real_joint_forwards':sum(r.get('status')=='executed' for r in rr),
               'forward_ms_sum':round(sum(r['forward_ms'] for r in rr),1)})
    with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        keys=list(table[0]) if table else [];w=csv.DictWriter(f,fieldnames=keys)
        if keys:w.writeheader();w.writerows(table)
    dump(out/'summary.json',{'mode':mode,'n_complete':len(completed),'n_expected':len(samples),
       'partial':len(completed)!=len(samples),'summary':table,
       'scope':'CVFD selection previously evaluated; retrospective sensitivity, NOT independent hold-out' if mode=='boxes'
               else 'Official default prompt/threshold; all samples in selected manifest'})
    parts=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>E19 Actual SAM3 Results</title>',
      '<style>body{font:15px/1.65 system-ui;max-width:1140px;margin:35px auto;color:#182430}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:8px;text-align:left}a{color:#2563eb}</style>',
      f'<h1>E19 — {html.escape(mode)} 实测结果</h1>',f'<p>完成 {len(completed)}/{len(samples)}；模式 {html.escape(mode)}。'+
      ('Meta 官方 Sam3Processor 默认阈值 0.5；water单词；无几何框、无回退。' if mode=='meta' else
       'CVFD固定48张，flood water@0.3，扩边0/5/10%，1/3框；GT仅评价；本组不是独立泛化测试。')+'</p>',
      '<p><a href="summary.csv">下载汇总CSV</a>｜<a href="per_image.csv">逐图指标</a>｜<a href="summary.json">完整统计</a></p>',
      '<table><tr><th>数据</th><th>方法</th><th>完成</th><th>有水图平均IoU</th><th>累计IoU</th><th>Precision</th><th>Recall</th></tr>']
    pct=lambda x: '—' if x is None else f'{100*x:.2f}%'
    for r in table:
        parts.append(f'<tr><td>{html.escape(r["dataset"])}</td><td>{html.escape(r["method"])}</td><td>{r["n_completed"]}/{r["n_expected"]}</td><td>{pct(r["positive_mean_iou"])}</td><td>{pct(r["pooled_iou"])}</td><td>{pct(r["precision"])}</td><td>{pct(r["recall"])}</td></tr>')
    parts.append('</table></html>');(out/'report.html').write_text('\n'.join(parts),encoding='utf-8')


def feedback(out,mode,samples):
    path=out.parent/(out.name+'_feedback.zip'); tmp=path.with_name(path.name+'.tmp')
    # Feedback is small and self-contained; does not include model weights, source RGB, GT or previous runs.
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.rglob('*')):
            if not p.is_file() or p.suffix=='.tmp':continue
            if p.name=='report.html' or p.name.endswith('.csv') or p.name.endswith('.json') or p.suffix=='.png':
                z.write(p,Path('run')/p.relative_to(out))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip():raise RuntimeError('Feedback zip verification failed')
    os.replace(tmp,path)
    return path


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--mode',choices=['meta','boxes'],required=True)
    a.add_argument('--manifest',type=Path,required=True)
    a.add_argument('--project',type=Path,default=PROJECT)
    a.add_argument('--output',type=Path,required=True)
    a.add_argument('--datasets',nargs='*',default=[])
    a.add_argument('--fixed48',type=Path,default=ROOT/'configs/fixed48.json')
    a.add_argument('--validate-only',action='store_true')
    args=a.parse_args();out=args.output.resolve()
    samples=load_manifest(args.manifest,set(args.datasets),args.fixed48 if args.mode=='boxes' else None)
    if args.mode=='boxes' and (len(samples)!=48 or set(s['dataset'] for s in samples)!={'CVFD'}):
        raise ValueError('E19 box sweep must use CVFD fixed48')
    if args.validate_only:
        print(json.dumps({'validation':'ok','mode':args.mode,'images':len(samples),
            'model_executed':False,'expected_methods':methods(args.mode)},ensure_ascii=False,indent=2));return
    signature=identity(out,args.mode,samples);check_run(out,signature)
    completed=restored(out,samples,args.mode)
    try:
        run_gpu(args.mode,samples,args.project,out,completed)
        summarize(out,samples,completed,args.mode)
        if len(completed)!=len(samples):raise ValueError('Incomplete inference; full-set result forbidden')
        z=feedback(out,args.mode,samples)
        print(f'DONE: {len(completed)}/{len(samples)}; mode={args.mode}\nREPORT={out/"report.html"}\nFEEDBACK_ZIP={z}\nRESUME_DIR={out}',flush=True)
    except Exception:
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        print('E19 FAILED; completed checkpoints preserved, rerun the same command.\n'+traceback.format_exc(),file=sys.stderr)
        raise

if __name__=='__main__':main()
