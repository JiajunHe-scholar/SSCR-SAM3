"""Whole-original-image metrics and independent prompt screening; no GT routing."""
from __future__ import annotations
from collections import defaultdict
import csv
import html
import json
from pathlib import Path
import numpy as np
from e14_io import dump, binary, save_mask
from roadwater_runtime import sha256_file
from e16_protocol import DEV_VARIANTS, E14_METHODS

FIXED_METHODS=['water_c030','flood_water_c030','Text_OR_c030','Union_OR_c030',
               'water_c010','flood_water_c010','Text_OR_c010',
               'Union_OR_c030_empty_fallback_water_c010']
BASE_ALIAS=dict(zip(E14_METHODS,FIXED_METHODS[:4]))

def metric(sid,scope,method,gt,pred,mask_path,origin):
    tp=int(np.count_nonzero(gt&pred));fp=int(np.count_nonzero(~gt&pred));fn=int(np.count_nonzero(gt&~pred))
    return dict(sample_id=sid,scope=scope,method=method,tp=tp,fp=fp,fn=fn,tn=int(gt.size-tp-fp-fn),
        gt_pixels=int(gt.sum()),predicted_pixels=int(pred.sum()),total_pixels=int(gt.size),
        iou=tp/(tp+fp+fn) if tp+fp+fn else None,dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
        mask_path=mask_path,prediction_origin=origin)

def aggregate(rows):
    tp,fp,fn,tn=[sum(r[k] for r in rows) for k in ['tp','fp','fn','tn']]
    pos=[r for r in rows if r['gt_pixels']>0];vals=np.array([r['iou'] for r in pos],dtype=float)
    return dict(images=len(rows),positive_images=len(pos),negative_images=len(rows)-len(pos),
        tp=tp,fp=fp,fn=fn,tn=tn,positive_macro_iou=float(vals.mean()) if len(vals) else None,
        positive_macro_dice=float(np.mean([r['dice'] for r in pos])) if pos else None,
        pooled_water_iou=tp/(tp+fp+fn) if tp+fp+fn else None,
        pooled_dice=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
        median_positive_iou=float(np.median(vals)) if len(vals) else None,
        positive_empty=sum(r['predicted_pixels']==0 for r in pos),
        positive_zero_overlap=sum(r['tp']==0 for r in pos),
        negative_false_positive_images=sum(r['gt_pixels']==0 and r['predicted_pixels']>0 for r in rows),
        iou_ge_50=int(np.count_nonzero(vals>=.5)),iou_ge_80=int(np.count_nonzero(vals>=.8)),
        iou_ge_90=int(np.count_nonzero(vals>=.9)))

def csv_write(path,rows):
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        if rows:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def evaluate(out,samples,selection,cfg,bank,records,metadata):
    out=Path(out);authors=set(selection['author208']);dev=set(selection['development120']);rows=[];hashes={}
    for n,s in enumerate(samples,1):
        sid=s['sample_id'];shape=tuple(reversed(s['original_size']));gt=binary(out/s['gt_path'],shape)
        masks={};paths={};origins={}
        for old,new in BASE_ALIAS.items():
            paths[new]=s['cached_masks'][old];masks[new]=binary(out/paths[new],shape);origins[new]='validated_E14_cache'
        for name in ['water_c010','flood_water_c010']:
            r=records[(sid,name)];paths[name]=r['mask_path'];masks[name]=binary(out/paths[name],shape);origins[name]=r['output_kind']
        masks['Text_OR_c010']=masks['water_c010']|masks['flood_water_c010']
        fallback='Union_OR_c030_empty_fallback_water_c010'
        masks[fallback]=masks['water_c010'] if not masks['Text_OR_c030'].any() else masks['Union_OR_c030']
        for method in ['Text_OR_c010',fallback]:
            paths[method]=save_mask(out,f'derived/{method}/{sid}.png',masks[method])
            hashes[paths[method]]=sha256_file(out/paths[method]);origins[method]='fixed_boolean_derivation_no_model_forward'
        scopes=['Deepflood_full1040']
        if sid in authors:scopes.append('Deepflood_author208_original_GT')
        if sid in dev:scopes.append('Deepflood_dev120_fixed_controls')
        for scope in scopes:
            for method in FIXED_METHODS:
                rows.append(metric(sid,scope,method,gt,masks[method],paths[method],origins[method]))
        if sid in dev:
            for v in DEV_VARIANTS:
                method=v['id']
                if method in masks:p=masks[method];path=paths[method];origin=origins[method]
                else:
                    r=records[(sid,method)];path=r['mask_path'];p=binary(out/path,shape);origin=r['output_kind']
                rows.append(metric(sid,'Deepflood_dev120_prompt_screen',method,gt,p,path,origin))
        if n==1 or n%100==0 or n==len(samples):print(f'Evaluation {n}/{len(samples)}; same original GT and all original pixels',flush=True)
    groups=defaultdict(list)
    for r in rows:groups[(r['scope'],r['method'])].append(r)
    summary={}
    for (scope,method),rr in groups.items():summary.setdefault(scope,{})[method]=aggregate(rr)
    expected={'Deepflood_full1040':(1040,8),'Deepflood_author208_original_GT':(208,8),
              'Deepflood_dev120_fixed_controls':(120,8),'Deepflood_dev120_prompt_screen':(120,18)}
    for scope,(n,k) in expected.items():
        if len(summary[scope])!=k or any(x['images']!=n for x in summary[scope].values()):
            raise ValueError(f'Incomplete evaluation scope: {scope}; complete-scope report not generated')
    paired=[]
    for scope,methods in summary.items():
        for reference in ['water_c030','water_c010']:
            if reference not in methods:continue
            br={r['sample_id']:r for r in groups[(scope,reference)]}
            for method in methods:
                if method==reference:continue
                pairs=[(r,br[r['sample_id']]) for r in groups[(scope,method)]]
                dd=[r['iou']-b['iou'] for r,b in pairs if r['iou'] is not None and b['iou'] is not None]
                paired.append(dict(scope=scope,method=method,reference=reference,paired_images=len(dd),
                    mean_iou_delta=float(np.mean(dd)) if dd else None,
                    improved=sum(x>1e-12 for x in dd),degraded=sum(x<-1e-12 for x in dd),unchanged=sum(abs(x)<=1e-12 for x in dd)))
    prompt_rows=[];results_bank=json.loads(json.dumps(bank))
    for v,item in zip(DEV_VARIANTS,results_bank['prompts']):
        scores=summary['Deepflood_dev120_prompt_screen'][v['id']]
        item['this_run_status']='evaluated_on_fixed_same_dev120_at_confidence_0.3'
        item['this_run_scores']=scores
        prompt_rows.append(dict(level=v['level'],prompt=v['prompt'],variant_id=v['id'],confidence_threshold=.3,
            images=120,positive_macro_iou=scores['positive_macro_iou'],pooled_water_iou=scores['pooled_water_iou'],
            positive_macro_dice=scores['positive_macro_dice'],precision=scores['precision'],recall=scores['recall'],
            empty_predictions=scores['positive_empty'],iou_ge_50=scores['iou_ge_50'],iou_ge_80=scores['iou_ge_80'],
            deployment_status=item['deployment_status'],prediction_origin='validated_E14_cache' if v['id'] in ['water_c030','flood_water_c030'] else 'E16_real_text_forward'))
    notes=dict(phase=cfg['phase'],automatic_winner_selection=False,automatic_scene_routing_implemented=False,
        all_original_pixels=True,original_GT_unchanged=True,all1040_previously_exposed=True,
        author_subset_note='Author repository test filenames mapped to208 originalGT images; retrospective subset, not a newly unseen test or a complete reproduction of author training.',
        development_note='120 IDs chosen by SHA256(str(20261115)+sample_id) from832 outside author208; no GT score or prediction enters selection.',
        candidate_note='All18 prompts evaluated independently on the same120 at0.3; inactive candidates never enter the fixed8 methods.',
        timing_note='Cached E14/E15 outputs and E16 real calls counted separately. Cached fixed methods do not provide a fresh end-to-end latency benchmark.',
        empty_empty_iou='undefined (null); excluded from positive-image macroIoU; no arbitrary perfect score')
    dump(out/'metrics_per_image.json',rows);dump(out/'metrics_summary.json',dict(notes=notes,scopes=summary))
    dump(out/'paired_changes.json',paired);dump(out/'prompt_comparison.json',prompt_rows)
    dump(out/'prompt_bank_results.json',results_bank)
    csv_write(out/'metrics_per_image.csv',rows);csv_write(out/'prompt_comparison.csv',prompt_rows)
    flat=[dict(scope=scope,method=method,**score) for scope,methods in summary.items() for method,score in methods.items()]
    csv_write(out/'metrics_summary.csv',flat)
    write_html(out,summary,prompt_rows,metadata,notes)
    for name in ['metrics_per_image.json','metrics_summary.json','paired_changes.json','prompt_comparison.json',
                 'prompt_bank_results.json','metrics_per_image.csv','prompt_comparison.csv','metrics_summary.csv','report.html']:
        hashes[name]=sha256_file(out/name)
    dump(out/'evaluation_hashes.json',hashes)
    return summary

def write_html(out,summary,prompt_rows,metadata,notes):
    esc=html.escape;pct=lambda x:'—' if x is None else f'{100*x:.3f}%'
    blocks=[]
    for scope,methods in summary.items():
        if scope.endswith('prompt_screen'):continue
        blocks.append('<h2>'+esc(scope)+'</h2><table><tr><th>固定方法</th><th>N</th><th>逐图水域IoU</th><th>累计水域IoU</th><th>Dice</th><th>空预测</th><th>IoU≥80%</th></tr>')
        for name,x in methods.items():
            blocks.append(f'<tr><td>{esc(name)}</td><td>{x["images"]}</td><td>{pct(x["positive_macro_iou"])}</td><td>{pct(x["pooled_water_iou"])}</td><td>{pct(x["positive_macro_dice"])}</td><td>{x["positive_empty"]}</td><td>{x["iou_ge_80"]}</td></tr>')
        blocks.append('</table>')
    blocks.append('<h2>三级候选词：同120张、同0.3阈值</h2><table><tr><th>层级</th><th>提示词</th><th>N</th><th>逐图IoU</th><th>累计IoU</th><th>空预测</th><th>部署状态</th></tr>')
    for r in prompt_rows:
        blocks.append(f'<tr><td>L{r["level"]}</td><td>{esc(r["prompt"])}</td><td>{r["images"]}</td><td>{pct(r["positive_macro_iou"])}</td><td>{pct(r["pooled_water_iou"])}</td><td>{r["empty_predictions"]}</td><td>{esc(r["deployment_status"])}</td></tr>')
    blocks.append('</table>')
    counters={k:metadata.get(k,0) for k in ['cached_E14_mask_files','reused_E15_prediction_masks','saved_prediction_masks','image_encode_calls','text_forward_calls','image_encode_attempts','text_forward_attempts']}
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>E16公平对照与三级提示筛选</title><style>body{font:15px/1.75 system-ui,sans-serif;max-width:1320px;margin:30px auto;padding:20px;color:#172d3d}h1,h2{color:#123f59}table{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}th,td{padding:8px 10px;border-bottom:1px solid #dce5eb;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eef4f8}tr:nth-child(even){background:#f8fafc}.note{padding:14px;background:#edf4f7;border-left:4px solid #407a98}pre{white-space:pre-wrap}</style><h1>E16：完整公平基线与三级提示筛选</h1><div class="note">固定Deepflood 1040张、原标签、完整原始视野。208张作者公开文件名子集与120张开发集分别报告。全部图像已有历史评测接触，属于回顾性开发。词库按固定18词逐一筛选，不自动改变部署方法。</div>'''
    page+='<h2>真实调用与缓存</h2><pre>'+esc(json.dumps(counters,ensure_ascii=False,indent=2))+'</pre>'
    page+=''.join(blocks)+'<h2>统计口径</h2><pre>'+esc(json.dumps(notes,ensure_ascii=False,indent=2))+'</pre></html>'
    (out/'report.html').write_text(page,encoding='utf-8')
