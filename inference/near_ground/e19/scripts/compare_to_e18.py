#!/usr/bin/env python3
"""Merge completed E19 official Meta 0.5 rows with SAME-IMAGE E18 records.

Strict image and GT identity checks; no performance figures fabricated for missing models.
"""
import argparse,csv,html,json,collections,pathlib

def read_csv(p):
    with open(p,encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser();p.add_argument('--e18',type=pathlib.Path,required=True)
    p.add_argument('--e19',type=pathlib.Path,required=True)
    p.add_argument('--output',type=pathlib.Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    old=read_csv(a.e18);new=read_csv(a.e19)
    if not new:raise ValueError('No E19 results')
    meta={};orig={};issues=[]
    for r in new:
        assert r['method']=='Meta_water_c050_default'
        key=(r['dataset'],r['sid'])
        if key in meta:raise ValueError('Duplicate E19 image')
        meta[key]=r
    for r in old:
        key=(r['dataset_id'],r['sample_id']);orig.setdefault(key,[]).append(r)
    for key,r in meta.items():
        if key not in orig: raise ValueError('E19 image missing from E18: '+str(key))
        for prev in orig[key]:
            if r['image_sha256']!=prev['image_sha256'] or r['gt_binary_sha256']!=prev['gt_binary_sha256']:
                raise ValueError('Source image or GT binary differs between E18 and E19: '+str(key))
            if int(r['tp'])+int(r['fn'])!=int(prev['tp'])+int(prev['fn']):
                raise ValueError('GT-positive count mismatch on '+str(key))
    wanted={'UNet_published_resnet50','DeepLabV3Plus_ADE20K_water_related',
            'SAM3_water_c030','SAM3_flood_water_c030','SAM3_flood_water_c010',
            'Ours_2stage_seed_keep2_empty_water010','Ours_2stage_seed_keep2_c030'}
    grouped=collections.defaultdict(list)
    for key,r in meta.items():
        grouped[(key[0],r['method'])].append(r)
        for oldrow in orig[key]:
            if oldrow['method'] in wanted:grouped[(key[0],oldrow['method'])].append(oldrow)
    expected=collections.Counter(k[0] for k in meta)
    output=[]
    for (ds,method),rr in sorted(grouped.items()):
        if len(rr)!=expected[ds]:
            issues.append(f'Partial method {ds}/{method}: {len(rr)}/{expected[ds]}');continue
        tp=sum(int(x['tp']) for x in rr);fp=sum(int(x['fp']) for x in rr);fn=sum(int(x['fn']) for x in rr)
        ious=[float(x['iou']) for x in rr if x['iou'] not in ('','None','null',None)]
        # This summary only makes an IoU claim if every GT-positive image has a valid IoU.
        if len(ious)!=len(rr):issues.append(f'Undefined negative IoU for {ds}/{method}: {len(ious)}')
        output.append({'dataset':ds,'method':method,'n_images':len(rr),
           'mean_iou':sum(ious)/len(ious) if len(ious)==len(rr) else None,
           'pooled_iou':tp/(tp+fp+fn) if tp+fp+fn else None,
           'precision':tp/(tp+fp) if tp+fp else None,
           'recall':tp/(tp+fn) if tp+fn else None})
    with (a.output/'main_table.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]));w.writeheader();w.writerows(output)
    report={'verified_meta_samples':len(meta),'n_by_dataset':expected,'rows':output,'issues':issues,
            'note':'Same images/same GT. E19 Meta water@0.5 is official default; E18 other methods have published weights / distinct task training.'}
    (a.output/'comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    def pct(x):return '—' if x is None else f'{100*x:.2f}%'
    lines=['<html lang="zh"><meta charset="utf-8"><h1>E19 · Meta默认阈值0.5 与 E18 固定评价清单对比</h1>',
           '<p>全部数值采用同一幅原图、同一套 GT；已逐图验证图像SHA与GT二值SHA一致。不代表所有模型从相同训练任务出发。</p>',
           '<table border="1" cellspacing="0" cellpadding="7"><tr><th>数据集</th><th>方法</th><th>图片数</th><th>逐图IoU</th><th>累计IoU</th><th>Precision</th><th>Recall</th></tr>']
    for v in output:lines.append(f'<tr><td>{html.escape(v["dataset"])}</td><td>{html.escape(v["method"])}</td><td>{v["n_images"]}</td><td>{pct(v["mean_iou"])}</td><td>{pct(v["pooled_iou"])}</td><td>{pct(v["precision"])}</td><td>{pct(v["recall"])}</td></tr>')
    lines.append('</table></html>');(a.output/'report.html').write_text('\n'.join(lines),encoding='utf-8')
    print(f'DONE: Verified {len(meta)} E19 official Meta samples against E18. COMPARISON={a.output/"report.html"}')

if __name__=='__main__':main()
