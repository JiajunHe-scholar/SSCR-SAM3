"""Whole-image, dataset-separated water metrics and a real-results report."""
from __future__ import annotations
import csv
import html
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from e14_io import binary, dump, rgb

METHODS = ['water_T', 'water_B', 'water_U', 'flood_water_T', 'flood_water_B', 'flood_water_U', 'Text_OR', 'Union_OR']
MAIN = ['water_T', 'flood_water_T', 'flood_water_U', 'Text_OR', 'Union_OR']
LABELS = {'water_T': 'water 文本', 'water_B': 'water 自动框', 'water_U': 'water 自动框＋种子保留',
          'flood_water_T': 'flood water 文本', 'flood_water_B': 'flood water 自动框',
          'flood_water_U': 'flood water 自动框＋种子保留', 'Text_OR': '固定双提示：纯文本并集',
          'Union_OR': '固定双提示：完整流程并集'}


def counts(pred, gt):
    tp = int((pred & gt).sum()); fp = int((pred & ~gt).sum()); fn = int((~pred & gt).sum())
    tn = int((~pred & ~gt).sum()); union = tp + fp + fn
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, gt_pixels=int(gt.sum()), pred_pixels=int(pred.sum()),
                iou=tp / union if union else None, dice=2 * tp / (2 * tp + fp + fn) if union else None,
                precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None,
                empty_gt=not bool(gt.any()), empty_prediction=not bool(pred.any()))


def _mean(values):
    return float(np.mean(values)) if values else None


def summarize(group, planned):
    tp, fp, fn, tn = (sum(r[k] for r in group) for k in ('tp', 'fp', 'fn', 'tn'))
    positive = [r for r in group if not r['empty_gt']]; negative = [r for r in group if r['empty_gt']]
    pp = sum(r['fp'] for r in positive)
    return dict(planned_images=planned, evaluated_images=len(group), complete=len(group) == planned,
        tp=tp, fp=fp, fn=fn, tn=tn,
        pooled_water_iou=tp / (tp + fp + fn) if tp + fp + fn else None,
        pooled_dice=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None,
        positive_images=len(positive), positive_macro_iou=_mean([r['iou'] for r in positive]),
        positive_macro_dice=_mean([r['dice'] for r in positive]),
        positive_only_pooled_iou=tp / (tp + pp + fn) if tp + pp + fn else None,
        positive_empty=sum(r['empty_prediction'] for r in positive),
        positive_zero_overlap=sum(r['tp'] == 0 for r in positive),
        negative_images=len(negative), negative_false_alarm_images=sum(not r['empty_prediction'] for r in negative),
        negative_correct_empty_rate=_mean([float(r['empty_prediction']) for r in negative]),
        all_image_macro_iou_empty_equal_1=_mean([1.0 if r['iou'] is None else r['iou'] for r in group]))


def evaluate(out, samples, records):
    out = Path(out); by_id = {s['sample_id']: s for s in samples}; rows = []
    for record in records:
        if record.get('status') != 'ok': continue
        sample = by_id[record['sample_id']]; shape = tuple(reversed(sample['original_size']))
        gt = binary(sample['gt_path'], shape); pred = binary(out / record['mask_path'], shape)
        rows.append(dict(sample_id=sample['sample_id'], dataset_id=sample['dataset_id'], method=record['method'],
                         evaluation_scope='full_original_image_all_pixels', **counts(pred, gt)))
    if len({(r['sample_id'], r['method']) for r in rows}) != len(rows): raise ValueError('Duplicate metric rows')
    datasets = {}
    for dataset in sorted({s['dataset_id'] for s in samples}):
        planned = sum(s['dataset_id'] == dataset for s in samples)
        datasets[dataset] = {method: summarize([r for r in rows if r['dataset_id'] == dataset and r['method'] == method], planned) for method in METHODS}
    comparisons = []
    for dataset in datasets:
        for baseline, candidate in [('water_T', 'flood_water_T'), ('water_T', 'water_U'),
                                    ('flood_water_T', 'flood_water_U'), ('Text_OR', 'Union_OR'), ('water_T', 'Union_OR')]:
            a = {r['sample_id']: r for r in rows if r['dataset_id'] == dataset and r['method'] == baseline}
            b = {r['sample_id']: r for r in rows if r['dataset_id'] == dataset and r['method'] == candidate}
            ids = sorted(a.keys() & b.keys()); pos = [sid for sid in ids if not a[sid]['empty_gt']]
            differences = [b[sid]['iou'] - a[sid]['iou'] for sid in pos]
            comparisons.append(dict(dataset_id=dataset, baseline=baseline, candidate=candidate,
                paired_images=len(ids), paired_positive_images=len(pos),
                positive_mean_iou_change=_mean(differences), improved=sum(d > 1e-12 for d in differences),
                degraded=sum(d < -1e-12 for d in differences), unchanged=sum(abs(d) <= 1e-12 for d in differences),
                recovered_zero_overlap=sum(a[sid]['tp'] == 0 and b[sid]['tp'] > 0 for sid in pos),
                lost_overlap=sum(a[sid]['tp'] > 0 and b[sid]['tp'] == 0 for sid in pos),
                new_negative_alarms=sum(a[sid]['empty_gt'] and a[sid]['pred_pixels'] == 0 and b[sid]['pred_pixels'] > 0 for sid in ids)))
    summary = dict(scope='Each dataset is evaluated separately; no pooled cross-dataset headline.',
        metric_definition={'positive_macro_iou': 'Mean water-class IoU over source-positive images only',
                           'pooled_water_iou': 'Sum(TP)/(Sum(TP)+Sum(FP)+Sum(FN)) over each complete dataset',
                           'empty_empty': 'Undefined water IoU; excluded from positive metrics. Diagnostic all-image mean uses 1.'},
        datasets=datasets)
    dump(out / 'metrics_per_image.json', rows); dump(out / 'metrics_summary.json', summary); dump(out / 'paired_changes.json', comparisons)
    if rows:
        with (out / 'metrics_per_image.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    flat = [dict(dataset_id=d, method=m, **v) for d, methods in datasets.items() for m, v in methods.items()]
    with (out / 'method_comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    return summary, rows, comparisons


def preview_ids(samples, maximum=12):
    selected = []
    for dataset in sorted({s['dataset_id'] for s in samples}):
        members = [s['sample_id'] for s in samples if s['dataset_id'] == dataset]
        indices = np.linspace(0, len(members) - 1, min(maximum, len(members)), dtype=int)
        selected.extend(members[i] for i in indices)
    return selected


def _overlay(image, mask, color):
    value = np.array(image, dtype=np.float32)
    value[mask] = value[mask] * 0.56 + np.array(color) * 0.44
    return Image.fromarray(value.astype(np.uint8))


def write_report(out, samples, records, metadata, summary, rows, comparisons, selected):
    out = Path(out); by_id = {s['sample_id']: s for s in samples}; record_map = {(r['sample_id'], r['method']): r for r in records}
    metric_map = {(r['sample_id'], r['method']): r for r in rows}
    percent = lambda value: '—' if value is None else f'{100 * value:.2f}%'
    def table(dataset, methods):
        body = ''
        for method in methods:
            r = summary['datasets'][dataset][method]
            body += '<tr><td>' + html.escape(LABELS[method]) + '</td>'
            body += ''.join('<td>' + str(v) + '</td>' for v in [f"{r['evaluated_images']}/{r['planned_images']}", percent(r['positive_macro_iou']), percent(r['pooled_water_iou']), percent(r['pooled_dice']), percent(r['precision']), percent(r['recall']), r['positive_empty'], f"{r['negative_false_alarm_images']}/{r['negative_images']}"])
            body += '</tr>'
        return '<div class="scroll"><table><tr><th>固定配置</th><th>完成图数</th><th>有水逐图 IoU</th><th>累计水 IoU</th><th>累计 F1</th><th>P</th><th>R</th><th>有水空预测</th><th>无水误报</th></tr>' + body + '</table></div>'
    blocks = []
    for dataset in summary['datasets']:
        blocks.append('<section><h2>' + html.escape(dataset) + '</h2>' + table(dataset, MAIN) + '<details><summary>另外三个阶段结果</summary>' + table(dataset, [m for m in METHODS if m not in MAIN]) + '</details></section>')
    cases = []
    for sid in selected:
        sample = by_id[sid]; image = rgb(sample['image_path']); shape = (image.height, image.width)
        gt = binary(sample['gt_path'], shape)
        panels = [('Original', image), ('Source GT', _overlay(image, gt, (30, 215, 80)))]
        for method in ['water_T', 'flood_water_U', 'Union_OR']:
            record = record_map.get((sid, method))
            if not record: continue
            mask = binary(out / record['mask_path'], shape); metric = metric_map[sid, method]
            label = 'correct empty' if metric['iou'] is None else 'IoU ' + percent(metric['iou'])
            panels.append((method + ' | ' + label, _overlay(image, mask, (0, 200, 230))))
        width = 350; height = round(width * image.height / image.width)
        canvas = Image.new('RGB', (len(panels) * width, height + 40), 'white'); draw = ImageDraw.Draw(canvas)
        for index, (label, panel) in enumerate(panels):
            draw.text((index * width + 7, 10), label, fill='black')
            canvas.paste(panel.resize((width, height)), (index * width, 40))
        relative = f'previews/{sid}.jpg'; (out / 'previews').mkdir(exist_ok=True); canvas.save(out / relative, quality=90)
        cases.append('<h3>' + html.escape(sid) + '</h3><img src="' + relative + '" alt="actual results ' + html.escape(sid) + '">')
    pair_table = '<table><tr><th>数据集</th><th>对照 → 候选</th><th>有水 IoU 变化（百分点）</th><th>提高 / 下降 / 不变</th></tr>'
    for r in comparisons:
        delta = '—' if r['positive_mean_iou_change'] is None else f"{100 * r['positive_mean_iou_change']:+.3f}"
        pair_table += '<tr><td>' + html.escape(r['dataset_id']) + '</td><td>' + html.escape(r['baseline'] + ' → ' + r['candidate']) + '</td><td>' + delta + '</td><td>' + f"{r['improved']} / {r['degraded']} / {r['unchanged']}" + '</td></tr>'
    pair_table += '</table>'
    note = '<p class="warning">本次未全部完成。表格只显示已保存的真实预测，不能作为完整集合结果；请按 README 续跑。</p>' if metadata['run_status'] != 'completed' else ''
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>E14 固定洪涝流程验证</title><style>body{font:16px/1.7 system-ui,sans-serif;color:#183745;background:#f0f5f7;margin:0}main{max-width:1400px;margin:32px auto;padding:0 24px}section,header{background:white;padding:24px;border-radius:14px;margin:20px 0}table{width:100%;border-collapse:collapse;font-size:14px}td,th{border-bottom:1px solid #dce5ea;padding:10px;text-align:right;white-space:nowrap}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}img{max-width:100%}.warning{color:#9c3d13;background:#fff2e4;padding:12px}.muted{color:#526975}summary{cursor:pointer}</style><main><header><h1>E14：固定提示与流程的洪涝验证</h1><p>每个数据集分别报告；输入为整图，不按预测效果挑图。GT 仅用于评价，不进入提示和框生成。</p>''' + note
    page += '<p>运行状态：<strong>' + html.escape(metadata['run_status']) + '</strong>；已保存输出：' + str(len(records)) + ' / ' + str(8 * len(samples)) + '。</p><p>真实累计调用：图像编码 ' + str(metadata.get('image_encode_calls', 0)) + '；文本 ' + str(metadata.get('text_forward_calls', 0)) + '；自动框联合前向 ' + str(metadata.get('joint_forward_calls', 0)) + '。并集输出不计为模型调用。</p></header>'
    page += ''.join(blocks) + '<section><h2>配对变化</h2><div class="scroll">' + pair_table + '</div></section>'
    page += '<section><h2>预先按清单等距选择的真实样例</h2><p class="muted">样例选择不使用 IoU。绿色为源标签，青色为预测；图中显示整图范围。定量表包含全部清单图像。</p>' + ''.join(cases) + '</section>'
    page += '<section><h2>指标及方法说明</h2><p>有水逐图 IoU：每张源标签含水图的水类 IoU 平均。累计水 IoU：本数据集累计 TP/(TP+FP+FN)。全空负例单列无水误报，不混入有水均值。完整 JSON 另外保留空–空=1的全图均值诊断。</p><p>T：真实文本推理；B：文本种子自动生成最多5个紧框后的进一步推理，无框时显式跳过；U：T与B的并集。Text_OR与Union_OR使用两个固定提示结果的并集。它们是流程配置，使用同一冻结 SAM3 权重。</p><p>本轮未运行 U-Net、DeepLabv3+ 或 LinkNet；报告不包含这些模型的虚构实测值。代码、参数、输入与输出指纹见反馈包。</p></section></main></html>'
    (out / 'report.html').write_text(page, encoding='utf-8')
