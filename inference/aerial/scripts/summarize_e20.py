#!/usr/bin/env python3
"""Summarize real E20 predictions without Torch or fabricated inference.

Metrics are fractions in CSV/JSON and percentages in HTML. Positive-class pooled
IoU is distinct from mean image IoU. A complete manifest is required, including
when the inference directory contains only a smoke run.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

METHODS = (
    "Meta_water_c050_default", "water_T_c030", "flood_water_T_c030",
    "Text_OR_c030", "Union_OR_c030", "Full_c030_empty_water_c010",
)
DEFAULT, WATER, FLOOD, TEXT, UNION, FULL = METHODS
COMPARISONS = (
    (DEFAULT, FULL, "full_vs_default"),
    (DEFAULT, WATER, "threshold_water030_vs_default050"),
    (WATER, FLOOD, "flood_text_vs_water_text"),
    (WATER, TEXT, "text_or_vs_water_text"),
    (TEXT, UNION, "stage2_union_vs_text_or"),
    (UNION, FULL, "fallback_vs_stage2_union"),
)
SEED = 20261119
BOOTSTRAPS = 2000
SCENE_KEYS = ("environment", "sky", "continent")
SUMMARY_FIELDS = (
    "scope", "method", "n_expected", "n_valid", "n_missing", "coverage", "status",
    "tp", "fp", "fn", "tn", "pooled_water_iou", "pooled_precision", "pooled_recall",
    "pooled_f1", "mean_image_water_iou", "n_image_iou_defined", "mean_image_dice", "empty_predictions",
    "positive_gt_empty_predictions", "fallback_triggered", "fallback_recovered", "fallback_true_positive_restored",
    "mean_pipeline_ms",
)
PAIR_FIELDS = (
    "sample_id", "split", "comparison", "reference_method", "treatment_method",
    "reference_iou", "treatment_iou", "delta_iou", "delta_iou_pp", "reference_predicted_pixels",
    "treatment_predicted_pixels", "environment", "sky", "continent", "country", "event_key",
)
BOOT_FIELDS = (
    "scope", "comparison", "reference_method", "treatment_method", "n_expected",
    "n_pairs", "n_clusters", "status", "mean_delta_iou", "mean_delta_iou_pp",
    "ci95_low", "ci95_high", "ci95_low_pp", "ci95_high_pp", "bootstrap_replicates",
    "seed", "estimand", "resampling_unit",
)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def resolve_path(value, base):
    p = Path(value)
    return p if p.is_absolute() else Path(base) / p


def truth(value):
    return str(value).strip().lower() in {"1", "true", "yes"}


def ratio(num, den, empty=None):
    return num / den if den else empty


def metric_counts(tp, fp, fn, tn):
    """A zero denominator yields None, consistent with run_e20.binary_metrics."""
    return {
        "iou": ratio(tp, tp + fp + fn),
        "dice": ratio(2 * tp, 2 * tp + fp + fn),
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
    }


def load_manifest(path):
    rows = read_csv(path)
    if not rows:
        raise ValueError("Manifest is empty")
    required = {"sample_id", "split", "image_path", "gt_path", "event_key", *SCENE_KEYS}
    if required - rows[0].keys():
        raise ValueError("Manifest missing columns: " + ", ".join(sorted(required - rows[0].keys())))
    lookup = {}
    for original in rows:
        row = dict(original)
        sid = row["sample_id"].strip()
        if not sid or sid in lookup:
            raise ValueError("Blank or duplicate manifest sample_id: " + sid)
        if row["split"] not in {"train", "test"}:
            raise ValueError("Unexpected split for " + sid)
        row["sample_id"] = sid
        for key in ("image_path", "gt_path"):
            row[key] = str(resolve_path(row[key], Path(path).parent).resolve())
        lookup[sid] = row
    return lookup


def load_results(output, manifest, warnings):
    path = Path(output) / "per_image.csv"
    if not path.exists():
        return {}
    result = {}
    for original in read_csv(path):
        row = dict(original)
        sid, method = row.get("sample_id", ""), row.get("method", "")
        if sid not in manifest:
            raise ValueError("Prediction sample absent from manifest: " + sid)
        if not method:
            raise ValueError("Prediction without method: " + sid)
        key = (sid, method)
        if key in result:
            raise ValueError("Duplicate prediction row: " + repr(key))
        if row.get("split") != manifest[sid]["split"]:
            raise ValueError("Prediction split mismatch: " + sid)
        for count in ("tp", "fp", "fn", "tn", "gt_pixels", "predicted_pixels", "total_pixels"):
            try:
                row[count] = int(row[count])
            except (KeyError, ValueError) as exc:
                raise ValueError("Invalid integer count: " + sid + "/" + count) from exc
            if row[count] < 0:
                raise ValueError("Negative count: " + sid + "/" + count)
        if row["tp"] + row["fn"] != row["gt_pixels"] or row["tp"] + row["fp"] != row["predicted_pixels"]:
            raise ValueError("Inconsistent positive pixel counts: " + repr(key))
        if sum(row[k] for k in ("tp", "fp", "fn", "tn")) != row["total_pixels"] or row["total_pixels"] == 0:
            raise ValueError("Inconsistent total pixel counts: " + repr(key))
        metrics = metric_counts(*(row[k] for k in ("tp", "fp", "fn", "tn")))
        if original.get("iou") and metrics["iou"] is not None:
            try:
                if abs(float(original["iou"]) - metrics["iou"]) > 1e-6:
                    warnings.append("Stored IoU differs from counts; counts used: " + repr(key))
            except ValueError:
                warnings.append("Stored IoU invalid; counts used: " + repr(key))
        row.update(metrics)
        for keyname in ("fallback_triggered", "fallback_recovered"):
            row[keyname] = truth(row.get(keyname, False))
        timing = float(row.get("pipeline_ms") or 0)
        if not math.isfinite(timing) or timing < 0:
            raise ValueError("Invalid pipeline_ms: " + repr(key))
        row["pipeline_ms"] = timing
        for name in (*SCENE_KEYS, "country", "year", "flood_name", "event_key", "image_path", "gt_path"):
            row[name] = manifest[sid].get(name, "")
        if row.get("mask_path"):
            row["mask_path"] = str(resolve_path(row["mask_path"], output).resolve())
        result[key] = row
    return result


def scopes_from_manifest(manifest, sample_ids=None):
    scopes = {
        "test": sorted(sid for sid, row in manifest.items() if row["split"] == "test"),
        "train": sorted(sid for sid, row in manifest.items() if row["split"] == "train"),
        "all": sorted(manifest),
    }
    # Audit-confirmed same-photo variants: train 395 / test 468. Keep official
    # test intact and provide a separate count-only sensitivity analysis.
    if "aiflood_468" in scopes["test"]:
        scopes["test_no_cross_split_neardup93"] = [s for s in scopes["test"] if s != "aiflood_468"]
    if sample_ids:
        sample_rows = read_csv(sample_ids)
        ids = [row["sample_id"] for row in sample_rows]
        if not ids or len(set(ids)) != len(ids) or set(ids) - manifest.keys():
            raise ValueError("Smoke sample list must contain unique known sample_id values")
        scopes["smoke24"] = sorted(ids)
    return scopes


def summarize_rows(scope, method, ids, results):
    rows = [results[sid, method] for sid in ids if (sid, method) in results]
    n, expected = len(rows), len(ids)
    status = "not_applicable" if not expected else "awaiting_inference" if not n else "complete" if n == expected else "partial"
    summary = dict(scope=scope, method=method, n_expected=expected, n_valid=n,
                   n_missing=expected-n, coverage=n/expected if expected else None, status=status)
    if not n:
        return summary
    totals = {k: sum(row[k] for row in rows) for k in ("tp", "fp", "fn", "tn")}
    m = metric_counts(*(totals[k] for k in ("tp", "fp", "fn", "tn")))
    defined_ious = [r["iou"] for r in rows if r["iou"] is not None]
    defined_dice = [r["dice"] for r in rows if r["dice"] is not None]
    summary.update(totals)
    summary.update(pooled_water_iou=m["iou"], pooled_precision=m["precision"], pooled_recall=m["recall"],
                   pooled_f1=m["dice"], mean_image_water_iou=float(np.mean(defined_ious)) if defined_ious else None,
                   n_image_iou_defined=len(defined_ious),
                   mean_image_dice=float(np.mean(defined_dice)) if defined_dice else None,
                   empty_predictions=sum(r["predicted_pixels"] == 0 for r in rows),
                   positive_gt_empty_predictions=sum(r["gt_pixels"] > 0 and r["predicted_pixels"] == 0 for r in rows),
                   fallback_triggered=sum(r["fallback_triggered"] for r in rows),
                   fallback_recovered=sum(r["fallback_recovered"] for r in rows),
                   fallback_true_positive_restored=sum(r["fallback_triggered"] and r["fallback_recovered"] and r["tp"] > 0 for r in rows),
                   mean_pipeline_ms=float(np.mean([r["pipeline_ms"] for r in rows])))
    return summary


def make_pairs(manifest, results):
    pairs = []
    for sid, meta in manifest.items():
        for ref, treatment, name in COMPARISONS:
            if (sid, ref) not in results or (sid, treatment) not in results:
                continue
            a, b = results[sid, ref], results[sid, treatment]
            if a["total_pixels"] != b["total_pixels"] or a["gt_pixels"] != b["gt_pixels"]:
                raise ValueError("Paired predictions use different evaluation grids: " + sid)
            if a["iou"] is None or b["iou"] is None:
                continue
            delta = b["iou"] - a["iou"]
            pairs.append(dict(sample_id=sid, split=meta["split"], comparison=name, reference_method=ref,
                              treatment_method=treatment, reference_iou=a["iou"], treatment_iou=b["iou"],
                              delta_iou=delta, delta_iou_pp=100*delta,
                              reference_predicted_pixels=a["predicted_pixels"], treatment_predicted_pixels=b["predicted_pixels"],
                              **{key: meta.get(key, "") for key in (*SCENE_KEYS, "country", "event_key")}))
    return pairs


def cluster_bootstrap(deltas, clusters, seed=SEED, reps=BOOTSTRAPS):
    """Resample event clusters, retain all constituent images, estimate image mean."""
    groups = defaultdict(list)
    for delta, cluster in zip(deltas, clusters):
        groups[str(cluster)].append(float(delta))
    if not groups:
        raise ValueError("No paired observations")
    ordered = [groups[key] for key in sorted(groups)]
    sums = np.array([sum(x) for x in ordered], dtype=float)
    counts = np.array([len(x) for x in ordered], dtype=int)
    index = np.random.default_rng(seed).integers(0, len(ordered), size=(reps, len(ordered)))
    boot = sums[index].sum(axis=1) / counts[index].sum(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    return float(np.mean(deltas)), float(low), float(high), len(ordered)


def summarize_pairs(manifest, scopes, pairs):
    lookup = {(r["sample_id"], r["comparison"]): r for r in pairs}
    summaries = []
    for scope in ("test", "all"):
        ids = scopes[scope]
        for reference, treatment, name in COMPARISONS:
            rows = [lookup[sid, name] for sid in ids if (sid, name) in lookup]
            summary = dict(scope=scope, comparison=name, reference_method=reference, treatment_method=treatment,
                           n_expected=len(ids), n_pairs=len(rows), status="awaiting_inference" if not rows else "incomplete_pairs",
                           estimand="arithmetic_mean_of_image_IoU_difference", resampling_unit="country_year_flood_event")
            if ids and len(rows) == len(ids):
                if any(not r["event_key"] for r in rows):
                    summary["status"] = "complete_pairs_missing_event_keys"
                else:
                    mean, low, high, nclusters = cluster_bootstrap([r["delta_iou"] for r in rows], [r["event_key"] for r in rows])
                    summary.update(status="complete", n_clusters=nclusters, mean_delta_iou=mean, mean_delta_iou_pp=100*mean,
                                   ci95_low=low, ci95_high=high, ci95_low_pp=100*low, ci95_high_pp=100*high,
                                   bootstrap_replicates=BOOTSTRAPS, seed=SEED)
            summaries.append(summary)
    return summaries


def get_font(size, bold=False):
    suffix = "-Bold" if bold else ""
    for path in (Path("/usr/share/fonts/truetype/dejavu") / ("DejaVuSans"+suffix+".ttf"),
                 Path("/usr/share/fonts/dejavu") / ("DejaVuSans"+suffix+".ttf")):
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def binary_image(path, expected_hash=None):
    path = Path(path)
    if expected_hash and hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("Mask SHA-256 mismatch: " + str(path))
    with Image.open(path) as opened:
        if opened.mode not in {"1", "L", "P"}:
            raise ValueError("Mask is not an integer single channel image: " + str(path))
        arr = np.asarray(opened.convert("L"))
    if not set(np.unique(arr)).issubset({0, 255}):
        raise ValueError("Mask must be binary 0/255, not multiclass: " + str(path))
    return Image.fromarray(arr).convert("RGB")


def case_candidates(manifest, results):
    available = [sid for sid, row in manifest.items() if row["split"] == "test" and
                 all((sid, method) in results and results[sid, method].get("mask_path") and results[sid, method]["iou"] is not None for method in (DEFAULT, TEXT, UNION, FULL))]
    selections, selected = [], set()

    def add(ids, score, rule):
        ids = [sid for sid in ids if sid not in selected]
        if not ids:
            return
        sid = sorted(ids, key=lambda s: (-score(s), s))[0]
        selections.append((sid, rule))
        selected.add(sid)

    groups = sorted({(manifest[s]["environment"], manifest[s]["sky"]) for s in available})
    for environment, sky in groups[:4]:
        ids = [s for s in available if (manifest[s]["environment"], manifest[s]["sky"]) == (environment, sky)]
        add(ids, lambda s: results[s, FULL]["iou"]-results[s, DEFAULT]["iou"],
            "highest Full-minus-default IoU in official test environment x sky group: " + environment + " / " + sky)
    stage2 = [s for s in available if results[s, UNION]["iou"] > results[s, TEXT]["iou"]]
    add(stage2, lambda s: results[s, UNION]["iou"]-results[s, TEXT]["iou"],
        "highest positive Union-minus-Text IoU among remaining official test samples")
    recovered = [s for s in available if results[s, FULL]["fallback_triggered"] and results[s, FULL]["fallback_recovered"] and results[s, FULL]["tp"] > 0]
    add(recovered, lambda s: results[s, FULL]["iou"]-results[s, UNION]["iou"],
        "highest Full-minus-Union IoU among remaining triggered official test samples with restored true-positive flood pixels")
    return selections[:6]


def draw_case(sid, rule, meta, results, target):
    images = []
    with Image.open(meta["image_path"]) as opened:
        original = opened.convert("RGB")
    gt = binary_image(meta["gt_path"])
    images.extend([("Original", original, False), ("GT flood mask", gt, True)])
    for method, title in ((DEFAULT, "SAM3 water 0.5"), (TEXT, "Text OR 0.3"), (UNION, "Two-stage union 0.3"), (FULL, "Full method")):
        row = results[sid, method]
        prediction = binary_image(row["mask_path"], row.get("mask_sha256"))
        if prediction.size != gt.size:
            raise ValueError("Prediction/GT dimensions differ: " + sid + "/" + method)
        images.append((title + f" | IoU {100*row['iou']:.2f}%", prediction, True))
    cellw, cellh, gap, margin, header = 720, 594, 24, 32, 132
    width, height = 3*cellw+2*gap+2*margin, header+2*cellh+gap+margin
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 18), "AIFloodSense | " + sid + " | official test", font=get_font(31, True), fill="#162B3D")
    delta = results[sid, FULL]["iou"]-results[sid, DEFAULT]["iou"]
    draw.text((margin, 63), meta["environment"] + " / " + meta["sky"] + f" | Full - default: {100*delta:+.2f} pp", font=get_font(25), fill="#385064")
    draw.text((margin, 100), "Flood = white; all other classes = black. Selection rule and image ID are recorded in case_selection.csv.", font=get_font(19), fill="#546273")
    for index, (title, im, binary) in enumerate(images):
        col, row = index % 3, index // 3
        x, y = margin+col*(cellw+gap), header+row*(cellh+gap)
        draw.text((x, y+6), title, font=get_font(25, True), fill="#162B3D")
        ratio_fit = min(cellw/im.width, (cellh-48)/im.height)
        size = (round(im.width*ratio_fit), round(im.height*ratio_fit))
        im = im.resize(size, Image.Resampling.NEAREST if binary else Image.Resampling.LANCZOS)
        ix, iy = x+(cellw-im.width)//2, y+48+(cellh-48-im.height)//2
        draw.rectangle((x, y+46, x+cellw, y+cellh), fill="#EDF1F4")
        canvas.paste(im, (ix, iy))
    canvas.save(target, dpi=(150, 150), optimize=True)
    return dict(sample_id=sid, split="test", environment=meta["environment"], sky=meta["sky"],
                selection_rule=rule, default_iou=results[sid, DEFAULT]["iou"], text_iou=results[sid, TEXT]["iou"],
                union_iou=results[sid, UNION]["iou"], full_iou=results[sid, FULL]["iou"],
                full_minus_default_pp=100*delta, fallback_triggered=results[sid, FULL]["fallback_triggered"],
                fallback_recovered=results[sid, FULL]["fallback_recovered"], figure_path=str(target.name))


def html_table(rows, fields, percent_fields=()):
    head = "".join("<th>"+html.escape(x)+"</th>" for x in fields)
    body = []
    for row in rows:
        cells = []
        for field in fields:
            value = row.get(field)
            if value is None or value == "":
                value = "—"
            elif field in percent_fields:
                value = f"{100*float(value):.2f}%"
            elif isinstance(value, float):
                value = f"{value:.4f}"
            cells.append("<td>"+html.escape(str(value))+"</td>")
        body.append("<tr>"+"".join(cells)+"</tr>")
    return '<div class="scroll"><table><thead><tr>'+head+'</tr></thead><tbody>'+"".join(body)+"</tbody></table></div>"


def create_report(path, manifest, main, scenes, boots, cases, warnings, audit, output):
    testids = [s for s in manifest if manifest[s]["split"] == "test"]
    nreal = max((r["n_valid"] for r in main if r["scope"] == "all"), default=0)
    headline = "等待模型推理（awaiting inference）" if nreal == 0 else "已汇总实际推理结果；完整性见各表"
    groups = Counter((row["split"], row["environment"], row["sky"]) for row in manifest.values())
    group_rows = [dict(split=k[0], environment=k[1], sky=k[2], n=v) for k, v in sorted(groups.items())]
    metric_fields = ("scope", "method", "n_valid", "n_expected", "status", "pooled_water_iou", "mean_image_water_iou", "pooled_precision", "pooled_recall", "pooled_f1", "positive_gt_empty_predictions")
    percents = ("pooled_water_iou", "mean_image_water_iou", "pooled_precision", "pooled_recall", "pooled_f1")
    sections = [f"<h1>AIFloodSense · E20 实验报告</h1><p class='status'>{headline}</p>",
        f"<p>清单共 {len(manifest)} 张：官方测试划分 {len(testids)} 张，训练划分 {len(manifest)-len(testids)} 张。全量以清单中完整样本数为准；尚未产生预测的指标留空，不记为零分。</p>",
        "<h2>数据审计与场景构成</h2>", html_table(group_rows, ("split", "environment", "sky", "n")),
        "<p>水体正类仅来自 Flood 标签；二值 GT 与预测均使用 0/255。测试集为主要验证结果，train 和 all 是固定流程的补充描述，不能当作独立测试结果。test_no_cross_split_neardup93 单独排除人工核实与 train 395 同照片不同版本的 test 468，不替代官方 test94，也不排除仅共享事件的其他图像。</p>",
        "<p>environment、sky、continent、country 分组沿用作者元数据。审计发现 train 189/252 相近影像的国家标签存在冲突，因此这些地理分组用于描述，不能直接视为已经核实的地域泛化证据。</p>"]
    if audit:
        sections.append("<details><summary>原始数据审计记录</summary><pre>"+html.escape(json.dumps(audit, ensure_ascii=False, indent=2))+"</pre></details>")
    sections.extend(["<h2>实际模型结果</h2>",
        "<p>pooled_water_iou 由测试集 TP、FP、FN 汇总计算；mean_image_water_iou 为逐图水类 IoU 的算术均值。两个量独立列示。数值仅来自 per_image.csv 的真实计数，不包含论文作者的已发表监督基线。</p>",
        html_table(main, metric_fields, percents),
        "<h2>场景分组</h2>", html_table([r for r in scenes if r["scope"] == "test"], ("group_field", "group_value", *metric_fields[1:]), percents),
        "<h2>配对增益及事件聚类置信区间</h2>",
        "<p>仅 test 或 all 中完整成对结果计算区间；每次有放回抽取洪水事件并保留事件内全部图像，计算逐图 IoU 差均值，2,000 次重复，固定种子 20261119，百分位 95% 区间。区间是数据抽样不确定性，不是模型重复训练方差。事件仅一个时区间会退化。</p>",
        html_table(boots, ("scope", "comparison", "n_pairs", "n_expected", "n_clusters", "status", "mean_delta_iou_pp", "ci95_low_pp", "ci95_high_pp")),
        "<h2>典型案例</h2><p>候选来自官方 test：每个环境×天空分组取 Full 相对默认配置 IoU 差最大的样本，再取二阶段实际改善和回退实际恢复各一例。并列时按 sample_id 排序；未发生的现象不制造案例。该选择仅用于展示机制，整体结论以完整测试表为准。</p>"])
    if not cases:
        sections.append("<p>尚无可用的实际预测案例图。</p>")
    for case in cases:
        payload = base64.b64encode((Path(output)/"figures"/case["figure_path"]).read_bytes()).decode()
        sections.append("<figure><img src='data:image/png;base64,"+payload+"' alt='"+html.escape(case["sample_id"])+"'><figcaption>"+html.escape(case["sample_id"]+" — "+case["selection_rule"])+"</figcaption></figure>")
    if warnings:
        sections.append("<h2>输入检查提示</h2><ul>"+"".join("<li>"+html.escape(w)+"</li>" for w in warnings)+"</ul>")
    sections.append("<h2>口径与输出</h2><p>零分母指标为 None（CSV 留空），逐图均值只使用有定义的样本，并另列 n_image_iou_defined；当前数据所有 GT 均含水。统计未完成时状态为 partial 或 awaiting_inference，不能称全量。CSV/JSON 指标存为 0—1；本页转换为百分比，增益为百分点。fallback_recovered 兼容原始字段，仅表示输出非空；true_positive_restored 要求回退后 TP 大于零，fp_only_recovery 则指非空但全部为误检。</p><p>pipeline_ms 统计每个方法独立完整执行所需的逻辑成本；现有实现各提示分支重算图像特征（image_features_shared_between_prompt_branches=false）。不同方法时间不应相加当作总墙钟时间，也不是轻量化或机载实时部署证据。</p><p>输出：main_table.csv、scene_table.csv、paired_changes.csv、fallback_cases.csv、paired_summary.csv/json、case_selection.csv。报告中所有图片已嵌入，可离线单文件浏览。</p>")
    css = "body{font-family:system-ui,'Microsoft YaHei',sans-serif;max-width:1300px;margin:32px auto;padding:0 24px;color:#203040;line-height:1.65}h1,h2{color:#143b56}.status{padding:14px 18px;background:#eaf3fa;border-left:5px solid #2983af}.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:13px;width:100%;margin:12px 0}th,td{padding:8px;border-bottom:1px solid #d8e1e8;text-align:left;white-space:nowrap}th{background:#edf3f7}figure{margin:25px 0}img{width:100%;height:auto}figcaption{font-size:13px;color:#526879}pre{white-space:pre-wrap;overflow-wrap:anywhere}details{margin:15px 0}"
    Path(path).write_text("<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>E20 AIFloodSense</title><style>"+css+"</style><body>"+"\n".join(sections)+"</body></html>", encoding="utf-8")


def run(manifest_path, output, sample_ids=None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(manifest_path)
    warnings = []
    scopes = scopes_from_manifest(manifest, sample_ids)
    official_counts = {"train": 376, "test": 94, "all": 470}
    for scope, expected in official_counts.items():
        if len(scopes[scope]) != expected:
            warnings.append(f"Manifest {scope} has {len(scopes[scope])} samples, rather than official {expected}; this report must not be represented as the complete official dataset.")
    if sample_ids and len(scopes["smoke24"]) != 24:
        warnings.append(f"Smoke list contains {len(scopes['smoke24'])} IDs, not 24.")
    results = load_results(output, manifest, warnings)
    main = [summarize_rows(scope, method, ids, results) for scope, ids in scopes.items() for method in METHODS]
    scenes = []
    for scope, ids in scopes.items():
        for field in SCENE_KEYS:
            groups = defaultdict(list)
            for sid in ids:
                groups[manifest[sid].get(field) or "UNKNOWN"].append(sid)
            for value in sorted(groups):
                for method in METHODS:
                    row = summarize_rows(scope, method, groups[value], results)
                    row.update(group_field=field, group_value=value)
                    scenes.append(row)
    pairs = make_pairs(manifest, results)
    boots = summarize_pairs(manifest, scopes, pairs)
    fallback = []
    for sid, meta in manifest.items():
        f = results.get((sid, FULL))
        if f and f["fallback_triggered"]:
            before = results.get((sid, UNION))
            delta = f["iou"]-before["iou"] if before and before["iou"] is not None and f["iou"] is not None else None
            fallback.append(dict(sample_id=sid, split=meta["split"], fallback_triggered=True,
                fallback_recovered=f["fallback_recovered"], fallback_recovered_nonempty=f["fallback_recovered"],
                true_positive_restored=f["fallback_recovered"] and f["tp"] > 0,
                fp_only_recovery=f["fallback_recovered"] and f["tp"] == 0 and f["fp"] > 0,
                after_tp=f["tp"], after_fp=f["fp"], before_iou=before["iou"] if before else None,
                after_iou=f["iou"], delta_iou_pp=100*delta if delta is not None else None,
                before_predicted_pixels=before["predicted_pixels"] if before else None,
                after_predicted_pixels=f["predicted_pixels"], gt_pixels=f["gt_pixels"],
                **{key: meta.get(key, "") for key in (*SCENE_KEYS, "event_key")}))
    write_csv(output/"main_table.csv", main, SUMMARY_FIELDS)
    write_csv(output/"scene_table.csv", scenes, ("group_field", "group_value", *SUMMARY_FIELDS))
    write_csv(output/"paired_changes.csv", pairs, PAIR_FIELDS)
    write_csv(output/"paired_summary.csv", boots, BOOT_FIELDS)
    write_csv(output/"fallback_cases.csv", fallback, ("sample_id", "split", "fallback_triggered", "fallback_recovered", "fallback_recovered_nonempty", "true_positive_restored", "fp_only_recovery", "after_tp", "after_fp", "before_iou", "after_iou", "delta_iou_pp", "before_predicted_pixels", "after_predicted_pixels", "gt_pixels", *SCENE_KEYS, "event_key"))
    (output/"paired_summary.json").write_text(json.dumps({"seed": SEED, "bootstrap_replicates": BOOTSTRAPS, "method": "paired_event_cluster_percentile_bootstrap", "summaries": boots}, ensure_ascii=False, indent=2), encoding="utf-8")
    figures = output/"figures"
    figures.mkdir(exist_ok=True)
    cases = []
    for index, (sid, rule) in enumerate(case_candidates(manifest, results), 1):
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", sid)
        target = figures/f"case_{index:02d}_{safe_id}.png"
        try:
            cases.append(draw_case(sid, rule, manifest[sid], results, target))
        except (OSError, ValueError) as exc:
            warnings.append("Case image unavailable: " + sid + " — " + str(exc))
    write_csv(output/"case_selection.csv", cases, ("sample_id", "split", "environment", "sky", "selection_rule", "default_iou", "text_iou", "union_iou", "full_iou", "full_minus_default_pp", "fallback_triggered", "fallback_recovered", "figure_path"))
    audit_path = Path(manifest_path).parent/"audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None
    create_report(output/"report.html", manifest, main, scenes, boots, cases, warnings, audit, output)
    summary = dict(status="awaiting_inference" if not results else "results_summarized", n_result_rows=len(results),
                   n_cases=len(cases), manifest_path=str(Path(manifest_path).resolve()),
                   manifest_sha256=hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest(), warnings=warnings,
                   scopes={s: len(ids) for s, ids in scopes.items()}, main_table=main)
    (output/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Complete dataset CSV, relative image paths resolve from its directory")
    parser.add_argument("--output", type=Path, required=True, help="Inference directory containing per_image.csv")
    parser.add_argument("--sample-ids", type=Path, help="Optional smoke24 CSV with sample_id column")
    args = parser.parse_args()
    summary = run(args.manifest, args.output, args.sample_ids)
    print(json.dumps({k: summary[k] for k in ("status", "n_result_rows", "n_cases", "scopes")}, ensure_ascii=False))
    print("Report: " + str(args.output.resolve()/"report.html"))


if __name__ == "__main__":
    main()
