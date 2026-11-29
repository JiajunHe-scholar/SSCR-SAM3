#!/usr/bin/env python3
"""Audit the author's AIFloodSense ZIP and prepare immutable binary GT manifests.

No model is loaded and no prediction is produced. The original ZIP and multiclass
masks are preserved. Binary water GT is exactly (author_mask == 255).
Dependencies: Python >= 3.9, numpy, Pillow.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import math
import os
import random
import stat
import textwrap
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ALLOWED_LABELS = {0: "background", 85: "building", 170: "sky", 255: "flood"}
SEED = 20261119


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    if not fieldnames:
        fieldnames = list(rows[0]) if rows else []
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def safe_extract(zip_path, dest):
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        members = z.infolist()
        expanded = sum(i.file_size for i in members)
        if expanded > 2_000_000_000:
            raise ValueError("Archive unexpectedly expands beyond 2 GB")
        for item in members:
            pp = PurePosixPath(item.filename)
            if pp.is_absolute() or ".." in pp.parts or "\\" in item.filename:
                raise ValueError(f"Unsafe ZIP member: {item.filename}")
            if stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError(f"Symlink ZIP member: {item.filename}")
            path = dest.joinpath(*pp.parts).resolve()
            if not path.is_relative_to(dest):
                raise ValueError(f"ZIP traversal: {item.filename}")
        bad = z.testzip()
        if bad:
            raise ValueError(f"ZIP CRC failure: {bad}")
        for item in members:
            path = dest.joinpath(*PurePosixPath(item.filename).parts)
            if item.is_dir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                data = z.read(item)
                if path.exists():
                    if path.read_bytes() != data:
                        raise ValueError(f"Refuse to overwrite modified source: {path}")
                else:
                    path.write_bytes(data)
        return {"members": len(members), "expanded_bytes": expanded, "crc_ok": True}


def duplicate_groups(rows, field):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r[field]].append(r)
    return [{"sha256": h, "samples": [r["sample_id"] for r in items],
             "splits": sorted({r["split"] for r in items}),
             "cross_split": len({r["split"] for r in items}) > 1}
            for h, items in groups.items() if len(items) > 1]


def perceptual_candidates(rows, threshold=12):
    """Candidate screen only; a close dHash does not by itself prove duplication."""
    candidates = []
    hashes = [int(r["dhash256"], 16) for r in rows]
    for i in range(len(rows)):
        for j in range(i):
            distance = bin(hashes[i] ^ hashes[j]).count("1")
            if distance <= threshold:
                candidates.append({"first":rows[j]["image_id"],"second":rows[i]["image_id"],
                    "distance_of_256":distance,"first_split":rows[j]["split"],
                    "second_split":rows[i]["split"],"cross_split":rows[i]["split"]!=rows[j]["split"]})
    return candidates


def choose_smoke(rows, count=24):
    rng = random.Random(SEED)
    groups = collections.defaultdict(list)
    for r in rows:
        if r["split"] == "train":
            groups[(r["environment"], r["sky"])].append(r)
    selected = []
    for i, group in enumerate(sorted(groups)):
        candidates = sorted(groups[group], key=lambda r: r["sample_id"])
        per_group = count // len(groups) + int(i < count % len(groups))
        selected.extend(rng.sample(candidates, min(per_group, len(candidates))))
    return selected


def load_font(size, bold=False):
    names = (["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold else
             ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"])
    for path in names:
        if Path(path).is_file():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def contact_sheet(rows, out):
    # Four scene groups; each tile shows original RGB and transparent human-GT overlay.
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["environment"], r["sky"])].append(r)
    chosen = [r for key in sorted(groups) for r in groups[key][:4]]
    cols, image_w, image_h = 2, 430, 322
    tile_w, tile_h = 916, 421
    margin, title_h = 28, 108
    canvas = Image.new("RGB", (cols*tile_w + 2*margin, math.ceil(len(chosen)/cols)*tile_h+title_h+margin), "white")
    d = ImageDraw.Draw(canvas)
    font, small, title = load_font(21), load_font(18), load_font(28, True)
    d.text((margin, 16), "AIFloodSense | Training split | Human ground truth audit", font=title, fill=(20,35,50))
    d.text((margin, 58), "Each tile: original RGB (left), flood label == 255 overlay (right). No model predictions.", font=font, fill=(55,65,75))
    for i, r in enumerate(chosen):
        x = margin + (i % cols) * tile_w
        y = title_h + (i // cols) * tile_h
        with Image.open(r["image_path"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        with Image.open(r["gt_path"]) as im:
            mask = np.asarray(im) == 255
        overlay = rgb.copy().astype(np.float32)
        overlay[mask] = 0.58*overlay[mask] + 0.42*np.array([0,151,223])
        for j, arr in enumerate([rgb, overlay.astype(np.uint8)]):
            thumb = Image.fromarray(arr).resize((image_w,image_h), Image.Resampling.LANCZOS)
            canvas.paste(thumb,(x+j*(image_w+12),y+51))
        heading = f'{r["image_id"]} | {r["environment"]} | {r["sky"]}'
        d.text((x,y+3),heading,font=font,fill=(20,35,50))
        sub = f'{r["country"]}, {r["year"]} | Flood coverage {r["water_fraction"]*100:.2f}%'
        d.text((x,y+376),sub,font=small,fill=(55,65,75))
    canvas.save(out / "train16_original_gt_contact.jpg", quality=94, subsampling=0)
    write_csv(out / "contact_train16.csv", chosen)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--output", type=Path, help="Portable output root: data/, gt_binary/, relative-path manifests")
    ap.add_argument("--extract-dir", type=Path, help="Optional source extraction directory (default: OUTPUT/data)")
    ap.add_argument("--out", type=Path, help="Legacy audit output root; use --output for a portable experiment")
    ap.add_argument("--smoke-count", type=int, default=24)
    ap.add_argument("--no-contact", action="store_true")
    args = ap.parse_args()
    if not args.output and not args.out:
        ap.error("provide --output")
    if args.output and args.out:
        ap.error("use only one of --output or --out")
    if args.smoke_count < 1:
        ap.error("--smoke-count must be positive")
    portable = args.output is not None
    out = (args.output or args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    extract_dir = (args.extract_dir or out / "data").resolve()
    extraction = safe_extract(args.zip, extract_dir)
    base = extract_dir / "AIFloodSense"
    if not (base / "README.md").is_file():
        raise FileNotFoundError("Expected AIFloodSense/README.md in archive")
    rows, failures, shape_counts, mode_counts = [], [], collections.Counter(), collections.Counter()
    all_label_counts, split_counts, vqa_summary = collections.Counter(), {}, {}
    for split in ["train", "test"]:
        with (base / f"AIFloodSense-{split}.csv").open(encoding="utf-8-sig",newline="") as f:
            records = list(csv.DictReader(f))
        metadata = {}
        for r in records:
            sid = r["IMAGE_ID"].strip().zfill(3)
            if sid in metadata:
                failures.append({"split":split,"id":sid,"error":"duplicate metadata ID"})
            metadata[sid] = r
        images = {p.stem:p for p in (base / split / "images").glob("*.jpg")}
        masks = {p.stem:p for p in (base / split / "masks").glob("*.png")}
        image_ids, mask_ids, meta_ids = set(images),set(masks),set(metadata)
        with (base / f"AIFloodSense-VQA-{split}.csv").open(encoding="utf-8-sig", newline="") as f:
            vqa = list(csv.DictReader(f))
        vqa_ids = [Path(r["Img Name"]).stem for r in vqa]
        vqa_summary[split] = {"rows":len(vqa),"unique_image_ids":len(set(vqa_ids)),
            "without_segmentation_image":sorted(set(vqa_ids)-image_ids),
            "note":"VQA annotations cover a subset; not required for binary flood segmentation"}
        split_counts[split] = {"images":len(images),"masks":len(masks),"metadata_rows":len(records),
            "image_without_mask":sorted(image_ids-mask_ids),"mask_without_image":sorted(mask_ids-image_ids),
            "image_without_metadata":sorted(image_ids-meta_ids),"metadata_without_image":sorted(meta_ids-image_ids)}
        (out / "gt_binary" / split).mkdir(parents=True,exist_ok=True)
        for sid in sorted(image_ids & mask_ids & meta_ids):
            try:
                with Image.open(images[sid]) as im:
                    im.load()
                    mode_counts[f"image:{im.mode}"] += 1
                    rgb = np.asarray(im.convert("RGB"))
                    thumb = np.asarray(im.convert("L").resize((17,16), Image.Resampling.LANCZOS),dtype=np.int16)
                    dhash = np.packbits((thumb[:,1:]>thumb[:,:-1]).ravel()).tobytes().hex()
                with Image.open(masks[sid]) as im:
                    im.load()
                    mode_counts[f"mask:{im.mode}"] += 1
                    mask = np.asarray(im)
                if mask.ndim != 2 or rgb.shape[:2] != mask.shape:
                    raise ValueError(f"Image/mask shape mismatch: {rgb.shape}, {mask.shape}")
                vals, counts = np.unique(mask,return_counts=True)
                if not set(vals.tolist()).issubset(ALLOWED_LABELS):
                    raise ValueError(f"Unexpected label values: {vals.tolist()}")
                h,w = mask.shape
                shape_counts[f"{w}x{h}"] += 1
                labels = {int(v):int(c) for v,c in zip(vals,counts)}
                all_label_counts.update(labels)
                binary = np.uint8(mask == 255)*255
                gt_path = out / "gt_binary" / split / f"{sid}.png"
                Image.fromarray(binary).save(gt_path, optimize=True)
                m = metadata[sid]
                event_key = " | ".join(m[k].strip() for k in ["COUNTRY","YEAR","FLOOD_NAME"])
                rows.append({
                  "sample_id":f"aiflood_{sid}","image_id":sid,"split":split,
                  "image_path":str(images[sid]),"multiclass_mask_path":str(masks[sid]),
                  "gt_path":str(gt_path),"image_relpath":str(images[sid].relative_to(base)),
                  "mask_relpath":str(masks[sid].relative_to(base)),
                  "width":w,"height":h,"gt_pixels":labels.get(255,0),"total_pixels":int(mask.size),
                  "water_fraction":labels.get(255,0)/mask.size,
                  "sky_pixels":labels.get(170,0),"building_pixels":labels.get(85,0),"background_pixels":labels.get(0,0),
                  "environment":m["ENVIRONMENT"].strip(),"sky":m["SKY"].strip(),
                  "continent":m["CONTINENT"].strip(),"country":m["COUNTRY"].strip(),
                  "year":m["YEAR"].strip(),"flood_name":m["FLOOD_NAME"].strip(),"event_key":event_key,
                  "latitude":m["LATITUDE"].replace(",","."),"longitude":m["LONGITUDE"].replace(",","."),
                  "source_url":m["SOURCE"].strip(),
                  "image_sha256":sha256_file(images[sid]),"mask_sha256":sha256_file(masks[sid]),
                  "rgb_pixel_sha256":hashlib.sha256(rgb.tobytes()).hexdigest(),
                  "gt_binary_sha256":hashlib.sha256(binary.tobytes()).hexdigest(),
                  "dhash256":dhash,
                })
            except Exception as e:
                failures.append({"split":split,"id":sid,"error":f"{type(e).__name__}: {e}"})
    rows.sort(key=lambda r: int(r["image_id"]))
    def manifest_row(row):
        item = dict(row)
        if portable:
            for field in ["image_path", "multiclass_mask_path", "gt_path"]:
                item[field] = os.path.relpath(item[field], out)
        return item
    for scope, selected in [("all", rows), ("train",[r for r in rows if r["split"]=="train"]),
                            ("test",[r for r in rows if r["split"]=="test"])]:
        write_csv(out / f"manifest_{scope}.csv", [manifest_row(r) for r in selected])
    smoke = choose_smoke(rows, args.smoke_count)
    write_csv(out / f"smoke_train{len(smoke)}.csv",[manifest_row(r) for r in smoke])
    write_csv(out / "manifest_smoke.csv",[manifest_row(r) for r in smoke])
    group_rows=[]
    for split in ["all","train","test"]:
        items=[r for r in rows if split=="all" or r["split"]==split]
        for field in ["environment","sky","continent","year"]:
            for key,count in sorted(collections.Counter(r[field] for r in items).items()):
                subset=[r for r in items if r[field]==key]
                group_rows.append({"scope":split,"grouping":field,"group":key,"n":count,
                    "mean_water_fraction":float(np.mean([r["water_fraction"] for r in subset])),
                    "pooled_water_fraction":sum(r["gt_pixels"] for r in subset)/sum(r["total_pixels"] for r in subset)})
    write_csv(out / "dataset_groups.csv",group_rows)
    train_events={r["event_key"] for r in rows if r["split"]=="train"}
    test_events={r["event_key"] for r in rows if r["split"]=="test"}
    shared=train_events & test_events
    event_rows=[]
    for key in sorted(train_events | test_events):
        items=[r for r in rows if r["event_key"]==key]
        event_rows.append({"event_key":key,"train_count":sum(r["split"]=="train" for r in items),
                          "test_count":sum(r["split"]=="test" for r in items),
                          "cross_split":key in shared,
                          "image_ids":";".join(r["image_id"] for r in items)})
    write_csv(out / "event_split_audit.csv",event_rows)
    source_groups=collections.defaultdict(list)
    for r in rows:
        source_groups[r["source_url"]].append(r)
    duplicate_urls=[{"source_url":s,"sample_ids":[r["sample_id"] for r in rr],
                     "splits":sorted({r["split"] for r in rr})}
                    for s,rr in source_groups.items() if s and len(rr)>1]
    water={}
    for split in ["all","train","test"]:
        vals=np.array([r["water_fraction"] for r in rows if split=="all" or r["split"]==split])
        water[split]={"n":int(len(vals)),"positive":int(np.sum(vals>0)),"empty_gt":int(np.sum(vals==0)),
            "min":float(vals.min()),"median":float(np.median(vals)),"mean":float(vals.mean()),"max":float(vals.max()),
            "lt_1pct":int(np.sum(vals<.01)),"lt_5pct":int(np.sum(vals<.05)),"lt_10pct":int(np.sum(vals<.10)),
            "quantiles":{str(q):float(np.quantile(vals,q)) for q in [.05,.25,.5,.75,.95]}}
    audit={
      "dataset":"AIFloodSense","archive_path":str(args.zip.resolve()),
      "archive_sha256":sha256_file(args.zip),"archive_bytes":args.zip.stat().st_size,
      "extraction":extraction,"source_root":str(base),
      "source_root_relative_to_output":os.path.relpath(base,out),
      "manifest_path_base":"directory containing manifest CSV" if portable else "absolute paths",
      "splits":split_counts,"vqa_csv":vqa_summary,
      "n_valid_pairs":len(rows),"bad_files_or_metadata":failures,
      "dimensions":dict(shape_counts),"modes":dict(mode_counts),
      "label_values":ALLOWED_LABELS,"total_class_pixels":dict(all_label_counts),
      "binary_gt_rule":"mask == 255, all other author classes negative; saved as 0/255 PNG",
      "image_file_duplicates":duplicate_groups(rows,"image_sha256"),
      "image_decoded_pixel_duplicates":duplicate_groups(rows,"rgb_pixel_sha256"),
      "mask_file_duplicates":duplicate_groups(rows,"mask_sha256"),
      "perceptual_duplicate_screen":{"method":"256-bit grayscale horizontal dHash",
          "max_distance":12,"interpretation":"Candidates for visual review; not automatically removed",
          "candidates":perceptual_candidates(rows)},
      "source_url_duplicates":duplicate_urls,
      "countries":len({r["country"] for r in rows}),"continents":len({r["continent"] for r in rows}),
      "event_key_definition":"COUNTRY | YEAR | FLOOD_NAME exact normalized strings, not an author-supplied unique event ID",
      "event_key_counts":{"all":len(train_events|test_events),"train":len(train_events),"test":len(test_events),
                          "shared_train_test":len(shared),
                          "test_images_in_shared_events":sum(r["split"]=="test" and r["event_key"] in shared for r in rows)},
      "water_coverage":water,
      "smoke_selection":{"seed":SEED,"split":"train","n":len(smoke),
                         "method":"balanced random sampling from environment x sky strata; chosen without model predictions",
                         "ids":[r["image_id"] for r in smoke]},
      "status":"PASS" if not failures and all(not v for d in split_counts.values() for k,v in d.items() if isinstance(v,list)) else "FAIL",
      "predictions_produced":False,
    }
    (out / "audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding="utf-8")
    if not args.no_contact:
        contact_sheet(smoke,out)
    print(json.dumps({k:audit[k] for k in ["status","archive_bytes","archive_sha256","n_valid_pairs","splits","dimensions","modes","countries","continents","event_key_counts","water_coverage","image_file_duplicates","image_decoded_pixel_duplicates"]},ensure_ascii=False,indent=2))
    if audit["status"]!="PASS":
        raise SystemExit(2)


if __name__=="__main__":
    main()
