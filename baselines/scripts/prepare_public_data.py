#!/usr/bin/env python3
"""Reuse audited source images and labels; no network, training or model inference."""
from __future__ import annotations
import argparse
import collections
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import zipfile
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

def sha(data):
    return hashlib.sha256(data).hexdigest()

def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() == data:
            return
        raise ValueError(f"Existing prepared file differs; use a new output directory: {path}")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name+'.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)

def dump(path, obj):
    atomic(path, (json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode())

def decode_gt(source_gt, row, provenance):
    """Decode the audited label schema without changing spatial geometry.

    Deepflood source PNGs store one 0/1 label repeated in R, G and B.
    This is the original E14 import rule, not an RGB-to-gray conversion.
    """
    sid = row['sample_id']
    with Image.open(io.BytesIO(source_gt)) as im:
        mode = im.mode
        arr = np.asarray(im)
    raw_shape = list(arr.shape)
    form = provenance.get('input_gt_form')
    if form == 'source_original':
        if row['dataset_id'] == 'Deepflood':
            if mode != 'RGB' or arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f'{sid}: expected audited Deepflood RGB 0/1 GT, got mode={mode}, shape={arr.shape}')
            if not (np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 0], arr[..., 2])):
                raise ValueError(f'{sid}: Deepflood GT RGB channels differ; arbitrary color masks cannot be converted')
            arr = arr[..., 0]
            conversion = 'Deepflood source RGB: verify R=G=B and 0/1; take R as binary water; no resizing'
        else:
            if arr.ndim != 2:
                raise ValueError(f'{sid}: expected 2D source GT, got mode={mode}, shape={arr.shape}')
            conversion = 'pinned single-channel source GT 0/1 -> water1; no resizing'
        if not np.isin(arr, [0, 1]).all():
            raise ValueError(f'{sid}: original GT must contain only 0/1, got {np.unique(arr).tolist()}')
    elif form == 'previously_audited_zero_255_water':
        if arr.ndim != 2 or not np.isin(arr, [0, 255]).all():
            raise ValueError(f'{sid}: expected audited 2D prepared 0/255 GT, got mode={mode}, shape={arr.shape}')
        conversion = 'pinned prepared GT 0/255 -> water0/1; no resizing'
    else:
        raise ValueError(f'{sid}: unknown GT provenance form {form!r}')
    expected_shape = (row['height'], row['width'])
    if arr.shape != expected_shape:
        raise ValueError(f'{sid}: GT spatial dimensions differ: decoded HxW={arr.shape}, expected={expected_shape}; source={provenance.get("gt_source")}')
    normalized = np.ascontiguousarray(arr != 0, dtype=np.uint8)
    return normalized, {'source_gt_mode': mode, 'source_gt_array_shape': raw_shape,
                        'normalized_gt_binary_sha256': sha(normalized.tobytes()),
                        'conversion': conversion}

def existing_gt_identities():
    """Keep canonical water pixels equal to the already audited SAM3 records."""
    cache = json.loads((ROOT/'configs/sam3_existing_per_image.json').read_text(encoding='utf-8'))
    identities = {}
    for rec in cache['records']:
        key = (rec['dataset_id'], rec['sample_id'])
        value = (rec['image_sha256'], rec['gt_binary_sha256'], rec['width'], rec['height'])
        if key in identities and identities[key] != value:
            raise ValueError(f'Inconsistent archived GT identity for {key}')
        identities[key] = value
    return identities

def candidates(root, wanted_names):
    found = collections.defaultdict(list)
    if not root.is_dir():
        return found
    for base, dirs, files in os.walk(root):
        rel = Path(base).relative_to(root)
        dirs[:] = [d for d in dirs if not d.startswith('.') and d not in {'node_modules','checkpoints','third_party','__pycache__'}]
        if len(rel.parts) >= 6:
            dirs[:] = []
        for name in wanted_names:
            if name in files:
                found[name].append(Path(base)/name)
        for directory in dirs:
            if directory in {'Sazara','Deepflood','WebCOOS'}:
                found[directory].append(Path(base)/directory)
    return found

def read_sources(row, roots, opened, found):
    image_data = gt_data = None
    provenance = {}
    # Exact source bytes in original run directories are preferred where present.
    p = Path(row.get('known_image_path','/nonexistent'))
    if p.is_file() and sha(p.read_bytes()) == row['image_sha256']:
        image_data = p.read_bytes()
        provenance['image_source'] = str(p)
    p = Path(row.get('known_source_gt_path','/nonexistent'))
    if p.is_file() and sha(p.read_bytes()) == row['source_gt_sha256']:
        gt_data = p.read_bytes()
        provenance['gt_source'] = str(p)
        provenance['input_gt_form'] = 'source_original'
    archive_name = row['archive_name']
    dataset_name = Path(row['image_member']).parts[0]
    archive_paths = [r/archive_name for r in roots] + found.get(archive_name, [])
    for archive in dict.fromkeys(archive_paths):
        if image_data is not None and gt_data is not None:
            break
        if not archive.is_file():
            continue
        if archive not in opened:
            opened[archive] = zipfile.ZipFile(archive)
        z = opened[archive]
        for key, member, expected in [('image',row['image_member'],row['image_sha256']),('gt',row['gt_member'],row['source_gt_sha256'])]:
            if (image_data if key == 'image' else gt_data) is not None:
                continue
            try:
                data = z.read(member)
            except KeyError:
                # Accept a stripped dataset-root only if the bytes match the pinned source hash.
                try:
                    data = z.read('/'.join(Path(member).parts[1:]))
                except KeyError:
                    continue
            if sha(data) != expected:
                raise ValueError(f"Source bytes differ from the audited release: {archive}!{member}")
            if key == 'image': image_data = data
            else: gt_data = data; provenance['input_gt_form'] = 'source_original'
            provenance[key+'_source'] = f'{archive}!{member}'
    directory_paths = [r/dataset_name for r in roots] + found.get(dataset_name, [])
    for directory in dict.fromkeys(directory_paths):
        for key, member, expected in [('image',row['image_member'],row['image_sha256']),('gt',row['gt_member'],row['source_gt_sha256'])]:
            if (image_data if key == 'image' else gt_data) is not None: continue
            p = directory.joinpath(*Path(member).parts[1:])
            if not p.is_file(): continue
            data = p.read_bytes()
            if sha(data) != expected: raise ValueError(f'Unexpected source hash: {p}')
            if key == 'image': image_data = data
            else: gt_data = data; provenance['input_gt_form'] = 'source_original'
            provenance[key+'_source'] = str(p)
    if gt_data is None:
        p = Path(row.get('known_prepared_gt_path','/nonexistent'))
        if p.is_file() and sha(p.read_bytes()) == row.get('prepared_gt_sha256'):
            gt_data = p.read_bytes()
            provenance.update(gt_source=str(p), input_gt_form='previously_audited_zero_255_water')
    for root in roots:
        if image_data is None:
            p = root/'inputs/images'/f"{row['sample_id']}.jpg"
            if p.is_file() and sha(p.read_bytes()) == row['image_sha256']:
                image_data = p.read_bytes()
                provenance['image_source'] = str(p)
        if gt_data is None and row.get('prepared_gt_sha256'):
            p = root/'inputs/gt'/f"{row['sample_id']}.png"
            if p.is_file() and sha(p.read_bytes()) == row['prepared_gt_sha256']:
                gt_data = p.read_bytes()
                provenance.update(gt_source=str(p), input_gt_form='previously_audited_zero_255_water')
    if image_data is None or gt_data is None:
        missing = ', '.join(k for k, value in [('image',image_data),('GT',gt_data)] if value is None)
        raise FileNotFoundError(f"{row['sample_id']}: missing {missing}. Put {archive_name} in {roots[0]}, or use --data-root with its existing directory.")
    return image_data, gt_data, provenance

def prepare(args):
    expected = json.loads((ROOT/'configs/expected_public_samples.json').read_text())
    gt_identities = existing_gt_identities()
    lookup = {'deepflood':'Deepflood','webcoos':'WebCOOS','sazara':'Sazara'}
    datasets = [lookup[x.lower()] for x in args.datasets]
    rows = [r for r in expected['samples'] if r['dataset_id'] in datasets]
    if args.include_cvfd:
        mpath=args.e17_dir.expanduser().resolve()/'public_cvfd/manifest_screened458.json'
        cm=json.loads(mpath.read_text())
        if len(cm.get('samples',[]))!=458 or len({s['sample_id'] for s in cm['samples']})!=458:
            raise ValueError('Expected the original fixed E17 CVFD458 manifest')
        datasets.append('CVFD')
        for s in cm['samples']:
            rows.append({'sample_id':s['sample_id'],'dataset_id':'CVFD','archive_name':'E17_prepared_CVFD',
                'image_member':s['image_path'],'gt_member':s['gt_path'],
                'image_sha256':s['image_sha256'],'source_gt_sha256':s['label_sha256'],
                'width':s['width'],'height':s['height'],
                'known_image_path':str(mpath.parent/s['image_path']),
                'known_source_gt_path':str(mpath.parent/s['gt_path'])})
    out = args.output.resolve()
    roots = [p.expanduser().resolve() for p in args.data_root]
    found = collections.defaultdict(list)
    for root in roots:
        for key, paths in candidates(root, {'Deepflood.zip','WebCOOS.zip','Sazara.zip'}).items():
            found[key].extend(paths)
    opened = {}
    prepared = []
    provenance_rows = []
    try:
        for i, row in enumerate(rows):
            image_data, source_gt, provenance = read_sources(row, roots, opened, found)
            with Image.open(io.BytesIO(image_data)) as im:
                size = im.size
                if im.getexif().get(274, 1) != 1:
                    raise ValueError(f"Nontrivial EXIF orientation requires explicit review: {row['sample_id']}")
            if list(size) != [row['width'],row['height']]:
                raise ValueError(f"Image size mismatch for {row['sample_id']}: actual WxH={size}, expected={(row['width'],row['height'])}; source={provenance.get('image_source')}")
            normalized, decoding = decode_gt(source_gt, row, provenance)
            key = (row['dataset_id'], row['sample_id'])
            if key in gt_identities:
                actual = (row['image_sha256'], decoding['normalized_gt_binary_sha256'], row['width'], row['height'])
                if actual != gt_identities[key]:
                    raise ValueError(f"{row['sample_id']}: decoded GT water pixels differ from archived SAM3 evaluation; no result was committed")
            buf = io.BytesIO(); Image.fromarray(normalized).save(buf,format='PNG'); gt_bytes = buf.getvalue()
            sid = row['sample_id']
            img_rel = f'images/{sid}.jpg'; gt_rel = f'labels/{sid}.png'
            atomic(out/img_rel,image_data); atomic(out/gt_rel,gt_bytes)
            prepared.append({'sample_id':sid,'dataset_id':row['dataset_id'],'image_path':img_rel,'gt_path':gt_rel,
                'image_sha256':sha(image_data),'gt_sha256':sha(gt_bytes),'gt_encoding':'zero_one',
                'width':row['width'],'height':row['height']})
            provenance_rows.append(dict(sample_id=sid, source_image_sha256=row['image_sha256'],
                source_gt_sha256=sha(source_gt), normalized_gt_sha256=sha(gt_bytes),
                original_image_bytes_unchanged=True, **decoding, **provenance))
            if (i+1)%100==0 or i+1==len(rows): print(f'Prepared {i+1}/{len(rows)} paired images',flush=True)
    finally:
        for z in opened.values(): z.close()
    header = {'schema_version':1,'experiment':'E18_pretrained_direct_transfer_no_new_training',
        'source_url':expected['source_url'],'label_schema':{'0':'background','1':'water'},
        'cvfd_source_url':'https://www.kaggle.com/datasets/sunnyshabanali/close-view-flood-dataset-cvfd' if args.include_cvfd else None,
        'cvfd_pixel_mask_creation':'source provided; independent human creation unverified' if args.include_cvfd else None,
        'evaluation':'all original pixels; no GT filtering or per-image model selection',
        'datasets':datasets}
    full = dict(header,samples=prepared)
    pilot = []
    for dataset in datasets:
        subset = [s for s in prepared if s['dataset_id']==dataset]
        subset.sort(key=lambda s: hashlib.sha256(('E18_pilot_v1:'+s['sample_id']).encode()).hexdigest())
        pilot.extend(subset[:8])
    dump(out/'manifest_all.json',full)
    dump(out/'manifest_pilot.json',dict(header,pilot_rule='8 per dataset by fixed SHA256 of ID; no GT or result selection',samples=pilot))
    dump(out/'source_provenance.json',{'samples':provenance_rows})
    print(json.dumps({'prepared':len(prepared),'datasets':dict(collections.Counter(s['dataset_id'] for s in prepared)),
        'pilot_images':len(pilot),'manifest':str(out/'manifest_all.json'),'model_executed':False},ensure_ascii=False),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,action='append',required=True,help='Directory containing the original dataset archive or extracted dataset; repeat to search multiple roots.')
    p.add_argument('--datasets',nargs='+',choices=['deepflood','webcoos','sazara'],default=['deepflood','webcoos','sazara'])
    p.add_argument('--output',type=Path,default=ROOT/'prepared_public')
    p.add_argument('--include-cvfd',action='store_true')
    p.add_argument('--e17-dir',type=Path,help='Legacy E17 directory; required with --include-cvfd.')
    args=p.parse_args()
    if args.include_cvfd and args.e17_dir is None:
        p.error('--e17-dir is required with --include-cvfd')
    prepare(args)

if __name__=='__main__': main()
