#!/usr/bin/env python3
"""Prepare the locally downloaded HydroShare Deepflood / WebCOOS archives.

This is a CPU-only, read-only source import. It never downloads, installs,
executes SAM3, changes source labels, or selects samples by model performance.
Official source masks store water as 1, not 255. Prepared binary masks use 255.
"""
from __future__ import annotations

import argparse
import collections
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import traceback
import zipfile
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

BUNDLE = Path(__file__).resolve().parents[1]
SOURCE_URL = 'https://www.hydroshare.org/resource/24866122a6ee456c8f7c80aa87a9abcb/'
SPECS = {
    'deepflood': {
        'archive': 'Deepflood.zip', 'prefix': 'Deepflood', 'count': 1040,
        'bytes': 87372654, 'md5': '2eaaa87f8428602f45c08fa282026d6d',
        'dataset_id': 'hydroshare_deepflood_2024', 'platform': 'mixed',
        'source_group': 'deepflood_release_unknown_sequences',
    },
    'webcoos': {
        'archive': 'WebCOOS.zip', 'prefix': 'WebCOOS', 'count': 35,
        'bytes': 12141514, 'md5': '1de45c77fb81e24cb1c37d34278f70d1',
        'dataset_id': 'hydroshare_webcoos_2024', 'platform': 'fixed_surveillance',
        'source_group': 'webcoos_rosemontpeace2_20220930',
    },
}
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}
MAX_MEMBER_BYTES = 128 * 1024 * 1024
MAX_ARCHIVE_ENTRIES = 10000


class ImportProblem(ValueError):
    """An input issue that must be resolved before model inference."""


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def file_hashes(path):
    md5, sha256 = hashlib.md5(), hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            md5.update(chunk)
            sha256.update(chunk)
    return {'md5': md5.hexdigest(), 'sha256': sha256.hexdigest(), 'bytes': Path(path).stat().st_size}


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def natural_key(value):
    return tuple((0, int(p)) if p.isdigit() else (1, p.casefold()) for p in re.split(r'(\d+)', value))


def _archive_name_matches(name, key):
    return re.fullmatch(re.escape(key) + r'(?:\s*\(\d+\))?\.zip', name, flags=re.I) is not None


def discover_archives(*, dataset='both', deepflood=None, webcoos=None, data_dir=None, search_dirs=None):
    """Search only the named directory or three bounded default directories."""
    if dataset not in {'both', *SPECS}:
        raise ImportProblem(f'Unknown dataset: {dataset}')
    if data_dir is not None and (deepflood is not None or webcoos is not None):
        raise ImportProblem('Use --data-dir OR explicit --deepflood/--webcoos ZIP paths, not both.')
    required = list(SPECS) if dataset == 'both' else [dataset]
    explicit = {'deepflood': deepflood, 'webcoos': webcoos}
    unused = [key for key, value in explicit.items() if value is not None and key not in required]
    if unused:
        raise ImportProblem(f'Explicit paths outside --dataset {dataset}: {unused}. Choose --dataset both or remove the unused path.')
    if data_dir is not None:
        root = Path(data_dir).expanduser().resolve()
        if not root.is_dir():
            raise ImportProblem(f'--data-dir must be a directory containing the downloaded ZIP files: {root}')
        roots = [root]
    else:
        defaults = [Path.home() / '下载', Path.home() / 'Downloads', BUNDLE.parent]
        roots = [Path(p).expanduser().resolve() for p in (search_dirs if search_dirs is not None else defaults)]
    roots = list(dict.fromkeys(roots))
    selected, discovery = {}, {'search_directories': [str(p) for p in roots], 'datasets': {}}
    for key in required:
        if explicit[key] is not None:
            candidates = [Path(explicit[key]).expanduser().resolve()]
            if not candidates[0].is_file() or candidates[0].suffix.lower() != '.zip':
                raise ImportProblem(f'Explicit {key} ZIP not found: {candidates[0]}')
            reason = 'explicit_path'
        else:
            candidates = sorted({p.resolve() for root in roots if root.is_dir()
                                 for p in root.iterdir() if p.is_file() and _archive_name_matches(p.name, key)}, key=str)
            reason = 'unique_bounded_directory_match'
        if not candidates:
            raise ImportProblem(f'{SPECS[key]["archive"]} not found in {[str(p) for p in roots]}. '
                                f'Use --{key} /absolute/path/{SPECS[key]["archive"]} or --data-dir DIR.')
        fingerprints = {str(p): file_hashes(p) for p in candidates}
        if len(candidates) > 1:
            if len({v['sha256'] for v in fingerprints.values()}) != 1:
                raise ImportProblem(f'Ambiguous {key} archives with different bytes: {json.dumps(fingerprints, ensure_ascii=False)}. '
                                    f'Specify the intended --{key} ZIP path.')
            reason = 'identical_download_copies; canonical_lexicographic_path'
        selected[key] = candidates[0]
        discovery['datasets'][key] = {'selected_path': str(candidates[0]), 'reason': reason,
                                      'candidates': fingerprints}
    return selected, discovery


def check_member(info):
    name = info.filename
    # Extraction uses generated names, and these checks also reject misleading inventory paths.
    if '\\' in name or '\x00' in name:
        raise ImportProblem(f'Unsafe ZIP member: {name!r}')
    parts = PurePosixPath(name)
    if parts.is_absolute() or '..' in parts.parts or any(':' in p for p in parts.parts):
        raise ImportProblem(f'Unsafe ZIP member: {name!r}')
    if stat.S_ISLNK(info.external_attr >> 16):
        raise ImportProblem(f'ZIP symbolic link refused: {name}')
    if info.flag_bits & 1:
        raise ImportProblem(f'Encrypted ZIP member is unsupported: {name}')
    if info.file_size > MAX_MEMBER_BYTES:
        raise ImportProblem(f'ZIP member exceeds 128 MiB: {name}')
    return parts


def archive_pairs(archive, key, *, expected_count=None):
    spec = SPECS[key]
    infos = archive.infolist()
    if len(infos) > MAX_ARCHIVE_ENTRIES:
        raise ImportProblem('Archive has an unexpected number of members.')
    names, case_names, role_maps, ignored = set(), set(), {'image': {}, 'mask': {}}, []
    for info in infos:
        path = check_member(info)
        if info.filename in names or info.filename.casefold() in case_names:
            raise ImportProblem(f'Duplicate ZIP member name: {info.filename}')
        names.add(info.filename)
        case_names.add(info.filename.casefold())
        if info.is_dir():
            continue
        if '__MACOSX' in path.parts or path.name.startswith('._'):
            ignored.append(info.filename)
            continue
        suffix = path.suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            ignored.append(info.filename)
            continue
        if len(path.parts) != 3 or path.parts[0] != spec['prefix'] or path.parts[1] not in role_maps:
            raise ImportProblem(f'Unexpected image/label path in {key}: {info.filename}')
        role = path.parts[1]
        if role == 'mask' and suffix != '.png':
            raise ImportProblem(f'Official labels must be PNG: {info.filename}')
        if role == 'image' and suffix not in {'.jpg', '.jpeg'}:
            raise ImportProblem(f'Official source photos must be JPEG: {info.filename}')
        stem = path.stem
        folded = stem.casefold()
        if folded in role_maps[role]:
            raise ImportProblem(f'Duplicate {role} stem: {stem}')
        role_maps[role][folded] = (stem, info)
    images, masks = role_maps['image'], role_maps['mask']
    if set(images) != set(masks):
        missing = sorted(set(images) - set(masks))
        orphan = sorted(set(masks) - set(images))
        raise ImportProblem(f'Incomplete image/label pairing for {key}: missing labels={missing[:20]}, orphan labels={orphan[:20]}. No sample dropped.')
    count = spec['count'] if expected_count is None else expected_count
    if len(images) != count:
        raise ImportProblem(f'{key}: expected {count} complete pairs, found {len(images)}. No subset will be silently evaluated.')
    paired = []
    for folded in sorted(images, key=natural_key):
        image_stem, image_info = images[folded]
        mask_stem, mask_info = masks[folded]
        if image_stem != mask_stem:
            raise ImportProblem(f'Image/label stem case differs: {image_stem} vs {mask_stem}')
        paired.append((image_stem, image_info, mask_info))
    return paired, ignored


def decode_source_label(data, key):
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        arr = np.asarray(im)
        source_mode = im.mode
    if key == 'deepflood':
        if source_mode != 'RGB' or arr.ndim != 3 or arr.shape[2] != 3:
            raise ImportProblem(f'Deepflood GT must be RGB with three equal 0/1 channels, found {source_mode}/{arr.shape}.')
        if not (np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 0], arr[..., 2])):
            raise ImportProblem('Deepflood GT RGB channels differ. No color mapping was guessed.')
        scalar = arr[..., 0]
    else:
        if source_mode != 'L' or arr.ndim != 2:
            raise ImportProblem(f'WebCOOS GT must be a single-channel L-mode 0/1 image, found {source_mode}/{arr.shape}.')
        scalar = arr
    values = np.unique(scalar)
    if not set(values.tolist()).issubset({0, 1}):
        raise ImportProblem(f'{key} GT uses unexpected values {values.tolist()}; this official release uses 0/1, not 0/255.')
    truth = scalar == 1
    if not truth.any():
        raise ImportProblem(f'{key} source GT is empty; all labels in the verified official release contain water. Import stopped.')
    return truth, {'source_mode': source_mode, 'source_shape': list(arr.shape), 'source_values': values.tolist(),
                   'binarization': 'arr[..., 0] == 1 after channel-equality check' if key == 'deepflood' else 'arr == 1'}


def decode_photo(data, where):
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        orientation = image.getexif().get(274, 1)
        if orientation != 1:
            raise ImportProblem(f'Nontrivial EXIF orientation {orientation} in {where}; photo/GT alignment needs explicit review.')
        rgb = image.convert('RGB')
    decoded = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
    return rgb, decoded


def reference_hashes(*, manifest=None, archive=None):
    if manifest is not None and archive is not None:
        raise ImportProblem('Choose --sazara-manifest OR --sazara-zip for the prior-source exact-duplicate check.')
    hashes = collections.defaultdict(list)
    if manifest is None and archive is None:
        return hashes, {'status': 'not_checked', 'reason': 'No Sazara reference supplied; inference remains allowed.',
                        'near_duplicate_check': 'not_performed'}
    checked_from_pixels, recorded_only = 0, 0
    if manifest is not None:
        path = Path(manifest).expanduser().resolve()
        if not path.is_file():
            raise ImportProblem(f'Sazara manifest not found: {path}')
        doc = json.loads(path.read_text(encoding='utf-8'))
        rows = doc['samples'] if isinstance(doc, dict) else doc
        rows = [r for r in rows if 'sazara' in (str(r.get('dataset_id', '')) + ' ' + str(r.get('sample_id', r.get('id', '')))).lower()]
        if not rows:
            raise ImportProblem('The supplied reference manifest contains no identifiable Sazara samples.')
        for row in rows:
            sid = row.get('sample_id', row.get('id'))
            recorded = row.get('decoded_sha256')
            image_path = Path(row.get('image_path', ''))
            if not image_path.is_absolute():
                image_path = path.parent / image_path
            if row.get('image_path') and image_path.is_file():
                _, actual = decode_photo(image_path.read_bytes(), str(image_path))
                if recorded and recorded != actual:
                    raise ImportProblem(f'Sazara reference image/decoded hash differs: {sid}')
                recorded = actual
                checked_from_pixels += 1
            else:
                recorded_only += 1
            if not isinstance(recorded, str) or not re.fullmatch('[0-9a-f]{64}', recorded):
                raise ImportProblem(f'Sazara row {sid} has neither an accessible photo nor a valid decoded SHA256.')
            hashes[recorded].append(sid)
        source = str(path)
    else:
        path = Path(archive).expanduser().resolve()
        if not path.is_file():
            raise ImportProblem(f'Sazara ZIP not found: {path}')
        with zipfile.ZipFile(path) as z:
            seen = set()
            for info in z.infolist():
                p = check_member(info)
                if info.filename in seen:
                    raise ImportProblem(f'Duplicate member in reference ZIP: {info.filename}')
                seen.add(info.filename)
                if info.is_dir() or len(p.parts) != 3 or p.parts[:2] != ('Sazara', 'image') or p.suffix.lower() not in {'.jpg', '.jpeg'}:
                    continue
                _, decoded = decode_photo(z.read(info), info.filename)
                hashes[decoded].append(p.stem)
                checked_from_pixels += 1
        if not hashes:
            raise ImportProblem('No Sazara/image/*.jpg photos in reference ZIP.')
        source = str(path)
    return hashes, {'status': 'checked_exact_decoded_rgb', 'source': source,
                    'reference_rows': sum(map(len, hashes.values())), 'unique_decoded_hashes': len(hashes),
                    'reference_photos_decoded_this_import': checked_from_pixels,
                    'reference_recorded_hashes_without_local_photos': recorded_only,
                    'reference_complete_253': sum(map(len, hashes.values())) == 253,
                    'hash_definition': 'SHA256(str(PIL_RGB.size).encode() + PIL_RGB.tobytes())',
                    'near_duplicate_check': 'not_performed; this only detects exactly matching decoded RGB images'}


def prepare_import(output, *, dataset='both', deepflood=None, webcoos=None, data_dir=None,
                   validate_only=False, sazara_manifest=None, sazara_zip=None,
                   strict_release=True, expected_counts=None, search_dirs=None):
    """Create a new import directory. Test-only overrides never appear in the CLI."""
    out = Path(output).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    selected, discovery = discover_archives(dataset=dataset, deepflood=deepflood, webcoos=webcoos,
                                            data_dir=data_dir, search_dirs=search_dirs)
    prior, reference_info = reference_hashes(manifest=sazara_manifest, archive=sazara_zip)
    dump(out / 'source_inventory.json', discovery)
    inventory, samples, dataset_totals, by_hash = [], [], {}, collections.defaultdict(list)
    for key, path in selected.items():
        spec = SPECS[key]
        stamp = (path.stat().st_size, path.stat().st_mtime_ns)
        hashes = discovery['datasets'][key]['candidates'][str(path)]
        official_match = hashes['md5'] == spec['md5'] and hashes['bytes'] == spec['bytes']
        if strict_release and not official_match:
            raise ImportProblem(f'{path.name}: bytes/MD5 do not match the verified official archive. '
                                f'Expected {spec["bytes"]} bytes, MD5 {spec["md5"]}; got {hashes}. '
                                'Source retained unchanged; specify the intended original archive.')
        counts = {'pairs': 0, 'positive_labels': 0, 'water_pixels': 0, 'all_pixels': 0,
                  'archive': str(path), 'archive_hashes': hashes, 'official_archive_identity_matches': official_match}
        with zipfile.ZipFile(path) as archive:
            pairs, ignored = archive_pairs(archive, key, expected_count=(expected_counts or {}).get(key))
            counts['ignored_non_image_members'] = ignored
            for number, (stem, image_info, label_info) in enumerate(pairs, start=1):
                # zipfile read also verifies each selected member's CRC.
                image_data, label_data = archive.read(image_info), archive.read(label_info)
                truth, label_info_dict = decode_source_label(label_data, key)
                image, decoded_hash = decode_photo(image_data, image_info.filename)
                if truth.shape != (image.height, image.width):
                    raise ImportProblem(f'Dimension mismatch: {image_info.filename} is {image.size}, '
                                        f'{label_info.filename} is {truth.shape[::-1]}. No resizing performed.')
                sid = f'{key}_{number:04d}'
                water = int(truth.sum())
                counts['pairs'] += 1
                counts['positive_labels'] += 1
                counts['water_pixels'] += water
                counts['all_pixels'] += int(truth.size)
                duplicate_ids = list(prior.get(decoded_hash, []))
                row = {
                    'sample_id': sid, 'dataset_id': spec['dataset_id'], 'source_stem': stem,
                    'image_member': image_info.filename, 'label_member': label_info.filename,
                    'original_size': [image.width, image.height], 'source_image_sha256': sha_bytes(image_data),
                    'source_label_sha256': sha_bytes(label_data), 'decoded_sha256': decoded_hash,
                    'water_pixels': water, 'total_pixels': int(truth.size),
                    'water_fraction': water / truth.size, 'prior_sazara_exact_overlap_ids': duplicate_ids,
                    **label_info_dict,
                }
                inventory.append(row)
                by_hash[decoded_hash].append(sid)
                if not validate_only:
                    image_rel = f'inputs/images/{sid}.jpg'
                    label_rel = f'inputs/source_labels/{sid}.png'
                    gt_rel = f'inputs/gt/{sid}.png'
                    for rel, data in ((image_rel, image_data), (label_rel, label_data)):
                        destination = out / rel
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        destination.write_bytes(data)
                    (out / gt_rel).parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(truth.astype(np.uint8) * 255).save(out / gt_rel)
                    samples.append({
                        'id': sid, 'sample_id': sid, 'dataset_id': spec['dataset_id'],
                        'platform': spec['platform'], 'source_group': spec['source_group'],
                        'split': 'test', 'phase': 'frozen_workflow_new_source_evaluation',
                        'target_definition': 'source_provided_visible_flood_water_extent',
                        'scene': 'urban_flood_ground_view' if key == 'deepflood' else 'fixed_camera_urban_flood',
                        'illumination': 'unreviewed', 'reflection_level': 'unreviewed', 'scene_tags': [],
                        'image_path': image_rel, 'gt_path': gt_rel, 'source_annotation_path': label_rel,
                        'ignore_path': '', 'evaluation_roi_path': '', 'include_full': True,
                        'original_size': row['original_size'], 'image_sha256': row['source_image_sha256'],
                        'decoded_sha256': decoded_hash, 'gt_sha256': sha_bytes((out / gt_rel).read_bytes()),
                        'source_label_sha256': row['source_label_sha256'], 'annotation_status': 'confirmed',
                        'annotation_provenance': 'Official source-provided binary water label, source value 1 mapped to prepared value 255; no manual or model-derived relabeling.',
                        'gt_version': f'Wang2024_HydroShare_{spec["prefix"]}_archive_sha256_{hashes["sha256"]}',
                        'gt_origin': 'external_source_provided_pixel_mask',
                        'source_url': SOURCE_URL, 'source_archive': str(path),
                        'source_relative_path': image_info.filename, 'source_member': image_info.filename,
                        'source': f'{path}!{image_info.filename}', 'source_label': f'{path}!{label_info.filename}',
                        'source_water_fraction': row['water_fraction'], 'gt_water_pixels': water,
                        'sampling_stratum': 'water_positive', 'target_class': 'flood_water',
                        'prior_sazara_exact_overlap': bool(duplicate_ids), 'prior_sazara_exact_overlap_ids': duplicate_ids,
                        'prior_overlap_check_status': reference_info['status'],
                    })
                if number == 1 or number % 100 == 0 or number == len(pairs):
                    print(f'Validated {key}: {number}/{len(pairs)} paired images/labels; source water=1.', flush=True)
        if stamp != (path.stat().st_size, path.stat().st_mtime_ns):
            raise ImportProblem(f'Source archive changed while being imported: {path}')
        dataset_totals[key] = counts
    duplicate_groups = [ids for ids in by_hash.values() if len(ids) > 1]
    prior_overlaps = [{'sample_id': row['sample_id'], 'prior_sazara_ids': row['prior_sazara_exact_overlap_ids']}
                      for row in inventory if row['prior_sazara_exact_overlap_ids']]
    duplicate_audit = {'reference': reference_info, 'within_new_data_duplicate_groups': duplicate_groups,
                       'prior_sazara_exact_overlaps': prior_overlaps,
                       'selection_action': 'No sample removed. All complete official pairs retained; report duplicate groups explicitly.',
                       'near_duplicate_check': 'not_performed'}
    dump(out / 'duplicate_audit.json', duplicate_audit)
    dump(out / 'inventory.json', {'scan_complete': True, 'images': inventory})
    result = {
        'status': 'validated_only' if validate_only else 'ready', 'model_executed': False,
        'validated_images': len(inventory), 'selected_images': len(samples),
        'positive_source_labels': len(inventory), 'empty_source_labels': 0,
        'selection_rule': 'All complete official image/label pairs; no performance-based filtering.',
        'datasets': dataset_totals, 'duplicate_audit': duplicate_audit,
        'prepared_binary_encoding': 'uint8 single-channel PNG: background=0, water=255',
        'source_GT_encoding': 'Deepflood equal RGB channels with values 0/1; WebCOOS L mode with values 0/1.',
        'source_images_modified': False, 'source_annotations_modified': False,
        'semantic_annotation_quality_review': 'not_performed_by_importer',
        'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
    }
    if not validate_only:
        manifest = {'schema_version': 3, 'purpose': 'E14 frozen-policy flood evaluation; image GT used only for checks/evaluation.',
                    'inference_uses_gt': False, 'samples': samples}
        dump(out / 'samples_used.json', manifest)
        dump(out / 'samples.json', manifest)
        result['manifest'] = str(out / 'samples_used.json')
    dump(out / 'import_summary.json', result)
    print(f'IMPORT_DIR={out}', flush=True)
    print(f"Import status={result['status']}; {len(inventory)} source pairs; no model inference performed.", flush=True)
    if not validate_only:
        print(f'MANIFEST={out / "samples_used.json"}', flush=True)
    return result


def diagnostic_zip(output):
    out = Path(output).expanduser().resolve()
    dest = out.parent / (out.name + '_diagnostic.zip')
    with zipfile.ZipFile(dest, 'w', zipfile.ZIP_DEFLATED) as z:
        for name in ('source_inventory.json', 'inventory.json', 'duplicate_audit.json', 'import_summary.json', 'import_error.json', 'error.txt'):
            path = out / name
            if path.is_file():
                z.write(path, name)
    return dest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New import directory; never reuses an earlier import.')
    parser.add_argument('--dataset', choices=['both', 'deepflood', 'webcoos'], default='both')
    parser.add_argument('--data-dir', type=Path, help='Directory containing the two original downloaded ZIP files.')
    parser.add_argument('--deepflood', type=Path, help='Exact local Deepflood ZIP path.')
    parser.add_argument('--webcoos', type=Path, help='Exact local WebCOOS ZIP path.')
    parser.add_argument('--validate-only', action='store_true', help='Validate all photos/labels; do not copy inputs or create an inference manifest.')
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument('--sazara-manifest', type=Path, help='Optional existing Sazara samples manifest for exact decoded-image overlap checks.')
    reference.add_argument('--sazara-zip', type=Path, help='Optional original Sazara.zip for exact decoded-image overlap checks.')
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    if output.exists():
        print(f'IMPORT STOPPED: Output already exists: {output}. Use a new output directory.', file=sys.stderr)
        return 2
    try:
        prepare_import(output, dataset=args.dataset, deepflood=args.deepflood, webcoos=args.webcoos,
                       data_dir=args.data_dir, validate_only=args.validate_only,
                       sazara_manifest=args.sazara_manifest, sazara_zip=args.sazara_zip)
        return 0
    except Exception as exc:
        output.mkdir(parents=True, exist_ok=True)
        # A failed import never exposes a manifest that could be mistaken for complete input.
        for name in ('samples_used.json', 'samples.json'):
            (output / name).unlink(missing_ok=True)
        dump(output / 'import_error.json', {'status': 'blocked_before_model', 'error_type': type(exc).__name__,
                                            'error': str(exc), 'model_executed': False})
        (output / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        dest = diagnostic_zip(output)
        print(f'IMPORT STOPPED: {exc}', file=sys.stderr, flush=True)
        print(f'DIAGNOSTIC_ZIP={dest}', flush=True)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
