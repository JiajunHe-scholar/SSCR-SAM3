#!/usr/bin/env python3
"""Replay the recorded Deepflood E14/E15/E16 stages and the default SAM3 comparison.

The historical E14/E15 protocol also contains 35 ancillary WebCOOS images.
Those inputs are required to replay the locked caches. Deepflood paper results
are identified separately by dataset and sample ID in the resulting records.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def call(stage: str, script: str, *arguments: object) -> None:
    command = [sys.executable, str(ROOT / 'near_ground' / stage / 'scripts' / script), *map(str, arguments)]
    print(f'Running {stage}/{script}', flush=True)
    subprocess.run(command, check=True)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deepflood-zip', type=Path, required=True)
    parser.add_argument('--webcoos-zip', type=Path, required=True, help='Ancillary input required by the recorded E14/E15 cache protocol.')
    parser.add_argument('--project', type=Path, required=True, help='Project with .venv_sam3, third_party/sam3, checkpoint and commit lock.')
    parser.add_argument('--output', type=Path, required=True, help='Directory for fresh outputs, separate from archived results.')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    output, project = args.output.resolve(), args.project.resolve()
    deep, web = args.deepflood_zip.resolve(), args.webcoos_zip.resolve()
    for name, path in [('Deepflood', deep), ('WebCOOS', web)]:
        if not path.is_file():
            parser.error(f'{name} ZIP does not exist: {path}')
    if output.exists() and any(output.iterdir()) and not args.resume:
        parser.error('The output directory is not empty; select --resume or a new directory')
    prepared = output / 'prepared'
    manifest = prepared / 'samples_used.json'
    if not manifest.is_file():
        call('e14', 'import_flood_data.py', '--dataset', 'both', '--deepflood', deep,
             '--webcoos', web, '--output', prepared)
    e14, e15, e16, e19 = [output / name for name in ('e14', 'e15', 'e16', 'e19')]
    common = ['--project-root', project]
    options = ['--resume'] if (e14 / 'run_metadata.json').is_file() else []
    call('e14', 'run_experiment.py', *common, '--samples', manifest, '--output', e14, *options)
    options = ['--resume'] if (e15 / 'run_metadata.json').is_file() else []
    call('e15', 'run_e15_diagnostic.py', *common, '--baseline', e14, '--output', e15, *options)
    options = ['--resume'] if (e16 / 'run_metadata.json').is_file() else []
    call('e16', 'run_e16.py', *common, '--baseline', e14, '--cache-e15', e15, '--output', e16, *options)
    # E19 uses explicit width/height and binary encoding in its manifest schema.
    source = json.loads(manifest.read_text(encoding='utf-8'))
    samples = []
    for item in source['samples']:
        if item['dataset_id'] != 'hydroshare_deepflood_2024':
            continue
        row = dict(item)
        row['width'], row['height'] = row['original_size']
        row['gt_encoding'] = 'zero_255'
        samples.append(row)
    default_manifest = prepared / 'deepflood_default_manifest.json'
    default_manifest.write_text(json.dumps({'samples': samples}, indent=2) + '\n', encoding='utf-8')
    call('e19', 'run_e19.py', '--project', project, '--mode', 'meta',
         '--manifest', default_manifest, '--datasets', 'hydroshare_deepflood_2024', '--output', e19)

if __name__ == '__main__':
    main()
