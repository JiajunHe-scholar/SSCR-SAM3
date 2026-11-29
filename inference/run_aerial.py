#!/usr/bin/env python3
"""Prepare AIFloodSense and run the fixed SSCR-SAM3 evaluation protocol."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def call(script: str, *arguments: object) -> None:
    command = [sys.executable, str(ROOT / 'aerial/scripts' / script), *map(str, arguments)]
    print('Running ' + script, flush=True)
    subprocess.run(command, check=True)

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-zip', type=Path, required=True, help='Original AIFloodSense dataset ZIP.')
    parser.add_argument('--sam3-repo', type=Path, required=True, help='Clean checkout at the recorded SAM3 commit.')
    parser.add_argument('--checkpoint', type=Path, required=True, help='SAM3 checkpoint matching the recorded SHA-256.')
    parser.add_argument('--output', type=Path, required=True, help='Directory for a new run, separate from archived results.')
    parser.add_argument('--subset', choices=('test', 'smoke', 'all'), default='test')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--prepare-only', action='store_true', help='Validate and prepare inputs without loading SAM3.')
    args = parser.parse_args()
    data_zip, output = args.data_zip.resolve(), args.output.resolve()
    if not data_zip.is_file():
        parser.error('--data-zip does not exist')
    if (output / 'run_identity.json').exists() and not args.resume:
        parser.error('The output already contains a run; select --resume or a new directory')
    prepared = output / 'prepared'
    call('prepare_aifloodsense.py', '--zip', data_zip, '--output', prepared, '--smoke-count', 24)
    if args.prepare_only:
        return
    arguments = ['--manifest', prepared / 'manifest_all.csv', '--output', output,
                 '--sam3-repo', args.sam3_repo.resolve(), '--checkpoint', args.checkpoint.resolve(),
                 '--device', args.device, '--subset', args.subset, '--no-feedback']
    if args.resume:
        arguments.append('--resume')
    if args.subset == 'smoke':
        arguments += ['--sample-ids', prepared / 'smoke_train24.csv']
    elif args.subset == 'all':
        arguments += ['--smoke-first', prepared / 'smoke_train24.csv']
    call('run_e20.py', *arguments)
    call('summarize_e20.py', '--manifest', prepared / 'manifest_all.csv', '--output', output,
         '--sample-ids', prepared / 'smoke_train24.csv')

if __name__ == '__main__':
    main()
