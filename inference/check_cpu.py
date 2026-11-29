#!/usr/bin/env python3
"""Run the included CPU regression checks without loading model weights."""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TESTS = [
    'aerial/scripts/test_e20_cpu.py',
    'aerial/tests/test_device_fix1.py',
    'aerial/tests/test_summary_cpu.py',
    'near_ground/e14/tests/test_import_e14.py',
    'near_ground/e14/tests/test_run_e14.py',
    'near_ground/e15/tests/test_e15.py',
    'near_ground/e16/tests/test_e16.py',
    'near_ground/e19/tests/test_e19_cpu.py',
]
for relative in TESTS:
    print(f'\n{relative}', flush=True)
    subprocess.run([sys.executable, str(ROOT / relative)], check=True)
print('\nCPU regression checks passed. No GPU inference was performed.')
