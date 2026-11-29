#!/usr/bin/env python3
"""Run unchanged published checkpoints. This launcher contains no training stage."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT=ROOT/'results/pretrained'

def run(command, log, env=None):
    print('\nRUN: '+' '.join(map(str,command)),flush=True)
    with log.open('a',encoding='utf-8') as stream:
        stream.write('\nCOMMAND '+json.dumps(list(map(str,command)),ensure_ascii=False)+'\n');stream.flush()
        with subprocess.Popen(list(map(str,command)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                              text=True,bufsize=1,env=env) as process:
            for line in process.stdout:
                print(line,end='',flush=True);stream.write(line);stream.flush()
            code=process.wait()
        if code:raise RuntimeError(f'Command exited {code}; see {log}')

def setup_tf(cpu, log):
    envdir=ROOT/('runtime/tensorflow_cpu' if cpu else 'runtime/tensorflow_gpu')
    python=envdir/'bin/python'
    if not python.exists():
        envdir.parent.mkdir(parents=True,exist_ok=True)
        run([sys.executable,'-m','venv',envdir],log)
    test=subprocess.run([str(python),'-c','import tensorflow as tf; import PIL; assert tf.__version__=="2.18.0"; assert PIL.__version__=="11.3.0"'],
        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    if test.returncode:
        wheel='tensorflow-cpu==2.18.0' if cpu else 'tensorflow[and-cuda]==2.18.0'
        run([python,'-m','pip','install','--require-virtualenv','--disable-pip-version-check','--no-input',wheel,'numpy==2.0.2','Pillow==11.3.0'],log)
    env=dict(os.environ)
    env['TF_CPP_MIN_LOG_LEVEL']='2'
    nvidia_dirs=sorted(envdir.glob('lib/python*/site-packages/nvidia/*/lib'))
    if nvidia_dirs:
        env['LD_LIBRARY_PATH']=':'.join(map(str,nvidia_dirs))+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    if not cpu:
        run([python,'-c','import tensorflow as tf; ds=tf.config.list_physical_devices("GPU"); print("TensorFlow GPU:",ds); assert ds, "TensorFlow cannot see GPU; use --cpu explicitly or check the TensorFlow CUDA configuration"'],log,env)
    return python,env

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',type=Path,help='Optional legacy project with .venv_sam3/bin/python.')
    p.add_argument('--python',type=Path,help='Python interpreter for preparation and PyTorch inference; defaults to the current interpreter.')
    p.add_argument('--data-root',type=Path,action='append',required=True,help='Directory containing the original dataset archive or extracted dataset; repeat to search multiple roots.')
    p.add_argument('--e17-dir',type=Path,help='Legacy E17 directory; required only when CVFD is included.')
    p.add_argument('--output',type=Path)
    p.add_argument('--datasets',nargs='+',choices=['deepflood','webcoos','sazara'],default=['deepflood','webcoos','sazara'])
    p.add_argument('--skip-cvfd',action='store_true')
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--check-only',action='store_true',help='prepare/validate data only, without weights, installations or model calls')
    p.add_argument('--cvfd-run',type=Path)
    args=p.parse_args()
    if not args.skip_cvfd and args.e17_dir is None:
        p.error('--e17-dir is required unless --skip-cvfd is specified')
    out=(args.output or (args.project/'outputs/roadwater_e18_pretrained_v1' if args.project else DEFAULT_OUTPUT)).expanduser().resolve()
    out.mkdir(parents=True,exist_ok=True)
    log=out/'launcher.log'
    sam_python=(args.python or (args.project/'.venv_sam3/bin/python' if args.project else Path(sys.executable))).expanduser().resolve()
    if not sam_python.exists():
        if args.check_only:sam_python=Path(sys.executable)
        else:raise FileNotFoundError(f'Python interpreter not found: {sam_python}. Supply --python with an existing interpreter.')
    start={'datasets':args.datasets,'include_cvfd':not args.skip_cvfd,'no_training':True,
           'source_checkpoint_selection':'predeclared original Google ADE20K and first source-site/fold water U-Net',
           'original_sam3_environment_modified':False,'output':str(out)}
    (out/'launcher_settings.json').write_text(json.dumps(start,ensure_ascii=False,indent=2)+'\n')
    try:
        cmd=[sam_python,ROOT/'scripts/prepare_public_data.py','--output',out/'data','--datasets',*args.datasets]
        for root in args.data_root:cmd+=['--data-root',root]
        if not args.skip_cvfd:cmd+=['--include-cvfd','--e17-dir',args.e17_dir]
        run(cmd,log)
        full=out/'data/manifest_all.json';pilot=out/'data/manifest_pilot.json'
        run([sam_python,ROOT/'scripts/run_deeplab_official.py','--manifest',full,'--validate-only'],log)
        if args.check_only:
            print(f'CHECK COMPLETE: source images and labels validated; no models/install/downloads. LOG={log}',flush=True)
            return
        run([sam_python,'-c','import torch,torchvision,cv2; print("Existing PyTorch:",torch.__version__,"torchvision:",torchvision.__version__,"OpenCV:",cv2.__version__); '+
             ('print("Requested CPU inference")' if args.cpu else 'assert torch.cuda.is_available(), "CUDA unavailable in existing environment"')],log)
        weights=ROOT/'weights';weights.mkdir(exist_ok=True)
        dl=weights/'deeplabv3_xception_ade20k_train_2018_05_29.tar.gz'
        unet=weights/'DiglisLock_fold1_best.pt'
        run([sam_python,ROOT/'scripts/download_deeplab_checkpoint.py','--output',dl],log)
        run([sam_python,ROOT/'scripts/download_unet_checkpoint.py','--output',unet],log)
        tfpython,tfenv=setup_tf(args.cpu,log)
        device_flags=['--cpu'] if args.cpu else []
        # Pilot gates are operational completion checks, never IoU-driven selection.
        for suffix,manifest in [('pilot',pilot),('all',full)]:
            run([tfpython,ROOT/'scripts/run_deeplab_official.py','--manifest',manifest,'--model-tar',dl,
                 '--output',out/f'deeplab_{suffix}',*device_flags],log,tfenv)
            run([sam_python,ROOT/'scripts/run_unet_published.py','--manifest',manifest,'--checkpoint',unet,
                 '--output',out/f'unet_{suffix}','--small-images','pad-reflect',*device_flags],log)
        cvfd=args.cvfd_run or (args.project/'outputs/roadwater_e17_cvfd458_fixed_v1' if args.project else None)
        collect=[sam_python,ROOT/'scripts/collect_comparison.py','--manifest',full,
                 '--deeplab-out',out/'deeplab_all','--unet-out',out/'unet_all','--output',out/'comparison']
        if not args.skip_cvfd and cvfd is not None:collect+=['--cvfd-run',cvfd]
        run(collect,log)
        print(f'BASELINE RUN COMPLETE. OUTPUT_DIR={out}',flush=True)
        print(f'Comparison: {out / "comparison/report.html"}',flush=True)
        print(f'FEEDBACK_ZIP={out / "comparison/E18_pretrained_feedback.zip"}',flush=True)
    except Exception as exc:
        (out/'launcher_failure.json').write_text(json.dumps({'error':str(exc),'training_executed':False,'log':str(log)},ensure_ascii=False,indent=2)+'\n')
        print(f'RUN STOPPED: {exc}\nKeep existing files and repeat the same command after resolving the error to resume. Log: {log}',file=sys.stderr)
        raise

if __name__=='__main__':main()
