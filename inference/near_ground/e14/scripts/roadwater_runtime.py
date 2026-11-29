"""Existing-runtime validation; no setup or download operations."""
import hashlib,inspect,subprocess,sys
from pathlib import Path

def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()

def validate_runtime(project, cfg):
    project = Path(project).resolve()
    venv = project/'.venv_sam3'
    if not (venv/'bin/python').is_file():
        raise RuntimeError(f'Existing environment not found: {venv}. This package will not install one.')
    if Path(sys.prefix).resolve() != venv.resolve():
        raise RuntimeError(f'Use the existing interpreter: {venv}/bin/python')
    repo = project/'third_party/sam3'
    actual = subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'], text=True, timeout=15).strip()
    dirty = subprocess.check_output(['git','-C',str(repo),'status','--porcelain'], text=True, timeout=15).strip()
    lock = (project/'configs/sam3_commit.txt').read_text(encoding='utf-8').strip()
    if actual != cfg['sam3_commit'] or lock != actual or dirty:
        raise RuntimeError('Existing SAM3 source/lock differs or has local changes; preserved without modification.')
    checkpoint = project/cfg['checkpoint']
    if checkpoint.stat().st_size != cfg['checkpoint_bytes']:
        raise RuntimeError('Existing checkpoint size mismatch; no download attempted.')
    print('Checking the existing checkpoint fingerprint (no download)...', flush=True)
    weight_hash = sha256_file(checkpoint)
    if weight_hash != cfg['checkpoint_sha256']:
        raise RuntimeError('Existing checkpoint fingerprint mismatch; preserved without modification.')
    import torch
    import sam3
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    if not Path(sam3.__file__).resolve().is_relative_to(repo.resolve()):
        raise RuntimeError('Imported SAM3 does not belong to this project.')
    if not torch.cuda.is_available():
        raise RuntimeError('No available CUDA device in the existing interpreter. No empty masks will be substituted.')
    if cfg['precision'] == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Configured bfloat16 is not supported by this CUDA device.')
    for name, expected in [('set_image', {'image'}), ('set_text_prompt', {'prompt','state'}),
                           ('add_geometric_prompt', {'box','label','state'}), ('reset_all_prompts', {'state'})]:
        if not expected.issubset(inspect.signature(getattr(Sam3Processor, name)).parameters):
            raise RuntimeError(f'Pinned processor API mismatch: {name}')
    if not {'checkpoint_path','load_from_HF','enable_inst_interactivity','compile'}.issubset(inspect.signature(build_sam3_image_model).parameters):
        raise RuntimeError('Pinned model builder API mismatch.')
    files = ['sam3/model/sam3_image_processor.py','sam3/model/geometry_encoders.py','sam3/model_builder.py']
    info = dict(sam3_commit=actual, source_dirty=False, checkpoint_sha256=weight_hash,
                source_file_sha256={f:sha256_file(repo/f) for f in files},
                python=sys.version, executable=sys.executable, torch=str(torch.__version__),
                cuda_wheel=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
    try:
        info['nvidia_smi_before'] = subprocess.check_output(
            ['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu','--format=csv,noheader'],
            text=True, timeout=15).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        info['nvidia_smi_note'] = str(exc)
    return torch, build_sam3_image_model, Sam3Processor, checkpoint, info

