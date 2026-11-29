"""Read only tensor data from the fixed published checkpoint.

The original training checkpoint contains unrelated NumPy/date/time objects.
Their pickle GLOBAL/REDUCE operations are represented as inert Symbol objects;
no referenced Python code is imported or called. Only the validated tensor
storage specification is copied into a new torch checkpoint. The result is then
loaded by torch.load(weights_only=True), never by an unrestricted torch loader.
"""
from __future__ import annotations
import io
import json
import os
import pickle
import pickletools
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import re
import zipfile
import hashlib

from download_unet_checkpoint import verified_cache
from run_deeplab_official import sha256, write_json

ALLOWED_OPS = frozenset('APPEND APPENDS BINFLOAT BINGET BININT BININT1 BININT2 BINPERSID BINPUT BINUNICODE BUILD EMPTY_DICT EMPTY_LIST EMPTY_TUPLE GLOBAL LONG1 LONG_BINGET LONG_BINPUT MARK NEWFALSE NEWTRUE NONE PROTO REDUCE SETITEM SETITEMS STOP TUPLE TUPLE1 TUPLE2 TUPLE3'.split())

class Symbol:
    def __init__(self, name, args=None):
        self.name = name
        self.args = args
        self.state = None
    def __call__(self, *args):
        return Symbol(self.name, args)
    def __setstate__(self, state):
        self.state = state

class SymbolReader(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('collections', 'OrderedDict'):
            return OrderedDict
        return Symbol(module + '.' + name)
    def persistent_load(self, value):
        return Symbol('PERSISTENT_STORAGE', value)

def read_symbols(payload):
    if len(payload) > 4 * 1024 * 1024:
        raise ValueError('Unexpected checkpoint metadata size')
    for op, arg, position in pickletools.genops(payload):
        if op.name not in ALLOWED_OPS:
            raise ValueError(f'Unsupported pickle opcode {op.name} at {position}; no code executed')
    result = SymbolReader(io.BytesIO(payload)).load()
    if not isinstance(result, dict):
        raise ValueError('Checkpoint metadata is not a dictionary')
    return result

@dataclass(frozen=True)
class StorageSpec:
    key: str
    count: int
    typename: str

class TensorProxy:
    def __init__(self, torch, storage, offset, shape, stride):
        self.torch, self.storage, self.offset, self.shape, self.stride = torch, storage, offset, shape, stride
    def __reduce__(self):
        return (self.torch._utils._rebuild_tensor_v2,
                (self.storage, self.offset, self.shape, self.stride, False, OrderedDict()))

class TensorPickler(pickle.Pickler):
    def __init__(self, file, torch):
        super().__init__(file, protocol=2)
        self.torch = torch
    def persistent_id(self, obj):
        if isinstance(obj, StorageSpec):
            storage_type = {'torch.FloatStorage': self.torch.FloatStorage}[obj.typename]
            return ('storage', storage_type, obj.key, 'cpu', obj.count)
        return None

def tensor_specs(metadata, expected_shapes):
    state = metadata.get('model_state_dict')
    if not isinstance(state, dict) or set(state) != set(expected_shapes):
        raise ValueError('Original checkpoint state_dict keys differ from the pinned 364-key source inventory')
    specs, storages = OrderedDict(), {}
    for key, obj in state.items():
        if not isinstance(obj, Symbol) or obj.name != 'torch._utils._rebuild_tensor_v2' or len(obj.args) != 6:
            raise ValueError(f'Unsupported tensor description: {key}')
        storage, offset, shape, stride, requires_grad, hooks = obj.args
        if not isinstance(storage, Symbol) or storage.name != 'PERSISTENT_STORAGE' or len(storage.args) != 5:
            raise ValueError(f'Invalid storage: {key}')
        tag, typ, skey, location, count = storage.args
        if tag != 'storage' or not isinstance(typ, Symbol) or typ.name != 'torch.FloatStorage':
            raise ValueError(f'Only exact FloatStorage model parameters are supported: {key}')
        if not isinstance(skey, str) or not re.fullmatch(r'\d+', skey) or type(count) is not int or not 0 < count < 100_000_000:
            raise ValueError('Invalid storage identity or size')
        if type(offset) is not int or offset < 0 or not isinstance(shape, tuple) or not isinstance(stride, tuple):
            raise ValueError('Invalid tensor offset/shape/stride')
        if any(type(x) is not int or x <= 0 for x in shape + stride) or len(shape) != len(stride):
            raise ValueError('Unsupported tensor shape/stride')
        expected = expected_shapes[key]
        if list(shape) != expected['shape'] or list(stride) != expected['stride'] or offset != expected['storage_offset']:
            raise ValueError(f'Tensor descriptor differs from pinned source metadata: {key}')
        if offset + sum((n - 1) * s for n, s in zip(shape, stride)) >= count:
            raise ValueError('Tensor view exceeds its storage')
        spec = StorageSpec(skey, count, typ.name)
        if skey in storages and storages[skey] != spec:
            raise ValueError('Storage key reused with conflicting metadata')
        storages[skey] = spec
        specs[key] = (spec, offset, shape, stride)
    return specs, storages

def validate_metadata(metadata):
    # These fields are independently documented by the author's checkpoint.
    required = {'architecture': 'UNetResNet', 'backbone': 'resnet50', 'image_channels': 3,
                'classes': 2, 'image_input_size': 256, 'normalization': 'gn'}
    actual = {}
    for key, value in required.items():
        if metadata.get(key) != value:
            raise ValueError(f'Checkpoint {key!r} mismatch: {metadata.get(key)!r} vs {value!r}')
        actual[key] = value
    for key, value in [('dataset_mean', [0.381, 0.380, 0.373]), ('dataset_std', [0.104, 0.103, 0.103])]:
        if metadata.get(key) != value:
            raise ValueError(f'Checkpoint {key!r} differs from pinned source values')
        actual[key] = value
    return actual

def convert_tensor_only(checkpoint, torch, shapes_path):
    checkpoint = Path(checkpoint).resolve()
    checks = verified_cache(checkpoint)
    if not checks:
        raise FileNotFoundError(f'Author checkpoint not found: {checkpoint}')
    source_hash = checks['sha256']
    clean = checkpoint.with_name(checkpoint.stem + '.tensor_only.pt')
    receipt = clean.with_suffix(clean.suffix + '.provenance.json')
    code_hash = sha256(__file__)
    if clean.exists() or receipt.exists():
        if not clean.is_file() or not receipt.is_file():
            raise ValueError('Incomplete tensor-only cache. Preserve it and use a new checkpoint directory.')
        record = json.loads(receipt.read_text())
        if record.get('original_sha256') != source_hash or record.get('converter_sha256') != code_hash or record.get('tensor_only_sha256') != sha256(clean):
            raise ValueError('Tensor-only cache identity differs; do not reuse it')
        return clean, record
    expected = json.loads(Path(shapes_path).read_text())
    tmp = clean.with_suffix(clean.suffix + '.tmp')
    copied = {}
    try:
        with zipfile.ZipFile(checkpoint) as zin:
            names = zin.namelist()
            matches = [n for n in names if n.endswith('/data.pkl')]
            if len(matches) != 1 or len(names) != len(set(names)):
                raise ValueError('Ambiguous PyTorch archive metadata')
            prefix = matches[0][:-len('data.pkl')]
            if zin.getinfo(matches[0]).file_size > 4 * 1024 * 1024:
                raise ValueError('Too large PyTorch metadata')
            metadata = read_symbols(zin.read(matches[0]))
            model_metadata = validate_metadata(metadata)
            specs, storages = tensor_specs(metadata, expected)
            output_state = OrderedDict((k, TensorProxy(torch, *v)) for k, v in specs.items())
            buf = io.BytesIO()
            TensorPickler(buf, torch).dump(output_state)
            with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_STORED, allowZip64=True) as zout:
                zout.writestr('archive/data.pkl', buf.getvalue())
                zout.writestr('archive/version', '3\n')
                if prefix + 'byteorder' in names:
                    byteorder = zin.read(prefix + 'byteorder')
                    if byteorder != b'little':
                        raise ValueError('Unsupported checkpoint byte order')
                zout.writestr('archive/byteorder', 'little')
                for skey, spec in storages.items():
                    member = prefix + 'data/' + skey
                    info = zin.getinfo(member)
                    if info.file_size != spec.count * 4 or info.flag_bits & 1:
                        raise ValueError(f'Unexpected storage length: {skey}')
                    h = hashlib.sha256()
                    n = 0
                    with zin.open(member) as src, zout.open('archive/data/' + skey, 'w', force_zip64=True) as dst:
                        while chunk := src.read(4 * 1024 * 1024):
                            h.update(chunk)
                            n += len(chunk)
                            dst.write(chunk)
                    copied[skey] = {'bytes': n, 'sha256': h.hexdigest(), 'original_crc32': f'{info.CRC:08x}'}
            with zipfile.ZipFile(tmp) as check:
                for skey, rec in copied.items():
                    h = hashlib.sha256()
                    with check.open('archive/data/' + skey) as stream:
                        while chunk := stream.read(4 * 1024 * 1024): h.update(chunk)
                    if h.hexdigest() != rec['sha256']:
                        raise ValueError('Copied tensor bytes changed')
        # Even the converted artifact is only loaded through restricted tensor loading.
        state = torch.load(tmp, map_location='cpu', weights_only=True)
        if set(state) != set(expected):
            raise ValueError('Converted keys changed')
        for key, tensor in state.items():
            if not torch.is_tensor(tensor) or tensor.dtype != torch.float32 or list(tensor.shape) != expected[key]['shape']:
                raise ValueError(f'Converted tensor failed shape/dtype validation: {key}')
            if not torch.isfinite(tensor).all():
                raise ValueError(f'Nonfinite original model parameter: {key}')
        del state
        os.replace(tmp, clean)
        record = {'original_sha256': source_hash, 'original_crc32': checks['crc32_hex'],
                  'tensor_only_sha256': sha256(clean), 'converter_sha256': code_hash,
                  'weight_values_changed': False, 'storage_bytes_preserved_and_verified': True,
                  'original_training_metadata_executed': False, 'torch_load_weights_only': True,
                  'model_metadata': model_metadata, 'state_dict_keys': len(specs),
                  'unique_storages': len(storages), 'storages': copied}
        write_json(receipt, record)
        return clean, record
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
