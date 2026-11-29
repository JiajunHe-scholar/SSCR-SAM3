#!/usr/bin/env python3
"""FIX1 CPU device-placement regression; no SAM3 inference or experiment scores.

Tests invoke the actual FIX1 placement function and RealSam3Backend constructor.
Only external torch/SAM3 dependencies are test doubles. Temporary checkpoint
fixtures are deleted automatically; mocked runtime JSON is never written.
"""
from __future__ import annotations

import ast
from contextlib import ExitStack, redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np


PACKAGE = Path(__file__).resolve().parents[1]
SCRIPTS = PACKAGE / 'scripts'
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location('e20_fix1_device_under_test', SCRIPTS / 'run_e20.py')
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class FakeDevice:
    def __init__(self, value):
        text = str(value)
        self.type, _, index = text.partition(':')
        self.index = int(index) if index else None

    def __str__(self):
        return self.type + (f':{self.index}' if self.index is not None else '')

    def __eq__(self, other):
        return isinstance(other, FakeDevice) and (self.type, self.index) == (other.type, other.index)


class FakeTensor:
    def __init__(self, dtype='torch.float32'):
        self.device = FakeDevice('cpu')
        self.dtype = dtype


class FakeModule:
    def __init__(self, current_gpu=lambda: 0, stuck=None):
        self.params = {'conv.weight': FakeTensor(), 'norm.weight': FakeTensor()}
        self.buffers = {'running_mean': FakeTensor(), 'num_batches_tracked': FakeTensor('torch.int64')}
        self.current_gpu = current_gpu
        self.stuck = stuck
        self.cuda_calls = 0
        self.to_calls = []
        self.eval_calls = 0

    def named_parameters(self):
        return iter(self.params.items())

    def named_buffers(self):
        return iter(self.buffers.items())

    def cuda(self):
        self.cuda_calls += 1
        target = FakeDevice(f'cuda:{self.current_gpu()}')
        for value in (*self.params.values(), *self.buffers.values()):
            value.device = target
        return self

    def to(self, *, device):
        # This signature deliberately rejects any dtype/cast argument.
        self.to_calls.append(str(device))
        for name, value in (*self.params.items(), *self.buffers.items()):
            if name != self.stuck:
                value.device = FakeDevice(device)
        return self

    def eval(self):
        self.eval_calls += 1
        return self


def pinned_setup_function():
    candidates = [PACKAGE / 'docs/pinned_model_builder.py',
                  PACKAGE.parent.parent / 'e20_fix1_provenance/model_builder.py']
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise AssertionError('Missing audited pinned _setup_device_and_mode source excerpt')
    tree = ast.parse(path.read_text(encoding='utf-8'))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
              and n.name == '_setup_device_and_mode')
    namespace = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['_setup_device_and_mode']


class DeviceFixTests(unittest.TestCase):
    def test_pinned_official_helper_reproduces_cuda_index_bug(self):
        setup = pinned_setup_function()
        literal = setup(FakeModule(), 'cuda', True)
        indexed = setup(FakeModule(), 'cuda:0', True)
        self.assertEqual(literal.cuda_calls, 1)
        self.assertEqual(str(literal.params['conv.weight'].device), 'cuda:0')
        self.assertEqual(indexed.cuda_calls, 0)
        self.assertEqual(str(indexed.params['conv.weight'].device), 'cpu')
        self.assertGreater(indexed.eval_calls, 0)

    def test_real_placement_moves_parameters_and_buffers_without_dtype_cast(self):
        model = FakeModule()
        before = {name: tensor.dtype for name, tensor in
                  (*model.named_parameters(), *model.named_buffers())}
        result, report = r.place_and_check_model(model, types.SimpleNamespace(device=FakeDevice), 'cuda:1')
        self.assertIs(result, model)
        self.assertEqual(model.to_calls, ['cuda:1'])
        self.assertEqual(report['parameters_checked'], 2)
        self.assertEqual(report['buffers_checked'], 2)
        self.assertEqual(report['tensor_devices'], {'cuda:1': 4})
        self.assertFalse(report['weight_dtype_cast_requested'])
        after = {name: tensor.dtype for name, tensor in
                 (*model.named_parameters(), *model.named_buffers())}
        self.assertEqual(before, after)
        self.assertEqual(report['tensor_dtypes'], {'torch.float32': 3, 'torch.int64': 1})

    def test_real_placement_rejects_residual_cpu_parameter_or_buffer(self):
        for name, kind in [('conv.weight', 'parameter'), ('running_mean', 'buffer')]:
            with self.subTest(residual=name):
                with self.assertRaisesRegex(RuntimeError, f'{kind}:{name}=cpu'):
                    r.place_and_check_model(FakeModule(stuck=name),
                                           types.SimpleNamespace(device=FakeDevice), 'cuda:0')

    def test_actual_backend_constructor_uses_literal_builder_and_indexed_processors(self):
        setup = pinned_setup_function()
        for requested, expected in [('cuda', 'cuda:0'), ('cuda:0', 'cuda:0'), ('cuda:1', 'cuda:1')]:
            with self.subTest(device=requested), tempfile.TemporaryDirectory(prefix='e20_cpu_device_only_') as tmp:
                folder = Path(tmp)
                repo, out = folder / 'repo', folder / 'out'
                repo.mkdir()
                out.mkdir()
                checkpoint = folder / 'fake_checkpoint_NOT_MODEL.bin'
                checkpoint.write_bytes(b'CPU constructor fixture only')
                state = {'current': 0, 'selected': [], 'builders': [], 'processors': [], 'models': []}
                torch = types.ModuleType('torch')
                torch.__version__ = 'CPU_TEST_DOUBLE'
                torch.device = FakeDevice
                torch.manual_seed = lambda seed: None
                torch.version = types.SimpleNamespace(cuda='CPU_TEST_DOUBLE')
                torch.backends = types.SimpleNamespace(
                    cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=True)),
                    cudnn=types.SimpleNamespace(allow_tf32=True, benchmark=True))

                def set_device(device):
                    state['current'] = device.index
                    state['selected'].append(str(device))

                torch.cuda = types.SimpleNamespace(
                    is_available=lambda: True, is_bf16_supported=lambda: True,
                    set_device=set_device, synchronize=lambda: None,
                    current_device=lambda: state['current'],
                    get_device_name=lambda: 'CPU_TEST_DOUBLE_NOT_GPU',
                    get_device_properties=lambda index: types.SimpleNamespace(total_memory=1))

                def builder(device='cuda', eval_mode=True, checkpoint_path=None, load_from_HF=True,
                            enable_inst_interactivity=False, compile=False):
                    state['builders'].append(dict(device=device, checkpoint_path=checkpoint_path,
                        load_from_HF=load_from_HF, enable_inst_interactivity=enable_inst_interactivity,
                        compile=compile))
                    model = FakeModule(current_gpu=lambda: state['current'])
                    state['models'].append(model)
                    return setup(model, device, eval_mode)

                class Processor:
                    def __init__(self, model, resolution, device, **kwargs):
                        self.confidence_threshold = kwargs.get('confidence_threshold', 0.5)
                        state['processors'].append(dict(device=device, resolution=resolution, kwargs=kwargs))

                sam3 = types.ModuleType('sam3')
                sam3.__file__ = str(repo / 'sam3/__init__.py')
                model_module = types.ModuleType('sam3.model')
                builder_module = types.ModuleType('sam3.model_builder')
                builder_module.build_sam3_image_model = builder
                processor_module = types.ModuleType('sam3.model.sam3_image_processor')
                processor_module.Sam3Processor = Processor
                modules = {'torch': torch, 'sam3': sam3, 'sam3.model': model_module,
                           'sam3.model_builder': builder_module,
                           'sam3.model.sam3_image_processor': processor_module}
                numpy_state = np.random.get_state()
                try:
                    with ExitStack() as stack:
                        stack.enter_context(mock.patch.dict(sys.modules, modules))
                        stack.enter_context(mock.patch.object(sys, 'path', list(sys.path)))
                        stack.enter_context(mock.patch.object(r.subprocess, 'check_output',
                            side_effect=[r.PINNED_COMMIT + '\n', '']))
                        stack.enter_context(mock.patch.object(r, 'PINNED_CHECKPOINT_BYTES', checkpoint.stat().st_size))
                        stack.enter_context(mock.patch.object(r, 'sha256_file',
                            return_value=r.PINNED_CHECKPOINT_SHA256))
                        stack.enter_context(mock.patch.object(r, 'log_event'))
                        runtime_writer = stack.enter_context(mock.patch.object(r, 'atomic_json'))
                        stack.enter_context(redirect_stdout(io.StringIO()))
                        # Exercise the real constructor; never call image/text inference.
                        backend = r.RealSam3Backend(repo, checkpoint, requested, out)
                    self.assertEqual(state['selected'], [expected])
                    self.assertEqual(state['builders'][0]['device'], 'cuda')
                    self.assertFalse(state['builders'][0]['load_from_HF'])
                    self.assertEqual([p['device'] for p in state['processors']], [expected, expected])
                    self.assertNotIn('confidence_threshold', state['processors'][0]['kwargs'])
                    self.assertEqual(state['processors'][1]['kwargs']['confidence_threshold'], 0.3)
                    self.assertEqual(state['models'][0].cuda_calls, 1)
                    self.assertEqual(state['models'][0].to_calls, [expected])
                    self.assertEqual(backend.device, expected)
                    runtime = runtime_writer.call_args.args[1]
                    self.assertEqual(runtime['builder_device_argument'], 'cuda')
                    self.assertEqual(runtime['processor_device'], expected)
                    self.assertTrue(runtime['model_placement']['all_registered_tensors_on_target'])
                    self.assertFalse((out / 'runtime.json').exists())
                    self.assertFalse((out / 'masks').exists())
                finally:
                    np.random.set_state(numpy_state)


if __name__ == '__main__':
    print('CPU DEVICE REGRESSION ONLY: no real model, no SAM3 inference, no experimental scores.', flush=True)
    unittest.main(verbosity=2)
