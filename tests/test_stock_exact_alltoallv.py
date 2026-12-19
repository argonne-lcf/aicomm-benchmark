"""Stock Hydra exact alltoallv configuration and transport contracts."""
import json
import logging
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from aicomm_benchmark.config.validation import ConfigValidator


def config():
    return OmegaConf.create({
        'framework': 'pytorch', 'ccl_backend': 'gloo', 'device_type': 'cpu',
        'memory_source': 'host', 'task': {'comm_group': 'flatview',
        'num_compute_nodes': 1, 'num_devices_per_node': 2, 'device_ids_per_node': [0, 1],
        'verify_correctness': True, 'collective': {'collective_name': 'alltoallv',
        'collective_op': None, 'iterations': 2, 'warmup_iterations': 1, 'payload': {
        'peer_splits': [[0, 2], [1, 4]], 'row_width': 3, 'dtype': 'float32'}}}})


def validate(cfg, rank=0):
    from aicomm_benchmark.comm.collectives import init_framework_constants
    init_framework_constants('pytorch')
    spec = Path(__file__).resolve().parents[1] / 'aicomm_benchmark/config/config_spec.json'
    return ConfigValidator(json.loads(spec.read_text())).validate(
        cfg, cfg.task, cfg.task.comm_group, rank, logging.getLogger('exact'))


def test_validator_accepts_unequal_exact_sends_and_local_byte_counts():
    assert validate(config()) == (True, 24)
    assert validate(config(), 1) == (True, 60)


@pytest.mark.parametrize('path,value', [
    ('task.verify_correctness', False), ('task.verify_correctness', 'true'),
    ('memory_source', 'gpu'), ('ccl_backend', 'torchcomms'), ('framework', 'jax'), ('task.comm_group', 'within_node'),
    ('task.device_ids_per_node', [0, 0]), ('task.device_ids_per_node', [False, 1]),
    ('task.collective.add_mxm_compute', True), ('task.num_compute_nodes', True),
    ('task.collective.iterations', 0), ('task.collective.iterations', 1.5),
    ('task.collective.warmup_iterations', -1), ('task.collective.collective_op', 'sum'),
    ('task.collective.payload.buffer_size', None), ('task.collective.payload.count', 3),
    ('task.collective.payload.peer_splits', [[0, True], [1, 1]]),
    ('task.collective.payload.peer_splits', [[0, 1.5], [1, 1]]),
    ('task.collective.payload.peer_splits', [[0, 1], [1]]),
    ('task.collective.payload.peer_splits', [[0, -1], [1, 1]]),
    ('task.collective.payload.dtype', 'uint7'), ('task.collective.payload.row_width', 0),
    ('task.collective.payload.dtype', 'float16'),
])
def test_invalid_config(path, value):
    cfg = config()
    if value == 'float16':  # More unique iteration/element tags than the dtype can hold.
        cfg.task.collective.iterations = 10000
    OmegaConf.update(cfg, path, value)
    assert validate(cfg) == (False, None)


def test_verified_native_xccl_config():
    cfg = config()
    cfg.ccl_backend, cfg.device_type, cfg.memory_source = 'xccl', 'gpu', 'gpu'
    assert validate(cfg) == (True, 24)


@pytest.mark.parametrize('backend,cuda,xpu', [('xccl', True, False), ('nccl', False, True)])
def test_exact_backend_cannot_fall_back_to_wrong_device(monkeypatch, backend, cuda, xpu):
    import torch
    cfg = config()
    cfg.ccl_backend, cfg.device_type, cfg.memory_source = backend, 'gpu', 'gpu'
    monkeypatch.setattr(torch.distributed, 'is_nccl_available', lambda: True)
    monkeypatch.setattr(torch.distributed.distributed_c10d, 'is_xccl_available', lambda: True, raising=False)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: cuda)
    monkeypatch.setattr(torch.xpu, 'is_available', lambda: xpu)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2 if cuda else 0)
    monkeypatch.setattr(torch.xpu, 'device_count', lambda: 2 if xpu else 0)
    assert not ConfigValidator({}).validate_runtime(cfg, cfg.task, 'flatview', 2, 0,
                                                    logging.getLogger('exact'))


def test_row_width_required():
    cfg = config()
    del cfg.task.collective.payload.row_width
    assert validate(cfg) == (False, None)


@pytest.mark.parametrize('on_gpu,expected', [(False, True), (True, False)])
def test_runtime_ids_checked_on_gpu_not_cpu(monkeypatch, on_gpu, expected):
    import torch
    cfg = config()
    if on_gpu:
        cfg.device_type, cfg.ccl_backend = 'gpu', 'nccl'
    cfg.task.device_ids_per_node = [0, 7]
    monkeypatch.setattr(torch.distributed, 'is_nccl_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: on_gpu)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    assert ConfigValidator({}).validate_runtime(cfg, cfg.task, 'flatview', 2, 0,
                                                logging.getLogger('exact')) is expected
