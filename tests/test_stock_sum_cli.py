"""Invoke the Hydra entry point in a fresh process; no worker wrapper."""
import json
import os
from pathlib import Path
import subprocess
import socket
import sys

import pytest


def run_sum(tmp_path, *overrides, bad_result=False):
    pytest.importorskip('torch')
    pytest.importorskip('mpi4py.MPI')
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, '-m', 'aicomm_benchmark', 'device_type=cpu',
               'memory_source=host', 'ccl_backend=gloo',
               'simple-allreduce.collective.iterations=1',
               'simple-allreduce.collective.warmup_iterations=0', *overrides]
    if bad_result:
        # Test-only fault: preserve the normal checker but corrupt SUM data.
        command[1:3] = ['-c', 'from aicomm_benchmark.aicomm_main import COLLECTIVES,main; '
                         'COLLECTIVES["allreduce"]=lambda x,*a,**kw:x.fill_(-99); main()']
    with socket.socket() as sock:
        sock.bind(('', 0))
        port = str(sock.getsockname()[1])
    proc = subprocess.run(command, cwd=tmp_path, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=90,
                          env={**os.environ, 'PYTHONPATH': str(root),
                               'MASTER_PORT': port, 'RUN_LOG_DIR': str(tmp_path), 'OMP_NUM_THREADS': '1'})
    assert any('MASTER_PORT' in line and line.endswith('= ' + port) for line in proc.stdout.splitlines())
    return proc


@pytest.mark.parametrize('overrides', [
    ['simple-allreduce.collective.payload.dtype=not-a-dtype'],
    ['simple-allreduce.collective.payload.buffer_size=null',
     'simple-allreduce.collective.payload.count=1.5'],
    ['simple-allreduce.collective.iterations=0'],
    ['simple-allreduce.collective.collective_op=unknown'],
    ['simple-allreduce.collective.payload.buffer_size=0B'],
    ['simple-allreduce.num_devices_per_node=2'],
])
def test_verified_sum_cannot_publish_empty_or_wrong_size(tmp_path, overrides):
    proc = run_sum(tmp_path, *overrides)
    assert proc.returncode != 0 and 'ValueError:' in proc.stdout, proc.stdout[-1500:]
    assert not (tmp_path / 'results.json').exists()


def test_verified_sum_emits_one_nonempty_measurement(tmp_path):
    proc = run_sum(tmp_path)
    assert proc.returncode == 0, proc.stdout[-2000:]
    doc = json.loads((tmp_path / 'results.json').read_text())
    assert doc['correctness']['total_checks'] == 1
    assert doc['correctness']['passed']
    assert len(doc['measurements']) == 1


def test_corrupt_verified_sum_cannot_publish_bandwidth(tmp_path):
    proc = run_sum(tmp_path, bad_result=True)
    assert proc.returncode != 0 and 'verification incomplete or failed' in proc.stdout
    assert '[BANDWIDTH]' not in proc.stdout
    assert not (tmp_path / 'results.csv').exists()
