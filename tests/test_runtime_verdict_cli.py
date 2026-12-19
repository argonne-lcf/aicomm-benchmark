"""End-to-end regressions for false success at the runtime validation boundary."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
CASE = Path(__file__).with_name('fixtures') / 'invalid-two-rank.yaml'


def run_case(tmp_path, entry=None, ranks=2, overrides=(), case=CASE):
    if not pytest.importorskip('torch.distributed').is_gloo_available():
        pytest.skip('local MPI regression requires Gloo')
    pytest.importorskip('mpi4py.MPI')
    launcher = shutil.which('mpiexec')
    if not launcher:
        pytest.skip('needs mpiexec matching mpi4py')
    with socket.socket() as sock:
        sock.bind(('', 0))
        port = str(sock.getsockname()[1])
    return subprocess.run([launcher, '-n', str(ranks), sys.executable,
                           *(entry or ['-m', 'aicomm_benchmark']),
                           f'--config-path={case.parent}', f'--config-name={case.stem}', *overrides],
                          cwd=tmp_path, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=60, env={**os.environ, 'PYTHONPATH': str(ROOT), 'MASTER_PORT': port,
                                           'CUDA_VISIBLE_DEVICES': '', 'ZE_AFFINITY_MASK': '',
                                           'RUN_LOG_DIR': str(tmp_path), 'OMP_NUM_THREADS': '1'})


def assert_rejected(run, tmp_path, reason):
    assert run.returncode != 0, run.stdout
    assert reason in run.stdout, run.stdout
    assert '[BANDWIDTH]' not in run.stdout
    assert not (tmp_path / 'results.json').exists()
    assert not (tmp_path / 'results.csv').exists()


def test_actual_two_rank_invalid_geometry(tmp_path):
    # Make the original CPU-only inventory deterministic: an empty Level Zero
    # affinity mask can still expose every XPU on Aurora. The MPI launcher,
    # validator, error propagation and filesystem checks remain real.
    entry = ['-c', 'import torch; torch.cuda.is_available=lambda: False; '
             'torch.xpu.is_available=lambda: False; '
             'from aicomm_benchmark.aicomm_main import main; main()']
    run = run_case(tmp_path, entry)
    assert_rejected(run, tmp_path, 'Need 2 GPUs per node but only 1 available')


def test_nonroot_launch_validation_failure_is_coordinated(tmp_path):
    code = '''
import aicomm_benchmark.aicomm_main as m
def geometry(cfg, size, rank, log):
    if rank: raise ValueError('local launch geometry unavailable')
    return size, False
m.validate_mpi_configuration = geometry
m.main()
'''
    run = run_case(tmp_path, ['-c', code])
    assert_rejected(run, tmp_path, 'launch geometry validation failed on rank 1')


@pytest.mark.parametrize('raises', [False, True])
def test_nonroot_only_validation_error_rejects_every_rank(tmp_path, raises):
    code = f'''
from mpi4py import MPI
from aicomm_benchmark.aicomm_main import ConfigValidator, main
rank = MPI.COMM_WORLD.rank
def probe(*args):
    if rank == 1 and {raises}: raise RuntimeError('local device probe failed')
    return rank == 0
ConfigValidator.validate_runtime = probe
main()
'''
    run = run_case(tmp_path, ['-c', code])
    assert_rejected(run, tmp_path, 'runtime validation failed on rank 1')
    # Each Hydra worker must see the rejection, not just the launcher killing peers.
    for rank in (0, 1):
        assert f'rank {rank} rejecting task' in run.stdout, run.stdout
    if raises:
        assert 'local device probe failed' in run.stdout


SINGLE = ('simple-allreduce.num_devices_per_node=1', 'simple-allreduce.device_ids_per_node=[0]')


@pytest.mark.parametrize('invalid', [{'iterations': 0}, {'collective_name': 'unknown'}])
def test_invalid_later_task_rejected_before_first_measurement(tmp_path, invalid):
    import copy
    import yaml

    cfg = yaml.safe_load(CASE.read_text())
    cfg['simple-allreduce'].update(num_devices_per_node=1, device_ids_per_node=[0])
    cfg['later'] = copy.deepcopy(cfg['simple-allreduce'])
    cfg['later']['collective'].update(invalid)
    cfg['order_of_run'].append('later')
    case = tmp_path / 'multiple.yaml'
    case.write_text(yaml.safe_dump(cfg))
    assert_rejected(run_case(tmp_path, ranks=1, case=case), tmp_path, 'rejecting task later')


def test_generic_verified_collective_cannot_publish_without_checks(tmp_path):
    # An unknown or unsupported checker can return without recording anything.
    entry = ['-c', 'import aicomm_benchmark.aicomm_main as m; '
             'm.check_collective_correctness=lambda *a,**kw:None; m.main()']
    run = run_case(tmp_path, entry, ranks=1, overrides=(*SINGLE, 'simple-allreduce.collective.collective_name=broadcast'))
    assert_rejected(run, tmp_path, 'broadcast verification incomplete or failed')


@pytest.mark.parametrize('verify', ['true', 'false'])
def test_no_measurement_cannot_succeed_even_when_checks_pass_or_are_disabled(tmp_path, verify):
    entry = ['-c', 'import aicomm_benchmark.aicomm_main as m; '
             'm.gather_and_print_all_bandwidths=lambda *a,**kw:None; m.main()']
    run = run_case(tmp_path, entry, ranks=1, overrides=(*SINGLE, f'simple-allreduce.verify_correctness={verify}'))
    assert_rejected(run, tmp_path, 'no measurement')


@pytest.mark.parametrize(('name', 'verify', 'checks'), [('broadcast', False, 0), ('barrier', True, 2)])
def test_deliberate_disabled_and_barrier_modes(tmp_path, name, verify, checks):
    run = run_case(tmp_path, ranks=1, overrides=(*SINGLE, f'simple-allreduce.collective.collective_name={name}',
                                                f'simple-allreduce.verify_correctness={str(verify).lower()}'))
    assert run.returncode == 0, run.stdout
    doc = json.loads((tmp_path / 'results.json').read_text())
    assert doc['correctness']['enabled'] is verify
    assert doc['correctness']['total_checks'] == checks
    assert doc['measurements'][0]['collective'] == name
