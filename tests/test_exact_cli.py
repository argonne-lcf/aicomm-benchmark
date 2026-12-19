"""Exercise the same Hydra entry point used by the wheel, with real MPI/Gloo."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

import pytest
import yaml


@pytest.mark.parametrize('bad', [False, 'config', 'corrupt'])
def test_stock_cli_peer_splits(tmp_path, bad):
    launcher = shutil.which('mpiexec') or Path(sys.executable).with_name('mpiexec')
    if not Path(launcher).is_file():
        pytest.skip('needs MPI launcher matching mpi4py')
    root = Path(__file__).resolve().parents[1]
    cfg = yaml.safe_load((root/'aicomm_benchmark/config/config.yaml').read_text())
    cfg.update(device_type='cpu', memory_source='host', ccl_backend='gloo')
    task = cfg['simple-allreduce']; task.update(num_devices_per_node=2, device_ids_per_node=[0, 1])
    task['collective'].update(collective_name='alltoallv', collective_op=None, iterations=2,
                              warmup_iterations=1, payload={'peer_splits': [[0, 2], [1, 4]],
                                                            'row_width': 3, 'dtype': 'float32'})
    if bad == 'config':
        task['collective']['payload']['count'] = 4
    entry = ['-m', 'aicomm_benchmark']
    if bad == 'corrupt':
        # Real transfer, then corrupt only the non-root rank's received payload.
        entry = ['-c', '''
import torch.distributed as d
real = d.all_to_all_single
calls = 0
def damaged(out, *args, **kwargs):
    global calls
    real(out, *args, **kwargs)
    calls += 1
    if calls == 3 and d.get_rank() == 1: out.view(-1)[-1] += 1
d.all_to_all_single = damaged
from aicomm_benchmark.aicomm_main import main
main()
''']
    (tmp_path/'case.yaml').write_text(yaml.safe_dump(cfg))
    with socket.socket() as sock:
        sock.bind(('', 0))
        port = str(sock.getsockname()[1])
    run = subprocess.run([str(launcher), '-n', '2', sys.executable, *entry,
                          f'--config-path={tmp_path}', '--config-name=case'], cwd=tmp_path,
                         env={**os.environ, 'PYTHONPATH': str(root), 'RUN_LOG_DIR': str(tmp_path),
                              'MASTER_PORT': port, 'AICOMM_WATCHDOG': '30', 'OMP_NUM_THREADS': '1'}, text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=75)
    if bad:
        assert run.returncode != 0 and not (tmp_path/'results.json').exists(), run.stdout
        if bad == 'corrupt':
            assert 'exact receive payload mismatch' in run.stdout, run.stdout
        return
    assert run.returncode == 0, run.stdout
    doc = json.loads((tmp_path/'results.json').read_text())
    assert doc['correctness']['total_checks'] == 4, run.stdout
    row, = doc['measurements']; assert row['logical_bytes'] == 84
    assert row['receive_rows_by_rank'] == [1, 6]
    assert row['group_ranks'] == [0, 1] and row['time_stats_s']['count'] == 2
