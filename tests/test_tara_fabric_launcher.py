"""Exercise example 20's batch exit and launcher contract without a cluster."""
import os
from pathlib import Path
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'examples/20_fabric_layers/jobscript_fabric_layers.sh'


@pytest.mark.parametrize('message,rc,success', [
    ('PASS: destination buffer is byte-exact.', 0, True),
    ('verifying byte-exactness...', 0, False),
    ('PASS: destination buffer is byte-exact.', 124, False),
    ('FAIL: destination buffer mismatch', 0, False),
])
def test_fabric_requires_pals_and_completed_verdict(tmp_path, message, rc, success):
    def stub(name, body):
        p = tmp_path / name
        p.write_text('#!/bin/bash\n' + body + '\n')
        p.chmod(0o755)
    stub('fi_info', 'echo "provider: cxi"')
    stub('fi_pingpong', ':')
    stub('ssh', 'exit 99')
    stub('sleep', ':')
    stub('mpiexec', '''echo "$*" >> "$CALLS"
case "$*" in *--mem*) echo "$MESSAGE"; exit "$WORKER_EXIT";; *) exit 0;; esac''')
    nodes = tmp_path / 'nodes'
    nodes.write_text('z\na\n')
    calls = tmp_path / 'calls'
    p = subprocess.run(['bash', str(SCRIPT)], env={**os.environ,
        'PATH': f"{tmp_path}:{os.environ['PATH']}", 'RESULTS': str(tmp_path / 'out'),
        'NIXL_REPRO': 'repro.py', 'PBS_NODEFILE': str(nodes), 'MESSAGE': message,
        'CALLS': str(calls), 'WORKER_EXIT': str(rc)}, capture_output=True, timeout=10)
    assert (p.returncode == 0) == success, p.stdout
    assert any('fi_pingpong' in line for line in calls.read_text().splitlines())
    runs = [line.split('--sync-dir ')[1].split()[0] for line in calls.read_text().splitlines() if '--mem ' in line]
    assert len(set(runs)) == 2
