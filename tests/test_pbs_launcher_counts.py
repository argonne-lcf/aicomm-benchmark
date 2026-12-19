"""Exercise the actual node-count assignment without needing PBS or GPUs."""
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def assignments():
    for area in ('examples', 'tools', 'tests'):
        for script in sorted((ROOT / area).rglob('*.sh')):
            for line in script.read_text().splitlines():
                if line.strip().startswith('NNODES=') and 'PBS_NODEFILE' in line:
                    yield pytest.param(line.strip(), id=str(script.relative_to(ROOT)))


@pytest.mark.parametrize('assignment', list(assignments()))
@pytest.mark.parametrize('data, expected', [(b'node-a', '1'), (b'node-a\nnode-b\n', '2'),
                                            (b'node-a\n\nnode-b', '2'), (b'', None), (None, None)])
def test_pbs_entry_count(tmp_path, assignment, data, expected):
    path = tmp_path / 'pbs nodefile'
    if data is not None:
        path.write_bytes(data)
    # Deliberately no `set -e`: a bad allocation must stop even a non-strict launcher.
    result = subprocess.run(['bash', '-c', assignment + '\nprintf "%s" "$NNODES"'],
                            env={**os.environ, 'PBS_NODEFILE': str(path)},
                            capture_output=True, text=True)
    if expected is None:
        assert result.returncode != 0 and not result.stdout
    else:
        assert result.returncode == 0 and result.stdout.strip() == expected
