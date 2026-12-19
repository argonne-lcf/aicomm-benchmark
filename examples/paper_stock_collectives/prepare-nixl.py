#!/usr/bin/env python3
"""Stage retained study-owned source and print the original runner argument pattern; never submit."""
import argparse
import csv
import hashlib
from pathlib import Path
import shlex

BASE = Path(__file__).resolve().parent
# job(s), runner, historical instrumentation directory, MPI ranks, measured groups, source snapshot
FAMILIES = [
    ('12475', 'native_connector_snapshot', 'native_snapshot', 1, 1, None),
    ('12477 12478', 'nixl_read_runner', '', 1, 3, '12475'),
    ('12490 12491', 'native_connector_live', 'native_live', 1, 1, None),
    ('12493 12494', 'native_connector_expiry', 'native_live', 1, 1, None),
    ('12496 12497', 'native_connector_reuse', 'native_reuse', 1, 1, None),
    ('12500', 'hybrid_live_capture', 'hybrid_live', 1, 1, None),
    ('12501 12502', 'hybrid_read_runner', '', 1, 3, '12500'),
    ('12504 12505', 'kv_lifetime_runner', '', 1, 1, '12475'),
    ('12509', 'crossnode_timing_runner', '', 2, 1, '12475'),
    ('12511', 'crossnode_hybrid_runner', '', 2, 1, '12500'),
    ('12529', 'crossnode_live_runner', 'native_live', 2, 1, None),
    ('12534', 'native_connector_gate', 'gate_live', 1, 1, None),
]


def stage(job, dest):
    _, driver, hookdir, n, groups, snapshot = next(f for f in FAMILIES if job in f[0].split())
    with (BASE / 'catalog' / 'nixl-sources.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['job'] == job and r['local_exact_copy']]
    files = {}
    for r in rows:
        name = r['execution_member']; data = (BASE / r['local_exact_copy']).read_bytes()
        if hashlib.sha256(data).hexdigest() != r['sha256']:
            raise ValueError(f'{job}: hash mismatch for {name}')
        target = (Path(hookdir) / name if name in {'sitecustomize.py','snapshot_helpers.py','describe.py','live_contract.py','hybrid_contract.py','live_gate.py'} else Path(name))
        files[target] = data
        if job == '12534' and name == 'snapshot_helpers.py':
            # This driver's post-run check still imports the shared helper from native_live.
            files[Path('native_live') / name] = data
    if Path(driver + '.py') not in files:
        raise ValueError('missing driver')
    dest.mkdir(parents=False, exist_ok=False)
    for path, data in files.items():
        path = dest / path
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(data)
    print('# Run only with the pinned stack and required external inputs. See DRIVERS.md.')
    print('# Set V, OUTPUT (fresh shared path), and AFC_COLLECTIVES_SOURCE in your allocation.')
    if hookdir: print('# Check installed vLLM worker/connector file hashes against catalog/nixl-sources.csv first.')
    if snapshot: print(f'# SNAPSHOT must be the complete original native output tree of job {snapshot}.')
    if job == '12500': print('export VLLM_SSM_CONV_STATE_LAYOUT=DS')
    if hookdir: print('export VLLM_WORKER_MULTIPROC_METHOD=spawn')
    for i in range(groups):
        cmd = 'mpiexec -n %s --ppn 1 --cpu-bind none ' % n if job != '12534' else ''
        cmd += '"$V" -u ' + shlex.quote(str(dest / (driver + '.py')))
        if snapshot: cmd += ' --source "$SNAPSHOT"'
        out = f'p{i}' if groups > 1 else 'control'
        cmd += f' --output "$OUTPUT/{out}"'
        if groups > 1: cmd += f' --repeat "${{PBS_JOBID%%.*}}-{i}"'
        elif job in {'12504','12505'}: cmd += ' --repeat "${PBS_JOBID%%.*}"'
        print(cmd)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('job', choices=[j for f in FAMILIES for j in f[0].split()]); p.add_argument('new_directory',type=Path)
    args = p.parse_args(); stage(args.job,args.new_directory.resolve())
