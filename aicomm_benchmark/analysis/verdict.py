"""Collect the run-wide MPI verdict separately from rank-zero result I/O."""
import os
import sys
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI

from aicomm_benchmark.analysis.results import build_results, write_csv, write_results


def collect_verdict(comm, local: dict, enabled: bool) -> dict:
    """Reduce fixed-width counters; pickle/probe traffic can hang after XCCL init."""
    timeout = float(os.environ.get('AICOMM_VERDICT_TIMEOUT', '120'))
    request = comm.Ibarrier()
    deadline = time.monotonic() + timeout
    while not request.Test():
        if time.monotonic() > deadline:
            print(f'[CORRECTNESS] rank {comm.Get_rank()} timed out after {timeout:.0f}s '
                  f'waiting for all {comm.Get_size()} ranks to reach the verdict barrier.',
                  file=sys.stderr, flush=True)
            comm.Abort(3)
        time.sleep(0.05)
    counts = np.array([local['failures'], local['checks'], local['skipped'], enabled], dtype=np.int64)
    totals = np.empty_like(counts)
    comm.Allreduce(counts, totals, op=MPI.SUM)
    failures, checks, skipped, any_enabled = map(int, totals)
    outcome = dict(enabled=bool(any_enabled), total_checks=checks, total_failures=failures,
                   total_skipped=skipped, passed=(failures == 0 and (not any_enabled or checks > 0)))
    # Details are rank-local. Never gather arbitrary Python objects after XCCL initialization.
    if comm.Get_rank() == 0 and local['details']:
        outcome['details'] = local['details'][:200]
    return outcome


def report_verdict(cfg, world_size, measurements, outcome, directory, log):
    """Publish the reduced verdict on root, preserving legacy result schemas."""
    checks, failures, skipped = (outcome[k] for k in ('total_checks', 'total_failures', 'total_skipped'))
    log.output('')
    rule = '[CORRECTNESS] ---------------------------------------------------------'
    log.output(rule)
    log.output(f'[CORRECTNESS] checks={checks} failures={failures} skipped={skipped}')
    if failures:
        log.error(f'[CORRECTNESS] VERIFICATION FAILED on {failures} check(s)')
        for detail in outcome.get('details', [])[:20]:
            log.error(f'[CORRECTNESS]   {detail}')
    elif outcome['enabled']:
        if checks:
            log.output('[CORRECTNESS] all checks passed')
        else:
            log.error('[CORRECTNESS] VERIFICATION FAILED: verification was enabled but no checks ran')
    log.output(rule)
    document = build_results(cfg=cfg, mpi_size=world_size, comm_mode=None, collective_name=None,
                             measurements=measurements, correctness=outcome)
    write_results(str(Path(directory) / 'results.json'), document, log)
    write_csv(str(Path(directory) / 'results.csv'), measurements, log)
