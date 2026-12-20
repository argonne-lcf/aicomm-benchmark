"""The root's own clean tally must not mask an error on a different rank."""
import numpy as np
from mpi4py import MPI


def test_remote_failure_in_final_verdict():
    from aicomm_benchmark.analysis.verdict import collect_verdict

    class Comm:
        def Get_rank(self): return 0
        def Get_size(self): return 2
        def Ibarrier(self):
            class Request:
                def Test(self): return True
            return Request()
        def Allreduce(self, send, recv, op):
            assert op == MPI.SUM and send.dtype == np.int64
            recv[:] = send + [1, 2, 0, 1]

    result = collect_verdict(Comm(), dict(checks=2, failures=0, skipped=0, details=[]), True)
    assert result == dict(enabled=True, total_checks=4, total_failures=1, total_skipped=0, passed=False)


def test_requested_verification_without_checks_is_not_a_pass():
    from aicomm_benchmark.analysis.verdict import collect_verdict

    tally = dict(checks=0, failures=0, skipped=0, details=[])
    assert not collect_verdict(MPI.COMM_SELF, tally, True)['passed']
    assert collect_verdict(MPI.COMM_SELF, tally, False)['passed']  # deliberately unchecked run
