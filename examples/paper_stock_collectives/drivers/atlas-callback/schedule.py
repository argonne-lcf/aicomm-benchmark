"""CUDA release schedule -> calibrated GEMM counts, not busy waits or sleeps."""
import math


class AsyncRegistryDist:
    """Explicit adapter extension: stock registry allreduce is synchronous."""
    def __init__(self, dist):
        self.dist = dist
        self.works = []

    def all_reduce(self, tensor, op, group):
        work = self.dist.all_reduce(tensor, op=op, group=group, async_op=True)
        self.works.append(work)
        return work


class CallbackRegistryDist:
    """Explicit async extension matching native per-bucket mean callbacks."""
    def __init__(self, dist, world, on_complete):
        self.dist, self.world, self.on_complete = dist, world, on_complete
        self.futures = []

    def all_reduce(self, tensor, op, group):
        work = self.dist.all_reduce(tensor, op=op, group=group, async_op=True)
        # Capture a distinct completion recorder for each bucket before returning.
        recorder = self.on_complete
        def completed(future):
            recorder()
            return tensor.div_(self.world)
        self.futures.append(work.get_future().then(completed))
        return work

    def join(self):
        for future in self.futures:
            future.wait()


def build_schedule(rows, step_ms, gemm_ms):
    if not rows or not math.isfinite(step_ms) or step_ms <= 0 or not math.isfinite(gemm_ms) or gemm_ms <= 0:
        raise ValueError('empty schedule or invalid calibration')
    previous = 0.0
    buckets = []
    seen = set()
    for row in rows:
        ready = row['ready_ms']
        if not math.isfinite(ready) or not previous <= ready <= step_ms or row['bucket_index'] in seen:
            raise ValueError('invalid release order/time or duplicate bucket')
        seen.add(row['bucket_index'])
        buckets.append(dict(row, compute_iterations=round((ready - previous) / gemm_ms)))
        previous = ready
    return dict(buckets=buckets, tail_iterations=round((step_ms - previous) / gemm_ms),
                target_step_ms=step_ms, gemm_ms=gemm_ms)
