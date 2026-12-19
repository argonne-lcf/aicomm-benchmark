"""Explicit AIComm native-NIXL READ extension; not stock sendrecv."""
import time
import importlib.util
import os
from pathlib import Path

# Load actual pinned registry bytes without unrelated package bootstrap dependencies.
registry_path = Path(os.environ['AFC_COLLECTIVES_SOURCE'])
spec = importlib.util.spec_from_file_location('aicomm_actual_collectives', registry_path)
actual_collectives = importlib.util.module_from_spec(spec)
spec.loader.exec_module(actual_collectives)
register_collective = actual_collectives.register_collective


def direct_read(agent, local, remote, local_indices, remote_indices, notification):
    handle = agent.make_prepped_xfer('READ', local, local_indices, remote, remote_indices,
                                     notif_msg=notification)
    try:
        state = agent.transfer(handle)
        deadline = time.monotonic() + 30
        while state != 'DONE':
            if state not in ('PROC', 'POSTED', 'IN_PROGRESS'):
                raise RuntimeError('unexpected NIXL state: ' + str(state))
            if time.monotonic() > deadline:
                raise TimeoutError('native READ completion timeout')
            state = agent.check_xfer_state(handle)
    finally:
        agent.release_xfer_handle(handle)
    return state


@register_collective('exact_native_nixl_read')
def registry_read(tensor, op=None, group=None, dist=None, log=None, framework='pytorch', *,
                  agent, local, remote, local_indices, remote_indices, notification, contract):
    assert framework == 'pytorch' and op is None and group is None
    assert contract['operation'] == 'READ' and contract['dtype'] == 'torch.bfloat16'
    assert contract['directed_bytes'] == 16777216 and contract['selected_blocks'] == 64
    assert list(local_indices) == contract['local_indices']
    assert list(remote_indices) == contract['remote_indices']
    assert len(tensor) == 32
    for cache, shape in zip(tensor, contract['cache_shapes']):
        assert list(cache.shape) == shape and str(cache.dtype) == contract['dtype']
        assert cache.is_contiguous() and cache.is_cuda
    return direct_read(agent, local, remote, local_indices, remote_indices, notification)


def guarded_direct(caches, **kwargs):
    # Identical validation intentionally retained; no subtraction/fitting.
    return registry_read(caches, **kwargs)
