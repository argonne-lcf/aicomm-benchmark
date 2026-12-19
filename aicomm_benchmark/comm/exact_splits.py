"""Exact split rows in group-rank order; no padding or generated split sizes."""
from dataclasses import dataclass
from collections.abc import Sequence


@dataclass(frozen=True)
class ExactSplits:
    rows: tuple
    width: int
    dtype: str
    element_size: int

    @classmethod
    def parse(cls, collective, world):
        import torch
        p = collective.payload
        if collective.collective_name != 'alltoallv' or collective.get('collective_op') is not None:
            raise ValueError('peer_splits requires alltoallv without a reduction op')
        if set(p) != {'dtype', 'row_width', 'peer_splits'}:
            raise ValueError('peer_splits replaces count/buffer_size; unexpected payload key')
        if p.get('dtype') not in {'int32', 'int64', 'float16', 'bfloat16', 'float32', 'float64'}:
            raise ValueError('unsupported exact payload dtype')
        width = p.row_width
        if type(width) is not int or width < 1:
            raise ValueError('row_width must be a positive element count')
        rows = p.peer_splits
        if not isinstance(rows, Sequence) or len(rows) != world or any(
                not isinstance(r, Sequence) or len(r) != world or
                any(type(n) is not int or n < 0 for n in r) for r in rows):
            raise ValueError('peer_splits must be a square world-size matrix of nonnegative integers')
        total = sum(map(sum, rows)) * width
        element_size = torch.empty((), dtype=getattr(torch, p.dtype)).element_size()
        if not 0 < total * element_size < 2**63:
            raise ValueError('empty or overflowing exact transfer')
        iters, warmup = collective.get('iterations'), collective.get('warmup_iterations', 0)
        if type(iters) is not int or iters < 1 or type(warmup) is not int or warmup < 0:
            raise ValueError('invalid exact iteration counts')
        # The transport oracle uses distinct consecutive integer tags. Never
        # silently round two positions to the same float or wrap an integer.
        capacity = {'float16': 2**11, 'bfloat16': 2**8, 'float32': 2**24,
                    'float64': 2**53, 'int32': 2**31-1, 'int64': 2**63-1}
        if total * (iters + warmup) > capacity[p.dtype]:
            raise ValueError('exact verification tags exceed dtype capacity')
        return cls(tuple(map(tuple, rows)), width, p.dtype, element_size)

    def sends(self, rank):
        return list(self.rows[rank])

    def receives(self, rank):
        return [row[rank] for row in self.rows]

    @property
    def logical_bytes(self):
        return sum(map(sum, self.rows)) * self.width * self.element_size


def _edge(rows, plan, src, dst, iteration):
    """Reconstruct an edge independently on either endpoint (also for BF16)."""
    import torch
    # Prefix sums in the global source-major stream, not actual received data.
    per_iter = plan.logical_bytes // plan.element_size
    first = iteration * per_iter + plan.width * (sum(map(sum, plan.rows[:src]))
                                                 + sum(plan.rows[src][:dst]))
    return torch.arange(first, first + rows * plan.width, dtype=torch.int64).reshape(
        rows, plan.width).to(getattr(torch, plan.dtype))


def run_exact(plan, collective, group, device, mpi, barrier_enabled):
    """Flat world only. Return metrics only after every rank verifies every receive."""
    import hashlib
    import json
    import socket
    import time
    import numpy as np
    import torch
    import torch.distributed as dist
    from mpi4py import MPI
    from aicomm_benchmark.verify import failures

    rank, world = mpi.Get_rank(), mpi.Get_size()
    ranks = dist.get_process_group_ranks(group)
    expected_ranks = list(range(world))
    agrees = (ranks == expected_ranks and rank == dist.get_rank(group)
              and len(plan.rows) == world)
    warmup = collective.get('warmup_iterations', 0)
    # Fixed-width MPI buffers avoid pickle/probe traffic after c10d init.
    contract = (plan.rows, plan.width, plan.dtype, collective.iterations, warmup, barrier_enabled)
    digest = hashlib.sha256(json.dumps(contract).encode()).digest()
    local = np.frombuffer(bytes([agrees]) + digest, dtype=np.uint8)
    contracts = np.empty((world, local.size), dtype=np.uint8)
    mpi.Allgather(local, contracts)
    if not agrees or not np.all(contracts == local):
        raise ValueError('exact rank mapping or split configuration differs across ranks')
    sends, receives = plan.sends(rank), plan.receives(rank)
    dtype = getattr(torch, plan.dtype)
    recv = torch.empty((sum(receives), plan.width), dtype=dtype, device=device)
    sync = {'cuda': torch.cuda.synchronize, 'cpu': lambda _: None}
    if device.type == 'xpu':
        sync['xpu'] = torch.xpu.synchronize
    durations = []
    for i in range(warmup + collective.iterations):
        # Sender fills a single source-local consecutive stream. Receiver
        # reconstructs separate source slices and never reads this buffer.
        offset = (i * plan.logical_bytes // plan.element_size
                  + sum(map(sum, plan.rows[:rank])) * plan.width)
        send = torch.arange(offset, offset + sum(sends) * plan.width, dtype=torch.int64,
                            device='cpu').reshape(-1, plan.width).to(device=device, dtype=dtype)
        expected = torch.cat([_edge(n, plan, src, rank, i) for src, n in enumerate(receives)])
        recv.fill_(-1)  # A partial write/no-op cannot pass using stale output.
        sync[device.type](device)
        if barrier_enabled:
            mpi.Barrier()
        start = time.perf_counter()
        dist.all_to_all_single(recv, send, output_split_sizes=receives,
                               input_split_sizes=sends, group=group)
        sync[device.type](device)
        elapsed = time.perf_counter() - start
        mismatch = not torch.equal(recv.cpu(), expected)
        verdict = np.array(int(mismatch), dtype=np.int32)
        mpi.Allreduce(MPI.IN_PLACE, verdict, op=MPI.MAX)
        if verdict.item():
            raise RuntimeError(f'exact receive payload mismatch at iteration {i}; rank={rank} local_mismatch={mismatch}')
        if i >= warmup:
            failures.record_pass()
            durations.append(elapsed)

    # gethostname (Linux HOST_NAME_MAX) and torch device names fit these fields.
    names = np.array([socket.gethostname().encode(), str(device).encode()], dtype='S256').view('u1')
    endpoints = np.empty((world, names.size), dtype='u1') if rank == 0 else None
    mpi.Gather(names, endpoints, root=0)
    times = np.empty((world, len(durations)), dtype=np.float64) if rank == 0 else None
    mpi.Gather(np.asarray(durations, dtype=np.float64), times, root=0)
    if rank != 0:
        return None
    placement = [{'rank': r, 'host': host.decode(), 'device': dev.decode()}
                 for r, (host, dev) in enumerate(endpoints.view('S256'))]
    samples = np.max(times, axis=0)  # maximum of aligned local elapsed times, not timestamps
    median = float(np.median(samples))
    return {'label': 'Exact alltoallv (flatview)', 'collective': 'alltoallv',
            'comm_mode': 'flatview', 'group_size': world, 'group_ranks': ranks,
            'placement': placement, 'dtype': plan.dtype, 'row_width': plan.width,
            'peer_splits': plan.rows, 'receive_rows_by_rank': [sum(c) for c in zip(*plan.rows)],
            'logical_bytes': plan.logical_bytes, 'element_size': plan.element_size,
            'duration_semantics': 'maximum synchronized host duration across ranks, seconds',
            'max_rank_elapsed_s': samples.tolist(),
            'logical_bytes_per_s': plan.logical_bytes / median,
            'time_stats_s': {'count': len(samples), 'min': float(samples.min()), 'median': median,
                             'mean': float(samples.mean()), 'stddev': float(samples.std()),
                             'p99': float(np.percentile(samples, 99))}}
