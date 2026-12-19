"""Frozen CPU/Gloo native DDP communication control; no GPU equivalence."""
import argparse
import datetime
import faulthandler
import json
import os
from pathlib import Path
import socket
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--cap', type=float, required=True)
    parser.add_argument('--repeat', type=int, required=True)
    args = parser.parse_args()
    faulthandler.enable()
    faulthandler.dump_traceback_later(180, exit=True)
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, world = comm.Get_rank(), comm.Get_size()
    hosts = comm.allgather(socket.gethostname())
    if world != 2 or len(set(hosts)) != 2:
        raise RuntimeError('requires exactly two ranks on distinct hosts')
    print(f'rank={rank} host={hosts[rank]} stage=imports', flush=True)
    import torch
    import torch.distributed as dist
    import transformers
    from transformers import LlamaConfig, LlamaForCausalLM
    from torch.nn.parallel import DistributedDataParallel as DDP
    from aicomm_benchmark.comm import collectives
    from pilot import profile
    from communication_contract import descriptor, FIELDS
    torch.set_num_threads(1)
    store = dist.TCPStore(hosts[0], 29731, world, rank == 0,
                          timeout=datetime.timedelta(seconds=60))
    dist.init_process_group('gloo', store=store, rank=rank, world_size=world,
                            timeout=datetime.timedelta(seconds=60))
    print(f'rank={rank} stage=gloo_init', flush=True)
    probe = torch.tensor([rank+1.0])
    dist.all_reduce(probe)
    if probe.item() != 3:
        raise RuntimeError('minimal crossnode SUM failed')
    print(f'rank={rank} stage=minimal_SUM_pass', flush=True)
    collectives.init_framework_constants('pytorch')
    torch.manual_seed(1234)
    config = LlamaConfig(**profile()['llama_config'])
    config._attn_implementation = 'eager'
    model = LlamaForCausalLM(config)
    ddp = DDP(model, bucket_cap_mb=args.cap, broadcast_buffers=False)
    pending = []
    def hook(state, bucket):
        tensor = bucket.buffer()
        row = descriptor(bucket.index(), list(tensor.shape), 'float32',
            [list(p.shape) for p in bucket.parameters()], [0, 1], 'gloo')
        row['predecessor'] = pending[-1]['bucket_index'] if pending else None
        begin = time.perf_counter_ns()
        work = dist.all_reduce(tensor, op=dist.ReduceOp.SUM, async_op=True)
        def complete(future):
            row['host_ms'] = (time.perf_counter_ns()-begin)/1e6
            return tensor.div_(world)
        pending.append(row)
        return work.get_future().then(complete)
    ddp.register_comm_hook(None, hook)
    tokens = torch.randint(0, config.vocab_size, (1, 128),
        generator=torch.Generator().manual_seed(5678+rank))
    native = []
    for step in range(7):
        pending.clear()
        dist.barrier()
        ddp.zero_grad(set_to_none=True)
        loss = ddp(input_ids=tokens, labels=tokens, use_cache=False).loss
        loss.backward()
        if not torch.isfinite(loss).item():
            raise RuntimeError('nonfinite native loss')
        native.append(dict(step=step, warmup=step<2, loss=loss.item(),
                           buckets=[dict(r) for r in pending]))
    templates = [{k: r[k] for k in FIELDS} for r in native[2]['buckets']]
    if any(t != templates for t in comm.allgather(templates)):
        raise RuntimeError('rank descriptors differ')
    for step in native[2:]:
        if [{k:r[k] for k in FIELDS} for r in step['buckets']] != templates:
            raise RuntimeError('native descriptors changed')
    buffers = [torch.empty(r['shape'], dtype=torch.float32) for r in templates]
    samples = []
    paths = ('direct_blocking', 'aicomm_blocking')
    for sample in range(22):
        order = paths[sample%2:]+paths[:sample%2]
        for path in order:
            for tensor in buffers:
                tensor.fill_(rank+1)
            dist.barrier()
            operation_ms = []
            begin = time.perf_counter_ns()
            for tensor in buffers:
                start = time.perf_counter_ns()
                if path == 'direct_blocking':
                    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=dist.group.WORLD)
                else:
                    collectives.COLLECTIVES['allreduce'](tensor, op=dist.ReduceOp.SUM,
                        group=dist.group.WORLD, dist=dist, framework='pytorch')
                operation_ms.append((time.perf_counter_ns()-start)/1e6)
            elapsed = (time.perf_counter_ns()-begin)/1e6
            equal = all(torch.all(tensor == 3).item() for tensor in buffers)
            if not equal:
                raise RuntimeError('exact SUM output mismatch')
            samples.append(dict(sample=sample, warmup=sample<2, path=path,
                host_sequence_ms=elapsed, operation_ms=operation_ms, output_equal=equal))
    result = dict(rank=rank, world_size=world, hosts=hosts, host=hosts[rank],
        process_repeat=args.repeat, cap=args.cap, profile=profile(),
        templates=templates, native=native, samples=samples, minimal_sum=probe.item(),
        software=dict(torch=torch.__version__, transformers=transformers.__version__),
        scope='CPU/Gloo/TCP crossnode reduced-random Llama; host blocking completion only; not GPU/NCCL, not pretrained, not overlap replay')
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    destination = output/f'rank{rank}.json'
    temporary = output/f'.rank{rank}.{os.getpid()}.tmp'
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    temporary.replace(destination)
    print(f'rank={rank} stage=complete output={destination}', flush=True)
    dist.barrier()
    dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        from mpi4py import MPI
        MPI.COMM_WORLD.Abort(1)
        raise
