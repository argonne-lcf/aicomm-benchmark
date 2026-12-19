"""Native DDP communication -> AIComm, isolated matched completion; no compute replay."""
import argparse
import datetime
import faulthandler
import json
import os
from pathlib import Path
import socket
import time
from pilot import profile, launch_environment
from communication_contract import descriptor, validate_rows, FIELDS
from schedule import CallbackRegistryDist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--bucket-cap-mb', type=float, required=True)
    parser.add_argument('--process-repeat', type=int, required=True)
    args = parser.parse_args()
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, world = comm.Get_rank(), comm.Get_size()
    hosts = comm.allgather(socket.gethostname())
    os.environ.update(launch_environment(rank, world, hosts, 29617))
    faulthandler.enable()
    faulthandler.dump_traceback_later(180, exit=True)
    import torch
    import torch.distributed as dist
    import transformers
    from transformers import LlamaConfig, LlamaForCausalLM
    from torch.nn.parallel import DistributedDataParallel as DDP
    from aicomm_benchmark.comm import collectives
    local = sum(h == hosts[rank] for h in hosts[:rank])
    torch.xpu.set_device(local)
    device = torch.device('xpu', local)
    timeout = datetime.timedelta(seconds=120)
    store = dist.TCPStore(hosts[0], 29617, world, rank == 0, timeout=timeout)
    dist.init_process_group('xccl', store=store, rank=rank, world_size=world,
                            timeout=timeout, device_id=device)
    try:
        collectives.init_framework_constants('pytorch')
        torch.manual_seed(1234)
        config = LlamaConfig(**profile()['llama_config'])
        config._attn_implementation = 'eager'
        model = LlamaForCausalLM(config).to(device)
        ddp = DDP(model, device_ids=[local], bucket_cap_mb=args.bucket_cap_mb,
                  broadcast_buffers=False)
        class State:
            pending = None
            step = None
        state = State()
        def hook(state, bucket):
            tensor = bucket.buffer()
            row = descriptor(bucket.index(), list(tensor.shape), str(tensor.dtype).split('.')[-1],
                parameter_shapes=[list(p.shape) for p in bucket.parameters()],
                group_ranks=dist.get_process_group_ranks(dist.group.WORLD), backend=str(dist.get_backend()))
            row['predecessor'] = state.pending[-1][0]['bucket_index'] if state.pending else None
            start, end = torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)
            state.pending.append((row, start, end))
            start.record()
            work = dist.all_reduce(tensor, op=dist.ReduceOp.SUM, async_op=True)
            def complete(future):
                end.record()
                return tensor.div_(world)
            return work.get_future().then(complete)
        ddp.register_comm_hook(state, hook)
        optimizer = torch.optim.SGD(ddp.parameters(), lr=0.01)
        gen = torch.Generator(device=device).manual_seed(5678+rank)
        tokens = torch.randint(0, config.vocab_size, (1, 128), generator=gen, device=device)
        probe = next(model.parameters())
        before = probe.detach().clone()
        native_overlap = []
        for step in range(7):
            state.step, state.pending = step, []
            dist.barrier()
            torch.xpu.synchronize()
            origin = torch.xpu.Event(enable_timing=True)
            origin.record()
            optimizer.zero_grad(set_to_none=True)
            loss = ddp(input_ids=tokens, labels=tokens, use_cache=False).loss
            loss.backward()
            optimizer.step()
            torch.xpu.synchronize()
            if not torch.isfinite(loss).item():
                raise RuntimeError('native loss nonfinite')
            native_overlap.append(dict(step=step, warmup=step<2, loss=loss.item(),
                buckets=[dict(row, ready_ms=origin.elapsed_time(start),
                              xpu_ms=start.elapsed_time(end)) for row,start,end in state.pending]))
        delta = (probe.detach()-before).abs().max().item()
        if not delta>0:
            raise RuntimeError('native model not updated')
        templates = [{k: row[k] for k in FIELDS} for row in native_overlap[2]['buckets']]
        for step in native_overlap[2:]:
            validate_rows(step['buckets'], templates, world)
        if any(layout != templates for layout in comm.allgather(templates)):
            raise RuntimeError('cross-rank layout mismatch')
        buffers = [torch.empty(row['shape'], dtype=getattr(torch,row['dtype']), device=device)
                   for row in templates]
        paths = ['native_blocking','aicomm_blocking','native_callback','aicomm_callback']
        samples = []
        for repeat in range(12):
            modes = paths[repeat%4:]+paths[:repeat%4]
            for mode in modes:
                for tensor in buffers:
                    tensor.fill_(rank+1)
                dist.barrier()
                torch.xpu.synchronize()
                callback = CallbackRegistryDist(dist, world, lambda:None)
                origin, finish = torch.xpu.Event(enable_timing=True), torch.xpu.Event(enable_timing=True)
                starts, ends = [], []
                begin = time.perf_counter()
                origin.record()
                for tensor,row in zip(buffers,templates):
                    start,end = torch.xpu.Event(enable_timing=True),torch.xpu.Event(enable_timing=True)
                    starts.append(start)
                    ends.append(end)
                    start.record()
                    if mode == 'native_blocking':
                        dist.all_reduce(tensor,op=dist.ReduceOp.SUM,group=dist.group.WORLD)
                        end.record()
                    elif mode == 'aicomm_blocking':
                        collectives.COLLECTIVES['allreduce'](tensor,op=dist.ReduceOp.SUM,
                            group=dist.group.WORLD,dist=dist,framework='pytorch')
                        end.record()
                    elif mode == 'native_callback':
                        callback.on_complete = end.record
                        callback.all_reduce(tensor,op=dist.ReduceOp.SUM,group=dist.group.WORLD)
                    else:
                        callback.on_complete = end.record
                        collectives.COLLECTIVES['allreduce'](tensor,op=dist.ReduceOp.SUM,
                            group=dist.group.WORLD,dist=callback,framework='pytorch')
                if 'callback' in mode:
                    callback.join()
                finish.record()
                torch.xpu.synchronize()
                wall_ms = (time.perf_counter()-begin)*1000
                expected = (world+1)/2 if 'callback' in mode else world*(world+1)/2
                if not all(torch.all(tensor==expected).item() for tensor in buffers):
                    bads=[int((t!=expected).sum().item()) for t in buffers]
                    directory=Path(args.output_dir);directory.mkdir(parents=True,exist_ok=True)
                    wrong=[dict(index=i,n=bads[i],numel=t.numel(),min=t.min().item(),max=t.max().item(),first=t.flatten()[(t.flatten()!=expected).nonzero()[0]].item()) for i,t in enumerate(buffers) if bads[i]]
                    with (directory/f'checks-{rank}.jsonl').open('a') as fd:fd.write(json.dumps(dict(rank=rank,repeat=repeat,mode=mode,expected=expected,wrong=wrong))+'\n')
                    raise RuntimeError('SUM/mean verification failed')
                comm.Barrier()  # all ranks have locally synchronized and verified before any refill
                rows = [dict(row,xpu_ms=start.elapsed_time(end),
                             ready_ms=origin.elapsed_time(start),
                             complete_ms=origin.elapsed_time(end))
                        for row,start,end in zip(templates,starts,ends)]
                validate_rows(rows,templates,world)
                samples.append(dict(repeat=repeat,warmup=repeat<2,mode=mode,
                    buckets=rows,xpu_sequence_ms=origin.elapsed_time(finish),
                    wall_ms=wall_ms,numerical_verified=True))
        result = dict(schema_version=1,rank=rank,world_size=world,host=hosts[rank],hosts=hosts,
            local_rank=local,bucket_cap_mb=args.bucket_cap_mb,process_repeat=args.process_repeat,
            profile=profile(),templates=templates,native_overlap=native_overlap,samples=samples,
            parameter_probe_max_update=delta,communication_only=True,compute_replay=False,
            software=dict(torch=torch.__version__,transformers=transformers.__version__,xpu=torch.version.xpu),
            semantics=dict(blocking='XPU pre-launch to current-stream event after blocking Work wait; excludes mean',
                callback='XPU pre-launch to future callback before mean; sequence finish includes callback means',
                overlap='Native model bucket ready to callback, includes readiness/contention; not isolated reference'),
            limitations=['Reduced random Llama mechanism pilot, not full model',
                'AIComm callback is explicit CallbackRegistryDist extension, not stock async API',
                'No native readiness/overlap replay, no end-to-end prediction',
                'Logical bytes are per-rank tensor payload, not NIC traffic'])
        output=Path(args.output_dir)
        output.mkdir(parents=True,exist_ok=True)
        destination=output/f'rank-{rank:05d}.json'
        temporary=output/f'.rank-{rank}.{os.getpid()}.tmp'
        temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        temporary.replace(destination)
        print(f'rank={rank} complete={destination}',flush=True)
        dist.barrier()
    finally:
        faulthandler.cancel_dump_traceback_later()
        dist.destroy_process_group()


if __name__=='__main__':
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        from mpi4py import MPI
        MPI.COMM_WORLD.Abort(1)
        raise
