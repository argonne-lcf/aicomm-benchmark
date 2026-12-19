"""Native-gate generic EP communication -> actual AIComm exact-split registry."""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import faulthandler
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    faulthandler.enable()
    faulthandler.dump_traceback_later(90, repeat=True)
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank, world = comm.rank, comm.size
    hosts = comm.allgather(socket.gethostname())
    local = sum(h == hosts[rank] for h in hosts[:rank])
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(local), MASTER_ADDR=hosts[0], MASTER_PORT='29567')
    try:
        import torch
        import torch.distributed as dist
        from ep_runner import run_model
        from exact_replay import validate_descriptor, install_extension
        from diagnostic_guard import guarded_direct
        from aicomm_benchmark.comm import collectives as registry
        torch.cuda.set_device(local)
        device = torch.device('cuda', local)
        dist.init_process_group('nccl', device_id=device, timeout=timedelta(seconds=120))
        registry.init_framework_constants('pytorch')
        extension = install_extension(registry)
        native_call = dist.all_to_all_single
        frozen, payloads, context = [], [], []
        index = 0

        def observed(output, tensor, output_split_sizes=None, input_split_sizes=None, group=None, **kwargs):
            nonlocal index
            if kwargs.get('async_op', False):
                raise ValueError('blocking capture only')
            send = list(input_split_sizes) if input_split_sizes is not None else [tensor.shape[0] // world] * world
            recv = list(output_split_sizes) if output_split_sizes is not None else [output.shape[0] // world] * world
            op_index = index % 10
            descriptor = dict(operation='all_to_all_single', rank=rank, ranks=list(range(world)), shape=list(tensor.shape), output_shape=list(output.shape), dtype=str(tensor.dtype), element_size=tensor.element_size(), logical_bytes=tensor.numel()*tensor.element_size(), output_bytes=output.numel()*output.element_size(), send=send, recv=recv, index=op_index, predecessor=op_index-1 if op_index else None)
            validate_descriptor(descriptor)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = native_call(output, tensor, output_split_sizes=output_split_sizes, input_split_sizes=input_split_sizes, group=group, **kwargs)
            end.record(); end.synchronize()
            context.append(dict(descriptor=descriptor, cuda_ms=start.elapsed_time(end)))
            if index < 10:
                frozen.append(descriptor)
                payloads.append((tensor.clone(), output.clone()))
                torch.cuda.synchronize()
            elif descriptor != frozen[op_index]:
                raise ValueError('native descriptor changed across forwards')
            index += 1
            return result

        dist.all_to_all_single = observed
        try:
            native = run_model(device=str(device), output=str(Path(args.output)/'native'), warmup=2, iterations=5)
        finally:
            dist.all_to_all_single = native_call
        if len(frozen) != 10 or index != 80:
            raise ValueError(f'incomplete native capture {len(frozen)} {index}')
        # Verify all rank split matrices before timing any replay.
        all_descriptors = [None] * world
        dist.all_gather_object(all_descriptors, frozen)
        for i,d in enumerate(frozen):
            for peer in range(world):
                if d['recv'][peer] != all_descriptors[peer][i]['send'][rank]:
                    raise ValueError('split transpose mismatch')
            if i % 5 == 4 and (d['send'] != frozen[i-3]['recv'] or d['recv'] != frozen[i-3]['send']):
                raise ValueError('combine not reverse dispatch')
        samples = []
        outputs = [torch.empty_like(expected) for tensor,expected in payloads]
        with torch.inference_mode():
            for sample in range(20):
                paths = ('direct', 'guarded_direct', 'aicomm_exact_extension')
                rotation = sample % 3
                paths = paths[rotation:] + paths[:rotation]
                for path in paths:
                    dist.barrier(); torch.cuda.synchronize()
                    begin, finish = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    events = []
                    host_start = time.perf_counter()
                    begin.record()
                    for d,(tensor,expected),out in zip(frozen,payloads,outputs):
                        a,b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        a.record()
                        if path == 'direct':
                            native_call(out, tensor, output_split_sizes=d['recv'], input_split_sizes=d['send'], group=dist.group.WORLD)
                        elif path == 'guarded_direct':
                            guarded_direct(out, tensor, d, dist.group.WORLD, dist)
                        else:
                            extension((out,tensor,d), group=dist.group.WORLD, dist=dist, framework='pytorch')
                        b.record(); events.append((a,b))
                    finish.record(); finish.synchronize()
                    host_sequence_ms = 1000*(time.perf_counter()-host_start)
                    for out,(_,expected) in zip(outputs,payloads):
                        torch.testing.assert_close(out, expected, atol=0, rtol=0)
                    samples.append(dict(sample=sample, warmup=sample<2, host_sequence_ms=host_sequence_ms, path=path, sequence_ms=begin.elapsed_time(finish), operation_ms=[a.elapsed_time(b) for a,b in events], output_equal=True))
        result = dict(rank=rank, world_size=world, host=hosts[rank], hosts=hosts, torch=torch.__version__, transformers=native['transformers'], descriptors=frozen, native_context=context, samples=samples, max_abs_logit_error=native['max_abs_logit_error'], native_routing_verified=native['native_routing_verified'], limitations=native['limitations'])
        directory=Path(args.output); directory.mkdir(parents=True,exist_ok=True)
        (directory/f'rank{rank}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print('PASS exact application communication', rank, len(context), len(samples), flush=True)
        dist.destroy_process_group()
        faulthandler.cancel_dump_traceback_later()
    except BaseException:
        import traceback
        traceback.print_exc()
        comm.Abort(1)
        raise

if __name__ == '__main__': main()
