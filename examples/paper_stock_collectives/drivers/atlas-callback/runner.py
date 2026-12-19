"""Retained full-pretrained DDP layouts, matched no-fit callback diagnostic."""
import argparse
import datetime
import faulthandler
import json
import os
from pathlib import Path
import socket
import time
from contract import load_layouts, order, KEYS, SAMPLES, verify_rank
from pilot import launch_environment
from schedule import CallbackRegistryDist

def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);p.add_argument('--process-repeat',type=int,required=True);a=p.parse_args()
    from mpi4py import MPI
    comm=MPI.COMM_WORLD;rank=comm.Get_rank();world=comm.Get_size();hosts=comm.allgather(socket.gethostname())
    if world!=4 or len(set(hosts))!=1:raise RuntimeError('requires one host four ranks')
    os.environ.update(launch_environment(rank,world,hosts,29631))
    faulthandler.enable();faulthandler.dump_traceback_later(300,exit=True)
    import torch
    import torch.distributed as dist
    from aicomm_benchmark.comm import collectives
    torch.cuda.set_device(rank);device=torch.device('cuda',rank)
    timeout=datetime.timedelta(seconds=90);store=dist.TCPStore(hosts[0],29631,world,rank==0,timeout=timeout)
    dist.init_process_group('nccl',store=store,rank=rank,world_size=world,timeout=timeout,device_id=device)
    try:
        if torch.__version__!='2.12.0+cu130':raise RuntimeError('wrong torch')
        layouts=load_layouts(Path(__file__).parent/'native-reference.json')
        if any(x!=layouts for x in comm.allgather(layouts)):raise RuntimeError('rank layout changed')
        collectives.init_framework_constants('pytorch');samples=[]
        with torch.inference_mode():
            for key in KEYS:
                layout=layouts[key];buffers=[torch.empty(row['shape'],dtype=torch.bfloat16,device=device) for row in layout]
                for sample in range(SAMPLES):
                    for mode in order(sample):
                        for tensor in buffers:tensor.fill_(rank+1)
                        events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in buffers]
                        origin=torch.cuda.Event(enable_timing=True);finish=torch.cuda.Event(enable_timing=True)
                        callback=CallbackRegistryDist(dist,world,lambda:None)
                        dist.barrier();torch.cuda.synchronize();host_operations=[]
                        implementation=callback if 'callback' in mode else dist
                        native=mode.startswith('native')
                        host_start=time.perf_counter();origin.record()
                        for tensor,(start,end) in zip(buffers,events):
                            h=time.perf_counter();start.record()
                            if 'callback' in mode:callback.on_complete=end.record
                            if native:implementation.all_reduce(tensor,op=dist.ReduceOp.SUM,group=dist.group.WORLD)
                            else:collectives.COLLECTIVES['allreduce'](tensor,op=dist.ReduceOp.SUM,group=dist.group.WORLD,dist=implementation,framework='pytorch')
                            if 'callback' not in mode:end.record()
                            host_operations.append(1000*(time.perf_counter()-h))
                        if 'callback' in mode:callback.join()
                        finish.record();torch.cuda.synchronize();host_ms=1000*(time.perf_counter()-host_start)
                        expected=2.5 if 'callback' in mode else 10
                        if not all(torch.all(tensor==expected).item() for tensor in buffers):raise RuntimeError('SUM/mean output failure')
                        samples.append(dict(key=key,sample=sample,mode=mode,warmup=sample<4,output_equal=True,cuda_sequence_ms=origin.elapsed_time(finish),host_sequence_ms=host_ms,cuda_operation_ms=[s.elapsed_time(e) for s,e in events],host_operation_ms=host_operations))
                del buffers
        result=dict(rank=rank,world_size=world,host=hosts[rank],hosts=hosts,torch=torch.__version__,process_repeat=a.process_repeat,layouts=layouts,samples=samples)
        verify_rank(result,rank,a.process_repeat,layouts)
        output=Path(a.output_dir);output.mkdir(parents=True,exist_ok=True);target=output/f'rank-{rank:05d}.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(result,allow_nan=False)+'\n');tmp.replace(target)
        print(f'rank={rank} COMPLETE {target}',flush=True);dist.barrier()
    finally:faulthandler.cancel_dump_traceback_later();dist.destroy_process_group()

if __name__=='__main__':
    try:main()
    except BaseException:
        import traceback
        traceback.print_exc()
        from mpi4py import MPI
        MPI.COMM_WORLD.Abort(1)
