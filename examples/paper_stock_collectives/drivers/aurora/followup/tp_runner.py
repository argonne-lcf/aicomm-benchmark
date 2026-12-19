"""Pretrained native HF Llama TP communication; functional capture, matched AIComm replay."""
import argparse
import datetime
import faulthandler
import json
import os
from pathlib import Path
import socket
from tp_contract import validate_trace, FIELDS
from pilot import launch_environment


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--process-repeat',type=int,default=0)
    args=parser.parse_args()
    from mpi4py import MPI
    comm=MPI.COMM_WORLD
    rank,world=comm.Get_rank(),comm.Get_size()
    hosts=comm.allgather(socket.gethostname())
    os.environ.update(launch_environment(rank,world,hosts,29623))
    faulthandler.enable();faulthandler.dump_traceback_later(480,exit=True)
    import torch
    import torch.distributed as dist
    import torch.distributed._functional_collectives as functional
    from torch.utils._python_dispatch import TorchDispatchMode
    import transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from aicomm_benchmark.comm import collectives
    local=sum(h == hosts[rank] for h in hosts[:rank])
    torch.xpu.set_device(local);device=torch.device('xpu',local)
    timeout=datetime.timedelta(seconds=120)
    store=dist.TCPStore(hosts[0],29623,world,rank==0,timeout=timeout)
    dist.init_process_group('xccl',store=store,rank=rank,world_size=world,timeout=timeout,device_id=device)
    checkpoint=Path(os.environ['CHECKPOINT'])
    try:
        if transformers.__version__!='4.57.3':raise RuntimeError('reference version changed')
        import transformers.modeling_utils as mu
        mu.caching_allocator_warmup=lambda model,expanded_device_map,hf_quantizer: None  # load optimization only; unmodified checkpoint and native TP plan
        model=AutoModelForCausalLM.from_pretrained(str(checkpoint),local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',tp_plan="auto").eval()
        tokenizer=AutoTokenizer.from_pretrained(str(checkpoint),local_files_only=True)
        if model.config.num_hidden_layers!=32 or model.config.hidden_size!=4096:raise RuntimeError('wrong full model')
        print(f'rank={rank} pretrained native TP loaded plan={model._tp_plan}',flush=True)
        class Capture(TorchDispatchMode):
            def __init__(self):
                super().__init__();self.pending=[];self.by_storage={}
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                name=str(func);kwargs=kwargs or {}
                if name=='_c10d_functional.all_reduce.default':
                    tensor,op,group_name=args
                    group=dist.distributed_c10d._resolve_process_group(group_name)
                    start=torch.xpu.Event(enable_timing=True);start.record()
                    output=func(*args,**kwargs)
                    index=len(self.pending)
                    row=dict(index=index,operation='allreduce',reduction=op,shape=list(tensor.shape),dtype=str(tensor.dtype).split('.')[-1],logical_bytes=tensor.numel()*tensor.element_size(),group_ranks=dist.get_process_group_ranks(group),predecessor=index-1 if index else None,wait_seen=False)
                    item=[row,start,None];self.pending.append(item);self.by_storage[output.data_ptr()]=item
                    return output
                if name=='_c10d_functional.wait_tensor.default':
                    output=func(*args,**kwargs)
                    item=self.by_storage.get(args[0].data_ptr())
                    if item is None:raise RuntimeError('wait without captured collective')
                    if not item[0]['wait_seen']:
                        end=torch.xpu.Event(enable_timing=True);end.record();item[2]=end;item[0]['wait_seen']=True
                    return output
                if name=='_c10d_functional._wrap_tensor_autograd.default':
                    return func(*args,**kwargs)  # metadata wrapper, not network communication
                if '_c10d_functional.' in name:raise RuntimeError(f'unsupported native collective {name}')
                return func(*args,**kwargs)
            def rows(self):
                return [dict(row,xpu_ms=start.elapsed_time(end) if end else -1) for row,start,end in self.pending]
        active_capture=[None]
        original_wait=functional.wait_tensor
        def observed_wait(tensor):
            output=original_wait(tensor)
            capture=active_capture[0]
            if capture is not None:
                item=capture.by_storage.get(tensor.data_ptr())
                if item is None:raise RuntimeError('Python wait without captured collective')
                if not item[0]['wait_seen']:
                    end=torch.xpu.Event(enable_timing=True);end.record();item[2]=end;item[0]['wait_seen']=True
            return output
        functional.wait_tensor=observed_wait
        native=[];templates={}
        base=tokenizer.encode('Explain scientific computing and parallel memory systems. ',add_special_tokens=True)
        with torch.inference_mode():
            for context in [128,512]:
                tokens=torch.tensor([(base*((context+len(base)-1)//len(base)))[:context]],device=device)
                for repeat in range(5):
                    cache=None;generated=[]
                    for step in range(3):
                        phase='prefill' if step==0 else 'decode'
                        inputs=tokens if step==0 else output.logits[:,-1,:].argmax(-1,keepdim=True)
                        if step:generated.append(inputs.item())
                        dist.barrier();torch.xpu.synchronize()
                        capture=Capture()
                        active_capture[0]=capture
                        with capture:
                            output=model(input_ids=inputs,past_key_values=cache,use_cache=True,return_dict=True)
                        active_capture[0]=None
                        cache=output.past_key_values
                        torch.xpu.synchronize()
                        if not torch.isfinite(output.logits).all().item():raise RuntimeError('nonfinite native logits')
                        if int(cache.get_seq_length())!=context+step:raise RuntimeError('native cache growth mismatch')
                        rows=capture.rows()
                        diagnostic=Path(args.output_dir);diagnostic.mkdir(parents=True,exist_ok=True)
                        (diagnostic/f'last-native-rank-{rank:05d}.json').write_text(json.dumps(rows,indent=2)+'\n')
                        layout=validate_trace(rows,world,context if step==0 else 1,4096,32)
                        key=f'{context}-{phase}'
                        if key in templates and templates[key]!=layout:raise RuntimeError('native trace changed')
                        templates[key]=layout
                        native.append(dict(context=context,phase=phase,step=step,repeat=repeat,warmup=repeat<2,buckets=rows,cache_length=int(cache.get_seq_length()),finite_logits=True))
                    if any(ids!=generated for ids in comm.allgather(generated)):raise RuntimeError('TP generated tokens disagree')
        if any(t!=templates for t in comm.allgather(templates)):raise RuntimeError('rank traces disagree')
        collectives.init_framework_constants('pytorch')
        class FunctionalAdapter:
            """Explicit functional extension: same out-of-place SUM/wait/copy on both paths."""
            def all_reduce(self,tensor,op,group):
                result=functional.all_reduce(tensor,'sum',group)
                result=functional.wait_tensor(result)
                tensor.copy_(result)
        adapter=FunctionalAdapter();samples=[]
        modes=['native_blocking','aicomm_blocking','native_functional','aicomm_functional']
        for key,layout in templates.items():
            buffers=[torch.empty(row['shape'],dtype=torch.bfloat16,device=device) for row in layout]
            for repeat in range(8):
                for mode in modes[repeat%4:]+modes[:repeat%4]:
                    for tensor in buffers:tensor.fill_(rank+1)
                    dist.barrier();torch.xpu.synchronize()
                    origin,finish=torch.xpu.Event(enable_timing=True),torch.xpu.Event(enable_timing=True)
                    events=[];origin.record()
                    for tensor in buffers:
                        start,end=torch.xpu.Event(enable_timing=True),torch.xpu.Event(enable_timing=True);start.record()
                        implementation=adapter if 'functional' in mode else dist
                        if mode.startswith('native'):
                            implementation.all_reduce(tensor,op=dist.ReduceOp.SUM,group=dist.group.WORLD)
                        else:
                            collectives.COLLECTIVES['allreduce'](tensor,op=dist.ReduceOp.SUM,group=dist.group.WORLD,dist=implementation,framework='pytorch')
                        end.record();events.append((start,end))
                    finish.record();torch.xpu.synchronize()
                    if not all(torch.all(tensor==world*(world+1)/2).item() for tensor in buffers):raise RuntimeError('replay SUM failed')
                    rows=[dict(row,xpu_ms=a.elapsed_time(b)) for row,(a,b) in zip(layout,events)]
                    context,phase=key.split('-');validate_trace(rows,world,int(context) if phase=='prefill' else 1,4096,32)
                    samples.append(dict(key=key,repeat=repeat,warmup=repeat<2,mode=mode,buckets=rows,xpu_sequence_ms=origin.elapsed_time(finish),numerical_verified=True))
        result=dict(rank=rank,world_size=world,hosts=hosts,local_rank=local,process_repeat=args.process_repeat,checkpoint=str(checkpoint),tp_plan=model._tp_plan,software=dict(torch=torch.__version__,transformers=transformers.__version__),templates=templates,native=native,samples=samples,limitations=['Native TP functional allreduce->wait captured without per-operation forced synchronization; durations include native contention/readiness.','Isolated functional extension uses identical SUM/wait/copy in native and AIComm; copy overhead included, not stock async support.','Stock blocking replay separately compared with direct blocking SUM.','No native-overlap/readiness replay or serving/end-to-end prediction.','Aurora XPU single host, four MPI ranks; logical payload is not NIC bytes.'])
        output_dir=Path(args.output_dir);output_dir.mkdir(parents=True,exist_ok=True)
        target=output_dir/f'rank-{rank:05d}.json';temporary=target.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');temporary.replace(target)
        print(f'rank={rank} complete={target}',flush=True);dist.barrier()
    finally:
        faulthandler.cancel_dump_traceback_later();dist.destroy_process_group()

if __name__=='__main__':
    try:main()
    except BaseException:
        import traceback
        traceback.print_exc()
        from mpi4py import MPI
        MPI.COMM_WORLD.Abort(1)
