"""Authentic pretrained-cache one-way migration, explicit AIComm registry extension."""
import argparse
import datetime
import faulthandler
import json
import os
from pathlib import Path
import socket
from kv_contract import validate_layout
from pilot import launch_environment


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--process-repeat',type=int,default=0)
    args=parser.parse_args()
    from mpi4py import MPI
    import hashlib
    comm=MPI.COMM_WORLD;rank=comm.Get_rank();world=comm.Get_size()
    if world!=2:raise RuntimeError('exactly two ranks required')
    hosts=comm.allgather(socket.gethostname())
    os.environ.update(launch_environment(rank,world,hosts,29629))
    faulthandler.enable();faulthandler.dump_traceback_later(480,exit=True)
    import torch
    import torch.distributed as dist
    import transformers
    from transformers import AutoModelForCausalLM,AutoTokenizer,DynamicCache
    from aicomm_benchmark.comm import collectives
    local=sum(h == hosts[rank] for h in hosts[:rank]);torch.xpu.set_device(local);device=torch.device('xpu',local)
    timeout=datetime.timedelta(seconds=120)
    store=dist.TCPStore(hosts[0],29629,world,rank==0,timeout=timeout)
    dist.init_process_group('xccl',store=store,rank=rank,world_size=world,timeout=timeout,device_id=device)
    try:
        if transformers.__version__!='4.57.3':raise RuntimeError('wrong pinned Transformers')
        checkpoint=os.environ['CHECKPOINT']
        model=AutoModelForCausalLM.from_pretrained(checkpoint,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to(device).eval()
        tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
        if (model.config.num_hidden_layers,model.config.num_key_value_heads,model.config.hidden_size)!=(32,8,4096):raise RuntimeError('wrong checkpoint architecture')
        collectives.init_framework_constants('pytorch')
        @collectives.register_collective('exact_kv_sendrecv')
        def exact_kv_sendrecv(tensor,descriptor,group):
            if descriptor['operation']=='send':dist.send(tensor,dst=descriptor['dst'],group=group)
            else:dist.recv(tensor,src=descriptor['src'],group=group)
        base=tokenizer.encode('Explain scientific computing and parallel memory systems. ',add_special_tokens=True)
        contexts=[]
        with torch.inference_mode():
            for context in (128,512):
                tokens=torch.tensor([(base*((context+len(base)-1)//len(base)))[:context]],device=device)
                original=model(input_ids=tokens,use_cache=True,return_dict=True)
                if not torch.isfinite(original.logits).all().item():raise RuntimeError('nonfinite native logits')
                cache=original.past_key_values
                actual=[tensor.contiguous().clone() for layer in cache.layers for tensor in (layer.keys,layer.values)]
                layout=[dict(index=i,layer=i//2,kind='key' if i%2==0 else 'value',operation='send' if rank==0 else 'recv',src=0,dst=1,group_ranks=dist.get_process_group_ranks(dist.group.WORLD),shape=list(tensor.shape),dtype=str(tensor.dtype).split('.')[-1],logical_bytes=tensor.numel()*tensor.element_size(),predecessor=i-1 if i else None) for i,tensor in enumerate(actual)]
                total=validate_layout(layout,rank,context)
                peer=comm.allgather(layout)
                if any({k:v for k,v in a.items() if k!='operation'}!={k:v for k,v in b.items() if k!='operation'} for a,b in zip(*peer)):raise RuntimeError('rank descriptors disagree')
                # Independent endpoint capture; target regenerated cache equality is a distinct diagnostic.
                def digests(tensors):return [hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest() for t in tensors]
                generated=comm.allgather(digests(actual));directory=Path(args.output_dir);directory.mkdir(parents=True,exist_ok=True)
                (directory/f'generated-c{context}-rank{rank}.json').write_text(json.dumps(generated)+'\n')
                buffers=[tensor.clone() if rank==0 else torch.empty_like(tensor) for tensor in actual]
                samples=[]
                for repeat in range(-1,8):
                    modes=['native'] if repeat==-1 else (['native','aicomm'] if repeat%2==0 else ['aicomm','native'])
                    for mode in modes:
                        if rank==1:
                            for tensor in buffers:tensor.zero_()
                        comm.Barrier();torch.xpu.synchronize()
                        origin,finish=torch.xpu.Event(enable_timing=True),torch.xpu.Event(enable_timing=True)
                        events=[];origin.record()
                        for tensor,row in zip(buffers,layout):
                            start,end=torch.xpu.Event(enable_timing=True),torch.xpu.Event(enable_timing=True);start.record()
                            if mode=='native':
                                if rank==0:dist.send(tensor,dst=1,group=dist.group.WORLD)
                                else:dist.recv(tensor,src=0,group=dist.group.WORLD)
                            else:collectives.COLLECTIVES['exact_kv_sendrecv'](tensor,descriptor=row,group=dist.group.WORLD)
                            end.record();events.append((start,end))
                        finish.record();torch.xpu.synchronize()
                        exact=all(torch.equal(a,b) for a,b in zip(buffers,actual))
                        received=digests(buffers)
                        src_exact=received==generated[0]; record=dict(context=context,repeat=repeat,mode=mode,rank=rank,original_regenerated_equal=exact,source_bytes_equal=src_exact,observed=received)
                        with (directory/f'wirechecks-rank{rank}.jsonl').open('a') as fd:fd.write(json.dumps(record)+'\n')
                        if not src_exact:raise RuntimeError('received buffer does not match actual producer bytes')
                        rows=[dict(row,xpu_ms=a.elapsed_time(b)) for row,(a,b) in zip(layout,events)]
                        validate_layout(rows,rank,context)
                        samples.append(dict(mode=mode,repeat=repeat,warmup=repeat<2,xpu_sequence_ms=origin.elapsed_time(finish),operations=rows,payload_exact=src_exact,receiver_regenerated_equal=exact))
                        if repeat==-1:
                            migrated=DynamicCache(config=model.config)
                            for layer in range(32):migrated.update(buffers[2*layer].clone(),buffers[2*layer+1].clone(),layer)
                            next_token=original.logits[:,-1,:].argmax(-1,keepdim=True)
                            reference=model(input_ids=next_token,past_key_values=cache,use_cache=True,return_dict=True)
                            restored=model(input_ids=next_token,past_key_values=migrated,use_cache=True,return_dict=True)
                            decode_exact=torch.equal(reference.logits,restored.logits)
                            directory=Path(args.output_dir);directory.mkdir(parents=True,exist_ok=True)
                            diagnostic=dict(context=context,payload_exact=exact,decode_exact=decode_exact,max_logit_error=(reference.logits-restored.logits).abs().max().item(),cache_length=int(migrated.get_seq_length()),native_strides=[list(layer.keys.stride()) for layer in cache.layers],migrated_strides=[list(layer.keys.stride()) for layer in migrated.layers])
                            (directory/f'decode-diagnostic-rank-{rank:05d}.json').write_text(json.dumps(diagnostic,indent=2)+'\n')
                            checks=comm.allgather(decode_exact)
                            if int(migrated.get_seq_length())!=context+1:raise RuntimeError('migrated cache length mismatch')
                            token=next_token.item()
                            if any(t!=token for t in comm.allgather(token)):raise RuntimeError('native generated tokens disagree')
                contexts.append(dict(context=context,logical_sent_bytes=total,layout=layout,samples=samples,decode_logits_exact=decode_exact,decode_diagnostic=diagnostic,cache_length=context+1,generated_token=token))
        result=dict(rank=rank,world_size=world,hosts=hosts,process_repeat=args.process_repeat,checkpoint=checkpoint,torch=torch.__version__,transformers=transformers.__version__,benchmark='intrusive_producer_hash_checked_native_cache_handoff_not_original_regen_gate',contexts=contexts)
        directory=Path(args.output_dir);directory.mkdir(parents=True,exist_ok=True)
        target=directory/f'rank-{rank:05d}.json';tmp=target.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');tmp.replace(target)
        print(f'rank={rank} COMPLETE {target}',flush=True);dist.barrier()
    finally:faulthandler.cancel_dump_traceback_later();dist.destroy_process_group()

if __name__=='__main__':
    try:main()
    except SystemExit:
        raise
    except BaseException:
        import traceback
        traceback.print_exc()
        from mpi4py import MPI
        MPI.COMM_WORLD.Abort(1)
