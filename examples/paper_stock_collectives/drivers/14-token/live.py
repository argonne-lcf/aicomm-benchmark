"""Matched real Llama TP call-through: no construction of data or additional waits."""
import datetime, hashlib, json, os, socket, sys, time, traceback
from pathlib import Path
from mpi4py import MPI


def main():
    out,sub=Path(sys.argv[1]),int(sys.argv[2]); comm=MPI.COMM_WORLD; r=comm.rank
    ppn=int(sys.argv[3]); hosts=comm.allgather(socket.gethostname()); local=hosts[:r].count(hosts[r]); assert comm.size==4 and ppn in (2,4) and all(hosts.count(h)==ppn for h in hosts) and local==r%ppn
    port=29734+sub+ppn
    os.environ.update(RANK=str(r),WORLD_SIZE='4',LOCAL_RANK=str(local),MASTER_ADDR=hosts[0],MASTER_PORT=str(port))
    import torch, transformers
    import torch.distributed as dist
    import torch.distributed._functional_collectives as fc
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from torch.utils._python_dispatch import TorchDispatchMode
    from aicomm_benchmark.comm import collectives as reg
    assert transformers.__version__=='4.57.3'
    assert hashlib.sha256(Path(reg.__file__).read_bytes()).hexdigest()=='c3053ebaaa197fdf49309eeb2bebb98097498ad7493b59feb72263a050fa3bd4'
    kind=os.environ['TP_DEVICE']; backend={'cuda':'nccl','xpu':'xccl'}[kind]; acc=getattr(torch,kind); device=torch.device(kind,local); acc.set_device(device)
    torch.use_deterministic_algorithms(True,warn_only=False); assert torch.are_deterministic_algorithms_enabled() and not torch.is_deterministic_algorithms_warn_only_enabled(); print('DETERMINISTIC strict enabled',flush=True)
    prop=acc.get_device_properties(device); ident=dict(rank=r,subrun=sub,ppn=ppn,pid=os.getpid(),host=hosts[r],local_index=local,gpu=prop.name,uuid=str(getattr(prop,'uuid','')),properties=str(prop),torch=torch.__version__,device=kind,backend=backend,strict=torch.are_deterministic_algorithms_enabled(),warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),library=(torch.cuda.nccl.version() if kind=='cuda' else str(torch.version.xpu)),transformers=transformers.__version__,registry=str(reg.__file__))
    (out/f'mapping-{r}.json').write_text(json.dumps(ident,indent=2)); print('RANK MAPPING',ident,flush=True)
    timeout=datetime.timedelta(seconds=150); store=dist.TCPStore(hosts[0],port,4,r==0,timeout=timeout)
    dist.init_process_group(backend,store=store,rank=r,world_size=4,timeout=timeout,device_id=device)
    probe=torch.full((1,),r+1,dtype=torch.bfloat16,device=device); dist.all_reduce(probe); acc.synchronize(); assert probe.item()==10; (out/f'probe-{r}').write_text('10\n')
    src=Path(os.environ['CHECKPOINT'])
    if kind=='xpu':
        import transformers.modeling_utils as mu
        mu.caching_allocator_warmup=lambda model,expanded_device_map,hf_quantizer: None
    model=AutoModelForCausalLM.from_pretrained(src,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa',tp_plan='auto').eval(); tok=AutoTokenizer.from_pretrained(src,local_files_only=True)
    assert (model.config.num_hidden_layers,model.config.hidden_size)==(32,4096)
    assert all(p.device==device for p in model.parameters()); ident.update(checkpoint=str(src),tp_plan=model._tp_plan)
    (out/f'identity-{r}.json').write_text(json.dumps(ident,indent=2))
    def digest(t):
        assert not hasattr(t,'to_local'), 'unexpected distributed output at digest'
        return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    reg.init_framework_constants('pytorch'); ar=torch.ops._c10d_functional.all_reduce.default
    original_wait=fc.wait_tensor; ns=time.perf_counter_ns
    @reg.register_collective('live_tp_functional_sum',needs_op=True)
    def ext_sum(t,op,g): return ar(t,op,g)
    @reg.register_collective('live_tp_functional_wait')
    def ext_wait(fn,t): return fn(t)
    active=None; scope=[]
    def enter(name):
        def hook(*_): scope.append(name)
        return hook
    def leave(name):
        def hook(*_): assert scope.pop()==name
        return hook
    for name,mod in model.named_modules():
        if name.endswith(('.self_attn.o_proj','.mlp.down_proj')):
            mod.register_forward_pre_hook(enter(name),prepend=True); mod.register_forward_hook(leave(name))
    class Capture(TorchDispatchMode):
        def __init__(self,mode,audit,tokens,events):
            super().__init__(); self.mode=mode; self.audit=audit; self.tokens=tokens; self.events=events; self.rows=[]; self.pending={}; self.inside=False; self.timeline=[]
        def wait(self,fn,t,site):
            ptr=t.data_ptr(); i=self.pending.pop(ptr); row=self.rows[i]
            self.timeline.append(['wait',i]); a=ns()
            self.inside=True
            try: value=reg.COLLECTIVES['live_tp_functional_wait'](fn,t) if self.mode=='registry' else fn(t)
            finally: self.inside=False
            b=ns(); self.events[i][1].record(); row.update(wait_site=site,host_wait_ns=b-a)
            if self.audit: row['result_sha256']=digest(value)
            return value
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            kw=kwargs or {}; name=str(func)
            if func is ar:
                t,op,g=args; assert not kw; i=len(self.rows); self.timeline.append(['launch',i]); group=dist.distributed_c10d._resolve_process_group(g)
                row=dict(i=i,module=scope[-1] if scope else '',shape=list(t.shape),dtype=str(t.dtype),bytes=t.numel()*t.element_size(),op=op,group=g,ranks=dist.get_process_group_ranks(group)); self.rows.append(row)
                self.events[i][0].record(); a=ns()
                val=reg.COLLECTIVES['live_tp_functional_sum'](t,op,g) if self.mode=='registry' else func(*args,**kw)
                b=ns(); ptr=val.data_ptr(); assert ptr not in self.pending; self.pending[ptr]=i; row['host_launch_ns']=b-a
                return val
            if name=='_c10d_functional.wait_tensor.default' and not self.inside: return self.wait(func,args[0],'dispatcher')
            if ('_c10d_functional.' in name and name not in ('_c10d_functional._wrap_tensor_autograd.default','_c10d_functional.wait_tensor.default')) or ('c10d.' in name): raise ValueError(name)
            return func(*args,**kw)
        def finalize(self):
            assert not self.pending and len(self.rows)==64 and len(self.timeline)==128 and not scope
            for x,(a,b) in zip(self.rows,self.events):
                assert x['op']=='sum' and x['dtype']=='torch.bfloat16' and x['shape']==[1,self.tokens,4096] and x['ranks']==list(range(4)) and x['bytes']==8192*self.tokens
                x['us']=a.elapsed_time(b)*1000
    def observe(t): return active.wait(original_wait,t,'python_functional') if active is not None else original_wait(t)
    fc.wait_tensor=observe
    base=tok.encode('Explain scientific computing and parallel memory systems. ',add_special_tokens=True)
    f=(out/f'rank-{r}.jsonl').open('x');
    with torch.inference_mode():
        events=[[acc.Event(enable_timing=True) for _ in range(2)] for _ in range(64)]
        for pair in events:
            for e in pair:e.record()
        acc.synchronize()
        for ctx in (128,):
            prompt=torch.tensor([(base*((ctx+len(base)-1)//len(base)))[:ctx]],device=device)
            for sample in range(-3,4):
                sig={}; modes=('direct','registry') if (sample+sub)%2==0 else ('registry','direct')
                for order,mode in enumerate(modes):
                    cache=None; inputs=prompt
                    for step in (0,1):
                        token_hash=digest(inputs); cap=Capture(mode,sample==-3,inputs.shape[1],events)
                        dist.barrier(); acc.synchronize(); active=cap
                        if step: start=ns()
                        with cap: result=model(input_ids=inputs,past_key_values=cache,use_cache=True,return_dict=True)
                        active=None
                        if step: selected=result.logits[:,-1,:].argmax(-1,keepdim=True)
                        acc.synchronize()
                        duration=ns()-start if step else None
                        cap.finalize(); cache=result.past_key_values
                        assert cache.get_seq_length()==ctx+step and torch.isfinite(result.logits).all().item()
                        inputs=selected if step else result.logits[:,-1,:].argmax(-1,keepdim=True); pred=inputs.item(); logits=digest(result.logits)
                        signature=[cap.timeline,[{k:v for k,v in row.items() if k not in ('us','host_launch_ns','host_wait_ns')} for row in cap.rows],token_hash,pred,logits]
                        data=dict(decode_token_ns=duration,subrun=sub,rank=r,context=ctx,step=step,sample=sample,mode=mode,order=order,timeline=cap.timeline,rows=cap.rows,input_sha256=token_hash,next_token=pred,logits_sha256=logits,cache_length=int(cache.get_seq_length()))
                        f.write(json.dumps(data,separators=(',',':'))+'\n'); f.flush()
                        if order==0:sig[step]=signature
                        else:assert sig[step]==signature, f'matched pair mismatch rank {r} c{ctx} step{step} sample{sample}'
                if r==0:print('paired',ctx,sample,flush=True)
    f.close(); fc.wait_tensor=original_wait; dist.barrier(); dist.destroy_process_group()

if __name__=='__main__':
    try: main()
    except BaseException:
        (Path(sys.argv[1])/f'error-{MPI.COMM_WORLD.rank}.txt').write_text(traceback.format_exc())
        traceback.print_exc(); MPI.COMM_WORLD.Abort(1)
