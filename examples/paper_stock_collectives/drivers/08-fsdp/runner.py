from mpi4py import MPI  # Aurora: initialize MPI before hashlib
import contextvars, datetime, hashlib, inspect, json, os, socket, sys, time, traceback
from pathlib import Path
comm=MPI.COMM_WORLD
rank=comm.rank
out=Path(os.environ['OUT'])/f'rank{rank}'; out.mkdir()
def emit(file,obj):
    with (out/file).open('a') as f: f.write(json.dumps(obj)+'\n')
def digest(x):return hashlib.sha256(x).hexdigest()
def main():
    import numpy as np
    import torch, torch.distributed as dist, transformers
    from transformers import LlamaConfig,LlamaForCausalLM
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp._fully_shard import _fsdp_collectives as fc, _fsdp_param_group as fg
    from aicomm_benchmark.comm import collectives as ac
    hosts=comm.allgather(socket.gethostname()); assert comm.size==2 and hosts[0]==hosts[1]
    os.environ.update(RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='2',MASTER_ADDR=hosts[0],MASTER_PORT='29741')
    torch.xpu.set_device(rank);dev=torch.device('xpu',rank);to=datetime.timedelta(seconds=90)
    store=dist.TCPStore(hosts[0],29741,2,rank==0,timeout=to)
    dist.init_process_group('xccl',store=store,rank=rank,world_size=2,device_id=dev,timeout=to)
    ac.init_framework_constants('pytorch');mesh=init_device_mesh('xpu',(2,));torch.manual_seed(796)
    cfg=LlamaConfig(vocab_size=128,hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=64,use_cache=False,tie_word_embeddings=False); cfg._attn_implementation='eager'
    m=LlamaForCausalLM(cfg).to(dev).train(); names={k:list(v.shape) for k,v in m.named_parameters()}
    prop=torch.xpu.get_device_properties(rank); emit('meta.jsonl',dict(rank=rank,host=hosts[rank],device=str(dev),device_props=str(prop),device_uuid=str(getattr(prop,'uuid',None)),pid=os.getpid(),backend=dist.get_backend(),torch=torch.__version__,transformers=transformers.__version__,registry=ac.__file__,config=cfg.to_dict(),parameters=names,hashes={str(v):digest(Path(v).read_bytes()) for v in (fc.__file__,fg.__file__,inspect.getsourcefile(fully_shard),ac.__file__,inspect.getsourcefile(LlamaForCausalLM))}))
    for sub in (m.model.layers[0],m):
        fully_shard(sub,mesh=mesh,reshard_after_forward=True); sub.set_force_sum_reduction_for_comms(True)
    opt=torch.optim.SGD(m.parameters(),lr=.005,foreach=False);ctx=contextvars.ContextVar('params');cases=[]
    for fname in ('foreach_all_gather','foreach_reduce'):
        orig=getattr(fg,fname)
        def outer(params,*a,_f=orig,**kw):
            token=ctx.set([p._param_fqn for p in params]);
            try:return _f(params,*a,**kw)
            finally:ctx.reset(token)
        setattr(fg,fname,outer)
    def arr(t):return t.detach().cpu().contiguous().numpy().copy()
    def clock(fn):
        torch.xpu.synchronize(); t=time.perf_counter_ns(); res=fn(); dispatch=time.perf_counter_ns();
        if isinstance(res,dist.Work):res.wait()
        torch.xpu.synchronize(); return res,t,dispatch,time.perf_counter_ns()
    def track(cls,name):
        orig=cls.__call__
        def wrapper(self,output_tensor,input_tensor,group,**kw):
            nonlocal idx
            i=idx;idx+=1; tag=f's{step}-o{i}'
            x=arr(input_tensor); fn=lambda:orig(self,output_tensor,input_tensor,group,**kw)
            result,t,d,e=clock(fn);y=arr(output_tensor);fqns=ctx.get(); assert all(p in names for p in fqns)
            alias=input_tensor.untyped_storage().data_ptr()==output_tensor.untyped_storage().data_ptr();delta=(input_tensor.data_ptr()-output_tensor.data_ptr())//input_tensor.element_size() if alias else None
            row=dict(step=step,index=i,phase=phase,operation=name,names=fqns,group=dist.get_process_group_ranks(group),group_name=group.group_name,reduction=str(kw.get('op','none')),async_op=kw.get('async_op',False),in_shape=list(x.shape),out_shape=list(y.shape),dtype=str(x.dtype),input_bytes=x.nbytes,output_bytes=y.nbytes,alias=alias,input_offset=delta,start_ns=t,return_ns=d,complete_ns=e,input_sha=digest(x.tobytes()),output_sha=digest(y.tobytes()),work_wait=isinstance(result,dist.Work))
            emit('native.jsonl',row)
            if step>=0:
                np.savez_compressed(out/(tag+'.npz'),x=x,y=y);cases.append((row,x,y,group,kw.get('op')))
            return result
        cls.__call__=wrapper
    track(fc.DefaultAllGather,'allgather');track(fc.DefaultReduceScatter,'reducescatter')
    for step in (-1,0,1,2):
        ids=((torch.arange(16,device=dev)+rank*17+(step+1)*3)%128).unsqueeze(0);idx=0;phase='forward';opt.zero_grad(set_to_none=True);v=m(input_ids=ids,labels=ids).loss;phase='backward';v.backward();opt.step(); val=float(v.detach().cpu());assert np.isfinite(val) and idx>0;emit('steps.jsonl',dict(step=step,loss=val,ops=idx));print('step',rank,step,idx,flush=True)
    assert {r['operation'] for r,*_ in cases}=={'allgather','reducescatter'}
    for row,x,y,g,op in cases:
        a=torch.from_numpy(x.copy()).to(dev);b=torch.empty(y.shape,device=dev,dtype=a.dtype);name=row['operation']; ag=name=='allgather';flat=a
        if row['alias']:
            assert ag;flat=b.narrow(0,row['input_offset'],a.numel());flat.copy_(a)
        def direct_flat():
            if ag:dist.all_gather_single(b,flat,group=g)
            else:dist.reduce_scatter_single(b,flat,op=op,group=g)
            return b
        def direct_list():
            n=dist.get_world_size(g)
            if ag:
                lst=[torch.empty_like(a) for _ in range(n)];dist.all_gather(lst,a,group=g);return lst
            chunk=a.numel()//n;lst=[a[i*chunk:(i+1)*chunk].contiguous() for i in range(n)];o=torch.empty_like(lst[0]);dist.reduce_scatter(o,lst,op=op,group=g);return o
        def stock():return ac.COLLECTIVES[name](a,op=op,group=g,dist=dist,framework='pytorch')
        modes=[('flat',direct_flat),('list',direct_list),('stock',stock)]
        for rep in (-1,0,1,2):
            j=(row['step']+row['index']+rep+1)%3
            for mode,fn in modes[j:]+modes[:j]:
                comm.Barrier();v,t,d,e=clock(fn);z=arr(torch.cat(v) if isinstance(v,list) else v); h=digest(z.tobytes()); ok=z.shape==y.shape and z.dtype==y.dtype and z.tobytes()==y.tobytes();emit('isolated.jsonl',dict(step=row['step'],index=row['index'],rep=rep,mode=mode,start_ns=t,return_ns=d,complete_ns=e,sha=h,exact=ok));assert ok,(row['index'],mode,h,row['output_sha'])
    dist.destroy_process_group();print('PASS',rank,flush=True)
try:main()
except BaseException:traceback.print_exc();sys.stderr.flush();comm.Abort(7)
