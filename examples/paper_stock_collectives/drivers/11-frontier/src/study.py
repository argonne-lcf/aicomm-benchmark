"""Fresh native-model routing and paired exact/uniform registry experiment."""
import hashlib,json,os,socket,sys,time,traceback
from pathlib import Path
from datetime import timedelta
from mpi4py import MPI
import numpy as np
import torch, torch.distributed as dist
from ep_runner import run_model
from heldout import balanced
from binding import proof,need
from contract import check
from exact_replay import install_extension,validate_descriptor
from aicomm_benchmark.comm import collectives as registry

def main(out,site,rep):
    comm=MPI.COMM_WORLD; r,w=comm.rank,comm.size
    hosts=comm.allgather(socket.gethostname()); assert len(set(hosts))==1 and w==4
    need(__debug__ and site=='Frontier' and rep in (0,1,2) and r==int(os.environ['SLURM_PROCID'])==int(os.environ['RANK']) and os.environ['LOCAL_RANK']=='0','MPI/Slurm group or mode')
    os.environ.update(MASTER_ADDR='127.0.0.1',MASTER_PORT=str(29621+rep))
    backend='nccl';dev=torch.device('cuda',0);api=torch.cuda;api.set_device(dev)
    dist.init_process_group(backend,device_id=dev,timeout=timedelta(seconds=120)); probe=torch.tensor([r+1],device=dev);dist.all_reduce(probe);need(probe.item()==10,'RCCL rank sum');proof(out,r,4,torch,dist)
    registry.init_framework_constants('pytorch'); ext=install_extension(registry)
    native_call=dist.all_to_all_single; ds=[]; inputs=[]; refs=[]; context=[]
    def clock(f):
        a,b=api.Event(enable_timing=True),api.Event(enable_timing=True); t=time.perf_counter_ns(); a.record(); f(); b.record(); b.synchronize(); end=time.perf_counter_ns(); return [a.elapsed_time(b),(end-t)/1e6]
    def observe(output,tensor,output_split_sizes=None,input_split_sizes=None,group=None,**kw):
        assert not kw.get('async_op'); i=len(context)%10
        d=dict(operation='all_to_all_single',rank=r,ranks=list(range(w)),shape=list(tensor.shape),output_shape=list(output.shape),dtype=str(tensor.dtype),element_size=tensor.element_size(),logical_bytes=tensor.numel()*tensor.element_size(),output_bytes=output.numel()*output.element_size(),send=list(input_split_sizes or [tensor.shape[0]//w]*w),recv=list(output_split_sizes or [output.shape[0]//w]*w),index=i,predecessor=i-1 if i else None)
        validate_descriptor(d); context.append(clock(lambda:native_call(output,tensor,output_split_sizes,input_split_sizes,group,**kw)))
        if len(ds)<10:
            ds.append(d);inputs.append(tensor.clone()); refs.append(output.clone());api.synchronize()
        else: assert ds[i]==d
    dist.all_to_all_single=observe
    try: native=run_model(device=str(dev),output=out/'native',warmup=2,iterations=6)
    finally: dist.all_to_all_single=native_call
    assert len(context)==90
    matrices=comm.allgather(ds); uds=[]; uinputs=[]; urefs=[]
    for i,d in enumerate(ds):
        assert d['recv']==[x[i]['send'][r] for x in matrices]
        if i%5==4: assert (d['send'],d['recv'])==(ds[i-3]['recv'],ds[i-3]['send'])
        rows=[balanced(sum(x[i]['send']),j) for j,x in enumerate(matrices)]; send=rows[r]; recv=[x[r] for x in rows]; size=[sum(recv),*d['shape'][1:]]
        ud=dict(d,send=send,recv=recv,output_shape=size,output_bytes=int(np.prod(size))*d['element_size']);validate_descriptor(ud); uds.append(ud)
        if i%5 in (1,): assert rows!=[x[i]['send'] for x in matrices]
        uinput=inputs[i] if i%5 else torch.tensor(balanced(sum(ds[i+1]['send']),r),dtype=torch.int64,device=dev); uinputs.append(uinput)
        peers=comm.allgather(uinput.detach().cpu().numpy()); oracle=np.concatenate([peers[j][sum(rows[j][:r]):sum(rows[j][:r+1])] for j in range(w)],axis=0); urefs.append(torch.from_numpy(oracle).to(dev));assert list(oracle.shape)==size
    check(r,native,ds,uds)
    def digest(t): return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    paths=('direct','exact','uniform'); snaps={}; samples=[]
    with torch.inference_mode():
        for p in paths:
            data,expected=(uinputs,urefs) if p=='uniform' else (inputs,refs)
            snaps[p]=([torch.empty_like(t) for t in expected], [digest(t) for t in data], [digest(t) for t in expected])
        for s in range(15):
            for j in range(3):
                p=paths[(j+s+rep)%3]; uniform=p=='uniform'; descriptors,data,expected=(uds,uinputs,urefs) if uniform else (ds,inputs,refs); outputs=snaps[p][0];times=[]
                dist.barrier();api.synchronize(); t=time.perf_counter_ns(); a,b=api.Event(enable_timing=True),api.Event(enable_timing=True);a.record()
                for o,x,d in zip(outputs,data,descriptors):
                    if p=='direct': fn=lambda:native_call(o,x,d['recv'],d['send'],dist.group.WORLD)
                    else: fn=lambda:ext((o,x,d),group=dist.group.WORLD,dist=dist,framework='pytorch')
                    times.append(clock(fn))
                b.record();b.synchronize(); end=time.perf_counter_ns(); seq=[a.elapsed_time(b),(end-t)/1e6];assert all(torch.equal(v,z) for v,z in zip(outputs,expected))
                samples.append(dict(sample=s,path=p,order=j,sequence=seq,operations=times,all_outputs_equal=True))
    result=dict(site=site,repeat=rep,rank=r,host=hosts[r],device=str(dev),backend=backend,device_name=api.get_device_name(0),device_properties=str(api.get_device_properties(0)),torch=torch.__version__,affinity=list(sorted(os.sched_getaffinity(0))),registry_sha256=hashlib.sha256(Path(registry.__file__).read_bytes()).hexdigest(),native_context=context,exact_descriptors=ds,uniform_descriptors=uds,native_gate_verified=native['native_routing_verified'],max_abs_logit_error=native['max_abs_logit_error'],samples=samples,hashes={p:dict(sent=z[1],expected=z[2],actual=[digest(t) for t in z[0]]) for p,z in snaps.items()});(out/f'rank{r}.json').write_text(json.dumps(result,allow_nan=False));print('PASS MoE',site,rep,r,flush=True);dist.destroy_process_group()

if __name__=='__main__':
    try: main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
    except BaseException: traceback.print_exc();MPI.COMM_WORLD.Abort(1);raise
