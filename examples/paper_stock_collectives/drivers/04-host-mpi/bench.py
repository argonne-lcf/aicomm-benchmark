"""Gloo DDP setup, MPI blocking gradient SUM; matched isolated CPU controls."""
from mpi4py import MPI
import os,sys,socket,time,json,datetime,hashlib
from pathlib import Path
import numpy as np
import torch, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import LlamaConfig,LlamaForCausalLM
from aicomm_benchmark.comm import collectives as C
from pilot import profile
from communication_contract import descriptor

def main():
 cap,rep,out=sys.argv[1:];rep=int(rep);out=Path(out);out.mkdir(parents=True,exist_ok=True)
 comm=MPI.COMM_WORLD;r=comm.rank;hosts=comm.allgather(socket.gethostname());assert comm.size==2 and len(set(hosts))==2
 torch.set_num_threads(1); templates=json.loads(Path('frozen.json').read_text())['layouts'][cap]
 p=np.array([r+1.],np.float32);comm.Allreduce(MPI.IN_PLACE,p,op=MPI.SUM);assert p[0]==3
 timeout=datetime.timedelta(seconds=60);store=dist.TCPStore(hosts[0],29731,2,r==0,timeout=timeout);dist.init_process_group('gloo',store=store,rank=r,world_size=2,timeout=timeout)
 C.init_framework_constants('pytorch')
 @C.register_collective('mpi_host_allreduce',needs_op=True)
 def ext(view,op,group):group.Allreduce(MPI.IN_PLACE,view,op=op)
 torch.manual_seed(1234);cfg=LlamaConfig(**profile()['llama_config']);cfg._attn_implementation='eager';ddp=DDP(LlamaForCausalLM(cfg),bucket_cap_mb=float(cap),broadcast_buffers=False);rows=[];native=[]
 def hook(state,bucket):
  t=bucket.buffer();a=t.detach().numpy();assert a.flags.c_contiguous and a.dtype==np.float32
  row=descriptor(bucket.index(),list(t.shape),'float32',[list(p.shape) for p in bucket.parameters()],[0,1],'gloo');row['predecessor']=rows[-1]['bucket_index'] if rows else None
  comm.Allreduce(MPI.IN_PLACE,a,op=MPI.SUM);t.div_(2);rows.append(row);f=torch.futures.Future();f.set_result(t);return f
 ddp.register_comm_hook(None,hook);tokens=torch.randint(0,cfg.vocab_size,(1,128),generator=torch.Generator().manual_seed(5678+r))
 for step in range(4):
  rows.clear();ddp.zero_grad(set_to_none=True);loss=ddp(input_ids=tokens,labels=tokens,use_cache=False).loss;loss.backward();assert torch.isfinite(loss).item();native.append({'step':step,'loss':loss.item(),'layout':list(rows)});assert step<2 or rows==templates
 # Native descriptors' backend is the DDP process group, not the hook payload.
 tensors=[torch.empty(t['shape']) for t in templates];views=[t.numpy() for t in tensors];base=[(np.arange(a.size,dtype=np.int32)%101+i*200).astype(np.float32) for i,a in enumerate(views)];samples=[];paths=['mpi_direct','mpi_registry','gloo_direct','gloo_registry'];clock=time.perf_counter_ns
 for s in range(22):
  order=(s+rep*2)%4
  for path in paths[order:]+paths[:order]:
   bias=s*4+r+1
   for a,b in zip(views,base):np.add(b,bias,out=a)
   comm.Barrier();ops=[];start=clock()
   for i,(a,t) in enumerate(zip(views,tensors)):
    t0=clock()
    if path=='mpi_direct':comm.Allreduce(MPI.IN_PLACE,a,op=MPI.SUM)
    elif path=='mpi_registry':C.COLLECTIVES['mpi_host_allreduce'](a,op=MPI.SUM,group=comm)
    elif path=='gloo_direct':dist.all_reduce(t,op=dist.ReduceOp.SUM,group=dist.group.WORLD)
    else:C.COLLECTIVES['allreduce'](t,op=dist.ReduceOp.SUM,group=dist.group.WORLD,dist=dist,framework='pytorch')
    ops.append(clock()-t0)
   seq=clock()-start;bad=[int(np.count_nonzero(a!=(2*b+8*s+3))) for a,b in zip(views,base)];assert not any(bad)
   samples.append(dict(sample=s,path=path,sequence_ns=seq,operation_ns=ops,mismatch_counts=bad))
 result=dict(job=os.environ['PBS_JOBID'],rank=r,hosts=hosts,pid=os.getpid(),cap=cap,repeat=rep,torch=torch.__version__,torch_mpi=dist.is_mpi_available(),mpi=MPI.Get_library_version(),registry=C.__file__,registry_sha256=hashlib.sha256(Path(C.__file__).read_bytes()).hexdigest(),native=native,samples=samples)
 (out/f'rank{r}.json').write_text(json.dumps(result,allow_nan=False));comm.Barrier();dist.destroy_process_group()
if __name__=='__main__':
 try:main()
 except BaseException:
  import traceback;traceback.print_exc();MPI.COMM_WORLD.Abort(1)
