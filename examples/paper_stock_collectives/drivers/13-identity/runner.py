"""Full native DDP gradients and realized updates, no communication hook."""
import datetime, hashlib, json, math, os, socket, sys, traceback
from pathlib import Path
from mpi4py import MPI
C=MPI.COMM_WORLD

def main():
 import numpy as np
 import torch, torch.distributed as dist, transformers
 from transformers import LlamaForCausalLM
 from torch.nn.parallel import DistributedDataParallel as DDP
 cap,trial,out=int(sys.argv[1]),sys.argv[2],Path(sys.argv[3]);out.mkdir(exist_ok=True,parents=True)
 r=C.rank;hosts=C.allgather(socket.gethostname());assert C.size==4 and len(set(hosts))==1
 kind=os.environ['KIND'];dev=getattr(torch,kind);dev.set_device(r);device=torch.device(kind,r);backend={'cuda':'nccl','xpu':'xccl'}[kind];timeout=datetime.timedelta(seconds=360)
 os.environ.update(RANK=str(r),WORLD_SIZE='4',LOCAL_RANK=str(r),MASTER_ADDR=hosts[0],MASTER_PORT='29649');store=dist.TCPStore(hosts[0],29649,4,r==0,timeout=timeout);dist.init_process_group(backend,store=store,rank=r,world_size=4,device_id=device,timeout=timeout)
 x=torch.full((65536,),r+1.,device=device,dtype=torch.bfloat16);dist.all_reduce(x);assert (x==10).all().item();torch.manual_seed(1234)
 m=LlamaForCausalLM.from_pretrained(os.environ['CHECKPOINT'],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to(device);m.config.use_cache=False;m.train();params=list(m.named_parameters());assert all(p.requires_grad and p.dtype==torch.bfloat16 and p.is_contiguous() for _,p in params) and sum(p.numel() for _,p in params)==8030261248
 ids=torch.randint(0,128256,(1,128),generator=torch.Generator().manual_seed(5678+r));tokens=ids.to(device)
 # Read, do not replace, stock DDP initial bucket assignment. Return original tuple unchanged.
 init=[];orig=dist._compute_bucket_assignment_by_size
 def observe(*args,**kw):
  result=orig(*args,**kw);assert [id(p) for p in args[0]]==[id(p) for _,p in params];init.append(list(reversed(result[0])));return result
 dist._compute_bucket_assignment_by_size=observe
 try:ddp=DDP(m,device_ids=[r],bucket_cap_mb=cap,broadcast_buffers=False)
 finally:dist._compute_bucket_assignment_by_size=orig
 assert len(init)==1 and not ddp._comm_hooks
 opt=torch.optim.SGD(ddp.parameters(),lr=.01)
 def digest(t):return hashlib.sha256(memoryview(t.detach().contiguous().view(torch.uint8).numpy()).cast('B')).hexdigest()
 def snap(p):return p.detach().cpu().reshape(-1)
 initial={n:snap(p) for n,p in params};initial_hash={n:digest(t) for n,t in initial.items()}
 rec=dict(site=os.environ['SITE'],job=os.environ['PBS_JOBID'],rank=r,hosts=hosts,pid=os.getpid(),cap=cap,trial=trial,backend=backend,device=dev.get_device_name(r),torch=str(torch.__version__),transformers=transformers.__version__,input_ids=ids.tolist(),input_sha256=digest(ids),names=[n for n,p in params],shapes={n:list(p.shape) for n,p in params},initial=initial_hash,initial_indices=init[0],initial_log=ddp._get_ddp_logging_data(),prereq_sum=10,steps=[])
 def save(): (out/f'rank{r}.json').write_text(json.dumps(rec,allow_nan=False))
 for step in (0,1):
  opt.zero_grad(set_to_none=True)
  if step:
   with torch.no_grad():
    for n,p in params:p.copy_(initial[n].view_as(p))
  dist.barrier();loss=ddp(input_ids=tokens,labels=tokens,use_cache=False).loss;before=float(loss.item());assert math.isfinite(before)
  rebuilt=bool(ddp._has_rebuilt_buckets);loss.backward();dev.synchronize();opt.step();dev.synchronize()
  rows={}
  for n,p in params:
   g=snap(p.grad);w=snap(p);base=initial[n];gh=digest(g);wh=digest(w);dh=hashlib.sha256();mx=0.;changed=0
   for i in range(0,w.numel(),2**21):
    delta=w[i:i+2**21].float().sub_(base[i:i+2**21].float()).numpy();dh.update(memoryview(delta).cast('B'));assert np.isfinite(delta).all();mx=max(mx,float(np.abs(delta).max()));changed+=int(np.count_nonzero(delta))
   # 64 evenly spaced values incl. endpoints, per tensor. Identical index map in all processes.
   idx=torch.arange(64,dtype=torch.int64)*(w.numel()-1)//63
   rows[n]=dict(grad=gh,post=wh,delta=dh.hexdigest(),changed=changed,max_abs_update=mx,grad_sample=g[idx].float().tolist(),delta_sample=(w[idx].float()-base[idx].float()).tolist())
  with torch.no_grad():after=float(m(input_ids=tokens,labels=tokens,use_cache=False).loss.item())
  assert math.isfinite(after);rec['steps'].append(dict(step=step,rebuilt=rebuilt,loss=before,next_loss=after,rows=rows));save();print('captured',r,step,cap,trial,flush=True)
 # Logger samples BEFORE a forward's rebuild; third normal DDP forward exposes the preceding backward layout.
 opt.zero_grad(set_to_none=True);tmp=ddp(input_ids=tokens,labels=tokens,use_cache=False).loss;rec['final_log']=ddp._get_ddp_logging_data();save();dist.barrier();dist.destroy_process_group()
if __name__=='__main__':
 try:main()
 except BaseException:traceback.print_exc();C.Abort(1);raise
