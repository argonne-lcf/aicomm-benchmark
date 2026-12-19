"""Stock DDP decision and separate intrusive traced DDP. No AIComm in native path."""
import argparse,datetime,hashlib,json,math,os,socket,sys,time,traceback
from pathlib import Path
from mpi4py import MPI
C=MPI.COMM_WORLD

def main():
 import torch,torch.distributed as dist,transformers
 from transformers import LlamaForCausalLM
 from torch.nn.parallel import DistributedDataParallel as DDP
 ap=argparse.ArgumentParser(); ap.add_argument('cap',type=int,choices=(25,100));ap.add_argument('mode',choices=('stock','trace'));ap.add_argument('out',type=Path);a=ap.parse_args();trace=a.mode=='trace';r=C.rank;hosts=C.allgather(socket.gethostname());assert C.size==4 and len(set(hosts))==1
 kind=os.environ['KIND'];dev=getattr(torch,kind);dev.set_device(r);device=torch.device(kind,r);backend={'cuda':'nccl','xpu':'xccl'}[kind];timeout=datetime.timedelta(seconds=180)
 os.environ.update(RANK=str(r),WORLD_SIZE='4',LOCAL_RANK=str(r),MASTER_ADDR=hosts[0],MASTER_PORT='29649');store=dist.TCPStore(hosts[0],29649,4,r==0,timeout=timeout);dist.init_process_group(backend,store=store,rank=r,world_size=4,device_id=device,timeout=timeout)
 x=torch.full((65536,),r+1.,device=device,dtype=torch.bfloat16);dist.all_reduce(x);assert (x==10).all().item();torch.manual_seed(1234)
 m=LlamaForCausalLM.from_pretrained(os.environ['CHECKPOINT'],local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').to(device);m.config.use_cache=False;m.train();params=list(m.named_parameters());names={id(p):n for n,p in params};assert all(p.requires_grad and p.dtype==torch.bfloat16 for _,p in params) and sum(p.numel() for _,p in params)==8030261248
 # Identical integer IDs on both accelerator types without relying on their generators.
 def ids(rank):return torch.randint(0,128256,(1,128),generator=torch.Generator().manual_seed(5678+rank))
 cpuids=ids(r);tokens=cpuids.to(device);probeid=ids(0)[0,0].item();probe=m.model.embed_tokens.weight[probeid];initial=probe.detach().clone()
 def ev():return dev.Event(enable_timing=True)
 grad_events={};grad_seen=[]
 if trace:
  for name,p in params:
   e=ev();grad_events[name]=e
   def mark(param,e=e,name=name):e.record();grad_seen.append(name)
   p.register_post_accumulate_grad_hook(mark)
 ddp=DDP(m,device_ids=[r],bucket_cap_mb=a.cap,broadcast_buffers=False);opt=torch.optim.SGD(ddp.parameters(),lr=.01)
 audit=False;rows=[];layout=None;aud=[];cache={};pre={};post={}
 def hook(state,bucket):
  i=int(bucket.index());buf=bucket.buffer();ready,end=cache.setdefault(i,(None,None));
  if ready is None:ready,end=cache[i]=(ev(),ev())
  ns=[names[id(p)] for p in bucket.parameters()];assert buf.dtype==torch.bfloat16 and sum(p.numel() for p in bucket.parameters())==buf.numel()
  rows.append((i,ns,buf.numel(),ready,end));ready.record()
  if audit:pre[i]=buf[::max(1,buf.numel()//8)][:8].detach().clone()
  buf.div_(4);work=dist.all_reduce(buf,op=dist.ReduceOp.SUM,async_op=True)
  def complete(fut):
   v=fut.value()[0];end.record()
   if audit:post[i]=v[::max(1,v.numel()//8)][:8].detach().clone()
   return v
  return work.get_future().then(complete)
 if trace:ddp.register_comm_hook(None,hook)
 records=[];out=a.out;out.mkdir(exist_ok=True,parents=True);elapsed=lambda origin,e:float(origin.elapsed_time(e));pdict=dict(params)
 for step in range(11+int(trace)):
  audit=step==11;rows=[];grad_seen.clear();dist.barrier();dev.synchronize()
  if trace:o,fe,be,oe=ev(),ev(),ev(),ev();o.record()
  t=time.perf_counter_ns();opt.zero_grad(set_to_none=True);loss=ddp(input_ids=tokens,labels=tokens,use_cache=False).loss
  if trace:fe.record()
  loss.backward()
  if trace:be.record()
  opt.step()
  if trace:oe.record()
  dev.synchronize();ms=(time.perf_counter_ns()-t)/1e6;val=loss.item();assert math.isfinite(val);rec=dict(step=step,loss=val,wall_ms=ms)
  if trace and step>=2:
   desc=[(i,ns,numel) for i,ns,numel,_,_ in rows];iarr=[x[0] for x in desc];flat=[n for _,ns,_ in desc for n in ns];assert iarr==list(range({25:162,100:98}[a.cap])) and sorted(flat)==sorted(pdict) and sum(n*2 for _,_,n in desc)==16060522496;assert sorted(grad_seen)==sorted(pdict)
   if layout is None:layout=desc
   assert layout==desc
   gs={n:elapsed(o,e) for n,e in grad_events.items()};rec.update(grad_ms=gs,forward_ms=elapsed(o,fe),backward_return_ms=elapsed(o,be),optimizer_return_ms=elapsed(o,oe),ready_ms=[elapsed(o,e) for _,_,_,e,_ in rows],done_ms=[elapsed(o,e) for _,_,_,_,e in rows]);assert all(v>=0 for v in gs.values())
   if audit:
    allpre=C.allgather(torch.stack([pre[i] for i in iarr]).float().cpu().tolist());actual=torch.stack([post[i] for i in iarr]).float().cpu();v=torch.tensor(allpre);expect=v.mean(0);error=(actual-expect).abs();bound=v.abs().mean(0)*0.016+1e-35;assert (error<=bound).all().item() and actual.abs().max().item()>0;aud=dict(pre=allpre[r],post=actual.tolist(),max_abs_error=error.max().item(),n=actual.numel())
  records.append(rec);print(r,step,a.mode,a.cap,round(ms,2),val,flush=True)
 final=probe.detach().clone();delta=(final-initial).abs().max().item();assert delta>0 and math.isfinite(delta);digest=lambda z:hashlib.sha256(z.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest();h=digest(final);assert len(set(C.allgather(h)))==1
 dd=dict(site=os.environ['SITE'],job=os.environ['PBS_JOBID'],order=os.environ['ORDER'],cap=a.cap,mode=a.mode,rank=r,hosts=hosts,device=dev.get_device_name(r),backend=backend,torch=str(torch.__version__),transformers=transformers.__version__,parameter_count=sum(p.numel() for _,p in params),input_ids=cpuids.tolist(),input_sha256=digest(cpuids),initial_probe_sha256=digest(initial),final_probe_sha256=h,native_update_max=delta,layout=layout,records=records,audit=aud,prereq_sum=10)
 p=out/f'rank{r}.json';p.write_text(json.dumps(dd,allow_nan=False));dist.barrier();dist.destroy_process_group()
if __name__=='__main__':
 try:main()
 except BaseException:traceback.print_exc();C.Abort(1);raise
