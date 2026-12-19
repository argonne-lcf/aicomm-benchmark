"""Bounded two-host 2+2 NCCL prerequisite. No model, no timing."""
from mpi4py import MPI
import torch, torch.distributed as dist, datetime, os, socket, sys, json, traceback
from pathlib import Path
c=MPI.COMM_WORLD;r=c.rank;out=Path(sys.argv[1]);hosts=c.allgather(socket.gethostname());local=r%2
try:
 assert c.size==4 and hosts==[hosts[0],hosts[0],hosts[2],hosts[2]] and hosts[0]!=hosts[2]
 torch.cuda.set_device(local);torch.use_deterministic_algorithms(True,warn_only=False);dev=torch.device('cuda',local)
 wait=datetime.timedelta(seconds=60);store=dist.TCPStore(hosts[0],int(sys.argv[2]),4,r==0,timeout=wait)
 dist.init_process_group('nccl',store=store,rank=r,world_size=4,timeout=wait,device_id=dev)
 for n in (1,4096):
  v=torch.full((n,),r+1,dtype=torch.bfloat16,device=dev);dist.all_reduce(v);torch.cuda.synchronize();assert (v==10).all().item()
 (out/f'pass-{r}.json').write_text(json.dumps(dict(host=hosts[r],rank=r,local=local,elements=[1,4096],expected=10)))
 dist.barrier();dist.destroy_process_group()
except BaseException:
 traceback.print_exc();c.Abort(1)
