"""Independent model-free PyTorch prerequisite: exact SUM + original hardware proof."""
import sys,os,datetime
from pathlib import Path
from frontier import dump,proof,need,layout,pci,select
from collections import Counter
out=Path(sys.argv[1]); ppn=int(sys.argv[2]); r,l,h,hosts=layout(out,ppn)
if len(sys.argv)==3:
    bdfs=pci();rows=[(b,(Path('/sys/bus/pci/devices')/b/'serial_number').read_text().strip()) for b in bdfs]; chosen=select(rows)[l];i=bdfs.index(chosen); need(not any(os.getenv(k) and os.getenv(k)!=','.join(map(str,range(8))) for k in ['HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL']),'inherited alias');os.environ.pop('CUDA_VISIBLE_DEVICES',None);os.environ.pop('GPU_DEVICE_ORDINAL',None); os.environ.update(HIP_VISIBLE_DEVICES=str(i),LOCAL_RANK='0',RANK=str(r),WORLD_SIZE='4');dump(out/f'binding-{r}.json',dict(host=h,rank=r,local_index=l,inventory=rows,selected=chosen,ordinal=i,inventory_source='sysfs(serial_number)'));os.execv(sys.executable,[sys.executable,'-Bu',__file__,*sys.argv[1:],'worker'])
import torch
import torch.distributed as dist
import torch.distributed._functional_collectives
need(torch.version.hip and not torch.version.cuda and torch.cuda.device_count()==1,'visible HIP');dev=torch.device('cuda',0);torch.cuda.set_device(dev);torch.use_deterministic_algorithms(True,warn_only=False);t=datetime.timedelta(seconds=55);store=dist.TCPStore(hosts[0],29845,4,r==0,timeout=t);dist.init_process_group('nccl',store=store,rank=r,world_size=4,timeout=t,device_id=dev)
for n in (1,4096):
 v=torch.full((n,),r+1,dtype=torch.bfloat16,device=dev);dist.all_reduce(v);torch.cuda.synchronize();need((v==10).all().item(),'incorrect RCCL SUM');print('EXACT',r,n,10,flush=True)
proof(out,r,ppn,torch,dist);dump(out/f'pass-{r}.json',dict(rank=r,sizes=[1,4096],expected=10));dist.barrier();dist.destroy_process_group()
