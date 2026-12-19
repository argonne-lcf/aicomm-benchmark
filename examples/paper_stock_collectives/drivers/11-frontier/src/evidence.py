"""Join four per-process physical and library proofs against recorded outputs."""
import json,re
from pathlib import Path
from binding import select,need

def placement(root,rank):
    host,=(root.parent/'hosts.txt').read_text().splitlines(); inventories=[]; versions=set(); pids=set(); devices=[]
    for r,x in enumerate(rank):
        b=json.loads((root/f'binding-{r}.json').read_text());p=json.loads((root/f'proof-{r}.json').read_text()); inv=b['inventory']; chosen=select(inv)[r]; inventories.append(sorted(inv));versions.add(p['rccl_version']);pids.add(p['pid']);devices.append(chosen)
        need(x['rank']==b['rank']==p['rank']==p['local_index']==b['local_index']==r and x['host'].split('.')[0]==b['host']==p['host']==host,'proof rank/host');need(b['selected']==chosen==inv[b['ordinal']][0] and 0<=b['ordinal']<8 and p['visible']==[chosen] and p['framework_device']==0 and x['device']=='cuda:0','proof BDF/ordinal')
        need(p['backend']==x['backend']=='nccl' and p['hip'] and p['torch']==x['torch'] and p['arch'].split(':')[0]=='gfx90a' and p['name']==x['device_name'] and 'MI250' in p['name'].upper(),'proof HIP backend/device');need(Path(p['torch_hip_dso']).name=='libtorch_hip.so' and re.fullmatch(r'librccl\.so(?:\.\d+)*',Path(p['rccl_path']).name) and type(p['rccl_version']) is int and p['rccl_version']>0,'proof RCCL')
    need(len(set(devices))==len(pids)==4 and len(versions)==1 and all(i==inventories[0] for i in inventories),'inconsistent physical group');return devices
