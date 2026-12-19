"""Frontier physical inventory and runtime gates. Linux/stdlib; torch imported by workers only."""
import ctypes as C
import hashlib,json,os,re,socket,sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
BDF=r'[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]'
REG='c3053ebaaa197fdf49309eeb2bebb98097498ad7493b59feb72263a050fa3bd4'
CK='ac38a705329cb54f881acf49608d2e2229d484526ccbb2e11000b5a96c39f367'
def need(ok,msg):
    if not ok: raise ValueError(msg)
def select(rows):
    need(len(rows)==8 and len({b for b,s in rows})==8,'need eight distinct PCI GCDs')
    packages={}
    for b,s in rows:
        need(re.fullmatch(BDF,b) and re.fullmatch(r'(?:0x)?[0-9a-fA-F]+',s) and int(s,16)>0,'invalid PCI or hardware serial')
        packages.setdefault(int(s,16),[]).append(b)
    need(len(packages)==4 and all(len(v)==2 for v in packages.values()),'need four observed dual-GCD package serials')
    return sorted(min(v) for v in packages.values())
def dump(p,x):
    with p.open('x') as f: json.dump(x,f,indent=2)
def pci():
    hip=C.CDLL('libamdhip64.so'); n=C.c_int();need(hip.hipGetDeviceCount(C.byref(n))==0,'hipGetDeviceCount'); out=[]
    for i in range(n.value):
        b=C.create_string_buffer(64);need(hip.hipDeviceGetPCIBusId(b,64,i)==0,'hipDeviceGetPCIBusId');out.append(b.value.decode().lower())
    return out

def layout(out,ppn):
    e=os.environ;r=int(e['SLURM_PROCID']);l=int(e['SLURM_LOCALID']); h=socket.gethostname().split('.')[0];hosts=(out.parent/'hosts.txt').read_text().splitlines()
    need(len(hosts)==len(set(hosts))==2 and int(e['SLURM_NTASKS'])==4 and ppn in (2,4) and 0<=r<4 and l==r%ppn and h==hosts[r//ppn],'allocation/Slurm rank mapping')
    return r,l,h,hosts

def smi_rows(data):
    rows=[]
    for k,item in data.items():
        if not re.fullmatch('card[0-9]+',k):continue
        b=[str(v).lower() for key,v in item.items() if key.lower() in ('pci bus','pci bus id','pci bus id (bdf)')];s=[str(v).strip() for key,v in item.items() if key.lower()=='serial number'];need(len(b)==len(s)==1,'missing board serial or PCI BDF in rocm-smi');rows.append((b[0],s[0]))
    select(rows);return rows

def bind(out,sub,ppn,mode):
    r,l,h,_=layout(out,ppn);bdfs=pci();rows=[]
    for b in bdfs:
        need(re.fullmatch(BDF,b),'HIP PCI address');p=Path('/sys/bus/pci/devices')/b
        need((p/'vendor').read_text().strip()=='0x1002','not AMD');rows.append((b,(p/'serial_number').read_text().strip() if (p/'serial_number').is_file() else ''))
    source='sysfs(serial_number)'
    if not all(s for b,s in rows):
        import subprocess
        source='rocm-smi --showbus --showserial --json';res=subprocess.run(source.split(),capture_output=True,text=True,timeout=20,check=True);data=json.loads(res.stdout);dump(out/f'smi-{r}.json',data);bybus=dict(smi_rows(data));need(set(bybus)==set(bdfs),'SMI inventory disagrees with HIP');need(all(not s or int(s,16)==int(bybus[b],16) for b,s in rows),'conflicting hardware serials');rows=[(b,bybus[b]) for b in bdfs]
    chosen=select(rows)[l];i=bdfs.index(chosen); masks={k:v for k,v in os.environ.items() if k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL')}
    # Index is relative to ROCR mask. A pre-existing HIP/CUDA ordinal permutation would invalidate rebinding.
    for k in ('HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES','GPU_DEVICE_ORDINAL'):
        if k in masks:need(masks[k]==','.join(map(str,range(8))),f'ambiguous inherited {k}');os.environ.pop(k)
    os.environ.update(HIP_VISIBLE_DEVICES=str(i),LOCAL_RANK='0',RANK=str(r),WORLD_SIZE='4')
    dump(out/f'binding-{r}.json',dict(rank=r,local_index=l,host=h,inventory=rows,selected=chosen,ordinal=i,inherited=masks,inventory_source=source))
    os.execv(sys.executable,[sys.executable,'-u',str(HERE/('live_frontier.py' if mode=='live' else 'ready.py')),str(out),str(sub),str(ppn)])

def rccl():
    paths={s.split(None,5)[-1].strip() for s in Path('/proc/self/maps').read_text().splitlines() if '/' in s}
    libs=[p for p in paths if Path(p).name=='libtorch_hip.so'];need(len(libs)==1,'libtorch_hip mapping'); fn=C.CDLL(libs[0]).ncclGetVersion
    class Info(C.Structure):_fields_=[('path',C.c_char_p),('base',C.c_void_p),('sym',C.c_char_p),('address',C.c_void_p)]
    info=Info();need(C.CDLL(None).dladdr(C.cast(fn,C.c_void_p),C.byref(info))!=0,'dladdr');p=os.fsdecode(info.path);need(re.fullmatch(r'librccl\.so(?:\.\d+)*',Path(p).name) and os.path.realpath(p) in {os.path.realpath(x) for x in paths if x.startswith('/')},'ncclGetVersion is not from mapped RCCL');v=C.c_int();need(fn(C.byref(v))==0 and v.value>0,'ncclGetVersion');return dict(rccl_path=p,rccl_version=v.value,torch_hip_dso=libs[0])

def proof(out,r,ppn,torch,dist):
    b=json.loads((out/f'binding-{r}.json').read_text());p=torch.cuda.get_device_properties(0);bdfs=pci();gcn=str(getattr(p,'gcnArchName',''));name=p.name
    need(torch.version.hip and torch.version.cuda is None and torch.cuda.device_count()==1 and torch.cuda.current_device()==0 and bdfs==[b['selected']] and 'MI250' in name.upper() and gcn.split(':')[0]=='gfx90a','single-device MI250 HIP identity')
    need(dist.get_backend()=='nccl' and dist.get_world_size()==4 and dist.get_rank()==r and os.environ['LOCAL_RANK']=='0','c10d backend/rank');e=dict(rank=r,pid=os.getpid(),host=b['host'],local_index=r%ppn,visible=bdfs,hip=torch.version.hip,torch=str(torch.__version__),backend=dist.get_backend(),name=name,arch=gcn,framework_device=0,**rccl());dump(out/f'proof-{r}.json',e)
    # Prove the group selected distinct observed packages before admitting any model load.
    from collections import defaultdict
    group=[None]*4;dist.all_gather_object(group,(b['host'],b['local_index'],b['selected'],sorted(b['inventory']),e['rccl_version'])); perhost=defaultdict(list)
    hosts=(out.parent/'hosts.txt').read_text().splitlines()
    for i,(h,l,pci_id,inv,rv) in enumerate(group):
        need((h,l)==(hosts[i//ppn],i%ppn) and select(inv)[l]==pci_id and rv==e['rccl_version'],'collective hardware assignment');perhost[h].append((pci_id,inv))
    for entries in perhost.values():need(len(entries)==ppn and len({k for k,_ in entries})==ppn and all(inv==entries[0][1] for _,inv in entries),'conflicting per-host physical inventory')

def checkpoint(path):
    need(hashlib.sha256((HERE/'checkpoint.sha256').read_bytes()).hexdigest()==CK,'checkpoint manifest digest');names=[line.split()[1] for line in (HERE/'checkpoint.sha256').read_text().splitlines()];need(all((path/n).is_file() for n in names),'checkpoint absent');need(not (path/'model.safetensors').exists() and not (path/'adapter_config.json').exists(),'ambiguous checkpoint');return names
if __name__=='__main__':
    if sys.argv[1]=='checkpoint':checkpoint(Path(sys.argv[2]))
    else:
        mode,out,sub,ppn=sys.argv[1:];need(mode in ('ready','live') and __debug__,'invalid mode or optimized Python');bind(Path(out),int(sub),int(ppn),mode)
