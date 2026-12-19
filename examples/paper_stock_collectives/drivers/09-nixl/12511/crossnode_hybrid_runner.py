"""Frozen alias-aware hybrid two-host isolated native READ controls."""
import argparse
import hashlib
import json
import socket
import time
from pathlib import Path
from mpi4py import MPI
import numpy as np
import torch
from nixl._api import nixl_agent
from nixl_read_registry import direct_read
from hybrid_read_registry import guarded, actual_collectives
from hybrid_read_layout import load, relocate, projection
from hybrid_contract import selected


def run(source, output):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2
    hosts = comm.allgather(socket.gethostname())
    assert len(set(hosts)) == 2
    output = Path(output)/('rank-'+str(rank)); output.mkdir(parents=True)
    torch.cuda.set_device(0)
    agent = nixl_agent('crossnode-hybrid-'+str(rank)+'-'+str(__import__('os').getpid()))
    def prepare(tensors, rows):
        registration = agent.register_memory(tensors)
        metadata = comm.allgather(agent.get_agent_metadata())
        peer = agent.add_remote_agent(metadata[1-rank])
        allrows = comm.allgather(rows)
        handles = None
        if rank == 1:
            local = agent.prep_xfer_dlist('NIXL_INIT_AGENT',np.asarray(rows,dtype=np.uint64),mem_type='VRAM')
            remote = agent.prep_xfer_dlist(peer,np.asarray(allrows[0],dtype=np.uint64),mem_type='VRAM')
            handles = local,remote
        comm.Barrier()
        return registration,handles,allrows
    def notify(message):
        deadline=time.monotonic()+30; notifications=[]
        while not notifications and time.monotonic()<deadline:
            notifications=[(sender,msg) for sender,messages in agent.get_new_notifs().items() for msg in messages]
        assert len(notifications)==1 and notifications[0][1]==message
        return [(sender,msg.hex()) for sender,msg in notifications]
    probe=torch.arange(65536,device='cuda',dtype=torch.int64).to(torch.uint8) if rank==0 else torch.zeros(65536,device='cuda',dtype=torch.uint8)
    torch.cuda.synchronize()
    registration,handles,_=prepare([probe],[[probe.data_ptr(),65536,0,65536,1]])
    if rank==1:
        state=direct_read(agent,*handles,[0],[0],b'crossnode-probe')
        assert state=='DONE' and torch.equal(probe,torch.arange(65536,device='cuda',dtype=torch.int64).to(torch.uint8))
        for handle in handles: agent.release_dlist_handle(handle)
        notifications=[]
    else: notifications=notify(b'crossnode-probe')
    outcomes=comm.allgather(dict(rank=rank,host=hosts[rank],exact=True,notifications=notifications))
    (output/'probe.json').write_text(json.dumps(outcomes,indent=2))
    agent.deregister_memory(registration)
    make,lr,rr,original,records,raw,size=load(source)
    oldremote=[dict(x,address=rr[i][0]) for i,x in enumerate(original)]
    caches=[torch.zeros((6245,2,576,512),dtype=torch.bfloat16,device='cuda') for _ in original]
    bases=[dict(x,address=t.data_ptr()) for x,t in zip(original,caches)]
    original_rows=rr if rank==0 else lr
    original_bases=oldremote if rank==0 else original
    rows=relocate(original_rows,original_bases,[t.data_ptr() for t in caches],0)
    assert projection(rows,bases)==projection(lr,original)==projection(rr,oldremote)
    indices=make['remote_indices'] if rank==0 else make['local_indices']
    selections=selected(rows,indices)
    views=[]
    for x in selections:
        hits=[(t,b) for t,b in zip(caches,bases) if b['address']<=x['address'] and x['address']+x['size']<=b['address']+b['bytes']]
        assert len(hits)==1
        t,b=hits[0]; views.append(t.view(torch.uint8).reshape(-1)[x['address']-b['address']:x['address']-b['address']+x['size']])
    if rank==0:
        for t,v in zip(views,raw): t.copy_(torch.frombuffer(bytearray(v),dtype=torch.uint8))
        assert [hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest() for t in views]==[r['sha256'] for r in records]
    torch.cuda.synchronize()
    registration,handles,allrows=prepare(caches,rows)
    allbases=comm.allgather(bases)
    contract=dict(operation='READ',logical_bytes=size,selected_regions=78,local_indices=make['local_indices'],remote_indices=make['remote_indices'],projection=projection(lr,original),cache_shapes=[list(t.shape) for t in caches])
    samples=[]; paths=['direct','guarded','aicomm']
    for sample in range(22):
        for offset in range(3):
            path=paths[(sample+offset)%3]; message=('crossnode-hybrid-'+str(sample)+'-'+path).encode()
            if rank==1:
                for t in views: t.zero_()
                torch.cuda.synchronize()
            comm.Barrier()
            if rank==1:
                args=dict(contract=contract,local_rows=allrows[1],remote_rows=allrows[0],bases=allbases[1],remote_bases=allbases[0],agent=agent,local=handles[0],remote=handles[1],local_indices=make['local_indices'],remote_indices=make['remote_indices'],notification=message)
                started=time.perf_counter_ns()
                if path=='direct': state=direct_read(agent,*handles,make['local_indices'],make['remote_indices'],message)
                else:
                    fn=guarded if path=='guarded' else actual_collectives.COLLECTIVES['exact_hybrid_nixl_read']
                    state=fn(caches,**args)
                elapsed=time.perf_counter_ns()-started
                hashes=[hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest() for t in views]
                assert state=='DONE' and hashes==[r['sha256'] for r in records]
                result={'sample':sample,'path':path,'measured':sample>=2,'elapsed_ns':elapsed,'state':state,'hashes':hashes}
            else: result=dict(sample=sample,path=path,notifications=notify(message))
            samples.append(comm.allgather(result))
    if rank==1:
        for handle in handles: agent.release_dlist_handle(handle)
    snapshots=[]
    for ordinal,(view,record) in enumerate(zip(views,records)):
        raw=view.cpu().numpy().tobytes(); digest=hashlib.sha256(raw).hexdigest()
        assert digest==record['sha256']
        name='region-'+str(ordinal)+'.bin'; (output/name).write_bytes(raw)
        snapshots.append(dict(ordinal=ordinal,bytes=len(raw),sha256=digest,file=name))
    results=comm.allgather(dict(rank=rank,host=hosts[rank],state='NOTIFIED' if rank==0 else 'DONE',snapshots=snapshots))
    (output/'samples.json').write_text(json.dumps(samples,indent=2))
    evidence={'results':results,'contract':contract,'rows':allrows,'bases':allbases,'backends':list(agent.backends),'torch':torch.__version__}
    (output/'evidence.json').write_text(json.dumps(evidence,indent=2))
    agent.deregister_memory(registration)
    (output/'COMPLETE').write_text('COMPLETE\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',required=True); p.add_argument('--output',required=True); a=p.parse_args()
    try: run(a.source,a.output)
    except BaseException:
        __import__('traceback').print_exc(); MPI.COMM_WORLD.Abort(1)
