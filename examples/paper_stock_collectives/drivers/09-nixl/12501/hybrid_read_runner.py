import argparse,hashlib,json,time,socket
from pathlib import Path
import numpy as np
import torch
from nixl._api import nixl_agent
from hybrid_read_layout import load,relocate,projection
from hybrid_contract import selected
from hybrid_read_registry import registry,guarded,actual_collectives
from nixl_read_registry import direct_read

def run(source,output,repeat):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    make,lr,rr,original,records,raw,size=load(source)
    oldremote=[dict(x,address=rr[i][0]) for i,x in enumerate(original)]
    caches=[]
    for device in (0,1):
        with torch.cuda.device(device):caches.append([torch.zeros((6245,2,576,512),dtype=torch.bfloat16,device=device) for _ in original])
    bases=[[dict(x,address=t.data_ptr()) for x,t in zip(original,ts)] for ts in caches]
    remote_rows=relocate(rr,oldremote,[t.data_ptr() for t in caches[0]],0)
    local_rows=relocate(lr,original,[t.data_ptr() for t in caches[1]],1)
    assert projection(local_rows,bases[1])==projection(lr,original)==projection(remote_rows,bases[0])
    selections=[selected(remote_rows,make['remote_indices']),selected(local_rows,make['local_indices'])]
    def views(device):
        result=[]
        for x in selections[device]:
            hits=[(t,b) for t,b in zip(caches[device],bases[device]) if b['address']<=x['address'] and x['address']+x['size']<=b['address']+b['bytes']]
            assert len(hits)==1;t,b=hits[0]
            result.append(t.view(torch.uint8).reshape(-1)[x['address']-b['address']:x['address']-b['address']+x['size']])
        return result
    pv,cv=views(0),views(1)
    for t,v in zip(pv,raw):t.copy_(torch.frombuffer(bytearray(v),dtype=torch.uint8))
    for t,r in zip(pv,records):assert hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()==r['sha256']
    for d in (0,1):torch.cuda.synchronize(d)
    torch.cuda.set_device(0);producer=nixl_agent('hybrid-producer-'+repeat)
    torch.cuda.set_device(1);consumer=nixl_agent('hybrid-consumer-'+repeat)
    pr=producer.register_memory(caches[0]);cr=consumer.register_memory(caches[1])
    consumer.add_remote_agent(producer.get_agent_metadata());producer.add_remote_agent(consumer.get_agent_metadata())
    local=consumer.prep_xfer_dlist('NIXL_INIT_AGENT',np.asarray(local_rows,dtype=np.uint64),mem_type='VRAM')
    remote=consumer.prep_xfer_dlist(producer.name,np.asarray(remote_rows,dtype=np.uint64),mem_type='VRAM')
    contract=dict(operation='READ',logical_bytes=size,selected_regions=78,local_indices=make['local_indices'],remote_indices=make['remote_indices'],projection=projection(lr,original),cache_shapes=[list(t.shape) for t in caches[1]],host=socket.gethostname(),producer_device=0,consumer_device=1,backends=list(consumer.backends),scope='isolated selected native hybrid READ, not live vLLM lifetime/overlap/timing')
    direct=dict(agent=consumer,local=local,remote=remote,local_indices=make['local_indices'],remote_indices=make['remote_indices'],notification=b'aicomm-isolated-hybrid')
    guarded_args=dict(contract=contract,local_rows=local_rows,remote_rows=remote_rows,bases=bases[1],remote_bases=bases[0],**direct)
    rows=[];paths=['direct','guarded_direct','registry']
    for sample in range(22):
        for path in paths[sample%3:]+paths[:sample%3]:
            for t in cv:t.zero_()
            torch.cuda.synchronize(1)
            start=time.perf_counter_ns()
            if path=='direct':state=direct_read(**direct)
            elif path=='guarded_direct':state=guarded(caches[1],**guarded_args)
            else:state=actual_collectives.COLLECTIVES['exact_hybrid_nixl_read'](caches[1],**guarded_args)
            elapsed=(time.perf_counter_ns()-start)/1e6
            hashes=[hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest() for t in cv]
            assert hashes==[r['sha256'] for r in records]
            rows.append(dict(sample=sample,path=path,host_ms=elapsed,state=state,exact_sha256=hashes))
            (output/'records.json').write_text(json.dumps(rows))
    (output/'contract.json').write_text(json.dumps(contract))
    consumer.deregister_memory(cr);producer.deregister_memory(pr)
    (output/'COMPLETE').write_text('COMPLETE\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);p.add_argument('--repeat',required=True);a=p.parse_args();run(a.source,a.output,a.repeat)
