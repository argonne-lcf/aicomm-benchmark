"""Alias-preserving relocation of retained native Qwen3.5 physical storage."""
import hashlib
import json
from pathlib import Path
from hybrid_contract import selected, validate


def load(source):
    source=Path(source)
    xs=[json.loads(l) for f in source.glob('consumer/trace-*.jsonl') for l in f.read_text().splitlines()]
    make,=[x for x in xs if x['kind']=='make']
    assert make['operation']=='READ'
    preps={x['handle']:x['descriptors'] for x in xs if x['kind']=='prep'}
    lr,rr=preps[make['local_side']],preps[make['remote_side']]
    a,b=selected(lr,make['local_indices']),selected(rr,make['remote_indices'])
    size=validate(a,b)
    reg,=[x for x in xs if x['kind']=='register_native_kv']
    backing=[x for x in reg['caches'].values() if x['dtype']=='torch.bfloat16']
    assert len(backing)==6 and len({x['address'] for x in backing})==6
    assert all(x['shape']==[6245,2,576,512] and x['bytes']==7366901760 for x in backing)
    assert [x['address'] for x in backing]==[x[0] for x in lr[:6]]
    records=json.loads((source/'producer/producer-snapshot.json').read_text())
    assert len(records)==78
    raw=[]
    for r,d in zip(records,b):
        assert all(r[k]==d[k] for k in ('row','block','address','size'))
        v=(source/'producer'/r['file']).read_bytes()
        assert len(v)==d['size'] and hashlib.sha256(v).hexdigest()==r['sha256'];raw.append(v)
    # Authenticate all overlapping byte intervals before writing aliased GPU views.
    for i,x in enumerate(b):
        for j,y in enumerate(b[:i]):
            low=max(x['address'],y['address']);high=min(x['address']+x['size'],y['address']+y['size'])
            if low<high: assert raw[i][low-x['address']:high-x['address']]==raw[j][low-y['address']:high-y['address']]
    return make,lr,rr,backing,records,raw,size


def relocate(rows,bases,new_bases,device):
    assert len(bases)==len(new_bases)==6 and len(set(new_bases))==6
    result=[]
    for row in rows:
        hits=[i for i,x in enumerate(bases) if x['address']<=row[0] and row[0]+(row[4]-1)*row[3]+row[1]<=x['address']+x['bytes']]
        assert len(hits)==1,'unbounded or ambiguous descriptor'
        i=hits[0];result.append([new_bases[i]+row[0]-bases[i]['address'],row[1],device,row[3],row[4]])
    return result


def projection(rows,bases):
    return relocate(rows,bases,[1+i*8000000000 for i in range(6)],0)

if __name__=='__main__':
    import sys
    make,lr,rr,base,records,raw,size=load(sys.argv[1])
    remote=[dict(x,address=rr[i][0]) for i,x in enumerate(base)]
    assert projection(lr,base)==projection(rr,remote)
    print(json.dumps(dict(selected_regions=len(records),logical_bytes=size,backings=len(base),overlap_valid=True)))
