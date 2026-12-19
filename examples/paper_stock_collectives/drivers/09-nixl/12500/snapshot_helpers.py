"""Intrusive exact physical selected regions; native aliases counted only by selected READ descriptors."""
import hashlib
import json
from pathlib import Path
from hybrid_contract import selected

def snapshot_selected(caches,rows,indices,root,role):
    import torch
    tensors={t.data_ptr():t for t in caches.values() if t.is_contiguous()}
    assert len(tensors)==6, 'six physical contiguous attention views required'
    records=[]
    for i,x in enumerate(selected(rows,indices)):
        matches=[t for base,t in tensors.items() if base<=x['address'] and x['address']+x['size']<=base+t.numel()*t.element_size()]
        assert len(matches)==1, 'selected region outside unique physical storage'
        t=matches[0]; offset=x['address']-t.data_ptr()
        raw=t.view(torch.uint8).reshape(-1)[offset:offset+x['size']].cpu().numpy().tobytes()
        assert len(raw)==x['size']
        name=f'{role}-{i:03d}.bin'; (Path(root)/name).write_bytes(raw)
        records.append(dict(x,file=name,sha256=hashlib.sha256(raw).hexdigest()))
    (Path(root)/f'{role}-snapshot.json').write_text(json.dumps(records,indent=2))
    return records

def snapshot_producer(caches,prepared,groups,root):
    assert len(groups)==4 and [len(g) for g in groups]==[1,1,1,1]
    candidates=[rows for rows in prepared.values() if len(rows)==30]
    assert len(candidates)==1
    rows=candidates[0]; counts=[r[4] for r in rows]
    starts=[]; total=0
    for n in counts: starts.append(total); total+=n
    indices=[starts[r]+groups[g][0] for g in range(3) for r in range(6,30)]
    indices += [starts[r]+groups[3][0] for r in range(6)]
    return snapshot_selected(caches,rows,indices,root,'producer')
