"""Exact pretrained Llama KV one-way handoff descriptors (generic adapter)."""

def validate_layout(rows,rank,context):
    if rank not in (0,1) or context not in (128,512) or len(rows)!=64:
        raise ValueError('wrong KV rank/context/count')
    total=0
    for i,row in enumerate(rows):
        expected=dict(index=i,layer=i//2,kind='key' if i%2==0 else 'value',operation='send' if rank==0 else 'recv',src=0,dst=1,group_ranks=[0,1],shape=[1,8,context,128],dtype='bfloat16',logical_bytes=1*8*context*128*2,predecessor=i-1 if i else None)
        if any(row.get(k)!=v for k,v in expected.items()):raise ValueError(f'KV descriptor mismatch at {i}')
        total+=row['logical_bytes']
    return total
