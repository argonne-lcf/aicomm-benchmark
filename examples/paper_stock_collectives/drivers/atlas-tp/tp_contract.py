"""Exact native Llama rowwise TP descriptors, fail closed."""
import math

FIELDS=('index','operation','reduction','shape','dtype','logical_bytes','group_ranks','predecessor','wait_seen')

def validate_trace(rows,world,tokens,hidden,layers):
    if len(rows)!=2*layers:
        raise ValueError('expected two native rowwise allreduces per layer')
    for index,row in enumerate(rows):
        expected=dict(index=index,operation='allreduce',reduction='sum',shape=[1,tokens,hidden],dtype='bfloat16',logical_bytes=2*tokens*hidden,group_ranks=list(range(world)),predecessor=index-1 if index else None,wait_seen=True)
        if any(row.get(key)!=expected[key] for key in FIELDS):
            raise ValueError(f'native descriptor/wait mismatch at {index}')
        if not math.isfinite(row['cuda_ms']) or row['cuda_ms']<0:
            raise ValueError('nonfinite communication duration')
    return [{key:row[key] for key in FIELDS} for row in rows]
