"""Explicit actual-registry alias-aware native READ control, not stock KV connector."""
from nixl_read_registry import direct_read,actual_collectives
from hybrid_contract import selected,validate
from hybrid_read_layout import projection

@actual_collectives.register_collective('exact_hybrid_nixl_read')
def registry(caches, *, contract, local_rows, remote_rows, bases, remote_bases, agent,local,remote,local_indices,remote_indices,notification):
    assert contract['operation']=='READ' and contract['logical_bytes']==26615808
    assert list(local_indices)==contract['local_indices'] and list(remote_indices)==contract['remote_indices']
    assert validate(selected(local_rows,local_indices),selected(remote_rows,remote_indices))==contract['logical_bytes']
    assert projection(local_rows,bases)==contract['projection'] and projection(remote_rows,remote_bases)==contract['projection']
    assert len(caches)==6
    for t,b in zip(caches,bases):
        assert t.is_cuda and t.is_contiguous() and str(t.dtype)=='torch.bfloat16'
        assert list(t.shape)==[6245,2,576,512] and t.data_ptr()==b['address'] and t.numel()*t.element_size()==b['bytes']
    return direct_read(agent,local,remote,local_indices,remote_indices,notification)

def guarded(caches,**kwargs):return registry(caches,**kwargs)
