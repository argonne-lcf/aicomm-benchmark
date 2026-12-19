"""Read-only hybrid native cache tensor metadata; never snapshot timing."""
def describe(value):
    if isinstance(value, dict):
        return {k: describe(v) for k,v in value.items()}
    if isinstance(value, (list, tuple)):
        return [describe(v) for v in value]
    if hasattr(value, 'data_ptr'):
        return {'shape':list(value.shape), 'stride':list(value.stride()),
                'dtype':str(value.dtype), 'device':str(value.device),
                'address':value.data_ptr(), 'bytes':value.numel()*value.element_size()}
    if value is None or isinstance(value,(str,int,float,bool)):
        return value
    raise TypeError('unsupported native cache metadata type: '+str(type(value)))
