"""Explicit AIComm registry extension for application-supplied exact splits."""
import math


def validate_descriptor(d):
    ranks = d['ranks']
    if ranks != list(range(len(ranks))) or d['rank'] not in ranks:
        raise ValueError('requires ordered WORLD group')
    if d['operation'] != 'all_to_all_single' or d['dtype'] not in ('torch.float32', 'torch.int64'):
        raise ValueError('unsupported operation/dtype')
    expected_size = 4 if d['dtype'] == 'torch.float32' else 8
    if d['element_size'] != expected_size:
        raise ValueError('dtype size mismatch')
    for shape, splits, size in ((d['shape'], d['send'], d['logical_bytes']),
                                (d['output_shape'], d['recv'], d['output_bytes'])):
        if not shape or any(type(x) is not int or x < 0 for x in shape):
            raise ValueError('bad shape')
        if len(splits) != len(ranks) or any(type(x) is not int or x < 0 for x in splits) or sum(splits) != shape[0]:
            raise ValueError('bad exact splits')
        if size != math.prod(shape) * expected_size:
            raise ValueError('bad logical bytes')
    if d['shape'][1:] != d['output_shape'][1:]:
        raise ValueError('tail shape mismatch')
    if type(d['index']) is not int or d['index'] < 0 or d['predecessor'] != (d['index']-1 if d['index'] else None):
        raise ValueError('bad dependency')
    return d


def install_extension(registry):
    @registry.register_collective('application_exact_alltoall', needs_op=False)
    def exact(payload, op=None, group=None, dist=None, log=None, framework='pytorch'):
        if framework != 'pytorch':
            raise ValueError('pytorch only')
        output, tensor, descriptor = payload
        validate_descriptor(descriptor)
        if list(tensor.shape) != descriptor['shape'] or list(output.shape) != descriptor['output_shape'] or str(tensor.dtype) != descriptor['dtype'] or output.dtype != tensor.dtype:
            raise ValueError('tensor descriptor mismatch')
        if dist.get_process_group_ranks(group) != descriptor['ranks'] or dist.get_rank() != descriptor['rank']:
            raise ValueError('rank mapping mismatch')
        dist.all_to_all_single(output, tensor, output_split_sizes=descriptor['recv'], input_split_sizes=descriptor['send'], group=group)
        return output
    return registry.COLLECTIVES['application_exact_alltoall']
