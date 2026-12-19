"""Exact communication descriptors; timing is not part of structural equality."""
import math

FIELDS = ('operation', 'bucket_index', 'shape', 'numel', 'dtype', 'logical_bytes',
          'parameter_shapes', 'group_ranks', 'backend', 'reduction',
          'ddp_post_reduce_scale', 'predecessor')
SIZES = {'float32': 4, 'bfloat16': 2, 'float16': 2}


def descriptor(bucket_index, shape, dtype, parameter_shapes, group_ranks, backend):
    n = math.prod(shape)
    return dict(operation='allreduce', bucket_index=bucket_index, shape=list(shape),
        numel=n, dtype=dtype, logical_bytes=n*SIZES[dtype],
        parameter_shapes=[list(s) for s in parameter_shapes], group_ranks=list(group_ranks),
        backend=backend, reduction='sum', ddp_post_reduce_scale=1/len(group_ranks),
        predecessor=None)


def validate_rows(rows, templates, world):
    if not rows or len(rows) != len(templates):
        raise ValueError('missing descriptors')
    for row, template in zip(rows, templates):
        if any(row.get(k) != template.get(k) for k in FIELDS):
            raise ValueError('ordered descriptor mismatch')
        if (row['operation'] != 'allreduce' or row['backend'] != 'nccl' or
                row['reduction'] != 'sum' or row['group_ranks'] != list(range(world)) or
                row['ddp_post_reduce_scale'] != 1/world or
                not row['shape'] or any(type(x) is not int or x <= 0 for x in row['shape']) or
                row['numel'] != math.prod(row['shape']) or
                row['logical_bytes'] != row['numel']*SIZES[row['dtype']] or
                sum(math.prod(s) for s in row['parameter_shapes']) != row['numel']):
            raise ValueError('invalid descriptor')
