"""Diagnostic direct-native guard, equivalent to the published registry guard."""
from exact_replay import validate_descriptor


def validate_payload_metadata(descriptor, shape, output_shape, dtype, output_dtype, ranks, rank):
    validate_descriptor(descriptor)
    if shape != descriptor['shape'] or output_shape != descriptor['output_shape'] or dtype != descriptor['dtype'] or output_dtype != dtype:
        raise ValueError('tensor descriptor mismatch')
    if ranks != descriptor['ranks'] or rank != descriptor['rank']:
        raise ValueError('rank mapping mismatch')
    return descriptor


def guarded_direct(output, tensor, descriptor, group, dist):
    validate_payload_metadata(descriptor, list(tensor.shape), list(output.shape), str(tensor.dtype), str(output.dtype), dist.get_process_group_ranks(group), dist.get_rank())
    dist.all_to_all_single(output, tensor, output_split_sizes=descriptor['recv'], input_split_sizes=descriptor['send'], group=group)
    return output
