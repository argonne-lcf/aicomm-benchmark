"""Stable assignment packing; logical payload accounting, not NIC wire bytes."""


def validate_exchange(traces):
    world = len(traces)
    ordered = sorted(traces, key=lambda t: t['rank'])
    if [t['rank'] for t in ordered] != list(range(world)) or not world:
        raise ValueError('exactly one trace per rank required')
    for trace in ordered:
        if (len(trace['send_counts']) != world or len(trace['recv_counts']) != world or
                any(type(c) is not int or c < 0 for c in trace['send_counts'] + trace['recv_counts']) or
                sum(trace['send_counts']) != trace['assignment_count']):
            raise ValueError('invalid split counts or assignment conservation')
    for source in range(world):
        for destination in range(world):
            if ordered[source]['send_counts'][destination] != ordered[destination]['recv_counts'][source]:
                raise ValueError('send/receive split matrix mismatch')
    return {'assignment_count': sum(t['assignment_count'] for t in ordered),
            'send_matrix': [t['send_counts'] for t in ordered],
            'recv_matrix': [t['recv_counts'] for t in ordered]}


def make_plan(ids, *, num_experts, world_size):
    if (type(num_experts) is not int or type(world_size) is not int or
            num_experts <= 0 or world_size <= 0 or num_experts % world_size):
        raise ValueError('positive integral expert count divisible by world size required')
    top_k = len(ids[0]) if ids else 0
    for experts in ids:
        if (not top_k or len(experts) != top_k or len(set(experts)) != top_k or
                any(type(e) is not int or not 0 <= e < num_experts for e in experts)):
            raise ValueError('distinct valid expert IDs and fixed positive top-k required')
    buckets = [[] for _ in range(world_size)]
    for token, experts in enumerate(ids):
        for slot, expert in enumerate(experts):
            buckets[expert * world_size // num_experts].append((token, slot, expert))
    packed = [item for bucket in buckets for item in bucket]
    return {'send_counts': [len(bucket) for bucket in buckets],
            'token_indices': [item[0] for item in packed],
            'topk_slots': [item[1] for item in packed],
            'expert_ids': [item[2] for item in packed],
            'assignment_count': len(packed)}
