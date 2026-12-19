"""Dependency-free contracts for the reduced, random-initialized HF pilot."""


def profile():
    return {
        'label': 'reduced_random_initialized_llama_architecture',
        'full_8b_training': False,
        'llama_config': dict(num_hidden_layers=2, hidden_size=256,
            intermediate_size=512, num_attention_heads=4, num_key_value_heads=4,
            vocab_size=1024, max_position_embeddings=128, use_cache=False),
        'sequence_length': 128, 'batch_size_per_rank': 1,
        'warmup': 2, 'timed': 5,
    }


def launch_environment(rank, world_size, hosts, port):
    if world_size < 1 or not 0 <= rank < world_size or len(hosts) != world_size:
        raise ValueError('invalid MPI rank/world/hosts')
    if not hosts[0] or not 0 < port < 65536:
        raise ValueError('invalid TCPStore address/port')
    return dict(RANK=str(rank), WORLD_SIZE=str(world_size), LOCAL_RANK=str(rank % 4),
        MASTER_ADDR=hosts[0], MASTER_PORT=str(port), NCCL_RUNTIME_CONNECT='0')


def signature(row):
    return (row['bucket_index'], tuple(row['shape']), row['numel'], row['dtype'],
            row['backend'], tuple(row['group_ranks']), row['reduction'])


def validate_result(r):
    import math
    from collections import Counter
    p = profile()
    if (r['schema_version'] != 1 or r['profile'] != p or
            r['end_to_end_fidelity'] is not False or
            r['native_scope'] != 'instrumented_ddp_training_with_overlap' or
            r['replay_scope'] != 'isolated_collective_replay_no_compute'):
        raise ValueError('wrong profile/schema/scope')
    if not 0 <= r['rank'] < r['world_size']:
        raise ValueError('invalid rank')
    n = p['warmup'] + p['timed']
    steps = r['native_steps']
    if len(steps) != n or [s['step'] for s in steps] != list(range(n)):
        raise ValueError('native steps incomplete')
    for s in steps:
        if s['warmup'] != (s['step'] < p['warmup']):
            raise ValueError('wrong warmup')
        if not math.isfinite(s['loss']) or not math.isfinite(s['wall_ms']) or s['wall_ms'] < 0:
            raise ValueError('invalid native measurement')
    for row in r['native_trace'] + r['replay_trace']:
        if (not row['shape'] or any(type(x) is not int or x <= 0 for x in row['shape']) or
                math.prod(row['shape']) != row['numel'] or row['dtype'] != 'float32' or
                row['backend'] != 'nccl' or row['reduction'] != 'sum' or
                row['group_ranks'] != list(range(r['world_size'])) or
                not math.isfinite(row['cuda_ms']) or row['cuda_ms'] < 0):
            raise ValueError('invalid bucket descriptor or event timing')
    trace = r['native_trace']
    if not trace or any(not 0 <= row['step'] < n for row in trace):
        raise ValueError('invalid native trace steps')
    templates = Counter(signature(row) for row in trace if row['step'] == p['warmup'])
    if not templates or any(count != 1 for count in templates.values()):
        raise ValueError('missing/duplicate native buckets')
    for step in range(n):
        rows = [row for row in trace if row['step'] == step]
        if not rows or len({row['bucket_index'] for row in rows}) != len(rows):
            raise ValueError('missing/duplicate step buckets')
        if step >= p['warmup'] and Counter(map(signature, rows)) != templates:
            raise ValueError('timed bucket layout changed')
    replay = r['replay_trace']
    if any(not 0 <= row['repeat'] < n or row['warmup'] != (row['repeat'] < p['warmup']) for row in replay):
        raise ValueError('invalid replay repetition')
    for repeat in range(n):
        if Counter(signature(row) for row in replay if row['repeat'] == repeat) != templates:
            raise ValueError('replay bucket mismatch or incomplete repetitions')


def compare_result(r):
    import statistics
    validate_result(r)
    warmup = profile()['warmup']
    native = [row for row in r['native_trace'] if row['step'] >= warmup]
    replay = [row for row in r['replay_trace'] if not row['warmup']]
    buckets = []
    for key in sorted(set(map(signature, native))):
        a = [x['cuda_ms'] for x in native if signature(x) == key]
        b = [x['cuda_ms'] for x in replay if signature(x) == key]
        am, bm = statistics.median(a), statistics.median(b)
        buckets.append(dict(bucket_index=key[0], shape=list(key[1]), numel=key[2], dtype=key[3],
            backend=key[4], group_ranks=list(key[5]), reduction=key[6],
            native_samples=len(a), replay_samples=len(b), native_cuda_median_ms=am,
            replay_cuda_median_ms=bm, replay_over_native_cuda_ratio=bm/am if am else None))
    return dict(rank=r['rank'], profile=r['profile']['label'], end_to_end_fidelity=False,
        interpretation='Isolated replay versus instrumented native-overlap event intervals; not end-to-end fidelity.',
        native_step_wall_median_ms=statistics.median(s['wall_ms'] for s in r['native_steps'] if not s['warmup']),
        buckets=buckets)

