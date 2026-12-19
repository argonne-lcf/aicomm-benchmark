"""Reduced random-init native Qwen3MoE routing pilot; not expert parallel."""


def pilot_metadata(*, logical_ranks):
    if logical_ranks not in (4, 8):
        raise ValueError('logical_ranks must be four or eight')
    return {
        'architecture_label': 'reduced_random_init_qwen3_moe',
        'model_class': 'Qwen3MoeForCausalLM',
        'initialization': 'random_no_pretrained_weights',
        'execution': 'native_single_gpu_all_experts_local',
        'expert_parallel_executed': False,
        'expert_parallel_fidelity_claim': False,
        'all_to_all_executed': False,
        'measured_network_dispatch_bytes': 0,
        'logical_ranks': logical_ranks,
        'sequence_length': 64,
        'dispatch_bytes_semantics': 'hypothetical activation payload per expert assignment; not measured network traffic; excludes metadata, padding, combine and protocol overhead',
        'config': {'num_hidden_layers': 2, 'hidden_size': 128,
                   'intermediate_size': 256, 'moe_intermediate_size': 256,
                   'num_experts': 8, 'num_experts_per_tok': 2,
                   'num_attention_heads': 4, 'num_key_value_heads': 2,
                   'head_dim': 32, 'vocab_size': 1024,
                   'max_position_embeddings': 64, 'decoder_sparse_step': 1,
                   'mlp_only_layers': [], 'use_cache': False,
                   'attention_dropout': 0.0, 'output_router_logits': True,
                   'pad_token_id': 0, 'bos_token_id': 1, 'eos_token_id': 2}
    }


def summarize_routing(topk_ids_by_layer, *, num_experts, top_k, logical_ranks,
                      hidden_size, element_size_bytes):
    if (logical_ranks not in (4, 8) or num_experts != 8 or
            not 0 < top_k <= num_experts or hidden_size <= 0 or element_size_bytes <= 0):
        raise ValueError('requires eight experts, four/eight logical owners and positive dimensions')
    for tokens in topk_ids_by_layer:
        for ids in tokens:
            if (len(ids) != top_k or any(type(e) is not int or not 0 <= e < num_experts for e in ids)
                    or len(set(ids)) != top_k):
                raise ValueError('each token must have top_k distinct valid integer expert IDs')
    owners = [expert * logical_ranks // num_experts for expert in range(num_experts)]
    layers = []
    for index, tokens in enumerate(topk_ids_by_layer):
        counts = [0] * num_experts
        for ids in tokens:
            for expert in ids:
                counts[expert] += 1
        owner_counts = [0] * logical_ranks
        for expert, count in enumerate(counts):
            owner_counts[owners[expert]] += count
        assignments = sum(counts)
        layers.append({'layer_index': index, 'token_count': len(tokens),
                       'topk_expert_ids': tokens, 'expert_assignment_counts': counts,
                       'logical_owner_assignment_counts': owner_counts,
                       'assignment_count': assignments,
                       'dispatch_activation_payload_bytes': assignments * hidden_size * element_size_bytes})
    return {'expert_to_logical_owner': owners, 'layers': layers,
            'total_assignment_count': sum(x['assignment_count'] for x in layers),
            'total_dispatch_activation_payload_bytes': sum(x['dispatch_activation_payload_bytes'] for x in layers)}


def run_pilot(*, output, logical_ranks=4, warmup=3, iterations=10, seed=17, dtype='float32'):
    """Run real CUDA forwards. Routing probe is separate from timed forwards."""
    import json
    import os
    from pathlib import Path
    import platform
    import statistics
    import time

    metadata = pilot_metadata(logical_ranks=logical_ranks)
    if warmup < 0 or iterations <= 0 or dtype not in ('float32', 'float16', 'bfloat16'):
        raise ValueError('invalid warmup, iterations or dtype')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        raise RuntimeError('single-GPU pilot must not be launched with multiple distributed ranks')
    import torch
    import transformers
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    if transformers.__version__ != '4.57.3':
        raise RuntimeError('requires transformers==4.57.3; no automatic install performed')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required; no fabricated or CPU timing fallback')
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_device(0)
    config = Qwen3MoeConfig(**metadata['config'], attn_implementation='eager')
    model = Qwen3MoeForCausalLM(config).to(device='cuda:0', dtype=getattr(torch, dtype)).eval()
    if any(p.device != torch.device('cuda:0') for p in model.parameters()):
        raise RuntimeError('all native experts must be local on CUDA device zero')
    input_ids = torch.randint(3, config.vocab_size, (1, 64), device='cuda:0')
    kwargs = dict(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                  use_cache=False, output_router_logits=True, return_dict=True)
    cuda_ms, wall_ms = [], []
    with torch.inference_mode():
        for _ in range(warmup):
            model(**kwargs)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(iterations):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            began = time.perf_counter()
            start.record()
            result = model(**kwargs)
            end.record()
            end.synchronize()
            wall_ms.append((time.perf_counter() - began) * 1000)
            cuda_ms.append(start.elapsed_time(end))
            del result
        peak_bytes = torch.cuda.max_memory_allocated()
        # Match the exact native gate rule: float32 softmax THEN topk on CUDA.
        # Do not topk raw logits or CPU logits: ties/rounding could differ.
        gate_ids = {}
        handles = []
        for index, layer in enumerate(model.model.layers):
            def capture(module, args, logits, index=index):
                gate_ids[index] = torch.topk(torch.softmax(logits, dim=1, dtype=torch.float32),
                                            config.num_experts_per_tok, dim=-1).indices
            handles.append(layer.mlp.gate.register_forward_hook(capture))
        try:
            probe = model(**kwargs)
        finally:
            for handle in handles:
                handle.remove()
        if probe.router_logits is None or len(probe.router_logits) != 2:
            raise RuntimeError('real model did not return two router logit tensors')
        ids_by_layer = []
        for index, logits in enumerate(probe.router_logits):
            if tuple(logits.shape) != (64, 8) or not torch.isfinite(logits).all().item():
                raise RuntimeError('invalid router logits')
            ids = torch.topk(torch.softmax(logits, dim=1, dtype=torch.float32), 2, dim=-1).indices
            if not torch.equal(ids, gate_ids[index]):
                raise RuntimeError('returned router logits disagree with native gate routing')
            ids_by_layer.append(ids.cpu().tolist())
        if tuple(probe.logits.shape) != (1, 64, 1024) or not torch.isfinite(probe.logits).all().item():
            raise RuntimeError('invalid causal LM forward output')
    routing = summarize_routing(ids_by_layer, num_experts=8, top_k=2,
                                logical_ranks=logical_ranks, hidden_size=128,
                                element_size_bytes=next(model.parameters()).element_size())
    for layer in routing['layers']:
        layer['verified_against_native_gate_topk'] = True
        counts = layer['logical_owner_assignment_counts']
        mean_count = sum(counts) / len(counts)
        layer['logical_owner_max_to_mean_assignment_ratio'] = max(counts) / mean_count
        layer['logical_owner_activation_payload_bytes'] = [c * 128 * next(model.parameters()).element_size()
                                                          for c in counts]
        layer['logical_owner_assignment_counts_are_uneven'] = len(set(counts)) > 1
    profile = dict(metadata, schema_version=1, seed=seed, dtype=dtype, batch_size=1,
                   routing=routing, input_ids=input_ids.cpu().tolist(),
                   routing_sample='one untimed probe of the same fixed input after timing',
                   parameter_count=sum(p.numel() for p in model.parameters()),
                   versions={'torch': torch.__version__, 'transformers': transformers.__version__,
                             'cuda': torch.version.cuda, 'python': platform.python_version()},
                   device={'index': 0, 'name': torch.cuda.get_device_name(0),
                           'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                           'peak_timed_allocated_bytes': peak_bytes},
                   timings={'warmup_iterations': warmup, 'measured_iterations': iterations,
                            'cuda_forward_ms': cuda_ms, 'cuda_forward_mean_ms': statistics.mean(cuda_ms),
                            'cuda_forward_median_ms': statistics.median(cuda_ms),
                            'synchronized_wall_forward_ms': wall_ms,
                            'scope': 'native full causal LM forward including output_router_logits and auxiliary router loss; no hook or CPU routing extraction in timed region'})
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    temporary = destination / 'profile.json.tmp'
    temporary.write_text(json.dumps(profile, indent=2, allow_nan=False) + '\n')
    temporary.replace(destination / 'profile.json')
    return profile


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='directory receiving profile.json')
    parser.add_argument('--logical-ranks', type=int, choices=(4, 8), default=4)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--iterations', type=int, default=10)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--dtype', choices=('float32', 'float16', 'bfloat16'), default='float32')
    args = parser.parse_args()
    try:
        profile = run_pilot(output=args.output, logical_ranks=args.logical_ranks,
                            warmup=args.warmup, iterations=args.iterations, seed=args.seed, dtype=args.dtype)
    except (ImportError, RuntimeError, ValueError) as error:
        parser.exit(1, f'pilot failed: {error}\n')
    print(json.dumps({'profile': str(args.output) + '/profile.json',
                      'architecture_label': profile['architecture_label'],
                      'cuda_forward_mean_ms': profile['timings']['cuda_forward_mean_ms'],
                      'expert_parallel_executed': False}))


if __name__ == '__main__':
    main()

