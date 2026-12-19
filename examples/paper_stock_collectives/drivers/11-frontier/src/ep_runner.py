"""Reduced random Qwen3MoE native-gate generic EP forward validation."""
import json
from pathlib import Path
import socket
import time
import torch
import torch.distributed as dist
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
import transformers
from moe_pilot import pilot_metadata
from distributed_moe import distributed_forward


class DistributedBlock(torch.nn.Module):
    def __init__(self, native, layer, traces):
        super().__init__()
        self.native = native
        self.layer = layer
        self.traces = traces

    def forward(self, hidden_states):
        output, trace = distributed_forward(self.native, hidden_states)
        trace['layer'] = self.layer
        self.traces.append(trace)
        self.router_logits = self.native.gate(hidden_states.reshape(-1, hidden_states.shape[-1]))
        return output, self.router_logits


def run_model(*, device, output, warmup=2, iterations=5):
    if transformers.__version__ != '4.57.3':
        raise RuntimeError('requires pinned Transformers4.57.3')
    rank, world = dist.get_rank(), dist.get_world_size()
    if world not in (2, 4, 8) or iterations <= 0 or warmup < 0:
        raise ValueError('world=2/4/8 and positive iterations required')
    torch.set_num_threads(1)
    torch.manual_seed(17)
    config = Qwen3MoeConfig(**pilot_metadata(logical_ranks=4)['config'], attn_implementation='eager')
    model = Qwen3MoeForCausalLM(config).to(device=device, dtype=torch.float32).eval()
    # Local request partitions use real token IDs in the reduced vocabulary;
    # random model/token pilot is not pretrained serving ground truth.
    from heldout import token_ids
    ids = torch.tensor([token_ids(rank)], dtype=torch.int64, device=device)
    kwargs = dict(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                  output_router_logits=True, return_dict=True)
    native_routes, traces, handles = {}, [], []
    for layer, decoder in enumerate(model.model.layers):
        def capture(module, args, logits, layer=layer):
            native_routes[layer] = torch.topk(torch.softmax(logits, dim=1, dtype=torch.float32), 2, dim=-1).indices.cpu().tolist()
        handles.append(decoder.mlp.gate.register_forward_hook(capture))

    def sync():
        getattr(torch, torch.device(device).type).synchronize()

    with torch.inference_mode():
        native = model(**kwargs)
        for handle in handles:
            handle.remove()
        reference_logits = native.logits.clone()
        reference_router_logits = [r.clone() for r in native.router_logits]
        for decoder_index, decoder in enumerate(model.model.layers):
            decoder.mlp = DistributedBlock(decoder.mlp, decoder_index, traces)
        actual = model(**kwargs)
        error = (actual.logits - reference_logits).abs().max().item()
        torch.testing.assert_close(actual.logits, reference_logits, atol=2e-5, rtol=2e-4)
        # HF output capture is class-specific and does not recognize wrappers.
        adapter_router_logits = [decoder.mlp.router_logits for decoder in model.model.layers]
        for a, b in zip(adapter_router_logits, reference_router_logits):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)
        correctness_traces = list(traces)
        for trace in correctness_traces:
            recovered = [[None, None] for _ in range(64)]
            for token, slot, expert in zip(trace['token_indices'], trace['topk_slots'], trace['expert_ids']):
                recovered[token][slot] = expert
            if recovered != native_routes[trace['layer']]:
                raise RuntimeError('dispatch routing differs from actual native full-model gate')
        native_blocks = [decoder.mlp.native for decoder in model.model.layers]
        distributed_blocks = [decoder.mlp for decoder in model.model.layers]
        samples = {'native_local_full_model_ms': [], 'distributed_full_model_ms': []}
        measured_traces = []
        # Paired local native vs distributed adapter timing, not a scalable native
        # EP framework reference and not replay fidelity measurements.
        for iteration in range(warmup + iterations):
            for name, blocks in (('native_local_full_model_ms', native_blocks),
                                 ('distributed_full_model_ms', distributed_blocks)):
                for decoder, block in zip(model.model.layers, blocks):
                    decoder.mlp = block
                traces.clear()
                dist.barrier()
                sync()
                began = time.perf_counter()
                model(**kwargs)
                sync()
                elapsed = (time.perf_counter() - began) * 1000
                if iteration >= warmup:
                    samples[name].append(elapsed)
                    if name == 'distributed_full_model_ms':
                        measured_traces.append(list(traces))
    result = {'schema_version': 1, 'rank': rank, 'world_size': world, 'host': socket.gethostname(),
              'device': str(device), 'torch': torch.__version__, 'transformers': transformers.__version__,
              'model': 'reduced_random_init_qwen3_moe', 'seed': 17, 'input_source': 'Zen of Python byte+3, rank-specific 64-byte partition',
              'config': config.to_dict(), 'input_ids': ids.cpu().tolist(),
              'max_abs_logit_error': error, 'native_routing_verified': True,
              'traces': correctness_traces, 'measured_traces': measured_traces,
              'warmup': warmup, 'iterations': iterations, 'timings': samples,
              'limitations': ['Forward-only generic Torch all_to_all_single adapter, not DeepEP/Megatron native EP.',
                              'All expert replicas retained for native correctness baseline; owner-only compute, no EP memory scaling claim.',
                              'Reduced random initialization, authentic text custom byte IDs, not pretrained Qwen or service workload.',
                              'Attention and LM head local; no cache, backward, scheduler, overlap or replay fidelity validated.',
                              'Host split extraction, synchronous phases, logical payload not NIC wire traffic.']}
    if output:
        path = Path(output)
        path.mkdir(parents=True, exist_ok=True)
        temporary = path / f'rank{rank}.json.tmp'
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        temporary.replace(path / f'rank{rank}.json')
    return result


def main():
    import argparse
    import os
    from datetime import timedelta
    from mpi4py import MPI
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    rank, world = comm.Get_rank(), comm.Get_size()
    hosts = comm.allgather(socket.gethostname())
    local_rank = sum(host == hosts[rank] for host in hosts[:rank])
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(local_rank),
                      MASTER_ADDR=hosts[0], MASTER_PORT='29561')
    try:
        if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
            raise RuntimeError('one actual CUDA GPU per rank required')
        torch.cuda.set_device(local_rank)
        dist.init_process_group('nccl', timeout=timedelta(seconds=180))
        result = run_model(device=f'cuda:{local_rank}', output=args.output)
        print('PASS CUDA EP', rank, world, result['max_abs_logit_error'], flush=True)
        dist.destroy_process_group()
    except BaseException:
        import traceback
        traceback.print_exc()
        comm.Abort(1)
        raise


if __name__ == '__main__':
    main()
