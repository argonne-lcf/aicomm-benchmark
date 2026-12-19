"""Forward-only generic EP adapter. Not DeepEP; full replicas retained for reference."""
import time
import torch
import torch.distributed as dist
from dispatch_plan import make_plan


def distributed_forward(block, hidden_states):
    """Actual uneven all-to-all, owner-only native experts, reverse combine.

    Host routing/split extraction and blocking phase synchronization are deliberate
    scope limits. No backward/autograd support or overlap claim.
    """
    if torch.is_grad_enabled():
        raise RuntimeError('forward-only adapter requires no_grad or inference_mode')
    rank, world = dist.get_rank(), dist.get_world_size()
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    device = x.device
    records = {}

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    sync()
    began = time.perf_counter()
    logits = block.gate(x)
    weights, ids = torch.topk(torch.softmax(logits, dim=1, dtype=torch.float32), block.top_k, dim=-1)
    if block.norm_topk_prob:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    weights = weights.to(x.dtype)
    plan = make_plan(ids.cpu().tolist(), num_experts=block.num_experts, world_size=world)
    token = torch.tensor(plan['token_indices'], dtype=torch.int64, device=device)
    slot = torch.tensor(plan['topk_slots'], dtype=torch.int64, device=device)
    expert = torch.tensor(plan['expert_ids'], dtype=torch.int64, device=device)
    packed = x[token].contiguous()
    packed_weights = weights[token, slot].unsqueeze(1).contiguous()
    send = plan['send_counts']
    send_tensor = torch.tensor(send, dtype=torch.int64, device=device)
    recv_tensor = torch.empty_like(send_tensor)
    dist.all_to_all_single(recv_tensor, send_tensor)
    recv = recv_tensor.cpu().tolist()
    sync()
    records['routing_pack_counts_ms'] = (time.perf_counter() - began) * 1000
    began = time.perf_counter()
    incoming = x.new_empty((sum(recv), x.shape[1]))
    incoming_weights = x.new_empty((sum(recv), 1))
    incoming_experts = torch.empty(sum(recv), dtype=torch.int64, device=device)
    dist.all_to_all_single(incoming, packed, recv, send)
    dist.all_to_all_single(incoming_weights, packed_weights, recv, send)
    dist.all_to_all_single(incoming_experts, expert, recv, send)
    sync()
    records['dispatch_ms'] = (time.perf_counter() - began) * 1000
    began = time.perf_counter()
    owned_begin = rank * block.num_experts // world
    owned_end = (rank + 1) * block.num_experts // world
    if incoming_experts.numel() and not ((incoming_experts >= owned_begin) & (incoming_experts < owned_end)).all().item():
        raise RuntimeError('received assignment for nonowned expert')
    processed = torch.empty_like(incoming)
    for e in range(owned_begin, owned_end):
        mask = incoming_experts == e
        if mask.any().item():
            processed[mask] = block.experts[e](incoming[mask]) * incoming_weights[mask]
    sync()
    records['expert_ms'] = (time.perf_counter() - began) * 1000
    began = time.perf_counter()
    returned = torch.empty_like(packed)
    dist.all_to_all_single(returned, processed, send, recv)
    output = torch.zeros_like(x)
    # Native reference sums contributions in expert order. Preserve that order
    # to avoid changing BF16 accumulation semantics across owner layouts.
    for e in range(block.num_experts):
        mask = expert == e
        output.index_add_(0, token[mask], returned[mask])
    sync()
    records['combine_unpack_ms'] = (time.perf_counter() - began) * 1000
    trace = dict(plan, recv_counts=recv, rank=rank, world_size=world,
                 dispatch_activation_bytes=packed.numel() * packed.element_size(),
                 dispatch_weight_bytes=packed_weights.numel() * packed_weights.element_size(),
                 dispatch_expert_id_bytes=expert.numel() * expert.element_size(),
                 count_exchange_bytes=send_tensor.numel() * send_tensor.element_size(),
                 combine_activation_bytes=returned.numel() * returned.element_size(),
                 remote_dispatch_activation_bytes=(sum(send) - send[rank]) * x.shape[1] * x.element_size(),
                 timings=records, collective_calls=5,
                 bytes_scope='logical sent payload including self; metadata separate; not NIC wire bytes',
                 phase_timing_scope='synchronized rank-local wall; blocking no overlap; counts/packing included')
    return output.reshape_as(hidden_states), trace
