"""Distinct two-host native UCX GPU READ prerequisite then authentic-byte registry correctness."""
import argparse
import hashlib
import json
import socket
import time
from pathlib import Path
from mpi4py import MPI
import numpy as np
import torch
from nixl._api import nixl_agent
from nixl_read_registry import direct_read, guarded_direct, actual_collectives


def run(source, output):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    assert comm.Get_size() == 2
    hosts = comm.allgather(socket.gethostname())
    assert len(set(hosts)) == 2, hosts
    output = Path(output) / ('rank-'+str(rank))
    output.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    agent = nixl_agent('crossnode-'+str(rank)+'-'+str(__import__('os').getpid()))
    def prepare(tensors, rows):
        registration = agent.register_memory(tensors)
        metadata = comm.allgather(agent.get_agent_metadata())
        peer = agent.add_remote_agent(metadata[1-rank])
        allrows = comm.allgather(rows.tolist())
        handles = None
        if rank == 1:
            local = agent.prep_xfer_dlist('NIXL_INIT_AGENT', rows, mem_type='VRAM')
            remote = agent.prep_xfer_dlist(peer, np.asarray(allrows[0], dtype=np.uint64), mem_type='VRAM')
            handles = local, remote
        comm.Barrier()
        return registration, handles
    def notify(message):
        deadline = time.monotonic()+30
        notifications = []
        while not notifications and time.monotonic() < deadline:
            notifications = [(sender,msg) for sender,messages in agent.get_new_notifs().items() for msg in messages]
        assert len(notifications) == 1 and notifications[0][1] == message, notifications
        return [(sender,msg.hex()) for sender,msg in notifications]
    probe = torch.arange(65536, device='cuda', dtype=torch.int64).to(torch.uint8) if rank == 0 else torch.zeros(65536,device='cuda',dtype=torch.uint8)
    torch.cuda.synchronize()
    probe_rows = np.asarray([[probe.data_ptr(),65536,0,65536,1]],dtype=np.uint64)
    registration, handles = prepare([probe], probe_rows)
    if rank == 1:
        state = direct_read(agent, *handles, [0], [0], b'crossnode-probe')
        probe_exact = torch.equal(probe, torch.arange(65536,device='cuda',dtype=torch.int64).to(torch.uint8))
        assert state == 'DONE' and probe_exact
        for handle in handles: agent.release_dlist_handle(handle)
        notifications = []
    else:
        notifications = notify(b'crossnode-probe')
        probe_exact = True
    outcomes = comm.allgather(dict(rank=rank,host=hosts[rank],exact=probe_exact,notifications=notifications))
    (output/'probe.json').write_text(json.dumps(outcomes,indent=2))
    agent.deregister_memory(registration)
    source = Path(source)
    records = json.loads((source/'producer/snapshot-manifest.json').read_text())
    traces = [json.loads(line) for f in (source/'consumer').glob('trace-*.jsonl') for line in f.read_text().splitlines()]
    make, = [x for x in traces if x['kind'] == 'make']
    preps = {x['handle']:x for x in traces if x['kind'] == 'prep'}
    lr = preps[make['local_side']]['descriptors']; rr = preps[make['remote_side']]['descriptors']
    assert len(records) == 64 and len(lr) == len(rr) == 32 and make['operation'] == 'READ'
    assert make['local_indices'] == make['remote_indices']
    assert all(row[1:] == [262144,0,262144,3544] for row in lr+rr)
    caches = [torch.zeros((3544,8,64,256),dtype=torch.bfloat16,device='cuda') for _ in lr]
    if rank == 0:
        for record in records:
            raw = (source/'producer'/record['file']).read_bytes()
            assert len(raw) == record['bytes'] and hashlib.sha256(raw).hexdigest() == record['sha256']
            caches[record['ordinal']//2][record['block']].copy_(torch.frombuffer(bytearray(raw),dtype=torch.uint8).view(torch.bfloat16).reshape(record['block_shape']))
    torch.cuda.synchronize()
    rows = np.asarray([[tensor.data_ptr(),262144,0,262144,3544] for tensor in caches],dtype=np.uint64)
    registration, handles = prepare(caches,rows)
    contract = dict(operation='READ',dtype='torch.bfloat16',directed_bytes=16777216,selected_blocks=64,
                    local_indices=make['local_indices'],remote_indices=make['remote_indices'],cache_shapes=[list(t.shape) for t in caches])
    samples = []
    paths = ['direct', 'guarded', 'aicomm']
    for sample in range(22):
        for offset in range(3):
            path = paths[(sample+offset)%3]
            message = ('crossnode-timing-'+str(sample)+'-'+path).encode()
            if rank == 1:
                for cache in caches: cache.zero_()
                torch.cuda.synchronize()
            comm.Barrier()
            if rank == 1:
                started = time.perf_counter_ns()
                if path == 'direct':
                    state = direct_read(agent, *handles, make['local_indices'], make['remote_indices'], message)
                else:
                    fn = guarded_direct if path == 'guarded' else actual_collectives.COLLECTIVES['exact_native_nixl_read']
                    state = fn(caches, agent=agent, local=handles[0], remote=handles[1], local_indices=make['local_indices'], remote_indices=make['remote_indices'], notification=message, contract=contract)
                elapsed_ns = time.perf_counter_ns()-started
                assert state == 'DONE'
                sample_snapshots = []
                for record in records:
                    raw = caches[record['ordinal']//2][record['block']].view(torch.uint8).cpu().numpy().tobytes()
                    digest = hashlib.sha256(raw).hexdigest()
                    assert digest == record['sha256']
                    sample_snapshots.append(digest)
                result = dict(sample=sample,path=path,measured=sample >= 2,elapsed_ns=elapsed_ns,state=state,hashes=sample_snapshots)
            else:
                result = dict(sample=sample,path=path,notifications=notify(message))
            samples.append(comm.allgather(result))
    if rank == 1:
        for handle in handles: agent.release_dlist_handle(handle)
        notifications = []
        state = 'DONE'
    else:
        notifications = samples[-1][0]['notifications']
        state = 'NOTIFIED'
    (output/'samples.json').write_text(json.dumps(samples,indent=2))
    snapshots = []
    for record in records:
        raw = caches[record['ordinal']//2][record['block']].view(torch.uint8).cpu().numpy().tobytes()
        digest = hashlib.sha256(raw).hexdigest()
        assert digest == record['sha256']
        name = 'block-'+str(record['ordinal'])+'.bin'
        (output/name).write_bytes(raw)
        snapshots.append(dict(ordinal=record['ordinal'],bytes=len(raw),sha256=digest,file=name))
    results = comm.allgather(dict(rank=rank,host=hosts[rank],state=state,notifications=notifications,snapshots=snapshots))
    agent.deregister_memory(registration)
    (output/'evidence.json').write_text(json.dumps(dict(results=results,contract=contract,backends=list(agent.backends),torch=torch.__version__,
        scope='two-host native UCX GPU READ selected-byte registry correctness; isolated host make-through-DONE-and-release timing; not NCCL/CXI/RDMA proof, live model/lifetime, overlap or topology generalization'),indent=2))
    (output/'COMPLETE').write_text('COMPLETE\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--source',required=True); parser.add_argument('--output',required=True)
    args = parser.parse_args()
    try: run(args.source,args.output)
    except BaseException:
        __import__('traceback').print_exc()
        MPI.COMM_WORLD.Abort(1)
