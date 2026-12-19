import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from nixl._api import nixl_agent
from nixl_read_registry import direct_read, guarded_direct, actual_collectives
COLLECTIVES = actual_collectives.COLLECTIVES


def run(source, output, repeat):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = json.loads((source/'producer/snapshot-manifest.json').read_text())
    traces = [json.loads(l) for f in (source/'consumer').glob('trace-*.jsonl') for l in f.read_text().splitlines()]
    make, = [x for x in traces if x['kind'] == 'make']
    preps = {x['handle']: x for x in traces if x['kind'] == 'prep'}
    lr = preps[make['local_side']]['descriptors']; rr = preps[make['remote_side']]['descriptors']
    assert make['operation'] == 'READ' and len(records) == 64 and len(lr) == len(rr) == 32
    assert make['local_indices'] == make['remote_indices']
    assert all(row[1:] == [262144, 0, 262144, 3544] for row in lr+rr)
    caches = []
    for device in (0, 1):
        with torch.cuda.device(device):
            caches.append([torch.zeros((3544, 8, 64, 256), dtype=torch.bfloat16, device=device) for _ in lr])
    for r in records:
        raw = (source/'producer'/r['file']).read_bytes()
        assert len(raw) == r['bytes'] and hashlib.sha256(raw).hexdigest() == r['sha256']
        value = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(torch.bfloat16).reshape(r['block_shape'])
        caches[0][r['ordinal']//2][r['block']].copy_(value)
    for d in (0, 1): torch.cuda.synchronize(d)
    torch.cuda.set_device(0); producer = nixl_agent('aicomm-kv-producer-'+repeat)
    torch.cuda.set_device(1); consumer = nixl_agent('aicomm-kv-consumer-'+repeat)
    pr = producer.register_memory(caches[0]); cr = consumer.register_memory(caches[1])
    consumer.add_remote_agent(producer.get_agent_metadata()); producer.add_remote_agent(consumer.get_agent_metadata())
    remote_rows = np.asarray([[t.data_ptr(), 262144, 0, 262144, 3544] for t in caches[0]], dtype=np.uint64)
    local_rows = np.asarray([[t.data_ptr(), 262144, 1, 262144, 3544] for t in caches[1]], dtype=np.uint64)
    local = consumer.prep_xfer_dlist('NIXL_INIT_AGENT', local_rows, mem_type='VRAM')
    remote = consumer.prep_xfer_dlist(producer.name, remote_rows, mem_type='VRAM')
    contract = dict(operation='READ', dtype='torch.bfloat16', directed_bytes=16777216, selected_blocks=64,
                    local_indices=make['local_indices'], remote_indices=make['remote_indices'],
                    cache_shapes=[list(t.shape) for t in caches[1]])
    kwargs = dict(agent=consumer, local=local, remote=remote, local_indices=make['local_indices'],
                  remote_indices=make['remote_indices'], notification=b'aicomm-exact-kv')
    rows = []
    paths = ['direct', 'guarded_direct', 'registry']
    for sample in range(22):
        for path in paths[sample%3:]+paths[:sample%3]:
            for r in records: caches[1][r['ordinal']//2][r['block']].zero_()
            torch.cuda.synchronize(1)
            start = time.perf_counter_ns()
            if path == 'direct': state = direct_read(**kwargs)
            elif path == 'guarded_direct': state = guarded_direct(caches[1], contract=contract, **kwargs)
            else: state = COLLECTIVES['exact_native_nixl_read'](caches[1], contract=contract, **kwargs)
            elapsed = (time.perf_counter_ns()-start)/1e6
            # Independent exact bytes after DONE, outside host timing.
            hashes=[]
            for r in records:
                raw=caches[1][r['ordinal']//2][r['block']].view(torch.uint8).cpu().numpy().tobytes()
                h=hashlib.sha256(raw).hexdigest(); assert h == r['sha256']; hashes.append(h)
            rows.append(dict(sample=sample, path=path, host_ms=elapsed, state=state, exact_sha256=hashes))
            (output/'records.json').write_text(json.dumps(rows))
    (output/'contract.json').write_text(json.dumps(dict(contract, producer_device=0,consumer_device=1,
        host=__import__('socket').gethostname(), torch=torch.__version__, backends=list(consumer.backends),
        scope='matched isolated native NIXL READ and explicit actual AIComm registry extension; no native overlap latency')))
    consumer.deregister_memory(cr); producer.deregister_memory(pr)
    (output/'COMPLETE').write_text('COMPLETE\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',required=True); p.add_argument('--output',required=True); p.add_argument('--repeat',required=True)
    a=p.parse_args(); run(a.source,a.output,a.repeat)
