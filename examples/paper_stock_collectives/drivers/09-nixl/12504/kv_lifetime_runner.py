import argparse
import hashlib
import json
import socket
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from nixl._api import nixl_agent
from kv_lifetime_registry import Lifetime, LeaseError, registry_read


def run(source, output, repeat):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = json.loads((source/'producer/snapshot-manifest.json').read_text())
    traces = [json.loads(line) for f in (source/'consumer').glob('trace-*.jsonl') for line in f.read_text().splitlines()]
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
        caches[0][r['ordinal']//2][r['block']].copy_(torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(torch.bfloat16).reshape(r['block_shape']))
    for device in (0, 1): torch.cuda.synchronize(device)
    torch.cuda.set_device(0); producer = nixl_agent('lifetime-producer-'+repeat)
    torch.cuda.set_device(1); consumer = nixl_agent('lifetime-consumer-'+repeat)
    pr = producer.register_memory(caches[0]); cr = consumer.register_memory(caches[1])
    consumer.add_remote_agent(producer.get_agent_metadata()); producer.add_remote_agent(consumer.get_agent_metadata())
    remote_rows = np.asarray([[t.data_ptr(), 262144, 0, 262144, 3544] for t in caches[0]], dtype=np.uint64)
    local_rows = np.asarray([[t.data_ptr(), 262144, 1, 262144, 3544] for t in caches[1]], dtype=np.uint64)
    local = consumer.prep_xfer_dlist('NIXL_INIT_AGENT', local_rows, mem_type='VRAM')
    remote = consumer.prep_xfer_dlist(producer.name, remote_rows, mem_type='VRAM')
    contract = dict(operation='READ', dtype='torch.bfloat16', directed_bytes=16777216, selected_blocks=64,
                    local_indices=make['local_indices'], remote_indices=make['remote_indices'],
                    cache_shapes=[list(t.shape) for t in caches[1]])
    calls = []
    for method in ['make_prepped_xfer', 'transfer', 'check_xfer_state', 'release_xfer_handle']:
        original = getattr(consumer, method)
        def wrapped(*args, _original=original, _method=method, **kwargs):
            result = _original(*args, **kwargs)
            calls.append(dict(method=_method, result=str(result), monotonic_ns=time.monotonic_ns()))
            return result
        setattr(consumer, method, wrapped)
    life = Lifetime(producer.name)
    cases = []
    kwargs = dict(tensor=caches[1], lifetime=life, agent=consumer, local=local, remote=remote,
                  local_indices=make['local_indices'], remote_indices=make['remote_indices'], contract=contract)
    def reject(name, fn):
        before = len(calls)
        try: fn()
        except LeaseError as exc:
            assert len(calls) == before
            cases.append(dict(case=name, rejected=True, error=str(exc), transport_calls=0))
        else: raise AssertionError('negative accepted: '+name)
    valid = []
    stale = None
    for cycle in range(3):
        if cycle:
            assert life.state == 'FREE'
            for r in records: caches[0][r['ordinal']//2][r['block']].fill_(cycle+1)
            torch.cuda.synchronize(0)
        expected = []
        for r in records:
            raw = caches[0][r['ordinal']//2][r['block']].view(torch.uint8).cpu().numpy().tobytes()
            expected.append(hashlib.sha256(raw).hexdigest())
            (output/f'producer-{cycle}-{r["ordinal"]}.bin').write_bytes(raw)
        if cycle == 0: assert expected == [r['sha256'] for r in records]
        else: assert all(a != b for a,b in zip(expected, valid[-1]['producer_sha256']))
        ticket = life.issue('request-'+str(cycle), make['local_indices'], 30000000000)
        for name, bad in [('producer',replace(ticket,producer='wrong')),('request',replace(ticket,request='wrong')),
                          ('generation',replace(ticket,generation=ticket.generation+1)),('selection',replace(ticket,indices=(0,)))]:
            reject(name+'-'+str(cycle), lambda bad=bad: registry_read(ticket=bad, **kwargs))
        if stale is not None: reject('stale-after-reuse-'+str(cycle), lambda: registry_read(ticket=stale, **kwargs))
        for r in records: caches[1][r['ordinal']//2][r['block']].zero_()
        torch.cuda.synchronize(1)
        start = len(calls)
        state = registry_read(ticket=ticket, **kwargs)
        assert state == 'DONE' and life.state == 'WAIT_NOTIFICATION'
        reject('early-reuse-'+str(cycle), lambda: life.issue('early', ticket.indices, 1000000000))
        reject('forged-notification-'+str(cycle), lambda: life.consume(consumer.name,b'wrong',consumer.name))
        reject('wrong-sender-'+str(cycle), lambda: life.consume('wrong',ticket.notification(),consumer.name))
        actual = []
        for r in records:
            raw = caches[1][r['ordinal']//2][r['block']].view(torch.uint8).cpu().numpy().tobytes()
            actual.append(hashlib.sha256(raw).hexdigest())
            (output/f'consumer-{cycle}-{r["ordinal"]}.bin').write_bytes(raw)
        assert actual == expected
        deadline = time.monotonic()+10
        notifications = []
        while not notifications and time.monotonic() < deadline:
            notifications = [(sender,msg) for sender,messages in producer.get_new_notifs().items() for msg in messages]
        assert notifications == [(consumer.name,ticket.notification())], repr(notifications)
        sender,msg = notifications[0]
        life.consume(sender,msg,consumer.name)
        reject('duplicate-notification-'+str(cycle), lambda: life.consume(sender,msg,consumer.name))
        valid.append(dict(cycle=cycle,request=ticket.request,generation=ticket.generation,state=state,
            producer_sha256=expected,consumer_sha256=actual,transport=calls[start:],
            sender=sender,notification_hex=msg.hex(),final_state=life.state))
        stale = ticket
    expired = life.issue('expired', make['local_indices'], 100000000)
    time.sleep(0.2)
    reject('real-expiry', lambda: registry_read(ticket=expired, **kwargs))
    life.expire(expired)
    reject('stale-expired', lambda: registry_read(ticket=expired, **kwargs))
    consumer.release_dlist_handle(local); consumer.release_dlist_handle(remote)
    consumer.deregister_memory(cr); producer.deregister_memory(pr)
    result = dict(contract=contract,valid=valid,negative=cases,events=life.events,calls=calls,
                  final_state=life.state,host=socket.gethostname(),torch=torch.__version__,
                  producer=producer.name,consumer=consumer.name,backends=list(consumer.backends),
                  source_snapshot_hashes=[r['sha256'] for r in records],scope='explicit independent AIComm lifecycle controlled same-host GPU READ; not live vLLM lifecycle')
    (output/'evidence.json').write_text(json.dumps(result,indent=2))
    (output/'COMPLETE').write_text('COMPLETE\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',required=True); p.add_argument('--output',required=True); p.add_argument('--repeat',required=True)
    a=p.parse_args(); run(a.source,a.output,a.repeat)
