"""Intrusive exact native selected-block snapshots. Never timing evidence."""
import hashlib
import json
from pathlib import Path


def expand(rows, index):
    assert type(index) is int and index >= 0
    for row in rows:
        assert len(row) in (3, 5)
        count = row[4] if len(row) == 5 else 1
        if index < count:
            return row[0] + index * (row[3] if len(row) == 5 else row[1]), row[1]
        index -= count
    raise AssertionError('selected index outside native preparation')


def save_block(name, tensor, block, output, role, ordinal):
    import torch
    assert tensor.dtype == torch.bfloat16 and tensor.is_contiguous()
    assert 0 <= block < tensor.shape[0]
    # CPU copy synchronizes and is intentionally outside every timing claim.
    raw = tensor[block].contiguous().view(torch.uint8).cpu().numpy().tobytes()
    path = 'snapshot-%s-%03d.bin' % (role, ordinal)
    (Path(output) / path).write_bytes(raw)
    return {'layer': name, 'block': block, 'ordinal': ordinal, 'file': path,
            'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(),
            'dtype': str(tensor.dtype), 'block_shape': list(tensor[block].shape)}


def snapshot_blocks(caches, blocks, output, role):
    assert len(caches) == 32 and len(blocks) == 2 and len(set(blocks)) == 2
    records = []
    for name, tensor in caches.items():
        for block in blocks:
            records.append(save_block(name, tensor, block, output, role, len(records)))
    (Path(output) / 'snapshot-manifest.json').write_text(json.dumps(records, indent=2))
    return records


def snapshot_selected(caches, rows, indices, output, role):
    assert len(caches) == 32 and len(indices) == 64
    records = []
    for index in indices:
        address, size = expand(rows, index)
        matches = []
        for name, tensor in caches.items():
            block_bytes = tensor[0].numel() * tensor.element_size()
            delta = address - tensor.data_ptr()
            if 0 <= delta < tensor.numel() * tensor.element_size() and delta % block_bytes == 0:
                assert size == block_bytes
                matches.append((name, tensor, delta // block_bytes))
        assert len(matches) == 1, 'native selected region not an exact registered block'
        name, tensor, block = matches[0]
        records.append(save_block(name, tensor, block, output, role, len(records)))
    (Path(output) / 'snapshot-manifest.json').write_text(json.dumps(records, indent=2))
    return records


def verify_snapshot_pair(root):
    root = Path(root)
    sets = []
    for role in ('producer', 'consumer'):
        records = json.loads((root / role / 'snapshot-manifest.json').read_text())
        assert len(records) == 64 and len({r['file'] for r in records}) == 64
        assert [r['ordinal'] for r in records] == list(range(64))
        assert len({r['layer'] for r in records}) == 32
        for r in records:
            assert r['dtype'] == 'torch.bfloat16' and r['bytes'] == 262144
            assert Path(r['file']).name == r['file']
            raw = (root / role / r['file']).read_bytes()
            assert len(raw) == r['bytes'] and hashlib.sha256(raw).hexdigest() == r['sha256']
        sets.append(records)
    metadata = json.loads((root / 'producer-metadata.json').read_text())['metadata']
    assert [r['block'] for r in sets[0][:2]] == metadata['remote_block_ids'][0]
    traces = [json.loads(line) for f in (root / 'consumer').glob('trace-*.jsonl') for line in f.read_text().splitlines()]
    snaps = [x for x in traces if x['kind'] == 'snapshot_before_compute']
    assert len(snaps) == 1 and snaps[0]['records'] == sets[1]
    makes = [x for x in traces if x['kind'] == 'make']
    assert len(makes) == 1 and makes[0]['operation'] == 'READ' and len(makes[0]['local_indices']) == 64
    assert snaps[0]['handle'] == makes[0]['handle'] and snaps[0]['pid'] == makes[0]['pid']
    completed = [x for x in traces if x['kind'] == 'complete']
    assert len(completed) == 1 and completed[0]['handle'] == snaps[0]['handle']
    assert completed[0]['monotonic_ns'] > snaps[0]['monotonic_ns'] > makes[0]['monotonic_ns']
    for a, b in zip(*sets):
        assert a['layer'] == b['layer'] and a['block_shape'] == b['block_shape']
        assert a['sha256'] == b['sha256'], 'native cache full-block bytes differ'
        assert (root/'producer'/a['file']).read_bytes() == (root/'consumer'/b['file']).read_bytes()
    return {'exact_full_selected_blocks': 64, 'layer_count': 32,
            'directed_bytes': sum(r['bytes'] for r in sets[0]),
            'consumer_snapshot_boundary': 'first native READ DONE before returning to connector/compute',
            'scope': 'intrusive same-node native production connector exact payload; no AIComm replay or timing'}
