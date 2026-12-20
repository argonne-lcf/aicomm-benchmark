"""No vendor stack needed to exercise control flow and corruption gates."""
import importlib.util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

WORKER = Path(__file__).resolve().parents[1] / 'examples/21_cuda_layer_sweeps/nixl_modes_bench.py'


def load(monkeypatch):
    monkeypatch.syspath_prepend(str(WORKER.parent))
    spec = importlib.util.spec_from_file_location('modes', WORKER)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_modes_offer_same_mpi_progress_controls_as_putget():
    help_text = subprocess.check_output([sys.executable, str(WORKER), '--help'], text=True)
    assert '--rendezvous {file,mpi}' in help_text
    assert '--progress-mode {thread,manual}' in help_text


def test_corrupted_tail_does_not_pass_sampled_prefix(monkeypatch):
    torch = pytest.importorskip('torch')
    m = load(monkeypatch)
    b = torch.full((1048577,), 0xAB, dtype=torch.uint8)
    b[-1] = 0
    ctx = SimpleNamespace(checker=True, torch=torch, args=SimpleNamespace(mem='DRAM'))
    with pytest.raises(RuntimeError, match='byte-exact'):
        m.check_bytes(ctx, b, len(b), {})


def test_batch_invalidates_peer_keys_before_deregister(monkeypatch):
    m = load(monkeypatch)
    events = []
    buf = SimpleNamespace(data_ptr=lambda: 1234)
    monkeypatch.setattr(m, 'make_buf', lambda *a, **k: buf)
    monkeypatch.setattr(m, 'exchange_descs', lambda *a: ('peer', []))
    monkeypatch.setattr(m, 'checkpoint', lambda _, tag: events.append(tag))
    agent = SimpleNamespace(register_memory=lambda b: 1, get_xfer_descs=lambda *a, **k: [],
                            remove_remote_agent=lambda peer: events.append('invalidate'),
                            deregister_memory=lambda reg: events.append('deregister'))
    ctx = SimpleNamespace(agent=agent, torch=SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None)),
                          args=SimpleNamespace(mem='VRAM'), batch_counts=[1], total_bytes=4096,
                          gpu=0, checker=False, is_init=False)
    m.mode_batch(ctx)
    assert 'invalidate' in events
    i, j = events.index('invalidate'), events.index('deregister')
    assert j > i + 1, 'both ranks must invalidate before either deregisters'


def test_introspection_requests_telemetry(monkeypatch):
    m = load(monkeypatch)
    assert m.agent_options('LIBFABRIC', 'manual', 'introspect')['capture_telemetry'] is True
    assert not m.agent_options('LIBFABRIC', 'manual', 'batch').get('capture_telemetry', False)


def test_notification_target_acknowledges_only_real_transfer(monkeypatch):
    m = load(monkeypatch)
    sent = []
    events = iter([{'other': [b'payload']}, {'peer': [b'payload']}, {'peer': [b'ping']}])
    agent = SimpleNamespace(get_new_notifs=lambda: next(events),
                            send_notif=lambda peer, msg: sent.append((peer, msg)))
    # Tara's bindings return a bytes handle but get_new_notifs uses str keys.
    result = m.receive_notifications(agent, b'peer', b'payload', 5)
    assert result['xfer_notif_seen'] and result['ping_notifs'] == 1
    assert sent == [(b'peer', b'ack:payload')]
