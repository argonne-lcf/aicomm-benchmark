"""Project AIComm lifecycle extension. Not a stock vLLM connector."""
import json
import time
from dataclasses import dataclass
from nixl_read_registry import actual_collectives, direct_read


class LeaseError(RuntimeError):
    pass


@dataclass(frozen=True)
class Ticket:
    producer: str
    request: str
    generation: int
    expires_ns: int
    indices: tuple

    def notification(self):
        return json.dumps(dict(producer=self.producer, request=self.request,
                               generation=self.generation), sort_keys=True).encode()


class Lifetime:
    def __init__(self, producer, clock=time.monotonic_ns):
        self.producer = producer
        self.clock = clock
        self.generation = 0
        self.active = None
        self.state = 'FREE'
        self.events = []

    def record(self, kind, **fields):
        self.events.append(dict(kind=kind, monotonic_ns=self.clock(), **fields))

    def issue(self, request, indices, ttl_ns):
        if self.state != 'FREE' or not request or ttl_ns <= 0:
            raise LeaseError('cannot issue')
        self.generation += 1
        self.active = Ticket(self.producer, request, self.generation,
                             self.clock() + ttl_ns, tuple(indices))
        self.state = 'LEASED'
        self.record('issue', request=request, generation=self.generation)
        return self.active

    def validate(self, ticket):
        if ticket.producer != self.producer:
            raise LeaseError('producer identity')
        if ticket != self.active:
            raise LeaseError('request/generation/selection identity')
        if self.state != 'LEASED':
            raise LeaseError('not leased')
        if self.clock() >= ticket.expires_ns:
            raise LeaseError('expired')

    def begin(self, ticket):
        self.validate(ticket)
        self.state = 'IN_FLIGHT'
        self.record('begin', request=ticket.request, generation=ticket.generation)

    def done(self, ticket):
        if ticket != self.active or self.state != 'IN_FLIGHT':
            raise LeaseError('invalid DONE')
        self.state = 'WAIT_NOTIFICATION'
        self.record('done', request=ticket.request, generation=ticket.generation)

    def consume(self, sender, notification, expected_sender):
        if self.state != 'WAIT_NOTIFICATION' or sender != expected_sender:
            raise LeaseError('notification state/sender')
        if notification != self.active.notification():
            raise LeaseError('notification identity')
        self.record('notification', request=self.active.request, generation=self.active.generation,
                    sender=sender, notification_hex=notification.hex())
        self.state = 'FREE'
        self.active = None
        self.record('free')

    def expire(self, ticket):
        if ticket != self.active or self.state != 'LEASED' or self.clock() < ticket.expires_ns:
            raise LeaseError('cannot expire')
        self.record('expire', request=ticket.request, generation=ticket.generation)
        self.state = 'FREE'
        self.active = None


@actual_collectives.register_collective('exact_native_nixl_lifetime_read')
def lifetime_read(tensor, *, lifetime, ticket, agent, local, remote,
                  local_indices, remote_indices, contract):
    if contract['operation'] != 'READ' or contract['dtype'] != 'torch.bfloat16':
        raise LeaseError('operation/dtype')
    if contract['directed_bytes'] != 16777216 or contract['selected_blocks'] != 64:
        raise LeaseError('byte contract')
    if tuple(local_indices) != ticket.indices or tuple(remote_indices) != ticket.indices:
        raise LeaseError('selection')
    if len(tensor) != 32 or len(contract['cache_shapes']) != 32:
        raise LeaseError('layer count')
    for cache, shape in zip(tensor, contract['cache_shapes']):
        if list(cache.shape) != shape or str(cache.dtype) != contract['dtype'] or not cache.is_cuda or not cache.is_contiguous():
            raise LeaseError('cache contract')
    lifetime.begin(ticket)
    try:
        state = direct_read(agent, local, remote, local_indices, remote_indices,
                            ticket.notification())
    except BaseException:
        # Fail closed: no cleanup/reuse after unknown transfer outcome.
        lifetime.state = 'FAILED'
        lifetime.record('failed')
        raise
    lifetime.done(ticket)
    return state


def registry_read(**kwargs):
    return actual_collectives.COLLECTIVES['exact_native_nixl_lifetime_read'](**kwargs)
