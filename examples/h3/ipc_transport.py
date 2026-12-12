"""Experimental same-host CUDA IPC pull exchange with explicit host barriers.

Preserves packet bytes. CPU barriers ensure readiness and prevent source reuse;
this is a diagnostic alternative to NCCL, not an overlap-capable collective.
Uses PyTorch's pinned-version CUDA tensor sharing helpers. All devices must be
visible in the same order to every rank. Up to six shape caches are retained;
call close_all collectively before destroying the default process group.
"""

from collections import OrderedDict

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import reduce_tensor


class PullExchange:
    def __init__(self, packet, group=None, events=False):
        self.group = group
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        if group is not None or self.world != dist.get_world_size():
            raise ValueError("IPC experiment currently supports only the default same-host group")
        self.cpu = dist.new_group(backend="gloo")
        hosts = [None] * self.world
        import socket

        dist.all_gather_object(hosts, socket.gethostname(), group=self.cpu)
        if len(set(hosts)) != 1:
            raise ValueError("CUDA IPC exchange requires a single host")
        self.local = torch.empty_like(packet)
        metadata = [None] * self.world
        # Each receiver needs a distinct IPC reference counter. Broadcasting
        # one reduce_tensor result to several receivers over-releases it.
        exports = [None if i == self.rank else reduce_tensor(self.local) for i in range(self.world)]
        dist.all_gather_object(metadata, exports, group=self.cpu)
        self.peers = []
        for source in range(self.world):
            if source == self.rank:
                self.peers.append(self.local)
            else:
                rebuild, args = metadata[source][self.rank]
                self.peers.append(rebuild(*args))
        self.output = torch.empty_like(packet)
        self.events = events
        if events:
            self.ready = torch.cuda.Event(interprocess=True)
            self.done = torch.cuda.Event(interprocess=True)
            self.ready.record()
            self.done.record()
            handles = [None] * self.world
            dist.all_gather_object(
                handles, (packet.device.index, self.ready.ipc_handle(), self.done.ipc_handle()), group=self.cpu
            )
            self.peer_ready = [
                self.ready if i == self.rank else torch.cuda.Event.from_ipc_handle(packet.device, ready)
                for i, (device, ready, done) in enumerate(handles)
            ]
            self.peer_done = [
                self.done if i == self.rank else torch.cuda.Event.from_ipc_handle(packet.device, done)
                for i, (device, ready, done) in enumerate(handles)
            ]

    def __call__(self, packet):
        if self.events:
            stream = torch.cuda.current_stream(packet.device)
            for done in self.peer_done:
                stream.wait_event(done)
        self.local.copy_(packet)
        if self.events:
            self.ready.record()
        else:
            torch.cuda.synchronize(packet.device)
        dist.barrier(group=self.cpu)
        # Pull from distinct peers in a rotating order to avoid concentrating
        # all receivers on the same source device at the same instant.
        for offset in range(self.world):
            source = (self.rank + offset) % self.world
            if self.events:
                stream.wait_event(self.peer_ready[source])
            self.output[source].copy_(self.peers[source][self.rank], non_blocking=True)
        if self.events:
            self.done.record()
            # Every consumer must have recorded this generation before a
            # producer can enqueue waits for it on the next buffer reuse.
            dist.barrier(group=self.cpu)
        else:
            torch.cuda.synchronize(packet.device)
            dist.barrier(group=self.cpu)
        return self.output

    def close(self):
        # Called collectively after construction of a replacement has brought
        # all ranks past the prior exchange's completion barrier.
        device = self.local.device
        torch.cuda.synchronize(device)
        dist.barrier(group=self.cpu)
        self.peers.clear()
        # All imported allocations must be released before any producer drops
        # its owning tensor or exits. Group destruction is not this barrier.
        dist.barrier(group=self.cpu)
        self.local = self.output = None
        with torch.cuda.device(device):
            torch.cuda.ipc_collect()
        dist.destroy_process_group(self.cpu)


_cache = OrderedDict()


def exchange(packet, group=None, events=False):
    key = (tuple(packet.shape), packet.dtype, packet.device, group, events)
    if key not in _cache:
        _cache[key] = PullExchange(packet, group, events)
        if len(_cache) > 6:
            _, old = _cache.popitem(last=False)
            old.close()
    _cache.move_to_end(key)
    return _cache[key](packet)


def close_all():
    while _cache:
        _, cached = _cache.popitem(last=False)
        cached.close()
