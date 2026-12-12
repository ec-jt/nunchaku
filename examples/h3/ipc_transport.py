"""Experimental same-host CUDA IPC pull exchange with explicit host barriers.

Preserves packet bytes. CPU barriers ensure readiness and prevent source reuse;
this is a diagnostic alternative to NCCL, not an overlap-capable collective.
Uses PyTorch's pinned-version CUDA tensor sharing helpers. All devices must be
visible in the same order to every rank. Up to six shape caches are retained;
call close_all collectively before destroying the default process group.
"""

import os
from collections import OrderedDict

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import reduce_tensor


class PullExchange:
    def __init__(
        self,
        packet,
        group=None,
        events=False,
        kernel=False,
        parallel=False,
        host_barrier="gloo",
        gather=False,
        copy_method="torch",
    ):
        if copy_method not in ("torch", "runtime", "peer", "peer_enabled"):
            raise ValueError("Unknown IPC copy method")
        if copy_method != "torch" and (
            not events
            or kernel
            or parallel
            or packet.ndim != 2
            or packet.dtype != torch.uint8
            or not packet.is_contiguous()
        ):
            raise ValueError("Native copies require event-ordered contiguous bytes and one consumer stream")
        self.copy_method = copy_method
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
        self.host = None
        if host_barrier == "posix":
            from local_barrier import LocalBarrier

            self.host = LocalBarrier(self.cpu)
        elif host_barrier != "gloo":
            raise ValueError("Unknown host barrier")
        self.parallel = parallel
        self.gather = gather
        self.streams = [torch.cuda.Stream(device=packet.device) for _ in range(self.world)] if parallel else []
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
        self.output = (
            torch.empty((self.world, packet.shape[1]), device=packet.device, dtype=packet.dtype)
            if gather
            else torch.empty_like(packet)
        )
        self.kernel = kernel
        if copy_method in ("peer", "peer_enabled"):
            self.native_sources = [
                peer.data_ptr() + (0 if gather else self.rank * packet.shape[1]) for peer in self.peers
            ]
            self.native_devices = [peer.device.index for peer in self.peers]
            if copy_method == "peer_enabled":
                from peer_mapping import enable_peer_access

                for device in self.native_devices:
                    enable_peer_access(packet.device.index, device)
                    enable_peer_access(device, packet.device.index)
        if kernel or copy_method == "runtime":
            if (
                (kernel and gather)
                or not events
                or packet.ndim != 2
                or packet.dtype != torch.uint8
                or not packet.is_contiguous()
            ):
                raise ValueError("Kernel pulls require event ordering and contiguous byte packets")
            from peer_mapping import acquire

            pointers, self.mappings = [], []
            for source in range(self.world):
                if source == self.rank:
                    pointer = self.local.data_ptr()
                else:
                    pointer, key = acquire(metadata[source][self.rank][1], packet.device.index)
                    self.mappings.append(key)
                pointers.append(pointer + (0 if gather else self.rank * packet.shape[1]))
            self.mapped_sources = pointers
            if kernel:
                self.pointers = torch.tensor(pointers, device=packet.device, dtype=torch.int64)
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

    def barrier(self):
        if self.host is not None:
            self.host.wait()
        else:
            dist.barrier(group=self.cpu)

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
        self.barrier()
        # Pull from distinct peers in a rotating order to avoid concentrating
        # all receivers on the same source device at the same instant.
        if self.kernel:
            from peer_kernels import pull_packets

            for ready in self.peer_ready:
                stream.wait_event(ready)
            pull_packets(self.pointers, self.output, self.rank)
        elif self.copy_method in ("peer", "peer_enabled"):
            from peer_mapping import copy_peer_async

            size = packet.shape[1]
            destination = self.output.data_ptr()
            for offset in range(self.world):
                source = (self.rank + offset) % self.world
                stream.wait_event(self.peer_ready[source])
                copy_peer_async(
                    destination + source * size,
                    packet.device.index,
                    self.native_sources[source],
                    self.native_devices[source],
                    size,
                    stream.cuda_stream,
                )
        elif self.copy_method == "runtime":
            from peer_mapping import copy_async

            size = packet.shape[1]
            destination = self.output.data_ptr()
            for offset in range(self.world):
                source = (self.rank + offset) % self.world
                stream.wait_event(self.peer_ready[source])
                copy_async(destination + source * size, self.mapped_sources[source], size, stream.cuda_stream)
        elif self.parallel:
            if not self.events:
                raise ValueError("Concurrent copy streams require IPC events")
            for offset in range(self.world):
                source = (self.rank + offset) % self.world
                copy_stream = self.streams[source]
                copy_stream.wait_event(self.ready)
                copy_stream.wait_event(self.peer_ready[source])
                with torch.cuda.stream(copy_stream):
                    self.output[source].copy_(self.peers[source][0 if self.gather else self.rank], non_blocking=True)
            for copy_stream in self.streams:
                stream.wait_stream(copy_stream)
        else:
            for offset in range(self.world):
                source = (self.rank + offset) % self.world
                if self.events:
                    stream.wait_event(self.peer_ready[source])
                self.output[source].copy_(self.peers[source][0 if self.gather else self.rank], non_blocking=True)
        if self.events:
            self.done.record()
            # Every consumer must have recorded this generation before a
            # producer can enqueue waits for it on the next buffer reuse.
            self.barrier()
        else:
            torch.cuda.synchronize(packet.device)
            self.barrier()
        return self.output

    def close(self):
        # Called collectively after construction of a replacement has brought
        # all ranks past the prior exchange's completion barrier.
        device = self.local.device
        torch.cuda.synchronize(device)
        dist.barrier(group=self.cpu)
        if self.kernel or self.copy_method == "runtime":
            from peer_mapping import release

            for key in self.mappings:
                release(key)
            self.mappings.clear()
        self.peers.clear()
        # All imported allocations must be released before any producer drops
        # its owning tensor or exits. Group destruction is not this barrier.
        dist.barrier(group=self.cpu)
        self.local = self.output = None
        with torch.cuda.device(device):
            torch.cuda.ipc_collect()
        if self.host is not None:
            self.host.close()
        dist.destroy_process_group(self.cpu)


class PushExchange(PullExchange):
    """Sources write directly to each consumer's persistent receive slots."""

    def __init__(
        self,
        packet,
        group=None,
        events=True,
        kernel=False,
        parallel=False,
        host_barrier="gloo",
        gather=False,
        copy_method="torch",
    ):
        if not events or kernel or gather or copy_method != "torch":
            raise ValueError("Push exchange requires event-ordered copy engines")
        super().__init__(packet, group, events=True, host_barrier=host_barrier)

    def __call__(self, packet):
        stream = torch.cuda.current_stream(packet.device)
        # The caller's previous unpack/compute precedes this marker. No source
        # may overwrite a receive slot until that consumer has finished it.
        self.done.record()
        self.barrier()
        for event in self.peer_done:
            stream.wait_event(event)
        for offset in range(self.world):
            target = (self.rank + offset) % self.world
            self.peers[target][self.rank].copy_(packet[target], non_blocking=True)
        self.ready.record()
        self.barrier()
        for event in self.peer_ready:
            stream.wait_event(event)
        return self.local


_cache = OrderedDict()


def exchange(packet, group=None, events=False, kernel=False, push=False, gather=False):
    parallel = os.environ.get("H3_IPC_PARALLEL") == "1"
    host_barrier = os.environ.get("H3_IPC_HOST_BARRIER", "gloo")
    copy_method = os.environ.get("H3_IPC_COPY", "torch")
    key = (
        tuple(packet.shape),
        packet.dtype,
        packet.device,
        group,
        events,
        kernel,
        push,
        parallel,
        host_barrier,
        gather,
        copy_method,
    )
    if key not in _cache:
        _cache[key] = (PushExchange if push else PullExchange)(
            packet, group, events, kernel, parallel, host_barrier, gather, copy_method
        )
        if len(_cache) > 6:
            _, old = _cache.popitem(last=False)
            old.close()
    _cache.move_to_end(key)
    return _cache[key](packet)


def all_gather(local, group=None):
    packet = local.contiguous().view(torch.uint8).reshape(1, -1)
    output = exchange(packet, group, events=True, gather=True)
    return output.view(local.dtype).reshape(dist.get_world_size(group) * local.shape[0], *local.shape[1:])


def close_all():
    while _cache:
        _, cached = _cache.popitem(last=False)
        cached.close()
