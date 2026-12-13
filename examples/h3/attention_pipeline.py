"""Head-wise QKV/attention/output pipeline with independent communication.

Tokens, modality order and per-head INT8 arithmetic are unchanged. Each head
chunk owns distinct IPC buffers. Ready/done events protect producer reuse;
compute events protect receive-buffer consumption and attention output reuse.
All ranks must choose the same chunk size and call close_all collectively.
"""

import os
from collections import OrderedDict

import torch
import torch.distributed as dist
from ipc_transport import PullExchange
from transport_precision import pack, pack_return, packet_size, unpack


class HeadPipeline:
    def __init__(self, send, chunk_heads, group=None, copy_method="peer_enabled", schedule="per_chunk"):
        if schedule not in ("per_chunk", "grouped"):
            raise ValueError("Unknown head-pipeline schedule")
        if schedule == "grouped" and copy_method != "peer_enabled":
            raise ValueError("Grouped publication requires initialized native peer copies")
        self.schedule = schedule
        self.qkv_precision = os.environ.get("H3_QKV_PACKET_PRECISION", "int8")
        self.return_precision = os.environ.get("H3_RETURN_PACKET_PRECISION", "int8")
        for precision in (self.qkv_precision, self.return_precision):
            packet_size(1, 128, precision)
        if send.ndim != 5 or send.shape[2] != 3 or send.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Expected destination/token/QKV/head/channel half-precision input")
        if not 0 < chunk_heads <= send.shape[3]:
            raise ValueError("Head chunk must be positive and no larger than the local head count")
        self.device, self.shape, self.dtype = send.device, tuple(send.shape), send.dtype
        self.world, self.tokens, _, self.heads, self.dim = self.shape
        if self.world != dist.get_world_size(group):
            raise ValueError("Packet destinations must match the sequence group")
        self.spans = [(start, min(start + chunk_heads, self.heads)) for start in range(0, self.heads, chunk_heads)]
        self.communication = torch.cuda.Stream(device=send.device)
        self.qkv, self.returned, self.ready, self.computed = [], [], [], []
        for start, stop in self.spans:
            for count, exchanges in ((3, self.qkv), (1, self.returned)):
                rows = self.tokens * count * (stop - start)
                size = packet_size(rows, self.dim, self.qkv_precision if count == 3 else self.return_precision)
                template = torch.empty(self.world, size, device=send.device, dtype=torch.uint8)
                exchanges.append(
                    PullExchange(template, group, events=True, host_barrier="posix", copy_method=copy_method)
                )
            self.ready.append(torch.cuda.Event())
            self.computed.append(torch.cuda.Event())

    def __call__(self, send, total, attend, overlap=True, prepare=None):
        if tuple(send.shape) != self.shape or send.dtype != self.dtype or send.device != self.device:
            raise ValueError("Head pipeline input changed shape, type or device")
        if not 0 < total <= self.world * self.tokens:
            raise ValueError("Invalid unpadded token count")
        if self.schedule == "grouped":
            return self.grouped(send, total, attend, overlap, prepare)
        if prepare is not None:
            raise ValueError("Fused QKV preparation requires grouped publication")
        compute = torch.cuda.current_stream(self.device)
        communication = self.communication if overlap else compute
        communication.wait_stream(compute)
        send.record_stream(communication)
        output = torch.empty(self.world, self.tokens, self.heads, self.dim, device=self.device, dtype=self.dtype)
        output.record_stream(communication)
        packets = []
        # Publish all QKV chunks first. Their completion events allow attention
        # to start before the remaining peer transfers finish on the GPU.
        with torch.cuda.stream(communication):
            for i, (start, stop) in enumerate(self.spans):
                packet = pack(send[:, :, :, start:stop], self.qkv_precision)
                packets.append(self.qkv[i](packet))
                self.ready[i].record(communication)
        for i, (start, stop) in enumerate(self.spans):
            compute.wait_event(self.ready[i])
            shape = (self.world, self.tokens, 3, stop - start, self.dim)
            gathered = unpack(packets[i], shape, self.dtype, self.qkv_precision).reshape(-1, 3, stop - start, self.dim)[
                :total
            ]
            attended = attend(gathered, start, stop).reshape(total, stop - start, self.dim)
            attended.record_stream(communication)
            self.computed[i].record(compute)
            with torch.cuda.stream(communication):
                communication.wait_event(self.computed[i])
                padded = torch.zeros(
                    self.world * self.tokens, stop - start, self.dim, device=self.device, dtype=self.dtype
                )
                padded[:total].copy_(attended)
                shape = (self.world, self.tokens, stop - start, self.dim)
                received = self.returned[i](pack(padded.reshape(shape), self.return_precision))
                output[:, :, start:stop].copy_(unpack(received, shape, self.dtype, self.return_precision))
        compute.wait_stream(communication)
        return output

    def copy_chunk(self, exchange, communication, ready):
        from peer_mapping import copy_peer_async

        size = exchange.local.shape[1]
        destination = exchange.output.data_ptr()
        for offset in range(self.world):
            source = (exchange.rank + offset) % self.world
            communication.wait_event(ready[source])
            copy_peer_async(
                destination + source * size,
                self.device.index,
                exchange.native_sources[source],
                exchange.native_devices[source],
                size,
                communication.cuda_stream,
            )

    def grouped(self, send, total, attend, overlap, prepare=None):
        compute = torch.cuda.current_stream(self.device)
        communication = self.communication if overlap else compute
        communication.wait_stream(compute)
        send.record_stream(communication)
        output = torch.empty(self.world, self.tokens, self.heads, self.dim, device=self.device, dtype=self.dtype)
        output.record_stream(communication)
        forward, returned = self.qkv[0], self.returned[0]
        with torch.cuda.stream(communication):
            # One generation fence protects every chunk's source allocation.
            for event in forward.peer_done:
                communication.wait_event(event)
            if prepare is not None:
                if self.qkv_precision != "int8":
                    raise ValueError("QKV fusion requires INT8 packets")
                prepare(self.spans, self.qkv)
            else:
                for exchange, (start, stop) in zip(self.qkv, self.spans):
                    pack(send[:, :, :, start:stop], self.qkv_precision, exchange.local)
            forward.ready.record(communication)
        forward.barrier()
        with torch.cuda.stream(communication):
            for i, exchange in enumerate(self.qkv):
                self.copy_chunk(exchange, communication, forward.peer_ready)
                self.ready[i].record(communication)
            forward.done.record(communication)
        forward.barrier()
        # Pack return data on the compute stream as each head chunk finishes.
        # Publishing the event handles together does not wait for GPU compute;
        # consumers can copy an earlier chunk while later attention is running.
        for i, (start, stop) in enumerate(self.spans):
            compute.wait_event(self.ready[i])
            shape = (self.world, self.tokens, 3, stop - start, self.dim)
            gathered = unpack(self.qkv[i].output, shape, self.dtype, self.qkv_precision).reshape(
                -1, 3, stop - start, self.dim
            )[:total]
            attended = attend(gathered, start, stop).reshape(total, stop - start, self.dim)
            if i == 0:
                for event in returned.peer_done:
                    compute.wait_event(event)
            shape = (self.world, self.tokens, stop - start, self.dim)
            if os.environ.get("H3_RETURN_FUSION", "0") == "1":
                pack_return(attended, self.world, self.tokens, self.returned[i].local, self.return_precision)
            else:
                padded = torch.zeros(
                    self.world * self.tokens, stop - start, self.dim, device=self.device, dtype=self.dtype
                )
                padded[:total].copy_(attended)
                pack(padded.reshape(shape), self.return_precision, self.returned[i].local)
            self.returned[i].ready.record(compute)
        returned.barrier()
        with torch.cuda.stream(communication):
            for i, (start, stop) in enumerate(self.spans):
                exchange = self.returned[i]
                self.copy_chunk(exchange, communication, exchange.peer_ready)
                shape = (self.world, self.tokens, stop - start, self.dim)
                if os.environ.get("H3_RETURN_FUSION", "0") == "1":
                    unpack(exchange.output, shape, self.dtype, self.return_precision, output[:, :, start:stop])
                else:
                    output[:, :, start:stop].copy_(unpack(exchange.output, shape, self.dtype, self.return_precision))
            returned.done.record(communication)
        returned.barrier()
        compute.wait_stream(communication)
        return output

    def close(self):
        torch.cuda.synchronize(self.device)
        for forward, returned in zip(self.qkv, self.returned):
            forward.close()
            returned.close()


_pipelines = OrderedDict()


def run(send, total, attend, group=None, overlap=True, prepare=None):
    cache_size = int(os.environ.get("H3_HEAD_PIPELINE_CACHE_SIZE", "2"))
    if cache_size not in (1, 2):
        raise ValueError("Head-pipeline cache size must be one or two")
    chunk = min(int(os.environ.get("H3_HEAD_CHUNK", "4")), send.shape[3])
    method = os.environ.get("H3_OVERLAP_COPY", "peer_enabled")
    schedule = os.environ.get("H3_PIPELINE_SCHEDULE", "per_chunk")
    precision = tuple(os.environ.get(k, "int8") for k in ("H3_QKV_PACKET_PRECISION", "H3_RETURN_PACKET_PRECISION"))
    key = (tuple(send.shape), send.dtype, send.device, chunk, group, method, schedule, precision)
    # Capacity control: collectively release obsolete IPC allocations before
    # constructing a new shape. The default two-entry schedule is unchanged.
    if cache_size == 1 and (key not in _pipelines or len(_pipelines) > 1):
        close_all()
    if key not in _pipelines:
        _pipelines[key] = HeadPipeline(send, chunk, group, method, schedule)
        if len(_pipelines) > 2:
            _, old = _pipelines.popitem(last=False)
            old.close()
    _pipelines.move_to_end(key)
    return _pipelines[key](send, total, attend, overlap, prepare)


def close_all():
    while _pipelines:
        _, pipeline = _pipelines.popitem(last=False)
        pipeline.close()
