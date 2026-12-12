"""Fused INT8 collective packets, matching the existing per-row transport.

The payload/scales and destination alignment are unchanged. Packing accepts a
strided destination view, avoiding its otherwise materialized transpose.
"""

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pack(
    X,
    P,
    ROWS: tl.constexpr,
    D: tl.constexpr,
    PACKET: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDE: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
):
    dest = tl.program_id(1)
    row = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, C)
    remaining = row
    offset = tl.full((R,), 0, tl.int64)
    for axis in tl.static_range(len(SHAPE) - 2, 0, -1):
        offset += (remaining % SHAPE[axis]) * STRIDE[axis]
        remaining = remaining // SHAPE[axis]
    x = tl.load(
        X + dest * STRIDE[0] + offset[:, None] + col[None, :] * STRIDE[-1],
        (row[:, None] < ROWS) & (col[None, :] < D),
        0,
    ).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 1), 1.0e-8) * (1.0 / 127.0)
    normalized = tl.div_rn(x, scale[:, None])
    quant = libdevice.nearbyint(normalized).to(tl.int32)
    quant = tl.minimum(tl.maximum(quant, -127), 127).to(tl.int8)
    tl.store(P + dest * PACKET + row[:, None] * D + col[None, :], quant, (row[:, None] < ROWS) & (col[None, :] < D))
    scales = (P + dest * PACKET + ROWS * D).to(tl.pointer_type(tl.float32))
    tl.store(scales + row, scale, row < ROWS)
    if tl.program_id(0) == 0:
        tail = ROWS * (D + 4) + tl.arange(0, 256)
        tl.store(P + dest * PACKET + tail, 0, tail < PACKET)


@triton.jit
def _unpack(P, Y, ROWS: tl.constexpr, D: tl.constexpr, PACKET: tl.constexpr, BLOCK: tl.constexpr):
    dest = tl.program_id(1)
    element = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = element < ROWS * D
    code = tl.load((P + dest * PACKET).to(tl.pointer_type(tl.int8)) + element, mask, 0).to(tl.float32)
    scales = (P + dest * PACKET + ROWS * D).to(tl.pointer_type(tl.float32))
    scale = tl.load(scales + element // D, mask, 0)
    tl.store(Y + dest * ROWS * D + element, code * scale, mask)


def pack_int8(send, packet=None):
    if send.ndim < 3 or send.shape[-1] % 4 or send.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Expected a half-precision destination/rows/channels tensor, channels divisible by four")
    world, channels = send.shape[0], send.shape[-1]
    rows = math.prod(send.shape[1:-1])
    size = triton.cdiv(rows * (channels + 4), 256) * 256
    if packet is None:
        packet = torch.empty((world, size), dtype=torch.uint8, device=send.device)
    elif (
        tuple(packet.shape) != (world, size)
        or packet.dtype != torch.uint8
        or packet.device != send.device
        or not packet.is_contiguous()
    ):
        raise ValueError("Provided packet must be contiguous bytes with the exact packed shape on the input device")
    # SP2 at 768p exceeds grid.y's 65,535-block limit. Put the unbounded
    # row-tile dimension on grid.x; destination count stays small on grid.y.
    _pack[(triton.cdiv(rows, 8), world)](
        send,
        packet,
        rows,
        channels,
        size,
        tuple(send.shape),
        tuple(send.stride()),
        8,
        triton.next_power_of_2(channels),
        num_warps=4,
    )
    return packet


def unpack_int8(packet, shape, dtype):
    world, channels = shape[0], shape[-1]
    rows = math.prod(shape[1:-1])
    expected = triton.cdiv(rows * (channels + 4), 256) * 256
    if tuple(packet.shape) != (world, expected) or packet.dtype != torch.uint8:
        raise ValueError("Packet shape does not match the tensor layout")
    output = torch.empty(shape, dtype=dtype, device=packet.device)
    _unpack[(triton.cdiv(rows * channels, 1024), world)](packet, output, rows, channels, expected, 1024)
    return output
