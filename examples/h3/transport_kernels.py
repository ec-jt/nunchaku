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
def _unpack(
    P,
    Y,
    ROWS: tl.constexpr,
    D: tl.constexpr,
    PACKET: tl.constexpr,
    BLOCK: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDE: tl.constexpr,
):
    dest = tl.program_id(1)
    element = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = element < ROWS * D
    code = tl.load((P + dest * PACKET).to(tl.pointer_type(tl.int8)) + element, mask, 0).to(tl.float32)
    scales = (P + dest * PACKET + ROWS * D).to(tl.pointer_type(tl.float32))
    scale = tl.load(scales + element // D, mask, 0)
    remaining = element // D
    offset = (element % D) * STRIDE[-1]
    for axis in tl.static_range(len(SHAPE) - 2, 0, -1):
        offset += (remaining % SHAPE[axis]) * STRIDE[axis]
        remaining = remaining // SHAPE[axis]
    tl.store(Y + dest * STRIDE[0] + offset, code * scale, mask)


@triton.jit
def _pack_padded(
    X,
    P,
    TOTAL: tl.constexpr,
    TOKENS: tl.constexpr,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    PACKET: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
):
    dest = tl.program_id(1)
    row = tl.program_id(0) * R + tl.arange(0, R)
    token = dest * TOKENS + row // HEADS
    col = tl.arange(0, C)
    x = tl.load(
        X + token[:, None] * S0 + (row[:, None] % HEADS) * S1 + col[None, :] * S2,
        (row[:, None] < TOKENS * HEADS) & (token[:, None] < TOTAL) & (col[None, :] < D),
        0,
    ).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 1), 1.0e-8) * (1.0 / 127.0)
    quant = tl.minimum(tl.maximum(libdevice.nearbyint(tl.div_rn(x, scale[:, None])), -127), 127).to(tl.int8)
    tl.store(
        P + dest * PACKET + row[:, None] * D + col[None, :], quant, (row[:, None] < TOKENS * HEADS) & (col[None, :] < D)
    )
    scales = (P + dest * PACKET + TOKENS * HEADS * D).to(tl.pointer_type(tl.float32))
    tl.store(scales + row, scale, row < TOKENS * HEADS)
    if tl.program_id(0) == 0:
        tail = TOKENS * HEADS * (D + 4) + tl.arange(0, 256)
        tl.store(P + dest * PACKET + tail, 0, tail < PACKET)


def pack_padded(attended, world, tokens, packet):
    if (
        attended.ndim != 3
        or world < 1
        or tokens < 1
        or attended.shape[-1] % 4
        or attended.shape[0] > world * tokens
        or attended.dtype not in (torch.bfloat16, torch.float16)
    ):
        raise ValueError("Expected token/head/channel attention output")
    total, heads, dim = attended.shape
    size = triton.cdiv(tokens * heads * (dim + 4), 256) * 256
    if (
        tuple(packet.shape) != (world, size)
        or packet.dtype != torch.uint8
        or not packet.is_contiguous()
        or packet.device != attended.device
    ):
        raise ValueError("Incorrect return packet")
    _pack_padded[(triton.cdiv(tokens * heads, 8), world)](
        attended,
        packet,
        total,
        tokens,
        heads,
        dim,
        size,
        8,
        triton.next_power_of_2(dim),
        *attended.stride(),
        num_warps=4,
    )
    return packet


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


def unpack_int8(packet, shape, dtype, output=None):
    world, channels = shape[0], shape[-1]
    rows = math.prod(shape[1:-1])
    expected = triton.cdiv(rows * (channels + 4), 256) * 256
    if tuple(packet.shape) != (world, expected) or packet.dtype != torch.uint8 or not packet.is_contiguous():
        raise ValueError("Packet shape does not match the tensor layout")
    if output is None:
        output = torch.empty(shape, dtype=dtype, device=packet.device)
    elif tuple(output.shape) != tuple(shape) or output.dtype != dtype or output.device != packet.device:
        raise ValueError("Incorrect unpack destination")
    _unpack[(triton.cdiv(rows * channels, 1024), world)](
        packet, output, rows, channels, expected, 1024, tuple(shape), tuple(output.stride())
    )
    return output
