"""Fuse H3 Q/K RMSNorm, split-half RoPE, and destination INT8 packing.

Projection is separate. The normalized QKV tensor is never materialized.
All padding and per-row INT8 scale/rounding follow transport_kernels.py.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _prepare(
    X,
    ROPE,
    QW,
    KW,
    P,
    TOKENS: tl.constexpr,
    HEADS: tl.constexpr,
    LOCAL: tl.constexpr,
    START: tl.constexpr,
    CHUNK: tl.constexpr,
    PACKET: tl.constexpr,
    EPS: tl.constexpr,
    RS: tl.constexpr,
    ROT: tl.constexpr,
    R: tl.constexpr,
):
    dest = tl.program_id(1)
    row = tl.program_id(0) * R + tl.arange(0, R)
    head = dest * LOCAL + START + row % CHUNK
    kind = (row // CHUNK) % 3
    token = row // (3 * CHUNK)
    c = tl.arange(0, 128)
    x = tl.load(
        X + ((token[:, None] * 3 + kind[:, None]) * HEADS + head[:, None]) * 128 + c[None, :],
        token[:, None] < TOKENS,
        0,
    ).to(tl.float32)
    wq = tl.load(QW + c).to(tl.float32)
    wk = tl.load(KW + c).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(x * x, 1) * (1.0 / 128.0) + EPS)
    normalized = (
        (x * inverse[:, None] * tl.where(kind[:, None] == 0, wq[None, :], wk[None, :]))
        .to(X.dtype.element_ty)
        .to(tl.float32)
    )
    paired = tl.gather(normalized, tl.broadcast_to(((c + ROT // 2) % ROT)[None, :], (R, 128)), 1)
    # Rotation table is [token, ROT/2, 2, 2], including explicit negative sine.
    base = ROPE + token[:, None] * RS + (c[None, :] % (ROT // 2)) * 4 + (c[None, :] // (ROT // 2)) * 2
    a = tl.load(base, (token[:, None] < TOKENS) & (c[None, :] < ROT), 0).to(tl.float32)
    b = tl.load(base + 1, (token[:, None] < TOKENS) & (c[None, :] < ROT), 0).to(tl.float32)
    left = tl.where(c[None, :] < ROT // 2, normalized, paired)
    right = tl.where(c[None, :] < ROT // 2, paired, normalized)
    rotated = (a * left + b * right).to(X.dtype.element_ty).to(tl.float32)
    value = tl.where(kind[:, None] < 2, tl.where(c[None, :] < ROT, rotated, normalized), x)
    scale = tl.maximum(tl.max(tl.abs(value), 1), 1.0e-8) * (1.0 / 127.0)
    code = tl.minimum(tl.maximum(libdevice.nearbyint(tl.div_rn(value, scale[:, None])), -127), 127).to(tl.int8)
    rows: tl.constexpr = TOKENS * 3 * CHUNK
    tl.store(P + dest * PACKET + row[:, None] * 128 + c[None, :], code, row[:, None] < rows)
    scales = (P + dest * PACKET + rows * 128).to(tl.pointer_type(tl.float32))
    tl.store(scales + row, scale, row < rows)
    if tl.program_id(0) == 0:
        tail = rows * 132 + tl.arange(0, 256)
        tl.store(P + dest * PACKET + tail, 0, tail < PACKET)


def pack(qkv, rope, q_weight, k_weight, world, start, stop, epsilon, packet=None):
    if qkv.ndim != 4 or qkv.shape[1] != 3 or qkv.shape[-1] != 128 or not qkv.is_contiguous():
        raise ValueError("Expected contiguous token/QKV/head/128 projection output")
    tokens, _, heads, _ = qkv.shape
    if heads % world or not 0 <= start < stop <= heads // world:
        raise ValueError("Invalid destination head slice")
    if (
        rope.ndim != 6
        or rope.shape[-3] not in (48, 64)
        or tuple(rope.shape) != (1, tokens, 1, rope.shape[-3], 2, 2)
        or not rope.is_contiguous()
    ):
        raise ValueError("Expected split-half H3 rotation table (96 or 128 rotated channels)")
    if qkv.dtype not in (torch.bfloat16, torch.float16) or q_weight.numel() != 128 or k_weight.numel() != 128:
        raise ValueError("Expected half-precision H3 QKV and 128-channel norm weights")
    size = triton.cdiv(tokens * 3 * (stop - start) * 132, 256) * 256
    if packet is None:
        packet = torch.empty(world, size, dtype=torch.uint8, device=qkv.device)
    if (
        tuple(packet.shape) != (world, size)
        or packet.dtype != torch.uint8
        or not packet.is_contiguous()
        or packet.device != qkv.device
    ):
        raise ValueError("Invalid destination packet")
    _prepare[(triton.cdiv(tokens * 3 * (stop - start), 4), world)](
        qkv,
        rope,
        q_weight,
        k_weight,
        packet,
        tokens,
        heads,
        heads // world,
        start,
        stop - start,
        size,
        epsilon,
        rope.stride(1),
        rope.shape[-3] * 2,
        4,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return packet
