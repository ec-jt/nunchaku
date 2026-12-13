"""Fused native BF16 rounding boundaries; normalization stays in PyTorch RMSNorm."""

import torch
import triton
import triton.language as tl


@triton.jit
def _residual(X, Y, G, N: tl.constexpr, WIDTH: tl.constexpr, BROADCAST: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    y = tl.load(Y + i, i < N, 0).to(tl.float32)
    g = tl.load(G + (i % WIDTH if BROADCAST else i), i < N, 0).to(tl.float32)
    product = (y * g).to(X.dtype.element_ty).to(tl.float32)
    tl.store(X + i, x + product, i < N)


def residual(x, other, gate):
    if x.dtype != torch.bfloat16 or other.dtype != x.dtype or gate.dtype != x.dtype:
        raise ValueError("Native fused residual requires BF16")
    if x.ndim != 2 or x.shape != other.shape or not all(v.is_contiguous() for v in (x, other, gate)):
        raise ValueError("Expected contiguous residual rows")
    if gate.shape not in (x.shape, (x.shape[-1],)):
        raise ValueError("Gate must broadcast by channel or supply one row per token")
    _residual[(triton.cdiv(x.numel(), 1024),)](
        x, other, gate, x.numel(), x.shape[-1], gate.ndim == 1, 1024, enable_fp_fusion=False
    )
    return x


@triton.jit
def _rotary(
    X,
    R,
    Y,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    HALF: tl.constexpr,
    RSTRIDE: tl.constexpr,
    YSTRIDE: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0) * B + tl.arange(0, B)
    c = tl.arange(0, 128)
    token, head = row // HEADS, row % HEADS
    x = tl.load(X + row[:, None] * 128 + c[None, :], row[:, None] < ROWS, 0).to(tl.float32)
    pair_c = tl.where(c < HALF, c + HALF, c - HALF)
    pair = tl.load(X + row[:, None] * 128 + pair_c[None, :], (row[:, None] < ROWS) & (c[None, :] < 2 * HALF), 0).to(
        tl.float32
    )
    ptr = R + token[:, None] * RSTRIDE + (c[None, :] % HALF) * 4
    mask = (row[:, None] < ROWS) & (c[None, :] < 2 * HALF)
    co = tl.load(ptr, mask, 0).to(tl.float32)
    si = tl.load(ptr + 2, mask, 0).to(tl.float32)
    a = (x * co).to(X.dtype.element_ty).to(tl.float32)
    b = (tl.where(c[None, :] < HALF, -pair, pair) * si).to(X.dtype.element_ty).to(tl.float32)
    result = tl.where(c[None, :] < 2 * HALF, a + b, x)
    tl.store(Y + token[:, None] * YSTRIDE + head[:, None] * 128 + c[None, :], result, row[:, None] < ROWS)


def rotary_into(x, rope, output):
    if x.ndim != 3 or x.shape[-1] != 128 or not x.is_contiguous() or x.dtype != torch.bfloat16:
        raise ValueError("Expected contiguous BF16 normalized heads of width 128")
    if output.shape != x.shape or output.dtype != x.dtype or output.stride()[1:] != (128, 1):
        raise ValueError("Invalid destination QK view")
    if rope.shape != (1, x.shape[0], 1, 48, 2, 2) or rope.dtype != x.dtype or not rope.is_contiguous():
        raise ValueError("Expected the BF16 H3 96-channel rotary table")
    _rotary[(triton.cdiv(x.shape[0] * x.shape[1], 4),)](
        x,
        rope,
        output,
        x.shape[0] * x.shape[1],
        x.shape[1],
        48,
        rope.stride(1),
        output.stride(0),
        4,
        enable_fp_fusion=False,
        num_warps=4,
    )
    return output
