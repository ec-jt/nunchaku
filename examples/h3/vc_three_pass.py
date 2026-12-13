"""Three native post-RoPE passes: Q packing, K mean, and fused KV/correction.

The FP32 score correction remains part of the native attention ABI. It is
computed while the third pass holds the original centered K tile, without a
separate padded/gathered K tensor or a separate correction launch.
"""

import torch
import triton
import triton.language as tl
from vc_preprocess import _quantize_qk


@triton.jit
def _key_mean(K, MEAN, N: tl.constexpr, D: tl.constexpr):
    bh = tl.program_id(0)
    channels = tl.program_id(1) * 8 + tl.arange(0, 8)
    rows = tl.arange(0, 1024)
    total = tl.full((8,), 0, tl.float32)
    for start in range(tl.cdiv(N, 1024)):
        index = start * 1024 + rows
        value = tl.load(K + (bh * N + index[:, None]) * D + channels[None, :], index[:, None] < N, 0).to(tl.float32)
        total += tl.sum(value, axis=0)
    tl.store(MEAN + bh * D + channels, total / N)


@triton.jit
def _pack_pairs(groups):
    scale = tl.minimum(tl.max(tl.abs(groups), axis=2) / 6.0, 448.0).to(tl.float8e4nv)
    divisor = scale.to(tl.float32)
    normalized = groups * tl.div_rn(1.0, tl.where(divisor[:, :, None] > 0, divisor[:, :, None], 1.0))
    rows: tl.constexpr = groups.shape[0]
    columns: tl.constexpr = groups.shape[1] * 8
    left, right = tl.split(tl.reshape(normalized, (rows, columns, 2)))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 result; cvt.rn.satfinite.e2m1x2.f32 result, $2, $1; cvt.u32.u8 $0, result; }",
        constraints="=r,f,f",
        args=[left, right],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    return packed, scale


@triton.jit
def _prepare_kv(
    K,
    V,
    ORDER,
    KMEAN,
    QMEAN,
    K4,
    KS,
    V4,
    VS,
    VMEAN,
    DELTA,
    CENTERED,
    NK: tl.constexpr,
    NKP: tl.constexpr,
    QROWS: tl.constexpr,
    D: tl.constexpr,
    PERMUTE: tl.constexpr,
    SMOOTH: tl.constexpr,
    INLINE: tl.constexpr = False,
):
    bh = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    rows = tile * 128 + tl.arange(0, 128)
    channels = tl.arange(0, D)
    source = rows
    if PERMUTE:
        source = tl.load(ORDER + bh * NK + rows, rows < NK, 0)

    # Transposed V packing, with means computed over only the real tail rows.
    values = tl.load(V + (bh * NK + source[None, :]) * D + channels[:, None], rows[None, :] < NK, 0).to(tl.float32)
    if SMOOTH:
        mean = tl.sum(values, axis=1) / tl.minimum(128, NK - tile * 128)
        tl.store(VMEAN + (bh * (NKP // 128) + tile) * D + channels, mean)
        values = (values - mean[:, None]).to(V.dtype.element_ty).to(tl.float32)
    packed_v, scales_v = _pack_pairs(tl.reshape(values, (D, 8, 16)))
    tl.store(
        V4 + bh * D * (NKP // 2) + channels[:, None] * (NKP // 2) + tile * 64 + tl.arange(0, 64)[None, :], packed_v
    )
    group = tile * 8 + tl.arange(0, 8)[None, :]
    cc = channels[:, None]
    scale_offset = (
        bh * D * (NKP // 16)
        + (cc // 64) * 64 * (NKP // 16)
        + (group // 4) * 256
        + group % 4
        + ((cc % 64) // 16) * 4
        + (cc % 16) * 16
    )
    tl.store(VS + scale_offset, scales_v)

    # Natural-order centered K is reused by both its packed layout and all
    # query-block corrections for this key tile.
    raw_k = tl.load(K + (bh * NK + source[:, None]) * D + channels[None, :], rows[:, None] < NK, 0).to(tl.float32)
    km = tl.load(KMEAN + bh * D + channels).to(tl.float32)
    centered = tl.where(rows[:, None] < NK, raw_k - km[None, :], 0).to(K.dtype.element_ty)
    rr = tl.arange(0, 128)
    physical = rr // 32 * 32 + (rr % 32 // 8) * 2 + (rr % 8 // 2) * 8 + rr % 2
    ordered = tl.gather(centered, tl.broadcast_to(physical[:, None], (128, D)), axis=0)
    packed_k, scales_k = _pack_pairs(tl.reshape(ordered.to(tl.float32), (128, D // 16, 16)))
    tl.store(K4 + (bh * NKP + rows[:, None]) * (D // 2) + tl.arange(0, D // 2)[None, :], packed_k)
    group_k = tl.arange(0, D // 16)[None, :]
    row_k = rows[:, None]
    scale_k_offset = (
        bh * NKP * (D // 16)
        + (row_k // 64) * 64 * (D // 16)
        + (group_k // 4) * 256
        + group_k % 4
        + ((row_k % 64) // 16) * 4
        + (row_k % 16) * 16
    )
    tl.store(KS + scale_k_offset, scales_k)
    if INLINE:
        tl.store(CENTERED + (bh * NKP + rows[:, None]) * D + channels[None, :], centered)
    else:
        for first in range(tl.cdiv(QROWS, 32)):
            query = first * 32 + tl.arange(0, 32)
            qm = tl.load(QMEAN + (bh * QROWS + query[:, None]) * D + channels[None, :], query[:, None] < QROWS, 0)
            delta = tl.dot(qm, tl.trans(centered)).to(K.dtype.element_ty).to(tl.float32)
            tl.store(DELTA + (bh * QROWS + query[:, None]) * NKP + rows[None, :], delta, query[:, None] < QROWS)


def quantize_qkv(q, k, v, smooth, permutation=None, inline=False, half_correction=False):
    if any(x.ndim != 4 or x.shape[-1] != 128 or not x.is_contiguous() for x in (q, k, v)):
        raise ValueError("Expected contiguous BHND Q/K/V with dimension 128")
    b, h, nq, d = q.shape
    nk = k.shape[2]
    nqp, nkp = triton.cdiv(nq, 128) * 128, triton.cdiv(nk, 128) * 128
    qmean = torch.empty(b, h, nqp // 128, d, device=q.device, dtype=q.dtype)
    kmean = torch.empty(b, h, d, device=k.device, dtype=k.dtype)
    q4 = torch.empty(b, h, nqp, d // 2, device=q.device, dtype=torch.uint8)
    qs = torch.empty(b, h, nqp, d // 16, device=q.device, dtype=torch.float8_e4m3fn)
    k4 = torch.empty(b, h, nkp, d // 2, device=k.device, dtype=torch.uint8)
    ks = torch.empty(b, h, nkp, d // 16, device=k.device, dtype=torch.float8_e4m3fn)
    v4 = torch.empty(b, h, d, nkp // 2, device=v.device, dtype=torch.uint8)
    vs = torch.empty(b, h, d, nkp // 16, device=v.device, dtype=torch.float8_e4m3fn)
    means = torch.empty((b, h, nkp // 128, d) if smooth else (0,), device=v.device, dtype=torch.float32)
    delta = torch.empty(
        (1, 1, 1, 128) if inline else (b, h, nqp // 128, nkp),
        device=q.device,
        dtype=torch.bfloat16 if half_correction else torch.float32,
    )
    centered = torch.empty((b, h, nkp, d) if inline else (0,), device=k.device, dtype=k.dtype)
    order = k if permutation is None else permutation.contiguous()
    _quantize_qk[(b * h, nqp // 128)](q, order, kmean, q4, qs, qmean, nq, nqp, d, True, False, num_warps=4)
    _key_mean[(b * h, d // 8)](k, kmean, nk, d, num_warps=4)
    _prepare_kv[(b * h, nkp // 128)](
        k,
        v,
        order,
        kmean,
        qmean,
        k4,
        ks,
        v4,
        vs,
        means,
        delta,
        centered,
        nk,
        nkp,
        nqp // 128,
        d,
        permutation is not None,
        smooth,
        inline,
        num_warps=8,
    )
    result = (q4, qs, k4, ks, delta, v4, vs, means)
    return (*result, qmean, centered) if inline else result
