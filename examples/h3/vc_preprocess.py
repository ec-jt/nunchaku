"""Fused V grouping/gather, block mean, FP4 quantization and transpose packing."""

import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_v(
    V,
    ORDER,
    Q,
    S,
    MEAN,
    N: tl.constexpr,
    NP: tl.constexpr,
    D: tl.constexpr,
    SMOOTH: tl.constexpr,
    PERMUTE: tl.constexpr,
):
    bh = tl.program_id(0)
    tile = tl.program_id(1)
    channels = tl.program_id(2) * 32 + tl.arange(0, 32)
    positions = tile * 128 + tl.arange(0, 128)
    if PERMUTE:
        source = tl.load(ORDER + bh * N + positions, positions < N, 0)
    else:
        source = positions
    value = tl.load(V + bh * N * D + source[None, :] * D + channels[:, None], positions[None, :] < N, 0).to(tl.float32)
    if SMOOTH:
        mean = tl.sum(value, axis=1) / tl.minimum(128, N - tile * 128)
        tl.store(MEAN + (bh * (NP // 128) + tile) * D + channels, mean)
        value = (value - mean[:, None]).to(V.dtype.element_ty).to(tl.float32)
    groups = tl.reshape(value, (32, 8, 16))
    scale = tl.minimum(tl.max(tl.abs(groups), axis=2) / 6.0, 448.0).to(tl.float8e4nv)
    divisor = scale.to(tl.float32)
    normalized = groups * tl.div_rn(1.0, tl.where(divisor[:, :, None] > 0, divisor[:, :, None], 1.0))
    left, right = tl.split(tl.reshape(normalized, (32, 64, 2)))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 result; cvt.rn.satfinite.e2m1x2.f32 result, $2, $1; cvt.u32.u8 $0, result; }",
        constraints="=r,f,f",
        args=[left, right],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    qindex = bh * D * (NP // 2) + channels[:, None] * (NP // 2) + tile * 64 + tl.arange(0, 64)[None, :]
    tl.store(Q + qindex, packed)
    group = tile * 8 + tl.arange(0, 8)[None, :]
    c = channels[:, None]
    sindex = (
        bh * D * (NP // 16)
        + (c // 64) * 64 * (NP // 16)
        + (group // 4) * 256
        + group % 4
        + ((c % 64) // 16) * 4
        + (c % 16) * 16
    )
    tl.store(S + sindex, scale)


def quantize_v(v, smooth, permutation=None):
    if v.ndim != 4 or v.shape[-1] != 128 or not v.is_contiguous():
        raise ValueError("Expected contiguous BHND V with head dimension 128")
    if permutation is not None and (
        permutation.shape != v.shape[:3] or permutation.device != v.device or permutation.dtype != torch.int64
    ):
        raise ValueError("Expected BHN int64 indices on the V device")
    b, h, n, d = v.shape
    padded = triton.cdiv(n, 128) * 128
    q = torch.empty(b, h, d, padded // 2, device=v.device, dtype=torch.uint8)
    scales = torch.empty(b, h, d, padded // 16, device=v.device, dtype=torch.float8_e4m3fn)
    means = (
        torch.empty(b, h, padded // 128, d, device=v.device, dtype=torch.float32)
        if smooth
        else torch.empty(0, device=v.device, dtype=torch.float32)
    )
    order = v if permutation is None else permutation.contiguous()
    _quantize_v[(b * h, padded // 128, d // 32)](
        v, order, q, scales, means, n, padded, d, smooth, permutation is not None
    )
    return q, scales, means


@triton.jit
def _quantize_qk(
    X,
    ORDER,
    KMEAN,
    Q,
    S,
    QMEAN,
    N: tl.constexpr,
    NP: tl.constexpr,
    D: tl.constexpr,
    QUERY: tl.constexpr,
    PERMUTE: tl.constexpr,
):
    bh, tile = tl.program_id(0), tl.program_id(1)
    row = tile * 128 + tl.arange(0, 128)
    channel = tl.arange(0, D)
    source = row
    if not QUERY:
        # Sage3's physical K row order is part of the native MMA contract.
        source = row // 32 * 32 + (row % 32 // 8) * 2 + (row % 8 // 2) * 8 + row % 2
    valid = source < N
    if PERMUTE:
        source = tl.load(ORDER + bh * N + source, valid, 0)
    value = tl.load(X + bh * N * D + source[:, None] * D + channel[None, :], valid[:, None], 0).to(tl.float32)
    if QUERY:
        # Match Sage3's half-precision reduction and rounded mean exactly.
        mean = tl.sum(value.to(X.dtype.element_ty), axis=0) / 128.0
        tl.store(QMEAN + (bh * (NP // 128) + tile) * D + channel, mean)
        centered = (value.to(X.dtype.element_ty) - mean[None, :]).to(X.dtype.element_ty).to(tl.float32)
    else:
        mean = tl.load(KMEAN + bh * D + channel).to(tl.float32)
        centered = tl.where(valid[:, None], value - mean[None, :], 0).to(X.dtype.element_ty).to(tl.float32)
    groups = tl.reshape(centered, (128, D // 16, 16))
    scale = tl.minimum(tl.max(tl.abs(groups), axis=2) / 6.0, 448.0).to(tl.float8e4nv)
    divisor = scale.to(tl.float32)
    normalized = groups * tl.div_rn(1.0, tl.where(divisor[:, :, None] > 0, divisor[:, :, None], 1.0))
    left, right = tl.split(tl.reshape(normalized, (128, D // 2, 2)))
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 result; cvt.rn.satfinite.e2m1x2.f32 result, $2, $1; cvt.u32.u8 $0, result; }",
        constraints="=r,f,f",
        args=[left, right],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    tl.store(Q + (bh * NP + row[:, None]) * (D // 2) + tl.arange(0, D // 2)[None, :], packed)
    group = tl.arange(0, D // 16)[None, :]
    rr = row[:, None]
    sindex = (
        bh * NP * (D // 16)
        + (rr // 64) * 64 * (D // 16)
        + (group // 4) * 256
        + group % 4
        + ((rr % 64) // 16) * 4
        + (rr % 16) * 16
    )
    tl.store(S + sindex, scale)


@triton.jit
def _qk_correction(
    QMEAN,
    K,
    KMEAN,
    ORDER,
    DELTA,
    NQ: tl.constexpr,
    NK: tl.constexpr,
    NKP: tl.constexpr,
    D: tl.constexpr,
    PERMUTE: tl.constexpr,
):
    # Full-head 243-frame H3 produces more than 2^31 correction elements.
    bh, qt, kt = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)
    qr = qt * 16 + tl.arange(0, 16)
    kr = kt * 128 + tl.arange(0, 128)
    c = tl.arange(0, D)
    qm = tl.load(QMEAN + (bh * NQ + qr[:, None]) * D + c[None, :], qr[:, None] < NQ, 0)
    source = kr
    if PERMUTE:
        source = tl.load(ORDER + bh * NK + kr, kr < NK, 0)
    kv = tl.load(K + bh * NK * D + source[None, :] * D + c[:, None], kr[None, :] < NK, 0).to(tl.float32)
    km = tl.load(KMEAN + bh * D + c).to(tl.float32)
    kv = tl.where(kr[None, :] < NK, kv - km[:, None], 0).to(K.dtype.element_ty)
    correction = tl.dot(qm, kv).to(K.dtype.element_ty).to(tl.float32)
    tl.store(DELTA + (bh * NQ + qr[:, None]) * NKP + kr[None, :], correction, (qr[:, None] < NQ) & (kr[None, :] < NKP))


def quantize_qk(q, k, permutation=None):
    """Fuse smoothing, padding, grouping gather, FP4 and native packing.

    Correction is computed directly from original K, so neither padded Q nor
    smoothed/gathered K is materialized. The current native attention interface
    still requires the FP32 correction matrix. K's global mean is a separate
    reduction; this is not the paper's complete three-pass implementation.
    """
    if q.shape[-1] != 128 or not q.is_contiguous() or not k.is_contiguous():
        raise ValueError("Expected contiguous BHND Q/K with dimension 128")
    b, h, nq, d = q.shape
    nk = k.shape[2]
    nqp, nkp = triton.cdiv(nq, 128) * 128, triton.cdiv(nk, 128) * 128
    # Mean before permutation is mathematically equivalent and avoids a full K gather.
    kmean = k.mean(-2, keepdim=True)
    qmean = torch.empty(b, h, nqp // 128, d, device=q.device, dtype=q.dtype)
    q4 = torch.empty(b, h, nqp, d // 2, device=q.device, dtype=torch.uint8)
    k4 = torch.empty(b, h, nkp, d // 2, device=k.device, dtype=torch.uint8)
    qs = torch.empty(b, h, nqp, d // 16, device=q.device, dtype=torch.float8_e4m3fn)
    ks = torch.empty(b, h, nkp, d // 16, device=k.device, dtype=torch.float8_e4m3fn)
    delta = torch.empty(b, h, nqp // 128, nkp, device=q.device, dtype=torch.float32)
    order = k if permutation is None else permutation.contiguous()
    _quantize_qk[(b * h, nqp // 128)](q, order, kmean, q4, qs, qmean, nq, nqp, d, True, False, num_warps=4)
    _quantize_qk[(b * h, nkp // 128)](
        k, order, kmean, k4, ks, qmean, nk, nkp, d, False, permutation is not None, num_warps=4
    )
    _qk_correction[(b * h, triton.cdiv(nqp // 128, 16), nkp // 128)](
        qmean, k, kmean, order, delta, nqp // 128, nk, nkp, d, permutation is not None, num_warps=4
    )
    return q4, qs, k4, ks, delta
