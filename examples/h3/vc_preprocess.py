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
    normalized = groups / tl.where(divisor[:, :, None] > 0, divisor[:, :, None], 1.0)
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
