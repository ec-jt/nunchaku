"""Offline activation simulation using the inference quantizer itself.

This is a calibration dependency only. It adds no operations to inference.
The unpacker consumes the native activation/scale layout, avoiding a second
approximation of FP4 casts, reciprocal instructions or scale rounding.
"""

from functools import lru_cache

import torch
import triton
import triton.language as tl

from ..ops.quantize import svdq_quantize_w4a4_act_fuse_lora_cuda


@triton.jit
def _unpack(Q, S, Y, M: tl.constexpr, K: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    m, k = i // K, i % K
    lane = (m % 8) * 4 + (k % 32) // 8
    word = (k % 64) // 32 * 2 + (m % 16) // 8
    qi = ((((m // 256) * (K // 64) + k // 64) * 8 + (m % 256) // 32) * 2 + (m % 32) // 16) * 512
    qi += lane * 16 + word * 4 + (k % 8) // 2
    code = (tl.load(Q + qi, m < M, 0).to(tl.int32) >> ((k % 2) * 4)) & 15
    slane = (m % 8) * 4 + ((m % 32) // 16) * 2 + (m % 16) // 8
    si = (((m // 256) * (K // 64) + k // 64) * 8 + (m % 256) // 32) * 128 + slane * 4 + (k % 64) // 16
    scale = tl.load(S + si, m < M, 0.0).to(tl.float32)
    a = code & 7
    value = tl.where(a < 4, a * 0.5, tl.where(a == 4, 2.0, tl.where(a == 5, 3.0, tl.where(a == 6, 4.0, 6.0))))
    tl.store(Y + i, tl.where(code < 8, value, -value) * scale, m < M)


@lru_cache(maxsize=32)
def _dummy_parameters(channels, device, dtype):
    # Every lane is zero, so the packed rank-16 layout is also all zero.
    return torch.zeros(channels, 16, device=device, dtype=dtype), torch.ones(channels, device=device, dtype=dtype)


def native_activation(x):
    """Return dequantized native group-16 NVFP4 activations in input dtype."""
    if x.ndim < 2 or x.shape[-1] % 128 or x.dtype not in (torch.float16, torch.bfloat16) or not x.is_cuda:
        raise ValueError("Expected CUDA BF16/FP16 activations with aligned channels")
    shape = x.shape
    x = x.reshape(-1, shape[-1]).contiguous()
    if not x.numel():
        return x.reshape(shape)
    down, smooth = _dummy_parameters(x.shape[-1], x.device, x.dtype)
    packed, scales, _ = svdq_quantize_w4a4_act_fuse_lora_cuda(x, lora_down=down, smooth=smooth, fp4=True)
    result = torch.empty_like(x)
    _unpack[(triton.cdiv(x.numel(), 1024),)](packed, scales, result, *x.shape, 1024)
    return result.reshape(shape)


@triton.jit
def _unpack_lowrank(Z, Y, M: tl.constexpr, R: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    m, r = i // R, i % R
    j = ((r % 16) // 8) * 4 + ((m % 16) // 8) * 2 + r % 2
    lane = (m % 8) * 4 + (r % 8) // 2
    address = ((((m // 256) * (R // 16) + r // 16) * 8 + (m % 256) // 32) * 2 + (m % 32) // 16) * 256
    address += j * 32 + lane
    tl.store(Y + i, tl.load(Z + address, m < M, 0), m < M)


def unpack_lowrank(z, rows):
    """Expose native FP32 low-rank activations for offline regression."""
    if z.ndim != 2 or z.dtype != torch.float32 or not 0 < rows <= z.shape[0] or z.shape[1] % 16:
        raise ValueError("Invalid native low-rank buffer")
    out = torch.empty(rows, z.shape[1], dtype=z.dtype, device=z.device)
    _unpack_lowrank[(triton.cdiv(out.numel(), 512),)](z, out, rows, z.shape[1], 512)
    return out
