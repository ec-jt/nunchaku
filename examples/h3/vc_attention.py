"""Independent dense SM120 VC prototype: ExpCast-FP4 and restored V tile means.

The runtime selects three native preparation passes and fixed-order grouping.
Legacy preparation/grouping remain available for explicit operator comparisons.
"""

import importlib
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def extension():
    path = os.environ.get("H3_VC_BUILD")
    if not path or not (Path(path) / "h3_vc_sm120_cuda.so").exists():
        raise RuntimeError("Build VC with build_vc_sm120.py and set H3_VC_BUILD")
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module("h3_vc_sm120_cuda")


@torch.no_grad()
def video_permutation(values, start, stop, iterations=10, backend=None):
    """Deterministic Lloyd initialization; preserve every non-video token position."""
    backend = backend or os.environ.get("H3_VC_GROUPING", "deterministic")
    if backend in ("deterministic", "graph"):
        if backend == "graph":
            from vc_grouping import graph_permutation

            return graph_permutation(values, start, stop, iterations)
        from vc_grouping import video_permutation as native

        return native(values, start, stop, iterations)
    if backend != "eager":
        raise ValueError("Unknown grouping backend")
    b, h, n, d = values.shape
    if not 0 <= start < stop <= n:
        raise ValueError("Invalid video token range")
    x = values[:, :, start:stop].float().reshape(b * h, stop - start, d)
    clusters = max(1, (stop - start) // 512)
    ids = torch.linspace(0, stop - start - 1, clusters, device=x.device).round().long()
    centers = x[:, ids].clone()
    for _ in range(iterations):
        distance = centers.square().sum(-1).unsqueeze(1) - 2 * torch.bmm(x, centers.transpose(1, 2))
        labels = distance.argmin(-1)
        sums = torch.zeros_like(centers)
        sums.scatter_add_(1, labels.unsqueeze(-1).expand_as(x), x)
        counts = torch.zeros(b * h, clusters, 1, device=x.device)
        counts.scatter_add_(1, labels.unsqueeze(-1), torch.ones_like(x[..., :1]))
        centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
    order = torch.arange(n, device=x.device).expand(b * h, n).clone()
    order[:, start:stop] = labels.argsort(dim=-1, stable=True) + start
    return order.reshape(b, h, n)


@torch.no_grad()
def vc_attention(q, k, v, *, smooth=True, permutation=None, native_preprocess=False, fused_qk=False, three_pass=False):
    """Contiguous BHND input/output, equal heads, d=128, dense noncausal only."""
    from sageattn3.api import (
        preprocess_qkv,
        scale_and_quant_fp4,
        scale_and_quant_fp4_permute,
        scale_and_quant_fp4_transpose,
    )

    if q.ndim != 4 or k.shape != v.shape or q.shape[:2] != k.shape[:2] or q.shape[-1] != 128 or k.shape[-1] != 128:
        raise ValueError("Expected BHND Q/K/V with equal heads and dimension 128")
    if q.dtype not in (torch.float16, torch.bfloat16) or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Q/K/V must have matching BF16 or FP16 dtype")
    if q.device != k.device or q.device != v.device or q.device.type != "cuda":
        raise ValueError("Q/K/V must share a CUDA device")
    qn, kn = q.shape[2], k.shape[2]
    inline = getattr(extension(), "inline_correction", False)
    half_correction = getattr(extension(), "bf16_correction", False)
    if (inline or half_correction) and not three_pass:
        raise ValueError("Experimental correction layouts require three-pass preparation")
    if half_correction and q.dtype != torch.bfloat16:
        raise ValueError("BF16 correction requires BF16 inputs to preserve rounded values")
    if min(qn, kn) == 0:
        raise ValueError("Empty attention sequence")
    correction_elements = q.shape[0] * q.shape[1] * ((qn + 127) // 128) * ((kn + 127) // 128 * 128)
    if correction_elements >= 2**31 and not getattr(extension(), "supports_64bit_correction", False):
        raise RuntimeError("This head/sequence shape requires the rebuilt VC v5 64-bit correction layout")
    if permutation is not None:
        if permutation.shape != k.shape[:3]:
            raise ValueError("Incorrect permutation shape")
        index = permutation.unsqueeze(-1).expand_as(k)
        if not fused_qk:
            k = k.gather(2, index)
        if not native_preprocess:
            v = v.gather(2, index)
    if three_pass:
        if not native_preprocess or not fused_qk:
            raise ValueError("Three-pass preparation requires native fused Q/K")
        from vc_three_pass import quantize_qkv

        prepared = quantize_qkv(q, k, v, smooth, permutation, inline=inline, half_correction=half_correction)
        q4, qs, k4, ks, delta, v4, vs, means = prepared[:8]
    elif fused_qk:
        if not native_preprocess:
            raise ValueError("Fused Q/K requires native preprocessing")
        from vc_preprocess import quantize_qk, quantize_v

        q4, qs, k4, ks, delta = quantize_qk(q, k, permutation)
        v4, vs, means = quantize_v(v, smooth, permutation)
    elif native_preprocess:
        from sageattn3.api import triton_group_mean
        from vc_preprocess import quantize_v

        # Retain Sage3's Q/K math without padding or materializing smoothed V.
        kp = k - k.mean(dim=-2, keepdim=True)
        qp = F.pad(q, (0, 0, 0, (-qn) % 128)).contiguous()
        kp = F.pad(kp, (0, 0, 0, (-kn) % 128)).contiguous()
        qp, qmean = triton_group_mean(qp)
        delta = torch.matmul(qmean, kp.transpose(-2, -1)).float().contiguous()
        v4, vs, means = quantize_v(v, smooth, permutation)
        if not smooth and not getattr(extension(), "supports_empty_means", False):
            means = torch.zeros(v.shape[0], v.shape[1], kp.shape[2] // 128, 128, device=v.device, dtype=torch.float32)
    else:
        # Sage's preprocessing mutates K; explicitly protect the caller's input.
        qp, kp, vp, delta = preprocess_qkv(q, k.clone(), v)
        b, h, padded, d = vp.shape
        groups = vp.reshape(b, h, padded // 128, 128, d)
        if smooth:
            counts = (kn - torch.arange(padded // 128, device=v.device) * 128).clamp(1, 128)
            means = groups.float().sum(3) / counts[None, None, :, None]
            vp = (groups.float() - means.unsqueeze(3)).to(v.dtype).reshape_as(vp)
        else:
            means = (
                torch.empty(0, device=v.device, dtype=torch.float32)
                if getattr(extension(), "supports_empty_means", False)
                else torch.zeros(b, h, padded // 128, d, device=v.device, dtype=torch.float32)
            )
        v4, vs = scale_and_quant_fp4_transpose(vp.contiguous())
    if not fused_qk:
        q4, qs = scale_and_quant_fp4(qp)
        k4, ks = scale_and_quant_fp4_permute(kp)
    out = extension().fwd(
        q4,
        k4,
        v4,
        qs,
        ks,
        vs,
        delta,
        kn,
        None,
        128**-0.5,
        False,
        True,
        q.dtype == torch.bfloat16,
        means.contiguous(),
        *prepared[8:] if inline else (),
    )[0]
    return out[:, :, :qn].contiguous()


def expcast_fp4_reference(scores, reference):
    """Independent Appendix-B probability encoding, scores in log2 units."""
    from nunchaku.quantization.svdq_fp4 import fp4_codes, fp4_values

    z = scores.float() - reference
    t = (32 * z + 480).round().clamp_min(0)
    t = torch.where(torch.isfinite(z), t, 0).to(torch.int32)
    groups = t.reshape(*t.shape[:-1], -1, 16)
    scale_byte = ((groups.amax(-1).clamp_min(144) + 3) // 4 - 28).to(torch.uint8)
    scale = scale_byte.view(torch.float8_e4m3fn).float()
    bits = (32 * groups + 14336 - 128 * scale_byte.int().unsqueeze(-1)).to(torch.int16)
    normalized = torch.where(groups > 0, bits.view(torch.float16).float(), 0)
    return (fp4_values(fp4_codes(normalized)) * scale.unsqueeze(-1)).reshape_as(scores)
