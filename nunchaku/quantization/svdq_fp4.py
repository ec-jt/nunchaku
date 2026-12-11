"""Experimental SVDQuant-style NVFP4 conversion for aligned linear layers.

This is a small calibration implementation, not the DeepCompressor recipe.
It uses channel smoothing, a randomized rank-r SVD, FP4 E2M1 residual
weights with FP8 E4M3 group-16 scales, and the existing fused Nunchaku kernels.
Norms, embeddings, attention and samplers are outside its scope.
"""

from dataclasses import dataclass

import torch

from ..lora.flux.packer import NunchakuWeightPacker
from ..models.linear import SVDQW4A4Linear


def fp4_codes(x: torch.Tensor) -> torch.Tensor:
    """Saturating E2M1 round-to-nearest-even, returned as unpacked nibbles."""
    boundaries = x.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    ax = x.abs().contiguous()
    codes = torch.bucketize(ax, boundaries).to(torch.int32)
    # bucketize picks the lower code at ties; odd lower codes round upward.
    tie = ax == boundaries[codes.clamp(max=6)]
    codes += (tie & (codes % 2 == 1)).to(torch.int32)
    return codes | ((x < 0).to(torch.int32) << 3)


def fp4_values(codes: torch.Tensor) -> torch.Tensor:
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=codes.device, dtype=torch.float32)
    return levels[(codes & 7).long()] * torch.where((codes & 8) != 0, -1.0, 1.0)


@dataclass
class Conversion:
    layer: SVDQW4A4Linear
    # Optional unpacked tensors are useful for independent kernel verification.
    reference: dict[str, torch.Tensor | None] | None
    metrics: dict[str, float | int]


@torch.no_grad()
def convert_linear(
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation_max: torch.Tensor | None = None,
    *,
    rank: int = 32,
    alpha: float = 0.5,
    channel_smoothing: bool = True,
    seed: int = 0,
    keep_reference: bool = False,
) -> Conversion:
    """Convert one BF16/FP16 matrix on its current device.

    ``activation_max`` must come from training/calibration prompts only.
    Rank zero is the plain FP4 control (stored with a zero rank-16 branch).
    The per-output outer scale is saved in ``wcscales``; ``wtscale`` remains
    one, so a normal state_dict round trip preserves all numerical state.
    """
    if weight.ndim != 2 or weight.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Expected a two-dimensional BF16 or FP16 weight")
    n, k = weight.shape
    if n % 128 or k % 128:
        raise ValueError("The fused kernel requires input/output dimensions divisible by 128")
    if rank < 0 or rank % 16 or rank > min(n, k):
        raise ValueError("Rank must be zero or a multiple of 16, at most min(N, K)")
    if not 0 <= alpha <= 1:
        raise ValueError("Smoothing alpha must lie in [0, 1]")
    dtype, device = weight.dtype, weight.device
    w = weight.float()
    if not torch.isfinite(w).all():
        raise ValueError("Non-finite weights")
    smooth = torch.ones(k, device=device, dtype=dtype)
    if activation_max is not None:
        amax = activation_max.to(device=device, dtype=torch.float32)
        if amax.shape != (k,) or not torch.isfinite(amax).all() or (amax < 0).any():
            raise ValueError("activation_max must contain K finite nonnegative values")
        s = torch.ones_like(amax)
        if channel_smoothing:
            s = amax.clamp_min(1e-5).pow(alpha) / w.abs().amax(0).clamp_min(1e-5).pow(1 - alpha)
            s = (s / s.median()).clamp(1 / 128, 128)
        # The activation kernel caps its E4M3 group scale at 448. H3's
        # post-SwiGLU inputs can exceed 100,000. Preserve 2x headroom using
        # a global equivalent scaling even for the plain-FP4 control.
        global_scale = ((amax / s).amax() / (6 * 448 * 0.5)).clamp_min(1)
        s *= global_scale
        smooth = s.to(dtype)
    ws = w * smooth.float()
    actual_rank = max(16, rank)
    down = torch.zeros(actual_rank, k, device=device, dtype=dtype)
    up = torch.zeros(n, actual_rank, device=device, dtype=dtype)
    if rank:
        cuda_devices = [device.index or 0] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(seed)
            u, singular, v = torch.svd_lowrank(ws, q=min(rank + 16, min(n, k)), niter=4)
        # Quantization uses X/s, but the fused low-rank path consumes X itself.
        down = (v[:, :rank].T / smooth.float()).to(dtype)
        up = (u[:, :rank] * singular[:rank]).to(dtype)
        ws -= up.float() @ (down.float() * smooth.float())
    # Outer BF16 per-channel scales keep group scales within E4M3's range.
    channel = (ws.abs().amax(1) / (6 * 448)).clamp_min(1e-12).to(dtype)
    groups = ws.reshape(n, k // 16, 16) / channel.float()[:, None, None]
    micro = (groups.abs().amax(-1) / 6).clamp(2**-9, 448).to(torch.float8_e4m3fn)
    codes = fp4_codes(groups / micro.float().unsqueeze(-1)).reshape(n, k)
    decoded = fp4_values(codes).reshape(n, k // 16, 16) * micro.float().unsqueeze(-1)
    decoded = decoded.reshape(n, k) * channel.float()[:, None]
    reconstructed = decoded / smooth.float() + up.float() @ down.float()
    relative_weight_rmse = ((reconstructed - w).square().sum() / w.square().sum().clamp_min(1e-30)).sqrt().item()
    packer = NunchakuWeightPacker(4)
    layer = SVDQW4A4Linear(
        k, n, rank=actual_rank, bias=bias is not None, precision="nvfp4", torch_dtype=dtype, device=device
    )
    layer.qweight.copy_(packer.pack_weight(codes))
    layer.wscales.copy_(packer.pack_scale(micro.to(dtype), 16))
    layer.wcscales.copy_(packer.pack_scale(channel, -1))
    packed_smooth = packer.pack_scale(smooth, -1)
    layer.smooth_factor.copy_(packed_smooth)
    layer.smooth_factor_orig.copy_(packed_smooth)
    layer.proj_down.copy_(packer.pack_lowrank_weight(down, down=True))
    layer.proj_up.copy_(packer.pack_lowrank_weight(up, down=False))
    if bias is not None:
        layer.bias.copy_(packer.pack_scale(bias.to(device=device, dtype=dtype), -1))
    layer.requires_grad_(False)
    reference = None
    if keep_reference:
        reference = dict(residual=decoded, smooth=smooth, down=down, up=up, bias=bias, reconstructed=reconstructed)
    return Conversion(
        layer,
        reference,
        {
            "rank": rank,
            "relative_weight_rmse": relative_weight_rmse,
            "smooth_min": smooth.float().min().item(),
            "smooth_max": smooth.float().max().item(),
            "parameter_bytes": sum(p.numel() * p.element_size() for p in layer.parameters()),
        },
    )
