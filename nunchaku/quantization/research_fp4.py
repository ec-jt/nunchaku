"""Explicit packed NVFP4 inspection and transposable block quantization.

These helpers run during conversion/diagnostics, never secretly inside GEMM.
"""

import torch

from nunchaku.lora.flux.packer import NunchakuWeightPacker
from nunchaku.models.linear import SVDQW4A4Linear
from nunchaku.quantization.svdq_fp4 import fp4_codes, fp4_values


def unpack_channels(packed):
    return packed.reshape(-1, 8, 4, 2, 2).transpose(2, 3).reshape(-1)


def pack_lowrank_activation(x, padded_rows):
    """Pack FP32 [M,R] into lora.cuh's 256-row, 16-rank MMA accumulator layout."""
    m, r = x.shape
    if padded_rows < m or padded_rows % 256 or r % 16:
        raise ValueError("Invalid low-rank activation padding/alignment")
    padded = torch.nn.functional.pad(x, (0, 0, 0, padded_rows - m))
    return (
        padded.reshape(padded_rows // 256, 8, 2, 2, 8, r // 16, 2, 4, 2)
        .permute(0, 5, 1, 2, 6, 3, 8, 4, 7)
        .contiguous()
        .reshape(padded_rows, r)
    )


def unpack_codes(layer):
    n, k = layer.out_features, layer.in_features
    words = layer.qweight.contiguous().view(torch.int32)
    shift = torch.arange(0, 32, 4, device=words.device, dtype=torch.int32)
    codes = (words.unsqueeze(-1) >> shift) & 15
    codes = codes.reshape(n // 128, k // 64, 1, 8, 8, 4, 2, 2, 1, 8)
    return codes.permute(0, 3, 6, 4, 8, 1, 2, 7, 5, 9).reshape(n, k)


def unpack_micro(layer):
    n, k = layer.out_features, layer.in_features
    raw = layer.wscales.view(torch.uint8).reshape(n // 128, k // 64, 1, 8, 4, 4, 4)
    return raw.permute(0, 2, 5, 4, 3, 1, 6).contiguous().view(torch.float8_e4m3fn).reshape(n, k // 16).float()


@torch.no_grad()
def unpack_layer(layer):
    packer = NunchakuWeightPacker(4)
    residual = fp4_values(unpack_codes(layer)).reshape(layer.out_features, -1, 16) * unpack_micro(layer).unsqueeze(-1)
    residual = residual.reshape(layer.out_features, layer.in_features)
    residual *= unpack_channels(layer.wcscales).float().unsqueeze(-1) * layer.wtscale
    return dict(
        residual=residual,
        smooth=unpack_channels(layer.smooth_factor),
        down=packer.unpack_lowrank_weight(layer.proj_down, down=True),
        up=packer.unpack_lowrank_weight(layer.proj_up, down=False),
        bias=None if layer.bias is None else unpack_channels(layer.bias),
    )


@torch.no_grad()
def pack_residual(codes, micro, global_scale, dtype, *, smooth=None, down=None, up=None, bias=None):
    n, k = codes.shape
    rank = 16 if down is None else down.shape[0]
    layer = SVDQW4A4Linear(
        k, n, rank=rank, bias=bias is not None, precision="nvfp4", torch_dtype=dtype, device=codes.device
    )
    packer = NunchakuWeightPacker(4)
    layer.qweight.copy_(packer.pack_weight(codes.int()))
    layer.wscales.copy_(packer.pack_scale(micro.to(dtype), 16))
    layer.wcscales.fill_(1)
    if smooth is None:
        smooth = torch.ones(k, device=codes.device, dtype=dtype)
    layer.smooth_factor.copy_(packer.pack_scale(smooth.to(dtype), -1))
    layer.smooth_factor_orig.copy_(layer.smooth_factor)
    if down is None:
        layer.proj_down.zero_()
        layer.proj_up.zero_()
    else:
        layer.proj_down.copy_(packer.pack_lowrank_weight(down.to(dtype), down=True))
        layer.proj_up.copy_(packer.pack_lowrank_weight(up.to(dtype), down=False))
    if bias is not None:
        layer.bias.copy_(packer.pack_scale(bias.to(dtype), -1))
    layer.wtscale = float(global_scale)
    return layer.eval().requires_grad_(False)


@torch.no_grad()
def square_quantize(residual):
    """One E4M3 scale per 16x16 tile: transpose preserves every represented weight."""
    n, k = residual.shape
    if n % 128 or k % 128:
        raise ValueError("Aligned 128-channel dimensions required")
    global_scale = max(float(residual.abs().max()) / (6 * 448), 1e-12)
    tiles = residual.float().reshape(n // 16, 16, k // 16, 16).permute(0, 2, 1, 3) / global_scale
    scales = (tiles.abs().amax((-1, -2)) / 6).clamp(2**-9, 448).to(torch.float8_e4m3fn).float()
    codes = fp4_codes(tiles / scales[:, :, None, None]).permute(0, 2, 1, 3).reshape(n, k)
    return codes, scales, global_scale
