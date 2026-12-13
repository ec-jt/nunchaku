"""Lossless FC1 row permutation and native projection/SwiGLU/FP4 preparation."""

import importlib
import os
import sys

import torch
import triton

from nunchaku.lora.flux.packer import NunchakuWeightPacker
from nunchaku.quantization.deltaquant_kernels import _lowrank
from nunchaku.quantization.research_fp4 import unpack_channels, unpack_codes, unpack_micro

_EXTENSION = None


@torch.no_grad()
def interleave(layer):
    """Permute a loaded module in memory; do not save it as a standard checkpoint."""
    if getattr(layer, "h3_gate_up_interleaved", False):
        return
    if layer.precision != "nvfp4" or layer.out_features % 128:
        raise ValueError("Expected aligned FP4 H3 FC1")
    half = layer.out_features // 2
    order = torch.stack([torch.arange(half), torch.arange(half) + half], dim=0)
    order = order.reshape(2, -1, 64).transpose(0, 1).reshape(-1).to(layer.qweight.device)
    packer = NunchakuWeightPacker(4)
    layer.qweight.copy_(packer.pack_weight(unpack_codes(layer).index_select(0, order).int()))
    layer.wscales.copy_(packer.pack_scale(unpack_micro(layer).index_select(0, order).to(layer.torch_dtype), 16))
    layer.wcscales.copy_(packer.pack_scale(unpack_channels(layer.wcscales).index_select(0, order), -1))
    if layer.bias is not None:
        layer.bias.copy_(packer.pack_scale(unpack_channels(layer.bias).index_select(0, order), -1))
    layer.proj_up.copy_(
        packer.pack_lowrank_weight(
            packer.unpack_lowrank_weight(layer.proj_up, down=False).index_select(0, order), down=False
        )
    )
    layer.h3_gate_up_interleaved = True


def prepare(fc1, fc2, x):
    global _EXTENSION
    if not getattr(fc1, "h3_gate_up_interleaved", False) or not hasattr(fc2, "stable_down"):
        raise ValueError("Native SwiGLU requires permuted FC1 and deterministic FC2 low rank")
    if _EXTENSION is None:
        sys.path.insert(0, os.environ["H3_MLP_BUILD"])
        _EXTENSION = importlib.import_module("h3_fused_swiglu_cuda")
    if not hasattr(fc2, "fusion_smooth"):
        fc2.register_buffer("fusion_smooth", unpack_channels(fc2.smooth_factor).contiguous(), persistent=False)
    x = x.reshape(-1, fc1.in_features)
    quantized, ascales, low = fc1.quantize(x)
    m, k = x.shape[0], fc2.in_features
    padded = quantized.shape[0]
    activated = torch.empty(m, k, device=x.device, dtype=x.dtype)
    packed = torch.empty(padded, k // 2, device=x.device, dtype=torch.uint8)
    scales = torch.empty(k // 16, padded, device=x.device, dtype=torch.float8_e4m3fn)
    lowrank = torch.empty(padded, fc2.rank, device=x.device, dtype=torch.float32)
    empty = torch.empty(0, device=x.device, dtype=x.dtype)
    _EXTENSION.forward(
        quantized,
        fc1.qweight,
        ascales,
        fc1.wscales,
        low,
        fc1.proj_up,
        fc1.bias if fc1.bias is not None else empty,
        fc1.wcscales,
        fc1.wtscale,
        fc2.fusion_smooth,
        activated,
        packed,
        scales,
    )
    _lowrank[(padded // 32,)](activated, fc2.stable_down, lowrank, m, k, fc2.rank, triton.next_power_of_2(fc2.rank))
    return packed, scales, lowrank, activated


def forward(module, x):
    packed, scales, lowrank, _ = prepare(module.fc1, module.fc2, x)
    output = torch.empty(x.numel() // x.shape[-1], module.fc2.out_features, device=x.device, dtype=x.dtype)
    return module.fc2.forward_quant(packed, scales, lowrank, output).reshape(*x.shape[:-1], module.fc2.out_features)
