"""Differentiable block agrees with inference and reaches all four FP4 backwards."""

import os
import sys
import types
from pathlib import Path

import pytest
import torch

if not os.environ.get("H3_COMFY"):
    pytest.skip("Set H3_COMFY to the pinned H3 checkout", allow_module_level=True)
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "examples/h3"), os.environ["H3_COMFY"]]
from runtime import eager_mlp  # noqa: E402
from train_fourtune import train_attention, train_block  # noqa: E402

from nunchaku.models.fourtune import FourTuneLinear  # noqa: E402
from nunchaku.quantization.svdq_fp4 import convert_linear  # noqa: E402


def test_fourtune_h3_block_forward_and_backward():
    import comfy.ops
    from comfy.ldm.minimax.model import DiTBlock, rope_rotation_table

    torch.manual_seed(137)
    block = DiTBlock(
        256, 2, 128, 512, 192, 1e-5, 1e-5, dtype=torch.bfloat16, device="cuda", operations=comfy.ops.manual_cast
    )
    with torch.no_grad():
        for name, param in block.named_parameters():
            if "norm" in name:
                param.fill_(1)
            else:
                param.normal_(0, 0.02)
    block.requires_grad_(False)
    for name in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"):
        layer = block.get_submodule(name)
        parent, child = name.rsplit(".", 1)
        converted = convert_linear(layer.weight, bias=layer.bias, rank=32).layer
        setattr(block.get_submodule(parent), child, FourTuneLinear(converted, rank=16))
    block.mlp.forward = types.MethodType(eager_mlp, block.mlp)
    x = torch.randn(257, 256, device="cuda", dtype=torch.bfloat16)
    t = torch.randn(2, 192, device="cuda", dtype=torch.bfloat16)
    segments = [(0, 17, 1), (17, 52, 2), (52, 257, 3)]
    half = torch.randn(257, 32, device="cuda")
    rope = rope_rotation_table(torch.cat((half, half), -1), x.dtype)
    with torch.no_grad():
        reference = block(x.clone(), t, segments, rope)
    block.attn.forward = types.MethodType(train_attention, block.attn)
    block.forward = types.MethodType(train_block, block)
    x.requires_grad_(True)
    actual = block(x, t, segments, rope)
    relative = (actual.float() - reference.float()).norm() / reference.float().norm()
    assert relative < 0.015, relative.item()
    actual.float().square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for module in block.modules():
        if isinstance(module, FourTuneLinear):
            assert module.calls["backward"] == 1
            assert module.lora_up.grad is not None and torch.isfinite(module.lora_up.grad).all()
            assert module.lora_up.grad.norm() > 0
