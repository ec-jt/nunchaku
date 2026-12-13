"""Native BF16 operator boundaries, optional-kernel equivalence and route isolation."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples/h3"))
from native_arithmetic import enable_arithmetic, gated_residual, rotary  # noqa: E402


def test_native_residual_exercises_intermediate_rounding():
    torch.manual_seed(37)
    x, y, g = [torch.randn(19, 128).bfloat16() for _ in range(3)]
    expected = x + y * g
    fused_math = x.clone().addcmul_(y, g)
    assert not torch.equal(expected, fused_math)
    assert torch.equal(gated_residual(x.clone(), g, y, [(0, 19, torch.arange(19))]), expected)


def test_arithmetic_requires_guarded_t2va_model():
    untouched = SimpleNamespace(blocks=[])
    assert enable_arithmetic(untouched, "port") is untouched
    assert not hasattr(untouched, "h3_arithmetic_config")
    with pytest.raises(ValueError, match="guarded"):
        enable_arithmetic(untouched, "both")
    with pytest.raises(ValueError, match="Unknown"):
        enable_arithmetic(untouched, "invalid")


def test_arithmetic_patch_is_local_to_the_selected_model():
    class Block(torch.nn.Module):
        def forward(self, x):
            return x

    blocks = [Block(), Block()]
    selected = SimpleNamespace(blocks=[blocks[0]], h3_exact_adaln_config={"nfe": 8}, pdd_config={"nfe": 8})
    original = blocks[1].forward.__func__
    enable_arithmetic(selected, "residual")
    assert blocks[1].forward.__func__ is original
    assert not hasattr(blocks[1], "h3_arithmetic_config")
    assert blocks[0].forward.__func__ is not original
    with pytest.raises(ValueError, match="Reload"):
        enable_arithmetic(selected, "port")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA native arithmetic kernels")
@pytest.mark.parametrize("tokens", [17, 4097])
def test_native_rotary_kernel_matches_released_operator(tokens):
    from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb
    from native_arithmetic_kernels import rotary_into

    torch.manual_seed(tokens)
    x = torch.randn(tokens, 56, 128, device="cuda", dtype=torch.bfloat16)
    angles = torch.randn(tokens, 48, device="cuda")
    co, si = angles.cos(), angles.sin()
    table = torch.stack((co, -si, si, co), -1).reshape(1, tokens, 1, 48, 2, 2).bfloat16()
    expected = _apply_rotary_emb(x[None], co.repeat(1, 2), si.repeat(1, 2))[0]
    packed = torch.zeros(tokens, 3, 56, 128, device="cuda", dtype=x.dtype)
    rotary_into(x, table, packed[:, 1])
    assert torch.equal(rotary(x, table), expected)
    assert torch.equal(packed[:, 1], expected)
    assert torch.count_nonzero(packed[:, [0, 2]]) == 0
    assert torch.equal(packed[:, 1, :, 96:], x[:, :, 96:])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA native arithmetic kernels")
@pytest.mark.parametrize("per_token", [False, True])
def test_native_residual_kernel_matches_both_rounding_boundaries(per_token):
    from native_arithmetic_kernels import residual

    torch.manual_seed(54)
    x, y = [torch.randn(8197, 256, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    gate = torch.randn(x.shape if per_token else (256,), device="cuda", dtype=torch.bfloat16)
    expected = x + y * gate
    assert torch.equal(residual(x.clone(), y, gate), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA packet kernels")
@pytest.mark.parametrize("tokens,world,start,stop", [(17, 7, 0, 4), (4097, 7, 4, 8), (19, 2, 0, 28)])
def test_native_rotary_packet_matches_separate_operations(tokens, world, start, stop):
    from native_arithmetic import normalize_qk, prepare_qk
    from native_arithmetic_packet import pack
    from transport_kernels import pack_int8

    torch.manual_seed(tokens)
    qkv = torch.randn(tokens, 3, 56, 128, device="cuda", dtype=torch.bfloat16)
    module = SimpleNamespace(
        head_dim=128,
        h3_arithmetic_config={"implementation": "fused"},
        q_norm=SimpleNamespace(weight=torch.randn(128, device="cuda", dtype=torch.bfloat16), eps=1e-5),
        k_norm=SimpleNamespace(weight=torch.randn(128, device="cuda", dtype=torch.bfloat16), eps=1e-5),
    )
    angles = torch.randn(tokens, 48, device="cuda")
    co, si = angles.cos(), angles.sin()
    rope = torch.stack((co, -si, si, co), -1).reshape(1, tokens, 1, 48, 2, 2).bfloat16()
    normalized = normalize_qk(module, qkv)
    expected_qkv = prepare_qk(module, qkv.clone(), rope)
    view = expected_qkv.reshape(tokens, 3, world, 56 // world, 128).permute(2, 0, 1, 3, 4)
    expected = pack_int8(view[:, :, :, start:stop])
    actual = pack(qkv, normalized, rope, world, start, stop)
    assert torch.equal(actual, expected)
    # A different prefilled destination must preserve every payload, scale and padding byte.
    supplied = torch.full_like(actual, 255)
    assert torch.equal(pack(qkv, normalized, rope, world, start, stop, supplied), expected)
