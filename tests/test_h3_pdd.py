"""Adapter algebra and trained-head schedule checks, independent of full H3."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples/h3"))
from pdd import ExtendedAdaLN, add_linear_adapter, pdd_head_offsets, swiglu_to_native  # noqa: E402


def test_swiglu_adapter_order_matches_diffusers():
    torch.manual_seed(7)
    x, down, up = torch.randn(3, 8), torch.randn(4, 8), torch.randn(12, 4)
    value, gate = ((x @ down.T) @ up.T).chunk(2, -1)
    native_gate, native_value = ((x @ down.T) @ swiglu_to_native(up).T).chunk(2, -1)
    torch.testing.assert_close(
        value * torch.nn.functional.silu(gate), native_value * torch.nn.functional.silu(native_gate)
    )


def test_extended_adaln_keeps_original_embedding_separate():
    torch.manual_seed(4)
    base = torch.nn.Linear(8, 24)
    down, up = torch.randn(4, 16), torch.randn(24, 4)
    layer = ExtendedAdaLN(base, down, up)
    x = torch.randn(3, 24)
    expected = base(x[:, :8]) + (x[:, 8:] @ down.T) @ up.T
    torch.testing.assert_close(layer(x), expected)
    torch.testing.assert_close(ExtendedAdaLN(base)(x), base(x[:, :8]))


@pytest.mark.parametrize("shift", [3.0, 12.0])
def test_pdd_head_offsets_equal_released_weighted_heads(shift):
    torch.manual_seed(1)
    sigma = torch.linspace(1, 0, 33, dtype=torch.float64)
    grid = shift * sigma / (1 + (shift - 1) * sigma)
    dt = -grid.diff()
    weights, biases = torch.randn(32, 7, 11), torch.randn(32, 7)
    packed, bpacked = pdd_head_offsets(weights, biases)
    offsets, boffsets = packed.reshape_as(weights), bpacked.reshape_as(biases)
    base, bbase = offsets[0].clone(), boffsets[0].clone()
    offsets[0].zero_()
    boffsets[0].zero_()
    for start in range(0, 32, 4):
        plan = (dt[start : start + 4] / dt[start : start + 4].sum()).float()
        expected = torch.einsum("n,noi->oi", plan, weights[start : start + 4])
        actual = base + torch.einsum("n,noi->oi", plan, offsets[start : start + 4])
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(bbase + plan @ boffsets[start : start + 4], plan @ biases[start : start + 4])
    # Eight Euler intervals coincide with every fourth trained boundary.
    coarse = torch.linspace(1, 0, 9, dtype=torch.float64)
    torch.testing.assert_close(grid[::4], shift * coarse / (1 + (shift - 1) * coarse))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the Nunchaku CUDA extension")
def test_fp4_pdd_rank224_preserves_residual_and_adapter_action():
    from nunchaku.quantization.svdq_fp4 import convert_linear

    torch.manual_seed(8)
    weight = torch.randn(384, 256, device="cuda", dtype=torch.bfloat16) / 16
    conversion = convert_linear(weight, rank=32)
    layer = conversion.layer.cpu()
    original_bytes = layer.qweight.clone()
    down = torch.randn(192, 256, dtype=torch.bfloat16) / 32
    up = torch.randn(384, 192, dtype=torch.bfloat16) / 32
    x = torch.randn(1024, 256, device="cuda", dtype=torch.bfloat16)
    base = layer.cuda()(x).float()
    add_linear_adapter(layer.cpu(), down, up)
    assert layer.rank == 224
    assert torch.equal(layer.qweight, original_bytes)
    expected = base + (x.float() @ down.cuda().float().T) @ up.cuda().float().T
    actual = layer.cuda()(x).float()
    relative_error = (actual - expected).norm() / expected.norm()
    assert relative_error < 0.01, relative_error.item()
