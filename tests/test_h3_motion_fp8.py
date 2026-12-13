"""Native FP8 projection and fused gate/up packing at H3 dimensions."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples/h3"))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="SM120 CUDA required")


@pytest.mark.parametrize("rows,channels,outputs", [(19, 128, 128), (5393, 7168, 5376), (73, 14336, 5376)])
def test_fp8_projection_and_padding(rows, channels, outputs):
    from motion_fp8 import MotionFP8Linear, pack_rows

    torch.manual_seed(819)
    torch.backends.cuda.matmul.allow_tf32 = False
    original = torch.nn.Linear(channels, outputs, bias=True, device="cuda", dtype=torch.bfloat16).eval()
    layer = MotionFP8Linear(original).eval()
    x = torch.randn(rows, channels, device="cuda", dtype=torch.bfloat16)
    x[0].zero_()
    q, scale = pack_rows(x)
    assert (q.float()[rows:] == 0).all() and torch.isfinite(scale).all() and (scale > 0).all()
    actual = layer(x)
    reference = original(x)
    relative = (actual.float() - reference.float()).square().mean() / reference.float().square().mean()
    assert actual.shape == reference.shape and torch.isfinite(actual).all() and relative.sqrt() < 0.06
    assert torch.equal(actual, layer(x))
    assert torch.equal(actual[0], original.bias)


@pytest.mark.parametrize("rows,channels", [(73, 128), (5393, 14336)])
def test_fused_swiglu_matches_explicit_activation(rows, channels):
    from motion_fp8 import pack_rows

    torch.manual_seed(921)
    gate_up = torch.randn(rows, channels * 2, device="cuda", dtype=torch.bfloat16)
    gate, up = gate_up.chunk(2, -1)
    eager = torch.nn.functional.silu(gate).mul(up)
    expected, scales = pack_rows(eager)
    actual, fused_scales = pack_rows(gate_up, swiglu=True)
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    assert torch.equal(fused_scales, scales)
