"""Checks for calibration-to-runtime numerical agreement and decoder dispatch."""

import sys
from pathlib import Path

import pytest
import torch

from nunchaku.quantization.svdq_calibration import calibrate_linear, gram_factors


@pytest.mark.parametrize("shape", [(256, 128), (128, 256)])
def test_leading_subspace_matches_full_double_svd(shape):
    torch.manual_seed(17)
    w = torch.randn(*shape, device="cuda", dtype=torch.float64)
    down, up = gram_factors(w, 32)
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    expected = (u[:, :32] * s[:32]) @ vh[:32]
    torch.testing.assert_close(up @ down, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_upstream_calibration_matches_packed_runtime(dtype, tmp_path):
    torch.manual_seed(42)
    layer = torch.nn.Linear(128, 256, device="cuda", dtype=dtype)
    original = layer.weight.detach().clone()
    # Large activations exercise global scaling before the FP16 conversion.
    inputs = [torch.randn(1, 64, 128, dtype=dtype) * 32 for _ in range(2)]
    capture = dict(inputs=inputs, activation_max=torch.stack([x.abs().amax((0, 1)) for x in inputs]).amax(0))
    packed, metrics = calibrate_linear(layer, capture, rank=32, grids=3, iterations=4)
    assert torch.equal(layer.weight, original)
    assert max(metrics["packing_relative_rmse"]) < 0.03
    assert max(metrics["linear_relative_rmse"]) < 0.2
    assert metrics["grid_candidates"] == 5
    assert 1 <= metrics["iterations"] <= 4
    from safetensors.torch import save_file

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/h3"))
    from calibrated_runtime import read_layer

    save_file({k: v.cpu() for k, v in packed.state_dict().items()}, str(tmp_path / "layer.safetensors"))
    entry = dict(
        file="layer.safetensors",
        in_features=128,
        out_features=256,
        rank=32,
        weight_global_scale=metrics["weight_global_scale"],
    )
    clone = read_layer(tmp_path, "layer", entry).cuda()
    x = inputs[0].cuda()
    torch.testing.assert_close(clone(x), packed(x), rtol=0.015, atol=0.015)
    legacy = {k: v.cpu().clone() for k, v in packed.state_dict().items()}
    legacy["wcscales"].fill_(metrics["weight_global_scale"])
    save_file(legacy, str(tmp_path / "legacy.safetensors"))
    old_entry = dict(file="legacy.safetensors", in_features=128, out_features=256, rank=32)
    restored = read_layer(tmp_path, "layer", old_entry).cuda()
    torch.testing.assert_close(restored(x), packed(x), rtol=0.015, atol=0.015)


def test_decoder_dispatch_uses_quantized_forward():
    pytest.importorskip("comfy.ops")
    import comfy.ops

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/h3"))
    from calibrated_runtime import DecoderLinear

    from nunchaku.quantization.svdq_fp4 import convert_linear

    dense = torch.nn.Linear(128, 256, device="cuda", dtype=torch.float16)
    converted = convert_linear(dense.weight, dense.bias).layer
    layer = DecoderLinear(128, 256, rank=32, bias=True, precision="nvfp4", torch_dtype=torch.float16, device="cuda")
    layer.load_state_dict(converted.state_dict())
    x = torch.randn(1, 64, 128, device="cuda", dtype=torch.float16)
    residual = torch.randn(1, 64, 256, device="cuda", dtype=torch.float16)
    scale = torch.randn(256, device="cuda", dtype=torch.float16)
    calls = []
    handle = layer.register_forward_hook(lambda *args: calls.append(True))
    actual = comfy.ops.linear_input_act(layer, x, None, residual=residual, residual_scale=scale)
    handle.remove()
    assert calls == [True]
    expected = torch.addcmul(residual, converted(x), scale)
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.02)
