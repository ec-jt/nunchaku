"""Native calibration unpacking and calibration-to-runtime checks."""

import pytest
import torch

from nunchaku.quantization.native_calibration import native_activation
from nunchaku.quantization.svdq_fp4 import convert_linear


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows,channels", [(73, 128), (513, 256)])
def test_native_activation_matches_identity_projection(dtype, rows, channels):
    torch.manual_seed(752)
    x = torch.randn(rows, channels, dtype=dtype, device="cuda") * 3
    x[:2] = 0
    layer = convert_linear(torch.eye(channels, dtype=dtype, device="cuda"), rank=0).layer
    actual = native_activation(x)
    torch.testing.assert_close(actual, layer(x), rtol=0.008, atol=0.008)
    assert torch.equal(actual, native_activation(x))
    assert not actual[:2].count_nonzero()


def test_native_backend_calibrates_and_reports():
    from nunchaku.quantization.svdq_calibration import calibrate_linear

    torch.manual_seed(431)
    linear = torch.nn.Linear(128, 256, device="cuda", dtype=torch.bfloat16)
    inputs = [torch.randn(1, 73, 128, dtype=torch.bfloat16) * 5 for _ in range(2)]
    capture = dict(inputs=inputs, activation_max=torch.stack([x.abs().amax((0, 1)) for x in inputs]).amax(0))
    layer, metrics = calibrate_linear(linear, capture, grids=3, iterations=3, activation_backend="native")
    assert metrics["activation_backend"] == "native"
    assert max(metrics["packing_relative_rmse"]) < 0.03
    assert torch.isfinite(layer(inputs[0].cuda())).all()


def test_lowrank_unpack_matches_projection(monkeypatch):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/h3"))
    from calibrated_runtime import CalibratedLinear

    from nunchaku.lora.flux.packer import NunchakuWeightPacker
    from nunchaku.quantization.native_calibration import unpack_lowrank

    torch.manual_seed(921)
    monkeypatch.setenv("H3_STABLE_LOWRANK", "1")
    down = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16)
    layer = CalibratedLinear(128, 128, rank=32, precision="nvfp4", device="cuda", torch_dtype=torch.bfloat16)
    layer.proj_down.data.copy_(NunchakuWeightPacker(4).pack_lowrank_weight(down, down=True))
    layer.register_buffer("stable_down", down, persistent=False)
    layer.smooth_factor.data.fill_(1)
    x = torch.randn(513, 128, device="cuda", dtype=torch.bfloat16)
    _, _, z = layer.quantize(x)
    torch.testing.assert_close(unpack_lowrank(z, len(x)), x.float() @ down.float().T, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("channel_gain", [False, True])
def test_refit_recovers_corrupted_correction_and_preserves_packed_path(channel_gain):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/h3"))
    from refit_svdquant import refit

    torch.manual_seed(831)
    weight = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16) / 10
    layer = convert_linear(weight, rank=32).layer
    with torch.no_grad():
        layer.proj_up.add_(torch.randn_like(layer.proj_up) * 0.25)
    mutable = ("proj_up", "wcscales") if channel_gain else ("proj_up",)
    original = {k: v.clone() for k, v in layer.state_dict().items() if k not in mutable}
    capture = dict(
        inputs=[torch.randn(1, 256, 128, dtype=torch.bfloat16) for _ in range(3)],
        records=[dict(split="calibration", prompt_index=i) for i in range(3)],
    )
    result = refit(layer, weight, None, capture, channel_gain=channel_gain)
    assert result["changed"]
    assert result["selected_validation_nmse"] < result["baseline_validation_nmse"] * 0.8
    assert all(torch.equal(layer.state_dict()[k], v) for k, v in original.items())
    capture["records"][2]["split"] = "heldout"
    with pytest.raises(ValueError, match="calibration split"):
        refit(layer, weight, None, capture)
