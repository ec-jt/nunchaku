"""Numerical checks for the experimental converter and fused CUDA path."""

import pytest
import torch

from nunchaku.quantization.svdq_fp4 import convert_linear, fp4_codes, fp4_values


def test_fp4_rounding():
    x = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 9.0])
    expected = torch.tensor([0.0, 0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0])
    torch.testing.assert_close(fp4_values(fp4_codes(x)), expected)
    torch.testing.assert_close(fp4_values(fp4_codes(-x)), -expected)


def activation_reference(x, smooth):
    xs = (x / smooth).to(x.dtype).float().reshape(*x.shape[:-1], -1, 16)
    raw_scale = (xs.abs().amax(-1) / 6).clamp(max=448)
    safe_scale = raw_scale.clamp_min(1e-30)
    codes = fp4_codes(xs / safe_scale.unsqueeze(-1))
    return (fp4_values(codes) * raw_scale.to(torch.float8_e4m3fn).float().unsqueeze(-1)).flatten(-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("rank", [0, 32])
def test_fused_matches_unpacked_reference(rank):
    torch.manual_seed(42)
    x = torch.randn(259, 512, device="cuda", dtype=torch.bfloat16)
    x[:, :8] *= 8
    weight = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 0.03
    bias = torch.randn(256, device="cuda", dtype=torch.bfloat16)
    converted = convert_linear(weight, bias, x.float().abs().amax(0), rank=rank, keep_reference=True)
    layer, ref = converted.layer, converted.reference
    ax = activation_reference(x, ref["smooth"])
    expected = ax @ ref["residual"].T
    expected += bias.float()
    expected += (x.float() @ ref["down"].float().T) @ ref["up"].float().T
    actual = layer(x).float()
    relative_error = (actual - expected).norm() / expected.norm()
    assert torch.isfinite(actual).all()
    assert relative_error < 0.012, relative_error.item()
    # A checkpoint load must preserve the per-channel outer scaling.
    clone = type(layer)(512, 256, rank=max(rank, 16), precision="nvfp4", device="cuda")
    clone.load_state_dict(layer.state_dict())
    torch.testing.assert_close(clone(x), layer(x), rtol=0, atol=0)
    output = torch.empty(1, 259, 256, device="cuda", dtype=x.dtype)
    result = layer(x.unsqueeze(0), output=output)
    assert result.data_ptr() == output.data_ptr()
    torch.testing.assert_close(result.squeeze(0), layer(x), rtol=0, atol=0)


def test_zero_weights_and_invalid_alignment():
    result = convert_linear(torch.zeros(128, 128, dtype=torch.bfloat16), rank=0, keep_reference=True)
    assert result.metrics["relative_weight_rmse"] == 0
    assert torch.isfinite(result.reference["reconstructed"]).all()
    with pytest.raises(ValueError, match="divisible"):
        convert_linear(torch.zeros(127, 128, dtype=torch.bfloat16))


def test_large_activation_scale_headroom():
    torch.manual_seed(13)
    weight = torch.randn(128, 128, dtype=torch.bfloat16) * 0.01
    maxima = torch.linspace(100, 100000, 128)
    for smoothing in (False, True):
        result = convert_linear(weight, activation_max=maxima, rank=0, channel_smoothing=smoothing, keep_reference=True)
        effective_max = (maxima / result.reference["smooth"].float()).max()
        assert effective_max < 6 * 448 * 0.51


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_token_shards_match_unsharded_linear():
    torch.manual_seed(19)
    x = torch.randn(137, 512, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(256, 512, device="cuda", dtype=torch.bfloat16) * 0.03
    layer = convert_linear(weight, activation_max=x.float().abs().amax(0), rank=32).layer
    whole = layer(x).float()
    sharded = torch.cat([layer(part) for part in x.split(35)]).float()
    assert (whole - sharded).norm() / whole.norm() < 0.01
