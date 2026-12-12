"""SM120 VC invariants, including the quantized-normalization mean restoration."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/h3"))
from vc_attention import expcast_fp4_reference, vc_attention, video_permutation


@pytest.mark.parametrize("length", [128, 257])
def test_vc_constant_values_and_odd_tail(length):
    torch.manual_seed(17)
    q = torch.randn(1, 2, 137, 128, device="cuda", dtype=torch.bfloat16) * 0.4
    k = torch.randn(1, 2, length, 128, device="cuda", dtype=torch.bfloat16) * 0.4
    constant = torch.randn(1, 2, 1, 128, device="cuda", dtype=torch.bfloat16) * 4
    v = constant.expand_as(k).contiguous()
    previous = k.clone()
    with torch.cuda.stream(torch.cuda.Stream()):
        out = vc_attention(q, k, v)
    torch.cuda.synchronize()
    torch.testing.assert_close(k, previous, atol=0, rtol=0)
    torch.testing.assert_close(out, constant.expand_as(q), atol=0.03125, rtol=0.008)


def test_vc_dense_agreement_and_grouping():
    torch.manual_seed(19)
    q, k, v = [torch.randn(1, 2, 513, 128, device="cuda", dtype=torch.bfloat16) * 0.4 for _ in range(3)]
    v += torch.randn(1, 2, 1, 128, device="cuda", dtype=torch.bfloat16) * 2
    order = video_permutation(v, 17, 503, iterations=2)
    assert torch.equal(order[..., :17], torch.arange(17, device="cuda").expand(1, 2, 17))
    assert torch.equal(order.sort(-1).values, torch.arange(513, device="cuda").expand(1, 2, 513))
    out = vc_attention(q, k, v, permutation=order)
    expected = F.scaled_dot_product_attention(q, k, v)
    error = (out.float() - expected.float()).square().mean().sqrt() / expected.float().square().mean().sqrt()
    assert torch.isfinite(out).all() and error < 0.035, error.item()


def test_expcast_reference_preserves_probability_mass():
    scores = torch.linspace(-30, 2.4, 512, device="cuda").reshape(4, 128)
    # Every real softmax row contains a maximum near the running reference.
    scores[:, -1] = 0
    out = expcast_fp4_reference(scores, 0)
    assert torch.isfinite(out).all() and (out >= 0).all()
    assert (out[scores < -15] == 0).all()
    p = out / out.sum(-1, keepdim=True)
    torch.testing.assert_close(p.sum(-1), torch.ones(4, device="cuda"))


@pytest.mark.parametrize("smooth", [False, True])
def test_fused_v_quantization_matches_native_transpose(smooth):
    from sageattn3.api import scale_and_quant_fp4_transpose
    from vc_preprocess import quantize_v

    torch.manual_seed(91)
    v = (torch.randint(-64, 64, (1, 2, 257, 128), device="cuda").bfloat16() / 16).contiguous()
    permutation = torch.randperm(257, device="cuda").expand(1, 2, 257).contiguous()
    ordered = v.gather(2, permutation.unsqueeze(-1).expand_as(v))
    padded = F.pad(ordered, (0, 0, 0, 127))
    groups = padded.reshape(1, 2, 3, 128, 128)
    means = groups.float().sum(3) / torch.tensor([128, 128, 1], device="cuda")[None, None, :, None]
    if smooth:
        padded = (groups.float() - means.unsqueeze(3)).bfloat16().reshape_as(padded)
    reference_q, reference_s = scale_and_quant_fp4_transpose(padded)
    q, s, m = quantize_v(v, smooth, permutation)
    assert torch.equal(q, reference_q)
    assert torch.equal(s.view(torch.uint8), reference_s.view(torch.uint8))
    if smooth:
        torch.testing.assert_close(m, means, rtol=0, atol=0)
    q_input = torch.randn(1, 2, 131, 128, device="cuda", dtype=torch.bfloat16) * 0.4
    k = torch.randn_like(v) * 0.4
    eager = vc_attention(q_input, k, v, smooth=smooth, permutation=permutation)
    native = vc_attention(q_input, k, v, smooth=smooth, permutation=permutation, native_preprocess=True)
    torch.testing.assert_close(native, eager, rtol=0.01, atol=0.003)
