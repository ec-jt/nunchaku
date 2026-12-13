"""Three-pass packing parity and deterministic reference-preserving grouping."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/h3"))
from vc_attention import vc_attention, video_permutation
from vc_preprocess import quantize_qk, quantize_v
from vc_three_pass import quantize_qkv


@pytest.mark.parametrize("smooth", [False, True])
def test_bf16_correction_storage_is_lossless(smooth):
    torch.manual_seed(493)
    q = torch.randn(1, 2, 137, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 2, 257, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    order = torch.randperm(257, device="cuda").expand(1, 2, 257).contiguous() if smooth else None
    original = quantize_qkv(q, k, v, smooth, order)
    half = quantize_qkv(q, k, v, smooth, order, half_correction=True)
    assert half[4].dtype == torch.bfloat16 and half[4].nbytes * 2 == original[4].nbytes
    for index, (a, b) in enumerate(zip(original, half)):
        assert (
            torch.equal(a.float(), b.float()) if index == 4 else torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        )


def test_grouping_graph_keeps_cached_orders_and_reference_positions():
    torch.manual_seed(661)
    value = torch.randn(1, 2, 775, 128, device="cuda", dtype=torch.bfloat16)
    first = video_permutation(value, 65, 770, iterations=2, backend="graph")
    expected = video_permutation(value, 65, 770, iterations=2, backend="deterministic")
    alternate = value.flip(2).contiguous()
    second = video_permutation(alternate, 65, 770, iterations=2, backend="graph")
    assert torch.equal(first, expected)
    assert torch.equal(second, video_permutation(alternate, 65, 770, iterations=2, backend="deterministic"))
    assert torch.equal(second[..., :65], torch.arange(65, device="cuda").expand_as(second[..., :65]))
    assert torch.equal(second[..., 770:], torch.arange(770, 775, device="cuda").expand_as(second[..., 770:]))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("smooth", [False, True])
def test_three_pass_matches_packing_and_correction(dtype, smooth):
    torch.manual_seed(67)
    q = torch.randint(-32, 32, (1, 2, 257, 128), device="cuda").to(dtype) / 16
    k = torch.randint(-32, 32, (1, 2, 513, 128), device="cuda").to(dtype) / 16
    v = torch.randn_like(k) * 0.4
    order = torch.randperm(513, device="cuda").expand(1, 2, 513).contiguous() if smooth else None
    expected = (*quantize_qk(q, k, order), *quantize_v(v, smooth, order))
    actual = quantize_qkv(q, k, v, smooth, order)
    for index in [0, 1, 2, 3, 5, 6]:
        assert torch.equal(actual[index].view(torch.uint8), expected[index].view(torch.uint8)), index
    # Fusing all value channels changes the FP32 mean reduction tree, while
    # preserving packed operands. Check its actual numerical error separately.
    torch.testing.assert_close(actual[7], expected[7], rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(actual[4], expected[4], rtol=0.01, atol=0.002)
    again = quantize_qkv(q, k, v, smooth, order)
    assert all(torch.equal(x.view(torch.uint8), y.view(torch.uint8)) for x, y in zip(actual, again))
    old = vc_attention(q, k, v, smooth=smooth, permutation=order, native_preprocess=True, fused_qk=True)
    new = vc_attention(
        q, k, v, smooth=smooth, permutation=order, native_preprocess=True, fused_qk=True, three_pass=True
    )
    torch.testing.assert_close(new, old, rtol=0.01, atol=0.003)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_grouping_repeatability_and_reference_positions(dtype):
    torch.manual_seed(81)
    values = torch.randn(1, 3, 1667, 128, device="cuda", dtype=dtype)
    # Prefix represents text + multiple reference rows; suffix represents audio.
    start, stop = 65, 1602
    orders = [video_permutation(values, start, stop, iterations=3, backend="deterministic") for _ in range(3)]
    expected = torch.arange(values.shape[2], device="cuda").expand_as(orders[0])
    assert torch.equal(orders[0], orders[1]) and torch.equal(orders[0], orders[2])
    assert torch.equal(orders[0].sort(-1).values, expected)
    assert torch.equal(orders[0][..., :start], expected[..., :start])
    assert torch.equal(orders[0][..., stop:], expected[..., stop:])
    empty_cluster_case = torch.zeros_like(values)
    identity = video_permutation(empty_cluster_case, start, stop, iterations=3, backend="deterministic")
    assert torch.equal(identity, expected)
