"""Independent numerical checks for DeltaQuant/FourTune building blocks."""

import pytest
import torch
import torch.nn.functional as F

from nunchaku.models.fourtune import FourTuneLinear
from nunchaku.quantization.deltaquant import DeltaQuantLinear, core_gemm, cube_decompose, quantize_core
from nunchaku.quantization.research_fp4 import pack_lowrank_activation, unpack_channels, unpack_layer
from nunchaku.quantization.svdq_fp4 import convert_linear


def example():
    torch.manual_seed(31)
    w = torch.randn(384, 512, device="cuda", dtype=torch.bfloat16) * 0.03
    amax = torch.rand(512, device="cuda") * 7 + 1
    return convert_linear(w, activation_max=amax, rank=32, keep_reference=True)


def test_packed_reconstruction():
    converted = example()
    unpacked = unpack_layer(converted.layer)
    for key in ["residual", "smooth", "down", "up"]:
        torch.testing.assert_close(unpacked[key], converted.reference[key], rtol=1e-6, atol=1e-7)


def test_packed_core_gemm_uneven_rows():
    converted = example()
    layer = converted.layer
    state = unpack_layer(layer)
    x = torch.randn(35, 512, device="cuda", dtype=torch.bfloat16)
    core, scales = quantize_core(x, state["smooth"])
    actual = core_gemm(core, scales, layer, unpack_channels(layer.wcscales))
    decoded = (core.float().reshape(35, -1, 64) * scales.unsqueeze(-1)).reshape(35, 512).bfloat16()
    expected = F.linear(decoded, state["residual"].bfloat16())
    error = (actual.float() - expected.float()).norm() / expected.float().norm()
    assert error < 0.012, error.item()


def test_lowrank_activation_layout_and_complete_delta_path():
    converted = example()
    base = converted.layer
    state = unpack_layer(base)
    x = torch.randn(529, 512, device="cuda", dtype=torch.bfloat16)
    packed, scales, lowrank = base.quantize(x)
    expected = pack_lowrank_activation(F.linear(x.float(), state["down"].float()), lowrank.shape[0])
    torch.testing.assert_close(lowrank, expected, rtol=2e-4, atol=1e-5)
    delta = DeltaQuantLinear(base)
    y = delta(x, video_start=4, geometry=(5, 3, 35), step=7)
    ref = F.linear(x.float() / state["smooth"].float(), state["residual"])
    ref += F.linear(F.linear(x.float(), state["down"].float()), state["up"].float())
    assert (y.float() - ref).norm() / ref.norm() < 0.1


@pytest.mark.parametrize("cube", [(4, 1, 4), (4, 2, 8)])
def test_partial_cubes_do_not_include_padding(cube):
    x = torch.arange(5 * 3 * 7, device="cuda", dtype=torch.float32)[:, None].expand(-1, 128).contiguous()
    core, ids = cube_decompose(x, (5, 3, 7), cube)
    for i in ids.unique():
        torch.testing.assert_close(core[i], x[ids == i].mean(0), rtol=1e-7, atol=1e-5)


def test_fourtune_exact_weight_transpose_and_gradients():
    layer = FourTuneLinear(example().layer, rank=16)
    a = unpack_layer(layer.forward_layer)
    b = unpack_layer(layer.backward_layer)
    torch.testing.assert_close(a["residual"].T, b["residual"], rtol=0, atol=0)
    x = torch.randn(192, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(192, 384, device="cuda", dtype=torch.bfloat16) * 1e-5
    y = layer(x)
    (y.float() * g.float()).sum().backward()
    reference = (g.float() @ a["residual"]) / a["smooth"].float() + (g.float() @ a["up"].float()) @ a["down"].float()
    relative = (x.grad.float() - reference).norm() / reference.norm()
    assert torch.isfinite(x.grad).all() and relative < 0.2, relative.item()
    assert layer.lora_up.grad is not None and layer.lora_up.grad.norm() > 0
    assert layer.lora_down.grad is not None
    assert all(p.grad is None for p in layer.forward_layer.parameters())
    assert all(p.grad is None for p in layer.backward_layer.parameters())


def test_fourtune_real_optimizer_updates_only_adapter():
    layer = FourTuneLinear(example().layer, rank=16)
    optimizer = torch.optim.AdamW([layer.lora_down, layer.lora_up], lr=0.01, weight_decay=0)
    x = torch.randn(128, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    target = torch.randn(128, 384, device="cuda", dtype=torch.bfloat16) * 0.1
    frozen = layer.forward_layer.qweight.clone()
    losses = []
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        loss = (layer(x).float() - target.float()).square().mean()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], losses
    torch.testing.assert_close(layer.forward_layer.qweight, frozen, rtol=0, atol=0)


def test_fourtune_checkpoint_preserves_scalar_and_adapters():
    layer = FourTuneLinear(example().layer, rank=16)
    state = layer.state_dict()
    restored = FourTuneLinear(example().layer, rank=16)
    restored.forward_layer.wtscale = 123.0
    restored.backward_layer.wtscale = 456.0
    restored.load_state_dict(state)
    assert restored.forward_layer.wtscale == layer.forward_layer.wtscale
    assert restored.backward_layer.wtscale == layer.backward_layer.wtscale
    for key in ("lora_down", "lora_up"):
        torch.testing.assert_close(getattr(restored, key), getattr(layer, key), rtol=0, atol=0)


@pytest.mark.parametrize("step", [0, 7])
def test_native_delta_preparation_and_packing(step):
    from nunchaku.quantization.deltaquant_kernels import prepare

    base = example().layer
    state = unpack_layer(base)
    x = torch.randn(529, 512, device="cuda", dtype=torch.bfloat16)
    cube = (4, 1, 4) if step == 0 else (4, 2, 8)
    core, core8, cs, q, scales, lora = prepare(x, state["smooth"], state["down"].float(), 4, (5, 3, 35), cube)
    refcore, ids = cube_decompose(x[4:], (5, 3, 35), cube)
    torch.testing.assert_close(core, refcore, rtol=0, atol=0.00390625)
    delta = x.clone()
    delta[4:] -= core[ids]
    refq, refs, _ = base.quantize(delta)
    # Bitwise packed bytes exercise the physical MMA activation/scale layouts.
    # The upstream zero-scale padding casts 0/0 to FP4 code 7; our padding
    # explicitly stores zero. Both represent zero, so compare live rows.
    m = torch.arange(x.shape[0], device=x.device)[:, None]
    k = torch.arange(x.shape[1] // 2, device=x.device)[None, :] * 2
    lane = (m % 8) * 4 + (k % 32) // 8
    word = (k % 64) // 32 * 2 + (m % 16) // 8
    index = (
        ((((m // 256) * (x.shape[1] // 64) + k // 64) * 8 + (m % 256) // 32) * 2 + (m % 32) // 16) * 512
        + lane * 16
        + word * 4
        + (k % 8) // 2
    )
    assert torch.equal(q.flatten()[index], refq.flatten()[index])
    assert torch.equal(scales.view(torch.uint8), refs.view(torch.uint8))
    refl = pack_lowrank_activation(F.linear(x.float(), state["down"].float()), lora.shape[0])
    torch.testing.assert_close(lora, refl, rtol=2e-4, atol=1e-5)
    eager = DeltaQuantLinear(base)(x, video_start=4, geometry=(5, 3, 35), step=step)
    native = DeltaQuantLinear(base, native_prepare=True)(x, video_start=4, geometry=(5, 3, 35), step=step)
    assert (native.float() - eager.float()).norm() / eager.float().norm() < 0.005


@pytest.mark.parametrize("arithmetic", ["fp4", "fp8"])
def test_native_low_bit_core_variants(arithmetic):
    base = example().layer
    x = torch.randn(529, 512, device="cuda", dtype=torch.bfloat16)
    ref = DeltaQuantLinear(base, native_prepare=True)(x, video_start=4, geometry=(5, 3, 35), step=7)
    out = DeltaQuantLinear(base, core_arithmetic=arithmetic, native_prepare=True)(
        x, video_start=4, geometry=(5, 3, 35), step=7
    )
    assert torch.isfinite(out).all()
    assert (out.float() - ref.float()).norm() / ref.float().norm() < 0.05


def test_native_fp6_core_variant():
    import os

    if not os.environ.get("H3_FP6_CUTLASS"):
        pytest.skip("Set H3_FP6_CUTLASS for the native SM120 FP6 test")
    base = example().layer
    x = torch.randn(529, 512, device="cuda", dtype=torch.bfloat16)
    ref = DeltaQuantLinear(base, native_prepare=True)(x, video_start=4, geometry=(5, 3, 35), step=7)
    out = DeltaQuantLinear(base, core_arithmetic="fp6", native_prepare=True)(
        x, video_start=4, geometry=(5, 3, 35), step=7
    )
    assert torch.isfinite(out).all()
    assert (out.float() - ref.float()).norm() / ref.float().norm() < 0.05


def test_delta_checkpoint_preserves_core_precision_and_scalar():
    candidate = DeltaQuantLinear(example().layer, core_arithmetic="fp4", native_prepare=True)
    candidate.base.wtscale = 0.125
    restored = DeltaQuantLinear(example().layer, core_arithmetic="fp4")
    restored.load_state_dict(candidate.state_dict())
    assert restored.base.wtscale == 0.125 and restored.native_prepare
    mismatch = DeltaQuantLinear(example().layer, core_arithmetic="fp8")
    with pytest.raises(ValueError, match="same core precision"):
        mismatch.load_state_dict(candidate.state_dict())
