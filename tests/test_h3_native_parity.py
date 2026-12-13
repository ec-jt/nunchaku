"""Native branch rounding and exact-cache task/schedule boundaries."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parents[1] / "examples/h3"))
from exact_adaln import CachedAdaLNLinear, guard_request, lookup_time_embedding  # noqa: E402
from pdd_arithmetic import SeparatePDDLinear  # noqa: E402


@pytest.mark.parametrize("outputs", [(32,), (16, 24, 8)])
def test_separate_adapters_match_native_rounding(outputs):
    torch.manual_seed(23)
    base = torch.nn.Linear(64, sum(outputs), bias=False, dtype=torch.bfloat16)
    weight = base.weight.detach().clone()
    parts = [(torch.randn(8, 64).bfloat16() / 16, torch.randn(n, 8).bfloat16() / 16) for n in outputs]
    x = torch.randn(19, 64).bfloat16()
    expected = base(x) + torch.cat([F.linear(F.linear(x, down), up) for down, up in parts], dim=-1)
    layer = SeparatePDDLinear(base, parts)
    assert torch.equal(layer(x), expected)
    assert torch.equal(layer.weight, weight)
    merged_weight = torch.cat(
        [
            (weight.split(outputs)[i].float() + up.float() @ down.float()).bfloat16()
            for i, (down, up) in enumerate(parts)
        ]
    )
    # This case must actually exercise the rounding distinction the ablation measures.
    assert not torch.equal(F.linear(x, merged_weight), expected)


def test_cached_adaln_is_exact_and_requires_indices():
    table = torch.randn(4, 24).bfloat16()
    layer = CachedAdaLNLinear(table)
    indices = torch.tensor([[3], [0], [2], [3]])
    assert torch.equal(layer(indices), table[[3, 0, 2, 3]])
    with pytest.raises(ValueError, match="indices"):
        layer(indices.float())
    model = SimpleNamespace(_exact_adaln_rows={0.0: 0, 0.25: 3})
    assert torch.equal(lookup_time_embedding(model, [0.25, 0.0], "cpu", torch.bfloat16), torch.tensor([[3], [0]]))
    with pytest.raises(ValueError, match="outside"):
        lookup_time_embedding(model, [0.125], "cpu", torch.bfloat16)


@pytest.mark.parametrize("key", ["refs", "keyframes", "cond_video_latents", "cond_audio_latents"])
def test_exact_cache_rejects_reference_inputs(key):
    model = SimpleNamespace(_exact_adaln_sigmas=torch.linspace(1, 0, 9))
    with pytest.raises(ValueError, match="reference"):
        guard_request(model, (), {"minimax_payload": {key: [object()]}})


def test_exact_cache_rejects_changed_schedule_and_masks():
    sigmas = torch.linspace(1, 0, 9)
    model = SimpleNamespace(_exact_adaln_sigmas=sigmas)
    options = {"h3_steps": 8, "sample_sigmas": sigmas}
    guard_request(model, (), {"transformer_options": options})
    for change in ({"h3_steps": 4}, {"minimax_h3_sigma_shift_audio": 4}, {"sample_sigmas": sigmas * 0.99}):
        with pytest.raises(ValueError):
            guard_request(model, (), {"transformer_options": options | change})
    with pytest.raises(ValueError, match="Masked"):
        guard_request(model, (), {"transformer_options": options, "denoise_mask": torch.ones(1)})
    for video_mask, audio_mask in ((torch.ones(1), None), (None, torch.ones(1))):
        with pytest.raises(ValueError, match="Masked"):
            guard_request(model, (None, None, None, options, {}, video_mask, audio_mask), {})
