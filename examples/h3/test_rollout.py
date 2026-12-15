"""CPU checks for rollout supervision, step coverage and reference isolation."""

from types import SimpleNamespace

import pytest
import torch
from geometry_loss import corruptions
from rollout_adapter import DIMS, check, delta
from rollout_layers import compare_states
from rollout_objective import score, target
from test_motion_loss import sample
from train_rollout import directions


def test_layer_counts_and_aggregate_norm():
    base = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 1]], dtype=torch.bfloat16)
    live = base.clone()
    live[1] += 1
    live[3, 0] -= 1
    parts = [compare_states(a, b) for a, b in zip(base.chunk(2), live.chunk(2))]
    assert (parts[0] + parts[1]).tolist() == [3, 5, 3, 2]
    assert compare_states(base, base).tolist() == [0, 5, 0, 0]


def test_translation_and_motion_controls():
    base, clean, track = sample()
    ref = target(base, clean, track)
    v = score(base, ref)
    assert all(d == [0, 0] for d in v["offsets"])
    shifted = score(torch.roll(base, 2, dims=-1), ref)
    assert all(d == [0, 2] for d in shifted["offsets"])
    assert shifted["loss"] == pytest.approx(v["loss"])
    for n, damaged in corruptions(base):
        assert score(damaged, ref)["loss"] > v["loss"], n


def test_paired_estimates_span_all_coordinates():
    u = directions().reshape(8, -1)
    assert torch.equal(u.T @ u, 8 * torch.eye(DIMS))
    x = torch.arange(DIMS).float()
    v = torch.linspace(-0.6, 0.4, DIMS)
    h = 0.18
    deriv = (((x + h * u - v) ** 2).sum(1) - ((x - h * u - v) ** 2).sum(1)) / (2 * h)
    torch.testing.assert_close(deriv @ u / len(u), 2 * (x - v), atol=3e-5, rtol=1e-5)


def test_guard(monkeypatch):
    monkeypatch.setenv("H3_ATTENTION", "vc")
    model = SimpleNamespace(h3_smd_config={})
    check({}, dict(steps=8), model)
    for field in ("refs", "keyframes", "cond_audio_latents", "cond_video_latents"):
        with pytest.raises(ValueError):
            check({field: [1]}, dict(steps=8), model)
    with pytest.raises(ValueError):
        check({}, dict(steps=7), model)
    monkeypatch.setenv("H3_ATTENTION", "sol")
    with pytest.raises(ValueError):
        check({}, dict(steps=8), model)


def test_velocity_schedule_and_zero_identity():
    x = torch.randn(1, 2, 7, 9, 9)
    v = torch.randn_like(x)
    w = torch.zeros(2, 3)
    for i in (3, 4, 5, 6):
        out = delta(x, v, 0.87, i, w)
        assert torch.equal(v + out, v)
    w[0].fill_(1.0)
    assert delta(x, v, 0.87, 3, w).abs().max() <= 0.015
    assert delta(x, v, 0.87, 4, w).abs().max() > 0
    assert delta(x, v, 0.87, 5, w).abs().max() == 0
    with pytest.raises(ValueError):
        delta(x, v, 0.1, 7, w)
