"""Regression tests for SMD8 joint midpoint training and reversible deployment."""

from types import SimpleNamespace

import pytest
import torch
from policy_common import INDICES, MODALITIES, TRAIN, VALID, query, rows
from policy_resident import OutputPolicy
from smd import sigma_grids
from train_policy import LIMIT, RANK, fit


def test_independent_midpoint_and_endpoints():
    s = {n: torch.tensor(2.0) for n in ("video", "audio", "velocity", "audio_velocity")}
    for k in INDICES:
        mid = query(k, s)
        for n, g in zip(MODALITIES, sigma_grids()):
            assert query(k, s, 0)[n] == s[n]
            assert query(k, s, 1)[n] == 2 + 2 * (g[k + 1] - g[k])
            assert g[k + 1] < mid[n + "_sigma"] < g[k]
        assert 0 < mid["video_alpha"] < mid["audio_alpha"] < 0.5
    with pytest.raises(ValueError):
        query(8, s)


def test_pack_order():
    v = torch.arange(24 * 37 * 48 * 84).view(1, 24, 37, 48, 84)
    a = torch.arange(32 * 2 * 207).view(1, 32, 2, 207)
    assert torch.equal(rows(v, "video")[(3 * 24 + 4) * 42 + 8], v[0, :, 3, 8:10, 16:18].flatten())
    assert torch.equal(rows(a, "audio")[207 + 83], a[0, :, 1, 83])


@pytest.mark.parametrize("name", MODALITIES)
def test_fit_sign_and_bound(name):
    gen = torch.Generator().manual_seed(2026)
    base = dict(weight=torch.randn(12, 24, generator=gen), bias=torch.zeros(12))
    target = torch.randn(12, 1, generator=gen) @ torch.randn(1, 24, generator=gen)
    data = []
    for _ in range(len(TRAIN + VALID) * len(INDICES)):
        x = torch.randn(32, 24, generator=gen)
        s = -x @ base["weight"].T
        data.append((x, s, s - x @ target.T, s))
    state, r = fit(name, data, base)
    assert state["up"].shape[1] == state["down"].shape[0] == RANK
    torch.testing.assert_close(state["merged"], base["weight"] + state["up"] @ state["down"])
    for c in r["candidates"]:
        assert c["loss"]["validation"] < c["live_loss"]["validation"] == 1.0
        assert max(c["relative_rms"]["by_scene"][: len(TRAIN)]) <= LIMIT[name] + 1e-6


def test_swaps_and_restore_even_on_failure():
    model = torch.nn.Identity()
    o = OutputPolicy.__new__(OutputPolicy)
    o.dest = None
    o.layers = {n: SimpleNamespace(weight=torch.zeros(2)) for n in MODALITIES}
    o.base = {n: torch.zeros(2) for n in MODALITIES}
    o.merged = {n: torch.ones(2) for n in MODALITIES}
    o.iteration, o.identity = 1, "test"
    model.forward = lambda *args, **kwargs: None

    def create(model, condition, seed):
        for k in range(8):
            model(torch.tensor(1), transformer_options={"h3_step": k})
            if seed == 0 and k == 4:
                raise ValueError("interrupted")
            for h in o.layers.values():
                assert torch.all(h.weight == float(k in INDICES and seed in (0, 1)))
        return {}

    for seed in [0, 1, 2]:
        condition = {"motion_request": dict(seed=seed, arm="control" if seed == 2 else "motion")}
        if seed == 0:
            with pytest.raises(ValueError, match="interrupted"):
                o.sample(create, model, condition)
        else:
            result = o.sample(create, model, condition)
            assert result["motion"]["applied_indices"] == (list(INDICES) if seed == 1 else [])
        assert not model._forward_pre_hooks
        assert all(torch.equal(o.base[n], h.weight) for n, h in o.layers.items())
