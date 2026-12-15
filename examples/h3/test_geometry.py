"""CPU regression tests for the opt-in SMD8 geometry experiment."""

import hashlib

import motion_study
import pytest
import torch
from audit_geometry_response import compare
from audit_geometry_separation import valley
from estimate_h3_work import report, work
from geometry_adapter import INDICES, GeometryHead, Intervention, features
from geometry_loss import screen
from test_motion_loss import sample


def test_registered_tracks_detect_blur_ghost_and_geometry():
    _, clean, track = sample()
    rows = screen(clean, track)
    assert set(rows) == {"box_3", "box_7", "double_edge", "trail_25pct", "trail_50pct", "noise", "pinch", "jitter"}
    for r in rows.values():
        assert r["damaged"] > r["halfway"] > r["restored"] == 0
        assert r["contour"] > 0 and r["descent"] > 0


def test_no_wraparound_and_zero_initialization():
    x = torch.randn(1, 24, 4, 5, 6)
    v = torch.randn_like(x)
    f = features(x, v, 0.6)
    assert f.shape == (1, 4, 5, 6, 168)
    assert torch.count_nonzero(f[:, 0, ..., 5 * 24 : 6 * 24]) == 0
    assert torch.count_nonzero(f[:, -1, ..., 6 * 24 :]) == 0
    head = GeometryHead()
    output = head(f, 3)
    assert torch.equal(output, torch.zeros_like(v))
    (v + output).square().mean().backward()
    grad = head.projection.weight.grad
    assert grad.isfinite().all() and grad.norm() > 0
    for step in (0, 1, 2, 7, 8):
        with pytest.raises(ValueError):
            head(f, step)


def make_head(tmp_path, monkeypatch, **overrides):
    monkeypatch.setenv("H3_SVDQ_DIT", str(tmp_path))
    (tmp_path / "manifest.json").write_bytes(b"base")
    config = dict(base_sha256=hashlib.sha256(b"base").hexdigest(), steps=8, vc_steps=8, indices=INDICES)
    config.update(overrides)
    head = GeometryHead()
    with torch.no_grad():
        for p in head.parameters():
            p.fill_(0.1)
    path = tmp_path / "head.pt"
    torch.save(dict(config=config, iteration=1, head=head.state_dict()), path)
    return Intervention(path, "cpu")


@pytest.mark.parametrize("bad", [dict(indices=[3]), dict(steps=9), dict(vc_steps=7), dict(base_sha256="old")])
def test_reject_incompatible_checkpoint(tmp_path, monkeypatch, bad):
    with pytest.raises(ValueError, match="base|schedule"):
        make_head(tmp_path, monkeypatch, **bad)


def test_only_4_to_7_and_no_hook_leaks(tmp_path, monkeypatch):
    head = make_head(tmp_path, monkeypatch)

    class Frozen(torch.nn.Module):
        def forward(self, state, transformer_options):
            return [torch.zeros_like(state[0]), state[1]]

    net = Frozen()
    x = torch.ones((1, 24, 4, 4, 4))
    audio = torch.ones(3)

    def rollout(model, condition, seed):
        assert seed == 37
        changed = []
        for k in range(8):
            v, a = model([x, audio], transformer_options={"h3_step": k})
            assert a is audio
            assert v.abs().max() <= 0.35
            if v.abs().max() > 0:
                changed.append(k)
        return dict(changed=changed)

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted")

    q = dict(motion_request=dict(seed=37, arm="motion"))
    result = head.sample(rollout, net, q)
    assert result["changed"] == result["motion"]["applied_indices"] == [3, 4, 5, 6]
    with pytest.raises(RuntimeError, match="interrupted"):
        head.sample(fail, net, q)
    q["motion_request"]["arm"] = "control"
    assert head.sample(rollout, net, q)["changed"] == []


def test_study_isolation(tmp_path, monkeypatch):
    monkeypatch.delenv("H3_MOTION_EXPERIMENT", raising=False)
    assert motion_study.path(tmp_path).name == "motion-aligned"
    monkeypatch.setenv("H3_MOTION_EXPERIMENT", "geometry")
    assert motion_study.path(tmp_path).name == "early-geometry"
    monkeypatch.setenv("H3_MOTION_EXPERIMENT", "unexpected")
    with pytest.raises(ValueError):
        motion_study.path(tmp_path)


def test_seam_requires_both_flanks_and_contrast():
    center = 38
    data = [80 + 2 * abs(i - center) for i in range(80)]
    assert valley(data, center, 20) == {"x": 844, "depth": 40, "width": 20}
    assert valley([80] * 80, center, 20) is None
    assert valley(list(range(80)), center, 20) is None


def test_response_decomposes_scale_and_direction():
    x = torch.tensor([1, 0])
    response = compare(x, -2 * x)
    assert response["cosine"] == -1 and response["projection_gain"] == -2
    assert compare(x, x)["relative_error"] == 0
    assert compare(x, x.flip(0))["cosine"] == 0


def test_dense_operation_count_matches_packed_layout():
    full = work(1344, 768, 124)
    small = work(832, 480, 124)
    assert full["video_tokens"] == 37 * 24 * 42
    assert small["video_tokens"] == 37 * 15 * 26
    ratio = (832 * 480) / (1344 * 768)
    for key, power in (("linear_petaops_per_step", 1), ("attention_petaops_per_step", 2)):
        assert small[key] / full[key] == pytest.approx(ratio**power)
    assert full["fifty_petaops"] / full["eight_petaops"] == pytest.approx(50 / 8)
    assert len(report()["mi355x"]) == 12
    with pytest.raises(ValueError):
        work(1344, 768, 120)
