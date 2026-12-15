"""Tests for geometry matching, defect losses and the pose study boundaries."""

import json
from pathlib import Path

import pytest
import torch
from geometry_loss import corruptions
from motion_study import path
from pose_loss import alignment, paired_loss
from train_pose import FIRST, LABELS, TRAIN, VALID, check


def fixture():
    x = torch.arange(60)[None, None, :]
    y = torch.arange(48)[None, :, None]
    t = torch.arange(7)[:, None, None]
    # Two opposing moving edges with a gap.
    v = torch.sigmoid((x - 8 - t * 2).float()) * torch.sigmoid((23 + t * 2 - x).float())
    v = v + torch.sigmoid((x - 39 - t).float()) * torch.sigmoid((52 + t - x).float())
    return (0.18 + 0.55 * v + 0.002 * y).expand(1, 3, -1, -1, -1).contiguous()


def test_fixed_pose_and_timing():
    clip = fixture()
    assert alignment(clip, clip)["passed"]
    assert not alignment(clip.roll(13, -1), clip)["passed"]
    assert not alignment(clip.flip(2), clip)["passed"]
    assert not alignment(clip * 0, clip * 0)["passed"]


def test_loss_and_motion_gradients():
    y = fixture()
    baseline = paired_loss(y, y)
    assert abs(baseline) < 1e-6
    damages = list(corruptions(y))
    assert len(damages) == 8
    for name, x in damages:
        x = x.clone().requires_grad_()
        loss = paired_loss(x, y)
        assert torch.isfinite(loss) and float(loss.detach()) > baseline + 1e-5, name
        (g,) = torch.autograd.grad(loss, x)
        assert torch.isfinite(g).all() and g.norm() > 0, name


def test_pose_gate_refuses_changed_contract(tmp_path):
    (tmp_path / "hidden").mkdir()
    (tmp_path / "hidden/contract.json").write_text("{}")
    (tmp_path / "pose-checks.json").write_text(json.dumps(dict(contract="bad")))
    with pytest.raises(AssertionError):
        check(tmp_path)


def test_split_and_paths(monkeypatch):
    assert not set(TRAIN) & set(VALID)
    assert set(LABELS) == set(TRAIN + VALID)
    assert all(int(k.split("-")[0]) == i for i, keys in LABELS.items() for k in keys)
    assert FIRST == 34
    monkeypatch.setenv("H3_MOTION_EXPERIMENT", "pose")
    assert path(Path(".")) == Path("artifacts/pose-qat")
    monkeypatch.delenv("H3_MOTION_EXPERIMENT")
    assert path(Path(".")) == Path("artifacts/motion-aligned")
