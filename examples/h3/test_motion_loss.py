"""Small CPU tests. The actual data gate runs separately before any training."""

import motion_energy
import pytest
import torch
import torch.nn.functional as F
from motion_loss import loss, targets, tube
from probe_motion import evaluate
from probe_motion_energy import recovery


def sample():
    y = torch.zeros(1, 3, 6, 40, 60)
    for t in range(6):
        y[:, :, t, 11:26, 8 + 3 * t : 14 + 3 * t] = 0.9
        y[:, :, t, 11:26, 17 + 3 * t : 21 + 3 * t] = 0.6
    base = F.avg_pool3d(y, (1, 3, 3), stride=1, padding=(0, 1, 1)).roll(12, dims=-1)
    track = dict(
        teacher=[[t, 14 + 3 * t, 18] for t in range(6)], student=[[t, 26 + 3 * t, 18] for t in range(6)], radius=10
    )
    return base, y, track


def test_translation_matches_without_rewarping():
    _, teacher, track = sample()
    student = teacher.roll(12, dims=-1)
    reference = targets(student, teacher, track)
    assert loss(student, reference)[0].item() == 0
    assert torch.equal(tube(teacher, track["teacher"], 10), tube(student, track["student"], 10))


def test_all_degradations_are_penalized_without_appearance_anchor():
    x, y, t = sample()
    ref = targets(x, y, t)
    values = evaluate(x, ref)
    assert len(values) == 6
    assert all(min(v["change"], v["detail_change"]) > 0 for k, v in values.items() if k != "original")


def test_teachers_are_detached_and_gains_are_bounded():
    x, y, t = sample()
    x.requires_grad_()
    y.requires_grad_()
    reference = targets(x, y, t)
    score, _ = loss(x, reference)
    score.backward()
    assert y.grad is None
    assert x.grad.isfinite().all() and x.grad.norm() > 0
    assert 1 < max(reference["gains"].values()) < 1.351
    assert loss(x.detach() - 0.01 * x.grad, reference)[0] < score


@pytest.mark.parametrize("fault", ["skipped", "out-of-bounds", "missing"])
def test_track_rejection(fault):
    x, y, t = sample()
    if fault == "skipped":
        t["student"][2][0] = 3
    elif fault == "out-of-bounds":
        t["teacher"][0][1] = 0
    else:
        t["teacher"].pop()
    with pytest.raises(ValueError):
        targets(x, y, t)


def test_energy_rewards_recovering_the_original_edge():
    x, y, track = sample()
    restored = y.roll(12, dims=-1)
    x.requires_grad_()
    target = motion_energy.targets(x, y, track)
    start = motion_energy.loss(x, target)[0]
    end = motion_energy.loss(restored, target)[0]
    assert end < start
    start.backward()
    assert torch.isfinite(x.grad).all() and x.grad.norm() > 0
    assert all(v > 0 for v in recovery(y, track).values())


def test_energy_does_not_copy_the_student_phase():
    _, y, track = sample()
    x = y.roll(12, dims=-1)
    target = motion_energy.targets(x, y, track)
    # Mirror the content inside each patch, preserving its motion sequence.
    flipped = x.clone()
    r = track["radius"]
    for t, u, v in track["student"]:
        area = flipped[:, :, t, v - r : v + r, u - r : u + r]
        area.copy_(area.flip(-1))
    assert not torch.equal(x, flipped)
    assert motion_energy.loss(flipped, target)[0] < 1e-6


def test_energy_penalizes_random_grain():
    _, y, track = sample()
    x = y.roll(12, dims=-1)
    target = motion_energy.targets(x, y, track)
    noisy = (x + torch.randn(x.shape, generator=torch.Generator().manual_seed(7)) * 0.02).clamp(0, 1)
    assert motion_energy.loss(noisy, target)[0] > motion_energy.loss(x, target)[0]
