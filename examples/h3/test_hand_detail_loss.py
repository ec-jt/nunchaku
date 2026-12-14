"""Loss checks target the failure modes motivating the hand-detail study."""

import pytest
import torch
import torch.nn.functional as F
from hand_detail_loss import (
    curated_windows,
    decoded_objective,
    endpoint_anchor,
    image_terms,
    latent_region_mask,
    tile_layout,
    windows_for_region,
)


def moving_pattern():
    clip = torch.zeros(1, 3, 6, 32, 48)
    for t in range(6):
        for finger in range(4):
            clip[:, :, t, 6:25, 5 + finger * 8 + t : 8 + finger * 8 + t] = 1
    return clip


def test_blurred_fingers_increase_detail_loss():
    target = moving_pattern()
    blur = F.avg_pool3d(target, (1, 5, 5), stride=1, padding=(0, 2, 2))
    exact, blurred = image_terms(target, target), image_terms(blur, target)
    assert decoded_objective(exact) == 0
    assert blurred["edge"] > 0.05
    assert decoded_objective(blurred) > decoded_objective(exact)


def test_freezing_motion_is_penalized():
    target = moving_pattern()
    frozen = target[:, :, :1].expand_as(target)
    terms = image_terms(frozen, target)
    assert terms["temporal"] > 0.05
    assert terms["edge_motion"] > 0.05


def test_ghost_contours_are_penalized_with_finite_gradients():
    target = moving_pattern()
    ghost = ((target + target.roll(2, -1)) * 0.5).requires_grad_(True)
    loss = decoded_objective(image_terms(ghost, target))
    loss.backward()
    assert torch.isfinite(ghost.grad).all() and ghost.grad.norm() > 0
    assert loss > 0


def test_native_windows_exclude_blends_and_keep_adjacent_frames():
    windows = windows_for_region(dict(box=[500, 240, 850, 550], frames=[24, 51]))
    assert windows
    for window in windows:
        assert 5 <= window["chunk_frames"][0] < window["chunk_frames"][1] <= 17
        assert window["global_frames"][0] >= 24 and window["global_frames"][1] <= 51
        assert window["global_frames"][1] - window["global_frames"][0] >= 4
        assert 500 <= window["global_box"][0] < window["global_box"][2] <= 850
        assert 240 <= window["global_box"][1] < window["global_box"][3] <= 550
    assert [r[0] for r in tile_layout(768)] == [0, 160, 336, 512]
    assert [r[0] for r in tile_layout(1344)] == [0, 176, 352, 528, 704, 896, 1088]


def test_invalid_curation_is_rejected():
    with pytest.raises(ValueError):
        windows_for_region(dict(box=[-1, 0, 100, 100], frames=[0, 30]))
    with pytest.raises(ValueError):
        image_terms(torch.zeros(1, 3, 1, 4, 4), torch.zeros(1, 3, 1, 4, 4))


def test_loss_crop_guard_rejects_broad_box_edge_windows():
    # The broad piano-hand box admitted a background-only corner during preflight.
    with pytest.raises(ValueError, match="background-only"):
        curated_windows([dict(box=[320, 420, 740, 650], frames=[5, 17])])
    region = dict(box=[432, 256, 512, 336], frames=[5, 17])
    result = curated_windows([region])
    assert len(result) == 1
    assert result[0]["global_box"] == region["box"]
    assert result[0]["global_frames"] == region["frames"]


def test_teacher_anchor_excludes_unapproved_regions():
    windows = windows_for_region(dict(box=[600, 250, 800, 450], frames=[24, 34]))
    mask = latent_region_mask(windows, "cpu")
    assert not bool(mask[:, :, :5].any())
    assert not bool(mask[:, :, 10:].any())
    target = torch.ones(1, 24, 37, 48, 84)
    student = (target + (1 - mask) * 20).requires_grad_(True)
    loss = endpoint_anchor(student, target, mask)
    assert loss == 0
    loss.backward()
    assert not bool(student.grad.any())
