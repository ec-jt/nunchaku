"""Teacher trajectory alignment and data separation, without GPU dependencies."""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "examples/h3"))
from recovery_targets import interpolate_states, unpack_native  # noqa: E402


def test_independent_sigma_interpolation_preserves_euler_lines():
    source = torch.tensor([1.0, 0.8, 0.2, 0.0])
    target = torch.tensor([1.0, 0.9, 0.5, 0.1, 0.0])
    states = [torch.tensor([2 * s, -3 * s + 1]) for s in source]
    result, brackets = interpolate_states(states, source, target)
    torch.testing.assert_close(torch.stack(result), torch.stack([2 * target, -3 * target + 1], -1))
    assert brackets[0]["left"] == brackets[0]["right"] == 0
    assert brackets[2]["left"] == 1 and brackets[2]["right"] == 2
    assert torch.equal(result[-1], states[-1])


@pytest.mark.parametrize("source,target", [([1, 0.5, 0.5, 0], [1, 0.5, 0]), ([1, 0.5, 0], [1, 0.5, 0.1])])
def test_invalid_trajectory_grid_rejected(source, target):
    with pytest.raises(ValueError):
        interpolate_states([torch.tensor(v) for v in source], source, target)


def test_native_video_audio_unpack_roundtrip():
    video = torch.arange(24 * 37 * 48 * 84, dtype=torch.float32).reshape(1, 24, 37, 48, 84)
    audio = torch.arange(32 * 2 * 207, dtype=torch.float32).reshape(1, 32, 2, 207)
    packed_v = video.reshape(1, 24, 37, 1, 24, 2, 42, 2).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(1, -1, 96)
    packed_a = audio[0].permute(1, 2, 0).reshape(1, -1, 32)
    restored = unpack_native(packed_v, packed_a)
    assert torch.equal(restored[0], video)
    assert torch.equal(restored[1], audio)


def test_recovery_prompts_do_not_contain_original_review_scenes():
    prompts = json.loads((ROOT / "examples/h3/recovery_prompts.json").read_text())
    assert len(prompts) == len(set(prompts)) == 6
    for prompt in prompts:
        assert not any(word in prompt.lower() for word in ("violin", "guitar", "pocket watch", "blue paper bag"))
