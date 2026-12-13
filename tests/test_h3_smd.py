"""Released SMD schedule and precision boundaries, independent of GPU kernels."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples/h3"))
from smd import guard_smd_request, merge_released_weight, sigma_grids  # noqa: E402


def test_smd_cpu_peft_rounding():
    torch.manual_seed(37)
    base = torch.randn(256, 256).bfloat16()
    down = (torch.randn(128, 256) / 32).bfloat16()
    up = (torch.randn(256, 128) / 32).bfloat16()
    # CPU PEFT promotes its BF16 factors, then casts the delta before base.add_.
    expected = base + (up.float() @ down.float()).bfloat16()
    actual = base.clone()
    merge_released_weight(actual, down, up)
    assert torch.equal(actual, expected)
    assert not torch.equal(actual, (base.float() + up.float() @ down.float()).bfloat16())


def test_smd_schedule_contract():
    video, audio = sigma_grids()
    assert len(video) == len(audio) == 9
    assert video[0] == audio[0] == 1 and video[-1] == audio[-1] == 0
    options = {"h3_steps": 8, "sample_sigmas": video}
    guard_smd_request(None, (), {"transformer_options": options})
    for change in ({"h3_steps": 4}, {"sample_sigmas": torch.linspace(1, 0, 9)}):
        with pytest.raises(ValueError):
            guard_smd_request(None, (), {"transformer_options": options | change})
    for key in ("refs", "keyframes", "cond_video_latents", "cond_audio_latents"):
        with pytest.raises(ValueError, match="reference"):
            guard_smd_request(None, (), {"transformer_options": options, "minimax_payload": {key: [object()]}})


def test_smd_attention_calibration_matches_native_qk(monkeypatch):
    from native_arithmetic import rotary
    from nunchaku.quantization.svdq_calibration import AttentionOutput

    torch.manual_seed(58)
    tokens, heads, dim, half = 11, 2, 128, 48
    linear = torch.nn.Linear(dim, heads * dim * 3, bias=False).bfloat16()
    out = torch.nn.Linear(heads * dim, dim, bias=False).bfloat16()
    x = torch.randn(1, tokens, dim).bfloat16()
    rope = torch.randn(1, tokens, 1, half, 2, 2)
    weights = [torch.randn(dim).bfloat16() for _ in range(2)]
    seen = {}

    def attention(q, k, v):
        seen.update(q=q, k=k, v=v)
        return torch.zeros_like(v)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", attention)
    target = AttentionOutput(linear, out, heads, dim, 1e-5, *weights, native_qk=True)
    target(x, rope)
    qkv = linear(x).reshape(tokens, 3, heads, dim)
    for axis, name in enumerate(("q", "k")):
        normalized = torch.nn.functional.rms_norm(qkv[:, axis], (dim,), weights[axis], 1e-5)
        expected = rotary(normalized, rope).transpose(0, 1)[None]
        assert torch.equal(seen[name], expected)
    assert torch.equal(seen["v"], qkv[:, 2].transpose(0, 1)[None])


@pytest.mark.parametrize(
    "change",
    [
        {"format": "h3_deepcompressor_svdquant_v1"},
        {"student_adapter_sha256": "different-student"},
        {"student_nfe": 4},
        {"layers": {}},
        {"stage": "decoder"},
    ],
)
def test_smd_calibration_rejects_wrong_identity_before_mutation(tmp_path, change):
    from calibrated_runtime import apply_calibrated_dit

    def unexpected_mutation(name):
        raise AssertionError("Validation must finish before replacing any projection")

    model = SimpleNamespace(h3_smd_config={"adapter_sha256": "student"}, get_submodule=unexpected_mutation)
    manifest = dict(
        stage="dit",
        format="h3_smd_svdquant_v1",
        student_adapter_sha256="student",
        student_nfe=8,
        layers={str(i): {} for i in range(200)},
    )
    manifest.update(change)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        apply_calibrated_dit(model, tmp_path)
