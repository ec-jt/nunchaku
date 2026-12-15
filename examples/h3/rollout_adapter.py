"""A bounded video velocity correction. Step eight always runs normally."""

import os
from pathlib import Path

import torch
import torch.nn.functional as F
from policy_common import INDICES, load, sha
from smd import sigma_grids

DIMS = 6


def delta(x, v, sigma, k, weights):
    """Spatiotemporal residuals of the predicted clean latent, BCTHW."""
    if k not in INDICES:
        raise ValueError("Unexpected intervention")
    z = x.float() - sigma * v.float()
    space = z - F.avg_pool3d(z, (1, 3, 3), 1, (0, 1, 1), count_include_pad=False)

    def high(y):
        return y - F.avg_pool3d(y, (3, 1, 1), 1, (1, 0, 0), count_include_pad=False)

    time = high(z)
    joint = high(space)
    a, b, c = weights[(k - 3) // 2].unbind()
    # Negative velocity raises the clean estimate. Limit change per element.
    return -0.015 * torch.tanh(a * space + b * time + c * joint)


def check(condition, kw, model):
    if kw["steps"] != 8 or not hasattr(model, "h3_smd_config") or os.environ.get("H3_ATTENTION") != "vc":
        raise ValueError("Expected SMD8 with VC8")
    if any(
        condition.get(n) is not None and len(condition[n])
        for n in ("refs", "keyframes", "cond_audio_latents", "cond_video_latents")
    ):
        raise ValueError("Rollout training and inference only support T2VA")


class Adapter:
    def __init__(self, path, device):
        record = load(path)
        cfg = record["config"]
        if cfg["base_sha256"] != sha(Path(os.environ["H3_SVDQ_DIT"]) / "manifest.json") or cfg["adapter_sha256"] != sha(
            __file__
        ):
            raise ValueError("Changed base or adapter")
        if tuple(cfg["indices"]) != INDICES or cfg["steps"] != 8 or cfg["vc_steps"] != 8:
            raise ValueError("Changed schedule")
        self.weights = record["weights"].to(device)
        if self.weights.shape != (2, 3) or self.weights.dtype != torch.float32 or not (self.weights.abs() <= 1).all():
            raise ValueError("Invalid correction weights")
        self.step = record["iteration"]
        self.digest = sha(path)
        self.grid = sigma_grids(device)[0]

    def sample(self, original, model, condition, *args, **kw):
        check(condition, kw, model)
        if "limit_steps" in kw:
            return original(model, condition, *args, **kw)
        request = condition["motion_request"]
        assert request["arm"] in ("control", "motion")
        kw["seed"] = request["seed"]
        enabled = request["arm"] == "motion"
        applied = []

        def update(module, inputs, kwargs, out):
            k = kwargs["transformer_options"]["h3_step"]
            if k in INDICES:
                applied.append(k)
                return [out[0].float() + delta(inputs[0][0], out[0], self.grid[k], k, self.weights), out[1]]

        handle = model.register_forward_hook(update, with_kwargs=True) if enabled else None
        try:
            result = original(model, condition, *args, **kw)
        finally:
            if handle:
                handle.remove()
        assert applied == (list(INDICES) if enabled else [])
        result["motion"] = dict(
            request=request,
            enabled=enabled,
            sha256=self.digest if enabled else None,
            iteration=self.step if enabled else 0,
            applied_indices=applied,
        )
        return result
