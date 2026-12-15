"""Learn a small FP32 residual across FP4 evaluations without perturbing subsequent inputs."""

import os
from pathlib import Path

import torch
import torch.nn.functional as F
from policy_common import load, sha
from rollout_adapter import check
from smd import sigma_grids

STEPS = (3, 4, 5, 6, 7)
CAP = 0.06


def bands(x, v, sigma):
    clean = x.float() - sigma * v.float()

    def high(y, k):
        return y - F.avg_pool3d(y, k, 1, tuple(j // 2 for j in k), count_include_pad=False)

    spatial = high(clean, (1, 3, 3))
    return spatial, high(clean, (3, 1, 1)), high(spatial, (3, 1, 1))


def accumulate(state, features, w):
    a, b, c = features
    return state + w[0] * a + w[1] * b + w[2] * c


def correct(v, state, sigma):
    return v.float() - (CAP / sigma) * state.tanh()


def endpoint(features, weights, x, v, sigma):
    state = 0
    for f, w in zip(features, weights.unbind(), strict=True):
        state = accumulate(state, f, w)
    return torch.add(x, correct(v, state, sigma), alpha=-float(sigma))


class Adapter:
    def __init__(self, path, device):
        obj = load(path)
        cfg = obj["config"]
        if cfg["base_sha256"] != sha(Path(os.environ["H3_SVDQ_DIT"]) / "manifest.json") or cfg["adapter_sha256"] != sha(
            __file__
        ):
            raise ValueError("Incompatible model or adapter")
        self.steps = tuple(cfg["indices"])
        if self.steps not in (STEPS, (7,)) or cfg["steps"] != 8 or cfg["vc_steps"] != 8:
            raise ValueError("Unexpected step schedule")
        self.weights = obj["weights"].to(device)
        if (
            self.weights.shape != (len(self.steps), 3)
            or self.weights.dtype != torch.float32
            or not (self.weights.abs() <= 1).all()
        ):
            raise ValueError("Invalid residual weights")
        self.digest = sha(path)
        self.iteration = obj["iteration"]
        self.grid = sigma_grids(device)[0]

    def sample(self, original, model, condition, *args, **kw):
        check(condition, kw, model)
        if "limit_steps" in kw:
            return original(model, condition, *args, **kw)
        request = condition["motion_request"]
        assert request["arm"] in ("control", "motion")
        kw["seed"] = request["seed"]
        enabled = request["arm"] == "motion"
        state = 0
        seen = []

        def update(module, inputs, kwargs, out):
            nonlocal state
            k = kwargs["transformer_options"]["h3_step"]
            if k in self.steps:
                assert self.steps[len(seen)] == k
                features = bands(inputs[0][0], out[0], self.grid[k])
                state = accumulate(state, features, self.weights[len(seen)])
                seen.append(k)
                if k == 7:
                    return [correct(out[0], state, self.grid[k]), out[1]]

        handle = model.register_forward_hook(update, with_kwargs=True) if enabled else None
        try:
            result = original(model, condition, *args, **kw)
        finally:
            if handle:
                handle.remove()
        assert tuple(seen) == (self.steps if enabled else ())
        result["motion"] = dict(
            request=request,
            enabled=enabled,
            sha256=self.digest if enabled else None,
            iteration=self.iteration if enabled else 0,
            feature_indices=seen,
            applied_indices=[7] if enabled else [],
        )
        return result
