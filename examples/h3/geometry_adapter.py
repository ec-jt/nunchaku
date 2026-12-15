"""Small shared video velocity head evaluated inside four of the eight SMD calls."""

import hashlib
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

INDICES = (3, 4, 5, 6)


def features(x, v, sigma):
    """Spatial and temporal context on the current clean prediction, no wraparound."""
    z = x.float() - sigma * v.float()
    p = F.pad(z, (1, 1, 1, 1, 1, 1), mode="replicate")
    dx = (p[:, :, 1:-1, 1:-1, 2:] - p[:, :, 1:-1, 1:-1, :-2]) * 0.5
    dy = (p[:, :, 1:-1, 2:, 1:-1] - p[:, :, 1:-1, :-2, 1:-1]) * 0.5
    spatial = z - F.avg_pool3d(z, (1, 3, 3), stride=1, padding=(0, 1, 1), count_include_pad=False)
    past = z - p[:, :, :-2, 1:-1, 1:-1]
    future = z - p[:, :, 2:, 1:-1, 1:-1]
    return torch.cat((z, v.float() * 0.5, dx, dy, spatial, past, future), dim=1).movedim(1, -1).contiguous()


class GeometryHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(7 * 24, 64)
        self.bias = nn.Parameter(torch.zeros(len(INDICES), 64))
        self.hidden = nn.Linear(64, 48)
        self.projection = nn.Linear(48, 24, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, f, k):
        if k not in INDICES:
            raise ValueError("Geometry update outside scheduled steps")
        x = F.silu(self.stem(f) + self.bias[k - INDICES[0]])
        x = self.projection(F.silu(self.hidden(x)))
        return (0.35 * torch.tanh(x)).movedim(-1, 1).contiguous()


class Intervention:
    def __init__(self, path, device):
        from smd import sigma_grids

        self.sha = hashlib.sha256(path.read_bytes()).hexdigest()
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.step = state["iteration"]
        config = state["config"]
        base = Path(os.environ["H3_SVDQ_DIT"]) / "manifest.json"
        if config["base_sha256"] != hashlib.sha256(base.read_bytes()).hexdigest():
            raise ValueError("Geometry checkpoint requires its original base")
        if tuple(config["indices"]) != INDICES or config["steps"] != 8 or config["vc_steps"] != 8:
            raise ValueError("Mismatched geometry schedule")
        self.head = GeometryHead().eval().requires_grad_(False)
        self.head.load_state_dict(state["head"], strict=True)
        if not all(torch.isfinite(x).all() for x in self.head.parameters()):
            raise ValueError("Nonfinite correction")
        self.head.to(device)
        self.vg = sigma_grids(device)[0]

    def sample(self, original, model, condition, *args, **kw):
        request = condition.get("motion_request")
        if request is not None:
            kw["seed"] = request["seed"]
        enabled = request is None or request["arm"] == "motion"
        applied = []

        def update(module, inputs, kwargs, out):
            k = kwargs["transformer_options"]["h3_step"]
            if k not in INDICES:
                return
            f = features(inputs[0][0], out[0], self.vg[k])
            residual = self.head(f, k)
            applied.append(k)
            return [out[0].float() + residual, out[1]]

        handle = model.register_forward_hook(update, with_kwargs=True) if enabled else None
        try:
            result = original(model, condition, *args, **kw)
        finally:
            if handle is not None:
                handle.remove()
        if applied != (list(INDICES) if enabled else []):
            raise RuntimeError("Incorrect geometry application count")
        result["motion"] = dict(
            request=request,
            enabled=enabled,
            iteration=self.step if enabled else 0,
            sha256=self.sha if enabled else None,
            applied_indices=applied,
        )
        return result
