"""Eight-step, joint H3 on-policy query coordinates and reversible row packing."""

import hashlib
import json
from pathlib import Path

import torch
from smd import raw_grid, sigma_grids

TRAIN = (0, 2, 5, 6)
VALID = (8, 9, 10)
INDICES = (3, 4, 5, 6)
MODALITIES = ("video", "audio")
FRACTION = 0.5


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    return torch.load(p, weights_only=True, map_location="cpu")


def read(p):
    return json.loads(Path(p).read_text())


def save_json(p, data):
    Path(p).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def rows(x, name):
    if name == "video":
        assert x.shape == (1, 24, 37, 48, 84)
        return x.reshape(24, 37, 24, 2, 42, 2).permute(1, 2, 4, 0, 3, 5).reshape(-1, 96).contiguous()
    if name != "audio" or tuple(x.shape) != (1, 32, 2, 207):
        raise ValueError("Unexpected modality or shape")
    return x[0].permute(1, 2, 0).reshape(-1, 32).contiguous()


def query(step, state, fraction=FRACTION):
    """Linear student segment. Raw halfway is different in each shifted noise coordinate."""
    if not 0 <= step < 8 or not 0 <= fraction <= 1:
        raise ValueError("Out of segment")
    knots = raw_grid()
    raw = knots[step] + fraction * (knots[step + 1] - knots[step])
    out = {}
    for name, shift, grid, v in zip(MODALITIES, (12, 3), sigma_grids(), ("velocity", "audio_velocity")):
        sigma = float(torch.tensor(shift * raw / (1 + (shift - 1) * raw), dtype=torch.float32))
        ds = sigma - float(grid[step])
        out[name] = torch.add(state[name].float(), state[v].float(), alpha=ds)
        out[name + "_sigma"] = sigma
        out[name + "_alpha"] = ds / float(grid[step + 1] - grid[step])
    return out


def prefix(root, iteration, i):
    if iteration == 0:
        return root / f"artifacts/early-geometry/prefix/trace-{6100+i}.pt"
    return root / f"artifacts/on-policy/rollout-{iteration}/trace-{6100+i}.pt"
