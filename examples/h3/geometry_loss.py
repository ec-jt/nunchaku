"""Paired teacher-state supervision. Requires spatial correspondence to native50."""

import torch
from motion_loss import tube
from probe_motion import perturb


def components(video, track):
    p = tube(video, track["teacher"], track["radius"])
    y = p.mean(1, keepdim=True)
    # Keep signed contrasts at three distances, including opposing contours
    # separated by the width of a small fingertip. Preserve temporal order.
    fields = {"rgb": p, "motion": y.diff(dim=0)}
    for r in (1, 3, 6):
        dx = y[:, :, :, r:] - y[:, :, :, :-r]
        dy = y[:, :, r:, :] - y[:, :, :-r, :]
        edge = torch.cat([dx.flatten(1), dy.flatten(1)], dim=1)
        fields[f"edge{r}"] = edge
        fields[f"moving{r}"] = edge.diff(dim=0)
    return fields


def reference(clean, track):
    fields = components(clean.detach(), track)
    return {k: (v, v.square().mean().sqrt().clamp_min(0.02)) for k, v in fields.items()}


def loss(video, track, target):
    values = components(video, track)
    terms = {}
    for k, (expected, scale) in target.items():
        error = (values[k] - expected) / scale
        terms[k] = ((error.square() + 0.0001).sqrt() - 0.01).mean()
    return torch.stack(list(terms.values())).mean(), terms


def corruptions(x):
    for name, changed in perturb(x):
        if name != "original":
            yield name, changed
    # Spatially contract a strip and move contours by a few pixels. Also
    # disturb motion with an alternating displacement, without cyclic wrap.
    u = torch.arange(x.shape[-1], device=x.device)
    shift = (u - x.shape[-1] // 2).float().mul(0.25).round().long().clamp(-4, 4)
    yield "pinch", x.index_select(-1, (u + shift).clamp(0, x.shape[-1] - 1))
    yield "jitter", torch.cat(
        [x[:, :, i : i + 1].index_select(-1, (u + (-1) ** i * 3).clamp(0, x.shape[-1] - 1)) for i in range(x.shape[2])],
        2,
    )
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(844), dtype=x.dtype).to(x.device)
    yield "noise", (x + noise * (5 / 255)).clamp(0, 1)


def screen(clean, track):
    ref = reference(clean, track)
    rows = {}
    for name, damaged in corruptions(clean):
        y = damaged.detach().requires_grad_()
        value, terms = loss(y, track, ref)
        derivative = torch.autograd.grad(value, y)[0]
        descent = float((derivative * (damaged - clean)).sum())
        halfway = float(loss(torch.lerp(damaged, clean, 0.5), track, ref)[0])
        restored = float(loss(clean, track, ref)[0])
        edge = float(torch.stack([v.detach() for k, v in terms.items() if k.startswith(("edge", "moving"))]).mean())
        rows[name] = dict(
            damaged=float(value.detach()), halfway=halfway, restored=restored, contour=edge, descent=descent
        )
        if not (
            float(value.detach()) > halfway > restored
            and edge > 1e-6
            and descent > 0
            and torch.isfinite(derivative).all()
        ):
            raise ValueError(f"Invalid motion supervision {name}: {rows[name]}")
    return rows
