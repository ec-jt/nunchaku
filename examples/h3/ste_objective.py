"""Differentiable, track-aligned hand contours, frozen at the original pose."""

import torch
from motion_loss import rms
from rollout_objective import fields, planes, register


def curvature(y):
    # Second differences relative to contrast penalize kinks in otherwise smooth edges.
    return torch.stack([rms(y.diff(n=2, dim=j)) / rms(y.diff(dim=j)).clamp_min(0.001) for j in (-2, -1)])


def target(base, teacher, track):
    from rollout_objective import target as track_reference

    ref = track_reference(base, teacher, track)
    x = planes(base, track["student"], track["radius"])
    t = planes(teacher, track["teacher"], track["radius"])

    def contrast(y):
        return rms(y - y.mean((-2, -1), keepdim=True)).clamp_min(0.03)

    # Transfer band strength on the student's moving contour, never a differently posed hand.
    ratio = contrast(x) / contrast(t)
    refs = fields(x)
    native = fields(t)
    gains = torch.stack([(ratio * rms(b) / rms(a)).clamp(1.0, 1.30) for a, b in zip(refs, native)])
    ref.update(bands=refs, gains=gains, curvature=curvature(x))
    return ref


def objective(video, ref):
    p, offsets = register(video, ref)
    values = fields(p)
    # Keep sign and local geometry. Penalize reduced contrast and lost edge motion
    # independently so blurring cannot easily hide a displaced contour.
    terms = []
    for a, b, g in zip(values, ref["bands"], ref["gains"]):
        scale = rms(b).clamp_min(0.001)
        dist = ((a - b * g).abs() / scale).mean()
        strength = (g.log() - (rms(a).clamp_min(0.001) / scale).log()).relu()
        # Preserve edge direction even if a distortion happens to restore contrast.
        shape = 1 - ((a * b).mean() + 1e-7) / ((a.square().mean() + 1e-7) * (b.square().mean() + 1e-7)).sqrt()
        terms.append(0.24 * dist + strength + 0.55 * shape)
    noise = ((rms(p.diff(dim=2).diff(dim=3)) - ref["noise"]) * 127.5).relu().square()
    kinks = (curvature(p) - ref["curvature"] * 1.05).relu().mean()
    return torch.stack(terms).mean() + kinks + 0.04 * noise + 0.008 * offsets.diff(dim=0).square().mean()
