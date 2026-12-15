"""Paired tracks with teacher-guided transfer of spatial and temporal detail.

Coordinates are hand-annotated on frozen student and native50 sequences. They
are held fixed through all perturbations, gradient updates and score replays.
Teacher detail controls the gain, while the student provides phase and colour.
"""

import torch
import torch.nn.functional as F


def tube(x, points, radius):
    """Integer offsets avoid resampling blur. Each point is (local frame, x, y)."""
    if len(points) < 3 or radius < 5:
        raise ValueError("Need at least three visible patches")
    result = []
    n, h, w = x.shape[2:]
    for t, u, v in points:
        if not (0 <= t < n and radius <= u <= w - radius and radius <= v <= h - radius):
            raise ValueError(f"Track leaves inspected window: {(t,u,v)} vs {(n,h,w)}")
        result.append(x[:, :, t, v - radius : v + radius, u - radius : u + radius])
    return torch.cat(result, 0).float()


def bands(x):
    fine = x - F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)
    middle = x - F.avg_pool2d(x, 7, 1, 3, count_include_pad=False)
    return dict(fine=fine, medium=middle, change=x.diff(dim=0), moving_edges=middle.diff(dim=0))


def rms(x):
    return (x.square().mean() + 1e-9).sqrt()


def targets(base, teacher, track):
    student = track["student"]
    other = track["teacher"]
    if len(student) != len(other) or len(student) < 3:
        raise ValueError("Unpaired tracks")
    for seq in [student, other]:
        if any(b[0] != a[0] + 1 for a, b in zip(seq, seq[1:])):
            raise ValueError("Avoid skipped frames inside a short motion phase")
    x = tube(base, student, track["radius"]).detach()
    y = tube(teacher, other, track["radius"]).detach()
    bx, by = bands(x), bands(y)

    # Transfer the teacher's relative band strength, never the teacher's RGB
    # position or phase. Cap the gain to limit amplification of noise and halos.
    def contrast(z):
        return rms(z - z.mean((-2, -1), keepdim=True)).clamp_min(0.025)

    ratio = contrast(x) / contrast(y)
    gains = {k: float((ratio * rms(by[k]) / rms(bx[k]).clamp_min(0.001)).clamp(1, 1.35)) for k in bx}
    ref = {k: (v * gains[k], rms(v).clamp_min(0.003)) for k, v in bx.items()}
    return dict(student=student, radius=track["radius"], ref=ref, x=x, gains=gains)


def loss(prediction, target):
    patch = tube(prediction, target["student"], target["radius"])
    current = bands(patch)
    # Normalize by both energies. With a fixed denominator, smearing a
    # slightly phase-shifted edge can reduce squared error simply by
    # removing energy. A floor bounds gradients in nearly flat patches.
    terms = {
        k: 2 * (current[k] - value).square().mean() / (current[k].square().mean() + scale.square())
        for k, (value, scale) in target["ref"].items()
    }
    terms["appearance"] = ((patch - target["x"]) / 0.04).square().mean()
    return sum(terms.values()) / len(terms), terms
