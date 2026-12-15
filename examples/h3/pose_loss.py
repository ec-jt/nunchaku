"""Local pose checks and a motion-sensitive loss for matched native50 windows."""

import torch
import torch.nn.functional as F


def plane(rgb):
    return rgb[0].float().mean(0)


def cosine(x, y):
    return (x * y).sum(-1) / (x.norm(dim=-1) * y.norm(dim=-1)).clamp_min(1e-8)


def field(x, r):
    return torch.cat([(x[:, r:] - x[:, :-r]).flatten(1), (x[:, :, r:] - x[:, :, :-r]).flatten(1)], dim=-1)


def alignment(x, y):
    # Compare co-located contours, not a registration estimated from candidate pixels.
    a, b = [F.avg_pool2d(plane(v), 5, 1) for v in (x, y)]
    shape = cosine(field(a, 4), field(b, 4))
    p, q = a.diff(dim=0), b.diff(dim=0)
    motion = float(cosine(p.flatten(), q.flatten()))
    static = max(float(z.square().mean().sqrt()) for z in (p, q)) < 0.008
    passed = float(shape.mean()) >= 0.84 and float(shape.min()) >= 0.64 and (motion >= 0.65 or static)
    return dict(mean=float(shape.mean()), minimum=float(shape.min()), motion=motion, static=static, passed=passed)


def features(x):
    a = plane(x)
    levels = [field(a, r) for r in (1, 4, 9)]
    return [*levels, a.diff(dim=0).flatten(1), levels[1].diff(dim=0)]


def paired_loss(x, y):
    # Penalize both lost and invented edges. Distinguish a displaced edge from
    # an edge with the correct strength but incorrect direction.
    err = []
    for a, b in zip(features(x), features(y), strict=True):
        scale = b.square().mean().sqrt().clamp_min(0.012)
        diff = (a - b) / scale
        shape = 1 - (2 * (a * b).mean() + 1e-5) / (a.square().mean() + b.square().mean() + 1e-5)
        strength = ((a.square().mean() + 1e-6).log() - (b.square().mean() + 1e-6).log()).abs()
        err.append((diff.square() + 0.0025).sqrt().mean() - 0.05 + 0.6 * shape + 0.35 * strength)
    return torch.stack(err).mean() + 0.5 * (x - y).abs().mean()
