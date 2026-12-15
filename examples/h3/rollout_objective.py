"""Final decoded hand supervision with local tracking and native50 contour strengths."""

import torch
import torch.nn.functional as F
from motion_loss import rms, tube


def pool(v, k):
    return F.avg_pool2d(v, k, 1, k // 2, count_include_pad=False)


def planes(video, points, radius):
    return tube(video, points, radius).mean(1, keepdim=True)


def register(video, ref):
    # Each small translation follows a known track. Compare low-pass patches
    # only, then penalize changes of offset between adjacent frames.
    r = ref["radius"]
    y = video[0].mean(0)[:, None]
    offsets = ref["offsets"]
    pad = 3
    frames = []
    for t, u, v in ref["points"]:
        crop = F.pad(y[t : t + 1], (pad,) * 4, mode="replicate")[:, :, v - r : v + r + 6, u - r : u + r + 6]
        frames.append(crop.unfold(2, 2 * r, 1).unfold(3, 2 * r, 1).reshape(49, 1, 2 * r, 2 * r))
    patches = torch.stack(frames)
    x = pool(patches.flatten(0, 1), 5).reshape_as(patches)
    cost = (x - ref["template"][:, None]).square().mean((-3, -2, -1))
    cost = cost + offsets.square().sum(-1) * 0.000004
    path = []
    state = cost[0]
    for row in cost[1:]:
        state, parent = (state[:, None] + ref["transition"]).min(0)
        path.append(parent)
        state = state + row
    picks = [state.argmin()]
    for p in reversed(path):
        picks.append(p[picks[-1]])
    idx = torch.stack(picks[::-1])
    return patches[torch.arange(len(patches), device=y.device), idx], offsets[idx]


def fields(v):
    # Signed multiscale gradients retain orientation, separation and motion.
    p = pool(v, 3)
    result = []
    for span in (1, 4):
        z = v if span == 1 else p
        g = torch.cat([(z[..., span:] - z[..., :-span]).flatten(1), (z[:, :, span:] - z[:, :, :-span]).flatten(1)], 1)
        result.extend([g, g.diff(dim=0)])
    return result


def target(base, teacher, track):
    r = track["radius"]
    x = planes(base, track["student"], r)
    t = planes(teacher, track["teacher"], r)
    offsets = torch.cartesian_prod(*([torch.arange(-3, 4, device=x.device)] * 2)).float()
    transition = (offsets[:, None] - offsets[None]).square().sum(-1) * 0.000012

    # Native and student poses can differ. Use contrast-normalized native
    # strength and a phase-preserving detail reference in the student's pose.
    def scale(y):
        return rms(y - y.mean((-2, -1), keepdim=True)).clamp_min(0.03)

    native_ratio = scale(x) / scale(t)
    detail = x - pool(x, 5)
    gain = (rms(t - pool(t, 5)) * native_ratio / rms(detail)).clamp(1, 1.4) - 1
    sharp = x + gain * detail.clamp(-0.08, 0.08)
    reference = fields(sharp)
    strength = torch.stack(
        [torch.maximum(rms(a), (rms(b) * native_ratio).clamp_max(rms(a) * 1.20)) for a, b in zip(reference, fields(t))]
    ).clamp_min(0.001)
    return dict(
        radius=r,
        points=track["student"],
        template=pool(x, 5),
        offsets=offsets,
        transition=transition,
        reference=reference,
        strength=strength,
        gain=gain,
        noise=rms(x.diff(dim=2).diff(dim=3)),
    )


def score(video, ref):
    patch, shift = register(video, ref)
    values = fields(patch)
    strength = torch.stack([rms(v) for v in values]).clamp_min(0.001)
    mag = (strength / ref["strength"]).log().square().mean()

    def cosine_distance(v, w):
        # Stabilize flat or static patches without counting static agreement as a defect.
        return 1 - ((v * w).mean() + 1e-6) / ((v.square().mean() + 1e-6) * (w.square().mean() + 1e-6)).sqrt()

    shape = torch.stack([cosine_distance(a, b) for a, b in zip(values, ref["reference"])]).mean()
    noise = (((rms(patch.diff(dim=2).diff(dim=3)) - ref["noise"]) * 127.5).relu()).square()
    jitter = shift.diff(dim=0).square().mean()
    value = mag + 0.35 * shape + 0.04 * noise + 0.008 * jitter
    return dict(
        loss=float(value),
        strength=float(mag),
        contours=float(shape),
        noise=float(noise),
        jitter=float(jitter),
        offsets=shift.int().tolist(),
    )
