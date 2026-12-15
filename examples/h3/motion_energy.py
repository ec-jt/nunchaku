"""Motion-aligned detail targets without copying the student's edge positions."""

import torch
import torch.nn.functional as F
from motion_loss import rms, tube


def features(video, points, radius):
    y = tube(video, points, radius).mean(1, keepdim=True)

    def smooth(k):
        return F.avg_pool2d(y, k, 1, k // 2, count_include_pad=False)

    small = smooth(3)
    medium = small - smooth(7)
    # A white noise field has the same expected RMS as its diagonal
    # difference divided by two. Fine texture can also raise this proxy.
    diagonal = y.diff(dim=-1).diff(dim=-2) / 2
    return torch.stack([rms(small - smooth(5)), rms(medium), rms(medium.diff(dim=0)), rms(diagonal)])


def targets(base, teacher, track):
    with torch.no_grad():
        x = features(base, track["student"], track["radius"])
        y = features(teacher, track["teacher"], track["radius"])
    target = torch.maximum(x, y)
    # A rigid object can be static in the tracked frame. A trail at motion
    # onset introduces temporal energy which should disappear on restoration.
    # At the log floor there is no resolved temporal change to preserve.
    if y[2] <= 0.0003:
        target[2] = y[2]
    return dict(base=x, target=target, points=track["student"], radius=track["radius"])


def loss(video, ref):
    v = features(video, ref["points"], ref["radius"])
    x, y = ref["base"], ref["target"]
    energy = (v[:3].clamp_min(0.0003) / y[:3].clamp_min(0.0003)).log().square().mean()
    # Discourage spending high-frequency energy without recovering
    # coherent detail. Penalize exceeding both fixtures even at zero error.
    extra = (v[3] - x[3]).relu() * 255
    excess = (v[3] - y[3]).relu() * 255
    noise = 0.2 * ((energy + 1e-6).sqrt() - 0.001) * extra + 0.05 * excess
    return energy + noise, dict(energy=energy, noise=noise)
