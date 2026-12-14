"""Training-only frozen native decoder and aligned hand-detail objectives.

Decode one native spatial tile and one seven-latent temporal window. Only
the unblended spatial/temporal interior contributes to the loss, so every
supervised pixel has the same context and time index as native tiled decode.
The served FP4 decoder is unchanged; this decoder is a differentiable loss.
"""

import math
import sys
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def tile_layout(length, tile=256, minimum_overlap=64, ratio=16):
    if length <= tile:
        return [(0, length, 0, length)]
    count = math.ceil(length / tile)
    while count * tile - (count - 1) * minimum_overlap < length:
        count += 1
    overlaps = [minimum_overlap] * (count - 1)
    for i in range((count * tile - sum(overlaps) - length) // ratio):
        overlaps[i % len(overlaps)] += ratio
    starts = [0]
    for overlap in overlaps:
        starts.append(starts[-1] + tile - overlap)
    return [
        (start, tile, overlaps[i - 1] if i else 0, tile - overlaps[i] if i < count - 1 else tile)
        for i, start in enumerate(starts)
    ]


def windows_for_region(region, width=1344, height=768):
    """Enumerate native tile interiors intersecting an accepted hand region."""
    x0, y0, x1, y1 = region["box"]
    first, last = region["frames"]  # inclusive/exclusive decoded-frame indices
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height and 0 <= first < last <= 124):
        raise ValueError("Invalid curation region")
    result = []
    for chunk in range(7):
        # Five leading pixels frames overlap the preceding temporal chunk.
        f0, f1 = max(5, first - chunk * 17), min(17, last - chunk * 17)
        if f1 - f0 < 4:
            continue
        for yi, (ys, size_y, core_y0, core_y1) in enumerate(tile_layout(height)):
            for xi, (xs, size_x, core_x0, core_x1) in enumerate(tile_layout(width)):
                cy0, cy1 = max(core_y0, y0 - ys), min(core_y1, y1 - ys)
                cx0, cx1 = max(core_x0, x0 - xs), min(core_x1, x1 - xs)
                if min(cy1 - cy0, cx1 - cx0) < 32:
                    continue
                result.append(
                    dict(
                        chunk=chunk,
                        tile_y=yi,
                        tile_x=xi,
                        latent_box=[xs // 16, ys // 16, (xs + size_x) // 16, (ys + size_y) // 16],
                        crop_box=[cx0, cy0, cx1, cy1],
                        chunk_frames=[f0, f1],
                        global_frames=[chunk * 17 + f0, chunk * 17 + f1],
                        global_box=[xs + cx0, ys + cy0, xs + cx1, ys + cy1],
                    )
                )
    return result


def curated_windows(regions):
    """Require each inspected crop to map to exactly one actual loss window."""
    result = []
    for region in regions:
        windows = windows_for_region(region)
        if (
            len(windows) != 1
            or windows[0]["global_box"] != region["box"]
            or windows[0]["global_frames"] != region["frames"]
        ):
            raise ValueError("Inspect the actual native loss crop; broad boxes may admit background-only windows")
        result.extend(windows)
    return result


def charbonnier(error, epsilon=1e-3):
    return (error.square() + epsilon**2).sqrt().sub(epsilon).mean()


def image_terms(prediction, target):
    """Match detail and temporal change, rather than penalizing motion itself."""
    if prediction.shape != target.shape or prediction.ndim != 5 or prediction.shape[2] < 2:
        raise ValueError("Expected matching B,C,T,H,W videos with adjacent frames")
    prediction, target = prediction.float(), target.detach().float()
    pixel = charbonnier(prediction - target)
    spatial = []
    for axis in (-1, -2):
        spatial.append(charbonnier(prediction.diff(dim=axis) - target.diff(dim=axis)))
    # Includes temporal differences of spatial edges to penalize trailing contours.
    temporal = charbonnier(prediction.diff(dim=2) - target.diff(dim=2))
    edge_motion = (
        sum(charbonnier(prediction.diff(dim=axis).diff(dim=2) - target.diff(dim=axis).diff(dim=2)) for axis in (-1, -2))
        / 2
    )
    return dict(pixel=pixel, edge=sum(spatial) / 2, temporal=temporal, edge_motion=edge_motion)


def decoded_objective(terms):
    return (
        terms["pixel"]
        + 2 * terms["edge"]
        + 2 * terms["temporal"]
        + terms["edge_motion"]
        + 0.5 * terms.get("perceptual", 0)
    )


class FrozenPerceptual(torch.nn.Module):
    def __init__(self, root, device):
        super().__init__()
        sys.path.insert(0, str(Path(root) / "work/hand-detail-deps"))
        import lpips

        torch.hub.set_dir(str(Path(root) / "work/hand-detail-torch-cache/hub"))
        self.metric = lpips.LPIPS(net="vgg", version="0.1", verbose=False).eval().requires_grad_(False).to(device)

    def forward(self, prediction, target):
        def frames(value):
            value = value.float().permute(0, 2, 1, 3, 4).flatten(0, 1)
            if min(value.shape[-2:]) < 64:
                scale = 64 / min(value.shape[-2:])
                size = [math.ceil(dim * scale) for dim in value.shape[-2:]]
                value = F.interpolate(value, size=size, mode="bilinear", align_corners=False)
            return value * 2 - 1

        return self.metric(frames(prediction), frames(target.detach())).mean()


class FrozenHandDecoder(torch.nn.Module):
    def __init__(self, root, device):
        super().__init__()
        from diffusers import AutoencoderKLMiniMaxH3

        self.vae = AutoencoderKLMiniMaxH3.from_pretrained(
            str(Path(root) / "models/native-diffusers/vae"), torch_dtype=torch.float16, local_files_only=True
        )
        del self.vae.encoder
        del self.vae.quant_conv
        self.vae.requires_grad_(False).eval().to(device)
        self.vae.enable_gradient_checkpointing(
            gradient_checkpointing_func=partial(checkpoint, use_reentrant=False, preserve_rng_state=False)
        )
        self.register_buffer("mean", torch.tensor(self.vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1))
        self.register_buffer("std", torch.tensor(self.vae.config.latents_std, device=device).view(1, -1, 1, 1, 1))
        self.register_buffer("pixel_mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1, 1))
        self.register_buffer("pixel_std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1, 1))

    def unnormalize(self, z):
        return (z.to(self.mean.device).float() * self.std + self.mean).to(self.vae.post_quant_conv.weight.dtype)

    def pixels(self, raw):
        return (raw.float() * self.pixel_std + self.pixel_mean).clamp(0, 1)

    def forward(self, z, window):
        x0, y0, x1, y1 = window["latent_box"]
        start = window["chunk"] * 5
        crop = z[:, :, start : start + 7, y0:y1, x0:x1]
        if crop.shape[2] != 7:
            raise ValueError("Incomplete native temporal context")
        crop = self.unnormalize(crop)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            raw = self.vae.decoder(self.vae.post_quant_conv(crop))
        f0, f1 = window["chunk_frames"]
        x0, y0, x1, y1 = window["crop_box"]
        return self.pixels(raw[:, :, f0 + 3 : f1 + 3, y0:y1, x0:x1])


def latent_region_mask(windows, device):
    mask = torch.zeros(1, 1, 37, 48, 84, device=device)
    for window in windows:
        x0, y0, x1, y1 = window["global_box"]
        f0, f1 = window["chunk_frames"]
        t0 = window["chunk"] * 5 + (f0 + 3) // 4
        t1 = window["chunk"] * 5 + math.ceil((f1 + 3) / 4)
        mask[:, :, t0:t1, y0 // 16 : math.ceil(y1 / 16), x0 // 16 : math.ceil(x1 / 16)] = 1
    if not bool(mask.any()):
        raise ValueError("Empty approved latent region")
    return mask


def endpoint_anchor(student, teacher, mask=None):
    error = (student.float() - teacher.float()).square()
    energy = teacher.float().square()
    if mask is not None:
        error, energy = error * mask, energy * mask
        floor = mask.sum() * student.shape[1] * 1e-6
        return error.sum() / energy.sum().clamp_min(floor)
    return error.mean() / energy.mean().clamp_min(1e-6)
