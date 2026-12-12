"""Paired latent, decoded-video and raw-audio differences (not quality scores)."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F


def relative_rmse(a, b):
    return ((a.float() - b.float()).square().sum() / b.float().square().sum().clamp_min(1e-30)).sqrt().item()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reference-latents", required=True)
    p.add_argument("--candidate-latents", required=True)
    p.add_argument("--reference-decoded", required=True)
    p.add_argument("--candidate-decoded", required=True)
    p.add_argument("--output", required=True)
    p.add_argument(
        "--allow-student-schedule", action="store_true", help="Explicitly compare the declared 8-to-4 FourTune pilot"
    )
    args = p.parse_args()
    torch.set_num_threads(8)
    ref_l = torch.load(args.reference_latents, weights_only=True)
    cand_l = torch.load(args.candidate_latents, weights_only=True)
    for key in ("width", "height", "frames", "seed", "prompt", "sampler", "cfg"):
        if ref_l[key] != cand_l[key]:
            raise ValueError(f"Comparison is not paired: {key} differs")
    if args.allow_student_schedule:
        reference, candidate = ref_l.get("pdd", {}), cand_l.get("pdd", {})
        for key in ("adapter_sha256", "time_embedder_sha256"):
            if not reference.get(key) or reference.get(key) != candidate.get(key):
                raise ValueError("Student and reference must share the original PDD checkpoint")
        if not any(v.get("student_scope") for v in (reference, candidate)):
            raise ValueError("No declared student checkpoint in this comparison")
        for sample, config in ((ref_l, reference), (cand_l, candidate)):
            if sample["steps"] != config.get("nfe") or sample["steps"] not in (4, 8):
                raise ValueError("Unexpected student/reference schedule")
            if sample["steps"] == 4 and config.get("teacher_nfe") != 8:
                raise ValueError("Missing eight-step teacher declaration")
    elif ref_l["steps"] != cand_l["steps"] or ref_l.get("pdd") != cand_l.get("pdd"):
        raise ValueError("Comparison is not paired: distilled adapter or schedule differs")
    ref = torch.load(args.reference_decoded, weights_only=True)
    cand = torch.load(args.candidate_decoded, weights_only=True)
    if ref["video"].shape != cand["video"].shape or ref["audio"].shape != cand["audio"].shape:
        raise ValueError("Decoded shapes differ")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    axis = torch.arange(-5, 6, device=device, dtype=torch.float32)
    gaussian = torch.exp(-axis.square() / (2 * 1.5**2))
    gaussian /= gaussian.sum()
    kernel = torch.outer(gaussian, gaussian).expand(3, 1, 11, 11).contiguous()
    errors, ssims, temporal = [], [], []
    previous = None
    for a, b in zip(cand["video"], ref["video"]):
        x, y = [z.to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255 for z in (a, b)]
        mx, my = [F.conv2d(z, kernel, groups=3) for z in (x, y)]
        vx, vy = [F.conv2d(z.square(), kernel, groups=3) - m.square() for z, m in ((x, mx), (y, my))]
        cov = F.conv2d(x * y, kernel, groups=3) - mx * my
        ssim = (
            (2 * mx * my + 0.01**2)
            * (2 * cov + 0.03**2)
            / ((mx.square() + my.square() + 0.01**2) * (vx + vy + 0.03**2))
        )
        ssims.append(ssim.mean().item())
        difference = x - y
        errors.append(difference.square().mean().item())
        if previous is not None:
            temporal.append((difference - previous).square().mean().item())
        previous = difference
    a, b = cand["audio"].float(), ref["audio"].float()
    audio_error = (a - b).square().mean().item()
    window = torch.hann_window(1024)
    spectra = [
        torch.stft(z, n_fft=1024, hop_length=256, window=window, return_complex=True).abs().clamp_min(1e-5).log()
        for z in (a, b)
    ]
    row = {
        "reference_steps": ref_l["steps"],
        "candidate_steps": cand_l["steps"],
        "declared_student_comparison": args.allow_student_schedule,
        "latent_video_relative_rmse": relative_rmse(cand_l["video"], ref_l["video"]),
        "latent_audio_relative_rmse": relative_rmse(cand_l["audio"], ref_l["audio"]),
        "video_psnr_db": -10 * math.log10(max(sum(errors) / len(errors), 1e-30)),
        "video_ssim_mean": sum(ssims) / len(ssims),
        "video_ssim_min_frame": min(ssims),
        "video_temporal_difference_rmse": math.sqrt(sum(temporal) / max(len(temporal), 1)),
        "audio_snr_db": 10 * math.log10(max(b.square().mean().item(), 1e-30) / max(audio_error, 1e-30)),
        "audio_relative_rmse": relative_rmse(a, b),
        "audio_log_spectral_rmse": (spectra[0] - spectra[1]).square().mean().sqrt().item(),
        "audio_candidate_rms": a.square().mean().sqrt().item(),
        "audio_reference_rms": b.square().mean().sqrt().item(),
        "audio_candidate_clipping_fraction": (a.abs() > 1).float().mean().item(),
        "note": "Reference similarity metrics; perceptual acceptability requires video/audio review.",
    }
    Path(args.output).write_text(json.dumps(row, indent=2))
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
