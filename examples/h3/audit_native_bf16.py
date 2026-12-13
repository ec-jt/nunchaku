"""Verify native denoiser controls and compare their layout with the current port."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from diffusers import MiniMaxH3Scheduler
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    patchify_video_latents,
)


def digest(tensor):
    return hashlib.sha256(tensor.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--layout-only", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    sys.path.insert(0, str(root / "ComfyUI"))
    from comfy.ldm.minimax.model import PackedLayout, patchify_video, time_shift_sigma, unpatchify_video

    torch.set_num_threads(4)
    new = root / "artifacts/bf16-quality"
    conditions = torch.load(new / "original-conditioning.pt", weights_only=True)
    rows = []
    for index in range(1, 5):
        condition = conditions[index]
        tags = condition["tags"].flatten()
        native_layout = MiniMaxH3PrepareLayoutStep.build_packed_sequence(tags, 37, 48, 84, 207, (1, 2, 2), 2, 2, 0)
        comfy_layout = PackedLayout(tags.numel(), 37, 48, 84, 207)
        position_delta = float((native_layout[0] - comfy_layout.position_ids).abs().max())
        assert torch.equal(native_layout[0].float(), comfy_layout.position_ids.float())
        assert torch.equal(native_layout[2], comfy_layout.img_pos)
        assert torch.equal(native_layout[3], comfy_layout.audio_pos)
        assert torch.equal(native_layout[1][: tags.numel()], tags)
        generator = torch.Generator(device="cpu").manual_seed(1000 + index)
        video = torch.randn((1, 24, 37, 48, 84), generator=generator)
        audio = torch.randn((1, 32, 2, 207), generator=generator)
        packed = patchify_video_latents(video, (1, 2, 2))
        assert torch.equal(packed, patchify_video(video))
        unpacked = packed.reshape(1, 37, 24, 42, 24, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7)
        unpacked = unpacked.reshape(1, 24, 37, 48, 84)
        assert torch.equal(unpacked, video)
        assert torch.equal(unpacked, unpatchify_video(packed, 37, 24, 42))
        row = {
            "index": index,
            "positions_fp32_exact": True,
            "positions_fp64_max_abs": position_delta,
            "indices_exact": True,
            "patchification_exact": True,
        }
        if not args.layout_only:
            path = new / f"native-pdd8/latents/sample-{index}.pt"
            sample = torch.load(path, weights_only=True)
            assert sample["noise_sha256"] == {"video": digest(video), "audio": digest(audio)}
            assert (sample["width"], sample["height"], sample["frames"], sample["seed"]) == (
                1344,
                768,
                124,
                1000 + index,
            )
            assert sample["steps"] == sample["executed_steps"] == sample["pdd"]["nfe"] == 8
            assert sample["pdd"]["unmerged"] and sample["cfg"] == 1.0
            assert sample["prompt"] == condition["prompt"] and len(sample["progress"]) == 8
            current_dir = "svdquant-quality/broad-bf16/bf16" if index < 3 else "fusion-acceptance/quality-ablation/bf16"
            current = torch.load(root / f"artifacts/{current_dir}/sample-{index}.pt", weights_only=True)
            differences = {}
            for key, noise in (("video", video), ("audio", audio)):
                assert sample[key].shape == noise.shape and torch.isfinite(sample[key]).all()
                native, reference = sample[key].double(), current[key].double()
                differences[key] = {"relative_l2": float((native - reference).norm() / reference.norm())}
            row.update(
                source=str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                initial_noise_exact=True,
                finite=True,
                denoise_seconds=sample["denoise_seconds"],
                differences_from_current=differences,
            )
        rows.append(row)
    schedule = []
    for shift in (12, 3):
        native = MiniMaxH3Scheduler(shift)
        native.set_timesteps(9)
        current = time_shift_sigma(torch.linspace(1, 0, 9), 1, shift)
        assert torch.equal(native.sigmas, current)
        schedule.append({"shift": shift, "sigmas_exact": True, "evaluations": len(native.timesteps)})
    result = {
        "scope": "Native denoiser control; shared cached text and decoder; no serving latency or quality ranking",
        "source_revision": "12253298adb81e36757eabebb81d2ba1c0cc70cc",
        "helper_sha256": hashlib.sha256((root / "models/pdd/minimax_h3_pdd.py").read_bytes()).hexdigest(),
        "schedule": schedule,
        "samples": rows,
    }
    target = new / ("native-layout-audit.json" if args.layout_only else "native-audit.json")
    target.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
