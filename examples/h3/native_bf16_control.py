"""Quality-only control using released Diffusers H3 and the unmerged PDD helper.

Use cached conditioning and our exact initial noise to isolate the denoiser.
Packing, rotary coordinates, time labels and Euler updates use Diffusers.
Capacity sharding is not an optimized serving benchmark. Decode separately
with the same VAE as the comparison, so this is a denoiser control, not an
independent end-to-end pipeline implementation.
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import diffusers
import torch
from accelerate import dispatch_model
from diffusers import MiniMaxH3Scheduler, MiniMaxH3Transformer3DModel
from diffusers.modular_pipelines.minimax_h3.before_denoise import (
    MiniMaxH3PrepareLayoutStep,
    MiniMaxH3SetTimestepsStep,
    patchify_video_latents,
)


def tensor_hash(value):
    return hashlib.sha256(value.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--pdd-helper", required=True)
    parser.add_argument("--pdd-adapter", required=True)
    parser.add_argument("--conditioning", required=True)
    parser.add_argument("--indices", default="1,2,3,4")
    parser.add_argument("--output", required=True)
    parser.add_argument("--devices", type=int, default=4)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    helper_hash = hashlib.sha256((Path(args.pdd_helper) / "minimax_h3_pdd.py").read_bytes()).hexdigest()
    if helper_hash != "7a4c04bd364f84c1e6dfecf816bdd991eb7092e3c69693fea64b8e6db778e4c9":
        raise ValueError("Use the pinned, unmodified PDD helper documented in BF16_QUALITY.md")
    sys.path.insert(0, args.pdd_helper)
    from minimax_h3_pdd import apply_pdd_lora

    model = MiniMaxH3Transformer3DModel.from_pretrained(
        args.model, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True
    )
    nfe = apply_pdd_lora(model, args.pdd_adapter, 12, 3)
    assert nfe == 8
    device_map = {name: 0 for name, _ in model.named_children() if name != "transformer_blocks"}
    for index in range(len(model.transformer_blocks)):
        device_map[f"transformer_blocks.{index}"] = min(args.devices - 1, index * args.devices // 50)
    model = dispatch_model(model, device_map=device_map).eval().requires_grad_(False)
    print(json.dumps({"diffusers": diffusers.__version__, "device_map": device_map}), flush=True)
    conditions = torch.load(args.conditioning, map_location="cpu", weights_only=True)
    for index in map(int, args.indices.split(",")):
        condition = conditions[index]
        seed = 1000 + index
        generator = torch.Generator(device="cpu").manual_seed(seed)
        video = torch.randn((1, 24, 37, 48, 84), generator=generator)
        audio = torch.randn((1, 32, 2, 207), generator=generator)
        noise_hashes = {"video": tensor_hash(video), "audio": tensor_hash(audio)}
        video = patchify_video_latents(video, (1, 2, 2)).cuda()
        audio = audio.permute(0, 2, 3, 1).reshape(-1, 32).contiguous().cuda()
        fields = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            condition["tags"].flatten(), 37, 48, 84, 207, (1, 2, 2), 2, 2, 0
        )
        names = ("position_ids", "token_tags", "video_indices", "audio_indices", "text_indices")
        layout = {name: value.cuda() for name, value in zip(names, fields[:5])}
        context = condition["context"].cuda().to(torch.bfloat16)
        schedulers = [
            MiniMaxH3Scheduler.from_pretrained(args.model, subfolder=name, local_files_only=True)
            for name in ("scheduler", "audio_scheduler")
        ]
        for scheduler in schedulers:
            scheduler.set_timesteps(nfe + 1, device="cuda")
            assert len(scheduler.timesteps) == nfe
        video_scheduler, audio_scheduler = schedulers
        progress = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        for step, (vt, at) in enumerate(zip(video_scheduler.timesteps, audio_scheduler.timesteps)):
            times, time_indices = MiniMaxH3SetTimestepsStep.build_row_timesteps(
                layout["video_indices"].cpu(),
                layout["audio_indices"].cpu(),
                0,
                0,
                layout["text_indices"].numel(),
                float(vt),
                float(at),
                0,
                1,
            )
            vpred, apred = model(
                hidden_states=video[None],
                audio_hidden_states=audio[None],
                encoder_hidden_states=context,
                timestep=times.cuda(),
                timestep_indices=time_indices.cuda(),
                **layout,
                return_dict=False,
            )
            video = video_scheduler.step(vpred[0].float(), vt, video).prev_sample
            audio = audio_scheduler.step(apred[0].float(), at, audio).prev_sample
            torch.cuda.synchronize()
            row = {
                "index": index,
                "step": step + 1,
                "seconds": time.perf_counter() - start,
                "video_rms": video.square().mean().sqrt().item(),
                "audio_rms": audio.square().mean().sqrt().item(),
            }
            progress.append(row)
            print(json.dumps(row), flush=True)
        assert torch.isfinite(video).all() and torch.isfinite(audio).all()
        video = video.reshape(1, 37, 24, 42, 24, 1, 2, 2).permute(0, 4, 1, 5, 2, 6, 3, 7)
        video = video.reshape(1, 24, 37, 48, 84).cpu()
        audio = audio.reshape(1, 2, 207, 32).permute(0, 3, 1, 2).contiguous().cpu()
        sample = {
            "video": video,
            "audio": audio,
            "width": 1344,
            "height": 768,
            "frames": 124,
            "steps": nfe,
            "executed_steps": nfe,
            "seed": seed,
            "prompt": condition["prompt"],
            "cfg": 1.0,
            "sampler": "Native MiniMaxH3Scheduler, shifts 12/3",
            "attention": "Native Diffusers default SDPA",
            "pdd": {"nfe": nfe, "unmerged": True},
            "denoise_seconds": progress[-1]["seconds"],
            "progress": progress,
            "noise_sha256": noise_hashes,
            "diffusers_version": diffusers.__version__,
            "conditioning": args.conditioning,
        }
        torch.save(sample, output / f"sample-{index}.pt")
        print(json.dumps({"saved": str(output / f"sample-{index}.pt")}), flush=True)


if __name__ == "__main__":
    main()
