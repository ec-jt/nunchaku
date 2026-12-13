"""Full reference renders with separate checkpoint/schedule identities.

Capacity-sharded execution deliberately preserves each released model. These
timings are not the selected FP4/SP7 latency and do not claim model parity.
Run VDN with its own pinned environment; run dedicated with the Comfy environment.
"""

import argparse
import contextlib
import functools
import hashlib
import json
import sys
import time
import types
from pathlib import Path

import torch


def identity(path):
    with path.open("rb") as handle:
        header_size = int.from_bytes(handle.read(8), "little")
        if header_size > 100_000_000:
            raise ValueError("Invalid safetensors header size")
        header = handle.read(header_size)
    return dict(path=str(path), bytes=path.stat().st_size, header_sha256=hashlib.sha256(header).hexdigest())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--fixtures", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--route", choices=["dedicated", "vdn"], required=True)
    parser.add_argument("--devices", type=int, default=7)
    parser.add_argument("--aux-device", type=int, default=7)
    parser.add_argument("--wait-for-pid", type=int, help="Assemble VDN on CPU, then wait for this preceding GPU job")
    parser.add_argument("--vdn-fp32-statistics", action="store_true", help="Disable TF32 for VDN's SPD Gram matrices")
    args = parser.parse_args()
    root, output = Path(args.root), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    if not 1 <= args.devices <= torch.cuda.device_count() or not 0 <= args.aux_device < torch.cuda.device_count():
        parser.error("Requested reference devices are unavailable")
    devices = [torch.device(f"cuda:{i}") for i in range(args.devices)]
    auxiliary = f"cuda:{args.aux_device}"
    started = time.perf_counter()
    if args.route == "dedicated":
        sys.path.insert(0, str(root / "ComfyUI"))
        import comfy.sd
        import comfy.utils
        from attention import enable_fast_attention
        from runtime import sample, sharded_blocks

        checkpoint = Path(
            "/mnt/nvme2/comfyui/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
        )
        patcher = comfy.sd.load_diffusion_model(
            str(checkpoint),
            model_options={
                "dtype": torch.bfloat16,
                "load_device": torch.device("cpu"),
                "offload_device": torch.device("cpu"),
            },
            disable_dynamic=True,
        )
        transformer = patcher.model.diffusion_model.eval().requires_grad_(False)
        for name, child in transformer.named_children():
            if name == "blocks":
                for i, block in enumerate(child):
                    block.to(devices[min(i * len(devices) // len(child), len(devices) - 1)])
            else:
                child.to(devices[0])
        transformer.adaln_t_table = transformer.adaln_t_table.to(devices[0])
        transformer._run_blocks = types.MethodType(sharded_blocks, transformer)
        enable_fast_attention(transformer, "bf16")
        manifest = dict(
            route="dedicated Ref2VA",
            checkpoint=identity(checkpoint),
            steps=50,
            cfg=1,
            pdd_adapter=False,
            weights="released INT8 convrot",
            attention="BF16 dense",
        )
        vae = comfy.sd.VAE(
            sd=comfy.utils.load_torch_file("/mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors"),
            device=torch.device(auxiliary),
        )
        audio_vae = comfy.sd.VAE(
            sd=comfy.utils.load_torch_file("/mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors"),
            device=torch.device(auxiliary),
        )
    else:
        sys.path.insert(0, str(root / "work/vdn-full-acceptance"))
        from accelerate import dispatch_model
        from omegaconf import OmegaConf
        from src.config.inference import InferenceConfig
        from src.inference.render import decode_and_save, generate_latents
        from src.inference.utils.assemble import build_inference_model, render_record
        from src.inference.utils.prompt_cache import load_prompt

        cfg = OmegaConf.structured(InferenceConfig())
        cfg.checkpoint = str(root / "models/vdn-acceptance/stage-dmd-step-250")
        cfg.base_source = str(root / "models/vdn-acceptance/h3-base")
        cfg.vae_source = cfg.base_source
        cfg.render.num_steps, cfg.render.num_frames = 8, 124
        cfg.render.seed = 821
        cfg.render.prompt_file = str(Path(args.fixtures) / "refs-1.pt")
        cfg.render.out = str(output / "refs-1.mp4")
        cfg.kernels.softmax_backend = "decomposed"
        # Resolve against actual CUDA availability before the CPU assembly.
        # The supported SM120 route uses torch's varlen attention kernel.
        torch.cuda.init()
        model = build_inference_model(cfg, "cpu")
        transformer = model.transformer
        if args.vdn_fp32_statistics:
            from src.models.linear_attention import scan

            torch.backends.cuda.matmul.allow_tf32 = False
            scan._tf32_matmul = contextlib.nullcontext
        if args.wait_for_pid:
            print("CPU assembly complete; waiting for the preceding GPU acceptance job", flush=True)
            while Path(f"/proc/{args.wait_for_pid}").exists():
                time.sleep(2)
        # A root entry would recursively place the entire transformer on GPU0
        # before its block hooks can shard it. Cover direct children/parameters
        # explicitly, leaving the root hook to move only its own tensors.
        device_map = {name: "cuda:0" for name, _ in transformer.named_children() if name != "transformer_blocks"}
        device_map.update({name: "cuda:0" for name, _ in transformer.named_parameters(recurse=False)})
        device_map.update({name: "cuda:0" for name, _ in transformer.named_buffers(recurse=False)})
        for i in range(len(transformer.transformer_blocks)):
            device_map[f"transformer_blocks.{i}"] = (
                f"cuda:{min(i * args.devices // len(transformer.transformer_blocks), args.devices-1)}"
            )
        dispatch_model(transformer, device_map=device_map, force_hooks=True)
        # Upstream custom kernels may inspect the current device independently
        # of their tensor arguments; Accelerate moves tensors but not this state.
        for block in transformer.transformer_blocks:
            original = block.forward

            @functools.wraps(original)
            def on_device(*positional, _forward=original, _block=block, **keywords):
                with torch.cuda.device(next(_block.parameters()).device):
                    return _forward(*positional, **keywords)

            block.forward = on_device
        manifest = dict(
            route="VDN FL2VA Ref2VA-like",
            steps=8,
            cfg=1,
            pdd_adapter=False,
            weights="released VDN DMD BF16",
            frame_statistics="FP32" if args.vdn_fp32_statistics else "upstream TF32 inference",
            model=render_record(cfg, model),
            device_map=device_map,
        )
    manifest.update(
        load_seconds=time.perf_counter() - started,
        frames=124,
        width=1344,
        height=768,
        layout=f"single process, {args.devices} devices with consecutive layers; decode on {auxiliary}",
        numerical_parity_between_routes_claimed=False,
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    print(json.dumps(manifest, default=str), flush=True)
    for count in (1, 2):
        fixture = Path(args.fixtures) / f"refs-{count}.pt"
        data = torch.load(fixture, map_location="cpu", weights_only=True)
        for d in devices:
            torch.cuda.synchronize(d)
        start = time.perf_counter()
        if args.route == "dedicated":
            refs = [dict(kind="image", latent_h=z.shape[-2], latent_w=z.shape[-1]) for z in data["condition_latents"]]
            condition = dict(
                context=data["prompt_embeds"][None],
                tags=data["text_token_tags"],
                prompt=data["prompt"],
                refs=refs,
                cond_video_latents=data["condition_latents"],
            )
            result = sample(transformer, condition, 1344, 768, 124, 50, 821, devices)
            video, audio = result["video"], result["audio"]
            step_seconds = result["progress"]
        else:
            embeds, tags, conditions = load_prompt(str(fixture), "cuda:0")
            step_seconds = []
            video, audio = generate_latents(
                transformer, embeds, tags, 124, 8, 821, "cuda:0", conditions=conditions, step_seconds=step_seconds
            )
        for d in devices:
            torch.cuda.synchronize(d)
        denoise = time.perf_counter() - start
        if not torch.isfinite(video).all() or not torch.isfinite(audio).all():
            raise RuntimeError("Non-finite reference sample")
        torch.save(
            dict(video=video.cpu(), audio=audio.cpu(), frames=124, prompt=data["prompt"]), output / f"refs-{count}.pt"
        )
        started_decode = time.perf_counter()
        with torch.cuda.device(args.aux_device):
            if args.route == "dedicated":
                from profile_components import export_mp4

                pixels = vae.decode(video)
                if pixels.ndim == 5:
                    pixels = pixels.flatten(0, 1)
                pixels = (pixels[:124].clamp(0, 1) * 255).round().to(torch.uint8).cpu()
                waveform = audio_vae.decode(audio).movedim(-1, 1)[0].float().cpu()
                if not torch.isfinite(waveform).all():
                    raise RuntimeError("Non-finite reference audio")
                rate = getattr(audio_vae, "audio_sample_rate_output", 32000)
                torch.save(dict(video=pixels, audio=waveform, sample_rate=rate), output / f"refs-{count}-decoded.pt")
                export_mp4(pixels, waveform, rate, output / f"refs-{count}.mp4")
            else:
                decode_and_save(
                    video.to(auxiliary),
                    audio.to(auxiliary),
                    model.vae,
                    model.audio_vae,
                    str(output / f"refs-{count}.mp4"),
                    auxiliary,
                )
        record = dict(
            reference_count=count,
            reference_shapes=[list(z.shape) for z in data["condition_latents"]],
            fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
            seed=821,
            denoise_seconds=denoise,
            decode_export_seconds=time.perf_counter() - started_decode,
            steps=manifest["steps"],
            step_seconds=step_seconds,
            video_shape=list(video.shape),
            audio_shape=list(audio.shape),
            finite_latents=True,
            visual_review_status="pending; recorded separately from this numerical runner",
        )
        (output / f"refs-{count}.json").write_text(json.dumps(record, indent=2) + "\n")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
