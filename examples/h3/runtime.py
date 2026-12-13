"""Pinned-ComfyUI H3 experiment runner (no changes to ComfyUI required).

The original controls share BF16 attention, eager SwiGLU, seed and Euler grids.
Optional PDD adds the trained eight-evaluation adapter and output heads.
Model loading is excluded from denoising timings. Layer placement is for
capacity, not parallel speedup.
"""

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

LINEARS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")


def eager_mlp(self, x):
    fusion = os.environ.get("H3_MLP_FUSION", "off")
    if fusion not in ("off", "prepare", "native"):
        raise ValueError("Unknown H3 MLP fusion")
    if getattr(self.fc1, "h3_gate_up_interleaved", False) and fusion != "native":
        raise ValueError("Reload the model before disabling native SwiGLU: FC1 uses an interleaved row layout")
    if getattr(self.fc2, "h3_fp8_projection", False):
        if getattr(self.fc1, "h3_gate_up_interleaved", False):
            raise ValueError("FP8 SwiGLU preparation requires the standard gate/up row order")
        return self.fc2.forward_swiglu(self.fc1(x))
    if fusion != "off" and getattr(self.fc2, "precision", None) == "nvfp4":
        if fusion == "native":
            from native_mlp_fusion import forward
        else:
            from mlp_fusion import forward
        return forward(self, x)
    gate, up = self.fc1(x).chunk(2, dim=-1)
    return self.fc2(torch.nn.functional.silu(gate).mul_(up))


def sharded_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
    from comfy.ldm.minimax.model import rope_rotation_table

    original_device = h.device
    rope = rope_rotation_table(self.rope_freqs(layout.position_ids, original_device), h.dtype)
    tables = {}
    for i, block in enumerate(self.blocks):
        device = next(block.parameters()).device
        if device not in tables:
            tables[device] = (t_emb.to(device), rope.to(device))
        h = h.to(device)
        transformer_options["block_index"] = i
        # DLPack-based attention/RoPE kernels require the current CUDA device.
        with torch.cuda.device(device):
            h = block(h, tables[device][0], mod_segments, tables[device][1], transformer_options=transformer_options)
    return h.to(original_device)


def load_model(
    checkpoint,
    devices,
    quant_dir=None,
    keep_bf16_blocks=(),
    pdd_adapter=None,
    pdd_time_embedder=None,
    fp6_dir=None,
    fp6_blocks=(),
    fp6_variant=0,
    svdq_dir=None,
    pdd_adapter_mode="merge",
    exact_adaln_path=None,
    arithmetic_mode="port",
    arithmetic_implementation="fused",
    bf16_projections_dir=None,
    bf16_projection_families="attn.out_proj",
    projection_dtype="bf16",
    smd_root=None,
):
    import comfy.ops
    from comfy.ldm.minimax.model import MiniMaxH3Model

    if bool(pdd_adapter) != bool(pdd_time_embedder):
        raise ValueError("PDD requires both its adapter and original time-embedding checkpoint")
    if pdd_adapter_mode != "merge" and (not pdd_adapter or quant_dir or fp6_dir or svdq_dir):
        raise ValueError("Separate PDD adapters require an unquantized BF16 PDD control")
    if smd_root and (pdd_adapter or pdd_time_embedder or fp6_dir or bf16_projections_dir):
        raise ValueError("SMD requires its own adapter/calibration and cannot use PDD overlays")
    if smd_root and quant_dir and not svdq_dir:
        raise ValueError("Quantized SMD requires a calibrated SMD backbone")
    if exact_adaln_path and not (pdd_adapter or smd_root):
        raise ValueError("Exact AdaLN requires a declared student adapter")
    weights_path = str(Path(quant_dir) / "unquantized.safetensors") if quant_dir else checkpoint
    with safe_open(weights_path, framework="pt") as f:
        grid, tdim = f.get_slice("adaln_t_table").get_shape()
    with torch.device("meta"):
        model = MiniMaxH3Model(
            time_embed_dim=tdim,
            adaln_curve_grid=grid,
            dtype=torch.bfloat16,
            device="meta",
            operations=comfy.ops.manual_cast,
        )
    state = load_file(weights_path)
    expected_missing = set()
    if quant_dir is not None:
        from nunchaku.models.linear import SVDQW4A4Linear

        manifest = json.loads((Path(quant_dir) / "manifest.json").read_text())
        for i, block in enumerate(model.blocks):
            if i in keep_bf16_blocks:
                with safe_open(checkpoint, framework="pt") as source:
                    for name in LINEARS:
                        for suffix in ("weight", "bias"):
                            key = f"blocks.{i}.{name}.{suffix}"
                            if key in source.keys():
                                state[key] = source.get_tensor(key)
                continue
            weights = load_file(str(Path(quant_dir) / f"block-{i:02d}.safetensors"))
            for name in LINEARS:
                original = block.get_submodule(name)
                layer = SVDQW4A4Linear(
                    original.in_features,
                    original.out_features,
                    rank=max(16, manifest["rank"]),
                    bias=original.bias is not None,
                    precision="nvfp4",
                    torch_dtype=torch.bfloat16,
                    device="meta",
                )
                sd = {k[len(name) + 1 :]: v for k, v in weights.items() if k.startswith(name + ".")}
                layer.load_state_dict(sd, assign=True)
                expected_missing.update(f"blocks.{i}.{name}.{key}" for key in sd)
                parent, child = name.rsplit(".", 1)
                setattr(block.get_submodule(parent), child, layer)
    status = model.load_state_dict(state, strict=quant_dir is None, assign=True)
    if set(status.missing_keys) != expected_missing or status.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint keys: {status}")
    del state
    # Keep the same explicit activation boundary in both numerical arms.
    for module in model.modules():
        if module.__class__.__name__ == "MLP":
            module.forward = types.MethodType(eager_mlp, module)
    if pdd_adapter:
        from pdd import apply_pdd

        apply_pdd(model, pdd_adapter, pdd_time_embedder, adapter_mode=pdd_adapter_mode)
    if smd_root:
        from smd import apply_smd

        apply_smd(model, smd_root, calibrated_backbone=bool(svdq_dir))
    if fp6_dir:
        from fp6_overlay import apply_fp6_overlay

        apply_fp6_overlay(model, fp6_dir, fp6_blocks, fp6_variant)
    if svdq_dir:
        from calibrated_runtime import apply_calibrated_dit

        apply_calibrated_dit(model, svdq_dir)
    if exact_adaln_path:
        from exact_adaln import apply_exact_adaln

        apply_exact_adaln(model, exact_adaln_path)
    if bf16_projections_dir:
        from motion_precision import apply_projection_control

        apply_projection_control(model, bf16_projections_dir, bf16_projection_families, projection_dtype)
    if arithmetic_mode != "port":
        from native_arithmetic import enable_arithmetic

        enable_arithmetic(model, arithmetic_mode, arithmetic_implementation)
    if os.environ.get("H3_MLP_FUSION", "off") == "native":
        from native_mlp_fusion import interleave

        for block in model.blocks:
            if getattr(block.mlp.fc2, "precision", None) == "nvfp4":
                interleave(block.mlp.fc1)
    for name, child in model.named_children():
        if name == "blocks":
            for i, block in enumerate(child):
                block.to(devices[min(i * len(devices) // len(child), len(devices) - 1)])
        else:
            child.to(devices[0])
    model.adaln_t_table = model.adaln_t_table.to(devices[0])
    if exact_adaln_path:
        model._exact_adaln_sigmas = model._exact_adaln_sigmas.to(devices[0])
    model._run_blocks = types.MethodType(sharded_blocks, model)
    return model.eval().requires_grad_(False)


def synchronize(devices):
    for device in devices:
        torch.cuda.synchronize(device)


@torch.inference_mode()
def sample(model, condition, width, height, frames, steps, seed, devices, callback=None, limit_steps=None):
    from comfy.ldm.minimax.model import time_shift_sigma

    if width % 32 or height % 32 or frames % 17 != 5:
        raise ValueError("H3 requires multiples of 32 pixels and 17k+5 frames")
    if hasattr(model, "pdd_config") and steps != model.pdd_config["nfe"]:
        raise ValueError(f"This checkpoint requires its declared {model.pdd_config['nfe']}-evaluation schedule")
    if hasattr(model, "h3_smd_config") and steps != 8:
        raise ValueError("The SMD serving candidate requires eight evaluations")
    latent_t = 2 if frames <= 5 else (frames - 5) // 17 * 5 + 2
    generator = torch.Generator(device="cpu").manual_seed(seed)
    video = torch.randn((1, 24, latent_t, height // 16, width // 16), generator=generator).to(devices[0])
    audio = torch.randn((1, 32, 2, round(frames / 24 * 40)), generator=generator).to(devices[0])
    context = model.preprocess_text_embeds(condition["context"].to(devices[0], torch.bfloat16))
    base = torch.linspace(1, 0, steps + 1, device=devices[0], dtype=torch.float32)
    video_grid = time_shift_sigma(base, 1, 12)
    audio_grid = time_shift_sigma(base, 1, 3)
    if hasattr(model, "h3_smd_config"):
        from smd import sigma_grids

        video_grid, audio_grid = sigma_grids(devices[0])
    payload = {"text_token_tags": condition["tags"].to(devices[0])}
    if condition.get("refs"):
        payload.update(
            refs=condition["refs"],
            cond_video_latents=condition["cond_video_latents"],
            cond_audio_latents=condition.get("cond_audio_latents", []),
            seed=seed,
        )
    synchronize(devices)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    start = time.perf_counter()
    progress = []
    executed_steps = steps if limit_steps is None else min(steps, limit_steps)
    for step in range(executed_steps):
        if callback is not None:
            callback(step)
        options = {"sample_sigmas": video_grid, "h3_step": step, "h3_steps": steps}
        out = model(
            [video, audio],
            video_grid[step : step + 1] * 1000,
            context,
            transformer_options=options,
            minimax_payload=payload,
        )
        video.add_(out[0].float(), alpha=float(video_grid[step + 1] - video_grid[step]))
        audio.add_(out[1].float(), alpha=float(audio_grid[step + 1] - audio_grid[step]))
        if step % 5 == 0 or step == executed_steps - 1:
            synchronize(devices)
            observation = {
                "step": step + 1,
                "steps": steps,
                "seconds": time.perf_counter() - start,
                "video_rms": video.square().mean().sqrt().item(),
                "audio_rms": audio.square().mean().sqrt().item(),
            }
            progress.append(observation)
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print(json.dumps(observation), flush=True)
    synchronize(devices)
    seconds = time.perf_counter() - start
    if not torch.isfinite(video).all() or not torch.isfinite(audio).all():
        raise RuntimeError("Non-finite sampled latents")
    return {
        "video": video.cpu(),
        "audio": audio.cpu(),
        "denoise_seconds": seconds,
        "width": width,
        "height": height,
        "frames": frames,
        "steps": steps,
        "executed_steps": executed_steps,
        "seed": seed,
        "prompt": condition["prompt"],
        "sampler": "Euler, independent video/audio grids, shifts 12/3",
        "attention": getattr(model, "h3_attention_config", "ComfyUI BF16 default"),
        "pdd": getattr(model, "pdd_config", None),
        "smd": getattr(model, "h3_smd_config", None),
        "exact_adaln": getattr(model, "h3_exact_adaln_config", None),
        "arithmetic": getattr(model, "h3_arithmetic_config", None),
        "projection_control": getattr(model, "h3_projection_control", None),
        "cfg": 1.0,
        "progress": progress,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["calibrate", "generate"])
    parser.add_argument("--comfy", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--conditioning", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--quant-dir")
    parser.add_argument(
        "--svdq-dir", help="Calibrated PDD denoiser overlay, also supported by the capacity-sharded control"
    )
    parser.add_argument("--pdd-adapter")
    parser.add_argument("--pdd-time-embedder")
    parser.add_argument("--smd-root")
    parser.add_argument("--attention", choices=("bf16", "vc"), default="bf16")
    parser.add_argument("--pdd-adapter-mode", choices=("merge", "separate"), default="merge")
    parser.add_argument("--exact-adaln-path")
    parser.add_argument("--arithmetic-mode", choices=("port", "residual", "qk", "both"), default="port")
    parser.add_argument("--arithmetic-implementation", choices=("torch", "fused"), default="fused")
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=288)
    parser.add_argument("--frames", type=int, default=39)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--indices", default="0,1,2")
    parser.add_argument("--capture-blocks", action="store_true")
    parser.add_argument("--capture-indices", default="0,24,49")
    parser.add_argument("--sequence-parallel", action="store_true")
    parser.add_argument("--cpu-threads", type=int, help="Defaults to one per distributed rank, eight otherwise")
    parser.add_argument(
        "--keep-bf16-blocks", default="", help="Comma-separated block indices for sensitivity ablations"
    )
    args = parser.parse_args()
    if args.svdq_dir and (not args.quant_dir or args.mode != "generate"):
        raise ValueError("A calibrated PDD overlay requires quant-dir and generate mode")
    sys.path.insert(0, args.comfy)
    torch.set_num_threads(args.cpu_threads or (1 if args.sequence_parallel else 8))
    torch.backends.cuda.matmul.allow_tf32 = False
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    rank = 0
    if args.sequence_parallel:
        import torch.distributed as dist
        from sequence_parallel import enable_sequence_parallel

        if args.mode != "generate" or args.quant_dir is None or args.capture_blocks:
            raise ValueError("Sequence parallelism requires a converted model in generate mode, without capture")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
        rank = dist.get_rank()
        devices = [torch.device("cuda", local_rank)]
    else:
        devices = [torch.device("cuda:" + d) for d in args.devices.split(",")]
    conditions = torch.load(args.conditioning, weights_only=True)
    print("Loading H3", flush=True)
    keep_bf16_blocks = set(map(int, filter(None, args.keep_bf16_blocks.split(","))))
    if any(i < 0 or i >= 50 for i in keep_bf16_blocks):
        raise ValueError("BF16 block indices must be between 0 and 49")
    model = load_model(
        args.checkpoint,
        devices,
        args.quant_dir,
        keep_bf16_blocks,
        args.pdd_adapter,
        args.pdd_time_embedder,
        svdq_dir=args.svdq_dir,
        pdd_adapter_mode=args.pdd_adapter_mode,
        exact_adaln_path=args.exact_adaln_path,
        arithmetic_mode=args.arithmetic_mode,
        arithmetic_implementation=args.arithmetic_implementation,
        smd_root=args.smd_root,
    )
    from attention import enable_fast_attention

    enable_fast_attention(model, args.attention)
    if args.sequence_parallel:
        enable_sequence_parallel(model)
    print("Loaded H3", flush=True)
    stats, handles = {}, []
    current = {"step": -1, "index": -1}
    selected_steps = {0, args.steps // 2, args.steps - 1}
    selected_blocks = set(map(int, args.capture_indices.split(",")))
    if args.mode == "calibrate" or args.capture_blocks:
        if args.quant_dir:
            raise ValueError("Calibration requires BF16 weights")

        def linear_hook(name):
            def capture(module, inputs):
                if current["step"] not in selected_steps:
                    return
                maximum = inputs[0].detach().abs().amax(0).float()
                stats[name] = maximum if name not in stats else torch.maximum(stats[name], maximum)

            return capture

        def block_hook(index):
            def capture(module, inputs):
                if current["step"] not in selected_steps:
                    return
                x, t, segments, rope = inputs
                path = output / f"case-p{current['index']}-s{current['step']:02d}-b{index:02d}.pt"
                torch.save(
                    {
                        "x": x.cpu(),
                        "t_emb": t.cpu(),
                        "segments": segments,
                        "rope": rope.cpu(),
                        "block": index,
                        "prompt": current["index"],
                        "step": current["step"],
                    },
                    path,
                )

            return capture

        for i, block in enumerate(model.blocks):
            if args.mode == "calibrate":
                for name in LINEARS:
                    handles.append(
                        block.get_submodule(name).register_forward_pre_hook(linear_hook(f"blocks.{i}.{name}"))
                    )
            if i in selected_blocks:
                handles.append(block.register_forward_pre_hook(block_hook(i)))
    for index in map(int, args.indices.split(",")):
        if args.mode == "calibrate" and conditions[index]["split"] != "calibration":
            raise ValueError("Held-out prompts cannot be used for calibration")
        current["index"] = index
        for d in devices:
            torch.cuda.reset_peak_memory_stats(d)
        result = sample(
            model,
            conditions[index],
            args.width,
            args.height,
            args.frames,
            args.steps,
            1000 + index,
            devices,
            callback=lambda step: current.update(step=step),
        )
        result["peak_memory_bytes"] = {str(d): torch.cuda.max_memory_allocated(d) for d in devices}
        result["keep_bf16_blocks"] = sorted(keep_bf16_blocks)
        result["cpu_threads"] = torch.get_num_threads()
        result["checkpoint"] = args.checkpoint
        result["quant_dir"] = args.quant_dir
        result["svdq_dir"] = args.svdq_dir
        result["conditioning"] = args.conditioning
        result["nccl_environment"] = {key: value for key, value in os.environ.items() if key.startswith("NCCL_")}
        if args.sequence_parallel:
            dist.barrier()
            result["world_size"] = dist.get_world_size()
            peaks = [None] * dist.get_world_size()
            dist.all_gather_object(peaks, result["peak_memory_bytes"])
            result["peak_memory_bytes"] = {k: v for item in peaks for k, v in item.items()}
            elapsed = torch.tensor(result["denoise_seconds"], device=devices[0], dtype=torch.float64)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            result["denoise_seconds"] = elapsed.item()
        if rank != 0:
            continue
        torch.save(result, output / f"sample-{index}.pt")
        metadata = {k: v for k, v in result.items() if not isinstance(v, torch.Tensor)}
        (output / f"sample-{index}.json").write_text(json.dumps(metadata, indent=2))
        if stats:
            torch.save({k: v.cpu() for k, v in stats.items()}, output / "activation-max.pt")
        print(json.dumps({"completed_prompt": index, **metadata}), flush=True)
    for handle in handles:
        handle.remove()
    if args.sequence_parallel:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
