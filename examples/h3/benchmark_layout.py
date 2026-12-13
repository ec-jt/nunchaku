"""Warm, matched full-clip latency measurements for resident H3 layouts."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from runtime import load_model, sample


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layout", choices=["sp1", "sp2", "sp4", "sp7", "tp2sp4", "sp8"], required=True)
    p.add_argument("--comfy", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--quant-dir", required=True)
    p.add_argument("--conditioning", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--indices", default="3")
    p.add_argument("--seed-base", type=int, default=1000)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument("--width", type=int, default=1344)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--frames", type=int, default=124)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--keep-bf16-blocks", default="1,31,32,33,34,35,36,37")
    p.add_argument("--pdd-adapter")
    p.add_argument("--pdd-time-embedder")
    p.add_argument("--smd-root", help="Explicit T2VA SMD adapter and released schedule")
    p.add_argument("--exact-adaln-path", help="Explicit eight-step T2VA AdaLN cache")
    p.add_argument("--arithmetic-mode", choices=("port", "residual", "qk", "both"), default="port")
    p.add_argument("--arithmetic-implementation", choices=("torch", "fused"), default="fused")
    p.add_argument("--fp6-dir")
    p.add_argument("--svdq-dir", help="Calibrated, premerged PDD FP4 overlay")
    p.add_argument("--bf16-projections-dir", help="Explicit matched PDD BF16 projection control")
    p.add_argument("--bf16-projection-families", default="attn.out_proj")
    p.add_argument("--projection-dtype", choices=["bf16", "fp8"], default="bf16")
    p.add_argument(
        "--cuda-memory-fraction",
        type=float,
        default=1.0,
        help="Leave allocator headroom for external NVENC allocations",
    )
    p.add_argument("--fp6-blocks", default="1,31,32,33,34,35,36,37", help="Comma-separated indices or all")
    p.add_argument("--fp6-variant", type=int, choices=[0, 1], default=0)
    p.add_argument("--capture-linear-inputs", help="Save fallback-layer inputs from the untimed warmup on rank zero")
    p.add_argument(
        "--attention", choices=["bf16", "int8", "sol", "sage3", "sage3-hybrid", "vc", "sol-vc"], default="bf16"
    )
    p.add_argument("--sol-tau", type=float, default=1.0)
    p.add_argument("--sol-end-step", type=int, default=6, help="Use dense INT8 attention after this step")
    p.add_argument(
        "--transport",
        choices=[
            "bf16",
            "fp8",
            "int8",
            "int8_packed",
            "int8_native",
            "int8_ipc",
            "int8_ipc_events",
            "int8_ipc_kernel",
            "int8_ipc_push",
        ],
        default="bf16",
    )
    args = p.parse_args()
    if not 0 < args.cuda_memory_fraction <= 1:
        raise ValueError("CUDA allocator fraction must be in (0, 1]")
    if args.layout == "tp2sp4" and os.environ.get("H3_MLP_FUSION", "off") == "native":
        raise ValueError("Native SwiGLU currently supports sequence parallelism, not tensor parallelism")
    if args.bf16_projections_dir and args.layout == "tp2sp4":
        raise ValueError("BF16 projection control has only been validated for sequence parallelism")
    if args.layout in ("sp1", "tp2sp4") and os.environ.get("H3_QKV_FUSION", "off") != "off":
        raise ValueError("The packet-fusion experiment requires a supported sequence-parallel layout")
    if args.repeats < 1 or not 0 <= args.warmup_steps <= args.steps:
        raise ValueError("Invalid repetition or warmup count")
    sys.path.insert(0, args.comfy)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if args.cuda_memory_fraction < 1:
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, device)
    expected_world = {"sp1": 1, "sp2": 2, "sp4": 4, "sp7": 7, "tp2sp4": 8, "sp8": 8}[args.layout]
    if int(os.environ.get("WORLD_SIZE", 1)) != expected_world:
        raise ValueError(f"{args.layout} requires {expected_world} processes")
    if expected_world > 1:
        dist.init_process_group("nccl", device_id=device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    conditions = torch.load(args.conditioning, weights_only=True)
    keep = set(map(int, filter(None, args.keep_bf16_blocks.split(","))))
    fp6_blocks = set(range(50)) if args.fp6_blocks == "all" else set(map(int, filter(None, args.fp6_blocks.split(","))))
    if rank == 0:
        print(json.dumps({"loading": args.layout}), flush=True)
    if args.layout == "tp2sp4":
        from tensor_parallel import create_parallel_groups, shard_model

        groups = create_parallel_groups(2)
        model = load_model(
            args.checkpoint,
            [torch.device("cpu")],
            args.quant_dir,
            keep,
            args.pdd_adapter,
            args.pdd_time_embedder,
            args.fp6_dir,
            fp6_blocks,
            args.fp6_variant,
            args.svdq_dir,
            exact_adaln_path=args.exact_adaln_path,
            arithmetic_mode=args.arithmetic_mode,
            arithmetic_implementation=args.arithmetic_implementation,
            bf16_projections_dir=args.bf16_projections_dir,
            bf16_projection_families=args.bf16_projection_families,
            projection_dtype=args.projection_dtype,
            smd_root=args.smd_root,
        )
        shard_model(model, groups)
        model.to(device)
    else:
        model = load_model(
            args.checkpoint,
            [device],
            args.quant_dir,
            keep,
            args.pdd_adapter,
            args.pdd_time_embedder,
            args.fp6_dir,
            fp6_blocks,
            args.fp6_variant,
            args.svdq_dir,
            exact_adaln_path=args.exact_adaln_path,
            arithmetic_mode=args.arithmetic_mode,
            arithmetic_implementation=args.arithmetic_implementation,
            bf16_projections_dir=args.bf16_projections_dir,
            bf16_projection_families=args.bf16_projection_families,
            projection_dtype=args.projection_dtype,
            smd_root=args.smd_root,
        )
        if args.layout in ("sp2", "sp4", "sp7", "sp8"):
            from sequence_parallel import enable_sequence_parallel

            enable_sequence_parallel(model)
    from attention import enable_fast_attention

    enable_fast_attention(model, args.attention, args.sol_tau, args.sol_end_step)
    torch.set_num_threads(1)
    for block in model.blocks:
        block.attn.h3_transport = args.transport
    from runtime import LINEARS

    projection_counts = {}
    for block in model.blocks:
        for name in LINEARS:
            projection = block.get_submodule(name)
            kind = type(getattr(projection, "linear", projection)).__name__
            projection_counts[kind] = projection_counts.get(kind, 0) + 1
    indices = [int(i) for i in args.indices.split(",")]
    common = dict(width=args.width, height=args.height, frames=args.frames, steps=args.steps, devices=[device])
    captures, handles = {}, []
    if args.capture_linear_inputs and rank == 0:
        from runtime import LINEARS

        if not args.warmup_steps:
            raise ValueError("Input capture requires an untimed warmup")

        def capture(name):
            def hook(module, inputs):
                if name not in captures:
                    captures[name] = inputs[0].detach().cpu()

            return hook

        for i in sorted(keep):
            for name in LINEARS:
                key = f"blocks.{i}.{name}"
                handles.append(model.blocks[i].get_submodule(name).register_forward_pre_hook(capture(key)))
    if args.warmup_steps:
        if rank == 0:
            print(json.dumps({"warmup_steps": args.warmup_steps, "schedule_steps": args.steps}), flush=True)
        warmup = sample(
            model, conditions[indices[0]], seed=args.seed_base + indices[0], limit_steps=args.warmup_steps, **common
        )
        del warmup
    for handle in handles:
        handle.remove()
    if args.capture_linear_inputs and rank == 0:
        torch.save(captures, args.capture_linear_inputs)
        del captures
    for index in indices:
        for repeat in range(args.repeats):
            torch.cuda.reset_peak_memory_stats(device)
            result = sample(model, conditions[index], seed=args.seed_base + index, **common)
            peak = torch.cuda.max_memory_allocated(device)
            elapsed = result["denoise_seconds"]
            if expected_world > 1:
                values = torch.tensor([elapsed, peak], device=device, dtype=torch.float64)
                dist.all_reduce(values, op=dist.ReduceOp.MAX)
                elapsed, peak = values.tolist()
            if rank != 0:
                continue
            result.update(
                denoise_seconds=elapsed,
                peak_memory_bytes_max_rank=int(peak),
                layout=args.layout,
                transport=args.transport,
                world_size=expected_world,
                repeat=repeat,
                warmup_steps=args.warmup_steps,
                keep_bf16_blocks=[] if args.svdq_dir else sorted(keep - fp6_blocks if args.fp6_dir else keep),
                fp6=getattr(model, "h3_fp6_config", None),
                svdquant=getattr(model, "h3_svdquant_config", None),
                projection_precision_counts=projection_counts,
                stable_lowrank=os.environ.get("H3_STABLE_LOWRANK") == "1",
                cuda_memory_fraction=args.cuda_memory_fraction,
                runtime_options={
                    key: os.environ.get(key, default)
                    for key, default in {
                        "H3_ATTENTION_PIPELINE": "off",
                        "H3_HEAD_CHUNK": "4",
                        "H3_OVERLAP_COPY": "peer_enabled",
                        "H3_PIPELINE_SCHEDULE": "per_chunk",
                        "H3_IPC_PARALLEL": "0",
                        "H3_IPC_COPY": "torch",
                        "H3_IPC_HOST_BARRIER": "gloo",
                        "H3_IPC_ALLGATHER": "0",
                        "H3_VC_GROUPING": "deterministic",
                        "H3_VC_PREPROCESS": "three",
                        "H3_MLP_FUSION": "off",
                        "H3_MLP_BUILD": "",
                        "H3_QKV_FUSION": "off",
                        "H3_QKV_BUILD": "",
                        "H3_RETURN_FUSION": "0",
                        "H3_QKV_PACKET_PRECISION": "int8",
                        "H3_RETURN_PACKET_PRECISION": "int8",
                        "H3_HEAD_PIPELINE_CACHE_SIZE": "2",
                    }.items()
                },
                quant_manifest_sha256=hashlib.sha256(
                    (Path(args.svdq_dir or args.quant_dir) / "manifest.json").read_bytes()
                ).hexdigest(),
                conditioning_sha256=hashlib.sha256(Path(args.conditioning).read_bytes()).hexdigest(),
                nccl_environment={k: v for k, v in os.environ.items() if k.startswith("NCCL_")},
            )
            name = f"sample-{index}-r{repeat}"
            torch.save(result, output / f"{name}.pt")
            metadata = {k: v for k, v in result.items() if not isinstance(v, torch.Tensor)}
            (output / f"{name}.json").write_text(json.dumps(metadata, indent=2))
            print(
                json.dumps(
                    {
                        "completed": name,
                        "layout": args.layout,
                        "denoise_seconds": elapsed,
                        "peak_memory_bytes_max_rank": int(peak),
                    }
                ),
                flush=True,
            )
    if expected_world > 1:
        if os.environ.get("H3_ATTENTION_PIPELINE", "off") != "off":
            from attention_pipeline import close_all as close_pipelines

            close_pipelines()
        if args.transport.startswith("int8_ipc") or os.environ.get("H3_IPC_ALLGATHER") == "1":
            from ipc_transport import close_all

            close_all()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
