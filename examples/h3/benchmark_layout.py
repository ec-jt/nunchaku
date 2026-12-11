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
    p.add_argument("--layout", choices=["sp1", "sp2", "tp2sp4", "sp8"], required=True)
    p.add_argument("--comfy", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--quant-dir", required=True)
    p.add_argument("--conditioning", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--indices", default="3")
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--warmup-steps", type=int, default=2)
    p.add_argument("--width", type=int, default=1344)
    p.add_argument("--height", type=int, default=768)
    p.add_argument("--frames", type=int, default=124)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--keep-bf16-blocks", default="1,31,32,33,34,35,36,37")
    args = p.parse_args()
    if args.repeats < 1 or not 0 <= args.warmup_steps <= args.steps:
        raise ValueError("Invalid repetition or warmup count")
    sys.path.insert(0, args.comfy)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    expected_world = {"sp1": 1, "sp2": 2, "tp2sp4": 8, "sp8": 8}[args.layout]
    if int(os.environ.get("WORLD_SIZE", 1)) != expected_world:
        raise ValueError(f"{args.layout} requires {expected_world} processes")
    if expected_world > 1:
        dist.init_process_group("nccl", device_id=device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    conditions = torch.load(args.conditioning, weights_only=True)
    keep = set(map(int, filter(None, args.keep_bf16_blocks.split(","))))
    if rank == 0:
        print(json.dumps({"loading": args.layout}), flush=True)
    if args.layout == "tp2sp4":
        from tensor_parallel import create_parallel_groups, shard_model

        groups = create_parallel_groups(2)
        model = load_model(args.checkpoint, [torch.device("cpu")], args.quant_dir, keep)
        shard_model(model, groups)
        model.to(device)
    else:
        model = load_model(args.checkpoint, [device], args.quant_dir, keep)
        if args.layout in ("sp2", "sp8"):
            from sequence_parallel import enable_sequence_parallel

            enable_sequence_parallel(model)
    indices = [int(i) for i in args.indices.split(",")]
    common = dict(width=args.width, height=args.height, frames=args.frames, steps=args.steps, devices=[device])
    if args.warmup_steps:
        if rank == 0:
            print(json.dumps({"warmup_steps": args.warmup_steps, "schedule_steps": args.steps}), flush=True)
        warmup = sample(model, conditions[indices[0]], seed=1000 + indices[0], limit_steps=args.warmup_steps, **common)
        del warmup
    for index in indices:
        for repeat in range(args.repeats):
            torch.cuda.reset_peak_memory_stats(device)
            result = sample(model, conditions[index], seed=1000 + index, **common)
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
                world_size=expected_world,
                repeat=repeat,
                warmup_steps=args.warmup_steps,
                keep_bf16_blocks=sorted(keep),
                quant_manifest_sha256=hashlib.sha256((Path(args.quant_dir) / "manifest.json").read_bytes()).hexdigest(),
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
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
