"""Check a captured real H3 block under token sharding, with optional FP4."""

import argparse
import json
import math
import os
import statistics
import sys
import time
import types
from pathlib import Path

import torch
import torch.distributed as dist
from runtime import LINEARS, eager_mlp
from safetensors import safe_open
from safetensors.torch import load_file
from sequence_parallel import parallel_attention


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--comfy", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--quant-block")
    p.add_argument("--tp-size", type=int, default=1)
    p.add_argument("--transport", choices=["bf16", "fp8", "int8", "int8_packed"], default="bf16")
    p.add_argument(
        "--measure-only",
        action="store_true",
        help="Report intentional lossy differences without enforcing the legacy 2% criterion",
    )
    p.add_argument("--diagnostics", action="store_true", help="Compare TP linears on identical captured inputs")
    p.add_argument("--benchmark-output", help="Write matched block timings and a short CUDA profile")
    args = p.parse_args()
    torch.set_num_threads(1)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    groups = None
    if args.tp_size > 1:
        from tensor_parallel import create_parallel_groups, shard_block

        groups = create_parallel_groups(args.tp_size)
    sys.path.insert(0, args.comfy)
    import comfy.ops
    from comfy.ldm.minimax.model import DiTBlock

    case = torch.load(args.case, weights_only=True)
    with torch.device("meta"):
        block = DiTBlock(
            5376,
            56,
            128,
            14336,
            8,
            1e-5,
            1e-5,
            apply_silu=False,
            adaln_dtype=torch.float32,
            dtype=torch.bfloat16,
            device="meta",
            operations=comfy.ops.manual_cast,
        )
    prefix = f"blocks.{case['block']}."
    with safe_open(args.checkpoint, framework="pt") as f:
        state = {k[len(prefix) :]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    block.load_state_dict(state, assign=True)
    if args.quant_block:
        from nunchaku.models.linear import SVDQW4A4Linear

        quant = load_file(args.quant_block)
        for name in LINEARS:
            original = block.get_submodule(name)
            layer = SVDQW4A4Linear(
                original.in_features, original.out_features, rank=32, precision="nvfp4", bias=False, device="meta"
            )
            layer.load_state_dict(
                {k[len(name) + 1 :]: v for k, v in quant.items() if k.startswith(name + ".")}, assign=True
            )
            parent, attr = name.rsplit(".", 1)
            setattr(block.get_submodule(parent), attr, layer)
    block.cuda().eval().requires_grad_(False)
    block.attn.h3_transport = args.transport
    block.mlp.forward = types.MethodType(eager_mlp, block.mlp)
    x, t, rope = [case[k].cuda() for k in ("x", "t_emb", "rope")]
    captures, handles = {}, []
    if args.diagnostics:

        def capture(name):
            def hook(module, inputs, output):
                captures[name] = (inputs[0].cpu(), output.cpu())

            return hook

        for name in LINEARS:
            handles.append(block.get_submodule(name).register_forward_hook(capture(name)))
    expected = block(x.clone(), t, case["segments"], rope)
    for handle in handles:
        handle.remove()
    group = None if groups is None else groups.sp
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    serial_ms = []
    if args.benchmark_output:
        dist.barrier()
        if dist.get_rank() == 0:
            for repeat in range(7):
                torch.cuda.synchronize()
                begin = time.perf_counter()
                block(x.clone(), t, case["segments"], rope)
                torch.cuda.synchronize()
                if repeat >= 2:
                    serial_ms.append((time.perf_counter() - begin) * 1000)
        dist.barrier()
    if groups is not None:
        shard_block(block, groups)
        block.attn.sp_group = groups.sp
        if args.diagnostics:
            size, tr = groups.tp_size, groups.tp_rank
            for name, (original_input, original_output) in captures.items():
                # A short real-input token slice isolates TP arithmetic from SP/attention.
                original_input, original_output = original_input[:1024].cuda(), original_output[:1024].cuda()
                selected_input, selected_output = original_input, original_output
                if name in ("attn.qkv_proj", "mlp.fc1"):
                    slabs = 3 if name == "attn.qkv_proj" else 2
                    selected_output = torch.cat(
                        [part.chunk(size, -1)[tr] for part in original_output.chunk(slabs, -1)], -1
                    )
                else:
                    selected_input = original_input.chunk(size, -1)[tr].contiguous()
                actual_linear = block.get_submodule(name)(selected_input)
                err = (actual_linear.float() - selected_output.float()).norm() / selected_output.float().norm()
                if dist.get_rank() == 0:
                    print(json.dumps({"linear": name, "tp_relative_rmse_same_input": err.item()}), flush=True)
            del captures, original_input, original_output, selected_input, selected_output, actual_linear
    chunk = math.ceil(len(x) / world)
    start, end = rank * chunk, min((rank + 1) * chunk, len(x))
    local = torch.zeros(chunk, x.shape[1], device=x.device, dtype=x.dtype)
    local[: end - start] = x[start:end]
    local_rope = torch.cat([rope[:, start:end], rope[:, -1:].expand(-1, chunk - (end - start), -1, -1, -1, -1)], 1)
    segments = []
    for a, b, tag in case["segments"]:
        left, right = max(a, start), min(b, end)
        if left < right:
            if isinstance(tag, torch.Tensor):
                tag = tag[left - a : right - a]
            segments.append((left - start, right - start, tag))
    if end - start < chunk:
        tag = case["segments"][-1][2]
        segments.append((end - start, chunk, tag[-1] if isinstance(tag, torch.Tensor) else tag))
    block.attn.forward = types.MethodType(parallel_attention, block.attn)
    actual_local = block(local.clone(), t, segments, local_rope, transformer_options={"h3_sp_tokens": len(x)})
    actual = torch.empty(chunk * world, x.shape[1], device=x.device, dtype=x.dtype)
    dist.all_gather_into_tensor(actual, actual_local.contiguous(), group=group)
    relative = (actual[: len(x)].float() - expected.float()).norm() / expected.float().norm()
    if dist.get_rank() == 0:
        print(
            json.dumps(
                {
                    "block": case["block"],
                    "world_size": world,
                    "tp_size": args.tp_size,
                    "tokens": len(x),
                    "fp4": bool(args.quant_block),
                    "transport": args.transport,
                    "relative_rmse": relative.item(),
                    "passes_legacy_2pct": bool(relative < 0.02),
                    "measure_only": args.measure_only,
                }
            ),
            flush=True,
        )
    assert torch.isfinite(actual).all() and torch.isfinite(relative), "Non-finite distributed output"
    if not args.measure_only:
        assert relative < 0.02, relative.item()
    if args.benchmark_output:
        parallel_ms = []
        for repeat in range(7):
            dist.barrier()
            torch.cuda.synchronize()
            begin = time.perf_counter()
            block(local.clone(), t, segments, local_rope, transformer_options={"h3_sp_tokens": len(x)})
            torch.cuda.synchronize()
            elapsed = torch.tensor((time.perf_counter() - begin) * 1000, device=x.device)
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
            if repeat >= 2:
                parallel_ms.append(elapsed.item())
        folder = Path(args.benchmark_output)
        folder.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as profile:
            block(local.clone(), t, segments, local_rope, transformer_options={"h3_sp_tokens": len(x)})
            torch.cuda.synchronize()
        (folder / f"profile-rank-{dist.get_rank()}.txt").write_text(
            profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
        )
        if dist.get_rank() == 0:
            result = {
                "world_size": world,
                "tp_size": args.tp_size,
                "block": case["block"],
                "tokens": len(x),
                "fp4": bool(args.quant_block),
                "transport": args.transport,
                "relative_rmse": relative.item(),
                "passes_legacy_2pct": bool(relative < 0.02),
                "measure_only": args.measure_only,
                "single_gpu_ms": serial_ms,
                "parallel_ms": parallel_ms,
                "single_gpu_median_ms": statistics.median(serial_ms),
                "parallel_median_ms": statistics.median(parallel_ms),
                "nccl_environment": {key: value for key, value in os.environ.items() if key.startswith("NCCL_")},
            }
            (folder / "benchmark.json").write_text(json.dumps(result, indent=2))
            print(json.dumps(result), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
