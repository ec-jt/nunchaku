"""Compare real H3 block inputs against BF16, including modality errors."""

import argparse
import json
import sys
import types
from pathlib import Path

import torch
from runtime import LINEARS, eager_mlp
from safetensors import safe_open


def error(actual, expected):
    a, b = actual.float(), expected.float()
    return {
        "relative_rmse": ((a - b).square().sum() / b.square().sum().clamp_min(1e-30)).sqrt().item(),
        "cosine": torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item(),
        "max_abs_error": (a - b).abs().max().item(),
    }


@torch.inference_mode()
def benchmark(fn, repetitions=8):
    for _ in range(3):
        fn()
    starts, ends = [], []
    for _ in range(repetitions):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        starts.append(a)
        ends.append(b)
    torch.cuda.synchronize()
    return sorted(a.elapsed_time(b) for a, b in zip(starts, ends))[repetitions // 2]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfy", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--blocks", default="0,24,49")
    parser.add_argument("--cases", help="Optional held-out block inputs; calibration statistics remain separate")
    args = parser.parse_args()
    sys.path.insert(0, args.comfy)
    import comfy.ops
    from comfy.ldm.minimax.model import DiTBlock

    from nunchaku.quantization.svdq_fp4 import convert_linear

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    stats = torch.load(Path(args.calibration) / "activation-max.pt", weights_only=True)
    results = []
    for index in map(int, args.blocks.split(",")):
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
        prefix = f"blocks.{index}."
        with safe_open(args.checkpoint, framework="pt") as f:
            sd = {k[len(prefix) :]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
        block.load_state_dict(sd, assign=True)
        block.to("cuda").eval().requires_grad_(False)
        block.mlp.forward = types.MethodType(eager_mlp, block.mlp)
        originals = {name: block.get_submodule(name) for name in LINEARS}
        paths = sorted(Path(args.cases or args.calibration).glob(f"case-*-b{index:02d}.pt"))
        if not paths:
            raise RuntimeError(f"No captured cases for block {index}")
        expected, cases = [], []
        for path in paths:
            case = torch.load(path, weights_only=True)
            case = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in case.items()}
            cases.append(case)
            expected.append(block(case["x"].clone(), case["t_emb"], case["segments"], case["rope"]).cpu())
        case = cases[0]
        inputs, hooks = {}, []
        for name, module in originals.items():
            hooks.append(
                module.register_forward_pre_hook(
                    lambda m, x, key=name, captured=inputs: captured.__setitem__(key, x[0].detach().clone())
                )
            )
        block(case["x"].clone(), case["t_emb"], case["segments"], case["rope"])
        for hook in hooks:
            hook.remove()
        baseline_ms = benchmark(lambda b=block: b(case["x"].clone(), case["t_emb"], case["segments"], case["rope"]))
        for mode, rank, smoothing in [("plain_fp4", 0, False), ("smooth_fp4", 0, True), ("svdq_fp4_r32", 32, True)]:
            row = {
                "block": index,
                "mode": mode,
                "tokens": len(case["x"]),
                "bf16_block_ms": baseline_ms,
                "linears": {},
                "cases": [],
            }
            for name, original in originals.items():
                converted = convert_linear(
                    original.weight,
                    original.bias,
                    stats[prefix + name],
                    channel_smoothing=smoothing,
                    rank=rank,
                    seed=index,
                )
                quantized = converted.layer
                x = inputs[name]
                metrics = error(quantized(x), original(x))
                metrics["input_shape"] = list(x.shape)
                metrics.update(converted.metrics)
                metrics["bf16_ms"] = benchmark(lambda: original(x))
                metrics["fp4_ms"] = benchmark(lambda: quantized(x))
                row["linears"][name] = metrics
                parent, attr = name.rsplit(".", 1)
                setattr(block.get_submodule(parent), attr, quantized)
            row["fp4_block_ms"] = benchmark(
                lambda b=block: b(case["x"].clone(), case["t_emb"], case["segments"], case["rope"])
            )
            for item, reference, path in zip(cases, expected, paths):
                actual = block(item["x"].clone(), item["t_emb"], item["segments"], item["rope"])
                reference = reference.cuda()
                metrics = {"case": path.name, **error(actual, reference)}
                metrics["modalities"] = {
                    ("video", "text", "audio")[tag % 3]: error(actual[a:b], reference[a:b])
                    for a, b, tag in item["segments"]
                }
                row["cases"].append(metrics)
            results.append(row)
            Path(args.output).write_text(json.dumps(results, indent=2))
            print(
                json.dumps(
                    {
                        "block": index,
                        "mode": mode,
                        "bf16_ms": baseline_ms,
                        "fp4_ms": row["fp4_block_ms"],
                        "mean_relative_rmse": sum(x["relative_rmse"] for x in row["cases"]) / len(row["cases"]),
                    }
                ),
                flush=True,
            )
        del block, originals, cases, inputs, expected
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
