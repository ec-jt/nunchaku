"""Matched-input BF16/FP4/FP6 latency and error on captured PDD activations."""

import argparse
import json
import statistics
import time
from functools import partial
from pathlib import Path

import torch
from convert_fp6 import pdd_factors
from pdd import add_linear_adapter
from safetensors import safe_open
from safetensors.torch import load_file

from nunchaku.models.linear import SVDQW4A4Linear
from nunchaku.ops import mxfp6 as ops
from nunchaku.quantization.mxfp6 import MXFP6Linear


def latency(fn, repeats=15):
    for _ in range(3):
        fn()
    values = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter() - start) * 1000)
        del out
    return dict(median_ms=statistics.median(values), samples_ms=values)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--fp4-dir", required=True)
    p.add_argument("--fp6-dir", required=True)
    p.add_argument("--pdd-adapter", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--blocks", default="all")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    inputs = torch.load(args.inputs, weights_only=True)
    adapter = load_file(args.pdd_adapter)
    with safe_open(args.pdd_adapter, framework="pt") as f:
        meta = f.metadata()
    scale = float(meta["lora_alpha"]) / int(meta["lora_rank"])
    manifest = json.loads((Path(args.fp6_dir) / "manifest.json").read_text())
    selected = None if args.blocks == "all" else set(map(int, args.blocks.split(",")))
    rows = []
    ops.extension()
    with safe_open(args.checkpoint, framework="pt") as source:
        for key, captured in inputs.items():
            index = int(key.split(".")[1])
            if selected is not None and index not in selected:
                continue
            name = ".".join(key.split(".")[2:])
            x = captured.cuda().reshape(-1, captured.shape[-1]).contiguous()
            down, up = pdd_factors(adapter, index, name, scale)
            original = source.get_tensor(key + ".weight").cuda()
            weight = (original.float() + up.cuda().float() @ down.cuda().float()).bfloat16()
            bias = source.get_tensor(key + ".bias").cuda() if key + ".bias" in source.keys() else None
            del original
            bf16 = partial(torch.nn.functional.linear, x, weight, bias)
            expected = bf16()
            row = dict(key=key, shape=[len(x), weight.shape[0], weight.shape[1]], bf16=latency(bf16))
            fp4_state = load_file(str(Path(args.fp4_dir) / f"block-{index:02d}.safetensors"))
            fp4 = SVDQW4A4Linear(
                weight.shape[1], weight.shape[0], rank=32, bias=bias is not None, precision="nvfp4", device="meta"
            )
            fp4.load_state_dict(
                {k[len(name) + 1 :]: v for k, v in fp4_state.items() if k.startswith(name + ".")}, assign=True
            )
            add_linear_adapter(fp4, down, up)
            fp4.cuda()
            fp6_state = load_file(str(Path(args.fp6_dir) / f"block-{index:02d}.safetensors"))
            fp6 = MXFP6Linear(
                weight.shape[1], weight.shape[0], rank=manifest["rank"], bias=bias is not None, device="meta"
            )
            fp6.load_state_dict(
                {k[len(name) + 1 :]: v for k, v in fp6_state.items() if k.startswith(name + ".")}, assign=True
            )
            fp6.cuda()
            for label, layer, variant in [("fp4", fp4, None), ("fp6_cooperative", fp6, 0), ("fp6_pingpong", fp6, 1)]:
                if variant is not None:
                    layer.variant = variant
                result = layer(x)
                diff = (result.float() - expected.float()).norm() / expected.float().norm()
                again = layer(x)
                repeat_diff = (result.float() - again.float()).norm() / result.float().norm()
                row[label] = dict(
                    latency(partial(layer, x)),
                    relative_rmse=diff.item(),
                    repeat_relative_rmse=repeat_diff.item(),
                    finite=bool(torch.isfinite(result).all()),
                )
                del result, again
            q, s = ops.quantize(x, fp6.smooth)
            row["fp6_quantize"] = latency(partial(ops.quantize, x, fp6.smooth))
            for variant in (0, 1):
                row[f"fp6_gemm_{variant}"] = latency(
                    partial(ops.gemm, q, s, fp6.qweight, fp6.wscales, fp6.in_features, variant)
                )
            rows.append(row)
            Path(args.output).write_text(json.dumps(dict(fp6_manifest=manifest, rows=rows), indent=2))
            print(
                json.dumps(
                    {
                        k: v if k in ("key", "shape") else {s: t for s, t in v.items() if s != "samples_ms"}
                        for k, v in row.items()
                    }
                ),
                flush=True,
            )
            del bf16, x, weight, expected, fp4, fp6, fp4_state, fp6_state, q, s


if __name__ == "__main__":
    main()
