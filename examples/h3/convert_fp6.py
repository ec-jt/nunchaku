"""Offline H3 W6A6 conversion, with PDD merged before quantization."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from pdd import swiglu_to_native
from runtime import LINEARS
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from nunchaku.quantization.mxfp6 import convert_linear


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pdd_factors(adapter, block, name, scale):
    prefix = f"transformer_blocks.{block}."
    if name == "attn.qkv_proj":
        down = torch.cat([adapter[prefix + f"attn.to_{a}.lora_down"] for a in "qkv"])
        up = torch.block_diag(*[adapter[prefix + f"attn.to_{a}.lora_up"] for a in "qkv"])
    else:
        source = {"attn.out_proj": "attn.to_out.0", "mlp.fc1": "ff.net.0.proj", "mlp.fc2": "ff.net.2"}[name]
        down, up = [adapter[prefix + source + suffix] for suffix in (".lora_down", ".lora_up")]
        if name == "mlp.fc1":
            up = swiglu_to_native(up)
    return down, up * scale


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--stats", required=True)
    p.add_argument("--pdd-adapter", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--blocks", default="all")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--assemble", action="store_true")
    args = p.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    blocks = list(range(50)) if args.blocks == "all" else [int(x) for x in args.blocks.split(",")]
    if len(set(blocks)) != len(blocks) or not all(0 <= i < 50 for i in blocks):
        raise ValueError("Invalid block indices")
    if args.assemble:
        rows = [json.loads((output / f"block-{i:02d}.json").read_text()) for i in blocks]
        if any(r["rank"] != args.rank for r in rows):
            raise ValueError("Mixed rank conversions")
        manifest = dict(
            format="h3_w6a6_e2m3_group32_e8m0_v1",
            rank=args.rank,
            blocks=rows,
            source_checkpoint=str(Path(args.checkpoint).resolve()),
            source_sha256=sha256(args.checkpoint),
            calibration_sha256=sha256(args.stats),
            pdd_adapter_sha256=sha256(args.pdd_adapter),
            pdd_merged_before_quantization=True,
            scale_policy="DeepCompressor PR59 rounded-maximum exponent",
            scope=list(LINEARS),
        )
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(json.dumps({"assembled": str(output), "blocks": len(rows)}), flush=True)
        return
    if not 0 <= args.worker < args.workers:
        raise ValueError("Invalid worker assignment")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    stats = torch.load(args.stats, weights_only=True)
    adapter = load_file(args.pdd_adapter)
    with safe_open(args.pdd_adapter, framework="pt") as source:
        metadata = source.metadata()
    scale = float(metadata["lora_alpha"]) / int(metadata["lora_rank"])
    with safe_open(args.checkpoint, framework="pt") as source:
        for index in blocks[args.worker :: args.workers]:
            start, packed, metrics = time.perf_counter(), {}, {}
            for name in LINEARS:
                prefix = f"blocks.{index}.{name}"
                weight = source.get_tensor(prefix + ".weight").cuda()
                down, up = pdd_factors(adapter, index, name, scale)
                # Same BF16 merge boundary as the PDD BF16 control.
                weight = (weight.float() + up.cuda().float() @ down.cuda().float()).bfloat16()
                bias = source.get_tensor(prefix + ".bias").cuda() if prefix + ".bias" in source.keys() else None
                layer, metrics[name] = convert_linear(weight, bias, stats[prefix], rank=args.rank, seed=index)
                packed.update({name + "." + k: v.cpu().contiguous() for k, v in layer.state_dict().items()})
                del layer, weight, bias
            path = output / f"block-{index:02d}.safetensors"
            temporary = path.with_suffix(".partial")
            save_file(packed, str(temporary))
            temporary.replace(path)
            row = dict(
                block=index,
                rank=args.rank,
                seconds=time.perf_counter() - start,
                metrics=metrics,
                bytes=path.stat().st_size,
                sha256=sha256(path),
            )
            (output / f"block-{index:02d}.json").write_text(json.dumps(row, indent=2))
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
