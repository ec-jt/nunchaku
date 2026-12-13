"""Separate SMD port, attention and quantization effects with common capacity placement."""

import argparse
import hashlib
import json
import os
import sys
import types
from pathlib import Path

import torch
from motion_capacity_control import chunked_attention
from runtime import load_model, sample


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--exact-adaln-path", required=True)
    p.add_argument("--precision", choices=("bf16", "fp4"), default="bf16")
    p.add_argument("--svdq-dir")
    p.add_argument("--attention", default="bf16,vc")
    p.add_argument("--arithmetic-mode", choices=("port", "both"), default="both")
    p.add_argument("--indices", default="3,4,1,2")
    p.add_argument("--seed-base", type=int, default=1000)
    p.add_argument("--devices", type=int, default=4)
    a = p.parse_args()
    if bool(a.svdq_dir) != (a.precision == "fp4"):
        p.error("FP4 requires an explicit SMD calibration")
    backends = a.attention.split(",")
    if any(b not in ("bf16", "vc") for b in backends):
        p.error("Only the declared dense attention controls are supported")
    sys.path.insert(0, str(a.root / "ComfyUI"))
    from attention import enable_fast_attention

    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    os.environ.update(H3_MLP_FUSION="off", H3_QKV_FUSION="off", H3_STABLE_LOWRANK="1")
    a.output.mkdir(parents=True, exist_ok=False)
    devices = [torch.device("cuda", i) for i in range(a.devices)]
    model = load_model(
        str(a.root / "models/minimax_h3_fl2va_pruned_bf16.safetensors"),
        devices,
        smd_root=str(a.root / "models/smd8-t2va"),
        exact_adaln_path=a.exact_adaln_path,
        arithmetic_mode=a.arithmetic_mode,
        quant_dir=str(a.root / "models/h3-svdq-fp4-r32") if a.precision == "fp4" else None,
        svdq_dir=a.svdq_dir,
    )
    conditions = torch.load(a.root / "artifacts/bf16-quality/original-conditioning.pt", weights_only=True)
    for backend in backends:
        folder = a.output / backend / "latents"
        folder.mkdir(parents=True)
        enable_fast_attention(model, backend)
        for block in model.blocks:
            block.attn.forward = types.MethodType(chunked_attention, block.attn)
            if hasattr(block.attn, "motion_head_modules"):
                block.attn.motion_head_modules.clear()
        for index in map(int, a.indices.split(",")):
            result = sample(model, conditions[index], 1344, 768, 124, 8, a.seed_base + index, devices)
            result.update(
                precision=a.precision,
                arithmetic_mode=a.arithmetic_mode,
                capacity_control=True,
                attention_heads_per_call=4,
                transfer_precision="BF16 lossless layer transfers",
                quant_manifest_sha256=(
                    hashlib.sha256((Path(a.svdq_dir) / "manifest.json").read_bytes()).hexdigest()
                    if a.svdq_dir
                    else None
                ),
            )
            torch.save(result, folder / f"sample-{index}.pt")
            meta = {k: v for k, v in result.items() if not isinstance(v, torch.Tensor)}
            (folder / f"sample-{index}.json").write_text(json.dumps(meta, indent=2) + "\n")
            print(json.dumps(dict(backend=backend, index=index, seconds=result["denoise_seconds"])), flush=True)
    (a.output / "complete").touch()


if __name__ == "__main__":
    main()
