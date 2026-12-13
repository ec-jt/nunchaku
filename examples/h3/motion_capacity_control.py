"""Matched BF16/FP4 denoisers: eight-step VC, four-head chunks, lossless layer transfers."""

import argparse
import json
import os
import sys
import types
from pathlib import Path

import torch


def chunked_attention(self, x, rope_freqs=None, transformer_options=None):
    import comfy_kitchen as ck
    from attention import attention_kernel

    tokens = x.shape[0]
    qkv = self.qkv_proj(x).reshape(tokens, 3, self.heads, self.head_dim)
    if getattr(self, "h3_arithmetic_config", {}).get("qk"):
        from native_arithmetic import prepare_qk

        prepare_qk(self, qkv, rope_freqs)
    else:
        ck.rms_rope_split_half_(
            qkv[:, 0][None],
            qkv[:, 1][None],
            rope_freqs,
            self.q_norm.weight,
            self.k_norm.weight,
            epsilon=self.q_norm.eps,
            rot_dim=96,
        )
    pieces = []
    if not hasattr(self, "motion_head_modules"):
        self.motion_head_modules = {}
    for start in range(0, self.heads, 4):
        stop = min(start + 4, self.heads)
        if start not in self.motion_head_modules:
            self.motion_head_modules[start] = types.SimpleNamespace(h3_attention_config=self.h3_attention_config)
        self.motion_head_modules[start].h3_attention_config = self.h3_attention_config
        part = attention_kernel(
            self.motion_head_modules[start],
            qkv[:, 0, start:stop],
            qkv[:, 1, start:stop],
            qkv[:, 2, start:stop],
            transformer_options,
        )
        pieces.append(part.reshape(tokens, (stop - start) * self.head_dim))
    return self.out_proj(torch.cat(pieces, dim=-1))


def build_model(root, precision, devices, svdq="h3-pdd-native-best-r32", projection_dir=None, families="attn.out_proj"):
    sys.path.insert(0, str(root / "ComfyUI"))
    from attention import enable_fast_attention
    from runtime import load_model

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    os.environ["H3_MLP_FUSION"] = "off"
    os.environ["H3_QKV_FUSION"] = "off"
    os.environ["H3_STABLE_LOWRANK"] = "1"
    model = load_model(
        str(root / "models/minimax_h3_fl2va_pruned_bf16.safetensors"),
        devices,
        quant_dir=str(root / "models/h3-svdq-fp4-r32") if precision == "fp4" else None,
        svdq_dir=str(root / "models" / svdq) if precision == "fp4" else None,
        pdd_adapter=str(root / "models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors"),
        pdd_time_embedder=str(root / "models/pdd/time_embedder.safetensors"),
        exact_adaln_path=str(root / "models/h3-exact-adaln-pdd8"),
        bf16_projections_dir=str(projection_dir) if projection_dir else None,
        bf16_projection_families=families,
    )
    enable_fast_attention(model, "vc")
    for block in model.blocks:
        block.attn.forward = types.MethodType(chunked_attention, block.attn)
    return model


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--precision", choices=["bf16", "fp4"], required=True)
    p.add_argument("--svdq", default="h3-pdd-native-best-r32")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--indices", default="3,4")
    p.add_argument("--devices", type=int, default=2)
    p.add_argument("--projection-dir", type=Path)
    p.add_argument("--families", default="attn.out_proj")
    p.add_argument("--conditioning", type=Path)
    a = p.parse_args()
    from runtime import sample

    root = a.root
    a.output.mkdir(parents=True, exist_ok=False)
    devices = [torch.device("cuda", i) for i in range(a.devices)]
    model = build_model(root, a.precision, devices, a.svdq, a.projection_dir, a.families)
    conditions = torch.load(
        a.conditioning or root / "artifacts/bf16-quality/original-conditioning.pt",
        weights_only=True,
        map_location="cpu",
    )
    for index in map(int, a.indices.split(",")):
        result = sample(model, conditions[index], 1344, 768, 124, 8, 1000 + index, devices)
        result.update(
            precision=a.precision,
            capacity_control=True,
            attention_heads_per_call=4,
            transfer_precision="bf16 lossless layer transfers",
            pdd_adapter_mode="merge",
            arithmetic_mode="port",
            svdq_checkpoint=a.svdq if a.precision == "fp4" else None,
        )
        torch.save(result, a.output / f"sample-{index}.pt")
        meta = {k: v for k, v in result.items() if not isinstance(v, torch.Tensor)}
        (a.output / f"sample-{index}.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(json.dumps({"index": index, "precision": a.precision, "seconds": result["denoise_seconds"]}), flush=True)
    (a.output / "complete").touch()


if __name__ == "__main__":
    main()
