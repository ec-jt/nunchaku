"""Explicit PDD-only BF16 projection controls; never applied to reference models."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

FAMILIES = ("attn.qkv_proj", "attn.out_proj", "mlp.fc2")


def apply_projection_control(model, directory, families, dtype="bf16"):
    from calibrated_runtime import CalibratedLinear

    manifest = json.loads((Path(directory) / "manifest.json").read_text())
    pdd = getattr(model, "pdd_config", {})
    svdq = getattr(model, "h3_svdquant_config", {})
    if (
        manifest.get("format") != "h3_pdd_bf16_projection_control_v1"
        or pdd.get("nfe") != 8
        or manifest.get("pdd_adapter_sha256") != pdd.get("adapter_sha256")
        or manifest.get("source_sha256") != svdq.get("source_sha256")
        or not svdq.get("pdd_merged_before_quantization")
    ):
        raise ValueError("BF16 projection controls require the matching eight-step PDD T2VA model")
    selected = set(families.split(","))
    if dtype not in ("bf16", "fp8"):
        raise ValueError("Projection control dtype must be BF16 or FP8")
    if not selected or not selected <= set(FAMILIES):
        raise ValueError("Select explicit QKV, attention-output and/or FC2 projection families")
    names = [n for n in manifest["layers"] if n.split(".", 2)[-1] in selected]
    expected = {f"blocks.{i}.{family}" for i in range(len(model.blocks)) for family in selected}
    if set(names) != expected:
        raise ValueError("Incomplete BF16 projection family")
    replacements = []
    for name in names:
        old = model.get_submodule(name)
        if not isinstance(old, CalibratedLinear):
            raise ValueError("Only calibrated PDD FP4 projections may be replaced")
        state = load_file(str(Path(directory) / manifest["layers"][name]["file"]))
        if state["weight"].shape != (old.out_features, old.in_features) or state["weight"].dtype != torch.bfloat16:
            raise ValueError("Unexpected restored projection shape/dtype")
        with torch.device("meta"):
            linear = torch.nn.Linear(old.in_features, old.out_features, bias="bias" in state, dtype=torch.bfloat16)
        linear.load_state_dict(state, strict=True, assign=True)
        if dtype == "fp8":
            from motion_fp8 import MotionFP8Linear

            linear = MotionFP8Linear(linear)
        replacements.append((name, linear.eval().requires_grad_(False)))
    for name, linear in replacements:
        parent, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), child, linear)
    model.h3_projection_control = dict(
        format=manifest["format"],
        families=sorted(selected),
        layers=names,
        source_sha256=manifest["source_sha256"],
        pdd_adapter_sha256=manifest["pdd_adapter_sha256"],
        projection_dtype=dtype,
    )


@torch.inference_mode()
def main():
    from convert_fp6 import pdd_factors, sha256

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--families", default="attn.out_proj,mlp.fc2")
    a = p.parse_args()
    families = a.families.split(",")
    if len(set(families)) != len(families) or not set(families) <= set(FAMILIES):
        raise ValueError("Invalid projection families")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    checkpoint = a.root / "models/minimax_h3_fl2va_pruned_bf16.safetensors"
    adapter_path = a.root / "models/pdd/MiniMax-H3-FL2VA-Acc-8Step.safetensors"
    a.output.mkdir(parents=True, exist_ok=False)
    adapter = load_file(str(adapter_path))
    with safe_open(adapter_path, framework="pt") as f:
        scale = float(f.metadata()["lora_alpha"]) / int(f.metadata()["lora_rank"])
    entries = {}
    with safe_open(checkpoint, framework="pt") as f:
        for i in range(50):
            for family in families:
                name = f"blocks.{i}.{family}"
                weight = f.get_tensor(name + ".weight")
                down, up = pdd_factors(adapter, i, family, scale)
                # Match runtime.apply_pdd's FP32 product, addition, BF16 boundary.
                weight = (weight.float() + up.float() @ down.float()).bfloat16()
                state = {"weight": weight.cpu().contiguous()}
                if name + ".bias" in f.keys():
                    state["bias"] = f.get_tensor(name + ".bias").contiguous()
                filename = name + ".safetensors"
                save_file(state, str(a.output / filename))
                entries[name] = {"file": filename, "sha256": sha256(a.output / filename)}
                del weight, down, up, state
            print(json.dumps({"block": i}), flush=True)
    manifest = dict(
        format="h3_pdd_bf16_projection_control_v1",
        layers=entries,
        source_sha256=sha256(checkpoint),
        pdd_adapter_sha256=sha256(adapter_path),
    )
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
