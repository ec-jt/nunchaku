"""Audit the four-step export and compare fused adapters with separate LoRA."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from calibrated_runtime import read_layer
from convert_fp6 import sha256
from safetensors.torch import load_file

from nunchaku.lora.flux.packer import NunchakuWeightPacker


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    artifact = root / "artifacts/delta-fourtune-vc"
    trained = root / "models/h3-fourtune-pilot-4step"
    control = root / "models/h3-fourtune-untrained-4step"
    student = json.loads((trained / "manifest.json").read_text())
    original = json.loads((control / "manifest.json").read_text())
    adapters = torch.load(artifact / "distillation/adapters-latest.pt", weights_only=True)
    if student.get("student_nfe") != 4 or len(student["layers"]) != 200 or len(adapters) != 400:
        raise ValueError("Incomplete student checkpoint")
    packer = NunchakuWeightPacker(4)
    for name, entry in student["layers"].items():
        state = load_file(str(trained / entry["file"]))
        frozen = load_file(str(control / original["layers"][name]["file"]))
        if sha256(trained / entry["file"]) != entry["sha256"]:
            raise ValueError(f"Student hash mismatch: {name}")
        rank = original["layers"][name]["rank"]
        if entry["rank"] != rank + 64:
            raise ValueError(f"Unexpected adapter rank: {name}")
        if entry["weight_global_scale"] != original["layers"][name]["weight_global_scale"]:
            raise ValueError(f"Frozen weight scale changed: {name}")
        for key, tensor in state.items():
            if key in ("proj_down", "proj_up"):
                down = key == "proj_down"
                merged = packer.unpack_lowrank_weight(tensor, down=down)
                base = packer.unpack_lowrank_weight(frozen[key], down=down)
                addition = adapters[name + (".lora_down" if down else ".lora_up")]
                torch.testing.assert_close(merged, torch.cat((base, addition), 0 if down else 1), rtol=0, atol=0)
            else:
                if tensor.dtype != frozen[key].dtype or tensor.shape != frozen[key].shape:
                    raise ValueError(f"Frozen tensor layout changed: {name}.{key}")
                if not torch.equal(tensor.view(torch.uint8), frozen[key].view(torch.uint8)):
                    raise ValueError(f"Frozen tensor changed: {name}.{key}")
    del state, frozen, merged, base
    rows = []
    for block in (0, 36):
        name = f"blocks.{block}.attn.qkv_proj"
        fused = read_layer(trained, name, student["layers"][name]).cuda()
        baseline = read_layer(control, name, original["layers"][name]).cuda()
        down, up = [adapters[name + suffix].cuda() for suffix in (".lora_down", ".lora_up")]
        for step in (0, 7):
            capture = artifact / f"captures/linear-p3-s{step}-b{block}.pt"
            x = torch.load(capture, weights_only=True)["x"].cuda()
            separate = baseline(x) + F.linear(F.linear(x, down), up)
            combined = fused(x)
            error = float((combined.float() - separate.float()).norm() / separate.float().norm())
            if not torch.isfinite(combined).all() or error > 0.01:
                raise RuntimeError(f"Fused export differs from separate adapter: {name}, {step}, {error}")
            rows.append(dict(layer=name, step=step, relative_rmse=error))
            del x, separate, combined
        del fused, baseline, down, up
    report = dict(
        validated_layers=200,
        adapter_tensors=400,
        fused_adapter_comparisons=rows,
        student_manifest_sha256=sha256(trained / "manifest.json"),
        control_manifest_sha256=sha256(control / "manifest.json"),
        adapter_snapshot_sha256=sha256(artifact / "distillation/adapters-latest.pt"),
        training_log_sha256=sha256(artifact / "distillation/training.jsonl"),
    )
    (artifact / "export-validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
