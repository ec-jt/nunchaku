"""Calibrate disjoint PDD/decoder layers with pinned upstream DeepCompressor."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from convert_fp6 import pdd_factors, sha256
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from nunchaku.quantization.svdq_calibration import DEEPCOMPRESSOR_COMMIT, AttentionOutput, calibrate_linear


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--comfy", required=True)
    p.add_argument("--deepcompressor", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--pdd-adapter")
    p.add_argument("--smd-root")
    p.add_argument("--smd-fused-transformer", help="Actual native-loader fused export for SMD calibration")
    p.add_argument("--calibration", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--stage", choices=["dit", "decoder"], required=True)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--activation-backend", choices=["upstream", "native"], default="upstream")
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--layers", help="Comma-separated exact layer names for pilots")
    p.add_argument("--assemble", action="store_true")
    args = p.parse_args()
    if bool(args.smd_root) != bool(args.smd_fused_transformer) or (
        args.smd_root and (args.stage != "dit" or args.pdd_adapter)
    ):
        p.error("SMD requires both its release and fused transformer, and excludes a PDD adapter")
    sys.path[:0] = [args.comfy, args.deepcompressor]
    revision = subprocess.check_output(["git", "-C", args.deepcompressor, "rev-parse", "HEAD"], text=True).strip()
    if revision != DEEPCOMPRESSOR_COMMIT:
        raise ValueError("DeepCompressor revision differs from the reviewed recipe")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(12345)
    output, calibration = Path(args.output), Path(args.calibration)
    output.mkdir(parents=True, exist_ok=True)
    student_hash = sha256(Path(args.smd_root) / "smd_lora.safetensors") if args.smd_root else None
    files = sorted(calibration.glob("*.pt"))
    if args.layers:
        selected = set(args.layers.split(","))
        files = [f for f in files if f.stem in selected]
        if len(files) != len(selected):
            raise ValueError("Missing requested captures")
    if not files:
        raise ValueError("No calibration captures")
    if args.assemble:
        entries = {f.stem: json.loads((output / f"{f.stem}.json").read_text()) for f in files}
        if any(e.get("student_adapter_sha256") != student_hash for e in entries.values()):
            raise ValueError("Assembly would mix student identities")
        if student_hash and any(
            "qkv" in name and entry["metrics"].get("attention_arithmetic") != "native_bf16"
            for name, entry in entries.items()
        ):
            raise ValueError("SMD QKV calibration requires native attention arithmetic")
        if any(e["metrics"].get("activation_backend", "upstream") != args.activation_backend for e in entries.values()):
            raise ValueError("Assembly would mix activation calibration backends")
        expected = 200 if args.stage == "dit" else 144
        if len(entries) != expected:
            raise ValueError(f"Expected {expected} calibrated layers, found {len(entries)}")
        manifest = dict(
            stage=args.stage,
            format="h3_smd_svdquant_v1" if args.smd_root else "h3_deepcompressor_svdquant_v1",
            layers=entries,
            pdd_merged_before_quantization=args.stage == "dit" and not args.smd_root,
            source_sha256=sha256(args.checkpoint),
            deepcompressor_commit=revision,
            activation_backend=args.activation_backend,
            pdd_adapter_sha256=sha256(args.pdd_adapter) if args.pdd_adapter else None,
            calibration={f.name: sha256(f) for f in files},
        )
        if args.smd_root:
            manifest.update(
                student="smd",
                student_nfe=8,
                student_adapter_sha256=student_hash,
                fused_transformer=args.smd_fused_transformer,
            )
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(json.dumps({"assembled": str(output), "layers": len(entries)}), flush=True)
        return
    if not 0 <= args.worker < args.workers:
        raise ValueError("Invalid worker assignment")
    adapter, scale = None, None
    native_smd = None
    if args.smd_root:
        from smd import NativeSMDWeights

        native_smd = NativeSMDWeights(args.smd_fused_transformer)
    elif args.stage == "dit":
        adapter = load_file(args.pdd_adapter)
        with safe_open(args.pdd_adapter, framework="pt") as f:
            meta = f.metadata()
            scale = float(meta["lora_alpha"]) / int(meta["lora_rank"])
    with safe_open(args.checkpoint, framework="pt") as source:

        def read_linear(name):
            w = (native_smd.projection(name) if native_smd else source.get_tensor(name + ".weight")).cuda()
            if adapter is not None:
                parts = name.split(".", 2)
                down, up = pdd_factors(adapter, int(parts[1]), parts[2], scale)
                w = (w.float() + up.cuda().float() @ down.cuda().float()).to(w.dtype)
            bias = None
            if name + ".bias" in source.keys():
                bias = (native_smd.projection(name, "bias") if native_smd else source.get_tensor(name + ".bias")).cuda()
            layer = nn.Linear(w.shape[1], w.shape[0], bias=bias is not None, device="meta", dtype=w.dtype)
            layer.weight = nn.Parameter(w, requires_grad=False)
            if bias is not None:
                layer.bias = nn.Parameter(bias, requires_grad=False)
            return layer

        for path in files[args.worker :: args.workers]:
            name = path.stem
            if (output / f"{name}.json").exists():
                previous = json.loads((output / f"{name}.json").read_text())
                if previous.get("student_adapter_sha256") != student_hash:
                    raise ValueError("Resume would mix student identities")
                if student_hash and "qkv" in name and previous["metrics"].get("attention_arithmetic") != "native_bf16":
                    raise ValueError("SMD resume would mix attention arithmetic")
                if previous["capture_sha256"] != sha256(path) or previous["rank"] != args.rank:
                    raise ValueError("Resume would mix different calibration data or ranks")
                if previous["metrics"].get("activation_backend", "upstream") != args.activation_backend:
                    raise ValueError("Resume would mix activation calibration backends")
                print(json.dumps({"resumed": name}), flush=True)
                continue
            print(json.dumps({"calibrating": name}), flush=True)
            capture = torch.load(path, weights_only=True)
            if any(r["split"] != "calibration" for r in capture["records"]):
                raise ValueError("Held-out data in calibration")
            linear = read_linear(name)
            target = None
            if "qkv" in name:
                # Normalize an omitted leading batch dimension in H3's RoPE table.
                capture["rope"] = [r.unsqueeze(0) if r.ndim == 5 else r for r in capture["rope"]]
                prefix = name.rsplit(".", 1)[0]
                if args.stage == "dit":
                    out = read_linear(prefix + ".out_proj")
                    qw = source.get_tensor(prefix + ".q_norm.weight").cuda()
                    kw = source.get_tensor(prefix + ".k_norm.weight").cuda()
                    heads, dim = 56, 128
                else:
                    out = read_linear(prefix + ".to_out")
                    qw = kw = torch.ones(64, device="cuda", dtype=linear.weight.dtype)
                    heads, dim = 32, 64
                target = AttentionOutput(
                    linear,
                    out,
                    heads,
                    dim,
                    1e-5,
                    qw,
                    kw,
                    interleaved=args.stage == "decoder",
                    native_qk=bool(args.smd_root),
                )
            layer, metrics = calibrate_linear(
                linear,
                capture,
                rank=args.rank,
                activation_backend=args.activation_backend,
                eval_module=target,
                diagnostic_path=output / "failed-validation" / f"{name}.pt",
            )
            filename = f"{name}.safetensors"
            if target is not None:
                metrics["attention_arithmetic"] = "native_bf16" if args.smd_root else "comfy_fused"
            temporary = output / (filename + ".partial")
            save_file({k: v.cpu().contiguous() for k, v in layer.state_dict().items()}, str(temporary))
            temporary.replace(output / filename)
            entry = dict(
                file=filename,
                in_features=layer.in_features,
                out_features=layer.out_features,
                rank=args.rank,
                weight_global_scale=layer.wtscale,
                metrics=metrics,
                sha256=sha256(output / filename),
                capture_sha256=sha256(path),
                student_adapter_sha256=student_hash,
            )
            (output / f"{name}.json").write_text(json.dumps(entry, indent=2))
            print(json.dumps({"completed": name, **entry}), flush=True)
            del layer, linear, target, capture
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
