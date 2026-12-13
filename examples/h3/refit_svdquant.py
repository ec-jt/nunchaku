"""Refit existing rank-32 up factors against native inference errors.

Residual FP4 codes/microscales, smoothing and down factors remain fixed. Prompts
0/1 fit a regularized correction; calibration prompt 2 selects or rejects it.
Neither held-out prompts nor generated review frames enter selection.
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from calibrated_runtime import read_layer
from convert_fp6 import pdd_factors, sha256
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from nunchaku.lora.flux.packer import NunchakuWeightPacker
from nunchaku.quantization.native_calibration import unpack_lowrank
from nunchaku.quantization.research_fp4 import unpack_channels


def normalized_error(actual, target):
    return (actual.float() - target.float()).square().mean() / target.float().square().mean().clamp_min(1e-20)


@torch.inference_mode()
def refit(layer, weight, bias, capture, *, channel_gain=False):
    if layer.rank != 32:
        raise ValueError("This experiment retains rank 32")
    packer = NunchakuWeightPacker(4)
    original = layer.proj_up.detach().clone()
    original_channels = layer.wcscales.detach().clone()
    channels = unpack_channels(original_channels).float()
    up = packer.unpack_lowrank_weight(original, down=False).float()
    records = capture["records"]
    if any(r["split"] != "calibration" or r["prompt_index"] not in (0, 1, 2) for r in records):
        raise ValueError("Only the original calibration split may enter refitting")
    device = layer.proj_up.device
    gram = torch.zeros(32, 32, device=device, dtype=torch.float64)
    cross = torch.zeros(32, layer.out_features, device=device, dtype=torch.float64)
    qcross = torch.zeros_like(cross) if channel_gain else None
    qsquare = torch.zeros(layer.out_features, device=device, dtype=torch.float64) if channel_gain else None
    qerror = torch.zeros_like(qsquare) if channel_gain else None
    validation, train_errors = [], []
    for x, record in zip(capture["inputs"], records, strict=True):
        x = x.reshape(-1, layer.in_features).to(device).contiguous()
        truth = F.linear(x, weight, bias)
        quant = layer.quantize(x)
        actual = layer.forward_quant(*quant, torch.empty_like(truth))
        error = normalized_error(actual, truth).item()
        if record["prompt_index"] == 2:
            validation.append((quant, truth, error, dict(record)))
        else:
            z = unpack_lowrank(quant[2], x.shape[0]).double()
            residual = (truth.float() - actual.float()).double()
            importance = 1.0 / (truth.float().square().mean().item() * x.shape[0] + 1e-20)
            gram.addmm_(z.T, z, alpha=importance)
            cross.addmm_(z.T, residual, alpha=importance)
            if channel_gain:
                # Existing epilogue channel scaling affects only the FP4 term.
                # Use native output with its low-rank term disabled as a feature.
                layer.proj_up.zero_()
                q = layer.forward_quant(*quant, torch.empty_like(truth)).double()
                layer.proj_up.copy_(original)
                if layer.bias is not None:
                    q -= unpack_channels(layer.bias).double()
                qcross.addmm_(z.T, q, alpha=importance)
                qsquare += q.square().sum(0) * importance
                qerror += (q * residual).sum(0) * importance
            train_errors.append(error)
    if not train_errors or not validation:
        raise ValueError("Both fitting and validation prompts are required")
    base = sum(row[2] for row in validation) / len(validation)
    best, selected, selected_channels, history = base, original, original_channels, []
    diag = gram.diagonal().mean().clamp_min(1e-30)
    identity = torch.eye(32, device=gram.device, dtype=gram.dtype)
    for ridge in (0.001, 0.01, 0.1, 1.0):
        system = gram + ridge * diag * identity
        solution = torch.linalg.solve(system, cross)
        if channel_gain:
            qsolution = torch.linalg.solve(system, qcross)
            denominator = (qsquare - (qcross * qsolution).sum(0) + ridge * qsquare).clamp_min(1e-30)
            # Leave margin for BF16 channel-scale rounding within the 10% bound.
            gain = ((qerror - (qcross * solution).sum(0)) / denominator).clamp(-0.09, 0.09)
            solution = solution - qsolution * gain
        delta = solution.T.float()
        for blend in (0.25, 0.5, 1.0):
            proposed = packer.pack_lowrank_weight((up + blend * delta).to(original.dtype), down=False)
            layer.proj_up.copy_(proposed)
            if channel_gain:
                proposed_channels = packer.pack_scale((channels * (1 + blend * gain.float())).to(original.dtype), -1)
                layer.wcscales.copy_(proposed_channels)
            errors = []
            for quant, truth, _, _ in validation:
                actual = layer.forward_quant(*quant, torch.empty_like(truth))
                errors.append(normalized_error(actual, truth).item())
            mean = sum(errors) / len(errors)
            worst = max(a / max(row[2], 1e-20) for a, row in zip(errors, validation, strict=True))
            admissible = all(torch.isfinite(torch.tensor(errors))) and worst <= 1.10
            history.append(
                dict(ridge=ridge, blend=blend, mean_nmse=mean, worst_call_ratio=worst, admissible=admissible)
            )
            if admissible and mean < best and mean < base * 0.995:
                best, selected = mean, proposed.clone()
                selected_channels = layer.wcscales.clone()
    layer.proj_up.copy_(selected)
    layer.wcscales.copy_(selected_channels)
    return dict(
        fit_prompts=[0, 1],
        validation_prompts=[2],
        fit_calls=len(train_errors),
        validation_calls=len(validation),
        baseline_validation_nmse=base,
        selected_validation_nmse=best,
        changed=not torch.equal(selected, original) or not torch.equal(selected_channels, original_channels),
        channel_gain=channel_gain,
        maximum_channel_gain_change=(unpack_channels(selected_channels).float() / channels - 1).abs().max().item(),
        candidates=history,
        baseline_validation_records=[dict(metadata=row[3], nmse=row[2]) for row in validation],
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--pdd-adapter")
    p.add_argument("--smd-root")
    p.add_argument("--smd-fused-transformer")
    p.add_argument("--calibration", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--layers")
    p.add_argument(
        "--channel-gain", action="store_true", help="Also refit existing output-channel scales, bounded to ±10%"
    )
    p.add_argument("--assemble", action="store_true")
    args = p.parse_args()
    if args.smd_root:
        if args.pdd_adapter or not args.smd_fused_transformer:
            p.error("SMD refitting requires its native fused export and excludes PDD")
    elif not args.pdd_adapter or args.smd_fused_transformer:
        p.error("Declare either the PDD teacher or the complete SMD teacher")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    os.environ["H3_STABLE_LOWRANK"] = "1"
    source, output, captures = Path(args.source), Path(args.output), Path(args.calibration)
    manifest = json.loads((source / "manifest.json").read_text())
    student_hash = sha256(Path(args.smd_root) / "smd_lora.safetensors") if args.smd_root else sha256(args.pdd_adapter)
    key = "student_adapter_sha256" if args.smd_root else "pdd_adapter_sha256"
    if manifest.get(key) != student_hash or manifest["source_sha256"] != sha256(args.checkpoint):
        raise ValueError("Teacher and calibrated source checkpoint identity differ")
    names = sorted(manifest["layers"])
    if args.layers:
        wanted = set(args.layers.split(","))
        if not wanted <= set(names):
            raise ValueError("Unknown pilot layer")
        names = [n for n in names if n in wanted]
    output.mkdir(parents=True, exist_ok=True)
    if args.assemble:
        if len(names) != 200:
            raise ValueError("Final export must cover all 200 projections")
        manifest["layers"] = {n: json.loads((output / (n + ".json")).read_text()) for n in names}
        if any(e["refit"].get("channel_gain", False) != args.channel_gain for e in manifest["layers"].values()):
            raise ValueError("Assembly would mix refit recipes")
        manifest.update(
            format="h3_smd_svdquant_v1" if args.smd_root else "h3_native_up_refit_v1",
            refit_source_sha256=sha256(source / "manifest.json"),
        )
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return
    if not 0 <= args.worker < args.workers:
        raise ValueError("Invalid worker assignment")
    adapter = native_smd = None
    if args.smd_root:
        from smd import NativeSMDWeights

        native_smd = NativeSMDWeights(args.smd_fused_transformer)
    else:
        adapter = load_file(args.pdd_adapter)
        with safe_open(args.pdd_adapter, framework="pt") as f:
            scale = float(f.metadata()["lora_alpha"]) / int(f.metadata()["lora_rank"])
    with safe_open(args.checkpoint, framework="pt") as checkpoint:
        for name in names[args.worker :: args.workers]:
            started = time.perf_counter()
            source_entry = manifest["layers"][name]
            capture_path = captures / (name + ".pt")
            provenance = dict(
                source_layer_sha256=sha256(source / source_entry["file"]), capture_sha256=sha256(capture_path)
            )
            target_json = output / (name + ".json")
            if target_json.exists():
                previous = json.loads(target_json.read_text())
                if any(previous[k] != v for k, v in provenance.items()):
                    raise ValueError("Resume data changed")
                if previous["refit"].get("channel_gain", False) != args.channel_gain:
                    raise ValueError("Resume would mix refit recipes")
                continue
            print(json.dumps(dict(refitting=name)), flush=True)
            layer = read_layer(source, name, source_entry).cuda()
            weight = (native_smd.projection(name) if native_smd else checkpoint.get_tensor(name + ".weight")).cuda()
            down = up = None
            if adapter is not None:
                _, block, suffix = name.split(".", 2)
                down, up = pdd_factors(adapter, int(block), suffix, scale)
                weight = (weight.float() + up.cuda().float() @ down.cuda().float()).to(weight.dtype)
            bias = None
            if name + ".bias" in checkpoint.keys():
                bias = (
                    native_smd.projection(name, "bias") if native_smd else checkpoint.get_tensor(name + ".bias")
                ).cuda()
            capture = torch.load(capture_path, weights_only=True)
            result = refit(layer, weight, bias, capture, channel_gain=args.channel_gain)
            filename = name + ".safetensors"
            temporary = output / (filename + ".partial")
            save_file({k: v.cpu().contiguous() for k, v in layer.state_dict().items()}, str(temporary))
            temporary.replace(output / filename)
            entry = dict(source_entry, file=filename, weight_global_scale=layer.wtscale, **provenance)
            entry.update(sha256=sha256(output / filename), refit=dict(result, seconds=time.perf_counter() - started))
            target_json.write_text(json.dumps(entry, indent=2))
            print(
                json.dumps(
                    dict(
                        completed=name,
                        changed=result["changed"],
                        before=result["baseline_validation_nmse"],
                        after=result["selected_validation_nmse"],
                    )
                ),
                flush=True,
            )
            del layer, weight, bias, capture, down, up
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
