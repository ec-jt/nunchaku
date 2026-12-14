"""Eight-step native50 trajectory recovery with native FP4/VC/packet forwards.

Small-data feasibility study: four new training scenes, two validation scenes;
the four existing review prompts never contribute a training gradient. This
fits offline teacher intervals, not a claimed reproduction of private training.
"""

import argparse
import copy
import hashlib
import json
import os
import sys
import time
import types
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(root, devices, precision):
    sys.path.insert(0, str(root / "ComfyUI"))
    import comfy.model_management
    from attention import enable_fast_attention
    from recovery_forward import attention_forward, block_forward
    from recovery_quant import RecoveryLinear, native_train_mlp
    from runtime import LINEARS, load_model
    from train_fourtune import train_blocks

    os.environ.update(H3_MLP_FUSION="native", H3_QKV_FUSION="off", H3_STABLE_LOWRANK="1")
    model = load_model(
        str(root / "models/minimax_h3_fl2va_pruned_bf16.safetensors"),
        devices,
        quant_dir=str(root / "models/h3-svdq-fp4-r32"),
        svdq_dir=str(root / "models/h3-smd-native-best-r32"),
        smd_root=str(root / "models/smd8-t2va"),
        exact_adaln_path=str(root / "models/h3-exact-adaln-smd8-v2"),
        arithmetic_mode="both",
    )
    enable_fast_attention(model, "vc")
    for index, block in enumerate(model.blocks):
        for name in LINEARS:
            parent, child = name.rsplit(".", 1)
            layer = block.get_submodule(name)
            with torch.cuda.device(layer.qweight.device):
                replacement = RecoveryLinear(layer)
            setattr(block.get_submodule(parent), child, replacement)
        block.attn.recovery_packet_precision = precision
        block.attn.forward = types.MethodType(attention_forward, block.attn)
        block.mlp.forward = types.MethodType(native_train_mlp, block.mlp)
        block.forward = types.MethodType(block_forward, block)
        print(json.dumps(dict(prepared_block=index)), flush=True)
    model._run_blocks = types.MethodType(train_blocks, model)
    comfy.model_management.in_training = True
    return model


@torch.no_grad()
def export(model, root, output, metadata):
    from recovery_quant import RecoveryLinear

    from nunchaku.lora.flux.packer import NunchakuWeightPacker

    source_path = root / "models/h3-smd-native-best-r32"
    manifest = json.loads((source_path / "manifest.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    packer = NunchakuWeightPacker(4)
    entries = {}
    for name, module in model.named_modules():
        if not isinstance(module, RecoveryLinear):
            continue
        entry = copy.deepcopy(manifest["layers"][name])
        state = load_file(str(source_path / entry["file"]))
        down, up = module.down.detach().cpu().bfloat16(), module.up.detach().cpu().bfloat16()
        if getattr(module.layer, "h3_gate_up_interleaved", False):
            half = up.shape[0] // 2
            order = torch.stack((torch.arange(half), torch.arange(half) + half))
            order = order.reshape(2, -1, 64).transpose(0, 1).reshape(-1)
            up = up[torch.argsort(order)]
        state["proj_down"] = packer.pack_lowrank_weight(down, down=True).contiguous()
        state["proj_up"] = packer.pack_lowrank_weight(up, down=False).contiguous()
        filename = name + ".safetensors"
        save_file(state, str(output / filename))
        entry.update(file=filename, sha256=digest(output / filename))
        entries[name] = entry
    if len(entries) != 200:
        raise RuntimeError("Incomplete recovery export")
    manifest.update(
        layers=entries, recovery=dict(metadata, source_manifest_sha256=digest(source_path / "manifest.json"))
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--packet-precision", choices=("int8", "bf16"), default="int8")
    p.add_argument("--iterations", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr-mode", choices=("absolute", "relative-rms"), default="relative-rms")
    p.add_argument("--devices", type=int, default=8)
    p.add_argument("--mode", choices=("contract", "train"), default="train")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(8103)
    a.output.mkdir(parents=True, exist_ok=False)
    source_names = (
        "train_smd_recovery.py",
        "recovery_forward.py",
        "recovery_quant.py",
        "recovery_targets.py",
        "runtime.py",
        "attention.py",
        "native_arithmetic.py",
        "native_mlp_fusion.py",
        "transport_precision.py",
        "transport_kernels.py",
        "train_fourtune.py",
        "smd.py",
    )
    source_hashes = {name: digest(Path(__file__).parent / name) for name in source_names}
    (a.output / "source-sha256.json").write_text(json.dumps(source_hashes, indent=2) + "\n")
    study = a.root / "artifacts/smd-qat"
    devices = [torch.device("cuda", i) for i in range(a.devices)]
    model = build(a.root, devices, a.packet_precision)
    from runtime import sample
    from smd import sigma_grids

    if a.mode == "contract":
        conditions = torch.load(a.root / "artifacts/bf16-quality/original-conditioning.pt", weights_only=True)
        result = sample(model, conditions[3], 1344, 768, 124, 8, 1003, devices)
        baseline_arm = "int8-opening" if a.packet_precision == "int8" else "lossless-primary"
        baseline = torch.load(study / baseline_arm / "sample-3-r0.pt", weights_only=True)
        metrics = {}
        for name in ("video", "audio"):
            reference, candidate = baseline[name].float(), result[name].float()
            metrics[name] = dict(
                exact=torch.equal(candidate, reference),
                relative_l2=float((candidate - reference).norm() / reference.norm()),
                maximum_absolute=float((candidate - reference).abs().max()),
            )
        torch.save(result, a.output / "sample-3.pt")
        (a.output / "contract.json").write_text(json.dumps(metrics, indent=2) + "\n")
        export(
            model, a.root, a.output / "zero-update-export", dict(zero_update=True, packet_precision=a.packet_precision)
        )
        original_dir = a.root / "models/h3-smd-native-best-r32"
        original_manifest = json.loads((original_dir / "manifest.json").read_text())
        exported_dir = a.output / "zero-update-export"
        exported_manifest = json.loads((exported_dir / "manifest.json").read_text())
        for name, entry in original_manifest["layers"].items():
            original = load_file(str(original_dir / entry["file"]))
            exported_entry = exported_manifest["layers"][name]
            exported = load_file(str(exported_dir / exported_entry["file"]))
            assert set(original) == set(exported)
            assert all(torch.equal(original[key], exported[key]) for key in original), name
            for key in ("rank", "weight_global_scale", "in_features", "out_features"):
                assert entry.get(key) == exported_entry.get(key), (name, key)
        (a.output / "zero-export.json").write_text(
            json.dumps(dict(layers=200, all_packed_tensors_exact=True, scales_and_rank_exact=True), indent=2) + "\n"
        )
        print(json.dumps(metrics), flush=True)
        return

    conditions = torch.load(study / "recovery-conditioning.pt", weights_only=True)
    assert [c["split"] for c in conditions] == ["training"] * 4 + ["validation"] * 2
    review = torch.load(a.root / "artifacts/bf16-quality/original-conditioning.pt", weights_only=True)
    assert not {c["prompt"] for c in conditions} & {c["prompt"] for c in review}
    records = {}
    for path in sorted(study.glob("native50-training-*/sample-*-targets.pt")):
        record = torch.load(path, weights_only=True)
        index = record["teacher"]["index"]
        assert record["format"] == "h3_native50_to_smd8_trajectory_v1"
        assert record["teacher"]["prompt"] == conditions[index]["prompt"]
        assert record["teacher"]["seed"] == 5100 + index
        assert index not in records
        records[index] = record
    assert set(records) == set(range(6))
    vg, ag = sigma_grids(devices[0])
    for record in records.values():
        assert torch.equal(record["video_sigmas"], vg.cpu()) and torch.equal(record["audio_sigmas"], ag.cpu())
    contexts = {}
    with torch.no_grad():
        for index, condition in enumerate(conditions):
            contexts[index] = model.preprocess_text_embeds(condition["context"].to(devices[0], torch.bfloat16))
    named_params = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    params = [value for _, value in named_params]
    optimizer_groups, group_metadata = [], []
    for name, value in named_params:
        rms = float(value.detach().square().mean().sqrt())
        rate = a.lr * max(rms, 1e-12) if a.lr_mode == "relative-rms" else a.lr
        optimizer_groups.append(dict(params=[value], lr=rate))
        group_metadata.append(dict(name=name, initial_rms=rms, effective_lr=rate))
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=0)
    metadata = dict(
        objective="Native50 offline trajectory interval velocity at the exact eight SMD video/audio sigmas",
        training_indices=[0, 1, 2, 3],
        validation_indices=[4, 5],
        seed_base=5100,
        conditioning_sha256=digest(study / "recovery-conditioning.pt"),
        target_sha256={
            str(path.relative_to(study)): digest(path)
            for path in sorted(study.glob("native50-training-*/sample-*-targets.pt"))
        },
        packet_precision=a.packet_precision,
        forward="native calibrated FP4 + VC + native SwiGLU + packet pack/unpack",
        backward="BF16 reconstructed residual and SDPA surrogate; FP32 low-rank gradients; identity packet STE",
        rank=32,
        nfe=8,
        parameter_count=sum(p.numel() for p in params),
        lr=a.lr,
        lr_mode=a.lr_mode,
        optimizer_groups=group_metadata,
        optimizer_coordinates=(
            "Initial-factor-RMS normalized gradients and updates" if a.lr_mode == "relative-rms" else "Raw factors"
        ),
        iterations=a.iterations,
        source_sha256=source_hashes,
        gradient_clipping="Per-device parameter groups, norm 1; fail on nonfinite gradients",
        limitations="Four training scenes; offline teacher states, not on-policy teacher continuations or full-rollout backpropagation. Reference models remain separate.",
    )
    (a.output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")

    def forward(index, step):
        initial = [x.to(devices[0]) for x in records[index]["states"][step]]
        result = model(
            initial,
            vg[step : step + 1] * 1000,
            contexts[index],
            transformer_options=dict(sample_sigmas=vg, h3_step=step, h3_steps=8),
            minimax_payload=dict(text_token_tags=conditions[index]["tags"].to(devices[0])),
        )
        return initial, result

    def loss_for(index, step):
        # Step 1 reuses the actual step-0 grouping, including current quantized weights.
        if step == 1:
            with torch.no_grad():
                forward(index, 0)
        initial, result = forward(index, step)
        endpoint = records[index]["states"][step + 1]
        losses = []
        for x, y, pred, grid in zip(initial, endpoint, result, (vg, ag)):
            target = (y.to(devices[0]) - x) / (grid[step + 1] - grid[step])
            losses.append((pred.float() - target).square().mean() / target.square().mean().clamp_min(1e-6))
        return sum(losses) / 2

    def report(row):
        print(json.dumps(row), flush=True)
        with (a.output / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    def validate(iteration):
        with torch.no_grad():
            losses = [float(loss_for(index, step)) for index in (4, 5) for step in (0, 2, 4, 6, 7)]
        mean = sum(losses) / len(losses)
        report(dict(validation_iteration=iteration, validation_mean=mean, validation_losses=losses))
        return mean

    best = validate(0)
    with torch.no_grad():
        report(dict(diagnostic="baseline-second-training-case", index=3, step=5, loss=float(loss_for(3, 5))))
    baseline = best
    best_iteration = 0
    training = [(index, step) for step in range(8) for index in range(4)]
    order = torch.randperm(len(training), generator=torch.Generator().manual_seed(8103)).tolist()
    for iteration in range(1, a.iterations + 1):
        index, step = training[order[(iteration - 1) % len(order)]]
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = loss_for(index, step)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        loss.backward()
        if a.lr_mode == "relative-rms":
            # theta = factor / initial_rms: accumulate Adam moments and clip
            # gradients in theta coordinates; group LR maps its update back.
            for value, group in zip(params, group_metadata):
                value.grad.mul_(max(group["initial_rms"], 1e-12))
        norms = []
        for device in devices:
            group = [p for p in params if p.device == device]
            norms.append(float(torch.nn.utils.clip_grad_norm_(group, 1, error_if_nonfinite=True)))
        optimizer.step()
        report(
            dict(
                iteration=iteration,
                index=index,
                step=step,
                loss=float(loss.detach()),
                seconds=time.perf_counter() - start,
                gradient_norms=norms,
                peak_memory=[torch.cuda.max_memory_allocated(d) for d in devices],
            )
        )
        validation_due = iteration in (1, 4, 8) or iteration % 16 == 0 or iteration == a.iterations
        if validation_due or iteration % 8 == 0:
            checkpoint = dict(
                iteration=iteration,
                parameters={n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                optimizer=optimizer.state_dict(),
                rng=torch.get_rng_state(),
                config=metadata,
            )
            torch.save(checkpoint, a.output / "latest.pt")
        if validation_due:
            score = validate(iteration)
            export(
                model,
                a.root,
                a.output / f"export-{iteration}",
                dict(metadata, completed_iterations=iteration, validation_mean=score),
            )
            if score < best:
                best, best_iteration = score, iteration
    (a.output / "selection.json").write_text(
        json.dumps(dict(baseline=baseline, best=best, best_iteration=best_iteration), indent=2) + "\n"
    )
    (a.output / "complete").touch()


if __name__ == "__main__":
    main()
