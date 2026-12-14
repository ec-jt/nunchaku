"""Curated native50 endpoint recovery with quantized eight-step rollouts.

Both arms use identical data/order and current-weight student prefixes. The
decoded arm adds native-decoder hand-detail and temporal-change losses.
Gradients are truncated to the last denoising evaluation; this is not full
rollout differentiation, teacher continuation, DMD or a Nunchux reproduction.
"""

import argparse
import inspect
import json
import math
import time
from pathlib import Path

import torch
from hand_detail_loss import (
    FrozenHandDecoder,
    FrozenPerceptual,
    curated_windows,
    decoded_objective,
    endpoint_anchor,
    image_terms,
    latent_region_mask,
)
from train_smd_recovery import build, digest, export


def load_curated(root, curation_path):
    study = root / "artifacts/hand-detail"
    curation = json.loads(curation_path.read_text())
    if curation.get("status") != "curated-before-training":
        raise ValueError("Teacher labels must be inspected and frozen before training")
    if curation.get("loss_crop_review") != "each_native_window_inspected":
        raise ValueError("Every actual native loss window needs detail inspection")
    alignment = json.loads((study / "preview-alignment.json").read_text())
    if not alignment.get("passed") or alignment.get("curation_sha256") != digest(curation_path):
        raise ValueError("Loss-decoder alignment has not passed for this frozen curation")
    conditions = torch.load(study / "conditioning.pt", weights_only=True)
    if curation.get("conditioning_sha256") != digest(study / "conditioning.pt"):
        raise ValueError("Conditioning changed after curation")
    if len(conditions) != 12 or [c["split"] for c in conditions] != ["training"] * 8 + ["validation"] * 4:
        raise ValueError("Unexpected candidate dataset or split")
    indices = [row["index"] for row in curation["candidates"]]
    if sorted(indices) != list(range(12)):
        raise ValueError("Every candidate needs exactly one curation decision")
    review = torch.load(root / "artifacts/bf16-quality/original-conditioning.pt", weights_only=True)
    if {c["prompt"] for c in conditions} & {c["prompt"] for c in review}:
        raise ValueError("Review prompt leaked into candidate dataset")
    records = {}
    for row in curation["candidates"]:
        if not row["accepted"]:
            continue
        index = row["index"]
        condition = conditions[index]
        if row["split"] != condition["split"] or not row["regions"]:
            raise ValueError("Invalid curated split or empty regions")
        source = study / row["sample"]
        if digest(source) != row["sample_sha256"]:
            raise ValueError("Teacher sample changed after curation")
        if digest(study / row["preview"]) != row["preview_sha256"]:
            raise ValueError("Inspected preview changed after curation")
        teacher = torch.load(source, weights_only=True)
        if (
            teacher["arm"] != "native50"
            or teacher["steps"] != 50
            or teacher["executed_steps"] != 50
            or teacher["prompt"] != condition["prompt"]
            or teacher["seed"] != 6100 + index
            or (teacher["width"], teacher["height"], teacher["frames"]) != (1344, 768, 124)
        ):
            raise ValueError("Teacher identity mismatch")
        windows = curated_windows(row["regions"])
        windows = list({json.dumps(w, sort_keys=True): w for w in windows}.values())
        if not windows:
            raise ValueError("No native decoder interiors intersect the curated region")
        records[index] = dict(condition=condition, teacher=teacher, windows=windows, split=row["split"])
    train = sorted(i for i, r in records.items() if r["split"] == "training")
    valid = sorted(i for i, r in records.items() if r["split"] == "validation")
    if len(train) < 4 or len(valid) < 2:
        raise ValueError("Insufficient independently curated training/validation scenes")
    return records, train, valid


def rollout(model, condition, context, devices, seed, grad_last=False):
    from smd import sigma_grids

    vg, ag = sigma_grids(devices[0])
    rng = torch.Generator(device="cpu").manual_seed(seed)
    states = [
        torch.randn((1, 24, 37, 48, 84), generator=rng).to(devices[0]),
        torch.randn((1, 32, 2, 207), generator=rng).to(devices[0]),
    ]
    for step in range(8):
        with torch.set_grad_enabled(grad_last and step == 7):
            prediction = model(
                states,
                vg[step : step + 1] * 1000,
                context,
                transformer_options=dict(sample_sigmas=vg, h3_step=step, h3_steps=8),
                minimax_payload=dict(text_token_tags=condition["tags"].to(devices[0])),
            )
            # Same fused add-with-alpha arithmetic as the serving sampler.
            states = [
                torch.add(x, v.float(), alpha=float(grid[step + 1] - grid[step]))
                for x, v, grid in zip(states, prediction, (vg, ag))
            ]
    return states


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--curation", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arm", choices=("latent", "decoded"), required=True)
    p.add_argument("--iterations", type=int, default=48)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--decoded-weight", type=float, default=5.0)
    p.add_argument("--contract-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(9103)
    a.output.mkdir(parents=True, exist_ok=False)
    records, train, valid = load_curated(a.root, a.curation)
    devices = [torch.device("cuda", i) for i in range(8)]
    model = build(a.root, devices, "int8")
    decoder = FrozenHandDecoder(a.root, devices[-1])
    perceptual = FrozenPerceptual(a.root, devices[-1])
    with torch.no_grad():
        contexts = {
            i: model.preprocess_text_embeds(r["condition"]["context"].to(devices[0], torch.bfloat16))
            for i, r in records.items()
        }
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    rms = [max(float(p.detach().square().mean().sqrt()), 1e-12) for p in params]
    optimizer = torch.optim.AdamW([dict(params=[p], lr=a.lr * scale) for p, scale in zip(params, rms)], weight_decay=0)
    source_names = [
        "train_hand_detail.py",
        "hand_detail_loss.py",
        "train_smd_recovery.py",
        "recovery_forward.py",
        "recovery_quant.py",
        "runtime.py",
        "attention.py",
        "native_arithmetic.py",
        "native_mlp_fusion.py",
        "transport_precision.py",
        "transport_kernels.py",
        "train_fourtune.py",
        "smd.py",
    ]
    config = dict(
        arm=a.arm,
        contract_only=a.contract_only,
        iterations=a.iterations,
        lr=a.lr,
        decoded_weight=a.decoded_weight,
        train_indices=train,
        validation_indices=valid,
        curation_sha256=digest(a.curation),
        preview_alignment_sha256=digest(a.root / "artifacts/hand-detail/preview-alignment.json"),
        conditioning_sha256=digest(a.root / "artifacts/hand-detail/conditioning.pt"),
        base_quant_manifest_sha256=digest(a.root / "models/h3-smd-native-best-r32/manifest.json"),
        decoder_source_sha256=digest(Path(inspect.getfile(type(decoder.vae)))),
        runtime_versions=dict(torch=str(torch.__version__), cuda=torch.version.cuda),
        source_sha256={name: digest(Path(__file__).with_name(name)) for name in source_names},
        rank=32,
        nfe=8,
        parameter_count=sum(p.numel() for p in params),
        optimizer_coordinates="Initial-factor-RMS gradients and group learning rates; per-device norm clipping at 1",
        forward="Actual FP4, VC8 and INT8 packet rounding; current-weight eight-step rollout",
        backward="Only final denoising evaluation; BF16/FP32 denoiser surrogate; native decoder autograd",
        decoder="Frozen native mixed FP16/FP32 spatial tile; unblended temporal/spatial interior",
        perceptual="Frozen LPIPS 0.1 VGG, package 0.1.4; RGB [-1,1]; undersized crops bilinearly enlarged to minimum side 64 only for this term",
        perceptual_receipt_sha256=digest(a.root / "artifacts/hand-detail/perceptual-contract.json"),
        temporal_objective="Match adjacent-frame changes and changes of spatial edges, not zero motion",
        audio_anchor="Unchanged eight-step student's output, not the native50 audio trajectory",
        selection=f"Mean validation decoded objective*{a.decoded_weight} + approved-hand latent relative MSE*0.25 + outside-region baseline relative MSE*0.05 + audio-anchor relative MSE",
        inference_changes="Only existing rank-32 factors; serving decoder, layouts, steps and reference routes unchanged",
        limitations="Small generated dataset; final-step truncated gradients; paired teacher compositions may differ; native loss decoder differs from served FP4 decoder",
    )
    (a.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    def report(row):
        print(json.dumps(row), flush=True)
        with (a.output / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    # Independently compare the sampler against the unchanged serving/capacity path.
    from runtime import sample

    review = torch.load(a.root / "artifacts/bf16-quality/original-conditioning.pt", weights_only=True)[3]
    with torch.no_grad():
        context = model.preprocess_text_embeds(review["context"].to(devices[0], torch.bfloat16))
        candidate = rollout(model, review, context, devices, 1003)
        reference = sample(model, review, 1344, 768, 124, 8, 1003, devices)
    contract = {name: torch.equal(value.cpu(), reference[name]) for name, value in zip(("video", "audio"), candidate)}
    served_path = a.root / "artifacts/smd-qat/int8-opening/sample-3-r0.pt"
    served = torch.load(served_path, weights_only=True)
    contract.update(
        {
            f"{name}_matches_sp7": torch.equal(value.cpu(), served[name])
            for name, value in zip(("video", "audio"), candidate)
        }
    )
    (a.output / "rollout-contract.json").write_text(json.dumps(contract, indent=2) + "\n")
    if not all(contract.values()):
        raise RuntimeError(f"Eight-step rollout differs from unchanged sampler: {contract}")
    del candidate, reference, served, context

    baseline_outputs = {}
    region_masks = {i: latent_region_mask(r["windows"], devices[0]) for i, r in records.items()}
    target_pixels = {}

    def decoded_terms(video, index, window):
        key = (index, json.dumps(window, sort_keys=True))
        if key not in target_pixels:
            with torch.no_grad():
                target_pixels[key] = decoder(records[index]["teacher"]["video"], window).cpu()
        target = target_pixels[key].to(devices[-1])
        prediction = decoder(video, window)
        return dict(image_terms(prediction, target), perceptual=perceptual(prediction, target))

    def anchors(states, index):
        teacher_video = records[index]["teacher"]["video"].to(devices[0])
        mask = region_masks[index]
        video = endpoint_anchor(states[0], teacher_video, mask)
        outside = endpoint_anchor(states[0], baseline_outputs[index]["video"].to(devices[0]), 1 - mask)
        audio = endpoint_anchor(states[1], baseline_outputs[index]["audio"].to(devices[0]))
        return video, audio, outside

    def validation(iteration):
        rows = []
        with torch.no_grad():
            for index in valid:
                record = records[index]
                states = rollout(model, record["condition"], contexts[index], devices, 6100 + index)
                if iteration == 0:
                    baseline_outputs[index] = dict(video=states[0].cpu(), audio=states[1].cpu())
                video, audio, outside = anchors(states, index)
                all_windows = record["windows"]
                # Fixed windows span accepted time/space; selection never uses review prompts.
                positions = torch.linspace(0, len(all_windows) - 1, min(4, len(all_windows))).round().long().tolist()
                terms = [decoded_terms(states[0], index, all_windows[pos]) for pos in positions]
                means = {key: sum(float(t[key]) for t in terms) / len(terms) for key in terms[0]}
                decoded = float(decoded_objective(means))
                score = a.decoded_weight * decoded + 0.25 * float(video) + float(audio) + 0.05 * float(outside)
                rows.append(
                    dict(
                        index=index,
                        video_anchor=float(video),
                        audio_anchor=float(audio),
                        outside_anchor=float(outside),
                        decoded=means,
                        score=score,
                    )
                )
        score = sum(r["score"] for r in rows) / len(rows)
        if not math.isfinite(score):
            raise RuntimeError("Nonfinite validation objective")
        report(dict(validation_iteration=iteration, validation_score=score, rows=rows))
        return score

    baseline = None if a.contract_only else validation(0)
    with torch.no_grad():
        # The zero-update probe needs one real endpoint; training arms still
        # independently generate every baseline and all validation outputs.
        for index in train[:1] if a.contract_only else train:
            record = records[index]
            states = rollout(model, record["condition"], contexts[index], devices, 6100 + index)
            baseline_outputs[index] = dict(video=states[0].cpu(), audio=states[1].cpu())
    torch.save(baseline_outputs, a.output / "baseline-outputs.pt")
    generator = torch.Generator().manual_seed(9103)
    order = []
    while len(order) < a.iterations:
        order.extend(train[i] for i in torch.randperm(len(train), generator=generator).tolist())
    schedule = []
    for index in order[: a.iterations]:
        position = int(torch.randint(len(records[index]["windows"]), (), generator=generator))
        schedule.append(dict(index=index, window=records[index]["windows"][position]))
    if a.contract_only:
        schedule = [dict(index=train[0], window=records[train[0]]["windows"][0])]
    (a.output / "schedule.json").write_text(json.dumps(schedule, indent=2) + "\n")
    best, best_iteration, divergence_count = baseline, 0, 0
    best_trained, best_trained_iteration = float("inf"), None
    for iteration, item in enumerate(schedule, 1):
        index = item["index"]
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        states = rollout(model, records[index]["condition"], contexts[index], devices, 6100 + index, grad_last=True)
        video, audio, outside = anchors(states, index)
        terms = decoded_terms(states[0], index, item["window"]) if a.arm == "decoded" or a.contract_only else None
        decoded = decoded_objective(terms) if terms else torch.zeros((), device=devices[-1])
        loss = 0.25 * video + audio + 0.05 * outside
        if a.arm == "decoded" or a.contract_only:
            loss = loss + a.decoded_weight * decoded.to(devices[0])
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training objective")
        decoded_input_gradient_norm = None
        if a.contract_only:
            decoded_gradient = torch.autograd.grad(decoded, states[0], retain_graph=True)[0]
            if not torch.isfinite(decoded_gradient).all() or not bool(decoded_gradient.norm() > 0):
                raise RuntimeError("Decoded loss does not provide a finite nonzero gradient at the student endpoint")
            decoded_input_gradient_norm = float(decoded_gradient.norm())
            del decoded_gradient
        loss.backward()
        if any(p.requires_grad or p.grad is not None for module in (decoder, perceptual) for p in module.parameters()):
            raise RuntimeError("Training-only loss networks must remain frozen")
        for value, scale in zip(params, rms):
            if value.grad is None:
                raise RuntimeError("Missing trainable-factor gradient")
            value.grad.mul_(scale)
        norms = [
            float(torch.nn.utils.clip_grad_norm_([p for p in params if p.device == device], 1, error_if_nonfinite=True))
            for device in devices
        ]
        if not any(norm > 0 for norm in norms):
            raise RuntimeError("Zero denoiser gradients")
        if not a.contract_only:
            optimizer.step()
        report(
            dict(
                iteration=iteration,
                index=index,
                window=item["window"],
                loss=float(loss.detach()),
                video_anchor=float(video.detach()),
                audio_anchor=float(audio.detach()),
                outside_anchor=float(outside.detach()),
                decoded={k: float(v.detach()) for k, v in terms.items()} if terms else None,
                gradient_norms=norms,
                seconds=time.perf_counter() - start,
                peak_memory=[torch.cuda.max_memory_allocated(d) for d in devices],
            )
        )
        if a.contract_only:
            (a.output / "gradient-contract.json").write_text(
                json.dumps(
                    dict(
                        all_factor_gradients_finite=True,
                        factor_gradient_norms=norms,
                        decoder_frozen=True,
                        perceptual_frozen=True,
                        decoded_endpoint_gradient_norm=decoded_input_gradient_norm,
                        optimizer_updates=0,
                        final_step_gradient_only=True,
                    ),
                    indent=2,
                )
                + "\n"
            )
            return
        del states, loss, video, audio, outside, decoded, terms
        if iteration in (8, 16, 32, a.iterations):
            score = validation(iteration)
            export(
                model,
                a.root,
                a.output / f"export-{iteration}",
                dict(
                    config,
                    completed_iterations=iteration,
                    validation_mean=score,
                    validation_baseline=baseline,
                ),
            )
            torch.save(
                dict(
                    iteration=iteration,
                    parameters={n: p.detach().cpu() for n, p in named},
                    optimizer=optimizer.state_dict(),
                    config=config,
                ),
                a.output / "latest.pt",
            )
            if score < best:
                best, best_iteration = score, iteration
            if score < best_trained:
                best_trained, best_trained_iteration = score, iteration
            divergence_count = divergence_count + 1 if score > baseline * 1.25 else 0
            if divergence_count >= 2:
                report(dict(stopped="Two consecutive validation scores exceeded baseline by 25%", iteration=iteration))
                break
    selection = dict(
        baseline=baseline,
        best=best,
        best_iteration=best_iteration,
        best_trained=best_trained,
        best_trained_iteration=best_trained_iteration,
        completed_iterations=iteration,
        promoted=False,
    )
    (a.output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    (a.output / "complete").touch()


if __name__ == "__main__":
    main()
