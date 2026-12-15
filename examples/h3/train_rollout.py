"""Estimate directional derivatives through the real quantized tail and crop decoder."""

import os
import time
from pathlib import Path
from statistics import mean

import rollout_adapter
import torch
import torch.distributed as dist
from hand_detail_loss import FrozenHandDecoder
from policy_common import INDICES, TRAIN, VALID, load, prefix, read, save_json, sha
from rollout_adapter import DIMS, delta
from rollout_gate import verify
from rollout_objective import score, target
from smd import sigma_grids

UPDATES = 8


def directions():
    # A fixed orthogonal sign design. Each pair evaluates the entire training set.
    h = torch.ones(1, 1)
    for _ in range(3):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h[[3, 6, 1, 5, 7, 0, 4, 2], 1 : 1 + DIMS].reshape(-1, 2, 3)


def error(x, y):
    return float((x - y).norm() / y.norm().clamp_min(1e-8))


def objective(rows):
    return mean(row["loss"] for row in rows)


@torch.inference_mode()
def train(study, model, device):
    root = study.parents[1]
    rank = dist.get_rank()
    folder = study / "training"
    assert dist.get_world_size() == 7 and os.environ["H3_TRANSPORT"] == "int8_ipc_events"
    data = load(root / "artifacts/hand-detail/conditioning.pt")
    review = load(root / "artifacts/bf16-quality/original-conditioning.pt")
    assert not {c["prompt"] for c in data} & {c["prompt"] for c in review}
    config = dict(
        steps=8,
        vc_steps=8,
        indices=INDICES,
        train=TRAIN,
        validation=VALID,
        updates=UPDATES,
        base_sha256=sha(Path(os.environ["H3_SVDQ_DIT"]) / "manifest.json"),
        adapter_sha256=sha(rollout_adapter.__file__),
        gate_sha256=sha(study / "gate.json"),
        training_sha256=sha(__file__),
        transport=os.environ["H3_TRANSPORT"],
        traces={},
    )
    if rank == 0:
        pairs = verify(root)
        folder.mkdir(exist_ok=False)
        decoder = FrozenHandDecoder(root, device).eval()
        targets = {k: target(q["student"], q["teacher"], q["track"]) for k, q in pairs.items()}
    vg, ag = sigma_grids(device)
    contexts = {}
    previous = {}
    sources = read(root / "artifacts/early-geometry/preview/checks.json")
    for i in TRAIN + VALID:
        c = data[i]
        path = prefix(root, 0, i)
        trace = load(path)
        assert trace["prompt"] == c["prompt"] and trace["seed"] == 6100 + i and not c.get("refs")
        assert c["split"] == ("training" if i in TRAIN else "validation")
        t = trace["steps"][3]
        assert t["step"] == 3
        contexts[i] = (
            model.preprocess_text_embeds(c["context"].to(device, torch.bfloat16)),
            dict(text_token_tags=c["tags"].to(device)),
            {n: t[n].to(device) for n in ["video", "audio", "velocity", "audio_velocity"]},
        )
        if rank == 0:
            config["traces"][i] = sha(path)
            assert config["traces"][i] == sources[str(i)]["trace_sha256"]
            base = load(root / f"artifacts/early-geometry/baseline/sample-{i}-r0.pt")
            assert base["quant_manifest_sha256"] == config["base_sha256"] and base["attention"]["backend"] == "vc"
            previous[i] = [base[n].to(device) for n in ("video", "audio")]
        del trace
    if rank == 0:
        save_json(folder / "config.json", config)
        print("Training inputs checked", flush=True)
    dist.barrier()

    def run(i, params):
        context, payload, t = contexts[i]
        video, audio = t["video"].clone(), t["audio"].clone()
        for k in range(3, 8):
            if k == 3:
                v, a = t["velocity"], t["audio_velocity"]
            else:
                v, a = model(
                    [video, audio],
                    vg[k : k + 1] * 1000,
                    context,
                    transformer_options={"sample_sigmas": vg, "h3_step": k, "h3_steps": 8},
                    minimax_payload=payload,
                )
            if k in INDICES:
                v = v.float() + delta(video, v, vg[k], k, params)
            video.add_(v.float(), alpha=float(vg[k + 1] - vg[k]))
            audio.add_(a.float(), alpha=float(ag[k + 1] - ag[k]))
        return video, audio

    def evaluate(indices, params, label, baseline=False, save=None):
        p = params.to(device)
        dist.broadcast(p, src=0)
        results = []
        endpoints = {}
        for i in indices:
            v, a = run(i, p)
            if rank != 0:
                continue
            bv, ba = previous[i]
            if baseline:
                assert torch.equal(v, bv) and torch.equal(a, ba), f"Replay drift on {i}"
            assert torch.isfinite(v).all() and torch.isfinite(a).all()
            crops = {}
            for key, q in pairs.items():
                if q["index"] == i:
                    rgb = decoder(v, q["window"]).cpu()
                    if baseline:
                        assert torch.equal(rgb, q["student"]), f"Decoder changed {key}"
                    crops[key] = score(rgb, targets[key])
            motion = mean(row["loss"] for row in crops.values())
            dv, da = error(v, bv), error(a, ba)
            loss = motion + 0.15 * dv**2 + 0.04 * da**2
            results.append(dict(index=i, motion=motion, video_drift=dv, audio_drift=da, loss=loss, crops=crops))
            if save is not None and i in VALID:
                endpoints[i] = dict(video=v.cpu(), audio=a.cpu())
            print(label, i, "loss", round(loss, 6), "drift", round(dv, 5), round(da, 5), flush=True)
        if rank == 0:
            if save is not None:
                torch.save(endpoints, folder / f"validation-{save}.pt")
            save_json(
                folder / (label + ".json"),
                dict(label=label, weights=p.cpu().tolist(), rows=results, seconds=time.perf_counter() - start),
            )
        dist.barrier()
        return results

    start = time.perf_counter()
    weights = torch.zeros(2, 3)
    initial = evaluate(TRAIN + VALID, weights, "exact", baseline=True)
    history = []
    checks = []
    if rank == 0:
        train0 = objective(initial[: len(TRAIN)])
        valid0 = objective(initial[len(TRAIN) :])
        print("Exact replay passed", train0, valid0, flush=True)
    for step, u in enumerate(directions(), 1):
        eps = 0.18 if step <= 4 else 0.105
        plus = evaluate(TRAIN, weights + eps * u, f"plus-{step}")
        minus = evaluate(TRAIN, weights - eps * u, f"minus-{step}")
        if rank == 0:
            # Symmetric simultaneous perturbation through every remaining model call.
            # Apply a bounded sign-normalized step with a floor for small differences.
            directional = (objective(plus) - objective(minus)) / (2 * eps)
            gradient = directional * u
            lr = 0.075 if step <= 4 else 0.04
            weights = (weights - lr * gradient / (gradient.abs() + 0.01)).clamp(-0.7, 0.7)
            history.append(
                dict(
                    step=step,
                    eps=eps,
                    lr=lr,
                    plus=objective(plus),
                    minus=objective(minus),
                    direction=u.tolist(),
                    gradient=gradient.tolist(),
                    weights=weights.tolist(),
                )
            )
            save_json(folder / "updates.json", history)
            print("UPDATE", history[-1], flush=True)
        if step % 2 == 0:
            fresh = evaluate(TRAIN + VALID, weights, f"eval-{step}", save=step)
            if rank == 0:
                torch.save(dict(config=config, iteration=step, weights=weights.clone()), folder / f"head-{step}.pt")
                checks.append(
                    dict(step=step, train=objective(fresh[: len(TRAIN)]), validation=objective(fresh[len(TRAIN) :]))
                )
                save_json(folder / "checks.json", checks)
                print("EVAL", checks[-1], flush=True)
    if rank == 0:
        best = min(checks, key=lambda c: c["validation"])
        step = best["step"]
        select = dict(
            best_trained_iteration=step,
            sha256=sha(folder / f"head-{step}.pt"),
            initial_train=train0,
            initial_validation=valid0,
            chosen=best,
            beats_base=best["validation"] < valid0,
            elapsed=time.perf_counter() - start,
            criterion="Minimum validation score among trained arms for a diagnostic render. No automatic promotion.",
        )
        save_json(folder / "selection.json", select)
        print("SELECT", select, flush=True)
        (study / "training-complete").touch()
    dist.barrier()
