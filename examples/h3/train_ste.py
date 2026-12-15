"""One full-batch STE direction through the deployed suffix, then a signed line search."""

import os
import time
from pathlib import Path
from statistics import mean

import rollout_adapter
import ste_backward
import ste_objective
import torch
import torch.distributed as dist
from hand_detail_loss import FrozenHandDecoder
from policy_common import INDICES, TRAIN, VALID, load, prefix, read, save_json, sha
from rollout_adapter import delta
from rollout_gate import verify
from smd import sigma_grids
from ste_backward import Backward, capture
from ste_objective import objective, target
from train_rollout import error

SCALES = (0.005, 0.05, 0.5)


def correction_grad(x, v, sigma, k, dv):
    with torch.enable_grad():
        w = x.new_zeros((2, 3), requires_grad=True)
        return torch.autograd.grad(delta(x, v, sigma, k, w), w, dv)[0]


def average(records, indices):
    return mean(row["loss"] for row in records if row["index"] in indices)


@torch.no_grad()
def train(study, model, device):
    root = study.parents[1]
    rank = dist.get_rank()
    folder = study / "joint"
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
        scales=SCALES,
        backward_sha256=sha(ste_backward.__file__),
        objective_sha256=sha(ste_objective.__file__),
        base_sha256=sha(Path(os.environ["H3_SVDQ_DIT"]) / "manifest.json"),
        adapter_sha256=sha(rollout_adapter.__file__),
        gate_sha256=sha(study / "gate.json"),
        training_sha256=sha(__file__),
        transport=os.environ["H3_TRANSPORT"],
        traces={},
    )
    if rank == 0:
        pairs = verify(root)
        folder.mkdir(exist_ok=True)
        gate = read(study / "gate.json")
        assert gate["passed"] and gate["objective_sha256"] == config["objective_sha256"]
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

    back = Backward(root, model, device)
    start = time.perf_counter()

    def log(*args):
        if rank == 0:
            print("STE", round(time.perf_counter() - start, 1), *args, flush=True)

    # IPC workspaces were allocated in inference mode by the serving warmup.
    @torch.inference_mode()
    def predict(i, video, audio, k):
        context, payload, t = contexts[i]
        if k == 3:
            return t["velocity"], t["audio_velocity"]
        return model(
            [video, audio],
            vg[k : k + 1] * 1000,
            context,
            transformer_options={"sample_sigmas": vg, "h3_step": k, "h3_steps": 8},
            minimax_payload=payload,
        )

    def evaluate(i, p, base=False):
        t = contexts[i][2]
        video, audio = t["video"], t["audio"]
        states = {}
        for k in range(3, 8):
            v, a = predict(i, video, audio, k)
            if base:
                states[k] = (video, audio, v, a)
            if k in INDICES:
                v = v.float() + delta(video, v, vg[k], k, p)
            video = torch.add(video, v.float(), alpha=float(vg[k + 1] - vg[k]))
            audio = torch.add(audio, a.float(), alpha=float(ag[k + 1] - ag[k]))
        gradient = torch.zeros_like(video)
        row = None
        if rank == 0:
            bv, ba = previous[i]
            if base:
                assert torch.equal(video, bv) and torch.equal(audio, ba)
                torch.save(
                    dict(video=video.cpu(), audio=audio.cpu(), x=states[7][0].cpu(), velocity=states[7][2].cpu()),
                    folder / f"endpoint-{i}.pt",
                )
            dv, da = error(video, bv), error(audio, ba)
            scores = {}
            for key, q in pairs.items():
                if q["index"] != i:
                    continue
                derivative = base and i in TRAIN
                with torch.set_grad_enabled(derivative):
                    leaf = video.detach().requires_grad_(derivative)
                    rgb = decoder(leaf, q["window"]).cpu()
                    if base:
                        assert torch.equal(rgb, q["student"])
                    score = objective(rgb, targets[key])
                    scores[key] = score.item()
                    if derivative:
                        gradient.add_(torch.autograd.grad(score, leaf)[0])
            if base and i in TRAIN:
                gradient.div_(len(scores))
                assert torch.isfinite(gradient).all() and gradient.norm() > 0
            motion = mean(scores.values())
            row = dict(
                index=i,
                crops=scores,
                motion=motion,
                video_drift=dv,
                audio_drift=da,
                loss=motion + 0.15 * dv**2 + 0.04 * da**2,
            )
        return row, states, gradient

    def reverse(i, states, g):
        dist.broadcast(g, src=0)
        ga = torch.zeros_like(states[7][1])
        total = torch.zeros((2, 3), device=device)
        tape_stats = []
        for k in range(7, 2, -1):
            video, audio, v, a = states[k]
            dv = g * float(vg[k + 1] - vg[k])
            da = ga * float(ag[k + 1] - ag[k])
            row = dict(step=k + 1, incoming=[g.norm().item(), ga.norm().item()])
            if k in INDICES:
                d = correction_grad(video, v, vg[k], k, dv)
                total += d
                row["weight_gradient"] = d.tolist()
            # At zero weights the correction's state Jacobian vanishes. The
            # two endpoint anchor penalties also have exactly zero derivative.
            if k > 3:
                with capture(model) as tape:
                    vv, aa = predict(i, video, audio, k)
                assert torch.equal(vv, v) and torch.equal(aa, a)
                (gv, gau), levels = back(tape, dv, da)
                row.update(reverse_block_l2=levels, exact_recompute=True)
                g = g + gv
                ga = ga + gau
                row["outgoing"] = [g.norm().item(), ga.norm().item()]
                assert torch.isfinite(g).all() and torch.isfinite(ga).all()
                del tape
            tape_stats.append(row)
            log("backward", i, k + 1, row.get("outgoing"), total.tolist())
        assert total.norm() > 0 and torch.isfinite(total).all()
        if rank == 0:
            save_json(folder / f"gradient-{i}.json", dict(index=i, gradient=total.tolist(), steps=tape_stats))
        return total

    base = []
    gradients = []
    weights = torch.zeros((2, 3), device=device)
    # Validate every base trajectory and crop before the first optimization step.
    for i in TRAIN + VALID:
        row, states, grad = evaluate(i, weights, True)
        if rank == 0:
            base.append(row)
            if i in TRAIN:
                torch.save(grad.cpu(), folder / f"endpoint-grad-{i}.pt")
            log("baseline", i, row["loss"])
        del states, grad
        dist.barrier()
    if rank == 0:
        save_json(folder / "base.json", base)
    for i in TRAIN:
        t = load(prefix(root, 0, i))["steps"]
        states = {
            k: tuple(t[k][name].to(device) for name in ("video", "audio", "velocity", "audio_velocity"))
            for k in range(3, 8)
        }
        grad = load(folder / f"endpoint-grad-{i}.pt").to(device)
        gradients.append(reverse(i, states, grad))
        del states, grad, t
    back.cache.clear()
    gradient = torch.stack(gradients).mean(0)
    direction = -gradient / gradient.norm()
    dist.broadcast(direction, src=0)
    result = []
    if rank == 0:
        save_json(folder / "direction.json", dict(gradient=gradient.tolist(), direction=direction.tolist()))
    for scale in SCALES:
        for sign in (1, -1):
            p = direction * (sign * scale)
            values = []
            for i in TRAIN + VALID:
                row, _, _ = evaluate(i, p)
                if rank == 0:
                    values.append(row)
            if rank == 0:
                rec = dict(
                    scale=scale,
                    sign=sign,
                    weights=p.tolist(),
                    train=average(values, TRAIN),
                    validation=average(values, VALID),
                    rows=values,
                )
                result.append(rec)
                log("line", scale, sign, rec["train"], rec["validation"])
                save_json(folder / "search.json", result)
            dist.barrier()
    if rank == 0:
        baseline = dict(train=average(base, TRAIN), validation=average(base, VALID))
        best = min([r for r in result if r["sign"] == 1], key=lambda r: r["train"])
        accepted = all(best[k] < baseline[k] for k in baseline)
        save_json(
            folder / "decision.json",
            dict(baseline=baseline, best=best, accepted=accepted, seconds=time.perf_counter() - start),
        )
        log("accepted", accepted)
    dist.barrier()
