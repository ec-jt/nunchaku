"""Train an FP32 residual on actual, frozen FP4+VC predictions without feeding edits back."""

import argparse
import time
from pathlib import Path
from statistics import mean

import ste_adapter
import ste_objective
import torch
from hand_detail_loss import FrozenHandDecoder
from policy_common import TRAIN, VALID, load, prefix, read, save_json, sha
from rollout_gate import verify
from smd import sigma_grids
from ste_adapter import STEPS, bands, endpoint
from ste_objective import objective, target

UPDATES = 24


def train(root):
    study = root / "artifacts/ste-rollout"
    gate = read(study / "gate.json")
    assert gate["passed"] and gate["objective_sha256"] == sha(ste_objective.__file__)
    joint = read(study / "joint/config.json")
    assert joint["gate_sha256"] == sha(study / "gate.json") and joint["steps"] == joint["vc_steps"] == 8
    assert joint["base_sha256"] == sha(root / "models/h3-smd-native-best-r32/manifest.json")
    device = torch.device("cuda", 0)
    torch.manual_seed(841)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(3)
    grid = sigma_grids(device)[0]
    decoder = FrozenHandDecoder(root, device).eval()
    pairs = verify(root)
    samples = {}
    for i in TRAIN + VALID:
        path = prefix(root, 0, i)
        assert sha(path) == joint["traces"][str(i)]
        trace = load(path)["steps"]
        baseline = load(study / f"joint/endpoint-{i}.pt")
        features = []
        for k in STEPS:
            t = trace[k]
            x, v = t["video"].to(device), t["velocity"].to(device)
            expected = baseline["video"] if k == 7 else trace[k + 1]["video"]
            assert torch.equal(torch.add(x, v, alpha=float(grid[k + 1] - grid[k])).cpu(), expected)
            features.append(bands(x, v, grid[k]))
        assert torch.equal(x.cpu(), baseline["x"]) and torch.equal(v.cpu(), baseline["velocity"])
        windows = {
            key: (q["window"], target(q["student"], q["teacher"], q["track"]))
            for key, q in pairs.items()
            if q["index"] == i
        }
        samples[i] = features, x, v, baseline["video"].to(device), baseline["audio"], windows
    folder = study / "training"
    folder.mkdir(exist_ok=False)
    start = time.perf_counter()

    def evaluate(i, w, base=False):
        features, x, v, bv, ba, windows = samples[i]
        video = endpoint(features[-len(w) :], w, x, v, grid[7])
        if base:
            assert torch.equal(video, bv)
        drift = (video - bv).square().sum() / bv.square().sum()
        losses = {}
        for key, (window, ref) in windows.items():
            rgb = decoder(video, window).cpu()
            if base:
                assert torch.equal(rgb, pairs[key]["student"])
            losses[key] = objective(rgb, ref)
        loss = torch.stack(list(losses.values())).mean().to(device) + 0.15 * drift
        record = dict(
            index=i, loss=loss.item(), video_drift=drift.sqrt().item(), crops={k: v.item() for k, v in losses.items()}
        )
        return loss, record, dict(video=video.detach().cpu() if not torch.is_grad_enabled() else None, audio=ba)

    @torch.no_grad()
    def inspect(w):
        rows = [evaluate(i, w)[1] for i in TRAIN + VALID]
        means = [mean(row["loss"] for row in rows if row["index"] in idx) for idx in (TRAIN, VALID)]
        return dict(train=means[0], validation=means[1], rows=rows)

    with torch.no_grad():
        zero = torch.zeros((5, 3), device=device)
        for i in TRAIN + VALID:
            evaluate(i, zero, True)
        initial = inspect(zero)
    save_json(folder / "base.json", initial)
    checks = []
    config = dict(
        steps=8,
        vc_steps=8,
        train=TRAIN,
        validation=VALID,
        updates=UPDATES,
        applied_indices=[7],
        gate_sha256=joint["gate_sha256"],
        base_sha256=joint["base_sha256"],
        adapter_sha256=sha(ste_adapter.__file__),
        training_sha256=sha(__file__),
        traces=joint["traces"],
    )
    for ordinal, indices in enumerate([STEPS, (7,)]):
        w = torch.nn.Parameter(torch.zeros((len(indices), 3), device=device))
        optimizer = torch.optim.Adam([w], lr=0.028)
        history = []
        for step in range(1, UPDATES + 1):
            if step in (9, 17):
                optimizer.param_groups[0]["lr"] *= 0.5
            optimizer.zero_grad(set_to_none=True)
            for i in TRAIN:
                score, _, _ = evaluate(i, w)
                (score / len(TRAIN)).backward()
            assert torch.isfinite(w.grad).all()
            if step == 1:
                direction = -w.grad / w.grad.norm()
                controls = [dict(scale=s, **inspect(direction * s)) for s in (0.005, -0.005, 0.05, -0.05, 0.5, -0.5)]
                save_json(folder / f"controls-{len(indices)}.json", dict(gradient=w.grad.tolist(), controls=controls))
            history.append(dict(step=step, gradient=w.grad.tolist(), lr=optimizer.param_groups[0]["lr"]))
            optimizer.step()
            with torch.no_grad():
                w.clamp_(-1, 1)
            history[-1]["weights"] = w.tolist()
            if step == 1 or step % 4 == 0:
                key = step + ordinal * UPDATES
                report = inspect(w)
                checks.append(dict(id=key, update=step, indices=indices, weights=w.tolist(), **report))
                print("BRANCH", len(indices), step, report["train"], report["validation"], flush=True)
                save_json(folder / "checks.json", checks)
                save_json(folder / f"history-{len(indices)}.json", history)
    best = min(checks, key=lambda r: r["validation"])
    config.update(indices=best["indices"])
    step = best["id"]
    save_json(folder / "config.json", config)
    weights = torch.tensor(best["weights"])
    path = folder / f"head-{step}.pt"
    torch.save(dict(iteration=step, weights=weights, config=config), path)
    with torch.no_grad():
        val = {i: evaluate(i, weights.to(device))[2] for i in VALID}
        torch.save(val, folder / f"validation-{step}.pt")
    result = dict(
        best_trained_iteration=step,
        sha256=sha(path),
        chosen=best,
        initial_train=initial["train"],
        initial_validation=initial["validation"],
        elapsed=time.perf_counter() - start,
        beats_base=best["validation"] < initial["validation"] and best["train"] < initial["train"],
        criterion="Minimum validation score across final-only and multi-step readouts. Diagnostic export only.",
    )
    save_json(folder / "selection.json", result)
    print("SELECT", result, flush=True)
    (study / "training-complete").touch()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    train(p.parse_args().root)
