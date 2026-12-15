"""Fit low-rank corrections on live SMD rollouts with a frozen native velocity teacher."""

import argparse
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from policy_common import FRACTION, INDICES, MODALITIES, TRAIN, VALID, load, prefix, query, rows, save_json, sha

RANK = 8
LIMIT = {"video": 0.01, "audio": 0.005}
RIDGES = (1.0, 10.0, 100.0)


def dataset(root, j):
    study = root / "artifacts/on-policy"
    roll = study / f"rollout-{j}"
    base = load(roll / "base.pt")
    assert base["base_sha256"] == sha(root / "models/h3-smd-native-best-r32/manifest.json")
    head = study / f"fit-{j}/head.pt"
    active = load(head) if j else None
    data = {n: [] for n in MODALITIES}
    proof = []
    for i in TRAIN + VALID:
        path = prefix(root, j, i)
        digest = sha(path)
        trace = load(path)["steps"]
        ex = load(roll / f"examples-{i}.pt")
        assert ex["iteration"] == j and ex["trace_sha256"] == digest
        assert ex["head_sha256"] == (sha(head) if j else None)
        for k in INDICES:
            point = query(k, trace[k])
            file = study / f"query-{j}/i{i}-k{k}.pt"
            t = load(file)
            assert (t["index"], t["step"], t["iteration"], t["trace_sha256"]) == (i, k, j, digest)
            assert t["split"] == ("training" if i in TRAIN else "validation")
            assert t["common"] == sha(Path(__file__).with_name("policy_common.py")) and t["source"] == sha(
                Path(__file__).with_name("policy_teacher.py")
            )
            assert t["identity"]["adapter"] is None
            assert t["coordinates"] == {n: v for n, v in point.items() if not torch.is_tensor(v)}
            rec = {
                key: t[key]
                for key in ("index", "step", "split", "trace_sha256", "seconds", "coordinates", "diagnostics")
            }
            rec["teacher_sha256"] = sha(file)
            rec["projection_max_error"] = {}
            for n, field in zip(MODALITIES, ("velocity", "audio_velocity")):
                f = ex["features"][k][n]
                ids = f["ids"]
                assert len(ids) == len(torch.unique(ids)) == (4096 if n == "video" else 414)
                assert torch.equal(f["prediction"], rows(trace[k][field], n)[ids])
                x = f["x"].cuda()
                y = t[n][ids].cuda()
                w = base[n]["weight"].cuda()
                bias = base[n]["bias"].cuda()
                if j:
                    assert torch.equal(active[n]["base"], base[n]["weight"])
                live = active[n]["merged"].cuda() if j else w
                predicted = -F.linear(x, live, bias)
                error = float((predicted - f["prediction"].cuda()).abs().max())
                rec["projection_max_error"][n] = error
                if error > 0.0001 or not torch.isfinite(x).all() or not torch.isfinite(y).all():
                    raise ValueError(f"Output replay failed {rec}")
                data[n].append((x, -F.linear(x, w, bias), y, predicted))
            proof.append(rec)
    return base, data, proof


def assess(delta, z):
    x, s, y, current = z
    change = F.linear(x, delta)
    denominator = (s - y).square().mean(dim=(1, 2)).clamp_min(1e-12)
    ratio = (s - y - change).square().mean(dim=(1, 2)) / denominator
    live = (current - y).square().mean(dim=(1, 2)) / denominator
    rel = (change.square().mean(dim=(1, 2)) / s.square().mean(dim=(1, 2))).sqrt()

    def metrics(t):
        q = t.view(-1, len(INDICES))
        return dict(
            train=float(q[: len(TRAIN)].mean()),
            validation=float(q[len(TRAIN) :].mean()),
            by_scene=q.mean(dim=1).tolist(),
            by_step=q[len(TRAIN) :].mean(dim=0).tolist(),
        )

    return dict(
        loss=metrics(ratio), live_loss=metrics(live), relative_rms=metrics(rel), peak_relative_rms=float(rel.max())
    )


def fit(n, samples, base):
    # Equal weight per scene and step in units of the base velocity error.
    z = tuple(torch.stack(t) for t in zip(*samples))
    count = len(TRAIN) * len(INDICES)
    x, s, y, _ = (a[:count] for a in z)
    target = s - y
    rms = target.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-6)
    design = (x / rms).flatten(0, 1)
    target = (target / rms).flatten(0, 1)
    gram = design.T @ design
    rhs = design.T @ target
    del design, target
    mean_trace = gram.diag().mean()
    choices = []
    for ridge in RIDGES:
        # Reduced rank ridge. Project the ridge fitted values onto their first eight right singular vectors.
        matrix = gram.clone()
        matrix.diagonal().add_(ridge * mean_trace)
        sol = torch.cholesky_solve(rhs, torch.linalg.cholesky(matrix))
        cov = rhs.T @ sol
        up = torch.linalg.eigh((cov + cov.T) / 2).eigenvectors[:, -RANK:]
        down = (sol @ up).T
        # Limit the RMS change on every training segment, without using selection rows.
        drift = F.linear(x, up @ down)
        peak = (drift.square().mean((1, 2)) / s.square().mean((1, 2))).sqrt().max()
        scale = min(1.0, LIMIT[n] / max(float(peak), 1e-12))
        down = down * scale
        w = base["weight"].to(x.device)
        merged = w + up @ down
        stats = assess(merged - w, z)
        stats.update(ridge=ridge, scale=scale)
        choices.append(
            (stats, dict(up=up.cpu(), down=down.cpu(), base=base["weight"], bias=base["bias"], merged=merged.cpu()))
        )
    best, params = min(choices, key=lambda entry: entry[0]["loss"]["validation"])
    return params, dict(chosen=best, candidates=[s for s, _ in choices])


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--iteration", required=True, type=int, choices=(0, 1))
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    j = args.iteration
    study = args.root / "artifacts/on-policy"
    for dep in ("teacher", "capture"):
        assert (study / f"{dep}-{j}-complete").exists()
    base, data, proof = dataset(args.root, j)
    dest = study / f"fit-{j+1}"
    config = dict(
        base_sha256=base["base_sha256"],
        steps=8,
        vc_steps=8,
        indices=INDICES,
        train=TRAIN,
        validation=VALID,
        rank=RANK,
        max_train_rms=LIMIT,
        fraction=FRACTION,
        modality_weights={"video": 0.75, "audio": 0.25},
        ridges=RIDGES,
    )
    record = dict(iteration=j + 1, config=config)
    report = {}
    for n in MODALITIES:
        record[n], report[n] = fit(n, data.pop(n), base[n])
        print(n, report[n]["chosen"], flush=True)
    dest.mkdir(exist_ok=False)
    save_json(dest / "queries.json", proof)
    save_json(dest / "metrics.json", report)
    torch.save(record, dest / "head.pt")
    if j == 1:
        # Compare both checkpoints on precisely the same refreshed states.
        def score(field):
            return sum(
                weight * report[n]["chosen"][field]["validation"] for n, weight in config["modality_weights"].items()
            )

        losses = {1: score("live_loss"), 2: score("loss")}
        best = min(losses, key=losses.get)
        folder = study / "training"
        folder.mkdir(exist_ok=False)
        selected = folder / f"head-{best}.pt"
        shutil.copyfile(study / f"fit-{best}/head.pt", selected)
        save_json(folder / "config.json", config)
        save_json(
            folder / "selection.json",
            dict(
                best_trained_iteration=best,
                sha256=sha(selected),
                refreshed_validation_loss=losses,
                unmodified=1.0,
                beats_base=losses[best] < 1.0,
                criterion="Relative midpoint velocity MSE on round-one states. Best trained arm is diagnostic only.",
            ),
        )
        (study / "training-complete").touch()


if __name__ == "__main__":
    main()
