"""Audit endpoint supervision against saved updates and deployed decoder pixels."""

import argparse
from pathlib import Path
from statistics import mean

import torch
from geometry_loss import corruptions
from policy_common import TRAIN, VALID, load, read, save_json, sha
from probe_motion import raw_crop
from rollout_gate import verify
from rollout_objective import score, target
from train_rollout import directions, objective


def audit_updates(folder):
    cfg = read(folder / "config.json")
    original = read(folder / "exact.json")["rows"]
    updates = read(folder / "updates.json")
    checks = read(folder / "checks.json")
    assert len(updates) == cfg["updates"] == 8 and len(checks) == 4
    assert [s["index"] for s in original] == list(TRAIN + VALID)
    assert all(s["video_drift"] == s["audio_drift"] == 0 for s in original)
    weights = torch.zeros(2, 3)
    for step, (u, record) in enumerate(zip(directions(), updates, strict=True), 1):
        assert record["step"] == step and u.tolist() == record["direction"]
        eps = record["eps"]
        for label, sign in [("plus", 1), ("minus", -1)]:
            batch = read(folder / f"{label}-{step}.json")
            assert batch["weights"] == (weights + sign * eps * u).tolist()
            assert [row["index"] for row in batch["rows"]] == list(TRAIN)
            assert objective(batch["rows"]) == record[label]
        grad = (record["plus"] - record["minus"]) / (2 * eps) * u
        assert record["gradient"] == grad.tolist()
        weights = (weights - record["lr"] * grad / (grad.abs() + 0.01)).clamp(-0.7, 0.7)
        assert record["weights"] == weights.tolist()
        if step % 2 == 0:
            snap = load(folder / f"head-{step}.pt")
            assert torch.equal(weights, snap["weights"])
            run = read(folder / f"eval-{step}.json")
            assert run["weights"] == record["weights"]
            assert [q["index"] for q in run["rows"]] == list(TRAIN + VALID)
            assert checks[step // 2 - 1] == dict(
                step=step, train=objective(run["rows"][: len(TRAIN)]), validation=objective(run["rows"][len(TRAIN) :])
            )
    best = read(folder / "selection.json")
    assert best["chosen"] == min(checks, key=lambda c: c["validation"])
    assert best["initial_train"] == objective(original[: len(TRAIN)]) and best["initial_validation"] == objective(
        original[len(TRAIN) :]
    )
    assert best["sha256"] == sha(folder / f"head-{best['best_trained_iteration']}.pt")
    return best


def collect(study, pairs):
    report = read(study / "serving-audit.json")
    assert not report["issues"]
    records = []
    deltas = []
    for s in report["rows"]:
        req = s["request"]
        if req["split"] != "validation":
            continue
        assert all(s["selection_replay_exact"].values())
        i = req["index"]
        assert i in VALID
        old = load(study.parent / f"early-geometry/baseline/decoded-{i-4}.pt")["video"]
        new = load(study / f"serving/decoded-{s['position']}.pt")["video"]
        for key, q in pairs.items():
            if q["index"] != i:
                continue
            base = raw_crop(old, q["window"])
            candidate = raw_crop(new, q["window"])
            ref = target(base, q["teacher"], q["track"])
            a, b = score(base, ref), score(candidate, ref)
            assert abs(a["loss"] - read(study / "gate.json")["rows"][key]["served"]["base"]["loss"]) < 1e-6
            changes = {k: score(y, ref)["loss"] - b["loss"] for k, y in corruptions(candidate)}
            deltas.extend(dict(key=key, variant=k, delta=v) for k, v in changes.items() if v <= 1e-6)
            records.append(dict(key=key, index=i, base=a, candidate=b, defect_deltas=changes))
        del old, new
    assert len(records) == 4

    def avg(arm):
        return mean(mean(s[arm]["loss"] for s in records if s["index"] == i) for i in VALID)

    return dict(
        records=records,
        base=avg("base"),
        candidate=avg("candidate"),
        defects_passing=32 - len(deltas),
        defect_failures=deltas,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    torch.set_num_threads(3)
    study = root / "artifacts/rollout-loss"
    best = audit_updates(study / "training")
    pairs = verify(root)
    probe = read(study / "sensitivity.json")
    assert probe["sha256"] == best["sha256"]
    metrics = {}
    for arm in probe["arms"]:
        cases = [r for r in probe["rows"] if r["arm"] == arm]
        assert [r["index"] for r in cases] == list(VALID)
        metrics[arm] = dict(
            video=mean(r["history"][-1]["video"] for r in cases),
            audio=mean(r["history"][-1]["audio"] for r in cases),
            motion=mean(mean(s["loss"] for s in row["crops"].values()) for row in cases),
        )
    scored = collect(study, pairs)
    save_json(
        study / "endpoint-audit.json",
        dict(
            selection=best,
            probes=metrics,
            served=scored,
            scope="Selection prompts only. Scores exclude drift penalties. Probes use the frozen crop decoder. Served scores use the raw production decoder and its own unmodified reference. A negative defect delta means the loss rewarded an injected defect.",
        ),
    )
    print(metrics, scored["defects_passing"])


if __name__ == "__main__":
    main()
