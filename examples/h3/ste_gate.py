"""Preflight blur, trail and distortion rankings and the derivative on actual video crops."""

import argparse
from pathlib import Path

import ste_objective
import torch
from audit_motion_crops import REGIONS
from geometry_loss import corruptions
from policy_common import TRAIN, VALID, load, read, save_json, sha
from probe_motion import raw_crop
from rollout_gate import verify
from ste_objective import objective, target


def screen(x, ref):
    y = x.detach().requires_grad_()
    base = objective(y, ref)
    grad = torch.autograd.grad(base, y)[0]
    assert torch.isfinite(grad).all()
    return dict(
        loss=base.item(),
        grad_norm=grad.norm().item(),
        deltas={k: objective(t, ref).item() - base.item() for k, t in corruptions(x)},
    )


def selection(root, study, pairs):
    records = {}
    for row in read(study / "serving-audit.json")["rows"]:
        r = row["request"]
        if r["split"] != "validation":
            continue
        i = r["index"]
        raw = load(study / f"serving/decoded-{row['position']}.pt")["video"]
        old = load(root / f"artifacts/early-geometry/baseline/decoded-{i-4}.pt")["video"]
        for key, q in pairs.items():
            if q["index"] == i:
                a, b = [raw_crop(v, q["window"]) for v in (old, raw)]
                ref = target(a, q["teacher"], q["track"])
                records[key] = screen(b, ref)
        del raw, old
    assert len(records) == 4
    return records


def preflight(root):
    study = root / "artifacts/ste-rollout"
    study.mkdir(exist_ok=True)
    assert not (study / "training").exists()
    pairs = verify(root)
    rows = {}
    for j, i in enumerate(TRAIN + VALID):
        raw = load(root / f"artifacts/early-geometry/baseline/decoded-{j}.pt")["video"]
        for key, q in pairs.items():
            if q["index"] == i:
                for name, x in [("native", q["student"]), ("served", raw_crop(raw, q["window"]))]:
                    rows[name + "/" + key] = screen(x, target(x, q["teacher"], q["track"]))
        del raw
    old = root / "artifacts/rollout-loss"
    rows.update({"previous/" + k: v for k, v in selection(root, old, pairs).items()})
    # Disjoint action and seed pairs. These controls evaluate synthetic damage
    # relative to their own unmodified motion. No score goes into fitting.
    for j, r in enumerate(read(old / "requests.json")):
        seed = r["seed"]
        if seed not in REGIONS or r["repeat"] or r["arm"] != "control":
            continue
        t, u, v, w, h = REGIONS[seed]
        clip = load(old / f"serving/decoded-{j}.pt")["video"]
        x = clip[t : t + 12, v : v + h, u : u + w].permute(3, 0, 1, 2)[None].float() / 255
        del clip
        pts = [(i, w // 2, h // 2) for i in range(12)]
        rows[f"independent/{seed}"] = screen(x, target(x, x, dict(student=pts, teacher=pts, radius=min(w, h) // 2 - 5)))
    assert len(rows) == 30
    failed = [[k, n, d] for k, row in rows.items() for n, d in row["deltas"].items() if d <= 1e-6]
    out = dict(
        passed=not failed,
        checks=sum(len(row["deltas"]) for row in rows.values()),
        failed=failed,
        rows=rows,
        objective_sha256=sha(ste_objective.__file__),
        probe_sha256=sha(__file__),
    )
    save_json(study / "gate.json", out)
    print(out["checks"], "checks", failed, flush=True)
    assert not failed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    torch.set_num_threads(3)
    preflight(p.parse_args().root)
