"""Test both degradation and exact restoration before any motion energy training."""

import argparse
import json
from pathlib import Path

import torch
from motion_energy import loss, targets
from probe_motion import perturb, raw_crop
from train_motion import check_gate
from train_smd_recovery import digest


def source():
    return {
        n: digest(Path(__file__).with_name(n))
        for n in ("motion_energy.py", "probe_motion_energy.py", "probe_hand_detail_objective.py", "train_motion.py")
    }


def evaluate(x, ref, rng):
    base = float(loss(x, ref)[0])
    changes = {k: float(loss(z, ref)[0]) - base for k, z in perturb(x) if k != "original"}
    noise = []
    for channels in [1, 3]:
        for sigma in [2, 5, 10]:
            for _ in range(5):
                n = torch.randn((1, channels, *x.shape[2:]), generator=rng)
                noisy = (x + n * sigma / 255).clamp(0, 1)
                noise.append(float(loss(noisy, ref)[0]) - base)
    return dict(baseline=base, degradation=changes, noise_count=len(noise), minimum_noise_penalty=min(noise))


def recovery(y, track):
    same = dict(track, student=track["teacher"])
    rows = {}
    for name, degraded in perturb(y):
        if name == "original":
            continue
        ref = targets(degraded, y, same)
        rows[name] = float(loss(degraded, ref)[0] - loss(y, ref)[0])
    return rows


def verify(rows):
    assert len(rows) == 10
    for row in rows.values():
        assert len(row["recovery"]) == 5 and min(row["recovery"].values()) > 1e-6
        for view in ("native", "served"):
            data = row[view]
            assert len(data["degradation"]) == 5 and min(data["degradation"].values()) > 1e-6
            assert data["noise_count"] == 30 and data["minimum_noise_penalty"] > 1e-6
    for split, minimum in (("training", 3), ("validation", 1)):
        active = {v["index"] for v in rows.values() if v["split"] == split and v["gradient"] > 0}
        assert len(active) >= minimum


def checked(path, original):
    data = json.loads(path.read_text())
    assert data["passed"] and data["optimizer_steps"] == 0
    assert data["source"] == source() and data["original"] == digest(original / "gate.json")
    verify(data["rows"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    study = args.root / "artifacts/motion-aligned"
    gate = study / "gate-v5"
    pairs, _ = check_gate(gate)
    seed = 109731
    rng = torch.Generator().manual_seed(seed)
    rows = {}
    for j, i in enumerate((0, 2, 4, 5, 6, 8, 9, 10)):
        raw = torch.load(study / f"baseline/decoded-{j}.pt", weights_only=True, map_location="cpu")["video"]
        for key, r in pairs.items():
            if r["index"] != i:
                continue
            x, y, t = r["student"], r["teacher"], r["track"]
            ref = targets(x, y, t)
            z = x.clone().requires_grad_()
            grad = torch.autograd.grad(loss(z, ref)[0], z)[0]
            assert torch.isfinite(grad).all()
            rows[key] = dict(
                split=r["split"],
                index=i,
                gradient=float(grad.norm()),
                target_over_base=(ref["target"] / ref["base"]).tolist(),
                native=evaluate(x, ref, rng),
                served=evaluate(raw_crop(raw, r["window"]), ref, rng),
                recovery=recovery(y, t),
            )
    receipt = dict(
        optimizer_steps=0, source=source(), original=digest(gate / "gate.json"), seed=seed, rows=rows, passed=False
    )
    try:
        verify(rows)
        receipt["passed"] = True
    finally:
        with args.output.open("x") as f:
            json.dump(receipt, f, indent=2, allow_nan=False)
            f.write("\n")
        print("motion energy checks", receipt["passed"], flush=True)


if __name__ == "__main__":
    main()
