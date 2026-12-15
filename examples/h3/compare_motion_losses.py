"""Cross-score raw decoder outputs with the same diagnostics on identical moving tracks."""

import argparse
import json
from pathlib import Path
from statistics import mean

import motion_energy
import motion_loss
import motion_study
import torch
from probe_motion import raw_crop
from train_motion import check_gate


def output(study, index, arm="motion"):
    rows = json.loads((study / "requests.json").read_text())
    (j,) = [
        j for j, q in enumerate(rows) if q["split"] == "validation" and q["seed"] == 6100 + index and q["arm"] == arm
    ]
    return study / f"serving/decoded-{j}.pt"


def measure(data, prediction):
    x, y, t = [data[k] for k in ("student", "teacher", "track")]
    anchored = motion_loss.targets(x, y, t)
    aligned = motion_energy.targets(x, y, t)
    a, _ = motion_loss.loss(prediction, anchored)
    b, terms = motion_energy.loss(prediction, aligned)
    f = motion_energy.features(prediction, t["student"], t["radius"])
    return dict(
        anchored=float(a),
        energy=float(b),
        energy_error=float(terms["energy"]),
        noise_term=float(terms["noise"]),
        diagonal_rms_255=float(f[-1] * 255),
    )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    folder = root / "artifacts"
    first = folder / "motion-aligned"
    second = folder / "motion-energy"
    early = motion_study.path(root)
    policy = early.name == "on-policy"
    ste = early.name == "ste-rollout"
    pose = early.name == "pose-qat"
    rollout = pose or ste or early.name == "rollout-loss"
    geometry = rollout or policy or early.name == "early-geometry"
    previous = folder / "early-geometry"
    torch.set_num_threads(4)
    pairs, _ = check_gate(first / "gate-v5")
    rows = []
    indices = [8, 9, 10]
    for i in indices:
        files = dict(control=first / f"baseline/decoded-{i-3}.pt", anchored=output(first, i), energy=output(second, i))
        if geometry:
            files.update(geometry=output(previous, i))
            if policy or rollout:
                files.update(policy=output(folder / "on-policy", i))
            if rollout:
                files.update(rollout=output(folder / "rollout-loss", i))
            if ste:
                files.update(ste=output(early, i, "joint"), readout=output(early, i))
            if pose:
                files.update(pose=output(early, i))
            old, new = [
                torch.load(f, map_location="cpu", weights_only=True)
                for f in (files["control"], previous / f"baseline/decoded-{i-4}.pt")
            ]
            assert all(torch.equal(new[k], old[k]) for k in ("video", "audio"))
            del old, new
        for arm, path in files.items():
            video = torch.load(path, map_location="cpu", weights_only=True)["video"]
            for key, pair in pairs.items():
                if pair["index"] == i:
                    q = measure(pair, raw_crop(video, pair["window"]))
                    rows.append(dict(key=key, index=i, arm=arm, scores=q))
            del video
    assert len(rows) == 4 * len(files)
    report = {}
    for arm in files:
        report[arm] = {
            k: mean(mean(r["scores"][k] for r in rows if r["index"] == i and r["arm"] == arm) for i in indices)
            for k in rows[0]["scores"]
        }
    check = json.loads((first / "direction.json").read_text())["means"]
    for before, now in (("control", "control"), ("motion", "anchored")):
        assert abs(report[now]["anchored"] - check[before]["loss"]) < 1e-6
    data = dict(
        scope="Post hoc, raw FP4 decoder RGB on the three checkpoint-selection scenes. Equal scene weights. Latent anchors excluded. Compare within each metric. Lower error does not establish a better video.",
        means=report,
        rows=rows,
    )
    destination = early if geometry else second
    (destination / "cross-score.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(report)


if __name__ == "__main__":
    main()
