"""Screen the paired objective and verify native teacher endpoints before fitting."""

import argparse
import json
from pathlib import Path

import torch
from geometry_loss import screen
from geometry_pairs import ACTIVE, load_target
from train_hand_detail import load_curated
from train_motion import check_gate
from train_smd_recovery import digest


def source():
    return {
        n: digest(Path(__file__).with_name(n))
        for n in (
            "geometry_loss.py",
            "geometry_pairs.py",
            "geometry_adapter.py",
            "geometry_gate.py",
            "motion_loss.py",
            "probe_motion.py",
            "probe_hand_detail_objective.py",
        )
    }


def inputs(root):
    artifacts = root / "artifacts"
    gate = artifacts / "motion-aligned/gate-v5"
    pairs, r = check_gate(gate)
    folder = artifacts / "hand-detail"
    records, _, _ = load_curated(root, folder / "curation.json")
    assert {p["index"] for p in pairs.values()} == set(ACTIVE)
    for key, pair in pairs.items():
        w = r["rows"][key]["teacher_window"]
        assert w in records[pair["index"]]["windows"]
        pair["teacher_window"] = w
    return pairs, records, gate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    root = p.parse_args().root
    torch.set_num_threads(4)
    pairs, records, gate = inputs(root)
    study = root / "artifacts/early-geometry"
    rows = {}
    for key, pair in pairs.items():
        rows[key] = screen(pair["teacher"], pair["track"])
    hashes = {}
    for i in ACTIVE:
        states, path = load_target(study.parent / "hand-detail", i)
        final = records[i]["teacher"]
        assert all(torch.equal(state, final[name]) for state, name in zip(states[-1], ("video", "audio")))
        assert all(torch.isfinite(t).all() for step in states for t in step)
        sampled = torch.load(study / f"prefix/trace-{6100+i}.pt", map_location="cpu", weights_only=True)
        assert sampled["prompt"] == final["prompt"] and sampled["seed"] == final["seed"]
        assert all(torch.equal(t, sampled["steps"][0][k]) for t, k in zip(states[0], ("video", "audio")))
        hashes[i] = digest(path)
    out = dict(
        rows=rows, trajectories=hashes, source=source(), gate_sha256=digest(gate / "gate.json"), updates=0, passed=True
    )
    assert len(rows) == 10 and all(len(v) == 8 for v in rows.values())
    with (study / "gate.json").open("x") as f:
        f.write(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("Passed", len(rows) * 8, "controlled corruptions and", len(hashes), "teacher checks")


if __name__ == "__main__":
    main()
