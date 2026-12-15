"""Check the final-frame objective before the first antithetic update."""

import argparse
from pathlib import Path

import torch
from geometry_loss import corruptions
from policy_common import TRAIN, VALID, load, read, save_json, sha
from probe_motion import raw_crop
from rollout_objective import score, target
from train_motion import check_gate


def inputs(root):
    pairs, old = check_gate(root / "artifacts/motion-aligned/gate-v5")
    assert set(q["index"] for q in pairs.values()) == set(TRAIN + VALID)
    for q in pairs.values():
        assert q["split"] == ("training" if q["index"] in TRAIN else "validation")
    return pairs, dict(
        pairs=old["pairs_sha256"],
        **{
            name: sha(Path(__file__).with_name(name + ".py"))
            for name in [
                "rollout_objective",
                "rollout_gate",
                "geometry_loss",
                "probe_motion",
                "probe_hand_detail_objective",
            ]
        },
    )


def screen(video, teacher, track):
    ref = target(video, teacher, track)
    base = score(video, ref)
    assert all(v == [0, 0] for v in base["offsets"])
    changes = {}
    for name, y in corruptions(video):
        changes[name] = score(y, ref)["loss"] - base["loss"]
    assert len(changes) == 8
    return dict(base=base, gain=float(ref["gain"]), changes=changes)


def verify(root):
    pairs, hashes = inputs(root)
    gate = read(root / "artifacts/rollout-loss/gate.json")
    assert gate["source"] == hashes and gate["updates"] == 0 and gate["passed"]
    assert set(gate["rows"]) == set(pairs)
    for k, views in gate["rows"].items():
        assert set(views) == {"native", "served"}
        for row in views.values():
            assert len(row["changes"]) == 8 and min(row["changes"].values()) > 1e-6
    return pairs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    root = p.parse_args().root
    torch.set_num_threads(3)
    d = root / "artifacts/rollout-loss"
    d.mkdir(exist_ok=True)
    assert not (d / "training").exists()
    pairs, hashes = inputs(root)
    results = {}
    failures = []
    for j, i in enumerate(TRAIN + VALID):
        raw = load(d.parent / f"early-geometry/baseline/decoded-{j}.pt")["video"]
        for k, q in pairs.items():
            if q["index"] != i:
                continue
            views = {}
            for label, v in [("native", q["student"]), ("served", raw_crop(raw, q["window"]))]:
                row = screen(v, q["teacher"], q["track"])
                views[label] = row
                failures.extend(
                    (k, label, name, change) for name, change in row["changes"].items() if not change > 1e-6
                )
            results[k] = views
    save_json(d / "gate.json", dict(passed=not failures, updates=0, source=hashes, rows=results, failures=failures))
    print("tracks", len(results), "failures", failures, flush=True)
    assert not failures


if __name__ == "__main__":
    main()
