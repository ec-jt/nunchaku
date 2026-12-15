"""Reconstruct the signed update, verify optimizer history and test decoded hand scores."""

import argparse
from pathlib import Path
from statistics import mean

import torch
from policy_common import TRAIN, VALID, load, read, save_json, sha
from probe_motion import raw_crop
from rollout_gate import verify
from ste_gate import screen
from ste_objective import target
from train_ste import SCALES, average


def verify_direction(folder):
    gradients = []
    details = {}
    for i in TRAIN:
        j = read(folder / f"gradient-{i}.json")
        assert [s["step"] for s in j["steps"]] == [8, 7, 6, 5, 4]
        for s in j["steps"][:4]:
            assert s["exact_recompute"] and len(s["reverse_block_l2"]) == 50
            assert min(s["reverse_block_l2"]) > 0
        parts = [torch.tensor(s["weight_gradient"]) for s in j["steps"][1:]]
        g = sum(parts)
        torch.testing.assert_close(g, torch.tensor(j["gradient"]))
        gradients.append(g)
        details[i] = dict(
            gradient=g.tolist(), norms=[x.norm().item() for x in parts], incoming=[s["incoming"] for s in j["steps"]]
        )
    g = torch.stack(gradients).mean(0)
    direction = read(folder / "direction.json")
    torch.testing.assert_close(g, torch.tensor(direction["gradient"]))
    d = -g / g.norm()
    torch.testing.assert_close(d, torch.tensor(direction["direction"]))
    rows = read(folder / "search.json")
    assert [(r["scale"], r["sign"]) for r in rows] == [(s, z) for s in SCALES for z in (1, -1)]
    for r in rows:
        torch.testing.assert_close(d * r["scale"] * r["sign"], torch.tensor(r["weights"]))
        assert [q["index"] for q in r["rows"]] == list(TRAIN + VALID)
        assert r["train"] == average(r["rows"], TRAIN) and r["validation"] == average(r["rows"], VALID)
    base = read(folder / "base.json")
    assert all(r["audio_drift"] == r["video_drift"] == 0 for r in base)
    dec = read(folder / "decision.json")
    assert dec["baseline"] == dict(train=average(base, TRAIN), validation=average(base, VALID))
    assert dec["best"] == min([r for r in rows if r["sign"] == 1], key=lambda r: r["train"])
    assert dec["accepted"] == all(dec["best"][k] < dec["baseline"][k] for k in ("train", "validation"))
    return dict(
        config=read(folder / "config.json"), examples=details, base=base, direction=direction, search=rows, decision=dec
    )


def verify_branch(folder):
    sel = read(folder / "selection.json")
    cfg = read(folder / "config.json")
    checks = read(folder / "checks.json")
    assert min(checks, key=lambda r: r["validation"]) == sel["chosen"]
    path = folder / f"head-{sel['best_trained_iteration']}.pt"
    assert sha(path) == sel["sha256"]
    assert load(path)["weights"].tolist() == sel["chosen"]["weights"]
    controls = {}
    for n in (1, 5):
        hist = read(folder / f"history-{n}.json")
        w = torch.nn.Parameter(torch.zeros((n, 3)))
        opt = torch.optim.Adam([w], lr=0.028)
        assert len(hist) == 24
        for step, r in enumerate(hist, 1):
            assert r["step"] == step
            w.grad = torch.tensor(r["gradient"])
            opt.param_groups[0]["lr"] = r["lr"]
            opt.step()
            with torch.no_grad():
                w.clamp_(-1, 1)
            torch.testing.assert_close(w, torch.tensor(r["weights"]), atol=2e-6, rtol=1e-5)
        for check in checks:
            if len(check["indices"]) == n:
                assert check["weights"] == hist[check["update"] - 1]["weights"]
                assert check["train"] == average(check["rows"], TRAIN) and check["validation"] == average(
                    check["rows"], VALID
                )
        controls[n] = read(folder / f"controls-{n}.json")
    return dict(config=cfg, base=read(folder / "base.json"), selection=sel, checks=checks, controls=controls)


def verify_balanced(folder, joint):
    balanced = read(folder / "balanced.json")
    g = torch.tensor([joint["examples"][i]["gradient"] for i in TRAIN]).flatten(1)
    unit = g / g.norm(dim=1, keepdim=True)
    d = -unit.sum(0) / unit.sum(0).norm()
    torch.testing.assert_close(d, torch.tensor(balanced["direction"]).flatten())
    torch.testing.assert_close(unit @ d, torch.tensor(balanced["cosine_normalized"]))
    assert (unit @ d < 0).all()
    assert [row["scale"] for row in balanced["rows"]] == [0] + [a for s in SCALES for a in (s, -s)]
    for row in balanced["rows"]:
        assert [x["index"] for x in row["rows"]] == list(TRAIN + VALID)
        assert row["train"] == average(row["rows"], TRAIN) and row["validation"] == average(row["rows"], VALID)
    for a, b in zip(balanced["rows"][0]["rows"], joint["base"], strict=True):
        assert abs(a["loss"] - b["loss"]) < 1e-6 and a["video_drift"] == a["audio_drift"] == 0
    return balanced


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--training-only", action="store_true")
    args = p.parse_args()
    root = args.root
    torch.set_num_threads(3)
    study = root / "artifacts/ste-rollout"
    joint = verify_direction(study / "joint")
    branch = verify_branch(study / "training")
    for a, b in zip(joint["base"], branch["base"]["rows"], strict=True):
        assert a["index"] == b["index"] and abs(a["loss"] - b["loss"]) < 1e-6
    if not args.training_only:
        joint["balanced"] = verify_balanced(study / "joint", joint)
    save_json(study / "training-audit.json", dict(joint=joint, branch=branch))
    if args.training_only:
        # Select only on the four training prompts, including when the
        # direction fails. This is a diagnostic render, never a default.
        best = joint["decision"]["best"]
        torch.save(
            dict(config=joint["config"], iteration=1, weights=torch.tensor(best["weights"])), study / "joint/export.pt"
        )
        return
    report = read(study / "serving-audit.json")
    assert not report["issues"] and all(r["waveform_relative_l2"] == 0 for r in report["checks"])
    pairs = verify(root)
    base = read(study / "gate.json")["rows"]
    assert load(study / "joint/export.pt")["weights"].tolist() == joint["decision"]["best"]["weights"]
    records = {arm: {} for arm in ["control", "motion", "joint"]}
    for row in report["rows"]:
        req = row["request"]
        if req["split"] != "validation":
            continue
        i, arm = req["index"], req["arm"]
        old = load(study.parent / f"early-geometry/baseline/decoded-{i-4}.pt")["video"]
        raw = load(study / f"serving/decoded-{row['position']}.pt")["video"]
        for key, q in pairs.items():
            if q["index"] != i:
                continue
            x, y = [raw_crop(v, q["window"]) for v in (old, raw)]
            ref = target(x, q["teacher"], q["track"])
            records["control"][key] = screen(x, ref)
            assert abs(records["control"][key]["loss"] - base["served/" + key]["loss"]) < 1e-6
            records[arm][key] = screen(y, ref)
        del old, raw
    assert all(len(rows) == 4 for rows in records.values())
    scores = {
        arm: [mean(r["loss"] for k, r in rows.items() if int(k.split("-")[0]) == i) for i in VALID]
        for arm, rows in records.items()
    }
    bad = [
        (arm, k, n, d)
        for arm, rows in records.items()
        for k, r in rows.items()
        for n, d in r["deltas"].items()
        if d <= 1e-6
    ]
    out = dict(scores=scores, means={k: mean(v) for k, v in scores.items()}, checks=96, failures=bad, crops=records)
    save_json(study / "endpoint-audit.json", out)
    print("Served hand objective", out["means"], "failed cases", bad)
    assert not bad


if __name__ == "__main__":
    main()
