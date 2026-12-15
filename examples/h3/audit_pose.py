"""Audit pose selection, packed factor checkpoints and validation images independently."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch
from hand_detail_loss import FrozenPerceptual
from policy_common import load, read, save_json, sha
from pose_loss import alignment, paired_loss
from train_pose import FIRST, LABELS, TRAIN, VALID, check


def verify(d):
    t = d / "training"
    cfg = read(t / "config.json")
    assert cfg["train"] == list(TRAIN) and cfg["validation"] == list(VALID) and not set(TRAIN) & set(VALID)
    assert cfg["first_block"] == FIRST and cfg["gate_sha256"] == sha(d / "pose-checks.json")
    for s, h in cfg["source"].items():
        assert sha(Path(__file__).with_name(s)) == h
    records = [json.loads(row) for row in (t / "progress.jsonl").read_text().splitlines()]
    replays = [r["index"] for r in records if r.get("replay_exact")]
    assert replays == list(TRAIN + VALID)
    updates = [r for r in records if "iteration" in r]
    assert [r["index"] for r in updates] == sum(cfg["orders"], []) and all(r["index"] in TRAIN for r in updates)
    assert all(
        r["iteration"] == j and all(0 < z < math.inf for z in r["gradient_norms"]) for j, r in enumerate(updates, 1)
    )
    selection = read(t / "selection.json")
    assert records[-1] == selection
    curves = [r for r in records if "validation_iteration" in r]
    assert [r["validation_iteration"] for r in curves] == [0, 4, 8, 12, 16]
    assert min((r["mean"], r["validation_iteration"]) for r in curves[1:]) == (
        selection["best_trained"],
        selection["best_trained_iteration"],
    )
    for row in curves:
        assert [q["index"] for q in row["rows"]] == list(VALID)
        assert row["mean"] == mean(q["score"] for q in row["rows"])
    best = selection["best_trained_iteration"]
    f = t / f"factors-{best}.pt"
    assert sha(f) == selection["sha256"]
    payload = load(f)
    # Torch preserves tuples and integer keys. Compare in the JSON record's representation.
    assert payload["step"] == best and json.loads(json.dumps(payload["config"], allow_nan=False)) == cfg
    params = payload["parameters"]
    expected = {
        f"blocks.{block}.{proj}.{key}"
        for block in range(FIRST, 50)
        for proj in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
        for key in ("down", "up")
    }
    assert params.keys() == expected and all(v.dtype == torch.bfloat16 and v.isfinite().all() for v in params.values())
    assert sum(p.numel() for p in params.values()) == cfg["parameters"]
    return dict(config=cfg, selection=selection, validation=curves, updates=updates, exact=replays)


@torch.no_grad()
def measure(root):
    torch.set_num_threads(3)
    d = root / "artifacts/pose-qat"
    t = d / "training"
    result = verify(d)
    source = check(d)
    gate = read(d / "pose-checks.json")
    labels = sum(LABELS.values(), [])
    result["gates"] = dict(
        all_windows=len(gate["windows"]),
        matched_forced=sum(r["forced"]["passed"] for r in gate["windows"].values()),
        matched_free=sum(r["free"]["passed"] for r in gate["windows"].values()),
        selected=labels,
        training_frames=sum(len(source[i]["samples"][k]["y"][0, 0]) for i in TRAIN for k in LABELS[i]),
        selected_defects=sum(
            len(gate["windows"][k][view]["deltas"]) for k in labels for view in ("clean", "predicted")
        ),
    )
    metric = FrozenPerceptual(root, torch.device("cpu"))
    result["metrics"] = {}
    for v in result["validation"]:
        step = v["validation_iteration"]
        windows = load(t / f"crops-{step}.pt")
        rows = {}
        for i, r in zip(VALID, v["rows"], strict=True):
            assert set(r["crops"]) == set(LABELS[i])
            for key in LABELS[i]:
                pred = windows[key]
                y = source[i]["samples"][key]["y"]
                loss = float(paired_loss(pred, y))
                assert abs(loss - r["crops"][key]) < 1e-5
                mse = float((pred - y).square().mean())
                rows[key] = dict(
                    index=i,
                    loss=loss,
                    psnr=-10 * math.log10(mse),
                    lpips=float(metric(pred, y)),
                    motion_mae=float((pred.diff(dim=2) - y.diff(dim=2)).abs().mean()),
                    matched=alignment(pred, y)["passed"],
                )
        means = {
            k: mean(mean(r[k] for r in rows.values() if r["index"] == i) for i in VALID)
            for k in ("loss", "psnr", "lpips", "motion_mae")
        }
        result["metrics"][step] = dict(means=means, rows=rows)
        print(step, means, flush=True)
    result["post_checks"] = read(t / "post-checks.json")
    result["defect_inversions"] = [
        (s, k, n, z)
        for s, q in result["post_checks"].items()
        for k, r in q.items()
        for n, z in r["deltas"].items()
        if z <= 1e-6
    ]
    result["scope"] = (
        "Same-state final-step test. Native50 supplies the pose. Validation clips are used for selection. The ordinary generation review is separate."
    )
    save_json(d / "training-audit.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    measure(p.parse_args().root)
