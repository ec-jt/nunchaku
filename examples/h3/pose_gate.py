"""Pre-fit checks on actual teacher-aligned endpoints. Never mix selection into training."""

import argparse
from pathlib import Path

import torch
from geometry_loss import corruptions
from policy_common import load, read, save_json, sha
from pose_loss import alignment, paired_loss


def screen(x, y):
    leaf = x.detach().clone().requires_grad_()
    base = paired_loss(leaf, y)
    grad = torch.autograd.grad(base, leaf)[0]
    assert torch.isfinite(grad).all()
    return dict(
        loss=base.item(),
        grad_norm=grad.norm().item(),
        deltas={k: float(paired_loss(z, y)) - base.item() for k, z in corruptions(x)},
    )


def probe(d):
    doc = read(d / "hidden/contract.json")
    rows = {}
    for i, info in doc["rows"].items():
        f = d / f"pairs-{i}.pt"
        assert sha(f) == info["pairs"]
        for key, row in load(f)["samples"].items():
            x, y, z = row["forced"], row["y"], row["x"]
            assert row["split"] == info["split"]
            rec = dict(
                split=info["split"],
                frames=row["window"]["global_frames"],
                box=row["window"]["global_box"],
                forced=alignment(x, y),
                free=alignment(z, y),
                clean=screen(y, y),
                predicted=screen(x, y),
            )
            print(
                key,
                *[round(rec["forced"][m], 3) for m in ("mean", "minimum", "motion")],
                rec["forced"]["passed"],
                rec["free"]["passed"],
                [k for k, t in rec["predicted"]["deltas"].items() if t <= 0],
                flush=True,
            )
            rows[key] = rec
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    d = args.root / "artifacts/pose-qat"
    rows = probe(d)
    assert len(rows) == 27
    result = dict(
        windows=rows,
        contract=sha(d / "hidden/contract.json"),
        source={
            name: sha(Path(__file__).with_name(name)) for name in ["pose_loss.py", "pose_gate.py", "geometry_loss.py"]
        },
    )
    save_json(d / "pose-checks.json", result)


if __name__ == "__main__":
    main()
