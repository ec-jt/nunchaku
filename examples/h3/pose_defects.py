"""Diagnose disagreements between the fitted loss and held-out perceptual metrics."""

import argparse
from pathlib import Path

import torch
from geometry_loss import corruptions
from hand_detail_loss import FrozenPerceptual
from PIL import Image, ImageDraw
from policy_common import load, read, save_json
from pose_loss import paired_loss, plane


def sheet(x, y, z, damaged, path):
    n, h, w = x.shape[-3:]
    canvas = Image.new("RGB", (w * n + 85, 4 * h))
    draw = ImageDraw.Draw(canvas)
    for j, (label, clip) in enumerate(
        zip(("Native50", "Current", "Trained", "Altered"), (y, x, z, damaged), strict=True)
    ):
        draw.text((1, j * h + 4), label, fill="white")
        for t in range(n):
            crop = (clip[0, :, t].permute(1, 2, 0) * 255).round().byte().numpy()
            canvas.paste(Image.fromarray(crop), (85 + w * t, j * h))
    canvas.save(path)


def frequencies(x):
    y = plane(x)
    edge = 0.5 * (y.diff(dim=-1).square().mean() + y.diff(dim=-2).square().mean())
    diagonal = y.diff(dim=-1).diff(dim=-2).square().mean()
    return dict(edge=float(edge.sqrt() * 255), diagonal=float(diagonal.sqrt() * 255))


@torch.no_grad()
def analyze(root):
    torch.set_num_threads(2)
    d = root / "artifacts/pose-qat"
    t = d / "training"
    report = read(d / "training-audit.json")
    lp = FrozenPerceptual(root, torch.device("cpu"))
    step = report["selection"]["best_trained_iteration"]
    base = load(t / "crops-0.pt")
    trained = load(t / f"crops-{step}.pt")
    records = []
    folder = d / "defects"
    folder.mkdir(exist_ok=True)
    for s, key, kind, delta in report["defect_inversions"]:
        assert int(s) == step
        r = load(d / f"pairs-{key.split('-')[0]}.pt")["samples"][key]
        x, y, z = base[key], r["y"], trained[key]
        modified = dict(corruptions(z))[kind]
        sheet(x, y, z, modified, folder / f"{key}-{kind}.png")
        data = dict(key=key, kind=kind, delta=delta, native=frequencies(y))
        for name, v in (("control", x), ("trained", z), ("modified", modified)):
            data[name] = dict(
                loss=paired_loss(v, y).item(),
                mae=float((v - y).abs().mean() * 255),
                lpips=float(lp(v, y)),
                temporal_mae=float((v.diff(dim=2) - y.diff(dim=2)).abs().mean() * 255),
                **frequencies(v),
            )
        assert abs(data["modified"]["loss"] - data["trained"]["loss"] - delta) < 1e-5
        records.append(data)
    save_json(
        d / "defects.json",
        dict(
            records=records,
            scope="Post hoc on objective inversions only. Compare changes against the paired native50 output.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    analyze(p.parse_args().root)
