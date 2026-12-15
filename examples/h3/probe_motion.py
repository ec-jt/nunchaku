"""Pre-optimization gate on curated moving-hand tracks and independent served pixels."""

import argparse
import json
from pathlib import Path

import torch
from hand_detail_loss import FrozenHandDecoder
from motion_loss import loss, targets, tube
from PIL import Image, ImageDraw
from probe_hand_detail_objective import variants
from train_smd_recovery import digest


def student_window(w, box):
    x0, y0, x1, y1 = box
    x = min(1344 - 256, max(0, 16 * round(((x0 + x1) / 2 - 128) / 16)))
    y = min(768 - 256, max(0, 16 * round(((y0 + y1) / 2 - 128) / 16)))
    assert x <= x0 < x1 <= x + 256 and y <= y0 < y1 <= y + 256
    return dict(
        chunk=w["chunk"],
        chunk_frames=w["chunk_frames"],
        global_frames=w["global_frames"],
        global_box=box,
        latent_box=[x // 16, y // 16, x // 16 + 16, y // 16 + 16],
        crop_box=[x0 - x, y0 - y, x1 - x, y1 - y],
    )


def perturb(x):
    yield from variants(x)
    yield "trail_50pct", torch.cat([x[:, :, :1], (x[:, :, 1:] + x[:, :, :-1]) * 0.5], 2)
    # Double edge with nonzero spatial displacement.
    yield "double_edge", 0.75 * x + 0.25 * torch.nn.functional.pad(
        x[:, :, :, :, :-5], (5, 0, 0, 0, 0, 0), mode="replicate"
    )


def evaluate(x, target):
    rows = {}
    for name, video in perturb(x):
        score, terms = loss(video, target)
        rows[name] = dict(loss=float(score.detach()), detail=float((score * 5 - terms["appearance"]).detach() / 4))
    for name, row in rows.items():
        row["change"] = row["loss"] - rows["original"]["loss"]
        row["detail_change"] = row["detail"] - rows["original"]["detail"]
    return rows


def raw_crop(video, w):
    t0, t1 = w["global_frames"]
    x0, y0, x1, y1 = w["global_box"]
    return video[t0:t1, y0:y1, x0:x1].float().permute(3, 0, 1, 2)[None] / 255


def display(out, key, track, x, y):
    a, b = tube(y, track["teacher"], track["radius"]), tube(x, track["student"], track["radius"])
    n = len(a)
    sheet = Image.new("RGB", (72 * n, 162))
    ImageDraw.Draw(sheet).text((2, 0), key + "  teacher / FP4 student", fill="white")
    for j, t in enumerate([a, b]):
        for frame, v in enumerate(t):
            tile = Image.fromarray((v.permute(1, 2, 0) * 255).round().byte().numpy()).resize(
                (70, 70), Image.Resampling.NEAREST
            )
            sheet.paste(tile, (72 * frame, 18 + 72 * j))
    sheet.save(out / f"{key}.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    d = a.root / "artifacts/motion-aligned"
    old = d.parent / "hand-detail"
    path = Path(__file__).with_name("motion_tracks.json")
    tracks = json.loads(path.read_text())
    meta = json.loads((d / "windows.json").read_text())
    assert digest(d / "windows.pt") == meta["windows_sha256"]
    assert digest(old / "training-latent/baseline-outputs.pt") == meta["baseline_sha256"]
    assert digest(old / "curation.json") == meta["curation_sha256"]
    original = torch.load(d / "windows.pt", map_location="cpu", weights_only=True)
    base = torch.load(old / "training-latent/baseline-outputs.pt", map_location="cpu", weights_only=True)
    decoder = FrozenHandDecoder(a.root, torch.device("cuda", 0))
    data, report = {}, {}
    train, valid = meta["train"], meta["validation"]
    for j, i in enumerate(train + valid):
        raw = torch.load(d / f"baseline/decoded-{j}.pt", weights_only=True, map_location="cpu")["video"]
        for key, track in tracks.items():
            if int(key.split("-")[0]) != i:
                continue
            w = student_window(original[key]["window"], track["student_box"])
            with torch.no_grad():
                x = decoder(base[i]["video"], w).cpu()
            y = original[key]["y"]
            saved = raw_crop(raw, w)
            display(a.output, key, track, x, y)
            target = targets(x, y, track)
            variants_native = evaluate(x, target)
            variants_served = evaluate(saved, target)
            z = x.clone().requires_grad_()
            derivative = torch.autograd.grad(loss(z, target)[0], z)[0]
            assert torch.isfinite(derivative).all()
            checks = [
                r["change"] > 1e-6 and r["detail_change"] > 1e-6
                for v in [variants_native, variants_served]
                for k, r in v.items()
                if k != "original"
            ]
            row = dict(
                index=i,
                split=original[key]["split"],
                gains=target["gains"],
                gradient_norm=float(derivative.norm()),
                passed=all(checks),
                native=variants_native,
                served=variants_served,
                student_window=w,
                teacher_window=original[key]["window"],
            )
            data[key] = dict(index=i, student=x, teacher=y, window=w, track=track, split=row["split"])
            report[key] = row
            print(key, row["passed"], row["gains"], row["gradient_norm"], flush=True)
    assert set(report) == set(tracks)
    torch.save(data, a.output / "pairs.pt")
    passed = all(r["passed"] for r in report.values())
    for split, minimum in [("training", 3), ("validation", 2)]:
        active = {r["index"] for r in report.values() if r["split"] == split and r["gradient_norm"] > 0}
        passed = passed and len(active) >= minimum
    receipt = dict(
        passed=passed,
        rows=report,
        baseline=meta,
        inputs_sha256={
            n: digest(Path(__file__).with_name(n)) for n in ("motion_tracks.json", "motion_loss.py", "probe_motion.py")
        },
        pairs_sha256=digest(a.output / "pairs.pt"),
        optimizer_steps=0,
    )
    (a.output / "gate.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    if not passed:
        raise RuntimeError("Motion screen failed. Training blocked.")


if __name__ == "__main__":
    main()
