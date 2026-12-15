"""Decode the existing curated teachers and untouched student at native tile precision."""

import argparse
import json
from pathlib import Path

import torch
from hand_detail_loss import FrozenHandDecoder
from PIL import Image, ImageDraw
from train_hand_detail import load_curated
from train_smd_recovery import digest


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    old = a.root / "artifacts/hand-detail"
    out = a.root / "artifacts/motion-aligned"
    source = old / "training-latent/baseline-outputs.pt"
    baseline = torch.load(source, weights_only=True, map_location="cpu")
    records, train, valid = load_curated(a.root, old / "curation.json")
    decoder = FrozenHandDecoder(a.root, torch.device("cuda", 0))
    cache = {}
    (out / "inspection").mkdir(exist_ok=True)
    for i in train + valid:
        record = records[i]
        if i in valid:
            saved = torch.load(old / f"validation-control/sample-{i}-r0.pt", weights_only=True, map_location="cpu")
            assert all(torch.equal(saved[k], baseline[i][k]) for k in ("video", "audio"))
        for j, w in enumerate(record["windows"]):
            key = f"{i}-{j}"
            x = decoder(baseline[i]["video"], w).cpu()
            y = decoder(record["teacher"]["video"], w).cpu()
            cache[key] = dict(x=x, y=y, window=w, split=record["split"])
            _, _, n, h, width = x.shape
            sheet = Image.new("RGB", (width * n, h * 2 + 16))
            ImageDraw.Draw(sheet).text((2, 0), f'{key}   teacher / unchanged    {w["global_frames"]}', fill="white")
            for r, clip in enumerate([y, x]):
                for t in range(n):
                    frame = (clip[0, :, t].permute(1, 2, 0) * 255).round().byte().numpy()
                    sheet.paste(Image.fromarray(frame), (width * t, 16 + r * h))
            sheet.save(out / f"inspection/{key}.png")
        print("decoded", i, flush=True)
    torch.save(cache, out / "windows.pt")
    receipt = dict(
        windows_sha256=digest(out / "windows.pt"),
        baseline_sha256=digest(source),
        curation_sha256=digest(old / "curation.json"),
        train=train,
        validation=valid,
        windows=len(cache),
    )
    (out / "windows.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
