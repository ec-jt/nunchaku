"""Fixed-latent decoder/raw/export isolation; pixel distances are not ghosting scores."""

import argparse
import json
import math
from pathlib import Path

import torch
from PIL import Image, ImageDraw


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    s = a.root / "artifacts/motion-ghosting"
    results = []
    for index, frame in [(3, 120), (4, 60)]:
        before = a.root / "artifacts/native-arithmetic/fp4-vc-port"
        raw = torch.load(before / f"decoded-{(index-1)*3}.pt", weights_only=True, map_location="cpu")
        dec = {
            mode: torch.load(s / f"fixed-latent-{mode}-p{index}/decoded.pt", weights_only=True, map_location="cpu")
            for mode in ["fp16", "fp4"]
        }
        assert all(v["video"].shape == raw["video"].shape for v in dec.values())
        errors = {}
        comparison = [
            ("fp4_stock_vs_resident", dec["fp4"]["video"], raw["video"]),
            ("fp16_vs_fp4", dec["fp16"]["video"], dec["fp4"]["video"]),
        ]
        for label, x, y in comparison:
            mse = []
            mae = []
            maximum = 0
            for left, right in zip(x, y):
                diff = left.float() - right.float()
                mse.append(float(diff.square().mean()))
                mae.append(float(diff.abs().mean()))
                maximum = max(maximum, float(diff.abs().max()))
            mean = sum(mse) / len(mse)
            errors[label] = {
                "exact": maximum == 0,
                "psnr_db": None if mean == 0 else 10 * math.log10(255**2 / mean),
                "mae_8bit": sum(mae) / len(mae),
                "max_abs_8bit": maximum,
                "per_frame_mse": mse,
            }
        panel = []
        for label, x in [
            ("Resident FP4 raw", raw["video"]),
            ("Stock FP4 raw", dec["fp4"]["video"]),
            ("Stock FP16 raw", dec["fp16"]["video"]),
        ]:
            im = Image.fromarray(x[frame].numpy())
            im.save(s / f"raw-p{index}-{label.split()[0].lower()}-{label.split()[1].lower()}-f{frame}.png")
            region = (260, 250, 1240, 768) if index == 3 else (600, 440, 1040, 768)
            crop = im.crop(region)
            crop.thumbnail((640, 440))
            panel.append((label, crop))
        sheet = Image.new("RGB", (640 * len(panel), 470), "#101724")
        d = ImageDraw.Draw(sheet)
        for col, (label, im) in enumerate(panel):
            sheet.paste(im, (col * 640, 30))
            d.text((col * 640 + 8, 8), label, fill="white")
        sheet.save(s / f"decoder-isolation-p{index}.png")
        results.append(
            {
                "index": index,
                "frame": frame,
                "comparisons": errors,
                "audio_exact": torch.equal(dec["fp16"]["audio"], dec["fp4"]["audio"]),
            }
        )
    (s / "decoder-audit.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps([{k: v for k, v in r.items() if k != "comparisons"} for r in results]))


if __name__ == "__main__":
    main()
