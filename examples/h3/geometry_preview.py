"""Verify student state capture and decode the predicted clean hands at each evaluation."""

import argparse
import json
from pathlib import Path

import torch
from geometry_pairs import ACTIVE
from hand_detail_loss import FrozenHandDecoder
from PIL import Image, ImageDraw
from smd import sigma_grids
from train_motion import check_gate
from train_smd_recovery import digest


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    root = p.parse_args().root
    torch.set_num_threads(4)
    study = root / "artifacts/early-geometry"
    out = study / "preview"
    out.mkdir()
    old = study.parent / "motion-aligned"
    tracks, _ = check_gate(old / "gate-v5")
    decoder = FrozenHandDecoder(root, torch.device("cuda", 0))
    grid, ag = sigma_grids("cuda")
    records = {}
    for idx in ACTIVE:
        path = study / f"prefix/trace-{6100+idx}.pt"
        trace = torch.load(path, map_location="cpu", weights_only=True)
        end = torch.load(study / f"baseline/sample-{idx}-r0.pt", map_location="cpu", weights_only=True)
        prev = torch.load(old / f"baseline/sample-{idx}-r0.pt", map_location="cpu", weights_only=True)
        assert end["executed_steps"] == 8 and end["attention"]["backend"] == "vc"
        assert all(torch.equal(end[k], prev[k]) for k in ("video", "audio"))
        assert trace["seed"] == end["seed"] == 6100 + idx and trace["prompt"] == end["prompt"]
        predictions = []
        for k, state in enumerate(trace["steps"]):
            nxt = trace["steps"][k + 1] if k < 7 else end
            for which, velocity, s in (("video", "velocity", grid), ("audio", "audio_velocity", ag)):
                x = state[which].cuda()
                v = state[velocity].float().cuda()
                step = torch.add(x, v, alpha=float(s[k + 1] - s[k]))
                assert torch.equal(step.cpu(), nxt[which]), (idx, k, which)
                if which == "video":
                    predictions.append(torch.add(x, v, alpha=-float(s[k])))
        assert torch.equal(predictions[-1].cpu(), end["video"])
        errors = {}
        for key, pair in tracks.items():
            if pair["index"] != idx:
                continue
            base = pair["student"]
            estimates = [decoder(z, pair["window"]).cpu() for z in predictions]
            assert torch.equal(estimates[-1], base)
            errors[key] = [float((a - base).abs().mean()) * 255 for a in estimates]
            tile = 144
            sheet = Image.new("RGB", (8 * tile, 22 + 3 * tile), "#171819")
            draw = ImageDraw.Draw(sheet)
            t = pair["track"]["student"]
            for j, y in enumerate(estimates):
                draw.text((tile * j + 4, 3), f"{key} / {j+1}", fill="white")
                for row, (frame, u, v) in enumerate([t[0], t[len(t) // 2], t[-1]]):
                    im = Image.fromarray((y[0, :, frame].permute(1, 2, 0) * 255).round().byte().numpy())
                    sheet.paste(im.resize((tile, tile), Image.Resampling.BILINEAR), (j * tile, 22 + row * tile))
            sheet.save(out / f"{key}.png")
        records[idx] = dict(trace_sha256=digest(path), exact_steps=8, exact_baseline=True, mae_vs_last_255=errors)
        print(idx, errors, flush=True)
    (out / "checks.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
