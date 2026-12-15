"""Decompose changes in native50 detail transfer and sensitivity to the fixed phase anchor.

This computes scalar diagnostics on saved, uncompressed decoder output. No
weights change and no video is generated. The control point for training is
the frozen native decoder, so served arm values can differ from its loss.
"""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from motion_loss import bands, loss, rms, targets, tube
from probe_motion import raw_crop
from train_smd_recovery import digest


def compare(pixels, ref):
    total, terms = loss(pixels, ref)
    measures = {}
    patch = tube(pixels, ref["student"], ref["radius"])
    for name, v in bands(patch).items():
        target, scale = ref["ref"][name]
        # Split squared error into a band RMS mismatch and a residual
        # direction term. The latter includes harmless small displacements.
        denominator = v.square().mean() + scale.square()
        magnitude = 2 * (v.square().mean().sqrt() - target.square().mean().sqrt()).square() / denominator
        phase = terms[name] - magnitude
        measures[name] = dict(
            relative_strength=float(rms(v) / rms(target)), magnitude_loss=float(magnitude), direction_loss=float(phase)
        )
    return dict(
        loss=float(total),
        appearance_contribution=float(terms["appearance"] / 5),
        magnitude_contribution=sum(m["magnitude_loss"] for m in measures.values()) / 5,
        direction_contribution=sum(m["direction_loss"] for m in measures.values()) / 5,
        bands=measures,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    d = p.parse_args().root / "artifacts/motion-aligned"
    torch.set_num_threads(4)
    f = d / "gate-v5/pairs.pt"
    assert digest(f) == json.loads(f.with_name("gate.json").read_text())["pairs_sha256"]
    data = torch.load(f, weights_only=True, map_location="cpu")
    requests = json.loads((d / "requests.json").read_text())
    rows = []
    for i in (8, 9, 10):
        (j,) = [j for j, v in enumerate(requests) if v["split"] == "validation" and v["seed"] == 6100 + i]
        files = [d / f"baseline/decoded-{i-3}.pt", d / f"serving/decoded-{j}.pt"]
        a, b = [torch.load(path, map_location="cpu", weights_only=True)["video"] for path in files]
        for key, pair in data.items():
            if pair["index"] != i:
                continue
            ref = targets(pair["student"], pair["teacher"], pair["track"])
            x, y = [raw_crop(v, pair["window"]) for v in (a, b)]
            rows.append(dict(key=key, index=i, control=compare(x, ref), motion=compare(y, ref)))
    summary = {}
    for arm in ["control", "motion"]:
        summary[arm] = {
            k: mean(mean(r[arm][k] for r in rows if r["index"] == i) for i in (8, 9, 10))
            for k in ("loss", "appearance_contribution", "magnitude_contribution", "direction_contribution")
        }
        c = summary[arm]
        assert abs(c["loss"] - sum(v for k, v in c.items() if k != "loss")) < 1e-6
    out = dict(
        scope="Post hoc decomposition on fixed validation tracks in FP4 raw pixels. No video or audio latent anchors. Equal weight per scene. Direction includes phase changes and noise.",
        means=summary,
        rows=rows,
    )
    (d / "direction.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
