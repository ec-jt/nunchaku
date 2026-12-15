"""Can the anchored motion objective reward removal of a known defect?

Post-training diagnostic. The original native50 track supplies both geometry
and clean pixels. Corrupt it once and freeze that degraded version as the
student anchor. Then score partial and exact returns to the original. This
does not represent an H3 output or an additional round of training.
"""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from motion_loss import loss, targets
from probe_motion import perturb
from train_motion import check_gate


def measure(pixels, target):
    value, terms = loss(pixels, target)
    return dict(total=float(value), detail=float((5 * value - terms["appearance"]) / 4))


def probe(clean, track):
    # Pair identical times and centers. No pose or registration confound.
    matched = dict(track, student=track["teacher"])
    rows = []
    for variant, degraded in perturb(clean):
        if variant == "original":
            continue
        frozen = targets(degraded, clean, matched)
        baseline = measure(degraded, frozen)
        scores = {}
        for pct in (10, 25, 50, 100):
            restored = clean if pct == 100 else torch.lerp(degraded, clean, pct / 100)
            metrics = measure(restored, frozen)
            scores[pct] = {key: metrics[key] - baseline[key] for key in baseline}
        rows.append(dict(variant=variant, baseline=baseline, deltas=scores))
    return rows


def summarize(rows):
    return {
        pct: {
            key: dict(
                rewarded=sum(r["deltas"][pct][key] < -1e-6 for r in rows),
                penalized=sum(r["deltas"][pct][key] > 1e-6 for r in rows),
                mean_delta=mean(r["deltas"][pct][key] for r in rows),
            )
            for key in ("total", "detail")
        }
        for pct in (10, 25, 50, 100)
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    study = parser.parse_args().root / "artifacts/motion-aligned"
    data, receipt = check_gate(study / "gate-v5")
    torch.set_num_threads(4)
    rows = []
    for key, pair in data.items():
        for r in probe(pair["teacher"], pair["track"]):
            rows.append(dict(key=key, split=pair["split"], **r))
    assert len(rows) == 50
    groups = {name: [r for r in rows if r["variant"] == name] for name in sorted({r["variant"] for r in rows})}
    assert all(len(g) == 10 for g in groups.values())
    groups["all"] = rows
    groups["validation"] = [r for r in rows if r["split"] == "validation"]
    results = dict(
        scope="After training. Synthetic student is a degraded native50 track. Freeze that anchor and teacher gains. Compare restoring 10, 25, 50 or 100 percent of the original content. Lower is better. Excludes latent terms. Matched geometry and time. No model outputs changed.",
        pairs_sha256=receipt["pairs_sha256"],
        groups={key: dict(n=len(group), scores=summarize(group)) for key, group in groups.items()},
    )
    (study / "restoration.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (study / "restoration-rows.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print(results["groups"]["all"])


if __name__ == "__main__":
    main()
