"""Check whether spatial blur or a previous-frame trail can improve the paired loss.

Operate on native loss-decoder tensors only. Keep the source latents, anchors,
crop selection and target fixed. No images or production weights are written.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from hand_detail_loss import FrozenHandDecoder, FrozenPerceptual, decoded_objective, image_terms
from train_hand_detail import load_curated
from train_smd_recovery import digest


def variants(x):
    yield "original", x
    # No pixels outside approved regions contribute. Each channel and frame is independent.
    planes = x.reshape(-1, 1, *x.shape[-2:])
    for size in (3, 7):
        result = F.avg_pool2d(planes, size, stride=1, padding=size // 2, count_include_pad=False)
        yield f"box_{size}", result.reshape_as(x)
    yield "trail_25pct", torch.cat((x[:, :, :1], torch.lerp(x[:, :, 1:], x[:, :, :-1], 0.25)), dim=2)


def measure(x, target, perceptual):
    values = {k: float(v) for k, v in image_terms(x, target).items()}
    values["perceptual"] = float(perceptual(x, target))
    values["objective"] = decoded_objective(values)
    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Nonfinite score")
    return values


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    study = args.root / "artifacts/hand-detail"
    records, train, valid = load_curated(args.root, study / "curation.json")
    baseline = torch.load(study / "training-latent/baseline-outputs.pt", weights_only=True, map_location="cpu")
    check = json.loads((study / "served-selection-metric-audit.json").read_text())
    assert check["passed"] and check["curation_sha256"] == digest(study / "curation.json")
    device = torch.device("cuda", 0)
    decoder, perceptual = FrozenHandDecoder(args.root, device), FrozenPerceptual(args.root, device)
    rows, summary = [], []
    for index in train + valid:
        record = records[index]
        sources = {"teacher_self": record["teacher"]["video"], "control": baseline[index]["video"]}
        if index in valid:
            for arm in ("control", "latent", "decoded"):
                path = study / f"validation-{arm}/sample-{index}-r0.pt"
                receipt = next(row for row in check["rows"] if row["index"] == index and row["arm"] == arm)
                assert digest(path) == receipt["sample_sha256"]
                sources[arm] = torch.load(path, weights_only=True, map_location="cpu")["video"]
        for window in record["windows"]:
            target = decoder(sources["teacher_self"], window)
            for arm, source in sources.items():
                x = target if arm == "teacher_self" else decoder(source, window)
                scores = {name: measure(value, target, perceptual) for name, value in variants(x)}
                if arm == "teacher_self":
                    assert scores["original"]["objective"] == 0
                    assert all(m["objective"] > 0 for name, m in scores.items() if name != "original")
                rows.append(dict(index=index, split=record["split"], arm=arm, window=window, scores=scores))
        if index in valid:
            for receipt in (r for r in check["rows"] if r["index"] == index):
                group = [r for r in rows if r["arm"] == receipt["arm"] and r["index"] == index]
                assert len(group) <= 4
                for term, expected in receipt["measured"]["decoded"].items():
                    actual = mean(r["scores"]["original"][term] for r in group)
                    assert abs(actual - expected) <= 1e-5, (index, receipt["arm"], term, actual, expected)
        print(f"Checked scene {index}", flush=True)
    for split, arm in sorted({(row["split"], row["arm"]) for row in rows}):
        group = [r for r in rows if (r["split"], r["arm"]) == (split, arm)]
        ids = sorted({r["index"] for r in group})
        for variant in group[0]["scores"]:
            deltas = [row["scores"][variant]["objective"] - row["scores"]["original"]["objective"] for row in group]
            scene_deltas = [mean(d for d, row in zip(deltas, group) if row["index"] == i) for i in ids]
            summary.append(
                dict(
                    split=split,
                    arm=arm,
                    variant=variant,
                    windows=len(group),
                    windows_scored_better=sum(d < 0 for d in deltas),
                    equal_scene_mean_change=mean(scene_deltas),
                    scene_changes=dict(zip(ids, scene_deltas)),
                )
            )
    report = dict(
        curation_sha256=check["curation_sha256"],
        scope="Post hoc sensitivity of the decoded term. Negative changes favor degradation. "
        "Training uses the unchanged student's baseline. Validation uses real served latents. "
        "Teacher self-comparison is the aligned control. These probes do not establish the cause of ghosting.",
        perturbations="3x3 or 7x7 spatial mean excluding padding, or 25% previous frame with the first frame unchanged.",
        summary=summary,
        rows=rows,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
