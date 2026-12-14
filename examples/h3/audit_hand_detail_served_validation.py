"""Recompute checkpoint-selection losses from physical SP7 serving latents."""

import argparse
import json
import math
from pathlib import Path

import torch
from hand_detail_loss import (
    FrozenHandDecoder,
    FrozenPerceptual,
    decoded_objective,
    endpoint_anchor,
    image_terms,
    latent_region_mask,
)
from train_hand_detail import load_curated
from train_smd_recovery import digest


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    study = a.root / "artifacts/hand-detail"
    records, _, valid = load_curated(a.root, study / "curation.json")
    device = torch.device("cuda", 0)
    decoder, perceptual = FrozenHandDecoder(a.root, device), FrozenPerceptual(a.root, device)
    baselines = torch.load(study / "training-latent/baseline-outputs.pt", weights_only=True, map_location="cpu")
    targets, rows = {}, []
    for arm in ("control", "latent", "decoded"):
        folder = study / f"training-{'latent' if arm == 'control' else arm}"
        selection = json.loads((folder / "selection.json").read_text())
        iteration = 0 if arm == "control" else selection["best_trained_iteration"]
        progress = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()]
        expected = next(row for row in progress if row.get("validation_iteration") == iteration)
        config = json.loads((folder / "config.json").read_text())
        measured = []
        for index in valid:
            sample_path = study / f"validation-{arm}/sample-{index}-r0.pt"
            sample = torch.load(sample_path, weights_only=True, map_location="cpu")
            video, audio = sample["video"].to(device), sample["audio"].to(device)
            record = records[index]
            mask = latent_region_mask(record["windows"], device)
            anchors = dict(
                video_anchor=float(endpoint_anchor(video, record["teacher"]["video"].to(device), mask)),
                audio_anchor=float(endpoint_anchor(audio, baselines[index]["audio"].to(device))),
                outside_anchor=float(endpoint_anchor(video, baselines[index]["video"].to(device), 1 - mask)),
            )
            windows = record["windows"]
            positions = torch.linspace(0, len(windows) - 1, min(4, len(windows))).round().long().tolist()
            terms = []
            for position in positions:
                window = windows[position]
                key = (index, json.dumps(window, sort_keys=True))
                if key not in targets:
                    targets[key] = decoder(record["teacher"]["video"], window).cpu()
                target, prediction = targets[key].to(device), decoder(video, window)
                term = dict(image_terms(prediction, target), perceptual=perceptual(prediction, target))
                terms.append({name: float(value) for name, value in term.items()})
            means = {key: sum(row[key] for row in terms) / len(terms) for key in terms[0]}
            score = (
                config["decoded_weight"] * float(decoded_objective(means))
                + 0.25 * anchors["video_anchor"]
                + anchors["audio_anchor"]
                + 0.05 * anchors["outside_anchor"]
            )
            reference = next(row for row in expected["rows"] if row["index"] == index)
            errors = {key: abs(value - reference[key]) for key, value in anchors.items()}
            errors.update({f"decoded_{key}": abs(value - reference["decoded"][key]) for key, value in means.items()})
            errors["score"] = abs(score - reference["score"])
            passed = all(
                math.isfinite(value) and value <= (1e-4 if key == "score" else 1e-5) for key, value in errors.items()
            )
            row = dict(
                arm=arm,
                iteration=iteration,
                index=index,
                sample_sha256=digest(sample_path),
                measured=dict(anchors, decoded=means, score=score),
                expected=reference,
                absolute_errors=errors,
                passed=passed,
            )
            rows.append(row)
            measured.append(score)
            print(json.dumps(dict(arm=arm, index=index, passed=passed, absolute_errors=errors)), flush=True)
            del sample, video, audio
        assert abs(sum(measured) / len(measured) - expected["validation_score"]) <= 1e-4
    passed = all(row["passed"] for row in rows)
    a.output.write_text(
        json.dumps(
            dict(
                passed=passed,
                curation_sha256=digest(study / "curation.json"),
                rows=rows,
                absolute_tolerance=dict(components=1e-5, scene_and_mean_score=1e-4),
                note="Recomputes native loss-decoder metrics from the actual exported FP4/SP7 output. Matching metrics do not prove exact latent identity or perceptual quality.",
            ),
            indent=2,
        )
        + "\n"
    )
    assert passed, "Physical serving outputs do not reproduce the checkpoint-selection metrics"


if __name__ == "__main__":
    main()
