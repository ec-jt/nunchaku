"""Prepare just the new hand-detail arms, with an optional unchanged comparison."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--validation-output", type=Path)
    a = p.parse_args()
    study = a.root / "artifacts/hand-detail"
    selections = {
        arm: json.loads((study / f"training-{arm}/selection.json").read_text()) for arm in ("latent", "decoded")
    }
    names = {3: "Violin bow and fingers", 2: "Guitar fingers", 1: "Face and speech", 4: "Watch and speech"}
    groups = []
    for base in (1000, 2000):
        suffix = "" if base == 1000 else "-secondary"
        for index in (3, 2, 1, 4):
            paths = [
                (study / "control-opening") if base == 1000 else a.root / "artifacts/student-quality/serving-smd-seed2",
                study / f"hand-latent{suffix}",
                study / f"hand-decoded{suffix}",
            ]
            labels = [
                "Unchanged checkpoint",
                f"Latent control · update {selections['latent']['best_trained_iteration']}",
                f"Detail + motion loss · update {selections['decoded']['best_trained_iteration']}",
            ]
            clips = []
            prompt = None
            for path, label in zip(paths, labels):
                rows = [json.loads(p.read_text()) for p in path.glob("pipeline-*.json")]
                row = min((r for r in rows if r["seed"] == base + index), key=lambda r: r["repeat"])
                prompt = row["prompt"]
                clips.append(
                    dict(
                        source=str(path / f"pipeline-{row['repeat']}.mp4"),
                        label=label,
                        note="Eight generation steps; native FP4; VC throughout.",
                    )
                )
            groups.append(
                dict(
                    title=f"{names[index]} · seed {base + index}",
                    prompt=prompt,
                    note="Compare the new training arms. The unchanged checkpoint is available in either dropdown.",
                    default_choices=[1, 2],
                    clips=clips,
                )
            )
    spec = dict(
        title="New hand-detail training outputs",
        summary=[
            "Left: latent-supervision control. Right: decoded detail and motion supervision. Both use native FP4, VC throughout and eight generation steps.",
            "Matched prompts and seeds. Compare moving-finger contours and hand/object continuity using playback, slow motion and adjacent frames. Different trajectories may change pose or framing.",
        ],
        groups=groups,
    )
    a.output.write_text(json.dumps(spec, indent=2) + "\n")
    if a.validation_output:
        curation = json.loads((study / "curation.json").read_text())
        validation_groups = []
        for index in range(8, 12):
            teacher = next(row for row in curation["candidates"] if row["index"] == index)
            clips = [
                dict(source=str(study / teacher["preview"]), label="Native50 teacher", note="50 generation steps.")
            ]
            for arm, label in (
                ("control", "Unchanged SMD8"),
                ("latent", "Latent control"),
                ("decoded", "Detail + motion"),
            ):
                path = study / f"validation-{arm}"
                rows = [json.loads(p.read_text()) for p in path.glob("pipeline-*.json")]
                row = next(r for r in rows if r["seed"] == 6100 + index)
                clips.append(
                    dict(
                        source=str(path / f"pipeline-{row['repeat']}.mp4"),
                        label=label,
                        note="Eight steps, native FP4 and VC8.",
                    )
                )
            validation_groups.append(
                dict(
                    title=f"Held-out candidate {index} · seed {6100 + index}",
                    prompt=row["prompt"],
                    note=(
                        "Accepted validation label. "
                        if teacher["accepted"]
                        else "Rejected teacher; qualitative diagnostic only. "
                    )
                    + teacher["observations"],
                    default_choices=[0, 3],
                    clips=clips,
                )
            )
        a.validation_output.write_text(
            json.dumps(
                dict(
                    title="Held-out hand-detail comparisons",
                    summary=[
                        "Native50 teacher beside the new eight-step decoded-loss export. Other controls are available in the dropdowns.",
                        "These scenes receive no training gradients. Accepted validation regions contribute to checkpoint selection; this is not a separate blind test set.",
                    ],
                    groups=validation_groups,
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
