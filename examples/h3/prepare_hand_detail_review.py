"""Prepare just the new hand-detail arms, with an optional unchanged comparison."""

import argparse
import json
from pathlib import Path

import torch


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
    focus = {
        3: "Inspect the hand on the violin neck at frames 70–81 and the bow hand around 2 and 5 seconds.",
        2: "Check the chord change at frames 88–99 for seed 1002 and frames 70–81 for seed 2002.",
        1: "Compare expression, mouth movement and the last word of the spoken line.",
        4: "Check the fingers lifting the watch at frames 48–59, before the close-up.",
    }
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
                if prompt is not None and row["prompt"] != prompt:
                    raise ValueError(f"Unmatched prompt for seed {base + index} in {path}")
                prompt = row["prompt"]
                clips.append(
                    dict(
                        source=str(path / f"pipeline-{row['repeat']}.mp4"),
                        label=label,
                        note="Eight generation steps; native FP4; VC throughout.",
                    )
                )
            half = "a" if index < 3 else "b"
            native = (
                a.root / f"artifacts/native-arithmetic/native50-{half}"
                if base == 1000
                else a.root / f"artifacts/student-quality/native50-seed2-{half}"
            )
            teacher = torch.load(native / f"latents/sample-{index}.pt", weights_only=True, map_location="cpu")
            if (teacher["prompt"], teacher["seed"], teacher["steps"], teacher["executed_steps"]) != (
                prompt,
                base + index,
                50,
                50,
            ):
                raise ValueError(f"Unmatched native50 control for seed {base + index}")
            clips.append(
                dict(
                    source=str(native / f"decoded-{index}/video.mp4"),
                    label="Native BF16 · 50 steps",
                    note="Original full-model comparison with the same prompt and seed.",
                )
            )
            groups.append(
                dict(
                    title=f"{names[index]} · seed {base + index}",
                    prompt=prompt,
                    note=focus[index],
                    default_choices=[1, 2],
                    clips=clips,
                )
            )
    spec = dict(
        title="Moving fingers · two new training runs",
        summary=[
            "The two new runs use eight generation steps, native FP4 and VC throughout. Update numbers refer to training.",
            "Choose the unchanged checkpoint or native 50-step model in either menu. Prompts and seeds match, but poses and timing can differ. Use ¼ speed or step through adjacent frames.",
        ],
        groups=groups,
    )
    a.output.write_text(json.dumps(spec, indent=2) + "\n")
    if a.validation_output:
        curation = json.loads((study / "curation.json").read_text())
        validation_groups = []
        for index in range(8, 12):
            teacher = next(row for row in curation["candidates"] if row["index"] == index)
            metadata = json.loads((study / teacher["sample"]).with_suffix(".json").read_text())
            if (metadata["seed"], metadata["executed_steps"]) != (6100 + index, 50):
                raise ValueError(f"Unmatched native50 validation sample at candidate {index}")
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
                if row["prompt"] != metadata["prompt"]:
                    raise ValueError(f"Unmatched validation prompt at candidate {index}")
                clips.append(
                    dict(
                        source=str(path / f"pipeline-{row['repeat']}.mp4"),
                        label=label,
                        note="Eight steps, native FP4 and VC8.",
                    )
                )
            validation_groups.append(
                dict(
                    title=f"{('Ukulele', 'Marbles', 'Buttons', 'Open hand')[index - 8]} · seed {6100 + index}",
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
