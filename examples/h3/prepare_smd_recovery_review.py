"""Compare native controls, matched packets and optional trained SMD8 candidates."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--candidate-primary")
    p.add_argument("--candidate-secondary")
    p.add_argument("--include-references", action="store_true")
    p.add_argument("--training", type=Path)
    p.add_argument("--final-primary")
    p.add_argument("--final-secondary")
    a = p.parse_args()
    if bool(a.candidate_primary) != bool(a.candidate_secondary):
        p.error("Candidate review requires both seed sets")
    if bool(a.final_primary) != bool(a.final_secondary) or (a.final_primary and not a.candidate_primary):
        p.error("Final-checkpoint review requires both seed sets and the selected candidate")
    study, previous = a.root / "artifacts/smd-qat", a.root / "artifacts/student-quality"
    recovery_note = "Recovery training and final acceptance are pending."
    checkpoint_note = ""
    if a.candidate_primary:
        training = a.training or study / "training-int8"
        selected = json.loads((training / "selected-trained.json").read_text())
        selection = json.loads((training / "selection.json").read_text())
        metadata = json.loads((Path(selected["path"]) / "manifest.json").read_text())["recovery"]
        checkpoint_note = (
            f"Update {metadata['completed_iterations']}; chosen using the two separate validation scenes. "
        )
        recovery_note = (
            f"Trained candidate: update {metadata['completed_iterations']}. Validation velocity loss "
            f"{selected['validation_mean']:.5f}, versus {selection['baseline']:.5f} unchanged. "
            "This is a small-data native50 trajectory experiment; compare held-out motion, hands, faces and audio to assess quality."
        )
    groups = []

    def clip(path, label, note):
        if not path.is_file():
            raise FileNotFoundError(path)
        return dict(source=str(path), label=label, note=note)

    def served(folder, seed, label, note):
        rows = [json.loads(path.read_text()) for path in folder.glob("pipeline-*.json")]
        number = min(row["repeat"] for row in rows if row["seed"] == seed)
        return clip(folder / f"pipeline-{number}.mp4", label, note)

    titles = {1: "Face and speech", 2: "Guitar fingers", 3: "Violin bow and hands", 4: "Watch and speech"}
    for base in (1000, 2000):
        for index in (3, 2, 1, 4):
            seed, half = base + index, "a" if index < 3 else "b"
            native = (
                a.root / f"artifacts/native-arithmetic/native50-{half}"
                if base == 1000
                else previous / f"native50-seed2-{half}"
            )
            int8 = study / "int8-opening" if base == 1000 else previous / "serving-smd-seed2"
            lossless = study / ("lossless-primary" if base == 1000 else "lossless-secondary")
            metadata = json.loads((previous / f"smd8-modular/latents/sample-{index}-seed-{seed}.json").read_text())
            clips = [
                served(
                    int8,
                    seed,
                    "SMD8 FP4 + VC · INT8 packets",
                    "Original serving checkpoint; SP7, FP4 decoder, NVENC and stereo audio.",
                ),
                served(
                    lossless,
                    seed,
                    "SMD8 FP4 + VC · lossless packets",
                    "Identical SP7 serving configuration; only QKV and return packet precision changes.",
                ),
                clip(
                    native / f"decoded-{index}/video.mp4",
                    "Native BF16 · 50 steps",
                    "Unadapted teacher; common cached text conditioning and stock FP16/FP32 decoders.",
                ),
                clip(
                    previous / f"smd8-modular/decoded-{index}-seed-{seed}/video.mp4",
                    "Native BF16 SMD · 8 steps",
                    "Released native SMD student; stock FP16/FP32 decoders.",
                ),
            ]
            candidate = a.candidate_primary if base == 1000 else a.candidate_secondary
            if candidate:
                clips.append(
                    served(
                        study / candidate,
                        seed,
                        "SMD8 FP4 + VC · recovery candidate",
                        checkpoint_note + "Native50 supervision; same inference rank, eight steps and serving layout.",
                    )
                )
            final = a.final_primary if base == 1000 else a.final_secondary
            if final:
                clips.append(
                    served(
                        study / final,
                        seed,
                        "SMD8 FP4 + VC · final update 32",
                        "Final training checkpoint; included because validation velocity loss is not a perceptual quality ranking.",
                    )
                )
            groups.append(
                dict(
                    title=f"{titles[index]} · seed {seed}",
                    prompt=metadata["prompt"],
                    note="The two packet arms change only transfer precision. Different trajectories can change pose and framing; inspect motion, not just one still.",
                    default_choices=[0, 4 if candidate else 1],
                    clips=clips,
                )
            )
    if a.include_references:
        for count in (1, 2):
            fixture = json.loads(
                (a.root / f"artifacts/fusion-acceptance/reference-fixtures/refs-{count}.json").read_text()
            )
            groups.append(
                dict(
                    title=f"Reference acceptance · {count} image{'s' if count > 1 else ''} · seed 821",
                    note="Fresh preservation checks. Separate eight-step reference models and capacity layouts; these do not use the T2VA recovery weights or its timed serving preset.",
                    prompt=fixture["prompt"],
                    references=[
                        dict(source=item["path"], label=f"Picture {i+1}", sha256=item["sha256"])
                        for i, item in enumerate(fixture["inputs"])
                    ],
                    clips=[
                        clip(
                            study / f"smd8-ref2va/decoded-{count}/video.mp4",
                            "Dedicated Ref2VA · native BF16 SMD8",
                            "Separate Ref2VA base and released dedicated SMD adapter.",
                        ),
                        clip(
                            study / f"vdn-ref2va-like/refs-{count}.mp4",
                            "FL2VA Ref2VA-like · VDN DMD8",
                            "Existing released VDN route with its own attention and sampler.",
                        ),
                    ],
                )
            )
    timings = []
    audit = study / "transport-audit.json"
    if audit.exists():
        timings = [
            dict(label=name, seconds=row["warm_median_mp4"])
            for name, row in json.loads(audit.read_text())["arms"].items()
        ]
    if a.candidate_primary:
        for filename in (
            "recovery-serving-audit.json",
            "recovery-secondary-audit.json",
            "recovery-final32-serving-audit.json",
            "recovery-final32-secondary-audit.json",
        ):
            audit = study / filename
            if audit.is_file():
                timings.extend(
                    dict(label=name, seconds=row["warm_median_mp4"])
                    for name, row in json.loads(audit.read_text()).items()
                )
    spec = dict(
        title="SMD8 transport and quality recovery",
        summary=[
            "Matched 1344×768, 124-frame stereo clips on eight RTX 5090s. SMD and serving arms retain exactly eight evaluations; native50 is a quality reference.",
            "INT8 and lossless packet arms use the same SP7 schedule, checkpoint, VC attention, decoder and export. Primary controls have fresh opening/closing repeats; secondary INT8 uses the verified previous control.",
            recovery_note,
            "Native controls use stock decoders, while served arms share the FP4 decoder. Audio tracks are provided for listening; automatic diagnostics do not establish perceptual or lip-sync acceptance.",
        ],
        groups=groups,
        timings=timings,
    )
    a.output.write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main()
