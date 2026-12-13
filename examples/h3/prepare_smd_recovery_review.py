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
    a = p.parse_args()
    if bool(a.candidate_primary) != bool(a.candidate_secondary):
        p.error("Candidate review requires both seed sets")
    study, previous = a.root / "artifacts/smd-qat", a.root / "artifacts/student-quality"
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
                        "Recovered SMD8 FP4 + VC · INT8 packets",
                        "Native50-supervised training candidate; same inference rank, eight steps and serving layout.",
                    )
                )
            groups.append(
                dict(
                    title=f"{titles[index]} · seed {seed}",
                    prompt=metadata["prompt"],
                    note="The two packet arms change only transfer precision. Different trajectories can change pose and framing; inspect motion, not just one still.",
                    clips=clips,
                )
            )
    timings = []
    audit = study / "transport-audit.json"
    if audit.exists():
        timings = [
            dict(label=name, seconds=row["warm_median_mp4"])
            for name, row in json.loads(audit.read_text())["arms"].items()
        ]
    spec = dict(
        title="SMD8 transport and quality recovery",
        summary=[
            "Matched 1344×768, 124-frame stereo clips on eight RTX 5090s. SMD and serving arms retain exactly eight evaluations; native50 is a quality reference.",
            "INT8 and lossless packet arms use the same SP7 schedule, checkpoint, VC attention, decoder and export. Primary controls have fresh opening/closing repeats; secondary INT8 uses the verified previous control.",
            (
                "Recovery training and final acceptance are pending."
                if not a.candidate_primary
                else "Recovery is a small-data native50 trajectory experiment. Training loss is not proof of native quality; compare held-out motion, hands, faces and audio here."
            ),
            "Native controls use stock decoders, while served arms share the FP4 decoder. Audio tracks are provided for listening; automatic diagnostics do not establish perceptual or lip-sync acceptance.",
        ],
        groups=groups,
        timings=timings,
    )
    a.output.write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main()
