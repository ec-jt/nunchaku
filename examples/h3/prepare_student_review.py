"""Assemble the matched student review, including independently preserved reference routes."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    study = a.root / "artifacts/student-quality"
    groups = []

    def clip(source, label, note):
        if not source.is_file():
            raise FileNotFoundError(source)
        return dict(source=str(source), label=label, note=note)

    def serving(folder, seed, label):
        rows = [read(path) for path in folder.glob("pipeline-*.json")]
        number = min(row["repeat"] for row in rows if row["seed"] == seed)
        return clip(folder / f"pipeline-{number}.mp4", label, "Complete served clip: FP4 decoder, NVENC, stereo audio.")

    titles = {1: "Face and speech", 2: "Guitar fingers", 3: "Violin and camera motion", 4: "Watch, hands and speech"}
    for base in (1000, 2000):
        for index in (3, 2, 1, 4):
            seed = base + index
            half = "a" if index < 3 else "b"
            native = (
                a.root / f"artifacts/native-arithmetic/native50-{half}"
                if base == 1000
                else study / f"native50-seed2-{half}"
            )
            metadata = read(study / f"smd8-modular/latents/sample-{index}-seed-{seed}.json")
            clips = [
                clip(
                    native / f"decoded-{index}/video.mp4",
                    "Native BF16 · 50 steps",
                    "Uncompressed base, no student adapter; common FP16/FP32 decoders.",
                )
            ]
            for student, label in (("pdd8", "Native BF16 PDD · 8 steps"), ("smd8", "Native BF16 SMD · 8 steps")):
                clips.append(
                    clip(
                        study / f"{student}-modular/decoded-{index}-seed-{seed}/video.mp4",
                        label,
                        "Released native modular student; common initial noise, text and decoders.",
                    )
                )
            if base == 1000:
                for precision, attention, label in (
                    ("bf16", "bf16", "Ported BF16 SMD · dense BF16 attention"),
                    ("bf16", "vc", "BF16 SMD · VC for all 8 steps"),
                    ("fp4", "vc", "SVDQuant FP4 SMD · VC8 · lossless transfers"),
                ):
                    clips.append(
                        clip(
                            study / f"smd-port-{precision}/{attention}/decoded-{index}/video.mp4",
                            label,
                            "Same capacity placement and native residual/QK arithmetic; common FP16/FP32 decoders.",
                        )
                    )
                clips.append(serving(study / "serving-pdd-opening", seed, "Current PDD FP4 + VC8 serving"))
                clips.append(serving(study / "serving-smd", seed, "SMD FP4 + VC8 serving"))
                clips.append(
                    clip(
                        study / f"serving-smd-fp16-decoder-{index}/video.mp4",
                        "Same SMD serving latents · FP16 decoder",
                        "Decoder isolation: identical SMD serving latents, stock FP16 video decoder and x264 export.",
                    )
                )
            else:
                clips.append(serving(study / "serving-smd-seed2", seed, "SMD FP4 + VC8 serving"))
            groups.append(
                dict(
                    title=f"{titles[index]} · seed {seed}",
                    note="Matched prompt and initial video/audio noise. Different students may choose different motion and framing; inspect the full clip before judging detail.",
                    prompt=metadata["prompt"],
                    clips=clips,
                )
            )
    for count in (1, 2):
        fixture = read(a.root / f"artifacts/fusion-acceptance/reference-fixtures/refs-{count}.json")
        groups.append(
            dict(
                title=f"Reference acceptance · {count} image{'s' if count > 1 else ''} · seed 821",
                note="Separate models and conditioning layouts. Both execute eight steps. These reference routes are capacity-sharded acceptance renders, not the timed T2VA FP4 preset.",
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
                        "Existing released VDN route; its own attention architecture and sampler.",
                    ),
                ],
            )
        )
    timings = read(study / "serving-audit.json")
    timings.update(read(study / "serving-seed2-audit.json"))
    spec = dict(
        title="H3 student quality review",
        summary=[
            "Native 50-step base, native BF16 PDD8 and native BF16 SMD8 on four prompts and two seeds. All clips are 1344×768, 124 frames, 24 fps with stereo audio.",
            "BF16 describes the denoiser. The three native arms share cached NVFP4 text conditioning and the same FP16 video / FP32 audio decoders, to isolate student-model and sampling differences.",
            "Primary scenes also isolate the SMD port, VC attention, fresh rank-32 SVDQuant FP4, serving transfers/fusion, and FP4 decoding. Use the selectors, synchronized playback, frame stepping and zoom.",
            "The current PDD8 control reproduces its earlier native output exactly. Neither these examples nor latent/pixel distances establish universal native 50-step quality parity. Reference routes retain separate model identities.",
            "Native SMD improves the inspected violin bow-hand contours, but fast-path SMD still has moving-hand blur and fine-detail errors. It remains an opt-in comparison; no serving default is promoted. Audio has automatic diagnostics, not listening approval.",
            "Latency below includes text encoding, denoising, video/audio decode and MP4 completion on eight RTX 5090s. Startup and evidence serialization are excluded; first full request per prompt is discarded.",
        ],
        timings=[dict(label=name, seconds=result["warm_median_mp4"]) for name, result in timings.items()],
        groups=groups,
    )
    a.output.write_text(json.dumps(spec, indent=2) + "\n")
    print(json.dumps(dict(groups=len(groups), clips=sum(len(group["clips"]) for group in groups))))


if __name__ == "__main__":
    main()
