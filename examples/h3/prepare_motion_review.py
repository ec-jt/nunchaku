"""Make the explicit review manifest after experiment audits have completed."""

import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    artifacts = a.root / "artifacts"
    study = artifacts / "motion-ghosting"
    summary = json.loads((study / "serving-audit.json").read_text())
    summary.update(json.loads((study / "combined-audit.json").read_text()))
    groups = []

    def clip(label, source, note):
        assert source.is_file(), source
        return dict(label=label, source=str(source), note=note)

    for index, title in [(3, "Violin and moving fingers"), (4, "Pocket watch and moving hands")]:
        position = (index - 3) * 3
        clips = []
        for arm, label in [
            ("control-opening", "Current FP4 / VC8"),
            ("fp8-both-outputs", "FP8 attention + MLP outputs / VC8"),
            ("fp8-sensitive", "FP8 QKV + attention/MLP outputs / VC8"),
            ("bf16-both-outputs", "BF16 attention + MLP outputs / VC8"),
            ("fp8-qkv", "FP8 QKV / VC8"),
            ("bf16-attn-output", "BF16 attention outputs only"),
            ("bf16-mlp-output", "BF16 MLP outputs only"),
            ("packets-bf16", "FP4 + lossless peer packets"),
        ]:
            seconds = summary[arm]["warm_median_mp4"]
            clips.append(
                clip(
                    label,
                    study / arm / f"pipeline-{position}.mp4",
                    f"Eight VC evaluations; complete warm MP4 median {seconds:.3f} s. Same prompt and seed; pose may differ.",
                )
            )
        clips.append(
            clip(
                "Current latent + FP16 decoder",
                study / f"fixed-latent-fp16-p{index}/video.mp4",
                "Decoder-only isolation. Same current FP4 latent; software encoding.",
            )
        )
        for arm, label in [
            ("capacity-fp4", "Matched FP4 denoiser control"),
            ("capacity-bf16", "Matched BF16 denoiser control"),
            ("capacity-original", "Original FP4 calibration control"),
            ("capacity-bf16-qkv", "BF16 QKV, FP4 remaining projections"),
            ("capacity-bf16-attention", "BF16 attention projections, FP4 MLP"),
        ]:
            clips.append(
                clip(
                    label,
                    study / arm / f"decoded-{index}/video.mp4",
                    "Quality control: eight VC evaluations, four-head calls, lossless layer placement and FP16 decoder. Not serving latency.",
                )
            )
        for last in (1, 2):
            clips.append(
                clip(
                    f"FP4 prefix + last {last} BF16 evaluations",
                    study / f"late-control/last-{last}-bf16/decoded-{index}/video.mp4",
                    "Exactly eight VC evaluations in total. Saved FP4 prefix; matched FP16 decoder. Not extra refinement.",
                )
            )
        clips.append(
            clip(
                "Native BF16 PDD8",
                artifacts / f"bf16-quality/native-pdd8/decoded-{index}/video.mp4",
                "Prior native implementation: BF16, PDD8, native attention. Different implementation from matched VC control.",
            )
        )
        clips.append(
            clip(
                "Native BF16 full 50 steps",
                artifacts / f"native-arithmetic/native50-b/decoded-{index}/video.mp4",
                "Prior full native H3 with no PDD; 50 evaluations. Same text and noise; separate quality reference, not serving configuration.",
            )
        )
        groups.append(
            dict(
                title=title,
                note="Compare moving contours across several frames. Changed framing, reduced motion, blur and pixel similarity do not establish a ghosting fix.",
                clips=clips,
            )
        )
    for index, title in enumerate(("Footwork", "Speech and hand gesture", "Guitar picking", "Ball impacts")):
        clips = []
        for arm, label in [
            ("broader-current", "Current FP4 / VC8"),
            ("broader-fp8-outputs", "FP8 output projections / VC8"),
            ("broader-fp8-sensitive", "FP8 QKV + output projections / VC8"),
        ]:
            clips.append(
                clip(
                    label,
                    study / arm / f"pipeline-{index*2}.mp4",
                    "Fresh broader prompt; same seed, eight VC evaluations, full resolution, stereo. Two renders per prompt.",
                )
            )
        clips.append(
            clip(
                "BF16 output projections / quality control",
                study / f"broader-bf16-capacity-{'a' if index < 2 else 'b'}/decoded-{index}/video.mp4",
                "Eight VC evaluations; lossless layer placement and FP16 decoder. Serving failed on the third prompt; this is a quality-only recovery, not a matched serving latency.",
            )
        )
        groups.append(
            dict(
                title=title,
                note="Broader motion/quality comparison; these prompts were excluded from calibration.",
                clips=clips,
            )
        )
    for count in (1, 2):
        groups.append(
            dict(
                title=f"Preserved reference routes: {count} image(s)",
                note="Prior full reference acceptance clips, not rerun for this study. The new T2VA projection overlay is rejected on these separate model routes.",
                clips=[
                    clip(
                        "Dedicated Ref2VA / 50 steps",
                        artifacts / f"fusion-acceptance/dedicated-reference/refs-{count}.mp4",
                        "Separate released INT8 convrot checkpoint; native 50-step schedule.",
                    ),
                    clip(
                        "VDN Ref2VA-like / 8 steps",
                        artifacts / f"fusion-acceptance/vdn-reference-v5/refs-{count}.mp4",
                        "Separate released BF16 DMD checkpoint; eight evaluations.",
                    ),
                ],
            )
        )
    spec = dict(
        summary=[
            "Motion ghosting investigation: current FP4, precision controls and native model references. All new T2VA experiments keep VC for all eight evaluations, 1344×768, 124 frames and stereo audio.",
            "Use 0.25× speed, frame stepping and zoom. Select any control on either side. Timing is warm text-to-MP4 across eight RTX 5090s; loading and evidence serialization are excluded.",
            "Projection experiments are explicit mixed-precision candidates. No pure-FP4 ghosting repair or BF16-quality parity is claimed. Review the report for measured findings and limitations.",
        ],
        timings=[dict(label=arm, seconds=row["warm_median_mp4"]) for arm, row in summary.items()],
        groups=groups,
    )
    a.output.write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main()
