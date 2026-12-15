"""Create a local review of the matched 8-step baseline and motion-trained checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import motion_study


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    folder = motion_study.path(a.root)
    energy = folder.name == "motion-energy"
    if energy:
        prior = read(folder.parent / "motion-aligned/review/manifest.json")
    previous = folder.parent / "hand-detail"
    audit = read(folder / "serving-audit.json")
    step = audit["selection"]["best_trained_iteration"]
    cases = {}
    for r in audit["rows"]:
        q = r["request"]
        if q["repeat"] != 0:
            continue
        j = r["position"]
        video = folder / f"serving/pipeline-{j}.mp4"
        meta = read(video.with_suffix(".json"))
        assert meta["seed"] == q["seed"] and hashlib.sha256(video.read_bytes()).hexdigest() == r["sha256"]["mp4"]
        cases[(q["seed"], q["arm"])] = (video, meta["prompt"])
    # (frame, x, y) in the original 1344 x 768 student frame.
    locations = {
        1002: (95, 1180, 457),
        1003: (74, 1010, 490),
        1004: (51, 890, 590),
        1001: (78, 658, 445),
        2003: (73, 806, 453),
        2002: (72, 950, 388),
        2004: (51, 730, 427),
        2001: (79, 659, 431),
        6108: (26, 322, 314),
        6109: (25, 762, 235),
        6110: (42, 489, 492),
    }
    groups = []
    for seed in (1002, 1003, 1004, 1001, 2002, 2003, 2004, 2001, 6108, 6109, 6110):
        is_valid = seed >= 6000
        base = read(previous / ("validation-review" if is_valid else "review") / "manifest.json")
        (ref,) = [g for g in base["groups"] if g["title"].endswith(str(seed))]
        teacher = ref["clips"][0 if is_valid else -1]
        assert hashlib.sha256(Path(teacher["source"]).read_bytes()).hexdigest() == teacher["sha256"]
        trained, prompt = cases[(seed, "motion")]
        if is_valid:
            original = folder / f"baseline/pipeline-{seed-6103}.mp4"
            meta = read(original.with_suffix(".json"))
            assert meta["seed"] == seed
            before = meta["prompt"]
        else:
            original, before = cases[(seed, "control")]
        assert before == prompt == ref["prompt"]
        clips = [
            dict(source=str(original), label="Current FP4", note="Unchanged SMD8 with VC throughout."),
            dict(
                source=str(trained),
                label=f"Motion energy · update {step}" if energy else f"Motion training · update {step}",
                note="Step eight uses trained factors in the final eight blocks.",
            ),
            dict(
                source=teacher["source"],
                label="Native BF16 · 50 steps",
                note="Same seed and prompt. Hand position and timing can differ.",
            ),
        ]
        if energy:
            (old,) = [g for g in prior["groups"] if g["title"] == ref["title"]]
            assert old["prompt"] == prompt
            anchored = old["clips"][1]
            assert hashlib.sha256(Path(anchored["source"]).read_bytes()).hexdigest() == anchored["sha256"]
            clips.append(
                dict(
                    source=anchored["source"],
                    label="First run · fixed edge positions",
                    note="The first loss penalized clean restorations. This checkpoint was rejected.",
                )
            )
        note = ref["note"] if not is_valid else "Checkpoint-selection scene. Outside the timed benchmark."
        groups.append(dict(title=ref["title"], note=note, prompt=prompt, clips=clips, default_choices=[0, 1]))
        if seed in locations:
            frame, x, y = locations[seed]
            groups[-1]["focus"] = dict(frame=frame, x=x, y=y)
    spec = dict(
        title=(
            "Moving hands · current and motion energy FP4"
            if energy
            else "Moving hands · current and motion-trained FP4"
        ),
        groups=groups,
        summary=[
            "Both sides use eight denoising steps with VC attention. The native 50-step output is in either menu.",
            "Look for merged fingertips and trails at ¼ speed. The last three clips were used to select a checkpoint.",
            "Warm medians include prompt encoding, denoising, decoding, stereo audio and MP4 export.",
        ],
        timings=[
            dict(label=label, seconds=audit["timing"][arm]["median"])
            for arm, label in [
                ("control", "Current FP4"),
                ("motion", f"Motion energy update {step}" if energy else f"Motion update {step}"),
            ]
        ],
    )
    (folder / "review-spec.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main()
