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
    policy = folder.name == "on-policy"
    ste = folder.name == "ste-rollout"
    pose = folder.name == "pose-qat"
    rollout = ste or folder.name == "rollout-loss"
    geometry = pose or policy or rollout or folder.name == "early-geometry"
    if energy or geometry:
        prior_run = "motion-energy" if geometry else "motion-aligned"
        if policy:
            prior_run = "early-geometry"
        if rollout:
            prior_run = "rollout-loss" if ste else "on-policy"
        if pose:
            prior_run = "ste-rollout"
        prior = read(folder.parent / prior_run / "review/manifest.json")
    previous = folder.parent / "hand-detail"
    audit = read(folder / "serving-audit.json")
    step = audit["selection"]["best_trained_iteration"]
    name = {"early-geometry": "Early geometry", "motion-energy": "Motion energy"}.get(folder.name, "Motion training")
    if pose:
        name = "Pose-matched QAT"
    if policy:
        name = "On-policy"
    if rollout:
        name = "Final hand loss"
    if ste:
        chosen = audit["selection"]["chosen"]
        step = chosen["update"]
        name = "Multi-step residual" if len(chosen["indices"]) > 1 else "Final-step residual"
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
        1004: (59, 886, 567) if geometry else (51, 890, 590),
        1001: (78, 658, 445),
        2003: (73, 806, 453),
        2002: (72, 950, 388),
        2004: (51, 730, 427),
        2001: (99, 633, 520) if policy or rollout else (79, 659, 431),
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
            offset = 6104 if geometry else 6103
            controls = folder.parent / "early-geometry" if policy or rollout or pose else folder
            original = controls / f"baseline/pipeline-{seed-offset}.mp4"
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
                label=f"{name} · update {step}",
                note=(
                    "Steps 4–7 use a learned video velocity correction."
                    if geometry
                    else "Step eight uses trained factors in the final eight blocks."
                ),
            ),
            dict(
                source=teacher["source"],
                label="Native BF16 · 50 steps",
                note="Same seed and prompt. Hand position and timing can differ.",
            ),
        ]
        if policy:
            clips[1].update(
                label=f"On-policy · round {step}", note="Steps 4–7 use updated video and audio output weights."
            )
        if rollout:
            clips[1]["note"] = "Video corrections in steps 4–7 trained on hand detail after all eight steps."
        if energy or geometry:
            (old,) = [g for g in prior["groups"] if g["title"] == ref["title"]]
            assert old["prompt"] == prompt
            assert old["clips"][3 if pose else 2]["sha256"] == teacher["sha256"]
            anchored = old["clips"][1]
            assert hashlib.sha256(Path(anchored["source"]).read_bytes()).hexdigest() == anchored["sha256"]
            clips.append(
                dict(
                    source=anchored["source"],
                    label="Step eight · motion energy" if geometry else "First run · fixed edge positions",
                    note=(
                        "Previous experiment. Only step eight changed."
                        if geometry
                        else "The first loss penalized clean restorations. This checkpoint was rejected."
                    ),
                )
            )
        if pose:
            clips[1]["note"] = "Step eight uses rank-32 factors trained in the final 16 transformer blocks."
            clips[-1].update(label="Earlier joint fit", note="Small video corrections in steps four through seven.")
        if policy:
            clips[-1].update(
                label="Earlier geometry correction",
                note="Previous experiment with a separate video correction at steps 4–7.",
            )
        if rollout:
            clips[-1].update(
                label="Earlier on-policy fit", note="Previous experiment trained on intermediate velocity targets."
            )
        if ste:
            clips[1]["note"] = "The learned residual changes the last video prediction only. The audio is unchanged."
            clips[-1].update(label="Earlier rollout fit", note="The previous model changed steps four through seven.")
            joint, joint_prompt = cases[seed, "joint"]
            assert prompt == joint_prompt
            clips.insert(
                1,
                dict(
                    source=str(joint),
                    label="FP4 with joint training",
                    note="Steps four through seven use a correction learned through the remaining denoising steps.",
                ),
            )
        note = ref["note"] if not is_valid else "Checkpoint-selection scene. Outside the timed benchmark."
        if geometry and seed == 1004:
            note = "Watch the space above the watch crown in frames 56–63 as the grip changes."
        if (policy or rollout or pose) and seed == 2001:
            note = "Listen to the last word, “bag”, at normal speed. Inspect the lips around frame 99."
        groups.append(dict(title=ref["title"], note=note, prompt=prompt, clips=clips, default_choices=[0, 1]))
        if seed in locations:
            frame, x, y = locations[seed]
            groups[-1]["focus"] = dict(frame=frame, x=x, y=y)
    spec = dict(
        title=f"Moving hands · current FP4 and {name.lower()}",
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
                ("motion", f"{name} update {step}"),
            ]
        ],
    )
    if ste:
        spec["title"] = "Moving hands · training through FP4 and VC"
        spec["timings"].insert(1, dict(label="Joint training", seconds=audit["joint_timing"]["motion"]["median"]))
    if pose:
        spec["blind_pair"] = [0, 1]
        spec["summary"][0] = "Compare both VC8 versions. Each menu also includes native50 and the prior joint fit."
    (folder / "review-spec.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main()
