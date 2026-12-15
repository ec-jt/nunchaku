"""Recheck raw media and prior, independently chosen guitar measurements."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from audit_geometry_separation import measure
from audit_motion_edge import CENTERS, X, profile, width
from summarize_ste import digest, read, summarize_media, verify_viewer


def fingers(review):
    manifest = read(review / "manifest.json")

    def inputs(seed):
        (group,) = [g for g in manifest["groups"] if g["title"].endswith(str(seed))]
        return {k: review / c["file"] for k, c in zip(("control", "pose"), group["clips"][:2])}

    clips = inputs(1002)
    profiles = [profile(p) for p in clips.values()]
    crossing = []
    for t, c in enumerate(CENTERS):
        for low, high in ((50, 105), (60, 100)):
            all_rows = [[width(v[t][j], c - X, low, high) for v in profiles] for j in range(31)]
            common = [r for r in all_rows if all(r)]
            crossing.append(
                dict(
                    frame=t + 95,
                    levels=[low, high],
                    common=len(common),
                    pixels=dict(zip(clips, map(median, zip(*common)))),
                )
            )
    seams = {k: measure(p) for k, p in inputs(2002).items()}
    valleys = []
    for t in range(6):
        for span in (15, 20):
            common = [(t, j, span) for j in range(142, 162) if all(v[t, j, span] for v in seams.values())]
            metrics = (
                {
                    name: {k: median(v[key][k] for key in common) for k in ("depth", "width")}
                    for name, v in seams.items()
                }
                if common
                else {}
            )
            valleys.append(dict(frame=t + 70, span=span, common=len(common), medians=metrics))
    return dict(
        edge_1002=crossing,
        seam_2002=valleys,
        scope="Moving edges and shadow widths. Both respond to changes in hand position and lighting.",
    )


def summarize(folder):
    report = read(folder / "serving-audit.json")
    assert not report["issues"] and all(row["all_gen4_x16"] for row in report["pcie"])
    rows = report["rows"]
    assert len(rows) == 51
    assert all(r["applied_indices"] == ([7] if r["request"]["arm"] == "motion" else []) for r in rows)
    valid = [r for r in rows if r["request"]["split"] == "validation"]
    assert len(valid) == 3 and all(all(r["selection_replay_exact"].values()) for r in valid)
    coverage = {}
    for case in sorted(folder.glob("landmarks-*.json")):
        record = read(case)
        s, t = [record[n]["frames"] for n in ("student", "teacher")]
        assert len(s) == len(t) == 124
        coverage[record["index"]] = dict(
            student=sum(map(bool, s)), teacher=sum(map(bool, t)), both=sum(bool(a and b) for a, b in zip(s, t))
        )
    assert len(coverage) == 8
    checks = report["checks"]
    refs = read(folder / "reference-audit.json")
    assert len(refs["rows"]) == 4
    for r in refs["rows"]:
        n = r["reference_count"]
        file = f"decoded-{n}/video.mp4" if r["route"] == "smd8-ref2va" else f"refs-{n}.mp4"
        assert digest(folder / r["route"] / file) == r["fresh_mp4_sha256"]
    return dict(
        landmark_frames=coverage,
        timing=report["timing"],
        repeat_issues=report["issues"],
        media=summarize_media(folder, rows, 51, 8),
        viewer=verify_viewer(folder, rows, 4),
        references=refs,
        video_drift=mean(r["latent_relative_l2"]["video"] for r in checks),
        audio_drift=mean(r["latent_relative_l2"]["audio"] for r in checks),
        raw_psnr=mean(r["raw_psnr_vs_control"] for r in checks),
        guitar=fingers(folder / "review"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", type=Path)
    print(json.dumps(summarize(p.parse_args().study), indent=2, allow_nan=False))
