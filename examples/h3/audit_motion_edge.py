"""Descriptive local finger edge width on one guitar shift. Uses decoded MP4 luma."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

# Hand-annotated rising edge on the left of the finger, frames 95 through 99.
CENTERS = (1136, 1210, 1238, 1242, 1246)
X, Y, W, H = 1104, 376, 238, 188


def profile(path):
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vf",
            f"trim=start_frame=95:end_frame=100,crop={W}:{H}:{X}:{Y},setpts=PTS-STARTPTS",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    assert len(data) == W * H * 5 * 3

    def luma(t, u, v):
        j = ((t * H + v) * W + u) * 3
        return (54 * data[j] + 183 * data[j + 1] + 19 * data[j + 2]) // 256

    return [
        [[median(luma(t, u, v) for v in range(r - 3, r + 4)) for u in range(W)] for r in range(60, 91)]
        for t in range(5)
    ]


def width(p, c, low, high):
    def cross(q):
        a = [
            j + (q - p[j]) / (p[j + 1] - p[j])
            for j in range(max(0, c - 36), min(len(p) - 1, c + 36))
            if p[j] <= q < p[j + 1]
        ]
        return min(a, key=lambda x: abs(x - c)) if a else None

    left, right = cross(low), cross(high)
    if left is not None and right is not None and left < right:
        return right - left
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("control", "anchored", "energy", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--early", type=Path, help="Optional fourth clip from the steps 4–7 intervention")
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--rollout", type=Path)
    parser.add_argument("--joint", type=Path)
    parser.add_argument("--readout", type=Path)
    a = parser.parse_args()
    clips = dict(control=a.control, anchored=a.anchored, energy=a.energy)
    if a.early:
        clips["early"] = a.early
    if a.policy:
        clips["policy"] = a.policy
    if a.rollout:
        clips["rollout"] = a.rollout
    if a.joint:
        clips["joint"] = a.joint
    if a.readout:
        clips["readout"] = a.readout
    profiles = [profile(f) for f in clips.values()]
    rows = []
    for t, c in enumerate(CENTERS):
        for low, high in [(50, 105), (60, 100)]:
            widths = [[width(s[t][r], c - X, low, high) for s in profiles] for r in range(31)]
            good = [row for row in widths if all(row)]
            assert good
            rows.append(
                dict(
                    frame=t + 95,
                    x=c,
                    levels=[low, high],
                    common_rows=len(good),
                    median_pixels=dict(zip(clips, map(median, zip(*good)))),
                )
            )
    report = dict(
        seed=1002,
        scope="Exploratory after reviewing the clips. Left edge of moving finger, rows 436 to 466. Seven-row median, nearest rising crossings, common valid rows only. Crossings are sensitive to the chosen search center, contrast, string and fret position. No anatomy, ghost count or perceptual score.",
        sha256={k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in clips.items()},
        rows=rows,
    )
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
