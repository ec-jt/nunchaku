"""A second, independent local diagnostic on guitar seed 2002, decoded MP4."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import median

# Centers picked on current FP4 before inspecting the candidate, relative to
# the existing hand crop at (806, 198). Includes onset, shift and settling.
CENTERS = (60, 80, 131, 199, 161, 171)
W, H = 236, 216


def valley(profile, center, span):
    c = min(range(center - 12, center + 13), key=lambda i: (profile[i], abs(i - center)))
    flanks = [median(profile[c + d * span + j] for j in range(-2, 3)) for d in (-1, 1)]
    depth = min(flanks) - profile[c]
    if depth < 5 or abs(c - center) == 12:
        return None
    # Width at half the depth of this shadow. Smaller means a more
    # localized shadow, which can also happen when the fingers fuse.
    left = next((i for i in range(1, span + 1) if profile[c - i] >= profile[c] + depth / 2), None)
    right = next((i for i in range(1, span + 1) if profile[c + i] >= profile[c] + depth / 2), None)
    if not left or not right:
        return None
    return dict(x=806 + c, depth=depth, width=left + right)


def measure(path):
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-vf",
            f"trim=start_frame=70:end_frame=76,crop={W}:{H}:806:198,setpts=PTS-STARTPTS",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    assert len(raw) == 3 * W * H * len(CENTERS)

    def luma(t, x, y):
        j = 3 * ((t * H + y) * W + x)
        return (54 * raw[j] + 183 * raw[j + 1] + 19 * raw[j + 2]) // 256

    rows = {}
    for t, c in enumerate(CENTERS):
        for y in range(142, 162):
            profile = [median(luma(t, x, u) for u in range(y - 2, y + 3)) for x in range(W)]
            for span in (15, 20):
                rows[t, y, span] = valley(profile, c, span)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("control", "early", "late", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--rollout", type=Path)
    a = parser.parse_args()
    paths = dict(control=a.control, early=a.early, late=a.late)
    if a.policy:
        paths["policy"] = a.policy
    if a.rollout:
        paths["rollout"] = a.rollout
    scores = {k: measure(v) for k, v in paths.items()}
    rows = []
    for t, c in enumerate(CENTERS):
        for span in (15, 20):
            data = {k: [v[t, y, span] for y in range(142, 162)] for k, v in scores.items()}
            common = [j for j in range(20) if all(v[j] for v in data.values())]

            def summary(v):
                if not common:
                    return None
                return {k: median(v[j][k] for j in common) for k in ("x", "depth", "width")}

            rows.append(
                dict(
                    frame=t + 70,
                    center=c + 806,
                    span=span,
                    common_rows=len(common),
                    found={k: sum(r is not None for r in v) for k, v in data.items()},
                    medians={k: summary(v) for k, v in data.items()},
                )
            )
    report = dict(
        seed=2002,
        scope="Guitar finger seam at y=340–359. Five-row median luma. Local minimum near a control annotation, depth below dimmer flank in 8-bit luma units, width at half depth in pixels. Compare paired rows and report missing detections. Lighting, pose or a new artifact can also change the shadow. No automatic anatomical ranking.",
        sha256={k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in paths.items()},
        rows=rows,
    )
    a.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
