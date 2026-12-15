"""Measure matched decoded MP4 crops. Edge energy alone cannot distinguish a sharper finger from noise."""

import argparse
import json
import math
from pathlib import Path

import av
import motion_study
import numpy as np

# Same frame intervals as the prior visual inspection, both seeds per hand action.
REGIONS = {
    1003: (70, 920, 405, 210, 160),
    1002: (88, 1104, 376, 238, 188),
    1004: (48, 790, 520, 206, 156),
    2003: (70, 720, 350, 182, 184),
    2002: (70, 806, 198, 236, 216),
    2004: (48, 626, 313, 196, 190),
}


def crop(path, region):
    start, x, y, width, height = region
    with av.open(str(path)) as container:
        frames = []
        for j, frame in enumerate(container.decode(video=0)):
            if j >= start + 12:
                break
            if j >= start:
                frames.append(frame.to_ndarray(format="rgb24")[y : y + height, x : x + width].copy())
    assert len(frames) == 12
    return np.stack(frames).astype("float64")


def energy(frames):
    y = frames @ np.array([0.2126, 0.7152, 0.0722])
    return dict(
        edge=math.sqrt(sum(np.square(np.diff(y, axis=a)).mean() for a in (1, 2))),
        temporal=math.sqrt(np.square(np.diff(y, axis=0)).mean()),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    d = motion_study.path(p.parse_args().root)
    req = json.loads((d / "requests.json").read_text())
    first = {(r["seed"], r["arm"]): d / f"serving/pipeline-{i}.mp4" for i, r in enumerate(req) if r["repeat"] == 0}

    def compare(seed, region, arm):
        x, y = crop(first[seed, "control"], region), crop(first[seed, arm], region)
        control, candidate = energy(x), energy(y)
        return dict(
            seed=seed,
            first_frame=region[0],
            last_frame_inclusive=region[0] + 11,
            xywh=region[1:],
            rgb_mae_255=float(np.abs(y - x).mean()),
            psnr_vs_control=10 * math.log10(255**2 / max(1e-12, np.square(y - x).mean())),
            control=control,
            motion=candidate,
            relative_change={k: candidate[k] / v - 1 for k, v in control.items()},
        )

    report = dict(
        rows=[compare(seed, region, "motion") for seed, region in REGIONS.items()],
        scope="Selected moving hands at native resolution from matched MP4s. Spatial and temporal luma difference RMS are descriptive only. No anatomical or teacher ranking.",
    )
    if d.name == "ste-rollout":
        report["joint_rows"] = [compare(seed, region, "joint") for seed, region in REGIONS.items()]
        for row in report["joint_rows"]:
            row["joint"] = row.pop("motion")
    (d / "crop-report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
