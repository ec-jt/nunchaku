"""Prepare side-masked native-size MP4 crops using centers chosen before the run."""

import argparse
import json
import secrets
import subprocess
from pathlib import Path

# (first frame, center x and y, width, height, count, frame stride)
CASES = {
    1003: (74, 1010, 490, 188, 146, 6, 1),
    1002: (94, 1180, 457, 222, 164, 6, 1),
    1004: (57, 886, 567, 196, 154, 6, 1),
    1001: (75, 658, 445, 190, 126, 6, 3),
    2003: (70, 806, 453, 190, 158, 6, 1),
    2002: (70, 950, 388, 216, 176, 6, 1),
    2004: (48, 730, 427, 204, 158, 6, 2),
    2001: (94, 633, 520, 190, 146, 6, 2),
    6108: (23, 322, 314, 160, 144, 6, 1),
    6109: (23, 762, 235, 158, 126, 6, 1),
    6110: (40, 489, 492, 154, 136, 6, 1),
}


def extract(src, dest, case):
    t, x, y, w, h, n, stride = case
    x0, y0 = x - w // 2, y - h // 2
    config = f"trim=start_frame={t}:end_frame={t+stride*n},framestep={stride},crop={w}:{h}:{x0}:{y0}:exact=1,tile={n}x1:padding=2"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-n",
            "-i",
            str(src),
            "-vf",
            config,
            "-frames:v",
            "1",
            "-update",
            "1",
            str(dest),
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    folder = parser.parse_args().study
    out = folder / "masked"
    out.mkdir(exist_ok=False)
    key = {}
    for group in json.loads((folder / "review/manifest.json").read_text())["groups"]:
        seed = int(group["title"].split()[-1])
        order = ["control", "pose"]
        if secrets.randbelow(2):
            order.reverse()
        key[seed] = order
        for label, arm in zip("AB", order, strict=True):
            src = folder / "review" / group["clips"][int(arm == "pose")]["file"]
            extract(src, out / f"{seed}-{label}.png", CASES[seed])
    assert key.keys() == CASES.keys()
    (out / "key.json").write_text(json.dumps(key, indent=2) + "\n")


if __name__ == "__main__":
    main()
