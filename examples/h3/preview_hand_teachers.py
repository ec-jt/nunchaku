"""Decode completed candidate labels on a spare GPU while native50 generation continues."""

import argparse
import os
import subprocess
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--gpu", default="6")
    a = p.parse_args()
    study = a.root / "artifacts/hand-detail"
    dest = study / "teacher-previews"
    dest.mkdir(exist_ok=False)
    pending = set(range(12))
    deadline = time.monotonic() + 4 * 3600
    while pending:
        if time.monotonic() > deadline:
            raise TimeoutError(f"Missing teacher labels: {sorted(pending)}")
        for index in sorted(pending):
            half = "a" if index in (0, 1, 2, 3, 8, 9) else "b"
            sample = study / f"native50-{half}/sample-{index}.pt"
            if not sample.with_suffix(".json").is_file():
                continue
            command = [
                str(a.root / ".venv/bin/python"),
                str(Path(__file__).with_name("decode.py")),
                "--comfy",
                str(a.root / "ComfyUI"),
                "--sample",
                str(sample),
                "--output",
                str(dest / f"decoded-{index}"),
                "--video-vae",
                "/mnt/nvme2/comfyui/models/vae/minimax_h3_video_vae_fp16.safetensors",
                "--audio-vae",
                "/mnt/nvme2/comfyui/models/vae/minimax_h3_audio_vae_fp32.safetensors",
            ]
            with (dest / f"decode-{index}.log").open("w") as log:
                subprocess.run(
                    command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu), stdout=log, stderr=log, check=True
                )
            pending.remove(index)
            print(f"Decoded candidate {index}; {len(pending)} remaining", flush=True)
        if pending:
            time.sleep(10)


if __name__ == "__main__":
    main()
