"""Run pinned upstream SyncNet face tracking and offset diagnostics on CPU.

This is a diagnostic, not a perceptual pass/fail classifier. Short speech,
silence, occlusion and edits can make the offset estimate unreliable.
"""

import argparse
import hashlib
import json
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--dependencies", required=True)
    p.add_argument("--videos", nargs="+", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--calibration", help="Official pre-cropped example. Upstream expects about +3 frames.")
    args = p.parse_args()
    # Upstream FFmpeg subprocesses can otherwise consume later commands from
    # an SSH batch's stdin. This CLI never reads interactive input.
    with open(os.devnull, "rb") as null:
        os.dup2(null.fileno(), 0)
    source, output = Path(args.source).resolve(), Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(source), str(Path(args.dependencies).resolve())]
    if shutil.which("ffmpeg") is None:
        import imageio_ffmpeg

        binary = output / "bin"
        binary.mkdir()
        (binary / "ffmpeg").symlink_to(imageio_ffmpeg.get_ffmpeg_exe())
        os.environ["PATH"] = str(binary) + os.pathsep + os.environ.get("PATH", "")
    from SyncNetInstance import SyncNetInstance

    torch.set_num_threads(4)
    model = SyncNetInstance(device="cpu")
    model.loadParameters(str(source / "data/syncnet_v2.model"))
    opt = SimpleNamespace(tmp_dir=str(output / "evaluation"), reference="track", batch_size=20, vshift=15)

    def score(path):
        offset, confidence, distances = model.evaluate(opt, videofile=str(path))
        mean = distances.mean(axis=0)
        return dict(
            offset_frames_at_25fps=int(offset),
            offset_seconds=float(offset) / 25,
            confidence=float(confidence),
            minimum_distance=float(mean.min()),
            mean_distance_by_offset=mean.tolist(),
        )

    result = dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip(),
        weight_sha256={
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in ["data/syncnet_v2.model", "detectors/s3fd/weights/sfd_face.pth"]
        },
        scope="Upstream face tracking and SyncNet offsets. No universal acceptance threshold or listening-quality claim.",
        input_resampled_fps=25,
        rows=[],
    )
    if args.calibration:
        result["official_example"] = score(Path(args.calibration).resolve())
        print(json.dumps(dict(official_example=result["official_example"])), flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    env["PYTHONPATH"] = os.pathsep.join([str(source), str(Path(args.dependencies).resolve())])
    for index, video in enumerate(args.videos):
        video = Path(video).resolve()
        label = f"clip-{index:02d}"
        with (output / f"{label}-tracking.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(source / "run_pipeline.py"),
                    "--videofile",
                    str(video),
                    "--reference",
                    label,
                    "--data_dir",
                    str(output / "tracks"),
                    "--min_track",
                    "25",
                    "--min_face_size",
                    "40",
                ],
                cwd=source,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                check=True,
            )
        # This pickle was produced by the subprocess above in our new directory.
        with (output / "tracks/pywork" / label / "tracks.pckl").open("rb") as handle:
            tracks = pickle.load(handle)
        rows = []
        for number, track in enumerate(tracks):
            frames = track["track"]["frame"]
            crop = output / "tracks/pycrop" / label / f"{number:05d}.avi"
            rows.append(
                dict(
                    track=number,
                    start_seconds=float(frames[0]) / 25,
                    end_seconds=float(frames[-1] + 1) / 25,
                    median_face_half_size=float(np.median(track["proc_track"]["s"])),
                    **score(crop),
                )
            )
        row = dict(path=str(video), tracks=rows, status="measured" if rows else "no qualifying face track")
        result["rows"].append(row)
        print(json.dumps(row), flush=True)
        (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
