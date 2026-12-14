"""Describe approved validation crops after the served decoder and MP4 export.

These paired distances are diagnostics, not an anatomical or perceptual ranking.
Teacher and student trajectories can differ in composition and motion phase.
"""

import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
import torch
from hand_detail_loss import FrozenPerceptual, decoded_objective, image_terms, windows_for_region


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            value.update(chunk)
    return value.hexdigest()


def encoded_video(path):
    with av.open(str(path)) as container:
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    return torch.from_numpy(np.stack(frames))


def crop(video, window):
    assert video.dtype == torch.uint8 and tuple(video.shape) == (124, 768, 1344, 3)
    first, last = window["global_frames"]
    x0, y0, x1, y1 = window["global_box"]
    return video[first:last, y0:y1, x0:x1].float().permute(3, 0, 1, 2)[None] / 255


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    study = a.root / "artifacts/hand-detail"
    curation = json.loads((study / "curation.json").read_text())
    assert curation["status"] == "curated-before-training"
    perceptual = FrozenPerceptual(a.root, torch.device("cpu"))
    rows = []
    for teacher in curation["candidates"]:
        if not teacher["accepted"] or teacher["split"] != "validation":
            continue
        index = teacher["index"]
        teacher_path = (study / teacher["preview"]).with_name("decoded.pt")
        teacher_sha256 = digest(teacher_path)
        target = torch.load(teacher_path, weights_only=True, map_location="cpu", mmap=True)["video"]
        windows = [w for region in teacher["regions"] for w in windows_for_region(region)]
        windows = list({json.dumps(w, sort_keys=True): w for w in windows}.values())
        positions = torch.linspace(0, len(windows) - 1, min(4, len(windows))).round().long().tolist()
        selected = [windows[pos] for pos in positions]
        for arm in ("control", "latent", "decoded"):
            folder = study / f"validation-{arm}"
            metadata = [json.loads(path.read_text()) for path in folder.glob("pipeline-*.json")]
            match = [r for r in metadata if r["seed"] == 6100 + index]
            assert len(match) == 1
            number = match[0]["repeat"]
            raw_path, mp4_path = folder / f"decoded-{number}.pt", folder / f"pipeline-{number}.mp4"
            versions = dict(
                raw_decoded=torch.load(raw_path, weights_only=True, map_location="cpu", mmap=True)["video"],
                mp4_decoded=encoded_video(mp4_path),
            )
            for representation, video in versions.items():
                measurements = []
                for window in selected:
                    prediction, reference = crop(video, window), crop(target, window)
                    terms = {k: float(v) for k, v in image_terms(prediction, reference).items()}
                    terms["perceptual"] = float(perceptual(prediction, reference))
                    terms["decoded_objective"] = decoded_objective(terms)
                    terms["psnr"] = float(-10 * (prediction - reference).square().mean().clamp_min(1e-12).log10())
                    measurements.append(dict(window=window, metrics=terms))
                means = {
                    key: sum(row["metrics"][key] for row in measurements) / len(measurements)
                    for key in measurements[0]["metrics"]
                }
                rows.append(
                    dict(
                        arm=arm,
                        index=index,
                        seed=6100 + index,
                        representation=representation,
                        teacher_raw_sha256=teacher_sha256,
                        served_sha256=digest(raw_path if representation == "raw_decoded" else mp4_path),
                        windows=measurements,
                        mean=means,
                    )
                )
                print(json.dumps(dict(arm=arm, index=index, representation=representation, mean=means)), flush=True)
            del versions, video
    aggregates = []
    for arm in ("control", "latent", "decoded"):
        for representation in ("raw_decoded", "mp4_decoded"):
            group = [r for r in rows if r["arm"] == arm and r["representation"] == representation]
            assert len(group) >= 2
            aggregates.append(
                dict(
                    arm=arm,
                    representation=representation,
                    mean={key: sum(r["mean"][key] for r in group) / len(group) for key in group[0]["mean"]},
                )
            )
    a.output.write_text(
        json.dumps(
            dict(
                curation_sha256=digest(study / "curation.json"),
                target="Unencoded native50 RGB uint8 preview pixels; no compressed teacher is used as a target",
                selection="Same four fixed windows per accepted validation scene as training validation",
                note="Descriptive paired distances only. Poses and motion phase may differ; these do not certify sharp or anatomically correct fingers. Validation scenes also select checkpoints.",
                rows=rows,
                aggregates=aggregates,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
