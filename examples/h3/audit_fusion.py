"""Matched latency, repeatability and deviation; no perceptual-quality claims."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import torch


def media_hashes(path):
    import av

    hashes = {}
    for kind in ("video", "audio"):
        digest = hashlib.sha256()
        with av.open(str(path)) as container:
            for frame in container.decode(**{kind: 0}):
                array = frame.to_ndarray(format="rgb24") if kind == "video" else frame.to_ndarray()
                digest.update(array.tobytes())
        hashes[kind] = digest.hexdigest()
    return hashes


def difference(a, b, peak=None):
    if a.shape != b.shape:
        return dict(shape_equal=False, left=list(a.shape), right=list(b.shape))
    equal = torch.equal(a, b)
    squared, signal, maximum = 0.0, 0.0, 0.0
    for x, y in zip(a.reshape(-1).split(4_000_000), b.reshape(-1).split(4_000_000)):
        d = x.float() - y.float()
        squared += d.double().square().sum().item()
        signal += y.double().square().sum().item()
        maximum = max(maximum, d.abs().max().item())
    mse = squared / a.numel()
    result = dict(
        equal=equal,
        finite=bool(torch.isfinite(a).all()),
        mse=mse,
        max_abs=maximum,
        relative_rmse=math.sqrt(squared / max(signal, 1e-30)),
    )
    if peak is not None:
        result["psnr_db"] = 10 * math.log10(peak * peak / mse) if mse else None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--indices", default="3,4")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--controls", nargs="+", default=["control", "dense-attention"])
    parser.add_argument(
        "--allow-missing-raw", action="store_true", help="Report absent raw captures; still compare latents and MP4"
    )
    args = parser.parse_args()
    folder = Path(args.folder)
    torch.set_num_threads(4)
    results = {}
    indices = [int(i) for i in args.indices.split(",")]
    reference_hashes = {}
    for arm in args.arms:
        directory = folder / arm
        rows = [json.loads(p.read_text()) for p in sorted(directory.glob("pipeline-*.json"))]
        if len(rows) != len(indices) * args.repeats or args.repeats < 2:
            raise ValueError(f"Unexpected full request count or fewer than two repeats in {arm}: {len(rows)}")
        warm = [r for r in rows if r["repeat"] % args.repeats != 0]
        timing = {}
        for label, subset in [("all", rows), ("warm", warm)]:
            timing[label] = {
                k: dict(median=statistics.median(r[k] for r in subset), samples=[r[k] for r in subset])
                for k in ["to_mp4_seconds", "to_decoded_av_seconds", "denoise_seconds"]
            }
        checks = []
        for position, index in enumerate(indices):
            repeat = position * args.repeats + 1
            representative = torch.load(directory / f"sample-{index}-r1.pt", map_location="cpu", weights_only=True)
            for path in sorted(directory.glob(f"sample-{index}-r*.pt")):
                actual = torch.load(path, map_location="cpu", weights_only=True)
                checks.append(
                    dict(
                        kind="repeat",
                        file=path.name,
                        **{k: difference(actual[k], representative[k]) for k in ["video", "audio"]},
                    )
                )
            encoded = media_hashes(directory / f"pipeline-{repeat}.mp4")
            for control in args.controls:
                reference = torch.load(
                    folder / control / f"sample-{index}-r1.pt", map_location="cpu", weights_only=True
                )
                checks.append(
                    dict(
                        kind="latent_comparison",
                        prompt=index,
                        reference=control,
                        **{k: difference(representative[k], reference[k]) for k in ["video", "audio"]},
                    )
                )
                key = (control, repeat)
                if key not in reference_hashes:
                    reference_hashes[key] = media_hashes(folder / control / f"pipeline-{repeat}.mp4")
                checks.append(
                    dict(
                        kind="decoded_mp4_comparison",
                        prompt=index,
                        reference=control,
                        **{k: encoded[k] == reference_hashes[key][k] for k in ("video", "audio")},
                    )
                )
                raw_a, raw_b = directory / f"decoded-{repeat}.pt", folder / control / f"decoded-{repeat}.pt"
                if args.allow_missing_raw and not (raw_a.exists() and raw_b.exists()):
                    checks.append(
                        dict(kind="decoded_comparison", prompt=index, reference=control, status="not captured")
                    )
                    continue
                a = torch.load(raw_a, map_location="cpu", weights_only=True)
                b = torch.load(raw_b, map_location="cpu", weights_only=True)
                checks.append(
                    dict(
                        kind="decoded_comparison",
                        prompt=index,
                        reference=control,
                        video=difference(a["video"], b["video"], 255),
                        audio=difference(a["audio"], b["audio"]),
                        sample_rate=a["sample_rate"],
                    )
                )
                del a, b
        metadata = json.loads((directory / f"sample-{indices[0]}-r1.json").read_text())
        results[arm] = dict(timing=timing, checks=checks, configuration=metadata)
        print(json.dumps(dict(arm=arm, timing=timing)), flush=True)
        Path(args.output).write_text(
            json.dumps(
                dict(
                    arms=results,
                    scope="Attention controls retain FP4 weights, FP4 decoder, and INT8 transport. Pixel/latent distances are not perceptual quality scores.",
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
