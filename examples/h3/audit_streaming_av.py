"""Audit matched serial/streaming full requests, decoded media and timing."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import av
import torch
from audit_runtime import pipeline_summary
from benchmark_nvenc_export import inspect


def decoded_digest(path, kind):
    digest, timestamps = hashlib.sha256(), []
    with av.open(str(path)) as container:
        for frame in container.decode(**{kind: 0}):
            pixels = frame.to_ndarray(format="rgb24") if kind == "video" else frame.to_ndarray()
            digest.update(pixels.tobytes())
            timestamps.append(str(frame.pts * frame.time_base))
    return dict(sha256=digest.hexdigest(), timestamps=timestamps)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=["baseline", "video", "av"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    results = {}
    keys = (
        "width",
        "height",
        "frames",
        "steps",
        "executed_steps",
        "sampler",
        "cfg",
        "attention",
        "pdd",
        "layout",
        "transport",
        "world_size",
        "stable_lowrank",
        "projection_precision_counts",
        "quant_manifest_sha256",
        "conditioning_sha256",
        "nccl_environment",
        "runtime_options",
    )
    for arm in args.arms:
        summary = pipeline_summary(args.folder / arm)
        assert summary is not None and summary["requests"] == 6 and summary["warm_requests"] == 4
        rows = summary.pop("samples")
        warm = [r for r in rows if r["repeat"] in (1, 2, 4, 5)]
        summary["warm_range_mp4"] = [min(r["to_mp4_seconds"] for r in warm), max(r["to_mp4_seconds"] for r in warm)]
        summary["warm_median_post_denoise"] = statistics.median(
            r["to_mp4_seconds"]
            - sum(
                r["stages_seconds"][k] for k in ("text_encode_resident", "conditioning_broadcast", "denoise_invocation")
            )
            for r in warm
        )
        identity, media, configurations = [], [], []
        for index in (3, 4):
            reference_path = args.folder / "baseline" / f"sample-{index}-r1.pt"
            reference = torch.load(reference_path, weights_only=True, map_location="cpu")
            expected = json.loads(reference_path.with_suffix(".json").read_text())
            for repeat in range(3):
                path = args.folder / arm / f"sample-{index}-r{repeat}.pt"
                actual = torch.load(path, weights_only=True, map_location="cpu")
                check = dict(file=path.name, **{k: torch.equal(reference[k], actual[k]) for k in ("video", "audio")})
                assert check["video"] and check["audio"], check
                identity.append(check)
                metadata = json.loads(path.with_suffix(".json").read_text())
                assert metadata["steps"] == 8 and metadata["frames"] == 124
                assert (metadata["width"], metadata["height"]) == (1344, 768)
                config = {k: metadata.get(k) for k in keys}
                assert config == {k: expected.get(k) for k in keys}, f"Workload changed: {path}"
                if repeat == 1:
                    configurations.append(config)
                number = (index - 3) * 3 + repeat
                raw = torch.load(args.folder / arm / f"decoded-{number}.pt", weights_only=True, map_location="cpu")
                stock = torch.load(
                    args.folder / "baseline" / f"decoded-{number}.pt", weights_only=True, map_location="cpu"
                )
                assert all(
                    torch.equal(raw[k], stock[k]) for k in ("video", "audio")
                ), f"Raw output changed: {arm}/{number}"
                assert raw["sample_rate"] == stock["sample_rate"] == 32000
                path = args.folder / arm / f"pipeline-{number}.mp4"
                baseline = args.folder / "baseline" / path.name
                digests = {kind: decoded_digest(path, kind) for kind in ("video", "audio")}
                assert all(digests[k] == decoded_digest(baseline, k) for k in digests), f"Decoded media changed: {path}"
                metadata, _ = inspect(path, stock["video"])
                assert metadata["color_space"] == 1 and metadata["color_range"] == 2
                assert "3" not in metadata["picture_types"]
                media.append(
                    dict(
                        file=path.name,
                        raw_pixels_identical=True,
                        raw_audio_identical=True,
                        decoded_video_identical=True,
                        decoded_aac_identical=True,
                        video_sha256=digests["video"]["sha256"],
                        audio_sha256=digests["audio"]["sha256"],
                        **metadata,
                    )
                )
                del actual, raw, stock
        results[arm] = dict(**summary, identity=identity, configurations=configurations, media=media)
        print(
            json.dumps(
                {
                    "arm": arm,
                    **{
                        k: summary[k]
                        for k in (
                            "warm_median_decoded_av",
                            "warm_median_denoise",
                            "warm_median_mp4",
                            "warm_median_post_denoise",
                        )
                    },
                }
            ),
            flush=True,
        )
    names = [
        "streaming_export.py",
        "distributed_decoder.py",
        "benchmark_resident_pipeline.py",
        "benchmark_distributed_decoder.py",
        "run_runtime_comparison.sh",
        "run_nunchux_fast.sh",
        "profile_post_rank.sh",
        "nvenc_export.py",
        "audit_streaming_av.py",
    ]
    hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in names}
    args.output.write_text(
        json.dumps(
            dict(
                arms=results,
                source_sha256=hashes,
                note="Source hashes identify the audited checkout. Timed baseline predates streaming changes. Overlapping intervals are not additive.",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
