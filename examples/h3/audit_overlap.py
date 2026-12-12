"""Summarize matched complete requests and verify every saved latent exactly."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from audit_runtime import pipeline_summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--media-arm", help="Check saved pixels and encoded media from this final arm")
    args = parser.parse_args()
    folder = Path(args.folder)
    torch.set_num_threads(4)
    results = {}
    for arm in args.arms:
        summary = pipeline_summary(folder / arm)
        if summary is None:
            raise RuntimeError(f"Missing full-request samples for {arm}")
        summary.pop("samples")
        checks, configurations = [], []
        for index in (3, 4):
            reference = torch.load(folder / f"baseline/sample-{index}-r1.pt", weights_only=True, map_location="cpu")
            paths = sorted((folder / arm).glob(f"sample-{index}-r*.pt"))
            assert len(paths) >= 3, f"Three requests per prompt required: {arm}/{index}"
            for path in paths:
                actual = torch.load(path, weights_only=True, map_location="cpu")
                check = dict(file=path.name, **{k: torch.equal(reference[k], actual[k]) for k in ("video", "audio")})
                checks.append(check)
                assert check["video"] and check["audio"], check
            metadata = json.loads(paths[1].with_suffix(".json").read_text())
            config = {
                k: metadata.get(k)
                for k in (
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
            }
            assert config["steps"] == 8 and config["frames"] == 124
            configurations.append(config)
        results[arm] = dict(**summary, identity=checks, configurations=configurations)
    repo = Path(__file__).resolve().parents[2]
    names = [
        "attention_pipeline.py",
        "sequence_parallel.py",
        "ipc_transport.py",
        "peer_mapping.py",
        "transport_kernels.py",
        "attention.py",
        "distributed_decoder.py",
        "nvenc_export.py",
        "benchmark_layout.py",
        "benchmark_resident_pipeline.py",
        "run_nunchux_fast.sh",
    ]
    hashes = {name: hashlib.sha256((repo / "examples/h3" / name).read_bytes()).hexdigest() for name in names}
    media = []
    if args.media_arm:
        import numpy as np
        from benchmark_nvenc_export import inspect

        for repeat, seed in ((1, 1003), (4, 1004)):
            raw = torch.load(folder / args.media_arm / f"decoded-{repeat}.pt", weights_only=True, map_location="cpu")
            stock = torch.load(folder / "gpu-decoder" / f"pixels-{seed}.pt", weights_only=True, map_location="cpu")
            assert torch.equal(raw["video"], stock), "Final GPU pixels differ from validated stock output"
            new, new_audio = inspect(folder / args.media_arm / f"pipeline-{repeat}.mp4", stock)
            old, old_audio = inspect(folder / "baseline" / f"pipeline-{repeat}.mp4", stock)
            assert np.array_equal(new_audio, old_audio), "Final AAC differs from the prior full pipeline"
            assert new["rgb_psnr_db"] >= old["rgb_psnr_db"] - 0.5
            assert new["color_space"] == 1 and new["color_range"] == 2
            media.append(dict(seed=seed, raw_pixels_identical=True, decoded_aac_identical=True, nvenc=new, libx264=old))
    output = dict(
        arms=results,
        media=media,
        source_sha256=hashes,
        note="Source hashes identify the final audited checkout, not earlier arm revisions.",
    )
    Path(args.output).write_text(json.dumps(output, indent=2))
    print(
        json.dumps(
            {
                arm: {k: row[k] for k in ("warm_median_decoded_av", "warm_median_denoise", "warm_median_mp4")}
                for arm, row in results.items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
