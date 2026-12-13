"""Verify the AdaLN/PDD factorial controls; distances are not quality rankings."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
from audit_runtime import pipeline_summary
from audit_streaming_av import decoded_digest
from replay_native_blocks import error


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--with-serving", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    artifacts = args.root / "artifacts"
    study = artifacts / "native-parity"
    conditions = torch.load(artifacts / "bf16-quality/original-conditioning.pt", weights_only=True)
    quality, repeats = [], []
    for index in range(1, 5):
        native = torch.load(artifacts / f"bf16-quality/native-pdd8/latents/sample-{index}.pt", weights_only=True)
        previous = "svdquant-quality/broad-bf16/bf16" if index < 3 else "fusion-acceptance/quality-ablation/bf16"
        previous = torch.load(artifacts / f"{previous}/sample-{index}.pt", weights_only=True)
        for arm in ("current", "exact", "separate", "both"):
            path = study / arm / f"latents/sample-{index}.pt"
            sample = torch.load(path, weights_only=True)
            assert (sample["width"], sample["height"], sample["frames"], sample["seed"]) == (
                1344,
                768,
                124,
                1000 + index,
            )
            assert sample["steps"] == sample["executed_steps"] == sample["pdd"]["nfe"] == 8
            assert sample["cfg"] == 1 and sample["prompt"] == conditions[index]["prompt"]
            assert sample["pdd"]["adapter_mode"] == ("separate" if arm in ("separate", "both") else "merge")
            assert bool(sample["exact_adaln"]) == (arm in ("exact", "both"))
            assert all(
                torch.isfinite(sample[k]).all() and sample[k].shape == native[k].shape for k in ("video", "audio")
            )
            if arm == "current":
                assert all(torch.equal(sample[k], previous[k]) for k in ("video", "audio"))
                repeats.append({"control": "current", "index": index, "video_audio_exact": True})
            quality.append(
                {
                    "arm": arm,
                    "index": index,
                    "sample_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "capacity_denoise_seconds": sample["denoise_seconds"],
                    "difference_from_native": {k: error(sample[k], native[k]) for k in ("video", "audio")},
                }
            )
    traced = torch.load(study / "native-trace/latents/sample-4.pt", weights_only=True)
    native = torch.load(artifacts / "bf16-quality/native-pdd8/latents/sample-4.pt", weights_only=True)
    assert all(torch.equal(traced[k], native[k]) for k in ("video", "audio"))
    repeats.append({"control": "native-traced", "index": 4, "video_audio_exact": True})
    verification = json.loads((study / "native-trace/latents/adaln-verification.json").read_text())
    assert verification["native_adaln_calls_exact"] == 408
    serving = {}
    fast_quality = []
    if args.with_serving:
        for arm in ("fp4-vc-current", "fp4-vc-exact", "fp4-hybrid-current", "fp4-hybrid-exact", "fp4-vc-closing"):
            folder = study / arm
            summary = pipeline_summary(folder)
            assert summary is not None
            assert summary["requests"] == (12 if arm in ("fp4-vc-current", "fp4-vc-exact") else 6)
            indices = sorted({int(p.stem.split("-")[1]) for p in folder.glob("sample-*-r0.pt")})
            exact = arm.endswith("-exact")
            for position, index in enumerate(indices):
                files = sorted(folder.glob(f"sample-{index}-r*.pt"))
                assert len(files) == 3
                first = torch.load(files[0], weights_only=True, map_location="cpu")
                assert bool(first["exact_adaln"]) == exact
                assert first["steps"] == first["executed_steps"] == 8
                assert first["projection_precision_counts"] == {"CalibratedLinear": 200}
                assert first["prompt"] == conditions[index]["prompt"]
                assert (first["width"], first["height"], first["frames"]) == (1344, 768, 124)
                media = {k: decoded_digest(folder / f"pipeline-{position * 3}.mp4", k) for k in ("video", "audio")}
                raw = torch.load(folder / f"decoded-{position * 3}.pt", weights_only=True, map_location="cpu")
                for repeat, path in enumerate(files):
                    sample = torch.load(path, weights_only=True, map_location="cpu")
                    assert all(
                        torch.equal(sample[k], first[k]) and torch.isfinite(sample[k]).all() for k in ("video", "audio")
                    )
                    assert media == {
                        k: decoded_digest(folder / f"pipeline-{position * 3 + repeat}.mp4", k)
                        for k in ("video", "audio")
                    }
                    raw_repeat = torch.load(
                        folder / f"decoded-{position * 3 + repeat}.pt", weights_only=True, map_location="cpu"
                    )
                    assert all(torch.equal(raw[k], raw_repeat[k]) for k in ("video", "audio"))
                    del raw_repeat
                del raw
                if arm == "fp4-vc-closing":
                    opening = torch.load(
                        study / f"fp4-vc-current/sample-{index}-r0.pt", weights_only=True, map_location="cpu"
                    )
                    assert all(torch.equal(first[k], opening[k]) for k in ("video", "audio"))
                if arm in ("fp4-vc-current", "fp4-vc-exact"):
                    native = torch.load(
                        artifacts / f"bf16-quality/native-pdd8/latents/sample-{index}.pt", weights_only=True
                    )
                    bf16_arm = "exact" if exact else "current"
                    bf16 = torch.load(study / bf16_arm / f"latents/sample-{index}.pt", weights_only=True)
                    fast_quality.append(
                        {
                            "arm": arm,
                            "index": index,
                            "difference_from_native": {k: error(first[k], native[k]) for k in ("video", "audio")},
                            "difference_from_matched_bf16": {k: error(first[k], bf16[k]) for k in ("video", "audio")},
                        }
                    )
            summary["repeats_exact"] = True
            summary["warm_mp4_samples"] = [r["to_mp4_seconds"] for r in summary["samples"] if r["repeat"] % 3]
            common = [r for r in summary["samples"] if r["repeat"] % 3 and r["seed"] in (1003, 1004)]
            summary["warm_median_mp4_common_prompts"] = statistics.median(r["to_mp4_seconds"] for r in common)
            summary["warm_mp4_range_common_prompts"] = [
                min(r["to_mp4_seconds"] for r in common),
                max(r["to_mp4_seconds"] for r in common),
            ]
            summary["raw_repeats_exact"] = True
            summary.pop("samples")
            serving[arm] = summary
    result = {
        "scope": "Eight-step T2VA factorial ablation; native similarity is not a perceptual quality score",
        "conditioning_sha256": hashlib.sha256(
            (artifacts / "bf16-quality/original-conditioning.pt").read_bytes()
        ).hexdigest(),
        "native_adaln_verification": verification,
        "quality": quality,
        "capacity_median_seconds": {
            a: statistics.median(r["capacity_denoise_seconds"] for r in quality if r["arm"] == a)
            for a in ("current", "exact", "separate", "both")
        },
        "repeatability": repeats,
        "serving": serving,
        "fast_quality": fast_quality,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("quality", "serving")}))


if __name__ == "__main__":
    main()
