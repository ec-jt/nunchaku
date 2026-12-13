"""Audit native-50, eight-step arithmetic controls and repeatable FP4 serving."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
from audit_runtime import pipeline_summary
from audit_streaming_av import decoded_digest
from replay_native_blocks import error


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def assert_case(sample, condition, index, steps):
    assert (sample["width"], sample["height"], sample["frames"], sample["seed"]) == (1344, 768, 124, 1000 + index)
    assert sample["steps"] == sample["executed_steps"] == steps
    assert sample["cfg"] == 1 and sample["prompt"] == condition["prompt"]
    assert all(torch.isfinite(sample[k]).all() for k in ("video", "audio"))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--with-serving", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    artifacts = args.root / "artifacts"
    study = artifacts / "native-arithmetic"
    conditions = load(artifacts / "bf16-quality/original-conditioning.pt")
    quality, native50, repeats, fast_quality = [], [], [], []
    for index in range(1, 5):
        native = load(artifacts / f"bf16-quality/native-pdd8/latents/sample-{index}.pt")
        source50 = study / f"native50-{'a' if index < 3 else 'b'}/latents/sample-{index}.pt"
        full = load(source50)
        assert_case(full, conditions[index], index, 50)
        assert full["pdd"] is None and len(full["progress"]) == 50
        assert full["model_revision"] == "12253298adb81e36757eabebb81d2ba1c0cc70cc"
        assert full["noise_sha256"] == native["noise_sha256"]
        native50.append(
            {
                "index": index,
                "sha256": hashlib.sha256(source50.read_bytes()).hexdigest(),
                "steps": 50,
                "pdd": False,
                "initial_noise_exact_vs_native8": True,
                "capacity_denoise_seconds": full["denoise_seconds"],
                "native8_difference_from_native50": {k: error(native[k], full[k]) for k in ("video", "audio")},
            }
        )
        for mode in ("port", "residual", "qk", "both"):
            path = study / f"bf16-{mode}/latents/sample-{index}.pt"
            sample = load(path)
            assert_case(sample, conditions[index], index, 8)
            assert sample["exact_adaln"] and sample["pdd"]["adapter_mode"] == "separate"
            assert (sample["arithmetic"] or {}).get("mode", "port") == mode
            if mode == "port":
                prior = load(artifacts / f"native-parity/both/latents/sample-{index}.pt")
                assert all(torch.equal(sample[k], prior[k]) for k in ("video", "audio"))
                repeats.append({"mode": mode, "index": index, "previous_control_exact": True})
            quality.append(
                {
                    "mode": mode,
                    "index": index,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "capacity_denoise_seconds": sample["denoise_seconds"],
                    "difference_from_native8": {k: error(sample[k], native[k]) for k in ("video", "audio")},
                    "difference_from_native50": {k: error(sample[k], full[k]) for k in ("video", "audio")},
                }
            )
    serving = {}
    if args.with_serving:
        names = [f"fp4-vc-{m}" for m in ("port", "residual", "qk", "both")]
        names += ["fp4-hybrid-port", "fp4-hybrid-both", "fp4-vc-closing"]
        for arm in names:
            folder = study / arm
            summary = pipeline_summary(folder)
            assert summary and summary["total_gpus"] == 8
            indices = [1, 2, 3, 4] if arm in names[:4] else [3, 4]
            assert summary["requests"] == len(indices) * 3
            mode = "port" if arm.endswith("closing") else arm.split("-")[-1]
            for position, index in enumerate(indices):
                first = load(folder / f"sample-{index}-r0.pt")
                assert_case(first, conditions[index], index, 8)
                assert first["exact_adaln"] and first["projection_precision_counts"] == {"CalibratedLinear": 200}
                assert (first["arithmetic"] or {}).get("mode", "port") == mode
                start = position * 3
                raw = load(folder / f"decoded-{start}.pt")
                media = {k: decoded_digest(folder / f"pipeline-{start}.mp4", k) for k in ("video", "audio")}
                for repeat in range(3):
                    sample = load(folder / f"sample-{index}-r{repeat}.pt")
                    assert all(torch.equal(sample[k], first[k]) for k in ("video", "audio"))
                    raw_repeat = load(folder / f"decoded-{start+repeat}.pt")
                    assert all(torch.equal(raw[k], raw_repeat[k]) for k in ("video", "audio"))
                    assert media == {
                        k: decoded_digest(folder / f"pipeline-{start+repeat}.mp4", k) for k in ("video", "audio")
                    }
                    del raw_repeat
                del raw
                if mode == "port":
                    previous_arm = "fp4-hybrid-exact" if "hybrid" in arm else "fp4-vc-exact"
                    previous = load(artifacts / f"native-parity/{previous_arm}/sample-{index}-r0.pt")
                    assert all(torch.equal(first[k], previous[k]) for k in ("video", "audio"))
                if arm in names[:4]:
                    native = load(artifacts / f"bf16-quality/native-pdd8/latents/sample-{index}.pt")
                    full = load(study / f"native50-{'a' if index < 3 else 'b'}/latents/sample-{index}.pt")
                    fast_quality.append(
                        {
                            "mode": mode,
                            "index": index,
                            "difference_from_native8": {k: error(first[k], native[k]) for k in ("video", "audio")},
                            "difference_from_native50": {k: error(first[k], full[k]) for k in ("video", "audio")},
                        }
                    )
            warm = [r for r in summary["samples"] if r["repeat"] % 3]
            common = [r["to_mp4_seconds"] for r in warm if r["seed"] in (1003, 1004)]
            summary.update(
                repeats_exact=True,
                raw_and_mp4_repeats_exact=True,
                previous_control_exact=mode == "port",
                warm_mp4_samples=[r["to_mp4_seconds"] for r in warm],
                warm_median_mp4_common_prompts=statistics.median(common),
                warm_range_mp4_common_prompts=[min(common), max(common)],
            )
            summary.pop("samples")
            serving[arm] = summary
    result = {
        "scope": "Native 50 vs eight evaluations and residual/QK arithmetic. Latent distances are not perceptual scores.",
        "native50": native50,
        "bf16_quality": quality,
        "repeats": repeats,
        "serving": serving,
        "fast_quality": fast_quality,
        "conditioning_sha256": hashlib.sha256(
            (artifacts / "bf16-quality/original-conditioning.pt").read_bytes()
        ).hexdigest(),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "native50": len(native50),
                "bf16_controls": len(quality),
                "serving_requests": sum(s["requests"] for s in serving.values()),
            }
        )
    )


if __name__ == "__main__":
    main()
