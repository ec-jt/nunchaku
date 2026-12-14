"""Check identical SP7 configurations, repeatability and the isolated packet change."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from audit_runtime import pipeline_summary
from audit_streaming_av import decoded_digest


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def signature(sample):
    keys = (
        "width",
        "height",
        "frames",
        "steps",
        "executed_steps",
        "sampler",
        "attention",
        "pdd",
        "smd",
        "exact_adaln",
        "arithmetic",
        "cfg",
        "layout",
        "transport",
        "world_size",
        "keep_bf16_blocks",
        "fp6",
        "projection_precision_counts",
        "stable_lowrank",
        "cuda_memory_fraction",
        "quant_manifest_sha256",
        "conditioning_sha256",
        "nccl_environment",
        "runtime_options",
    )
    result = copy.deepcopy({key: sample[key] for key in keys})
    for key in ("H3_QKV_PACKET_PRECISION", "H3_RETURN_PACKET_PRECISION"):
        del result["runtime_options"][key]
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    study = a.root / "artifacts/smd-qat"
    arms = [
        ("int8-opening", 1000, "int8"),
        ("lossless-primary", 1000, "bf16"),
        ("lossless-secondary", 2000, "bf16"),
        ("int8-closing", 1000, "int8"),
    ]
    baseline_signature, results = None, {}
    for arm, base, precision in arms:
        folder = study / arm
        summary = pipeline_summary(folder)
        assert summary["requests"] == 12 and summary["warm_requests"] == 8 and summary["total_gpus"] == 8
        checks = []
        for index in (3, 4, 1, 2):
            initial = load(folder / f"sample-{index}-r0.pt")
            sig = signature(initial)
            if baseline_signature is None:
                baseline_signature = sig
            assert sig == baseline_signature, (arm, index, "non-packet configuration changed")
            assert initial["seed"] == base + index
            assert initial["layout"] == "sp7" and initial["steps"] == initial["executed_steps"] == 8
            assert initial["attention"]["backend"] == "vc"
            assert initial["projection_precision_counts"] == {"CalibratedLinear": 200}
            for key in ("H3_QKV_PACKET_PRECISION", "H3_RETURN_PACKET_PRECISION"):
                assert initial["runtime_options"][key] == precision
            rows = sorted((r for r in summary["samples"] if r["seed"] == base + index), key=lambda r: r["repeat"])
            assert len(rows) == 3
            number = rows[0]["repeat"]
            raw = load(folder / f"decoded-{number}.pt")
            media = {k: decoded_digest(folder / f"pipeline-{number}.mp4", k) for k in ("video", "audio")}
            for repeat, row in enumerate(rows):
                sample = load(folder / f"sample-{index}-r{repeat}.pt")
                decoded = load(folder / f"decoded-{row['repeat']}.pt")
                assert signature(sample) == sig and sample["seed"] == base + index
                assert all(
                    torch.isfinite(sample[k]).all() and torch.equal(sample[k], initial[k]) for k in ("video", "audio")
                )
                assert all(torch.equal(decoded[k], raw[k]) for k in ("video", "audio"))
                assert media == {
                    k: decoded_digest(folder / f"pipeline-{row['repeat']}.mp4", k) for k in ("video", "audio")
                }
                assert decoded["sample_rate"] == 32000
                del sample, decoded
            previous_folder = "serving-smd" if base == 1000 else "serving-smd-seed2"
            previous = load(a.root / f"artifacts/student-quality/{previous_folder}/sample-{index}-r0.pt")
            assert signature(previous) == sig
            previous_exact = {k: torch.equal(initial[k], previous[k]) for k in ("video", "audio")}
            if precision == "int8":
                assert all(previous_exact.values()), (arm, index, "changed INT8 control")
            capacity_exact = None
            if arm == "lossless-primary":
                capacity = load(a.root / f"artifacts/student-quality/smd-port-fp4/vc/latents/sample-{index}.pt")
                capacity_exact = {k: torch.equal(initial[k], capacity[k]) for k in ("video", "audio")}
                assert all(capacity_exact.values()), (arm, index, "remaining non-packet serving difference")
                del capacity
            checks.append(
                dict(
                    index=index,
                    seed=base + index,
                    repeats_exact=True,
                    raw_and_encoded_exact=True,
                    previous_int8_exact=previous_exact,
                    lossless_capacity_exact=capacity_exact,
                    versus_previous_int8_relative_l2={
                        k: float((initial[k].float() - previous[k].float()).norm() / previous[k].float().norm())
                        for k in ("video", "audio")
                    },
                    media_sha256=media,
                )
            )
            del initial, previous, raw
        summary["checks"] = checks
        results[arm] = summary
        print(json.dumps(dict(arm=arm, warm_median_mp4=summary["warm_median_mp4"], exact_repeats=True)), flush=True)
    report = dict(
        arms=results,
        identical_non_packet_configuration=baseline_signature,
        config_sha256=hashlib.sha256(json.dumps(baseline_signature, sort_keys=True).encode()).hexdigest(),
        quality_note="Latent differences are descriptive; perceptual quality requires motion review.",
    )
    a.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
