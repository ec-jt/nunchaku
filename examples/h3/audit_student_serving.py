"""Audit matched student serving workloads and exact latent/raw/encoded repeats."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from audit_runtime import pipeline_summary
from audit_streaming_av import decoded_digest


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--arms", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--indices", default="3,4,1,2")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed-base", type=int, default=1000)
    p.add_argument("--study", type=Path)
    a = p.parse_args()
    torch.set_num_threads(4)
    study = a.study or a.root / "artifacts/student-quality"
    indices = list(map(int, a.indices.split(",")))
    assert len(set(indices)) == len(indices) and a.repeats >= 2
    conditioning = a.root / "artifacts/bf16-quality/original-conditioning.pt"
    conditioning_sha256 = hashlib.sha256(conditioning.read_bytes()).hexdigest()
    results = {}
    for arm in a.arms.split(","):
        folder = study / arm
        summary = pipeline_summary(folder)
        assert summary and summary["total_gpus"] == 8
        assert summary["requests"] == len(indices) * a.repeats
        records = []
        for index in indices:
            rows = sorted(
                (row for row in summary["samples"] if row["seed"] == a.seed_base + index),
                key=lambda row: row["repeat"],
            )
            assert len(rows) == a.repeats
            first = load(folder / f"sample-{index}-r0.pt")
            assert (first["steps"], first["executed_steps"]) == (8, 8)
            assert first["attention"]["backend"] == "vc"
            assert (first["width"], first["height"], first["frames"], first["seed"]) == (
                1344,
                768,
                124,
                a.seed_base + index,
            )
            assert first["conditioning_sha256"] == conditioning_sha256
            assert first["projection_precision_counts"] == {"CalibratedLinear": 200}
            is_smd = bool(first.get("smd"))
            assert is_smd != bool(first.get("pdd"))
            first_number = rows[0]["repeat"]
            raw = load(folder / f"decoded-{first_number}.pt")
            media = {k: decoded_digest(folder / f"pipeline-{first_number}.mp4", k) for k in ("video", "audio")}
            for repeat, row in enumerate(rows):
                sample = load(folder / f"sample-{index}-r{repeat}.pt")
                number = row["repeat"]
                assert row["prompt"] == first["prompt"]
                raw_repeat = load(folder / f"decoded-{number}.pt")
                assert all(
                    torch.isfinite(sample[k]).all() and torch.equal(sample[k], first[k]) for k in ("video", "audio")
                )
                assert all(torch.equal(raw_repeat[k], raw[k]) for k in ("video", "audio"))
                assert media == {k: decoded_digest(folder / f"pipeline-{number}.mp4", k) for k in ("video", "audio")}
                assert raw_repeat["sample_rate"] == 32000
                del sample, raw_repeat
            previous_exact = None
            if not is_smd and a.seed_base == 1000:
                previous = load(a.root / f"artifacts/native-arithmetic/fp4-vc-port/sample-{index}-r0.pt")
                previous_exact = all(torch.equal(first[k], previous[k]) for k in ("video", "audio"))
                assert previous_exact, (arm, index, "changed PDD control")
                del previous
            records.append(
                dict(
                    index=index,
                    seed=a.seed_base + index,
                    student="smd8" if is_smd else "pdd8",
                    repeats_exact=True,
                    raw_and_encoded_repeats_exact=True,
                    previous_control_exact=previous_exact,
                    runtime_options=first["runtime_options"],
                    arithmetic=first.get("arithmetic"),
                    sample_sha256=hashlib.sha256((folder / f"sample-{index}-r0.pt").read_bytes()).hexdigest(),
                )
            )
            del first, raw
        summary["checks"] = records
        results[arm] = summary
        print(json.dumps(dict(arm=arm, median_mp4=summary["warm_median_mp4"], repeatability="exact")), flush=True)
    a.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
