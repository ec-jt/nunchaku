"""Audit full raw/media repeatability and matched timing for motion experiments."""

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
    p.add_argument("--arms", default="control-opening,packets-bf16")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--indices", default="3,4")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--conditioning", type=Path)
    a = p.parse_args()
    torch.set_num_threads(4)
    study = a.root / "artifacts/motion-ghosting"
    indices = [int(index) for index in a.indices.split(",")]
    assert len(set(indices)) == len(indices) and a.repeats >= 2
    conditioning = a.conditioning or a.root / "artifacts/bf16-quality/original-conditioning.pt"
    conditioning_sha256 = hashlib.sha256(conditioning.read_bytes()).hexdigest()
    results = {}
    for arm in a.arms.split(","):
        folder = study / arm
        result = pipeline_summary(folder)
        assert result and result["total_gpus"] == 8 and result["requests"] == len(indices) * a.repeats
        records = []
        for position, index in enumerate(indices):
            start = position * a.repeats
            first = load(folder / f"sample-{index}-r0.pt")
            assert (first["steps"], first["executed_steps"]) == (8, 8)
            assert first["attention"]["backend"] == "vc"
            assert (first["width"], first["height"], first["frames"], first["seed"]) == (1344, 768, 124, 1000 + index)
            assert first["conditioning_sha256"] == conditioning_sha256
            raw = load(folder / f"decoded-{start}.pt")
            media = {k: decoded_digest(folder / f"pipeline-{start}.mp4", k) for k in ("video", "audio")}
            for repeat in range(a.repeats):
                sample = load(folder / f"sample-{index}-r{repeat}.pt")
                raw_repeat = load(folder / f"decoded-{start+repeat}.pt")
                assert all(
                    torch.isfinite(sample[k]).all() and torch.equal(sample[k], first[k]) for k in ("video", "audio")
                )
                assert all(torch.equal(raw_repeat[k], raw[k]) for k in ("video", "audio"))
                assert media == {
                    k: decoded_digest(folder / f"pipeline-{start+repeat}.mp4", k) for k in ("video", "audio")
                }
                del sample, raw_repeat
            previous_exact = None
            if arm in ("control-opening", "control-closing"):
                previous = load(a.root / f"artifacts/native-arithmetic/fp4-vc-port/sample-{index}-r0.pt")
                previous_exact = all(torch.equal(first[k], previous[k]) for k in ("video", "audio"))
                assert previous_exact
            records.append(
                dict(
                    index=index,
                    repeats_exact=True,
                    raw_and_encoded_repeats_exact=True,
                    previous_control_exact=previous_exact,
                    projection_counts=first["projection_precision_counts"],
                    precision_control=first.get("projection_control", first.get("bf16_projection_control")),
                    cuda_memory_fraction=first.get("cuda_memory_fraction", 1.0),
                    runtime_options=first["runtime_options"],
                    sample_sha256=hashlib.sha256((folder / f"sample-{index}-r0.pt").read_bytes()).hexdigest(),
                )
            )
            del first, raw
        result["checks"] = records
        results[arm] = result
        print(json.dumps(dict(arm=arm, median_mp4=result["warm_median_mp4"], repeatability="exact")), flush=True)
    a.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
