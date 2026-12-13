"""Require identical full trajectories and decoded media across native packet fusion."""

import argparse
import json
import statistics
from pathlib import Path

import torch
from audit_runtime import pipeline_summary
from audit_streaming_av import decoded_digest


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    study = args.root / "artifacts/native-arithmetic"
    results = {}
    for arm in ("fp4-vc-both-opening", "fp4-vc-both-packet", "fp4-vc-both-closing"):
        folder = study / arm
        indices = [1, 2, 3, 4] if arm.endswith("packet") else [3, 4]
        summary = pipeline_summary(folder)
        assert summary["requests"] == len(indices) * 3 and summary["total_gpus"] == 8
        for position, index in enumerate(indices):
            base = study / "fp4-vc-both"
            reference = torch.load(base / f"sample-{index}-r0.pt", weights_only=True, map_location="cpu")
            raw = torch.load(base / f"decoded-{(index-1)*3}.pt", weights_only=True, map_location="cpu")
            digests = {k: decoded_digest(base / f"pipeline-{(index-1)*3}.mp4", k) for k in ("video", "audio")}
            for repeat in range(3):
                sample = torch.load(folder / f"sample-{index}-r{repeat}.pt", weights_only=True, map_location="cpu")
                assert sample["executed_steps"] == 8 and sample["arithmetic"]["mode"] == "both"
                assert sample["runtime_options"]["H3_QKV_FUSION"] == ("arithmetic" if arm.endswith("packet") else "off")
                assert all(torch.equal(sample[k], reference[k]) for k in ("video", "audio"))
                call = position * 3 + repeat
                decoded = torch.load(folder / f"decoded-{call}.pt", weights_only=True, map_location="cpu")
                assert all(torch.equal(decoded[k], raw[k]) for k in ("video", "audio"))
                assert digests == {k: decoded_digest(folder / f"pipeline-{call}.mp4", k) for k in ("video", "audio")}
        warm = [r for r in summary["samples"] if r["repeat"] % 3]
        common = [r["to_mp4_seconds"] for r in warm if r["seed"] in (1003, 1004)]
        summary.update(
            native_separate_trajectory_exact=True,
            native_separate_raw_and_mp4_exact=True,
            warm_median_mp4_common_prompts=statistics.median(common),
            warm_range_mp4_common_prompts=[min(common), max(common)],
        )
        summary.pop("samples")
        results[arm] = summary
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"requests": sum(r["requests"] for r in results.values()), "all_exact": True}))


if __name__ == "__main__":
    main()
