"""Summarize paired full-pipeline requests and same-seed repeat variation."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

import torch
from compare_outputs import relative_rmse


def summarize(directory):
    directory = Path(directory)
    groups = defaultdict(list)
    for path in directory.glob("pipeline-*.json"):
        row = json.loads(path.read_text())
        groups[row["seed"]].append(row)
    if len(groups) != 2 or any(len(rows) != 3 for rows in groups.values()):
        raise ValueError("Expected three complete requests for each of two held-out seeds")
    warm, per_seed = [], {}
    for seed, rows in groups.items():
        rows.sort(key=lambda r: r["repeat"])
        selected = rows[1:]
        warm.extend(selected)
        per_seed[seed] = {
            key: statistics.median(r[key] for r in selected)
            for key in ("denoise_seconds", "to_decoded_av_seconds", "to_mp4_seconds")
        }
    result = {
        "requests": sum(map(len, groups.values())),
        "warm_requests": len(warm),
        "warmup_rule": "Drop the first full request of each prompt after the separate DiT warmup.",
        "per_seed_warm_medians": per_seed,
        "warm_medians": {
            key: statistics.median(r[key] for r in warm)
            for key in ("denoise_seconds", "to_decoded_av_seconds", "to_mp4_seconds", "peak_memory_bytes")
        },
        "stage_warm_medians": {
            key: statistics.median(r["stages_seconds"][key] for r in warm) for key in warm[0]["stages_seconds"]
        },
    }
    repeats = defaultdict(list)
    for path in directory.glob("sample-*-r*.pt"):
        sample = torch.load(path, weights_only=True, map_location="cpu")
        repeats[sample["seed"]].append((path.name, sample))
    result["same_seed_repeat_relative_rmse"] = {}
    for seed, samples in repeats.items():
        samples.sort(key=lambda x: x[0])
        result["same_seed_repeat_relative_rmse"][seed] = [
            dict(
                reference=a[0],
                candidate=b[0],
                video=relative_rmse(b[1]["video"], a[1]["video"]),
                audio=relative_rmse(b[1]["audio"], a[1]["audio"]),
            )
            for a, b in zip(samples, samples[1:])
        ]
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", required=True)
    p.add_argument("--calibrated", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    torch.set_num_threads(8)
    result = {arm: summarize(getattr(args, arm)) for arm in ("baseline", "calibrated")}
    result["baseline_over_calibrated_speedup"] = {
        key: result["baseline"]["warm_medians"][key] / result["calibrated"]["warm_medians"][key]
        for key in ("denoise_seconds", "to_decoded_av_seconds", "to_mp4_seconds")
    }
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
