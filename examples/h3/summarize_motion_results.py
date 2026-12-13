"""Collect audited motion-study evidence without embedding bulky encoder traces."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    def read(name):
        return json.loads((args.evidence / name).read_text())

    def summaries(names):
        result = {}
        for name in names:
            for arm, record in read(name).items():
                record["samples"] = [
                    {k: row[k] for k in ("repeat", "seed", "to_mp4_seconds", "denoise_seconds", "stages_seconds")}
                    for row in record["samples"]
                ]
                result[arm] = record
        return result

    primary = summaries(("serving-audit.json", "combined-audit.json"))
    broader = summaries(("broader-audit.json", "combined-broader-audit.json"))
    assert sum(row["requests"] for row in primary.values()) == 54
    assert sum(row["requests"] for row in broader.values()) == 24
    logs = ("scope-tests.log", "projection-tests.log", "packet-tests.log", "fp8-tests.log")
    included = (
        "decoder-audit.json",
        "packet-cache-distributed.json",
        "cache-prefix-audit.json",
        "reference-preservation.json",
        "hardware-during-projection.json",
        "visual-review.json",
        "media-audit.json",
        "combined-media-audit.json",
        "implementation-files.json",
        "review-validation.json",
    )
    result = dict(
        status="Investigation complete; no dependable ghosting repair accepted; current preset retained.",
        base_commit="2663d76ddac960db1a22c7d1ad3f8761e62edc1d",
        remote_artifacts="/mnt/nvme0/h3-svdquant-20261211/artifacts/motion-ghosting",
        workload=dict(
            width=1344, height=768, frames=124, fps=24, stereo=True, steps=8, attention="VC at all 8 evaluations"
        ),
        baseline="native-arithmetic/fp4-vc-port; joint correction/scale refit, exact AdaLN, port arithmetic, SP7+auxiliary GPU",
        serving=primary,
        broader_serving=broader,
        successful_complete_arm_requests=78,
        tests=dict(
            unique_unit_passes=25,
            skipped=1,
            explanation="The six projection cases are included in the 18 scope passes; add two packet and five FP8 tests.",
            logs={name: (args.evidence / name).read_text() for name in logs},
        ),
        evidence={name: read(name) for name in included},
        reference_similarity={
            path.stem: json.loads(path.read_text()) for path in sorted((args.evidence / "similarity").glob("*.json"))
        },
        similarity_limit="Whole-path comparison against capacity BF16 includes transport/decoder differences and changed trajectories; not a ghosting score.",
        failed_arms=[
            dict(arm="bf16-both-outputs-failed-nvenc", failure="NVENC status 6 / invalid pointer"),
            dict(arm="bf16-qkv", failure="Torch CUDA OOM during resident decode; zero complete MP4s"),
            dict(arm="broader-bf16-outputs-failed-nvenc", failure="NVENC status 6 / invalid pointer"),
            dict(
                arm="broader-bf16-outputs-failed-cap85",
                failure="Torch CUDA OOM on third prompt",
                complete_prefix_requests=4,
            ),
            dict(
                arm="broader-bf16-outputs-failed-cache1",
                failure="Torch CUDA OOM on third prompt",
                complete_prefix_requests=4,
            ),
        ],
        review_manifest=read("review/manifest.json"),
    )
    result["input_sha256"] = {
        str(path.relative_to(args.evidence)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [
            *(args.evidence / name for name in included),
            *(args.evidence / name for name in logs),
            *(
                args.evidence / name
                for name in (
                    "serving-audit.json",
                    "combined-audit.json",
                    "broader-audit.json",
                    "combined-broader-audit.json",
                )
            ),
            *sorted((args.evidence / "similarity").glob("*.json")),
            args.evidence / "review/manifest.json",
        ]
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(output=str(args.output), bytes=args.output.stat().st_size)))


if __name__ == "__main__":
    main()
