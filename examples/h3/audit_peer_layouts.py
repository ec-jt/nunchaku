"""Matched layout latency and exact trajectories after all timed requests."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from audit_runtime import pipeline_summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--arms", required=True)
    parser.add_argument("--identity-pairs", default="")
    parser.add_argument("--selected", required=True)
    args = parser.parse_args()
    root = Path(args.root)
    folder, repo = root / "artifacts/peer-layouts", root / "nunchaku"
    torch.set_num_threads(4)
    arms = args.arms.split(",")
    assert args.selected in arms
    pipelines, configurations, equality = {}, {}, []
    for arm in arms:
        summary = pipeline_summary(folder / arm)
        assert summary and summary["requests"] == 6 and summary["warm_requests"] == 4, arm
        pipelines[arm] = summary
        sample = json.loads((folder / arm / "sample-3-r1.json").read_text())
        assert sample["steps"] == sample["executed_steps"] == 8
        assert (sample["width"], sample["height"], sample["frames"]) == (1344, 768, 124)
        configurations[arm] = {
            key: sample.get(key)
            for key in (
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
        # The baseline predates explicit copy-method metadata; its source only
        # had PyTorch copy_ and is recorded by the baseline commit in the report.
        configurations[arm]["runtime_options"].setdefault("H3_IPC_COPY", "torch")
        if summary["total_gpus"] is None:
            assert sample["world_size"] == 1
            summary["total_gpus"] = 1
        for index in (3, 4):
            paths = sorted((folder / arm).glob(f"sample-{index}-r*.pt"))
            assert len(paths) == 3, (arm, index)
            baseline = torch.load(paths[0], map_location="cpu", weights_only=True)
            for path in paths[1:]:
                candidate = torch.load(path, map_location="cpu", weights_only=True)
                equality.append(
                    dict(
                        kind="repeat",
                        arm=arm,
                        index=index,
                        candidate=path.name,
                        **{key: bool(torch.equal(baseline[key], candidate[key])) for key in ("video", "audio")},
                    )
                )
    for pair in filter(None, args.identity_pairs.split(",")):
        left, right = pair.split(":")
        for index in (3, 4):
            paths = [folder / arm / f"sample-{index}-r1.pt" for arm in (left, right)]
            x, y = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
            equality.append(
                dict(
                    kind="matched_path_identity",
                    reference=str(paths[0]),
                    candidate=str(paths[1]),
                    **{key: bool(torch.equal(x[key], y[key])) for key in ("video", "audio")},
                )
            )
    assert equality and all(row["video"] and row["audio"] for row in equality), equality
    cross_layout = []
    for arm in ("sp1-pipeline", "sp2-resident-fixed", "sp4-resident"):
        if arm not in pipelines or "sp7-resident" not in pipelines:
            continue
        for index in (3, 4):
            x, y = [
                torch.load(folder / name / f"sample-{index}-r1.pt", map_location="cpu", weights_only=True)
                for name in ("sp7-resident", arm)
            ]
            for key in ("video", "audio"):
                error = y[key].float() - x[key].float()
                cross_layout.append(
                    dict(
                        reference="sp7-resident",
                        candidate=arm,
                        index=index,
                        tensor=key,
                        exact=bool(torch.equal(x[key], y[key])),
                        relative_rmse=float(error.square().mean().sqrt() / x[key].float().square().mean().sqrt()),
                        max_absolute_error=float(error.abs().max()),
                    )
                )
    evidence = {
        path.stem: json.loads(path.read_text())
        for path in folder.glob("*.json")
        if path.resolve() != Path(args.output).resolve()
    }
    report = dict(
        baseline_commit="a3dda247ae7f743dc69baa7d8efbececdf7fa1e9",
        prior_selected_decoded_seconds=11.110993462,
        selected_arm=args.selected,
        pipelines=pipelines,
        configurations=configurations,
        clip_equality=equality,
        cross_layout_latent_comparison=cross_layout,
        evidence=evidence,
        failed_attempts=[
            dict(arm="sp2-resident", reason="Triton grid.y exceeded 65535 blocks; fixed by swapping grid axes")
        ],
        source_sha256={
            str(path.relative_to(repo)): hashlib.sha256(path.read_bytes()).hexdigest()
            for pattern in ("examples/h3/*.py", "examples/h3/*.sh", "tests/test_h3*.py")
            for path in repo.glob(pattern)
        },
        limitations=[
            "Two T2VA prompts, four warm requests per arm; startup excluded and MP4 export reported separately.",
            "SP1 stages encoder/VAEs and uses serial decoder dispatch; resident SP2/SP4/SP7 use one auxiliary GPU.",
            "SP1 has no inter-GPU INT8 transport; cross-layout latent identity is not an acceptance requirement.",
            "Exact latents do not establish perceptual quality. Existing videos are supplied for user review.",
            "Dedicated Ref2VA and VDN Ref2VA-like remain required, but complete inference validation remains open.",
        ],
    )
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            dict(
                latency={arm: summary["warm_median_decoded_av"] for arm, summary in pipelines.items()},
                exact_trajectory_checks=len(equality),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
