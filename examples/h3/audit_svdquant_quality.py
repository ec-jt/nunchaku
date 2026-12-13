"""Audit matched fixed-cost calibration experiments after all timed work."""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
from audit_runtime import pipeline_summary
from audit_streaming_av import decoded_digest


def read(path):
    return json.loads(path.read_text())


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    root = args.root / "artifacts/svdquant-quality"
    old = args.root / "artifacts/fusion-acceptance/quality-ablation"
    models = {}
    for label, name in (
        ("original", "h3-pdd-full-svdq-r32"),
        ("refit", "h3-pdd-native-refit-r32"),
        ("joint", "h3-pdd-native-best-r32"),
    ):
        directory = args.root / "models" / name
        manifest = read(directory / "manifest.json")
        assert len(manifest["layers"]) == 200
        for entry in manifest["layers"].values():
            assert entry["rank"] == 32
            assert digest(directory / entry["file"]) == entry["sha256"]
        models[label] = dict(path=str(directory), sha256=digest(directory / "manifest.json"), layers=200, rank=32)
        if label != "original":
            fits = [v["refit"] for v in manifest["layers"].values()]
            assert all(v["fit_prompts"] == [0, 1] and v["validation_prompts"] == [2] for v in fits)
            ratios = [v["selected_validation_nmse"] / v["baseline_validation_nmse"] for v in fits]
            models[label]["validation_nmse_ratio"] = dict(
                minimum=min(ratios), median=statistics.median(ratios), maximum=max(ratios)
            )
    shared = (
        "width",
        "height",
        "frames",
        "steps",
        "executed_steps",
        "sampler",
        "cfg",
        "pdd",
        "layout",
        "transport",
        "world_size",
        "stable_lowrank",
        "projection_precision_counts",
        "conditioning_sha256",
        "nccl_environment",
        "runtime_options",
        "keep_bf16_blocks",
    )
    control = read(root / "control-before/sample-3-r1.json")
    results = {}
    configurations = (
        ("control-before", "original", "sol-vc", False),
        ("vc-before", "original", "vc", False),
        ("refit-vc", "refit", "vc", False),
        ("control-refresh", "original", "sol-vc", True),
        ("refit-hybrid", "refit", "sol-vc", True),
        ("best-hybrid", "joint", "sol-vc", True),
        ("best-vc", "joint", "vc", True),
        ("control-after", "original", "sol-vc", True),
    )
    for arm, model, attention, raw_required in configurations:
        folder = root / arm
        summary = pipeline_summary(folder)
        assert summary and summary["requests"] == 6 and summary["warm_requests"] == 4
        rows = summary.pop("samples")
        summary["warm_mp4_samples"] = [r["to_mp4_seconds"] for r in rows if r["repeat"] % 3]
        repeats = []
        controls_equal = []
        for position, index in enumerate((3, 4)):
            expected_prompt = read(root / f"control-before/sample-{index}-r1.json")["prompt"]
            reference = torch.load(folder / f"sample-{index}-r1.pt", weights_only=True, map_location="cpu")
            representative = position * 3 + 1
            reference_media = {
                k: decoded_digest(folder / f"pipeline-{representative}.mp4", k) for k in ("video", "audio")
            }
            if model == "original" and attention == "sol-vc":
                before = torch.load(
                    root / f"control-before/sample-{index}-r1.pt", weights_only=True, map_location="cpu"
                )
                assert all(torch.equal(reference[k], before[k]) for k in ("video", "audio")), (arm, "baseline latents")
                before_media = {
                    k: decoded_digest(root / f"control-before/pipeline-{representative}.mp4", k)
                    for k in ("video", "audio")
                }
                assert before_media == reference_media, (arm, "baseline decoded media")
                controls_equal.append(dict(prompt=index, latents_exact=True, decoded_mp4_exact=True))
                del before
            raw = folder / f"decoded-{representative}.pt"
            reference_raw = torch.load(raw, weights_only=True, map_location="cpu") if raw.exists() else None
            assert not raw_required or reference_raw is not None
            for repeat in range(3):
                metadata = read(folder / f"sample-{index}-r{repeat}.json")
                assert all(metadata[k] == control[k] for k in shared), (arm, index, repeat, "workload")
                assert metadata["seed"] == 1000 + index
                assert metadata["prompt"] == expected_prompt
                assert metadata["steps"] == metadata["executed_steps"] == 8
                assert (metadata["width"], metadata["height"], metadata["frames"]) == (1344, 768, 124)
                assert metadata["quant_manifest_sha256"] == models[model]["sha256"]
                assert metadata["attention"]["backend"] == attention
                assert metadata["projection_precision_counts"] == {"CalibratedLinear": 200}
                assert all(x["rank"] == 32 for x in metadata["svdquant"]["layers"].values())
                sample = torch.load(folder / f"sample-{index}-r{repeat}.pt", weights_only=True, map_location="cpu")
                assert sample["prompt"] == reference["prompt"]
                assert all(
                    torch.equal(sample[k], reference[k]) and torch.isfinite(sample[k]).all() for k in ("video", "audio")
                )
                number = position * 3 + repeat
                media = {k: decoded_digest(folder / f"pipeline-{number}.mp4", k) for k in ("video", "audio")}
                assert media == reference_media, (arm, number, "encoded repeat")
                raw_equal = None
                if reference_raw is not None:
                    actual = torch.load(folder / f"decoded-{number}.pt", weights_only=True, map_location="cpu")
                    raw_equal = all(torch.equal(actual[k], reference_raw[k]) for k in ("video", "audio"))
                    assert raw_equal and actual["sample_rate"] == 32000
                    del actual
                repeats.append(
                    dict(prompt=index, repeat=repeat, latent_exact=True, decoded_mp4_exact=True, raw_exact=raw_equal)
                )
                del sample
            del reference_raw, reference
        results[arm] = dict(
            **summary,
            model=model,
            attention=attention,
            repeatability=repeats,
            cross_run_original_control=controls_equal,
        )
        print(json.dumps(dict(arm=arm, mp4=summary["warm_median_mp4"], repeats="exact")), flush=True)
    quality = []
    for index in (3, 4):
        quality.append(
            dict(
                case=f"original-p{index}",
                original=read(old / f"denoiser-p{index}.json"),
                refit=read(root / f"quality-refit/denoiser-p{index}.json"),
                joint=read(root / f"quality-best/denoiser-p{index}.json"),
            )
        )
    for index in range(4):
        quality.append(
            dict(
                case=f"broader-p{index}",
                **{
                    k: read(root / f"{arm}/denoiser-p{index}.json")
                    for k, arm in (("original", "broad-fp4"), ("refit", "broad-refit"), ("joint", "broad-best"))
                },
            )
        )
    for case in quality:
        for model in ("original", "refit", "joint"):
            assert case[model]["reference_steps"] == case[model]["candidate_steps"] == 8
    report = dict(
        models=models,
        latency=results,
        quality=quality,
        failed_scheduling=read(root / "scheduling-failure.json"),
        scope="Six fixed prompt/seed pairs, not a population-quality estimate. Distances to BF16 are not perceptual rankings. Original p2 selected calibration only; it was part of the old calibration set. All videos here use excluded prompts.",
        source_sha256={
            str(p.resolve().relative_to(args.root / "nunchaku")): digest(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("refit_svdquant.py"),
                Path(__file__).with_name("select_svdquant_refit.py"),
            )
        },
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
