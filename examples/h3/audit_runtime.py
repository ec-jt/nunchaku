"""Collect warm latency, numerical identity and audio evidence after timed work."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
from pathlib import Path

import torch


def read(path):
    return json.loads(path.read_text())


def pipeline_summary(directory):
    rows = sorted((read(p) for p in directory.glob("pipeline-*.json")), key=lambda r: r["repeat"])
    if not rows:
        return None
    seen = set()
    warm = []
    for row in rows:
        if row["seed"] in seen:
            warm.append(row)
        seen.add(row["seed"])
    if not warm:
        return None
    return dict(
        requests=len(rows),
        warm_requests=len(warm),
        warm_median_decoded_av=statistics.median(r["to_decoded_av_seconds"] for r in warm),
        warm_range_decoded_av=[
            min(r["to_decoded_av_seconds"] for r in warm),
            max(r["to_decoded_av_seconds"] for r in warm),
        ],
        warm_median_mp4=statistics.median(r["to_mp4_seconds"] for r in warm),
        warm_median_denoise=statistics.median(r["denoise_seconds"] for r in warm),
        median_stages={k: statistics.median(r["stages_seconds"][k] for r in warm) for k in warm[0]["stages_seconds"]},
        peak_memory_bytes=max(r["peak_memory_bytes"] for r in rows),
        aux_peak_memory_bytes=max(r.get("aux_peak_memory_bytes", 0) for r in rows),
        total_gpus=rows[0].get("total_gpus"),
        samples=rows,
        warmup_rule="Eight denoising evaluations; discard first full request for each prompt. Startup and raw evidence export excluded.",
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--skip-asr", action="store_true")
    a = p.parse_args()
    root = Path(a.root)
    folder = root / "artifacts/nunchux-runtime"
    repo = root / "nunchaku"
    torch.set_num_threads(4)
    arms = [
        "baseline-480-sp1",
        "resident-768-sp7-smoke",
        "resident-768-sp7-ipc",
        "final-sp7",
        "final-sp4",
        "final-sp7-events",
        "final-sp7-sol-vc",
        "final-sp7-vc",
        "final-preset-check",
        "resident-single-480-expandable",
    ]
    pipelines = {arm: summary for arm in arms if (summary := pipeline_summary(folder / arm)) is not None}
    pipelines["previous-calibrated-sp8"] = pipeline_summary(root / "artifacts/delta-fourtune-vc/pipeline-baseline-sp8")
    configurations = {}
    for arm in arms:
        path = folder / arm / "sample-3-r1.json"
        if path.exists():
            sample = read(path)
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
                )
            }
    equality = []
    for arm in ["final-sp7", "final-sp4", "final-sp7-events", "final-sp7-sol-vc", "final-sp7-vc"]:
        if not (folder / arm).exists():
            continue
        for index in [3, 4]:
            paths = sorted((folder / arm).glob(f"sample-{index}-r*.pt"))
            if not paths:
                continue
            baseline = torch.load(paths[0], weights_only=True)
            for path in paths[1:]:
                candidate = torch.load(path, weights_only=True)
                equality.append(
                    dict(
                        arm=arm,
                        index=index,
                        reference=paths[0].name,
                        candidate=path.name,
                        **{k: bool(torch.equal(baseline[k], candidate[k])) for k in ["video", "audio"]},
                    )
                )
    checks = [
        ("resident-768-sp7-smoke/sample-3-r1.pt", "final-sp7/sample-3-r1.pt"),
        ("final-sp7/sample-3-r1.pt", "final-sp7-events/sample-3-r1.pt"),
        ("final-sp7/sample-4-r1.pt", "final-sp7-events/sample-4-r1.pt"),
        ("final-sp7-events/sample-3-r1.pt", "final-preset-check/sample-3-r1.pt"),
    ]
    for left, right in checks:
        if not (folder / left).exists() or not (folder / right).exists():
            continue
        x, y = [torch.load(folder / path, weights_only=True) for path in [left, right]]
        equality.append(
            dict(reference=left, candidate=right, **{k: bool(torch.equal(x[k], y[k])) for k in ["video", "audio"]})
        )
    audio = []
    transcripts = []
    recognizer = None
    revision = None
    if not a.skip_asr:
        os.environ["HF_HOME"] = str(root / "work/hf-cache")
        os.environ["HF_HUB_OFFLINE"] = "1"
        from transformers import pipeline

        cache = root / "work/hf-cache/hub/models--openai--whisper-small"
        revision = (cache / "refs/main").read_text().strip()
        recognizer = pipeline(
            "automatic-speech-recognition", model=str(cache / "snapshots" / revision), device=0, dtype=torch.float16
        )
    for repeat in [1, 4]:
        path = folder / f"final-sp7/decoded-{repeat}.pt"
        if not path.exists():
            continue
        decoded = torch.load(path, weights_only=True)
        wave = decoded["audio"].float()
        audio.append(
            dict(
                file=str(path),
                shape=list(wave.shape),
                sample_rate=decoded["sample_rate"],
                finite=bool(torch.isfinite(wave).all()),
                rms=float(wave.square().mean().sqrt()),
                peak=float(wave.abs().max()),
                clipping_fraction=float((wave.abs() > 1).float().mean()),
            )
        )
        if repeat == 4 and recognizer is not None:
            from scipy.signal import resample_poly

            mono = resample_poly(wave.mean(0).numpy(), 1, 2).astype("float32")
            gain = min(50.0, 0.1 / max(float((mono**2).mean() ** 0.5), 1e-6))
            result = recognizer(
                {"raw": mono * gain, "sampling_rate": 16000},
                generate_kwargs={"language": "en", "task": "transcribe", "max_new_tokens": 64},
            )
            transcripts.append(dict(file=str(path), text=result["text"], gain=gain))
        del decoded, wave
    evidence = {}
    for name in [
        "repeatability",
        "repeatability-stable",
        "clip-repeatability",
        "ipc-transport",
        "ipc-events-v3",
        "ipc-final",
        "vc-runtime-124",
        "vc-runtime-243-v5",
        "fast-profile/summary",
        "decoder-sp7-stable/results",
        "decoder-sp7-uint8/results",
    ]:
        path = folder / (name + ".json")
        if path.exists():
            evidence[name] = read(path)
    report = dict(
        pipeline=pipelines,
        configurations=configurations,
        selected_default="final-sp7-events",
        selected_preset="bash examples/h3/run_nunchux_fast.sh NEW_OUTPUT",
        software=dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            comfy_commit=subprocess.check_output(
                ["git", "-C", str(root / "ComfyUI"), "rev-parse", "HEAD"], text=True
            ).strip(),
        ),
        tests=(folder / "final-tests-cleanup.log").read_text().splitlines()[-1],
        clip_equality=equality,
        audio_sanity=audio,
        asr=dict(
            revision=revision,
            rows=transcripts,
            expected_words_supplied=False,
            note="No listening or lip-sync assessment.",
        ),
        evidence=evidence,
        source_sha256={
            str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
            for pattern in ["examples/h3/*.py", "examples/h3/*.sh", "examples/h3/vc_sm120/*.h", "tests/test_h3*.py"]
            for p in repo.glob(pattern)
        },
        limitations=[
            "Warm single-request T2VA measurements on two held-out prompts.",
            "Dedicated Ref2VA and VDN Ref2VA-like remain preserved but unvalidated.",
            "Private Nunchux weights, attention and cloud schedule are unavailable.",
            "Atomic baseline variability prevents claiming identity to an arbitrary prior nondeterministic clip.",
        ],
    )
    Path(a.output).write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            dict(
                latency={k: v["warm_median_decoded_av"] for k, v in pipelines.items() if v},
                clip_equality=equality,
                audio=audio,
                asr=transcripts,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
