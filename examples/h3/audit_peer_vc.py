"""Aggregate paired latency, exact-byte trajectory checks and VC audio evidence."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from audit_runtime import pipeline_summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--skip-asr", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)
    folder = root / "artifacts/peer-vc-fusion"
    repo = root / "nunchaku"
    torch.set_num_threads(4)
    arms = ["baseline", "posix", "posix-gather", "vc-stable", "sol-vc-gather", "vc-gather", "preset-confirm"]
    pipelines, configurations, equality = {}, {}, []
    for arm in arms:
        summary = pipeline_summary(folder / arm)
        if summary is None:
            continue
        pipelines[arm] = summary
        metadata = json.loads((folder / arm / "sample-3-r1.json").read_text())
        configurations[arm] = {
            k: metadata.get(k)
            for k in (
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
        assert metadata["steps"] == metadata["executed_steps"] == 8
        for index in [3, 4]:
            paths = sorted((folder / arm).glob(f"sample-{index}-r*.pt"))
            if not paths:
                continue
            reference = torch.load(paths[0], map_location="cpu", weights_only=True)
            for path in paths[1:]:
                candidate = torch.load(path, map_location="cpu", weights_only=True)
                equality.append(
                    dict(
                        kind="repeat",
                        arm=arm,
                        index=index,
                        reference=paths[0].name,
                        candidate=path.name,
                        **{k: bool(torch.equal(reference[k], candidate[k])) for k in ["video", "audio"]},
                    )
                )
    for left, right, indices in [
        ("baseline", "posix", [3, 4]),
        ("baseline", "posix-gather", [3, 4]),
        ("vc-stable", "vc-gather", [3, 4]),
        ("sol-vc-gather", "preset-confirm", [3]),
    ]:
        if right not in pipelines:
            continue
        for index in indices:
            paths = [folder / arm / f"sample-{index}-r1.pt" for arm in [left, right]]
            x, y = [torch.load(path, map_location="cpu", weights_only=True) for path in paths]
            equality.append(
                dict(
                    kind="transport_identity",
                    reference=str(paths[0]),
                    candidate=str(paths[1]),
                    **{k: bool(torch.equal(x[k], y[k])) for k in ["video", "audio"]},
                )
            )
    assert equality and all(row["video"] and row["audio"] for row in equality), equality
    audio, transcripts = [], []
    recognizer, revision = None, None
    if not args.skip_asr:
        os.environ["HF_HOME"] = str(root / "work/hf-cache")
        os.environ["HF_HUB_OFFLINE"] = "1"
        from transformers import pipeline

        cache = root / "work/hf-cache/hub/models--openai--whisper-small"
        revision = (cache / "refs/main").read_text().strip()
        recognizer = pipeline(
            "automatic-speech-recognition", model=str(cache / "snapshots" / revision), device=0, dtype=torch.float16
        )
    for arm, repeat in [("vc-stable", 1), ("vc-stable", 4), ("sol-vc-gather", 1), ("sol-vc-gather", 4)]:
        if arm == "vc-stable":
            path = folder / arm / f"decoded-{repeat}.pt"
            decoded = torch.load(path, map_location="cpu", weights_only=True)
            wave = decoded["audio"].float()
            rate = decoded["sample_rate"]
            del decoded
        else:
            import av
            import numpy as np

            path = folder / arm / f"pipeline-{repeat}.mp4"
            with av.open(str(path)) as container:
                frames = list(container.decode(audio=0))
            assert frames and all(frame.sample_rate == 32000 and frame.format.name == "fltp" for frame in frames)
            wave = torch.from_numpy(np.concatenate([frame.to_ndarray() for frame in frames], axis=1))
            assert wave.shape[0] == 2
            rate = 32000
        audio.append(
            dict(
                file=str(path),
                shape=list(wave.shape),
                sample_rate=rate,
                source="raw decoder output" if arm == "vc-stable" else "exported MP4 audio",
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
        del wave
    evidence = {p.stem: json.loads(p.read_text()) for p in folder.glob("*.json") if p.name != "summary.json"}
    report = dict(
        accepted_prior_seconds=11.900642545,
        pipelines=pipelines,
        configurations=configurations,
        clip_equality=equality,
        audio_sanity=audio,
        asr=dict(
            revision=revision,
            rows=transcripts,
            expected_words_supplied=False,
            note="ASR and amplitude checks do not establish listening quality or lip sync.",
        ),
        evidence=evidence,
        source_sha256={
            str(p.relative_to(repo)): hashlib.sha256(p.read_bytes()).hexdigest()
            for pattern in ["examples/h3/*.py", "examples/h3/*.sh", "tests/test_h3*.py"]
            for p in repo.glob(pattern)
        },
        limitations=[
            "Two held-out T2VA prompts, warm requests only.",
            "Reference geometry and routes are guarded; full dedicated Ref2VA and VDN inference are unvalidated.",
            "Three-pass preparation begins after RoPE and retains the score-correction matrix.",
            "Private Nunchux kernels, weight allocation and MI355X fabric are not reproduced.",
        ],
    )
    Path(args.output).write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            dict(
                latency={k: v["warm_median_decoded_av"] for k, v in pipelines.items()},
                equality_passed=len(equality),
                audio=audio,
                asr=transcripts,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
