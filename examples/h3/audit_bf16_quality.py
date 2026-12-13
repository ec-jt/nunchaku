"""Check paired inputs, workload and provenance for the BF16 quality review."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    args = p.parse_args()
    root = Path(args.root)
    a = root / "artifacts"
    new = a / "bf16-quality"
    torch.set_num_threads(4)

    def load(path):
        return torch.load(path, weights_only=True, map_location="cpu")

    original = load(new / "original-conditioning.pt")
    structured = load(new / "structured-conditioning.pt")
    repeat = {}
    for name in ("original", "bf16"):
        first, second = (load(new / f"{name}-conditioning{s}.pt") for s in ("", "-repeat"))
        assert len(first) == len(second) == 5
        for x, y in zip(first, second, strict=True):
            assert x["prompt"] == y["prompt"]
            assert torch.equal(x["context"], y["context"])
            assert torch.equal(x["tags"], y["tags"])
        repeat[name] = dict(prompts=5, context_exact=True, tags_exact=True)
    digest = (new / "bf16-encoder.sha256").read_text().split()[0]
    assert digest == "600d567f6a9629c8574e8e7041b199bdd9c59a986afa7906910a81919610607d"
    rows = []
    for index in range(1, 5):
        group = "face-watch" if index in (1, 4) else "instruments"
        current = a / "svdquant-quality/broad-bf16/bf16" if index < 3 else a / "fusion-acceptance/quality-ablation/bf16"
        full = (
            new / ("base50-speech" if index == 1 else "base50-guitar") / "latents" if index < 3 else a / "bf16-heldout"
        )
        for arm, folder, steps, condition in (
            ("current", current, 8, original[index]),
            ("base50", full, 50, original[index]),
            ("bf16_text", new / f"pdd8-bf16te-{group}/latents", 8, original[index]),
            ("structured", new / f"pdd8-structured-{group}/latents", 8, structured[index]),
        ):
            path = folder / f"sample-{index}.pt"
            sample = load(path)
            assert (sample["width"], sample["height"], sample["frames"], sample["steps"], sample["seed"]) == (
                1344,
                768,
                124,
                steps,
                1000 + index,
            )
            assert sample.get("executed_steps", steps) == steps and sample["cfg"] == 1.0
            assert sample["prompt"] == condition["prompt"]
            assert sample["attention"] == "ComfyUI BF16 default"
            assert not sample.get("quant_dir") and not sample.get("svdq_dir")
            assert bool(sample.get("pdd")) == (steps == 8)
            if steps == 8:
                assert sample["pdd"]["nfe"] == 8
                assert (
                    sample["pdd"]["adapter_sha256"]
                    == "0b29be7042d883970eb0c20774a9ba03d95669ed80a721bb4d21be8ea0d0a196"
                )
            for key in ("video", "audio"):
                assert torch.isfinite(sample[key]).all()
            rows.append(
                dict(
                    index=index,
                    arm=arm,
                    steps=steps,
                    seed=sample["seed"],
                    prompt=sample["prompt"],
                    source=str(path),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    finite=True,
                    denoise_seconds=sample["denoise_seconds"],
                    video_shape=list(sample["video"].shape),
                    audio_shape=list(sample["audio"].shape),
                )
            )
    result = dict(
        scope="Quality controls; concurrent two-GPU capacity runs, not serving latency or a perceptual score.",
        inputs_repeat=repeat,
        bf16_encoder_sha256=digest,
        encoder_differences=json.loads((new / "encoder-differences.json").read_text()),
        adaln=json.loads((new / "adaln-audit/audit.json").read_text()),
        samples=rows,
    )
    (new / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(samples=len(rows), inputs_repeat=repeat, finite=True)))


if __name__ == "__main__":
    main()
