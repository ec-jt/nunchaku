"""Measure incremental precision errors; these distances are not perceptual rankings."""

import argparse
import json
import math
from pathlib import Path

import torch


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def distance(reference, candidate):
    reference, candidate = reference.float(), candidate.float()
    difference = candidate - reference
    return dict(
        exact=torch.equal(reference, candidate),
        relative_l2=float(difference.norm() / reference.norm().clamp_min(1e-12)),
        rmse=float(difference.square().mean().sqrt()),
        maximum=float(difference.abs().max()),
    )


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    study = a.root / "artifacts/student-quality"
    records = []
    for index in range(1, 5):
        paths = dict(
            native=study / f"smd8-modular/latents/sample-{index}-seed-{1000+index}.pt",
            port=study / f"smd-port-bf16/bf16/latents/sample-{index}.pt",
            vc=study / f"smd-port-bf16/vc/latents/sample-{index}.pt",
            fp4=study / f"smd-port-fp4/vc/latents/sample-{index}.pt",
            serving=study / f"serving-smd/sample-{index}-r0.pt",
        )
        latents = {name: load(path) for name, path in paths.items()}
        for name, sample in latents.items():
            assert sample["steps"] == sample["executed_steps"] == 8, name
            assert sample["seed"] == 1000 + index and sample["prompt"] == latents["native"]["prompt"]
            assert all(torch.isfinite(sample[key]).all() for key in ("video", "audio"))
        assert latents["fp4"]["quant_manifest_sha256"] == latents["serving"]["quant_manifest_sha256"]
        pairs = (("native", "port"), ("port", "vc"), ("vc", "fp4"), ("fp4", "serving"), ("native", "serving"))
        comparisons = {
            f"{left}_to_{right}": {key: distance(latents[left][key], latents[right][key]) for key in ("video", "audio")}
            for left, right in pairs
        }
        del latents
        rows = [json.loads(path.read_text()) for path in (study / "serving-smd").glob("pipeline-*.json")]
        number = min(row["repeat"] for row in rows if row["seed"] == 1000 + index)
        fp4_decode = load(study / f"serving-smd/decoded-{number}.pt")
        fp16_decode = load(study / f"serving-smd-fp16-decoder-{index}/decoded.pt")
        assert fp4_decode["video"].shape == fp16_decode["video"].shape
        mse, mae, maximum = [], [], 0.0
        for left, right in zip(fp16_decode["video"], fp4_decode["video"]):
            diff = left.float() - right.float()
            mse.append(float(diff.square().mean()))
            mae.append(float(diff.abs().mean()))
            maximum = max(maximum, float(diff.abs().max()))
        mean = sum(mse) / len(mse)
        decoder = dict(
            psnr_db=None if mean == 0 else 10 * math.log10(255**2 / mean),
            mae_8bit=sum(mae) / len(mae),
            max_abs_8bit=maximum,
            audio=distance(fp16_decode["audio"], fp4_decode["audio"]),
            note="Identical serving latents; FP16 stock versus FP4 resident decoder, before encoding.",
        )
        records.append(dict(index=index, comparisons=comparisons, fixed_latent_decoder=decoder))
        print(json.dumps(records[-1]), flush=True)
    a.output.write_text(
        json.dumps(
            dict(
                interpretation="Incremental numerical differences only. Different students must be reviewed for motion/content; latent distance is not a quality score.",
                records=records,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
