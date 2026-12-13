"""Audit matched native student inputs and reproduce the previous PDD controls."""

import argparse
import json
from pathlib import Path

import torch


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--primary-only", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    artifacts = a.root / "artifacts"
    study = artifacts / "student-quality"
    rows = []
    for base in ([1000] if a.primary_only else [1000, 2000]):
        for index in (1, 2, 3, 4):
            seed = base + index
            stem = f"sample-{index}-seed-{seed}"
            students = {name: load(study / f"{name}-modular/latents/{stem}.pt") for name in ("pdd8", "smd8")}
            half = "a" if index < 3 else "b"
            source = (
                artifacts / f"native-arithmetic/native50-{half}" if base == 1000 else study / f"native50-seed2-{half}"
            )
            teacher = load(source / f"latents/sample-{index}.pt")
            pdd, smd = students.values()
            assert all(x["seed"] == seed and x["prompt"] == teacher["prompt"] for x in students.values())
            assert pdd["conditioning_sha256"] == smd["conditioning_sha256"]
            assert pdd["first_forward_inputs"] == smd["first_forward_inputs"]
            native_input_receipt_exact = None
            if "first_forward_inputs" in teacher:
                assert teacher["conditioning_sha256"] == smd["conditioning_sha256"]
                native_input_receipt_exact = teacher["first_forward_inputs"] == smd["first_forward_inputs"]
                assert native_input_receipt_exact
            else:
                assert teacher["conditioning"] == str(artifacts / "bf16-quality/original-conditioning.pt")
            assert pdd["noise_sha256"] == smd["noise_sha256"] == teacher["noise_sha256"]
            assert teacher["steps"] == teacher["executed_steps"] == 50
            for x in students.values():
                assert x["steps"] == x["executed_steps"] == 8
                assert all(torch.isfinite(x[k]).all() and x[k].shape == teacher[k].shape for k in ("video", "audio"))
            previous_exact = None
            if base == 1000:
                previous = load(artifacts / f"bf16-quality/native-pdd8/latents/sample-{index}.pt")
                previous_exact = {k: torch.equal(previous[k], pdd[k]) for k in ("video", "audio")}
                assert all(previous_exact.values())
            rows.append(
                dict(
                    index=index,
                    seed=seed,
                    prompt=teacher["prompt"],
                    noise_exact=True,
                    student_conditioning_exact=True,
                    native_first_forward_receipt_exact=native_input_receipt_exact,
                    previous_pdd_exact=previous_exact,
                    teacher_source=str(source),
                    denoise_quality_control_seconds={
                        name: x["denoise_seconds"] for name, x in dict(native50=teacher, **students).items()
                    },
                    teacher_latent_relative_l2={
                        name: {
                            k: float((x[k].float() - teacher[k].float()).norm() / teacher[k].float().norm())
                            for k in ("video", "audio")
                        }
                        for name, x in students.items()
                    },
                )
            )
    report = dict(
        cases=rows,
        quality_ranking="Requires motion review; teacher latent error is descriptive, not a perceptual score.",
        timing_scope="Instrumented capacity-sharded native denoising; cached text, decode excluded. Not serving latency.",
    )
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(cases=len(rows), primary_pdd_exact=True, shared_initial_noise_exact=True)))


if __name__ == "__main__":
    main()
