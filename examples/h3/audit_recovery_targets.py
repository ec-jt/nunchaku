"""Audit native50 supervision, eight-step modality grids and disjoint data splits."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from smd import sigma_grids


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--partial", action="store_true", help="Check completed teachers while capture is still running")
    a = p.parse_args()
    torch.set_num_threads(4)
    study = a.root / "artifacts/smd-qat"
    conditions = torch.load(study / "recovery-conditioning.pt", weights_only=True)
    review = torch.load(a.root / "artifacts/bf16-quality/original-conditioning.pt", weights_only=True)
    assert len(conditions) == 6
    assert [c["split"] for c in conditions] == ["training"] * 4 + ["validation"] * 2
    assert not {c["prompt"] for c in conditions} & {c["prompt"] for c in review}
    grids = sigma_grids("cpu")
    rows = []
    for path in sorted(study.glob("native50-training-*/sample-*-targets.pt")):
        target = torch.load(path, weights_only=True)
        teacher = target["teacher"]
        index, seed = teacher["index"], teacher["seed"]
        assert seed == 5100 + index and teacher["prompt"] == conditions[index]["prompt"]
        assert teacher["arm"] == "native50" and teacher["identity"]["adapter"] is None
        assert teacher["steps"] == teacher["executed_steps"] == 50 and teacher["cfg"] == 1
        assert teacher["task"] == "t2va"
        final = torch.load(path.with_name(f"sample-{index}.pt"), weights_only=True)
        rng = torch.Generator(device="cpu").manual_seed(seed)
        noise = [torch.randn((1, 24, 37, 48, 84), generator=rng), torch.randn((1, 32, 2, 207), generator=rng)]
        assert len(target["states"]) == 9
        velocity_rms = {}
        for axis, (name, grid) in enumerate(zip(("video", "audio"), grids)):
            assert torch.equal(target[f"{name}_sigmas"], grid)
            assert torch.equal(target["states"][0][axis], noise[axis])
            assert digest(noise[axis]) == teacher["noise_sha256"][name]
            assert torch.equal(target["states"][-1][axis], final[name])
            assert all(x[axis].shape == noise[axis].shape and torch.isfinite(x[axis]).all() for x in target["states"])
            values = [
                (target["states"][i + 1][axis] - target["states"][i][axis]) / (grid[i + 1] - grid[i]) for i in range(8)
            ]
            assert all(torch.isfinite(v).all() for v in values)
            velocity_rms[name] = [float(v.square().mean().sqrt()) for v in values]
        assert teacher["conditioning_sha256"] == {k: digest(conditions[index][k]) for k in ("context", "tags")}
        rows.append(
            dict(
                index=index,
                seed=seed,
                split=conditions[index]["split"],
                teacher_steps=50,
                student_steps=8,
                initial_noise_exact=True,
                teacher_endpoint_exact=True,
                modality_grids_exact=True,
                velocity_rms=velocity_rms,
                target_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    assert len({r["index"] for r in rows}) == len(rows)
    if not a.partial:
        assert {r["index"] for r in rows} == set(range(6))
    a.output.write_text(
        json.dumps(dict(complete=len(rows) == 6, cases=rows, review_prompts_disjoint=True), indent=2) + "\n"
    )
    print(json.dumps(dict(targets=len(rows), complete=len(rows) == 6, all_checks_pass=True)), flush=True)


if __name__ == "__main__":
    main()
