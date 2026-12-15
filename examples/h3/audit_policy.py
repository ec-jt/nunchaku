"""Measure how much of a fitted velocity edit survives a fresh eight-step rollout."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from policy_common import INDICES, MODALITIES, TRAIN, VALID, load, prefix, query, read, rows, save_json, sha
from smd import sigma_grids


def change(a, b):
    return float((a - b).norm() / a.norm().clamp_min(1e-10))


def compare(a, b):
    return dict(
        cosine=float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0)),
        observed_to_linear=float(b.norm() / a.norm().clamp_min(1e-10)),
    )


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    root = p.parse_args().root
    torch.set_num_threads(4)
    study = root / "artifacts/on-policy"
    sel = read(study / "training/selection.json")
    j = sel["best_trained_iteration"]
    assert sha(study / f"fit-{j}/head.pt") == sel["sha256"]
    head = load(study / f"fit-{j}/head.pt")
    report = []
    for i in TRAIN + VALID:
        initial = load(prefix(root, 0, i))["steps"]
        new = load(prefix(root, j, i))["steps"]
        refreshed = load(prefix(root, 1, i))["steps"]
        data = load(study / f"rollout-0/examples-{i}.pt")["features"]
        base, selected = [load(study / f"capture-{r}/sample-{i}-r0.pt") for r in (0, j)]
        old = load(study.parent / f"early-geometry/baseline/sample-{i}-r0.pt")
        record = dict(index=i, split="training" if i in TRAIN else "validation")
        for n, field, grid in zip(MODALITIES, ("velocity", "audio_velocity"), sigma_grids()):
            assert torch.equal(base[n], old[n])
            for trace, clip in [(initial, base), (new, selected)]:
                for k, s in enumerate(trace):
                    end = trace[k + 1][n] if k < 7 else clip[n]
                    # Round once as in the sampler's fused FP32 multiply-add.
                    val = torch.add(s[n].double(), s[field].double(), alpha=float(grid[k + 1] - grid[k])).float()
                    assert torch.equal(val, end)
            # Each local comparison uses the rows sampled at that step.
            arm = head[n]
            per_step = []
            for k in INDICES:
                a, b = [query(k, trace[k])[n] for trace in (initial, refreshed)]
                assert not torch.equal(a, b)
                t, u = [load(study / f"query-{r}/i{i}-k{k}.pt")[n] for r in (0, 1)]
                control_residual = rows(initial[k][field], n) - t
                first_residual = rows(refreshed[k][field], n) - u
                initial_mse = float(control_residual.square().mean())
                refreshed_mse = float(first_residual.square().mean())
                ex = data[k][n]
                ids = ex["ids"]
                pred = -F.linear(ex["x"], arm["merged"] - arm["base"]) * (grid[k + 1] - grid[k])
                live = rows(new[k + 1][n] - initial[k + 1][n], n)[ids]
                final = rows(selected[n] - base[n], n)[ids]
                per_step.append(
                    dict(
                        index=k,
                        query_shift=change(a, b),
                        teacher_shift=change(t, u),
                        all_rows_base_mse=initial_mse,
                        all_rows_round1_mse=refreshed_mse,
                        all_rows_round1_ratio=refreshed_mse / initial_mse,
                        local_to_accumulated=compare(pred, live),
                        local_to_final=compare(pred, final),
                    )
                )
            record[n] = dict(endpoint_change=change(base[n], selected[n]), per_step=per_step)
        report.append(record)
        print(i, record["video"]["endpoint_change"], record["audio"]["endpoint_change"], flush=True)
    save_json(
        study / "response.json",
        dict(
            selection=sel,
            rows=report,
            scope="Full-row velocity errors compare the control and first fit against their respective moving midpoint targets. Each local Euler edit uses the selected fit on the original state at sampled rows. Accumulated and final changes include all edits and subsequent interactions.",
        ),
    )


if __name__ == "__main__":
    main()
