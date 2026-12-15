"""Evaluate the deployed FP4 model at the stored native50 states. No teacher inference."""

import os
from pathlib import Path

import benchmark_layout as layout
import torch
from smd import sigma_grids
from train_smd_recovery import digest

ACTIVE = (0, 2, 5, 6, 8, 9, 10)


def load_target(folder, index):
    path = folder / ("native50-a" if index in (0, 2, 8, 9) else "native50-b") / f"sample-{index}-targets.pt"
    record = torch.load(path, map_location="cpu", weights_only=True)
    assert record["format"] == "h3_native50_to_smd8_trajectory_v1"
    grids = sigma_grids()
    assert all(torch.equal(g, record[k + "_sigmas"]) for g, k in zip(grids, ("video", "audio")))
    assert len(record["states"]) == 9
    t = record["teacher"]
    assert t["arm"] == "native50" and t["seed"] == 6100 + index and t["executed_steps"] == 50
    return record["states"], path


def main():
    d = Path(os.environ["H3_GEOMETRY_PAIRS"])
    original = layout.sample
    rank = int(os.environ["RANK"])

    def sample(model, condition, *args, **kw):
        if "limit_steps" in kw:
            return original(model, condition, *args, **kw)
        idx = kw["seed"] - 6100
        if idx not in ACTIVE or kw["steps"] != 8 or not hasattr(model, "h3_smd_config") or condition.get("refs"):
            raise ValueError("Expected curated SMD8 case")
        states, path = load_target(d.parent.parent / "hand-detail", idx)
        device = kw["devices"][0]
        outputs = []

        def before(module, inputs, kwargs):
            k = kwargs["transformer_options"]["h3_step"]
            if k == 0:
                assert all(torch.equal(v.to(device), x) for v, x in zip(states[0], inputs[0]))
            return ([v.to(device) for v in states[k]], *inputs[1:]), kwargs

        def after(module, inputs, kwargs, out):
            if rank == 0:
                k = kwargs["transformer_options"]["h3_step"]
                assert len(outputs) == k
                assert torch.equal(inputs[0][0].cpu(), states[k][0])
                outputs.append(out[0].detach().cpu())

        h = model.register_forward_pre_hook(before, with_kwargs=True)
        g = model.register_forward_hook(after, with_kwargs=True)
        try:
            result = original(model, condition, *args, **kw)
        finally:
            h.remove()
            g.remove()
        if rank == 0:
            assert len(outputs) == 8 and all(torch.isfinite(x).all() for x in outputs)
            torch.save(
                dict(
                    velocity=outputs, seed=kw["seed"], index=idx, prompt=condition["prompt"], target_sha256=digest(path)
                ),
                d / f"prediction-{idx}.pt",
            )
        # The sampler's free-running accumulator is meaningless under teacher forcing.
        del result["video"], result["audio"]
        result["teacher_forced"] = True
        return result

    layout.sample = sample
    layout.main()


if __name__ == "__main__":
    main()
