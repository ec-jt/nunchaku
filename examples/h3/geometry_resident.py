"""Isolated capture or early SMD intervention on actual 8-step VC serving."""

import os
from pathlib import Path

import benchmark_layout as layout
import benchmark_resident_pipeline as resident
import torch


def main():
    original = layout.sample
    capture = os.environ.get("H3_GEOMETRY_CAPTURE")
    weights = os.environ.get("H3_GEOMETRY_WEIGHTS")
    if bool(capture) == bool(weights) or os.environ["H3_ATTENTION"] != "vc":
        raise ValueError("Select exactly one geometry action with VC8")
    active = None

    def sample(model, condition, *args, **kw):
        nonlocal active
        if kw["steps"] != 8 or condition.get("refs") or not hasattr(model, "h3_smd_config"):
            raise ValueError("Only eight-step SMD T2VA is supported")
        if weights:
            from geometry_adapter import Intervention

            if active is None:
                active = Intervention(Path(weights), kw["devices"][0])
            return active.sample(original, model, condition, *args, **kw)
        if "limit_steps" in kw or int(os.environ["RANK"]) != 0:
            return original(model, condition, *args, **kw)
        trace = []

        def save(module, inputs, kwargs, out):
            k = kwargs["transformer_options"]["h3_step"]
            assert k == len(trace)
            trace.append(
                dict(
                    step=k,
                    video=inputs[0][0].cpu(),
                    audio=inputs[0][1].cpu(),
                    velocity=out[0].cpu(),
                    audio_velocity=out[1].cpu(),
                )
            )

        handle = model.register_forward_hook(save, with_kwargs=True)
        try:
            result = original(model, condition, *args, **kw)
        finally:
            handle.remove()
        assert len(trace) == 8
        torch.save(
            dict(seed=kw["seed"], prompt=condition["prompt"], steps=trace), Path(capture) / f"trace-{kw['seed']}.pt"
        )
        return result

    layout.sample = sample
    resident.main()


if __name__ == "__main__":
    main()
