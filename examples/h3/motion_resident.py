"""Optional SP7 final-step intervention and exact seven-step prefix capture."""

import os
from pathlib import Path

import benchmark_layout as layout
import benchmark_resident_pipeline as resident
import torch


def main():
    original = layout.sample
    capture = os.environ.get("H3_MOTION_CAPTURE")
    factors = os.environ.get("H3_MOTION_FACTORS")
    if bool(capture) == bool(factors):
        raise ValueError("Choose one of capture or trained factors")
    active = None

    def sample(model, condition, *args, **kw):
        nonlocal active
        if kw["steps"] != 8 or condition.get("refs"):
            raise RuntimeError("The intervention is restricted to eight-step T2VA")
        if factors:
            if active is None:
                from motion_factors import FinalFactors

                active = FinalFactors(model, Path(factors))
            if "limit_steps" in kw and os.environ.get("H3_MOTION_EXPERIMENT") == "pose":
                return original(model, condition, *args, **kw)
            request = condition.get("motion_request")
            enabled = True if request is None else request["arm"] == "motion"
            if request is not None:
                kw["seed"] = request["seed"]
            active.enabled = enabled
            try:
                result = original(model, condition, *args, **kw)
                if active.switched != enabled:
                    raise RuntimeError("Incorrect factor schedule")
                result["motion"] = dict(
                    enabled=enabled,
                    iteration=active.step if enabled else 0,
                    sha256=active.sha if enabled else None,
                    request=request,
                )
                if os.environ.get("H3_MOTION_EXPERIMENT") == "pose":
                    result["motion"]["applied_indices"] = [7] if active.switched else []
                return result
            finally:
                active.reset()
        if capture and "limit_steps" not in kw and int(os.environ["RANK"]) == 0:

            def before(module, inputs, kwargs):
                if kwargs["transformer_options"]["h3_step"] == 7:
                    x = inputs[0]
                    torch.save(
                        dict(video=x[0].cpu(), audio=x[1].cpu(), seed=kw["seed"], prompt=condition["prompt"]),
                        Path(capture) / f"prefix-{kw['seed']}.pt",
                    )

            hook = model.register_forward_pre_hook(before, with_kwargs=True)
            try:
                return original(model, condition, *args, **kw)
            finally:
                hook.remove()
        return original(model, condition, *args, **kw)

    layout.sample = sample
    resident.main()


if __name__ == "__main__":
    main()
