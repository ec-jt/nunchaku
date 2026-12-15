"""Diagnostic entry point, unavailable on either reference route."""

import os
from pathlib import Path

import benchmark_layout as layout
from rollout_adapter import check


def main():
    original = layout.sample
    study = Path(os.environ["H3_STE_STUDY"])
    checkpoint = os.environ.get("H3_STE_HEAD")
    active = None
    joint = None

    def sample(model, condition, *args, **kw):
        nonlocal active, joint
        check(condition, kw, model)
        if checkpoint:
            from rollout_adapter import Adapter as JointAdapter
            from ste_adapter import Adapter

            if active is None:
                import gc

                import torch
                from ste_balanced import probe

                assert "limit_steps" in kw
                probe(study, model, kw["devices"][0])
                gc.collect()
                torch.cuda.empty_cache()
                active = Adapter(Path(checkpoint), kw["devices"][0])
                joint = JointAdapter(study / "joint/export.pt", kw["devices"][0])
            request = condition["motion_request"]
            if request["arm"] == "joint" and "limit_steps" not in kw:
                mapped = dict(condition, motion_request=dict(request, arm="motion"))
                result = joint.sample(original, model, mapped, *args, **kw)
                result["motion"]["request"] = request
                return result
            return active.sample(original, model, condition, *args, **kw)
        if "limit_steps" not in kw:
            from train_ste import train

            assert kw["seed"] == 6100
            train(study, model, kw["devices"][0])
        return original(model, condition, *args, **kw)

    layout.sample = sample
    if checkpoint:
        import benchmark_resident_pipeline as resident

        resident.main()
    else:
        layout.main()


if __name__ == "__main__":
    main()
