"""Entry point isolated from the production preset and from reference modes."""

import os
from pathlib import Path

import benchmark_layout as layout
import benchmark_resident_pipeline as resident
from rollout_adapter import Adapter, check


def main():
    original = layout.sample
    training = os.environ.get("H3_ROLLOUT_TRAIN")
    checkpoint = os.environ.get("H3_ROLLOUT_HEAD")
    if bool(training) == bool(checkpoint):
        raise ValueError("Choose either training or paired inference")
    active = None

    def sample(model, condition, *args, **kw):
        nonlocal active
        check(condition, kw, model)
        if training:
            if "limit_steps" in kw:
                return original(model, condition, *args, **kw)
            from train_rollout import train

            assert kw["seed"] == 6100
            train(Path(training), model, kw["devices"][0])
            return original(model, condition, *args, **kw)
        if active is None:
            active = Adapter(Path(checkpoint), kw["devices"][0])
            if os.environ.get("H3_ROLLOUT_PROBE") == "1":
                import gc

                import torch
                from probe_rollout import probe

                assert "limit_steps" in kw
                probe(Path(checkpoint).parents[1], model, kw["devices"][0], active)
                gc.collect()
                torch.cuda.empty_cache()
        return active.sample(original, model, condition, *args, **kw)

    layout.sample = sample
    if training:
        layout.main()
    else:
        resident.main()


if __name__ == "__main__":
    main()
