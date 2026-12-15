"""Keep both calibrated exports and their benchmark results independent."""

import os


def path(root):
    variant = os.environ.get("H3_MOTION_EXPERIMENT", "aligned")
    if variant == "pose":
        return root / "artifacts" / "pose-qat"
    if variant == "ste":
        return root / "artifacts" / "ste-rollout"
    if variant == "rollout":
        return root / "artifacts" / "rollout-loss"
    if variant == "policy":
        return root / "artifacts" / "on-policy"
    if variant == "geometry":
        return root / "artifacts" / "early-geometry"
    if variant not in ("aligned", "energy"):
        raise ValueError("Choose aligned, energy, geometry, policy, rollout, ste or pose")
    return root / "artifacts" / f"motion-{variant}"
