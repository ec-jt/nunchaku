"""Keep both calibrated exports and their benchmark results independent."""

import os


def path(root):
    variant = os.environ.get("H3_MOTION_EXPERIMENT", "aligned")
    if variant == "rollout":
        return root / "artifacts" / "rollout-loss"
    if variant == "policy":
        return root / "artifacts" / "on-policy"
    if variant == "geometry":
        return root / "artifacts" / "early-geometry"
    if variant not in ("aligned", "energy"):
        raise ValueError("Choose aligned, energy, geometry, policy or rollout")
    return root / "artifacts" / f"motion-{variant}"
