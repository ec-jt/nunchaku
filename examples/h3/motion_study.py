"""Keep both calibrated exports and their benchmark results independent."""

import os


def path(root):
    variant = os.environ.get("H3_MOTION_EXPERIMENT", "aligned")
    if variant not in ("aligned", "energy"):
        raise ValueError("Choose aligned or energy")
    return root / "artifacts" / f"motion-{variant}"
