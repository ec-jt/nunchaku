"""Re-check the loss on fresh candidate pixels separately from serving repeatability."""

import argparse
import json
from pathlib import Path

VARIANTS = ("box_3", "box_7", "trail_25pct", "trail_50pct", "double_edge")


def check(rows):
    if set(rows) != {"8-0", "9-0", "10-0", "10-1"}:
        raise ValueError("Incomplete validation set")
    failures = []
    noise_count = 0
    for track, row in rows.items():
        if "degradation" in row:
            values = row["degradation"]
            if row["noise_count"] != 30:
                raise ValueError("Incomplete noise screen")
            noise_count += row["noise_count"]
            if not row["minimum_noise_penalty"] > 1e-6:
                failures.append(dict(track=track, variant="noise", delta=row["minimum_noise_penalty"]))
        else:
            values = {key: min(row[key]["change"], row[key]["detail_change"]) for key in VARIANTS}
        for variant in VARIANTS:
            if not values[variant] > 1e-6:
                failures.append(dict(track=track, variant=variant, delta=values[variant]))
    return dict(
        passed=not failures, perturbations=len(rows) * len(VARIANTS), noise_samples=noise_count, failures=failures
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    study = parser.parse_args().study
    report = check(json.loads((study / "serving-audit.json").read_text())["validation"])
    (study / "post-training-checks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)
    raise SystemExit(0 if report["passed"] else 1)
