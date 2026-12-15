"""Compare teacher-forced and free student inputs and FP4 predictions, without training."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from geometry_pairs import ACTIVE, load_target
from smd import sigma_grids
from train_smd_recovery import digest


def relative(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-9))


def summarize(rows):
    values = {}
    for key in ("video_state_relative", "audio_state_relative", "video_velocity_relative", "state_gap_over_interval"):
        values[key] = [mean(row["steps"][i][key] for row in rows) for i in range(8)]
    return values


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    study = parser.parse_args().root / "artifacts/early-geometry"

    def read(name):
        return json.loads((study / name).read_text())

    def load(name):
        return torch.load(study / name, weights_only=True, map_location="cpu")

    torch.set_num_threads(4)
    config = read("training/config.json")
    traces = read("preview/checks.json")
    validation = {int(name.split("-")[0]) for name in config["validation"]}
    video_grid, _ = sigma_grids()
    rows = []
    for i in ACTIVE:
        path = study / f"pairs/prediction-{i}.pt"
        trace = study / f"prefix/trace-{6100+i}.pt"
        assert digest(path) == config["inputs"][str(i)]
        assert digest(trace) == traces[str(i)]["trace_sha256"]
        forced = load(path)
        current = load(trace)
        teacher, source = load_target(study.parent / "hand-detail", i)
        assert forced["target_sha256"] == digest(source)
        assert current["seed"] == forced["seed"] == 6100 + i and forced["prompt"] == current["prompt"]
        steps = []
        for k, state in enumerate(current["steps"]):
            video, audio = teacher[k]
            if not k:
                assert torch.equal(state["video"], video) and torch.equal(state["audio"], audio)
            dt = video_grid[k + 1] - video_grid[k]
            gap = (state["video"] - video).float().norm()
            actual_interval = state["velocity"].float().norm() * dt.abs()
            steps.append(
                dict(
                    step=k + 1,
                    video_state_relative=relative(state["video"], video),
                    audio_state_relative=relative(state["audio"], audio),
                    video_velocity_relative=relative(state["velocity"], forced["velocity"][k]),
                    state_gap_over_interval=float(gap / actual_interval),
                )
            )
        assert len(steps) == 8
        rows.append(dict(index=i, validation=i in validation, steps=steps))
    report = dict(
        scope="Free FP4 versus teacher-forced FP4 at the same SMD sigmas, before correction. Relative L2 uses the teacher state or the FP4 prediction at that teacher state as denominator. The state gap is also compared to the size of a free Euler update. Includes joint audio conditioning and FP4 execution effects. Neither prediction is a native teacher query on the student's trajectory. Distance is not quality.",
        validation=summarize([r for r in rows if r["validation"]]),
        training=summarize([r for r in rows if not r["validation"]]),
        rows=rows,
    )
    (study / "input-gap.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["validation"])


if __name__ == "__main__":
    main()
