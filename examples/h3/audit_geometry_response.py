"""How well does frozen-velocity addition predict the actual change in the final latent?"""

import argparse
import json
import math
from pathlib import Path

import torch
from geometry_adapter import INDICES, GeometryHead, features
from smd import sigma_grids
from train_motion import check_gate
from train_smd_recovery import digest


def compare(prediction, observed):
    a, b = [v.flatten().double() for v in (prediction, observed)]
    assert a.norm() > 0 and b.norm() > 0
    return dict(
        predicted_rms=float(a.square().mean().sqrt()),
        actual_rms=float(b.square().mean().sqrt()),
        cosine=float(torch.dot(a, b) / (a.norm() * b.norm())),
        projection_gain=float(torch.dot(a, b) / a.square().sum()),
        relative_error=float((a - b).norm() / b.norm()),
    )


def region(w):
    # Approximate support of the student hand crop. The VAE has a wider receptive field.
    x, y, _, _ = w["latent_box"]
    t = w["chunk"] * 5
    first, last = w["chunk_frames"]
    u, v, r, b = w["crop_box"]
    return (
        slice(None),
        slice(None),
        slice(t + (first + 3) // 4, t + math.ceil((last + 3) / 4)),
        slice(y + v // 16, y + math.ceil(b / 16)),
        slice(x + u // 16, x + math.ceil(r / 16)),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    study = parser.parse_args().root / "artifacts/early-geometry"
    torch.set_num_threads(4)

    def read(name):
        return json.loads((study / name).read_text())

    def load(name):
        return torch.load(study / name, weights_only=True, map_location="cpu")

    selection = read("training/selection.json")
    path = study / f"training/head-{selection['best_trained_iteration']}.pt"
    assert digest(path) == selection["sha256"]
    model = GeometryHead().eval()
    model.load_state_dict(load(path)["head"])
    grid = sigma_grids()[0]
    tracks, _ = check_gate(study.parent / "motion-aligned/gate-v5")
    rows = []
    for j, req in enumerate(read("requests.json")):
        if req["split"] != "validation":
            continue
        i = req["index"]
        trace = study / f"prefix/trace-{6100+i}.pt"
        assert digest(trace) == read("preview/checks.json")[str(i)]["trace_sha256"]
        states = load(trace)["steps"]
        a = load(f"baseline/sample-{i}-r0.pt")
        b = load(f"serving/sample-{j}-r0.pt")
        assert a["seed"] == b["seed"] == 6100 + i and a["prompt"] == b["prompt"]
        assert b["motion"]["sha256"] == selection["sha256"] and b["motion"]["applied_indices"] == list(INDICES)
        observed = b["video"].float() - a["video"].float()
        predicted = torch.zeros_like(observed)
        rms = []
        for k in INDICES:
            s = states[k]
            f = features(s["video"], s["velocity"], grid[k])
            delta = (grid[k + 1] - grid[k]) * model(f, k)
            rms.append(float(delta.square().mean().sqrt()))
            predicted += delta
        crops = {}
        for key, track in tracks.items():
            if track["index"] == i:
                bounds = region(track["window"])
                crops[key] = compare(predicted[bounds], observed[bounds])
        rows.append(dict(index=i, update_rms=rms, full=compare(predicted, observed), crops=crops))
    assert sorted(r["index"] for r in rows) == [8, 9, 10]
    data = dict(
        scope="Apply the trained head to the unmodified student's saved states on CPU. Hold future velocities fixed and sum Euler corrections. Compare against the actual SP7 endpoint delta. Includes CPU versus GPU arithmetic. Student window bounds are approximate. This checks the training approximation, not quality or agreement with teacher pixels.",
        rows=rows,
    )
    (study / "response.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for row in rows:
        print(row["index"], row["full"])


if __name__ == "__main__":
    main()
