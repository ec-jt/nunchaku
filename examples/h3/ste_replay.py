"""Check exported joint corrections against the pre-render training measurement."""

import argparse
from pathlib import Path

import torch
from hand_detail_loss import FrozenHandDecoder
from policy_common import VALID, load, read, save_json, sha
from rollout_gate import verify
from ste_objective import objective, target
from train_rollout import error


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    root = parser.parse_args().root
    study = root / "artifacts/ste-rollout"
    pairs = verify(root)
    device = torch.device("cuda", 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    decoder = FrozenHandDecoder(root, device).eval()
    decision = read(study / "joint/decision.json")
    reference = {r["index"]: r for r in decision["best"]["rows"]}
    result = {}
    for j, q in enumerate(read(study / "requests.json")):
        if q["arm"] != "joint" or q["split"] != "validation":
            continue
        i = q["index"]
        artifact = study / f"serving/sample-{j}-r0.pt"
        data = load(artifact)
        assert data["motion"]["sha256"] == sha(study / "joint/export.pt")
        assert data["motion"]["request"] == q and data["seed"] == 6100 + i
        base = load(study / f"joint/endpoint-{i}.pt")
        drift = {k: error(data[k].to(device), base[k].to(device)) for k in ("video", "audio")}
        scores = {}
        for key, pair in pairs.items():
            if pair["index"] == i:
                ref = target(pair["student"], pair["teacher"], pair["track"])
                crop = decoder(data["video"].to(device), pair["window"]).cpu()
                scores[key] = objective(crop, ref).item()
        expected = reference[i]
        assert set(scores) == set(expected["crops"])
        differences = [abs(y - expected[k + "_drift"]) for k, y in drift.items()] + [
            abs(y - expected["crops"][k]) for k, y in scores.items()
        ]
        result[i] = dict(
            index=i, sha256=sha(artifact), drift=drift, crops=scores, max_abs_metric_error=max(differences)
        )
    assert set(result) == set(VALID)
    save_json(study / "joint-replay.json", result)
    assert max(r["max_abs_metric_error"] for r in result.values()) < 1e-6


if __name__ == "__main__":
    main()
