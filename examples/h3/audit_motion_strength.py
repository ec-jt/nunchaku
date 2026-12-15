"""Replay fractions of the exported motion update in the actual BF16 factor format."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch
from hand_detail_loss import FrozenHandDecoder, endpoint_anchor
from motion_loss import loss, targets
from motion_suffix import KEYS, Suffix
from train_motion import check_gate
from train_smd_recovery import digest


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    study = root / "artifacts/motion-aligned"
    output = study / "strength.json"
    pairs, _ = check_gate(study / "gate-v5")
    refs = {k: targets(r["student"], r["teacher"], r["track"]) for k, r in pairs.items() if r["split"] == "validation"}
    run = study / "training"
    selection = json.loads((run / "selection.json").read_text())
    step = selection["best_trained_iteration"]
    checkpoint = run / f"factors-{step}.pt"
    assert digest(checkpoint) == selection["sha256"]
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    config = payload["config"]
    assert config["gate_sha256"] == digest(study / "gate-v5/gate.json")
    assert config["hidden_sha256"] == digest(study / "hidden/contract.json")
    valid = config["validation"]
    assert valid == [8, 9, 10]
    exported = torch.load(run / f"validation-{step}.pt", weights_only=True, map_location="cpu")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    suffix = Suffix(root)
    decoder = FrozenHandDecoder(root, suffix.devices[1])
    named = {k: v for k, v in suffix.model.named_parameters() if v.requires_grad}
    assert len(named) == 64 and named.keys() == payload["parameters"].keys()
    start = {k: p.detach().cpu().bfloat16() for k, p in named.items()}
    size = sum(v.numel() for v in start.values())
    results = []
    for alpha in (0.0, 1 / 256, 1 / 64, 1 / 16, 1 / 4, 1 / 2, 1.0):
        changed = 0
        for k, p in named.items():
            a = start[k]
            b = payload["parameters"][k]
            # Interpolate the deployed factors, then round once, before packing.
            fresh = torch.lerp(a.float(), b.float(), alpha).bfloat16()
            changed += int((a != fresh).sum())
            p.copy_(fresh)
        rows = []
        for i in valid:
            values = suffix(i)
            if alpha in (0.0, 1.0):
                fixture = (exported if alpha else suffix.baseline)[i]
                assert all(torch.equal(v.cpu(), fixture[k]) for v, k in zip(values, KEYS))
            anchors = {k: endpoint_anchor(v, suffix.baseline[i][k].to(v.device)) for v, k in zip(values, KEYS)}
            tracks = {}
            for key, ref in refs.items():
                pair = pairs[key]
                if pair["index"] == i:
                    x = decoder(values[0], pair["window"]).cpu()
                    tracks[key] = loss(x, ref)[0]
            score = torch.stack(list(tracks.values())).mean() + 2 * sum(anchors.values()).cpu()
            assert torch.isfinite(score)
            rows.append(
                dict(
                    index=i,
                    score=float(score),
                    tracks={k: float(v) for k, v in tracks.items()},
                    anchors={k: float(v) for k, v in anchors.items()},
                )
            )
        value = mean(r["score"] for r in rows)
        result = dict(alpha=alpha, changed=changed, share=changed / size, mean=value, rows=rows)
        results.append(result)
        print(json.dumps(result, allow_nan=False), flush=True)
    assert abs(results[0]["mean"] - selection["baseline"]) < 1e-6
    assert abs(results[-1]["mean"] - selection["best_trained"]) < 1e-6
    output.write_text(
        json.dumps(
            dict(
                scope="Post-training interpolation in exported factor space, followed by BF16 rounding. Same selection set and objective. No additional optimization or serving timings.",
                selection=selection,
                entries=size,
                endpoint_latents_exact=True,
                results=results,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
