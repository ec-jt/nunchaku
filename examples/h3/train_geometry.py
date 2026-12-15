"""Fit an early video velocity residual on teacher-forced native50 trajectories.

Each example contains predictions from the real deployed FP4 model on four
teacher states. We accumulate their Euler interval errors and decode once
against the same native hand. This surrogate holds later velocities fixed.
Only separate free-running SP7 renders can establish an inference gain.
"""

import argparse
import json
import math
import time
from pathlib import Path
from statistics import mean

import torch
from geometry_adapter import INDICES, GeometryHead, features
from geometry_gate import inputs, source
from geometry_loss import loss, reference
from geometry_pairs import ACTIVE, load_target
from hand_detail_loss import FrozenHandDecoder
from smd import sigma_grids
from train_smd_recovery import digest


def read(path):
    return json.loads(path.read_text())


def check(study, gate):
    data = read(study / "gate.json")
    if (
        not data["passed"]
        or data["updates"] != 0
        or data["source"] != source()
        or data["gate_sha256"] != digest(gate / "gate.json")
    ):
        raise ValueError("Repeat the pre-training objective checks")
    if len(data["rows"]) != 10:
        raise ValueError("Incomplete hand tracks")
    for row in data["rows"].values():
        if len(row) != 8 or not all(
            t["damaged"] > t["halfway"] > t["restored"] and t["descent"] > 0 and t["contour"] > 1e-6
            for t in row.values()
        ):
            raise ValueError("Failed controlled motion or contour check")
    return data


@torch.no_grad()
def cache(root, decoder, device):
    study = root / "artifacts/early-geometry"
    pairs, records, gate = inputs(root)
    receipt = check(study, gate)
    grid = sigma_grids(device)[0]
    data, hashes = {}, {}
    base = digest(root / "models/h3-smd-native-best-r32/manifest.json")
    for idx in ACTIVE:
        states, path = load_target(study.parent / "hand-detail", idx)
        inputs_path = study / f"pairs/prediction-{idx}.pt"
        pred = torch.load(inputs_path, map_location="cpu", weights_only=True)
        meta = read(study / f"forced/sample-{idx}-r0.json")
        assert meta["teacher_forced"] and meta["layout"] == "sp7" and meta["attention"]["backend"] == "vc"
        assert meta["executed_steps"] == 8 and meta["transport"] == "int8_ipc_events"
        assert meta["quant_manifest_sha256"] == base
        assert meta["seed"] == pred["seed"] == 6100 + idx
        assert pred["target_sha256"] == digest(path) == receipt["trajectories"][str(idx)]
        assert pred["prompt"] == records[idx]["teacher"]["prompt"]
        z = states[-1][0].to(device)
        hashes[idx] = digest(inputs_path)
        keys = [k for k, r in pairs.items() if r["index"] == idx]
        for key in keys:
            r = pairs[key]
            w = r["teacher_window"]
            clean = r["teacher"].to(device)
            if not torch.equal(clean, decoder(z, w)):
                raise ValueError(f"Native decoder identity changed for {key}")
            x0, y0, x1, y1 = w["latent_box"]
            t = w["chunk"] * 5
            crop = (slice(t, t + 7), slice(y0, y1), slice(x0, x1))
            a, b, c, d = w["crop_box"]
            start, end = w["chunk_frames"]
            region = (
                slice((start + 3) // 4, math.ceil((end + 3) / 4)),
                slice(b // 16, math.ceil(d / 16)),
                slice(a // 16, math.ceil(c / 16)),
            )
            local = dict(w, chunk=0, latent_box=[0, 0, 16, 16])
            z0 = z[(slice(None), slice(None), *crop)].contiguous()
            assert torch.equal(clean, decoder(z0, local))
            data[key] = dict(
                idx=idx,
                split=r["split"],
                features={},
                residual={},
                crop=crop,
                region=region,
                window=local,
                endpoint=z0,
                track=r["track"],
                ref=reference(clean, r["track"]),
            )
        for k in INDICES:
            x = states[k][0].to(device)
            v = pred["velocity"][k].to(device).float()
            dt = grid[k + 1] - grid[k]
            velocity_error = v - (states[k + 1][0].to(device) - x) / dt
            f = features(x, v, grid[k])
            for key in keys:
                item = data[key]
                item["features"][k] = f[(slice(None), *item["crop"], slice(None))].clone()
                item["residual"][k] = velocity_error[(slice(None), slice(None), *item["crop"])].clone()
    return data, base, hashes


def predict(head, pair, grid):
    z = pair["endpoint"]
    velocities = []
    corrections = []
    for k in INDICES:
        corr = head(pair["features"][k], k)
        err = pair["residual"][k]
        region = (slice(None), slice(None), *pair["region"])
        # Normalize against the original step's interval mismatch on the hand.
        scale = err[region].square().mean().clamp_min(1e-6)
        velocities.append((err + corr)[region].square().mean() / scale)
        corrections.append(corr.square().mean())
        z = z + (grid[k + 1] - grid[k]) * (err + corr)
    return z, torch.stack(velocities), torch.stack(corrections)


def measure(head, pair, grid, decoder):
    z, v, c = predict(head, pair, grid)
    pixels = decoder(z, pair["window"])
    shape, terms = loss(pixels, pair["track"], pair["ref"])
    denom = pair.get("initial", shape.detach().clamp_min(1e-5))
    objective = 0.6 * shape / denom + 0.4 * v.mean() + 0.5 * c.mean()
    if not torch.isfinite(objective):
        raise RuntimeError("Non-finite geometry loss")
    row = dict(
        index=pair["idx"],
        objective=float(objective.detach()),
        paired=float(shape.detach()),
        velocity=v.detach().tolist(),
        correction_rms=c.detach().sqrt().tolist(),
        terms={k: float(t.detach()) for k, t in terms.items()},
    )
    return objective, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(34190)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", 0)
    study = args.root / "artifacts/early-geometry"
    decoder = FrozenHandDecoder(args.root, device)
    grid = sigma_grids(device)[0]
    data, base, hashes = cache(args.root, decoder, device)
    head = GeometryHead().to(device)
    train = [k for k, r in data.items() if r["split"] == "training"]
    valid = [k for k, r in data.items() if r["split"] == "validation"]
    assert {data[k]["idx"] for k in train} == {0, 2, 5, 6} and {data[k]["idx"] for k in valid} == {8, 9, 10}
    args.output.mkdir()
    config = dict(
        train=train,
        validation=valid,
        steps=8,
        vc_steps=8,
        indices=INDICES,
        parameters=sum(p.numel() for p in head.parameters()),
        gate_sha256=digest(study / "gate.json"),
        source_sha256=digest(Path(__file__)),
        base_sha256=base,
        inputs=hashes,
        lr=0.003,
        epochs=12,
        seed=34190,
        objective="60% relative decoded paired loss + 40% relative interval video MSE + 0.5 mean squared correction",
    )
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    def report(row):
        s = json.dumps(row, allow_nan=False)
        with (args.output / "progress.jsonl").open("a") as f:
            f.write(s + "\n")
        print(s, flush=True)

    @torch.no_grad()
    def validate(it):
        rows = {k: measure(head, data[k], grid, decoder)[1] for k in valid}
        value = mean(mean(r["objective"] for r in rows.values() if r["index"] == i) for i in (8, 9, 10))
        report(dict(validation_iteration=it, mean=value, rows=rows))
        if it:
            torch.save(
                dict(config=config, iteration=it, head={k: v.cpu() for k, v in head.state_dict().items()}),
                args.output / f"head-{it}.pt",
            )
        return value

    with torch.no_grad():
        for k, pair in data.items():
            _, row = measure(head, pair, grid, decoder)
            assert min(row["velocity"]) > 0.99999 and max(row["correction_rms"]) == 0 and row["paired"] > 0
            pair["initial"] = row["paired"]
            report(dict(initial_track=k, **row))
    initial = validate(0)
    opt = torch.optim.AdamW(head.parameters(), lr=config["lr"], weight_decay=0.01)
    total = len(train) * config["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, total, eta_min=0.00025)
    best = float("inf")
    it = 0
    for epoch in range(config["epochs"]):
        for index in torch.randperm(len(train)).tolist():
            it += 1
            key = train[index]
            opt.zero_grad(set_to_none=True)
            start = time.perf_counter()
            value, row = measure(head, data[key], grid, decoder)
            value.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True))
            assert norm > 0 and not any(x.grad is not None for x in decoder.parameters())
            opt.step()
            scheduler.step()
            report(dict(iteration=it, track=key, seconds=time.perf_counter() - start, grad=norm, **row))
        if (epoch + 1) % 2 == 0:
            score = validate(it)
            if score < best:
                best, selected = score, it
    selection = dict(
        best_trained_iteration=selected,
        best_trained=best,
        baseline=initial,
        promoted=False,
        sha256=digest(args.output / f"head-{selected}.pt"),
    )
    (args.output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(selection)


if __name__ == "__main__":
    main()
