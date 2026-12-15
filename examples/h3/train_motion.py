"""Gate-locked, motion-aligned calibration of SMD8's final eight blocks on step 8."""

import argparse
import json
import math
import time
from pathlib import Path
from statistics import mean

import torch
from hand_detail_loss import FrozenHandDecoder, endpoint_anchor
from motion_suffix import KEYS, START, Suffix
from train_smd_recovery import digest


def check_gate(path):
    receipt = json.loads((path / "gate.json").read_text())
    if not receipt["passed"] or receipt["optimizer_steps"] != 0:
        raise ValueError("Pre-training motion checks did not pass")
    for name, sha in receipt["inputs_sha256"].items():
        if digest(Path(__file__).with_name(name)) != sha:
            raise ValueError(f"Motion supervision changed after gate: {name}")
    if digest(path / "pairs.pt") != receipt["pairs_sha256"]:
        raise ValueError("Changed training pairs")
    data = torch.load(path / "pairs.pt", weights_only=True, map_location="cpu")
    assert len(data) == len(receipt["rows"]) == 10
    for key, row in receipt["rows"].items():
        assert data[key]["split"] == row["split"] and data[key]["index"] == row["index"]
        for view in ("native", "served"):
            scores = row[view]
            for variant in ("box_3", "box_7", "trail_25pct", "trail_50pct", "double_edge"):
                if any(scores[variant][k] <= scores["original"][k] + 1e-6 for k in ("loss", "detail")):
                    raise ValueError(f"Failed pre-training check {key} {view} {variant}")
    return data, receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--gate", type=Path, required=True)
    p.add_argument("--energy-gate", type=Path, help="Use the separately screened motion energy objective")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--lr", type=float, default=0.00045)
    a = p.parse_args()
    data, receipt = check_gate(a.gate)
    if a.energy_gate:
        from motion_energy import loss, targets
        from probe_motion_energy import checked

        checked(a.energy_gate, a.gate)
    else:
        from motion_loss import loss, targets

    a.output.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(1317)
    run = Suffix(a.root)
    assert receipt["baseline"]["baseline_sha256"] == digest(
        run.path.parent / "hand-detail/training-latent/baseline-outputs.pt"
    )
    train = sorted({r["index"] for r in data.values() if r["split"] == "training"})
    valid = sorted({r["index"] for r in data.values() if r["split"] == "validation"})
    assert train == [0, 2, 5, 6] and valid == [8, 9, 10]
    decoder = FrozenHandDecoder(a.root, run.devices[1])
    refs = {k: targets(r["student"], r["teacher"], r["track"]) for k, r in data.items()}
    named = {n: p for n, p in run.model.named_parameters() if p.requires_grad}
    assert len(named) == 64 and all(int(k.split(".")[1]) >= START and k.endswith((".down", ".up")) for k in named)
    params = list(named.values())
    scales = [max(float(x.detach().square().mean().sqrt()), 1e-10) for x in params]
    opt = torch.optim.AdamW([dict(params=[x], lr=a.lr * scale) for x, scale in zip(params, scales)], weight_decay=0)
    # Each round covers four scenes. The ring track can have zero target gain
    # and remains a preservation control alongside the two moving nail tracks.
    orders = [[0, 2, 5, 6], [5, 0, 6, 2], [6, 5, 2, 0]]
    config = dict(
        train=train,
        validation=valid,
        orders=orders,
        lr=a.lr,
        first_block=START,
        steps=8,
        vc_steps=8,
        rank=32,
        loss="Equal track mean per scene plus 2x unchanged video and 2x unchanged audio relative MSE",
        base_sha256=digest(a.root / "models/h3-smd-native-best-r32/manifest.json"),
        hidden_sha256=digest(run.cache / "contract.json"),
        gate_sha256=digest(a.gate / "gate.json"),
        source={
            x: digest(Path(__file__).with_name(x))
            for x in (
                "motion_suffix.py",
                "train_motion.py",
                "motion_loss.py",
                "recovery_quant.py",
                "recovery_forward.py",
            )
        },
    )
    if a.energy_gate:
        config["energy_gate_sha256"] = digest(a.energy_gate)
        config["source"]["motion_energy.py"] = digest(Path(__file__).with_name("motion_energy.py"))
    (a.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    def report(row):
        line = json.dumps(row, allow_nan=False)
        with (a.output / "progress.jsonl").open("a") as f:
            f.write(line + "\n")
        print(line, flush=True)

    def objective(i, values, verify=False):
        track_losses = {}
        anchors = {k: endpoint_anchor(value, run.baseline[i][k].to(value.device)) for value, k in zip(values, KEYS)}
        for key, pair in data.items():
            if pair["index"] != i:
                continue
            # Keep full crop on decoder GPU except the small differentiable RGB interior.
            prediction = decoder(values[0], pair["window"]).cpu()
            if verify and not torch.equal(prediction, pair["student"]):
                raise ValueError(f"Crop replay changed: {key}")
            track_losses[key] = loss(prediction, refs[key])[0]
        score = torch.stack(list(track_losses.values())).mean() + 2 * sum(anchors.values()).cpu()
        if not torch.isfinite(score):
            raise ValueError("Nonfinite loss")
        record = dict(
            index=i,
            score=float(score.detach()),
            track_losses={k: float(v.detach()) for k, v in track_losses.items()},
            anchors={k: float(v.detach()) for k, v in anchors.items()},
        )
        return score, record

    @torch.no_grad()
    def validate(step):
        rows = []
        outputs = {}
        for i in valid:
            values = run(i)
            _, row = objective(i, values, verify=step == 0)
            rows.append(row)
            outputs[i] = {k: v.cpu() for k, v in zip(KEYS, values)}
        val = mean(r["score"] for r in rows)
        report(dict(validation_iteration=step, mean=val, rows=rows))
        if step:
            torch.save(
                dict(config=config, step=step, parameters={k: v.detach().cpu().bfloat16() for k, v in named.items()}),
                a.output / f"factors-{step}.pt",
            )
            torch.save(outputs, a.output / f"validation-{step}.pt")
        return val

    # Do not enter the optimizer until every cached suffix replay matches deployed latents and cropped pixels.
    with torch.no_grad():
        for i in train + valid:
            values = run(i)
            assert all(torch.equal(v.cpu(), run.baseline[i][k]) for k, v in zip(KEYS, values))
            _, row = objective(i, values, True)
            report(dict(replay_exact=True, **row))
    baseline = validate(0)
    best = float("inf")
    step = 0
    for order in orders:
        for i in order:
            t = time.perf_counter()
            step += 1
            opt.zero_grad(set_to_none=True)
            values = run(i)
            objective_value, record = objective(i, values, verify=step == 1)
            objective_value.backward()
            if any(x.grad is not None for x in decoder.parameters()):
                raise RuntimeError("Frozen decoder changed")
            for x, scale in zip(params, scales):
                if x.grad is None:
                    raise RuntimeError("Missing factor gradient")
                x.grad.mul_(scale)
            norms = [
                float(
                    torch.nn.utils.clip_grad_norm_([v for v in params if v.device == dev], 1, error_if_nonfinite=True)
                )
                for dev in {v.device for v in params}
            ]
            if not any(norms) or not all(math.isfinite(g) for g in norms):
                raise RuntimeError("Invalid gradient")
            opt.step()
            report(dict(iteration=step, seconds=time.perf_counter() - t, gradient_norms=norms, **record))
            del values, objective_value
        val = validate(step)
        if val < best:
            best, selected = val, step
    report(dict(selected=selected, best=best, baseline=baseline))
    selection = dict(
        best_trained_iteration=selected,
        best_trained=best,
        baseline=baseline,
        promoted=False,
        sha256=digest(a.output / f"factors-{selected}.pt"),
    )
    (a.output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")


if __name__ == "__main__":
    main()
