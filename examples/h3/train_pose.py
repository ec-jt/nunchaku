"""Larger SVDQuant factor training on pose-verified, teacher-forced native50 hand clips."""

import argparse
import time
from pathlib import Path
from statistics import mean

import torch
from hand_detail_loss import FrozenHandDecoder, endpoint_anchor, latent_region_mask
from policy_common import load, read, save_json, sha
from pose_cache import FIRST, TEACHER, PoseSuffix
from pose_gate import screen
from pose_loss import alignment, paired_loss

# Visual review of the three-row sheets. Require an actual visible contour.
LABELS = {
    0: ["0-0", "0-1"],
    2: ["2-0", "2-1", "2-3", "2-4"],
    5: ["5-2", "5-3"],
    6: ["6-0", "6-1", "6-2"],
    8: ["8-0", "8-1", "8-2", "8-3"],
    9: ["9-0"],
    10: ["10-0", "10-1"],
}
TRAIN = (0, 2, 5, 6)
VALID = (8, 9, 10)
ORDERS = (TRAIN, (5, 0, 6, 2), (6, 5, 2, 0), (2, 6, 0, 5))
LR = (0.0003, 0.0003, 0.00015, 0.000075)


def check(folder):
    checks = read(folder / "pose-checks.json")
    assert checks["contract"] == sha(folder / "hidden/contract.json")
    for name, digest in checks["source"].items():
        assert sha(Path(__file__).with_name(name)) == digest
    pairs = {}
    for i, names in LABELS.items():
        p = folder / f"pairs-{i}.pt"
        assert sha(p) == read(folder / "hidden/contract.json")["rows"][str(i)]["pairs"]
        pairs[i] = load(p)
        for key in names:
            c = checks["windows"][key]
            r = pairs[i]["samples"][key]
            assert r["split"] == c["split"] == ("training" if i in TRAIN else "validation")
            assert c["forced"]["passed"] and not c["free"]["passed"]
            assert min(min(c[m]["deltas"].values()) for m in ("clean", "predicted")) > 1e-6
    return pairs


def train(root):
    d = root / "artifacts/pose-qat"
    out = d / "training"
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(751)
    pairs = check(d)
    run = PoseSuffix(root)
    decoder = FrozenHandDecoder(root, run.devices[1]).eval()
    named = {k: p for k, p in run.model.named_parameters() if p.requires_grad}
    assert len(named) == (50 - FIRST) * 8
    assert all(FIRST <= int(k.split(".")[1]) < 50 and k.endswith((".down", ".up")) for k in named)
    params = list(named.values())
    rms = [max(float(p.detach().square().mean().sqrt()), 1e-10) for p in params]
    opt = torch.optim.AdamW([dict(params=[p], lr=scale * LR[0]) for p, scale in zip(params, rms)], weight_decay=0)
    cfg = dict(
        train=TRAIN,
        validation=VALID,
        orders=ORDERS,
        lr=LR,
        labels=LABELS,
        first_block=FIRST,
        steps=8,
        vc_steps=8,
        rank=32,
        indices=[7],
        parameters=sum(p.numel() for p in params),
        base_sha256=sha(root / "models/h3-smd-native-best-r32/manifest.json"),
        gate_sha256=sha(d / "pose-checks.json"),
        source={
            s: sha(Path(__file__).with_name(s))
            for s in (
                "train_pose.py",
                "pose_cache.py",
                "pose_loss.py",
                "motion_suffix.py",
                "recovery_quant.py",
                "recovery_forward.py",
            )
        },
    )
    out.mkdir(exist_ok=False)
    save_json(out / "config.json", cfg)

    def log(**row):
        import json

        line = json.dumps(row, allow_nan=False)
        with (out / "progress.jsonl").open("a") as f:
            print(line, file=f)
        print(line, flush=True)

    def score(i, values, verify=False, retain=None):
        x, a = values
        teacher = run.records[i]["teacher"]
        vv = teacher["video"].to(x.device)
        clips = {}
        windows = []
        for k in LABELS[i]:
            r = pairs[i]["samples"][k]
            w = r["window"]
            windows.append(w)
            pred = decoder(x, w).cpu()
            if verify:
                assert torch.equal(pred, r["forced"]), k
            if retain is not None:
                retain[k] = pred.detach()
            clips[k] = paired_loss(pred, r["y"])
        mask = latent_region_mask(windows, x.device)
        hand = endpoint_anchor(x, vv, mask)
        full = endpoint_anchor(x, vv)
        # Preserve the quantized baseline's joint audio on the same teacher state.
        audio = endpoint_anchor(a, pairs[i]["values"][1].to(a.device))
        total = torch.stack(list(clips.values())).mean() + (hand + full + 2 * audio).cpu()
        assert torch.isfinite(total)
        row = dict(
            index=i,
            score=total.detach().item(),
            hand=hand.detach().item(),
            full=full.detach().item(),
            audio=audio.detach().item(),
            crops={k: v.detach().item() for k, v in clips.items()},
        )
        return total, row

    @torch.no_grad()
    def validate(step):
        scores = []
        outputs = {}
        crops = {}
        for i in VALID:
            pred = run(TEACHER + i)
            _, row = score(i, pred, step == 0, crops)
            actual = run(i)
            outputs[i] = {k: v.cpu() for k, v in zip(("video", "audio"), actual)}
            row["free_drift"] = {k: float(endpoint_anchor(v, run.baseline[i][k]).sqrt()) for k, v in outputs[i].items()}
            if not step:
                assert max(row["free_drift"].values()) == 0
            scores.append(row)
        val = mean(r["score"] for r in scores)
        log(validation_iteration=step, mean=val, rows=scores)
        torch.save(crops, out / f"crops-{step}.pt")
        if step:
            torch.save(
                dict(config=cfg, step=step, parameters={k: v.detach().cpu().bfloat16() for k, v in named.items()}),
                out / f"factors-{step}.pt",
            )
            torch.save(outputs, out / f"validation-{step}.pt")
        return val

    print("parameters", cfg["parameters"], flush=True)
    with torch.no_grad():
        for i in TRAIN + VALID:
            values = run(TEACHER + i)
            assert all(torch.equal(x.cpu(), y) for x, y in zip(values, pairs[i]["values"], strict=True))
            _, row = score(i, values, verify=True)
            log(replay_exact=True, **row)
    baseline = validate(0)
    step = 0
    trials = []
    for lr, order in zip(LR, ORDERS, strict=True):
        assert set(order) == set(TRAIN)
        for group, scale in zip(opt.param_groups, rms):
            group["lr"] = scale * lr
        for i in order:
            start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            step += 1
            total, row = score(i, run(TEACHER + i))
            total.backward()
            assert all(p.grad is None for p in decoder.parameters())
            for p, scale in zip(params, rms):
                assert p.grad is not None
                p.grad.mul_(scale)
            norms = [
                float(
                    torch.nn.utils.clip_grad_norm_([v for v in params if v.device == dev], 1, error_if_nonfinite=True)
                )
                for dev in sorted({v.device for v in params}, key=str)
            ]
            assert all(x > 0 for x in norms)
            opt.step()
            log(iteration=step, seconds=time.perf_counter() - start, gradient_norms=norms, **row)
            del total
        trials.append((validate(step), step))
    best, selected = min(trials)
    details = {}
    for step in (0, selected):
        entries = {}
        for key, x in load(out / f"crops-{step}.pt").items():
            y = pairs[int(key.split("-")[0])]["samples"][key]["y"]
            entries[key] = dict(**screen(x, y), alignment=alignment(x, y), mse=float((x - y).square().mean()))
        details[step] = entries
    save_json(out / "post-checks.json", details)
    sel = dict(
        best_trained_iteration=selected,
        baseline=baseline,
        best_trained=best,
        trials=trials,
        promoted=False,
        sha256=sha(out / f"factors-{selected}.pt"),
    )
    save_json(out / "selection.json", sel)
    log(**sel)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    train(p.parse_args().root)
