"""Verify interleaved SP7 serving, compare validation tensors and inspect motion loss sensitivity."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

import motion_study
import torch
from probe_motion import raw_crop
from train_smd_recovery import digest


def read(path):
    return json.loads(path.read_text())


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def difference(x, y):
    return float((x.float() - y.float()).norm() / y.float().norm().clamp_min(1e-9))


def vhash(x):
    return hashlib.sha256(x.contiguous().numpy()).hexdigest()


def pci(path):
    seen = {i: [] for i in range(8)}
    with path.open() as stream:
        rows = csv.reader(stream)
        next(rows)
        for time, index, util, gen, width in rows:
            if int(util.strip().removesuffix("%").strip()) >= 50:
                seen[int(index)].append((int(gen), int(width)))
    return [
        dict(
            index=i,
            loaded=len(values),
            links=[list(link) for link in sorted(set(values))],
            all_gen4_x16=bool(values) and all(a == (4, 16) for a in values),
        )
        for i, values in seen.items()
    ]


def summarize(rows):
    summary = {}
    for arm in ["control", "motion"]:
        samples = [
            r
            for r in rows
            if r["request"]["arm"] == arm and r["request"]["split"] == "review" and r["request"]["repeat"] > 0
        ]
        assert len(samples) == 16
        times = [r["mp4_seconds"] for r in samples]
        summary[arm] = dict(
            warm=len(times),
            median=median(times),
            mean=mean(times),
            minimum=min(times),
            maximum=max(times),
            median_denoise=median(r["denoise_seconds"] for r in samples),
            per_seed={
                seed: median(r["mp4_seconds"] for r in samples if r["request"]["seed"] == seed)
                for seed in sorted({r["request"]["seed"] for r in samples})
            },
        )
    matches = [b - a for a, b in zip(summary["control"]["per_seed"].values(), summary["motion"]["per_seed"].values())]
    summary["median_paired_delta"] = median(matches)
    summary["faster_seeds"] = sum(t < 0 for t in matches)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    d = motion_study.path(a.root)
    policy = d.name == "on-policy"
    ste = d.name == "ste-rollout"
    pose = d.name == "pose-qat"
    rollout = ste or d.name == "rollout-loss"
    geometry = rollout or policy or d.name == "early-geometry"
    energy = d.name == "motion-energy"
    if energy or geometry or pose:
        from motion_energy import targets
        from probe_motion_energy import evaluate as evaluate_energy

        rng = torch.Generator().manual_seed(3719)
    else:
        from motion_loss import targets
        from probe_motion import evaluate
    train = d / "training"
    run = d / "serving"
    sel = read(train / "selection.json")
    step = sel["best_trained_iteration"]
    prefix = "head" if geometry else "factors"
    assert digest(train / f"{prefix}-{step}.pt") == sel["sha256"]
    requests = read(d / "requests.json")
    old = d.parent / "hand-detail"
    deployed = None if geometry and not rollout else load(train / f"validation-{step}.pt")
    gate = (d.parent / "motion-aligned" if geometry or pose else d) / "gate-v5"
    pairs = load(gate / "pairs.pt")
    assert digest(gate / "pairs.pt") == read(gate / "gate.json")["pairs_sha256"]
    assert len(requests) == (78 if ste else 51)
    original = load(d.parent / "bf16-quality/original-conditioning.pt")
    validation = load(old / "conditioning.pt")
    config = read(train / "config.json")
    if pose:
        assert config["indices"] == [7] and config["first_block"] == 34
        assert config["steps"] == config["vc_steps"] == 8
        assert config["gate_sha256"] == digest(d / "pose-checks.json")
        previous = read(d.parent / "ste-rollout/serving-audit.json")
        prior_hashes = {
            (r["request"]["seed"], r["request"]["repeat"]): r["sha256"]
            for r in previous["rows"]
            if r["request"]["arm"] == "control"
        }
        assert requests == [r["request"] for r in previous["rows"] if r["request"]["arm"] != "joint"]
    if geometry:
        if ste:
            assert config["indices"] in ([3, 4, 5, 6, 7], [7]) and config["applied_indices"] == [7]
        else:
            assert config["indices"] == [3, 4, 5, 6]
        if policy:
            assert config["vc_steps"] == config["steps"] == 8
            assert digest(d / f"fit-{step}/head.pt") == sel["sha256"]
        else:
            assert config["gate_sha256"] == digest(d / "gate.json")
        prior_run = "early-geometry" if policy else "motion-energy"
        if rollout:
            prior_run = "rollout-loss" if ste else "on-policy"
            assert config["vc_steps"] == config["steps"] == 8
        previous = read(d.parent / prior_run / "serving-audit.json")
        assert [q for q in requests if q["arm"] != "joint"] == [r["request"] for r in previous["rows"]]
        prior_hashes = {
            (r["request"]["seed"], r["request"]["repeat"]): r["sha256"]
            for r in previous["rows"]
            if r["request"]["arm"] == "control"
        }
        if ste:
            joint_sha = digest(d / "joint/export.pt")
    assert energy == ("energy_gate_sha256" in config)
    if energy:
        assert config["energy_gate_sha256"] == digest(d.parent / "motion-aligned/energy-gate.json")
    base_hash = config["base_sha256"]
    rows, flags, scores = [], [], {}
    reference = {}
    data = {}
    runtime = None
    for j, request in enumerate(requests):
        arm, seed, i, repeat = [request[k] for k in ("arm", "seed", "index", "repeat")]
        sample = load(run / f"sample-{j}-r0.pt")
        result = read(run / f"pipeline-{j}.json")
        decoded = load(run / f"decoded-{j}.pt")
        clip = run / f"pipeline-{j}.mp4"
        assert request == sample["motion"]["request"]
        if ste and arm != "joint":
            for field in ("applied_indices", "feature_indices"):
                indices = config["applied_indices" if field == "applied_indices" else "indices"]
                assert sample["motion"][field] == (indices if arm == "motion" else [])
        assert sample["motion"]["enabled"] == (arm != "control")
        expected_sha = sel["sha256"] if arm == "motion" else None
        if arm == "joint":
            assert ste
            expected_sha = joint_sha
        assert sample["motion"]["sha256"] == expected_sha
        assert sample["seed"] == result["seed"] == seed
        assert (
            sample["prompt"]
            == result["prompt"]
            == (original if request["split"] == "review" else validation)[i]["prompt"]
        )
        assert sample["steps"] == sample["executed_steps"] == 8 and sample["attention"]["backend"] == "vc"
        assert (
            sample["quant_manifest_sha256"] == base_hash
            and sample["layout"] == "sp7"
            and sample["transport"] == "int8_ipc_events"
        )
        assert sample["world_size"] == 7 and result["total_gpus"] == 8 and result["export_backend"] == "nvenc"
        if runtime is None:
            runtime = sample["runtime_options"]
        assert runtime == sample["runtime_options"]
        assert all(torch.isfinite(v[k]).all() for k in ["audio", "video"] for v in (sample, decoded))
        hashes = {
            f"{label}_{k}": vhash(v[k])
            for label, v in (("latent", sample), ("raw", decoded))
            for k in ("audio", "video")
        }
        hashes["mp4"] = digest(clip)
        key = (arm, seed)
        if key in reference:
            for k, v in hashes.items():
                if v != reference[key][k]:
                    flags.append(dict(position=j, failed=k))
        else:
            reference[key] = hashes
        row = dict(
            position=j,
            request=request,
            mp4_seconds=result["to_mp4_seconds"],
            denoise_seconds=sample["denoise_seconds"],
            sha256=hashes,
        )
        if geometry or pose:
            applied = sample["motion"]["applied_indices"]
            motion_indices = config["applied_indices"] if ste else config["indices"]
            assert applied == {"control": [], "motion": motion_indices, "joint": [3, 4, 5, 6]}[arm]
            row["applied_indices"] = applied
            if arm == "control" and row["sha256"] != prior_hashes[seed, repeat]:
                flags.append(dict(position=j, failed="prior_control_hashes"))
        if arm == "joint":
            if request["split"] == "review" and repeat == 0:
                data[key] = j
            rows.append(row)
            continue
        if request["split"] == "validation":
            if policy:
                replay = load(d / f"capture-{step}/sample-{i}-r0.pt")
                row["selection_replay_exact"] = {k: torch.equal(sample[k], replay[k]) for k in ("video", "audio")}
                if not all(row["selection_replay_exact"].values()):
                    flags.append(dict(position=j, failed="validation_replay"))
            if deployed is not None:
                exact = {k: torch.equal(sample[k], deployed[i][k]) for k in ["audio", "video"]}
                row["selection_replay_exact"] = exact
                if not all(exact.values()):
                    flags.append(dict(position=j, failed="validation_replay"))
            for name, pair in pairs.items():
                if pair["index"] == i:
                    target = targets(pair["student"], pair["teacher"], pair["track"])
                    rgb = raw_crop(decoded["video"], pair["window"])
                    scores[name] = (
                        evaluate_energy(rgb, target, rng) if energy or geometry or pose else evaluate(rgb, target)
                    )
        elif repeat == 0:
            if arm == "control":
                prior = old / "control-opening" if seed < 2000 else d.parent / "student-quality/serving-smd-seed2"
                before = load(prior / f"sample-{i}-r0.pt")
                row["prior_exact"] = {k: torch.equal(sample[k], before[k]) for k in ["audio", "video"]}
                if not all(row["prior_exact"].values()):
                    flags.append(dict(position=j, failed="prior"))
            data[key] = j
        rows.append(row)

    def compare(seed, candidate):
        c, m = [data[arm, seed] for arm in ("control", candidate)]
        before, after = [load(run / f"sample-{j}-r0.pt") for j in (c, m)]
        u, v = [load(run / f"decoded-{j}.pt") for j in (c, m)]
        if ste and candidate == "motion":
            assert torch.equal(before["audio"], after["audio"]) and torch.equal(u["audio"], v["audio"])
        mse = (
            sum((x.float() - y.float()).square().sum().item() for x, y in zip(u["video"].split(8), v["video"].split(8)))
            / u["video"].numel()
        )
        return dict(
            seed=seed,
            latent_relative_l2={k: difference(after[k], before[k]) for k in ("audio", "video")},
            raw_psnr_vs_control=10 * math.log10(255**2 / max(mse, 1e-12)),
            waveform_relative_l2=difference(v["audio"], u["audio"]),
        )

    seeds = sorted({s for arm, s in data})
    receipt = dict(
        selection=sel,
        warm_rule="Exclude the first of each three calls per seed and checkpoint. Exclude validation.",
        timing=summarize(rows),
        issues=flags,
        pcie=pci(d / "links.csv"),
        rows=rows,
        checks=[compare(s, "motion") for s in seeds],
        validation=scores,
    )
    if ste:
        comparison = [
            dict(r, request=dict(r["request"], arm="motion" if r["request"]["arm"] == "joint" else "control"))
            for r in rows
            if r["request"]["arm"] != "motion"
        ]
        receipt["joint_timing"] = summarize(comparison)
        receipt["joint_checks"] = [compare(s, "joint") for s in seeds]
    (d / "serving-audit.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(receipt["timing"], flags)
    if flags:
        raise RuntimeError("See serving audit for mismatches")


if __name__ == "__main__":
    main()
