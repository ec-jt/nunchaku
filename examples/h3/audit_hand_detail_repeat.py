"""Check a fresh VDN process against both earlier runs without replacing the first audit."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def read(path):
    return json.loads(path.read_text())


def normalized(directory):
    manifest = read(directory / "manifest.json")
    del manifest["load_seconds"], manifest["model"]["overlay"]["render"]["out"]
    return manifest


def compare(current, previous):
    result = {}
    for key in ("video", "audio"):
        a, b = current[key], previous[key]
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.isfinite(a).all() and torch.isfinite(b).all()
        ratio = (a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)
        result[key] = dict(exact=torch.equal(a, b), relative_l2=float(ratio))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    previous = args.root / "artifacts/student-quality"
    study = args.root / "artifacts/hand-detail"
    paths = {
        "prior": previous / "vdn-ref2va-like",
        "first": study / "vdn-ref2va-like",
        "repeat": study / "vdn-independent-repeat",
    }
    torch.set_num_threads(4)
    config = normalized(paths["prior"])
    assert config["steps"] == 8 and all(normalized(p) == config for p in paths.values())
    original = read(previous / "review/manifest.json")
    base = [g for g in original["groups"] if g.get("references")]
    labels = {"prior": "VDN · prior", "first": "VDN · first run", "repeat": "VDN · independent repeat"}
    rows, groups = [], []
    for count in (1, 2):
        stem = f"refs-{count}"
        meta = [read(p / (stem + ".json")) for p in paths.values()]
        fixture = meta[0]["fixture_sha256"]
        for m in meta:
            assert m["steps"] == 8 and m["seed"] == 821 and m["reference_count"] == count
            assert m["fixture_sha256"] == fixture
        samples = {k: torch.load(p / (stem + ".pt"), map_location="cpu", weights_only=True) for k, p in paths.items()}
        (group,) = [g for g in base if len(g["references"]) == count]
        assert any(Path(c["source"]) == paths["prior"] / (stem + ".mp4") for c in group["clips"])
        clips = []
        row = dict(reference_count=count, fixture_sha256=fixture, seed=821, steps=8, runs={})
        for key, path in paths.items():
            source = path / (stem + ".mp4")
            diff = compare(samples[key], samples["prior"])
            row["runs"][key] = dict(mp4_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), vs_prior=diff)
            exact = all(d["exact"] for d in diff.values())
            note = "Video and audio latents match the prior run." if exact else "Latents differ from the prior run."
            clips.append(
                dict(source=str(source), label=labels[key], note=note if key != "prior" else "Prior VDN DMD8.")
            )
        rows.append(row)
        clips.append(
            dict(
                source=str(study / f"smd8-ref2va/decoded-{count}/video.mp4"),
                label="Dedicated Ref2VA · SMD8",
                note="Separate dedicated model and conditioning.",
            )
        )
        groups.append(
            dict(
                title=group["title"],
                prompt=group["prompt"],
                references=group["references"],
                clips=clips,
                note=(
                    "Watch the glass by the laptop as she raises the cup."
                    if count == 1
                    else "Compare subject and café continuity across the two reference routes."
                ),
                default_choices=[0, 1] if count == 1 else [3, 1],
            )
        )
    audit = dict(
        normalized_manifests_equal=True,
        ignored=["load_seconds", "model.overlay.render.out"],
        rows=rows,
        scope="Diagnostic only. The first reference audit remains binding.",
    )
    spec = dict(
        title="Reference repeatability",
        groups=groups,
        summary=[
            "Seed 821, eight steps. These reference models run independently of the trained text-to-video factors."
        ],
    )
    (study / "vdn-repeat-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (study / "reference-review-spec.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    main()
