"""Recheck both unchanged reference routes independently of T2VA training."""

import argparse
import json
import os
from pathlib import Path

import torch
from train_smd_recovery import digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    out = Path(os.environ.get("H3_REFERENCE_STUDY", args.root / "artifacts/motion-aligned"))
    before = out.parent / "student-quality"
    prev = json.loads((before / "review/manifest.json").read_text())
    rows, groups = [], []
    torch.set_num_threads(4)
    for n in (1, 2):
        (old,) = [g for g in prev["groups"] if len(g.get("references", [])) == n]
        clips = []
        for route, label, stem, file in (
            ("smd8-ref2va", "Dedicated SMD8", f"latents/sample-{n}", f"decoded-{n}/video.mp4"),
            ("vdn-ref2va-like", "VDN DMD8", f"refs-{n}", f"refs-{n}.mp4"),
        ):
            paths = [f / route for f in (before, out)]
            meta = [json.loads((p / f"{stem}.json").read_text()) for p in paths]
            assert all(m["steps"] == 8 and m["seed"] == 821 and m["reference_count"] == n for m in meta)
            assert meta[0]["fixture_sha256"] == meta[1]["fixture_sha256"]
            a, b = [torch.load(p / f"{stem}.pt", map_location="cpu", weights_only=True) for p in paths]
            exact = {k: torch.equal(a[k], b[k]) for k in ("video", "audio")}
            errors = {
                k: float((b[k].float() - a[k].float()).norm() / a[k].float().norm().clamp_min(1e-9)) for k in exact
            }
            assert all(torch.isfinite(b[k]).all() for k in exact)
            row = dict(
                route=route,
                reference_count=n,
                seed=821,
                steps=8,
                fixture_sha256=meta[0]["fixture_sha256"],
                exact=exact,
                relative_l2=errors,
                prior_mp4_sha256=digest(paths[0] / file),
                fresh_mp4_sha256=digest(paths[1] / file),
            )
            rows.append(row)
            note = (
                "Latents match prior video and audio."
                if all(exact.values())
                else "Latents changed relative to the prior run."
            )
            clips.append(dict(source=str(paths[1] / file), label=label, note=note))
            clips.append(dict(source=str(paths[0] / file), label=label + " · prior", note="Prior acceptance render."))
        groups.append(
            dict(
                title=old["title"],
                references=old["references"],
                prompt=old["prompt"],
                note="The dropdowns include prior runs of each route.",
                clips=clips,
                default_choices=[0, 2],
            )
        )
    passed = all(all(r["exact"].values()) for r in rows)
    (out / "reference-audit.json").write_text(json.dumps(dict(passed=passed, rows=rows), indent=2) + "\n")
    (out / "ref-spec.json").write_text(
        json.dumps(
            dict(
                title="Reference conditioning",
                groups=groups,
                summary=["Two separate eight-step reference models. Neither uses the text-to-video motion factors."],
            ),
            indent=2,
        )
        + "\n"
    )
    if not passed:
        raise RuntimeError("Reference mismatch. Inspect reference-audit.json.")


if __name__ == "__main__":
    main()
