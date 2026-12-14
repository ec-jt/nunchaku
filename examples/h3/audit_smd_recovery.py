"""Audit fixed-rank recovery exports, serving controls and held-out teacher differences."""

import argparse
import json
from pathlib import Path

import torch
from audit_smd_transport import signature
from safetensors.torch import load_file


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--primary-arm", default="recovery-candidate")
    p.add_argument("--secondary-arm", default="recovery-candidate-secondary")
    p.add_argument("--opening-arm", default="recovery-control-opening")
    p.add_argument("--closing-arm", default="recovery-control-closing")
    p.add_argument("--study", type=Path, help="Optional independent recovery-study artifact directory")
    p.add_argument("--prior-control", type=Path, help="Previously verified unchanged primary control directory")
    a = p.parse_args()
    torch.set_num_threads(4)
    study, previous = a.study or a.root / "artifacts/smd-qat", a.root / "artifacts/student-quality"
    selected = json.loads((a.training / "selected-trained.json").read_text())
    if a.checkpoint:
        metadata = json.loads((a.checkpoint / "manifest.json").read_text())["recovery"]
        selected = dict(path=str(a.checkpoint), validation_mean=metadata["validation_mean"])
    candidate_dir = Path(selected["path"])
    source_dir = a.root / "models/h3-smd-native-best-r32"
    source = json.loads((source_dir / "manifest.json").read_text())
    candidate = json.loads((candidate_dir / "manifest.json").read_text())
    assert candidate["format"] == source["format"] == "h3_smd_svdquant_v1"
    assert candidate["student_nfe"] == source["student_nfe"] == 8
    assert candidate["student_adapter_sha256"] == source["student_adapter_sha256"]
    assert set(candidate["layers"]) == set(source["layers"]) and len(source["layers"]) == 200
    factor_changes = []
    for name, entry in candidate["layers"].items():
        original_entry = source["layers"][name]
        for key in ("in_features", "out_features", "rank", "weight_global_scale"):
            assert entry.get(key) == original_entry.get(key), (name, key)
        assert entry["rank"] == 32
        original = load_file(str(source_dir / original_entry["file"]))
        recovered = load_file(str(candidate_dir / entry["file"]))
        assert set(original) == set(recovered)
        for key in original:
            if key not in ("proj_down", "proj_up"):
                assert torch.equal(original[key], recovered[key]), (name, key, "frozen quantization changed")
        factor_changes.append(
            dict(
                name=name,
                relative_l2={
                    key: float((recovered[key].float() - original[key].float()).norm() / original[key].float().norm())
                    for key in ("proj_down", "proj_up")
                },
            )
        )
    assert any(max(row["relative_l2"].values()) > 0 for row in factor_changes)
    common = None
    rows = []
    for base, arm in ((1000, a.primary_arm), (2000, a.secondary_arm)):
        for index in (1, 2, 3, 4):
            before_folder = study / a.opening_arm if base == 1000 else previous / "serving-smd-seed2"
            before = load(before_folder / f"sample-{index}-r0.pt")
            after = load(study / arm / f"sample-{index}-r0.pt")
            for sample in (before, after):
                sig = signature(sample)
                del sig["quant_manifest_sha256"]
                if common is None:
                    common = sig
                assert sig == common
                assert sample["seed"] == base + index
                assert sample["runtime_options"]["H3_QKV_PACKET_PRECISION"] == "int8"
                assert sample["runtime_options"]["H3_RETURN_PACKET_PRECISION"] == "int8"
            assert before["prompt"] == after["prompt"]
            if base == 1000:
                closing = load(study / a.closing_arm / f"sample-{index}-r0.pt")
                prior = load((a.prior_control or study / "int8-opening") / f"sample-{index}-r0.pt")
                assert all(
                    torch.equal(before[k], closing[k]) and torch.equal(before[k], prior[k]) for k in ("video", "audio")
                )
            half = "a" if index < 3 else "b"
            native_dir = (
                a.root / f"artifacts/native-arithmetic/native50-{half}"
                if base == 1000
                else previous / f"native50-seed2-{half}"
            )
            teacher = load(native_dir / f"latents/sample-{index}.pt")
            native_smd = load(previous / f"smd8-modular/latents/sample-{index}-seed-{base+index}.pt")
            rows.append(
                dict(
                    index=index,
                    seed=base + index,
                    teacher_latent_relative_l2={
                        label: {
                            k: float((sample[k].float() - teacher[k].float()).norm() / teacher[k].float().norm())
                            for k in ("video", "audio")
                        }
                        for label, sample in (("before", before), ("after", after), ("native_bf16_smd", native_smd))
                    },
                )
            )
    references = []
    for route in ("smd8-ref2va", "vdn-ref2va-like"):
        for count in (1, 2):
            stem = f"latents/sample-{count}" if route == "smd8-ref2va" else f"refs-{count}"
            old, new = load(previous / route / (stem + ".pt")), load(study / route / (stem + ".pt"))
            meta = json.loads((study / route / (stem + ".json")).read_text())
            assert meta["steps"] == 8 and meta["seed"] == 821 and meta["reference_count"] == count
            prior_meta = json.loads((previous / route / (stem + ".json")).read_text())
            assert meta["fixture_sha256"] == prior_meta["fixture_sha256"]
            assert all(torch.isfinite(new[k]).all() and old[k].shape == new[k].shape for k in ("video", "audio"))
            exact = {k: torch.equal(old[k], new[k]) for k in ("video", "audio")}
            references.append(
                dict(
                    route=route,
                    reference_count=count,
                    fixture_sha256=meta["fixture_sha256"],
                    previous_latents_exact=all(exact.values()),
                    exact=exact,
                    relative_l2={
                        k: float((new[k].float() - old[k].float()).norm() / old[k].float().norm().clamp_min(1e-12))
                        for k in exact
                    },
                    steps=8,
                )
            )
    failed = [(r["route"], r["reference_count"]) for r in references if not r["previous_latents_exact"]]
    a.output.write_text(
        json.dumps(
            dict(
                selected_trained=selected,
                frozen_quantization_unchanged=True,
                rank=32,
                calibrated_projections=200,
                factor_changes=factor_changes,
                serving_non_weight_configuration=common,
                heldout=rows,
                references=references,
                references_passed=not failed,
                quality_note="Teacher latent error is descriptive. Promotion also requires motion/detail/audio review; different trajectories can be perceptually valid.",
            ),
            indent=2,
        )
        + "\n"
    )
    if failed:
        raise RuntimeError(f"Reference latents changed for {failed}. See {a.output} for per-stream errors.")


if __name__ == "__main__":
    main()
