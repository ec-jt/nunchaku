"""Select per-layer refits using only their designated calibration validation.

This never reads held-out trajectories or review metrics. Source identity,
capture identity and the baseline error must agree across candidate recipes.
"""

import argparse
import json
import shutil
from pathlib import Path

from convert_fp6 import sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidates", nargs="+", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    roots = [Path(x) for x in args.candidates]
    manifests = [json.loads((r / "manifest.json").read_text()) for r in roots]
    base = manifests[0]
    if len(base["layers"]) != 200 or base["stage"] != "dit":
        raise ValueError("Expected all 200 denoiser projections")
    expected_format = base.get("format")
    if expected_format not in ("h3_native_up_refit_v1", "h3_smd_svdquant_v1"):
        raise ValueError("Unknown student refit format")
    student_key = "student_adapter_sha256" if expected_format == "h3_smd_svdquant_v1" else "pdd_adapter_sha256"
    if not base.get(student_key) or (expected_format == "h3_smd_svdquant_v1" and base.get("student_nfe") != 8):
        raise ValueError("Missing or unsupported student identity")
    for m in manifests:
        if m.get("format") != expected_format or set(m["layers"]) != set(base["layers"]):
            raise ValueError("Incompatible refit manifests")
        for key in ("source_sha256", student_key, "refit_source_sha256"):
            if m[key] != base[key]:
                raise ValueError("Candidate checkpoint identities differ")
    choices = {}
    for name in base["layers"]:
        entries = [m["layers"][name] for m in manifests]
        for entry in entries:
            if entry["rank"] != 32:
                raise ValueError("Refit selection must retain rank 32")
            for key in ("capture_sha256", "source_layer_sha256"):
                if entry[key] != entries[0][key]:
                    raise ValueError("Candidate data/source identities differ")
            if entry["refit"]["validation_prompts"] != [2] or entry["refit"]["fit_prompts"] != [0, 1]:
                raise ValueError("Unexpected fitting or validation split")
            before = entry["refit"]["baseline_validation_nmse"]
            if abs(before - entries[0]["refit"]["baseline_validation_nmse"]) > max(1e-12, before * 1e-5):
                raise ValueError("Baseline validation errors differ")
        choices[name] = min(range(len(entries)), key=lambda i: entries[i]["refit"]["selected_validation_nmse"])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    layers, counts = {}, {str(r): 0 for r in roots}
    for name, index in choices.items():
        entry = dict(manifests[index]["layers"][name])
        source = roots[index] / entry["file"]
        if sha256(source) != entry["sha256"]:
            raise ValueError("Candidate weights do not match their manifest")
        filename = name + ".safetensors"
        shutil.copyfile(source, output / filename)
        entry.update(file=filename, selected_refit_source=str(roots[index]))
        layers[name] = entry
        counts[str(roots[index])] += 1
    result = dict(
        base,
        layers=layers,
        refit_selection=dict(
            objective="calibration prompt 2 mean normalized native layer-output error",
            source_manifests={str(r): sha256(r / "manifest.json") for r in roots},
            selected_layer_counts=counts,
        ),
    )
    (output / "manifest.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["refit_selection"]), flush=True)


if __name__ == "__main__":
    main()
