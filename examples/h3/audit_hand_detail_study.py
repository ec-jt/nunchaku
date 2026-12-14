"""Audit data isolation, paired training controls and fresh validation serving outputs."""

import argparse
import json
from pathlib import Path

import torch
from audit_smd_transport import signature
from hand_detail_loss import curated_windows
from train_smd_recovery import digest


def read(path):
    return json.loads(path.read_text())


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    study = a.root / "artifacts/hand-detail"
    gradient = read(study / "gradient-contract/gradient-contract.json")
    assert gradient["all_factor_gradients_finite"]
    assert gradient["decoder_frozen"] and gradient["perceptual_frozen"]
    assert gradient["decoded_endpoint_gradient_norm"] > 0 and gradient["optimizer_updates"] == 0
    curation = read(study / "curation.json")
    assert curation["status"] == "curated-before-training"
    assert curation["loss_crop_review"] == "each_native_window_inspected"
    assert sorted(row["index"] for row in curation["candidates"]) == list(range(12))
    accepted = {row["index"] for row in curation["candidates"] if row["accepted"]}
    training, validation = sorted(accepted & set(range(8))), sorted(accepted & set(range(8, 12)))
    assert len(training) >= 4 and len(validation) >= 2
    alignment = read(study / "preview-alignment.json")
    assert alignment["passed"] and alignment["curation_sha256"] == digest(study / "curation.json")
    assert {row["index"] for row in alignment["rows"]} == accepted
    conditions = load(study / "conditioning.pt")
    review = load(a.root / "artifacts/bf16-quality/original-conditioning.pt")
    assert not {c["prompt"] for c in conditions} & {c["prompt"] for c in review}
    for row in curation["candidates"]:
        assert digest(study / row["sample"]) == row["sample_sha256"]
        assert digest(study / row["preview"]) == row["preview_sha256"]
        if row["accepted"]:
            expected = curated_windows(row["regions"])
            actual = [r["window"] for r in alignment["rows"] if r["index"] == row["index"]]
            assert actual == expected
        for relative, sha in row["inspection_sha256"].items():
            assert digest(study / relative) == sha
    configs, baselines, selections = {}, {}, {}
    for arm in ("latent", "decoded"):
        folder = study / f"training-{arm}"
        config, selection = read(folder / "config.json"), read(folder / "selection.json")
        assert config["arm"] == arm and config["nfe"] == 8 and config["rank"] == 32
        assert config["train_indices"] == training and config["validation_indices"] == validation
        assert config["curation_sha256"] == digest(study / "curation.json")
        assert config["conditioning_sha256"] == digest(study / "conditioning.pt")
        assert config["base_quant_manifest_sha256"] == digest(a.root / "models/h3-smd-native-best-r32/manifest.json")
        assert config["preview_alignment_sha256"] == digest(study / "preview-alignment.json")
        for name, sha in config["source_sha256"].items():
            assert digest(Path(__file__).with_name(name)) == sha
        contract = read(folder / "rollout-contract.json")
        assert set(contract) == {"video", "audio", "video_matches_sp7", "audio_matches_sp7"} and all(contract.values())
        progress = [json.loads(line) for line in (folder / "progress.jsonl").read_text().splitlines()]
        updates = [row["iteration"] for row in progress if "iteration" in row and "loss" in row]
        assert updates == list(range(1, selection["completed_iterations"] + 1))
        assert selection["promoted"] is False
        baselines[arm] = load(folder / "baseline-outputs.pt")
        assert set(baselines[arm]) == accepted
        configs[arm], selections[arm] = config, selection
    first, second = configs["latent"].copy(), configs["decoded"].copy()
    del first["arm"], second["arm"]
    assert first == second
    assert read(study / "training-latent/schedule.json") == read(study / "training-decoded/schedule.json")
    assert selections["latent"]["baseline"] == selections["decoded"]["baseline"]
    for index in accepted:
        assert all(
            torch.equal(baselines["latent"][index][k], baselines["decoded"][index][k]) for k in ("video", "audio")
        )
    common = None
    diagnostics = []
    for arm in ("control", "latent", "decoded"):
        for index in range(8, 12):
            sample = load(study / f"validation-{arm}/sample-{index}-r0.pt")
            assert (sample["steps"], sample["executed_steps"], sample["seed"]) == (8, 8, 6100 + index)
            assert sample["prompt"] == conditions[index]["prompt"]
            assert sample["conditioning_sha256"] == digest(study / "conditioning.pt")
            assert sample["attention"]["backend"] == "vc" and sample["layout"] == "sp7"
            assert sample["projection_precision_counts"] == {"CalibratedLinear": 200}
            for key in ("H3_QKV_PACKET_PRECISION", "H3_RETURN_PACKET_PRECISION"):
                assert sample["runtime_options"][key] == "int8"
            sig = signature(sample)
            del sig["quant_manifest_sha256"]
            common = sig if common is None else common
            assert sig == common
            assert all(torch.isfinite(sample[k]).all() for k in ("video", "audio"))
            exact = None
            if arm == "control" and index in accepted:
                exact = {k: torch.equal(sample[k], baselines["latent"][index][k]) for k in ("video", "audio")}
                assert all(exact.values()), (
                    index,
                    "Validation baseline differs between training and physical SP7 serving",
                )
            diagnostics.append(dict(arm=arm, index=index, seed=6100 + index, training_baseline_matches_sp7=exact))
    result = dict(
        gradient_contract=gradient,
        training_indices=training,
        validation_indices=validation,
        rejected_indices=sorted(set(range(12)) - accepted),
        paired_initial_outputs_and_schedule_exact=True,
        selections=selections,
        validation_serving=diagnostics,
        note="Engineering and data-isolation audit only; visual acceptance and latency are reported separately.",
    )
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
