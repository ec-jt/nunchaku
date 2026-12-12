"""Load calibrated PDD/decoder FP4 layers with explicit checkpoint identity checks."""

import json
import math
from pathlib import Path

from safetensors.torch import load_file

from nunchaku.models.linear import SVDQW4A4Linear


class DecoderLinear(SVDQW4A4Linear):
    # ComfyUI's dispatcher reads weight before consulting comfy_force_forward.
    # Exposing packed storage satisfies its type check; it never performs a
    # dense operation on this tensor because the forward path is mandatory.
    comfy_force_forward = True

    @property
    def weight(self):
        return self.qweight


def read_layer(directory, name, entry, decoder=False):
    state = load_file(str(Path(directory) / entry["file"]))
    global_scale = entry.get("weight_global_scale", 1.0)
    # Early calibration checkpoints stored a uniform global scale in wcscales.
    # Fold it into the accumulator alpha to avoid an intermediate FP16 overflow.
    channel_scale = state["wcscales"]
    if bool((channel_scale == channel_scale[0]).all()):
        global_scale *= channel_scale[0].item()
        state["wcscales"] = channel_scale.new_ones(channel_scale.shape)
    if not math.isfinite(global_scale) or global_scale <= 0:
        raise ValueError(f"Invalid global weight scale for {name}")
    cls = DecoderLinear if decoder else SVDQW4A4Linear
    layer = cls(
        entry["in_features"],
        entry["out_features"],
        rank=entry["rank"],
        bias="bias" in state,
        precision="nvfp4",
        torch_dtype=state["proj_down"].dtype,
        device="meta",
    )
    layer.load_state_dict(state, strict=True, assign=True)
    layer.wtscale = global_scale
    return layer.eval().requires_grad_(False)


def apply_calibrated_dit(model, directory):
    manifest = json.loads((Path(directory) / "manifest.json").read_text())
    if manifest["stage"] != "dit" or not manifest["pdd_merged_before_quantization"]:
        raise ValueError("Expected a calibrated PDD denoiser")
    if len(manifest["layers"]) != 200:
        raise ValueError("Expected all 200 calibrated denoiser projections")
    if getattr(model, "pdd_config", {}).get("adapter_sha256") != manifest["pdd_adapter_sha256"]:
        raise ValueError("Calibrated weights and active PDD adapter do not match")
    for name, entry in manifest["layers"].items():
        parent, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), child, read_layer(directory, name, entry))
    model.h3_svdquant_config = manifest
    if "student_nfe" in manifest:
        if manifest.get("format") != "h3_fourtune_progressive_pilot_v1" or manifest["student_nfe"] != 4:
            raise ValueError("Unknown distilled schedule metadata")
        model.pdd_config = dict(
            model.pdd_config, teacher_nfe=model.pdd_config["nfe"], nfe=4, student_scope=manifest["training_scope"]
        )


def apply_calibrated_decoder(vae, directory):
    manifest = json.loads((Path(directory) / "manifest.json").read_text())
    if manifest["stage"] != "decoder":
        raise ValueError("Expected a calibrated video decoder")
    if len(manifest["layers"]) != 144:
        raise ValueError("Expected all 144 calibrated decoder projections")
    model = vae.first_stage_model
    for name, entry in manifest["layers"].items():
        parent, child = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), child, read_layer(directory, name, entry, decoder=True))
    # ModelPatcher caches the size of the original model.
    vae.patcher.size = 0
    model.h3_svdquant_config = manifest
    return vae
