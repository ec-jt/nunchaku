"""Replace selected H3 projections with preconverted native MXFP6 weights."""

import hashlib
import json
from pathlib import Path

from runtime import LINEARS
from safetensors.torch import load_file

from nunchaku.quantization.mxfp6 import MXFP6Linear


def apply_fp6_overlay(model, directory, blocks, variant=0):
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["format"] != "h3_w6a6_e2m3_group32_e8m0_v1":
        raise ValueError("Unexpected FP6 checkpoint format")
    if not hasattr(model, "pdd_config") or manifest["pdd_adapter_sha256"] != model.pdd_config["adapter_sha256"]:
        raise ValueError("FP6 weights require the identical PDD adapter")
    available = {r["block"] for r in manifest["blocks"]}
    blocks = set(blocks)
    if not blocks or not blocks <= available:
        raise ValueError("Requested FP6 blocks are absent from the checkpoint")
    for i in sorted(blocks):
        state = load_file(str(directory / f"block-{i:02d}.safetensors"))
        for name in LINEARS:
            original = model.blocks[i].get_submodule(name)
            layer = MXFP6Linear(
                original.in_features,
                original.out_features,
                rank=manifest["rank"],
                bias=original.bias is not None,
                device="meta",
            )
            layer.load_state_dict(
                {k[len(name) + 1 :]: v for k, v in state.items() if k.startswith(name + ".")}, assign=True
            )
            layer.variant = variant
            parent, child = name.rsplit(".", 1)
            setattr(model.blocks[i].get_submodule(parent), child, layer)
    model.h3_fp6_config = dict(
        blocks=sorted(blocks),
        rank=manifest["rank"],
        variant=variant,
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    )
