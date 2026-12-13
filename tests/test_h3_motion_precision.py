"""Projection restoration must preserve unselected layers and reject reference recipes."""

import json
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).parents[1] / "examples/h3"))


def fixture_model(tmp_path):
    from calibrated_runtime import CalibratedLinear

    model = torch.nn.Module()
    block = torch.nn.Module()
    block.attn, block.mlp = torch.nn.Module(), torch.nn.Module()
    for parent, name in [(block.attn, "out_proj"), (block.mlp, "fc2")]:
        setattr(parent, name, CalibratedLinear(128, 128, rank=32, precision="nvfp4", device="meta"))
    model.blocks = torch.nn.ModuleList([block])
    model.pdd_config = dict(nfe=8, adapter_sha256="adapter")
    model.h3_svdquant_config = dict(source_sha256="source", pdd_merged_before_quantization=True)
    entries, expected = {}, {}
    for family in ("attn.out_proj", "mlp.fc2"):
        name = "blocks.0." + family
        weight = torch.randn(128, 128, dtype=torch.bfloat16)
        bias = torch.randn(128, dtype=torch.bfloat16)
        filename = name + ".safetensors"
        save_file(dict(weight=weight, bias=bias), str(tmp_path / filename))
        entries[name] = dict(file=filename)
        expected[name] = dict(weight=weight, bias=bias)
    manifest = dict(
        format="h3_pdd_bf16_projection_control_v1", pdd_adapter_sha256="adapter", source_sha256="source", layers=entries
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return model, expected


def test_restoration_preserves_unselected_projection(tmp_path):
    from motion_precision import apply_projection_control

    model, expected = fixture_model(tmp_path)
    untouched = model.blocks[0].mlp.fc2
    apply_projection_control(model, tmp_path, "attn.out_proj")
    assert model.blocks[0].mlp.fc2 is untouched
    restored = model.blocks[0].attn.out_proj
    for key, value in expected["blocks.0.attn.out_proj"].items():
        assert torch.equal(restored.state_dict()[key], value)
    x = torch.randn(13, 128, dtype=torch.bfloat16)
    assert torch.equal(restored(x), torch.nn.functional.linear(x, **expected["blocks.0.attn.out_proj"]))
    assert model.h3_projection_control["families"] == ["attn.out_proj"]


@pytest.mark.parametrize("bad", ["dedicated_ref", "vdn", "adapter", "source", "incomplete"])
def test_rejects_wrong_model_before_mutation(tmp_path, bad):
    from motion_precision import apply_projection_control

    model, _ = fixture_model(tmp_path)
    original = model.blocks[0].attn.out_proj
    if bad == "dedicated_ref":
        model.pdd_config = {}
    elif bad == "vdn":
        model.h3_svdquant_config = {}
    elif bad == "adapter":
        model.pdd_config["adapter_sha256"] = "other"
    elif bad == "source":
        model.h3_svdquant_config["source_sha256"] = "other"
    else:
        manifest = json.loads((tmp_path / "manifest.json").read_text())
        del manifest["layers"]["blocks.0.attn.out_proj"]
        (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        apply_projection_control(model, tmp_path, "attn.out_proj")
    assert model.blocks[0].attn.out_proj is original
