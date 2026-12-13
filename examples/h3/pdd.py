"""Alibaba PAI PDD adapter for the pinned, curve-compressed ComfyUI H3.

The adapter's 32 trained heads cover four intervals per model evaluation.
FP4 residual weights are preserved; adapter factors join the fused BF16 branch.
AdaLN updates use the original time embedder, not the compressed coordinates.
"""

import hashlib
import types
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn


class ExtendedAdaLN(nn.Module):
    def __init__(self, base, down=None, up=None):
        super().__init__()
        self.base = base
        self.width = base.in_features
        if down is not None:
            self.register_buffer("down", down)
            self.register_buffer("up", up)
        else:
            self.down = self.up = None

    def forward(self, x):
        result = self.base(x[:, : self.width])
        if self.down is not None:
            update = F.linear(F.linear(x[:, self.width :].to(self.down.dtype), self.down), self.up)
            result = result + update.to(result.dtype)
        return result


@torch.no_grad()
def add_linear_adapter(layer, down, up):
    from nunchaku.lora.flux.packer import NunchakuWeightPacker
    from nunchaku.models.linear import SVDQW4A4Linear

    if (up.shape[0], down.shape[1]) != (layer.out_features, layer.in_features):
        raise ValueError("Adapter shape does not match its target")
    if isinstance(layer, SVDQW4A4Linear):
        packer = NunchakuWeightPacker(4)
        old_down = packer.unpack_lowrank_weight(layer.proj_down, down=True)
        old_up = packer.unpack_lowrank_weight(layer.proj_up, down=False)
        down = torch.cat((old_down, down.to(old_down)), dim=0)
        up = torch.cat((old_up, up.to(old_up)), dim=1)
        layer.rank = down.shape[0]
        layer.proj_down = nn.Parameter(packer.pack_lowrank_weight(down, down=True), requires_grad=False)
        layer.proj_up = nn.Parameter(packer.pack_lowrank_weight(up, down=False), requires_grad=False)
    else:
        # Merge once on CPU; no additional activation traffic at inference.
        layer.weight.copy_((layer.weight.float() + up.float() @ down.float()).to(layer.weight.dtype))


def extended_time_embedding(self, unique_t, device, dtype):
    compressed = self._pdd_original_time_embedding(unique_t, device, dtype)
    t = torch.tensor(unique_t, dtype=torch.float32, device=device)
    original = F.silu(self.pdd_time_embedder(t)).float()
    return torch.cat((compressed, original), dim=-1)


def swiglu_to_native(up):
    """Diffusers packs [value, gate]; ComfyUI H3 packs [gate, value]."""
    value, gate = up.chunk(2, dim=0)
    return torch.cat((gate, value), dim=0)


def pdd_head_offsets(weight, bias):
    """Convert full interval heads to ComfyUI's first-head-plus-offset bank."""
    weight, bias = weight.float().clone(), bias.float().clone()
    weight[1:] -= weight[:1].clone()
    bias[1:] -= bias[:1].clone()
    return weight.flatten(0, 1), bias.flatten()


@torch.no_grad()
def apply_pdd(model, adapter_path, time_embedder_path, adapter_mode="merge"):
    """Apply all 728 adapter tensors, failing on omissions or incompatible weights."""
    import comfy.ops
    from comfy.ldm.minimax.model import TimeEmbedder

    if adapter_mode not in ("merge", "separate"):
        raise ValueError("PDD adapter mode must be merge or separate")
    if adapter_mode == "separate":
        from pdd_arithmetic import SeparatePDDLinear

    if not model.use_adaln_curves or hasattr(model, "pdd_config"):
        raise ValueError("Expected an unpatched curve-compressed H3 model")
    if next(model.parameters()).device.type != "cpu":
        raise ValueError("Apply PDD on CPU before device placement or TP sharding")
    with safe_open(adapter_path, framework="pt") as f:
        metadata = f.metadata()
    config = {k: int(metadata[k]) for k in ("pdd_num_steps", "pdd_block_size", "lora_rank")}
    if config != {"pdd_num_steps": 32, "pdd_block_size": 4, "lora_rank": 64}:
        raise ValueError(f"Unsupported PDD configuration: {config}")
    scaling = float(metadata["lora_alpha"]) / config["lora_rank"]
    state = load_file(adapter_path)

    def factors(prefix):
        return state.pop(prefix + ".lora_down"), state.pop(prefix + ".lora_up") * scaling

    targets = [(f"transformer_blocks.{i}", block) for i, block in enumerate(model.blocks)]
    targets += [(f"token_refiner.refiner_blocks.{i}", block) for i, block in enumerate(model.token_refiner.blocks)]
    for prefix, block in targets:
        pairs = [factors(prefix + ".attn.to_" + axis) for axis in ("q", "k", "v")]
        if adapter_mode == "separate":
            block.attn.qkv_proj = SeparatePDDLinear(block.attn.qkv_proj, pairs)
        else:
            down = torch.cat([d for d, _ in pairs], dim=0)
            up = torch.block_diag(*[u for _, u in pairs])
            add_linear_adapter(block.attn.qkv_proj, down, up)
        for source, target in (
            ("attn.to_out.0", "attn.out_proj"),
            ("ff.net.0.proj", "mlp.fc1"),
            ("ff.net.2", "mlp.fc2"),
        ):
            down, up = factors(prefix + "." + source)
            if source == "ff.net.0.proj":
                up = swiglu_to_native(up)
            if adapter_mode == "separate":
                parent, name = target.rsplit(".", 1)
                setattr(block.get_submodule(parent), name, SeparatePDDLinear(block.get_submodule(target), [(down, up)]))
            else:
                add_linear_adapter(block.get_submodule(target), down, up)
        if prefix.startswith("transformer_blocks."):
            block.adaln_proj.linear = ExtendedAdaLN(block.adaln_proj.linear, *factors(prefix + ".adaln_proj.linear"))
    model.final_layer.adaln_proj.linear = ExtendedAdaLN(model.final_layer.adaln_proj.linear)

    for source, target in (("proj_out", "video_out"), ("audio_proj_out", "audio_out")):
        head = getattr(model.final_layer, target)
        weight, bias = state.pop(source + ".weight").float(), state.pop(source + ".bias").float()
        if weight.shape != (32, head.out_features, head.in_features) or bias.shape != (32, head.out_features):
            raise ValueError("Unexpected PDD output-head shape")
        weight, bias = pdd_head_offsets(weight, bias)
        head.weight = nn.Parameter(weight, requires_grad=False)
        head.bias = nn.Parameter(bias, requires_grad=False)
        head.out_features *= 32
    if state:
        raise ValueError(f"Unconsumed PDD tensors: {sorted(state)}")
    time_state = load_file(time_embedder_path)
    hidden, freq = time_state["proj_in.weight"].shape
    out = time_state["proj_out.weight"].shape[0]
    embedder = TimeEmbedder(freq, hidden, out, dtype=torch.float32, device="cpu", operations=comfy.ops.manual_cast)
    embedder.load_state_dict(time_state, strict=True)
    model.pdd_time_embedder = embedder
    model._pdd_original_time_embedding = model._time_embedding
    model._time_embedding = types.MethodType(extended_time_embedding, model)
    model.pdd_config = dict(
        config,
        nfe=8,
        adapter_mode=adapter_mode,
        adapter_sha256=hashlib.sha256(Path(adapter_path).read_bytes()).hexdigest(),
        time_embedder_sha256=hashlib.sha256(Path(time_embedder_path).read_bytes()).hexdigest(),
    )
    return model.eval().requires_grad_(False)
