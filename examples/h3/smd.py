"""Explicit eight-step T2VA SMD adapter and released sampling contract.

Reference models use their own runners. This adapter cannot be stacked with
PDD or silently reused with a reference request.
"""

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file


def raw_grid():
    # The release constructs its grid in Python float before casting to FP32.
    segment = 1.0 / 7.5
    result = [1.0]
    for i in range(8):
        result.append(result[-1] - segment * (0.5 if i == 7 else 1.0))
    result[-1] = 0.0
    return result


def sigma_grids(device="cpu"):
    raw = raw_grid()
    return tuple(torch.tensor([shift * s / (1 + (shift - 1) * s) for s in raw], device=device) for shift in (12, 3))


def guard_smd_request(model, args, kwargs):
    options = kwargs.get("transformer_options", args[3] if len(args) > 3 else {})
    payload = kwargs.get("minimax_payload", args[4] if len(args) > 4 else None) or {}
    if any(payload.get(key) for key in ("refs", "keyframes", "cond_video_latents", "cond_audio_latents")):
        raise ValueError("T2VA SMD cannot be applied to either reference route")
    if options.get("h3_steps") != 8:
        raise ValueError("This SMD release requires eight evaluations")
    supplied = options.get("sample_sigmas")
    expected = sigma_grids(supplied.device)[0] if supplied is not None else None
    if supplied is None or not torch.equal(supplied, expected):
        raise ValueError("SMD requires its released final-segment-scale-0.5 schedule")


@torch.no_grad()
def merge_released_weight(weight, down, up):
    """Match the released CPU PEFT fusion: round delta, then BF16 addition."""
    if weight.device.type != "cpu" or weight.dtype != torch.bfloat16:
        raise ValueError("Released SMD merge requires CPU BF16 base weights")
    if down.shape[0] != 128 or up.shape[1] != 128:
        raise ValueError("Unsupported SMD rank")
    delta = (up.float() @ down.float()).to(weight.dtype)
    weight.add_(delta)
    if not torch.isfinite(weight).all():
        raise ValueError("Non-finite SMD merged weight")


@torch.no_grad()
def apply_smd(model, directory, *, calibrated_backbone=False):
    root = Path(directory)
    spec = json.loads((root / "sampling.json").read_text())
    sampler = spec["sampler"]
    expected = {
        "condition_mode": "t2va",
        "student_sample_steps": 8,
        "final_step_size_scale": 0.5,
        "video_shift": 12.0,
        "audio_shift": 3.0,
    }
    if any(sampler.get(k) != v for k, v in expected.items()):
        raise ValueError("Unsupported SMD task or schedule")
    if hasattr(model, "pdd_config") or hasattr(model, "h3_smd_config"):
        raise ValueError("SMD cannot be stacked with another student adapter")
    path = root / "smd_lora.safetensors"
    with safe_open(path, framework="pt") as f:
        meta = f.metadata()
    if (meta.get("rank"), meta.get("alpha")) != ("128", "128"):
        raise ValueError("Unsupported SMD adapter scaling")
    state = load_file(path)
    if len(state) != 624 or any(t.dtype != torch.bfloat16 for t in state.values()):
        raise ValueError("Expected the complete 624-tensor BF16 SMD adapter")

    def pop(name):
        return state.pop(name + ".lora_A.default.weight"), state.pop(name + ".lora_B.default.weight")

    targets = [(f"transformer_blocks.{i}", b, calibrated_backbone) for i, b in enumerate(model.blocks)]
    targets += [(f"token_refiner.refiner_blocks.{i}", b, False) for i, b in enumerate(model.token_refiner.blocks)]
    for prefix, block, skip in targets:
        pairs = [pop(prefix + ".attn.to_" + axis) for axis in "qkv"]
        if not skip:
            chunks = block.attn.qkv_proj.weight.chunk(3, dim=0)
            for weight, (down, up) in zip(chunks, pairs, strict=True):
                merge_released_weight(weight, down, up)
        for source, target in (
            ("attn.to_out.0", "attn.out_proj"),
            ("ff.net.0.proj", "mlp.fc1"),
            ("ff.net.2", "mlp.fc2"),
        ):
            down, up = pop(prefix + "." + source)
            if source == "ff.net.0.proj":
                value, gate = up.chunk(2, dim=0)
                up = torch.cat((gate, value), dim=0)
            if not skip:
                merge_released_weight(block.get_submodule(target).weight, down, up)
    if state:
        raise ValueError("Unconsumed SMD adapter tensors")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 << 20), b""):
            h.update(data)
    model.h3_smd_config = dict(
        nfe=8,
        task="t2va",
        rank=128,
        alpha=128,
        final_step_size_scale=0.5,
        adapter_sha256=h.hexdigest(),
        source=json.loads((root / "source-manifest.json").read_text()),
    )
    model.register_forward_pre_hook(guard_smd_request, with_kwargs=True)
    return model


class NativeSMDWeights:
    """Read the actual released-loader export, avoiding a second fusion convention."""

    def __init__(self, directory):
        self.root = Path(directory)
        self.index = json.loads((self.root / "diffusion_pytorch_model.safetensors.index.json").read_text())[
            "weight_map"
        ]

    def tensor(self, key):
        with safe_open(self.root / self.index[key], framework="pt") as f:
            return f.get_tensor(key)

    def projection(self, name, suffix="weight"):
        parts = name.split(".", 2)
        if parts[0] != "blocks":
            raise ValueError("Expected a main denoiser projection")
        prefix, target = f"transformer_blocks.{parts[1]}.", parts[2]
        if target == "attn.qkv_proj":
            return torch.cat([self.tensor(prefix + f"attn.to_{axis}.{suffix}") for axis in "qkv"])
        source = {"attn.out_proj": "attn.to_out.0", "mlp.fc1": "ff.net.0.proj", "mlp.fc2": "ff.net.2"}[target]
        value = self.tensor(prefix + source + "." + suffix)
        if target == "mlp.fc1":
            value, gate = value.chunk(2, dim=0)
            value = torch.cat((gate, value), dim=0)
        return value
