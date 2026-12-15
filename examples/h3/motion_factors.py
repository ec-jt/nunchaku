"""Resident SMD8 factors for the last evaluation. Only derived packed weights switch."""

import hashlib
import os
from pathlib import Path

import torch

from nunchaku.lora.flux.packer import NunchakuWeightPacker


class FinalFactors:
    def __init__(self, model, path):
        self.sha = hashlib.sha256(path.read_bytes()).hexdigest()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        config = payload["config"]
        base = Path(os.environ["H3_SVDQ_DIT"]) / "manifest.json"
        if config["base_sha256"] != hashlib.sha256(base.read_bytes()).hexdigest():
            raise ValueError("Factors require the matching base model")
        first = 34 if os.environ.get("H3_MOTION_EXPERIMENT") == "pose" else 42
        if (config["steps"], config["vc_steps"], config["rank"], config["first_block"]) != (8, 8, 32, first):
            raise ValueError("Unsupported motion configuration")
        if first == 34 and (config.get("indices") != [7] or not config.get("labels")):
            raise ValueError("Expected the step-eight pose experiment")
        if os.environ.get("H3_ATTENTION") != "vc" or os.environ.get("H3_MLP_FUSION") != "native":
            raise ValueError("Use VC8 and native interleaved SwiGLU")
        self.step = payload["step"]
        state = payload["parameters"]
        self.changes = []
        packer = NunchakuWeightPacker(4)
        names = {
            f"blocks.{i}.{suffix}"
            for i in range(first, 50)
            for suffix in ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
        }
        if set(state) != {name + "." + key for name in names for key in ("down", "up")}:
            raise ValueError("Incomplete last-step factors")
        for name in sorted(names):
            layer = model.get_submodule(name)
            if name.endswith("fc1") and not getattr(layer, "h3_gate_up_interleaved", False):
                raise ValueError("Expected native SwiGLU output order")
            d, u = [state[name + "." + k].to(layer.qweight.device) for k in ("down", "up")]
            for tensor, new in (
                (layer.stable_down, d),
                (layer.proj_down, packer.pack_lowrank_weight(d, down=True)),
                (layer.proj_up, packer.pack_lowrank_weight(u, down=False)),
            ):
                if tensor.shape != new.shape or tensor.dtype != new.dtype or not torch.isfinite(new).all():
                    raise ValueError(name)
                self.changes.append((tensor, tensor.detach().clone(), new.contiguous()))
        self.enabled = False
        self.switched = False
        self.handle = model.register_forward_pre_hook(self.before, with_kwargs=True)

    @torch.no_grad()
    def before(self, module, inputs, kwargs):
        if self.enabled and kwargs["transformer_options"]["h3_step"] == 7:
            if self.switched:
                raise RuntimeError("Duplicate final step")
            self.switched = True
            for tensor, _, new in self.changes:
                tensor.copy_(new)

    @torch.no_grad()
    def reset(self):
        if self.switched:
            for tensor, old, _ in self.changes:
                tensor.copy_(old)
        self.switched = False
        self.enabled = False
