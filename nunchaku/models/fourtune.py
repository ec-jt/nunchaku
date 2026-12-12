"""Independent FourTune training prototype with native W4A4 forward/backward.

Frozen 16x16-scaled residuals have an exactly transposed packed copy; they are
not dequantized/requantized during backward. The stabilizer stays frozen and
LoRA is trainable. Adapter/stabilizer backward operations are currently eager,
not the paper's fused training runtime. This does not supply a distilled model.
"""

import math

import torch
from torch import nn

from nunchaku.quantization.research_fp4 import pack_residual, square_quantize, unpack_layer


class _FrozenBackbone(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, module):
        ctx.module = module
        with torch.no_grad(), torch.cuda.device(x.device):
            return module.forward_layer(x)

    @staticmethod
    def backward(ctx, grad):
        module = ctx.module
        module.calls["backward"] += 1
        shape = grad.shape
        g = grad.reshape(-1, shape[-1]).contiguous()
        # Gradient magnitudes need an outer scale to keep NVFP4 microscales
        # representable. A power of two avoids extra rounding of BF16 gradients.
        maximum = g.detach().float().abs().amax()
        torch._assert_async(torch.isfinite(maximum), "Non-finite incoming gradient")
        exponent = torch.floor(torch.log2(64 / maximum.clamp_min(1e-30))).clamp(-100, 100)
        gain = torch.exp2(exponent)
        with torch.no_grad(), torch.cuda.device(g.device):
            residual = module.backward_layer((g.float() * gain).to(g.dtype)).float() / gain
            residual /= module.smooth.float()
            stabilizer = (g.float() @ module.up.float()) @ module.down.float()
        return (residual + stabilizer).to(g.dtype).reshape(*shape[:-1], module.in_features), None


class FourTuneLinear(nn.Module):
    def __init__(self, layer, rank=64, reference_weight=None):
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        state = unpack_layer(layer)
        residual = state["residual"]
        if reference_weight is not None:
            if reference_weight.shape != residual.shape or reference_weight.device != residual.device:
                raise ValueError("Reference weights must match the layer shape and device")
            # Requantize the original merged BF16 decomposition, not an already
            # rounded FP4 residual, when source weights are available.
            with torch.no_grad():
                residual = reference_weight.float() * state["smooth"].float()
                residual -= state["up"].float() @ (state["down"].float() * state["smooth"].float())
        codes, scales, global_scale = square_quantize(residual)
        n, k = codes.shape
        self.in_features, self.out_features = k, n
        dtype = layer.proj_down.dtype
        micro = scales.repeat_interleave(16, dim=0)
        micro_t = scales.T.repeat_interleave(16, dim=0)
        self.forward_layer = pack_residual(
            codes,
            micro,
            global_scale,
            dtype,
            smooth=state["smooth"],
            down=state["down"],
            up=state["up"],
            bias=state["bias"],
        )
        self.backward_layer = pack_residual(codes.T.contiguous(), micro_t, global_scale, dtype)
        self.register_buffer("smooth", state["smooth"].clone())
        self.register_buffer("down", state["down"].clone())
        self.register_buffer("up", state["up"].clone())
        self.lora_down = nn.Parameter(torch.empty(rank, k, device=codes.device, dtype=dtype))
        self.lora_up = nn.Parameter(torch.zeros(n, rank, device=codes.device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_down, a=math.sqrt(5))
        self.calls = dict(forward=0, backward=0)

    def get_extra_state(self):
        return {"version": 1, "weight_scale": self.forward_layer.wtscale}

    def set_extra_state(self, state):
        scale = float(state["weight_scale"])
        if state.get("version") != 1 or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid FourTune checkpoint metadata")
        self.forward_layer.wtscale = scale
        self.backward_layer.wtscale = scale

    def forward(self, x):
        self.calls["forward"] += 1
        backbone = _FrozenBackbone.apply(x, self)
        adapter = torch.nn.functional.linear(torch.nn.functional.linear(x, self.lora_down), self.lora_up)
        return backbone + adapter
