"""Native calibrated W4A4 forward, fixed-rank factors and explicit STE backward.

The packed residual/scales never change. This is NOT FourTune's W4A4G4
algorithm: input gradients use a BF16 reconstruction of the frozen residual,
and low-rank gradients accumulate in FP32. Export has the original rank/cost.
"""

from types import SimpleNamespace

import torch
from torch import nn

from nunchaku.lora.flux.packer import NunchakuWeightPacker
from nunchaku.quantization.research_fp4 import unpack_layer


class _QuantLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, down, up, module):
        ctx.module = module
        ctx.save_for_backward(x, down, up)
        with torch.cuda.device(x.device):
            module.sync()
            return module.layer(x)

    @staticmethod
    def backward(ctx, grad):
        x, down, up = ctx.saved_tensors
        module = ctx.module
        shape = x.shape
        x, grad = x.reshape(-1, x.shape[-1]), grad.reshape(-1, grad.shape[-1])
        dx = torch.empty_like(x)
        dd, du = torch.zeros_like(down), torch.zeros_like(up)
        # STE through factor BF16 rounding; use the same rounded factors as forward.
        d, u = down.bfloat16().float(), up.bfloat16().float()
        for start in range(0, x.shape[0], 2048):
            stop = start + 2048
            a, g = x[start:stop], grad[start:stop]
            af, gf = a.float(), g.float()
            low = af @ d.T
            gl = gf @ u
            du.add_(gf.T @ low)
            dd.add_(gl.T @ af)
            base = (g.bfloat16() @ module.residual).float() / module.smooth.float()
            dx[start:stop] = (base + gl @ d).to(x.dtype)
        return dx.reshape(shape), dd, du, None


class RecoveryLinear(nn.Module):
    def __init__(self, layer):
        super().__init__()
        if layer.precision != "nvfp4" or not hasattr(layer, "stable_down"):
            raise ValueError("Recovery requires deterministic calibrated NVFP4")
        values = unpack_layer(layer)
        self.layer = layer
        self.register_buffer("residual", values["residual"].bfloat16().contiguous(), persistent=False)
        self.register_buffer("smooth", values["smooth"].clone(), persistent=False)
        self.down = nn.Parameter(values["down"].float())
        self.up = nn.Parameter(values["up"].float())
        self.in_features, self.out_features = layer.in_features, layer.out_features
        self.rank = layer.rank

    @torch.no_grad()
    def sync(self):
        versions = (self.down._version, self.up._version)
        if getattr(self, "_packed_versions", None) == versions:
            return
        packer = NunchakuWeightPacker(4)
        down, up = self.down.bfloat16(), self.up.bfloat16()
        self.layer.proj_down.copy_(packer.pack_lowrank_weight(down, down=True))
        self.layer.proj_up.copy_(packer.pack_lowrank_weight(up, down=False))
        self.layer.stable_down.copy_(down)
        self._packed_versions = versions

    def forward(self, x):
        return _QuantLinear.apply(x, self.down, self.up, self)


class _NativeMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, d1, u1, d2, u2, module):
        from native_mlp_fusion import forward

        ctx.module = module
        ctx.save_for_backward(x, d1, u1, d2, u2)
        with torch.cuda.device(x.device):
            module.fc1.sync()
            module.fc2.sync()
            return forward(SimpleNamespace(fc1=module.fc1.layer, fc2=module.fc2.layer), x)

    @staticmethod
    def backward(ctx, grad):
        x, *params = ctx.saved_tensors
        module = ctx.module
        dx = torch.empty_like(x)
        dp = [torch.zeros_like(p) for p in params]
        # Recompute one chunk at a time using native FP4 linear forwards.
        for start in range(0, x.shape[0], 2048):
            with torch.enable_grad():
                local = x[start : start + 2048].detach().requires_grad_(True)
                y = module.fc1(local)
                # Native FC1 has [gate64, up64, gate64, up64, ...] row order.
                paired = y.reshape(y.shape[0], -1, 2, 64)
                gate = paired[:, :, 0].reshape(y.shape[0], -1)
                value = paired[:, :, 1].reshape(y.shape[0], -1)
                z = module.fc2(torch.nn.functional.silu(gate) * value)
                gradients = torch.autograd.grad(z, [local, *params], grad[start : start + 2048])
            dx[start : start + 2048] = gradients[0]
            for total, part in zip(dp, gradients[1:]):
                total.add_(part)
        return dx, *dp, None


def native_train_mlp(self, x):
    return _NativeMLP.apply(x, self.fc1.down, self.fc1.up, self.fc2.down, self.fc2.up, self)
