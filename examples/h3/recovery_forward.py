"""Differentiable SMD8 capacity placement with deployed quantization forwards.

VC backward uses dense BF16 SDPA as a surrogate. Packet backward is identity.
SP7 token padding, four-head groups and native fused SwiGLU are retained, but
physical communication is local pack/unpack: equivalence must be measured.
"""

import math
import types

import torch
import torch.nn.functional as F


class _Packet(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, precision):
        from transport_precision import pack, unpack

        shape = (1, *x.shape)
        source = x.reshape(shape)
        return unpack(pack(source, precision), shape, x.dtype, precision).reshape(x.shape)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class _QKRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, rope, module):
        from native_arithmetic import prepare_qk

        ctx.module = module
        ctx.save_for_backward(qkv, rope)
        return prepare_qk(module, qkv.clone(), rope)

    @staticmethod
    def backward(ctx, grad):
        from native_arithmetic import rotary

        source, rope = ctx.saved_tensors
        module = ctx.module
        with torch.enable_grad():
            x = source.detach().requires_grad_(True)
            q, k = [
                rotary(F.rms_norm(x[:, axis], (module.head_dim,), norm.weight, norm.eps), rope)
                for axis, norm in ((0, module.q_norm), (1, module.k_norm))
            ]
            result = torch.stack((q, k, x[:, 2]), dim=1)
            dx = torch.autograd.grad(result, x, grad)[0]
        return dx, None, None


class _VC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, module, options):
        from attention import attention_kernel

        ctx.save_for_backward(q, k, v)
        return attention_kernel(module, q, k, v, options)

    @staticmethod
    def backward(ctx, grad):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with torch.enable_grad(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            args = [x.detach().transpose(0, 1)[None].contiguous().requires_grad_(True) for x in ctx.saved_tensors]
            result = F.scaled_dot_product_attention(*args)
            gradients = torch.autograd.grad(result, args, grad.transpose(0, 1)[None].contiguous())
        return *(g[0].transpose(0, 1) for g in gradients), None, None


def padded_linear(module, x, world=7):
    """Use the same token-shard GEMM shapes as SP7, including padded tail rows."""
    local = math.ceil(x.shape[0] / world)
    padded = F.pad(x, (0, 0, 0, local * world - x.shape[0]))
    return torch.cat([module(part) for part in padded.split(local)])[: x.shape[0]]


def attention_forward(self, x, rope_freqs=None, transformer_options=None):
    options = transformer_options or {}
    tokens = x.shape[0]
    qkv = padded_linear(self.qkv_proj, x).reshape(tokens, 3, self.heads, self.head_dim)
    qkv = _QKRope.apply(qkv, rope_freqs, self)
    qkv = _Packet.apply(qkv, self.recovery_packet_precision)
    if not hasattr(self, "recovery_head_modules"):
        self.recovery_head_modules = {}
    output = []
    for start in range(0, self.heads, 4):
        stop = min(start + 4, self.heads)
        module = self.recovery_head_modules.setdefault(
            start, types.SimpleNamespace(h3_attention_config=self.h3_attention_config)
        )
        part = _VC.apply(qkv[:, 0, start:stop], qkv[:, 1, start:stop], qkv[:, 2, start:stop], module, options)
        output.append(_Packet.apply(part, self.recovery_packet_precision).reshape(tokens, -1))
    return padded_linear(self.out_proj, torch.cat(output, -1))


def block_forward(self, x, t_emb, segments, rope_freqs, transformer_options=None):
    from comfy.ldm.minimax.model import _mod_row

    shift1, scale1, gate1, shift2, scale2, gate2 = self.adaln_proj(t_emb)

    def mod(value, shift, scale):
        return torch.cat(
            [
                value[a:b] * (1 + _mod_row(scale, row, value.dtype)) + _mod_row(shift, row, value.dtype)
                for a, b, row in segments
            ]
        )

    def gated(value, other, gate):
        return torch.cat([value[a:b] + other[a:b] * _mod_row(gate, row, value.dtype) for a, b, row in segments])

    h = mod(self.norm1(x), shift1, scale1)
    x = gated(x, self.attn(h, rope_freqs, transformer_options), gate1)
    h = mod(self.norm2(x), shift2, scale2)
    return gated(x, padded_linear(self.mlp, h), gate2)
