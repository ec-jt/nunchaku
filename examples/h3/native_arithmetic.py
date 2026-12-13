"""Opt-in native residual and QK/RoPE arithmetic for the eight-step T2VA experiment."""

import os
import types

import torch
import torch.nn.functional as F


def gated_residual(x, gate, other, segments, implementation="torch"):
    for start, stop, row in segments:
        selected = gate[row].to(x.dtype)
        if implementation == "torch":
            x[start:stop].add_(other[start:stop] * selected)
        elif implementation == "fused":
            from native_arithmetic_kernels import residual

            residual(x[start:stop], other[start:stop], selected)
        else:
            raise ValueError("Unknown native arithmetic implementation")
    return x


def rotary(x, rope):
    """Native BF16 multiply, multiply, add boundaries from the split-half table."""
    half = rope.shape[-3]
    cos = rope[0, :, 0, :, 0, 0][:, None].to(x.dtype)
    sin = rope[0, :, 0, :, 1, 0][:, None].to(x.dtype)
    first, second = x[..., :half], x[..., half : 2 * half]
    return torch.cat((first * cos + (-second) * sin, second * cos + first * sin, x[..., 2 * half :]), dim=-1)


def normalize_qk(module, qkv):
    return tuple(
        F.rms_norm(qkv[:, axis], (module.head_dim,), norm.weight, norm.eps)
        for axis, norm in ((0, module.q_norm), (1, module.k_norm))
    )


def prepare_qk(module, qkv, rope):
    """Preserve PyTorch native RMSNorm, then native rotary rounding; V is unchanged."""
    implementation = module.h3_arithmetic_config["implementation"]
    q, k = normalize_qk(module, qkv)
    if rope is None:
        qkv[:, 0].copy_(q)
        qkv[:, 1].copy_(k)
    elif implementation == "torch":
        qkv[:, 0].copy_(rotary(q, rope))
        qkv[:, 1].copy_(rotary(k, rope))
    elif implementation == "fused":
        from native_arithmetic_kernels import rotary_into

        rotary_into(q, rope, qkv[:, 0])
        rotary_into(k, rope, qkv[:, 1])
    else:
        raise ValueError("Unknown native arithmetic implementation")
    return qkv


def block_forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options=None, attention=None):
    from comfy.ldm.minimax.model import MLP_CHUNK_TOKENS, _mod_scale_shift

    options = transformer_options or {}
    attention = self.attn if attention is None else attention
    implementation = self.h3_arithmetic_config["implementation"]
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
    h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
    x = gated_residual(
        x, gate_msa, attention(h, rope_freqs=rope_freqs, transformer_options=options), mod_segments, implementation
    )
    h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
    if h.shape[0] <= MLP_CHUNK_TOKENS:
        return gated_residual(x, gate_mlp, self.mlp(h), mod_segments, implementation)
    for part in h.tensor_split(2):
        part.copy_(self.mlp(part))
    return gated_residual(x, gate_mlp, h, mod_segments, implementation)


def attention_forward(self, x, rope_freqs=None, transformer_options=None):
    # Keep the existing dense attention dispatch: this override isolates QK/RoPE.
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

    qkv = prepare_qk(self, self.qkv_proj(x).reshape(x.shape[0], 3, self.heads, self.head_dim), rope_freqs)
    q, k, v = [AttentionTensorContainer(qkv[:, i].transpose(0, 1).unsqueeze(0)) for i in range(3)]
    output = optimized_attention(
        q,
        k,
        v,
        self.heads,
        preferred_attention=self.comfy_attention,
        mask=None,
        skip_reshape=True,
        transformer_options=transformer_options or {},
    )
    return self.out_proj(output.squeeze(0))


def enable_arithmetic(model, mode, implementation="fused"):
    if mode not in ("port", "residual", "qk", "both") or implementation not in ("torch", "fused"):
        raise ValueError("Unknown H3 arithmetic experiment")
    if hasattr(model, "h3_arithmetic_config"):
        raise ValueError("Reload the model to change arithmetic modes")
    if mode == "port":
        return model
    student = getattr(model, "h3_smd_config", None) or getattr(model, "pdd_config", {})
    if not getattr(model, "h3_exact_adaln_config", None) or student.get("nfe") != 8:
        raise ValueError("Native arithmetic experiment requires the guarded exact eight-step T2VA cache")
    if mode in ("qk", "both") and os.environ.get("H3_QKV_FUSION", "off") not in ("off", "arithmetic"):
        raise ValueError("Native QK arithmetic cannot use the older QKV packet fusion")
    config = {"mode": mode, "implementation": implementation, "qk": mode in ("qk", "both")}
    for block in model.blocks:
        block.h3_arithmetic_config = config
        if mode in ("residual", "both"):
            block.forward = types.MethodType(block_forward, block)
        if config["qk"]:
            block.attn.h3_arithmetic_config = config
            block.attn.forward = types.MethodType(attention_forward, block.attn)
    model.h3_arithmetic_config = config
    return model
