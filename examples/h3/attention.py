"""Explicit dense INT8 and Sol sparse attention experiments for H3.

Only the main denoising blocks change. Sol keeps text and audio rows exact,
includes the pooled tail, and switches to dense INT8 for the final steps.
"""

import math
import os
import types

import torch


def attention_kernel(module, q, k, v, options):
    """Input/output layout: sequence, heads, channels; no padding keys."""
    import comfy_kitchen as ck

    config = module.h3_attention_config
    step = options.get("h3_step", 0)
    backend = config["backend"]
    if backend == "bf16":
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return (
                torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0).contiguous(),
                    k.transpose(0, 1).unsqueeze(0).contiguous(),
                    v.transpose(0, 1).unsqueeze(0).contiguous(),
                )
                .squeeze(0)
                .transpose(0, 1)
            )
    use_vc = backend == "vc" or (backend == "sol-vc" and step >= config["sol_end_step"])
    if use_vc:
        from vc_attention import vc_attention, video_permutation

        qh, kh, vh = [a.transpose(0, 1).unsqueeze(0).contiguous() for a in (q, k, v)]
        smooth = step < math.ceil(options.get("h3_steps", 8) / 4)
        permutation = None
        if smooth:
            layout = options["minimax_h3_layout"]
            start, stop = next((a, b) for a, b, kind in layout.segments if kind == "video")
            key = (tuple(layout.signature), tuple(vh.shape), str(vh.device))
            cache = getattr(module, "h3_vc_permutation", None)
            if step % 4 == 0 or cache is None or cache[0] != key:
                cache = (key, video_permutation(vh, start, stop))
                module.h3_vc_permutation = cache
            permutation = cache[1]
        return (
            vc_attention(
                qh,
                kh,
                vh,
                smooth=smooth,
                permutation=permutation,
                native_preprocess=True,
                fused_qk=True,
                three_pass=os.environ.get("H3_VC_PREPROCESS", "three") == "three",
            )
            .squeeze(0)
            .transpose(0, 1)
        )
    use_sage3 = backend == "sage3" or (backend == "sage3-hybrid" and 0 < step < options.get("h3_steps", 8) - 1)
    if use_sage3:
        from sageattn3 import sageattn3_blackwell

        return (
            sageattn3_blackwell(
                q.transpose(0, 1).unsqueeze(0).contiguous(),
                k.transpose(0, 1).unsqueeze(0).contiguous(),
                v.transpose(0, 1).unsqueeze(0).contiguous(),
                is_causal=False,
            )
            .squeeze(0)
            .transpose(0, 1)
        )
    if config["backend"] in ("sol", "sol-vc") and options.get("h3_step", 0) < config["sol_end_step"]:
        layout = options["minimax_h3_layout"]
        video_start = next(a for a, _, kind in layout.segments if kind == "video")
        sink = [0, math.ceil(video_start / 64)]
        return ck.sol_attn(
            q.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            tau=config["sol_tau"],
            sink_blocks=sink,
            sink_q=sink,
            tail=True,
        ).squeeze(0)
    return (
        ck.int8_attention(
            q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
        )
        .squeeze(0)
        .transpose(0, 1)
    )


def resident_attention(self, x, rope_freqs=None, transformer_options=None):
    import comfy_kitchen as ck

    tokens = x.shape[0]
    qkv = self.qkv_proj(x).reshape(tokens, 3, self.heads, self.head_dim)
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    if getattr(self, "h3_arithmetic_config", {}).get("qk"):
        from native_arithmetic import prepare_qk

        prepare_qk(self, qkv, rope_freqs)
    elif rope_freqs is None:
        q, k = self.q_norm(q), self.k_norm(k)
    else:
        ck.rms_rope_split_half_(
            q.unsqueeze(0),
            k.unsqueeze(0),
            rope_freqs,
            self.q_norm.weight,
            self.k_norm.weight,
            epsilon=self.q_norm.eps,
            rot_dim=rope_freqs.shape[-3] * 2,
        )
    out = attention_kernel(self, q, k, v, transformer_options or {})
    return self.out_proj(out.reshape(tokens, self.heads * self.head_dim))


def enable_fast_attention(model, backend, sol_tau=1.0, sol_end_step=6):
    import comfy_kitchen as ck

    if backend not in ("bf16", "int8", "sol", "sage3", "sage3-hybrid", "vc", "sol-vc"):
        raise ValueError("Unknown experimental attention backend")
    if backend != "bf16" and not ck.int8_attention_is_available(torch.device("cuda", torch.cuda.current_device())):
        raise RuntimeError("The pinned comfy-kitchen INT8 kernel is unavailable")
    if backend in ("sol", "sol-vc") and not ck.sol_attn_is_available(
        torch.device("cuda", torch.cuda.current_device()), 128
    ):
        raise RuntimeError("The pinned comfy-kitchen Sol kernel is unavailable")
    if backend.startswith("sage3"):
        from sageattn3 import sageattn3_blackwell  # noqa: F401
    if backend in ("vc", "sol-vc"):
        from vc_attention import extension

        extension()
    config = dict(backend=backend, sol_tau=sol_tau, sol_end_step=sol_end_step)
    for block in model.blocks:
        block.attn.h3_attention_config = config
        if not hasattr(block.attn, "sp_group"):
            block.attn.forward = types.MethodType(resident_attention, block.attn)
    model.h3_attention_config = config
