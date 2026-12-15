"""Local straight-through derivatives at saved states of an actual SP7 FP4+VC evaluation.

No gradients through rounding, IPC events or VC's integer kernels. Use the
unquantized SMD matrices for linear adjoints, dense FlashAttention for VC
and identity for packet rounding. Keep the original joint audio/video order.
"""

from contextlib import contextmanager

import torch
import torch.distributed as dist
import torch.nn.functional as F
from native_arithmetic import rotary
from policy_common import rows
from smd import NativeSMDWeights


def norm_vjp(x, norm, g):
    with torch.enable_grad():
        source = x.detach().float().requires_grad_()
        y = F.rms_norm(source, (source.size(-1),), norm.weight.detach().float(), norm.eps)
        return torch.autograd.grad(y, source, g.float())[0]


def multiply(x, table, segments, offset=0.0):
    return torch.cat([x[a:b] * (offset + table[row].float()) for a, b, row in segments])


def swap(x):
    if x.size(0) == 1:
        return x
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    dist.all_to_all_single(out, x.contiguous())
    return out


def to_heads(x, total, world):
    # Local sequence, all heads -> real sequence, local heads.
    length, streams, heads, d = x.shape
    assert heads % world == 0
    part = x.reshape(length, streams, world, heads // world, d).permute(2, 0, 1, 3, 4)
    return swap(part).flatten(0, 1)[:total]


def to_sequence(x, length, world):
    total, streams, heads, d = x.shape
    part = x.new_zeros(world * length, streams, heads, d)
    part[:total] = x
    return swap(part.view(world, length, streams, heads, d)).permute(1, 2, 0, 3, 4).reshape(length, streams, -1, d)


def sdpa_vjp(qkv, g):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with torch.enable_grad(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        parts = [x.transpose(0, 1).unsqueeze(0).contiguous().detach().requires_grad_() for x in qkv.unbind(1)]
        out = F.scaled_dot_product_attention(*parts)
        deriv = torch.autograd.grad(out, parts, g.transpose(0, 1).unsqueeze(0).contiguous())
    return torch.stack([v.squeeze(0).transpose(0, 1) for v in deriv], 1)


def attention_vjp(module, x, rope, g, total, world):
    from native_arithmetic import prepare_qk

    n = len(x)
    # Reevaluate the real FP4 QKV on the exact modulation, with the serving QK rounding.
    raw = module.qkv_proj(x).view(n, 3, module.heads, module.head_dim)
    post = prepare_qk(module, raw.clone(), rope)
    qkv = to_heads(post, total, world)
    d = to_heads(g.view(n, 1, module.heads, module.head_dim), total, world)
    diff = to_sequence(sdpa_vjp(qkv, d[:, 0]), n, world)
    del qkv, post, d
    with torch.enable_grad():
        for axis, norm in enumerate([module.q_norm, module.k_norm]):
            arg = raw[:, axis].float().detach().requires_grad_()
            q = F.rms_norm(arg, (module.head_dim,), norm.weight.detach().float(), norm.eps)
            y = rotary(q, rope)
            diff[:, axis].copy_(torch.autograd.grad(y, arg, diff[:, axis].float())[0])
    return diff.flatten(1)


def swiglu_vjp(raw, g):
    # Packed FC1 row order is gate[0:64], value[0:64], gate[64:128], ...
    gate, up = raw.view(len(g), -1, 2, 64).unbind(2)
    a, b = gate.flatten(1).float(), up.flatten(1).float()
    sig = a.sigmoid()
    return torch.cat([g * b * sig * (1 + a * (1 - sig)), g * a * sig], 1).to(g.dtype)


@contextmanager
def capture(model):
    """One recomputed step at a time. Residuals are updated in-place."""
    tape = {"states": []}

    def save(module, args):
        tape["states"].append(args[0].detach().to("cpu", copy=True))

    def begin(module, args, kw):
        tape.update(temb=args[1], segments=args[2], rope=args[3], total=kw["transformer_options"]["h3_sp_tokens"])

    def final(module, args):
        # The full sequence is gathered by the serving model just once.
        tape.update(targets=args[2:4])

    def finish(module, args, out):
        tape["exit"] = out.detach().clone()

    handles = [
        model.blocks[0].register_forward_pre_hook(begin, with_kwargs=True),
        model.blocks[-1].register_forward_hook(finish),
        model.final_layer.register_forward_pre_hook(final),
    ]
    for b in model.blocks:
        handles.extend([n.register_forward_pre_hook(save) for n in (b.norm1, b.norm2)])
    try:
        yield tape
    finally:
        for h in handles:
            h.remove()


class Backward:
    def __init__(self, root, model, device):
        self.source = NativeSMDWeights(root / "models/smd8-t2va-fused/transformer")
        self.model = model
        self.device = device
        self.cache = {}
        self.world = dist.get_world_size()
        self.rank = dist.get_rank()
        assert self.world == 7 and model.final_layer.pdd_steps == 1

    def linear(self, i, name, g):
        key = f"blocks.{i}.{name}"
        if key not in self.cache:
            self.cache[key] = self.source.projection(key)
        w = self.cache[key]
        assert w.dtype == torch.bfloat16 and w.shape[0] == g.size(-1)
        return g.to(w.dtype) @ w.to(self.device, non_blocking=True)

    @torch.no_grad()
    def __call__(self, tape, dv, da):
        from comfy.ldm.minimax.model import _mod_scale_shift, unpack_audio, unpatchify_video

        # Leave the serving inference context before constructing any gradient graph.
        tape["rope"] = tape["rope"].clone()
        x = tape["exit"].clone()
        segments = tape["segments"]
        n = len(x)
        start = self.rank * n
        head = self.model.final_layer
        _, scale = head.adaln_proj(tape["temb"])
        g = torch.zeros_like(x, dtype=torch.float32)
        slices = []
        for (a, b, row), v, name, out in zip(
            tape["targets"], (dv, da), ("video", "audio"), (head.video_out, head.audio_out), strict=True
        ):
            assert isinstance(row, int)
            lo, hi = max(a, start), min(b, start + n)
            local = slice(lo - start, hi - start)
            target = slice(lo - a, hi - a)
            slices.append((local, target, hi > lo))
            if hi > lo:
                # H3 returns negative unpatchified head predictions.
                h = -rows(v, name)[target] @ out.weight.float()
                g[local] = norm_vjp(x[local], head.norm, h * (1 + scale[row].float()))
        assert len(tape["states"]) == 100
        levels = []
        for i in reversed(range(50)):
            block = self.model.blocks[i]
            s1, m1, f1, s2, m2, f2 = block.adaln_proj(tape["temb"])
            mid = tape["states"].pop().to(self.device)
            h = _mod_scale_shift(block.norm2(mid), s2, m2, segments)
            dy = self.linear(i, "mlp.fc2", multiply(g, f2, segments))
            assert block.mlp.fc1.h3_gate_up_interleaved
            dact = swiglu_vjp(block.mlp.fc1(h), dy)
            d = self.linear(i, "mlp.fc1", dact)
            g.add_(norm_vjp(mid, block.norm2, multiply(d, m2, segments, 1.0)))
            del mid, dy, dact, d, h
            x = tape["states"].pop().to(self.device)
            h = _mod_scale_shift(block.norm1(x), s1, m1, segments)
            dy = self.linear(i, "attn.out_proj", multiply(g, f1, segments))
            dq = attention_vjp(block.attn, h, tape["rope"], dy, tape["total"], self.world)
            d = self.linear(i, "attn.qkv_proj", dq)
            g.add_(norm_vjp(x, block.norm1, multiply(d, m1, segments, 1.0)))
            del dy, dq, d, h
            levels.append(g.square().sum())
        packed = torch.stack(levels)
        dist.all_reduce(packed)
        assert torch.isfinite(packed).all() and (packed > 0).all()
        inputs = []
        for (local, target, live), proj, v, name in zip(
            slices,
            (self.model.video_patch_proj, self.model.audio_patch_proj),
            (dv, da),
            ("video", "audio"),
            strict=True,
        ):
            buf = torch.zeros_like(rows(v, name), memory_format=torch.contiguous_format)
            if live:
                buf[target] = g[local] @ proj.weight.float()
            dist.all_reduce(buf)
            inputs.append(buf)
        return (unpatchify_video(inputs[0], 37, 24, 42, 24, (1, 2, 2)), unpack_audio(inputs[1])), packed.sqrt().tolist()
