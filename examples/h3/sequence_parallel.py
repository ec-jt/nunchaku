"""Experimental Ulysses-style token/head exchange for dense H3 attention.

Ranks in each sequence group hold the same weights. Linears operate on token shards;
two all-to-all exchanges distribute full sequences over disjoint heads.
Padding is removed from attention keys/values so it cannot affect softmax.
"""

import math
import types

import torch
import torch.distributed as dist


def parallel_attention(self, x, rope_freqs=None, transformer_options=None):
    import comfy.quant_ops
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

    group = getattr(self, "sp_group", None)
    world = dist.get_world_size(group)
    tokens, heads, dim = x.shape[0], self.heads, self.head_dim
    if heads % world:
        raise ValueError("The number of heads must be divisible by the world size")
    qkv = self.qkv_proj(x).reshape(tokens, 3, heads, dim)
    q, k = qkv[:, 0].unsqueeze(0), qkv[:, 1].unsqueeze(0)
    comfy.quant_ops.ck.rms_rope_split_half_(
        q,
        k,
        rope_freqs,
        self.q_norm.weight,
        self.k_norm.weight,
        epsilon=self.q_norm.eps,
        rot_dim=rope_freqs.shape[-3] * 2,
    )
    local_heads = heads // world
    send = qkv.reshape(tokens, 3, world, local_heads, dim).permute(2, 0, 1, 3, 4).contiguous()
    received = torch.empty_like(send)
    dist.all_to_all_single(received, send, group=group)
    total = transformer_options["h3_sp_tokens"]
    gathered = received.reshape(world * tokens, 3, local_heads, dim)[:total]
    q, k, v = [AttentionTensorContainer(gathered[:, i].transpose(0, 1).unsqueeze(0)) for i in range(3)]
    attended = optimized_attention(
        q,
        k,
        v,
        local_heads,
        preferred_attention=self.comfy_attention,
        mask=None,
        skip_reshape=True,
        transformer_options=transformer_options,
    )
    attended = attended.reshape(total, local_heads, dim)
    send_back = torch.zeros(world * tokens, local_heads, dim, device=x.device, dtype=x.dtype)
    send_back[:total].copy_(attended)
    send_back = send_back.reshape(world, tokens, local_heads, dim)
    received_back = torch.empty_like(send_back)
    dist.all_to_all_single(received_back, send_back, group=group)
    output = received_back.permute(1, 0, 2, 3).reshape(tokens, heads * dim)
    return self.out_proj(output)


def parallel_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
    from comfy.ldm.minimax.model import rope_rotation_table

    group = getattr(self, "sp_group", None)
    world, rank = dist.get_world_size(group), dist.get_rank(group)
    total = h.shape[0]
    chunk = math.ceil(total / world)
    start, stop = rank * chunk, min((rank + 1) * chunk, total)
    local = torch.zeros(chunk, h.shape[-1], device=h.device, dtype=h.dtype)
    local[: stop - start].copy_(h[start:stop])
    rope = rope_rotation_table(self.rope_freqs(layout.position_ids, h.device), h.dtype)
    local_rope = torch.cat(
        [rope[:, start:stop], rope[:, -1:].expand(-1, chunk - (stop - start), -1, -1, -1, -1)], dim=1
    )
    segments = []
    for a, b, tag in mod_segments:
        left, right = max(a, start), min(b, stop)
        if left < right:
            if isinstance(tag, torch.Tensor):
                tag = tag[left - a : right - a]
            segments.append((left - start, right - start, tag))
    if stop - start < chunk:
        tag = mod_segments[-1][2]
        if isinstance(tag, torch.Tensor):
            tag = tag[-1]
        segments.append((stop - start, chunk, tag))
    transformer_options["h3_sp_tokens"] = total
    for i, block in enumerate(self.blocks):
        transformer_options["block_index"] = i
        local = block(local, t_emb, segments, local_rope, transformer_options=transformer_options)
    gathered = torch.empty(world * chunk, h.shape[-1], device=h.device, dtype=h.dtype)
    dist.all_gather_into_tensor(gathered, local.contiguous(), group=group)
    return gathered[:total]


def enable_sequence_parallel(model, group=None):
    if not dist.is_initialized():
        raise RuntimeError("Initialize torch.distributed before enabling sequence parallelism")
    for block in model.blocks:
        if block.attn.heads % dist.get_world_size(group):
            raise ValueError("Sequence parallel size must divide the local attention heads")
        block.attn.sp_group = group
        block.attn.forward = types.MethodType(parallel_attention, block.attn)
    model.sp_group = group
    model._run_blocks = types.MethodType(parallel_blocks, model)
