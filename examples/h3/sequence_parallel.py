"""Experimental Ulysses-style token/head exchange for dense H3 attention.

Ranks in each sequence group hold the same weights. Linears operate on token shards;
two all-to-all exchanges distribute full sequences over disjoint heads.
Padding is removed from attention keys/values so it cannot affect softmax.
"""

import math
import os
import types

import torch
import torch.distributed as dist


def exchange_tokens(send, group, precision="bf16"):
    """Optional per-token/head eight-bit transport; NCCL moves payload bytes."""
    if precision in ("int8_native", "int8_ipc", "int8_ipc_events", "int8_ipc_kernel", "int8_ipc_push"):
        from transport_kernels import pack_int8, unpack_int8

        packet = pack_int8(send)
        if precision.startswith("int8_ipc"):
            from ipc_transport import exchange

            packet_out = exchange(
                packet,
                group,
                events=precision in ("int8_ipc_events", "int8_ipc_kernel", "int8_ipc_push"),
                kernel=precision == "int8_ipc_kernel",
                push=precision == "int8_ipc_push",
            )
        else:
            packet_out = torch.empty_like(packet)
            dist.all_to_all_single(packet_out, packet, group=group)
        return unpack_int8(packet_out, send.shape, send.dtype)
    received = torch.empty_like(send)
    if precision == "bf16":
        dist.all_to_all_single(received, send, group=group)
    elif precision in ("fp8", "int8", "int8_packed"):
        maximum = 448 if precision == "fp8" else 127
        scale = send.float().abs().amax(-1, keepdim=True).clamp_min_(1e-8).div_(maximum)
        normalized = send.float() / scale
        dtype = torch.float8_e4m3fn if precision == "fp8" else torch.int8
        if precision != "fp8":
            normalized = normalized.round_().clamp_(-127, 127)
        packed = normalized.to(dtype).view(torch.uint8)
        if precision == "int8_packed":
            world = send.shape[0]
            data_bytes = packed.numel() // world
            scale_bytes = scale.numel() * scale.element_size() // world
            # Align every destination's starting address for NCCL's vectorized path.
            packet_bytes = math.ceil((data_bytes + scale_bytes) / 256) * 256
            packet = torch.empty(world, packet_bytes, dtype=torch.uint8, device=send.device)
            packet[:, :data_bytes].copy_(packed.reshape(world, -1))
            packet[:, data_bytes : data_bytes + scale_bytes].copy_(
                scale.contiguous().view(torch.uint8).reshape(world, -1)
            )
            packet[:, data_bytes + scale_bytes :].zero_()
            packet_out = torch.empty_like(packet)
            dist.all_to_all_single(packet_out, packet, group=group)
            packed_out = packet_out[:, :data_bytes].reshape(packed.shape)
            scale_out = packet_out[:, data_bytes : data_bytes + scale_bytes].view(torch.float32).reshape(scale.shape)
        else:
            packed_out, scale_out = torch.empty_like(packed), torch.empty_like(scale)
            dist.all_to_all_single(packed_out, packed.contiguous(), group=group)
            dist.all_to_all_single(scale_out, scale.contiguous(), group=group)
        received.copy_(packed_out.view(dtype).float() * scale_out)
    else:
        raise ValueError(f"Unknown transport precision: {precision}")
    return received


def parallel_attention(self, x, rope_freqs=None, transformer_options=None):
    import comfy.quant_ops
    from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention

    group = getattr(self, "sp_group", None)
    world = dist.get_world_size(group)
    tokens, heads, dim = x.shape[0], self.heads, self.head_dim
    if heads % world:
        raise ValueError("The number of heads must be divisible by the world size")
    fusion = os.environ.get("H3_QKV_FUSION", "off")
    if fusion != "off" and (
        getattr(self, "h3_transport", "bf16") != "int8_ipc_events"
        or os.environ.get("H3_ATTENTION_PIPELINE", "off") == "off"
        or os.environ.get("H3_PIPELINE_SCHEDULE", "per_chunk") != "grouped"
    ):
        raise ValueError("QKV fusion requires the grouped IPC head pipeline")
    if fusion not in ("off", "pack", "native", "arithmetic"):
        raise ValueError("Unknown QKV fusion mode")
    native_qk = getattr(self, "h3_arithmetic_config", {}).get("qk", False)
    if native_qk and fusion not in ("off", "arithmetic"):
        raise ValueError("Native QK arithmetic requires its compatible packet fusion")
    if fusion == "arithmetic" and not native_qk:
        raise ValueError("Arithmetic packet fusion requires native QK arithmetic")
    qkv = None if fusion == "native" else self.qkv_proj(x).reshape(tokens, 3, heads, dim)
    fused_pack = fusion != "off"
    if fusion == "arithmetic":
        from native_arithmetic import normalize_qk

        normalized = normalize_qk(self, qkv)
    elif native_qk:
        from native_arithmetic import prepare_qk

        prepare_qk(self, qkv, rope_freqs)
    elif not fused_pack:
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
    precision = getattr(self, "h3_transport", "bf16")
    # Native projection writes the exchange buffers itself. This zero-stride
    # view supplies metadata and records x's storage lifetime; it is never read
    # as a QKV tensor. No projection-sized placeholder allocation is needed.
    send = (
        x.as_strided((world, tokens, 3, local_heads, dim), (0, 0, 0, 0, 0))
        if fusion == "native"
        else qkv.reshape(tokens, 3, world, local_heads, dim).permute(2, 0, 1, 3, 4)
    )
    if precision not in ("int8_native", "int8_ipc", "int8_ipc_events", "int8_ipc_kernel", "int8_ipc_push"):
        send = send.contiguous()
    total = transformer_options["h3_sp_tokens"]
    pipeline = os.environ.get("H3_ATTENTION_PIPELINE", "off")
    if pipeline not in ("off", "serial", "overlap"):
        raise ValueError("Unknown attention pipeline mode")
    if pipeline != "off":
        if precision != "int8_ipc_events":
            raise ValueError("Head pipelining requires event-ordered INT8 IPC transport")
        from attention_pipeline import run

        def attend(gathered, start, stop):
            if hasattr(self, "h3_attention_config"):
                from attention import attention_kernel

                # Full VC can cache a distinct permutation for each head chunk.
                # Reusing one cache across chunks with identical shapes would
                # silently use the preceding chunk's grouping on later steps.
                if not hasattr(self, "h3_head_attention_modules"):
                    self.h3_head_attention_modules = {}
                key = (start, stop)
                if key not in self.h3_head_attention_modules:
                    self.h3_head_attention_modules[key] = types.SimpleNamespace(
                        h3_attention_config=self.h3_attention_config
                    )
                return attention_kernel(
                    self.h3_head_attention_modules[key],
                    gathered[:, 0],
                    gathered[:, 1],
                    gathered[:, 2],
                    transformer_options,
                )
            q, k, v = [AttentionTensorContainer(gathered[:, i].transpose(0, 1).unsqueeze(0)) for i in range(3)]
            return optimized_attention(
                q,
                k,
                v,
                stop - start,
                preferred_attention=self.comfy_attention,
                mask=None,
                skip_reshape=True,
                transformer_options=transformer_options,
            )

        prepare = None
        if fusion == "native":
            from native_qkv_packet import project

            def prepare(spans, exchanges):
                project(
                    self.qkv_proj,
                    x,
                    rope_freqs,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    world,
                    spans,
                    exchanges,
                    self.q_norm.eps,
                )

        elif fusion == "arithmetic":
            from native_arithmetic_packet import pack

            def prepare(spans, exchanges):
                stream = torch.cuda.current_stream(x.device)
                for value in normalized:
                    value.record_stream(stream)
                for (start, stop), exchange in zip(spans, exchanges):
                    pack(qkv, normalized, rope_freqs, world, start, stop, exchange.local)

        elif fused_pack:
            from qkv_pack_fusion import pack

            def prepare(spans, exchanges):
                for (start, stop), exchange in zip(spans, exchanges):
                    pack(
                        qkv,
                        rope_freqs,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        world,
                        start,
                        stop,
                        self.q_norm.eps,
                        exchange.local,
                    )

        received_back = run(send, total, attend, group, overlap=pipeline == "overlap", prepare=prepare)
        output = received_back.permute(1, 0, 2, 3).reshape(tokens, heads * dim)
        return self.out_proj(output)
    if fused_pack:
        raise ValueError("Fused QKV packing requires the grouped head pipeline")
    received = exchange_tokens(send, group, precision)
    gathered = received.reshape(world * tokens, 3, local_heads, dim)[:total]
    if hasattr(self, "h3_attention_config"):
        from attention import attention_kernel

        attended = attention_kernel(self, gathered[:, 0], gathered[:, 1], gathered[:, 2], transformer_options)
    else:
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
    received_back = exchange_tokens(send_back, group, precision)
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
    if os.environ.get("H3_IPC_ALLGATHER") == "1":
        from ipc_transport import all_gather

        gathered = all_gather(local, group)
    else:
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
