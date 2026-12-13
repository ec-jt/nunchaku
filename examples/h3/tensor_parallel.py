"""Resident TP within adjacent GPU pairs, Ulysses SP between pairs.

QKV and SwiGLU input projections are column parallel; their output projections
are row parallel with one reduction each. Packed FP4 values are not changed.
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from sequence_parallel import enable_sequence_parallel

from nunchaku.models.linear import SVDQW4A4Linear
from nunchaku.quantization.shard_fp4 import shard_nvfp4_linear


@dataclass
class ParallelGroups:
    tp: object
    sp: object
    tp_size: int
    tp_rank: int
    tp_ranks: list
    sp_ranks: list


def create_parallel_groups(tp_size=2):
    world, rank = dist.get_world_size(), dist.get_rank()
    if world % tp_size:
        raise ValueError("Tensor parallel size must divide world size")
    result = {}
    for start in range(0, world, tp_size):
        ranks = list(range(start, start + tp_size))
        group = dist.new_group(ranks)
        if rank in ranks:
            result.update(tp=group, tp_rank=ranks.index(rank), tp_ranks=ranks)
    for offset in range(tp_size):
        ranks = list(range(offset, world, tp_size))
        group = dist.new_group(ranks)
        if rank in ranks:
            result.update(sp=group, sp_ranks=ranks)
    return ParallelGroups(tp_size=tp_size, **result)


class RowParallel(torch.nn.Module):
    def __init__(self, linear, group):
        super().__init__()
        self.linear = linear
        self.group = group

    def forward(self, x):
        if isinstance(self.linear, SVDQW4A4Linear):
            # The fused kernel rounds the rank-R activations before the up
            # projection. Sum those small FP32 states first, so TP does not
            # independently round each half of the low-rank branch.
            shape = (*x.shape[:-1], self.linear.out_features)
            flat = x.reshape(-1, self.linear.in_features)
            quantized, scales, lowrank = self.linear.quantize(flat)
            dist.all_reduce(lowrank, group=self.group)
            if dist.get_rank(self.group) != 0:
                lowrank.zero_()
            output = torch.empty(flat.shape[0], self.linear.out_features, device=x.device, dtype=x.dtype)
            self.linear.forward_quant(quantized, scales, lowrank, output)
            output = output.reshape(shape)
        else:
            output = self.linear(x)
        dist.all_reduce(output, group=self.group)
        return output


@torch.no_grad()
def shard_linear(layer, outputs=None, inputs=None, include_bias=True):
    from nunchaku.quantization.mxfp6 import MXFP6Linear
    from nunchaku.quantization.mxfp6 import shard_linear as shard_fp6

    if isinstance(layer, MXFP6Linear):
        return shard_fp6(layer, outputs, inputs, include_bias)
    if isinstance(layer, SVDQW4A4Linear):
        return shard_nvfp4_linear(layer, outputs, inputs, include_bias)
    weight = layer.weight
    if outputs is not None:
        weight = weight.index_select(0, outputs.to(weight.device))
    if inputs is not None:
        weight = weight.index_select(1, inputs.to(weight.device))
    result = type(layer)(
        weight.shape[1], weight.shape[0], bias=layer.bias is not None, device="meta", dtype=weight.dtype
    )
    state = {"weight": weight.contiguous()}
    if layer.bias is not None:
        bias = layer.bias if outputs is None else layer.bias.index_select(0, outputs.to(layer.bias.device))
        state["bias"] = bias.contiguous() if include_bias else torch.zeros_like(bias)
    result.load_state_dict(state, assign=True)
    return result.eval().requires_grad_(False)


def shard_block(block, groups):
    if getattr(block.mlp.fc1, "h3_gate_up_interleaved", False):
        raise ValueError("Native SwiGLU row layout is not supported by tensor-parallel sharding")
    size, rank = groups.tp_size, groups.tp_rank
    inner = block.attn.heads * block.attn.head_dim
    ffn = block.mlp.fc2.in_features
    if block.attn.heads % size or inner % size or ffn % size:
        raise ValueError("Attention heads and FFN channels must divide TP size")
    heads = torch.arange(rank * (inner // size), (rank + 1) * (inner // size))
    hidden = torch.arange(rank * (ffn // size), (rank + 1) * (ffn // size))
    qkv = torch.cat([heads + i * inner for i in range(3)])
    gate_up = torch.cat([hidden, hidden + ffn])
    block.attn.qkv_proj = shard_linear(block.attn.qkv_proj, outputs=qkv)
    block.attn.out_proj = RowParallel(
        shard_linear(block.attn.out_proj, inputs=heads, include_bias=rank == 0), groups.tp
    )
    block.mlp.fc1 = shard_linear(block.mlp.fc1, outputs=gate_up)
    block.mlp.fc2 = RowParallel(shard_linear(block.mlp.fc2, inputs=hidden, include_bias=rank == 0), groups.tp)
    block.attn.heads //= size


def shard_model(model, groups):
    for block in model.blocks:
        shard_block(block, groups)
    enable_sequence_parallel(model, group=groups.sp)
    return model
