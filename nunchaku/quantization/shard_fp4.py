"""Lossless, tile-aligned partitioning of already packed NVFP4 weights.

This only moves bytes; it never recalibrates or requantizes the checkpoint.
The 128-output by 64-input MMA tiles are independent in both packed tensors.
"""

import torch

from nunchaku.lora.flux.packer import NunchakuWeightPacker
from nunchaku.models.linear import SVDQW4A4Linear


def _tiles(indices, size, alignment, device):
    if indices is None:
        indices = torch.arange(size, device=device)
    indices = torch.as_tensor(indices, dtype=torch.long, device=device)
    if indices.ndim != 1 or not indices.numel() or indices.numel() % alignment:
        raise ValueError(f"Indices must contain complete {alignment}-channel tiles")
    chunks = indices.reshape(-1, alignment)
    expected = chunks[:, :1] + torch.arange(alignment, device=device)
    if (
        not torch.equal(chunks, expected)
        or (chunks[:, 0] % alignment).any()
        or indices.min() < 0
        or indices.max() >= size
        or indices.unique().numel() != indices.numel()
    ):
        raise ValueError("Indices must select distinct, aligned, contiguous channel tiles")
    return indices, chunks[:, 0] // alignment


@torch.no_grad()
def shard_nvfp4_linear(layer, output_indices=None, input_indices=None, include_bias=True):
    """Return a packed submatrix, preserving the original FP4 and low-rank values.

    Both axes must select whole 128-channel tiles. Row-parallel callers must
    include the bias on exactly one rank before summing partial outputs.
    """
    if not isinstance(layer, SVDQW4A4Linear) or layer.precision != "nvfp4":
        raise ValueError("Expected an SVDQW4A4Linear with NVFP4 precision")
    device = layer.qweight.device
    n, k = layer.out_features, layer.in_features
    outputs, nt = _tiles(output_indices, n, 128, device)
    inputs, kt128 = _tiles(input_indices, k, 128, device)
    kt = (kt128[:, None] * 2 + torch.arange(2, device=device)).flatten()
    ns, ks = outputs.numel(), inputs.numel()

    def matrix_tiles(tensor):
        # Byte indexing also works on CPU for float8 microscale tensors.
        raw = tensor.view(torch.uint8).reshape(n // 128, k // 64, -1)
        return raw.index_select(0, nt).index_select(1, kt).contiguous().view(tensor.dtype)

    def channels(tensor, tiles):
        return tensor.reshape(-1, 128).index_select(0, tiles).flatten()

    packer = NunchakuWeightPacker(4)
    down = packer.unpack_lowrank_weight(layer.proj_down, down=True).index_select(1, inputs)
    up = packer.unpack_lowrank_weight(layer.proj_up, down=False).index_select(0, outputs)
    state = {
        "qweight": matrix_tiles(layer.qweight).reshape(ns, ks // 2),
        "wscales": matrix_tiles(layer.wscales).reshape(ks // 16, ns),
        "wcscales": channels(layer.wcscales, nt),
        "smooth_factor": channels(layer.smooth_factor, kt128),
        "smooth_factor_orig": channels(layer.smooth_factor_orig, kt128),
        "proj_down": packer.pack_lowrank_weight(down, down=True),
        "proj_up": packer.pack_lowrank_weight(up, down=False),
    }
    if layer.bias is not None:
        state["bias"] = channels(layer.bias, nt) if include_bias else torch.zeros_like(channels(layer.bias, nt))
    result = SVDQW4A4Linear(
        ks,
        ns,
        rank=layer.rank,
        bias=layer.bias is not None,
        precision="nvfp4",
        act_unsigned=layer.act_unsigned,
        torch_dtype=layer.torch_dtype,
        device="meta",
    )
    result.load_state_dict(state, assign=True)
    result.wtscale = layer.wtscale
    return result.eval().requires_grad_(False)
