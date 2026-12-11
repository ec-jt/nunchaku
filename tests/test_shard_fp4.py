"""Validate byte-preserving packed partitions and their fused CUDA outputs."""

import pytest
import torch

from nunchaku.lora.flux.packer import NunchakuWeightPacker
from nunchaku.models.linear import SVDQW4A4Linear
from nunchaku.quantization.shard_fp4 import shard_nvfp4_linear
from nunchaku.quantization.svdq_fp4 import convert_linear


@pytest.mark.parametrize("axis", ["output", "input", "both"])
def test_packed_partition_matches_direct_pack(axis):
    torch.manual_seed(21)
    n, k, rank = 768, 512, 32
    packer = NunchakuWeightPacker(4)
    codes = torch.randint(16, (n, k), dtype=torch.int32)
    micro = (torch.rand(n, k // 16) * 4).to(torch.bfloat16)
    channel = torch.rand(n).to(torch.bfloat16)
    smooth = torch.rand(k).to(torch.bfloat16)
    down = torch.randn(rank, k, dtype=torch.bfloat16)
    up = torch.randn(n, rank, dtype=torch.bfloat16)
    bias = torch.randn(n, dtype=torch.bfloat16)
    state = dict(
        qweight=packer.pack_weight(codes.clone()),
        wscales=packer.pack_scale(micro, 16),
        wcscales=packer.pack_scale(channel, -1),
        smooth_factor=packer.pack_scale(smooth, -1),
        smooth_factor_orig=packer.pack_scale(smooth, -1),
        proj_down=packer.pack_lowrank_weight(down, True),
        proj_up=packer.pack_lowrank_weight(up, False),
        bias=packer.pack_scale(bias, -1),
    )
    layer = SVDQW4A4Linear(k, n, rank=rank, precision="nvfp4")
    layer.load_state_dict(state)
    # Disjoint output slabs model Q/K/V and gate/up partitions.
    ni = torch.cat([torch.arange(128, 256), torch.arange(512, 640)]) if axis != "input" else torch.arange(n)
    ki = torch.arange(256, 512) if axis != "output" else torch.arange(k)
    shard = shard_nvfp4_linear(layer, ni, ki)
    expected = dict(
        qweight=packer.pack_weight(codes[ni][:, ki].clone()),
        wscales=packer.pack_scale(micro[ni][:, ki[::16] // 16].contiguous(), 16),
        wcscales=packer.pack_scale(channel[ni], -1),
        smooth_factor=packer.pack_scale(smooth[ki], -1),
        smooth_factor_orig=packer.pack_scale(smooth[ki], -1),
        proj_down=packer.pack_lowrank_weight(down[:, ki], True),
        proj_up=packer.pack_lowrank_weight(up[ni], False),
        bias=packer.pack_scale(bias[ni], -1),
    )
    for key, value in expected.items():
        assert torch.equal(shard.state_dict()[key].view(torch.uint8), value.view(torch.uint8)), key
    assert layer.wtscale == shard.wtscale
    no_bias = shard_nvfp4_linear(layer, ni, ki, include_bias=False)
    assert torch.count_nonzero(no_bias.bias) == 0


def test_rejects_partial_or_repeated_tiles():
    layer = SVDQW4A4Linear(512, 256, precision="nvfp4")
    for indices in (torch.arange(1, 129), torch.arange(127), torch.zeros(128, dtype=torch.long)):
        with pytest.raises(ValueError, match="tiles"):
            shard_nvfp4_linear(layer, input_indices=indices)
    with pytest.raises(ValueError, match="NVFP4"):
        shard_nvfp4_linear(SVDQW4A4Linear(512, 256, precision="int4"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_tensor_partitions_match_original():
    torch.manual_seed(29)
    x = torch.randn(259, 512, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(768, 512, device="cuda", dtype=torch.bfloat16) * 0.03
    bias = torch.randn(768, device="cuda", dtype=torch.bfloat16)
    layer = convert_linear(weight, bias, activation_max=x.float().abs().amax(0), rank=32).layer
    expected = layer(x).float()
    columns = torch.cat(
        [shard_nvfp4_linear(layer, output_indices=torch.arange(i, i + 384))(x) for i in (0, 384)], dim=-1
    ).float()
    rows = [
        shard_nvfp4_linear(layer, input_indices=torch.arange(i, i + 256), include_bias=i == 0)(
            x[:, i : i + 256].contiguous()
        )
        for i in (0, 256)
    ]
    for actual in (columns, (rows[0] + rows[1]).float()):
        relative = (actual - expected).norm() / expected.norm()
        assert torch.isfinite(actual).all()
        assert relative < 0.01, relative.item()
