"""Exact BF16 packet isolation and unchanged INT8 arithmetic."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "examples/h3"))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("world,channels", [(2, 64), (7, 128)])
def test_lossless_packets_preserve_strides_padding_and_reuse(world, channels):
    from transport_kernels import pack_int8, unpack_int8
    from transport_precision import pack, pack_return, unpack

    torch.manual_seed(793)
    original = torch.randn(19, 3, world, 8, channels, device="cuda", dtype=torch.bfloat16)
    send = original.permute(2, 0, 1, 3, 4)[:, :, :, 1:5]
    packet = pack(send, "bf16")
    assert torch.equal(unpack(packet, send.shape, send.dtype, "bf16"), send)
    recycled = torch.full_like(packet, 255)
    assert torch.equal(pack(send, "bf16", recycled), packet)
    assert torch.equal(pack(send, "int8"), pack_int8(send))
    assert torch.equal(
        unpack(pack(send, "int8"), send.shape, send.dtype, "int8"), unpack_int8(pack_int8(send), send.shape, send.dtype)
    )
    total = world * 19 - 3
    attended = torch.randn(total * 2, 4, channels, device="cuda", dtype=torch.bfloat16)[::2]
    pad = attended.new_zeros(world * 19, 4, channels)
    pad[:total] = attended
    expected = pack(pad.reshape(world, 19, 4, channels), "bf16")
    actual = torch.full_like(expected, 255)
    assert torch.equal(pack_return(attended, world, 19, actual, "bf16"), expected)
    out = torch.full((world, 19, 8, channels), 7, device="cuda", dtype=torch.bfloat16)
    unpack(actual, (world, 19, 4, channels), out.dtype, "bf16", out[:, :, 2:6])
    assert torch.equal(out[:, :, 2:6], pad.reshape(world, 19, 4, channels))
    assert (out[:, :, :2] == 7).all() and (out[:, :, 6:] == 7).all()
