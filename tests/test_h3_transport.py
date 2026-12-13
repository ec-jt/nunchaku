"""Native collective packet parity, including strided QKV and zero rows."""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/h3"))
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("world", [2, 7, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_packet_roundtrip(world, dtype):
    from transport_kernels import pack_int8, unpack_int8

    torch.manual_seed(982)
    original = torch.randn(257, 3, world, 4, 128, device="cuda", dtype=dtype)
    original[0] = 0
    send = original.permute(2, 0, 1, 3, 4)
    scale = send.float().abs().amax(-1, keepdim=True).clamp_min(1e-8).div(127)
    quant = (send.float() / scale).round().clamp(-127, 127).to(torch.int8)
    packet = pack_int8(send)
    data_bytes = quant.numel() // world
    scale_bytes = scale.numel() * 4 // world
    expected = torch.zeros((world, math.ceil((data_bytes + scale_bytes) / 256) * 256), device="cuda", dtype=torch.uint8)
    expected[:, :data_bytes] = quant.contiguous().view(torch.uint8).reshape(world, -1)
    expected[:, data_bytes : data_bytes + scale_bytes] = scale.contiguous().view(torch.uint8).reshape(world, -1)
    torch.testing.assert_close(packet, expected, rtol=0, atol=0)
    reused = torch.full_like(packet, 255)
    assert pack_int8(send, reused) is reused
    torch.testing.assert_close(reused, expected, rtol=0, atol=0)
    restored = unpack_int8(packet, send.shape, dtype)
    torch.testing.assert_close(restored, (quant.float() * scale).to(dtype), rtol=0, atol=0)


def test_large_sp2_packet_exceeds_old_grid_y_limit():
    from transport_kernels import pack_int8, unpack_int8

    # 525,000 rows per destination require 65,625 blocks in both kernels.
    # The old (world, tiles) launch failed even though memory fit on the card.
    original = torch.ones(6250, 3, 2, 28, 128, device="cuda", dtype=torch.bfloat16)
    original[:, :, 1].mul_(2)
    original[0] = 0
    send = original.permute(2, 0, 1, 3, 4)
    packet = pack_int8(send)
    restored = unpack_int8(packet, send.shape, send.dtype)
    assert torch.equal(restored, send)


@pytest.mark.parametrize("world", [2, 7, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_return_packet_padding_and_strided_destination(world, dtype):
    from transport_kernels import pack_int8, pack_padded, unpack_int8

    total, heads, dim = 513, 3, 128
    tokens = math.ceil(total / world)
    attended = torch.randn(total * 2, heads, dim, device="cuda", dtype=dtype)[::2]
    padded = torch.zeros(world * tokens, heads, dim, device="cuda", dtype=dtype)
    padded[:total].copy_(attended)
    shape = (world, tokens, heads, dim)
    expected = pack_int8(padded.reshape(shape))
    packet = torch.full_like(expected, 255)
    assert pack_padded(attended, world, tokens, packet) is packet
    assert torch.equal(packet, expected)
    destination = torch.full((world, tokens, heads + 4, dim), 7, device="cuda", dtype=dtype)
    view = destination[:, :, 2 : heads + 2]
    assert unpack_int8(packet, shape, dtype, view) is view
    assert torch.equal(view, unpack_int8(expected, shape, dtype))
    assert (destination[:, :, :2] == 7).all() and (destination[:, :, heads + 2 :] == 7).all()
