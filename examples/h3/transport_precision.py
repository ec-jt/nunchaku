"""Independent QKV/return precision controls using the same IPC/head schedule."""

import math

import torch
from transport_kernels import pack_int8, pack_padded, unpack_int8


def packet_size(rows, channels, precision):
    if precision not in ("int8", "bf16"):
        raise ValueError("Packet precision must be int8 or bf16")
    raw = rows * (channels + 4 if precision == "int8" else channels * 2)
    return math.ceil(raw / 256) * 256


def pack(send, precision, packet=None):
    if precision == "int8":
        return pack_int8(send, packet)
    if send.ndim < 3 or send.dtype != torch.bfloat16:
        raise ValueError("Lossless packet control requires destination/rows/channels BF16")
    world = send.shape[0]
    size = packet_size(math.prod(send.shape[1:-1]), send.shape[-1], precision)
    if packet is None:
        packet = torch.empty(world, size, device=send.device, dtype=torch.uint8)
    if (
        packet.shape != (world, size)
        or packet.dtype != torch.uint8
        or packet.device != send.device
        or not packet.is_contiguous()
    ):
        raise ValueError("Incorrect BF16 packet buffer")
    raw = send.contiguous().view(torch.uint8).reshape(world, -1)
    packet[:, : raw.shape[1]].copy_(raw)
    packet[:, raw.shape[1] :].zero_()
    return packet


def unpack(packet, shape, dtype, precision, output=None):
    if precision == "int8":
        return unpack_int8(packet, shape, dtype, output)
    size = packet_size(math.prod(shape[1:-1]), shape[-1], precision)
    if (
        dtype != torch.bfloat16
        or packet.dtype != torch.uint8
        or tuple(packet.shape) != (shape[0], size)
        or not packet.is_contiguous()
    ):
        raise ValueError("Incorrect BF16 packet layout")
    elements = math.prod(shape[1:])
    decoded = packet[:, : elements * 2].view(torch.bfloat16).reshape(shape)
    if output is None:
        return decoded.clone()
    if tuple(output.shape) != tuple(shape) or output.dtype != dtype or output.device != packet.device:
        raise ValueError("Incorrect BF16 unpack destination")
    output.copy_(decoded)
    return output


def pack_return(attended, world, tokens, packet, precision):
    if precision == "int8":
        return pack_padded(attended, world, tokens, packet)
    if attended.ndim != 3 or not 0 < attended.shape[0] <= world * tokens:
        raise ValueError("Invalid unpadded attention output")
    padded = attended.new_zeros(world * tokens, *attended.shape[1:])
    padded[: attended.shape[0]].copy_(attended)
    return pack(padded.reshape(world, tokens, *attended.shape[1:]), precision, packet)
