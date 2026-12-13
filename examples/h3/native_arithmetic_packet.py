"""Pack native-normalized QK and untouched V with native BF16 RoPE rounding."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _pack(
    QKV,
    Q,
    K,
    ROPE,
    P,
    TOKENS: tl.constexpr,
    HEADS: tl.constexpr,
    LOCAL: tl.constexpr,
    START: tl.constexpr,
    CHUNK: tl.constexpr,
    PACKET: tl.constexpr,
    RSTRIDE: tl.constexpr,
    R: tl.constexpr,
):
    dest = tl.program_id(1)
    row = tl.program_id(0) * R + tl.arange(0, R)
    kind, token = (row // CHUNK) % 3, row // (3 * CHUNK)
    head = dest * LOCAL + START + row % CHUNK
    c = tl.arange(0, 128)
    offset = (token[:, None] * HEADS + head[:, None]) * 128 + c[None, :]
    v_offset = ((token[:, None] * 3 + 2) * HEADS + head[:, None]) * 128 + c[None, :]
    ptr = tl.where(kind[:, None] == 0, Q + offset, tl.where(kind[:, None] == 1, K + offset, QKV + v_offset))
    x = tl.load(ptr, token[:, None] < TOKENS, 0).to(tl.float32)
    paired = tl.gather(x, tl.broadcast_to(((c + 48) % 96)[None, :], (R, 128)), 1)
    rp = ROPE + token[:, None] * RSTRIDE + (c[None, :] % 48) * 4
    mask = (token[:, None] < TOKENS) & (c[None, :] < 96) & (kind[:, None] < 2)
    co, si = tl.load(rp, mask, 0).to(tl.float32), tl.load(rp + 2, mask, 0).to(tl.float32)
    left = (x * co).to(QKV.dtype.element_ty).to(tl.float32)
    right = (tl.where(c[None, :] < 48, -paired, paired) * si).to(QKV.dtype.element_ty).to(tl.float32)
    rotated = (left + right).to(QKV.dtype.element_ty).to(tl.float32)
    value = tl.where((kind[:, None] < 2) & (c[None, :] < 96), rotated, x)
    scale = tl.maximum(tl.max(tl.abs(value), 1), 1.0e-8) * (1.0 / 127.0)
    code = tl.minimum(tl.maximum(libdevice.nearbyint(tl.div_rn(value, scale[:, None])), -127), 127).to(tl.int8)
    rows: tl.constexpr = TOKENS * 3 * CHUNK
    tl.store(P + dest * PACKET + row[:, None] * 128 + c[None, :], code, row[:, None] < rows)
    scales = (P + dest * PACKET + rows * 128).to(tl.pointer_type(tl.float32))
    tl.store(scales + row, scale, row < rows)
    if tl.program_id(0) == 0:
        tail = rows * 132 + tl.arange(0, 256)
        tl.store(P + dest * PACKET + tail, 0, tail < PACKET)


def pack(qkv, normalized, rope, world, start, stop, packet=None):
    if qkv.ndim != 4 or qkv.shape[1] != 3 or qkv.shape[-1] != 128 or not qkv.is_contiguous():
        raise ValueError("Expected contiguous H3 QKV heads")
    tokens, _, heads, _ = qkv.shape
    if world < 1 or heads % world or not 0 <= start < stop <= heads // world:
        raise ValueError("Invalid destination head slice")
    if len(normalized) != 2 or any(
        x.shape != (tokens, heads, 128) or not x.is_contiguous() or x.device != qkv.device or x.dtype != qkv.dtype
        for x in normalized
    ):
        raise ValueError("Expected two native-normalized QK tensors")
    if (
        qkv.dtype != torch.bfloat16
        or rope.dtype != qkv.dtype
        or rope.shape != (1, tokens, 1, 48, 2, 2)
        or not rope.is_contiguous()
    ):
        raise ValueError("Expected BF16 H3 96-channel rotary table")
    size = triton.cdiv(tokens * 3 * (stop - start) * 132, 256) * 256
    if packet is None:
        packet = torch.empty(world, size, dtype=torch.uint8, device=qkv.device)
    if (
        packet.shape != (world, size)
        or packet.dtype != torch.uint8
        or not packet.is_contiguous()
        or packet.device != qkv.device
    ):
        raise ValueError("Invalid output packet")
    _pack[(triton.cdiv(tokens * 3 * (stop - start), 8), world)](
        qkv,
        *normalized,
        rope,
        packet,
        tokens,
        heads,
        heads // world,
        start,
        stop - start,
        size,
        rope.stride(1),
        8,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return packet
