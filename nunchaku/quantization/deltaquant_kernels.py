"""Native GPU cube reduction, core quantization and Nunchaku residual packing.

No full-sized delta, smoothed activation, or dequantized-weight buffers are built.
Triton compiles these kernels for the active GPU; FP4 casting uses native PTX.
"""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _load_activation(X, rows, cols, M: tl.constexpr, K: tl.constexpr, SWIGLU: tl.constexpr):
    if SWIGLU:
        gate = tl.load(X + rows * (2 * K) + cols, (rows < M) & (cols < K), 0).to(tl.float32)
        up = tl.load(X + rows * (2 * K) + K + cols, (rows < M) & (cols < K), 0).to(tl.float32)
        # Match eager BF16 SiLU followed by BF16 multiplication, including
        # the rounding between them. H3 stores separate gate and up halves.
        activated = tl.div_rn(gate, 1.0 + libdevice.exp(-gate)).to(X.dtype.element_ty)
        return (activated.to(tl.float32) * up).to(X.dtype.element_ty)
    return tl.load(X + rows * K + cols, (rows < M) & (cols < K), 0)


@triton.jit
def _cube_id(
    position, T: tl.constexpr, H: tl.constexpr, W: tl.constexpr, CT: tl.constexpr, CH: tl.constexpr, CW: tl.constexpr
):
    t = position // (H * W)
    h = (position // W) % H
    w = position % W
    return ((t // CT) * triton.cdiv(H, CH) + h // CH) * triton.cdiv(W, CW) + w // CW


@triton.jit
def _cores(
    X,
    S,
    C,
    C8,
    CS,
    K: tl.constexpr,
    START: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    CT: tl.constexpr,
    CH: tl.constexpr,
    CW: tl.constexpr,
):
    cube = tl.program_id(0)
    channels = tl.program_id(1) * 64 + tl.arange(0, 64)
    p = tl.arange(0, CT * CH * CW)
    nt = triton.cdiv(H, CH) * triton.cdiv(W, CW)
    t = (cube // nt) * CT + p // (CH * CW)
    h = ((cube // triton.cdiv(W, CW)) % triton.cdiv(H, CH)) * CH + (p // CW) % CH
    w = (cube % triton.cdiv(W, CW)) * CW + p % CW
    valid = (t < T) & (h < H) & (w < W)
    rows = (t * H + h) * W + w + START
    values = tl.load(X + rows[:, None] * K + channels[None, :], valid[:, None], 0).to(tl.float32)
    mean = (tl.sum(values, axis=0) / tl.sum(valid.to(tl.float32), axis=0)).to(C.dtype.element_ty)
    tl.store(C + cube * K + channels, mean)
    smooth = tl.load(S + channels).to(tl.float32)
    normalized = mean.to(tl.float32) / smooth
    scale = tl.maximum(tl.max(tl.abs(normalized), 0) / 448.0, 1e-20)
    q = tl.minimum(tl.maximum(normalized / scale, -448.0), 448.0).to(tl.float8e4nv)
    tl.store(C8 + cube * K + channels, q)
    tl.store(CS + cube * (K // 64) + tl.program_id(1), scale)


@triton.jit
def _residual(
    X,
    C,
    S,
    Q,
    QS,
    M: tl.constexpr,
    K: tl.constexpr,
    START: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    CT: tl.constexpr,
    CH: tl.constexpr,
    CW: tl.constexpr,
    HAS_CORE: tl.constexpr = True,
    SWIGLU: tl.constexpr = False,
    SAVE_ACT: tl.constexpr = False,
):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    if HAS_CORE:
        video = (rows >= START) & (rows < START + T * H * W) & (rows < M)
        ids = _cube_id(tl.maximum(rows - START, 0), T, H, W, CT, CH, CW)
        core = tl.load(C + ids[:, None] * K + cols[None, :], video[:, None], 0).to(tl.float32)
    else:
        core = tl.full((32, 64), 0, tl.float32)
    original = _load_activation(X, rows[:, None], cols[None, :], M, K, SWIGLU).to(tl.float32)
    if SAVE_ACT:
        tl.store(C + rows[:, None] * K + cols[None, :], original, rows[:, None] < M)
    delta = (original - core).to(X.dtype.element_ty).to(tl.float32)
    smooth = tl.load(S + cols).to(tl.float32)
    normalized = (delta / smooth[None, :]).to(X.dtype.element_ty).to(tl.float32)
    groups = tl.reshape(normalized, (32, 4, 16))
    scales = tl.minimum(tl.max(tl.abs(groups), axis=2) / 6.0, 448.0)
    values = tl.reshape(groups / tl.where(scales[:, :, None] > 0, scales[:, :, None], 1.0), (32, 32, 2))
    left, right = tl.split(values)
    packed = tl.inline_asm_elementwise(
        "{ .reg .b8 result; cvt.rn.satfinite.e2m1x2.f32 result, $2, $1; cvt.u32.u8 $0, result; }",
        constraints="=r,f,f",
        args=[left, right],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    m = rows[:, None]
    k = tl.program_id(1) * 64 + tl.arange(0, 32)[None, :] * 2
    lane = (m % 8) * 4 + (k % 32) // 8
    word = (k % 64) // 32 * 2 + (m % 16) // 8
    qindex = (
        ((((m // 256) * (K // 64) + k // 64) * 8 + (m % 256) // 32) * 2 + (m % 32) // 16) * 512
        + lane * 16
        + word * 4
        + (k % 8) // 2
    )
    tl.store(Q + qindex, packed)
    kgroup = tl.program_id(1) * 64 + tl.arange(0, 4)[None, :] * 16
    slane = (m % 8) * 4 + ((m % 32) // 16) * 2 + (m % 16) // 8
    sindex = (((m // 256) * (K // 64) + kgroup // 64) * 8 + (m % 256) // 32) * 128 + slane * 4 + (kgroup % 64) // 16
    tl.store(QS + sindex, scales.to(tl.float8e4nv))


@triton.jit
def _lowrank(
    X, D, OUT, M: tl.constexpr, K: tl.constexpr, R: tl.constexpr, BR: tl.constexpr, SWIGLU: tl.constexpr = False
):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    ranks = tl.arange(0, BR)
    kk = tl.arange(0, 128)
    acc = tl.full((32, BR), 0, tl.float32)
    for base in range(triton.cdiv(K, 128)):
        k = base * 128 + kk
        x = _load_activation(X, rows[:, None], k[None, :], M, K, SWIGLU)
        d = tl.load(D + ranks[None, :] * K + k[:, None], (ranks[None, :] < R) & (k[:, None] < K), 0).to(x.dtype)
        acc = tl.dot(x, d, acc)
    m = rows[:, None]
    r = ranks[None, :]
    j = ((r % 16) // 8) * 4 + ((m % 16) // 8) * 2 + r % 2
    lane = (m % 8) * 4 + (r % 8) // 2
    index = ((((m // 256) * (R // 16) + r // 16) * 8 + (m % 256) // 32) * 2 + (m % 32) // 16) * 256 + j * 32 + lane
    tl.store(OUT + index, acc, r < R)


@triton.jit
def _restore(
    OUT,
    CORE,
    N: tl.constexpr,
    START: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    CT: tl.constexpr,
    CH: tl.constexpr,
    CW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    element = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = element // N
    col = element % N
    valid = row < T * H * W
    cube = _cube_id(row, T, H, W, CT, CH, CW)
    a = tl.load(OUT + (row + START) * N + col, valid, 0).to(tl.float32)
    b = tl.load(CORE + cube * N + col, valid, 0).to(tl.float32)
    tl.store(OUT + (row + START) * N + col, a + b, valid)


def prepare(x, smooth, down, video_start, geometry, cube):
    m, k = x.shape
    t, h, w = geometry
    ct, ch, cw = cube
    if not x.is_contiguous() or k % 128 or x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("Expected contiguous aligned BF16/FP16 activations")
    count = triton.cdiv(t, ct) * triton.cdiv(h, ch) * triton.cdiv(w, cw)
    core = torch.empty(count, k, device=x.device, dtype=x.dtype)
    core8 = torch.empty_like(core, dtype=torch.float8_e4m3fn)
    core_scales = torch.empty(count, k // 64, device=x.device, dtype=torch.float32)
    _cores[(count, k // 64)](x, smooth, core, core8, core_scales, k, video_start, t, h, w, ct, ch, cw)
    padded = triton.cdiv(m, 256) * 256
    packed = torch.empty(padded, k // 2, device=x.device, dtype=torch.uint8)
    scales = torch.empty(k // 16, padded, device=x.device, dtype=torch.float8_e4m3fn)
    lowrank = torch.empty(padded, down.shape[0], device=x.device, dtype=torch.float32)
    _residual[(padded // 32, k // 64)](x, core, smooth, packed, scales, m, k, video_start, t, h, w, ct, ch, cw)
    _lowrank[(padded // 32,)](x, down, lowrank, m, k, down.shape[0], triton.next_power_of_2(down.shape[0]))
    return core, core8, core_scales, packed, scales, lowrank


def restore(out, contribution, video_start, geometry, cube):
    t, h, w = geometry
    ct, ch, cw = cube
    _restore[(triton.cdiv(t * h * w * out.shape[1], 1024),)](
        out, contribution, out.shape[1], video_start, t, h, w, ct, ch, cw, 1024
    )
    return out


def quantize_fp4(x, smooth):
    """Native core quantization without an unused low-rank projection."""
    m, k = x.shape
    padded = triton.cdiv(m, 256) * 256
    packed = torch.empty(padded, k // 2, device=x.device, dtype=torch.uint8)
    scales = torch.empty(k // 16, padded, device=x.device, dtype=torch.float8_e4m3fn)
    _residual[(padded // 32, k // 64)](x, x, smooth, packed, scales, m, k, 0, 1, 1, 1, 1, 1, 1, False)
    return packed, scales
