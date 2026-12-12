"""Video-cube cores plus native SVDQuant FP4 residuals.

Core variants use FP8 with packed W4 (BF16 or FP8 MMA), native W6A6,
or native W4A4. Dense weight reconstruction is conversion-only for the FP6
variant. This independent implementation does not reproduce the private
DeltaQuant GEMM epilogue that fuses core accumulation.
"""

import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch import nn

from nunchaku.lora.flux.packer import NunchakuWeightPacker
from nunchaku.quantization.research_fp4 import pack_lowrank_activation, unpack_channels


@triton.jit
def _core_gemm(
    A,
    AS,
    W,
    WS,
    WC,
    OUT,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    ALPHA: tl.constexpr,
    USE_FP8: tl.constexpr = False,
    BM: tl.constexpr = 32,
    BN: tl.constexpr = 64,
    BK: tl.constexpr = 64,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for base in range(K // BK):
        kk = base * BK + rk
        a8 = tl.load(A + rows[:, None] * K + kk[None, :], rows[:, None] < M, 0.0)
        scale = tl.load(AS + rows * (K // 64) + base, rows < M, 0)
        n = cols[None, :]
        k = kk[:, None]
        # Inverse of NunchakuWeightPacker.pack_weight's MMA tile permutation.
        nibble = (
            (
                (((((n // 128) * (K // 64) + k // 64) * 8 + (n % 128) // 16) * 8 + n % 8) * 4 + (k % 32) // 8) * 2
                + (n % 16) // 8
            )
            * 2
            + (k % 64) // 32
        ) * 8 + k % 8
        byte = tl.load(W + nibble // 2, cols[None, :] < N, 0).to(tl.int32)
        code = (byte >> ((nibble % 2) * 4)) & 15
        magnitude = code & 7
        value = tl.where(
            magnitude < 4,
            magnitude * 0.5,
            tl.where(magnitude == 4, 2.0, tl.where(magnitude == 5, 3.0, tl.where(magnitude == 6, 4.0, 6.0))),
        )
        value = tl.where((code & 8) != 0, -value, value)
        index = (
            ((((n // 128) * (K // 64) + k // 64) * 8 + n % 8) * 4 + (n % 32) // 8) * 16
            + ((n % 128) // 32) * 4
            + (k % 64) // 16
        )
        micro = tl.load(WS + index, cols[None, :] < N, 0.0).to(tl.float32)
        if USE_FP8:
            # Expand W4 to E4M3 in registers. /8 bounds 6*448 below 448.
            # This adds explicit FP8 weight rounding, measured separately.
            b8 = (value * micro * 0.125).to(tl.float8e4nv)
            partial = tl.dot(a8, b8)
            acc += partial * (scale[:, None] * 8.0)
        else:
            a = (a8.to(tl.float32) * scale[:, None]).to(tl.bfloat16)
            b = (value * micro).to(tl.bfloat16)
            acc = tl.dot(a, b, acc)
    wc = tl.load(WC + cols, cols < N, 0).to(tl.float32)
    tl.store(
        OUT + rows[:, None] * N + cols[None, :], acc * wc[None, :] * ALPHA, (rows[:, None] < M) & (cols[None, :] < N)
    )


def quantize_core(core, smooth):
    normalized = core.float() / smooth.float()
    groups = normalized.reshape(core.shape[0], -1, 64)
    scales = (groups.abs().amax(-1) / 448).clamp_min(1e-20)
    q = (groups / scales.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn).reshape_as(core)
    return q, scales


def core_gemm(core_fp8, scales, layer, channels, arithmetic="bf16"):
    if arithmetic not in ("bf16", "fp8"):
        raise ValueError("Unknown core arithmetic")
    m, k = core_fp8.shape
    out = torch.empty(m, layer.out_features, device=core_fp8.device, dtype=layer.proj_down.dtype)
    _core_gemm[(triton.cdiv(m, 32), triton.cdiv(layer.out_features, 64))](
        core_fp8,
        scales,
        layer.qweight,
        layer.wscales,
        channels,
        out,
        m,
        layer.out_features,
        k,
        layer.wtscale,
        arithmetic == "fp8",
    )
    return out


def cube_decompose(video, geometry, cube):
    t, h, w = geometry
    ct, ch, cw = cube
    if video.ndim != 2 or video.shape[0] != t * h * w or min(t, h, w, ct, ch, cw) < 1:
        raise ValueError("Video rows and positive cube geometry must match")
    pt, ph, pw = (-t) % ct, (-h) % ch, (-w) % cw
    grid = F.pad(video.reshape(t, h, w, -1), (0, 0, 0, pw, 0, ph, 0, pt))
    groups = grid.reshape((t + pt) // ct, ct, (h + ph) // ch, ch, (w + pw) // cw, cw, -1)
    groups = groups.permute(0, 2, 4, 1, 3, 5, 6).reshape(-1, ct * ch * cw, video.shape[-1])
    valid = F.pad(torch.ones(t, h, w, device=video.device), (0, pw, 0, ph, 0, pt))
    counts = valid.reshape((t + pt) // ct, ct, (h + ph) // ch, ch, (w + pw) // cw, cw)
    counts = counts.permute(0, 2, 4, 1, 3, 5).reshape(-1, ct * ch * cw).sum(-1)
    core = (groups.float().sum(1) / counts[:, None]).to(video.dtype)
    ti, hi, wi = torch.meshgrid(
        torch.arange(t, device=video.device),
        torch.arange(h, device=video.device),
        torch.arange(w, device=video.device),
        indexing="ij",
    )
    ids = (((ti // ct) * ((h + ph) // ch) + hi // ch) * ((w + pw) // cw) + wi // cw).flatten()
    return core, ids


class DeltaQuantLinear(nn.Module):
    def __init__(self, layer, core_arithmetic="bf16", native_prepare=False):
        super().__init__()
        if core_arithmetic not in ("bf16", "fp8", "fp6", "fp4"):
            raise ValueError("Unknown core arithmetic")
        self.base = layer
        self.core_arithmetic = core_arithmetic
        self.native_prepare = native_prepare
        self.register_buffer("smooth", unpack_channels(layer.smooth_factor).clone())
        self.register_buffer("channels", unpack_channels(layer.wcscales).clone())
        self.register_buffer("down", NunchakuWeightPacker(4).unpack_lowrank_weight(layer.proj_down, down=True).float())
        self.core_fp6 = None
        if core_arithmetic == "fp6":
            from nunchaku.quantization.mxfp6 import convert_linear
            from nunchaku.quantization.research_fp4 import unpack_layer

            state = unpack_layer(layer)
            self.core_fp6, self.core_conversion = convert_linear(state["residual"].bfloat16(), rank=0)
            self.core_fp6.smooth.copy_(state["smooth"])

    def get_extra_state(self):
        return dict(
            version=1,
            weight_scale=self.base.wtscale,
            core_arithmetic=self.core_arithmetic,
            native_prepare=self.native_prepare,
        )

    def set_extra_state(self, state):
        scale = float(state["weight_scale"])
        if state.get("version") != 1 or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Invalid DeltaQuant checkpoint metadata")
        if state["core_arithmetic"] != self.core_arithmetic:
            raise ValueError("Construct the same core precision before restoring its checkpoint")
        self.base.wtscale = scale
        self.native_prepare = bool(state["native_prepare"])

    def core_product(self, core, core8, core_scales):
        if self.core_arithmetic == "fp6":
            return self.core_fp6(core)
        if self.core_arithmetic == "fp4":
            from nunchaku.ops.gemm import svdq_gemm_w4a4_cuda
            from nunchaku.quantization.deltaquant_kernels import quantize_fp4

            packed, scales = quantize_fp4(core, self.smooth)
            out = torch.empty(core.shape[0], self.base.out_features, device=core.device, dtype=core.dtype)
            # Original-X low-rank and bias were already included in the delta GEMM.
            svdq_gemm_w4a4_cuda(
                act=packed,
                wgt=self.base.qweight,
                out=out,
                ascales=scales,
                wscales=self.base.wscales,
                fp4=True,
                alpha=self.base.wtscale,
                wcscales=self.base.wcscales,
                lora_scales=[],
            )
            return out
        return core_gemm(core8, core_scales, self.base, self.channels, self.core_arithmetic)

    @torch.no_grad()
    def forward(self, x, *, video_start, geometry, step, steps=8):
        if x.ndim != 2:
            raise ValueError("Full unsharded token matrix required")
        if len(geometry) != 3 or min(geometry) < 1 or steps < 1 or not 0 <= step < steps:
            raise ValueError("Invalid video geometry or sampling step")
        cube = (4, 1, 4) if step < (steps + 3) // 4 else (4, 2, 8)
        end = video_start + geometry[0] * geometry[1] * geometry[2]
        if video_start < 0 or end > x.shape[0]:
            raise ValueError("Video span exceeds input")
        if self.native_prepare:
            from nunchaku.quantization.deltaquant_kernels import prepare

            core, core8, core_scales, packed, scales, lowrank = prepare(
                x, self.smooth, self.down, video_start, geometry, cube
            )
        else:
            core, ids = cube_decompose(x[video_start:end], geometry, cube)
            delta = x.clone()
            delta[video_start:end] -= core[ids]
            packed, scales, lowrank = self.base.quantize(delta)
            # Keep the stabilizer on original X, not on the quantized core/delta.
            lowrank = pack_lowrank_activation(F.linear(x.float(), self.down), lowrank.shape[0])
            core8, core_scales = quantize_core(core, self.smooth)
        out = torch.empty(x.shape[0], self.base.out_features, device=x.device, dtype=x.dtype)
        self.base.forward_quant(packed, scales, lowrank, out)
        contribution = self.core_product(core, core8, core_scales)
        if self.native_prepare:
            from nunchaku.quantization.deltaquant_kernels import restore

            restore(out, contribution, video_start, geometry, cube)
        else:
            out[video_start:end] += contribution[ids]
        return out
