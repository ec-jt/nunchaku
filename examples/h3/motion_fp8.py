"""Native row-scaled E4M3 projection candidate with fused SwiGLU preparation.

Weights come from the original PDD-merged BF16 projection, not from decoded
FP4 codes. This is an explicit mixed-precision experiment, not W4A4 SVDQuant.
"""

import torch
import triton
import triton.language as tl

from nunchaku.quantization.deltaquant_kernels import _load_activation


@triton.jit
def _pack_rows(X, Q, S, M: tl.constexpr, K: tl.constexpr, B: tl.constexpr, SWIGLU: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    x = _load_activation(X, row, col, M, K, SWIGLU).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 0) / 448.0, 1e-12)
    q = tl.minimum(tl.maximum(tl.div_rn(x, scale), -448.0), 448.0)
    tl.store(Q + row * K + col, q.to(tl.float8e4nv), col < K)
    tl.store(S + row, scale)


def pack_rows(x, swiglu=False):
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_cuda or not x.is_contiguous():
        raise ValueError("Expected contiguous two-dimensional CUDA BF16 activations")
    m, width = x.shape
    k = width // 2 if swiglu else width
    if m == 0 or k % 16 or (swiglu and width % 2):
        raise ValueError("FP8 projection requires positive rows and aligned channels")
    padded = triton.cdiv(m, 16) * 16
    q = torch.empty(padded, k, device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty(padded, 1, device=x.device, dtype=torch.float32)
    _pack_rows[(padded,)](x, q, scale, m, k, triton.next_power_of_2(k), swiglu, num_warps=8)
    return q, scale


class MotionFP8Linear(torch.nn.Module):
    h3_fp8_projection = True

    def __init__(self, source):
        super().__init__()
        self.in_features, self.out_features = source.in_features, source.out_features
        weight = source.weight.detach().float()
        scales = weight.abs().amax(1, keepdim=True).div(448).clamp_min(1e-12)
        self.register_buffer("qweight", (weight / scales).clamp(-448, 448).to(torch.float8_e4m3fn).contiguous())
        self.register_buffer("weight_scales", scales.t().contiguous())
        self.register_buffer("bias", source.bias.detach().clone() if source.bias is not None else None)

    def _forward(self, x, swiglu):
        shape = x.shape[:-1]
        rows = x.reshape(-1, x.shape[-1]).contiguous()
        if rows.shape[1] != self.in_features * (2 if swiglu else 1):
            raise ValueError("FP8 projection input width mismatch")
        quantized, scales = pack_rows(rows, swiglu)
        result = torch._scaled_mm(
            quantized,
            self.qweight.t(),
            scale_a=scales,
            scale_b=self.weight_scales,
            bias=self.bias,
            out_dtype=torch.bfloat16,
            use_fast_accum=False,
        )
        return result[: rows.shape[0]].reshape(*shape, self.out_features)

    def forward(self, x):
        return self._forward(x, False)

    def forward_swiglu(self, gate_up):
        return self._forward(gate_up, True)
