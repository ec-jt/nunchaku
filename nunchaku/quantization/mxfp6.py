"""W6A6 E2M3/group-32 conversion and optional SVD correction for H3."""

import torch
from torch import nn
from torch.nn import functional as F

from ..ops import mxfp6 as ops


def reference_quantize(x):
    """Independent PyTorch reconstruction; never used in timed inference."""
    groups = x.float().reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
    maximum = groups.abs().amax(-1, keepdim=True)
    exponent = torch.floor(torch.log2(maximum.clamp_min(2**-126)))
    rounded = maximum + torch.exp2(exponent - 4)
    scale = torch.exp2((torch.floor(torch.log2(rounded.clamp_min(2**-126))) - 2).clamp(-127, 127))
    scaled = groups / scale
    m = torch.arange(8, dtype=torch.float32, device=x.device) / 8
    levels = torch.cat((m, 1 + m, 2 * (1 + m), 4 * (1 + m)))
    boundaries = (levels[:-1] + levels[1:]) / 2
    codes = torch.bucketize(scaled.abs().contiguous(), boundaries)
    codes += ((scaled.abs() == boundaries[codes.clamp(max=30)]) & (codes % 2 == 1)).long()
    decoded = levels[codes] * torch.where(scaled < 0, -1.0, 1.0) * scale
    return decoded.reshape_as(x)


class MXFP6Linear(nn.Module):
    def __init__(self, in_features, out_features, *, rank=0, bias=False, device="cpu"):
        super().__init__()
        if min(in_features, out_features) <= 0 or in_features % 128 or out_features % 128:
            raise ValueError("MXFP6Linear dimensions must be positive multiples of 128")
        if rank < 0 or rank % 16 or rank > min(in_features, out_features):
            raise ValueError("Invalid MXFP6Linear correction rank")
        self.in_features, self.out_features, self.rank = in_features, out_features, rank
        self.variant = 0
        k, n = in_features, out_features
        # Scale storage: 128 rows by four groups per physical K tile.
        scale_size = ((n + 127) // 128 * 128) * ((k // 32 + 3) // 4 * 4)
        self.qweight = nn.Parameter(torch.empty(n, k * 3 // 4, dtype=torch.uint8, device=device), requires_grad=False)
        self.wscales = nn.Parameter(torch.empty(scale_size, dtype=torch.uint8, device=device), requires_grad=False)
        self.smooth = nn.Parameter(torch.ones(k, dtype=torch.bfloat16, device=device), requires_grad=False)
        self.down = nn.Parameter(torch.empty(rank, k, dtype=torch.bfloat16, device=device), requires_grad=False)
        self.up = nn.Parameter(torch.empty(n, rank, dtype=torch.bfloat16, device=device), requires_grad=False)
        self.bias = (
            nn.Parameter(torch.empty(n, dtype=torch.bfloat16, device=device), requires_grad=False) if bias else None
        )

    def forward(self, x):
        shape = x.shape
        flat = x.reshape(-1, self.in_features).contiguous()
        if flat.dtype != torch.bfloat16:
            raise ValueError("MXFP6Linear expects BF16 activation boundaries")
        q, scales = ops.quantize(flat, self.smooth)
        out = ops.gemm(q, scales, self.qweight, self.wscales, self.in_features, self.variant)[: flat.shape[0]]
        if self.rank:
            out.add_(F.linear(F.linear(flat, self.down), self.up))
        if self.bias is not None:
            out.add_(self.bias)
        return out.reshape(*shape[:-1], self.out_features)


@torch.no_grad()
def shard_linear(layer, outputs=None, inputs=None, include_bias=True):
    """Select aligned rows/columns without reconstructing or requantizing FP6."""
    if layer.rank:
        raise ValueError("FP6 TP currently requires rank zero")
    n, k = layer.out_features, layer.in_features
    q = layer.qweight
    # Invert CUTLASS's ((32,4),M/128) x ((32,4),K/128) scale layout.
    scales = layer.wscales.reshape(n // 128, k // 128, 32, 4, 4).permute(0, 3, 2, 1, 4).reshape(n, k // 32)
    smooth, bias = layer.smooth, layer.bias
    if outputs is not None:
        outputs = outputs.to(q.device)
        q, scales = q.index_select(0, outputs), scales.index_select(0, outputs)
        if bias is not None:
            bias = bias.index_select(0, outputs)
        n = len(outputs)
    if inputs is not None:
        inputs = inputs.to(q.device)
        if inputs.numel() % 128 or inputs.ndim != 1:
            raise ValueError("FP6 TP input count must be divisible by 128")
        groups = inputs.reshape(-1, 32)
        if (groups[:, 0] % 32).any() or not torch.equal(groups, groups[:, :1] + torch.arange(32, device=q.device)):
            raise ValueError("FP6 TP must preserve complete aligned scale groups")
        starts = inputs.reshape(-1, 4)[:, 0] // 4 * 3
        byte_indices = (starts[:, None] + torch.arange(3, device=q.device)).flatten()
        q = q.index_select(1, byte_indices)
        scales = scales.index_select(1, groups[:, 0] // 32)
        smooth = smooth.index_select(0, inputs)
        k = inputs.numel()
    if n % 128:
        raise ValueError("FP6 TP output count must be divisible by 128")
    packed_scales = scales.reshape(n // 128, 4, 32, k // 128, 4).permute(0, 3, 2, 1, 4).contiguous().flatten()
    result = MXFP6Linear(k, n, bias=bias is not None, device=q.device)
    result.qweight.copy_(q)
    result.wscales.copy_(packed_scales)
    result.smooth.copy_(smooth)
    result.variant = layer.variant
    if bias is not None:
        result.bias.copy_(bias if include_bias else torch.zeros_like(bias))
    return result


@torch.no_grad()
def convert_linear(weight, bias=None, activation_max=None, *, rank=0, alpha=0.5, seed=0):
    n, k = weight.shape
    if n % 128 or k % 128 or weight.dtype != torch.bfloat16 or not weight.is_cuda:
        raise ValueError("Expected aligned BF16 CUDA weights")
    if rank < 0 or rank % 16 or rank > min(n, k) or not 0 <= alpha <= 1:
        raise ValueError("Invalid rank or smoothing alpha")
    w = weight.float()
    if not torch.isfinite(w).all():
        raise ValueError("Non-finite weights")
    smooth = torch.ones(k, device=w.device, dtype=torch.bfloat16)
    if activation_max is not None:
        amax = activation_max.to(w.device, torch.float32)
        if amax.shape != (k,) or not torch.isfinite(amax).all() or (amax < 0).any():
            raise ValueError("Invalid calibration maxima")
        s = amax.clamp_min(1e-5).pow(alpha) / w.abs().amax(0).clamp_min(1e-5).pow(1 - alpha)
        smooth = (s / s.median()).clamp(1 / 128, 128).to(torch.bfloat16)
    residual = w * smooth.float()
    down = torch.empty(rank, k, device=w.device, dtype=torch.bfloat16)
    up = torch.empty(n, rank, device=w.device, dtype=torch.bfloat16)
    if rank:
        with torch.random.fork_rng(devices=[w.device.index]):
            torch.manual_seed(seed)
            u, singular, v = torch.svd_lowrank(residual, q=min(rank + 16, min(n, k)), niter=4)
        down = (v[:, :rank].T / smooth.float()).to(torch.bfloat16)
        up = (u[:, :rank] * singular[:rank]).to(torch.bfloat16)
        residual -= up.float() @ (down.float() * smooth.float())
    q, scales = ops.quantize(residual.contiguous())
    layer = MXFP6Linear(k, n, rank=rank, bias=bias is not None, device=w.device)
    if layer.wscales.numel() != scales.numel():
        raise RuntimeError("CUTLASS scale storage differs from the saved checkpoint format")
    layer.qweight.copy_(q)
    layer.wscales.copy_(scales)
    layer.smooth.copy_(smooth)
    layer.down.copy_(down)
    layer.up.copy_(up)
    if bias is not None:
        layer.bias.copy_(bias)
    reconstructed = ops.decode(q, scales, k) / smooth.float()
    if rank:
        reconstructed += up.float() @ down.float()
    relative = ((reconstructed - w).square().sum() / w.square().sum().clamp_min(1e-30)).sqrt().item()
    return layer, {
        "rank": rank,
        "relative_weight_rmse": relative,
        "parameter_bytes": sum(p.numel() * p.element_size() for p in layer.parameters()),
    }
