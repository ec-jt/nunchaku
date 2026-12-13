"""H3 adapter to the published DeepCompressor SVDQuant calibration algorithm.

DeepCompressor is an optional, pinned offline dependency. Inference uses only
the existing Nunchaku kernels. The search and alternating low-rank/residual
optimization below are upstream implementations, not local approximations.
"""

import contextlib
import json
import time
import typing
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn

from ..models.linear import SVDQW4A4Linear
from .svdq_fp4 import fp4_codes, fp4_values

DEEPCOMPRESSOR_COMMIT = "69f3473f5e1c1504bae35cc50c7858ef900a9b17"


def dependencies():
    # The pinned source uses typing.Self despite declaring Python >=3.10.
    if not hasattr(typing, "Self"):
        from typing_extensions import Self

        typing.Self = Self
    from deepcompressor.calib.config import (
        QuantLowRankCalibConfig,
        SearchBasedCalibGranularity,
        SearchBasedCalibObjective,
        SearchBasedCalibStrategy,
        SmoothCalibConfig,
        SmoothSpanMode,
    )
    from deepcompressor.calib.lowrank import QuantLowRankCalibrator
    from deepcompressor.calib.smooth import SmoothLinearCalibrator
    from deepcompressor.data.cache import TensorCache, TensorsCache
    from deepcompressor.data.dtype import QuantDataType
    from deepcompressor.quantizer.config import QuantizerConfig, QuantLowRankConfig
    from deepcompressor.quantizer.processor import Quantizer

    return dict(
        QuantLowRankCalibConfig=QuantLowRankCalibConfig,
        SearchBasedCalibGranularity=SearchBasedCalibGranularity,
        SearchBasedCalibObjective=SearchBasedCalibObjective,
        SearchBasedCalibStrategy=SearchBasedCalibStrategy,
        SmoothCalibConfig=SmoothCalibConfig,
        SmoothSpanMode=SmoothSpanMode,
        QuantLowRankCalibrator=QuantLowRankCalibrator,
        SmoothLinearCalibrator=SmoothLinearCalibrator,
        TensorCache=TensorCache,
        TensorsCache=TensorsCache,
        QuantDataType=QuantDataType,
        QuantLowRankConfig=QuantLowRankConfig,
        QuantizerConfig=QuantizerConfig,
        Quantizer=Quantizer,
    )


@contextlib.contextmanager
def economy_svd():
    """Retain exact FP64 SVD; omit unused orthogonal-complement columns."""
    original = torch.linalg.svd

    def run(a, *args, **kwargs):
        kwargs["full_matrices"] = False
        return original(a, *args, **kwargs)

    with patch("torch.linalg.svd", run):
        yield


def gram_factors(weight, rank):
    """Leading SVD factors from the smaller FP64 symmetric eigenproblem.

    This uses all matrix entries and a full eigensolve, not randomized SVD.
    Normal equations are suitable for the leading singular subspace here;
    they are not a substitute when accurately resolving tiny singular values.
    """
    w = weight.reshape(weight.shape[0], -1).double()
    if w.shape[0] >= w.shape[1]:
        _, vectors = torch.linalg.eigh(w.T @ w)
        v = vectors[:, -rank:].flip(-1)
        return v.T.contiguous(), w @ v
    values, vectors = torch.linalg.eigh(w @ w.T)
    u = vectors[:, -rank:].flip(-1)
    singular = values[-rank:].flip(0).clamp_min(0).sqrt()
    down = (u.T @ w) / singular.clamp_min(torch.finfo(w.dtype).tiny)[:, None]
    return down, u * singular


@contextlib.contextmanager
def exact_low_rank():
    from deepcompressor.nn.patch.lowrank import LowRankBranch

    original = LowRankBranch.reset_parameters

    def reset(branch, weight=None):
        if weight is None or branch.rank <= 0:
            return original(branch, weight)
        branch.to(device=weight.device, dtype=weight.dtype)
        down, up = gram_factors(weight, branch.rank)
        branch.a.weight.data.copy_(down.to(weight.dtype))
        branch.b.weight.data.copy_(up.to(weight.dtype))

    with patch.object(LowRankBranch, "reset_parameters", reset):
        yield


def tensor_cache(data, api, channels_dim=-1):
    channels_dim %= data[0].ndim
    return api["TensorCache"](
        data=data,
        channels_dim=channels_dim,
        num_cached=sum(t.shape[0] for t in data),
        num_total=sum(t.shape[0] for t in data),
        num_samples=sum(t.shape[0] for t in data),
        orig_device="cuda",
    )


class AttentionOutput(nn.Module):
    """Evaluate QKV quantization through RMS/RoPE, attention and output projection."""

    def __init__(self, linear, out, heads, head_dim, eps, q_weight, k_weight, interleaved=False, native_qk=False):
        super().__init__()
        self.linear, self.out = linear, out
        self.heads, self.head_dim, self.eps = heads, head_dim, eps
        self.interleaved = interleaved
        self.native_qk = native_qk
        self.register_buffer("q_weight", q_weight)
        self.register_buffer("k_weight", k_weight)

    def forward(self, x, rope):
        b, s, _ = x.shape
        z = self.linear(x)
        if self.interleaved:
            q, k, v = z.view(b, s, self.heads, 3, self.head_dim).unbind(3)
        else:
            q, k, v = z.view(b, s, 3, self.heads, self.head_dim).unbind(2)
        if self.native_qk:
            # Match the native SMD serving control's BF16 normalization and
            # separate multiply/add rotary boundaries during QKV selection.
            half = rope.shape[-3]
            cos, sin = rope[..., 0, 0].to(q.dtype), rope[..., 1, 0].to(q.dtype)

            def prepare(value, weight):
                value = F.rms_norm(value, (self.head_dim,), weight, self.eps)
                first, second = value[..., :half], value[..., half : 2 * half]
                return torch.cat(
                    (first * cos + (-second) * sin, second * cos + first * sin, value[..., 2 * half :]), -1
                )

            q, k = prepare(q, self.q_weight), prepare(k, self.k_weight)
        else:
            import comfy.quant_ops

            q, k = comfy.quant_ops.ck.rms_rope_split_half(
                q, k, rope, self.q_weight, self.k_weight, epsilon=self.eps, rot_dim=rope.shape[-3] * 2
            )
        result = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.out(result.transpose(1, 2).reshape(b, s, -1))


@torch.inference_mode()
def calibrate_linear(
    linear,
    capture,
    *,
    rank=32,
    eval_module=None,
    grids=20,
    iterations=100,
    decomposition="gram_eigh",
    activation_backend="upstream",
    diagnostic_path=None,
):
    if decomposition not in ("gram_eigh", "svd"):
        raise ValueError("Unknown decomposition")
    api = dependencies()
    if activation_backend not in ("upstream", "native"):
        raise ValueError("Unknown activation calibration backend")
    qdtype = api["QuantDataType"].from_str
    objective = api["SearchBasedCalibObjective"].OutputsError
    strategy = api["SearchBasedCalibStrategy"].GridSearch
    granularity = api["SearchBasedCalibGranularity"].Layer
    low_rank = api["QuantLowRankConfig"](rank=rank)
    wq = api["Quantizer"](
        api["QuantizerConfig"](
            dtype=qdtype("sfp4_e2m1_all"),
            group_shapes=((-1, -1), (1, 16)),
            scale_dtypes=(None, qdtype("sfp8_e4m3_nan")),
        ),
        low_rank=low_rank,
        default_dtype=linear.weight.dtype,
    )
    activation_quantizer = api["Quantizer"]
    if activation_backend == "native":
        from deepcompressor.data.tensor import QuantTensor

        from .native_calibration import native_activation

        class NativeActivationQuantizer(activation_quantizer):
            def quantize(self, tensor, **kwargs):
                if kwargs.get("return_with_quant", False):
                    raise ValueError("Native calibration supplies dequantized activations only")
                return QuantTensor(dequantized=native_activation(tensor.to(self.default_dtype)).to(tensor.dtype))

        activation_quantizer = NativeActivationQuantizer
    xq = activation_quantizer(
        api["QuantizerConfig"](
            dtype=qdtype("sfp4_e2m1_all"), group_shapes=((1, 16),), scale_dtypes=(qdtype("sfp8_e4m3_nan"),)
        ),
        channels_dim=-1,
        default_dtype=linear.weight.dtype,
    )
    xs = capture["inputs"]
    dtype, device = linear.weight.dtype, linear.weight.device
    original_weight = linear.weight.detach().clone()
    # Power-of-two equivalent scaling prevents the dynamic FP8 microscale
    # overflowing on H3's unusually large post-SwiGLU activations.
    maximum = capture["activation_max"].max().item()
    import math

    global_scale = 2.0 ** max(0, math.ceil(math.log2(max(maximum / (6 * 448 * 0.5), 1))))
    linear.weight.mul_(global_scale)
    xs = [(x / global_scale).to(dtype) for x in xs]
    xcache = api["TensorsCache"](tensor_cache(xs, api))

    def make_eval(values):
        if eval_module is None:
            return api["TensorsCache"](tensor_cache(values, api))
        return api["TensorsCache"](
            OrderedDict([(0, tensor_cache(values, api)), (1, tensor_cache(capture["rope"], api))])
        )

    target = linear if eval_module is None else eval_module
    smooth_config = api["SmoothCalibConfig"](
        objective=objective,
        strategy=strategy,
        granularity=granularity,
        spans=((api["SmoothSpanMode"].AbsMax, api["SmoothSpanMode"].AbsMax),),
        alpha=0.5,
        beta=-2,
        num_grids=grids,
        allow_low_rank=True,
        fuse_when_possible=False,
        sample_batch_size=1,
    )
    started = time.perf_counter()
    with exact_low_rank() if decomposition == "gram_eigh" else economy_svd():

        class ReportingSmooth(api["SmoothLinearCalibrator"]):
            def _tell(self, error):
                super()._tell(error)
                if self.candidate_id % 10 == 0:
                    print(
                        json.dumps(
                            {
                                "phase": "smooth",
                                "candidate": self.candidate_id,
                                "elapsed_seconds": time.perf_counter() - started,
                            }
                        ),
                        flush=True,
                    )

        smoother = ReportingSmooth(config=smooth_config, weight_quantizer=wq, input_quantizer=xq)
        smooth = smoother.calibrate(
            x_wgts=[linear.weight], x_acts=xcache, x_mods=[linear], eval_inputs=make_eval(xs), eval_module=target
        ).to(device=device, dtype=dtype)
        smooth_seconds = time.perf_counter() - started
        linear.weight.copy_((linear.weight.float() * smooth.float()).to(dtype))
        smoothed_inputs = [(x.float() / smooth.cpu().float()).to(dtype) for x in xs]
        config = api["QuantLowRankCalibConfig"](
            rank=rank,
            num_iters=iterations,
            early_stop=True,
            degree=2,
            objective=objective,
            strategy=strategy,
            sample_batch_size=1,
        )
        calibrator = api["QuantLowRankCalibrator"](config, wq, xq)
        branch = calibrator.calibrate(
            x_wgts=[linear.weight],
            x_mods=[linear],
            x_acts=api["TensorsCache"](tensor_cache(smoothed_inputs, api)),
            eval_inputs=make_eval(smoothed_inputs),
            eval_module=target,
        )
    residual = (linear.weight.float() - branch.get_effective_weight().float()).to(dtype)
    quant = wq.quantize(residual, return_with_quant=True)
    scale_state = quant.scale.state_dict("scale", device=device)
    from deepcompressor.backend.nunchaku.convert import convert_to_nunchaku_w4x4y16_linear_state_dict

    state = convert_to_nunchaku_w4x4y16_linear_state_dict(
        weight=quant.data,
        scale=scale_state["scale.0"],
        subscale=scale_state["scale.1"],
        bias=linear.bias,
        smooth=smooth * global_scale,
        lora=(branch.a.weight, branch.b.weight),
        float_point=True,
    )
    layer = SVDQW4A4Linear(
        linear.in_features,
        linear.out_features,
        rank=rank,
        bias=linear.bias is not None,
        precision="nvfp4",
        torch_dtype=dtype,
        device=device,
    )
    aliases = {
        "smooth": "smooth_factor",
        "smooth_orig": "smooth_factor_orig",
        "lora_down": "proj_down",
        "lora_up": "proj_up",
    }
    # Alpha is applied to FP32 accumulators before the FP16 output conversion.
    # Moving it to channel scales can overflow before that later scale runs.
    # The per-layer manifest persists this Python attribute alongside the tensors.
    layer.wtscale = float(state.pop("wtscale").item()) if "wtscale" in state else 1.0
    state["wcscales"] = torch.ones_like(layer.wcscales)
    if linear.bias is None:
        state.pop("bias", None)
    layer.load_state_dict({aliases.get(k, k): v for k, v in state.items()}, strict=True)
    packing_errors, output_errors, simulator_errors = [], [], []
    total_smooth = smooth * global_scale
    for original_x in capture["inputs"][:3]:
        original_x = original_x.to(device=device, dtype=dtype)
        scaled_x = (original_x.float() / total_smooth.float()).to(dtype)
        qx = xq.quantize(scaled_x).data
        simulator = F.linear(qx, quant.data, linear.bias) + branch(scaled_x)
        # Nunchaku quantizes values using the unrounded group maximum, then
        # stores the scale in E4M3. DeepCompressor rounds that scale first.
        # Verify packing against the actual backend's documented arithmetic;
        # separately report disagreement with the upstream simulator.
        grouped = scaled_x.float().unflatten(-1, (-1, 16))
        raw_scale = (grouped.abs().amax(-1) / 6).clamp(max=448)
        codes = fp4_codes(grouped / raw_scale.clamp_min(1e-30).unsqueeze(-1))
        native_x = (fp4_values(codes) * raw_scale.to(torch.float8_e4m3fn).float().unsqueeze(-1)).flatten(-2)
        reference = F.linear(native_x, quant.data.float(), linear.bias.float() if linear.bias is not None else None)
        down = (branch.a.weight.float() / total_smooth.float()).to(dtype)
        reference += F.linear(F.linear(original_x.float(), down.float()), branch.b.weight.float())
        actual = layer(original_x)
        truth = F.linear(original_x, original_weight, linear.bias)

        def relative(a, b):
            return ((a.float() - b.float()).square().sum() / b.float().square().sum().clamp_min(1e-30)).sqrt().item()

        packing_errors.append(relative(actual, reference))
        simulator_errors.append(relative(actual, simulator))
        output_errors.append(relative(actual, truth))
    if not all(torch.isfinite(torch.tensor(packing_errors))) or max(packing_errors) > 0.03:
        if diagnostic_path is not None:
            path = Path(diagnostic_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                dict(
                    state={k: v.cpu() for k, v in layer.state_dict().items()},
                    input=original_x.cpu(),
                    actual=actual.cpu(),
                    reference=reference.cpu(),
                    truth=truth.cpu(),
                    packing_errors=packing_errors,
                    best_output_error=float(calibrator.best_error),
                    in_features=layer.in_features,
                    out_features=layer.out_features,
                    rank=rank,
                    weight_global_scale=layer.wtscale,
                ),
                path,
            )
        linear.weight.copy_(original_weight)
        raise RuntimeError(f"Packed kernel disagrees with independent native reference: {packing_errors}")
    linear.weight.copy_(original_weight)
    metrics = dict(
        seconds=time.perf_counter() - started,
        smoothing_seconds=smooth_seconds,
        grid_candidates=len(smooth_config.get_alpha_beta_pairs()),
        iterations=int(calibrator.iter),
        best_output_error=float(calibrator.best_error),
        global_input_scale=global_scale,
        weight_global_scale=layer.wtscale,
        rank=rank,
        calls=len(xs),
        rows=sum(x.shape[-2] for x in xs),
        objective="attention_output" if eval_module is not None else "linear_output",
        packing_relative_rmse=packing_errors,
        linear_relative_rmse=output_errors,
        upstream_simulator_relative_rmse=simulator_errors,
        decomposition=decomposition,
        deepcompressor_commit=DEEPCOMPRESSOR_COMMIT,
        activation_backend=activation_backend,
    )
    return layer, metrics
