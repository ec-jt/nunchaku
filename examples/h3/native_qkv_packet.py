"""Dispatch the isolated projection/norm/partial-RoPE/IPC-packet epilogue."""

import importlib
import os
import sys
from pathlib import Path


def project(layer, x, rope, qw, kw, world, spans, exchanges, epsilon):
    if getattr(layer, "precision", None) != "nvfp4" or not hasattr(layer, "stable_down"):
        raise ValueError("Native packet projection requires calibrated FP4 with deterministic low rank")
    if not 1 <= len(spans) <= 8 or len(spans) != len(exchanges):
        raise ValueError("Native packet projection supports one to eight head chunks")
    path = os.environ.get("H3_QKV_BUILD", "")
    if not path or not (Path(path) / "h3_fused_qkv_cuda.so").is_file():
        raise RuntimeError("Build the isolated H3 QKV extension and set H3_QKV_BUILD")
    if path not in sys.path:
        sys.path.insert(0, path)
    native = importlib.import_module("h3_fused_qkv_cuda")
    packed, scales, lowrank = layer.quantize(x)
    if layer.bias is None and not hasattr(layer, "h3_empty_bias"):
        layer.register_buffer("h3_empty_bias", x.new_empty(0), persistent=False)
    native.forward(
        packed,
        layer.qweight,
        scales,
        layer.wscales,
        lowrank,
        layer.proj_up,
        layer.bias if layer.bias is not None else layer.h3_empty_bias,
        layer.wcscales,
        layer.wtscale,
        rope,
        qw,
        kw,
        [e.local for e in exchanges],
        x.shape[0],
        world,
        spans[0][1],
        epsilon,
    )
