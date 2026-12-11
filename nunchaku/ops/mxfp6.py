"""Experimental native SM120 W6A6 E2M3, group-32 E8M0 scaled GEMMs.

CUTLASS is an explicit external build dependency. Nothing is installed or
downloaded at import time. The optional extension builds on its first use.
"""

import functools
import os
from pathlib import Path

import torch


@functools.lru_cache(None)
def extension():
    from torch.utils.cpp_extension import load

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("The native MXFP6 experiment requires SM120")
    if "H3_FP6_CUTLASS" not in os.environ:
        raise RuntimeError("Set H3_FP6_CUTLASS to the tested CUTLASS checkout; see examples/h3/FP6.md")
    cutlass = Path(os.environ["H3_FP6_CUTLASS"]).resolve()
    if not (cutlass / "include/cutlass/cutlass.h").is_file():
        raise ValueError("H3_FP6_CUTLASS must name the tested CUTLASS checkout")
    source = Path(__file__).resolve().parents[1] / "csrc"
    return load(
        name="nunchaku_mxfp6_sm120",
        sources=[str(source / "mxfp6_bindings.cpp"), str(source / "mxfp6.cu")],
        extra_include_paths=[str(cutlass / "include"), str(cutlass / "tools/util/include")],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_120a,code=sm_120a", "--expt-relaxed-constexpr"],
        verbose=bool(int(os.environ.get("H3_FP6_BUILD_VERBOSE", "0"))),
    )


def quantize(x, smooth=None):
    return extension().quantize(x, smooth)


def decode(q, scales, k):
    return extension().decode(q, scales, k)


def gemm(a, sa, b, sb, k, variant=0):
    return extension().gemm(a, sa, b, sb, k, variant)
