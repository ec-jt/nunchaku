"""Build the isolated H3 packet epilogue without replacing nunchaku._C."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def build(repo, output, kind="qkv"):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MAX_JOBS", "2")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
    extension = load(
        name=f"h3_fused_{kind}_cuda",
        sources=[str(repo / f"examples/h3/fused_{kind}_native.cu")],
        build_directory=str(output),
        extra_include_paths=[str(repo / "src"), str(repo / "third_party/spdlog/include")],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-DENABLE_BF16=1",
            "-DBUILD_NUNCHAKU=1",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_OPERATORS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT162_OPERATORS__",
            "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--ptxas-options=-v",
            "-gencode=arch=compute_120a,code=sm_120a",
        ],
        verbose=True,
    )
    paths = [repo / "examples/h3/fused_qkv_native.cu"]
    if kind == "swiglu":
        paths.append(repo / "examples/h3/fused_swiglu_native.cu")
    manifest = dict(
        kind=kind,
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        architecture="sm_120a",
        source_sha256={str(path.relative_to(repo)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        binary_sha256=hashlib.sha256(Path(extension.__file__).read_bytes()).hexdigest(),
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return extension


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--kind", choices=["qkv", "swiglu"], default="qkv")
    args = parser.parse_args()
    build(args.repo, args.output, args.kind)
