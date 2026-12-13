"""Build an isolated SM120 VC port from pinned SageAttention3, without replacing it."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from build_sage3 import CUTLASS_REVISION, REVISION
from torch.utils.cpp_extension import load


def replace(path, old, new, count=1):
    source = path.read_text()
    if source.count(old) != count:
        raise ValueError(f"Unexpected source at {path.name}: {old!r}")
    path.write_text(source.replace(old, new))


def build(source, output, inline_correction=False, bf16_correction=False):
    if inline_correction and bf16_correction:
        raise ValueError("Correction variants are mutually exclusive")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    source, output = Path(source).resolve(), Path(output).resolve()
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError("Unexpected SageAttention source revision")
    project = source / "sageattention3_blackwell"
    cutlass = project / "csrc/cutlass"
    if subprocess.check_output(["git", "-C", str(cutlass), "rev-parse", "HEAD"], text=True).strip() != CUTLASS_REVISION:
        raise ValueError("Unexpected CUTLASS revision")
    output.mkdir(parents=True, exist_ok=True)
    native = output / "source"
    shutil.copytree(project / "sageattn3/blackwell", native, dirs_exist_ok=True)
    shutil.copyfile(Path(__file__).parent / "vc_sm120/softmax_fused.h", native / "softmax_fused.h")
    # Full 56-head / 73k-token H3 corrections exceed 2^31 elements. Both
    # the layout type and tile_to_shape's products must remain 64-bit.
    replace(
        native / "mainloop_tma_ws.h",
        "make_stride(int32_t(0), _1{}, int32_t(0), int32_t(0))",
        "make_stride(int64_t(0), _1{}, int64_t(0), int64_t(0))",
    )
    replace(
        native / "mainloop_tma_ws.h",
        "make_shape(int32_t(0), int32_t(0), int32_t(0), int32_t(0))",
        "make_shape(int64_t(0), int64_t(0), int64_t(0), int64_t(0))",
    )
    replace(
        native / "mainloop_tma_ws.h",
        "make_shape(Seqlen_Q, Seqlen_K, HeadNum, Batch), Step<_2,_1,_3,_4>{}",
        "make_shape(int64_t(Seqlen_Q), int64_t(Seqlen_K), int64_t(HeadNum), int64_t(Batch)), Step<_2,_1,_3,_4>{}",
    )
    replace(
        native / "params.h",
        "void *__restrict__ delta_s_ptr;",
        "void *__restrict__ delta_s_ptr;\n    float const* vmeans_ptr;",
    )
    replace(native / "api.cu", "bool is_bf16\n    )", "bool is_bf16,\n        const at::Tensor &vmeans\n    )")
    replace(
        native / "api.cu",
        "auto dprops = at::cuda::getCurrentDeviceProperties();",
        'TORCH_CHECK(!is_causal, "VC supports dense noncausal attention only");\n    auto dprops = at::cuda::getCurrentDeviceProperties();',
    )
    replace(
        native / "api.cu",
        "const int num_heads_k = k.size(1);",
        """const int num_heads_k = k.size(1);
    TORCH_CHECK(unpacked_head_size == 128, "VC requires head dimension 128");
    TORCH_CHECK(vmeans.is_cuda() && vmeans.device() == q.device() && vmeans.is_contiguous()
                && vmeans.scalar_type() == at::kFloat, "Invalid VC mean tensor");
    if (vmeans.numel()) { CHECK_SHAPE(vmeans, batch_size, num_heads_k, seqlen_k / 128, 128); }""",
    )
    replace(
        native / "api.cu",
        "// TODO: 132 sm count?",
        "params.vmeans_ptr = vmeans.numel() ? vmeans.data_ptr<float>() : nullptr;\n    // TODO: 132 sm count?",
    )
    replace(
        native / "api.cu",
        'm.doc() = "FlashAttention";',
        'm.doc() = "Independent SM120 VC port"; m.attr("supports_empty_means") = true; '
        'm.attr("supports_64bit_correction") = true;',
    )
    replace(native / "launch.h", "params.scale_softmax_log2\n", "params.scale_softmax_log2, params.vmeans_ptr\n")
    replace(
        native / "mainloop_tma_ws.h",
        "float const softmax_scale_log2;",
        "float const softmax_scale_log2;\n        float const* vmeans_ptr;",
        count=2,
    )
    replace(native / "mainloop_tma_ws.h", "args.softmax_scale_log2};", "args.softmax_scale_log2, args.vmeans_ptr};")
    replace(
        native / "mainloop_tma_ws.h",
        "int m_block,\n        SharedStorage& shared_storage",
        "int m_block, int bidh, int bidb,\n        SharedStorage& shared_storage",
    )
    replace(
        native / "kernel_ws.h", "work_idx, m_block, shared_storage);", "work_idx, m_block, bidh, bidb, shared_storage);"
    )
    replace(
        native / "mainloop_tma_ws.h",
        "int n_block = n_block_count - 1;",
        """int n_block = n_block_count - 1;
        auto output_coordinates = thread_mma_pv.partition_C(make_identity_tensor(select<0, 2>(TileShape_MNK{})));
        auto restore_mean = [&](auto& out) {
            if (!mainloop_params.vmeans_ptr) return;
            int heads = get<2>(mainloop_params.shape_Q);
            auto means = mainloop_params.vmeans_ptr + ((bidb * heads + bidh) * (seqlen_k / 128) + n_block) * 128;
            softmax_fused.restore_mean(out, output_coordinates, means);
        };""",
    )
    replace(
        native / "mainloop_tma_ws.h",
        "        n_block--;\n        constexpr int n_masking_steps",
        "        restore_mean(tOrO_store);\n        n_block--;\n        constexpr int n_masking_steps",
    )
    replace(
        native / "mainloop_tma_ws.h",
        "softmax_fused.rescale_o(tOrO_store, tOrO);",
        "restore_mean(tOrO); softmax_fused.rescale_o(tOrO_store, tOrO);",
        count=2,
    )
    if inline_correction:
        from patch_vc_inline import patch

        patch(native, replace)
    if bf16_correction:
        from patch_vc_bf16_correction import patch

        patch(native, replace)
    header = Path(torch.__file__).parent / "include/ATen/core/List_inl.h"
    overlay = output / "include/ATen/core/List_inl.h"
    overlay.parent.mkdir(parents=True, exist_ok=True)
    overlay.write_text(header.read_text().replace("typename decltype(impl_->list)::difference_type", "std::ptrdiff_t"))
    os.environ.setdefault("MAX_JOBS", "2")
    os.environ["TORCH_CUDA_ARCH_LIST"] = "12.0"
    module = load(
        name="h3_vc_sm120_cuda",
        sources=[str(native / "api.cu")],
        build_directory=str(output),
        extra_include_paths=[str(output / "include"), str(cutlass / "include"), str(cutlass / "tools/util/include")],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "--use_fast_math",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--ptxas-options=-v",
            "-gencode=arch=compute_120a,code=sm_120a",
        ],
        verbose=True,
    )
    manifest = dict(
        sageattention_revision=revision,
        cutlass_revision=CUTLASS_REVISION,
        torch=torch.__version__,
        inline_correction=inline_correction,
        bf16_correction=bf16_correction,
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in native.glob("*") if p.is_file()},
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return module


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--inline-correction", action="store_true")
    parser.add_argument("--bf16-correction", action="store_true")
    args = parser.parse_args()
    build(args.source, args.output, args.inline_correction, args.bf16_correction)
