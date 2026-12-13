"""Experimental native correction calculation with linear, rather than quadratic, storage.

This keeps the original centered BF16 keys. It trades correction-matrix
traffic for repeated key reads and scalar work inside the attention kernel;
benchmarking decides whether that trade is useful on SM120.
"""

import re


def patch(native, replace):
    pointer_fields = "\n    cutlass::bfloat16_t const* qmean_ptr;\n    cutlass::bfloat16_t const* centered_k_ptr;"
    replace(native / "params.h", "float const* vmeans_ptr;", "float const* vmeans_ptr;" + pointer_fields)
    replace(
        native / "api.cu",
        "const at::Tensor &vmeans\n    )",
        "const at::Tensor &vmeans, const at::Tensor &qmean, const at::Tensor &centered_k\n    )",
    )
    replace(
        native / "api.cu",
        'm.attr("supports_empty_means") = true;',
        'm.attr("supports_empty_means") = true; m.attr("inline_correction") = true;',
    )
    replace(
        native / "api.cu",
        "const int num_heads_k = k.size(1);",
        """const int num_heads_k = k.size(1);
    TORCH_CHECK(is_bf16, "Inline correction currently requires BF16");
    TORCH_CHECK(qmean.is_cuda() && centered_k.is_cuda() && qmean.device() == q.device()
        && centered_k.device() == q.device() && qmean.is_contiguous() && centered_k.is_contiguous()
        && qmean.scalar_type() == at::kBFloat16 && centered_k.scalar_type() == at::kBFloat16,
        "Invalid inline correction tensors");
    CHECK_SHAPE(qmean, batch_size, num_heads, seqlen_q / 128, 128);
    CHECK_SHAPE(centered_k, batch_size, num_heads_k, seqlen_k, 128);""",
    )
    replace(
        native / "api.cu",
        "params.vmeans_ptr = vmeans.numel() ? vmeans.data_ptr<float>() : nullptr;",
        """params.vmeans_ptr = vmeans.numel() ? vmeans.data_ptr<float>() : nullptr;
    params.qmean_ptr = reinterpret_cast<cutlass::bfloat16_t const*>(qmean.data_ptr());
    params.centered_k_ptr = reinterpret_cast<cutlass::bfloat16_t const*>(centered_k.data_ptr());""",
    )
    replace(
        native / "launch.h",
        "params.scale_softmax_log2, params.vmeans_ptr\n",
        "params.scale_softmax_log2, params.vmeans_ptr, params.qmean_ptr, params.centered_k_ptr\n",
    )
    replace(
        native / "kernel_ws.h",
        "extern __shared__ char shared_memory[];",
        "extern __shared__ __align__(1024) char shared_memory[];",
    )
    main = native / "mainloop_tma_ws.h"
    replace(main, "float const* vmeans_ptr;", "float const* vmeans_ptr;" + pointer_fields, count=2)
    replace(
        main,
        "args.softmax_scale_log2, args.vmeans_ptr};",
        "args.softmax_scale_log2, args.vmeans_ptr, args.qmean_ptr, args.centered_k_ptr};",
    )
    replace(
        main, "        cutlass::bits_to_bytes(cosize(take<0,2>(SmemLayoutDS{})) * cute::sizeof_bits_v<float>) +\n", ""
    )
    replace(main, "        cute::prefetch_tma_descriptor(mainloop_params.tma_load_DS.get_tma_descriptor());\n", "")
    source = main.read_text()
    source, count = re.subn(r"\s*copy\(mainloop_params\.tma_load_DS\.with\([^;]+;", "", source)
    if count != 2:
        raise ValueError("Unexpected correction TMA copy sites")
    begin = source.index("        auto add_delta_s =")
    end = source.index("        consumer_wait(pipeline_q", begin)
    source = source[:begin] + r"""
        static_assert(NumMmaThreads % 32 == 0, "Consumer threads must be whole warps");
        __shared__ float inline_correction_tile[128];
        auto add_delta_s = [&](auto& acc) {
            int heads = get<2>(mainloop_params.shape_Q);
            int nq = get<0>(mainloop_params.shape_Q);
            auto qm = mainloop_params.qmean_ptr + ((bidb * heads + bidh) * (nq / 128) + m_block) * 128;
            auto kc = mainloop_params.centered_k_ptr + ((int64_t(bidb) * heads + bidh) * seqlen_k + n_block * 128) * 128;
            int lane = threadIdx.x % 32;
            int warp = thread_idx / 32;
            float mean[4];
            #pragma unroll
            for (int i=0; i<4; ++i) mean[i] = float(qm[lane*4+i]);
            // Only consumer warps participate. The TMA producer
            // continues independently; a CTA-wide barrier would deadlock it.
            asm volatile("bar.sync 14, %0;" :: "n"(NumMmaThreads) : "memory");
            #pragma unroll 2
            for (int key = warp; key < 128; key += NumMmaThreads / 32) {
                float sum = 0.f;
                #pragma unroll
                for (int i=0; i<4; ++i)
                    sum = fmaf(mean[i], float(kc[key*128+lane*4+i]), sum);
                #pragma unroll
                for (int mask=16; mask; mask/=2) sum += __shfl_xor_sync(0xffffffff,sum,mask);
                if (lane==0) inline_correction_tile[key] = float(cutlass::bfloat16_t(sum));
            }
            asm volatile("bar.sync 14, %0;" :: "n"(NumMmaThreads) : "memory");
            auto value = [&](int col) { return inline_correction_tile[col]; };
            auto acc_float4 = recast<float4>(acc);
            int quad_id = (threadIdx.x % 4) * 2;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int col = (quad_id + i * 8) * 4;
                float4 a = make_float4(value(col), value(col+1), value(col+2), value(col+3));
                float4 b = make_float4(value(col+4), value(col+5), value(col+6), value(col+7));
                acc_float4(make_coord(make_coord(_0{}, _0{}), _0{}), _0{}, i) = a;
                acc_float4(make_coord(make_coord(_0{}, _0{}), _1{}), _0{}, i) = a;
                acc_float4(make_coord(make_coord(_0{}, _1{}), _0{}), _0{}, i) = b;
                acc_float4(make_coord(make_coord(_0{}, _1{}), _1{}), _0{}, i) = b;
            }
        };
""" + source[end:]
    main.write_text(source)
