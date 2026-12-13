"""Store already BF16-rounded corrections in BF16, retaining identical values."""


def patch(native, replace):
    main = native / "mainloop_tma_ws.h"
    replace(
        main,
        "static_cast<float const*>(nullptr)), LayoutDS{}",
        "static_cast<cutlass::bfloat16_t const*>(nullptr)), LayoutDS{}",
    )
    replace(main, "float const* ptr_ds;", "cutlass::bfloat16_t const* ptr_ds;")
    replace(main, "cute::sizeof_bits_v<float>) +", "cute::sizeof_bits_v<cutlass::bfloat16_t>) +")
    replace(
        native / "kernel_traits.h",
        "cute::ArrayEngine<float, cute::cosize_v<SmemLayoutDS>> smem_ds;",
        "cute::ArrayEngine<cutlass::bfloat16_t, cute::cosize_v<SmemLayoutDS>> smem_ds;",
    )
    replace(
        native / "launch.h",
        "static_cast<float const*>(params.delta_s_ptr)",
        "static_cast<cutlass::bfloat16_t const*>(params.delta_s_ptr)",
    )
    replace(
        native / "api.cu",
        'm.attr("supports_empty_means") = true;',
        'm.attr("supports_empty_means") = true; m.attr("bf16_correction") = true;',
    )
    replace(
        native / "api.cu",
        'TORCH_CHECK(delta_s.stride(-1) == 1, "Input tensor must have contiguous last dimension");',
        "TORCH_CHECK(delta_s.is_cuda() && delta_s.device() == q.device() && delta_s.is_contiguous() "
        '&& delta_s.scalar_type() == at::kBFloat16, "Expected contiguous BF16 correction");',
    )
    replace(
        main,
        "auto tSsDS_stage = recast<float4>(sDS(_, _, smem_pipe_read_k.index()));",
        "auto tSsDS_stage = sDS(_, _, smem_pipe_read_k.index());",
    )
    replace(
        main,
        "float4 delta_s_0 = tSsDS_stage(make_coord(_0{}, _0{}), make_coord(num, _0{}));\n"
        "                float4 delta_s_1 = tSsDS_stage(make_coord(_0{}, _0{}), make_coord(num + 1, _0{}));",
        "auto at = [&](int col) { return float(tSsDS_stage(0, col)); };\n"
        "                float4 delta_s_0 = make_float4(at(num*4),at(num*4+1),at(num*4+2),at(num*4+3));\n"
        "                float4 delta_s_1 = make_float4(at(num*4+4),at(num*4+5),at(num*4+6),at(num*4+7));",
    )
