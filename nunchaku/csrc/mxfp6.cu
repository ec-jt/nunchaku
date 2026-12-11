// Native SM120 W6A6 E2M3 GEMM. Quantization follows DeepCompressor PR #59:
// 32-value blocks, power-of-two E8M0 scales, rounded-maximum exponent selection.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdexcept>
#include <string>
#include "cutlass/cutlass.h"
#include "cutlass/float_subbyte.h"
#include "cutlass/numeric_conversion.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;
using F6    = cutlass::float_e2m3_t;
using MX6   = cutlass::mx_float6_t<F6>;
using BF16  = cutlass::bfloat16_t;
using Scale = cutlass::float_ue8m0_t;

template<class Schedule>
struct Kernel {
    using Tile     = Shape<_128, _128, _128>;
    using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm120,
        cutlass::arch::OpClassBlockScaledTensorOp,
        Tile,
        Shape<_1, _1, _1>,
        cutlass::epilogue::collective::EpilogueTileAuto,
        float,
        float,
        BF16,
        cutlass::layout::RowMajor,
        8,
        BF16,
        cutlass::layout::RowMajor,
        8,
        cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm120,
        cutlass::arch::OpClassBlockScaledTensorOp,
        MX6,
        cutlass::layout::RowMajor,
        128,
        MX6,
        cutlass::layout::ColumnMajor,
        128,
        float,
        Tile,
        Shape<_1, _1, _1>,
        cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epilogue::SharedStorage)>,
        Schedule>::CollectiveOp;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<
        cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue, void>>;
};
using Coop   = Kernel<cutlass::gemm::KernelTmaWarpSpecializedCooperative>::Gemm;
using Ping   = Kernel<cutlass::gemm::KernelTmaWarpSpecializedPingpong>::Gemm;
using Config = Coop::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

static auto scale_layout(int rows, int k) {
    return Config::tile_atom_to_shape_SFA(make_shape(rows, rows, k, 1));
}
int64_t fp6_scale_size(int rows, int k) {
    return size(filter_zeros(scale_layout(rows, k)));
}

__device__ float input_float(float value) {
    return value;
}
__device__ float input_float(__nv_bfloat16 value) {
    return __bfloat162float(value);
}

template<class T, class Layout>
__global__ void quant_kernel(
    const T *x, const __nv_bfloat16 *smooth, uint8_t *q, uint8_t *scales, int rows, int padded, int k, Layout layout) {
    const int lane  = threadIdx.x % 32;
    const int group = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int row = group / (k / 32), col = (group % (k / 32)) * 32 + lane;
    if (row >= padded)
        return;
    float v = row < rows ? input_float(x[int64_t(row) * k + col]) : 0.f;
    if (smooth)
        v /= __bfloat162float(smooth[col]);
    float amax = fabsf(v);
    for (int d = 16; d; d >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, d));
    // PR #59 rounds the maximum at half an E2M3 ULP, then takes its exponent.
    int exponent = ((__float_as_uint(amax) + (1u << 19)) >> 23) & 255;
    int code     = max(0, min(254, exponent - 2));
    float scaled = v * ldexpf(1.f, 127 - code);
    F6 value     = cutlass::NumericConverter<F6, float, cutlass::FloatRoundStyle::round_to_nearest>()(scaled);
    unsigned raw = value.raw();
    unsigned c1  = __shfl_down_sync(0xffffffff, raw, 1);
    unsigned c2  = __shfl_down_sync(0xffffffff, raw, 2);
    unsigned c3  = __shfl_down_sync(0xffffffff, raw, 3);
    if (lane % 4 == 0) {
        unsigned packed = raw | (c1 << 6) | (c2 << 12) | (c3 << 18);
        int64_t offset  = int64_t(row) * (k * 3 / 4) + col * 3 / 4;
        q[offset]       = packed;
        q[offset + 1]   = packed >> 8;
        q[offset + 2]   = packed >> 16;
    }
    if (lane == 0)
        scales[layout(make_coord(row, col, 0))] = code;
}

template<class Layout>
__global__ void decode_kernel(const uint8_t *q, const uint8_t *scales, float *out, int rows, int k, Layout layout) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= int64_t(rows) * k)
        return;
    int row = idx / k, col = idx % k;
    int64_t offset = int64_t(row) * (k * 3 / 4) + (col / 4) * 3;
    unsigned bits  = unsigned(q[offset]) | (unsigned(q[offset + 1]) << 8) | (unsigned(q[offset + 2]) << 16);
    F6 value;
    value.raw() = (bits >> (6 * (col % 4))) & 63;
    out[idx]    = float(value) * ldexpf(1.f, int(scales[layout(make_coord(row, col, 0))]) - 127);
}

static void check_cuda() {
    auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
void fp6_quantize_cuda(const void *x,
                       bool fp32,
                       const void *smooth,
                       uint8_t *q,
                       uint8_t *scales,
                       int rows,
                       int padded,
                       int k,
                       cudaStream_t stream) {
    auto layout = scale_layout(padded, k);
    // Zero padding in the scale tensor is required by TMA's physical tile layout.
    cudaMemsetAsync(scales, 0, fp6_scale_size(padded, k), stream);
    int blocks = (int64_t(padded) * k + 255) / 256;
    if (fp32)
        quant_kernel<<<blocks, 256, 0, stream>>>(static_cast<const float *>(x),
                                                 static_cast<const __nv_bfloat16 *>(smooth),
                                                 q,
                                                 scales,
                                                 rows,
                                                 padded,
                                                 k,
                                                 layout);
    else
        quant_kernel<<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16 *>(x),
                                                 static_cast<const __nv_bfloat16 *>(smooth),
                                                 q,
                                                 scales,
                                                 rows,
                                                 padded,
                                                 k,
                                                 layout);
    check_cuda();
}
void fp6_decode_cuda(const uint8_t *q, const uint8_t *scales, float *out, int rows, int k, cudaStream_t stream) {
    decode_kernel<<<(int64_t(rows) * k + 255) / 256, 256, 0, stream>>>(q, scales, out, rows, k, scale_layout(rows, k));
    check_cuda();
}

template<class Gemm>
static typename Gemm::Arguments
arguments(const uint8_t *a, const uint8_t *sa, const uint8_t *b, const uint8_t *sb, void *out, int m, int n, int k) {
    using G   = typename Gemm::GemmKernel;
    auto as   = cutlass::make_cute_packed_stride(typename G::StrideA{}, {m, k, 1});
    auto bs   = cutlass::make_cute_packed_stride(typename G::StrideB{}, {n, k, 1});
    auto ds   = cutlass::make_cute_packed_stride(typename G::StrideD{}, {m, n, 1});
    using Cfg = typename G::CollectiveMainloop::Sm1xxBlkScaledConfig;
    typename Gemm::Arguments args{cutlass::gemm::GemmUniversalMode::kGemm,
                                  {m, n, k, 1},
                                  {reinterpret_cast<const F6 *>(a),
                                   as,
                                   reinterpret_cast<const F6 *>(b),
                                   bs,
                                   reinterpret_cast<const Scale *>(sa),
                                   Cfg::tile_atom_to_shape_SFA(make_shape(m, n, k, 1)),
                                   reinterpret_cast<const Scale *>(sb),
                                   Cfg::tile_atom_to_shape_SFB(make_shape(m, n, k, 1))},
                                  {{1.f, 0.f}, static_cast<const BF16 *>(out), ds, static_cast<BF16 *>(out), ds}};
    return args;
}
size_t fp6_workspace_size(int m, int n, int k, int variant) {
    if (variant == 0)
        return Coop::get_workspace_size(arguments<Coop>(nullptr, nullptr, nullptr, nullptr, nullptr, m, n, k));
    return Ping::get_workspace_size(arguments<Ping>(nullptr, nullptr, nullptr, nullptr, nullptr, m, n, k));
}
template<class Gemm>
static void run(const uint8_t *a,
                const uint8_t *sa,
                const uint8_t *b,
                const uint8_t *sb,
                void *out,
                void *workspace,
                int m,
                int n,
                int k,
                cudaStream_t stream) {
    Gemm gemm;
    auto args  = arguments<Gemm>(a, sa, b, sb, out, m, n, k);
    auto check = [](cutlass::Status status) {
        if (status != cutlass::Status::kSuccess)
            throw std::runtime_error(cutlassGetStatusString(status));
    };
    check(gemm.can_implement(args));
    check(gemm.initialize(args, workspace, stream));
    check(gemm.run(stream));
}
void fp6_gemm_cuda(const uint8_t *a,
                   const uint8_t *sa,
                   const uint8_t *b,
                   const uint8_t *sb,
                   void *out,
                   void *workspace,
                   int m,
                   int n,
                   int k,
                   int variant,
                   cudaStream_t stream) {
    if (variant == 0)
        run<Coop>(a, sa, b, sb, out, workspace, m, n, k, stream);
    else
        run<Ping>(a, sa, b, sb, out, workspace, m, n, k, stream);
    check_cuda();
}
