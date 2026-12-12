// VC-Attention arithmetic adapted to SageAttention3's Apache-2.0 CuTe interface.
// ExpCast-FP4 follows arXiv:2609.15810v2 Appendix B; this is an independent port.
#pragma once
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include "cute/tensor.hpp"
#include "cutlass/numeric_types.h"
#include "utils.h"

namespace flash {
using namespace cute;
template<int Rows>
struct SoftmaxFused {
    using TensorT = decltype(make_fragment_like<float>(Shape<Int<Rows>>{}));
    TensorT row_sum, row_max, scores_scale, tile_sum;

    template<bool FirstTile, bool InfCheck = false, typename TensorAcc, typename TensorMax>
    CUTLASS_DEVICE void online_softmax_with_quant(TensorAcc &acc, TensorMax &scales, float softmax_scale_log2) {
        auto rows = make_tensor(acc.data(), flash::convert_to_reduction_layout(acc.layout()));
        if constexpr (FirstTile) {
            clear(row_sum);
            fill(scores_scale, 1.f);
        }
        clear(tile_sum);
        CUTLASS_PRAGMA_UNROLL
        for (int mi = 0; mi < size<0>(rows); ++mi) {
            float maximum = -INFINITY;
            CUTLASS_PRAGMA_UNROLL
            for (int group = 0; group < size<1, 1>(rows); ++group) {
                float local = -INFINITY;
                CUTLASS_PRAGMA_UNROLL
                for (int ei = 0; ei < size<1, 0>(rows); ++ei)
                    local = fmaxf(local, rows(mi, make_coord(ei, group)));
                local             = fmaxf(local, __shfl_xor_sync(0xffffffff, local, 1));
                scales(mi, group) = local;
                maximum           = fmaxf(maximum, local);
            }
            maximum       = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 2));
            float current = maximum * softmax_scale_log2;
            if constexpr (FirstTile) {
                row_max(mi) = floorf(current);
            } else {
                float previous = row_max(mi);
                if (current > previous + 2.5f)
                    row_max(mi) = floorf(current);
                int exponent     = int(previous - row_max(mi));
                scores_scale(mi) = exponent < -126 ? 0.f : __int_as_float((127 + exponent) << 23);
                row_sum(mi) *= scores_scale(mi);
            }
            float encoding_scale  = 32.f * softmax_scale_log2;
            float encoding_offset = 480.f - 32.f * row_max(mi);
            CUTLASS_PRAGMA_UNROLL
            for (int group = 0; group < size<1, 1>(rows); ++group) {
                // CUDA converts masked -inf to INT_MIN, which the clamp drops.
                int tmax = __float2int_rn(fmaf(scales(mi, group), encoding_scale, encoding_offset));
                int byte = (max(144, tmax) + 3) / 4 - 28;
                // ExpCast scale bytes are positive normal E4M3 (byte >= 8).
                float scale       = __int_as_float(((120 + (byte >> 3)) << 23) | ((byte & 7) << 20));
                scales(mi, group) = scale;
                int mass_twice    = 0;
                CUTLASS_PRAGMA_UNROLL
                for (int ei = 0; ei < size<1, 0>(rows); ++ei) {
                    float score = rows(mi, make_coord(ei, group));
                    int t       = max(0, __float2int_rn(fmaf(score, encoding_scale, encoding_offset)));
                    // Round the positive binary16 bit pattern directly to E2M1.
                    // CUTLASS's scalar E2M1 round trip uses its generic software
                    // conversion; it dominates this inner loop on SM120.
                    int bits                        = t > 0 ? 32 * t + 14336 - 128 * byte : 0;
                    float normalized                = __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
                    int code                        = bits < 0x3c00 ? __float2int_rn(normalized * 2.f)
                                                                    : min(7, ((bits + 255 + ((bits >> 9) & 1)) >> 9) - 28);
                    int twice                       = code < 4 ? code : (2 + (code & 1)) << ((code >> 1) - 1);
                    rows(mi, make_coord(ei, group)) = twice * 0.5f;
                    mass_twice += twice;
                }
                tile_sum(mi) += mass_twice * (scale * 0.5f);
            }
            row_sum(mi) += tile_sum(mi);
        }
    }

    template<typename TensorAcc, typename TensorCoord>
    CUTLASS_DEVICE void restore_mean(TensorAcc &out, TensorCoord const &coords, float const *means) {
        auto rows      = make_tensor(out.data(), flash::convert_to_reduction_layout(out.layout()));
        auto positions = make_tensor(coords.data(), flash::convert_to_reduction_layout(coords.layout()));
        CUTLASS_PRAGMA_UNROLL
        for (int mi = 0; mi < size(row_sum); ++mi) {
            float mass = tile_sum(mi);
            mass += __shfl_xor_sync(0xffffffff, mass, 1);
            mass += __shfl_xor_sync(0xffffffff, mass, 2);
            CUTLASS_PRAGMA_UNROLL
            for (int ni = 0; ni < size<1>(rows); ++ni)
                rows(mi, ni) += mass * means[int(get<1>(positions(mi, ni)))];
        }
    }

    template<typename TensorAcc>
    CUTLASS_DEVICE void finalize(TensorAcc &out) {
        auto rows = make_tensor(out.data(), flash::convert_to_reduction_layout(out.layout()));
        CUTLASS_PRAGMA_UNROLL
        for (int mi = 0; mi < size(row_sum); ++mi) {
            float sum = row_sum(mi);
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            float inverse = sum > 0.f ? 1.f / sum : 0.f;
            CUTLASS_PRAGMA_UNROLL
            for (int ni = 0; ni < size<1>(rows); ++ni)
                rows(mi, ni) *= inverse;
        }
    }

    template<typename TensorAcc>
    CUTLASS_DEVICE void rescale_o(TensorAcc &out, TensorAcc const &tile) {
        auto rows     = make_tensor(out.data(), flash::convert_to_reduction_layout(out.layout()));
        auto incoming = make_tensor(tile.data(), flash::convert_to_reduction_layout(tile.layout()));
        CUTLASS_PRAGMA_UNROLL
        for (int mi = 0; mi < size(row_sum); ++mi) {
            CUTLASS_PRAGMA_UNROLL
            for (int ni = 0; ni < size<1>(rows); ++ni)
                rows(mi, ni) = rows(mi, ni) * scores_scale(mi) + incoming(mi, ni);
        }
    }
};
} // namespace flash
