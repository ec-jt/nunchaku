#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

int64_t fp6_scale_size(int rows, int k);
void fp6_quantize_cuda(const void *, bool, const void *, uint8_t *, uint8_t *, int, int, int, cudaStream_t);
void fp6_decode_cuda(const uint8_t *, const uint8_t *, float *, int, int, cudaStream_t);
size_t fp6_workspace_size(int, int, int, int);
void fp6_gemm_cuda(const uint8_t *,
                   const uint8_t *,
                   const uint8_t *,
                   const uint8_t *,
                   void *,
                   void *,
                   int,
                   int,
                   int,
                   int,
                   cudaStream_t);

static void check_bytes(const torch::Tensor &x, const torch::Device &device) {
    TORCH_CHECK(x.device() == device && x.is_contiguous() && x.scalar_type() == torch::kUInt8,
                "Expected contiguous CUDA byte tensors on the same device");
}

std::vector<torch::Tensor> quantize(torch::Tensor x, c10::optional<torch::Tensor> smooth) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2, "Expected contiguous CUDA matrix");
    TORCH_CHECK(x.scalar_type() == torch::kBFloat16 || x.scalar_type() == torch::kFloat32,
                "Expected BF16 or FP32 input");
    const int m = x.size(0), k = x.size(1), padded = (m + 127) / 128 * 128;
    TORCH_CHECK(m > 0 && k > 0 && k % 128 == 0, "K must be a positive multiple of 128");
    const void *s = nullptr;
    if (smooth.has_value()) {
        auto v = smooth.value();
        TORCH_CHECK(v.device() == x.device() && v.is_contiguous() && v.scalar_type() == torch::kBFloat16 &&
                        v.numel() == k,
                    "Expected K BF16 smoothing factors");
        s = v.data_ptr();
    }
    c10::cuda::CUDAGuard guard(x.device());
    auto options = x.options().dtype(torch::kUInt8);
    auto q       = torch::empty({padded, k * 3 / 4}, options);
    auto scales  = torch::empty({fp6_scale_size(padded, k)}, options);
    fp6_quantize_cuda(x.data_ptr(),
                      x.scalar_type() == torch::kFloat32,
                      s,
                      q.data_ptr<uint8_t>(),
                      scales.data_ptr<uint8_t>(),
                      m,
                      padded,
                      k,
                      c10::cuda::getCurrentCUDAStream());
    return {q, scales};
}

torch::Tensor decode(torch::Tensor q, torch::Tensor scales, int64_t k) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 2 && k > 0 && k % 128 == 0 && q.size(1) == k * 3 / 4,
                "Invalid packed FP6 shape");
    check_bytes(q, q.device());
    check_bytes(scales, q.device());
    TORCH_CHECK(scales.numel() == fp6_scale_size(q.size(0), k), "Invalid scale shape");
    c10::cuda::CUDAGuard guard(q.device());
    auto out = torch::empty({q.size(0), k}, q.options().dtype(torch::kFloat32));
    fp6_decode_cuda(q.data_ptr<uint8_t>(),
                    scales.data_ptr<uint8_t>(),
                    out.data_ptr<float>(),
                    q.size(0),
                    k,
                    c10::cuda::getCurrentCUDAStream());
    return out;
}

torch::Tensor gemm(torch::Tensor a, torch::Tensor sa, torch::Tensor b, torch::Tensor sb, int64_t k, int64_t variant) {
    TORCH_CHECK(a.is_cuda() && a.dim() == 2 && b.dim() == 2 && k > 0 && k % 128 == 0, "Invalid FP6 operands");
    check_bytes(a, a.device());
    check_bytes(b, a.device());
    check_bytes(sa, a.device());
    check_bytes(sb, a.device());
    const int m = a.size(0), n = b.size(0);
    TORCH_CHECK(m > 0 && n > 0 && m % 128 == 0 && n % 128 == 0 && a.size(1) == k * 3 / 4 && b.size(1) == k * 3 / 4,
                "Invalid packed shapes or alignment");
    TORCH_CHECK(sa.numel() == fp6_scale_size(m, k) && sb.numel() == fp6_scale_size(n, k), "Invalid scale shapes");
    TORCH_CHECK(variant >= 0 && variant < 2, "Unknown FP6 kernel variant");
    c10::cuda::CUDAGuard guard(a.device());
    auto out       = torch::empty({m, n}, a.options().dtype(torch::kBFloat16));
    auto workspace = torch::empty({static_cast<int64_t>(fp6_workspace_size(m, n, k, variant))}, a.options());
    fp6_gemm_cuda(a.data_ptr<uint8_t>(),
                  sa.data_ptr<uint8_t>(),
                  b.data_ptr<uint8_t>(),
                  sb.data_ptr<uint8_t>(),
                  out.data_ptr(),
                  workspace.data_ptr(),
                  m,
                  n,
                  k,
                  variant,
                  c10::cuda::getCurrentCUDAStream());
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize", &quantize, py::arg("x"), py::arg("smooth") = c10::nullopt);
    m.def("decode", &decode);
    m.def(
        "gemm", &gemm, py::arg("a"), py::arg("sa"), py::arg("b"), py::arg("sb"), py::arg("k"), py::arg("variant") = 0);
}
