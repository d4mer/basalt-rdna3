#include "basalt/kernels/row_norm.hpp"
#include <hip/hip_runtime.h>
#include <stdexcept>

namespace basalt::kernels {
namespace {
constexpr int threads = 256;
constexpr int waves = threads / 32;

__device__ __forceinline__ void normalize(const float* x, const float* w, float* out,
                                           int row, int n, float eps, float* partial) {
    const auto offset = size_t(row) * n;
    const int tid = threadIdx.x;
    float4 values[8];
    float sum = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int col = 4 * (tid + threads * k);
        if (col >= n) continue;
        const float* p = x + offset + col;
        float4 v = make_float4(p[0], p[1], p[2], p[3]);
        values[k] = v;
        sum = fmaf(v.x, v.x, sum);
        sum = fmaf(v.y, v.y, sum);
        sum = fmaf(v.z, v.z, sum);
        sum = fmaf(v.w, v.w, sum);
    }
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
    if ((tid & 31) == 0) partial[tid / 32] = sum;
    __syncthreads();
    float total = 0;
#pragma unroll
    for (int i = 0; i < waves; ++i) total += partial[i];
    const float scale = rsqrtf(total / n + eps);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int col = 4 * (tid + threads * k);
        if (col >= n) continue;
        const float4 v = values[k];
        float* p = out + offset + col;
        p[0] = v.x * scale * w[col];
        p[1] = v.y * scale * w[col + 1];
        p[2] = v.z * scale * w[col + 2];
        p[3] = v.w * scale * w[col + 3];
    }
}

__global__ void __launch_bounds__(threads) norm(const float* x, const float* w, int n, float eps, float* out) {
    __shared__ float partial[waves];
    normalize(x, w, out, blockIdx.x, n, eps, partial);
}

void check(hipError_t result) {
    if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}
}  // namespace

void rms_norm_rows(const float* x, const float* w, int tokens, int n, float eps, float* out, void* stream) {
    if (tokens < 1 || n < 4 || n % 4 || n > 8192) throw std::invalid_argument("row norm: invalid geometry");
    norm<<<tokens, threads, 0, static_cast<hipStream_t>(stream)>>>(x, w, n, eps, out);
    check(hipGetLastError());
    if (!stream) check(hipStreamSynchronize(nullptr));
}
}  // namespace basalt::kernels
