#include "basalt/kernels/row_norm.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

void check(hipError_t result) {
    if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}

int main() {
    using basalt::kernels::rms_norm_rows;
    int count = 0;
    check(hipGetDeviceCount(&count));
    if (!count) return 1;
    for (int device = 0; device < count; ++device) {
        check(hipSetDevice(device));
        hipDeviceProp_t prop{};
        check(hipGetDeviceProperties(&prop, device));
        if (strncmp(prop.gcnArchName, "gfx1100", 7) || prop.warpSize != 32) return 2;
        hipStream_t stream;
        check(hipStreamCreate(&stream));
        std::mt19937 rng(42);
        std::uniform_real_distribution<float> random(-2, 2);
        double abs_max = 0, rel_max = 0;
        constexpr int rows = 17;
        constexpr float eps = 1e-6f;
        for (int n : {4, 512, 1028, 1536, 2048, 3072, 4096, 6144, 7168, 8192}) {
            std::vector<float> x(n * rows), w(n), y(x.size()), single(n);
            for (float& a : x) a = random(rng);
            for (float& a : w) a = random(rng);
            std::fill_n(x.data(), n, 0.f);
            std::copy_n(x.data() + n, n, x.data() + (rows - 1) * n);
            float* data;
            const size_t bytes = x.size() * sizeof(float);
            check(hipMalloc(&data, 2 * bytes + (n + 1) * sizeof(float)));
            float* out = data + x.size();
            float* weight = out + x.size() + 1;
            check(hipMemcpy(data, x.data(), bytes, hipMemcpyHostToDevice));
            check(hipMemcpy(weight, w.data(), n * sizeof(float), hipMemcpyHostToDevice));
            check(hipMemset(out, 0xff, bytes));
            rms_norm_rows(data, weight, rows, n, eps, out, stream);
            check(hipStreamSynchronize(stream));
            check(hipMemcpy(y.data(), out, bytes, hipMemcpyDeviceToHost));
            rms_norm_rows(data + n, weight, 1, n, eps, out, nullptr);
            check(hipMemcpy(single.data(), out, n * sizeof(float), hipMemcpyDeviceToHost));
            check(hipFree(data));
            for (int r : {1, rows - 1})
                if (memcmp(single.data(), y.data() + r * n, n * sizeof(float))) return 3;
            for (int r = 0; r < rows; ++r) {
                double ss = 0;
                for (int i = r * n; i < (r + 1) * n; ++i) ss += double(x[i]) * x[i];
                for (int i = r * n; i < (r + 1) * n; ++i) {
                    double ref = double(x[i]) * w[i % n] / std::sqrt(ss / n + eps);
                    double diff = std::abs(y[i] - ref);
                    if (!(diff <= 1e-6 + 2e-6 * std::abs(ref))) return 4;
                    abs_max = std::max(abs_max, diff);
                    if (ref) rel_max = std::max(rel_max, diff / std::abs(ref));
                }
            }
        }
        check(hipStreamDestroy(stream));
        printf("PASS device=%d %s %s max_abs=%g max_rel=%g\n", device, prop.name, prop.gcnArchName, abs_max, rel_max);
    }
}
