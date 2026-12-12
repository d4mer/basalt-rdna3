// Link the fork's actual HIP object and the unmodified dependency's object.
#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

static void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e));
}

struct Errors {
    double absolute = 0, relative = 0;
    void add(float got, double ref) {
        const double diff = std::abs(got - ref);
        if (!std::isfinite(diff) || diff > 1e-6 + 2e-6 * std::abs(ref))
            throw std::runtime_error("numerical mismatch");
        absolute = std::max(absolute, diff);
        if (ref != 0) relative = std::max(relative, diff / std::abs(ref));
    }
};

static void test(int dev) {
    check(hipSetDevice(dev));
    hipStream_t stream;
    check(hipStreamCreate(&stream));
    float *x, *w, *y;
    constexpr int max_n = 24 * 10240;
    check(hipMalloc(&x, max_n * sizeof(float)));
    check(hipMalloc(&y, max_n * sizeof(float)));
    check(hipMalloc(&w, 2 * max_n * sizeof(float)));
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> random(-3, 3);
    Errors cpu, hip;
    for (int cols : {256, 2560, 10240}) {
        constexpr int rows = 24;
        const int n = rows * cols;
        std::vector<float> a(n), b(n * 2), old(n), got(n), solo(cols);
        for (auto& f : a) f = random(rng);
        for (auto& f : b) f = random(rng);
        std::fill_n(a.begin(), cols, 0.f);
        check(hipMemcpy(w, b.data(), b.size()*4, hipMemcpyHostToDevice));
        for (bool gate : {false, true}) {
            if (gate && cols != 256) continue;
            auto run = [&](bool baseline, bool inplace, int count, int first, float* dst) {
                size_t bytes = size_t(count) * cols * sizeof(float);
                check(hipMemcpy(x, a.data()+first*cols, bytes, hipMemcpyHostToDevice));
                float* out = inplace ? x : y;
                if (gate) {
                    auto fn = baseline ? strata::kernels::native_qsa_gate_apply : basalt::kernels::native_qsa_gate_apply;
                    fn(x, w + first*cols*2, out, count, cols, stream);
                } else {
                    auto fn = baseline ? strata::kernels::native_qsa_rms_norm_weighted : basalt::kernels::native_qsa_rms_norm_weighted;
                    fn(x, w, out, cols, count, 1e-6f, stream);
                }
                check(hipStreamSynchronize(stream));
                check(hipMemcpy(dst, out, bytes, hipMemcpyDeviceToHost));
            };
            run(true, false, rows, 0, old.data());
            for (bool inplace : {false, true}) {
                run(false, inplace, rows, 0, got.data());
                for (int r = 0; r < rows; ++r) {
                    double ss = 0;
                    for (int j = 0; j < cols; ++j) {
                        double v = a[r*cols+j];
                        ss += v*v;
                    }
                    for (int j = 0; j < cols; ++j) {
                        int i = r*cols+j;
                        double ref = gate ? a[i] / (1.0 + std::exp(-double(b[(2*r+1)*cols+j])))
                                          : a[i] / std::sqrt(ss/cols + 1e-6) * b[j];
                        cpu.add(got[i], ref);
                        hip.add(got[i], old[i]);
                    }
                }
                for (int r : {0, 7, 23}) {
                    run(false, inplace, 1, r, solo.data());
                    if (std::memcmp(solo.data(), got.data()+r*cols, cols*sizeof(float)))
                        throw std::runtime_error("batch-dependent output");
                }
            }
        }
    }
    check(hipFree(x));
    check(hipFree(w));
    check(hipFree(y));
    check(hipStreamDestroy(stream));
    std::printf("PASS device=%d cpu abs=%g rel=%g baseline abs=%g rel=%g\n", dev, cpu.absolute, cpu.relative,
                hip.absolute, hip.relative);
}

int main() {
    int devices;
    check(hipGetDeviceCount(&devices));
    if (devices < 1) return 1;
    for (int d = 0; d < devices; ++d) test(d);
}
