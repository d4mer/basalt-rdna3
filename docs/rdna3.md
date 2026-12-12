# Experimental HIP port for RDNA3

Fork baseline: Basalt e98ded51a. This branch is an independent
experiment, outside upstream's Blackwell-only contribution scope. Keep
the CUDA build intact and test HIP operations separately before integrating
a backend. The target is Qwen3.8-Flash-Next and GLM-5.3-Flash on two
Radeon RX 7900 XTX cards. **No AMD inference executable yet.**

## First operation: weighted FP32 row RMSNorm

Implements the standalone rms_norm_rows signature in
include/basalt/kernels/row_norm.hpp used by src/models/glm5next/.
Each 256-thread block owns a row, retaining four-element groups across
a wave32 shuffle reduction and an eight-wave shared-memory reduction.
The fused hyper-connection and affine functions are not implemented here.

From the repository root, with ROCm hipcc on PATH and only gfx1100 devices visible:

```sh
hipcc --offload-arch=gfx1100 -O3 -std=c++17 -Iinclude src/kernels/hip/row_norm.hip tests/rdna3/row_norm.hip -o /tmp/basalt-row-norm
/tmp/basalt-row-norm
```

The test runs each visible device separately, not tensor parallel. It checks
ten widths (4 to 8192), random and zero inputs, unaligned weights, null and
explicit streams, and bitwise row invariance across batch positions and
batch sizes. Against a double-precision CPU reference, each element must
satisfy abs(error) <= 1e-6 + 2e-6 * abs(reference).

Initial check (HIP 7.15.26333, two RX 7900 XTX): both passed, each with
max absolute error 5.95443e-07 and max relative error 2.32129e-07
(nonzero references). No CUDA parity, end-to-end quality, scaling or speed
claim. Before integration, compare against CUDA fixtures, then verify a
quantized expert operation and two-device row sharding against the same
unsplit reference. Model serving requires substantially more backend work.
