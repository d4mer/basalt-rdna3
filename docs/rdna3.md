# Experimental dual-RDNA3 Qwen Flash-Next backend

Independent fork, not an upstream Basalt feature. Linux x86-64, two gfx1100
GPUs, ROCm (tested with HIP 7.15), CMake, Ninja, Python 3.12+ and the
Python dependencies in pyproject.toml. The default CUDA build is unchanged.

This is a **hybrid**, not a port of every Blackwell kernel. Basalt runs the
HTTP APIs, web UI, tokenizer, template, scheduling and output parsing. The
child process compiles Basalt's native_qsa.cu (weighted attention RMSNorm
and sigmoid gating) directly into a pinned Strata-rdna3 runtime. The latter
supplies GGUF loading, expert placement, WMMA prefill, speculative decoding
and tensor parallelism. No external Strata HTTP service is involved. Upstream
engine log lines retain their provenance. The source patch is MIT; see
[dependency license](../rdna3/Strata-LICENSE).

## Build

Start in this fork. Use a separate worktree of
[nicejunjie/Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3)
at the exact commit below. Do not patch a production checkout.

```sh
B=$PWD
R="$B/../hip-runtime"
git -C /path/to/Strata-rdna3 worktree add --detach "$R" bb0781374ced7941796f1b3b0b4a9baff893a904
git -C "$R" apply "$B/rdna3/runtime.patch"
export PATH=/opt/rocm/bin:$PATH ROCM_PATH=/opt/rocm/core
cmake -S "$R" -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$ROCM_PATH" -DCMAKE_HIP_ARCHITECTURES=gfx1100 \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON \
  -DBASALT_ROOT="$B"
cmake --build build-hip --target strata -j4
```

Set ROCM_PATH to your installation. CMake takes ggml from the dependency's
pinned llama.cpp; to reuse that source tree add
`-DFETCHCONTENT_SOURCE_DIR_STRATA_LLAMACPP=/absolute/path/to/llama.cpp`.

## Serve

Requires a prepared Flash-Next native GGUF compatibility pack with tokenizer,
original matching GGUF shards and any configured draft assets. Not a reader
for .basalt weights. Start from a trusted, known-working two-card Strata-rdna3
run configuration for these files (absolute paths, split specified separately):

```sh
jq '{args:(.args+["--layer-split",(.layer_split|tostring)]),sampling:(.sampling//{}),env:(.env//{})}' run.json > qwen.json
uv sync --frozen
export ROCR_VISIBLE_DEVICES=0,1
.venv/bin/python -m serve.server --rdna3 --model qwen.json --alias qwen3.8-flash-next \
  --engine-bin "$PWD/build-hip/basalt-rdna3" --host 127.0.0.1 --port 1234 \
  --api-key-file "$HOME/.basalt-key" --no-grammar --request-lines
```

Create a private key file first. The JSON is executable configuration: use only
your own profiles. args is a string array including --pack, --native,
--max-context, --tensor-parallel 2 and --layer-split 24. Paths are relative
to the profile. Do not include --serve or --batch. env accepts STRATA_*
and GPU_MAX_HW_QUEUES string values. Set GPU visibility in the parent.
One active generation; requests queue. Text only; no vision, strict grammar,
NVML metrics, Windows, GLM or independent model-switching claim.

## Dual-XTX profile

[Example](../rdna3/dual-gfx1100.example.json) has the tested non-path values.
Edit the five asset paths and the hipBLASLt tuning file to match the local
pack, GGUF, expert profile, MTP files and ROCm version. The 100401 tuning
file is specific to that library version. GPU order matters: the second
card reserves more VRAM. Tested with two 24 GiB cards at PCIe 4 x16 and
128 GiB host RAM; these are not universal defaults. The profile uses
tensor-parallel decode, Q4 MTP depth 4, int8 KV, WMMA and cooperative
prompt processing. SDMA refill and routed-tail skipping are disabled.

## Checks

`QWEN_PROFILE=$PWD/qwen.json .venv/bin/python -m unittest discover -s tests/rdna3`
checks profile handling, real tokenizer, authentication and two requests
against a scripted pipe, not model generation.

For QSA parity, set OLD to the original unpatched HIP build directory at
the same pin, and use the exact object linked by the new build:

```sh
hipcc -std=c++17 --offload-arch=gfx1100 -O2 -Iinclude -I"$R/include" -c tests/rdna3/qsa.cpp -o build-hip/test.o
obj=$(find build-hip -name native_qsa.cu.o -path '*/src/models/qwen4exp/*' -print -quit)
hipcc build-hip/test.o "$obj" "$OLD/CMakeFiles/strata_kernels.dir/src/kernels/cuda/native_qsa.cu.o" -o build-hip/test-qsa
build-hip/test-qsa
```

Both RX 7900 XTXs: max absolute/relative error vs prior HIP 0/0;
vs double CPU 7.32e-7/1.89e-7. Tested 24 rows at widths 256, 2560
and 10240, exact in-place and disjoint, and batch position invariance.
Real UD-Q4_K_XL smoke checks: authenticated chat, streaming, weather
tool arguments, cold and cached marked-code retrieval at 36,121 prompt
tokens. Also recovered a single marker at 129,320 and all three separated
markers at 250,219 uncached tokens, then answered an unrelated short
question. These are functional tests, not CUDA parity, a quality benchmark
or full context qualification.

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
claim for this standalone operation.
