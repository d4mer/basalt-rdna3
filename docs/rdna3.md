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

For an unpacked profile, use a prepared Flash-Next compatibility pack with
tokenizer, original matching GGUF shards and any configured draft assets.
Start from a trusted, known-working two-card Strata-rdna3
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
One active generation; requests queue. No strict grammar, NVML metrics,
Windows or GLM support in this backend.

## CPU vision and a single-file model

Build the standalone Basalt encoder without CUDA:

```sh
cmake -S tools/vision -B build-vision -DBASALT_VISION_CPU_ONLY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-vision --target basalt-vision -j4
```

For raw images, add a top-level `"projector": "mmproj-BF16.gguf"` to
qwen.json and pass `--vision cpu --vision-exe "$PWD/build-vision/basalt-vision"`
to the server. Use the projector matching the model. Text generation still
uses both GPUs. The CPU encoder is a separate process.

To package the profile (including its optional projector), put all inputs
and the destination on the same Linux reflink filesystem. Tested on Btrfs.
The writer reads each input to hash it; it does not overwrite existing files.

```sh
.venv/bin/python -m serve.engine.hip_pack qwen.json qwen.basalt
.venv/bin/python - <<'END'
import json
from pathlib import Path
cfg = json.loads(Path("qwen.json").read_text())
cfg.pop("projector", None)
cfg["weights"] = "qwen.basalt"
args = cfg["args"]
for key in ("--pack", "--native", "--expert-profile", "--mtp", "--mtp-draft-vocab"):
    if key in args:
        i = args.index(key)
        del args[i:i+2]
Path("packed.json").write_text(json.dumps(cfg, indent=2))
END
```

Use `--model packed.json` instead of `--model qwen.json`. This is a Basalt v2
container with layout `qwen4exp-hip-gguf-v1`, not a CUDA export. The reader
needs a writable parent directory to create temporary, private, reflinked
file views. Only load trusted packs: metadata hashes and bounds are checked
at startup, not the contents of every large section.

The experimental reader for upstream Qwen v2 packs with v5 interleaved
experts reconstructs a GGUF directory. A sparse fixture from Q4_K_M
metadata passed directory parsing (1,080 tensors); inference with those
weights has not been verified. The runtime can select a separate PLE table
with `--ple-gguf`; only use a byte-identical table from the same model.
This flag alone does not shrink an existing pack.

## Switching profiles

Replace `--model ... --alias ...` with `--config router.json` and use the same
engine binary. For example, from the directory containing these profiles:

```json
{"models":[
  {"model":"packed.json","alias":"qwen3.8-flash-next","vision":"cpu","vision-exe":"/absolute/path/to/basalt-vision"},
  {"model":"qwen.json","alias":"qwen-flash-q4"}
]}
```

Tested packed vision → raw text → packed vision using the same UD-Q4_K_XL
weights, with image replies before and after the switch. A switch unloads
and reloads; these are not concurrent resident models. This is not a test of
two different checkpoints.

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

## Concurrency: engine batch slots, and the inline prompt dialect

`serve/engine/rdna3.py` accepts `--slots N` / `--batch N` (1..8) and `--batch-mtp`, and rejects `--serve` and
passing both flags at once. It sets no `--max-running`: that option does not exist in the pinned runtime.

The pinned runtime has no held-prompt protocol (`PROMPT` / `PROMPTI` / `PFREE` / `PMATCH` are absent), so the fork's
batch client speaks an **inline dialect**: `ProcessEngine.prompt_handles = True` normally, `HipEngine.prompt_handles
= False`. With it off, `_hold_prompt` returns `(None, len(ids))`, `process_batch.ref()` sends the token ids on every
`BGEN`/`BGENI`, `attach()` skips `_meet` and seeds `meet, epoch = [0] * batch, list(slot_epoch)`, and `PFREE` is
suppressed. The runtime side of that dialect is `BGEN/BGENI <slot>`, `BSTOP`, `BYIELD`, `BADM`, `BT`, `BDONE` and
`INFO batch_slots=%d slot_cache=1`.

Status: unit-tested against a mock engine only (`tests/rdna3/test_batch_inline.py`, and the
`serve/tests/test_parallel.py` harness gained `--inline`, which makes the fake engine refuse `PROMPT`/`PROMPTI`).
**`--slots N` has never been run on hardware**, and the per-slot VRAM figures below are computed from the runtime's
`alloc_session`, not measured.

Cost of one conversation slot at `context_length = 262144`, from `alloc_session` / `copy_session`: 2 KV heads x 256
dims x K and V x 4 bytes = 4096 B per token per layer, x 13 attention layers (12 at `full_attention_interval = 4`
of 48, plus the MTP block) = 13.0 GiB, about 6.5 GiB per card on a tensor-parallel pair. Four slots at full context
would need roughly 28 GiB a card. Four slots at 65536 is about what one slot costs today.

## int8 KV cache: work in progress, does not compile

`--kv int8` and `--kv-resident` on the command line are parsed for a different engine
(`src/program/generate.cpp:3022-3023`); this engine allocates FP32 `kc`/`vc` unconditionally, so that flag is a
no-op here. Half of an int8 KV cache port exists as [`rdna3/int8-kv-wip.patch`](../rdna3/int8-kv-wip.patch),
against `src/qwen35/q36_engine.cu` at the pinned commit (upstream's shape: one signed byte per value, one FP16
scale per 64 values per head, K and V apart; storage only, dequantized on read, FP32 accumulation kept).

Applied as-is it **does not build**: the session members, `alloc_session`, `select` / `load_cur`, the VRAM estimate,
the batch pointer tables, the three attention launch sites, `k_kv_f16` and `copy_session` still expect FP32. It has
never been compiled or run, and int8 KV quality on this checkpoint is unmeasured. Do not deploy it without a
`--diag-gpu-ref` KLD / top-1 comparison and long-context needle tests first; `copy_session` is the conversation-cache
reuse path, where a wrong pitch corrupts a reused conversation rather than a fresh one.

## Web chat: recovering a stream that dropped

The web UI used to treat a lost connection as its own cancel, so a network blip in a long answer discarded the
tokens already generated. `serve/replay.py` buffers a reply's frames per stream and lets the browser resume from the
last frame it saw (an out-of-range cursor now returns 410 rather than silently restarting); the client opts in with
the `basalt_replay` control field, so plain API clients still see a disconnect cancel the generation, and Stop in
the web UI sends an explicit `cancel`. Tested with `node tests/rdna3/replay.cjs` (torn frame, network failure,
reload, expiry, explicit stop). Not yet exercised against a live dropped stream over LAN or Tailscale.
