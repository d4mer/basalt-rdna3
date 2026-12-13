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
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PREFILL_MMQ=ON -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_Q6K_EXPERTS=ON \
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

Flash-Next uses `src/program/generate.cpp`, not `src/qwen35/q36_engine.cu`.
The former implements int8 QSA KV and resident-cell streaming. The incomplete
Q36 patch in rdna3/ is unrelated; **do not apply it** to this deployment.

To test four slots, append `"--slots", "4"` to the profile args. Keep the
profile's normal two-GPU settings. For N > 1 the adapter drops the solo
tensor-parallel and pipeline-window switches, disables TP/DP prefill, and
keeps the layer split. The runtime gates TP on batch == 0. It can reduce the
slot count if memory is short: verify INFO batch_slots and concurrent content
chunks, not just HTTP status or config. The test harness uses inline IDs
(`tests/rdna3/test_batch_inline.py`).

## Web chat: recovering a stream that dropped

The web UI used to treat a lost connection as its own cancel, so a network blip in a long answer discarded the
tokens already generated. `serve/replay.py` buffers a reply's frames per stream and lets the browser resume from the
last frame it saw (an out-of-range cursor now returns 410 rather than silently restarting); the client opts in with
the `basalt_replay` control field, so plain API clients still see a disconnect cancel the generation, and Stop in
the web UI sends an explicit `cancel`. Tested with `node tests/rdna3/replay.cjs` (torn frame, network failure,
reload, expiry, explicit stop). Live check: disconnected on LAN after 10 events, resumed over Tailscale; numbers 1 through 30 arrived exactly once.

## Dual gfx1100 hardware check (2026-12-13)

Flash-Next at 262144 with int8 KV, 32768 resident cells and --slots 4:
two groups of two; four sessions on each GPU (0.51 GiB each per card).
Two LAN and two tailnet clients streamed distinct 160-token answers with
9.57 s common output and 124/128/122/123 content events in that interval.
Also observed three probes decode beside a 221225-token conversation, with
a fifth request queued and served. This is not a four-full-context soak.

## Maya-M (GLM-5.3-Flash) — staged, text only

A trusted local model profile can select a separate Maya HIP executable with
an absolute `maya_bin` path and `args` including `--glm-pack DIR --max-context 262144`.
Use the Maya profile's sampling and tuning env only, not its server credentials.
The router uses the pack's tokenizer and the glm5next dialect. Maya's
single-session GEN protocol differs from its multiplexed multi=N mode;
do not enable --parallel, --slots or --batch. This adapter does not port
GLM kernels into the Flash-Next runtime. Hardware validation is pending.

Run tests.rdna3.test_server with MAYA_PROFILE set to the local JSON file.
The test substitutes a protocol fixture for Maya; no weights are loaded.

## Split HIP batch MTP trial (2026-12-13)

For the four-slot profile above add `--batch-mtp` to args and set
`STRATA_BATCH_MTP_SERIAL=1` in env. Verify the engine reports one group,
four slot drafters and nonzero batch proposal acceptance. This trades the
two-group pipeline for per-slot speculation. On two 7900 XTXs we saw the
unmodified eight-row verification window stall at layer 46. The patch
limits split HIP MTP windows to three rotating slots (six rows), not three
clients. The existing round-robin cursor advances after the last selected
slot. The timeout remains intact. This is a workaround, not a diagnosis of
the GPU stall. STRATA_HIP_MTP_WINDOW_SLOTS=2 is an unbenchmarked narrower
option. The solo and non-MTP paths are unchanged.

Live tests require an idle server. Feed the API key on stdin and supply two
trusted origins (LAN and private overlay), without /v1:
`python3 tests/rdna3/live_mtp.py "$LAN" "$TAIL" --mode stress < "$KEY_FILE"`.
Use compare for four 256-token prose answers at concurrency 4,2,1,1,2,4;
long for four synthetic prompts and 1024 generated tokens each.

Two 4x160 runs had 6.54 and 4.03 s of common output; mixed budgets queued
a fifth request. Four 384-token prose streams overlapped 19.79 s. The same
four 256-token tasks took 14.97/11.17 s at concurrency four, 12.59/12.64 s
in pairs and 14.64/14.51 s sequentially (wall time includes polling; cache
and routing warm-up vary). For 3884, 6185, 7721 and 34244 uncached prompt
tokens, all four 1024-token responses overlapped 41.14 s; 70.5% batch MTP
acceptance, 101.72 s wall time, first-token delays 9.6–58.8 s. Large prompt
admissions can stall ongoing generation. Not a full-context stress test.

## Prompt admission on busy dual gfx1100 (2026-12-13)

Build **both** STRATA_PREFILL_MMQ and STRATA_MMQ_KQUANTS. The latter alone
does not compile HIP MMQ. Run hip_prefill_mmq_kquant_test and
hip_prefill_swiglu_quant_test on each device. In the four-slot trial above,
retain STRATA_PF_FUSED=1, STRATA_PREFILL_HELP=1 and STRATA_PREFILL_RING=384.
Look for "prompt experts on the fused int8 kernels" and nonzero "helped" in
the engine's part logs. Prompt arithmetic can round differently from FP16.
This is separate from the model weight quantization and int8 KV.

Set STRATA_HIP_BUSY_CHUNK=12800 and STRATA_BATCH_DECODE_SHARE=0.20 in the
engine environment. Busy chunk caps are opt-in: 8192, 10240, 12800, 16384
or 20480; other values disable the cap. Split HIP MTP balances a fresh loan
on a 256-token grid when other slots are decoding. Solo reads, explicit
resume plans, forced layouts and TP/DP are not capped by this change.
The decode allowance is a fraction of the preceding read duration, not a
guaranteed latency. No change to admission count or context.

Run tests/rdna3/live_mtp.py as above with --mode gaps on a fresh instance.
Three streams emit at least 24 content events each, then a long fourth
prompt arrives. Check the server logs for zero cached long prompt tokens.
Observed worst client SSE gaps before -> after: 9251 tokens 10.36 -> 8.41 s;
24611 tokens 12.30 -> 9.43 s. Incoming TTFT: 10.14 -> 8.12 s and 28.07 ->
19.13 s. Uncapped MMQ got 14.03 s TTFT at 24K but stalled peers for 14.37 s.
A 4K cap on the old non-MMQ build took 61.32 s TTFT; repeated expert passes
are costly. These are sample measurements, not latency guarantees.
The --mode long test completed in 88.98 s (46.25 s shared streaming),
including 34244 uncached prompt tokens on one stream. Not a full 4x262K test.

## Selective expert transfers (dual 7900 XTX, 2026-12-13)

On the balanced MMQ profile above retain STRATA_FUSED_ROUTED=1,
STRATA_FUSED_CPU_FRAC=0.6 and STRATA_FUSED_CPU_MAXT=8. Set
STRATA_FUSED_ROUTED_MAX=12800 and STRATA_FUSED_PREFETCH=16. Check the
engine log: a supported 9K single-chunk read shows walk 2 helped 2;
a 24K busy read in two balanced chunks shows walk 4 helped 4. The walk
can skip unused experts; the prefetch uses the prior read's routing counts
to start likely next-layer transfers early. It does not prune model outputs.

Client measurements (one run per configuration, cache and routing state
can affect results): --mode gaps 9251 tokens, worst gap 8.41 -> 7.19 s,
first token 8.12 -> 6.94 s; 24611 tokens, worst gap 9.43 -> 7.88 s,
first token 19.13 -> 15.78 s. --mode long 88.98 -> 83.49 s; all 4 x
1024 outputs overlapped for 47.26 s. Five varied uncached ID-retrieval
prompts (2991/8380/17300/5043/11110 tokens) all returned the same IDs;
prompt ms before 5090/6166/11107/5516/6568, after 3844/6324/11046/3830/6202.
The 8K sample regressed slightly. No guarantee for other hardware or prompts.

Check every hop in the PCIe tree under load, not just the GPU endpoint's
current_link_speed and current_link_width. On this host the endpoints
reported Gen4 x16 while each host-facing link negotiated Gen3 x8.
