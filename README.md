# Basalt RDNA3

**An independent AMD fork of [Basalt](https://github.com/jesdga95/basalt) for local inference on two Radeon RX 7900 XTX GPUs.**

Basalt provides the server, web interface and model-facing software. This fork connects them to a HIP worker for AMD RDNA3. The primary target is **Qwen3.8-Flash-Next** on Linux. The aim is to serve long conversations and concurrent coding agents without loading a separate copy of the model for every client.

[AMD build and tests](docs/rdna3.md) · [Upstream NVIDIA models](docs/upstream-models.md) · [Original Basalt README](README.upstream.md) · [Upstream website](https://basaltllm.com) · [License](LICENSE)

> **Which branch?** Use [main](https://github.com/d4mer/basalt-rdna3/tree/main), the default. It carries the AMD implementation and tracks the source running in production; `rdna3` is an older branch kept for reference. The original NVIDIA instructions and model list describe upstream Basalt, not a compatibility guarantee for this backend.

## Performance on two RX 7900 XTX GPUs

**3,916 tok/s peak long-prompt prefill** on the previous fixed-KV build · **119.2 tok/s median generation** on the current elastic-KV build.

| Qwen3.8-Flash-Next workload | Metric | Result | Host KV build |
| --- | --- | ---: | --- |
| 116,913 uncached tokens | Peak observed prefill | **3,916 tok/s** | Fixed |
| 32,768+ new tokens, 20 requests | Mean prefill | **3,032 tok/s** | Fixed |
| 35,018 uncached tokens, synthetic JSON test | Single prefill observation | **2,136 tok/s** | Elastic |
| 1,785 uncached input tokens | Median prefill | **709.7 tok/s** | Elastic |
| 192 output tokens | Median generation | **119.2 tok/s** | Elastic |
| Single request, including prompt processing | Median end-to-end time | **4.14 s** | Elastic |
| Four simultaneous requests, 128 output tokens each | Median time until all four finished | **14.06 s** | Elastic |

### Benchmark system: DeltaHome

| Component | Configuration |
| --- | --- |
| GPUs | 2 × AMD Radeon RX 7900 XTX (RDNA 3), 24 GiB VRAM each |
| Host PCIe links | PCIe 3.0 ×16 on one card and PCIe 3.0 ×8 on the other |
| CPU | AMD Ryzen Threadripper 2920X, 12 cores / 24 threads |
| Motherboard | ASUS ROG Zenith Extreme Alpha |
| System memory | 128 GiB DDR4 (8 × 16 GiB), configured at 2,933 MT/s |
| Software at verification | Garuda Linux, kernel `7.3.8-zen1-1-zen`, `rocm-gfx110x-bin 10.0.0-2` |

For comparisons, the PCIe widths above are the negotiated links back to the CPU, not the GPUs’ advertised maximum. Host memory and CPU performance also matter because experts that miss the GPU cache can run on the CPU.

### Benchmark notes

These are different workloads, **not a head-to-head comparison**. All results are from this AMD fork, not upstream Basalt's NVIDIA backend.

### Elastic KV benchmark

Warm ranges: 700.5–711.6 tok/s prefill, 105.9–121.4 tok/s generation, 4.12–4.37 s per single request and 14.02–14.27 s per four-request batch.

**Test setup · 17 December 2026.** Linux, 2 × 24 GiB Radeon RX 7900 XTX (gfx1100), 125 GiB usable system RAM. Q4_K_XL weights, 8-bit PLE, INT8 KV, elastic host backing, 262,144-token limit, 24/24 layer split, four slots and MTP. Worker SHA-256 prefix: `450ae82b12f0`.

**Method.** The local API client varied a numeric prefix, repeated a sorting-algorithm sentence 220 times and requested a merge-sort tutorial. Temperature 0, seed 42, thinking disabled. We excluded the first of six sequential requests as warm-up. All six reported zero cached tokens. The four-request result is the median of three batches with 1,785 input tokens per request. Wall time includes client and status calls. Generation rate excludes prompt processing; it is **not** a per-slot rate under load.

### Longer prompts and cache reuse

**Long-prompt prefill reached 3,916 tok/s** on a 116,913-token prompt with zero cached tokens. Across 20 logged requests that each processed at least 32,768 new prompt tokens, prefill averaged **3,032 tok/s** (arithmetic mean of per-request rates). These observations come from the preceding four-slot production build with fixed host KV, not the experimental tensor-parallel run. They describe a long-prompt workload, not an average across all requests.

**Current elastic KV build:** the following are examples, not peak rates. Only one request in the initial log sample processed at least 32,768 new tokens, so there is no matched long-prompt comparison yet.

- **9,080 uncached input tokens:** 829 tok/s prefill, then **91.3 tok/s** over 10,632 generated tokens.
- **35,018-token synthetic prompt with constrained JSON:** **2,136 tok/s** prefill. Time to first token fell from **16.4 s to 0.3 s** on a follow-up that reused 35,011 tokens.

These are individual observations, not medians. The second prompt was deliberately repetitive to test a KV allocation boundary. Its cached follow-up skipped most of the work; it does not measure uncached prefill speed. No direct speedup over another engine is claimed.

## Who built what

- **[Original Basalt](https://github.com/jesdga95/basalt)** — [jesdga95](https://github.com/jesdga95) and the Basalt contributors. The HTTP APIs, web application, tokenizer and chat templates, scheduling framework, output parsing and native QSA attention code originate in Basalt. This fork started from [e98ded51a](https://github.com/jesdga95/basalt/tree/e98ded51ac173551e9512fbaabc67fb7473f9b80). The [original README](README.upstream.md) is preserved from that revision, including its support and sponsorship links.
- **[Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3/tree/bb0781374ced7941796f1b3b0b4a9baff893a904)** — the pinned HIP runtime supplies GGUF loading, expert placement, matrix operations for prompt processing, speculative decoding and multi-GPU primitives. See the [Strata license](rdna3/Strata-LICENSE).
- **[This fork](https://github.com/d4mer/basalt-rdna3)** — integrates the two projects, adapts the worker protocol and model packaging, and develops AMD-specific scheduling, memory management, monitoring and stream recovery. It is not an official AMD release of Basalt or an upstream-supported configuration.

For upstream work, please credit **Basalt**, not this fork. To support its development, [sponsor the original maintainer](https://github.com/sponsors/jesdga95). Report issues specific to the AMD integration to this fork first.

## How a request runs

```text
Web chat or API client
  → Basalt server: template, tokenization, scheduling and streaming
  → Local HIP worker: prompt processing, attention, expert routing and decode
      ↔ two RDNA3 GPUs: model layers, resident experts and active KV
      ↔ host RAM: expert weights and longer attention history
  → Basalt server: output parsing and delivery
```

The worker is a local child process. There is no second Strata HTTP server. The [runtime patch](rdna3/runtime.patch) builds Basalt's native QSA normalization and gating code into the pinned runtime. This is a hybrid engine, **not** a translation of every Blackwell CUDA kernel into HIP.

### Two GPUs, one model

The four-slot path divides the 48 layers evenly between the GPUs. A slot holds an independent conversation state while the model weights are shared. This is **layer splitting**, not four model replicas or four-way tensor parallelism. A separate tensor-parallel experiment improved single-request decode slightly but slowed prompt processing and four-request completion, so it was not selected.

For mixture-of-experts layers, frequently used experts can remain in VRAM while others are served from host memory. A cache miss does not mean an expert was skipped. The dashboard's routed-expert PCIe percentage is not a measurement of total bus traffic.

### Long contexts and elastic host KV

KV is the attention history of a conversation. The tested Flash-Next deployment uses INT8 KV with a 262,144-token ceiling. The main model uses Q4_K_XL weights with an 8-bit PLE lookup table. Weight precision, PLE precision and KV precision are separate choices.

The elastic implementation reserves stable addresses and backs each batch slot in 32,768-token increments. Admission accounts for the prompt, generation budget and a safety margin. Replacing a long conversation with a shorter one can return unused host pages after GPU work completes. The main session and multi-token prediction (MTP) buffers stay fixed.

Why split copies? A GPU kernel can access adjacent HIP registrations even when one bulk transfer across their boundary fails. The snapshot path splits transfers at those boundaries for keys, values and both scale arrays. This preserves the layout expected by the attention kernels.

**What this saves:** the 48 batch-layer buffers need 48 × 33 MiB at the smallest allocation rather than 48 × 264 MiB fully backed. The difference is **10.83 GiB of host memory**, not additional VRAM. At full capacity that saving disappears. Idle slots can retain history until reused; this is not pressure-driven eviction.

### Serving and observability

- **Concurrency:** four independent streams can overlap. A long uncached prompt can still delay other clients.
- **Recovery:** the web chat opts into replay so it can reconnect using a stream cursor. Ordinary API disconnects still cancel by default. Replay does not make an in-flight reply survive a worker crash.
- **Structured output:** the deployed worker uses [LLGuidance](https://github.com/guidance-ai/llguidance) token masks for JSON objects and a restricted JSON Schema subset. This is not arbitrary schema or strict tool-call support.
- **Dashboard:** AMD hardware statistics, prompt-cache reuse and separate prompt and generation rates. During decoding, the prefill tile retains the timed prompt read. Cached tokens are excluded from that rate.
- **Vision:** the tested image path uses a CPU projector. Text generation remains on the hybrid worker.

## Model support

One `--config` router serves several models from one process; each model profile may pin its own engine binary with `engine_bin`, so one router can mix backends. Grammar enforcement is per model: structured-output requests to a model whose engine cannot enforce them are refused, while grammar-capable models sharing the server keep enforcement.

- **Native hybrid worker** (`basalt-json`) — the validated Qwen deployment above, including elastic KV, four overlapping streams and LLGuidance structured output.
- **GGUF models** (`backend: "gguf"`) — the experimental GGUF worker in `rdna3/gguf-worker/`. Text-only. It has no grammar, so JSON and strict tool requests are refused rather than silently served as free text.
- **Muse Glimmer** (`backend: "glimmer"`) — Strata's native `strata-glimmer` HIP engine with its DFlash drafter, on one or two cards. `swa_rewind` (tokens) keeps enough of the sliding-window cache for the next turn to reuse the conversation instead of reading it again, and `conversations` keeps that many of them, the idle ones in system RAM, while requests run one at a time; both need the engine built with `rdna3/strata-0.2.41-hip.patch` (Strata v0.2.41, commit `b931c3063`), which also keeps a cancelled read and fixes the NemoChonk HIP build. Text-only, no grammar.
- **NemoChonk** (`backend: "nemochonk"`) — the pinned native engine (its own HIP build of the model's runtime) behind the same serve line protocol, loading GGUF weights and the model's Tekken tokenizer directly. Reasoning separation and tool calls verified; no grammar, so structured output is refused. Peer mode (`--gpus 1 --gpu-ids 0 --peer-device 1`) keeps the layers and KV on one card and computes experts on both; it decoded faster than the layer split (`--gpus 2`) in our tests.

## Building and trying the AMD backend

1. Start with Linux x86-64, two gfx1100 GPUs, ROCm/HIP, CMake, Ninja and Python 3.12 or newer. Check that ROCm detects both cards.
2. Follow the [build guide](docs/rdna3.md#build) using the exact Strata-rdna3 revision above in a separate worktree. The ordinary upstream build targets NVIDIA.
3. Prepare the model and tokenizer as described in [Serve](docs/rdna3.md#serve). The [example profile](rdna3/dual-gfx1100.example.json) is a starting point, not a portable memory budget. Replace local paths and keep credentials outside the repository.
4. Start on loopback. Verify the advertised model ID, an authenticated response and GPU placement before exposing the service on a trusted network. Run the [checks](docs/rdna3.md#checks) before increasing concurrency.

**Reproducibility:** the build guide covers the base AMD backend. The deployment described here includes additional integration work. The elastic overlay expects a grammar-enabled worker source tree and existing build objects. A checkout alone does not recreate the complete deployment. Model weights, private credentials and machine-specific service files are not included. Do not assume every branch includes every feature above.

## What was validated

On two 24 GiB RX 7900 XTX cards with 125 GiB usable host RAM:

- Snapshot save, queued copy and restore matched byte-for-byte on both GPUs at 32,768, 32,769, 65,537, 190,697 and 262,144 cells, then at 8,192 after shrinking.
- Four tagged streams overlapped for five seconds without mixing responses. A disconnected stream resumed on a different network route and delivered the sequence 1–30 exactly once.
- A 35,018-token structured request passed a hidden schema check. Its follow-up reused 35,011 tokens. Reusing the two expanded slots for short requests released 792 MiB of backing.
- Two runs of 16 mixed arithmetic, code and constrained-output checks passed.

These are functional checks, not a speed comparison or a model-quality equivalence study. A full-size snapshot test is not a full-context generation test. Four simultaneous 262,144-token generations have not been validated. Results depend on prompt length, cache reuse, sampling, hardware and concurrent traffic.

## Licensing and acknowledgments

Basalt is MIT-licensed. **Copyright (c) 2026 Jesús Gulfo.** See the complete [original license](LICENSE). Strata is MIT-licensed. **Copyright (c) 2026 Niko1221 and the Strata contributors.** See the [preserved notice](rdna3/Strata-LICENSE).

Keep the applicable copyright and permission notices when redistributing code. See [third-party licenses](THIRD_PARTY_LICENSES) for additional dependencies. Model weights and tokenizers have their own terms.

The elastic memory work was inspired by [Magnitude's memory-management design](https://github.com/magnitudedev/magnitude/blob/1c317ad4/inference/engine/executor/src/experts/bank/resize.rs). The implementation here uses HIP host registrations, not Magnitude's Vulkan backend.
