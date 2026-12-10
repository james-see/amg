# amg — Apple Silicon Metal LLM Inference Runtime

**Project plan v3 (final) — December 3, 2026**
All owner decisions confirmed interactively; landscape claims research-backed (sources in §13).

## 1. Goal

Build **amg**: a Metal-native LLM inference runtime for Apple Silicon (M3–M5) with a thin C API that matches or beats BaseRT and lithos-metal batch-1 tok/s on target models by eliminating per-operator dispatch overhead, intermediate memory traffic, and CPU–GPU sync costs. The hardware FLOPS/bandwidth ceiling vs NVIDIA is fixed; the software gap is what we close.

**Competitive frame (research-validated):**
- Raw decode on ≥26B MoE at Q4 converges for everyone (~1.0–1.07×; bandwidth-bound). There the goal is **matching**.
- The winnable games: **prefill** on MoE (BaseRT: 1.81× llama.cpp), **small-model decode** (1.35–1.56×; fixed overhead dominates), and **effective tok/s via speculative decoding**.
- Looped models (Inkling) amplify dispatch overhead ~2× per token → amg's fusion/ICB thesis gets double leverage there.

## 2. Constraints

- Metal under macOS only — secure boot + proprietary GPU ISA block bare-metal GPU control.
- Floor: **Metal 4, macOS 26+** (API supports all Apple Silicon M1+; targets are M3–M5; macOS 27 exists since Sept 2026 — feature-gate 27-only APIs at runtime).
- Primary dev/bench machine: **M4 Max, 128GB unified memory, 546 GB/s**.
- **Batch-1 single-stream only** in v1 (no batched serving).
- No hard deadline; phases ordered by value.

## 3. Confirmed decisions

| Area | Decision |
|---|---|
| Language | C++ (metal-cpp / ObjC++ `.mm`); public C API |
| Public API | Thin step engine: `amg_init` / `amg_execute` / `amg_synchronize` (+ `amg_free`). Token IDs in → logits out; one submit + one sync per decode step |
| Tokenizer / sampling | Live in the CLI, **outside** the engine (CPU-side in v1; GPU-fused later only if profiling demands) |
| Weights — Qwen | GGUF in (Q4_K_M, Q8_0 only) → **repack at load** into amg's unified in-memory layout |
| Weights — Inkling | NVFP4/MXFP8 safetensors loader (HF); GGUF used for tokenizer/metadata/golden outputs |
| Command encoding | Pre-encoded command-buffer pool per model shape (prefill-chunk / decode-step / spec-verify), encoded once at init, replayed per step. Classic ICB vs MTL4 allocator path decided at P0 against installed SDK headers |
| Kernel strategy | **Layer-wise fused kernels + ICB replay.** NOT whole-model persistent megakernels (lithos measured in-kernel cross-threadgroup barriers ≈ dispatch-boundary cost; long dispatches starve other GPU clients) |
| Spec decode | Dual drafter interface: (a) external draft model (Qwen3-0.6B/4B → Qwen3-30B-A3B), (b) in-model MTP head (Inkling-2-Mini) |
| Deliverables | Library + CLI: `amg chat` / `amg info` / `amg bench` |
| Success numbers | From published benchmarks + P0-measured baselines on this exact machine |
| Hardware scope | M3–M5; M4 Max primary. M3/M5 figures extrapolated by bandwidth ratio until community hardware is available |

## 4. Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Thin C API — amg_init / amg_execute / amg_synchronize / amg_free
├─────────────────────────────────────────────────────────────┤
│  Pre-encoded command buffers (pool per shape, replayed per step)
│  GPU-resident control state; one submit + one sync per step
├─────────────────────────────────────────────────────────────┤
│  Fused kernels (layer-wise):
│  GEMM(+dequant) │ Attention(+RoPE/mask) │ MoE routing(+top-k)
├─────────────────────────────────────────────────────────────┤
│  Unified memory arena:
│  Weights(repacked) │ KV cache │ Activations │ Constants
├─────────────────────────────────────────────────────────────┤
│  Apple Silicon GPU — M3 / M4 / M5
└─────────────────────────────────────────────────────────────┘
  Spec decode: DRAFT → VERIFY & ACCEPT  (feeds back into the command pipeline)
```

1. **C API** — a step engine. `amg_init` (load, repack, encode once) returns an opaque handle; `amg_execute` submits the pre-encoded buffers for a step (or a draft/verify step); `amg_synchronize` waits and reads logits/accepted tokens. Nothing else in the hot path.
2. **Command encoding** — per-shape pools encoded at init; replayed per step via indirect command buffer with GPU-resident control state (lithos-proven). Design around known ICB limits: capacity fixed at allocation, bindings recorded at encode time (offsets/contents patchable after), compute ICBs are CPU-pre-encoded, each execute is a synchronization boundary (exploit it for ordering).
3. **Unified memory** — one shared-storage MTLBuffer arena, 64KB-aligned regions computed at init from model config + max context: weights (repacked), KV cache, activations (per-layer ping-pong), constants (RoPE tables, masks, softcap/route constants, sampling params). Zero per-step allocation (BaseRT-proven zero-alloc decode loop).
4. **Kernels** — dequant-in-register GEMM (Q4_K_M/Q8_0 + NVFP4/MXFP8), fused GQA attention (+RoPE/mask), fused MoE routing (router softmax → top-8 → grouped expert GEMM). simdgroup-matrix baseline + a TensorOps spike (Apple's stated direction; M4 Max has no neural accelerators, so compare honestly). Multi-token CPU–GPU sync amortization. Chunked prefill with online-softmax (FlashAttention-style).
5. **Spec decode** — verify k+1 candidate tokens in one target pass; acceptance sampling; GPU-resident position/commit/rollback state (lithos-pattern). Two drafter drivers: external small dense model, or the target's own MTP head.

## 5. Model support matrix

### v1 anchor: Qwen3-30B-A3B (MoE)
GGUF Q4_K_M / Q8_0. 48 layers, GQA 32 Q / 4 KV heads, head_dim 128, hidden 2048. MoE: 128 experts, top-8, no shared expert, expert FFN 768. Vocab 151,936. 40,960 native context / 128K with YARN+DCA. Full attention everywhere (all released Qwen3 configs ship `use_sliding_window: false` — loader still honors SWA metadata defensively). QK-Norm, RMSNorm pre-norm, RoPE θ=1M.

### Dev vehicle: Qwen3-4B (dense)
GGUF Q4_K_M / Q8_0. 36 layers, hidden 2560, 32 Q / 8 KV heads, head_dim 128, SwiGLU 9728, tied embeddings, vocab 151,936.

### P5 marquee: Inkling-2-Mini (Thinking Machines, Nov 20 2026, Apache 2.0)
Native NVFP4 + MXFP8 (modelopt), ~20GB checkpoint. Text-only scope (strip the 23-layer ViT tower).
- 24 layers, hidden 2304, vocab 201,024 padded / 200,058 unpadded, 1M context.
- **Looped core**: layers 6–17 run 3× with shared weights (`loop_config`: core_start 6, core_end 18, num_passes 3, `is_varloop: false` — static 48-pass sequence, perfect for one-time ICB encoding). 3.4B single-pass active + ~1.0B/extra pass = **5.4B active**.
- **MoE**: 128 experts, top-8, no shared, expert FFN 1152, `route_scale 8.0`, gate bias on, gate softcap 4.0, up softcap 25.0.
- **Attention**: GQA 24 Q / 8 KV, head_dim 128; 20 local layers (SWA 1024; custom extras: log-scaling, QK L2-clip threshold 22.627 (=16√2), value-norm-no-gamma, short conv k=4, `d_rel 16` / `rel_extent 1024` relation stream, attention-residual blocks every 6 layers) + 4 global layers {5, 11, 17, 23}. Global layers 11 & 17 sit inside the loop → 8 global layer-applications per token.
- **MTP head** (ships in checkpoint): 3-layer drafter (hidden 2304, 24/8 heads, head_dim 128, FFN 9216), `block_size 8`, Markov head (`markov_rank 256`, `rnn_hidden`), conditioned on hidden states at loop depths [5, 23, 41, 48]. DSpark-style — no external draft model needed.
- Final logit softcapping 30.0 (fuse into head kernel).
- Reference implementations for semantics: llama.cpp mainline (ggml-org/Inkling-2-Mini-GGUF), Ollama MLX `nvfp4` tag. Incumbents to beat: Ollama (MLX backend) + llama.cpp GGUF.

### P6 stretch: Qwen3.6-35B-A3B (hybrid MoE)
40 layers = 30 GDN linear-attention + 10 full. Gated attention GQA 16/2, head_dim 256. GDN: 16×128 keys, 32×128 values, causal conv 4, FP32 chunked recurrent state (lithos partitions value columns into registers — prior art published). Partial RoPE 0.25. 256 experts, top-8 + 1 shared, expert FFN 512. Vocab 248,320. Context 262,144. MTP head.

### NVFP4-path bonus: Qwen3.8-27B (dense hybrid)
Same format as lithos' case study (nvidia/Qwen3.8-27B-NVFP4). 64 layers (48 GDN + 16 full, 3:1), gated attention 24/4, head_dim 256, vocab 248,320, 262K context, MTP. Unlocked nearly free once NVFP4 + GDN-class mixers exist.

## 6. Phases & exit criteria

### P0 — Foundation
Repo layout, build system, loaders, arena, device probe, baselines.
- **Repo**: `include/amg/` (amg.h), `src/` (api.cpp, gguf/, safetensors_nvfp4/, arena/, encode/, metal/), `kernels/` (.metal → .metallib), `tools/amg/` (CLI), `bench/`, `tests/`.
- **Build**: CMake ≥ 3.28 + metal-cpp; `.metal` compiled via `xcrun metal` at build time, `.metallib` embedded as a binary blob (no runtime shader compilation); ctest; C ABI export macros.
- **GGUF parser**: from-scratch, mmap: header/v1–v3, tensor inventory, metadata dump. Accepts Q4_K_M and Q8_0 tensors only; anything else fails loudly.
- **NVFP4/MXFP8 safetensors loader**: modelopt layout (FP4 E2M1 + FP8 E4M3 block scales, 16-element blocks; MXFP8 with E8M0 scales).
- **Arena**: one shared-storage MTLBuffer; region table from model config + max context; 64KB-aligned regions; debug dump of the full memory map.
- **Device probe**: GPU family (Apple 9/10/11 → M3/M4/M5), macOS version, Metal 4 feature detection.
- **ICB decision**: verify classic `MTLIndirectCommandBuffer` in installed SDK headers; decide classic ICB vs MTL4 allocator-based pre-encoding.
- **Baselines (this exact machine)**: pinned llama.cpp (Metal), MLX, and Ollama `inkling-2-mini:26b-a5b-nvfp4` (MLX backend); fixed prompt set + generation lengths; JSON output; comparison-table script. **Before writing any kernel.**
- Study lithos-metal source (Apache 2.0) for measured recipes: barrier-cost probes, mixer decomposition, ICB usage, KV layouts.
- **Exit**: `amg info` prints tensor + arena map; `amg bench --selftest` round-trips command encoding; baselines recorded.

### P1 — Dense end-to-end (Milestone 1)
Qwen3-4B Q4_K_M + Q8_0, prefill + decode with straightforward kernels (dequant GEMM, GQA attention, RMSNorm, SwiGLU, softmax), greedy sampling, `amg chat` CLI. Correctness cross-checked against llama.cpp output on identical prompts.
**Exit**: verified generation + honest tok/s table vs llama.cpp.

### P2 — Kernel performance
Tiled dequant GEMM with simdgroup matrix ops (+ TensorOps spike: adopt only if faster on M4 Max), fused attention (+RoPE/mask), repack/swizzle tuning, pre-encoded buffers, multi-token sync amortization, chunked prefill with online softmax.
**Exit**: ≥ 161 tok/s raw decode on Qwen3-4B Q4_K_M (measured local MLX bar — see §7).

### P3 — MoE
Fused router softmax → top-8 → grouped expert GEMM. Qwen3-30B-A3B Q4_K_M (+Q8_0).
**Exit**: ≥ 131.8 tok/s raw decode (measured local llama.cpp, this machine) + prefill ≥ 1,007 tok/s (measured local llama.cpp pp128).

### P4 — Layer-wise fusion + ICB + speculative decoding
Per-layer fused mixer/MLP kernels stitched by pre-encoded ICB with GPU-resident control state. Both drafter interfaces: external draft model (Qwen3-0.6B/4B for 30B-A3B) and MTP-head driver (ready for P5). Acceptance sampling, batched verify, GPU-resident commit/rollback.
**Exit**: ≥ 180 effective tok/s on Qwen3-30B-A3B Q4_K_M with draft model.

### P5 — Inkling-2-Mini (marquee)
NVFP4/MXFP8 dequant-in-register kernels; looped model definition (static 48-pass sequence, unrolled in ICB); custom local-attention family (log-scaling, QK L2-clip, sconv, relation stream, attention-residual blocks); MTP-head speculative decode (block_size 8); ViT stripped; tokenizer from GGUF.
**Exit**: beat Ollama-MLX `nvfp4` and llama.cpp GGUF on this machine at 32k/128k context.

### P6 — (stretch) Qwen3.6-35B-A3B
GDN recurrent-state kernels + gated attention head_dim 256 + 256-expert routing + shared expert. Cheaper after P5's custom-mixer skills.

### P7 — Bench & harden
Full suite (context lengths × quants × models), docs, API freeze, release v1.

## 7. Performance targets (M4 Max 128GB, batch-1)

Published baselines (vllm-mlx paper, arXiv 2601.19139; Q4_K_M / MLX 4-bit):

| Model | llama.cpp | MLX | vllm-metal | **amg target (raw)** |
|---|---|---|---|---|
| Qwen3-4B | 118.2 | 128.9 | 137.3 | **≥ 140** |
| Qwen3-8B | 76.9 | 79.9 | 87.1 | **≥ 90** |
| Qwen3-30B-A3B | 89.9 | 107.4 | 110.3 | **≥ 131.8 raw / ~160 stretch / 220–280 w/ spec decode** (local bar: 131.8) |

- Prefill: **≥ 1.5× measured llama.cpp** on 30B-A3B (BaseRT demonstrated 1.81× on M4 Pro).
- Q8_0: measured at P0 (fewer published numbers).
- Inkling-2-Mini: measure Ollama-MLX at P0. Derived roofline ≈ 150–175 raw (≈3.1GB/token weight traffic), realistic raw ~70–100, MTP-boosted effective **150–250** (estimates — measure before promising).
- 30B-A3B Q4 roofline ≈ 260–270 tok/s theoretical (546 GB/s ÷ ~1.9GB/token); 110 = ~41% of ceiling.
- BaseRT reference (M4 Pro, self-reported): 0.6B Q4 464.5 (1.56× llama.cpp), 30B-A3B Q4 84.1 (1.04×), MoE prefill 738 vs 407 (1.81×).

### Measured on this machine (M4 Max 128GB, macOS 27.2.1, 2026-12-03) — artifacts in bench/results/

Batch-1, 128-token decode + ~128-token prefill, temp 0. Ollama numbers: 1
discarded warm-up run + 5 recorded runs with unique-prefix prompts (defeats
prefix caching), mean ± stddev. llama.cpp: llama-bench, 3 reps. MLX:
mlx_lm.benchmark, 3 trials.

| Model | Quant | Engine | pp | tg | artifact |
|---|---|---|---|---|---|
| Qwen3-4B | Q4_K_M | llama.cpp 1.1.0 (b12774, Metal, repack) | 1,519.6 (pp128) | **135.0** | llamacpp_qwen3-4b_q4km.json |
| Qwen3-4B | Q4_K_M | Ollama (llama.cpp) | 1,527.0 ± 4.1 | **133.6 ± 0.4** | ollama_qwen3_4b-instruct.json |
| Qwen3-4B | 4-bit | MLX (mlx_lm.benchmark) | 1,393.7 | **161.2** | mlxlm_qwen3-4b_4bit.txt |
| **Qwen3-30B-A3B** | Q4_K_M | llama.cpp 1.1.0 (anchor, 5 reps) | **1,006.9 ± 38** | **131.8 ± 1.3** | llamacpp_qwen3-30b-a3b_q4km.json |
| **Qwen3-30B-A3B** | Q4_K_M | Ollama (llama.cpp, same GGUF, 5 runs) | **1,115.2 ± 3.6** | **128.0 ± 0.2** | ollama_qwen3-30b-a3b-local.json |
| Qwen3.6-35B-A3B | Q4_K_M | Ollama (llama.cpp) | 881.3 ± 5.2 | **106.0 ± 0.2** | ollama_qwen3.6_35b-a3b.json |
| Qwen3.6-35B-A3B | MLX 4-bit | Ollama (MLX backend) | 839.5 ± 240 (noisy) | **110.9 ± 0.2** | ollama_qwen3.6_35b-mlx.json |
| Qwen3.8-27B | MLX | Ollama (MLX backend) | 257.7 ± 28.6 | **49.9 ± 6.4** ⚠ | ollama_qwen3.8_27b-mlx.json |
| **Inkling-2-Mini** | **NVFP4** | **Ollama (MLX backend)** | **584.3 ± 2.9** | **69.7 ± 6.8** (60–78, bimodal) | ollama_inkling-2-mini_26b-a5b-nvfp4.json |

**Consequences for the plan's targets:**
- P2 exit on the 4B dev vehicle: **≥161 tok/s** (local MLX wins decode; llama.cpp wins prefill 1,519.6 vs 1,393.7 — amg should take both).
- Ollama's steady-state prefill on the 4B (1,527.0) matches llama-bench (1,519.6) — server overhead is negligible; kernels are what matter.
- Inkling's incumbent runs at **~69.7 tok/s steady-state (~40% of its ~150–175 roofline)**, and its first-token-after-load is much worse (cold MLX compile + cold weights: single-shot first runs measured 18–40 tok/s). P5 remains the highest-leverage phase: ~2–2.5× headroom on raw decode plus the MTP head on top. amg should also win cold-start, which incumbents handle poorly.
- Qwen3.8-27B MLX decode declines monotonically within a 5-run set (61→45 tok/s) — thermal/power behavior to watch in our own benches.
- Published-paper numbers (vllm-mlx Jan 2026) understate current llama.cpp (135.0 vs 118.2 measured) — always re-measure locally; the repo's bench/ artifacts are the source of truth.
- Qwen3.6-35B GGUF blob cannot be parsed by homebrew llama.cpp 12774 (`rope.dimension_sections` 3 vs 4, fork variant) — noted for amg's parser: never hardcode metadata array lengths.
- (Qwen3-30B-A3B anchor measured: llama.cpp 131.8 ± 1.3 tok/s tg128 — the published best of 110.3 was stale by +20%; published 4B numbers were stale by +14–19%. Re-measure, always.)

## 8. Memory budget (M4 Max 128GB)

| Region | Qwen3-30B-A3B Q4_K_M | Q8_0 |
|---|---|---|
| Weights | ~18.6GB | ~32.7GB |
| KV @128k fp16 / Q8-KV | ~12.6GB / ~6.3GB | same |
| Draft model (4B Q8 / 0.6B) | ~4.3GB / ~0.65GB | same |

Inkling-2-Mini: ~20GB weights; global-KV ≈ 32KB/token (8 global layer-applications × 8 KV heads × 128 × 2 × 2B) → ~4GB @128k, ~32GB @1M; local SWA ring buffers ~4MB/layer-application fixed (~160MB). **1M context is feasible on 128GB.** (Per-pass KV for looped global layers is inferred from virtual-depth numbering — verify against llama.cpp's implementation at P5 start.)

## 9. Competitive landscape

- **BaseRT** (Base Compute, June 2026; arXiv 2607.00501; closed engine, Apache-2.0 CLI): C++ direct-Metal, `.base` format, zero-alloc decode loop, per-quant fused GEMV/GEMM with dequant in inner loop, multi-token sync amortization. Highest reported Apple decode throughput. Numbers self-reported; no independent reproduction.
- **lithos-metal** (LithosAI, Oct 2026, Apache 2.0 — closest prior art, readable): task-compiled layer-wise megakernels, pre-encoded ICB + GPU-resident state, DSpark spec decode (5-layer block drafter + Markov head, 7 proposals), TensorOps inline on M5. ~168 tok/s Qwen3.8-27B-NVFP4 @128 ctx on 40-core M5 Max (target-compute projection, not end-to-end).
- **Incumbents to benchmark**: llama.cpp Metal, MLX / vllm-mlx, Ollama (both backends), BaseRT (binary).
- Key prior-art findings we adopt: layer-wise fusion (their barrier measurements), ICB replay, zero-allocation decode, sync amortization, FP32 recurrent-state register partitioning (GDN), block-drafter spec decode.

## 10. Platform facts (Metal 4 / ICB)

- **"XPU" does not exist** as Apple terminology — strike it. Real Metal 4: `MTL4CommandQueue`/`MTL4CommandBuffer` (parallel multi-threaded encoding, decoupled commit), `MTL4CommandAllocator`, unified compute encoder with stage-filtered barriers, argument tables + residency sets, `MTL4Compiler` / offline archives.
- **TensorOps** (Metal Performance Primitives in MSL): `matmul2d`, cooperative tensors (26.3+ can feed matmul without threadgroup round-trip); 4/8-bit int tensors (26.4); **macOS 27** adds FP8 E4M3, 2-bit int, MX E8M0 block-scale tensors. Apple guidance: move custom SIMD-group-matrix kernels to TensorOps — evaluate, don't assume.
- **Neural accelerators (matrix units): M5/A19 only**; mainly prefill (compute-bound); decode stays bandwidth-bound (M5 decode +25% vs M4 is mostly bandwidth). No NAs on M4 Max.
- M3+ (Apple GPU family 9): dynamic on-chip memory (register file as cache; occupancy auto-adjusts).
- **ICBs: alive, not deprecated, not replaced** on macOS 26/27; no MTL4-prefixed ICB type appears in WWDC25/26 transcripts — re-verify in installed headers at P0.

## 11. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Inkling custom local-attention (no lithos prior art) | llama.cpp mainline has the arch merged — semantic reference; GDN-class effort budgeted at P5 |
| NVFP4/MXFP8 loader correctness (modelopt details) | Golden-test vs llama.cpp/Ollama outputs; GGUF tokenizer/metadata cross-check |
| MTP acceptance-rate tuning | Treat acceptance as a measured quantity from P5 day 1; fall back to raw decode path |
| K-quant dequant cost in fused kernels | Repack-at-load normalizes Q4_K_M into one kernel-friendly layout |
| Whole-model megakernel temptation | Rejected on lithos' published barrier measurements — layer-wise fusion only |
| macOS 26 vs 27 feature drift | Runtime feature gates; floor locked at macOS 26 |
| Competitor numbers self-reported | Re-measure every baseline on this machine at P0 |
| Single dev machine (M4 Max) | Bandwidth-ratio extrapolation for M3/M5 flagged as such; community hardware later |
| Looped-model runtimes immature (vendor's own admission) | Opportunity: be the fastest Inkling path on Apple Silicon |

## 12. Repository conventions

- Not yet a git repo — initialize at P0 start.
- Keep `project-plan.md` in the repo as the living plan; update at each phase exit.
- Benchmarks: every perf claim cites a JSON bench artifact produced on this machine.

## 13. Sources

- BaseRT: arXiv 2607.00501 · github.com/basecompute/baseRT · HF blog "basert-release"
- vllm-mlx (M4 Max tables): arXiv 2601.19139
- lithos-metal: github.com/lithos-ai/lithos-metal · lithosai.com/blog/lithos-metal · Mirage Persistent Kernel arXiv 2512.22219 · DSpark arXiv 2607.05147
- Metal 4 / M5: WWDC25 sessions 205/254/262, WWDC26 session 330, tech talks 111375 (M3) / 111432 (M5 ML), machinelearning.apple.com "Exploring LLMs + MLX on M5", support.apple.com/en-us/102894
- Qwen: Qwen3 tech report arXiv 2505.09388 · HF configs (Qwen3-4B/8B/30B-A3B, Qwen3.8-27B, Qwen3.6-35B-A3B) · github.com/QwenLM/Qwen3.8
- Inkling-2-Mini: thinkingmachines.ai/model-card/inkling-2-mini · HF thinkingmachines/Inkling-2-Mini (config.json) · ollama.com/library/inkling-2-mini · ggml-org/Inkling-2-Mini-GGUF

## 14. Process

- **Status** (updated 2026-12-04, P4 mechanism done, perf break-even on 4B): Speculative decoding is **complete and correctness-gated**: `amg specc <target> <draft>` (qwen3-0.6b Q4_K_M draft), K greedy proposals → one M=K+1 batched verify pass → longest-prefix acceptance + correction/bonus token (≥1 token/round, target never runs a separate decode step); KV rollback = position-counter reset only. `--check` proves spec == plain greedy token-exact. **Latent Q8_0 kernel bugs found & fixed** (born P1, never caught before because the 4B has zero Q8_0 tensors and the unit tests were NaN-vacuous — random d-scalars were ~92% NaN/Inf-contaminated, and NaN-vs-NaN passes `err > tol` silently): (1) gemv/gemm_q8_0 read x through `uint4*` — the raw float BITS as integers (one-hot probes pinned it: got/want = 1065353216 = bits of 1.0f); (2) d-of-block at byte `c` instead of `2*(c/2)` (odd chunks misaligned by one byte). Tests now mask exp-31 patterns from d fields (every comparison real) + a lossless-repack memcmp per row. **Perf lessons (measured, warm)**: first GPU touch of the arena ≈ 12ms of page faults (single-shot GPU numbers are garbage — warm up); verify is compute-bound at M>1 (M=1 11.5ms / M=3 17.6 / M=5 25.3 vs plain 9.45); gemm_m inner loops vectorized to float4 dots (1.34 TFLOPS @M=8 on [9728,2560]); draft 0.6B = 3.0ms/step, pure dispatch latency (480 tiny kernels). **Spec on 4B (counting prompt, warm)**: K=1 78.6 / K=2 90.4 / K=3 94.6 / K=4 86.5 tok/s (acc 0.60/1.37/2.20/2.67) vs plain 94-96 — **break-even**; the dense 4B is bandwidth-cheap so verify compute eats the gains. Path to real wins, in order: (1) draft dispatch fusion (fuse the 0.6B's per-layer 17 dispatches into 2-3 → draft ~1ms/step → projected ~126 tok/s at K=2 on 4B), (2) fp16-accum verify gemms (2× FMA rate), (3) the real exit target remains the 30B-A3B via P3 (MoE) — spec economics are better there (draft 3ms vs target 7.6ms) but still needs the gemm throughput work to beat 131.8. Previous P2 state: 94-96 tok/s cool-machine, ~250 GB/s effective, remaining candidates TensorOps spike / quad repack / accept-and-move-to-P3.
- Phase exit reviews happen against the exit criteria in §6; `project-plan.md` (this file) is updated at each phase exit.

### P0 probe findings (M4 Max 128GB, macOS 27.2.1, measured 2026-12-03)

- Classic indirect command buffers: **supported** (selector present on device) — P4 pre-encoding path confirmed viable.
- Metal 4: **available** on this device (entry point `newMTL4CommandQueue`; there is no separate MTL4Device type — MTL4 objects come from the classic `id<MTLDevice>`).
- `maxBufferLength`: **80.6 GiB** — a *single* shared-storage MTLBuffer arena suffices for every v1 model config (even 30B-A3B Q8_0 + 128k fp16 KV + draft ≈ 50GB). The multi-buffer-arena P1 risk is retired.
- GPU family: M4 Max reports **Apple9** — family 9 covers both M3- and M4-generation GPUs; Apple11 is the M5-class family. Feature gates must use family values, not chip-name assumptions.


### P3.2 item 8 ICB debugging arc (2026-12-08, machine rebooted mid-arc)

Item 8 (ICB pre-encoding) is implemented but **blocked at gating by a
zero-write regression in the full-model decode queue**. Arc of the day:

- Green baseline 8180250 re-verified after the reboot: build, test_metal,
  test_kernels, chat ("Hello! 😊", ~99 tok/s), fwdcmp-full 30B all layers
  match CPU. The regression lives in HEAD 3c837f4 + the uncommitted
  pos-block edits, not in any earlier commit.
- Symptom: every decode step's final rmsnorm reads zeros (`f norm=0`) on
  both the ICB path and the classic-queue path; the CPU prefill pass is
  correct; the queue dump shows correct kernels, buffers, offsets, args,
  grids (P 0..469 verified by hand, incl. final gemv rows=151936).
- Exonerated in isolation, in tests (test_metal/test_kernels all green):
  3 GiB arena offsets on ICB and classic paths; multi-arg pool slots;
  two-command ordering; constant-arg frozen / device-ptr live patching;
  residency sets (pipelines + pool + all arena buffers);
  AMG_CLASSIC_PIPELINE A/B (classic pipeline creation); exact-d0 arena
  replica (3.6 GiB buffer, model offsets, grid 128 — worst err 0.0 both
  paths); the three reworked kernels vs CPU mirror at real signatures.
- Reverted to green kernel signatures (kv_write/qknorm_rope/flash with
  inline pos args + notes) and the green batch-gemm name — behavior
  unchanged (still garbage). CMAKE_BUILD_TYPE Release vs RelWithDebInfo:
  no effect. Pure 3c837f4 HEAD: often SIGSEGV (rc 139) in classic chat;
  the A/B-edited tree runs to completion but prints garbage tokens.
- Remaining unexplained delta vs green is therefore limited to the ICB
  plumbing in forward_once (encode/patch region) plus metal.mm's MTL4
  pipeline path + status checks — all reviewed, none found guilty.
- Working hypothesis for next session: the zero-writes are an interaction
  the standalone probes don't reproduce — most likely candidate is the
  huge arena region-set (green control exercises the same one and
  passes) vs the ICB/pos-block buffer addition changing the residency
  or binding order; OR the segfault-vs-garbage split is the clue: the
  committed misbindings crash, the corrected bindings pass through a
  silent lossy path. Candidate probe: capture an `amg fwdcmp` layer-0
  GPU trace (xcode metal capture) or add per-dispatch status/gpu-time
  logging to localize the first dispatch that stops writing.
- Next-session leads resolved (2026-12-08, same arc):
  - Toolchain flags: EXONERATED — metallib build.make rules (metal -Wall,
    metallib link) byte-identical to green after path normalization;
    CMakeLists.txt and scripts/embed_metallib.cmake identical too.
  - arena_set_regions: EXONERATED — regions are dump-only metadata
    (stored, never consumed by dispatch paths); kArenaBufferId
    registration identical to green; kernel_run_1d byte-identical to
    green, kernel_run_batch differs only by the MTLCommandBufferStatus
    check.
  - ICB path: EXONERATED for the zero-write — AMG_CLASSIC_QUEUE=1 shows
    the identical zero-write on the same dispatch.
  - MTL4 pipeline creation: EXONERATED for the zero-write —
    AMG_CLASSIC_PIPELINE=1 + AMG_CLASSIC_QUEUE=1 runs (no crash, real
    GPU time 0.373 ms) and the output is still zeros. MTL4 only
    explains the unrelated SEGV (crash with ICB + classic pipelines).
- Localized: the zero-write reproduces on a SINGLE 3-buffer rmsnorm
  dispatch (AMG_DISPATCH_FROM/TO hook, added to kernel_run_batch) with
  args verified byte-correct in the ICB pool dump, grid=128/group=128,
  arena-scale offsets — the byte-identical dispatch passes in
  test_metal's arena replica (3.6 GiB offsets, kernel_run_batch, same
  metallib, MTL4 pipelines). Failing surface is therefore process
  context, not queue construction: candidates ranked (1) fwdcmp's
  create-order (metallib_load THEN arena_create; test_metal does the
  reverse), (2) 12.2 GiB arena vs the probe's 3.6 GiB, (3) pipeline
  map built for all 27 kernels in one process. Next move: mirror
  test_metal's exact init order in a new probe, then size/order
  bisection between the two.
- Tree state: kernels and queue pushes restored to the coherent
  pos-block form (test_kernels + test_metal all green, chat still
  deterministic garbage); metal.mm has AMG_CLASSIC_PIPELINE hook +
  status checks; test_metal has the passing arena-replica probe
  (TODO.md item 8 and summary.md were updated with the 2026-12-08
  status in the same commit as this arc — item 8 reads "tests green,
  app blocked at a zero-write that is process-context, not code").

### P3.2 dispatch-gap audit (2026-12-10, quiet machine, canary 3.36 ms)

Method notes first (lessons):
- `AMG_DEBUG_TIME` prints only in snap mode (fwdcmp debug flushes) — the
  bench decode path prints no per-phase lines without it. The "48 flushes
  ≈ 0.94–1.0 ms" figure is **snap-mode-only** (48 forced syncs) — diagnostic
  for per-flush deltas, NOT ground truth for the real queue.
- `AMG_DUMP_QUEUE` with `--tokens N` dumps every forward's queue: the
  bench prefill is 9 sequential single-token forwards (P3.3 limit) and
  decode runs N+1 steps (tail token incl.), so `--tokens 1` = 11 identical
  M=1 queues (naive grep gives 11× one token's counts: 1067 rmsnorm =
  11×97). Split on `^P   0 ` (queue index reset) to isolate one queue.
- Reconciled exact decode queue = 626 dispatches/token; every kernel
  count derivable from the layer template (24 layers qkv-fused, 24
  fallback to 3×gemv; down split q6k/q4k across halves).
Results:
- 626/token total; rmsnorm 97 (48+48+1) = 15.5% of dispatches, all tiny
  (grid 128). Attention GPU ≈ 3.9 ms, MoE FFN ≈ 6.0 ms, fixed per-token
  overhead ≈ 1.3 ms (from AMG_BATCH_PART 1/2 bisection sum-vs-full).
- ICB re-confirmed same day: classic 83-92 tok/s vs AMG_ICB_QUEUE=1
  48.7-48.9 (1.8× regression consistent with the 2026-12-08 verdict).
- Lever ranking for the 2.3 ms gap to 131.8: MoE FFN > norm-fusion
  (item 9, cuts ~94 of 97 small dispatches) > further attention work.
