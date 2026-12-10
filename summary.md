# amg — state of the project (summary)

*Updated 2026-12-10, after the dispatch-gap audit (626 dispatches/token
reconciled; attention/MoE/fixed split; ICB regression re-confirmed).
Working notes and phase history live in
[`project-plan.md`](project-plan.md) (§14 is the process log); this file is
the snapshot of what exists today.*

amg is a Metal-native LLM inference runtime for Apple Silicon (M3–M5): C++
core, thin C API (`amg_init/execute/synchronize/free`), one unified-memory
arena, from-scratch GGUF parsing and BPE tokenizer, and hand-written Metal
compute kernels. The engine speaks token ids and logits; tokenization and
sampling live in the CLI.

**Models that run today, end to end, correctness-gated:**

| Model | Role | amg (batch-1) | Local baselines |
|---|---|---|---|
| Qwen3-4B-Instruct-2507 (Q4_K_M) | dev anchor | **94–96 tok/s** plain greedy; spec decode 94.6 (K=3) | MLX 161.2 · llama.cpp 135.0 |
| Qwen3-30B-A3B (Q4_K_M, MoE 128×top-8) | v1 target | **83–92 tok/s** classic path (P3.2 fused + pre-decoded scales; ICB A/B'd: regression, opt-in) | llama.cpp 131.8 (tg128) · 1007 pp128 |
| Qwen3-0.6B (Q4_K_M) | spec-decode draft | runs as second in-process model | — |

## What is built

- **GGUF stack** — parser (v2/v3), hyperparameter extraction, tensor-type
  policy (Q4_K_M / Q8_0 families), lossless weight **repack** to GPU-friendly
  layouts (`q8_0 [d pad16][qs]`, `q4_k [hdr 16B][nib 128B]`,
  `q6_k [hdr 32B][4×48B groups]`), bit-exact verify against the mmap.
  2D and 3D (expert-major `[k, rows, n_expert]`) tensors.
- **Tokenizer** — byte-level BPE from GGUF, verified 31/31 vs `llama-tokenize`.
- **Metal runtime** — one shared-storage arena per model (weights + fp32 KV +
  activations), eager pipeline compilation, single-encoder dispatch batches,
  GPU-side timing. `maxBufferLength` 80.6 GiB: single arena suffices for every
  v1 model config.
- **Decode path (batch-1)** — single-submit: the whole token step encodes onto
  one command buffer, committed once. Queue is built once and patched per
  token (position scalars only). On-GPU KV writes, split attention
  (scores/softmax/av), per-head QK-norm, neox RoPE, rmsnorm, swiglu.
- **GEMV/GEMM kernels** — q4_k / q6_k / q8_0 / f16 / f32 single-stream gemvs
  (64-thread cooperative, dual-accumulator) + M-batched variants
  (`*_m`, M ≤ 8) for speculative-decode verification (float4-dot inner loops,
  ~1.3 TFLOPS fp32 at M=8 on [9728,2560] q4_k).
- **MoE path (P3.1)** — llama.cpp `build_moe_ffn` semantics for qwen3moe:
  F32 router gemv → softmax over all 128 → top-8 → weights renormalized over
  the selection → expert gemvs reading GPU-resident ids (expert slice =
  `base + e*slice_stride + row*row_bytes`), one dispatch for gate+up of all 8
  experts, one for down (q6_k and q4_k variants — half the 30B's down tensors
  are Q4_K under Q4_K_M), weighted combine. No CPU readback of routing;
  the queue stays position-independent.
- **Speculative decoding (P4 mechanism, landed early)** — `amg specc`:
  draft chain proposes K greedy tokens, target verifies all K+1 in **one**
  batched pass, longest-prefix acceptance + correction/bonus token (≥1 token
  per round; the target never runs a separate decode step). KV rollback is a
  position-counter reset. `--check` proves spec output == plain greedy,
  token-exact.
- **CLI** — `probe / info / load / tokenize / chat / bench / fwdcmp /
  fwdcmp-batch / specc`, plus env-gated debug tooling (per-layer GPU timing,
  queue dumps, layer/part bisection, kernel A/B swap, micro-benchmarks).

## Verification discipline (every change is gated)

1. `ctest` — kernel + model unit tests, with **real (NaN-masked) comparisons**
   and per-row lossless-repack memcmp checks.
2. `amg fwdcmp` — GPU vs CPU mirror, per-layer, ≤1e-4 relative (both 4B and
   30B: all layers match).
3. `amg fwdcmp-batch` — batched verify pass vs sequential CPU mirror.
4. `bench/golden_diff.py` — greedy vs `llama-completion --top-k 1`;
   token-exact or ≥8-word prefix. 4B: 5/5. 30B: 4/5 + one documented fp tie
   ("is asking" vs "asked", top-2 gap 0.55; every other step's gap is 7–22).
5. `bench/tokenize_diff.py` — 31/31.

Golden-vs-reference is non-negotiable: it caught the fp16-subnormal decode bug
(P1), the latent Q8_0 kernel bugs, and the MoE renorm bug — none of which any
self-consistent test could see.

## Key findings (measured, recorded so we don't re-derive them)

- **Whole-model megakernels: rejected** — lithos's measurements put barrier
  cost ≈ dispatch cost; our own dispatch-count experiments agree (Metal already
  overlaps dispatches within one encoder at ~96% GPU saturation).
- **Threadgroup-staged x tiles: slower** (78 vs 89 tok/s) — tgmem occupancy
  cost exceeds the x-traffic savings.
- **Repack is lossless** — verified bit-exact raw-vs-repacked dequant.
- **First GPU touch of a fresh arena costs ~12 ms of page faults** —
  single-shot GPU timings are garbage; warm up before measuring anything.
- **Thermal drift is ±5–20%** on the M4 Max — only cool-machine numbers are
  honest, and A/B runs must be back-to-back.
- **Standalone kernel micro-benchmarks lie**: one dispatch per command buffer
  is launch-latency-bound. Honest harness = 48-deep `kernel_run_batch` with
  the GPU-time API.
- **The 30B step is latency-shaped**: attention 4.6 ms + MoE 10.0 ms
  (14.3 ms/token at P3.1) for ~1.7 GB of active traffic — ~7 ms at the 4B's
  250 GB/s. The gap is small-kernel serialization (≈866 dispatches/step at
  ~4–6 μs each) plus expert-gemv rates below the dense gemv's.
- **Spec decode on the dense 4B is break-even** (94.6 vs 94–96): the verify
  batch is compute-bound at M>1 and the 0.6B draft is ~70% genuine bandwidth.
  The spec-decode exit lives on the 30B (better draft:target economics).

## Bug war stories (each was invisible to self-consistent tests)

1. **fp16 subnormal decode** (P1): the scale decoder seeded the normalization
   loop wrong — caught by golden vs llama.cpp.
2. **Q8_0 kernels read x as integers** (latent from P1, caught in P4): a
   `uint4*` reinterpret fed raw float *bits* (~1.06e9 per element) into the
   dot; plus a d-of-block misalignment on odd chunks. Survived because the 4B
   has zero Q8_0 tensors and the unit tests were NaN-vacuous (random d-scalars
   were ~92% NaN/Inf; NaN-vs-NaN passes `err > tol` silently). One-hot probes
   pinned it: got/want = exactly 1065353216 = the bit pattern of 1.0f.
3. **MoE weight renorm** (P3.1): both the CPU mirror and GPU route divided
   already-normalized probs by the raw-exp sum — weights summed to ~0.03
   instead of 1.0. fwdcmp passed (both sides shared the bug); golden failed
   0/5 with a degenerate `\n`-loop. Found by diffing per-tensor dumps from
   `llama-eval-callback`: embedding, attn_norm, ffn_norm and router logits
   all matched; the `ffn_moe_weights` were 5× off.

## Current perf picture (M4 Max, cool machine, batch-1)

- 4B: 94–96 tok/s, ~10.5 ms/token, GPU ~96% busy, ~250 GB/s effective of 546
  peak. P2 exit was 161 (MLX); gap 1.7×, kernel micro-tuning at diminishing
  returns.
- 30B-A3B: 83–92 tok/s / ~11.1 ms/token classic path (2026-12-10 audit,
  quiet machine), target 131.8 / 7.6 ms. Breakdown (dispatch-gap audit,
  project-plan §14): attention ≈ 3.9 ms, MoE FFN ≈ 6.0 ms, fixed
  per-token overhead ≈ 1.3 ms; queue = 626 dispatches/token of which 97
  are tiny rmsnorms. **ICB pre-encoding verdict:
  wash on 4B (89-91 vs 87-90), 1.7–1.9× REGRESSION on 30B (49 vs 84-92
  tok/s; re-confirmed 2026-12-10). The
  classic per-token re-encode path IS the runtime default now;
  ICB is opt-in via `AMG_ICB_QUEUE=1` until the submit/barrier
  overhead is redesigned (first suspect: setBarrier per command).**
  Debug arc root causes (buffer-id collision, ICB ordering race) are
  fixed and documented in AGENTS.md gotchas.
- Spec decode: mechanism done + verified; perf break-even on 4B.

## Repo layout

```
kernels/amg_ops.metal      all compute kernels (repack-aware gemv/gemm, attention, MoE)
src/                      gguf, tokenizer, model graph/repack, metal runtime,
                          forward (queue build/patch, CPU mirror, batched verify), C API
tools/amg/                CLI
tests/                    kernel/model/gguf unit tests
bench/                    golden/tokenize/perf scripts + captured baselines
project-plan.md           full plan, baselines, experiment log (§14)
```
