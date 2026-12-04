# amg — left to do

*Companion to [`summary.md`](summary.md). Ordered by expected impact on the
two exit criteria that matter: 30B-A3B raw ≥ 131.8 tok/s (P3) and ≥ 180
effective tok/s with spec decode (P4). Prefill ≥ 1007 pp128 rides along with
the same work. Phase history and prior measurements: [`project-plan.md`](project-plan.md).*

## P3.2 — close the 30B decode gap (in progress)

Current: 68.6 tok/s / 14.0 ms per token. Target: 131.8 / 7.6 ms.
Step shape: attention 4.6 ms, MoE 10.0 ms, ~1.7 GB active traffic
(~7 ms at the 4B's 250 GB/s). The gap is small-kernel serialization
(~866 dispatches/step at ~4–6 μs each) plus expert-gemv rates.

Fusion program (attention, per layer 14 → 6 dispatches):

1. ~~fused per-head qknorm + rope~~ — **landed** (`amg_qknorm_rope_f32`,
   14.26 → 14.06 ms; small but free).
2. **Flash-decode attention**: fuse scores/softmax/av into one
   per-head kernel (128 threads/head, tiled online softmax over KV,
   accumulate V into registers). Replaces 3 tiny dispatches + intermediate
   scores/denom traffic. Biggest attention win (~1.5–2 ms/token).
3. **qkv gemv fusion**: one kernel, three weight bases (q/k q4_k, v q6_k),
   row-range branch is uniform per threadgroup. Replaces 3 dispatches.
4. **Epilogue fusions**: o-gemm accumulates into x (kills one add);
   MoE combine accumulates into x (kills the other add).

Fusion program (MoE, per layer 6 → 5):

5. Fold the router top-k into the gateup prologue is *not* possible
   (needs all 128 logits) — keep `amg_gemv_f32` + `amg_moe_topk_f32`.

Kernel-rate work:

6. **Expert gate/up gemv**: 155–209 GB/s in-queue (thermal-dependent
   measurements). The shared-x 4-chain variant and the float4-dot variant
   both measured ≈ neutral; next ideas: 4-row groups (more rows in flight
   per group), or process 2 experts' rows per group to reuse x from
   registers. Target ~230+ GB/s → ~1.5 ms/token.
7. **Attention gemv rates** (~114 GB/s average): mostly small matrices
   (k/v are 0.6/0.9 MB); the q/o gemvs (4.7 MB) should run near 200+ —
   verify with the 48-deep batch harness, then decide whether k/v deserve
   the qkv fusion (item 3) rather than tuning.
8. **Router**: 1 MB F32 × 48 layers = 48 MB/token. Now a proper gemv
   (~4 μs/layer). Fine.

Gates after each step: ctest, fwdcmp (4B + 30B), golden (4B 5/5; 30B 4/5 +
the documented Moon tie), then a cool-machine `bench --decode`.
Measurement discipline: back-to-back A/B only; warm up (first GPU touch of
the arena ≈ 12 ms of page faults); never trust single-shot numbers.

Exit: **≥ 131.8 tok/s raw on 30B-A3B** (llama.cpp tg128 baseline), measured
on a cool machine.

## P3.3 — batched prefill (pp ≥ 1007)

Prompt processing is currently sequential single-token forwards (~68 tok/s).
The target needs real GEMM, not M-batched gemv:

- Reuse the `forward_batch` verify machinery (per-position causal windows
  already exist and are CPU-mirror-gated) but with chunk sizes of 64–256.
- At M ≥ 64 the compute is genuinely GEMM-shaped: the fp32 `dot()` kernels
  (~1.1–1.3 TFLOPS) are too slow; need **simdgroup-matrix kernels** (Apple's
  `simdgroup_matrix`/quad-pipeline or TensorOps primitives) with dequant in
  registers. Same kernels then serve P4's MoE verify batch (see below).
- Prefill only needs the last position's logits — skip the lm head for
  all other rows (at M=128 that's ~24 ms of wasted compute on the 30B).

Exit: **≥ 1007 tok/s pp128** on 30B-A3B (llama.cpp pp128 baseline).

## P2 residue — 4B decode gap to MLX

94–96 vs 161 (MLX). ~250 GB/s effective of 546 peak; MLX reaches ~370–400.
Kernel micro-tuning is at diminishing returns. Candidates, in order:

1. **TensorOps spike** (Apple's matmul primitives; may need M>1 framing —
   overlaps with P3.3/P4 kernel work anyway).
2. **llama.cpp-style quad repack** (interleaved rows) for the gemv inner loop.
3. Accept 94–96 on the 4B and spend the effort on the 30B + spec decode
   (recorded as the likely call — the 4B is a dev vehicle, not an exit
   criterion).

## P4 — make speculative decode actually win

Mechanism: done + token-exact gated (`amg specc --check`). Perf: break-even
on the 4B (K=3: 94.6 vs plain 94–96). Levers, in order:

1. **MoE batched verify**: `forward_batch` is dense-only. The 30B spec path
   needs M-batched expert gemms (`amg_moe_gateup_*_m`): router per position,
   per-m expert sets — same dispatch structure, ids per m. Prerequisite for
   any spec measurement on the 30B.
2. **Draft dispatch fusion**: the 0.6B runs 480 tiny dispatches/step at
   ~3.0 ms (its bandwidth floor is ~2.1 ms; ~70% is real work — fusion
   ceiling ~107 tok/s on the 4B, worth it mainly to keep round latency low).
3. **fp16-accum verify gemms** (~2× FMA rate): the verify batch is
   compute-bound at M>1; acceptance tolerances (argmax compare, 1e-3
   mirror gate) don't need fp32 accumulation.
4. **Draft = bigger model?** qwen3-1.7b as draft raises acceptance (0.6B
   accepted 2.2/4 on an easy prompt) but each draft step costs more; measure
   before committing.

Exit: **≥ 180 effective tok/s on 30B-A3B** with draft model, cool machine.

## P5 — marquee: Inkling-2-Mini (26B-A5B, NVFP4)

Per `project-plan.md` §P4-P5. Not started. Needs, roughly in dependency order:

- **Safetensors loader** (HF modelopt format) for NVFP4/MXFP8 weights; GGUF
  used only for tokenizer/metadata/golden.
- **NVFP4/MXFP8 dequant-in-register kernels** (FP4 E2M1 + FP8 E4M3 block
  scales, 16-element blocks; MXFP8 with E8M0 scales).
- **Looped model definition**: static 48-pass layer sequence (unrolled at
  queue-build; pairs with the pre-encoded ICB work below).
- **Custom local-attention family** (log-scaling, QK L2-clip, sconv,
  relation stream, attention-residual blocks) — the bulk of the P5 effort.
- **MTP-head speculative decode** (block_size 8).
- ViT tower: stripped (text-only scope).

## P6 — stretch: Qwen3.6-35B-A3B

Behind P3–P5. Nothing to do yet.

## Infrastructure / hygiene

- **README is stale** ("Status: P0") — refresh status + use examples to match
  the current CLI, and link `summary.md`/`TODO.md`.
- **Pre-encoded indirect command buffers (ICB)**: P0 probed support
  (classic ICBs available; Metal 4 on device). The decode queue is
  build-once/patch-per-token — moving to pre-encoded ICBs is the planned
  endgame for dispatch overhead, most valuable on the 30B where small-kernel
  serialization dominates. Do it after the fusion program, before P5's
  looped models (which amplify the win ~2×).
- **Debug env hooks** (AMG_DEBUG_DUMP/TIME, AMG_DUMP_QUEUE, AMG_BATCH_LAYERS/
  PART, AMG_GEMM_AS_GEMV, AMG_BENCH_GEMM/MOE, AMG_DUMP_TOPK) are undocumented
  — one paragraph in README dev notes would pay for itself.
- **CI**: green on GitHub Actions; keep the gate scripts
  (`golden_diff.py`, `tokenize_diff.py`) runnable there minus the
  model blobs (they're local-only).
- **KV cache is fp32** (P1/P2 decision). fp16 KV would halve KV traffic and
  memory; revisit when attention fusion (item 2) lands and KV reads become
  the visible cost.
- `feed_forward_length` (6144) vs expert FFN (768) naming in the 30B info
  output is confusing — cosmetic, but worth a line in `amg info`.
