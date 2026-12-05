# amg — left to do

*Companion to [`summary.md`](summary.md). Ordered by expected impact on the
two exit criteria that matter: 30B-A3B raw ≥ 131.8 tok/s (P3) and ≥ 180
effective tok/s with spec decode (P4). Prefill ≥ 1007 pp128 rides along with
the same work. Phase history and prior measurements: [`project-plan.md`](project-plan.md).*

## P3.2 — close the 30B decode gap (in progress)

Current honest number: **90.9 tok/s / 10.52 ms per token** (post top-k fix).
Target: 131.8 / 7.6 ms. Step shape at that point: attention ~4.3 ms,
MoE ~6.6 ms, ~1.7 GB active traffic (~7 ms at the 4B's 250 GB/s).

Landed (correctness-gated, perf noted):

1. ~~fused per-head qknorm + rope~~ — 14.26 → 14.06 ms (small but free).
2. ~~flash-decode attention~~ — attention part 4.59 → 4.28 ms (the 3 fused
   kernels were cheaper than estimated; dispatch-count math said 1.5–2 ms).
3. ~~parallel router top-k~~ — **the big find**: the one-thread-serial top-k
   cost ~80 µs/call = 3.8 ms/token (second-biggest cost in the step).
   Selection on raw logits (softmax is monotonic; the full-128 sum cancels
   in the renorm) → 6 µs/call → 68.6 → **90.9 tok/s**.
4. ~~qkv fusion + o-acc + combine-acc~~ — landed + gated; **perf delta
   pending** (see measurement incident below).

Pending measurement (blocked on GPU recovery):

- The 2026-12-05 measurement incident: two concurrent 30B processes
  deadlocked the GPU; SIGKILLing them wedged it at 20–80× slowdown
  (selftest canary 3.95 ms vs <0.5 healthy). Every number after that is
  garbage — including an apparent "3.1 tok/s regression" that was the sick
  GPU, not the code. **After reboot: `amg bench --selftest` first (canary),
  then re-bench 4B + 30B for the real fusion numbers.**
- `AMG_GATEUP_RPG` A/B (32- vs 64-thread gateup groups) — never completed;
  the micro-bench for it also needs the rpg arg added to stay honest.

Kernel-rate work after that:

5. **Expert gate/up gemv**: 155–209 GB/s in-queue vs down's 279. Target
   ~230+ → ~1.5 ms/token.
6. **Attention gemv rates** (~114 GB/s average): verify q/o gemv rates with
   the 48-deep harness; the k/v matrices may just want the qkv fusion's
   batching (already landed, pending measurement).
7. **rmsnorm-into-gemv fusion** (pre-pass scale + inline w-multiply):
   ~6 µs × 2 norms × 48 layers ≈ 0.6 ms/token.

Gates after each step: ctest, fwdcmp (4B + 30B), golden (4B 5/5; 30B 4/5 +
the documented Moon tie), then a cool-machine `bench --decode`.
Measurement discipline: **one 30B process at a time; `amg bench --selftest`
as the GPU canary before trusting anything; back-to-back A/B only.**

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
