# amg — left to do

*Companion to [`summary.md`](summary.md). Ordered by expected impact on the
two exit criteria that matter: 30B-A3B raw ≥ 131.8 tok/s (P3) and ≥ 180
effective tok/s with spec decode (P4). Prefill ≥ 1007 pp128 rides along with
the same work. Phase history and prior measurements: [`project-plan.md`](project-plan.md).*

## P3.2 — close the 30B decode gap (in progress)

Current honest number: **~100 tok/s / 9.9 ms per token** (quiet machine,
stable across 3 runs). Target: 131.8 / 7.6 ms. Remaining gap: **2.3 ms**.
Step shape: attention ~4.2 ms, MoE ~6.3 ms (parts overlap the full slightly).

Landed (all correctness-gated: ctest, fwdcmp both models, goldens):

1. qknorm+rope fusion (14.26 → 14.06 ms, free).
2. Flash-decode attention (scores/softmax/av in one dispatch; attention
   part 4.59 → 4.28 ms).
3. **Parallel router top-k** — the one-thread-serial version cost
   ~80 µs/call = 3.8 ms/token. Raw-logit selection (softmax monotonic,
   the full-128 sum cancels) → 6 µs/call → 68.6 → 90.9 tok/s.
4. qkv fusion + o-acc + combine-acc epilogues.
5. Swiglu fused into the gateup epilogue.
6. **Pre-decoded q4_k scales (pre12)**: the scale decode (2×h2f + 2× 6-bit
   extract per 16B chunk) was THE bottleneck — probe ladder: contig+hdr
   ~250 vs no-hdr ~460 GB/s. Layout: 16 fp32 products/block, +33% bytes,
   ~494 vs 348 GB/s on a 56MB working set → **90.9 → 98.8 tok/s**.
7. Pre-decoded q6_k scales (pre14): probe said 423 → 607 GB/s, but at
   model scale the +14% bytes offset the rate win — **neutral on the 30B,
   ~3% regression on the q6_k-heavy 4B**. Kept for uniformity; the
   repack-lever well is now DRY (both quant types decode-free).

Remaining levers for the last 2.3 ms (in expected-value order):

8. **ICB pre-encoding — VERDICT (2026-12-08 A/B, quiet machine): wash
   on 4B (89-91 vs 87-90 tok/s), 1.7x REGRESSION on 30B (49 vs 84-88
   tok/s; GPU 19-20 vs 12.5 ms/token at >97% GPU busy). The
   "~500 × 2 µs launch overhead" hypothesis is falsified — the ICB
   path costs MORE GPU+wall time than per-token re-encode. First
   suspects: (a) `[cmd setBarrier]` on every command after the first
   serializes what the classic path pipelines; (b) residency-set
   pinning of the 3 GiB arena (requestResidency per frame); (c) ICB
   command overhead itself on the 30B dispatch count. Next probe if
   revisited: relax barriers to only true data dependencies
   (kv_write -> flash and the layer boundaries), keep everything else
   concurrent. Until the barrier design is revisited the runtime
   default IS the classic path (2026-12-08 flip; ICB opt-in via
   `AMG_ICB_QUEUE=1`).
   **Status: implemented + A/B'd (2026-12-08); perf verdict above.
   Runtime: classic default, ICB opt-in via `AMG_ICB_QUEUE=1`.** Platform recipe (macOS 26 / AGX
   G16X, all three parts required):
   (a) pipelines via `[device newCompilerWithDescriptor:]` with
   `supportIndirectCommandBuffers` enabled — classic
   `newComputePipelineStateWithFunction:` pipelines crash classic ICBs;
   (b) every bound buffer **and the args pool** in an `MTLResidencySet`
   (`[cb useResidencySet:]`) — otherwise commands complete with zero
   writes (Icb-only: required for ICB execution on this driver; the
   2026-12-08 arc additionally found a zero-write on the classic batch
   path with no residency set involved, so (b) is not the whole
   zero-write story — see project-plan.md §14);
   (c) **classic ICBs copy `constant`-address-space args at encode time
   (frozen)** — per-token position state must travel through a live
   device-space block: a 16B arena buffer `[n_pos, pos, posf]` patched
   with memcpys before each `icb_execute`, bound as an extra buffer on
   the three position-carrying kernels (`amg_qknorm_rope_f32`,
   `amg_kv_write_f32`, `amg_attn_flash_f32`). All other args are static
   and freeze harmlessly. A/B now via `AMG_ICB_QUEUE=1` (opt-in).
   **RESOLVED 2026-12-08 (commit `metal: fix two dispatch-correctness
   bugs behind the zero-write flap`): TWO bugs, not process context.**
   1. Buffer-id collision: `next_buffer_id` started at 1, the same id
      the arena is registered under (`kArenaBufferId`); the 16B
      `pos_block` clobbered the arena binding — every `aid` bind hit a
      16-byte buffer (h=0 or NaN, run-dependent). Fix: allocator starts
      at 2 + explicit collision check.
   2. ICB ordering race: `concurrentDispatchThreads` lets adjacent ICB
      commands overlap; kv_write -> flash raced, flapping layer-0
      attention nondeterministically (attn varied 11–19 while q/k were
      byte-stable). Fix: `[cmd setBarrier]` before every dispatch
      except the first.
   Gates after both fixes: test_metal/test_kernels green; fwdcmp
   ALL FOUR combos (4B/30B × ICB/classic) all layers match (6/6 stable
   consecutive 4B ICB runs); chat coherent ("Paris"; first token
   correct); golden_diff 5/5; tokenize 31/31. Details in AGENTS.md
   gotchas (id collision, ICB barrier, flapping-gate triage).
   Remaining diagnostics kept for future bisects: `AMG_SPLIT_BATCH`,
   `AMG_REPLICA_ALLPS/BIG`, `AMG_ARENA_FIRST`, `AMG_EARLY_BATCH{,2,3}`,
   FLUSH0 grid/grp dump.
   - Pre-existing (stash-baselined, NOT this arc's regressions), for the
     next session: 30B `fwdcmp-batch` fails "missing tensor in layer 0"
     (batch path lacks MoE tensor routing); 4B `fwdcmp-batch` NaNs
     argmax 5/5 positions ("rel err 0, argmax MISMATCH (0 vs ...)").
     Both fail identically pre- and post-fix.
   - After the zero-write flips, continue with the original gate list:
     1. `amg fwdcmp` 4B, then 30B (per-layer ≤1e-4, both paths).
        **DONE.** (Goldens also done: 4B 5/5.)
     2. Goldens: 4B 5/5, 30B 4/5 + documented tie. **DONE (4B 5/5).**
     3. A/B bench ICB vs classic (`AMG_CLASSIC_QUEUE=1`) on 4B + 30B.
        **DONE 2026-12-08 ~18:17, quiet machine (load 3-4, canary
        ~4.0 ms). RESULT: ICB is a wash on 4B and a 1.7x REGRESSION
        on 30B - the P3.2 ICB lever is a net loss in decode wall
        time, revisit design before any "ICB pending A/B" claim.**
        - 4B (10.87 ms/token GPU, GPU busy 97%):
          ICB 89.2/89.0/91.4 vs classic 90.2/87.6/90.0 tok/s - equal.
        - 30B wall tok/s: ICB 48.0/45.5/48.4/51.0/51.1/48.7/49.4
          (GPU 20.48/19.28 ms/token, 98% busy) vs classic
          77.7/87.6/77.6/89.0/85.0/84.9 (GPU 12.45 ms/token, 97%).
          ICB ~49 tok/s vs classic ~84-88: 1.7x slower on wall AND
          gpu-time (19-20 vs 12.5 ms/token).
        - Machine-noise episode (16:52-18:00): load ~60-80 w/ 76% idle
          CPU, fork storm from sync daemons; 4B decode flapped
          24.2→4.6→11.6→12.8 tok/s. All benches above re-ran after
          load settled <5. Post-CI-fix gates (qualifier change):
          fwdcmp 4B ICB+classic + 30B all layers match; CI green
          first time since Dec 5 (`ac7508e`; CI lessons in AGENTS.md
          "Commit hygiene": Paravirtual pre-Apple9 runner, capability-
          gate all probes).
     4. Commit everything (metal.hpp/.mm, forward.hpp/.cpp,
        amg_ops.metal, tests) with this recipe in the commit message.
        **DONE** (dispatch fixes; recipe in AGENTS.md gotchas).
   - Note: `tests/test_kernels.cpp` now has PHASE/run flush diagnostics
     (added to trace the stall); keep or trim as preferred.
9. **rmsnorm-into-gemv fusion** (pre-pass scale + inline w-multiply):
   97 rmsnorm dispatches/token (48 attn_norm + 48 ffn_norm + 1 out_norm,
   15.5% of 626 dispatches/token, 30B audit 2026-12-10). Each is tiny
   (grid 128, n = hidden: 2048 on 30B, 2560 on 4B, 1024 on 0.6B): cost
   is launch+latency, not bandwidth. Replacing h-materializing rmsnorm
   with `amg_rms_inv` (writes 1 float) + nw/inv arg folding in the
   consumer gemvs removes 96 of the 97 (all per-layer norms die;
   out_norm feeds the head gemv — fold nw/inv there too and the last
   one dies, 97→0). Bounded by the flush-gap audit below.
10. **Dispatch-gap audit — DONE (2026-12-10, 30B-A3B, quiet machine,
    canary 3.36 ms)**: exact decode queue = **626 dispatches/token**
    (AMG_DUMP_QUEUE, reconciled exactly: 97 rmsnorm + 72 gemv_q4_k_pre
    [24 fallback layers × 3 q/k/v] + 24 gemv_qkv_pre + 48×6 attention
    [qknorm_rope/kv_write/flash/o_acc/router/topk] + 48 gateup + 48
    down [24 q6k + 24 q4k] + 48 combine + 1 lm head). Split verified in
    the dump itself: PART=1 queue = 338 dispatches, PART=2 = 290 (sum
    628 = 626 + head-norm/head-gemv appearing in both).
    Part bisection
    (AMG_BATCH_PART, median of 3, 16-token runs): attention-only
    5.15 ms/token, ffn-only 7.29 — the two sum to 12.44 vs 11.14 full,
    i.e. the parts share ~1.3 ms/token of fixed per-token cost
    (embedding + patch + submit latency), so attention GPU ≈ 3.9 ms +
    MoE FFN ≈ 6.0 ms. ICB verdict re-confirmed same day: classic 83-92
    tok/s vs ICB opt-in 48.7-48.9 (1.8× regression, matches the
    2026-12-08 verdict). Remaining lever ranking: MoE FFN dominates
    (6 ms); norm-fusion (item 9) attacks launch latency amortized
    across the 626-dispatch queue; further attention gains are small
    (3.9 ms is already flash-fused).

Measurement discipline: one 30B process at a time, EVER; the selftest
canary (~3.7 ms round-trip is THIS machine's healthy baseline; the 48-deep
micro-bench is the fine-grained canary: ~19 µs qkv = healthy, 700+ µs =
wedged); never bench during post-reboot Spotlight reindexing (load avg
>5 = garbage numbers; GPU-time % < 90 = CPU-starved, wall numbers are
meaningless); back-to-back A/B only, all numbers = median of ≥3.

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
