#include "forward.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "dequant.hpp"

namespace amg {

namespace {

constexpr uint32_t kGroup = 128; /* threads per threadgroup for batched ops */

uint64_t align16(uint64_t x) { return (x + 15) & ~15ull; }

/* helper for the batch debug dump */
inline uint32_t n_pos_debug(uint32_t m, uint32_t start) {
  (void)m;
  (void)start;
  return 4; /* dump a few raw scores */
}

/* Layer-0 intermediate dump for fwdcmp bisecting (env AMG_DEBUG_DUMP=1). */
bool debug_dump() {
  static const bool on = [] {
    const char *e = getenv("AMG_DEBUG_DUMP");
    return e && e[0] == '1';
  }();
  return on;
}

void dbg(const char *tag, const float *p, size_t n) {
  if (!debug_dump()) return;
  double mx = 0.0;
  for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(double(p[i])));
  std::fprintf(stderr, "  %-10s max|.|=%-12.5g [%g %g %g %g]\n", tag, mx, p[0],
               p[1], p[2], p[3]);
}

void dbg(const char *tag, const uint8_t *arena, uint64_t off, size_t floats) {
  if (!debug_dump()) return;
  dbg(tag, reinterpret_cast<const float *>(arena + off), floats);
}

}  // namespace

bool ForwardLayout::build(const ModelHyperparams &hp, const ModelPlan &plan,
                          uint32_t max_ctx) {
  if (plan.regions.size() < 4 || !hp.valid) return false;
  weights_base = plan.regions[0].offset;
  kv_base = plan.regions[1].offset;
  act_base = plan.regions[2].offset;

  const uint64_t hidden = hp.embedding_length;
  const uint64_t ffn = hp.feed_forward_length;
  const uint64_t nq = hp.head_count * hp.head_dim();
  const uint64_t nkvq = hp.head_count_kv * hp.head_dim();
  const uint64_t vocab = hp.vocab_size;
  const uint64_t f = 4;

  uint64_t off = 0;
  auto slot = [&](uint64_t floats) {
    const uint64_t at = off;
    off = align16(off + floats * f);
    return at;
  };
  x = slot(hidden);
  h = slot(hidden);
  q = slot(nq);
  k = slot(nkvq);
  v = slot(nkvq);
  attn = slot(nq);
  o = slot(hidden);
  norm = slot(hidden);
  gate = slot(ffn);
  up = slot(ffn);
  act = slot(ffn);
  logits = slot(vocab);
  /* P2 attention scratch: scores [nq * max_ctx] + denom [nq] */
  scores = slot(uint64_t(hp.head_count) * max_ctx);
  denom = slot(nq);
  /* P4 batch slots (M = kMaxVerifyM parallel streams) */
  bx = slot(kMaxVerifyM * hidden);
  bh = slot(kMaxVerifyM * hidden);
  bq = slot(kMaxVerifyM * nq);
  bk = slot(kMaxVerifyM * nkvq);
  bv = slot(kMaxVerifyM * nkvq);
  battn = slot(kMaxVerifyM * nq);
  bo = slot(kMaxVerifyM * hidden);
  bnorm = slot(kMaxVerifyM * hidden);
  bgate = slot(kMaxVerifyM * ffn);
  bup = slot(kMaxVerifyM * ffn);
  bact = slot(kMaxVerifyM * ffn);
  blogits = slot(kMaxVerifyM * vocab);
  bscores = slot(kMaxVerifyM * hp.head_count * (max_ctx + kMaxVerifyM));
  bdenom = slot(kMaxVerifyM * nq);
  /* P3 MoE scratch (per-token, layer-reused) */
  const uint32_t e_used = hp.expert_used_count ? hp.expert_used_count : 1;
  const uint64_t e_ffn = hp.expert_feed_forward_length ? hp.expert_feed_forward_length : 1;
  const uint64_t e_cnt = hp.expert_count ? hp.expert_count : 1;
  moe_rlogits = slot(e_cnt);         /* router logits [n_expert] */
  moe_ids = slot(e_used);           /* int32 ids */
  moe_wts = slot(e_used);          /* float weights */
  moe_gate = slot(uint64_t(e_used) * e_ffn);
  moe_up = slot(uint64_t(e_used) * e_ffn);
  moe_act = slot(uint64_t(e_used) * e_ffn);
  moe_outs = slot(uint64_t(e_used) * hidden);
  act_bytes = align16(off);

  kv_row = nkvq * f;
  kv_half = uint64_t(max_ctx) * kv_row;
  kv_layer_stride = 2 * kv_half;
  this->max_ctx = max_ctx;
  return act_bytes <= plan.regions[2].bytes;
}

bool forward_once(const ModelGraph &g, const ModelHyperparams &hp,
                  MetalContext &ctx, uint8_t *arena, uint64_t arena_id,
                  const ForwardLayout &L, uint32_t token, uint32_t pos,
                  std::string *err, std::vector<std::vector<float>> *snap,
                  ForwardQueue *queue, double *gpu_seconds) {
  const auto fail = [&](const std::string &m) {
    if (err) *err = m;
    return false;
  };
  if (pos >= L.max_ctx) return fail("position beyond planned KV capacity");

  const uint64_t A = L.act_base;
  const uint64_t W = L.weights_base;
  const uint64_t aid = arena_id;

  /* P2: the whole token step is encoded onto one command buffer and
   * committed once (dispatches on one encoder run in order). Scalar args
   * live in the dispatch itself, copied at encode time. The queue is
   * cached across tokens; only pos/n_pos scalars are patched per token. */
  amg::ForwardQueue fq;
  amg::ForwardQueue *Q = queue ? queue : &fq;
  if (!Q->built) {
    Q->reset();
  }
  std::vector<amg::KernelDispatch> &q = Q->q;
  auto &patches = Q->patches;

  /* Embedding lookup (CPU): reads the RAW GGUF row via mmap src -- the
   * arena holds the repacked layout. Runs every token. */
  const TensorRef *embd = g.find("token_embd.weight");
  if (!embd) return fail("missing token_embd.weight");
  {
    const uint64_t k = embd->dims[0];
    uint64_t belem, bbytes;
    switch (embd->ggml_type) {
      case 8: belem = 32; bbytes = 34; break;
      case 12: belem = 256; bbytes = 144; break;
      case 14: belem = 256; bbytes = 210; break;
      case 0: belem = 1; bbytes = 4; break;
      case 1: belem = 1; bbytes = 2; break;
      default: return fail("unsupported embedding type");
    }
    const uint64_t row_bytes = k / belem * bbytes;
    const uint8_t *src = embd->src + uint64_t(token) * row_bytes;
    if (!dequant_row(embd->ggml_type, src, k,
                     reinterpret_cast<float *>(arena + A + L.x))) {
      return fail("embedding dequant failed");
    }
    dbg("gpu x", arena, A + L.x, k);
  }

  /* ---- build (once) / patch (every token) the dispatch queue ----
   * The queue is position-independent except for scalars recorded in
   * `patches`. Snap (debug) mode flushes per layer, so it rebuilds each
   * call; the fast path builds once and patches 4-8 bytes per note. */
  if (!Q->built) {
    q.reserve(size_t(hp.block_count) * 16 + 8);

    auto push = [&](const char *name, std::vector<uint64_t> bufs,
                    std::vector<uint64_t> offs,
                    std::vector<std::vector<uint8_t>> args, uint64_t grid,
                    uint32_t group) {
      q.push_back(amg::KernelDispatch{name, std::move(bufs), std::move(offs),
                                      std::move(args), grid, group});
    };
    auto bytes = [](const void *p, size_t n) {
      const uint8_t *b = static_cast<const uint8_t *>(p);
      return std::vector<uint8_t>(b, b + n);
    };
    /* Position state for the three position-carrying kernels travels
     * through one live device-space block, [n_pos, pos, posf], patched per
     * token. Classic ICBs freeze `constant` args at encode time, so the
     * block is the single source of position for both the ICB path and
     * the classic (AMG_CLASSIC_QUEUE=1) re-encode path. */
    if (!Q->pos_block) {
      Q->pos_block = ctx.buffer_create(16, nullptr, err);
      if (!Q->pos_block)
        return fail("pos block allocation failed");
    }

  /* Weighted RMSNorm (single vector, weight length == n). */
  auto rmsnorm = [&](const TensorRef *w, uint64_t xin, uint64_t yout) {
    const uint32_t n = hp.embedding_length;
    const uint32_t one = 1;
    const float eps = float(hp.rms_eps);
    push("amg_rmsnorm_multi_f32", {aid, aid, aid},
         {A + xin, W + w->arena_offset, A + yout},
         {bytes(&n, 4), bytes(&one, 4), bytes(&eps, 4), bytes(&n, 4)}, 128,
         128);
  };

  /* Qwen3 QK-norm: PER-HEAD RMSNorm over head_dim, shared [hd] weight. */
  auto rmsnorm_qk = [&](const TensorRef *w, uint64_t buf, uint32_t n_heads) {
    const float eps = float(hp.rms_eps);
    const uint32_t hd32 = hp.head_dim();
    push("amg_rmsnorm_multi_f32", {aid, aid, aid},
         {A + buf, W + w->arena_offset, A + buf},
         {bytes(&hd32, 4), bytes(&n_heads, 4), bytes(&eps, 4), bytes(&hd32, 4)},
         uint64_t(n_heads) * 128, 128);
  };

  /* Quantized GEMV: y[rows] = W(rows x k) * x(k). Non-staged wide-load
   * kernels (the tgmem-staged variant measured slower: 8KB/group cost
   * more occupancy than the x re-reads cost bandwidth). */
  auto gemv = [&](const TensorRef *w, uint64_t xin, uint64_t yout) -> bool {
    const uint32_t k = uint32_t(w->dims[0]);
    const uint32_t rows = uint32_t(w->dims[1]);
    const char *kname;
    switch (w->ggml_type) {
      case 8: kname = "amg_gemv_q8_0"; break;
      case 12: kname = "amg_gemv_q4_k_pre"; break; /* P3.2 pre-decoded */
      case 14: kname = "amg_gemv_q6_k_pre"; break; /* P3.2 pre-decoded */
      case 1: kname = "amg_gemv_f16"; break; /* raw pass-through rows */
      default:
        return fail("unsupported gemv weight type " +
                    std::to_string(w->ggml_type) + " for " + w->name);
    }
    push(kname, {aid, aid, aid},
         {W + w->arena_offset, A + xin, A + yout},
         {bytes(&k, 4), bytes(&rows, 4)},
         ((rows + 1) / 2) * 64, 64);
    return true;
  };

  /* ---- build (once) / patch (every token) the dispatch queue ----
   * The queue is position-independent except for scalars recorded in
   * `patches`. Snap (debug) mode flushes per layer, so it rebuilds each
   * call; the fast path builds once and patches 4-8 bytes per note. */
  const uint32_t nq = hp.head_count;
  const uint32_t nkv = hp.head_count_kv;
  const uint32_t hd = hp.head_dim();
  const uint32_t n_pos = pos + 1;
  const uint32_t headcfg[2] = {nq, nkv};   /* attention: (n_q, n_kv) */
  const uint32_t rope_q[2] = {nq, hd};     /* rope: (n_heads, head_dim) */
  const uint32_t rope_k[2] = {nkv, hd};
  const uint32_t dims[2] = {hd, n_pos};
  const float scale = 1.0f / std::sqrt(float(hd));
  const float posf = float(pos);
  const float theta = float(hp.rope_freq_base ? hp.rope_freq_base : 1000000.0);
  const uint32_t kv_row_floats = nkv * hd;
  /* debug bisection: 1 = attention only, 2 = ffn/moe only (AMG_BATCH_PART) */
  static const uint32_t dbg_part = [] {
    const char *e = getenv("AMG_BATCH_PART");
    return e ? uint32_t(atoi(e)) : 0u;
  }();

  for (uint32_t l = 0; l < hp.block_count; ++l) {
    const std::string pfx = "blk." + std::to_string(l) + ".";
    const TensorRef *attn_norm = g.find(pfx + "attn_norm.weight");
    const TensorRef *attn_q = g.find(pfx + "attn_q.weight");
    const TensorRef *attn_k = g.find(pfx + "attn_k.weight");
    const TensorRef *attn_v = g.find(pfx + "attn_v.weight");
    const TensorRef *attn_o = g.find(pfx + "attn_output.weight");
    const TensorRef *attn_q_norm = g.find(pfx + "attn_q_norm.weight");
    const TensorRef *attn_k_norm = g.find(pfx + "attn_k_norm.weight");
    const TensorRef *ffn_norm = g.find(pfx + "ffn_norm.weight");
    const TensorRef *ffn_gate = g.find(pfx + "ffn_gate.weight");
    const TensorRef *ffn_up = g.find(pfx + "ffn_up.weight");
    const TensorRef *ffn_down = g.find(pfx + "ffn_down.weight");
    const bool dense_ffn = hp.expert_count == 0;
    if (!attn_norm || !attn_q || !attn_k || !attn_v || !attn_o || !attn_q_norm ||
        !attn_k_norm || !ffn_norm ||
        (dense_ffn && (!ffn_gate || !ffn_up || !ffn_down))) {
      return fail("missing tensor in layer " + std::to_string(l));
    }

    /* attention block */
    if (dbg_part != 2) {
    rmsnorm(attn_norm, L.x, L.h);
    /* P3.2: fused q/k/v projection gemv (one dispatch, shared x walk).
     * Q4_K_M policy: q/k q4_k + v q6_k; anything else falls back. */
    if (attn_q->ggml_type == 12 && attn_k->ggml_type == 12 &&
        attn_v->ggml_type == 14) {
      const uint32_t rows_q = uint32_t(attn_q->dims[1]);
      const uint32_t rows_k = uint32_t(attn_k->dims[1]);
      const uint32_t rows_v = uint32_t(attn_v->dims[1]);
      const uint32_t qkv_k = uint32_t(attn_q->dims[0]);
      push("amg_gemv_qkv_pre", {aid, aid, aid, aid, aid, aid, aid},
           {W + attn_q->arena_offset, W + attn_k->arena_offset,
            W + attn_v->arena_offset, A + L.h, A + L.q, A + L.k, A + L.v},
           {bytes(&qkv_k, 4), bytes(&rows_q, 4), bytes(&rows_k, 4),
            bytes(&rows_v, 4)},
           uint64_t((rows_q + rows_k + rows_v + 1) / 2) * 64, 64);
    } else {
      if (!gemv(attn_q, L.h, L.q)) return false;
      if (!gemv(attn_k, L.h, L.k)) return false;
      if (!gemv(attn_v, L.h, L.v)) return false;
    }

    /* P3.2: fused per-head qk-norm + rope (was 2 norm + 2 rope dispatches).
     * NOTE: the kernel assumes hd == 128 (4 simdgroup partial sums). */
    {
      const uint32_t qk_cfg[4] = {nq, nkv, hd, 0};
      const float eps = float(hp.rms_eps);
      push("amg_qknorm_rope_f32", {aid, aid, aid, aid, Q->pos_block},
           {A + L.q, A + L.k, W + attn_q_norm->arena_offset,
            W + attn_k_norm->arena_offset, 0},
           {bytes(qk_cfg, 16), bytes(&eps, 4), bytes(&theta, 4)},
           uint64_t(nq + nkv) * hd, hd);
    }

    /* KV write, on-GPU (P2: no CPU work inside the step) */
    push("amg_kv_write_f32", {aid, aid, aid, aid, Q->pos_block},
         {A + L.k, A + L.v, L.kv_k(l), L.kv_v(l), 0},
         {bytes(&kv_row_floats, 4)}, kv_row_floats, 64);

    /* P3.2: flash-decode attention — scores + softmax + av fused into one
     * dispatch per layer (tiled online softmax, register accumulators).
     * cfg = {nq, nkv, hd, 0}; n_pos comes from the live pos block. */
    {
      const uint32_t fl_cfg[4] = {nq, nkv, hd, 0};
      push("amg_attn_flash_f32", {aid, aid, aid, aid, Q->pos_block},
           {A + L.q, L.kv_k(l), L.kv_v(l), A + L.attn, 0},
           {bytes(fl_cfg, 16), bytes(&scale, 4)},
           uint64_t(nq) * hd, hd);
    }
    /* P3.2: o-projection accumulates into the residual stream (fused
     * add). Falls back to gemv + add for non-q4_k o tensors. */
    if (attn_o->ggml_type == 12) {
      const uint32_t o_k = uint32_t(attn_o->dims[0]);
      const uint32_t o_rows = uint32_t(attn_o->dims[1]);
      push("amg_gemv_q4_k_acc_pre", {aid, aid, aid},
           {W + attn_o->arena_offset, A + L.attn, A + L.x},
           {bytes(&o_k, 4), bytes(&o_rows, 4)},
           uint64_t((o_rows + 1) / 2) * 64, 64);
    } else {
      if (!gemv(attn_o, L.attn, L.o)) return false;
      const uint32_t hidden0 = hp.embedding_length;
      push("amg_add_f32", {aid, aid, aid}, {A + L.x, A + L.o, A + L.x},
           {bytes(&hidden0, 4)}, (hidden0 + 31) / 32 * 32, 32);
    }

    } /* dbg_part: attention */
    const uint32_t hidden = hp.embedding_length;

    /* FFN block */
    if (dbg_part != 1) {
    rmsnorm(ffn_norm, L.x, L.h);
    if (hp.expert_count > 0) {
      /* P3 MoE (llama.cpp qwen3moe semantics): router softmax + top-k +
       * renormalized weights, expert gemvs via GPU-resident ids. All
       * dispatches are position-independent (ids/wts flow through the
       * arena), so the queue stays build-once. */
      const TensorRef *gate_inp = g.find(pfx + "ffn_gate_inp.weight");
      const TensorRef *gate_exps = g.find(pfx + "ffn_gate_exps.weight");
      const TensorRef *up_exps = g.find(pfx + "ffn_up_exps.weight");
      const TensorRef *down_exps = g.find(pfx + "ffn_down_exps.weight");
      if (!gate_inp || !gate_exps || !up_exps || !down_exps) {
        return fail("missing MoE tensors in layer " + std::to_string(l));
      }
      if (gate_inp->ggml_type != 0 || gate_exps->ggml_type != 12 ||
          up_exps->ggml_type != 12 ||
          (down_exps->ggml_type != 12 && down_exps->ggml_type != 14)) {
        return fail("P3 supports F32 router + Q4_K gate/up + Q4_K/Q6_K "
                    "down MoE layers (Q4_K_M policy)");
      }
      const uint32_t hidden32 = hp.embedding_length;
      const uint32_t topk = hp.expert_used_count;
      const uint32_t effn = hp.expert_feed_forward_length;
      const uint32_t n_expert = hp.expert_count;
      const uint32_t slots_rows = topk * effn;
      const uint64_t gate_slice = uint64_t(effn) *
          amg::repacked_pre_row_bytes_12(hidden32);
      const uint64_t down_slice = uint64_t(hidden32) *
          (down_exps->ggml_type == 14
               ? amg::repacked_pre_row_bytes_14(effn)
               : amg::repacked_pre_row_bytes_12(effn));
      /* router: cooperative F32 gemv -> logits, then top-k + renorm */
      push("amg_gemv_f32", {aid, aid, aid},
           {W + gate_inp->arena_offset, A + L.h, A + L.moe_rlogits},
           {bytes(&hidden32, 4), bytes(&n_expert, 4)},
           uint64_t((n_expert + 1) / 2) * 64, 64);
      push("amg_moe_topk_f32", {aid, aid, aid},
           {A + L.moe_rlogits, A + L.moe_ids, A + L.moe_wts},
           {bytes(&n_expert, 4), bytes(&topk, 4)}, n_expert, n_expert);
      /* gate + up for the top-k experts. rows-per-group is tunable: more
       * groups (rpg=1, 32-thread) vs more rows per group (rpg=2, 64). */
      {
        static const uint32_t gate_rpg = [] {
          const char *e = getenv("AMG_GATEUP_RPG");
          return e && e[0] == '1' ? 1u : 2u;
        }();
        const uint32_t gate_group = gate_rpg * 32;
        push("amg_moe_gateup_q4k_pre", {aid, aid, aid, aid, aid},
             {W + gate_exps->arena_offset, W + up_exps->arena_offset, A + L.h,
              A + L.moe_ids, A + L.moe_act},
             {bytes(&hidden32, 4), bytes(&effn, 4), bytes(&topk, 4),
              bytes(&gate_slice, 8), bytes(&gate_rpg, 4)},
             uint64_t((slots_rows + gate_rpg - 1) / gate_rpg) * gate_group,
             gate_group);
      }
      /* (swiglu is fused into the gateup epilogue: yact = up * silu(gate) */
      /* down gemv per slot (per-slot activations) */
      const uint32_t down_rows = topk * hidden32;
      const char *down_kernel =
          down_exps->ggml_type == 14 ? "amg_moe_down_q6k_pre"
                                     : "amg_moe_down_q4k_pre";
      push(down_kernel, {aid, aid, aid, aid},
           {W + down_exps->arena_offset, A + L.moe_act, A + L.moe_ids,
            A + L.moe_outs},
           {bytes(&effn, 4), bytes(&hidden32, 4), bytes(&topk, 4),
            bytes(&down_slice, 8)},
           uint64_t((down_rows + 1) / 2) * 64, 64);
      /* weighted combine, accumulating into the residual stream (fused
       * add: the kernel does x[t] += sum_s wts[s]*outs[s][t]) */
      push("amg_moe_combine", {aid, aid, aid},
           {A + L.moe_outs, A + L.moe_wts, A + L.x},
           {bytes(&hidden32, 4), bytes(&topk, 4)},
           (uint64_t(hidden32) + 63) / 64 * 64, 64);
    } else {
      if (!gemv(ffn_gate, L.h, L.gate)) return false;
      if (!gemv(ffn_up, L.h, L.up)) return false;
      const uint32_t ffn = hp.feed_forward_length;
      push("amg_swiglu_f32", {aid, aid, aid},
           {A + L.gate, A + L.up, A + L.act}, {bytes(&ffn, 4)},
           (ffn + 63) / 64 * 64, 64);
      if (!gemv(ffn_down, L.act, L.o)) return false;
    }
    if (dbg_part != 1) {
      /* dense path still needs the explicit residual add; the MoE path's
       * amg_moe_combine already accumulates into x */
      if (dense_ffn) {
        push("amg_add_f32", {aid, aid, aid}, {A + L.x, A + L.o, A + L.x},
             {bytes(&hidden, 4)}, (hidden + 31) / 32 * 32, 32);
      }
    }
    } /* dbg_part: ffn */

    if (snap) {
      /* Snapshots need per-step completion; fall back to batched-with-sync
       * by flushing the queue here (fwdcmp debug mode only). The three
       * position-carrying kernels read position from the live pos block,
       * so patch it before every flush. */
      {
        const uint32_t pos_u32s = pos;
        const float posf_snap = float(pos);
        uint8_t *blk = static_cast<uint8_t *>(
            ctx.buffer_contents(Q->pos_block));
        const uint32_t npos_now = pos + 1;
        std::memcpy(blk + 0, &npos_now, 4);
        std::memcpy(blk + 4, &pos_u32s, 4);
        std::memcpy(blk + 8, &posf_snap, 4);
      }
      {
        double lgpu2 = 0.0;
        if (!ctx.kernel_run_batch(q, err, &lgpu2)) return false;
        std::fprintf(stderr, " SNAPFLUSH l=%u q=%zu gpu=%.3fms\n", l, q.size(),
                     lgpu2 * 1e3);
      }
      if (debug_dump() && l == 0) {
        std::fprintf(stderr, " FLUSH0 d0=%s bufs=%zu offs=%llu,%llu,%llu args%d grid=%llu grp=%u\n",
                     q[0].name.c_str(), q[0].buffers.size(),
                     (unsigned long long)q[0].offsets[0],
                     (unsigned long long)q[0].offsets[1],
                     (unsigned long long)q[0].offsets[2],
                     int(q[0].args.size()),
                     (unsigned long long)q[0].grid, q[0].group);
        for (auto &a : q[0].args) {
          std::fprintf(stderr, "   arg:");
          for (uint8_t b : a) std::fprintf(stderr, " %02x", b);
          std::fprintf(stderr, "\n");
        }
        {
          const TensorRef *fg2 = g.find("blk.0.ffn_gate.weight");
          const float *sc0 = reinterpret_cast<const float *>(
              arena + W + fg2->arena_offset);
          std::fprintf(stderr, "  P fg scales: [%g %g %g %g] off=%llu\n",
                       sc0[0], sc0[1], sc0[2], sc0[3],
                       (unsigned long long)fg2->arena_offset);
          /* expected: dequant row 0 and take block-0 sub-block products */
          std::vector<float> wrow(hp.embedding_length);
          dequant_row(12, fg2->src, hp.embedding_length, wrow.data());
          std::fprintf(stderr, "  P fg wrow[0..3]: [%g %g %g %g]\n", wrow[0],
                       wrow[1], wrow[2], wrow[3]);
          /* expected gate[0]: dot(wrow, h) with the POST-attention h */
          const float *h0 =
              reinterpret_cast<const float *>(arena + A + L.h);
          double dot = 0.0;
          for (uint32_t i = 0; i < hp.embedding_length; ++i) {
            dot += double(wrow[i]) * double(h0[i]);
          }
          std::fprintf(stderr, "  P fg expected gate[0]=%g (h max %g)\n", dot,
                       double(std::fabs(h0[0])));
        }
        {
          const TensorRef *an2 = g.find("blk.0.attn_norm.weight");
          std::fprintf(stderr, "  P attn_norm: off=%llu  [%g %g %g %g]\n",
                       (unsigned long long)an2->arena_offset,
                       double(*reinterpret_cast<const float *>(
                           arena + W + an2->arena_offset + 0)),
                       double(*reinterpret_cast<const float *>(
                           arena + W + an2->arena_offset + 4)),
                       double(*reinterpret_cast<const float *>(
                           arena + W + an2->arena_offset + 8)),
                       double(*reinterpret_cast<const float *>(
                           arena + W + an2->arena_offset + 12)));
          dbg("P x@pre", arena, A + L.x, hp.embedding_length);
        }
        dbg("P h@0", arena, A + L.h, hp.embedding_length);
        dbg("P q@0", arena, A + L.q, uint64_t(hp.head_count) * hp.head_dim());
        dbg("P k@0", arena, A + L.k, uint64_t(hp.head_count_kv) * hp.head_dim());
        dbg("P attn@0", arena, A + L.attn, uint64_t(hp.head_count) * hp.head_dim());
        dbg("P o@0", arena, A + L.o, hp.embedding_length);
        dbg("P x@0", arena, A + L.x, hp.embedding_length);
        dbg("P gate@0", arena, A + L.gate, hp.feed_forward_length);
        dbg("P up@0", arena, A + L.up, hp.feed_forward_length);
        dbg("P act@0", arena, A + L.act, hp.feed_forward_length);
        const uint32_t nq32 = hp.head_count, nkv32 = hp.head_count_kv;
        dbg("P qn@0", arena, A + L.q, uint64_t(nq32) * hp.head_dim());
      }
      q.clear();
      snap->emplace_back(reinterpret_cast<const float *>(arena + A + L.x),
                         reinterpret_cast<const float *>(arena + A + L.x) + hp.embedding_length);
    }
  }

  /* final norm + lm head */
  const TensorRef *out_norm = g.find("output_norm.weight");
  const TensorRef *out_head = g.find("output.weight");
  if (!out_norm || !out_head) return fail("missing final tensors");
  rmsnorm(out_norm, L.x, L.norm);
  if (!gemv(out_head, L.norm, L.logits)) return false;
  Q->built = !snap;
  } /* queue build */

  if (Q->built) {
    const uint32_t n_pos_now = pos + 1;
    const float pos_now = float(pos);
    /* One patch serves both the ICB execute and the classic re-encode. */
    {
      const uint32_t pos_u32 = pos;
      uint8_t *blk = static_cast<uint8_t *>(ctx.buffer_contents(Q->pos_block));
      std::memcpy(blk + 0, &n_pos_now, 4);
      std::memcpy(blk + 4, &pos_u32, 4);
      std::memcpy(blk + 8, &pos_now, 4);
    }

    /* P3.2 ICB path: encode the queue ONCE into an indirect command
     * buffer; per token, rewrite the position scalars in the args pool
     * (shared storage -- plain memcpys) and execute the whole ICB with a
     * single submit. Grids are baked at encode, so a queue with any
     * kGridNpos patch can't use it. 2026-12-08 A/B: ICB is a wash on 4B
     * and a 1.7x regression on 30B (setBarrier-per-command serializes
     * what the classic path pipelines) -- classic per-token re-encode
     * is the DEFAULT; ICB is opt-in for A/B via AMG_ICB_QUEUE=1.
     * AMG_CLASSIC_QUEUE=1 is still honored (legacy force-classic). */
    static const bool icb_queue = [] {
      const char *e = getenv("AMG_ICB_QUEUE");
      if (e && e[0] == '1') return true;
      /* legacy: AMG_CLASSIC_QUEUE=1 also forces classic (no-op now) */
      return false;
    }();
    bool has_grid_npos = false;
    for (const auto &p : patches) {
      if (p.kind == ForwardQueue::kGridNpos) has_grid_npos = true;
    }
    static const bool legacy_classic = [] {
      const char *e = getenv("AMG_CLASSIC_QUEUE");
      return e && e[0] == '1';
    }();
    const bool icb_active = icb_queue && !legacy_classic && !has_grid_npos;
    if (icb_active && !Q->icb_encoded) {
      /* The live position block is created at queue-build time (both
       * paths) and patched per token below, so no args-pool patch specs
       * are needed. */
      std::vector<KernelDispatch> disps;
      disps.reserve(q.size());
      for (const auto &d : q) {
        KernelDispatch k;
        k.name = d.name;
        k.grid = d.grid;
        k.group = d.group;
        for (size_t i = 0; i < d.buffers.size(); ++i) {
          k.buffers.push_back(d.buffers[i]);
          k.offsets.push_back(d.offsets[i]);
        }
        for (const auto &a : d.args)
          k.args.push_back(a);
        disps.push_back(std::move(k));
      }
      /* Position state now travels through the live block, so no pool
       * patch specs are needed. */
      std::vector<amg::IcbPatchSpec> specs;
      if (!ctx.icb_encode(disps, specs, &Q->icb_id, &Q->icb_slots, err)) {
        return fail(*err);
      }
      Q->icb_encoded = true;
      if (debug_dump()) {
        /* dump dispatch 0's pool slots: expected = its args */
        const uint8_t *pool = ctx.icb_pool_ptr(Q->icb_id);
        std::fprintf(stderr, "  icb d0 %s args:", q[0].name.c_str());
        for (auto &a : q[0].args) {
          for (uint8_t b : a) std::fprintf(stderr, " %02x", b);
        }
        std::fprintf(stderr, "\n  icb d0 pool[0..63]:");
        for (int i = 0; i < 64; ++i) {
          std::fprintf(stderr, " %02x", pool[i]);
        }
        std::fprintf(stderr, "\n");
      }
    }
    if (icb_active) {
      /* Position state was patched into the block once, above. */
      const bool ok = ctx.icb_execute(Q->icb_id, err, gpu_seconds);
      if (debug_dump()) {
        const uint8_t *pb = static_cast<const uint8_t *>(
            ctx.buffer_contents(Q->pos_block));
        std::fprintf(stderr, "  pos_blk:");
        for (int i = 0; i < 16; ++i) std::fprintf(stderr, " %02x", pb[i]);
        std::uint32_t w0, w1; float w2;
        std::memcpy(&w0, pb + 0, 4);
        std::memcpy(&w1, pb + 4, 4);
        std::memcpy(&w2, pb + 8, 4);
        std::fprintf(stderr, "  [n_pos=%u pos=%u posf=%g]\n", w0, w1, w2);
        dbg("f norm", arena, A + L.norm, hp.embedding_length);
        dbg("f logits", arena, A + L.logits, 64);
      }
      return ok;
    }

    for (const auto &p : patches) {
      if (p.kind == ForwardQueue::kGridNpos) continue;
      auto &arg = q[p.dispatch].args[p.arg];
      switch (p.kind) {
        case ForwardQueue::kPosF32:
          std::memcpy(arg.data(), &pos_now, 4);
          break;
        case ForwardQueue::kPosU32:
          std::memcpy(arg.data(), &pos, 4);
          break;
        case ForwardQueue::kNposU32:
          std::memcpy(arg.data(), &n_pos_now, 4);
          break;
        case ForwardQueue::kNposPairU32:
          std::memcpy(arg.data() + 4, &n_pos_now, 4); /* uint2.y */
          break;
        case ForwardQueue::kNposQuadU32:
          std::memcpy(arg.data() + 12, &n_pos_now, 4); /* uint4.w */
          break;
        default:
          break;
      }
    }
    /* Grid sizes that grow with n_pos. */
    for (const auto &p : patches) {
      if (p.kind == ForwardQueue::kGridNpos) {
        q[p.dispatch].grid = uint64_t(p.arg) * n_pos_now;
      }
    }
  }

  if (gpu_seconds) {
    /* GPU execution time of the whole queue (all dispatches, one buffer). */
    double g = 0.0;
    const bool ok = ctx.kernel_run_batch(q, err, gpu_seconds);
    {
      static const bool dump = [] {
        const char *e = getenv("AMG_DUMP_QUEUE");
        return e && e[0] == '1';
      }();
      if (dump) {
        for (size_t i = 0; i < q.size(); ++i) {
          std::fprintf(stderr, "P %3zu %-24s grid=%-9llu grp=%-4u bufs=%llu offs=",
                       i, q[i].name.c_str(), (unsigned long long)q[i].grid, q[i].group,
                       (unsigned long long)q[i].buffers.size());
          for (auto o : q[i].offsets) std::fprintf(stderr, "%llu ", (unsigned long long)o);
          std::fprintf(stderr, " args=");
          for (auto &a : q[i].args) {
            for (auto b : a) std::fprintf(stderr, "%02x", b);
            std::fprintf(stderr, " ");
          }
          std::fprintf(stderr, "\n");
        }
      }
    }
    (void)g;
    if (debug_dump()) {
      dbg("f norm", arena, A + L.norm, hp.embedding_length);
      dbg("f logits", arena, A + L.logits, 64);
    }
    return ok;
  }
  const bool ok = ctx.kernel_run_batch(q, err);
  if (debug_dump()) {
    dbg("f norm", arena, A + L.norm, hp.embedding_length);
    dbg("f logits", arena, A + L.logits, 64);
  }
  return ok;
}

int32_t greedy_argmax(const uint8_t *arena, const ForwardLayout &L,
                      uint32_t vocab) {
  const float *lg = reinterpret_cast<const float *>(arena + L.act_base + L.logits);
  int32_t best = 0;
  float bv = lg[0];
  for (uint32_t i = 1; i < vocab; ++i) {
    if (lg[i] > bv) {
      bv = lg[i];
      best = int32_t(i);
    }
  }
  return best;
}

/* ---- P4: batched verify pass ----------------------------------------------
 * Processes m_count tokens at positions start..start+m_count-1 in ONE
 * dispatch batch (weights stream once for all M). Writes their KV entries
 * and leaves per-token logits at blogits + m*vocab.
 *
 * The queue is REBUILT per call with the real m_count/start (the P2
 * patch-cache isn't worth the complexity here: ~0.5 ms of CPU build vs
 * ~10 ms of GPU pass, amortized over K+1 tokens). */
bool forward_batch(const ModelGraph &g, const ModelHyperparams &hp,
                   MetalContext &ctx, uint8_t *arena, uint64_t arena_id,
                   const ForwardLayout &L, const int32_t *tokens,
                   uint32_t m_count, uint32_t start, std::string *err,
                   double *gpu_seconds) {
  const auto fail = [&](const std::string &m) {
    if (err) *err = m;
    return false;
  };
  if (m_count == 0 || m_count > ForwardLayout::kMaxVerifyM) {
    return fail("m_count out of range");
  }
  if (uint64_t(start) + m_count > L.max_ctx) {
    return fail("batch runs past planned KV capacity");
  }
  const uint64_t A = L.act_base;
  const uint64_t W = L.weights_base;
  const uint64_t aid = arena_id;

  /* embeddings: CPU dequant per m into bx (raw mmap rows). */
  const TensorRef *embd = g.find("token_embd.weight");
  if (!embd) return fail("missing token_embd.weight");
  {
    const uint64_t k = embd->dims[0];
    uint64_t belem, bbytes;
    switch (embd->ggml_type) {
      case 8: belem = 32; bbytes = 34; break;
      case 12: belem = 256; bbytes = 144; break;
      case 14: belem = 256; bbytes = 210; break;
      case 0: belem = 1; bbytes = 4; break;
      case 1: belem = 1; bbytes = 2; break;
      default: return fail("unsupported embedding type");
    }
    const uint64_t row_bytes = k / belem * bbytes;
    for (uint32_t m = 0; m < m_count; ++m) {
      const uint8_t *src = embd->src + uint64_t(tokens[m]) * row_bytes;
      if (!dequant_row(embd->ggml_type, src, k,
                       reinterpret_cast<float *>(arena + A + L.bx + uint64_t(m) * k * 4))) {
        return fail("embedding dequant failed");
      }
    }
  }

  if (debug_dump()) {
    std::fprintf(stderr,
                 " LAYOUT act=%llu kv=%llu x=%llu h=%llu q=%llu k=%llu v=%llu "
                 "attn=%llu o=%llu norm=%llu logits=%llu bx=%llu bh=%llu "
                 "bq=%llu bnorm=%llu blogits=%llu bscores=%llu "
                 "moe_rlogits=%llu\n",
                 (unsigned long long)L.act_base, (unsigned long long)L.kv_base,
                 (unsigned long long)L.x, (unsigned long long)L.h,
                 (unsigned long long)L.q, (unsigned long long)L.k,
                 (unsigned long long)L.v, (unsigned long long)L.attn,
                 (unsigned long long)L.o, (unsigned long long)L.norm,
                 (unsigned long long)L.logits, (unsigned long long)L.bx,
                 (unsigned long long)L.bh, (unsigned long long)L.bq,
                 (unsigned long long)L.bnorm, (unsigned long long)L.blogits,
                 (unsigned long long)L.bscores,
                 (unsigned long long)L.moe_rlogits);
    const float *bxp = reinterpret_cast<const float *>(arena + L.act_base + L.bx);
    double mx = 0.0;
    for (uint32_t i = 0; i < m_count * hp.embedding_length; ++i) {
      mx = std::max(mx, std::fabs(double(bxp[i])));
    }
    std::fprintf(stderr, "  batch embed: max|x|=%g [%g %g %g]\n", mx, bxp[0],
                 bxp[1], bxp[2]);
  }

  std::vector<amg::KernelDispatch> q;
  q.reserve(size_t(hp.block_count) * 16 + 8);
  auto push = [&](const char *name, std::vector<uint64_t> bufs,
                  std::vector<uint64_t> offs,
                  std::vector<std::vector<uint8_t>> args, uint64_t grid,
                  uint32_t group) {
    q.push_back(amg::KernelDispatch{name, std::move(bufs), std::move(offs),
                                    std::move(args), grid, group});
  };
  auto bytes = [](const void *p, size_t n) {
    const uint8_t *b = static_cast<const uint8_t *>(p);
    return std::vector<uint8_t>(b, b + n);
  };

  const uint32_t nq = hp.head_count;
  const uint32_t nkv = hp.head_count_kv;
  const uint32_t hd = hp.head_dim();
  const uint32_t hidden = hp.embedding_length;
  const uint32_t ffn = hp.feed_forward_length;
  const uint32_t M = m_count;
  const uint32_t n_max = start + M; /* largest attention window */
  const float theta = float(hp.rope_freq_base ? hp.rope_freq_base : 1000000.0);
  const float eps = float(hp.rms_eps);
  const uint32_t kv_row = nkv * hd;
  /* debug: limit the queue to the first N layers (env AMG_BATCH_LAYERS) */
  static const uint32_t dbg_layers = [] {
    const char *e = getenv("AMG_BATCH_LAYERS");
    return e ? uint32_t(atoi(e)) : 0xFFFFFFFFu;
  }();
  /* debug: 1 = attention only, 2 = ffn only */
  static const uint32_t dbg_part = [] {
    const char *e = getenv("AMG_BATCH_PART");
    return e ? uint32_t(atoi(e)) : 0u;
  }();

  auto rmsnorm_b = [&](const TensorRef *w, uint64_t xin, uint64_t yout) {
    push("amg_rmsnorm_multi_f32", {aid, aid, aid},
         {A + xin, W + w->arena_offset, A + yout},
         {bytes(&hidden, 4), bytes(&M, 4), bytes(&eps, 4), bytes(&hidden, 4)},
         uint64_t(M) * 128, 128);
  };
  auto gemm_b = [&](const TensorRef *w, uint64_t xin, uint64_t yout) -> bool {
    const uint32_t k = uint32_t(w->dims[0]);
    const uint32_t rows = uint32_t(w->dims[1]);
    const char *kname;
    /* debug: run the single-stream gemv kernels instead (same buffer
     * contract) to isolate gemm-vs-gemv cost at M=1 */
    static const bool gemv_swap = [] {
      const char *e = getenv("AMG_GEMM_AS_GEMV");
      return e && e[0] == '1';
    }();
    if (gemv_swap && m_count == 1) {
      switch (w->ggml_type) {
        case 8: kname = "amg_gemv_q8_0"; break;
        case 12: kname = "amg_gemv_q4_k_pre"; break;
        case 14: kname = "amg_gemv_q6_k_pre"; break;
        case 1: kname = "amg_gemv_f16"; break;
        default: return fail("unsupported gemv type");
      }
      push(kname, {aid, aid, aid},
           {W + w->arena_offset, A + xin, A + yout},
           {bytes(&k, 4), bytes(&rows, 4)}, ((rows + 1) / 2) * 64, 64);
      return true;
    }
    switch (w->ggml_type) {
      case 8: kname = "amg_gemm_q8_0_m"; break;
      case 12: kname = "amg_gemm_q4_k_m"; break;
      case 14: kname = "amg_gemm_q6_k_m_pre"; break; /* P3.2 pre-decoded */
      case 1: kname = "amg_gemm_f16_m"; break;
      default: return fail("unsupported gemm type");
    }
    push(kname, {aid, aid, aid},
         {W + w->arena_offset, A + xin, A + yout},
         {bytes(&k, 4), bytes(&rows, 4), bytes(&M, 4)},
         ((rows + 1) / 2) * 64, 64);
    return true;
  };

  for (uint32_t l = 0; l < hp.block_count && l < dbg_layers; ++l) {
    const TensorRef *attn_norm = g.find("blk." + std::to_string(l) + ".attn_norm.weight");
    const TensorRef *attn_q = g.find("blk." + std::to_string(l) + ".attn_q.weight");
    const TensorRef *attn_k = g.find("blk." + std::to_string(l) + ".attn_k.weight");
    const TensorRef *attn_v = g.find("blk." + std::to_string(l) + ".attn_v.weight");
    const TensorRef *attn_o = g.find("blk." + std::to_string(l) + ".attn_output.weight");
    const TensorRef *attn_q_norm = g.find("blk." + std::to_string(l) + ".attn_q_norm.weight");
    const TensorRef *attn_k_norm = g.find("blk." + std::to_string(l) + ".attn_k_norm.weight");
    const TensorRef *ffn_norm = g.find("blk." + std::to_string(l) + ".ffn_norm.weight");
    const TensorRef *ffn_gate = g.find("blk." + std::to_string(l) + ".ffn_gate.weight");
    const TensorRef *ffn_up = g.find("blk." + std::to_string(l) + ".ffn_up.weight");
    const TensorRef *ffn_down = g.find("blk." + std::to_string(l) + ".ffn_down.weight");
    if (!attn_norm || !attn_q || !attn_k || !attn_v || !attn_o || !attn_q_norm ||
        !attn_k_norm || !ffn_norm || !ffn_gate || !ffn_up || !ffn_down) {
      return fail("missing tensor in layer " + std::to_string(l));
    }

    rmsnorm_b(attn_norm, L.bx, L.bh);
    if (!gemm_b(attn_q, L.bh, L.bq)) return false;
    if (debug_dump() && getenv("AMG_BATCH_EARLY")) {
      /* TEMP diagnostic: run rmsnorm+qgemm alone, dump bq before qknorm. */
      double lgpu0 = 0.0;
      if (!ctx.kernel_run_batch(q, err, &lgpu0)) return false;
      for (uint32_t m = 0; m < M; ++m) {
        std::string t = "b qearly@" + std::to_string(m);
        dbg(t.c_str(), arena, A + L.bq + uint64_t(m) * nq * hd * 4, nq * hd);
      }
      q.clear();
    }
    if (!gemm_b(attn_k, L.bh, L.bk)) return false;
    if (!gemm_b(attn_v, L.bh, L.bv)) return false;

    if (dbg_part == 0 || dbg_part == 1) {

    {
      const uint32_t nvec_q = M * nq;
      push("amg_rmsnorm_multi_f32", {aid, aid, aid},
           {A + L.bq, W + attn_q_norm->arena_offset, A + L.bq},
           {bytes(&hd, 4), bytes(&nvec_q, 4), bytes(&eps, 4), bytes(&hd, 4)},
           uint64_t(nvec_q) * 128, 128);
      const uint32_t nvec_k = M * nkv;
      push("amg_rmsnorm_multi_f32", {aid, aid, aid},
           {A + L.bk, W + attn_k_norm->arena_offset, A + L.bk},
           {bytes(&hd, 4), bytes(&nvec_k, 4), bytes(&eps, 4), bytes(&hd, 4)},
           uint64_t(nvec_k) * 128, 128);
    }

    {
      const uint32_t rope_q_cfg[4] = {nq, 0, hd, start};
      push("amg_rope_m_f32", {aid}, {A + L.bq},
           {bytes(rope_q_cfg, 16), bytes(&M, 4), bytes(&theta, 4)},
           uint64_t(M) * nq * (hd / 2), 64);
      const uint32_t rope_k_cfg[4] = {nkv, 0, hd, start};
      push("amg_rope_m_f32", {aid}, {A + L.bk},
           {bytes(rope_k_cfg, 16), bytes(&M, 4), bytes(&theta, 4)},
           uint64_t(M) * nkv * (hd / 2), 64);
    }

    push("amg_kv_write_m_f32", {aid, aid, aid, aid},
         {A + L.bk, A + L.bv, L.kv_k(l), L.kv_v(l)},
         {bytes(&kv_row, 4), bytes(&start, 4)},
         uint64_t(M) * kv_row, 64);

    {
      const uint32_t attn_cfg[4] = {nq, nkv, hd, start};
      const float scale = 1.0f / std::sqrt(float(hd));
      push("amg_attn_scores_m", {aid, aid, aid},
           {A + L.bq, L.kv_k(l), A + L.bscores},
           {bytes(attn_cfg, 16), bytes(&M, 4), bytes(&scale, 4)},
           uint64_t(M) * nq * n_max, 64);
      if (l == 0 && debug_dump()) {
        std::fprintf(stderr, " FLUSH rawsc q.size=%zu\n", q.size());
        if (!ctx.kernel_run_batch(q, err)) return false;
        for (uint32_t m = 0; m < M; ++m) {
          std::string t = "b rawsc@" + std::to_string(m) + "h0";
          dbg(t.c_str(), arena, A + L.bscores + ((size_t)m * nq) * n_max * 4,
              n_pos_debug(m, start));
        }
        q.clear();
      }
      push("amg_attn_softmax_m", {aid, aid},
           {A + L.bscores, A + L.bdenom},
           {bytes(attn_cfg, 16), bytes(&M, 4)},
           uint64_t(M) * nq * 32, 32);
      push("amg_attn_av_m", {aid, aid, aid, aid},
           {A + L.bscores, L.kv_v(l), A + L.bdenom, A + L.battn},
           {bytes(attn_cfg, 16), bytes(&M, 4)},
           uint64_t(M) * nq * hd, 64);
    }

    if (!gemm_b(attn_o, L.battn, L.bo)) return false;
    {
      const uint32_t tot = M * hidden;
      push("amg_add_f32", {aid, aid, aid},
           {A + L.bx, A + L.bo, A + L.bx},
           {bytes(&tot, 4)}, uint64_t(tot), 64);
    }
    } /* dbg_part: attention */

    if (dbg_part == 0 || dbg_part == 2) {
    rmsnorm_b(ffn_norm, L.bx, L.bh);
    if (!gemm_b(ffn_gate, L.bh, L.bgate)) return false;
    if (!gemm_b(ffn_up, L.bh, L.bup)) return false;
    {
      const uint32_t tot = M * ffn;
      push("amg_swiglu_f32", {aid, aid, aid},
           {A + L.bgate, A + L.bup, A + L.bact}, {bytes(&tot, 4)},
           (tot + 63) / 64 * 64, 64);
    }
    if (!gemm_b(ffn_down, L.bact, L.bo)) return false;
    {
      const uint32_t tot = M * hidden;
      push("amg_add_f32", {aid, aid, aid},
           {A + L.bx, A + L.bo, A + L.bx},
           {bytes(&tot, 4)}, uint64_t(tot), 64);
    }
    } /* dbg_part: ffn */

    if (debug_dump()) {
      /* per-layer flush so intermediates are readable (also: per-layer GPU
       * timing, printed when AMG_DEBUG_TIME=1) */
      double lgpu = 0.0;
      std::fprintf(stderr, " FLUSH layer%u q.size=%zu\n", l, q.size());
      if (!ctx.kernel_run_batch(q, err, &lgpu)) return false;
      static const bool dbg_time = [] {
        const char *e = getenv("AMG_DEBUG_TIME");
        return e && e[0] == '1';
      }();
      if (dbg_time) {
        std::fprintf(stderr, "  layer %2u: %7.3f ms GPU (%zu dispatches)\n", l,
                     lgpu * 1e3, q.size());
      }
      if (l == 0) {
        for (uint32_t m = 0; m < M; ++m) {
          std::string t;
          t = "b h@" + std::to_string(m);
          dbg(t.c_str(), arena, A + L.bh + uint64_t(m) * hidden * 4, hidden);
          t = "b q@" + std::to_string(m);
          dbg(t.c_str(), arena, A + L.bq + uint64_t(m) * nq * hd * 4, nq * hd);
          t = "b k@" + std::to_string(m);
          dbg(t.c_str(), arena, A + L.bk + uint64_t(m) * nkv * hd * 4, nkv * hd);
          t = "b attn@" + std::to_string(m);
          dbg(t.c_str(), arena, A + L.battn + uint64_t(m) * nq * hd * 4, nq * hd);
          t = "b x@" + std::to_string(m);
          dbg(t.c_str(), arena, A + L.bx + uint64_t(m) * hidden * 4, hidden);
          if (m > 0) {
            t = "b sc@" + std::to_string(m) + "h0";
            dbg(t.c_str(), arena,
                A + L.bscores + ((size_t)m * nq) * n_max * 4, n_max);
            t = "b kvk1@" + std::to_string(m);
            dbg(t.c_str(), arena, L.kv_k(0) + 1 * kv_row * 4, 8);
          }
        }
      }
      q.clear();
    }
  }

  const TensorRef *out_norm = g.find("output_norm.weight");
  const TensorRef *out_head = g.find("output.weight");
  if (!out_norm || !out_head) return fail("missing final tensors");
  rmsnorm_b(out_norm, L.bx, L.bnorm);
  if (!gemm_b(out_head, L.bnorm, L.blogits)) return false;

  double gpu_t = 0.0;
  if (!ctx.kernel_run_batch(q, err, &gpu_t)) return false;
  if (gpu_seconds) *gpu_seconds = gpu_t;
  {
    static const bool dump = [] {
      const char *e = getenv("AMG_DUMP_QUEUE");
      return e && e[0] == '1';
    }();
    if (dump) {
      for (size_t i = 0; i < q.size(); ++i) {
        std::fprintf(stderr, "B %3zu %-24s grid=%-9llu grp=%-4u bufs=%llu offs=",
                     i, q[i].name.c_str(), (unsigned long long)q[i].grid, q[i].group,
                     (unsigned long long)q[i].buffers.size());
        for (auto o : q[i].offsets) std::fprintf(stderr, "%llu ", (unsigned long long)o);
        std::fprintf(stderr, " args=");
        for (auto &a : q[i].args) {
          for (auto b : a) std::fprintf(stderr, "%02x", b);
          std::fprintf(stderr, " ");
        }
        std::fprintf(stderr, "\n");
      }
    }
  }
  return true;
}

/* ---- CPU mirror (debug bisect) ------------------------------------------- */

namespace {

void cpu_rmsnorm(const float *x, const float *w, uint32_t n, float eps, float *y) {
  double ss = 0.0;
  for (uint32_t i = 0; i < n; ++i) ss += double(x[i]) * double(x[i]);
  const float inv = float(1.0 / std::sqrt(ss / n + eps));
  for (uint32_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
}

void cpu_rope_neox(float *q, uint32_t n_heads, uint32_t hd, float pos, float theta) {
  static const bool gptj = [] {
    const char *e = getenv("AMG_ROPE_GPTJ");
    return e && e[0] == '1';
  }();
  for (uint32_t h = 0; h < n_heads; ++h) {
    for (uint32_t j = 0; j < hd / 2; ++j) {
      const float freq = std::pow(theta, -2.0 * double(j) / hd);
      const float p = pos * freq;
      const float f0 = std::cos(p), f1 = std::sin(p);
      if (gptj) {
        const uint32_t i0 = h * hd + 2 * j, i1 = i0 + 1;
        const float x0 = q[i0], x1 = q[i1];
        q[i0] = x0 * f0 - x1 * f1;
        q[i1] = x0 * f1 + x1 * f0;
      } else {
        const uint32_t i0 = h * hd + j, i1 = i0 + hd / 2;
        const float x0 = q[i0], x1 = q[i1];
        q[i0] = x0 * f0 - x1 * f1;
        q[i1] = x0 * f1 + x1 * f0;
      }
    }
  }
}

}  // namespace

bool forward_cpu(const ModelGraph &g, const ModelHyperparams &hp,
                  uint8_t *arena, const ForwardLayout &L, uint32_t token,
                  uint32_t pos, std::string *err,
                  std::vector<std::vector<float>> *snap) {
  const auto fail = [&](const std::string &m) {
    if (err) *err = m;
    return false;
  };
  const uint64_t A = L.act_base, W = L.weights_base;
  const uint64_t hidden64 = hp.embedding_length;
  const uint64_t ffn64 = hp.feed_forward_length;
  const uint64_t nq64 = hp.head_count * hp.head_dim();
  const uint64_t nkvq64 = hp.head_count_kv * hp.head_dim();
  const uint32_t hd = hp.head_dim();
  const float eps = float(hp.rms_eps);
  const float theta = float(hp.rope_freq_base ? hp.rope_freq_base : 1000000.0);

  std::vector<float> x(hidden64), h(hidden64), q(nq64), k(nkvq64), v(nkvq64),
      attn(nq64), o(hidden64), gate(ffn64), up(ffn64), act(ffn64),
      norm(hidden64), logits(hp.vocab_size);

  auto fp = [&](uint64_t slot) { return arena + A + slot; };

  /* Embedding: raw mmap src (the arena holds the repacked layout). */
  const TensorRef *embd = g.find("token_embd.weight");
  {
    const uint64_t k = embd->dims[0];
    uint64_t belem, bbytes;
    switch (embd->ggml_type) {
      case 8: belem = 32; bbytes = 34; break;
      case 12: belem = 256; bbytes = 144; break;
      case 14: belem = 256; bbytes = 210; break;
      case 0: belem = 1; bbytes = 4; break;
      case 1: belem = 1; bbytes = 2; break;
      default: return fail("unsupported embedding type");
    }
    const uint64_t row_bytes = k / belem * bbytes;
    if (!dequant_row(embd->ggml_type, embd->src + uint64_t(token) * row_bytes, k,
                     x.data())) {
      return fail("embedding dequant failed");
    }
    dbg("cpu x", x.data(), k);
  }

  /* Reference GEMV reading the RAW mmap rows (CPU mirror ground truth;
   * the GPU reads the repacked arena -- both must agree bit-for-bit
   * because the repack is lossless). */
  auto gemv = [&](const TensorRef *w, const float *xin, float *yout) -> bool {
    const uint64_t k = w->dims[0], rows = w->dims[1];
    uint64_t belem, bbytes;
    switch (w->ggml_type) {
      case 0: belem = 1; bbytes = 4; break;
      case 1: belem = 1; bbytes = 2; break;
      case 8: belem = 32; bbytes = 34; break;
      case 12: belem = 256; bbytes = 144; break;
      case 14: belem = 256; bbytes = 210; break;
      default: return fail("unsupported gemv type");
    }
    const uint64_t row_bytes = k / belem * bbytes;
    std::vector<float> wrow(k);
    for (uint64_t r = 0; r < rows; ++r) {
      dequant_row(w->ggml_type, w->src + r * row_bytes, k, wrow.data());
      float acc = 0.0f;
      for (uint64_t i = 0; i < k; ++i) acc += wrow[i] * xin[i];
      yout[r] = acc;
    }
    return true;
  };

  /* Expert-slice gemv: expert e's [rows x k] matrix is a slice of the
   * expert-major 3D tensor at src + e*(rows*row_bytes). */
  auto gemv_exp = [&](const TensorRef *w, uint64_t expert, uint64_t k,
                     uint64_t rows, const float *xin, float *yout) -> bool {
    uint64_t belem, bbytes;
    switch (w->ggml_type) {
      case 0: belem = 1; bbytes = 4; break;
      case 1: belem = 1; bbytes = 2; break;
      case 8: belem = 32; bbytes = 34; break;
      case 12: belem = 256; bbytes = 144; break;
      case 14: belem = 256; bbytes = 210; break;
      default: return fail("unsupported gemv type");
    }
    const uint64_t row_bytes = k / belem * bbytes;
    const uint8_t *esrc = w->src + expert * rows * row_bytes;
    std::vector<float> wrow(k);
    for (uint64_t r = 0; r < rows; ++r) {
      dequant_row(w->ggml_type, esrc + r * row_bytes, k, wrow.data());
      float acc = 0.0f;
      for (uint64_t i = 0; i < k; ++i) acc += wrow[i] * xin[i];
      yout[r] = acc;
    }
    return true;
  };

  for (uint32_t l = 0; l < hp.block_count; ++l) {
    const std::string p = "blk." + std::to_string(l) + ".";
    const TensorRef *an = g.find(p + "attn_norm.weight");
    const TensorRef *aq = g.find(p + "attn_q.weight");
    const TensorRef *ak = g.find(p + "attn_k.weight");
    const TensorRef *av = g.find(p + "attn_v.weight");
    const TensorRef *ao = g.find(p + "attn_output.weight");
    const TensorRef *aqn = g.find(p + "attn_q_norm.weight");
    const TensorRef *akn = g.find(p + "attn_k_norm.weight");
    const TensorRef *fn = g.find(p + "ffn_norm.weight");
    const TensorRef *fg = g.find(p + "ffn_gate.weight");
    const TensorRef *fu = g.find(p + "ffn_up.weight");
    const TensorRef *fd = g.find(p + "ffn_down.weight");
    const bool dense_ffn = hp.expert_count == 0;
    const TensorRef *gi = g.find(p + "ffn_gate_inp.weight");
    const TensorRef *ge = g.find(p + "ffn_gate_exps.weight");
    const TensorRef *ue = g.find(p + "ffn_up_exps.weight");
    const TensorRef *de = g.find(p + "ffn_down_exps.weight");
    if (!an || !aq || !ak || !av || !ao || !aqn || !akn || !fn ||
        (dense_ffn ? (!fg || !fu || !fd)
                   : (!gi || !ge || !ue || !de))) {
      return fail("missing tensors in layer " + std::to_string(l));
    }

    cpu_rmsnorm(x.data(), (const float *)(arena + W + an->arena_offset),
                uint32_t(hidden64), eps, h.data());
    if (l == 0) dbg("cpu h", h.data(), hidden64);
    if (!gemv(aq, h.data(), q.data())) return false;
    if (!gemv(ak, h.data(), k.data())) return false;
    if (!gemv(av, h.data(), v.data())) return false;
    if (l == 0) dbg("cpu q", q.data(), nq64);

    /* Qwen3 QK-norm: per-head RMSNorm over head_dim, shared [hd] weight */
    {
      const float *qw = (const float *)(arena + W + aqn->arena_offset);
      for (uint32_t hh = 0; hh < hp.head_count; ++hh) {
        cpu_rmsnorm(q.data() + hh * hd, qw, hd, eps, q.data() + hh * hd);
      }
      const float *kw = (const float *)(arena + W + akn->arena_offset);
      for (uint32_t hh = 0; hh < hp.head_count_kv; ++hh) {
        cpu_rmsnorm(k.data() + hh * hd, kw, hd, eps, k.data() + hh * hd);
      }
    }
    if (l == 0) dbg("cpu qkn", q.data(), nq64);

    cpu_rope_neox(q.data(), hp.head_count, hd, float(pos), theta);
    cpu_rope_neox(k.data(), hp.head_count_kv, hd, float(pos), theta);

    /* kv write */
    std::memcpy(arena + L.kv_k(l) + uint64_t(pos) * L.kv_row, k.data(),
                size_t(L.kv_row));
    std::memcpy(arena + L.kv_v(l) + uint64_t(pos) * L.kv_row, v.data(),
                size_t(L.kv_row));

    /* attention (GQA) */
    const uint32_t nq = hp.head_count, nkv = hp.head_count_kv;
    const float scale = 1.0f / std::sqrt(float(hd));
    const uint32_t npos = pos + 1;
    const float *kc = (const float *)(arena + L.kv_k(l));
    const float *vc = (const float *)(arena + L.kv_v(l));
    const uint32_t row = nkv * hd;
    for (uint32_t hh = 0; hh < nq; ++hh) {
      const uint32_t kvh = hh * nkv / nq;
      const float *qh = q.data() + hh * hd;
      std::vector<float> s(npos);
      float m = -1e30f;
      for (uint32_t j = 0; j < npos; ++j) {
        const float *kj = kc + (size_t)j * row + kvh * hd;
        float d = 0.0f;
        for (uint32_t i = 0; i < hd; ++i) d += qh[i] * kj[i];
        s[j] = d * scale;
        if (s[j] > m) m = s[j];
      }
      float den = 0.0f;
      for (uint32_t j = 0; j < npos; ++j) {
        s[j] = std::exp(s[j] - m);
        den += s[j];
      }
      float *oh = attn.data() + hh * hd;
      for (uint32_t i = 0; i < hd; ++i) oh[i] = 0.0f;
      for (uint32_t j = 0; j < npos; ++j) {
        const float *vj = vc + (size_t)j * row + kvh * hd;
        for (uint32_t i = 0; i < hd; ++i) oh[i] += s[j] * vj[i];
      }
      for (uint32_t i = 0; i < hd; ++i) oh[i] /= den;
    }

    if (!gemv(ao, attn.data(), o.data())) return false;
    for (uint64_t i = 0; i < hidden64; ++i) x[i] += o[i];

    /* ffn */
    cpu_rmsnorm(x.data(), (const float *)(arena + W + fn->arena_offset),
                uint32_t(hidden64), eps, h.data());
    if (!dense_ffn) {
      /* P3 MoE mirror (llama.cpp qwen3moe: softmax over all experts,
       * top-k, weights renormalized over the selection). */
      const uint32_t n_expert = hp.expert_count;
      const uint32_t topk = hp.expert_used_count;
      const uint32_t effn = hp.expert_feed_forward_length;
      std::vector<float> rlogits(n_expert);
      if (debug_dump() && l == 0) {
        dbg("cpu ffnh", h.data(), hidden64);
        dbg("cpu mlogits", rlogits.data(), n_expert);
      }
      if (!gemv(gi, h.data(), rlogits.data())) return false;
      if (debug_dump() && l == 0) {
        dbg("cpu mlogits", rlogits.data(), n_expert);
      }
      float m = -1e30f;
      for (uint32_t e = 0; e < n_expert; ++e) m = std::fmax(m, rlogits[e]);
      std::vector<float> probs(n_expert);
      float psum = 0.0f;
      for (uint32_t e = 0; e < n_expert; ++e) {
        probs[e] = std::exp(rlogits[e] - m);
        psum += probs[e];
      }
      /* normalize FIRST (llama.cpp ggml_soft_max), then the top-k weights
       * renormalize over the selection -- dividing already-normalized
       * probs by the raw-exp sum was the P3.1 bug: weights summed to
       * ~0.03 instead of 1.0. */
      for (uint32_t e = 0; e < n_expert; ++e) probs[e] /= psum;
      std::vector<uint32_t> ids(topk);
      std::vector<float> wts(topk);
      std::vector<char> taken(n_expert, 0);
      float wsum = 0.0f;
      for (uint32_t s = 0; s < topk; ++s) {
        uint32_t best = n_expert;
        for (uint32_t e = 0; e < n_expert; ++e) {
          if (!taken[e] && (best == n_expert || probs[e] > probs[best])) best = e;
        }
        taken[best] = 1;
        ids[s] = best;
        wts[s] = probs[best];
        wsum += probs[best];
      }
      for (uint32_t s = 0; s < topk; ++s) wts[s] /= wsum;
      if (debug_dump() && l == 0) {
        std::fprintf(stderr, "  cpu moe0 ids:");
        for (uint32_t s = 0; s < topk; ++s) {
          std::fprintf(stderr, " %u(%.4f)", ids[s], wts[s]);
        }
        std::fprintf(stderr, "\n");
      }
      /* expert slices: expert-major [k, rows, n_expert] */
      std::fill(o.begin(), o.end(), 0.0f);
      std::vector<float> egate(effn), eup(effn), eact(effn), edown(hidden64);
      for (uint32_t s = 0; s < topk; ++s) {
        const uint64_t k_g = ge->dims[0], rows_g = ge->dims[1];
        const uint64_t k_u = ue->dims[0], rows_u = ue->dims[1];
        const uint64_t k_d = de->dims[0], rows_d = de->dims[1];
        if (!gemv_exp(ge, ids[s], k_g, rows_g, h.data(), egate.data())) return false;
        if (!gemv_exp(ue, ids[s], k_u, rows_u, h.data(), eup.data())) return false;
        for (uint64_t i = 0; i < effn; ++i) {
          eact[i] = eup[i] * (egate[i] / (1.0f + std::exp(-double(egate[i]))));
        }
        if (!gemv_exp(de, ids[s], k_d, rows_d, eact.data(), edown.data())) return false;
        for (uint64_t i = 0; i < hidden64; ++i) o[i] += wts[s] * edown[i];
      }
    } else {
      if (!gemv(fg, h.data(), gate.data())) return false;
      if (!gemv(fu, h.data(), up.data())) return false;
      for (uint64_t i = 0; i < ffn64; ++i) {
        act[i] = up[i] * (gate[i] / (1.0f + std::exp(-double(gate[i]))));
      }
      if (!gemv(fd, act.data(), o.data())) return false;
    }
    for (uint64_t i = 0; i < hidden64; ++i) x[i] += o[i];

    if (snap) snap->push_back(x);
  }

  const TensorRef *on = g.find("output_norm.weight");
  const TensorRef *oh = g.find("output.weight");
  if (!on || !oh) return fail("missing final tensors");
  cpu_rmsnorm(x.data(), (const float *)(arena + W + on->arena_offset),
              uint32_t(hidden64), eps, norm.data());
  if (!gemv(oh, norm.data(), logits.data())) return false;

  std::memcpy(fp(L.logits), logits.data(), size_t(hp.vocab_size) * 4);
  /* also leave x in the arena slot for comparisons */
  std::memcpy(fp(L.x), x.data(), size_t(hidden64) * 4);
  (void)fp;
  return true;
}

}  // namespace amg
