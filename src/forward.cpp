#include "forward.hpp"

#include <cmath>
#include <cstring>

#include "dequant.hpp"

namespace amg {

namespace {

constexpr uint32_t kGroup = 128; /* threads per threadgroup for batched ops */

uint64_t align16(uint64_t x) { return (x + 15) & ~15ull; }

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
                  std::string *err, std::vector<std::vector<float>> *snap) {
  const auto fail = [&](const std::string &m) {
    if (err) *err = m;
    return false;
  };
  if (pos >= L.max_ctx) return fail("position beyond planned KV capacity");

  const uint64_t A = L.act_base;
  const uint64_t W = L.weights_base;
  const uint64_t aid = arena_id;
  const std::vector<uint64_t> zero_off;

  auto run = [&](const char *name, const std::vector<uint64_t> &bufs,
                 const std::vector<uint64_t> &offs,
                 const std::vector<std::pair<const void *, uint64_t>> &args,
                 uint64_t grid, uint32_t group) -> bool {
    return ctx.kernel_run_1d(name, bufs, offs, args, grid, group, err);
  };

  /* Weighted RMSNorm (single vector, weight length == n). */
  auto rmsnorm = [&](const TensorRef *w, uint64_t xin, uint64_t yout) -> bool {
    const uint32_t n = hp.embedding_length;
    const uint32_t one = 1;
    const float eps = float(hp.rms_eps);
    return run("amg_rmsnorm_multi_f32", {aid, aid, aid},
               {A + xin, W + w->arena_offset, A + yout},
               {{&n, 4}, {&one, 4}, {&eps, 4}, {&n, 4}}, kGroup, kGroup);
  };

  /* Qwen3 QK-norm: PER-HEAD RMSNorm over head_dim (llama.cpp reshapes Q to
   * {hd, n_head, n_tok} and ggml rms_norm sums over ne[0] == hd), with the
   * [hd] weight shared across heads. */
  auto rmsnorm_qk = [&](const TensorRef *w, uint64_t buf, uint32_t n_heads)
      -> bool {
    const float eps = float(hp.rms_eps);
    const uint32_t hd32 = hp.head_dim();
    return run("amg_rmsnorm_multi_f32", {aid, aid, aid},
               {A + buf, W + w->arena_offset, A + buf},
               {{&hd32, 4}, {&n_heads, 4}, {&eps, 4}, {&hd32, 4}},
               uint64_t(n_heads) * kGroup, kGroup);
  };

  /* Quantized GEMV: y[rows] = W(rows x k) * x(k). */
  auto gemv = [&](const TensorRef *w, uint64_t xin, uint64_t yout) -> bool {
    const uint32_t k = uint32_t(w->dims[0]);
    const uint32_t rows = uint32_t(w->dims[1]);
    const char *kname;
    switch (w->ggml_type) {
      case 8: kname = "amg_gemv_q8_0"; break;
      case 12: kname = "amg_gemv_q4_k"; break;
      case 14: kname = "amg_gemv_q6_k"; break;
      default:
        return fail("unsupported gemv weight type " +
                    std::to_string(w->ggml_type) + " for " + w->name);
    }
    return run(kname, {aid, aid, aid},
               {W + w->arena_offset, A + xin, A + yout},
               {{&k, 4}, {&rows, 4}}, (rows + 31) / 32 * 32, 32);
  };

  /* Embedding lookup (CPU v0: one row dequantized from the arena copy). */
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
    const uint8_t *src = arena + W + embd->arena_offset + uint64_t(token) * row_bytes;
    if (!dequant_row(embd->ggml_type, src, k,
                     reinterpret_cast<float *>(arena + A + L.x))) {
      return fail("embedding dequant failed");
    }
    dbg("gpu x", arena, A + L.x, k);
  }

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

  for (uint32_t l = 0; l < hp.block_count; ++l) {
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

    /* attention block */
    if (!rmsnorm(attn_norm, L.x, L.h)) return false;
    if (l == 0) dbg("gpu h", arena, A + L.h, hp.embedding_length);
    if (!gemv(attn_q, L.h, L.q)) return false;
    if (!gemv(attn_k, L.h, L.k)) return false;
    if (!gemv(attn_v, L.h, L.v)) return false;
    if (l == 0) dbg("gpu q", arena, A + L.q, hp.head_count * hd);

    if (!rmsnorm_qk(attn_q_norm, L.q, nq)) return false;
    if (!rmsnorm_qk(attn_k_norm, L.k, nkv)) return false;
    if (l == 0) dbg("gpu qkn", arena, A + L.q, hp.head_count * hd);

    if (!run("amg_rope_neox_f32", {aid}, {A + L.q},
             {{rope_q, 8}, {&posf, 4}, {&theta, 4}}, uint64_t(nq) * (hd / 2), 64)) {
      return false;
    }
    if (!run("amg_rope_neox_f32", {aid}, {A + L.k},
             {{rope_k, 8}, {&posf, 4}, {&theta, 4}}, uint64_t(nkv) * (hd / 2), 64)) {
      return false;
    }

    /* KV write (CPU memcpy v0; kernels complete synchronously) */
    const uint64_t row = L.kv_row;
    std::memcpy(arena + L.kv_k(l) + uint64_t(pos) * row, arena + A + L.k, size_t(row));
    std::memcpy(arena + L.kv_v(l) + uint64_t(pos) * row, arena + A + L.v, size_t(row));

    if (!run("amg_attn_gqa_simple_f32", {aid, aid, aid, aid},
             {A + L.q, L.kv_k(l), L.kv_v(l), A + L.attn},
             {{headcfg, 8}, {dims, 8}, {&scale, 4}}, (nq + 31) / 32 * 32, 32)) {
      return false;
    }
    if (l == 0) dbg("gpu attn", arena, A + L.attn, hp.head_count * hd);
    if (!gemv(attn_o, L.attn, L.o)) return false;
    if (l == 0) dbg("gpu o", arena, A + L.o, hp.embedding_length);

    const uint32_t hidden = hp.embedding_length;
    if (!run("amg_add_f32", {aid, aid, aid}, {A + L.x, A + L.o, A + L.x},
             {{&hidden, 4}}, (hidden + 31) / 32 * 32, 32)) {
      return false;
    }

    /* FFN block */
    if (!rmsnorm(ffn_norm, L.x, L.h)) return false;
    if (!gemv(ffn_gate, L.h, L.gate)) return false;
    if (!gemv(ffn_up, L.h, L.up)) return false;
    const uint32_t ffn = hp.feed_forward_length;
    if (!run("amg_swiglu_f32", {aid, aid, aid},
             {A + L.gate, A + L.up, A + L.act}, {{&ffn, 4}}, (ffn + 63) / 64 * 64, 64)) {
      return false;
    }
    if (!gemv(ffn_down, L.act, L.o)) return false;
    if (!run("amg_add_f32", {aid, aid, aid}, {A + L.x, A + L.o, A + L.x},
             {{&hidden, 4}}, (hidden + 31) / 32 * 32, 32)) {
      return false;
    }

    if (snap) {
      snap->emplace_back(reinterpret_cast<const float *>(arena + A + L.x),
                         reinterpret_cast<const float *>(arena + A + L.x) + hp.embedding_length);
    }
  }

  /* final norm + lm head */
  const TensorRef *out_norm = g.find("output_norm.weight");
  const TensorRef *out_head = g.find("output.weight");
  if (!out_norm || !out_head) return fail("missing final tensors");
  if (!rmsnorm(out_norm, L.x, L.norm)) return false;
  if (!gemv(out_head, L.norm, L.logits)) return false;
  return true;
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

  /* embedding */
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
    if (!dequant_row(embd->ggml_type, arena + W + embd->arena_offset +
                                              uint64_t(token) * row_bytes,
                     k, x.data())) {
      return fail("embedding dequant failed");
    }
    dbg("cpu x", x.data(), k);
  }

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
      dequant_row(w->ggml_type, arena + W + w->arena_offset + r * row_bytes, k,
                  wrow.data());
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
    if (!an || !aq || !ak || !av || !ao || !aqn || !akn || !fn || !fg || !fu || !fd) {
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
    if (!gemv(fg, h.data(), gate.data())) return false;
    if (!gemv(fu, h.data(), up.data())) return false;
    for (uint64_t i = 0; i < ffn64; ++i) {
      act[i] = up[i] * (gate[i] / (1.0f + std::exp(-double(gate[i]))));
    }
    if (!gemv(fd, act.data(), o.data())) return false;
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
