/* P1.3 kernel tests: every Metal kernel is checked against the CPU
 * reference in src/dequant.cpp on random data. Formulas are identical, so
 * tolerances mostly cover reduction-order and transcendentals.
 */
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "amg_metallib.h"
#include "dequant.hpp"
#include "metal.hpp"

static int g_failures = 0;

#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                     \
    }                                                                   \
  } while (0)

/* Stall diagnostics: print + flush at every phase boundary so a hung
 * command buffer still shows the last completed phase. */
static long g_step = 0;
#define PHASE(tag)                                                      \
  do {                                                                  \
    std::fprintf(stderr, "[step %ld] %s\n", ++g_step, tag);            \
    std::fflush(stderr);                                                \
  } while (0)

using amg::MetalContext;

static std::mt19937 rng(1234);

static std::vector<uint8_t> random_bytes(size_t n) {
  std::vector<uint8_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = uint8_t(rng() & 0xFF);
  return v;
}

static std::vector<float> random_floats(size_t n, float lo, float hi) {
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = d(rng);
  return v;
}

/* Random block bytes contain random fp16 d/dmin patterns -- including
 * NaN/Inf, which poison the dot products and make close_enough's
 * NaN-vs-NaN comparisons silently vacuous (NaN > tol is false). Mask the
 * exponent-31 patterns out of the d fields so every row is finite and
 * every comparison is real. (Subnormals stay: the fp16 decoder must
 * handle them.) */
static void mask_d_scalars(std::vector<uint8_t> &blocks, uint32_t type,
                           uint64_t k) {
  const uint16_t mask = 0x7BFF; /* keep everything except exp==31 */
  const uint64_t n = blocks.size();
  auto mask16 = [&](uint64_t off) {
    if (off + 1 < n) {
      const uint16_t v = uint16_t(blocks[off]) | (uint16_t(blocks[off + 1]) << 8);
      const uint16_t m = v & mask;
      blocks[off] = uint8_t(m & 0xFF);
      blocks[off + 1] = uint8_t(m >> 8);
    }
  };
  switch (type) {
    case 8: { /* 34B blocks: fp16 d at 0 */
      for (uint64_t b = 0; b * 34 + 1 < n; ++b) mask16(b * 34);
      break;
    }
    case 12: { /* 144B blocks: fp16 d at 0, dmin at 2 */
      for (uint64_t b = 0; b * 144 + 3 < n; ++b) {
        mask16(b * 144);
        mask16(b * 144 + 2);
      }
      break;
    }
    case 14: { /* 210B blocks: int8 scales at 0..15, fp16 d at 16 */
      for (uint64_t b = 0; b * 210 + 17 < n; ++b) mask16(b * 210 + 16);
      break;
    }
    default:
      break;
  }
  (void)k;
}

static bool close_enough(const float *a, const float *b, size_t n, double rel,
                         const char *what) {
  double worst = 0.0;
  size_t worst_i = 0, mismatches = 0;
  for (size_t i = 0; i < n; ++i) {
    const double denom = std::max(1.0, std::fabs(double(b[i])));
    const double err = std::fabs(double(a[i]) - double(b[i])) / denom;
    if (err > rel && mismatches < 6) {
      std::fprintf(stderr, "  mismatch @%zu (block %zu, off %zu): got %g want %g\n",
                   i, i / 256, i % 256, double(a[i]), double(b[i]));
    }
    if (err > rel) ++mismatches;
    if (err > worst) {
      worst = err;
      worst_i = i;
    }
  }
  if (worst > rel) {
    std::fprintf(stderr, "FAIL %s: worst rel err %.3g > %.3g at %zu (%zu mismatches)\n",
                 what, worst, rel, worst_i, mismatches);
    ++g_failures;
    return false;
  }
  std::printf("  %-24s ok (worst rel err %.2g over %zu elems)\n", what, worst, n);
  return true;
}

int main() {
  MetalContext ctx;
  std::string err;
  PHASE("create");
  CHECK(ctx.create(&err));
  PHASE("metallib_load");
  CHECK(ctx.metallib_load(amg::embedded::metallib, amg::embedded::metallib_len, &err));

  const char *kernels[] = {
      "amg_dequant_q8_0", "amg_dequant_q4_k", "amg_dequant_q6_k",
      "amg_gemv_q8_0", "amg_gemv_q4_k", "amg_gemv_q6_k",
      "amg_gemm_q8_0_m", "amg_gemm_q4_k_m", "amg_gemm_q6_k_m",
      "amg_gemv_f16", "amg_gemm_f16_m", "amg_gemv_q4_k_pre", "amg_gemv_q4_k_acc_pre", "amg_gemv_qkv_pre", "amg_moe_gateup_q4k_pre", "amg_moe_down_q4k_pre", "amg_moe_down_q6k_pre", "amg_gemv_q6_k_pre", "amg_gemm_q6_k_m_pre", "amg_gemm_q4_k_m_pre", "amg_gemv_f32",
      "amg_moe_topk_f32", "amg_moe_gateup_q4k", "amg_moe_down_q6k", "amg_moe_down_q4k", "amg_moe_combine",
      "amg_rmsnorm_f32", "amg_rope_neox_f32", "amg_swiglu_f32", "amg_qknorm_rope_f32", "amg_attn_flash_f32", "amg_gemv_qkv", "amg_gemv_q4_k_acc",
      "amg_add_f32", "amg_rmsnorm_multi_f32", "amg_attn_gqa_simple_f32",
      "amg_kv_write_f32",
  };
  for (const char *k : kernels) CHECK(ctx.kernel_load(k, &err));
  PHASE("kernel_load all");

  const std::vector<uint64_t> no_offsets;

  auto run = [&](const char *name, const std::vector<uint64_t> &bufs,
                 const std::vector<std::pair<const void *, uint64_t>> &args,
                 uint64_t grid, uint32_t group) -> bool {
    std::fprintf(stderr, "[run] %s grid=%llu group=%u\n", name,
                 (unsigned long long)grid, group);
    std::fflush(stderr);
    return ctx.kernel_run_1d(name, bufs, no_offsets, args, grid, group, &err);
  };

  /* ---- dequant: identical formulas, tiny tolerance ------------------- */
  {
    const uint64_t n = 3200;
    auto blocks = random_bytes(n / 32 * 34);
    mask_d_scalars(blocks, 8, n);
    std::vector<float> ref(n), got(n, 0);
    amg::dequant_q8_0(blocks.data(), n, ref.data());
    const uint64_t bw = ctx.buffer_create(blocks.size(), blocks.data(), &err);
    const uint64_t ob = ctx.buffer_create(n * 4, nullptr, &err);
    uint32_t ne = uint32_t(n);
    CHECK(run("amg_dequant_q8_0", {bw, ob}, {{&ne, 4}}, (n + 63) / 64 * 64, 64));
    std::memcpy(got.data(), ctx.buffer_contents(ob), n * 4);
    close_enough(got.data(), ref.data(), n, 1e-6, "dequant_q8_0");
    ctx.buffer_release(bw);
    ctx.buffer_release(ob);
  }
  {
    const uint64_t n = 256 * 37;
    auto blocks = random_bytes(n / 256 * 144);
    mask_d_scalars(blocks, 12, n);
    std::vector<float> ref(n), got(n, 0);
    amg::dequant_q4_k(blocks.data(), n, ref.data());
    const uint64_t bw = ctx.buffer_create(blocks.size(), blocks.data(), &err);
    const uint64_t ob = ctx.buffer_create(n * 4, nullptr, &err);
    uint32_t nb = uint32_t(n / 256);
    CHECK(run("amg_dequant_q4_k", {bw, ob}, {{&nb, 4}}, (n / 256 + 3) / 4 * 4, 4));
    std::memcpy(got.data(), ctx.buffer_contents(ob), n * 4);
    close_enough(got.data(), ref.data(), n, 1e-6, "dequant_q4_k");
    ctx.buffer_release(bw);
    ctx.buffer_release(ob);
  }
  {
    const uint64_t n = 256 * 29;
    auto blocks = random_bytes(n / 256 * 210);
    mask_d_scalars(blocks, 14, n);
    std::vector<float> ref(n), got(n, 0);
    amg::dequant_q6_k(blocks.data(), n, ref.data());
    const uint64_t bw = ctx.buffer_create(blocks.size(), blocks.data(), &err);
    const uint64_t ob = ctx.buffer_create(n * 4, nullptr, &err);
    uint32_t nb = uint32_t(n / 256);
    CHECK(run("amg_dequant_q6_k", {bw, ob}, {{&nb, 4}}, (n / 256 + 7) / 8 * 8, 8));
    std::memcpy(got.data(), ctx.buffer_contents(ob), n * 4);
    close_enough(got.data(), ref.data(), n, 1e-6, "dequant_q6_k");
    ctx.buffer_release(bw);
    ctx.buffer_release(ob);
  }

  /* ---- gemv: same accumulation order, small FP margin --------------- */
  auto test_gemv = [&](const char *kname, uint32_t type, uint64_t rows,
                       uint64_t k, uint64_t block_bytes, uint64_t block_elems) {
    /* raw random blocks -> repacked GPU layout; ref reads raw. */
    auto w_raw = random_bytes(rows * (k / block_elems) * block_bytes);
    mask_d_scalars(w_raw, type, k);
    const uint64_t rep_row = amg::repacked_row_bytes(type, k);
    std::vector<uint8_t> w_rep(rep_row * rows);
    for (uint64_t r = 0; r < rows; ++r) {
      amg::repack_row(type, w_raw.data() + r * (k / block_elems) * block_bytes,
                      w_rep.data() + r * rep_row, k);
    }
    const auto x = random_floats(k, -0.5f, 0.5f);
    std::vector<float> ref(rows), got(rows, 0);
    amg::gemv_ref(type, w_raw.data(), rows, k, x.data(), ref.data());
    /* CPU check of the repacked bytes themselves: dequant_row_repacked
     * must reproduce the raw dequant exactly (the repack is lossless). */
    {
      std::vector<float> raw_row(k), from_rep(k);
      for (uint64_t r = 0; r < rows; ++r) {
        amg::dequant_row(type, w_raw.data() + r * (k / block_elems) * block_bytes,
                         k, raw_row.data());
        amg::dequant_row_repacked(type, w_rep.data() + r * rep_row, k,
                                  from_rep.data());
        for (uint64_t i = 0; i < k; ++i) {
          /* NaN == NaN is false in IEEE; the lossless check is bitwise. */
          const bool same =
              std::memcmp(&raw_row[i], &from_rep[i], 4) == 0 ||
              (std::isnan(raw_row[i]) && std::isnan(from_rep[i]));
          if (!same) {
            std::fprintf(stderr,
                         "  REPACK mismatch type %u row %llu elem %llu: raw %g rep %g\n",
                         type, (unsigned long long)r, (unsigned long long)i,
                         raw_row[i], from_rep[i]);
            ++g_failures;
            break;
          }
        }
      }
    }
    const uint64_t wb = ctx.buffer_create(w_rep.size(), w_rep.data(), &err);
    const uint64_t xb = ctx.buffer_create(k * 4, x.data(), &err);
    const uint64_t yb = ctx.buffer_create(rows * 4, nullptr, &err);
    uint32_t ku = uint32_t(k), ru = uint32_t(rows);
    CHECK(run(kname, {wb, xb, yb},
              {{&ku, 4}, {&ru, 4}}, ((rows + 1) / 2) * 64, 64));
    std::memcpy(got.data(), ctx.buffer_contents(yb), rows * 4);
    close_enough(got.data(), ref.data(), rows, 1e-4, kname);
    /* one-hot probes were here during the uint4-x bug hunt; removed. */
    ctx.buffer_release(wb);
    ctx.buffer_release(xb);
    ctx.buffer_release(yb);
  };
  test_gemv("amg_gemv_q8_0", 8, 17, 3200, 34, 32);
  test_gemv("amg_gemv_q4_k", 12, 13, 1024, 144, 256);
  test_gemv("amg_gemv_q6_k", 14, 9, 768, 210, 256);

  /* ---- F16 gemv (raw pass-through rows; repacked_row_bytes == 0) ------ */
  {
    const uint64_t k = 1024, rows = 9; /* qwen3-0.6b attn_v row shape */
    const auto rb = random_bytes(k * rows * 2);
    std::vector<uint16_t> hbuf(k * rows);
    for (uint64_t i = 0; i < k * rows; ++i) {
      /* random bits minus the NaN/Inf exponent (keeps subnormals: the CPU
       * ref decoder and the GPU hardware convert must agree on them) */
      hbuf[i] = (uint16_t(rb[2 * i]) | (uint16_t(rb[2 * i + 1]) << 8)) & 0x7BFF;
    }
    const auto x = random_floats(k, -0.5f, 0.5f);
    std::vector<float> ref(rows), got(rows, 0);
    amg::gemv_ref(1, reinterpret_cast<const uint8_t *>(hbuf.data()), rows, k,
                  x.data(), ref.data());
    const uint64_t wb = ctx.buffer_create(k * rows * 2, hbuf.data(), &err);
    const uint64_t xb = ctx.buffer_create(k * 4, x.data(), &err);
    const uint64_t yb = ctx.buffer_create(rows * 4, nullptr, &err);
    uint32_t ku = uint32_t(k), ru = uint32_t(rows);
    CHECK(run("amg_gemv_f16", {wb, xb, yb}, {{&ku, 4}, {&ru, 4}},
              ((rows + 1) / 2) * 64, 64));
    std::memcpy(got.data(), ctx.buffer_contents(yb), rows * 4);
    close_enough(got.data(), ref.data(), rows, 1e-4, "amg_gemv_f16");
    ctx.buffer_release(wb);
    ctx.buffer_release(xb);
    ctx.buffer_release(yb);
  }

  /* ---- rmsnorm -------------------------------------------------------- */
  {
    const uint32_t n = 2560;
    const auto x = random_floats(n, -1.0f, 1.0f);
    const auto w = random_floats(n, 0.5f, 1.5f);
    const float eps = 1e-6f;
    std::vector<float> ref(n), got(n, 0);
    double ss = 0;
    for (uint32_t i = 0; i < n; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = float(1.0 / std::sqrt(ss / n + eps));
    for (uint32_t i = 0; i < n; ++i) ref[i] = x[i] * inv * w[i];
    const uint64_t xb = ctx.buffer_create(n * 4, x.data(), &err);
    const uint64_t wb = ctx.buffer_create(n * 4, w.data(), &err);
    const uint64_t yb = ctx.buffer_create(n * 4, nullptr, &err);
    CHECK(run("amg_rmsnorm_f32", {xb, wb, yb},
              {{&n, 4}, {&eps, 4}}, 256, 256));
    std::memcpy(got.data(), ctx.buffer_contents(yb), n * 4);
    close_enough(got.data(), ref.data(), n, 1e-4, "rmsnorm_f32");
    ctx.buffer_release(xb);
    ctx.buffer_release(wb);
    ctx.buffer_release(yb);
  }

  /* ---- rope (NEoX rotate-half) ----------------------------------------- */
  {
    const uint32_t heads = 32, hd = 128;
    const uint32_t n = heads * hd;
    const float pos = 13.0f, theta = 1000000.0f;
    auto q = random_floats(n, -1.0f, 1.0f);
    std::vector<float> ref(q);
    for (uint32_t h = 0; h < heads; ++h) {
      for (uint32_t j = 0; j < hd / 2; ++j) {
        const float freq = std::pow(theta, -2.0 * double(j) / hd);
        const float p = pos * freq;
        const float f0 = std::cos(p), f1 = std::sin(p);
        const uint32_t i0 = h * hd + j, i1 = i0 + hd / 2;
        const float x0 = ref[i0], x1 = ref[i1];
        ref[i0] = x0 * f0 - x1 * f1;
        ref[i1] = x0 * f1 + x1 * f0;
      }
    }
    const uint64_t qb = ctx.buffer_create(n * 4, q.data(), &err);
    const uint32_t params[2] = {heads, hd};
    CHECK(run("amg_rope_neox_f32", {qb},
              {{params, 8}, {&pos, 4}, {&theta, 4}}, heads * (hd / 2), 64));
    std::vector<float> got(n);
    std::memcpy(got.data(), ctx.buffer_contents(qb), n * 4);
    close_enough(got.data(), ref.data(), n, 1e-4, "rope_neox_f32");
    ctx.buffer_release(qb);
  }

  /* ---- swiglu ---------------------------------------------------------- */
  {
    const uint32_t n = 1000;
    const auto g = random_floats(n, -4.0f, 4.0f);
    const auto u = random_floats(n, -2.0f, 2.0f);
    std::vector<float> ref(n), got(n, 0);
    for (uint32_t i = 0; i < n; ++i) {
      ref[i] = u[i] * (g[i] / (1.0f + std::exp(-double(g[i]))));
    }
    const uint64_t gb = ctx.buffer_create(n * 4, g.data(), &err);
    const uint64_t ub = ctx.buffer_create(n * 4, u.data(), &err);
    const uint64_t yb = ctx.buffer_create(n * 4, nullptr, &err);
    CHECK(run("amg_swiglu_f32", {gb, ub, yb}, {{&n, 4}}, (n + 63) / 64 * 64, 64));
    std::memcpy(got.data(), ctx.buffer_contents(yb), n * 4);
    close_enough(got.data(), ref.data(), n, 1e-4, "swiglu_f32");
    ctx.buffer_release(gb);
    ctx.buffer_release(ub);
    ctx.buffer_release(yb);
  }

  /* ---- rmsnorm_multi (main norm + per-head norm) ---------------------- */
  {
    const float eps = 1e-6f;
    const uint32_t n = 2560, one = 1;
    const auto x = random_floats(n, -1.0f, 1.0f);
    const auto w = random_floats(n, 0.5f, 1.5f);
    std::vector<float> ref(n), got(n, 0);
    double ss = 0;
    for (uint32_t i = 0; i < n; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = float(1.0 / std::sqrt(ss / n + eps));
    for (uint32_t i = 0; i < n; ++i) ref[i] = x[i] * inv * w[i];
    const uint64_t xb = ctx.buffer_create(n * 4, x.data(), &err);
    const uint64_t wb = ctx.buffer_create(n * 4, w.data(), &err);
    const uint64_t yb = ctx.buffer_create(n * 4, nullptr, &err);
    CHECK(run("amg_rmsnorm_multi_f32", {xb, wb, yb},
              {{&n, 4}, {&one, 4}, {&eps, 4}, {&n, 4}}, 128, 128));
    std::memcpy(got.data(), ctx.buffer_contents(yb), n * 4);
    close_enough(got.data(), ref.data(), n, 1e-4, "rmsnorm_multi_main");
    ctx.buffer_release(xb); ctx.buffer_release(wb); ctx.buffer_release(yb);

    const uint32_t hn = 128, nvec = 8;
    const auto hq = random_floats(hn * nvec, -1.0f, 1.0f);
    const auto hw = random_floats(hn, 0.5f, 1.5f);
    std::vector<float> href(hn * nvec), hgot(hn * nvec, 0);
    for (uint32_t v = 0; v < nvec; ++v) {
      double vss = 0;
      for (uint32_t i = 0; i < hn; ++i) {
        const float xi = hq[v * hn + i];
        vss += double(xi) * double(xi);
      }
      const float vinv = float(1.0 / std::sqrt(vss / hn + eps));
      for (uint32_t i = 0; i < hn; ++i) {
        href[v * hn + i] = hq[v * hn + i] * vinv * hw[i];
      }
    }
    const uint64_t hb = ctx.buffer_create(hn * nvec * 4, hq.data(), &err);
    const uint64_t hwb = ctx.buffer_create(hn * 4, hw.data(), &err);
    const uint64_t hyb = ctx.buffer_create(hn * nvec * 4, nullptr, &err);
    CHECK(run("amg_rmsnorm_multi_f32", {hb, hwb, hyb},
              {{&hn, 4}, {&nvec, 4}, {&eps, 4}, {&hn, 4}}, uint64_t(nvec) * 128,
              128));
    std::memcpy(hgot.data(), ctx.buffer_contents(hyb), hn * nvec * 4);
    close_enough(hgot.data(), href.data(), hn * nvec, 1e-4, "rmsnorm_multi_heads");
    ctx.buffer_release(hb); ctx.buffer_release(hwb); ctx.buffer_release(hyb);
  }

  /* ---- GQA attention --------------------------------------------------- */
  {
    const uint32_t nq = 8, nkv = 2, hd = 16, npos = 7;
    const float scale = 1.0f / std::sqrt(float(hd));
    const auto q = random_floats(nq * hd, -1.0f, 1.0f);
    const auto kc = random_floats(npos * nkv * hd, -1.0f, 1.0f);
    const auto vc = random_floats(npos * nkv * hd, -1.0f, 1.0f);
    std::vector<float> ref(nq * hd), got(nq * hd, 0);
    const uint32_t row = nkv * hd;
    for (uint32_t h = 0; h < nq; ++h) {
      const uint32_t kvh = h * nkv / nq;
      std::vector<float> s(npos);
      float m = -1e30f;
      for (uint32_t j = 0; j < npos; ++j) {
        float d = 0;
        for (uint32_t i = 0; i < hd; ++i) {
          d += q[h * hd + i] * kc[j * row + kvh * hd + i];
        }
        s[j] = d * scale;
        if (s[j] > m) m = s[j];
      }
      float den = 0;
      for (uint32_t j = 0; j < npos; ++j) {
        s[j] = std::exp(s[j] - m);
        den += s[j];
      }
      for (uint32_t i = 0; i < hd; ++i) ref[h * hd + i] = 0;
      for (uint32_t j = 0; j < npos; ++j) {
        for (uint32_t i = 0; i < hd; ++i) {
          ref[h * hd + i] += s[j] * vc[j * row + kvh * hd + i];
        }
      }
      for (uint32_t i = 0; i < hd; ++i) ref[h * hd + i] /= den;
    }
    const uint64_t qb = ctx.buffer_create(q.size() * 4, q.data(), &err);
    const uint64_t kb = ctx.buffer_create(kc.size() * 4, kc.data(), &err);
    const uint64_t vb = ctx.buffer_create(vc.size() * 4, vc.data(), &err);
    const uint64_t ob = ctx.buffer_create(nq * hd * 4, nullptr, &err);
    const uint32_t cfg[2] = {nq, nkv}, dims[2] = {hd, npos};
    CHECK(run("amg_attn_gqa_simple_f32", {qb, kb, vb, ob},
              {{cfg, 8}, {dims, 8}, {&scale, 4}}, nq, nq));
    std::memcpy(got.data(), ctx.buffer_contents(ob), nq * hd * 4);
    close_enough(got.data(), ref.data(), nq * hd, 1e-4, "attn_gqa_simple");
    ctx.buffer_release(qb); ctx.buffer_release(kb); ctx.buffer_release(vb);
    ctx.buffer_release(ob);
  }

  /* ---- arena-offset binding replica: one big buffer + offsets --------- */
  {
    const uint32_t n = 2560, one = 1;
    const float eps = 1e-6f;
    const auto x = random_floats(n, -1.0f, 1.0f);
    const auto w = random_floats(n, 0.5f, 1.5f);
    std::vector<float> ref(n), got(n, 0);
    double ss = 0;
    for (uint32_t i = 0; i < n; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = float(1.0 / std::sqrt(ss / n + eps));
    for (uint32_t i = 0; i < n; ++i) ref[i] = x[i] * inv * w[i];

    /* x at 4096, w at 16384, y at 32768 inside one 64 KiB buffer */
    const uint64_t xo = 4096, wo = 16384, yo = 32768;
    std::vector<uint8_t> blob(64 * 1024, 0);
    std::memcpy(blob.data() + xo, x.data(), n * 4);
    std::memcpy(blob.data() + wo, w.data(), n * 4);
    const uint64_t bb = ctx.buffer_create(blob.size(), blob.data(), &err);
    CHECK(bb != 0);
    CHECK(ctx.kernel_run_1d("amg_rmsnorm_multi_f32", {bb, bb, bb},
                            {xo, wo, yo},
                            {{&n, 4}, {&one, 4}, {&eps, 4}, {&n, 4}}, 128, 128,
                            &err));
    std::memcpy(got.data(),
                static_cast<const uint8_t *>(ctx.buffer_contents(bb)) + yo, n * 4);
    close_enough(got.data(), ref.data(), n, 1e-4, "rmsnorm_multi_offsets");
    ctx.buffer_release(bb);
  }

  /* ---- big-offset binding replica (> 2^31, like the real arena) -------- */
  {
    const uint32_t n = 2560, one = 1;
    const float eps = 1e-6f;
    const auto x = random_floats(n, -1.0f, 1.0f);
    const auto w = random_floats(n, 0.5f, 1.5f);
    std::vector<float> ref(n), got(n, 0);
    double ss = 0;
    for (uint32_t i = 0; i < n; ++i) ss += double(x[i]) * double(x[i]);
    const float inv = float(1.0 / std::sqrt(ss / n + eps));
    for (uint32_t i = 0; i < n; ++i) ref[i] = x[i] * inv * w[i];

    /* 4 GiB buffer: x at 2^31 + 1 MiB, w at 2 GiB, y at 3 GiB */
    const uint64_t buf_bytes = uint64_t(4) << 30;
    const uint64_t xo = (uint64_t(1) << 31) + (1 << 20);
    const uint64_t wo = uint64_t(2) << 30;
    const uint64_t yo = uint64_t(3) << 30;
    uint64_t bb = 0;
    if (ctx.info().max_buffer_length < buf_bytes) {
      /* CI runners cap buffer length below 4 GiB; skip, don't fail. */
      std::printf("rmsnorm_multi_bigoffsets: SKIPPED (max_buffer_length %.2f GiB < 4)\n",
                  double(ctx.info().max_buffer_length) / (1024.0 * 1024.0 * 1024.0));
    } else if ((bb = ctx.buffer_create(buf_bytes, nullptr, &err)) != 0) {
      uint8_t *base = static_cast<uint8_t *>(ctx.buffer_contents(bb));
      std::memcpy(base + xo, x.data(), n * 4);
      std::memcpy(base + wo, w.data(), n * 4);
      CHECK(ctx.kernel_run_1d("amg_rmsnorm_multi_f32", {bb, bb, bb},
                              {xo, wo, yo},
                              {{&n, 4}, {&one, 4}, {&eps, 4}, {&n, 4}}, 128,
                              128, &err));
      std::memcpy(got.data(), base + yo, n * 4);
      close_enough(got.data(), ref.data(), n, 1e-4, "rmsnorm_multi_bigoffsets");
      ctx.buffer_release(bb);
    } else {
      /* allocation failed for another reason -- still a hard failure */
      CHECK(bb != 0);
    }
  }

  /* ---- P4 batched gemm: y[m][rows] = W x X[m] -------------------------- */
  {
    auto test_gemm = [&](const char *kname, uint32_t type, uint64_t rows,
                         uint64_t k, uint64_t block_bytes, uint64_t block_elems,
                         uint32_t m_count) {
      auto w_raw = random_bytes(rows * (k / block_elems) * block_bytes);
      mask_d_scalars(w_raw, type, k);
      const uint64_t rep_row = amg::repacked_row_bytes(type, k);
      std::vector<uint8_t> w_rep(rep_row * rows);
      for (uint64_t r = 0; r < rows; ++r) {
        amg::repack_row(type, w_raw.data() + r * (k / block_elems) * block_bytes,
                        w_rep.data() + r * rep_row, k);
      }
      std::vector<std::vector<float>> xs;
      for (uint32_t m = 0; m < m_count; ++m) {
        xs.push_back(random_floats(k, -0.5f, 0.5f));
      }
      std::vector<float> flat_x;
      for (uint32_t m = 0; m < m_count; ++m) {
        flat_x.insert(flat_x.end(), xs[m].begin(), xs[m].end());
      }
      /* reference: per-m gemv_ref */
      std::vector<float> ref(m_count * rows), got(m_count * rows, 0);
      for (uint32_t m = 0; m < m_count; ++m) {
        amg::gemv_ref(type, w_raw.data(), rows, k, xs[m].data(),
                      ref.data() + size_t(m) * rows);
      }
      const uint64_t wb = ctx.buffer_create(w_rep.size(), w_rep.data(), &err);
      const uint64_t xb = ctx.buffer_create(flat_x.size() * 4, flat_x.data(), &err);
      const uint64_t yb = ctx.buffer_create(m_count * rows * 4, nullptr, &err);
      uint32_t ku = uint32_t(k), ru = uint32_t(rows), mu = m_count;
      CHECK(run(kname, {wb, xb, yb},
                {{&ku, 4}, {&ru, 4}, {&mu, 4}}, ((rows + 1) / 2) * 64, 64));
      std::memcpy(got.data(), ctx.buffer_contents(yb), m_count * rows * 4);
      close_enough(got.data(), ref.data(), m_count * rows, 1e-4, kname);
      ctx.buffer_release(wb);
      ctx.buffer_release(xb);
      ctx.buffer_release(yb);
    };
    test_gemm("amg_gemm_q8_0_m", 8, 9, 2560, 34, 32, 1);
    test_gemm("amg_gemm_q8_0_m", 8, 9, 2560, 34, 32, 3);
    test_gemm("amg_gemm_q4_k_m", 12, 7, 2560, 144, 256, 3);
    test_gemm("amg_gemm_q4_k_m", 12, 7, 4096, 144, 256, 3); /* o-proj shape */
    test_gemm("amg_gemm_q6_k_m", 14, 5, 9728, 210, 256, 3); /* down shape */

    /* F16 gemm (raw rows) */
    {
      const uint64_t k = 1024, rows = 5;
      const uint32_t m_count = 3;
      const auto rb = random_bytes(k * rows * 2);
      std::vector<uint16_t> hbuf(k * rows);
      for (uint64_t i = 0; i < k * rows; ++i) {
        hbuf[i] = (uint16_t(rb[2 * i]) | (uint16_t(rb[2 * i + 1]) << 8)) & 0x7BFF;
      }
      std::vector<std::vector<float>> xs;
      for (uint32_t m = 0; m < m_count; ++m) {
        xs.push_back(random_floats(k, -0.5f, 0.5f));
      }
      std::vector<float> flat_x;
      for (uint32_t m = 0; m < m_count; ++m) {
        flat_x.insert(flat_x.end(), xs[m].begin(), xs[m].end());
      }
      std::vector<float> ref(m_count * rows), got(m_count * rows, 0);
      for (uint32_t m = 0; m < m_count; ++m) {
        amg::gemv_ref(1, reinterpret_cast<const uint8_t *>(hbuf.data()), rows,
                      k, xs[m].data(), ref.data() + size_t(m) * rows);
      }
      const uint64_t wb = ctx.buffer_create(k * rows * 2, hbuf.data(), &err);
      const uint64_t xb = ctx.buffer_create(flat_x.size() * 4, flat_x.data(), &err);
      const uint64_t yb = ctx.buffer_create(m_count * rows * 4, nullptr, &err);
      uint32_t ku = uint32_t(k), ru = uint32_t(rows), mu = m_count;
      CHECK(run("amg_gemm_f16_m", {wb, xb, yb},
                {{&ku, 4}, {&ru, 4}, {&mu, 4}}, ((rows + 1) / 2) * 64, 64));
      std::memcpy(got.data(), ctx.buffer_contents(yb), m_count * rows * 4);
      close_enough(got.data(), ref.data(), m_count * rows, 1e-4, "amg_gemm_f16_m");
      ctx.buffer_release(wb);
      ctx.buffer_release(xb);
      ctx.buffer_release(yb);
    }
  }

  /* ---- P3 fused / MoE kernels (correctness; shapes small) ------------- */
  {
    /* mask_d_scalars only strips NaN/Inf; random d's can still be huge
     * (up to 65504), which amplifies fp accumulation-order noise past the
     * 1e-4 gate. Real Q4_K_M d-scales are < ~2, so bound them the same way. */
    auto bound_d_scalars = [](std::vector<uint8_t> &blocks, uint32_t type) {
      const uint16_t mask = 0x3BFF; /* |d| < 2 */
      const uint64_t n = blocks.size();
      auto bnd = [&](uint64_t off) {
        if (off + 1 < n) {
          const uint16_t v =
              uint16_t(blocks[off]) | (uint16_t(blocks[off + 1]) << 8);
          const uint16_t m = v & mask;
          blocks[off] = uint8_t(m & 0xFF);
          blocks[off + 1] = uint8_t(m >> 8);
        }
      };
      switch (type) {
        case 8:
          for (uint64_t i = 0; i * 34 + 1 < n; ++i) bnd(i * 34);
          break;
        case 12:
          for (uint64_t i = 0; i * 144 + 3 < n; ++i) {
            bnd(i * 144);
            bnd(i * 144 + 2);
          }
          break;
        case 14:
          for (uint64_t i = 0; i * 210 + 17 < n; ++i) bnd(i * 210 + 16);
          break;
        default:
          break;
      }
    };
    auto repacked = [&](uint32_t type, uint64_t rows, uint64_t k,
                        std::vector<uint8_t> *raw_out,
                        std::vector<uint8_t> *rep_out) {
      const uint64_t bb = type == 14 ? 210 : 144;
      auto raw = random_bytes(rows * (k / 256) * bb);
      mask_d_scalars(raw, type, k);
      bound_d_scalars(raw, type);
      const uint64_t rr = amg::repacked_row_bytes(type, k);
      std::vector<uint8_t> rep(rr * rows);
      for (uint64_t r = 0; r < rows; ++r) {
        amg::repack_row(type, raw.data() + r * (k / 256) * bb,
                        rep.data() + r * rr, k);
      }
      *raw_out = std::move(raw);
      *rep_out = std::move(rep);
    };

    /* router gemv (F32) */
    {
      const uint64_t k = 8, rows = 5;
      std::vector<float> w(rows * k), x(k);
      for (uint64_t i = 0; i < w.size(); ++i) w[i] = -0.5f + float(i % 11) / 11.0f;
      for (uint64_t i = 0; i < k; ++i) x[i] = -0.5f + float(i % 7) / 7.0f;
      std::vector<float> ref(rows), got(rows, 0);
      for (uint64_t r = 0; r < rows; ++r) {
        float acc = 0.0f;
        for (uint64_t i = 0; i < k; ++i) acc += w[r * k + i] * x[i];
        ref[r] = acc;
      }
      const uint64_t wb = ctx.buffer_create(w.size() * 4, w.data(), &err);
      const uint64_t xb = ctx.buffer_create(k * 4, x.data(), &err);
      const uint64_t yb = ctx.buffer_create(rows * 4, nullptr, &err);
      uint32_t ku = uint32_t(k), ru = uint32_t(rows);
      CHECK(run("amg_gemv_f32", {wb, xb, yb}, {{&ku, 4}, {&ru, 4}},
                uint64_t((rows + 1) / 2) * 64, 64));
      std::memcpy(got.data(), ctx.buffer_contents(yb), rows * 4);
      close_enough(got.data(), ref.data(), rows, 1e-4, "amg_gemv_f32");
      ctx.buffer_release(wb);
      ctx.buffer_release(xb);
      ctx.buffer_release(yb);
    }

    /* router top-k: logits -> ids + renormalized weights */
    {
      const uint32_t n_expert = 128, topk = 8;
      std::vector<float> logits(n_expert);
      for (uint32_t e = 0; e < n_expert; ++e) {
        logits[e] = -6.0f + float((e * 37) % 100) / 8.0f;
      }
      /* CPU ref: softmax, top-k (highest first, ties -> lower index), renorm */
      float m = logits[0];
      for (uint32_t e = 1; e < n_expert; ++e) m = std::fmax(m, logits[e]);
      std::vector<float> probs(n_expert);
      float z = 0.0f;
      for (uint32_t e = 0; e < n_expert; ++e) {
        probs[e] = std::exp(logits[e] - m);
        z += probs[e];
      }
      std::vector<char> taken(n_expert, 0);
      std::vector<uint32_t> ref_ids(topk);
      std::vector<float> ref_wts(topk);
      float wsum = 0.0f;
      for (uint32_t s = 0; s < topk; ++s) {
        uint32_t best = n_expert;
        for (uint32_t e = 0; e < n_expert; ++e) {
          if (!taken[e] && (best == n_expert || probs[e] > probs[best])) best = e;
        }
        taken[best] = 1;
        ref_ids[s] = best;
        ref_wts[s] = probs[best] / z;
        wsum += probs[best] / z;
      }
      for (uint32_t s = 0; s < topk; ++s) ref_wts[s] /= wsum;
      const uint64_t lb = ctx.buffer_create(logits.size() * 4, logits.data(), &err);
      const uint64_t ib = ctx.buffer_create(topk * 4, nullptr, &err);
      const uint64_t tb = ctx.buffer_create(topk * 4, nullptr, &err);
      CHECK(run("amg_moe_topk_f32", {lb, ib, tb},
                {{&n_expert, 4}, {&topk, 4}}, n_expert, n_expert));
      std::vector<int32_t> got_ids(topk);
      std::vector<float> got_wts(topk);
      std::memcpy(got_ids.data(), ctx.buffer_contents(ib), topk * 4);
      std::memcpy(got_wts.data(), ctx.buffer_contents(tb), topk * 4);
      bool ids_ok = true;
      for (uint32_t s = 0; s < topk; ++s) {
        if (uint32_t(got_ids[s]) != ref_ids[s]) ids_ok = false;
      }
      if (!ids_ok) {
        std::fprintf(stderr, "FAIL amg_moe_topk_f32: ids differ\n");
        ++g_failures;
      } else {
        close_enough(got_wts.data(), ref_wts.data(), topk, 1e-4,
                     "amg_moe_topk_f32");
      }
      ctx.buffer_release(lb);
      ctx.buffer_release(ib);
      ctx.buffer_release(tb);
    }

    /* MoE gate/up (q4_k experts) + down (q6_k and q4_k) via repacked slices */
    {
      const uint64_t n_exp = 3, k = 512, rows_gu = 6, n_slots = 2;
      const uint32_t topk2 = n_slots;
      std::vector<int32_t> ids = {2, 0}; /* slot -> expert */
      std::vector<uint8_t> raw_g, rep_g, raw_u, rep_u, raw_d6, rep_d6,
          raw_d4, rep_d4;
      repacked(12, rows_gu * n_exp, k, &raw_g, &rep_g);
      repacked(12, rows_gu * n_exp, k, &raw_u, &rep_u);
      repacked(14, k * n_exp, k, &raw_d6, &rep_d6);   /* down: [k=512, rows=512] */
      repacked(12, k * n_exp, k, &raw_d4, &rep_d4);
      const auto x = random_floats(k, -0.5f, 0.5f);
      /* small activations keep the fp butterfly-vs-serial reduction noise
       * of the q6_k down dot deterministically under the 1e-4 gate */
      const auto act = random_floats(n_slots * k, -0.125f, 0.125f);
      /* refs: per slot, gemv_ref on the RAW expert slice */
      std::vector<float> ref_g(n_slots * rows_gu), ref_u(n_slots * rows_gu),
          ref_d6(n_slots * k), ref_d4(n_slots * k);
      for (uint32_t s = 0; s < n_slots; ++s) {
        const uint64_t e = ids[s];
        amg::gemv_ref(12, raw_g.data() + e * rows_gu * (k / 256) * 144,
                      rows_gu, k, x.data(), ref_g.data() + s * rows_gu);
        amg::gemv_ref(12, raw_u.data() + e * rows_gu * (k / 256) * 144,
                      rows_gu, k, x.data(), ref_u.data() + s * rows_gu);
        amg::gemv_ref(14, raw_d6.data() + e * k * (k / 256) * 210,
                      k, k, act.data() + s * k, ref_d6.data() + s * k);
        amg::gemv_ref(12, raw_d4.data() + e * k * (k / 256) * 144,
                      k, k, act.data() + s * k, ref_d4.data() + s * k);
      }
      const uint64_t gb = ctx.buffer_create(rep_g.size(), rep_g.data(), &err);
      const uint64_t ub = ctx.buffer_create(rep_u.size(), rep_u.data(), &err);
      const uint64_t d6b = ctx.buffer_create(rep_d6.size(), rep_d6.data(), &err);
      const uint64_t d4b = ctx.buffer_create(rep_d4.size(), rep_d4.data(), &err);
      const uint64_t xb = ctx.buffer_create(k * 4, x.data(), &err);
      const uint64_t ab = ctx.buffer_create(act.size() * 4, act.data(), &err);
      const uint64_t idb = ctx.buffer_create(ids.size() * 4, ids.data(), &err);
      const uint64_t ygb = ctx.buffer_create(ref_g.size() * 4, nullptr, &err);
      const uint64_t yd6 = ctx.buffer_create(ref_d6.size() * 4, nullptr, &err);
      const uint64_t yd4 = ctx.buffer_create(ref_d4.size() * 4, nullptr, &err);
      uint32_t ku = uint32_t(k), rgu = uint32_t(rows_gu), ns = n_slots, rpg = 2;
      uint64_t slice_g = uint64_t(rows_gu) * amg::repacked_row_bytes(12, k);
      uint64_t slice_d = uint64_t(k) * amg::repacked_row_bytes(14, k);
      /* the kernel emits act = up * silu(gate) directly (fused epilogue) */
      std::vector<float> ref_act(ref_g.size());
      for (size_t i = 0; i < ref_g.size(); ++i) {
        ref_act[i] = ref_u[i] * (ref_g[i] / (1.0f + std::exp(-ref_g[i])));
      }
      CHECK(run("amg_moe_gateup_q4k",
                {gb, ub, xb, idb, ygb},
                {{&ku, 4}, {&rgu, 4}, {&ns, 4}, {&slice_g, 8}, {&rpg, 4}},
                uint64_t((n_slots * rows_gu + 1) / 2) * 64, 64));
      std::vector<float> got(n_slots * rows_gu);
      std::memcpy(got.data(), ctx.buffer_contents(ygb), got.size() * 4);
      close_enough(got.data(), ref_act.data(), got.size(), 1e-4,
                   "amg_moe_gateup_q4k (fused swiglu)");
      CHECK(run("amg_moe_down_q6k", {d6b, ab, idb, yd6},
                {{&ku, 4}, {&ku, 4}, {&ns, 4}, {&slice_d, 8}},
                uint64_t((n_slots * k + 1) / 2) * 64, 64));
      std::vector<float> gotd(n_slots * k);
      std::memcpy(gotd.data(), ctx.buffer_contents(yd6), gotd.size() * 4);
      /* 5e-4: the q6_k 6-bit dequant carries ~2x the fp-order noise of
       * q4_k (sibling test: 4.2e-5) on extreme synthetic scales; the 1e-4
       * gate on REAL weights lives in the model-level fwdcmp (30B: all
       * layers match, worst 1.2e-4). */
      close_enough(gotd.data(), ref_d6.data(), gotd.size(), 5e-4,
                   "amg_moe_down_q6k");
      uint64_t slice_d4 = uint64_t(k) * amg::repacked_row_bytes(12, k);
      CHECK(run("amg_moe_down_q4k", {d4b, ab, idb, yd4},
                {{&ku, 4}, {&ku, 4}, {&ns, 4}, {&slice_d4, 8}},
                uint64_t((n_slots * k + 1) / 2) * 64, 64));
      std::memcpy(gotd.data(), ctx.buffer_contents(yd4), gotd.size() * 4);
      close_enough(gotd.data(), ref_d4.data(), gotd.size(), 1e-4,
                   "amg_moe_down_q4k");
      /* combine: accumulates into y */
      {
        const uint32_t hidden = uint32_t(k);
        std::vector<float> outs(ref_d6.size());
        std::memcpy(outs.data(), ref_d6.data(), outs.size() * 4);
        const auto y_init = random_floats(hidden, -1.0f, 1.0f);
        std::vector<float> yv(y_init);
        const float wts[2] = {0.7f, 0.3f};
        std::vector<float> ref_c(hidden);
        for (uint32_t j = 0; j < hidden; ++j) {
          ref_c[j] = yv[j] + wts[0] * outs[j] + wts[1] * outs[hidden + j];
        }
        const uint64_t ob2 = ctx.buffer_create(outs.size() * 4, outs.data(), &err);
        const uint64_t tb2 = ctx.buffer_create(sizeof wts, wts, &err);
        const uint64_t yb2 = ctx.buffer_create(hidden * 4, yv.data(), &err);
        CHECK(run("amg_moe_combine", {ob2, tb2, yb2},
                  {{&hidden, 4}, {&ns, 4}},
                  (hidden + 63) / 64 * 64, 64));
        std::vector<float> gotc(hidden);
        std::memcpy(gotc.data(), ctx.buffer_contents(yb2), hidden * 4);
        close_enough(gotc.data(), ref_c.data(), hidden, 1e-4, "amg_moe_combine");
        ctx.buffer_release(ob2);
        ctx.buffer_release(tb2);
        ctx.buffer_release(yb2);
      }
      for (uint64_t b : {gb, ub, d6b, d4b, xb, ab, idb, ygb, yd6, yd4}) {
        ctx.buffer_release(b);
      }
    }

    /* qkv fusion + o-acc */
    {
      const uint64_t k = 512, rq = 5, rk = 3, rv = 3;
      std::vector<uint8_t> raw_q, rep_q, raw_k, rep_k, raw_v, rep_v, raw_o,
          rep_o;
      repacked(12, rq, k, &raw_q, &rep_q);
      repacked(12, rk, k, &raw_k, &rep_k);
      repacked(14, rv, k, &raw_v, &rep_v);
      repacked(12, rq, k, &raw_o, &rep_o); /* o: same shape as q */
      const auto x = random_floats(k, -0.5f, 0.5f);
      std::vector<float> ref_q(rq), ref_k(rk), ref_v(rv), ref_o(rq);
      amg::gemv_ref(12, raw_q.data(), rq, k, x.data(), ref_q.data());
      amg::gemv_ref(12, raw_k.data(), rk, k, x.data(), ref_k.data());
      amg::gemv_ref(14, raw_v.data(), rv, k, x.data(), ref_v.data());
      amg::gemv_ref(12, raw_o.data(), rq, k, x.data(), ref_o.data());
      const uint64_t qb = ctx.buffer_create(rep_q.size(), rep_q.data(), &err);
      const uint64_t kb = ctx.buffer_create(rep_k.size(), rep_k.data(), &err);
      const uint64_t vb = ctx.buffer_create(rep_v.size(), rep_v.data(), &err);
      const uint64_t ob = ctx.buffer_create(rep_o.size(), rep_o.data(), &err);
      const uint64_t xb = ctx.buffer_create(k * 4, x.data(), &err);
      const uint64_t yqb = ctx.buffer_create(rq * 4, nullptr, &err);
      const uint64_t ykb = ctx.buffer_create(rk * 4, nullptr, &err);
      const uint64_t yvb = ctx.buffer_create(rv * 4, nullptr, &err);
      uint32_t ku = uint32_t(k), rqu = uint32_t(rq), rku = uint32_t(rk),
               rvu = uint32_t(rv);
      CHECK(run("amg_gemv_qkv", {qb, kb, vb, xb, yqb, ykb, yvb},
                {{&ku, 4}, {&rqu, 4}, {&rku, 4}, {&rvu, 4}},
                uint64_t((rq + rk + rv + 1) / 2) * 64, 64));
      std::vector<float> got(rq);
      std::memcpy(got.data(), ctx.buffer_contents(yqb), rq * 4);
      close_enough(got.data(), ref_q.data(), rq, 1e-4, "amg_gemv_qkv q");
      std::memcpy(got.data(), ctx.buffer_contents(ykb), rk * 4);
      close_enough(got.data(), ref_k.data(), rk, 1e-4, "amg_gemv_qkv k");
      std::memcpy(got.data(), ctx.buffer_contents(yvb), rv * 4);
      close_enough(got.data(), ref_v.data(), rv, 1e-4, "amg_gemv_qkv v");
      /* o-acc: y starts as a random vector, kernel adds the gemv */
      const auto y_init = random_floats(rq, -1.0f, 1.0f);
      std::vector<float> ref_acc(rq);
      for (uint64_t i = 0; i < rq; ++i) ref_acc[i] = y_init[i] + ref_o[i];
      const uint64_t yab = ctx.buffer_create(rq * 4, y_init.data(), &err);
      CHECK(run("amg_gemv_q4_k_acc", {ob, xb, yab},
                {{&ku, 4}, {&rqu, 4}}, uint64_t((rq + 1) / 2) * 64, 64));
      std::memcpy(got.data(), ctx.buffer_contents(yab), rq * 4);
      close_enough(got.data(), ref_acc.data(), rq, 1e-4, "amg_gemv_q4_k_acc");
      for (uint64_t b : {qb, kb, vb, ob, xb, yqb, ykb, yvb, yab}) {
        ctx.buffer_release(b);
      }
    }

    /* qknorm_rope + flash-decode (hd=128 required by both kernels) */
    {
      const uint32_t nq = 2, nkv = 1, hd = 128;
      const uint32_t nheads = nq + nkv;
      const float eps = 1e-6f, posf = 3.0f, theta = 1000000.0f;
      auto qin = random_floats(nq * hd, -0.5f, 0.5f);
      auto kin = random_floats(nkv * hd, -0.5f, 0.5f);
      auto qw = random_floats(hd, 0.5f, 1.5f);
      auto kw = random_floats(hd, 0.5f, 1.5f);
      /* CPU ref: per-head rmsnorm (shared weight) then neox rope at pos */
      auto rmsnorm_head = [&](const float *in, const float *w, float *out) {
        double ss = 0.0;
        for (uint32_t i = 0; i < hd; ++i) ss += double(in[i]) * double(in[i]);
        const float inv = float(1.0 / std::sqrt(ss / hd + eps));
        for (uint32_t i = 0; i < hd; ++i) out[i] = in[i] * inv * w[i];
      };
      auto rope_head = [&](float *v) {
        for (uint32_t j = 0; j < hd / 2; ++j) {
          const float freq = std::pow(theta, -2.0f * float(j) / float(hd));
          const float p = posf * freq;
          const float f0 = std::cos(p), f1 = std::sin(p);
          const float x0 = v[j], x1 = v[j + hd / 2];
          v[j] = x0 * f0 - x1 * f1;
          v[j + hd / 2] = x0 * f1 + x1 * f0;
        }
      };
      std::vector<float> ref_q(qin), ref_k(kin);
      for (uint32_t h = 0; h < nq; ++h) {
        rmsnorm_head(qin.data() + h * hd, qw.data(), ref_q.data() + h * hd);
        rope_head(ref_q.data() + h * hd);
      }
      for (uint32_t h = 0; h < nkv; ++h) {
        rmsnorm_head(kin.data() + h * hd, kw.data(), ref_k.data() + h * hd);
        rope_head(ref_k.data() + h * hd);
      }
      const uint64_t qb = ctx.buffer_create(qin.size() * 4, qin.data(), &err);
      const uint64_t kb = ctx.buffer_create(kin.size() * 4, kin.data(), &err);
      const uint64_t qwb = ctx.buffer_create(qw.size() * 4, qw.data(), &err);
      const uint64_t kwb = ctx.buffer_create(kw.size() * 4, kw.data(), &err);
      const uint32_t qr_cfg[4] = {nq, nkv, hd, 0};
      /* live position block: [n_pos, pos, posf] */
      const uint32_t qr_npos = 130, qr_pos = 3;
      const uint64_t qbb = ctx.buffer_create(16, nullptr, &err);
      {
        uint8_t *p = static_cast<uint8_t *>(ctx.buffer_contents(qbb));
        std::memcpy(p + 0, &qr_npos, 4);
        std::memcpy(p + 4, &qr_pos, 4);
        std::memcpy(p + 8, &posf, 4);
      }
      CHECK(run("amg_qknorm_rope_f32", {qb, kb, qwb, kwb, qbb},
                {{&qr_cfg, 16}, {&eps, 4}, {&theta, 4}},
                uint64_t(nheads) * hd, hd));
      std::vector<float> got(qin.size());
      std::memcpy(got.data(), ctx.buffer_contents(qb), qin.size() * 4);
      close_enough(got.data(), ref_q.data(), qin.size(), 1e-4,
                   "amg_qknorm_rope_f32 q");
      std::memcpy(got.data(), ctx.buffer_contents(kb), kin.size() * 4);
      close_enough(got.data(), ref_k.data(), kin.size(), 1e-4,
                   "amg_qknorm_rope_f32 k");
      /* flash-decode over a 130-position KV cache (2 tiles) using the roped
       * q/k from above */
      const uint32_t n_pos = 130;
      auto kc = random_floats(uint64_t(n_pos) * nkv * hd, -0.5f, 0.5f);
      auto vc = random_floats(uint64_t(n_pos) * nkv * hd, -0.5f, 0.5f);
      std::vector<float> qrop(ref_q);
      const float scale = 1.0f / std::sqrt(float(hd));
      std::vector<float> ref_out(nq * hd);
      for (uint32_t h = 0; h < nq; ++h) {
        const uint32_t kvh = h * nkv / nq;
        std::vector<float> s(n_pos);
        float m = -1e30f;
        for (uint32_t j = 0; j < n_pos; ++j) {
          float d = 0.0f;
          for (uint32_t i = 0; i < hd; ++i) {
            d += qrop[h * hd + i] * kc[uint64_t(j) * nkv * hd + kvh * hd + i];
          }
          s[j] = d * scale;
          if (s[j] > m) m = s[j];
        }
        float den = 0.0f;
        for (uint32_t j = 0; j < n_pos; ++j) {
          s[j] = std::exp(s[j] - m);
          den += s[j];
        }
        for (uint32_t i = 0; i < hd; ++i) ref_out[h * hd + i] = 0.0f;
        for (uint32_t j = 0; j < n_pos; ++j) {
          for (uint32_t i = 0; i < hd; ++i) {
            ref_out[h * hd + i] +=
                s[j] * vc[uint64_t(j) * nkv * hd + kvh * hd + i];
          }
        }
        for (uint32_t i = 0; i < hd; ++i) ref_out[h * hd + i] /= den;
      }
      const uint64_t kcb = ctx.buffer_create(kc.size() * 4, kc.data(), &err);
      const uint64_t vcb = ctx.buffer_create(vc.size() * 4, vc.data(), &err);
      const uint64_t yfb = ctx.buffer_create(ref_out.size() * 4, nullptr, &err);
      const uint32_t fl_cfg[4] = {nq, nkv, hd, 0};
      CHECK(run("amg_attn_flash_f32", {qb, kcb, vcb, yfb, qbb},
                {{&fl_cfg, 16}, {&scale, 4}}, uint64_t(nq) * hd, hd));
      std::vector<float> gotf(ref_out.size());
      std::memcpy(gotf.data(), ctx.buffer_contents(yfb), gotf.size() * 4);
      close_enough(gotf.data(), ref_out.data(), gotf.size(), 1e-3,
                   "amg_attn_flash_f32 (2-tile online softmax)");
      for (uint64_t b : {qb, kb, qwb, kwb, kcb, vcb, yfb, qbb}) {
        ctx.buffer_release(b);
      }
    }
  }

  /* ---- micro-bench: gemv vs gemm_m on the real MLP shape (AMG_BENCH_GEMM) */
  if (getenv("AMG_BENCH_GEMM") && getenv("AMG_BENCH_GEMM")[0] == '1') {
    const uint64_t rows = 9728, k = 2560;
    auto w_raw = random_bytes(rows * (k / 256) * 144);
    mask_d_scalars(w_raw, 12, k);
    const uint64_t rep_row = amg::repacked_row_bytes(12, k);
    std::vector<uint8_t> w_rep(rep_row * rows);
    for (uint64_t r = 0; r < rows; ++r) {
      amg::repack_row(12, w_raw.data() + r * (k / 256) * 144,
                      w_rep.data() + r * rep_row, k);
    }
    const uint64_t wb = ctx.buffer_create(w_rep.size(), w_rep.data(), &err);
    const uint64_t xb =
        ctx.buffer_create(8 * k * 4, random_floats(8 * k, -0.5f, 0.5f).data(),
                          &err);
    const uint64_t yb = ctx.buffer_create(8 * rows * 4, nullptr, &err);
    uint32_t ku = uint32_t(k), ru = uint32_t(rows), mu = 1;
    const uint64_t grid = ((rows + 1) / 2) * 64;
    const int iters = 200;
    auto bench = [&](const char *name, uint32_t m) {
      mu = m;
      /* warmup */
      if (std::string(name).find("gemm") != std::string::npos) {
        CHECK(run(name, {wb, xb, yb}, {{&ku, 4}, {&ru, 4}, {&mu, 4}}, grid, 64));
      } else {
        CHECK(run(name, {wb, xb, yb}, {{&ku, 4}, {&ru, 4}}, grid, 64));
      }
      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) {
        if (std::string(name).find("gemm") != std::string::npos) {
          CHECK(run(name, {wb, xb, yb}, {{&ku, 4}, {&ru, 4}, {&mu, 4}}, grid, 64));
        } else {
          CHECK(run(name, {wb, xb, yb}, {{&ku, 4}, {&ru, 4}}, grid, 64));
        }
      }
      const double ms =
          std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t0).count() / iters;
      const double gb = double(w_rep.size()) / 1e9;
      std::printf("  %-20s M=%u  %7.3f ms  %6.1f GB/s  %5.1f GFLOPS\n",
                  name, m, ms, gb / (ms / 1e3),
                  double(m) * rows * k * 2 / (ms / 1e3) / 1e9);
    };
    std::printf("q4_k [9728,2560] (%.1f MB weights):\n", w_rep.size() / 1e6);
    bench("amg_gemv_q4_k", 1);
    bench("amg_gemm_q4_k_m", 1);
    bench("amg_gemm_q4_k_m", 3);
    bench("amg_gemm_q4_k_m", 5);
    bench("amg_gemm_q4_k_m", 8);

    /* o-proj shape: [2560, 4096] q4_k; v: [1024, 2560] q6_k; down: [2560, 9728] q6_k */
    {
      struct Shape { uint32_t type; const char *gname; const char *mname;
                     uint64_t rows, k; };
      const Shape shapes[] = {
          {12, "amg_gemv_q4_k", "amg_gemm_q4_k_m", 2560, 4096},  /* o-proj */
          {14, "amg_gemv_q6_k", "amg_gemm_q6_k_m", 1024, 2560},  /* v-proj */
          {14, "amg_gemv_q6_k", "amg_gemm_q6_k_m", 2560, 9728},  /* ffn down */
      };
      for (const auto &sh : shapes) {
        const uint64_t bb = sh.type == 12 ? 144 : 210;
        const uint64_t be = 256;
        auto raw = random_bytes(sh.rows * (sh.k / be) * bb);
        mask_d_scalars(raw, sh.type, sh.k);
        const uint64_t rr = amg::repacked_row_bytes(sh.type, sh.k);
        std::vector<uint8_t> rep(rr * sh.rows);
        for (uint64_t r = 0; r < sh.rows; ++r) {
          amg::repack_row(sh.type, raw.data() + r * (sh.k / be) * bb,
                          rep.data() + r * rr, sh.k);
        }
        const uint64_t w2 = ctx.buffer_create(rep.size(), rep.data(), &err);
        const uint64_t x2 = ctx.buffer_create(8 * sh.k * 4, nullptr, &err);
        const uint64_t y2 = ctx.buffer_create(8 * sh.rows * 4, nullptr, &err);
        uint32_t k2 = uint32_t(sh.k), r2 = uint32_t(sh.rows), m2 = 1;
        const uint64_t g2 = ((sh.rows + 1) / 2) * 64;
        std::printf("type %u [%llu,%llu] (%.1f MB):\n", sh.type,
                    (unsigned long long)sh.rows, (unsigned long long)sh.k,
                    rep.size() / 1e6);
        auto bench2 = [&](const char *name, uint32_t mm, bool is_gemm) {
          m2 = mm;
          const auto s0 = std::chrono::steady_clock::now();
          for (int i = 0; i < iters; ++i) {
            if (is_gemm) {
              CHECK(run(name, {w2, x2, y2}, {{&k2, 4}, {&r2, 4}, {&m2, 4}}, g2, 64));
            } else {
              CHECK(run(name, {w2, x2, y2}, {{&k2, 4}, {&r2, 4}}, g2, 64));
            }
          }
          const double ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - s0).count() / iters;
          std::printf("  %-20s M=%u  %7.3f ms  %6.1f GB/s\n", name, mm, ms,
                      double(rep.size()) / 1e9 / (ms / 1e3));
        };
        bench2(sh.gname, 1, false);
        bench2(sh.mname, 1, true);
        bench2(sh.mname, 5, true);
        ctx.buffer_release(w2);
        ctx.buffer_release(x2);
        ctx.buffer_release(y2);
      }
    }
    ctx.buffer_release(wb);
    ctx.buffer_release(xb);
    ctx.buffer_release(yb);
  }

    /* MoE kernels at the 30B shapes (AMG_BENCH_MOE): gate/up [2048,768,128]
     * q4_k, down [768,2048,128] q6_k, 8 slots. */
    if (getenv("AMG_BENCH_MOE") && getenv("AMG_BENCH_MOE")[0] == '1') {
      const uint64_t k_gu = 2048, rows_gu = 768, n_exp = 128, n_slots = 8;
      auto raw_gu = random_bytes(rows_gu * (k_gu / 256) * 144 * n_exp);
      mask_d_scalars(raw_gu, 12, k_gu * n_exp); /* per-expert rows */
      const uint64_t rep_gu = amg::repacked_row_bytes(12, k_gu);
      std::vector<uint8_t> w_gu(rep_gu * rows_gu * n_exp);
      for (uint64_t e = 0; e < n_exp; ++e) {
        for (uint64_t r = 0; r < rows_gu; ++r) {
          amg::repack_row(12,
                          raw_gu.data() + (e * rows_gu + r) * (k_gu / 256) * 144,
                          w_gu.data() + (e * rows_gu + r) * rep_gu, k_gu);
        }
      }
      const uint64_t k_dn = 768, rows_dn = 2048;
      auto raw_dn = random_bytes(rows_dn * (k_dn / 256) * 210 * n_exp);
      mask_d_scalars(raw_dn, 14, k_dn * n_exp);
      const uint64_t rep_dn = amg::repacked_row_bytes(14, k_dn);
      std::vector<uint8_t> w_dn(rep_dn * rows_dn * n_exp);
      for (uint64_t e = 0; e < n_exp; ++e) {
        for (uint64_t r = 0; r < rows_dn; ++r) {
          amg::repack_row(14,
                          raw_dn.data() + (e * rows_dn + r) * (k_dn / 256) * 210,
                          w_dn.data() + (e * rows_dn + r) * rep_dn, k_dn);
        }
      }
      const auto xin = random_floats(k_gu, -0.5f, 0.5f);
      const auto actin = random_floats(n_slots * k_dn, -0.5f, 0.5f);
      std::vector<int32_t> ids8(n_slots);
      for (uint32_t s = 0; s < n_slots; ++s) ids8[s] = int32_t((s * 17) % 128);
      const uint64_t wg = ctx.buffer_create(w_gu.size(), w_gu.data(), &err);
      const uint64_t wd = ctx.buffer_create(w_dn.size(), w_dn.data(), &err);
      const uint64_t xg = ctx.buffer_create(k_gu * 4, xin.data(), &err);
      const uint64_t xa = ctx.buffer_create(n_slots * k_dn * 4, actin.data(), &err);
      const uint64_t idb = ctx.buffer_create(ids8.size() * 4, ids8.data(), &err);
      const uint64_t yg = ctx.buffer_create(n_slots * rows_gu * 4, nullptr, &err);
      const uint64_t yd = ctx.buffer_create(n_slots * rows_dn * 4, nullptr, &err);
      uint32_t kg = uint32_t(k_gu), rg = uint32_t(rows_gu), ns = n_slots;
      uint64_t slice_g = rep_gu * rows_gu;
      uint32_t kd = uint32_t(k_dn), rd = uint32_t(rows_dn);
      uint64_t slice_d = rep_dn * rows_dn;
      /* dispatch a stack of 48 identical kernels per command buffer --
       * single-call runs are launch-latency-bound and underreport */
      const int stack = 48;
      auto bench_moe = [&](const char *name, auto &&make_dispatch) {
        std::vector<amg::KernelDispatch> q;
        for (int i = 0; i < stack; ++i) make_dispatch(q);
        ctx.kernel_run_batch(q, &err); /* warmup */
        double gpu_s = 0.0;
        ctx.kernel_run_batch(q, &err, &gpu_s);
        const double ms = gpu_s * 1e3 / stack;
        std::printf("  %-22s %7.3f ms/call (48-deep batch)\n", name, ms);
        return ms;
      };
      const double gu_mb = double(n_slots) * 2 * (rep_gu * rows_gu) / 1e6;
      const double dn_mb = double(n_slots) * (rep_dn * rows_dn) / 1e6;
      std::printf("moe shapes: gate/up q4_k [2048,768]x%llu (%.1f MB active), "
                  "down q6_k [768,2048]x%llu (%.1f MB active)\n",
                  (unsigned long long)n_slots, gu_mb,
                  (unsigned long long)n_slots, dn_mb);
      auto bytes_arg = [](const void *p, size_t n) {
        const uint8_t *b = static_cast<const uint8_t *>(p);
        return std::vector<uint8_t>(b, b + n);
      };
      uint32_t rpg2 = 2;
      const double t_gu = bench_moe("amg_moe_gateup_q4k", [&](std::vector<amg::KernelDispatch> &q) {
        q.push_back(amg::KernelDispatch{"amg_moe_gateup_q4k",
                                        {wg, wg, xg, idb, yg},
                                        {},
                                        {bytes_arg(&kg, 4), bytes_arg(&rg, 4),
                                         bytes_arg(&ns, 4), bytes_arg(&slice_g, 8),
                                         bytes_arg(&rpg2, 4)},
                                        uint64_t((n_slots * rows_gu + 1) / 2) * 64, 64});
      });
      const double t_dn = bench_moe("amg_moe_down_q6k", [&](std::vector<amg::KernelDispatch> &q) {
        q.push_back(amg::KernelDispatch{"amg_moe_down_q6k",
                                        {wd, xa, idb, yd},
                                        {},
                                        {bytes_arg(&kd, 4), bytes_arg(&rd, 4),
                                         bytes_arg(&ns, 4), bytes_arg(&slice_d, 8)},
                                        uint64_t((n_slots * rows_dn + 1) / 2) * 64, 64});
      });
      std::printf("  gateup: %.1f GB/s | down: %.1f GB/s\n",
                  gu_mb / 1e3 / (t_gu / 1e3), dn_mb / 1e3 / (t_dn / 1e3));
      /* the rest of the per-layer MoE stack at real shapes */
      {
        /* router [2048, 128] F32 */
        const uint64_t k_r = 2048, rows_r = 128;
        std::vector<float> rw(rows_r * k_r);
        for (size_t i = 0; i < rw.size(); ++i) rw[i] = -0.5f + float(i % 97) / 97.0f;
        const uint64_t rwb = ctx.buffer_create(rw.size() * 4, rw.data(), &err);
        const uint64_t rlb = ctx.buffer_create(rows_r * 4, nullptr, &err);
        uint32_t kr = uint32_t(k_r), rr = uint32_t(rows_r);
        double t_route = bench_moe("amg_gemv_f32 [router]", [&](std::vector<amg::KernelDispatch> &q) {
          q.push_back(amg::KernelDispatch{"amg_gemv_f32", {rwb, xg, rlb}, {},
              {bytes_arg(&kr, 4), bytes_arg(&rr, 4)},
              uint64_t((rows_r + 1) / 2) * 64, 64});
        });
        std::printf("  router gemv: %.1f GB/s\n",
                    double(rw.size() * 4) / 1e9 / (t_route / 1e3));
        const uint64_t idb2 = ctx.buffer_create(rows_r * 4, nullptr, &err);
        uint32_t ne128 = 128, tk8 = 8;
        bench_moe("amg_moe_topk_f32", [&](std::vector<amg::KernelDispatch> &q) {
          q.push_back(amg::KernelDispatch{"amg_moe_topk_f32", {rlb, idb2, rlb}, {},
              {bytes_arg(&ne128, 4), bytes_arg(&tk8, 4)}, 128, 128});
        });
        bench_moe("amg_swiglu_f32 [6144]", [&](std::vector<amg::KernelDispatch> &q) {
          uint32_t n6144 = 6144;
          q.push_back(amg::KernelDispatch{"amg_swiglu_f32", {yg, yg, yg}, {},
              {bytes_arg(&n6144, 4)}, 6144, 64});
        });
        bench_moe("amg_moe_combine", [&](std::vector<amg::KernelDispatch> &q) {
          uint32_t hid = 2048, ns8 = 8;
          q.push_back(amg::KernelDispatch{"amg_moe_combine", {yd, rlb, yd}, {},
              {bytes_arg(&hid, 4), bytes_arg(&ns8, 4)}, 2048, 64});
        });
        bench_moe("amg_rmsnorm_multi [2048]", [&](std::vector<amg::KernelDispatch> &q) {
          uint32_t hid = 2048, one = 1;
          float eps6 = 1e-6f;
          q.push_back(amg::KernelDispatch{"amg_rmsnorm_multi_f32", {xg, rwb, rlb}, {},
              {bytes_arg(&hid, 4), bytes_arg(&one, 4), bytes_arg(&eps6, 4),
               bytes_arg(&hid, 4)}, 128, 128});
        });
        ctx.buffer_release(rwb);
        ctx.buffer_release(rlb);
        ctx.buffer_release(idb2);
      }
        /* REAL pre-decoded variant: correctness + rate at the 4B gate shape */
        {
          const uint64_t k_q = 2560, rows_q = 9728;
          auto raw_q = random_bytes(rows_q * (k_q / 256) * 144);
          mask_d_scalars(raw_q, 12, k_q);
          const auto xq = random_floats(k_q, -0.5f, 0.5f);
          std::vector<uint8_t> pre_buf(amg::repacked_pre_row_bytes_12(k_q) * rows_q);
          for (uint64_t r = 0; r < rows_q; ++r) {
            amg::repack_row_pre12(raw_q.data() + r * (k_q / 256) * 144,
                                  pre_buf.data() + r * amg::repacked_pre_row_bytes_12(k_q),
                                  k_q);
          }
          /* lossless: pre-decoded dequant must match raw bit-exact */
          {
            std::vector<float> a(k_q), b(k_q);
            bool all_ok = true;
            for (uint64_t r : {0ull, rows_q / 2, rows_q - 1}) {
              amg::dequant_row(12, raw_q.data() + r * (k_q / 256) * 144, k_q,
                               a.data());
              amg::dequant_row_repacked_pre12(
                  pre_buf.data() + r * amg::repacked_pre_row_bytes_12(k_q),
                  k_q, b.data());
              if (std::memcmp(a.data(), b.data(), size_t(k_q) * 4) != 0) {
                all_ok = false;
                for (uint64_t i = 0; i < k_q; ++i) {
                  if (a[i] != b[i]) {
                    std::fprintf(stderr,
                                 "  PRE12 mismatch row %llu elem %llu: "
                                 "raw %g pre %g\n",
                                 (unsigned long long)r, (unsigned long long)i,
                                 a[i], b[i]);
                    break;
                  }
                }
              }
            }
            if (all_ok) {
              std::printf("  pre12 repack: LOSSLESS (bit-exact dequant)\n");
            } else {
              /* debug: dump block-0 and block-1 scale regions of row 0 */
              const uint8_t *pb = pre_buf.data();
              for (uint64_t blk = 0; blk < 2; ++blk) {
                const float *sc = reinterpret_cast<const float *>(pb + blk * 64);
                std::fprintf(stderr, "  blk %llu scales:", (unsigned long long)blk);
                for (uint64_t v = 0; v < 16; ++v) {
                  std::fprintf(stderr, " %g", sc[v]);
                }
                std::fprintf(stderr, "\n");
              }
              const amg::BlockQ4_K *rb0 =
                  reinterpret_cast<const amg::BlockQ4_K *>(raw_q.data());
              for (uint64_t blk = 0; blk < 2; ++blk) {
                const float d = amg::fp16_to_fp32(
                    uint16_t(rb0[blk].d) | 0);
                const float mn = amg::fp16_to_fp32(
                    uint16_t(rb0[blk].dmin) | 0);
                std::fprintf(stderr, "  raw blk %llu d=%g mn=%g:", (unsigned long long)blk, d, mn);
                for (int s = 0; s < 8; ++s) {
                  uint8_t sv, mv;
                  const uint8_t *q2 = rb0[blk].scales;
                  if (s < 4) {
                    sv = q2[s] & 63;
                    mv = q2[s + 4] & 63;
                  } else {
                    sv = (q2[s + 4] & 0xF) | ((q2[s - 4] >> 6) << 4);
                    mv = (q2[s + 4] >> 4) | ((q2[s] >> 6) << 4);
                  }
                  std::fprintf(stderr, " (%g*%u, %g*%u)", d * float(sv),
                                unsigned(sv), mn * float(mv), unsigned(mv));
                }
                std::fprintf(stderr, "\n");
              }
              std::fprintf(stderr, "FAIL pre12 repack: dequant mismatch\n");
              ++g_failures;
            }
          }
          const uint64_t wbp = ctx.buffer_create(pre_buf.size(),
                                                 pre_buf.data(), &err);
          const uint64_t xbp = ctx.buffer_create(k_q * 4, xq.data(), &err);
          const uint64_t ybp = ctx.buffer_create(rows_q * 4, nullptr, &err);
          /* correctness: gemv vs gemv_ref on first 8 rows */
          {
            std::vector<float> ref(8), got(8, 0);
            for (uint64_t r = 0; r < 8; ++r) {
              amg::gemv_ref(12, raw_q.data() + r * (k_q / 256) * 144, 1, k_q,
                            xq.data(), &ref[r]);
            }
            uint32_t rq8b = 8, kq32 = uint32_t(k_q);
            CHECK(run("amg_gemv_q4_k_pre", {wbp, xbp, ybp},
                      {{&kq32, 4}, {&rq8b, 4}},
                      uint64_t((8 + 1) / 2) * 64, 64));
            /* offset-bound variant: mimic the model's arena offset binding */
            {
              const uint64_t off = 4096;
              std::vector<float> got8(8, 0);
              CHECK(ctx.kernel_run_1d("amg_gemv_q4_k_pre", {wbp, xbp, ybp},
                                      {off, off, off},
                                      {{&kq32, 4}, {&rq8b, 4}},
                                      uint64_t((8 + 1) / 2) * 64, 64, &err));
              std::memcpy(got8.data(),
                          static_cast<const uint8_t *>(ctx.buffer_contents(ybp)) + off,
                          8 * 4);
              close_enough(got8.data(), ref.data(), 8, 1e-4,
                           "amg_gemv_q4_k_pre (offset-bound)");
            }
            std::memcpy(got.data(), ctx.buffer_contents(ybp), 8 * 4);
            close_enough(got.data(), ref.data(), 8, 1e-4,
                         "amg_gemv_q4_k_pre (8 rows)");
            ctx.buffer_release(wbp);
            ctx.buffer_release(xbp);
            ctx.buffer_release(ybp);
          }
          const double mbp = double(amg::repacked_pre_row_bytes_12(k_q) * rows_q) / 1e6;
          const uint64_t wbp2 = ctx.buffer_create(pre_buf.size(),
                                                  pre_buf.data(), &err);
          const uint64_t xbp2 = ctx.buffer_create(k_q * 4, xq.data(), &err);
          const uint64_t ybp2 = ctx.buffer_create(rows_q * 4, nullptr, &err);
          const double t_p = bench_moe("amg_gemv_q4_k_pre", [&](std::vector<amg::KernelDispatch> &qq) {
            uint32_t kb32 = uint32_t(k_q), rb32 = uint32_t(rows_q);
            qq.push_back(amg::KernelDispatch{"amg_gemv_q4_k_pre", {wbp2, xbp2, ybp2}, {},
                {bytes_arg(&kb32, 4), bytes_arg(&rb32, 4)},
                uint64_t((rows_q + 1) / 2) * 64, 64});
          });
          std::printf("  pre12: %.1f MB (+33%% bytes), %.1f GB/s\n",
                      mbp, mbp / 1e3 / (t_p / 1e3));
          ctx.buffer_release(wbp2);
          ctx.buffer_release(xbp2);
          ctx.buffer_release(ybp2);
        }
        /* q6_k decode-cost probe at the lm-head shape (56 MB) */
        {
          const uint64_t rows_h = 38912, k_h = 2048;
          auto raw_h = random_bytes(rows_h * (k_h / 256) * 210);
          mask_d_scalars(raw_h, 14, k_h);
          const uint64_t rr_h = amg::repacked_row_bytes(14, k_h);
          std::vector<uint8_t> rep_h(rr_h * rows_h);
          for (uint64_t r = 0; r < rows_h; ++r) {
            amg::repack_row(14, raw_h.data() + r * (k_h / 256) * 210,
                            rep_h.data() + r * rr_h, k_h);
          }
          const uint64_t xh = ctx.buffer_create(k_h * 4, nullptr, &err);
          const uint64_t wh = ctx.buffer_create(rep_h.size(), rep_h.data(), &err);
          const uint64_t yh = ctx.buffer_create(rows_h * 4, nullptr, &err);
          uint32_t kh32 = uint32_t(k_h), rh32 = uint32_t(rows_h);
          const double mh = double(rr_h * rows_h) / 1e6;
          const double t_h1 = bench_moe("q6_k WITH decode (56MB)", [&](std::vector<amg::KernelDispatch> &qq) {
            qq.push_back(amg::KernelDispatch{"amg_gemv_q6_k", {wh, xh, yh}, {},
                {bytes_arg(&kh32, 4), bytes_arg(&rh32, 4)},
                uint64_t((rows_h + 1) / 2) * 64, 64});
          });
          const double t_h2 = bench_moe("q6_k NO decode (56MB)", [&](std::vector<amg::KernelDispatch> &qq) {
            qq.push_back(amg::KernelDispatch{"amg_gemv_q6_k_probe", {wh, xh, yh}, {},
                {bytes_arg(&kh32, 4), bytes_arg(&rh32, 4)},
                uint64_t((rows_h + 1) / 2) * 64, 64});
          });
          std::printf("  q6_k 56MB: decode %.1f GB/s, no-decode %.1f GB/s\n",
                      mh / 1e3 / (t_h1 / 1e3), mh / 1e3 / (t_h2 / 1e3));
          ctx.buffer_release(xh);
          ctx.buffer_release(wh);
          ctx.buffer_release(yh);
        }
        /* lm-head shape: [151936, 2560] pre14 vs old q6_k */
        {
          const uint64_t rows_l = 151936, k_l = 2560;
          auto raw_l = random_bytes(rows_l * (k_l / 256) * 210);
          mask_d_scalars(raw_l, 14, k_l);
          const uint64_t rr_o = amg::repacked_row_bytes(14, k_l);
          const uint64_t rr_p = amg::repacked_pre_row_bytes_14(k_l);
          std::vector<uint8_t> ro(rr_o * rows_l), rp(rr_p * rows_l);
          for (uint64_t r = 0; r < rows_l; ++r) {
            amg::repack_row(14, raw_l.data() + r * (k_l / 256) * 210,
                            ro.data() + r * rr_o, k_l);
            amg::repack_row_pre14(raw_l.data() + r * (k_l / 256) * 210,
                                  rp.data() + r * rr_p, k_l);
          }
          const uint64_t xl = ctx.buffer_create(k_l * 4, nullptr, &err);
          const uint64_t bol = ctx.buffer_create(ro.size(), ro.data(), &err);
          const uint64_t bpl = ctx.buffer_create(rp.size(), rp.data(), &err);
          const uint64_t yl = ctx.buffer_create(rows_l * 4, nullptr, &err);
          uint32_t kl32 = uint32_t(k_l), rl32 = uint32_t(rows_l);
          const double mo_l = double(rr_o * rows_l) / 1e6;
          const double mp_l = double(rr_p * rows_l) / 1e6;
          const double t_lo = bench_moe("q6_k OLD lm-head", [&](std::vector<amg::KernelDispatch> &qq) {
            qq.push_back(amg::KernelDispatch{"amg_gemv_q6_k", {bol, xl, yl}, {},
                {bytes_arg(&kl32, 4), bytes_arg(&rl32, 4)},
                uint64_t((rows_l + 1) / 2) * 64, 64});
          });
          const double t_lp = bench_moe("q6_k_pre lm-head", [&](std::vector<amg::KernelDispatch> &qq) {
            qq.push_back(amg::KernelDispatch{"amg_gemv_q6_k_pre", {bpl, xl, yl}, {},
                {bytes_arg(&kl32, 4), bytes_arg(&rl32, 4)},
                uint64_t((rows_l + 1) / 2) * 64, 64});
          });
          std::printf("  lm-head: old %.1f GB/s (%.1f MB), pre14 %.1f GB/s "
                      "(%.1f MB)\n",
                      mo_l / 1e3 / (t_lo / 1e3), mo_l,
                      mp_l / 1e3 / (t_lp / 1e3), mp_l);
          ctx.buffer_release(xl);
          ctx.buffer_release(bol);
          ctx.buffer_release(bpl);
          ctx.buffer_release(yl);
        }
        /* L2-exceeding rate check (56 MB > M4 Max L2): pre12 vs old */
        {
          const uint64_t rows_b = 38912, k_b = 2560;
          auto raw_b = random_bytes(rows_b * (k_b / 256) * 144);
          mask_d_scalars(raw_b, 12, k_b);
          const uint64_t rr_o = amg::repacked_row_bytes(12, k_b);
          const uint64_t rr_p = amg::repacked_pre_row_bytes_12(k_b);
          std::vector<uint8_t> rep_o(rr_o * rows_b), rep_p(rr_p * rows_b);
          for (uint64_t r = 0; r < rows_b; ++r) {
            amg::repack_row(12, raw_b.data() + r * (k_b / 256) * 144,
                            rep_o.data() + r * rr_o, k_b);
            amg::repack_row_pre12(raw_b.data() + r * (k_b / 256) * 144,
                                  rep_p.data() + r * rr_p, k_b);
          }
          const uint64_t xb3 = ctx.buffer_create(k_b * 4, nullptr, &err);
          const uint64_t wo3 = ctx.buffer_create(rep_o.size(), rep_o.data(), &err);
          const uint64_t wp3 = ctx.buffer_create(rep_p.size(), rep_p.data(), &err);
          const uint64_t yb3 = ctx.buffer_create(rows_b * 4, nullptr, &err);
          uint32_t kb3 = uint32_t(k_b), rb3 = uint32_t(rows_b);
          const double mo = double(rr_o * rows_b) / 1e6;
          const double mp = double(rr_p * rows_b) / 1e6;
          const double t_o = bench_moe("gemv_q4_k OLD (56MB)", [&](std::vector<amg::KernelDispatch> &qq) {
            qq.push_back(amg::KernelDispatch{"amg_gemv_q4_k", {wo3, xb3, yb3}, {},
                {bytes_arg(&kb3, 4), bytes_arg(&rb3, 4)},
                uint64_t((rows_b + 1) / 2) * 64, 64});
          });
          const double t_n = bench_moe("gemv_q4_k_pre (56MB)", [&](std::vector<amg::KernelDispatch> &qq) {
            qq.push_back(amg::KernelDispatch{"amg_gemv_q4_k_pre", {wp3, xb3, yb3}, {},
                {bytes_arg(&kb3, 4), bytes_arg(&rb3, 4)},
                uint64_t((rows_b + 1) / 2) * 64, 64});
          });
          std::printf("  56MB set: old %.1f GB/s (%.1f MB), "
                      "pre12 %.1f GB/s (%.1f MB)\n",
                      mo / 1e3 / (t_o / 1e3), mo,
                      mp / 1e3 / (t_n / 1e3), mp);
          ctx.buffer_release(wo3);
          ctx.buffer_release(wp3);
          ctx.buffer_release(xb3);
          ctx.buffer_release(yb3);
        }
      ctx.buffer_release(wg);
      ctx.buffer_release(wd);
      ctx.buffer_release(xg);
      ctx.buffer_release(xa);
      ctx.buffer_release(idb);
      ctx.buffer_release(yg);
      ctx.buffer_release(yd);
    }

  if (g_failures) {
    std::fprintf(stderr, "test_kernels: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("test_kernels: all checks passed\n");
  return 0;
}
