/* P1.3 kernel tests: every Metal kernel is checked against the CPU
 * reference in src/dequant.cpp on random data. Formulas are identical, so
 * tolerances mostly cover reduction-order and transcendentals.
 */
#include <cmath>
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
  CHECK(ctx.create(&err));
  CHECK(ctx.metallib_load(amg::embedded::metallib, amg::embedded::metallib_len, &err));

  const char *kernels[] = {
      "amg_dequant_q8_0", "amg_dequant_q4_k", "amg_dequant_q6_k",
      "amg_gemv_q8_0", "amg_gemv_q4_k", "amg_gemv_q6_k",
      "amg_rmsnorm_f32", "amg_rope_neox_f32", "amg_swiglu_f32",
  };
  for (const char *k : kernels) CHECK(ctx.kernel_load(k, &err));

  const std::vector<uint64_t> no_offsets;

  auto run = [&](const char *name, const std::vector<uint64_t> &bufs,
                 const std::vector<std::pair<const void *, uint64_t>> &args,
                 uint64_t grid, uint32_t group) -> bool {
    return ctx.kernel_run_1d(name, bufs, no_offsets, args, grid, group, &err);
  };

  /* ---- dequant: identical formulas, tiny tolerance ------------------- */
  {
    const uint64_t n = 3200;
    const auto blocks = random_bytes(n / 32 * 34);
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
    const auto blocks = random_bytes(n / 256 * 144);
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
    const auto blocks = random_bytes(n / 256 * 210);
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
    const auto w = random_bytes(rows * (k / block_elems) * block_bytes);
    const auto x = random_floats(k, -0.5f, 0.5f);
    std::vector<float> ref(rows), got(rows, 0);
    amg::gemv_ref(type, w.data(), rows, k, x.data(), ref.data());
    const uint64_t wb = ctx.buffer_create(w.size(), w.data(), &err);
    const uint64_t xb = ctx.buffer_create(k * 4, x.data(), &err);
    const uint64_t yb = ctx.buffer_create(rows * 4, nullptr, &err);
    uint32_t ku = uint32_t(k), ru = uint32_t(rows);
    CHECK(run(kname, {wb, xb, yb},
              {{&ku, 4}, {&ru, 4}}, (rows + 31) / 32 * 32, 32));
    std::memcpy(got.data(), ctx.buffer_contents(yb), rows * 4);
    close_enough(got.data(), ref.data(), rows, 1e-4, kname);
    ctx.buffer_release(wb);
    ctx.buffer_release(xb);
    ctx.buffer_release(yb);
  };
  test_gemv("amg_gemv_q8_0", 8, 17, 3200, 34, 32);
  test_gemv("amg_gemv_q4_k", 12, 13, 1024, 144, 256);
  test_gemv("amg_gemv_q6_k", 14, 9, 768, 210, 256);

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

  if (g_failures) {
    std::fprintf(stderr, "test_kernels: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("test_kernels: all checks passed\n");
  return 0;
}
