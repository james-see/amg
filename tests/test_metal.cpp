/* Metal runtime test: device probe, arena allocation + CPU visibility,
 * embedded-metallib load, and the kernel round-trip self-test.
 */
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include "amg_metallib.h"
#include "metal.hpp"

static int g_failures = 0;

#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                     \
    }                                                                   \
  } while (0)

int main() {
  const amg::MetalInfo i = amg::metal_probe();
  CHECK(!i.device_name.empty());
  if (i.device_name.empty()) {
    std::fprintf(stderr, "test_metal: no Metal device -- failing\n");
    return 1;
  }
  std::printf("device: %s (%s), macOS %s\n", i.device_name.c_str(), i.gpu_family.c_str(),
              i.os_version.c_str());

  amg::MetalContext ctx;
  std::string err;
  CHECK(ctx.create(&err));
  if (!err.empty()) {
    std::fprintf(stderr, "test_metal: create: %s\n", err.c_str());
    return 1;
  }
  CHECK(ctx.info().device_name == i.device_name);
  CHECK(ctx.info().unified_memory);
  CHECK(ctx.info().icb_supported); /* required for the P2/P4 encoding design */

  const uint64_t kArena = 256ull << 20;
  CHECK(ctx.arena_create(kArena, &err));
  if (!err.empty()) {
    std::fprintf(stderr, "test_metal: arena: %s\n", err.c_str());
    return 1;
  }
  CHECK(ctx.arena_bytes() == kArena);
  uint8_t *p = static_cast<uint8_t *>(ctx.arena_ptr());
  CHECK(p != nullptr);
  p[0] = 0x5A;
  p[kArena - 1] = 0xA5;
  CHECK(p[0] == 0x5A);
  CHECK(p[kArena - 1] == 0xA5);
  std::memset(p, 0, 4096); /* write a page without faulting */

  CHECK(amg::embedded::metallib_len > 0);
  CHECK(ctx.metallib_load(amg::embedded::metallib, amg::embedded::metallib_len, &err));
  if (!err.empty()) {
    std::fprintf(stderr, "test_metal: metallib: %s\n", err.c_str());
    return 1;
  }

  double ms = -1.0;
  CHECK(ctx.selftest(&err, &ms));
  if (!err.empty()) {
    std::fprintf(stderr, "test_metal: selftest: %s\n", err.c_str());
    return 1;
  }
  CHECK(ms >= 0.0);
  std::printf("kernel round-trip: %.3f ms (1M elements verified)\n", ms);

  /* P3.2 ICB isolation probe: ONE command encoded via the classic
   * indirect-command-buffer path, executed, verified. Isolates driver-level
   * ICB support from the full-queue integration. */
  {
    const amg::MetalInfo mi = ctx.info();
    if (mi.residency_sets_supported) {
    CHECK(ctx.kernel_load("amg_selftest_fill", &err));
    const uint64_t N = 1ull << 20;
    uint32_t pattern = 0x5C0FFEE;
    /* offset probe: bind out at a large offset like the arena dispatches */
    /* mirror the real arena geometry: multi-GB offsets */
    const uint64_t out_off = getenv("AMG_ICB_OFF")
        ? (getenv("AMG_ICB_OFF")[0] == '2' ? 3ull << 30 : 4096)
        : 0;
    const uint64_t out_b =
        ctx.buffer_create(N * 4 + out_off, nullptr, &err);
    const uint64_t pat_b = ctx.buffer_create(4, &pattern, &err);
    amg::KernelDispatch d;
    d.name = "amg_selftest_fill";
    d.buffers = {out_b, pat_b};
    d.offsets = {out_off, 0};
    d.args = {std::vector<uint8_t>(reinterpret_cast<uint8_t *>(&pattern),
                                   reinterpret_cast<uint8_t *>(&pattern) + 4)};
    d.grid = N;
    d.group = 64;
    uint64_t icb_id = 0;
    std::vector<amg::IcbPatchSlot> slots;
    /* ordering probe: TWO commands to the SAME buffer with different
     * patterns; serial execution must leave pattern2's result. */
    const bool two_cmd = getenv("AMG_ICB_TWO");
    uint32_t pattern2 = 0x0BAD0BAD;
    if (two_cmd) {
      /* small pattern2 command FIRST, big pattern1 second */
      amg::KernelDispatch d1s;
      d1s.name = "amg_selftest_fill";
      d1s.buffers = {out_b, pat_b};
      d1s.offsets = {out_off, 0};
      d1s.args = {std::vector<uint8_t>(
          reinterpret_cast<uint8_t *>(&pattern2),
          reinterpret_cast<uint8_t *>(&pattern2) + 4)};
      d1s.grid = N;
      d1s.group = 64;
      CHECK(ctx.icb_encode({d1s, d}, {}, &icb_id, &slots, &err));
    } else {
      CHECK(ctx.icb_encode({d}, {}, &icb_id, &slots, &err));
    }
    if (!err.empty()) {
      std::fprintf(stderr, "test_metal: icb_encode: %s\n", err.c_str());
      return 1;
    }
    double icb_gpu = -1.0;
    CHECK(ctx.icb_execute(icb_id, &err, &icb_gpu));
    if (!err.empty()) {
      std::fprintf(stderr, "test_metal: icb_execute: %s\n", err.c_str());
      return 1;
    }
    std::printf("icb execute gpu window: %.3f ms\n", icb_gpu * 1e3);
    const uint32_t *outp =
        static_cast<const uint32_t *>(ctx.buffer_contents(out_b)) + out_off / 4;
    std::printf("icb out[0..3]: %08x %08x %08x %08x (want %08x %08x %08x %08x)\n",
                outp[0], outp[1], outp[2], outp[3], pattern,
                pattern ^ 1u, pattern ^ 2u, pattern ^ 3u);
    uint64_t bad = 0;
    const uint32_t expect = pattern; /* big cmd last if ordered */
    /* multi-arg probe: rmsnorm_multi via ICB -- 3 buffers + 4 pool args,
     * mirroring the model queue's first dispatch. */
    {
      CHECK(ctx.kernel_load("amg_rmsnorm_multi_f32", &err));
      const uint32_t n = 2560;
      std::vector<float> xv(n), wv(n), ref(n), got(n, 0);
      for (uint32_t i = 0; i < n; ++i) {
        xv[i] = -0.5f + float(i % 13) / 13.0f;
        wv[i] = 0.5f + float(i % 7) / 7.0f;
      }
      double ss = 0;
      for (uint32_t i = 0; i < n; ++i) ss += double(xv[i]) * double(xv[i]);
      const float eps = 1e-6f;
      const float inv = float(1.0 / std::sqrt(ss / n + eps));
      for (uint32_t i = 0; i < n; ++i) ref[i] = xv[i] * inv * wv[i];
      uint32_t one = 1, n2 = n;
      amg::KernelDispatch r;
      r.name = "amg_rmsnorm_multi_f32";
      const uint64_t xb = ctx.buffer_create(n * 4, xv.data(), &err);
      const uint64_t wb = ctx.buffer_create(n * 4, wv.data(), &err);
      const uint64_t yb = ctx.buffer_create(n * 4, nullptr, &err);
      r.buffers = {xb, wb, yb};
      auto mkarg = [&](const void *p) {
        return std::vector<uint8_t>(static_cast<const uint8_t *>(p),
                                   static_cast<const uint8_t *>(p) + 4);
      };
      r.args = {mkarg(&n), mkarg(&one), mkarg(&eps), mkarg(&n2)};
      r.grid = n;
      r.group = 64;
      uint64_t rid = 0;
      std::vector<amg::IcbPatchSlot> rslots;
      CHECK(ctx.icb_encode({r}, {}, &rid, &rslots, &err));
      CHECK(ctx.icb_execute(rid, &err));
      std::memcpy(got.data(), ctx.buffer_contents(yb), n * 4);
      uint64_t rbad = 0;
      double rworst = 0;
      for (uint32_t i = 0; i < n; ++i) {
        const double e = std::fabs(double(got[i]) - double(ref[i]));
        if (e > rworst) rworst = e;
        if (e > 1e-4) ++rbad;
      }
      std::printf("icb rmsnorm probe: worst %.3g, %llu bad\n", rworst,
                  (unsigned long long)rbad);
      ctx.icb_release(rid);
      ctx.buffer_release(xb);
      ctx.buffer_release(wb);
      ctx.buffer_release(yb);
    }
    /* patch probe: rewrite the pattern arg IN THE POOL, re-execute, and
     * check the kernel sees the NEW value. Classic ICBs copy
     * constant-address-space args into the command at ENCODE time, so a
     * `constant uint32_t &` arg freezes; a device-space pointer should
     * read live. Note: outp is already shifted by out_off/4. */
    uint32_t pattern3 = 0x0F0F0F0F;
    std::memcpy(ctx.icb_pool_ptr(icb_id), &pattern3, 4);
    CHECK(ctx.icb_execute(icb_id, &err));
    uint64_t pbad = 0;
    for (uint64_t i = 0; i < N; ++i) {
      if (outp[i] != (pattern3 ^ uint32_t(i))) ++pbad;
    }
    std::printf("icb patch (constant arg): %s\n",
                pbad == 0 ? "LIVE" : "FROZEN");
    /* dev-pointer variant: same pool slot, device-space read */
    {
      CHECK(ctx.kernel_load("amg_selftest_fill_dev", &err));
      amg::KernelDispatch dv;
      dv.name = "amg_selftest_fill_dev";
      dv.buffers = {out_b, pat_b};
      dv.offsets = {out_off, 0};
      dv.args = {};
      dv.grid = N;
      dv.group = 64;
      /* bind the pool slot directly as buffer(1): device-space read of
       * the patched bytes */
      uint64_t dev_icb = 0;
      std::vector<amg::IcbPatchSlot> dslots;
      CHECK(ctx.icb_encode({dv}, {}, &dev_icb, &dslots, &err));
      uint8_t *dpool = ctx.icb_pool_ptr(dev_icb);
      std::memset(dpool, 0, 128);
      std::memcpy(dpool + 16, &pattern3, 4); /* first arg slot = index 2 */
      /* buffer(1) binds pat_b -- swap: re-encode with the pool bound at
       * index 1 via offsets trick is complex; instead patch pat_b itself
       * (it is shared storage) */
      uint32_t pat_in = pattern3;
      std::memcpy(ctx.buffer_contents(pat_b), &pat_in, 4);
      CHECK(ctx.icb_execute(dev_icb, &err));
      uint64_t dbad = 0;
      for (uint64_t i = 0; i < N; ++i) {
        if (outp[i] != (pattern3 ^ uint32_t(i))) ++dbad;
      }
      std::printf("icb patch (device ptr): %llu mismatches (0 = live)\\n",
                  (unsigned long long)dbad);
      ctx.icb_release(dev_icb);
    }
    /* final state = device-ptr command's output (pattern3) */
    for (uint64_t i = 0; i < N; ++i) {
      if (outp[i] != (pattern3 ^ uint32_t(i))) ++bad;
    }
    std::printf("icb offset probe: out_off=%llu\n",
                (unsigned long long)out_off);
    CHECK(bad == 0);
    std::printf("icb probe: 1 command, %llu mismatches\n",
                (unsigned long long)bad);
    ctx.icb_release(icb_id);
    ctx.buffer_release(out_b);
    ctx.buffer_release(pat_b);
    } else {
      /* Virtualized pre-Apple9 devices (CI runners) can't create
       * MTLResidencySet -- icb_encode requires it. Skip, don't fail. */
      std::printf("icb probe: SKIPPED (no residency sets: %s / %s)\n",
                  mi.device_name.c_str(), mi.gpu_family.c_str());
    }
  }

  /* replica probe: model-geometry d0 -- one arena-scale buffer, exact
   * model offsets, rmsnorm_multi grid128/group128, via kernel_run_batch.
   * Decides between a geometry/binding bug and an app-path bug. */
  constexpr uint64_t kMinReplicaBytes =
      3842582528ull + 2560ull * 4 + 4096; /* small-variant buffer total */
  if (ctx.info().max_buffer_length < kMinReplicaBytes) {
    /* CI runners cap buffer length below this; skip, don't fail/segv. */
    std::printf("arena replica: SKIPPED (max_buffer_length %.2f GiB < %.2f)\n",
                double(ctx.info().max_buffer_length) / (1024.0 * 1024.0 * 1024.0),
                double(kMinReplicaBytes) / (1024.0 * 1024.0 * 1024.0));
  } else
  {
    CHECK(ctx.kernel_load("amg_rmsnorm_multi_f32", &err));
    /* AMG_REPLICA_ALLPS=1: pre-load every kernel the app loads, in the
     * app's order, before the replica dispatch -- isolates pipeline-map
     * population as the zero-write differentiator. */
    if (getenv("AMG_REPLICA_ALLPS") && getenv("AMG_REPLICA_ALLPS")[0] == '1') {
      static const char *kernels[] = {
          "amg_rmsnorm_multi_f32", "amg_rope_neox_f32", "amg_attn_gqa_simple_f32", "amg_attn_flash_f32", "amg_gemv_qkv", "amg_gemv_q4_k_acc", "amg_qknorm_rope_f32", "amg_gemv_q4_k_pre", "amg_gemv_q4_k_acc_pre", "amg_gemv_qkv_pre", "amg_gemm_q4_k_m_pre", "amg_moe_gateup_q4k_pre", "amg_moe_down_q4k_pre", "amg_moe_down_q6k_pre", "amg_gemv_q6_k_pre", "amg_gemm_q6_k_m_pre",
          "amg_add_f32",           "amg_swiglu_f32",    "amg_kv_write_f32",
          "amg_attn_scores_f32",    "amg_attn_softmax_f32", "amg_attn_av_f32",
          "amg_gemv_q8_0",         "amg_gemv_q4_k",     "amg_gemv_q6_k", "amg_gemv_f16",
          "amg_gemv_f32", "amg_moe_topk_f32", "amg_moe_gateup_q4k", "amg_moe_down_q6k", "amg_moe_down_q4k", "amg_moe_combine",
          "amg_dequant_q8_0",      "amg_dequant_q4_k",  "amg_dequant_q6_k",
      };
      for (const char *k : kernels) {
        if (!ctx.kernel_load(k, &err)) {
          std::fprintf(stderr, "test_metal: kernel_load %s: %s\n", k,
                       err.c_str());
          ++g_failures;
        }
      }
      std::printf("pre-loaded %zu app pipelines\n", size_t(34));
    }
    const uint32_t n = 2560, n_vec = 1;
    const float eps = 1e-6f;
    /* AMG_REPLICA_BIG=1: byte-exact replica of fwdcmp's failing d0 --
     * 3.2 GiB single buffer at the real 4B-plan offsets (act 3314089984,
     * attn_norm 388966400). Decides arena geometry vs process context. */
    const bool big = getenv("AMG_REPLICA_BIG") &&
                     getenv("AMG_REPLICA_BIG")[0] == '1';
    const uint64_t off_x = big ? 3314089984ull : 3842572288ull;
    const uint64_t off_w = 388966400ull;
    const uint64_t off_y = big ? 3314100224ull : 3842582528ull;
    const uint64_t bytes = big ? 3397976064ull : off_y + n * 4 + 4096;
    const uint64_t ab = ctx.buffer_create(bytes, nullptr, &err);
    CHECK(ab != 0);
    std::vector<float> xv(n), wv(n), ref(n), got(n, 0);
    for (uint32_t i = 0; i < n; ++i) {
      xv[i] = -0.5f + float(i % 13) / 13.0f;
      wv[i] = 0.5f + float(i % 7) / 7.0f;
    }
    double ss = 0;
    for (uint32_t i = 0; i < n; ++i) ss += double(xv[i]) * double(xv[i]);
    const float inv = float(1.0 / std::sqrt(ss / n + eps));
    for (uint32_t i = 0; i < n; ++i) ref[i] = xv[i] * inv * wv[i];
    std::memcpy(static_cast<uint8_t *>(ctx.buffer_contents(ab)) + off_x,
                xv.data(), n * 4);
    std::memcpy(static_cast<uint8_t *>(ctx.buffer_contents(ab)) + off_w,
                wv.data(), n * 4);
    amg::KernelDispatch d0;
    d0.name = "amg_rmsnorm_multi_f32";
    d0.buffers = {ab, ab, ab};
    d0.offsets = {off_x, off_w, off_y};
    const uint32_t nn = n, one = 1;
    auto mk4 = [&](const void *p) {
      return std::vector<uint8_t>(static_cast<const uint8_t *>(p),
                                  static_cast<const uint8_t *>(p) + 4);
    };
    d0.args = {mk4(&nn), mk4(&one), mk4(&eps), mk4(&nn)};
    d0.grid = 128;
    d0.group = 128;
    double gpu0 = 0.0;
    CHECK(ctx.kernel_run_batch({d0}, &err, &gpu0));
    std::memcpy(got.data(),
                static_cast<const uint8_t *>(ctx.buffer_contents(ab)) +
                    off_y,
                n * 4);
    uint64_t abad = 0;
    double aworst = 0;
    for (uint32_t i = 0; i < n; ++i) {
      const double e = std::fabs(double(got[i]) - double(ref[i]));
      if (e > aworst) aworst = e;
      if (e > 1e-4) ++abad;
    }
    std::printf("arena replica (%s, classic batch): worst %.3g, %llu bad\n",
                big ? "BIG 3.2GiB" : "3.6GiB",
                aworst, (unsigned long long)abad);
    CHECK(abad == 0);
    /* same dispatch via ICB */
    uint64_t ricb = 0;
    std::vector<amg::IcbPatchSlot> rslots;
    CHECK(ctx.icb_encode({d0}, {}, &ricb, &rslots, &err));
    CHECK(ctx.icb_execute(ricb, &err));
    std::memcpy(got.data(),
                static_cast<const uint8_t *>(ctx.buffer_contents(ab)) +
                    off_y,
                n * 4);
    abad = 0;
    aworst = 0;
    for (uint32_t i = 0; i < n; ++i) {
      const double e = std::fabs(double(got[i]) - double(ref[i]));
      if (e > aworst) aworst = e;
      if (e > 1e-4) ++abad;
    }
    std::printf("arena replica (%s, icb): worst %.3g, %llu bad\n",
                big ? "BIG 3.2GiB" : "3.6GiB", aworst,
                (unsigned long long)abad);
    CHECK(abad == 0);
    ctx.icb_release(ricb);
    ctx.buffer_release(ab);
  }

  if (g_failures) {
    std::fprintf(stderr, "test_metal: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("test_metal: all checks passed\n");
  return 0;
}
