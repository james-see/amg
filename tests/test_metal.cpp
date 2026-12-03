/* Metal runtime test: device probe, arena allocation + CPU visibility,
 * embedded-metallib load, and the kernel round-trip self-test.
 */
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

  if (g_failures) {
    std::fprintf(stderr, "test_metal: %d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("test_metal: all checks passed\n");
  return 0;
}
