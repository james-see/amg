/* Metal runtime for amg (P0): device probe, unified arena buffer,
 * embedded .metallib loading, and a kernel round-trip self-test.
 *
 * All ObjC/Metal objects live behind a pimpl so this header is pure C++.
 */
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace amg {

struct MetalInfo {
  std::string device_name;  /* e.g. "Apple M4 Max" */
  std::string gpu_family;    /* "Apple11 (M5-class)" etc. */
  std::string os_version;   /* "26.2.1" */
  uint64_t recommended_max_working_set = 0;
  uint64_t max_buffer_length = 0;
  bool unified_memory = false;
  bool icb_supported = false;    /* classic MTLIndirectCommandBuffer */
  bool metal4_device = false;     /* device conforms to MTL4Device */
};

/* Probe the default GPU without keeping it alive. */
MetalInfo metal_probe();

struct ArenaRegionSpec {
  std::string name;
  uint64_t offset;
  uint64_t bytes;
};

class MetalContext {
 public:
  MetalContext();
  ~MetalContext();
  MetalContext(const MetalContext &) = delete;
  MetalContext &operator=(const MetalContext &) = delete;

  /* Create device + command queue. */
  bool create(std::string *error);
  const MetalInfo &info() const; /* valid after create() */

  /* Allocate the unified arena as a single shared-storage MTLBuffer.
   * Fails (with a P1 note) if the size exceeds MTL maxBufferLength. */
  bool arena_create(uint64_t bytes, std::string *error);
  void *arena_ptr() const; /* CPU-visible; unified memory */
  uint64_t arena_bytes() const;
  /* Attach the plan's region table (for dumps). */
  void arena_set_regions(std::vector<ArenaRegionSpec> regions);
  std::string arena_dump() const;

  /* Load a compiled .metallib from bytes (embedded or file). */
  bool metallib_load(const unsigned char *data, size_t len, std::string *error);

  /* Encode + execute the amg_selftest_fill kernel and verify 1M results.
   * ms_submit_to_wait (optional) receives the submit->wait duration. */
  bool selftest(std::string *error, double *ms_submit_to_wait);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace amg
