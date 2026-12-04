/* Metal runtime for amg (P0): device probe, unified arena buffer,
 * embedded .metallib loading, and a kernel round-trip self-test.
 *
 * All ObjC/Metal objects live behind a pimpl so this header is pure C++.
 */
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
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

/* One queued compute dispatch. Arg bytes are copied in at build time,
 * so the queue can outlive the caller's locals. */
struct KernelDispatch {
  std::string name;
  std::vector<uint64_t> buffers;
  std::vector<uint64_t> offsets;
  std::vector<std::vector<uint8_t>> args; /* copied inline bytes */
  uint64_t grid = 1;
  uint32_t group = 32;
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
  /* Reserved id under which the arena MTLBuffer is registered, so compute
   * can bind sub-ranges of it via kernel_run_1d offsets. */
  static constexpr uint64_t kArenaBufferId = 1;
  uint64_t arena_buffer_id() const { return kArenaBufferId; }

  /* Attach the plan's region table (for dumps). */
  void arena_set_regions(std::vector<ArenaRegionSpec> regions);
  std::string arena_dump() const;

  /* Load a compiled .metallib from bytes (embedded or file). */
  bool metallib_load(const unsigned char *data, size_t len, std::string *error);

  /* ---- generic compute (used by tests and later phases) ---- */

  /* Create (and cache) a compute pipeline by kernel function name. */
  bool kernel_load(const char *name, std::string *error);

  /* Allocate a shared-storage buffer, optionally initializing it from host
   * memory. Returns a nonzero id. */
  uint64_t buffer_create(uint64_t bytes, const void *init_data, std::string *error);
  /* CPU-visible contents pointer of a buffer (unified memory). */
  void *buffer_contents(uint64_t id);
  /* Drop a buffer. */
  void buffer_release(uint64_t id);

  /* Dispatch a 1D grid. Buffers bind at indices 0..n-1 (offsets parallel,
   * empty = all zero); inline_args bind as bytes at the following indices
   * (small scalars/constants). Waits for completion. */
  bool kernel_run_1d(const char *name, const std::vector<uint64_t> &buffers,
                      const std::vector<uint64_t> &offsets,
                      const std::vector<std::pair<const void *, uint64_t>> &inline_args,
                      uint64_t grid, uint32_t group, std::string *error);

  /* Batch: encode the whole list onto ONE command buffer in order and
   * commit+wait once. P2's single-submit-per-step mechanism; dispatches
   * on one compute encoder execute in order. gpu_seconds (optional)
   * receives GPU execution time. */
  bool kernel_run_batch(const std::vector<KernelDispatch> &dispatches,
                        std::string *error, double *gpu_seconds = nullptr);

  /* Encode + execute the amg_selftest_fill kernel and verify 1M results.
   * ms_submit_to_wait (optional) receives the submit->wait duration. */
  bool selftest(std::string *error, double *ms_submit_to_wait);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace amg
