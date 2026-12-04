#include "metal.hpp"
#include "amg_metallib.h" /* generated: amg::embedded::metallib */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace amg {

namespace {

/* MTLGPUFamily raw values from MTLDevice.h:
 *   Apple9 = 1009 (M3-class), Apple10 = 1010 (M4-class), Apple11 = 1011 (M5-class) */
NSString *gpu_family_string(id<MTLDevice> dev) {
  const struct {
    NSUInteger value;
    const char *name;
  } fams[] = {
      {1011, "Apple11 (M5-class)"},
      {1010, "Apple10"},
      {1009, "Apple9 (M3/M4-class)"},
  };
  for (const auto &f : fams) {
    if ([dev supportsFamily:(MTLGPUFamily)f.value]) {
      return [NSString stringWithUTF8String:f.name];
    }
  }
  return @"pre-Apple9";
}

MetalInfo info_for(id<MTLDevice> dev) {
  MetalInfo i;
  i.device_name = dev.name.UTF8String ?: "unknown";
  i.gpu_family = gpu_family_string(dev).UTF8String ?: "unknown";
  i.recommended_max_working_set = uint64_t(dev.recommendedMaxWorkingSetSize);
  i.max_buffer_length = uint64_t(dev.maxBufferLength);
  i.unified_memory = dev.hasUnifiedMemory;
  i.icb_supported = [dev respondsToSelector:@selector(newIndirectCommandBufferWithDescriptor:maxCommandCount:options:)];
  /* Metal 4 entry point on the classic device: MTL4 command queues. */
  i.metal4_device = [dev respondsToSelector:@selector(newMTL4CommandQueue)];
  NSProcessInfo *pi = [NSProcessInfo processInfo];
  NSString *ver = [NSString stringWithFormat:@"%ld.%ld.%ld",
                                            (long)pi.operatingSystemVersion.majorVersion,
                                            (long)pi.operatingSystemVersion.minorVersion,
                                            (long)pi.operatingSystemVersion.patchVersion];
  i.os_version = ver.UTF8String ?: "unknown";
  return i;
}

}  // namespace

MetalInfo metal_probe() {
  MetalInfo info;
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return info;
    info = info_for(dev);
  }
  return info;
}

struct MetalContext::Impl {
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  id<MTLComputePipelineState> selftest_ps = nil;
  id<MTLBuffer> arena = nil;
  uint64_t arena_bytes = 0;
  std::vector<ArenaRegionSpec> regions;
  MetalInfo info;
  std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines;
  std::unordered_map<uint64_t, id<MTLBuffer>> buffers;
  uint64_t next_buffer_id = 1;
};

MetalContext::MetalContext() : impl_(new Impl) {}
MetalContext::~MetalContext() = default;

bool MetalContext::create(std::string *error) {
  @autoreleasepool {
    impl_->device = MTLCreateSystemDefaultDevice();
    if (!impl_->device) {
      if (error) *error = "no default Metal device found";
      return false;
    }
    impl_->queue = [impl_->device newCommandQueue];
    if (!impl_->queue) {
      if (error) *error = "failed to create command queue";
      return false;
    }
    impl_->info = info_for(impl_->device);
  }
  return true;
}

const MetalInfo &MetalContext::info() const { return impl_->info; }

bool MetalContext::arena_create(uint64_t bytes, std::string *error) {
  @autoreleasepool {
    if (!impl_->device) {
      if (error) *error = "context not created";
      return false;
    }
    if (bytes > impl_->info.max_buffer_length) {
      char buf[256];
      snprintf(buf, sizeof buf,
               "arena of %.2f GiB exceeds MTL maxBufferLength (%.2f GiB); "
               "multi-buffer arenas arrive with P1",
               double(bytes) / (1024.0 * 1024 * 1024),
               double(impl_->info.max_buffer_length) / (1024.0 * 1024 * 1024));
      if (error) *error = buf;
      return false;
    }
    impl_->arena = [impl_->device newBufferWithLength:(NSUInteger)bytes
                                              options:MTLResourceStorageModeShared];
    if (!impl_->arena) {
      if (error) *error = "MTLBuffer allocation failed";
      return false;
    }
    impl_->arena_bytes = bytes;
    /* Register the arena under its reserved id for kernel_run_1d binding. */
    impl_->buffers[kArenaBufferId] = impl_->arena;
  }
  return true;
}

void *MetalContext::arena_ptr() const {
  return impl_->arena ? impl_->arena.contents : nullptr;
}

uint64_t MetalContext::arena_bytes() const { return impl_->arena_bytes; }

void MetalContext::arena_set_regions(std::vector<ArenaRegionSpec> regions) {
  impl_->regions = std::move(regions);
}

std::string MetalContext::arena_dump() const {
  char buf[256];
  std::string out = "arena map:\n";
  snprintf(buf, sizeof buf, "  total: %llu bytes (%.2f GiB)\n",
           (unsigned long long)impl_->arena_bytes,
           double(impl_->arena_bytes) / (1024.0 * 1024 * 1024));
  out += buf;
  for (const auto &r : impl_->regions) {
    snprintf(buf, sizeof buf, "  %-12s offset %14llu  bytes %14llu (%.2f GiB)\n",
             r.name.c_str(), (unsigned long long)r.offset, (unsigned long long)r.bytes,
             double(r.bytes) / (1024.0 * 1024 * 1024));
    out += buf;
  }
  return out;
}

bool MetalContext::metallib_load(const unsigned char *data, size_t len, std::string *error) {
  @autoreleasepool {
    if (!impl_->device) {
      if (error) *error = "context not created";
      return false;
    }
    /* newLibraryWithData: takes dispatch_data_t; hand it a malloc'd copy that
     * dispatch owns and frees (DISPATCH_DATA_DESTRUCTOR_FREE). */
    void *copy = std::malloc(len);
    if (!copy) {
      if (error) *error = "out of memory copying metallib";
      return false;
    }
    std::memcpy(copy, data, len);
    dispatch_data_t dd = dispatch_data_create(copy, len, nil, DISPATCH_DATA_DESTRUCTOR_FREE);
    NSError *nserr = nil;
    impl_->library = [impl_->device newLibraryWithData:dd error:&nserr];
    if (!impl_->library) {
      if (error) {
        *error = nserr.localizedDescription.UTF8String ?: "newLibraryWithData failed";
      }
      return false;
    }
    id<MTLFunction> fn = [impl_->library newFunctionWithName:@"amg_selftest_fill"];
    if (!fn) {
      if (error) *error = "kernel 'amg_selftest_fill' not found in library";
      return false;
    }
    impl_->selftest_ps = [impl_->device newComputePipelineStateWithFunction:fn error:&nserr];
    if (!impl_->selftest_ps) {
      if (error) {
        *error = "pipeline state for 'amg_selftest_fill' failed: ";
        *error += nserr.localizedDescription.UTF8String ?: "?";
      }
      return false;
    }
  }
  return true;
}

bool MetalContext::kernel_load(const char *name, std::string *error) {
  @autoreleasepool {
    if (!impl_->library) {
      if (error) *error = "metallib not loaded";
      return false;
    }
    const std::string key(name);
    auto it = impl_->pipelines.find(key);
    if (it != impl_->pipelines.end()) return true;
    NSError *nserr = nil;
    id<MTLFunction> fn = [impl_->library newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
      if (error) *error = std::string("kernel '") + name + "' not found in library";
      return false;
    }
    id<MTLComputePipelineState> ps = [impl_->device newComputePipelineStateWithFunction:fn error:&nserr];
    if (!ps) {
      if (error) {
        *error = std::string("pipeline for '") + name + "' failed: ";
        *error += nserr.localizedDescription.UTF8String ?: "?";
      }
      return false;
    }
    impl_->pipelines[key] = ps;
  }
  return true;
}

uint64_t MetalContext::buffer_create(uint64_t bytes, const void *init_data,
                                     std::string *error) {
  @autoreleasepool {
    if (!impl_->device) {
      if (error) *error = "context not created";
      return 0;
    }
    if (bytes > impl_->info.max_buffer_length) {
      if (error) *error = "buffer exceeds maxBufferLength";
      return 0;
    }
    id<MTLBuffer> buf = [impl_->device newBufferWithLength:(NSUInteger)bytes
                                                   options:MTLResourceStorageModeShared];
    if (!buf) {
      if (error) *error = "MTLBuffer allocation failed";
      return 0;
    }
    if (init_data && bytes) {
      std::memcpy(buf.contents, init_data, size_t(bytes));
    }
    const uint64_t id_ = impl_->next_buffer_id++;
    impl_->buffers[id_] = buf;
    return id_;
  }
}

void *MetalContext::buffer_contents(uint64_t id_) {
  auto it = impl_->buffers.find(id_);
  return it == impl_->buffers.end() ? nullptr : it->second.contents;
}

void MetalContext::buffer_release(uint64_t id_) { impl_->buffers.erase(id_); }

bool MetalContext::kernel_run_1d(const char *name,
                                  const std::vector<uint64_t> &buffers,
                                  const std::vector<uint64_t> &offsets,
                                  const std::vector<std::pair<const void *, uint64_t>> &inline_args,
                                  uint64_t grid, uint32_t group,
                                  std::string *error) {
  @autoreleasepool {
    auto it = impl_->pipelines.find(name);
    if (it == impl_->pipelines.end()) {
      if (error) *error = std::string("kernel '") + name + "' not loaded";
      return false;
    }
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:it->second];
    for (size_t i = 0; i < buffers.size(); ++i) {
      auto bi = impl_->buffers.find(buffers[i]);
      if (bi == impl_->buffers.end()) {
        if (error) *error = "bad buffer id";
        return false;
      }
      const uint64_t off = i < offsets.size() ? offsets[i] : 0;
      [enc setBuffer:bi->second offset:(NSUInteger)off atIndex:i];
    }
    for (size_t i = 0; i < inline_args.size(); ++i) {
      [enc setBytes:inline_args[i].first
              length:(NSUInteger)inline_args[i].second
             atIndex:buffers.size() + i];
    }
    const uint64_t groups = (grid + group - 1) / group;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)grid, 1, 1)
   threadsPerThreadgroup:MTLSizeMake((NSUInteger)group, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    (void)groups;
  }
  return true;
}

bool MetalContext::kernel_run_batch(const std::vector<KernelDispatch> &dispatches,
                                    std::string *error, double *gpu_seconds) {
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    const auto bail = [&](const std::string &msg) {
      [enc endEncoding];
      if (error) *error = msg;
      return false;
    };
    for (const auto &d : dispatches) {
      auto it = impl_->pipelines.find(d.name);
      if (it == impl_->pipelines.end()) {
        return bail("kernel '" + d.name + "' not loaded");
      }
      [enc setComputePipelineState:it->second];
      for (size_t i = 0; i < d.buffers.size(); ++i) {
        auto bi = impl_->buffers.find(d.buffers[i]);
        if (bi == impl_->buffers.end()) {
          return bail("bad buffer id in batch");
        }
        const uint64_t off = i < d.offsets.size() ? d.offsets[i] : 0;
        [enc setBuffer:bi->second offset:(NSUInteger)off atIndex:i];
      }
      for (size_t i = 0; i < d.args.size(); ++i) {
        [enc setBytes:d.args[i].data()
                length:(NSUInteger)d.args[i].size()
               atIndex:d.buffers.size() + i];
      }
      [enc dispatchThreads:MTLSizeMake((NSUInteger)d.grid, 1, 1)
     threadsPerThreadgroup:MTLSizeMake((NSUInteger)d.group, 1, 1)];
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (gpu_seconds) {
      *gpu_seconds = [cb GPUEndTime] - [cb GPUStartTime];
    }
  }
  return true;
}

bool MetalContext::selftest(std::string *error, double *ms_submit_to_wait) {
  @autoreleasepool {
    if (!impl_->selftest_ps) {
      if (error) *error = "metallib not loaded";
      return false;
    }
    const uint64_t N = 1ull << 20; /* 1M elements */
    id<MTLBuffer> buf = [impl_->device newBufferWithLength:(NSUInteger)(N * 4)
                                                  options:MTLResourceStorageModeShared];
    if (!buf) {
      if (error) *error = "selftest buffer allocation failed";
      return false;
    }

    const uint32_t pattern = 0xA5C0FFEEu;

    const auto t0 = std::chrono::steady_clock::now();
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:impl_->selftest_ps];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc setBytes:&pattern length:sizeof(pattern) atIndex:1];
    NSUInteger tg = impl_->selftest_ps.threadExecutionWidth;
    if (!tg) tg = 64;
    [enc dispatchThreads:MTLSizeMake((NSUInteger)N, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    const auto t1 = std::chrono::steady_clock::now();

    if (ms_submit_to_wait) {
      *ms_submit_to_wait = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    const uint32_t *h = static_cast<const uint32_t *>(buf.contents);
    for (uint64_t i = 0; i < N; ++i) {
      if (h[i] != (pattern ^ uint32_t(i))) {
        if (error) *error = "kernel output mismatch at element " + std::to_string(i);
        return false;
      }
    }
  }
  return true;
}

}  // namespace amg
