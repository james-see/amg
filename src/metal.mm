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
