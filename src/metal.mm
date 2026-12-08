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
  i.residency_sets_supported =
      [dev respondsToSelector:@selector(newResidencySetWithDescriptor:error:)];
  if (i.residency_sets_supported) {
    /* selector presence is not enough on virtualized devices: create
     * (and release) one to confirm the driver actually supports it. */
    @autoreleasepool {
      NSError *rserr = nil;
      MTLResidencySetDescriptor *rdesc =
          [[MTLResidencySetDescriptor alloc] init];
      id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:rdesc
                                                            error:&rserr];
      i.residency_sets_supported = (rs != nil);
    }
  }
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
  uint64_t next_buffer_id = 2; /* kArenaBufferId(1) is reserved: ids handed
                                 out here must never collide with it
                                 (2026-12-08: id 1 reused by pos_block and
                                 clobbered the arena binding — the whole
                                 zero-write arc) */
  /* P3.2 ICB table: id -> {icb, args pool, dispatch count} */
  struct IcbEntry {
    id<MTLIndirectCommandBuffer> icb = nil;
    id<MTLBuffer> pool = nil;
    id<MTLResidencySet> residency = nil; /* P3.2: pipelines must be
                                          * resident on macOS 26 drivers */
    uint32_t n = 0;
  };
  std::unordered_map<uint64_t, IcbEntry> icbs;
  uint64_t next_icb_id = 1;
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
    /* P3.2: create pipelines via the Metal 4 compiler path with ICB
     * support ENABLED. Classic newComputePipelineStateWithFunction leaves
     * the pipeline's indirect-command table unpopulated on this driver
     * (macOS 26 / AGX G16X): MTLIndirectComputeCommand
     * setComputePipelineState: then derefs NULL at +0xd48 and crashes.
     * The MTL4-created pipeline still conforms to MTLComputePipelineState,
     * so the classic dispatch path uses it unchanged. */
    id<MTLComputePipelineState> ps = nil;
    /* A/B: AMG_CLASSIC_PIPELINE=1 forces the classic pipeline creation
     * path (diagnostic for the zero-write regression). */
    static const bool classic_pipeline = [] {
      const char *e = getenv("AMG_CLASSIC_PIPELINE");
      return e && e[0] == '1';
    }();
    if (@available(macOS 26.0, *) && !classic_pipeline) {
      MTL4LibraryFunctionDescriptor *fdesc =
          [[MTL4LibraryFunctionDescriptor alloc] init];
      fdesc.name = [NSString stringWithUTF8String:name];
      fdesc.library = impl_->library;
      MTL4ComputePipelineDescriptor *pdesc =
          [[MTL4ComputePipelineDescriptor alloc] init];
      pdesc.computeFunctionDescriptor = fdesc;
      pdesc.supportIndirectCommandBuffers =
          MTL4IndirectCommandBufferSupportStateEnabled;
      MTL4CompilerDescriptor *cdesc = [[MTL4CompilerDescriptor alloc] init];
      id<MTL4Compiler> compiler =
          [impl_->device newCompilerWithDescriptor:cdesc error:&nserr];
      if (compiler) {
        ps = [compiler newComputePipelineStateWithDescriptor:pdesc
                                              compilerTaskOptions:nil
                                                        error:&nserr];
      }
    }
    if (!ps) {
      /* fall back to the classic path (also for pre-26 floors) */
      nserr = nil;
      id<MTLFunction> fn = [impl_->library newFunctionWithName:[NSString stringWithUTF8String:name]];
      if (!fn) {
        if (error) *error = std::string("kernel '") + name + "' not found in library";
        return false;
      }
      ps = [impl_->device newComputePipelineStateWithFunction:fn error:&nserr];
    }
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
    if (id_ == kArenaBufferId) {
      if (error) *error = "buffer id allocator collided with kArenaBufferId";
      return 0;
    }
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
  /* Diagnostic range hook (P3.2 item 8): AMG_DISPATCH_FROM/TO restricts
   * the encode loop to dispatches [from, to) so the failing step can be
   * isolated by bisection. */
  static const long dispatch_from = [] {
    const char *e = getenv("AMG_DISPATCH_FROM");
    return e ? strtol(e, nullptr, 10) : -1;
  }();
  static const long dispatch_to = [] {
    const char *e = getenv("AMG_DISPATCH_TO");
    return e ? strtol(e, nullptr, 10) : LONG_MAX;
  }();
  /* Diagnostic split hook (P3.2 arc): AMG_SPLIT_BATCH=1 executes each
   * dispatch as its own command buffer -- isolates multi-dispatch
   * encoder interaction from per-dispatch encoding. */
  static const bool split_batch =
      getenv("AMG_SPLIT_BATCH") && getenv("AMG_SPLIT_BATCH")[0] == '1';
  @autoreleasepool {
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    const auto bail = [&](const std::string &msg) {
      [enc endEncoding];
      if (error) *error = msg;
      return false;
    };
    for (size_t di = 0; di < dispatches.size(); ++di) {
      if (long(di) < dispatch_from || long(di) >= dispatch_to) continue;
      const auto &d = dispatches[di];
      if (di > 0 && split_batch) {
        /* flush the buffer so the next dispatch encodes standalone */
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
          if (error) {
            *error = "kernel_run_batch(split): status ";
            *error += std::to_string(int(cb.status));
            NSString *dsc = cb.error.localizedDescription;
            if (dsc) *error += dsc.UTF8String;
          }
          return false;
        }
        if (gpu_seconds) *gpu_seconds += [cb GPUEndTime] - [cb GPUStartTime];
        cb = [impl_->queue commandBuffer];
        enc = [cb computeCommandEncoder];
      }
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
    if (cb.status != MTLCommandBufferStatusCompleted) {
      if (error) {
        *error = "kernel_run_batch: status ";
        *error += std::to_string(int(cb.status));
        NSString *d = cb.error.localizedDescription;
        if (d) *error += d.UTF8String;
      }
      return false;
    }
    if (gpu_seconds) {
      *gpu_seconds = [cb GPUEndTime] - [cb GPUStartTime];
    }
  }
  return true;
}

bool MetalContext::icb_encode(
    const std::vector<KernelDispatch> &dispatches,
    const std::vector<IcbPatchSpec> &patch_specs, uint64_t *icb_id,
    std::vector<IcbPatchSlot> *slots, std::string *error) {
  @autoreleasepool {
    if (!impl_->device) {
      if (error) *error = "context not created";
      return false;
    }
    const uint32_t n = uint32_t(dispatches.size());
    if (!n) {
      if (error) *error = "empty dispatch queue";
      return false;
    }
    /* args pool: 16B-aligned slot per (dispatch, arg); max 8 args each */
    constexpr uint64_t kSlotBytes = 128; /* 8 args x 16B */
    const uint64_t pool_bytes = n * kSlotBytes;
    id<MTLBuffer> pool =
        [impl_->device newBufferWithLength:(NSUInteger)pool_bytes
                                    options:MTLResourceStorageModeShared];
    if (!pool) {
      if (error) *error = "ICB args pool allocation failed";
      return false;
    }
    /* resolve every pipeline up front so a missing kernel fails here */
    std::vector<id<MTLComputePipelineState>> pss(n, nil);
    for (uint32_t i = 0; i < n; ++i) {
      auto it = impl_->pipelines.find(dispatches[i].name);
      if (it == impl_->pipelines.end()) {
        if (error)
          *error = "kernel '" + dispatches[i].name + "' not loaded";
        return false;
      }
      pss[i] = it->second;
    }
    MTLIndirectCommandBufferDescriptor *desc =
        [[MTLIndirectCommandBufferDescriptor alloc] init];
    desc.commandTypes = MTLIndirectCommandTypeConcurrentDispatchThreads;
    desc.inheritPipelineState = NO;
    desc.inheritBuffers = NO;
    desc.maxKernelBufferBindCount = 16;
    id<MTLIndirectCommandBuffer> icb =
        [impl_->device newIndirectCommandBufferWithDescriptor:desc
                                                maxCommandCount:(NSUInteger)n
                                                        options:MTLResourceStorageModePrivate];
    if (!icb) {
      if (error) *error = "indirect command buffer allocation failed";
      return false;
    }
    if (icb.size != n) {
      if (error) *error = "icb size mismatch";
      return false;
    }
    /* REQUIRED on this driver (macOS 26 / AGX G16X): every pipeline AND
     * every bound buffer (incl. the args pool) must be resident during
     * execution -- without the buffers in the set, commands complete
     * with zero writes. MTLResource conforms to MTLAllocation. */
    id<MTLResidencySet> residency = nil;
    {
      NSError *nserr = nil;
      MTLResidencySetDescriptor *rdesc =
          [[MTLResidencySetDescriptor alloc] init];
      rdesc.initialCapacity = pss.size() + dispatches.size();
      residency = [impl_->device newResidencySetWithDescriptor:rdesc
                                                          error:&nserr];
      if (!residency) {
        if (error) {
          *error = "residency set creation failed: ";
          *error += nserr.localizedDescription.UTF8String ?: "?";
        }
        return false;
      }
      for (id<MTLComputePipelineState> ps : pss) {
        [residency addAllocation:ps];
      }
      NSMutableArray<id<MTLBuffer>> *res =
          [NSMutableArray arrayWithCapacity:dispatches.size() + 1];
      [res addObject:pool];
      for (const auto &kd : dispatches) {
        for (uint64_t bid : kd.buffers) {
          auto bi = impl_->buffers.find(bid);
          if (bi != impl_->buffers.end() &&
              ![res containsObject:bi->second]) {
            [res addObject:bi->second];
          }
        }
      }
      for (id<MTLBuffer> b in res) [residency addAllocation:b];
      [residency commit];
      [residency requestResidency];
    }
    uint8_t *poolp = static_cast<uint8_t *>(pool.contents);
    for (uint32_t d = 0; d < n; ++d) {
      const KernelDispatch &kd = dispatches[d];
      id<MTLIndirectComputeCommand> cmd = [icb indirectComputeCommandAtIndex:d];
      [cmd setComputePipelineState:pss[d]];
      for (size_t i = 0; i < kd.buffers.size(); ++i) {
        auto bi = impl_->buffers.find(kd.buffers[i]);
        if (bi == impl_->buffers.end()) {
          if (error) *error = "bad buffer id in ICB queue";
          return false;
        }
        const uint64_t off = i < kd.offsets.size() ? kd.offsets[i] : 0;
        [cmd setKernelBuffer:bi->second offset:(NSUInteger)off atIndex:i];
      }
      for (size_t j = 0; j < kd.args.size(); ++j) {
        const uint64_t slot = uint64_t(d) * kSlotBytes + uint64_t(j) * 16;
        std::memcpy(poolp + slot, kd.args[j].data(), kd.args[j].size());
        [cmd setKernelBuffer:pool offset:(NSUInteger)slot
                     atIndex:kd.buffers.size() + j];
      }
      /* Order barrier (2026-12-08): MTLIndirectComputeCommand only offers
       * concurrentDispatch*, which lets adjacent ICB commands overlap;
       * layer kernels read each other's outputs (kv_write -> flash ->
       * kv_cache), so that race flapped layer-0 attention
       * (nondeterministic attn garbage while q/k stayed byte-stable).
       * setBarrier forces the NEXT command to wait — insert before every
       * dispatch except the first. */
      if (d > 0) [cmd setBarrier];
      [cmd concurrentDispatchThreads:MTLSizeMake((NSUInteger)kd.grid, 1, 1)
                threadsPerThreadgroup:MTLSizeMake((NSUInteger)kd.group, 1, 1)];
    }
    /* mark the position-dependent fields for per-token patching */
    if (slots) {
      slots->clear();
      for (const auto &s : patch_specs) {
        if (s.dispatch >= n || s.arg >= dispatches[s.dispatch].args.size()) {
          if (error) *error = "bad patch spec in IB encode";
          return false;
        }
        IcbPatchSlot slot;
        slot.pool_offset = uint64_t(s.dispatch) * kSlotBytes +
                           uint64_t(s.arg) * 16 + s.byte_off;
        slot.kind = s.kind;
        slots->push_back(slot);
      }
    }
    const uint64_t id = impl_->next_icb_id++;
    impl_->icbs[id] = {icb, pool, residency, n};
    if (icb_id) *icb_id = id;
    return true;
  }
}

uint8_t *MetalContext::icb_pool_ptr(uint64_t icb_id) {
  auto it = impl_->icbs.find(icb_id);
  return it == impl_->icbs.end()
             ? nullptr
             : static_cast<uint8_t *>(it->second.pool.contents);
}

bool MetalContext::icb_execute(uint64_t icb_id, std::string *error,
                               double *gpu_seconds) {
  @autoreleasepool {
    auto it = impl_->icbs.find(icb_id);
    if (it == impl_->icbs.end()) {
      if (error) *error = "bad icb id";
      return false;
    }
    id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
    if (it->second.residency) {
      [cb useResidencySet:it->second.residency];
    }
    id<MTLComputeCommandEncoder> enc =
        [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    [enc executeCommandsInBuffer:it->second.icb
                       withRange:NSMakeRange(0, it->second.n)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      if (error) {
        *error = "icb execute: status ";
        *error += std::to_string(int(cb.status));
        NSString *d = cb.error.localizedDescription;
        if (d) *error += d.UTF8String;
      }
      return false;
    }
    if (gpu_seconds) {
      *gpu_seconds = [cb GPUEndTime] - [cb GPUStartTime];
    }
  }
  return true;
}

void MetalContext::icb_release(uint64_t icb_id) { impl_->icbs.erase(icb_id); }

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
