// amg -- P0 self-test kernel.
// Writes pattern ^ thread_id across the whole grid; the host verifies every
// element after one submit + one wait. Proves the build-time .metallib
// pipeline, command encoding, and shared-memory round-trip end to end.

#include <metal_stdlib>
using namespace metal;

kernel void amg_selftest_fill(device uint32_t *out [[buffer(0)]],
                              constant uint32_t &pattern [[buffer(1)]],
                              uint32_t tid [[thread_position_in_grid]]) {
    out[tid] = pattern ^ tid;
}

// ICB probe variant: pattern via a DEVICE pointer (classic ICBs copy
// constant-address-space args into the command at encode time, freezing
// them; device-space bindings stay live for per-token patching).
kernel void amg_selftest_fill_dev(device uint32_t *out [[buffer(0)]],
                                  const device uint32_t *pattern [[buffer(1)]],
                                  uint32_t tid [[thread_position_in_grid]]) {
    out[tid] = pattern[0] ^ tid;
}
