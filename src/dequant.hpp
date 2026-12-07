/* CPU dequant reference for GGML block formats (P1.3).
 *
 * Formulas mirror ggml-quants.c exactly (ggml-org/ggml, MIT):
 *   Q8_0:  y[j]       = qs[j] * d
 *   Q4_K:  y[lo 32]   = (d * sc) * lo_nibble  - (min * m)     per 32-subblock
 *          y[hi 32]   = (d * sc) * hi_nibble  - (min * m)
 *   Q6_K:  y[l..l+96] = d * scale6 * ((qbits | hibits) - 32)
 * These are the correctness ground truth for the Metal kernels and are
 * also used in tests to validate against random block data.
 */
#pragma once

#include <cstdint>

namespace amg {

/* Block layouts (byte-exact with ggml; no padding). */
struct BlockQ8_0 {
  uint16_t d;
  int8_t qs[32];
};
struct BlockQ4_K {
  uint16_t d;
  uint16_t dmin;
  uint8_t scales[12];
  uint8_t qs[128];
};
struct BlockQ6_K {
  uint8_t ql[128];
  uint8_t qh[64];
  int8_t scales[16];
  uint16_t d;
};
static_assert(sizeof(BlockQ8_0) == 34, "q8_0 block must be 34 bytes");
static_assert(sizeof(BlockQ4_K) == 144, "q4_k block must be 144 bytes");
static_assert(sizeof(BlockQ6_K) == 210, "q6_k block must be 210 bytes");

/* Bit-exact IEEE 754 half -> float (handles subnormals, inf, nan). */
float fp16_to_fp32(uint16_t h);

/* Dequantize n elements from raw block bytes; out must hold n floats. */
void dequant_q8_0(const uint8_t *blocks, uint64_t n_elements, float *out);
void dequant_q4_k(const uint8_t *blocks, uint64_t n_elements, float *out);
void dequant_q6_k(const uint8_t *blocks, uint64_t n_elements, float *out);

/* Dispatch by GGML tensor type (8 = Q8_0, 12 = Q4_K, 14 = Q6_K,
 * 0 = F32 raw). Returns false for unsupported types. */
bool dequant_row(uint32_t ggml_type, const uint8_t *blocks, uint64_t n_elements,
                 float *out);

/* Reference GEMV: W is a GGUF-format [rows x k] tensor (k contiguous),
 * x is [k]; out[row] = dot(dequant(W_row), x). */
void gemv_ref(uint32_t ggml_type, const uint8_t *w_blocks, uint64_t rows,
              uint64_t k, const float *x, float *out);

/* ---- P2 repack: GPU-friendly layouts for wide (uint4) loads ------------
 *
 * The decode GEMV reads each weight row once per token; the raw GGUF block
 * layout forces 1-byte-per-lane loads. At load time, amg rewrites each
 * row into a scale-separated layout (lossless; dequant math identical):
 *
 *   q8_0 row: [d: nblk*2B, padded to 16] [qs: nblk*32B]
 *             16B chunk c -> elements [16c,16c+16), block c/2, d[c/2]
 *   q4_k row: [hdr: nblk*16B (d,dmin,scales[12])] [nib: nblk*128B]
 *             16B chunk c of nib -> block c/8, group c/16, half (c/8)&1
 *   q6_k row: [hdr: nblk*32B (scales[16] @0, d @16)] [data: nblk*192B]
 *             data block b holds 4 48B groups (n in {0,128} x l0 in
 *             {0,16}): [ql(l0..16)][ql(l0+32..)][qh(l0..16)]
 *             16B chunk c -> block c/4, group c%4
 */
uint64_t repacked_row_bytes(uint32_t ggml_type, uint64_t k);
/* dst must hold repacked_row_bytes(type, k). src is the raw GGUF row. */
void repack_row(uint32_t ggml_type, const uint8_t *src, uint8_t *dst,
                uint64_t k);
/* P3.2 PRE-DECODED q4_k repack: scales stored as ready fp32 products
 * (d*s, d*mn) -- the GEMV kernels do zero scale-decode ALU. Row stride =
 * nb*192 (+33% bytes; the scale decode was the measured bottleneck). */
void repack_row_pre12(const uint8_t *src, uint8_t *dst, uint64_t k);
void dequant_row_repacked_pre12(const uint8_t *src, uint64_t k, float *out);
uint64_t repacked_pre_row_bytes_12(uint64_t k);

/* P3.2 PRE-DECODED q6_k: scales stored as ready fp32 (d * int8 scale);
 * row stride nb*256. */
void repack_row_pre14(const uint8_t *src, uint8_t *dst, uint64_t k);
void dequant_row_repacked_pre14(const uint8_t *src, uint64_t k, float *out);
uint64_t repacked_pre_row_bytes_14(uint64_t k);

/* Reference dequant of a REPACKED row (verify + tests; the GPU kernels
 * mirror this math exactly). */
void dequant_row_repacked(uint32_t ggml_type, const uint8_t *src, uint64_t k,
                          float *out);

}  // namespace amg
