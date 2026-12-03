#include "dequant.hpp"

#include <vector>

#include <cstring>

namespace amg {

float fp16_to_fp32(uint16_t h) {
  const uint32_t sign = (h >> 15) & 1u;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t frac = h & 0x3FFu;
  uint32_t bits;
  if (exp == 0) {
    if (frac == 0) {
      bits = sign << 31; /* +-0 */
    } else {
      /* subnormal: normalize. value = frac * 2^-24; after s shifts,
       * value = (1 + r/1024) * 2^(-14 - s) -> fp32 exp field 113 - s.
       * (e starts at 1: after s shifts e = 1 - s, and 112 + e = 113 - s.) */
      int e = 1;
      uint32_t f = frac;
      do {
        f <<= 1;
        --e;
      } while (!(f & 0x400u));
      bits = (sign << 31) | (uint32_t(112 + e) << 23) | ((f & 0x3FFu) << 13);
    }
  } else if (exp == 0x1F) {
    bits = (sign << 31) | (0xFFu << 23) | (frac << 13); /* inf / nan */
  } else {
    bits = (sign << 31) | (uint32_t(exp - 15 + 127) << 23) | (frac << 13);
  }
  float out;
  std::memcpy(&out, &bits, 4);
  return out;
}

void dequant_q8_0(const uint8_t *blocks, uint64_t n_elements, float *out) {
  const uint64_t nb = n_elements / 32;
  const BlockQ8_0 *b = reinterpret_cast<const BlockQ8_0 *>(blocks);
  for (uint64_t i = 0; i < nb; ++i) {
    const float d = fp16_to_fp32(b[i].d);
    for (int j = 0; j < 32; ++j) out[i * 32 + uint64_t(j)] = float(b[i].qs[j]) * d;
  }
}

/* 6-bit scale/min extraction from the 12-byte scales array (ggml
 * get_scale_min_k4, j in 0..7). */
static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d,
                                    uint8_t *m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

void dequant_q4_k(const uint8_t *blocks, uint64_t n_elements, float *out) {
  const uint64_t nb = n_elements / 256;
  const BlockQ4_K *b = reinterpret_cast<const BlockQ4_K *>(blocks);
  for (uint64_t i = 0; i < nb; ++i) {
    const uint8_t *q = b[i].qs;
    const float d = fp16_to_fp32(b[i].d);
    const float mn = fp16_to_fp32(b[i].dmin);
    int is = 0;
    uint8_t sc, m;
    for (int j = 0; j < 256; j += 64) {
      get_scale_min_k4(is + 0, b[i].scales, &sc, &m);
      const float d1 = d * sc, m1 = mn * m;
      get_scale_min_k4(is + 1, b[i].scales, &sc, &m);
      const float d2 = d * sc, m2 = mn * m;
      for (int l = 0; l < 32; ++l) *out++ = d1 * float(q[l] & 0xF) - m1;
      for (int l = 0; l < 32; ++l) *out++ = d2 * float(q[l] >> 4) - m2;
      q += 32;
      is += 2;
    }
  }
}

void dequant_q6_k(const uint8_t *blocks, uint64_t n_elements, float *out) {
  const uint64_t nb = n_elements / 256;
  const BlockQ6_K *b = reinterpret_cast<const BlockQ6_K *>(blocks);
  for (uint64_t i = 0; i < nb; ++i) {
    const float d = fp16_to_fp32(b[i].d);
    const uint8_t *ql = b[i].ql;
    const uint8_t *qh = b[i].qh;
    const int8_t *sc = b[i].scales;
    float *y = out + i * 256;
    for (int n = 0; n < 256; n += 128) {
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const int q1 = int(ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
        const int q2 = int(ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
        const int q3 = int(ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
        const int q4 = int(ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        y[l + 0] = d * sc[is + 0] * float(q1 - 32);
        y[l + 32] = d * sc[is + 2] * float(q2 - 32);
        y[l + 64] = d * sc[is + 4] * float(q3 - 32);
        y[l + 96] = d * sc[is + 6] * float(q4 - 32);
      }
      y += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
  }
}

bool dequant_row(uint32_t ggml_type, const uint8_t *blocks, uint64_t n_elements,
                 float *out) {
  switch (ggml_type) {
    case 0: /* F32 */
      std::memcpy(out, blocks, size_t(n_elements) * 4);
      return true;
    case 1: { /* F16 */
      const uint16_t *h = reinterpret_cast<const uint16_t *>(blocks);
      for (uint64_t i = 0; i < n_elements; ++i) out[i] = fp16_to_fp32(h[i]);
      return true;
    }
    case 8:
      dequant_q8_0(blocks, n_elements, out);
      return true;
    case 12:
      dequant_q4_k(blocks, n_elements, out);
      return true;
    case 14:
      dequant_q6_k(blocks, n_elements, out);
      return true;
    default:
      return false;
  }
}

void gemv_ref(uint32_t ggml_type, const uint8_t *w_blocks, uint64_t rows,
              uint64_t k, const float *x, float *out) {
  uint64_t block_elems, block_bytes;
  switch (ggml_type) {
    case 0:
    case 1:
      block_elems = 1;
      block_bytes = ggml_type == 0 ? 4 : 2;
      break;
    case 8:
      block_elems = 32;
      block_bytes = 34;
      break;
    case 12:
      block_elems = 256;
      block_bytes = 144;
      break;
    case 14:
      block_elems = 256;
      block_bytes = 210;
      break;
    default:
      return;
  }
  const uint64_t per_row = k / block_elems * block_bytes;
  std::vector<float> wrow(k);
  for (uint64_t r = 0; r < rows; ++r) {
    dequant_row(ggml_type, w_blocks + r * per_row, k, wrow.data());
    float acc = 0.0f;
    for (uint64_t i = 0; i < k; ++i) acc += wrow[i] * x[i];
    out[r] = acc;
  }
}

}  // namespace amg
