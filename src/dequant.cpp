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

/* ---- P2 repack ----------------------------------------------------------- */

static uint64_t align16(uint64_t x) { return (x + 15) & ~15ull; }

uint64_t repacked_row_bytes(uint32_t t, uint64_t k) {
  switch (t) {
    case 8: {
      const uint64_t nb = k / 32;
      return align16(nb * 2) + nb * 32;
    }
    case 12: {
      const uint64_t nb = k / 256;
      return nb * 16 + nb * 128; /* hdr + nibbles (same total as raw) */
    }
    case 14: {
      const uint64_t nb = k / 256;
      return nb * 32 + nb * 192; /* hdr + 4 data groups per block */
    }
    default:
      return 0; /* F32/F16/BF16 pass through raw */
  }
}

/* P3.2 pre-decoded q4_k repack: the scale decode (2x fp16->f32 + 2x
 * 6-bit scale extraction per chunk) was measured as the GEMV bottleneck
 * (contig+hdr ~250 GB/s vs contig no-hdr ~460 GB/s). This layout stores
 * the eight per-sub-block products (d*s, d*mn) as ready fp32 so the
 * kernel loads 2x8B per chunk and does ZERO decode ALU:
 *   per block: [scales: 16 fp32 = 64B][qs: 128B]
 * Row stride = nb*192 (vs nb*144, +33% bytes, ~1.4x+ measured rate). Lossless w.r.t.
 * the CPU mirror: the products are exactly the fp32 values the mirror
 * computes for the same sub-block. */
void repack_row_pre12(const uint8_t *src, uint8_t *dst, uint64_t k) {
  const uint64_t nb = k / 256;
  const BlockQ4_K *b = reinterpret_cast<const BlockQ4_K *>(src);
  uint8_t *qs = dst + nb * 64; /* 8 sub-blocks x 2 fp32 = 64B/block */
  for (uint64_t i = 0; i < nb; ++i) {
    const float d = fp16_to_fp32(uint16_t(b[i].d) | 0);
    const float mn = fp16_to_fp32(uint16_t(b[i].dmin) | 0);
    /* q4_k has EIGHT 32-element sub-blocks; sub-block s (0..7) has its
     * (scale, min) at get_scale_min_k4(s). Store (d*s, mn*m) per sub-block
     * as adjacent fp32 pairs, so a chunk (block b, group g) loads its
     * (d1,mm1,d2,mm2) = sub-blocks (2g, 2g+1) with ONE 16B load. */
    float *sc = reinterpret_cast<float *>(dst + i * 64);
    for (uint64_t s = 0; s < 8; ++s) {
      uint8_t sv, mv;
      get_scale_min_k4(int(s), b[i].scales, &sv, &mv);
      sc[s * 2 + 0] = d * float(sv);
      sc[s * 2 + 1] = mn * float(mv);
    }
    std::memcpy(qs + i * 128, b[i].qs, 128);
  }
}

void dequant_row_repacked_pre12(const uint8_t *src, uint64_t k, float *out) {
  const uint64_t nb = k / 256;
  const uint8_t *qs = src + nb * 64;
  for (uint64_t i = 0; i < nb; ++i) {
    const float *sc = reinterpret_cast<const float *>(src + i * 64);
    for (uint64_t w8 = 0; w8 < 8; ++w8) {
      const uint64_t g = w8 >> 1, hlf = w8 & 1;
      const float d1 = sc[4 * g + 0], mm1 = sc[4 * g + 1];
      const float d2 = sc[4 * g + 2], mm2 = sc[4 * g + 3];
      const uint8_t *q = qs + i * 128 + w8 * 16;
      const uint64_t lo = 64 * g + 16 * hlf, hi = lo + 32;
      for (uint64_t j = 0; j < 16; ++j) {
        out[i * 256 + lo + j] = d1 * float(q[j] & 0xF) - mm1;
        out[i * 256 + hi + j] = d2 * float(q[j] >> 4) - mm2;
      }
    }
  }
}

uint64_t repacked_pre_row_bytes_12(uint64_t k) { return (k / 256) * 192; }

/* P3.2 pre-decoded q6_k: per block [16 fp32 (d * int8 scale)][192B data]
 * (the repacked data groups are unchanged). A chunk's 4 scales (s1..s4
 * for grp) are one 16B load. Stride nb*256 (vs nb*224, +14% bytes). */
void repack_row_pre14(const uint8_t *src, uint8_t *dst, uint64_t k) {
  const uint64_t nb = k / 256;
  const BlockQ6_K *b = reinterpret_cast<const BlockQ6_K *>(src);
  uint8_t *data = dst + nb * 64;
  for (uint64_t i = 0; i < nb; ++i) {
    float *sc = reinterpret_cast<float *>(dst + i * 64);
    const float d = fp16_to_fp32(b[i].d);
    /* store the 4 products per CHUNK (grp) contiguously: the kernel's
     * s1..s4 for grp are scales[n_off + isi + {0,2,4,6}] (stride 2),
     * NOT 4 consecutive scales. */
    for (uint32_t grp = 0; grp < 4; ++grp) {
      const uint32_t n_off = (grp / 2) * 8;
      const uint32_t isi = grp & 1;
      float *g = sc + grp * 4;
      g[0] = d * float(b[i].scales[n_off + isi + 0]);
      g[1] = d * float(b[i].scales[n_off + isi + 2]);
      g[2] = d * float(b[i].scales[n_off + isi + 4]);
      g[3] = d * float(b[i].scales[n_off + isi + 6]);
    }
    uint8_t *dd = data + i * 192;
    for (uint32_t grp = 0; grp < 4; ++grp) {
      const uint64_t no = (grp / 2) * 64;
      const uint64_t nq = (grp / 2) * 32;
      const uint32_t l0 = (grp % 2) * 16;
      uint8_t *g = dd + grp * 48;
      std::memcpy(g + 0, b[i].ql + no + l0, 16);
      std::memcpy(g + 16, b[i].ql + no + l0 + 32, 16);
      std::memcpy(g + 32, b[i].qh + nq + l0, 16);
    }
  }
}

void dequant_row_repacked_pre14(const uint8_t *src, uint64_t k, float *out) {
  const uint64_t nb = k / 256;
  const uint8_t *data = src + nb * 64;
  for (uint64_t i = 0; i < nb; ++i) {
    const float *sc = reinterpret_cast<const float *>(src + i * 64);
    for (uint32_t grp = 0; grp < 4; ++grp) {
      const uint64_t n = (grp / 2) * 128;
      const uint64_t n_off = (grp / 2) * 8;
      const uint32_t l0 = (grp % 2) * 16;
      const uint32_t isi = grp & 1;
      const float *g = sc + grp * 4;
      const float s1 = g[0], s2 = g[1], s3 = g[2], s4 = g[3];
      const uint8_t *g48 = data + i * 192 + (size_t)grp * 48;
      const uint8_t *ql_lo = g48;
      const uint8_t *ql_hi = g48 + 16;
      const uint8_t *qh = g48 + 32;
      const uint64_t e0 = 256 * i + n + l0;
      for (uint64_t j = 0; j < 16; ++j) {
        const int q1 = int(ql_lo[j] & 0xF) | (((qh[j] >> 0) & 3) << 4);
        const int q2 = int(ql_hi[j] & 0xF) | (((qh[j] >> 2) & 3) << 4);
        const int q3 = int(ql_lo[j] >> 4) | (((qh[j] >> 4) & 3) << 4);
        const int q4 = int(ql_hi[j] >> 4) | (((qh[j] >> 6) & 3) << 4);
        out[e0 + j] = s1 * float(q1 - 32);
        out[e0 + 32 + j] = s2 * float(q2 - 32);
        out[e0 + 64 + j] = s3 * float(q3 - 32);
        out[e0 + 96 + j] = s4 * float(q4 - 32);
      }
    }
  }
}

uint64_t repacked_pre_row_bytes_14(uint64_t k) { return (k / 256) * 256; }

void repack_row(uint32_t t, const uint8_t *src, uint8_t *dst, uint64_t k) {
  switch (t) {
    case 0: /* F32/F16 rows repack as a raw copy (repacked_row_bytes == 0
     * means the arena keeps the raw layout). Kept explicit so callers
     * that repack blindly (unit tests) get correct data. */
      std::memcpy(dst, src, size_t(k) * 4);
      return;
    case 1:
      std::memcpy(dst, src, size_t(k) * 2);
      return;
    case 8: { /* q8_0: [d padded][qs] */
      const uint64_t nb = k / 32;
      const uint64_t d_pad = align16(nb * 2);
      const BlockQ8_0 *b = reinterpret_cast<const BlockQ8_0 *>(src);
      for (uint64_t i = 0; i < nb; ++i) {
        std::memcpy(dst + i * 2, &b[i].d, 2);
        std::memcpy(dst + d_pad + i * 32, b[i].qs, 32);
      }
      return;
    }
    case 12: { /* q4_k: [hdr 16B][nib 128B] */
      const uint64_t nb = k / 256;
      const BlockQ4_K *b = reinterpret_cast<const BlockQ4_K *>(src);
      for (uint64_t i = 0; i < nb; ++i) {
        uint8_t *h = dst + i * 16;
        std::memcpy(h + 0, &b[i].d, 2);
        std::memcpy(h + 2, &b[i].dmin, 2);
        std::memcpy(h + 4, b[i].scales, 12);
        std::memcpy(dst + nb * 16 + i * 128, b[i].qs, 128);
      }
      return;
    }
    case 14: { /* q6_k: [hdr: sc16 + d][data: 4x48B per block] */
      const uint64_t nb = k / 256;
      const BlockQ6_K *b = reinterpret_cast<const BlockQ6_K *>(src);
      uint8_t *data = dst + nb * 32;
      for (uint64_t i = 0; i < nb; ++i) {
        uint8_t *h = dst + i * 32;
        std::memcpy(h + 0, b[i].scales, 16);
        std::memcpy(h + 16, &b[i].d, 2);
        /* 4 groups: (n, l0) for n in {0,128}, l0 in {0,16}:
         * [ql(n_off + l0 .. +16)][ql(n_off + l0+32 .. +16)][qh(n_offq + l0 .. +16)] */
        const uint8_t *ql = b[i].ql;
        const uint8_t *qh = b[i].qh;
        for (uint32_t grp = 0; grp < 4; ++grp) {
          const uint64_t no = (grp / 2) * 64;   /* ql offset for n */
          const uint64_t nq = (grp / 2) * 32;   /* qh offset for n */
          const uint32_t l0 = (grp % 2) * 16;
          uint8_t *g = data + i * 192 + grp * 48;
          std::memcpy(g + 0, ql + no + l0, 16);
          std::memcpy(g + 16, ql + no + l0 + 32, 16);
          std::memcpy(g + 32, qh + nq + l0, 16);
        }
      }
      return;
    }
    default:
      return;
  }
}

void dequant_row_repacked(uint32_t t, const uint8_t *src, uint64_t k,
                          float *out) {
  switch (t) {
    case 8: {
      const uint64_t nb = k / 32;
      const uint64_t d_pad = align16(nb * 2);
      for (uint64_t i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32(
            uint16_t(src[i * 2]) | (uint16_t(src[i * 2 + 1]) << 8));
        for (uint32_t j = 0; j < 32; ++j) {
          out[i * 32 + j] =
              float(reinterpret_cast<const int8_t *>(src + d_pad)[i * 32 + j]) * d;
        }
      }
      return;
    }
    case 12: {
      const uint64_t nb = k / 256;
      const uint8_t *nib = src + nb * 16;
      for (uint64_t i = 0; i < nb; ++i) {
        const uint8_t *h = src + i * 16;
        const float d = fp16_to_fp32(uint16_t(h[0]) | (uint16_t(h[1]) << 8));
        const float mn = fp16_to_fp32(uint16_t(h[2]) | (uint16_t(h[3]) << 8));
        const uint8_t *sc = h + 4;
        const uint8_t *q = nib + i * 128;
        float *y = out + i * 256;
        uint32_t is = 0;
        uint8_t s0, m0, s1, m1;
        for (uint32_t g = 0; g < 4; ++g) {
          get_scale_min_k4(is + 0, sc, &s0, &m0);
          get_scale_min_k4(is + 1, sc, &s1, &m1);
          const float d1 = d * s0, mm1 = mn * m0;
          const float d2 = d * s1, mm2 = mn * m1;
          for (uint32_t l = 0; l < 32; ++l) {
            y[g * 64 + l] = d1 * float(q[l] & 0xF) - mm1;
          }
          for (uint32_t l = 0; l < 32; ++l) {
            y[g * 64 + 32 + l] = d2 * float(q[l] >> 4) - mm2;
          }
          q += 32;
          is += 2;
        }
      }
      return;
    }
    case 14: {
      const uint64_t nb = k / 256;
      const uint8_t *data = src + nb * 32;
      for (uint64_t i = 0; i < nb; ++i) {
        const uint8_t *h = src + i * 32;
        const float d = fp16_to_fp32(uint16_t(h[16]) | (uint16_t(h[17]) << 8));
        const int8_t *sc = reinterpret_cast<const int8_t *>(h);
        float *y = out + i * 256;
        for (uint32_t grp = 0; grp < 4; ++grp) {
          const uint32_t n = (grp / 2) * 128;
          const uint32_t n_off = (grp / 2) * 8;
          const uint32_t l0 = (grp % 2) * 16;
          const uint32_t isi = l0 / 16; /* 0 or 1 */
          const uint8_t *g = data + i * 192 + grp * 48;
          const float s1 = d * sc[n_off + isi + 0];
          const float s2 = d * sc[n_off + isi + 2];
          const float s3 = d * sc[n_off + isi + 4];
          const float s4 = d * sc[n_off + isi + 6];
          for (uint32_t j = 0; j < 16; ++j) {
            const int q1 = int(g[j] & 0xF) | (((g[32 + j] >> 0) & 3) << 4);
            const int q2 = int(g[16 + j] & 0xF) | (((g[32 + j] >> 2) & 3) << 4);
            const int q3 = int(g[j] >> 4) | (((g[32 + j] >> 4) & 3) << 4);
            const int q4v = int(g[16 + j] >> 4) | (((g[32 + j] >> 6) & 3) << 4);
            y[n + l0 + j] = s1 * float(q1 - 32);
            y[n + l0 + 32 + j] = s2 * float(q2 - 32);
            y[n + l0 + 64 + j] = s3 * float(q3 - 32);
            y[n + l0 + 96 + j] = s4 * float(q4v - 32);
          }
        }
      }
      return;
    }
    default:
      dequant_row(t, src, k, out); /* pass-through types */
      return;
  }
}

}  // namespace amg
