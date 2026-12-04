// amg -- P1.3 correctness-first kernels.
//
// All kernels consume GGUF byte layouts directly from the unified arena:
//   amg_dequant_{q8_0,q4_k,q6_k}   blocks -> fp32 rows
//   amg_gemv_{q8_0,q4_k,q6_k}      dequant-in-thread GEMV (M=1 decode)
//   amg_rmsnorm_f32                weighted RMSNorm
//   amg_rope_neox_f32              rotate-half RoPE on one position vector
//   amg_swiglu_f32                 silu(g) * u elementwise
//
// Formulas mirror ggml-quants.c exactly; src/dequant.cpp is the CPU
// reference used by tests. These are minimal-occupancy, correctness-first
// implementations -- performance tuning is P2.

#include <metal_stdlib>
using namespace metal;

inline float h2f(const device uint8_t *p) {
    /* Bit-exact IEEE 754 half -> float, matching src/dequant.cpp.
     * Manual conversion (not as_type<half>) so fast-math flush-to-zero
     * cannot perturb subnormal block scales. */
    const uint u = uint(p[0]) | (uint(p[1]) << 8);
    const uint sign = (u >> 15) & 1u;
    const uint exp = (u >> 10) & 0x1Fu;
    const uint frac = u & 0x3FFu;
    if (exp == 0) {
        if (frac == 0) return sign ? -0.0f : 0.0f;
        /* subnormal: value = frac * 2^-24. Normalize (e starts at 1:
         * after s shifts e = 1 - s and the fp32 exp field = 112 + e
         * = 113 - s, matching (1 + r/1024) * 2^(-14 - s)). */
        int e = 1;
        uint f = frac;
        do {
            f <<= 1;
            --e;
        } while (!(f & 0x400u));
        return as_type<float>((sign << 31) | (uint(112 + e) << 23) | ((f & 0x3FFu) << 13));
    }
    if (exp == 0x1F) {
        return as_type<float>((sign << 31) | (0xFFu << 23) | (frac << 13));
    }
    return as_type<float>((sign << 31) | ((exp + 112) << 23) | (frac << 13));
}

/* ggml get_scale_min_k4: 6-bit scale/min pairs from 12-byte scales[]. */
inline void get_scale_min_k4(uint j, const device uint8_t *sc,
                             thread uint8_t &d, thread uint8_t &m) {
    if (j < 4) {
        d = sc[j] & 63;
        m = sc[j + 4] & 63;
    } else {
        d = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
}

/* Block layouts (byte offsets):
 *   q8_0:  d(u16)@0, qs[32]@2                                   34 B, 32 w
 *   q4_k:  d(u16)@0, dmin(u16)@2, scales[12]@4, qs[128]@16     144 B, 256 w
 *   q6_k:  ql[128]@0, qh[64]@128, scales(int8)[16]@192, d@208   210 B, 256 w
 */

/* ---- dequant ---------------------------------------------------------- */

kernel void amg_dequant_q8_0(const device uint8_t *blocks [[buffer(0)]],
                             device float *out [[buffer(1)]],
                             constant uint32_t &n_elems [[buffer(2)]],
                             uint t [[thread_position_in_grid]]) {
    /* one thread per element */
    if (t >= n_elems) return;
    const device uint8_t *b = blocks + (size_t)(t / 32) * 34;
    const float d = h2f(b);
    const device int8_t *qs = (const device int8_t *)(b + 2);
    out[t] = float(qs[t % 32]) * d;
}

kernel void amg_dequant_q4_k(const device uint8_t *blocks [[buffer(0)]],
                             device float *out [[buffer(1)]],
                             constant uint32_t &n_blocks [[buffer(2)]],
                             uint t [[thread_position_in_grid]]) {
    /* one thread per 256-weight superblock */
    if (t >= n_blocks) return;
    const device uint8_t *b = blocks + (size_t)t * 144;
    const float d = h2f(b);
    const float mn = h2f(b + 2);
    const device uint8_t *sc = b + 4;
    const device uint8_t *q = b + 16;
    device float *y = out + (size_t)t * 256;

    uint is = 0;
    uint8_t s0, m0, s1, m1;
    for (uint g = 0; g < 4; ++g) {
        get_scale_min_k4(is + 0, sc, s0, m0);
        get_scale_min_k4(is + 1, sc, s1, m1);
        const float d1 = d * s0, mm1 = mn * m0;
        const float d2 = d * s1, mm2 = mn * m1;
        for (uint l = 0; l < 32; ++l) y[g * 64 + l] = d1 * float(q[l] & 0xF) - mm1;
        for (uint l = 0; l < 32; ++l) y[g * 64 + 32 + l] = d2 * float(q[l] >> 4) - mm2;
        q += 32;
        is += 2;
    }
}

kernel void amg_dequant_q6_k(const device uint8_t *blocks [[buffer(0)]],
                             device float *out [[buffer(1)]],
                             constant uint32_t &n_blocks [[buffer(2)]],
                             uint t [[thread_position_in_grid]]) {
    if (t >= n_blocks) return;
    const device uint8_t *b = blocks + (size_t)t * 210;
    const float d = h2f(b + 208);
    const device uint8_t *ql = b;
    const device uint8_t *qh = b + 128;
    const device int8_t *sc = (const device int8_t *)(b + 192);
    device float *y = out + (size_t)t * 256;

    for (uint n = 0; n < 256; n += 128) {
        for (uint l = 0; l < 32; ++l) {
            const uint is = l / 16;
            const int q1 = int(ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
            const int q2 = int(ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
            const int q3 = int(ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            const int q4 = int(ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
            y[n + l] = d * float(sc[is + 0]) * float(q1 - 32);
            y[n + l + 32] = d * float(sc[is + 2]) * float(q2 - 32);
            y[n + l + 64] = d * float(sc[is + 4]) * float(q3 - 32);
            y[n + l + 96] = d * float(sc[is + 6]) * float(q4 - 32);
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

/* ---- gemv (M=1), P2 repacked layouts: one simdgroup (32 lanes) per row.
 * Each lane processes 16-byte chunks (uint4 loads) with the group-to-
 * element mapping documented in dequant.hpp; coalesced on quants and x. */

kernel void amg_gemv_q8_0(const device uint8_t *w [[buffer(0)]],
                          const device float *x [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant uint32_t &k [[buffer(3)]],
                          constant uint32_t &n_rows [[buffer(4)]],
                          uint gid [[thread_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]],
                          uint lsid [[thread_index_in_simdgroup]]) {
    /* 64-thread group = 2 rows (2 simdgroups); Apple guidance is >=64
     * threads per group for better scheduling. */
    const uint row = (gid / 64) * 2 + ((gid % 64) / 32);
    if (row >= n_rows) return;
    const uint nblk = k / 32;
    /* row layout: [d: nblk*2 pad16][qs: nblk*32] */
    const uint d_pad = (nblk * 2 + 15u) & ~15u;
    const device uint8_t *rb = w + (size_t)row * (d_pad + nblk * 32);
    const device uint8_t *d_arr = rb;
    const device uint8_t *qs = rb + d_pad;
    const uint nchunks = nblk * 2; /* 16B per chunk = 16 elements */
    /* Dual accumulators: chunk pairs (c, c+32) per iteration double the
     * loads in flight and break the serial FMA chain. */
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint c = lsid; c < nchunks; c += 64) {
        {
            const float d = h2f(d_arr + c); /* block c/2 */
            const uint4 q = *reinterpret_cast<const device uint4 *>(qs + (size_t)c * 16);
            const device uint4 *xw = reinterpret_cast<const device uint4 *>(x + (size_t)c * 16);
            const int8_t *qi = reinterpret_cast<const int8_t *>(&q);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                acc0 += float(qi[i]) * d * xw[i / 4][i % 4];
            }
        }
        if (c + 32 < nchunks) {
            const uint c2 = c + 32;
            const float d = h2f(d_arr + c2);
            const uint4 q = *reinterpret_cast<const device uint4 *>(qs + (size_t)c2 * 16);
            const device uint4 *xw = reinterpret_cast<const device uint4 *>(x + (size_t)c2 * 16);
            const int8_t *qi = reinterpret_cast<const int8_t *>(&q);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                acc1 += float(qi[i]) * d * xw[i / 4][i % 4];
            }
        }
    }
    const float total = simd_sum(acc0 + acc1);
    if (lsid == 0) y[row] = total;
}

kernel void amg_gemv_q4_k(const device uint8_t *w [[buffer(0)]],
                          const device float *x [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant uint32_t &k [[buffer(3)]],
                          constant uint32_t &n_rows [[buffer(4)]],
                          uint gid [[thread_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]],
                          uint lsid [[thread_index_in_simdgroup]]) {
    const uint row = (gid / 64) * 2 + ((gid % 64) / 32);
    if (row >= n_rows) return;
    const uint nblk = k / 256;
    /* row layout: [hdr: nblk*16][nib: nblk*128]; 8 chunks per block */
    const device uint8_t *rb = w + (size_t)row * nblk * 144;
    const device uint8_t *hdr = rb;
    const device uint8_t *nib = rb + (size_t)nblk * 16;
    const uint nchunks = nblk * 8;
    /* Dual accumulators (see q8_0 kernel). */
    float acc0 = 0.0f, acc1 = 0.0f;
    uint8_t s0, m0, s1, m1;
    for (uint c = lsid; c < nchunks; c += 64) {
        {
            const uint b = c >> 3;        /* block */
            const uint w8 = c & 7;        /* chunk within block */
            const uint g = w8 >> 1;       /* 64-elem group */
            const uint hlf = w8 & 1;      /* lo/hi 16 bytes of the group's 32 */
            const device uint8_t *h = hdr + (size_t)b * 16;
            const float d = h2f(h);
            const float mn = h2f(h + 2);
            get_scale_min_k4(2 * g + 0, h + 4, s0, m0); /* lo subblock */
            get_scale_min_k4(2 * g + 1, h + 4, s1, m1); /* hi subblock */
            const float d1 = d * s0, mm1 = mn * m0;
            const float d2 = d * s1, mm2 = mn * m1;
            const device uint8_t *q4 = nib + (size_t)b * 128 + (size_t)w8 * 16;
            const device float *xlo = x + (size_t)(256 * b + 64 * g + 16 * hlf);
            const device float *xhi = xlo + 32;
            for (uint i = 0; i < 16; ++i) {
                const float lo = float(q4[i] & 0xF);
                const float hi = float(q4[i] >> 4);
                acc0 += (d1 * lo - mm1) * xlo[i];
                acc0 += (d2 * hi - mm2) * xhi[i];
            }
        }
        if (c + 32 < nchunks) {
            const uint c2 = c + 32;
            const uint b = c2 >> 3;
            const uint w8 = c2 & 7;
            const uint g = w8 >> 1;
            const uint hlf = w8 & 1;
            const device uint8_t *h = hdr + (size_t)b * 16;
            const float d = h2f(h);
            const float mn = h2f(h + 2);
            get_scale_min_k4(2 * g + 0, h + 4, s0, m0);
            get_scale_min_k4(2 * g + 1, h + 4, s1, m1);
            const float d1 = d * s0, mm1 = mn * m0;
            const float d2 = d * s1, mm2 = mn * m1;
            const device uint8_t *q4 = nib + (size_t)b * 128 + (size_t)w8 * 16;
            const device float *xlo = x + (size_t)(256 * b + 64 * g + 16 * hlf);
            const device float *xhi = xlo + 32;
            for (uint i = 0; i < 16; ++i) {
                const float lo = float(q4[i] & 0xF);
                const float hi = float(q4[i] >> 4);
                acc1 += (d1 * lo - mm1) * xlo[i];
                acc1 += (d2 * hi - mm2) * xhi[i];
            }
        }
    }
    const float total = simd_sum(acc0 + acc1);
    if (lsid == 0) y[row] = total;
}

kernel void amg_gemv_q6_k(const device uint8_t *w [[buffer(0)]],
                          const device float *x [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant uint32_t &k [[buffer(3)]],
                          constant uint32_t &n_rows [[buffer(4)]],
                          uint gid [[thread_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]],
                          uint lsid [[thread_index_in_simdgroup]]) {
    const uint row = (gid / 64) * 2 + ((gid % 64) / 32);
    if (row >= n_rows) return;
    const uint nblk = k / 256;
    /* row layout: [hdr: nblk*32 (sc16@d0, d@16)][data: nblk*192] */
    const device uint8_t *rb = w + (size_t)row * nblk * 224;
    const device uint8_t *hdr = rb;
    const device uint8_t *data = rb + (size_t)nblk * 32;
    const uint nchunks = nblk * 4;
    /* Dual accumulators (see q8_0 kernel). */
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint c = lsid; c < nchunks; c += 64) {
        {
            const uint b = c >> 2;
            const uint grp = c & 3;
            const uint n = (grp >> 1) * 128;
            const uint n_off = (grp >> 1) * 8;
            const uint l0 = (grp & 1) * 16;
            const uint isi = grp & 1; /* l0/16 */
            const device uint8_t *h = hdr + (size_t)b * 32;
            const float d = h2f(h + 16);
            const device int8_t *sc = reinterpret_cast<const device int8_t *>(h);
            const float s1 = d * float(sc[n_off + isi + 0]);
            const float s2 = d * float(sc[n_off + isi + 2]);
            const float s3 = d * float(sc[n_off + isi + 4]);
            const float s4 = d * float(sc[n_off + isi + 6]);
            const device uint8_t *g48 = data + (size_t)b * 192 + (size_t)grp * 48;
            /* [ql(l0..+16)][ql(l0+32..+16)][qh(l0..+16)] */
            const device uint8_t *ql_lo = g48;
            const device uint8_t *ql_hi = g48 + 16;
            const device uint8_t *qh = g48 + 32;
            const uint e0 = 256 * b + n + l0;
            const device float *xe1 = x + (size_t)e0;
            const device float *xe2 = x + (size_t)(e0 + 32);
            const device float *xe3 = x + (size_t)(e0 + 64);
            const device float *xe4 = x + (size_t)(e0 + 96);
            for (uint i = 0; i < 16; ++i) {
                const int q1 = int(ql_lo[i] & 0xF) | (((qh[i] >> 0) & 3) << 4);
                const int q2 = int(ql_hi[i] & 0xF) | (((qh[i] >> 2) & 3) << 4);
                const int q3 = int(ql_lo[i] >> 4) | (((qh[i] >> 4) & 3) << 4);
                const int q4v = int(ql_hi[i] >> 4) | (((qh[i] >> 6) & 3) << 4);
                acc0 += s1 * float(q1 - 32) * xe1[i];
                acc0 += s2 * float(q2 - 32) * xe2[i];
                acc0 += s3 * float(q3 - 32) * xe3[i];
                acc0 += s4 * float(q4v - 32) * xe4[i];
            }
        }
        if (c + 32 < nchunks) {
            const uint c2 = c + 32;
            const uint b = c2 >> 2;
            const uint grp = c2 & 3;
            const uint n = (grp >> 1) * 128;
            const uint n_off = (grp >> 1) * 8;
            const uint l0 = (grp & 1) * 16;
            const uint isi = grp & 1;
            const device uint8_t *h = hdr + (size_t)b * 32;
            const float d = h2f(h + 16);
            const device int8_t *sc = reinterpret_cast<const device int8_t *>(h);
            const float s1 = d * float(sc[n_off + isi + 0]);
            const float s2 = d * float(sc[n_off + isi + 2]);
            const float s3 = d * float(sc[n_off + isi + 4]);
            const float s4 = d * float(sc[n_off + isi + 6]);
            const device uint8_t *g48 = data + (size_t)b * 192 + (size_t)grp * 48;
            const device uint8_t *ql_lo = g48;
            const device uint8_t *ql_hi = g48 + 16;
            const device uint8_t *qh = g48 + 32;
            const uint e0 = 256 * b + n + l0;
            const device float *xe1 = x + (size_t)e0;
            const device float *xe2 = x + (size_t)(e0 + 32);
            const device float *xe3 = x + (size_t)(e0 + 64);
            const device float *xe4 = x + (size_t)(e0 + 96);
            for (uint i = 0; i < 16; ++i) {
                const int q1 = int(ql_lo[i] & 0xF) | (((qh[i] >> 0) & 3) << 4);
                const int q2 = int(ql_hi[i] & 0xF) | (((qh[i] >> 2) & 3) << 4);
                const int q3 = int(ql_lo[i] >> 4) | (((qh[i] >> 4) & 3) << 4);
                const int q4v = int(ql_hi[i] >> 4) | (((qh[i] >> 6) & 3) << 4);
                acc1 += s1 * float(q1 - 32) * xe1[i];
                acc1 += s2 * float(q2 - 32) * xe2[i];
                acc1 += s3 * float(q3 - 32) * xe3[i];
                acc1 += s4 * float(q4v - 32) * xe4[i];
            }
        }
    }
    const float total = simd_sum(acc0 + acc1);
    if (lsid == 0) y[row] = total;
}

/* ---- rmsnorm (one threadgroup per vector) ----------------------------- */

kernel void amg_rmsnorm_f32(const device float *x [[buffer(0)]],
                            const device float *w [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant uint32_t &n [[buffer(3)]],
                            constant float &eps [[buffer(4)]],
                            uint gid [[thread_position_in_grid]],
                            uint lid [[thread_position_in_threadgroup]],
                            uint lsid [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint nsg [[simdgroups_per_threadgroup]],
                            uint tsize [[threads_per_threadgroup]]) {
    threadgroup float partial[32];
    float part = 0.0f;
    for (uint i = lid; i < n; i += tsize) part += x[i] * x[i];
    part = simd_sum(part);
    if (lsid == 0) partial[sg] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = (lsid < nsg) ? partial[lsid] : 0.0f;
        v = simd_sum(v);
        if (lsid == 0) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(partial[0] / float(n) + eps);
    for (uint i = lid; i < n; i += tsize) y[i] = x[i] * inv * w[i];
}

/* ---- RoPE (rotate-half, one thread per (head, pair)) ------------------ */

kernel void amg_rope_neox_f32(device float *q [[buffer(0)]],
                              constant uint2 &params [[buffer(1)]],
                              constant float &pos [[buffer(2)]],
                              constant float &theta [[buffer(3)]],
                              uint t [[thread_position_in_grid]]) {
    const uint hd = params.y;
    const uint half_ = hd / 2;
    const uint h = t / half_;
    const uint j = t % half_;
    const float freq = powr(theta, -2.0f * float(j) / float(hd));
    const float p = pos * freq;
    const float f0 = cos(p);
    const float f1 = sin(p);
    const uint i0 = h * hd + j;
    const uint i1 = i0 + half_;
    const float x0 = q[i0];
    const float x1 = q[i1];
    q[i0] = x0 * f0 - x1 * f1;
    q[i1] = x0 * f1 + x1 * f0;
}

/* ---- swiglu ----------------------------------------------------------- */

kernel void amg_swiglu_f32(const device float *g [[buffer(0)]],
                           const device float *u [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant uint32_t &n [[buffer(3)]],
                           uint t [[thread_position_in_grid]]) {
    if (t < n) {
        const float gv = g[t];
        y[t] = u[t] * (gv / (1.0f + exp(-gv)));
    }
}

/* ---- P2 decode attention: scores -> softmax -> weighted-V ---------------
 * The v0 kernel ran one thread per q-head with serial two-pass walks --
 * 32 threads total, GPU nearly idle. This split parallelizes each phase:
 * scores: one thread per (head, position) -- nq*npos threads.
 * softmax: one simdgroup per head, in-place exp + denom.
 * AV: one thread per (head, out-dim) -- nq*hd threads; strided V reads
 * but the layer's V slice is cache-resident at decode depths. */

kernel void amg_attn_scores_f32(const device float *q [[buffer(0)]],
                                const device float *kc [[buffer(1)]],
                                device float *scores [[buffer(2)]],
                                constant uint2 &headcfg [[buffer(3)]],  /* nq, nkv */
                                constant uint2 &dims [[buffer(4)]],    /* hd, n_pos */
                                constant float &scale [[buffer(5)]],
                                uint t [[thread_position_in_grid]]) {
    const uint nq = headcfg.x, nkv = headcfg.y;
    const uint hd = dims.x, npos = dims.y;
    const uint h = t / npos;
    if (h >= nq) return;
    const uint j = t % npos;
    const uint kvh = h * nkv / nq;
    const device float *qh = q + (size_t)h * hd;
    const device float *kj = kc + (size_t)j * nkv * hd + kvh * hd;
    float dot = 0.0f;
    for (uint i = 0; i < hd; ++i) dot += qh[i] * kj[i];
    scores[(size_t)h * npos + j] = dot * scale;
}

kernel void amg_attn_softmax_f32(device float *scores [[buffer(0)]],
                                 device float *denom [[buffer(1)]],
                                 constant uint2 &dims [[buffer(2)]], /* nq, n_pos */
                                 uint gid [[thread_position_in_grid]],
                                 uint lsid [[thread_index_in_simdgroup]]) {
    const uint nq = dims.x, npos = dims.y;
    const uint h = gid / 32;
    if (h >= nq) return;
    if (lsid >= 32) return;
    device float *s = scores + (size_t)h * npos;
    /* strided local max */
    float m = -1e30f;
    for (uint j = lsid; j < npos; j += 32) {
        if (s[j] > m) m = s[j];
    }
    m = simd_max(m);
    /* exp weights + denom */
    float acc = 0.0f;
    for (uint j = lsid; j < npos; j += 32) {
        const float e = exp(s[j] - m);
        s[j] = e;
        acc += e;
    }
    const float total = simd_sum(acc);
    if (lsid == 0) denom[h] = total;
}

kernel void amg_attn_av_f32(const device float *w [[buffer(0)]],
                            const device float *vc [[buffer(1)]],
                            const device float *denom [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            constant uint2 &headcfg [[buffer(4)]],  /* nq, nkv */
                            constant uint2 &dims [[buffer(5)]],    /* hd, n_pos */
                            uint t [[thread_position_in_grid]]) {
    const uint nq = headcfg.x, nkv = headcfg.y;
    const uint hd = dims.x, npos = dims.y;
    const uint h = t / hd;
    if (h >= nq) return;
    const uint i = t % hd;
    const uint kvh = h * nkv / nq;
    const device float *wq = w + (size_t)h * npos;
    const device float *vj = vc + (size_t)kvh * hd + i;
    const uint row = nkv * hd;
    float acc = 0.0f;
    for (uint j = 0; j < npos; ++j) {
        acc += wq[j] * vj[(size_t)j * row];
    }
    out[(size_t)h * hd + i] = acc / denom[h];
}

/* ---- P2 staged GEMVs: threadgroup-cached x tiles ------------------------
 * The wide-load kernels re-read the full x vector per 32-lane row-group
 * (~14 GB/token of L2 traffic -- more than the weight DRAM stream). Here
 * a 128-thread group stages x into threadgroup memory in 2048-float tiles
 * and 4 row-slots consume the staged copy: x traffic drops 4x. All
 * barriers are uniform (tile loop depends only on k); dead slots in the
 * last group participate in loads/barriers and clamp their row pointer. */

#define kGvThreads 128u   /* threads per group */
#define kGvRows 4u        /* rows per group */
#define kGvTile 2048u     /* x floats per tile (8 KB) */

kernel void amg_gemv_q8_0_staged(const device uint8_t *w [[buffer(0)]],
                                  const device float *x [[buffer(1)]],
                                  device float *y [[buffer(2)]],
                                  constant uint32_t &k [[buffer(3)]],
                                  constant uint32_t &n_rows [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint lane [[thread_position_in_threadgroup]],
                                  uint lsid [[thread_index_in_simdgroup]]) {
    const uint slot = lane / 32;
    const uint row_raw = (gid / kGvThreads) * kGvRows + slot;
    const uint row = row_raw < n_rows ? row_raw : n_rows - 1;

    threadgroup float xt[kGvTile];
    const uint nblk = k / 32;
    const uint d_pad = (nblk * 2 + 15u) & ~15u;
    const device uint8_t *rb = w + (size_t)row * (d_pad + nblk * 32);
    const device uint8_t *d_arr = rb;
    const device uint8_t *qs = rb + d_pad;
    float acc = 0.0f;
    for (uint tile = 0; tile < k; tile += kGvTile) {
        const uint tlen = k - tile < kGvTile ? k - tile : kGvTile;
        for (uint i = lane; i < tlen; i += kGvThreads) xt[i] = x[tile + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c0 = tile / 16;                    /* 16 elems per chunk */
        const uint c1 = (tile + tlen + 15) / 16;
        for (uint c = c0 + lsid; c < c1; c += 32) {
            const float d = h2f(d_arr + c);
            const uint4 q = *reinterpret_cast<const device uint4 *>(qs + (size_t)c * 16);
            const int8_t *qi = reinterpret_cast<const int8_t *>(&q);
            const uint xb = c * 16 - tile;
            #pragma unroll
            for (uint i = 0; i < 16; ++i) acc += float(qi[i]) * d * xt[xb + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float total = simd_sum(acc);
    if (lsid == 0 && row_raw < n_rows) y[row_raw] = total;
}

kernel void amg_gemv_q4_k_staged(const device uint8_t *w [[buffer(0)]],
                                  const device float *x [[buffer(1)]],
                                  device float *y [[buffer(2)]],
                                  constant uint32_t &k [[buffer(3)]],
                                  constant uint32_t &n_rows [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint lane [[thread_position_in_threadgroup]],
                                  uint lsid [[thread_index_in_simdgroup]]) {
    const uint slot = lane / 32;
    const uint row_raw = (gid / kGvThreads) * kGvRows + slot;
    const uint row = row_raw < n_rows ? row_raw : n_rows - 1;

    threadgroup float xt[kGvTile];
    const uint nblk = k / 256;
    const device uint8_t *rb = w + (size_t)row * nblk * 144;
    const device uint8_t *hdr = rb;
    const device uint8_t *nib = rb + (size_t)nblk * 16;
    float acc = 0.0f;
    uint8_t s0, m0, s1, m1;
    for (uint tile = 0; tile < k; tile += kGvTile) {
        const uint tlen = k - tile < kGvTile ? k - tile : kGvTile;
        for (uint i = lane; i < tlen; i += kGvThreads) xt[i] = x[tile + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c0 = tile / 32;                    /* 32 elems per chunk */
        const uint c1 = (tile + tlen + 31) / 32;
        for (uint c = c0 + lsid; c < c1; c += 32) {
            const uint b = c >> 3;
            const uint w8 = c & 7;
            const uint g = w8 >> 1;
            const uint hlf = w8 & 1;
            const device uint8_t *h = hdr + (size_t)b * 16;
            const float d = h2f(h);
            const float mn = h2f(h + 2);
            get_scale_min_k4(2 * g + 0, h + 4, s0, m0);
            get_scale_min_k4(2 * g + 1, h + 4, s1, m1);
            const float d1 = d * s0, mm1 = mn * m0;
            const float d2 = d * s1, mm2 = mn * m1;
            const device uint8_t *q4 = nib + (size_t)b * 128 + (size_t)w8 * 16;
            const uint xb = 256 * b + 64 * g + 16 * hlf - tile;
            for (uint i = 0; i < 16; ++i) {
                acc += (d1 * float(q4[i] & 0xF) - mm1) * xt[xb + i];
                acc += (d2 * float(q4[i] >> 4) - mm2) * xt[xb + 32 + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float total = simd_sum(acc);
    if (lsid == 0 && row_raw < n_rows) y[row_raw] = total;
}

kernel void amg_gemv_q6_k_staged(const device uint8_t *w [[buffer(0)]],
                                  const device float *x [[buffer(1)]],
                                  device float *y [[buffer(2)]],
                                  constant uint32_t &k [[buffer(3)]],
                                  constant uint32_t &n_rows [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint lane [[thread_position_in_threadgroup]],
                                  uint lsid [[thread_index_in_simdgroup]]) {
    const uint slot = lane / 32;
    const uint row_raw = (gid / kGvThreads) * kGvRows + slot;
    const uint row = row_raw < n_rows ? row_raw : n_rows - 1;

    threadgroup float xt[kGvTile];
    const uint nblk = k / 256;
    const device uint8_t *rb = w + (size_t)row * nblk * 224;
    const device uint8_t *hdr = rb;
    const device uint8_t *data = rb + (size_t)nblk * 32;
    float acc = 0.0f;
    for (uint tile = 0; tile < k; tile += kGvTile) {
        const uint tlen = k - tile < kGvTile ? k - tile : kGvTile;
        for (uint i = lane; i < tlen; i += kGvThreads) xt[i] = x[tile + i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint c0 = tile / 64;                    /* 64 elems per group */
        const uint c1 = (tile + tlen + 63) / 64;
        for (uint c = c0 + lsid; c < c1; c += 32) {
            const uint b = c >> 2;
            const uint grp = c & 3;
            const uint n = (grp >> 1) * 128;
            const uint n_off = (grp >> 1) * 8;
            const uint l0 = (grp & 1) * 16;
            const uint isi = grp & 1;
            const device uint8_t *h = hdr + (size_t)b * 32;
            const float d = h2f(h + 16);
            const device int8_t *sc = reinterpret_cast<const device int8_t *>(h);
            const float s1 = d * float(sc[n_off + isi + 0]);
            const float s2 = d * float(sc[n_off + isi + 2]);
            const float s3 = d * float(sc[n_off + isi + 4]);
            const float s4 = d * float(sc[n_off + isi + 6]);
            const device uint8_t *g48 = data + (size_t)b * 192 + (size_t)grp * 48;
            const device uint8_t *ql_lo = g48;
            const device uint8_t *ql_hi = g48 + 16;
            const device uint8_t *qh = g48 + 32;
            const uint xb = 256 * b + n + l0 - tile;
            for (uint i = 0; i < 16; ++i) {
                const int q1 = int(ql_lo[i] & 0xF) | (((qh[i] >> 0) & 3) << 4);
                const int q2 = int(ql_hi[i] & 0xF) | (((qh[i] >> 2) & 3) << 4);
                const int q3 = int(ql_lo[i] >> 4) | (((qh[i] >> 4) & 3) << 4);
                const int q4v = int(ql_hi[i] >> 4) | (((qh[i] >> 6) & 3) << 4);
                acc += s1 * float(q1 - 32) * xt[xb + i];
                acc += s2 * float(q2 - 32) * xt[xb + 32 + i];
                acc += s3 * float(q3 - 32) * xt[xb + 64 + i];
                acc += s4 * float(q4v - 32) * xt[xb + 96 + i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float total = simd_sum(acc);
    if (lsid == 0 && row_raw < n_rows) y[row_raw] = total;
}

/* ---- P4 batched gemv (M<=8): the speculative-decode verify pass --------
 * y[m*rows + row] = dot(W_row, X[m][k]) for m in [0, M).
 * The draft/verify scheme amortizes the weight stream: K tokens verified
 * in one pass read the weights ONCE (we're bandwidth-bound, so verify cost
 * ~ M-independent). Each lane keeps M accumulators; simd_sum reduces each. */

#define kGemmMaxM 8

kernel void amg_gemm_q8_0_m(const device uint8_t *w [[buffer(0)]],
                            const device float *x [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant uint32_t &k [[buffer(3)]],
                            constant uint32_t &n_rows [[buffer(4)]],
                            constant uint32_t &m_count [[buffer(5)]],
                            uint gid [[thread_position_in_grid]],
                            uint lane [[thread_position_in_threadgroup]],
                            uint lsid [[thread_index_in_simdgroup]]) {
    const uint row = (gid / 64) * 2 + ((gid % 64) / 32);
    if (row >= n_rows) return;
    const uint nblk = k / 32;
    const uint d_pad = (nblk * 2 + 15u) & ~15u;
    const device uint8_t *rb = w + (size_t)row * (d_pad + nblk * 32);
    const device uint8_t *d_arr = rb;
    const device uint8_t *qs = rb + d_pad;
    const uint nchunks = nblk * 2;
    float acc[kGemmMaxM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = lsid; c < nchunks; c += 32) {
        const float d = h2f(d_arr + c);
        const uint4 q = *reinterpret_cast<const device uint4 *>(qs + (size_t)c * 16);
        const int8_t *qi = reinterpret_cast<const int8_t *>(&q);
        for (uint m = 0; m < m_count; ++m) {
            const device uint4 *xw =
                reinterpret_cast<const device uint4 *>(x + (size_t)m * k + (size_t)c * 16);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                acc[m] += float(qi[i]) * d * xw[i / 4][i % 4];
            }
        }
    }
    for (uint m = 0; m < m_count; ++m) {
        const float total = simd_sum(acc[m]);
        if (lsid == 0) y[(size_t)m * n_rows + row] = total;
    }
}

kernel void amg_gemm_q4_k_m(const device uint8_t *w [[buffer(0)]],
                            const device float *x [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant uint32_t &k [[buffer(3)]],
                            constant uint32_t &n_rows [[buffer(4)]],
                            constant uint32_t &m_count [[buffer(5)]],
                            uint gid [[thread_position_in_grid]],
                            uint lane [[thread_position_in_threadgroup]],
                            uint lsid [[thread_index_in_simdgroup]]) {
    const uint row = (gid / 64) * 2 + ((gid % 64) / 32);
    if (row >= n_rows) return;
    const uint nblk = k / 256;
    const device uint8_t *rb = w + (size_t)row * nblk * 144;
    const device uint8_t *hdr = rb;
    const device uint8_t *nib = rb + (size_t)nblk * 16;
    const uint nchunks = nblk * 8;
    float acc[kGemmMaxM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint8_t s0, m0, s1, m1;
    for (uint c = lsid; c < nchunks; c += 32) {
        const uint b = c >> 3;
        const uint w8 = c & 7;
        const uint g = w8 >> 1;
        const uint hlf = w8 & 1;
        const device uint8_t *h = hdr + (size_t)b * 16;
        const float d = h2f(h);
        const float mn = h2f(h + 2);
        get_scale_min_k4(2 * g + 0, h + 4, s0, m0);
        get_scale_min_k4(2 * g + 1, h + 4, s1, m1);
        const float d1 = d * s0, mm1 = mn * m0;
        const float d2 = d * s1, mm2 = mn * m1;
        const device uint8_t *q4 = nib + (size_t)b * 128 + (size_t)w8 * 16;
        const uint xb = 256 * b + 64 * g + 16 * hlf;
        for (uint m = 0; m < m_count; ++m) {
            const device float *xlo = x + (size_t)m * k + xb;
            const device float *xhi = xlo + 32;
            for (uint i = 0; i < 16; ++i) {
                const float lo = float(q4[i] & 0xF);
                const float hi = float(q4[i] >> 4);
                acc[m] += (d1 * lo - mm1) * xlo[i];
                acc[m] += (d2 * hi - mm2) * xhi[i];
            }
        }
    }
    for (uint m = 0; m < m_count; ++m) {
        const float total = simd_sum(acc[m]);
        if (lsid == 0) y[(size_t)m * n_rows + row] = total;
    }
}

kernel void amg_gemm_q6_k_m(const device uint8_t *w [[buffer(0)]],
                            const device float *x [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant uint32_t &k [[buffer(3)]],
                            constant uint32_t &n_rows [[buffer(4)]],
                            constant uint32_t &m_count [[buffer(5)]],
                            uint gid [[thread_position_in_grid]],
                            uint lane [[thread_position_in_threadgroup]],
                            uint lsid [[thread_index_in_simdgroup]]) {
    const uint row = (gid / 64) * 2 + ((gid % 64) / 32);
    if (row >= n_rows) return;
    const uint nblk = k / 256;
    const device uint8_t *rb = w + (size_t)row * nblk * 224;
    const device uint8_t *hdr = rb;
    const device uint8_t *data = rb + (size_t)nblk * 32;
    const uint nchunks = nblk * 4;
    float acc[kGemmMaxM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = lsid; c < nchunks; c += 32) {
        const uint b = c >> 2;
        const uint grp = c & 3;
        const uint n = (grp >> 1) * 128;
        const uint n_off = (grp >> 1) * 8;
        const uint l0 = (grp & 1) * 16;
        const uint isi = grp & 1;
        const device uint8_t *h = hdr + (size_t)b * 32;
        const float d = h2f(h + 16);
        const device int8_t *sc = reinterpret_cast<const device int8_t *>(h);
        const float s1 = d * float(sc[n_off + isi + 0]);
        const float s2 = d * float(sc[n_off + isi + 2]);
        const float s3 = d * float(sc[n_off + isi + 4]);
        const float s4 = d * float(sc[n_off + isi + 6]);
        const device uint8_t *g48 = data + (size_t)b * 192 + (size_t)grp * 48;
        const device uint8_t *ql_lo = g48;
        const device uint8_t *ql_hi = g48 + 16;
        const device uint8_t *qh = g48 + 32;
        const uint e0 = 256 * b + n + l0;
        for (uint m = 0; m < m_count; ++m) {
            const device float *xe1 = x + (size_t)m * k + e0;
            const device float *xe2 = xe1 + 32;
            const device float *xe3 = xe1 + 64;
            const device float *xe4 = xe1 + 96;
            for (uint i = 0; i < 16; ++i) {
                const int q1 = int(ql_lo[i] & 0xF) | (((qh[i] >> 0) & 3) << 4);
                const int q2 = int(ql_hi[i] & 0xF) | (((qh[i] >> 2) & 3) << 4);
                const int q3 = int(ql_lo[i] >> 4) | (((qh[i] >> 4) & 3) << 4);
                const int q4v = int(ql_hi[i] >> 4) | (((qh[i] >> 6) & 3) << 4);
                acc[m] += s1 * float(q1 - 32) * xe1[i];
                acc[m] += s2 * float(q2 - 32) * xe2[i];
                acc[m] += s3 * float(q3 - 32) * xe3[i];
                acc[m] += s4 * float(q4v - 32) * xe4[i];
            }
        }
    }
    for (uint m = 0; m < m_count; ++m) {
        const float total = simd_sum(acc[m]);
        if (lsid == 0) y[(size_t)m * n_rows + row] = total;
    }
}

/* ---- P4 batched attention: verify M tokens at positions start..start+M-1.
 * Query m attends to [0, start+m] (its own causal window), so n_pos varies
 * per m. scores scratch: [M][nq][start+M] (the max window). */

kernel void amg_attn_scores_m(const device float *q [[buffer(0)]],
                              const device float *kc [[buffer(1)]],
                              device float *scores [[buffer(2)]],
                              constant uint4 &cfg [[buffer(3)]], /* nq, nkv, hd, start */
                              constant uint32_t &m_count [[buffer(4)]],
                              constant float &scale [[buffer(5)]],
                              uint t [[thread_position_in_grid]]) {
    const uint nq = cfg.x, nkv = cfg.y, hd = cfg.z, start = cfg.w;
    const uint n_max = start + m_count;
    const uint per_m = nq * n_max;
    const uint m = t / per_m;
    if (m >= m_count) return;
    const uint rem = t % per_m;
    const uint h = rem / n_max;
    const uint j = rem % n_max;
    const uint n_pos_m = start + m + 1;
    if (j >= n_pos_m) return;
    const uint kvh = h * nkv / nq;
    const device float *qm = q + (size_t)m * nq * hd + (size_t)h * hd;
    const device float *kj = kc + (size_t)j * nkv * hd + (size_t)kvh * hd;
    float dot = 0.0f;
    for (uint i = 0; i < hd; ++i) dot += qm[i] * kj[i];
    scores[(size_t)m * nq * n_max + (size_t)h * n_max + j] = dot * scale;
}

kernel void amg_attn_softmax_m(device float *scores [[buffer(0)]],
                               device float *denom [[buffer(1)]],
                               constant uint4 &cfg [[buffer(2)]], /* nq, nkv(0), hd(0), start */
                               constant uint32_t &m_count [[buffer(3)]],
                               uint gid [[thread_position_in_grid]],
                               uint lsid [[thread_index_in_simdgroup]]) {
    const uint nq = cfg.x, start = cfg.w;
    const uint n_max = start + m_count;
    const uint mh = gid / 32;
    const uint m = mh / nq;
    const uint h = mh % nq;
    if (m >= m_count) return;
    const uint n_pos_m = start + m + 1;
    device float *s = scores + ((size_t)m * nq + h) * n_max;
    float mx = -1e30f;
    for (uint j = lsid; j < n_pos_m; j += 32) {
        if (s[j] > mx) mx = s[j];
    }
    mx = simd_max(mx);
    float acc = 0.0f;
    for (uint j = lsid; j < n_pos_m; j += 32) {
        const float e = exp(s[j] - mx);
        s[j] = e;
        acc += e;
    }
    const float total = simd_sum(acc);
    if (lsid == 0) denom[(size_t)m * nq + h] = total;
}

kernel void amg_attn_av_m(const device float *scores [[buffer(0)]],
                          const device float *vc [[buffer(1)]],
                          const device float *denom [[buffer(2)]],
                          device float *out [[buffer(3)]],
                          constant uint4 &cfg [[buffer(4)]], /* nq, nkv, hd, start */
                          constant uint32_t &m_count [[buffer(5)]],
                          uint t [[thread_position_in_grid]]) {
    const uint nq = cfg.x, nkv = cfg.y, hd = cfg.z, start = cfg.w;
    const uint n_max = start + m_count;
    const uint per_m = nq * hd;
    const uint m = t / per_m;
    if (m >= m_count) return;
    const uint rem = t % per_m;
    const uint h = rem / hd;
    const uint i = rem % hd;
    const uint n_pos_m = start + m + 1;
    const uint kvh = h * nkv / nq;
    const device float *wm = scores + ((size_t)m * nq + h) * n_max;
    const device float *vj = vc + (size_t)kvh * hd + i;
    const uint row = nkv * hd;
    float acc = 0.0f;
    for (uint j = 0; j < n_pos_m; ++j) {
        acc += wm[j] * vj[(size_t)j * row];
    }
    out[(size_t)m * nq * hd + (size_t)h * hd + i] = acc / denom[(size_t)m * nq + h];
}

/* Batched rope: positions start..start+M-1; pos = start + m.
 * cfg = {n_heads, 0, hd, start} — n_heads is the head count of THIS
 * buffer (nq for q, nkv for k). */
kernel void amg_rope_m_f32(device float *q [[buffer(0)]],
                           constant uint4 &cfg [[buffer(1)]],
                           constant uint32_t &m_count [[buffer(2)]],
                           constant float &theta [[buffer(3)]],
                           uint t [[thread_position_in_grid]]) {
    const uint nheads = cfg.x, hd = cfg.z, start = cfg.w;
    const uint half_ = hd / 2;
    const uint per_m = nheads * half_;
    const uint m = t / per_m;
    if (m >= m_count) return;
    const uint rem = t % per_m;
    const uint h = rem / half_;
    const uint j = rem % half_;
    const float pos = float(start + m);
    const float freq = powr(theta, -2.0f * float(j) / float(hd));
    const float p = pos * freq;
    const float f0 = cos(p);
    const float f1 = sin(p);
    const uint i0 = (size_t)m * nheads * hd + h * hd + j;
    const uint i1 = i0 + half_;
    const float x0 = q[i0];
    const float x1 = q[i1];
    q[i0] = x0 * f0 - x1 * f1;
    q[i1] = x0 * f1 + x1 * f0;
}

/* Batched KV write: M positions start..start+M-1 from [M][row] buffers. */
kernel void amg_kv_write_m_f32(const device float *k [[buffer(0)]],
                               const device float *v [[buffer(1)]],
                               device float *kc [[buffer(2)]],
                               device float *vc [[buffer(3)]],
                               constant uint32_t &row_floats [[buffer(4)]],
                               constant uint32_t &start [[buffer(5)]],
                               uint t [[thread_position_in_grid]]) {
    const uint m = t / row_floats;
    const uint i = t % row_floats;
    const size_t pos = (size_t)(start + m);
    kc[pos * row_floats + i] = k[(size_t)m * row_floats + i];
    vc[pos * row_floats + i] = v[(size_t)m * row_floats + i];
}

/* ---- kv write (P2: keeps the whole step on-GPU) ----------------------- */

kernel void amg_kv_write_f32(const device float *k [[buffer(0)]],
                             const device float *v [[buffer(1)]],
                             device float *kc [[buffer(2)]],
                             device float *vc [[buffer(3)]],
                             constant uint32_t &row_floats [[buffer(4)]],
                             constant uint32_t &pos [[buffer(5)]],
                             uint t [[thread_position_in_grid]]) {
    if (t >= row_floats) return;
    kc[(size_t)pos * row_floats + t] = k[t];
    vc[(size_t)pos * row_floats + t] = v[t];
}

/* ---- residual add, batched rmsnorm, GQA attention --------------------- */

kernel void amg_add_f32(const device float *a [[buffer(0)]],
                        const device float *b [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        constant uint32_t &n [[buffer(3)]],
                        uint t [[thread_position_in_grid]]) {
    if (t < n) y[t] = a[t] + b[t];
}

/* One threadgroup per vector; every vector shares the same weight vector
 * (main norms with n_vec == 1, and Qwen3 QK-norm where a single RMS is
 * taken over the *whole* Q (or K) vector and the [head_dim] weight tiles
 * across heads -- w_mod is the weight length, w index = i % w_mod).
 * NOTE: every [[buffer]] parameter must be bound by a same-size entry. */
kernel void amg_rmsnorm_multi_f32(const device float *x [[buffer(0)]],
                                  const device float *w [[buffer(1)]],
                                  device float *y [[buffer(2)]],
                                  constant uint32_t &n [[buffer(3)]],
                                  constant uint32_t &n_vec [[buffer(4)]],
                                  constant float &eps [[buffer(5)]],
                                  constant uint32_t &w_mod [[buffer(6)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint lid [[thread_position_in_threadgroup]],
                                  uint lsid [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint nsg [[simdgroups_per_threadgroup]],
                                  uint tsize [[threads_per_threadgroup]]) {
    const uint v = gid / tsize;
    if (v >= n_vec) return;
    const device float *xv = x + (size_t)v * n;
    device float *yv = y + (size_t)v * n;

    threadgroup float partial[32];
    float part = 0.0f;
    for (uint i = lid; i < n; i += tsize) part += xv[i] * xv[i];
    part = simd_sum(part);
    if (lsid == 0) partial[sg] = part;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float vv = (lsid < nsg) ? partial[lsid] : 0.0f;
        vv = simd_sum(vv);
        if (lsid == 0) partial[0] = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = rsqrt(partial[0] / float(n) + eps);
    for (uint i = lid; i < n; i += tsize) {
        yv[i] = xv[i] * inv * w[i % w_mod];
    }
}

/* GQA decode attention (v0: one thread per q head, two-pass softmax,
 * head_dim <= AMG_MAX_HD). Correctness-first; the tiled kernel is P2.
 * Layouts: q [nq*hd], kc/vc [n_pos, nkv*hd], out [nq*hd]. */
kernel void amg_attn_gqa_simple_f32(const device float *q [[buffer(0)]],
                                    const device float *kc [[buffer(1)]],
                                    const device float *vc [[buffer(2)]],
                                    device float *out [[buffer(3)]],
                                    constant uint2 &headcfg [[buffer(4)]], /* nq, nkv */
                                    constant uint2 &dims [[buffer(5)]],   /* hd, n_pos */
                                    constant float &scale [[buffer(6)]],  /* 1/sqrt(hd) */
                                    uint h [[thread_position_in_grid]]) {
    const uint nq = headcfg.x, nkv = headcfg.y;
    if (h >= nq) return;
    const uint hd = dims.x, npos = dims.y;
    const uint kvh = h * nkv / nq;
    const device float *qh = q + (size_t)h * hd;
    const uint row = nkv * hd;
    const device float *kbase = kc + (size_t)kvh * hd;
    const device float *vbase = vc + (size_t)kvh * hd;

    /* pass 1: score max */
    float m = -1e30f;
    for (uint j = 0; j < npos; ++j) {
        const device float *kj = kbase + (size_t)j * row;
        float dot = 0.0f;
        for (uint i = 0; i < hd; ++i) dot += qh[i] * kj[i];
        dot *= scale;
        if (dot > m) m = dot;
    }
    /* pass 2: softmax weights and weighted V accumulation */
    constexpr uint kMaxHd = 128;
    thread float acc[kMaxHd];
    for (uint i = 0; i < hd; ++i) acc[i] = 0.0f;
    float denom = 0.0f;
    for (uint j = 0; j < npos; ++j) {
        const device float *kj = kbase + (size_t)j * row;
        float dot = 0.0f;
        for (uint i = 0; i < hd; ++i) dot += qh[i] * kj[i];
        dot *= scale;
        const float e = exp(dot - m);
        denom += e;
        const device float *vj = vbase + (size_t)j * row;
        for (uint i = 0; i < hd; ++i) acc[i] += e * vj[i];
    }
    device float *oh = out + (size_t)h * hd;
    const float inv = 1.0f / denom;
    for (uint i = 0; i < hd; ++i) oh[i] = acc[i] * inv;
}
