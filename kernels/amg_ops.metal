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
            /* d of block c/2: byte 2*(c/2) == (c & ~1) -- c covers 16 of the
             * block's 32 elements, two chunks share one d. */
            const float d = h2f(d_arr + (c & ~1u));
            const uint4 q = *reinterpret_cast<const device uint4 *>(qs + (size_t)c * 16);
            const device float4 *xw = reinterpret_cast<const device float4 *>(x + (size_t)c * 16);
            const thread int8_t *qi = reinterpret_cast<const thread int8_t *>(&q);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                acc0 += float(qi[i]) * d * xw[i / 4][i % 4];
            }
        }
        if (c + 32 < nchunks) {
            const uint c2 = c + 32;
            const float d = h2f(d_arr + (c2 & ~1u));
            const uint4 q = *reinterpret_cast<const device uint4 *>(qs + (size_t)c2 * 16);
            const device float4 *xw = reinterpret_cast<const device float4 *>(x + (size_t)c2 * 16);
            const thread int8_t *qi = reinterpret_cast<const thread int8_t *>(&q);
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
            const float d = h2f(d_arr + (c & ~1u)); /* d of block c/2 */
            const uint4 q = *reinterpret_cast<const device uint4 *>(qs + (size_t)c * 16);
            const thread int8_t *qi = reinterpret_cast<const thread int8_t *>(&q);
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

inline void q8k4(uint u, float d, thread float4 &w) {
    /* 4 int8 qs values, sign-extended, scaled by the block d. */
    w = d * float4(float(int((u & 0xFF) << 24) >> 24),
                   float(int((((u >> 8) & 0xFF)) << 24) >> 24),
                   float(int((((u >> 16) & 0xFF)) << 24) >> 24),
                   float(int((((u >> 24) & 0xFF)) << 24) >> 24));
}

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
        const float d = h2f(d_arr + (c & ~1u)); /* d of block c/2 */
        const uint4 q = *reinterpret_cast<const device uint4 *>(qs + (size_t)c * 16);
        const uint qv[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (uint j = 0; j < 4; ++j) { /* qs bytes 4j..4j+3 */
            float4 wv;
            q8k4(qv[j], d, wv);
            for (uint m = 0; m < m_count; ++m) {
                const device float4 *xw = reinterpret_cast<const device float4 *>(
                    x + (size_t)m * k + (size_t)c * 16 + j * 4);
                acc[m] += dot(wv, xw[0]);
            }
        }
    }
    for (uint m = 0; m < m_count; ++m) {
        const float total = simd_sum(acc[m]);
        if (lsid == 0) y[(size_t)m * n_rows + row] = total;
    }
}

inline void nib4(uint qv, float d1, float mm1, float d2, float mm2,
                 thread float4 &wlo, thread float4 &whi) {
    /* byte i of qv: lo nibble = element i, hi nibble = element i+32 */
    wlo = d1 * float4(float(qv & 0xF), float((qv >> 8) & 0xF),
                      float((qv >> 16) & 0xF), float((qv >> 24) & 0xF)) - mm1;
    whi = d2 * float4(float((qv >> 4) & 0xF), float((qv >> 12) & 0xF),
                      float((qv >> 20) & 0xF), float((qv >> 28) & 0xF)) - mm2;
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
        /* 16 qs bytes -> float4 dequant once; M dots on the vector pipes
         * (the verify pass is compute-bound for M>1, so the FMA shape
         * matters more than the load count). */
        const device uint4 *q4v = reinterpret_cast<const device uint4 *>(
            nib + (size_t)b * 128 + (size_t)w8 * 16);
        const uint xb = 256 * b + 64 * g + 16 * hlf;
        const uint4 qw = q4v[0]; /* the whole 16-byte chunk */
        const uint qv[4] = {qw.x, qw.y, qw.z, qw.w};
        #pragma unroll
        for (uint j = 0; j < 4; ++j) { /* qv[j] = chunk bytes 4j..4j+3 */
            float4 wlo, whi;
            nib4(qv[j], d1, mm1, d2, mm2, wlo, whi);
            for (uint m = 0; m < m_count; ++m) {
                const device float4 *xl = reinterpret_cast<const device float4 *>(
                    x + (size_t)m * k + xb + j * 4);
                const device float4 *xh = xl + 8; /* element +32 */
                acc[m] += dot(wlo, *xl) + dot(whi, *xh);
            }
        }
    }
    for (uint m = 0; m < m_count; ++m) {
        const float total = simd_sum(acc[m]);
        if (lsid == 0) y[(size_t)m * n_rows + row] = total;
    }
}

inline void q6k4(uint ul, uint uh, uint uq,
                 float s1, float s2, float s3, float s4,
                 thread float4 &w1, thread float4 &w2,
                 thread float4 &w3, thread float4 &w4) {
    /* bytes 0..3 of the ql_lo/ql_hi/qh triple: byte i gives
     * q1 = lo(ql_lo) | 2b(qh)      -> element +0
     * q2 = lo(ql_hi) | 2b(qh>>2)   -> element +32
     * q3 = hi(ql_lo) | 2b(qh>>4)   -> element +64
     * q4 = hi(ql_hi) | 2b(qh>>6)   -> element +96  (all - 32, x scale) */
    float v1[4], v2[4], v3[4], v4[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint l = (ul >> (8 * i)) & 0xFF;
        const uint h = (uh >> (8 * i)) & 0xFF;
        const uint q = (uq >> (8 * i)) & 0xFF;
        v1[i] = float((l & 0xF) | (((q) & 0x3) << 4)) - 32.0f;
        v2[i] = float((h & 0xF) | (((q >> 2) & 0x3) << 4)) - 32.0f;
        v3[i] = float((l >> 4) | (((q >> 4) & 0x3) << 4)) - 32.0f;
        v4[i] = float((h >> 4) | (((q >> 6) & 0x3) << 4)) - 32.0f;
    }
    w1 = s1 * float4(v1[0], v1[1], v1[2], v1[3]);
    w2 = s2 * float4(v2[0], v2[1], v2[2], v2[3]);
    w3 = s3 * float4(v3[0], v3[1], v3[2], v3[3]);
    w4 = s4 * float4(v4[0], v4[1], v4[2], v4[3]);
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
        const device uint4 *g48 = reinterpret_cast<const device uint4 *>(
            data + (size_t)b * 192 + (size_t)grp * 48);
        const device uint4 *ql_lo4 = g48;         /* [ql_lo 16B] */
        const device uint4 *ql_hi4 = g48 + 1;     /* [ql_hi 16B] */
        const device uint4 *qh4 = g48 + 2;         /* [qh   16B] */
        const uint e0 = 256 * b + n + l0;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) { /* chunk bytes 4j..4j+3 */
            float4 w1, w2, w3, w4;
            q6k4((*ql_lo4)[j], (*ql_hi4)[j], (*qh4)[j], s1, s2, s3, s4,
                 w1, w2, w3, w4);
            for (uint m = 0; m < m_count; ++m) {
                const device float4 *xe = reinterpret_cast<const device float4 *>(
                    x + (size_t)m * k + e0 + j * 4);
                acc[m] += dot(w1, xe[0]) + dot(w2, xe[8])
                        + dot(w3, xe[16]) + dot(w4, xe[24]);
            }
        }
    }
    for (uint m = 0; m < m_count; ++m) {
        const float total = simd_sum(acc[m]);
        if (lsid == 0) y[(size_t)m * n_rows + row] = total;
    }
}

/* ---- F16 gemv/gemm: raw rows (repacked_row_bytes==0 -> memcpy layout).
 * Small-tensor fallback in Q4_K_M drafts (e.g. qwen3-0.6b attn_v). */

kernel void amg_gemv_f16(const device uint8_t *w [[buffer(0)]],
                         const device float *x [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant uint32_t &k [[buffer(3)]],
                         constant uint32_t &n_rows [[buffer(4)]],
                         uint gid [[thread_position_in_grid]],
                         uint lane [[thread_position_in_threadgroup]],
                         uint lsid [[thread_index_in_simdgroup]]) {
    const uint row = (gid / 64) * 2 + ((gid % 64) / 32);
    if (row >= n_rows) return;
    const device uint4 *wq =
        reinterpret_cast<const device uint4 *>(w + (size_t)row * k * 2);
    const uint nwords = k / 8; /* one uint4 = 8 halfs */
    /* Dual accumulators (see q8_0 kernel): lanes cover chunks c and c+32. */
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint c = lsid; c < nwords; c += 64) {
        {
            const uint4 q = wq[c];
            const device float4 *xw =
                reinterpret_cast<const device float4 *>(x + (size_t)c * 8);
            const half2 h01 = as_type<half2>(q.x);
            const half2 h23 = as_type<half2>(q.y);
            const half2 h45 = as_type<half2>(q.z);
            const half2 h67 = as_type<half2>(q.w);
            const float4 wv0(float(h01.x), float(h01.y), float(h23.x), float(h23.y));
            const float4 wv1(float(h45.x), float(h45.y), float(h67.x), float(h67.y));
            acc0 += dot(wv0, xw[0]) + dot(wv1, xw[1]);
        }
        if (c + 32 < nwords) {
            const uint4 q = wq[c + 32];
            const device float4 *xw =
                reinterpret_cast<const device float4 *>(x + (size_t)(c + 32) * 8);
            const half2 h01 = as_type<half2>(q.x);
            const half2 h23 = as_type<half2>(q.y);
            const half2 h45 = as_type<half2>(q.z);
            const half2 h67 = as_type<half2>(q.w);
            const float4 wv0(float(h01.x), float(h01.y), float(h23.x), float(h23.y));
            const float4 wv1(float(h45.x), float(h45.y), float(h67.x), float(h67.y));
            acc1 += dot(wv0, xw[0]) + dot(wv1, xw[1]);
        }
    }
    /* tail: k not a multiple of 8 (never in practice) */
    if (nwords * 8 < k) {
        const device half *rh =
            reinterpret_cast<const device half *>(w + (size_t)row * k * 2);
        for (uint i = nwords * 8 + lsid; i < k; i += 32) {
            acc0 += float(rh[i]) * x[i];
        }
    }
    const float total = simd_sum(acc0 + acc1);
    if (lsid == 0) y[row] = total;
}

kernel void amg_gemm_f16_m(const device uint8_t *w [[buffer(0)]],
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
    const device uint4 *wq =
        reinterpret_cast<const device uint4 *>(w + (size_t)row * k * 2);
    const uint nwords = k / 8;
    float acc[kGemmMaxM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = lsid; c < nwords; c += 32) {
        const uint4 q = wq[c];
        const half2 h01 = as_type<half2>(q.x);
        const half2 h23 = as_type<half2>(q.y);
        const half2 h45 = as_type<half2>(q.z);
        const half2 h67 = as_type<half2>(q.w);
        const float4 wv0(float(h01.x), float(h01.y), float(h23.x), float(h23.y));
        const float4 wv1(float(h45.x), float(h45.y), float(h67.x), float(h67.y));
        for (uint m = 0; m < m_count; ++m) {
            const device float4 *xw =
                reinterpret_cast<const device float4 *>(x + (size_t)m * k + (size_t)c * 8);
            acc[m] += dot(wv0, xw[0]) + dot(wv1, xw[1]);
        }
    }
    if (nwords * 8 < k) {
        const device half *rh =
            reinterpret_cast<const device half *>(w + (size_t)row * k * 2);
        for (uint i = nwords * 8 + lsid; i < k; i += 32) {
            const float wv = float(rh[i]);
            for (uint m = 0; m < m_count; ++m) {
                acc[m] += wv * x[(size_t)m * k + i];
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
                             const device uint32_t *pos_blk [[buffer(4)]], /* [n_pos, pos, posf] */
                             constant uint32_t &row_floats [[buffer(5)]],
                             uint t [[thread_position_in_grid]]) {
    if (t >= row_floats) return;
    const uint32_t pos = pos_blk[1];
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

/* ---- P3 MoE: router + top-k + expert gemvs -----------------------------
 *
 * llama.cpp qwen3moe semantics (build_moe_ffn, build 12774): softmax over
 * ALL experts, top-k selection, weights renormalized over the selected
 * (norm_w=true; the 2^-14 sum clamp is unreachable for softmax top-k),
 * no shared expert, swiglu FFN, weighted sum AFTER the expert down-proj.
 *
 * The top-k ids are produced and consumed ON the GPU (single-submit: no
 * CPU readback of the routing). All expert tensors are expert-major
 * 3D slices of repacked 2D matrices, so a kernel reaches expert e's row
 * r with base + e*slice_stride + r*row_bytes. */

/* generic F32 gemv (the router is F32 under Q4_K_M); cooperative
 * 64-thread/2-row groups like the quant gemvs -- the fused router's
 * one-thread-per-expert serial 8KB walks were latency-bound (~200us/layer) */
kernel void amg_gemv_f32(const device float *w [[buffer(0)]],
                         const device float *x [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant uint32_t &k [[buffer(3)]],
                         constant uint32_t &n_rows [[buffer(4)]],
                         uint gid [[thread_position_in_grid]],
                         uint lane [[thread_position_in_threadgroup]],
                         uint lsid [[thread_index_in_simdgroup]]) {
    const uint row = (gid / 64) * 2 + ((gid % 64) / 32);
    if (row >= n_rows) return;
    const device float *rb = w + (size_t)row * k;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint c = lsid; c < k; c += 64) {
        acc0 += rb[c] * x[c];
        if (c + 32 < k) acc1 += rb[c + 32] * x[c + 32];
    }
    const float total = simd_sum(acc0 + acc1);
    if (lsid == 0) y[row] = total;
}

/* router top-k (llama.cpp qwen3moe semantics) over precomputed logits:
 * softmax over all experts, top-k selection, weights renormalized over
 * the selection. One threadgroup; thread 0 does the serial part (128
 * experts is tiny). */
/* router top-k + renormalized weights (llama.cpp qwen3moe semantics).
 * Softmax is monotonic, so the SELECTION runs on raw logits (8 rounds of
 * parallel group-argmax), and the renormalized weights need no full-128
 * sum: w_s = exp(l_s - m) / sum_topk exp(l_s - m) -- the Z cancels.
 * (llama.cpp's 2^-14 sum clamp is unreachable: the top-8 of any 128-way
 * softmax sum to >= 8/128 >> 2^-14.) The old one-thread-serial version
 * cost ~80us/call; this is a few us. */
/* router top-k + renormalized weights (llama.cpp qwen3moe semantics).
 * Softmax is monotonic, so SELECTION runs on raw logits (8 rounds of
 * parallel group-argmax, lowest-index tie-break), and the renormalized
 * weights need no full-128 sum: w_s = exp(l_s - m) / sum_topk exp(l_s - m)
 * -- the softmax Z cancels. (llama.cpp's 2^-14 sum clamp is unreachable:
 * the top-8 of any 128-way softmax sum to >= 8/128 >> 2^-14.) The old
 * one-thread-serial version cost ~80us/call (128 serial exps + 8x128
 * selection scans); this is a few us. */
kernel void amg_moe_topk_f32(const device float *rlogits [[buffer(0)]],
                             device int32_t *ids [[buffer(1)]],
                             device float *wts [[buffer(2)]],
                             constant uint32_t &n_expert [[buffer(3)]],
                             constant uint32_t &topk [[buffer(4)]],
                             uint gid [[thread_position_in_grid]],
                             uint lane [[thread_position_in_threadgroup]],
                             uint li [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
    /* one threadgroup of n_expert (128) threads */
    threadgroup float red[5]; /* [0..3] sg max, [4] winner index */
    threadgroup float redmax[5]; /* [0..3] sg min-candidate, [4] global max */
    threadgroup uint redi[4];
    const bool alive = gid < n_expert;
    float my = alive ? rlogits[gid] : -1e30f;
    for (uint s = 0; s < topk; ++s) {
        /* group argmax: per-simdgroup max, then cross-group */
        const float sg_max = simd_max(my);
        if (li == 0) red[sg] = sg_max;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            redmax[4] = fmax(fmax(red[0], red[1]), fmax(red[2], red[3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float gm = redmax[4];
        /* lowest-index winner among threads holding the max */
        uint cand = (alive && my == gm) ? gid : 0xFFFFFFFFu;
        cand = simd_min(cand);
        if (li == 0) redi[sg] = cand;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            uint w = redi[0];
            if (redi[1] < w) w = redi[1];
            if (redi[2] < w) w = redi[2];
            if (redi[3] < w) w = redi[3];
            red[4] = w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint winner = uint(red[4]);
        if (alive && gid == winner) {
            ids[s] = int32_t(gid);
            wts[s] = my; /* stage the raw logit; exp + renorm below */
            my = -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    /* exp + renormalize over the selected (topk = 8 values, one thread) */
    if (gid == 0) {
        float m = -1e30f;
        for (uint s = 0; s < topk; ++s) m = fmax(m, wts[s]);
        float sum = 0.0f;
        for (uint s = 0; s < topk; ++s) {
            wts[s] = exp(wts[s] - m);
            sum += wts[s];
        }
        const float inv = 1.0f / sum;
        for (uint s = 0; s < topk; ++s) wts[s] *= inv;
    }
}

/* Q4_K repacked-row dot with x (see amg_gemv_q4_k for the layout math). */
inline float moe_q4k_row_dot(const device uint8_t *rb, const device float *x,
                             uint nchunks, uint lsid) {
    const device uint8_t *hdr = rb;
    const device uint8_t *nib = rb + (size_t)(nchunks / 8) * 16;
    float acc0 = 0.0f, acc1 = 0.0f;
    uint8_t s0, m0, s1, m1;
    for (uint c = lsid; c < nchunks; c += 64) {
        {
            const uint b = c >> 3;
            const uint w8 = c & 7;
            const uint gg = w8 >> 1;
            const uint hlf = w8 & 1;
            const device uint8_t *h = hdr + (size_t)b * 16;
            const float d = h2f(h);
            const float mn = h2f(h + 2);
            get_scale_min_k4(2 * gg + 0, h + 4, s0, m0);
            get_scale_min_k4(2 * gg + 1, h + 4, s1, m1);
            const float d1 = d * s0, mm1 = mn * m0;
            const float d2 = d * s1, mm2 = mn * m1;
            const device uint8_t *q4 = nib + (size_t)b * 128 + (size_t)w8 * 16;
            const device float *xlo = x + (size_t)(256 * b + 64 * gg + 16 * hlf);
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
            const uint gg = w8 >> 1;
            const uint hlf = w8 & 1;
            const device uint8_t *h = hdr + (size_t)b * 16;
            const float d = h2f(h);
            const float mn = h2f(h + 2);
            get_scale_min_k4(2 * gg + 0, h + 4, s0, m0);
            get_scale_min_k4(2 * gg + 1, h + 4, s1, m1);
            const float d1 = d * s0, mm1 = mn * m0;
            const float d2 = d * s1, mm2 = mn * m1;
            const device uint8_t *q4 = nib + (size_t)b * 128 + (size_t)w8 * 16;
            const device float *xlo = x + (size_t)(256 * b + 64 * gg + 16 * hlf);
            const device float *xhi = xlo + 32;
            for (uint i = 0; i < 16; ++i) {
                const float lo = float(q4[i] & 0xF);
                const float hi = float(q4[i] >> 4);
                acc1 += (d1 * lo - mm1) * xlo[i];
                acc1 += (d2 * hi - mm2) * xhi[i];
            }
        }
    }
    return simd_sum(acc0 + acc1);
}

kernel void amg_moe_gateup_q4k(const device uint8_t *gw [[buffer(0)]],
                               const device uint8_t *uw [[buffer(1)]],
                               const device float *x [[buffer(2)]],
                               const device int32_t *ids [[buffer(3)]],
                               device float *yact [[buffer(4)]],
                               constant uint32_t &k [[buffer(5)]],
                               constant uint32_t &rows [[buffer(6)]],
                               constant uint32_t &n_slots [[buffer(7)]],
                               constant uint64_t &slice_stride [[buffer(8)]],
                               constant uint32_t &rpg [[buffer(9)]],
                               uint gid [[thread_position_in_grid]],
                               uint lane [[thread_position_in_threadgroup]],
                               uint lsid [[thread_index_in_simdgroup]]) {
    /* rpg = rows per group (1 => 32-thread groups, 2 => 64-thread) */
    const uint g = (gid / (rpg * 32)) * rpg + ((gid % (rpg * 32)) / 32);
    if (g >= n_slots * rows) return;
    const uint slot = g / rows;
    const uint row = g % rows;
    const uint64_t expert = uint64_t(ids[slot]);
    const uint nblk = k / 256;
    const uint nchunks = nblk * 8;
    const size_t row_off = expert * slice_stride + (size_t)row * nblk * 144;
    const device uint8_t *ghdr = gw + row_off;
    const device uint8_t *gnib = ghdr + (size_t)nblk * 16;
    const device uint8_t *uhdr = uw + row_off;
    const device uint8_t *unib = uhdr + (size_t)nblk * 16;
    /* one x walk feeds both dots; four independent FMA chains. The swiglu
     * epilogue (act = up * silu(gate)) runs in-register on the two dot
     * results -- the gate/up buffers and the separate swiglu dispatch
     * are gone. */
    float a0g = 0.0f, a1g = 0.0f, a0u = 0.0f, a1u = 0.0f;
    uint8_t s0, m0, s1, m1;
    for (uint c = lsid; c < nchunks; c += 64) {
        {
            const uint b = c >> 3;
            const uint w8 = c & 7;
            const uint gg = w8 >> 1;
            const uint hlf = w8 & 1;
            const device uint8_t *hg = ghdr + (size_t)b * 16;
            const float dg = h2f(hg);
            const float mng = h2f(hg + 2);
            get_scale_min_k4(2 * gg + 0, hg + 4, s0, m0);
            get_scale_min_k4(2 * gg + 1, hg + 4, s1, m1);
            const float d1g = dg * s0, mm1g = mng * m0;
            const float d2g = dg * s1, mm2g = mng * m1;
            const device uint8_t *hu = uhdr + (size_t)b * 16;
            const float du = h2f(hu);
            const float mnu = h2f(hu + 2);
            get_scale_min_k4(2 * gg + 0, hu + 4, s0, m0);
            get_scale_min_k4(2 * gg + 1, hu + 4, s1, m1);
            const float d1u = du * s0, mm1u = mnu * m0;
            const float d2u = du * s1, mm2u = mnu * m1;
            const device uint8_t *q4g = gnib + (size_t)b * 128 + (size_t)w8 * 16;
            const device uint8_t *q4u = unib + (size_t)b * 128 + (size_t)w8 * 16;
            const device float *xlo = x + (size_t)(256 * b + 64 * gg + 16 * hlf);
            const device float *xhi = xlo + 32;
            for (uint i = 0; i < 16; ++i) {
                const float xv0 = xlo[i];
                const float xv1 = xhi[i];
                a0g += (d1g * float(q4g[i] & 0xF) - mm1g) * xv0;
                a0g += (d2g * float(q4g[i] >> 4) - mm2g) * xv1;
                a0u += (d1u * float(q4u[i] & 0xF) - mm1u) * xv0;
                a0u += (d2u * float(q4u[i] >> 4) - mm2u) * xv1;
            }
        }
        if (c + 32 < nchunks) {
            const uint c2 = c + 32;
            const uint b = c2 >> 3;
            const uint w8 = c2 & 7;
            const uint gg = w8 >> 1;
            const uint hlf = w8 & 1;
            const device uint8_t *hg = ghdr + (size_t)b * 16;
            const float dg = h2f(hg);
            const float mng = h2f(hg + 2);
            get_scale_min_k4(2 * gg + 0, hg + 4, s0, m0);
            get_scale_min_k4(2 * gg + 1, hg + 4, s1, m1);
            const float d1g = dg * s0, mm1g = mng * m0;
            const float d2g = dg * s1, mm2g = mng * m1;
            const device uint8_t *hu = uhdr + (size_t)b * 16;
            const float du = h2f(hu);
            const float mnu = h2f(hu + 2);
            get_scale_min_k4(2 * gg + 0, hu + 4, s0, m0);
            get_scale_min_k4(2 * gg + 1, hu + 4, s1, m1);
            const float d1u = du * s0, mm1u = mnu * m0;
            const float d2u = du * s1, mm2u = mnu * m1;
            const device uint8_t *q4g = gnib + (size_t)b * 128 + (size_t)w8 * 16;
            const device uint8_t *q4u = unib + (size_t)b * 128 + (size_t)w8 * 16;
            const device float *xlo = x + (size_t)(256 * b + 64 * gg + 16 * hlf);
            const device float *xhi = xlo + 32;
            for (uint i = 0; i < 16; ++i) {
                const float xv0 = xlo[i];
                const float xv1 = xhi[i];
                a1g += (d1g * float(q4g[i] & 0xF) - mm1g) * xv0;
                a1g += (d2g * float(q4g[i] >> 4) - mm2g) * xv1;
                a1u += (d1u * float(q4u[i] & 0xF) - mm1u) * xv0;
                a1u += (d2u * float(q4u[i] >> 4) - mm2u) * xv1;
            }
        }
    }
    const float tg = simd_sum(a0g + a1g);
    const float tu = simd_sum(a0u + a1u);
    if (lsid == 0) {
        /* amg_swiglu_f32's exact formula, in-register */
        yact[(size_t)slot * rows + row] = tu * (tg / (1.0f + exp(-tg)));
    }
}

kernel void amg_moe_down_q6k(const device uint8_t *w [[buffer(0)]],
                             const device float *x [[buffer(1)]],
                             const device int32_t *ids [[buffer(2)]],
                             device float *y [[buffer(3)]],
                             constant uint32_t &k [[buffer(4)]],
                             constant uint32_t &rows [[buffer(5)]],
                             constant uint32_t &n_slots [[buffer(6)]],
                             constant uint64_t &slice_stride [[buffer(7)]],
                             uint gid [[thread_position_in_grid]],
                             uint lane [[thread_position_in_threadgroup]],
                             uint lsid [[thread_index_in_simdgroup]]) {
    const uint g = (gid / 64) * 2 + ((gid % 64) / 32);
    if (g >= n_slots * rows) return;
    const uint slot = g / rows;
    const uint row = g % rows;
    const uint64_t expert = uint64_t(ids[slot]);
    const uint nblk = k / 256;
    const uint nchunks = nblk * 4;
    const device uint8_t *rb =
        w + expert * slice_stride + (size_t)row * nblk * 224;
    const device uint8_t *hdr = rb;
    const device uint8_t *data = rb + (size_t)nblk * 32;
    const device float *xs = x + (size_t)slot * k;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint c = lsid; c < nchunks; c += 64) {
        {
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
            const device float *xe1 = xs + (size_t)e0;
            const device float *xe2 = xs + (size_t)(e0 + 32);
            const device float *xe3 = xs + (size_t)(e0 + 64);
            const device float *xe4 = xs + (size_t)(e0 + 96);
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
            const device float *xe1 = xs + (size_t)e0;
            const device float *xe2 = xs + (size_t)(e0 + 32);
            const device float *xe3 = xs + (size_t)(e0 + 64);
            const device float *xe4 = xs + (size_t)(e0 + 96);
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
    if (lsid == 0) y[(size_t)slot * rows + row] = total;
}

/* down gemv for the selected experts (Q4_K variant; half of the 30B's
 * ffn_down_exps tensors are Q4_K under Q4_K_M). x is PER-SLOT. */
kernel void amg_moe_down_q4k(const device uint8_t *w [[buffer(0)]],
                             const device float *x [[buffer(1)]],
                             const device int32_t *ids [[buffer(2)]],
                             device float *y [[buffer(3)]],
                             constant uint32_t &k [[buffer(4)]],
                             constant uint32_t &rows [[buffer(5)]],
                             constant uint32_t &n_slots [[buffer(6)]],
                             constant uint64_t &slice_stride [[buffer(7)]],
                             uint gid [[thread_position_in_grid]],
                             uint lane [[thread_position_in_threadgroup]],
                             uint lsid [[thread_index_in_simdgroup]]) {
    const uint g = (gid / 64) * 2 + ((gid % 64) / 32);
    if (g >= n_slots * rows) return;
    const uint slot = g / rows;
    const uint row = g % rows;
    const uint64_t expert = uint64_t(ids[slot]);
    const uint nchunks = (k / 256) * 8;
    const size_t row_off = expert * slice_stride + (size_t)row * (k / 256) * 144;
    const device float *xs = x + (size_t)slot * k;
    const float total = moe_q4k_row_dot(w + row_off, xs, nchunks, lsid);
    if (lsid == 0) y[(size_t)slot * rows + row] = total;
}

/* weighted combine: y[j] = sum_s wts[s] * outs[s][j] */
kernel void amg_moe_combine(const device float *outs [[buffer(0)]],
                             const device float *wts [[buffer(1)]],
                             device float *y [[buffer(2)]],
                             constant uint32_t &hidden [[buffer(3)]],
                             constant uint32_t &n_slots [[buffer(4)]],
                             uint t [[thread_position_in_grid]]) {
    if (t >= hidden) return;
    float acc = 0.0f;
    for (uint s = 0; s < n_slots; ++s) {
        acc += wts[s] * outs[(size_t)s * hidden + t];
    }
    y[t] += acc; /* accumulate into the residual stream (x) */
}

/* ---- P3.2 fused attention pieces ---------------------------------------- */

/* Per-head RMSNorm (shared [hd] weight) + neox rope at pos, fused for the
 * Q and K buffers of one layer: replaces 2 norm + 2 rope dispatches.
 * One threadgroup of hd threads per head; heads 0..nq-1 = Q, then K. */
kernel void amg_qknorm_rope_f32(device float *q [[buffer(0)]],
                                device float *k [[buffer(1)]],
                                const device float *qw [[buffer(2)]],
                                const device float *kw [[buffer(3)]],
                                const device float *pos_blk [[buffer(4)]], /* [n_pos, pos, posf] */
                                constant uint4 &cfg [[buffer(5)]], /* nq, nkv, hd, 0 */
                                constant float &eps [[buffer(6)]],
                                constant float &theta [[buffer(7)]],
                                uint gid [[thread_position_in_grid]],
                                uint lane [[thread_position_in_threadgroup]],
                                uint lsid [[thread_index_in_simdgroup]]) {
    const float posf = pos_blk[2];
    const uint nq = cfg.x, nkv = cfg.y, hd = cfg.z;
    const uint nheads = nq + nkv;
    const uint h = gid / hd;
    if (h >= nheads) return;
    const uint i = gid % hd;
    const bool is_q = h < nq;
    device float *v = is_q ? (q + (size_t)h * hd) : (k + (size_t)(h - nq) * hd);
    const device float *w = is_q ? qw : kw;
    /* per-head rmsnorm: one element per lane */
    const float xi = v[i];
    const float ss = simd_sum(xi * xi); /* hd == 32*n warps? hd=128, lanes=32 */
    /* cross-warp: only correct when hd == threadgroup size / simd width * ...
     * NOTE: requires hd == 128 == 4 warps; reduce via threadgroup memory */
    threadgroup float warp_ss[4];
    if (i % 32 == 0) warp_ss[i / 32] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float total;
    if (lane == 0) {
        float t = 0.0f;
        for (uint wj = 0; wj < hd / 32; ++wj) t += warp_ss[wj];
        total = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float xn = xi * rsqrt(total / float(hd) + eps) * w[i];
    /* neox rope on pairs (i, i + hd/2) */
    if (i < hd / 2) {
        const float freq = powr(theta, -2.0f * float(i) / float(hd));
        const float p = posf * freq;
        const float f0 = cos(p);
        const float f1 = sin(p);
        const uint i0 = i;
        const uint i1 = i + hd / 2;
        const float x0 = xn;
        const float x1 = v[i1] * rsqrt(total / float(hd) + eps) *
                         (is_q ? qw[i1] : kw[i1]);
        v[i0] = x0 * f0 - x1 * f1;
        v[i1] = x0 * f1 + x1 * f0;
    }
}


/* Flash-decode attention (single query position vs the KV cache): fuses
 * scores + softmax + av into one dispatch per layer. One threadgroup of
 * hd (== 128) threads per query head; thread t owns output dim t.
 * Positions processed in 128-wide tiles with an online max/sum rescale
 * (flash-style), so any n_pos works with fixed threadgroup memory.
 * Replaces 3 small dispatches + the scores/denom device round-trip. */
kernel void amg_attn_flash_f32(const device float *q [[buffer(0)]],
                               const device float *kc [[buffer(1)]],
                               const device float *vc [[buffer(2)]],
                               device float *out [[buffer(3)]],
                               const device uint32_t *npos_blk [[buffer(4)]], /* [n_pos, ...] */
                               constant uint4 &cfg [[buffer(5)]], /* nq, nkv, hd, 0 */
                               constant float &scale [[buffer(6)]],
                               uint gid [[thread_position_in_grid]],
                               uint t [[thread_position_in_threadgroup]],
                               uint li [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint nq = cfg.x, nkv = cfg.y, hd = cfg.z, n_pos = npos_blk[0];
    const uint h = gid / hd;
    if (h >= nq) return; /* grid = nq * hd */
    const uint kvh = h * nkv / nq;
    const device float *qh = q + (size_t)h * hd;
    threadgroup float sc[128];  /* tile scores (exp space after rescale) */
    threadgroup float red[11];  /* [0..3] sg max, [4] m_new, [5] alpha,
                                 * [6..9] sg exp sums, [10] tile total */
    float m = -1e30f, l = 0.0f, acc = 0.0f;
    const uint sidx = sg * 32 + li; /* this thread's tile slot */
    for (uint j0 = 0; j0 < n_pos; j0 += 128) {
        const uint tl = min(128u, n_pos - j0);
        /* 1. scores: thread t dots q_h against k[j0 + t] (t == slot) */
        if (t < tl) {
            const device float *kj =
                kc + (size_t)(j0 + t) * (nkv * hd) + (size_t)kvh * hd;
            float d = 0.0f;
            for (uint i = 0; i < hd; ++i) d += qh[i] * kj[i];
            sc[t] = d * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        /* 2. tile max (per-simdgroup) merged with the running max */
        float mymax = (sidx < tl) ? sc[sidx] : -1e30f;
        mymax = simd_max(mymax);
        if (li == 0) red[sg] = mymax;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            float mn = fmax(fmax(fmax(red[0], red[1]), fmax(red[2], red[3])), m);
            red[4] = mn;
            red[5] = mn == m ? 1.0f : exp(m - mn); /* alpha (avoid exp(inf)) */
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float m_new = red[4];
        const float alpha = red[5];
        /* 3. exp with the new max; per-sg partial sums */
        float myexp = 0.0f;
        if (sidx < tl) {
            myexp = exp(sc[sidx] - m_new);
            sc[sidx] = myexp;
        }
        myexp = simd_sum(myexp);
        if (li == 0) red[6 + sg] = myexp;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) red[10] = red[6] + red[7] + red[8] + red[9];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        /* 4. rescale (registers) and accumulate this tile's V column */
        acc *= alpha;
        l = l * alpha + red[10];
        const device float *vcol = vc + (size_t)kvh * hd + t;
        const uint row = nkv * hd;
        for (uint jp = 0; jp < tl; ++jp) {
            acc += sc[jp] * vcol[(size_t)(j0 + jp) * row];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        m = m_new;
    }
    out[(size_t)h * hd + t] = acc / l;
}


/* Q6_K repacked-row dot (the moe down/gemv layout math in helper form). */
inline float moe_q6k_row_dot(const device uint8_t *rb, const device float *x,
                             uint nchunks, uint lsid) {
    const device uint8_t *hdr = rb;
    const device uint8_t *data = rb + (size_t)(nchunks / 4) * 32;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint c = lsid; c < nchunks; c += 64) {
        {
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
    return simd_sum(acc0 + acc1);
}

/* fused q/k/v projection gemv: one dispatch over three weight matrices
 * sharing x (q/k q4_k + v q6_k under Q4_K_M). Row ranges are even, so
 * 2-row/64-thread groups never straddle a matrix boundary. */
kernel void amg_gemv_qkv(const device uint8_t *wq [[buffer(0)]],
                         const device uint8_t *wk [[buffer(1)]],
                         const device uint8_t *wv [[buffer(2)]],
                         const device float *x [[buffer(3)]],
                         device float *yq [[buffer(4)]],
                         device float *yk [[buffer(5)]],
                         device float *yv [[buffer(6)]],
                         constant uint32_t &k_len [[buffer(7)]],
                         constant uint32_t &rows_q [[buffer(8)]],
                         constant uint32_t &rows_k [[buffer(9)]],
                         constant uint32_t &rows_v [[buffer(10)]],
                         uint gid [[thread_position_in_grid]],
                         uint lane [[thread_position_in_threadgroup]],
                         uint lsid [[thread_index_in_simdgroup]]) {
    const uint g = (gid / 64) * 2 + ((gid % 64) / 32);
    if (g >= rows_q + rows_k + rows_v) return;
    if (g < rows_q) {
        const uint nchunks = (k_len / 256) * 8;
        const float t = moe_q4k_row_dot(wq + (size_t)g * (k_len / 256) * 144,
                                        x, nchunks, lsid);
        if (lsid == 0) yq[g] = t;
    } else if (g < rows_q + rows_k) {
        const uint r = g - rows_q;
        const uint nchunks = (k_len / 256) * 8;
        const float t = moe_q4k_row_dot(wk + (size_t)r * (k_len / 256) * 144,
                                        x, nchunks, lsid);
        if (lsid == 0) yk[r] = t;
    } else {
        const uint r = g - rows_q - rows_k;
        const uint nchunks = (k_len / 256) * 4;
        const float t = moe_q6k_row_dot(wv + (size_t)r * (k_len / 256) * 224,
                                        x, nchunks, lsid);
        if (lsid == 0) yv[r] = t;
    }
}

/* o-projection gemv that ACCUMULATES into the residual stream
 * (x[row] += dot) -- kills the separate amg_add_f32 after attention. */
kernel void amg_gemv_q4_k_acc(const device uint8_t *w [[buffer(0)]],
                              const device float *x [[buffer(1)]],
                              device float *y [[buffer(2)]],
                              constant uint32_t &k [[buffer(3)]],
                              constant uint32_t &n_rows [[buffer(4)]],
                              uint gid [[thread_position_in_grid]],
                              uint lane [[thread_position_in_threadgroup]],
                              uint lsid [[thread_index_in_simdgroup]]) {
    const uint row = (gid / 64) * 2 + ((gid % 64) / 32);
    if (row >= n_rows) return;
    const uint nchunks = (k / 256) * 8;
    const float t = moe_q4k_row_dot(w + (size_t)row * (k / 256) * 144,
                                    x, nchunks, lsid);
    if (lsid == 0) y[row] += t; /* x slot doubles as the accumulator */
}








/* ---- P3.2 pre-decoded q4_k gemv -------------------------------------------
 * Reads repack_row_pre12's layout: per row [scales: nb*32B (8 fp32
 * sub-block pairs: d*s, d*mn)][qs: nb*128B]. A chunk's four scale values
 * (sub-blocks 2g, 2g+1) are ONE contiguous 16B load; zero decode ALU.
 * Row stride = nb*160. Otherwise identical math to amg_gemv_q4_k. */
kernel void amg_gemv_q4_k_pre(const device uint8_t *w [[buffer(0)]],
                              const device float *x [[buffer(1)]],
                              device float *y [[buffer(2)]],
                              constant uint32_t &k [[buffer(3)]],
                              constant uint32_t &n_rows [[buffer(4)]],
                              uint gid [[thread_position_in_grid]],
                              uint lane [[thread_position_in_threadgroup]],
                              uint lsid [[thread_index_in_simdgroup]]) {
    const uint row = (gid / 64) * 2 + ((gid % 64) / 32);
    if (row >= n_rows) return;
    const uint nb = k / 256;
    const uint nchunks = nb * 8;
    const device uint8_t *rb = w + (size_t)row * nb * 192;
    const device uint8_t *nib = rb + (size_t)nb * 64;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint c = lsid; c < nchunks; c += 64) {
        {
            const uint b = c >> 3;
            const uint w8 = c & 7;
            const uint gg = w8 >> 1;
            const uint hlf = w8 & 1;
            const float4 scv = as_type<float4>(
                *reinterpret_cast<const device uint4 *>(rb + (size_t)b * 64 +
                                                         (size_t)gg * 16));
            const float d1 = scv.x, mm1 = scv.y;
            const float d2 = scv.z, mm2 = scv.w;
            const device uint8_t *q4 = nib + (size_t)b * 128 + (size_t)w8 * 16;
            const device float *xlo = x + (size_t)(256 * b + 64 * gg + 16 * hlf);
            const device float *xhi = xlo + 32;
            for (uint i = 0; i < 16; ++i) {
                acc0 += (d1 * float(q4[i] & 0xF) - mm1) * xlo[i];
                acc0 += (d2 * float(q4[i] >> 4) - mm2) * xhi[i];
            }
        }
        if (c + 32 < nchunks) {
            const uint c2 = c + 32;
            const uint b = c2 >> 3;
            const uint w8 = c2 & 7;
            const uint gg = w8 >> 1;
            const uint hlf = w8 & 1;
            const float4 scv = as_type<float4>(
                *reinterpret_cast<const device uint4 *>(rb + (size_t)b * 64 +
                                                         (size_t)gg * 16));
            const float d1 = scv.x, mm1 = scv.y;
            const float d2 = scv.z, mm2 = scv.w;
            const device uint8_t *q4 = nib + (size_t)b * 128 + (size_t)w8 * 16;
            const device float *xlo = x + (size_t)(256 * b + 64 * gg + 16 * hlf);
            const device float *xhi = xlo + 32;
            for (uint i = 0; i < 16; ++i) {
                acc1 += (d1 * float(q4[i] & 0xF) - mm1) * xlo[i];
                acc1 += (d2 * float(q4[i] >> 4) - mm2) * xhi[i];
            }
        }
    }
    const float total = simd_sum(acc0 + acc1);
    if (lsid == 0) y[row] = total;
}


/* ---- P3.2 pre-decoded q4_k: the rest of the family ------------------------
 * All read the repack_row_pre12 layout: per row [scales: nb*64B (16 fp32,
 * (d*s, d*mn) per sub-block pair)][qs: nb*128B], stride nb*192. Per chunk:
 * ONE 16B scale load = (d1, mm1, d2, mm2); zero decode ALU. */

/* one chunk's (lo, hi) sub-dots against x; scale via the 16B pre load. */
inline float2 pre12_chunk(const device uint8_t *rb, const device uint8_t *nib,
                          const device float *x, uint c) {
    const uint b = c >> 3;
    const uint w8 = c & 7;
    const uint gg = w8 >> 1;
    const uint hlf = w8 & 1;
    const float4 scv = as_type<float4>(
        *reinterpret_cast<const device uint4 *>(rb + (size_t)b * 64 +
                                                 (size_t)gg * 16));
    const float d1 = scv.x, mm1 = scv.y, d2 = scv.z, mm2 = scv.w;
    const device uint8_t *q4 = nib + (size_t)b * 128 + (size_t)w8 * 16;
    const device float *xlo = x + (size_t)(256 * b + 64 * gg + 16 * hlf);
    const device float *xhi = xlo + 32;
    float lo = 0.0f, hi = 0.0f;
    for (uint i = 0; i < 16; ++i) {
        lo += (d1 * float(q4[i] & 0xF) - mm1) * xlo[i];
        hi += (d2 * float(q4[i] >> 4) - mm2) * xhi[i];
    }
    return float2(lo, hi);
}

/* full-row dual-acc dot on the pre12 layout; returns the row total. */
inline float pre12_row_dot(const device uint8_t *rb, uint nchunks, uint lsid,
                           const device float *x) {
    const uint nb = nchunks / 8;
    const device uint8_t *nib = rb + (size_t)nb * 64;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint c = lsid; c < nchunks; c += 64) {
        const float2 t0 = pre12_chunk(rb, nib, x, c);
        acc0 += t0.x + t0.y;
        if (c + 32 < nchunks) {
            const float2 t1 = pre12_chunk(rb, nib, x, c + 32);
            acc1 += t1.x + t1.y;
        }
    }
    return simd_sum(acc0 + acc1);
}

inline float pre14_chunk_dot(const device uint8_t *rb, const device float *x,
                             uint c, uint nb) {
    /* nb = the ROW's block count (scales region = nb*64, data after). */
    const uint b = c / 4;
    const uint grp = c & 3;
    const uint n = (grp >> 1) * 128;
    const uint n_off = (grp >> 1) * 8;
    const uint l0 = (grp & 1) * 16;
    const uint isi = grp & 1;
    const float4 scv = as_type<float4>(
        *reinterpret_cast<const device uint4 *>(rb + (size_t)b * 64 +
                                                 (size_t)grp * 16));
    const float s1 = scv.x, s2 = scv.y, s3 = scv.z, s4 = scv.w;
    const device uint8_t *g48 = rb + (size_t)nb * 64 + (size_t)b * 192 +
                              (size_t)grp * 48;
    const device uint8_t *ql_lo = g48;
    const device uint8_t *ql_hi = g48 + 16;
    const device uint8_t *qh = g48 + 32;
    const uint e0 = 256 * b + n + l0;
    const device float *xe1 = x + (size_t)e0;
    const device float *xe2 = x + (size_t)(e0 + 32);
    const device float *xe3 = x + (size_t)(e0 + 64);
    const device float *xe4 = x + (size_t)(e0 + 96);
    float acc = 0.0f;
    for (uint i = 0; i < 16; ++i) {
        const int q1 = int(ql_lo[i] & 0xF) | (((qh[i] >> 0) & 3) << 4);
        const int q2 = int(ql_hi[i] & 0xF) | (((qh[i] >> 2) & 3) << 4);
        const int q3 = int(ql_lo[i] >> 4) | (((qh[i] >> 4) & 3) << 4);
        const int q4v = int(ql_hi[i] >> 4) | (((qh[i] >> 6) & 3) << 4);
        acc += s1 * float(q1 - 32) * xe1[i];
        acc += s2 * float(q2 - 32) * xe2[i];
        acc += s3 * float(q3 - 32) * xe3[i];
        acc += s4 * float(q4v - 32) * xe4[i];
    }
    return acc;
}

kernel void amg_gemv_q6_k_pre(const device uint8_t *w [[buffer(0)]],
                              const device float *x [[buffer(1)]],
                              device float *y [[buffer(2)]],
                              constant uint32_t &k [[buffer(3)]],
                              constant uint32_t &n_rows [[buffer(4)]],
                              uint gid [[thread_position_in_grid]],
                              uint lane [[thread_position_in_threadgroup]],
                              uint lsid [[thread_index_in_simdgroup]]) {
    const uint row = (gid / 64) * 2 + ((gid % 64) / 32);
    if (row >= n_rows) return;
    const uint nb = k / 256;
    const uint nchunks = nb * 4;
    const device uint8_t *rb = w + (size_t)row * nb * 256;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint c = lsid; c < nchunks; c += 64) {
        acc0 += pre14_chunk_dot(rb, x, c, nb);
        if (c + 32 < nchunks) {
            acc1 += pre14_chunk_dot(rb, x, c + 32, nb);
        }
    }
    const float total = simd_sum(acc0 + acc1);
    if (lsid == 0) y[row] = total;
}

/* MoE down gemv (q6_k experts, pre14 layout), per-slot x. */
kernel void amg_moe_down_q6k_pre(const device uint8_t *w [[buffer(0)]],
                                 const device float *x [[buffer(1)]],
                                 const device int32_t *ids [[buffer(2)]],
                                 device float *y [[buffer(3)]],
                                 constant uint32_t &k [[buffer(4)]],
                                 constant uint32_t &rows [[buffer(5)]],
                                 constant uint32_t &n_slots [[buffer(6)]],
                                 constant uint64_t &slice_stride [[buffer(7)]],
                                 uint gid [[thread_position_in_grid]],
                                 uint lane [[thread_position_in_threadgroup]],
                                 uint lsid [[thread_index_in_simdgroup]]) {
    const uint g = (gid / 64) * 2 + ((gid % 64) / 32);
    if (g >= n_slots * rows) return;
    const uint slot = g / rows;
    const uint row = g % rows;
    const uint64_t expert = uint64_t(ids[slot]);
    const uint nb = k / 256;
    const uint nchunks = nb * 4;
    const device float *xs = x + (size_t)slot * k;
    const device uint8_t *rb =
        w + expert * slice_stride + (size_t)row * nb * 256;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint c = lsid; c < nchunks; c += 64) {
        acc0 += pre14_chunk_dot(rb, xs, c, nb);
        if (c + 32 < nchunks) {
            acc1 += pre14_chunk_dot(rb, xs, c + 32, nb);
        }
    }
    const float total = simd_sum(acc0 + acc1);
    if (lsid == 0) y[(size_t)slot * rows + row] = total;
}

/* full-row dual-acc dot on the pre14 layout */
inline float pre14_row_dot(const device uint8_t *rb, uint nchunks, uint lsid,
                           const device float *x) {
    const uint nb = nchunks / 4;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint c = lsid; c < nchunks; c += 64) {
        acc0 += pre14_chunk_dot(rb, x, c, nb);
        if (c + 32 < nchunks) {
            acc1 += pre14_chunk_dot(rb, x, c + 32, nb);
        }
    }
    return simd_sum(acc0 + acc1);
}

/* M-batched gemv (spec-decode verify) on the pre14 layout. */
kernel void amg_gemm_q6_k_m_pre(const device uint8_t *w [[buffer(0)]],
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
    const uint nb = k / 256;
    const uint nchunks = nb * 4;
    const device uint8_t *rb = w + (size_t)row * nb * 256;
    float acc[kGemmMaxM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = lsid; c < nchunks; c += 32) {
        const uint b = c >> 2;
        const uint grp = c & 3;
        const uint n = (grp >> 1) * 128;
        const uint n_off = (grp >> 1) * 8;
        const uint l0 = (grp & 1) * 16;
        const uint isi = grp & 1;
        const float4 scv = as_type<float4>(
            *reinterpret_cast<const device uint4 *>(rb + (size_t)b * 64 +
                                                     (size_t)grp * 16));
        const float s1 = scv.x, s2 = scv.y, s3 = scv.z, s4 = scv.w;
        const device uint8_t *g48 =
            rb + (size_t)nb * 64 + (size_t)b * 192 + (size_t)grp * 48;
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

/* o-projection: y[row] += dot (residual accumulate, pre12 layout). */
kernel void amg_gemv_q4_k_acc_pre(const device uint8_t *w [[buffer(0)]],
                                  const device float *x [[buffer(1)]],
                                  device float *y [[buffer(2)]],
                                  constant uint32_t &k [[buffer(3)]],
                                  constant uint32_t &n_rows [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint lane [[thread_position_in_threadgroup]],
                                  uint lsid [[thread_index_in_simdgroup]]) {
    const uint row = (gid / 64) * 2 + ((gid % 64) / 32);
    if (row >= n_rows) return;
    const uint nchunks = (k / 256) * 8;
    const float t = pre12_row_dot(w + (size_t)row * (k / 256) * 192,
                                  nchunks, lsid, x);
    if (lsid == 0) y[row] += t;
}

/* fused q/k/v gemv (q/k pre12 q4_k + v q6_k), pre layout for q/k. */
kernel void amg_gemv_qkv_pre(const device uint8_t *wq [[buffer(0)]],
                             const device uint8_t *wk [[buffer(1)]],
                             const device uint8_t *wv [[buffer(2)]],
                             const device float *x [[buffer(3)]],
                             device float *yq [[buffer(4)]],
                             device float *yk [[buffer(5)]],
                             device float *yv [[buffer(6)]],
                             constant uint32_t &k_len [[buffer(7)]],
                             constant uint32_t &rows_q [[buffer(8)]],
                             constant uint32_t &rows_k [[buffer(9)]],
                             constant uint32_t &rows_v [[buffer(10)]],
                             uint gid [[thread_position_in_grid]],
                             uint lane [[thread_position_in_threadgroup]],
                             uint lsid [[thread_index_in_simdgroup]]) {
    const uint g = (gid / 64) * 2 + ((gid % 64) / 32);
    if (g >= rows_q + rows_k + rows_v) return;
    const uint nchunks = (k_len / 256) * 8;
    if (g < rows_q) {
        const float t = pre12_row_dot(wq + (size_t)g * (k_len / 256) * 192,
                                      nchunks, lsid, x);
        if (lsid == 0) yq[g] = t;
    } else if (g < rows_q + rows_k) {
        const uint r = g - rows_q;
        const float t = pre12_row_dot(wk + (size_t)r * (k_len / 256) * 192,
                                      nchunks, lsid, x);
        if (lsid == 0) yk[r] = t;
    } else {
        const uint r = g - rows_q - rows_k;
        const float t = pre14_row_dot(wv + (size_t)r * (k_len / 256) * 256,
                                      (k_len / 256) * 4, lsid, x);
        if (lsid == 0) yv[r] = t;
    }
}

/* MoE gate/up + swiglu epilogue for the top-k experts, pre12 layout. */
kernel void amg_moe_gateup_q4k_pre(const device uint8_t *gw [[buffer(0)]],
                                   const device uint8_t *uw [[buffer(1)]],
                                   const device float *x [[buffer(2)]],
                                   const device int32_t *ids [[buffer(3)]],
                                   device float *yact [[buffer(4)]],
                                   constant uint32_t &k [[buffer(5)]],
                                   constant uint32_t &rows [[buffer(6)]],
                                   constant uint32_t &n_slots [[buffer(7)]],
                                   constant uint64_t &slice_stride [[buffer(8)]],
                                   constant uint32_t &rpg [[buffer(9)]],
                                   uint gid [[thread_position_in_grid]],
                                   uint lane [[thread_position_in_threadgroup]],
                                   uint lsid [[thread_index_in_simdgroup]]) {
    const uint g = (gid / (rpg * 32)) * rpg + ((gid % (rpg * 32)) / 32);
    if (g >= n_slots * rows) return;
    const uint slot = g / rows;
    const uint row = g % rows;
    const uint64_t expert = uint64_t(ids[slot]);
    const uint nb = k / 256;
    const uint nchunks = nb * 8;
    const size_t row_off = expert * slice_stride + (size_t)row * nb * 192;
    const device uint8_t *gnib = gw + row_off + (size_t)nb * 64;
    const device uint8_t *unib = uw + row_off + (size_t)nb * 64;
    float a0g = 0.0f, a1g = 0.0f, a0u = 0.0f, a1u = 0.0f;
    for (uint c = lsid; c < nchunks; c += 64) {
        {
            const float2 tg = pre12_chunk(gw + row_off, gnib, x, c);
            const float2 tu = pre12_chunk(uw + row_off, unib, x, c);
            a0g += tg.x + tg.y;
            a0u += tu.x + tu.y;
        }
        if (c + 32 < nchunks) {
            const float2 tg = pre12_chunk(gw + row_off, gnib, x, c + 32);
            const float2 tu = pre12_chunk(uw + row_off, unib, x, c + 32);
            a1g += tg.x + tg.y;
            a1u += tu.x + tu.y;
        }
    }
    const float tg = simd_sum(a0g + a1g);
    const float tu = simd_sum(a0u + a1u);
    if (lsid == 0) {
        yact[(size_t)slot * rows + row] = tu * (tg / (1.0f + exp(-tg)));
    }
}

/* MoE down gemv (q4_k experts, pre12 layout), per-slot x. */
kernel void amg_moe_down_q4k_pre(const device uint8_t *w [[buffer(0)]],
                                 const device float *x [[buffer(1)]],
                                 const device int32_t *ids [[buffer(2)]],
                                 device float *y [[buffer(3)]],
                                 constant uint32_t &k [[buffer(4)]],
                                 constant uint32_t &rows [[buffer(5)]],
                                 constant uint32_t &n_slots [[buffer(6)]],
                                 constant uint64_t &slice_stride [[buffer(7)]],
                                 uint gid [[thread_position_in_grid]],
                                 uint lane [[thread_position_in_threadgroup]],
                                 uint lsid [[thread_index_in_simdgroup]]) {
    const uint g = (gid / 64) * 2 + ((gid % 64) / 32);
    if (g >= n_slots * rows) return;
    const uint slot = g / rows;
    const uint row = g % rows;
    const uint64_t expert = uint64_t(ids[slot]);
    const uint nb = k / 256;
    const device float *xs = x + (size_t)slot * k;
    const size_t row_off = expert * slice_stride + (size_t)row * nb * 192;
    const float t = pre12_row_dot(w + row_off, nb * 8, lsid, xs);
    if (lsid == 0) y[(size_t)slot * rows + row] = t;
}

/* M-batched gemv (spec-decode verify) on the pre12 layout; per-lane M
 * accumulators, one x walk per chunk feeding all M. */
kernel void amg_gemm_q4_k_m_pre(const device uint8_t *w [[buffer(0)]],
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
    const uint nb = k / 256;
    const uint nchunks = nb * 8;
    const device uint8_t *rb = w + (size_t)row * nb * 192;
    const device uint8_t *nib = rb + (size_t)nb * 64;
    float acc[kGemmMaxM] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint c = lsid; c < nchunks; c += 32) {
        const uint b = c >> 3;
        const uint w8 = c & 7;
        const uint gg = w8 >> 1;
        const uint hlf = w8 & 1;
        const float4 scv = as_type<float4>(
            *reinterpret_cast<const device uint4 *>(rb + (size_t)b * 64 +
                                                     (size_t)gg * 16));
        const float d1 = scv.x, mm1 = scv.y, d2 = scv.z, mm2 = scv.w;
        const device uint4 *q4v = reinterpret_cast<const device uint4 *>(
            nib + (size_t)b * 128 + (size_t)w8 * 16);
        const uint4 q = q4v[0];
        const uint qgc[4] = {q.x, q.y, q.z, q.w};
        const uint xb = 256 * b + 64 * gg + 16 * hlf;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            float4 wlo, whi;
            nib4(qgc[j], d1, mm1, d2, mm2, wlo, whi);
            for (uint m = 0; m < m_count; ++m) {
                const device float4 *xl = reinterpret_cast<const device float4 *>(
                    x + (size_t)m * k + xb + j * 4);
                const device float4 *xh = xl + 8;
                acc[m] += dot(wlo, xl[0]) + dot(whi, xh[0]);
            }
        }
    }
    for (uint m = 0; m < m_count; ++m) {
        const float total = simd_sum(acc[m]);
        if (lsid == 0) y[(size_t)m * n_rows + row] = total;
    }
}




/* ---- P3.2 pre-decoded q6_k family -----------------------------------------
 * Per block [16 fp32 (d * int8 scale)][192B data groups (unchanged)],
 * stride nb*256. A chunk's (s1, s2, s3, s4) for group grp is ONE 16B
 * load at scale_base + (n_off + isi + {0,2,4,6})*4 -- contiguous because
 * the repack stores all 16 products in scale order. */


