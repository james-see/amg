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

/* ---- gemv (M=1): one thread per output row --------------------------- */

kernel void amg_gemv_q8_0(const device uint8_t *w [[buffer(0)]],
                           const device float *x [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant uint32_t &k [[buffer(3)]],
                           constant uint32_t &n_rows [[buffer(4)]],
                           uint row [[thread_position_in_grid]]) {
    if (row >= n_rows) return;
    const uint nblk = k / 32;
    const device uint8_t *b = w + (size_t)row * nblk * 34;
    float acc = 0.0f;
    for (uint blk = 0; blk < nblk; ++blk) {
        const device uint8_t *pb = b + (size_t)blk * 34;
        const float d = h2f(pb);
        const device int8_t *qs = (const device int8_t *)(pb + 2);
        const device float *xb = x + (size_t)blk * 32;
        for (uint l = 0; l < 32; ++l) acc += float(qs[l]) * d * xb[l];
    }
    y[row] = acc;
}

kernel void amg_gemv_q4_k(const device uint8_t *w [[buffer(0)]],
                          const device float *x [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant uint32_t &k [[buffer(3)]],
                          constant uint32_t &n_rows [[buffer(4)]],
                          uint row [[thread_position_in_grid]]) {
    if (row >= n_rows) return;
    const uint nblk = k / 256;
    const device uint8_t *b = w + (size_t)row * nblk * 144;
    float acc = 0.0f;
    uint8_t s0, m0, s1, m1;
    for (uint blk = 0; blk < nblk; ++blk) {
        const device uint8_t *pb = b + (size_t)blk * 144;
        const float d = h2f(pb);
        const float mn = h2f(pb + 2);
        const device uint8_t *sc = pb + 4;
        const device uint8_t *q = pb + 16;
        const device float *xb = x + (size_t)blk * 256;
        uint is = 0;
        for (uint g = 0; g < 4; ++g) {
            get_scale_min_k4(is + 0, sc, s0, m0);
            get_scale_min_k4(is + 1, sc, s1, m1);
            const float d1 = d * s0, mm1 = mn * m0;
            const float d2 = d * s1, mm2 = mn * m1;
            for (uint l = 0; l < 32; ++l)
                acc += (d1 * float(q[l] & 0xF) - mm1) * xb[g * 64 + l];
            for (uint l = 0; l < 32; ++l)
                acc += (d2 * float(q[l] >> 4) - mm2) * xb[g * 64 + 32 + l];
            q += 32;
            is += 2;
        }
    }
    y[row] = acc;
}

kernel void amg_gemv_q6_k(const device uint8_t *w [[buffer(0)]],
                          const device float *x [[buffer(1)]],
                          device float *y [[buffer(2)]],
                          constant uint32_t &k [[buffer(3)]],
                          constant uint32_t &n_rows [[buffer(4)]],
                          uint row [[thread_position_in_grid]]) {
    if (row >= n_rows) return;
    const uint nblk = k / 256;
    const device uint8_t *b = w + (size_t)row * nblk * 210;
    float acc = 0.0f;
    for (uint blk = 0; blk < nblk; ++blk) {
        const device uint8_t *pb = b + (size_t)blk * 210;
        const float d = h2f(pb + 208);
        const device uint8_t *ql = pb;
        const device uint8_t *qh = pb + 128;
        const device int8_t *sc = (const device int8_t *)(pb + 192);
        const device float *xb = x + (size_t)blk * 256;
        for (uint n = 0; n < 256; n += 128) {
            for (uint l = 0; l < 32; ++l) {
                const uint is = l / 16;
                const int q1 = int(ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
                const int q2 = int(ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
                const int q3 = int(ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                const int q4 = int(ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
                acc += d * float(sc[is + 0]) * float(q1 - 32) * xb[n + l];
                acc += d * float(sc[is + 2]) * float(q2 - 32) * xb[n + l + 32];
                acc += d * float(sc[is + 4]) * float(q3 - 32) * xb[n + l + 64];
                acc += d * float(sc[is + 6]) * float(q4 - 32) * xb[n + l + 96];
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    y[row] = acc;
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

/* ---- P1.4: residual add, batched rmsnorm, GQA attention ---------------- */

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
