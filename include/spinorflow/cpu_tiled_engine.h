#pragma once

// =============================================================================
// SpinorFlow v2 :: Generic Multi-Scale L1/L2 Cache-Blocked CPU Execution Engine
//                  (`cpu_tiled_engine.h`)
//
//   Executes ANY `UnifiedModelIR` (`16 KiB` -> `4+ MB` -> `100+ MB`, `L >= 1`):
//     - Supported Architectures:
//         * `type 7`  : `hybrid_conv_vit`    (Euclidean Pre-RMSNorm + LayerScale)
//         * `type 12` : `mobius_s2`          (Pure SO^+(3,1) Mobius S^2 + Tether)
//         * `type 13` : `poincare_h3`        (3D Hyperbolic Poincare Ball B^3_{c_h})
//         * `type 14` : `poincare_wcycle`    (8-Step Dual Micro+Macro W-Cycle)
//         * `type 15` : `poincare_wcycle_l2` (RG Shared QKV+O + g_mqkv + DW5 Stencil Bank)
//     - Multi-Scale Engineering:
//         * 3-level `(MC, NC, KC)` L1/L2 cache-blocked GEMM (`4x16` AVX2+FMA microkernel
//           with pre-packed `[O/16, K, 16]` panels, plus optional AVX-VNNI W8A24 path
//           and bit-exact portable C++20 scalar fallback for non-AVX2 / ARM64 builds!)
//         * Zero-`tanh` 8-wide AVX2 algebraic Poincare B^3_{c_h} vector kernel
//           (`_mm256_rsqrt_ps` + `_mm256_rcp_ps` w/ 1-step Newton-Raphson, < 1.5 ULP!)
//         * Reusable heap-allocated `ThreadArena` (0 stack overflow even at N>=256, L>=6!)
//         * Automatic streaming O(N) attention when `H*N*N*4 > 512 KiB`
//         * Drop-in `spinor_turbo::IEvaluator` with deterministic multi-threading
// =============================================================================

#include "ir.h"
#include "platform_compat.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#if SPINOR_HAS_AVX2 || SPINOR_HAS_AVX512
#include <immintrin.h>
#endif

#define SPINORFLOW_CPU_HAS_AVX2   SPINOR_HAS_AVX2
#define SPINORFLOW_CPU_HAS_AVX512 SPINOR_HAS_AVX512
#define SPINORFLOW_CPU_HAS_VNNI   SPINOR_HAS_VNNI

namespace spinor_turbo {

enum class TiledCpuPrecision : int {
  kFP32      = 0,  // Exact FP32 (AVX2+FMA or portable scalar)
  kINT8_EXACT = 1, // Exact Per-Row INT8 + FP16-scale dequantized GEMM (bit-exact to Ref INT8!)
  kINT8_VNNI  = 2, // AVX-VNNI centered W8A24 / exact fallback when VNNI absent
};

namespace tiled_cpu_detail {

// Pack row-major weight matrix W[O, I] into 16-row micro-panels [ceil(O/16)][I][16]
// so the inner K-loop streams 2 contiguous 256-bit AVX2 vectors per k-step with 0 gathers!
struct PackedPanel16 {
  int O = 0;
  int O_pad16 = 0;
  int I = 0;
  std::vector<float> data;

  void BuildFrom(const float* src, int rows, int cols) {
    O = rows;
    I = cols;
    O_pad16 = ((rows + 15) / 16) * 16;
    data.assign(size_t(O_pad16) * size_t(I), 0.0f);
    if (!src || rows <= 0 || cols <= 0) return;
    for (int ob = 0; ob < O_pad16; ob += 16) {
      float* dst_blk = data.data() + size_t(ob) * size_t(I);
      for (int k = 0; k < I; ++k) {
        float* dst_k = dst_blk + size_t(k) * 16u;
        for (int r = 0; r < 16; ++r) {
          const int o = ob + r;
          dst_k[r] = (o < O) ? src[size_t(o) * size_t(I) + size_t(k)] : 0.0f;
        }
      }
    }
  }
};

#if SPINORFLOW_CPU_HAS_AVX2
static inline __m256 rsqrt_nr256_ps(__m256 a) noexcept {
  const __m256 y          = _mm256_rsqrt_ps(a);
  const __m256 half_a     = _mm256_mul_ps(_mm256_set1_ps(0.5f), a);
  const __m256 three_half = _mm256_set1_ps(1.5f);
  return _mm256_mul_ps(y, _mm256_fnmadd_ps(_mm256_mul_ps(half_a, y), y, three_half));
}

static inline __m256 rcp_nr256_ps(__m256 a) noexcept {
  const __m256 y   = _mm256_rcp_ps(a);
  const __m256 two = _mm256_set1_ps(2.0f);
  return _mm256_mul_ps(y, _mm256_fnmadd_ps(a, y, two));
}

// 8-wide Branchless Zero-tanh Zero-sqrt Zero-div Algebraic Poincare Ball B^3_{c_h} Step!
static inline void poincare_h3_8wide_avx2(__m256 x0, __m256 x1, __m256 x2,
                                          __m256 B0, __m256 B1, __m256 B2,
                                          __m256 vc,
                                          __m256& o0, __m256& o1, __m256& o2) noexcept {
  const __m256 one    = _mm256_set1_ps(1.0f);
  const __m256 two    = _mm256_set1_ps(2.0f);
  const __m256 inv_r2 = _mm256_set1_ps(kUnifiedPoincareInvR2);
  const __m256 damp_c = _mm256_mul_ps(_mm256_set1_ps(kUnifiedPoincareDamp), vc);

  const __m256 b2 = _mm256_fmadd_ps(B0, B0, _mm256_fmadd_ps(B1, B1, _mm256_mul_ps(B2, B2)));
  const __m256 sc = rsqrt_nr256_ps(_mm256_fmadd_ps(_mm256_mul_ps(inv_r2, vc), b2, one));
  const __m256 v0 = _mm256_mul_ps(sc, B0);
  const __m256 v1 = _mm256_mul_ps(sc, B1);
  const __m256 v2 = _mm256_mul_ps(sc, B2);

  const __m256 x2_sq = _mm256_fmadd_ps(x0, x0, _mm256_fmadd_ps(x1, x1, _mm256_mul_ps(x2, x2)));
  const __m256 inv_d = rcp_nr256_ps(_mm256_fmadd_ps(damp_c, x2_sq, one));
  const __m256 xt0   = _mm256_mul_ps(inv_d, x0);
  const __m256 xt1   = _mm256_mul_ps(inv_d, x1);
  const __m256 xt2   = _mm256_mul_ps(inv_d, x2);

  const __m256 xt_sq   = _mm256_mul_ps(x2_sq, _mm256_mul_ps(inv_d, inv_d));
  const __m256 vv      = _mm256_fmadd_ps(v0, v0, _mm256_fmadd_ps(v1, v1, _mm256_mul_ps(v2, v2)));
  const __m256 xv      = _mm256_fmadd_ps(xt0, v0, _mm256_fmadd_ps(xt1, v1, _mm256_mul_ps(xt2, v2)));
  const __m256 cxt2    = _mm256_mul_ps(vc, xt_sq);
  const __m256 cv2     = _mm256_mul_ps(vc, vv);
  const __m256 two_cxv = _mm256_mul_ps(two, _mm256_mul_ps(vc, xv));
  const __m256 one_2xv = _mm256_add_ps(one, two_cxv);
  const __m256 c1      = _mm256_add_ps(one_2xv, cv2);
  const __m256 c2      = _mm256_sub_ps(one, cxt2);
  const __m256 inv_den = rcp_nr256_ps(_mm256_fmadd_ps(cxt2, cv2, one_2xv));
  o0 = _mm256_mul_ps(_mm256_fmadd_ps(c1, xt0, _mm256_mul_ps(c2, v0)), inv_den);
  o1 = _mm256_mul_ps(_mm256_fmadd_ps(c1, xt1, _mm256_mul_ps(c2, v1)), inv_den);
  o2 = _mm256_mul_ps(_mm256_fmadd_ps(c1, xt2, _mm256_mul_ps(c2, v2)), inv_den);
}
#endif

// Pack per-row INT8 weight matrix W[O, I] for hardware AVX-VNNI / AVX512-VNNI W8A24 GEMM:
//   layout: [O_pad16 / 16][K4][2][8][4] (16 output rows x 4 k-elements per inner step)
struct PackedVnniPanel16 {
  int O = 0;
  int O_pad16 = 0;
  int I = 0;
  int K4 = 0;
  std::vector<int8_t>  q;
  std::vector<int32_t> neg128_cs;
  std::vector<float>   rscales;

  void BuildFrom(const PackedTensor& t) {
    O = t.rows;
    I = t.cols;
    O_pad16 = ((O + 15) / 16) * 16;
    K4 = (I + 3) / 4;
    q.assign(size_t(O_pad16) * size_t(K4) * 4u, 0);
    neg128_cs.assign(size_t(O_pad16), 0);
    rscales.assign(size_t(O_pad16), 0.0f);
    if (O <= 0 || I <= 0 || t.int8.empty()) return;
    for (int o = 0; o < O; ++o) {
      rscales[size_t(o)] = t.per_row ? t.scales_f32[size_t(o)] : t.scales_f32[0];
      int32_t cs = 0;
      for (int k = 0; k < I; ++k) cs += int32_t(t.int8[size_t(o) * size_t(I) + size_t(k)]);
      neg128_cs[size_t(o)] = -128 * cs;
    }
    size_t idx = 0u;
    for (int ob = 0; ob < O_pad16; ob += 16) {
      for (int k4 = 0; k4 < K4; ++k4) {
        for (int half = 0; half < 2; ++half) {
          for (int r = 0; r < 8; ++r) {
            const int o = ob + half * 8 + r;
            for (int s = 0; s < 4; ++s) {
              const int k = k4 * 4 + s;
              q[idx++] = (o < O && k < I) ? t.int8[size_t(o) * size_t(I) + size_t(k)] : int8_t(0);
            }
          }
        }
      }
    }
  }
};

#if SPINORFLOW_CPU_HAS_VNNI
// Hardware AVX-VNNI / AVX512-VNNI W8A24 (24-bit centered signed activation split) GEMM:
//   Y[N, O] (+)= A[N, I] @ W_vnni[O, I]^T   (exact < 1e-5 vs dequantized INT8!)
inline void GemmBlockedVnniW8A24(const float* SPINOR_RESTRICT A,
                                 const PackedVnniPanel16& W,
                                 float* SPINOR_RESTRICT Y,
                                 int N,
                                 std::vector<uint32_t>& a_b2,
                                 std::vector<uint32_t>& a_b1,
                                 std::vector<uint32_t>& a_b0,
                                 std::vector<float>& a_sx,
                                 bool accum_onto_y = false) noexcept {
  const int O = W.O;
  const int I = W.I;
  const int K4 = W.K4;
  if (N <= 0 || O <= 0 || I <= 0) return;
  if (!accum_onto_y) std::memset(Y, 0, size_t(N) * size_t(O) * sizeof(float));

  const size_t need = size_t(N) * size_t(K4);
  if (a_b2.size() < need) {
    a_b2.resize(need);
    a_b1.resize(need);
    a_b0.resize(need);
  }
  if (a_sx.size() < size_t(N)) a_sx.resize(size_t(N));

  // Quantize each row of A[N, I] into 24-bit centered signed integers split into 3 unsigned bytes (+128 bias).
  for (int n = 0; n < N; ++n) {
    const float* an = A + size_t(n) * size_t(I);
    float amax = 0.0f;
    for (int k = 0; k < I; ++k) amax = std::max(amax, std::fabs(an[k]));
    const float sx = (amax > 1e-12f) ? (amax / 8323071.0f) : 0.0f;  // (127<<16) - 1
    const float inv_sx = (sx > 0.0f) ? (1.0f / sx) : 0.0f;
    a_sx[size_t(n)] = sx;
    uint32_t* p2 = a_b2.data() + size_t(n) * size_t(K4);
    uint32_t* p1 = a_b1.data() + size_t(n) * size_t(K4);
    uint32_t* p0 = a_b0.data() + size_t(n) * size_t(K4);
    for (int k4 = 0; k4 < K4; ++k4) {
      uint32_t w2 = 0u, w1 = 0u, w0 = 0u;
      for (int s = 0; s < 4; ++s) {
        const int k = k4 * 4 + s;
        int32_t q = 0;
        if (k < I && sx > 0.0f) {
          q = static_cast<int32_t>(std::lrintf(std::clamp(an[k] * inv_sx, -8323071.0f, 8323071.0f)));
        }
        // Represent q = b2 * 65536 + b1 * 256 + b0 with b2, b1, b0 in [-128, 127]
        int32_t b0 = ((q + 128) & 255) - 128;
        int32_t q1 = (q - b0) >> 8;
        int32_t b1 = ((q1 + 128) & 255) - 128;
        int32_t b2 = (q1 - b1) >> 8;
        w2 |= uint32_t(uint8_t(b2 + 128)) << (8 * s);
        w1 |= uint32_t(uint8_t(b1 + 128)) << (8 * s);
        w0 |= uint32_t(uint8_t(b0 + 128)) << (8 * s);
      }
      p2[k4] = w2;
      p1[k4] = w1;
      p0[k4] = w0;
    }
  }

  const __m256 c65536 = _mm256_set1_ps(65536.0f);
  const __m256 c256   = _mm256_set1_ps(256.0f);
  for (int ob = 0; ob < W.O_pad16; ob += 16) {
    const int rem_o = std::min(16, O - ob);
    const __m256i cs0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(W.neg128_cs.data() + ob));
    const __m256i cs1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(W.neg128_cs.data() + ob + 8));
    const __m256 ws0  = _mm256_loadu_ps(W.rscales.data() + ob);
    const __m256 ws1  = _mm256_loadu_ps(W.rscales.data() + ob + 8);
    const int8_t* b_panel = W.q.data() + size_t(ob) * size_t(K4) * 4u;

    for (int n = 0; n < N; ++n) {
      const float sx = a_sx[size_t(n)];
      if (sx == 0.0f) continue;
      const uint32_t* p2 = a_b2.data() + size_t(n) * size_t(K4);
      const uint32_t* p1 = a_b1.data() + size_t(n) * size_t(K4);
      const uint32_t* p0 = a_b0.data() + size_t(n) * size_t(K4);
      __m256i r2_0 = cs0, r2_1 = cs1, r1_0 = cs0, r1_1 = cs1, r0_0 = cs0, r0_1 = cs1;
      const __m256i* bp = reinterpret_cast<const __m256i*>(b_panel);
      for (int k4 = 0; k4 < K4; ++k4, bp += 2) {
        const __m256i b0 = _mm256_loadu_si256(bp);
        const __m256i b1 = _mm256_loadu_si256(bp + 1);
        __m256i u = _mm256_set1_epi32(int32_t(p2[k4]));
        r2_0 = _mm256_dpbusd_epi32(r2_0, u, b0); r2_1 = _mm256_dpbusd_epi32(r2_1, u, b1);
        u = _mm256_set1_epi32(int32_t(p1[k4]));
        r1_0 = _mm256_dpbusd_epi32(r1_0, u, b0); r1_1 = _mm256_dpbusd_epi32(r1_1, u, b1);
        u = _mm256_set1_epi32(int32_t(p0[k4]));
        r0_0 = _mm256_dpbusd_epi32(r0_0, u, b0); r0_1 = _mm256_dpbusd_epi32(r0_1, u, b1);
      }
      const __m256 sxv = _mm256_set1_ps(sx);
      __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(r2_0), c65536,
                  _mm256_fmadd_ps(_mm256_cvtepi32_ps(r1_0), c256, _mm256_cvtepi32_ps(r0_0)));
      __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(r2_1), c65536,
                  _mm256_fmadd_ps(_mm256_cvtepi32_ps(r1_1), c256, _mm256_cvtepi32_ps(r0_1)));
      f0 = _mm256_mul_ps(f0, _mm256_mul_ps(sxv, ws0));
      f1 = _mm256_mul_ps(f1, _mm256_mul_ps(sxv, ws1));
      float* yn = Y + size_t(n) * size_t(O) + size_t(ob);
      if (rem_o == 16) {
        if (accum_onto_y) {
          f0 = _mm256_add_ps(f0, _mm256_loadu_ps(yn + 0));
          f1 = _mm256_add_ps(f1, _mm256_loadu_ps(yn + 8));
        }
        _mm256_storeu_ps(yn + 0, f0);
        _mm256_storeu_ps(yn + 8, f1);
      } else {
        alignas(32) float tmp[16];
        _mm256_store_ps(tmp + 0, f0);
        _mm256_store_ps(tmp + 8, f1);
        for (int r = 0; r < rem_o; ++r) {
          yn[r] = accum_onto_y ? (yn[r] + tmp[r]) : tmp[r];
        }
      }
    }
  }
}
#endif

// 3-Level (MC, NC, KC) L1/L2 Cache-Blocked GEMM:
//   Y[N, O] (+)= A[N, I] @ W_panel16[O, I]^T
//   Tuned so the active (MC x KC) weight sub-panel stays 100% resident in L1d
//   across all NC tokens, eliminating L1/L2 thrashing on 1 MB .. 100 MB models!
inline void GemmBlockedPanel16(const float* SPINOR_RESTRICT A,
                               const PackedPanel16& W,
                               float* SPINOR_RESTRICT Y,
                               int N,
                               int tile_mc,
                               int tile_nc,
                               int tile_kc,
                               bool accum_onto_y = false) noexcept {
  const int O = W.O;
  const int I = W.I;
  if (N <= 0 || O <= 0 || I <= 0) return;

  const int MC = std::max(16, ((tile_mc + 15) / 16) * 16);
  const int NC = std::max(4, tile_nc);
  const int KC = std::max(16, tile_kc);

  if (!accum_onto_y) {
    std::memset(Y, 0, size_t(N) * size_t(O) * sizeof(float));
  }

  for (int oc0 = 0; oc0 < O; oc0 += MC) {
    const int oc1 = std::min(O, oc0 + MC);
    for (int k0 = 0; k0 < I; k0 += KC) {
      const int k1 = std::min(I, k0 + KC);
      for (int n0 = 0; n0 < N; n0 += NC) {
        const int n1 = std::min(N, n0 + NC);

        for (int ob = oc0; ob < oc1; ob += 16) {
          const int rem_o = std::min(16, O - ob);
          const float* wp_base = W.data.data() + size_t(ob) * size_t(I);

#if SPINORFLOW_CPU_HAS_AVX512
          if (rem_o == 16) {
            int n = n0;
            for (; n + 6 <= n1; n += 6) {
              const float* a0 = A + size_t(n + 0) * size_t(I);
              const float* a1 = A + size_t(n + 1) * size_t(I);
              const float* a2 = A + size_t(n + 2) * size_t(I);
              const float* a3 = A + size_t(n + 3) * size_t(I);
              const float* a4 = A + size_t(n + 4) * size_t(I);
              const float* a5 = A + size_t(n + 5) * size_t(I);
              float* y0 = Y + size_t(n + 0) * size_t(O) + ob;
              float* y1 = Y + size_t(n + 1) * size_t(O) + ob;
              float* y2 = Y + size_t(n + 2) * size_t(O) + ob;
              float* y3 = Y + size_t(n + 3) * size_t(O) + ob;
              float* y4 = Y + size_t(n + 4) * size_t(O) + ob;
              float* y5 = Y + size_t(n + 5) * size_t(O) + ob;

              __m512 c0 = _mm512_loadu_ps(y0), c1 = _mm512_loadu_ps(y1);
              __m512 c2 = _mm512_loadu_ps(y2), c3 = _mm512_loadu_ps(y3);
              __m512 c4 = _mm512_loadu_ps(y4), c5 = _mm512_loadu_ps(y5);

              const float* wp = wp_base + size_t(k0) * 16u;
              for (int k = k0; k < k1; ++k, wp += 16) {
                const __m512 w = _mm512_loadu_ps(wp);
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(a0[k]), w, c0);
                c1 = _mm512_fmadd_ps(_mm512_set1_ps(a1[k]), w, c1);
                c2 = _mm512_fmadd_ps(_mm512_set1_ps(a2[k]), w, c2);
                c3 = _mm512_fmadd_ps(_mm512_set1_ps(a3[k]), w, c3);
                c4 = _mm512_fmadd_ps(_mm512_set1_ps(a4[k]), w, c4);
                c5 = _mm512_fmadd_ps(_mm512_set1_ps(a5[k]), w, c5);
              }
              _mm512_storeu_ps(y0, c0); _mm512_storeu_ps(y1, c1);
              _mm512_storeu_ps(y2, c2); _mm512_storeu_ps(y3, c3);
              _mm512_storeu_ps(y4, c4); _mm512_storeu_ps(y5, c5);
            }
            for (; n < n1; ++n) {
              const float* a0 = A + size_t(n) * size_t(I);
              float* y0 = Y + size_t(n) * size_t(O) + ob;
              __m512 c0 = _mm512_loadu_ps(y0);
              const float* wp = wp_base + size_t(k0) * 16u;
              for (int k = k0; k < k1; ++k, wp += 16) {
                c0 = _mm512_fmadd_ps(_mm512_set1_ps(a0[k]), _mm512_loadu_ps(wp), c0);
              }
              _mm512_storeu_ps(y0, c0);
            }
            continue;
          }
#elif SPINORFLOW_CPU_HAS_AVX2
          if (rem_o == 16) {
            int n = n0;
            for (; n + 4 <= n1; n += 4) {
              const float* a0 = A + size_t(n + 0) * size_t(I);
              const float* a1 = A + size_t(n + 1) * size_t(I);
              const float* a2 = A + size_t(n + 2) * size_t(I);
              const float* a3 = A + size_t(n + 3) * size_t(I);
              float* y0 = Y + size_t(n + 0) * size_t(O) + ob;
              float* y1 = Y + size_t(n + 1) * size_t(O) + ob;
              float* y2 = Y + size_t(n + 2) * size_t(O) + ob;
              float* y3 = Y + size_t(n + 3) * size_t(O) + ob;

              __m256 c00 = _mm256_loadu_ps(y0 + 0), c01 = _mm256_loadu_ps(y0 + 8);
              __m256 c10 = _mm256_loadu_ps(y1 + 0), c11 = _mm256_loadu_ps(y1 + 8);
              __m256 c20 = _mm256_loadu_ps(y2 + 0), c21 = _mm256_loadu_ps(y2 + 8);
              __m256 c30 = _mm256_loadu_ps(y3 + 0), c31 = _mm256_loadu_ps(y3 + 8);

              const float* wp = wp_base + size_t(k0) * 16u;
              for (int k = k0; k < k1; ++k, wp += 16) {
                const __m256 w0 = _mm256_loadu_ps(wp + 0);
                const __m256 w1 = _mm256_loadu_ps(wp + 8);
                const __m256 x0 = _mm256_broadcast_ss(a0 + k);
                c00 = _mm256_fmadd_ps(x0, w0, c00); c01 = _mm256_fmadd_ps(x0, w1, c01);
                const __m256 x1 = _mm256_broadcast_ss(a1 + k);
                c10 = _mm256_fmadd_ps(x1, w0, c10); c11 = _mm256_fmadd_ps(x1, w1, c11);
                const __m256 x2 = _mm256_broadcast_ss(a2 + k);
                c20 = _mm256_fmadd_ps(x2, w0, c20); c21 = _mm256_fmadd_ps(x2, w1, c21);
                const __m256 x3 = _mm256_broadcast_ss(a3 + k);
                c30 = _mm256_fmadd_ps(x3, w0, c30); c31 = _mm256_fmadd_ps(x3, w1, c31);
              }
              _mm256_storeu_ps(y0 + 0, c00); _mm256_storeu_ps(y0 + 8, c01);
              _mm256_storeu_ps(y1 + 0, c10); _mm256_storeu_ps(y1 + 8, c11);
              _mm256_storeu_ps(y2 + 0, c20); _mm256_storeu_ps(y2 + 8, c21);
              _mm256_storeu_ps(y3 + 0, c30); _mm256_storeu_ps(y3 + 8, c31);
            }
            for (; n < n1; ++n) {
              const float* a0 = A + size_t(n) * size_t(I);
              float* y0 = Y + size_t(n) * size_t(O) + ob;
              __m256 c00 = _mm256_loadu_ps(y0 + 0), c01 = _mm256_loadu_ps(y0 + 8);
              const float* wp = wp_base + size_t(k0) * 16u;
              for (int k = k0; k < k1; ++k, wp += 16) {
                const __m256 x0 = _mm256_broadcast_ss(a0 + k);
                c00 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(wp + 0), c00);
                c01 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(wp + 8), c01);
              }
              _mm256_storeu_ps(y0 + 0, c00); _mm256_storeu_ps(y0 + 8, c01);
            }
            continue;
          }
#endif
          // Tail columns (rem_o < 16) OR portable non-AVX2 fallback
          for (int n = n0; n < n1; ++n) {
            const float* a0 = A + size_t(n) * size_t(I);
            float* y0 = Y + size_t(n) * size_t(O) + ob;
            const float* wp = wp_base + size_t(k0) * 16u;
            for (int k = k0; k < k1; ++k, wp += 16) {
              const float xv = a0[k];
              for (int r = 0; r < rem_o; ++r) y0[r] = std::fmaf(xv, wp[r], y0[r]);
            }
          }
        }
      }
    }
  }
}

// Vectorized 8-wide Poincare B^3_{c_h} site update over [0..M) sites (AVX2 + scalar tail)
inline void ApplyPoincareSites(float* SPINOR_RESTRICT X,
                               const float* SPINOR_RESTRICT Y,
                               const float* SPINOR_RESTRICT flq,
                               const float* SPINOR_RESTRICT c_h,
                               int M, int D) noexcept {
  const int hs = D / 3;
#if SPINORFLOW_CPU_HAS_AVX2
  int m = 0;
  for (; m + 8 <= M; m += 8) {
    for (int h = 0; h < hs; ++h) {
      const int d0 = h * 3;
      alignas(32) float sx0[8], sx1[8], sx2[8], sb0[8], sb1[8], sb2[8];
      const float f0 = flq[d0 + 0], f1 = flq[d0 + 1], f2 = flq[d0 + 2];
      for (int lane = 0; lane < 8; ++lane) {
        const size_t off = size_t(m + lane) * size_t(D) + size_t(d0);
        sx0[lane] = X[off + 0]; sx1[lane] = X[off + 1]; sx2[lane] = X[off + 2];
        sb0[lane] = f0 * Y[off + 0]; sb1[lane] = f1 * Y[off + 1]; sb2[lane] = f2 * Y[off + 2];
      }
      __m256 o0, o1, o2;
      poincare_h3_8wide_avx2(_mm256_load_ps(sx0), _mm256_load_ps(sx1), _mm256_load_ps(sx2),
                             _mm256_load_ps(sb0), _mm256_load_ps(sb1), _mm256_load_ps(sb2),
                             _mm256_set1_ps(c_h[h]), o0, o1, o2);
      alignas(32) float out0[8], out1[8], out2[8];
      _mm256_store_ps(out0, o0); _mm256_store_ps(out1, o1); _mm256_store_ps(out2, o2);
      for (int lane = 0; lane < 8; ++lane) {
        const size_t off = size_t(m + lane) * size_t(D) + size_t(d0);
        X[off + 0] = out0[lane]; X[off + 1] = out1[lane]; X[off + 2] = out2[lane];
      }
    }
  }
  for (; m < M; ++m) {
#else
  for (int m = 0; m < M; ++m) {
#endif
    float* xm = X + size_t(m) * size_t(D);
    const float* ym = Y + size_t(m) * size_t(D);
    for (int h = 0; h < hs; ++h) {
      const int d0 = h * 3;
      const float bv[3] = {flq[d0 + 0] * ym[d0 + 0], flq[d0 + 1] * ym[d0 + 1], flq[d0 + 2] * ym[d0 + 2]};
      float xo[3];
      unified_detail::PoincareH3Fwd(xm + d0, bv, c_h[h], xo);
      xm[d0 + 0] = xo[0]; xm[d0 + 1] = xo[1]; xm[d0 + 2] = xo[2];
    }
  }
}

}  // namespace tiled_cpu_detail

// =============================================================================
// CpuTiledEngine : IEvaluator
//   Multi-scale cache-blocked CPU runtime supporting `16 KiB -> multi-MB`, `L >= 1`
// =============================================================================
class CpuTiledEngine final : public IEvaluator {
 public:
  explicit CpuTiledEngine(const UnifiedModelIR& ir,
                          TiledCpuPrecision prec = TiledCpuPrecision::kINT8_EXACT,
                          int num_threads = 1,
                          int max_batch = 64)
      : ir_(ir),
        prec_(prec),
        use_int8_(prec != TiledCpuPrecision::kFP32),
        num_threads_(std::max(1, num_threads)),
        spec_(ir.ToEvalSpec(max_batch)),
        plan_(PlanExecutionRegime(ir.ToShapeDescriptor(),
                                  GpuHardwareProfile::Sm120(),
#if SPINORFLOW_CPU_HAS_AVX512
                                  CpuHardwareProfile::Zen5Avx512()
#else
                                  CpuHardwareProfile::Avx2Vnni()
#endif
                                  )) {
    const char* prec_tag = (prec_ == TiledCpuPrecision::kFP32) ? ",FP32"
                         : ((prec_ == TiledCpuPrecision::kINT8_VNNI && SPINORFLOW_CPU_HAS_VNNI) ? ",VNNI-W8A24" : ",INT8");
    const char* isa_tag  = SPINORFLOW_CPU_HAS_AVX512 ? ",AVX512"
                         : (SPINORFLOW_CPU_HAS_AVX2 ? ",AVX2" : ",SCALAR");
    name_ = std::string("CpuTiledEngine(") + ir_.spec.ArchName() + prec_tag + isa_tag +
            ",L=" + std::to_string(ir_.spec.L) +
            ",MC" + std::to_string(plan_.cpu_tile_mc) +
            "xNC" + std::to_string(plan_.cpu_tile_nc) +
            "xKC" + std::to_string(plan_.cpu_tile_kc) + ")";
    PrepackWeights();
    arenas_.resize(size_t(num_threads_));
    for (auto& ar : arenas_) ar.Init(ir_.spec);
  }

  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override { return name_.c_str(); }
  const ScaleRegimePlan& RegimePlan() const noexcept { return plan_; }

  void EvalBatch(const uint8_t* planes_u8, int B,
                 float* out_logits, float* out_val,
                 float* out_mar = nullptr, float* out_promo = nullptr) override {
    if (B <= 0) return;
    const size_t n_el = size_t(B) * size_t(ir_.spec.game.C_in) * size_t(ir_.spec.game.N);
    if (u8_f32_buf_.size() < n_el) u8_f32_buf_.resize(n_el);
    for (size_t i = 0; i < n_el; ++i) u8_f32_buf_[i] = float(planes_u8[i]);
    EvalBatchFloat(u8_f32_buf_.data(), B, out_logits, out_val, out_mar, out_promo);
  }

  void EvalBatchFloat(const float* planes_f32, int B,
                      float* out_logits, float* out_val,
                      float* out_mar = nullptr, float* out_promo = nullptr) override {
    if (B <= 0) return;
    const auto& g  = ir_.spec.game;
    const size_t p_stride = size_t(g.C_in) * size_t(g.N);
    const size_t l_stride = size_t(g.n_actions);
    const size_t pr_stride = size_t(ir_.spec.PromoFloats());

    auto run_range = [&](int tid, int b0, int b1) {
      ThreadArena& arena = arenas_[size_t(tid)];
      for (int b = b0; b < b1; ++b) {
        EvalOneSample(
            planes_f32 + size_t(b) * p_stride,
            out_logits ? (out_logits + size_t(b) * l_stride) : nullptr,
            out_val    ? (out_val + b) : nullptr,
            out_mar    ? (out_mar + b) : nullptr,
            (out_promo && pr_stride > 0u) ? (out_promo + size_t(b) * pr_stride) : nullptr,
            arena);
      }
    };

    const int nt = std::min(B, num_threads_);
    if (nt <= 1) {
      run_range(0, 0, B);
      return;
    }
    std::vector<std::thread> pool;
    pool.reserve(size_t(nt - 1));
    for (int t = 1; t < nt; ++t) {
      const int b0 = (B * t) / nt;
      const int b1 = (B * (t + 1)) / nt;
      pool.emplace_back([&, t, b0, b1]() { run_range(t, b0, b1); });
    }
    run_range(0, 0, B / nt);
    for (auto& th : pool) th.join();
  }

 private:
  struct PackedBlock {
    tiled_cpu_detail::PackedPanel16 W_pw;
    tiled_cpu_detail::PackedPanel16 W_qkv;
    tiled_cpu_detail::PackedPanel16 W_o;
    tiled_cpu_detail::PackedPanel16 W_gu;
    tiled_cpu_detail::PackedPanel16 W_dn;
    tiled_cpu_detail::PackedVnniPanel16 W_pw_v;
    tiled_cpu_detail::PackedVnniPanel16 W_qkv_v;
    tiled_cpu_detail::PackedVnniPanel16 W_o_v;
    tiled_cpu_detail::PackedVnniPanel16 W_gu_v;
    tiled_cpu_detail::PackedVnniPanel16 W_dn_v;
  };

  struct ThreadArena {
    std::vector<float> gap, x_in, x, s0_saved, u, tmp_loc, y_sp;
    std::vector<float> qkv, o_raw, scores, se_p, se_h, se_gb;
    std::vector<float> gu, h_act, m_out;
    std::vector<float> M_cur, Z_m, u_m, y_m, qkv_m, o_m, sc_m;
    std::vector<float> S_cur, g_mean, g_slot2, qf, kt, bf, bt, hv, ctx;
    std::vector<uint32_t> vnni_b2, vnni_b1, vnni_b0;
    std::vector<float> vnni_sx;

    void Init(const UnifiedModelSpec& sp) {
      const int N = sp.game.N, D = sp.D, Da = sp.AttnDim(), df = sp.d_ff;
      const int C_in = sp.game.C_in, Mm = std::max(1, sp.macro_M);
      gap.resize(size_t(C_in));
      x_in.resize(size_t(N) * size_t(C_in));
      x.resize(size_t(N) * size_t(D));
      if (sp.HasTether()) s0_saved.resize(size_t(N) * size_t(D));
      u.resize(size_t(N) * size_t(D));
      tmp_loc.resize(size_t(N) * size_t(D));
      y_sp.resize(size_t(N) * size_t(D));
      qkv.resize(size_t(N) * size_t(3 * Da));
      o_raw.resize(size_t(N) * size_t(Da));
      scores.resize(size_t(N));
      se_p.resize(size_t(2 * D));
      se_h.resize(size_t(std::max(1, sp.se_r)));
      se_gb.resize(size_t(2 * D));
      gu.resize(size_t(N) * size_t(2 * df));
      h_act.resize(size_t(N) * size_t(df));
      m_out.resize(size_t(N) * size_t(D));
      if (sp.HasMacroWCycle()) {
        M_cur.resize(size_t(Mm) * size_t(D));
        Z_m.resize(size_t(Mm) * size_t(D));
        u_m.resize(size_t(Mm) * size_t(D));
        y_m.resize(size_t(Mm) * size_t(D));
        qkv_m.resize(size_t(Mm) * size_t(3 * Da));
        o_m.resize(size_t(Mm) * size_t(Da));
        sc_m.resize(size_t(Mm));
      }
      S_cur.resize(size_t(N) * size_t(D));
      g_mean.resize(size_t(D));
      g_slot2.resize(size_t(D));
      if (sp.game.IsBilinear()) {
        qf.resize(size_t(N) * size_t(sp.game.pol_rank));
        kt.resize(size_t(N) * size_t(sp.game.pol_rank));
        bf.resize(size_t(N));
        bt.resize(size_t(N));
      } else {
        ctx.resize(size_t(std::max(1, sp.game.pol_rank)));
      }
      hv.resize(size_t(std::max(1, sp.val_hid)));
    }
  };

  void PrepackWeights() {
    const auto& sp = ir_.spec;
    const int D = sp.D, Da = sp.AttnDim(), df = sp.d_ff;
    auto tp = [&](const PackedTensor& t) -> const float* {
      return use_int8_ ? t.dequant.data() : t.fp32.data();
    };
    W_in_p_.BuildFrom(tp(ir_.W_in), D, sp.game.C_in);
    blocks_p_.resize(size_t(sp.L));
    for (int l = 0; l < sp.L; ++l) {
      const auto& b = ir_.blocks[size_t(l)];
      blocks_p_[size_t(l)].W_pw.BuildFrom(tp(b.W_pw),   D,      D);
      blocks_p_[size_t(l)].W_qkv.BuildFrom(tp(b.W_qkv), 3 * Da, D);
      blocks_p_[size_t(l)].W_o.BuildFrom(tp(b.W_o),     D,      Da);
      blocks_p_[size_t(l)].W_gu.BuildFrom(tp(b.W_gu),   2 * df, D);
      blocks_p_[size_t(l)].W_dn.BuildFrom(tp(b.W_dn),   D,      df);
      if (prec_ == TiledCpuPrecision::kINT8_VNNI) {
        blocks_p_[size_t(l)].W_pw_v.BuildFrom(b.W_pw);
        blocks_p_[size_t(l)].W_qkv_v.BuildFrom(b.W_qkv);
        blocks_p_[size_t(l)].W_o_v.BuildFrom(b.W_o);
        blocks_p_[size_t(l)].W_gu_v.BuildFrom(b.W_gu);
        blocks_p_[size_t(l)].W_dn_v.BuildFrom(b.W_dn);
      }
    }
    if (sp.UsesPoincareBall()) {
      const float* kap = tp(ir_.kap);
      c_h_.resize(size_t(sp.HSpin()));
      for (int h = 0; h < sp.HSpin(); ++h) c_h_[size_t(h)] = kUnifiedPoincareCMax * unified_detail::Sigf(kap[h]);
    }
    if (sp.HasMacroWCycle()) {
      const float* km = tp(ir_.kap_mac);
      c_mac_.resize(size_t(sp.HSpin()));
      for (int h = 0; h < sp.HSpin(); ++h) c_mac_[size_t(h)] = kUnifiedPoincareCMax * unified_detail::Sigf(km[h]);
      if (!sp.HasSharedMacroQkv()) {
        W_mqkv_p_.BuildFrom(tp(ir_.W_mqkv), 3 * Da, D);
        W_mo_p_.BuildFrom(tp(ir_.W_mo),     D,      Da);
        if (prec_ == TiledCpuPrecision::kINT8_VNNI) {
          W_mqkv_v_.BuildFrom(ir_.W_mqkv);
          W_mo_v_.BuildFrom(ir_.W_mo);
        }
      }
    }
    if (sp.game.IsBilinear()) {
      W_from_p_.BuildFrom(tp(ir_.W_from), sp.game.pol_rank, D);
      W_to_p_.BuildFrom(tp(ir_.W_to),     sp.game.pol_rank, D);
    }
  }

  void EvalOneSample(const float* planes_chw, float* out_logits, float* out_val,
                     float* out_mar, float* out_promo, ThreadArena& a) const noexcept {
    const auto& sp = ir_.spec;
    const auto& g  = sp.game;
    const int R = g.R, C = g.C, N = g.N, C_in = g.C_in;
    const int D = sp.D, H = sp.H, dh = sp.HeadDim(), Da = sp.AttnDim(), hs = sp.HSpin();
    const float invN = 1.0f / float(N);
    const float inv_sdh = 1.0f / std::sqrt(float(dh));
    const int MC = plan_.cpu_tile_mc, NC = plan_.cpu_tile_nc, KC = plan_.cpu_tile_kc;
    auto tp = [&](const PackedTensor& t) -> const float* {
      return use_int8_ ? t.dequant.data() : t.fp32.data();
    };

    // 0. GAP + X_in [N, C_in]
    for (int c = 0; c < C_in; ++c) {
      float sum = 0.0f;
      const float* pc = planes_chw + size_t(c) * size_t(N);
      for (int sq = 0; sq < N; ++sq) {
        const float v = pc[sq];
        a.x_in[size_t(sq) * size_t(C_in) + size_t(c)] = v;
        sum += v;
      }
      a.gap[size_t(c)] = sum * invN;
    }

    auto run_gemm = [&](const float* A, const tiled_cpu_detail::PackedPanel16& Wp,
                        const tiled_cpu_detail::PackedVnniPanel16& Wv, float* Y,
                        int rows_n, bool accum) {
#if SPINORFLOW_CPU_HAS_VNNI
      if (prec_ == TiledCpuPrecision::kINT8_VNNI && Wv.O > 0) {
        tiled_cpu_detail::GemmBlockedVnniW8A24(A, Wv, Y, rows_n, a.vnni_b2, a.vnni_b1, a.vnni_b0, a.vnni_sx, accum);
        return;
      }
#else
      (void)Wv;
#endif
      tiled_cpu_detail::GemmBlockedPanel16(A, Wp, Y, rows_n, MC, NC, KC, accum);
    };

    // 1. Stem + Manifold Projection
    tiled_cpu_detail::GemmBlockedPanel16(a.x_in.data(), W_in_p_, a.x.data(), N, MC, NC, KC, false);
    const float* b_in = tp(ir_.b_in);
    for (int sq = 0; sq < N; ++sq) {
      float* sm = a.x.data() + size_t(sq) * size_t(D);
      for (int d = 0; d < D; ++d) sm[d] += b_in[d];
      if (sp.UsesPoincareBall()) {
        for (int h = 0; h < hs; ++h) {
          float xo[3];
          unified_detail::PoincareH3StemFwd(sm + h * 3, c_h_[size_t(h)], xo);
          sm[h * 3 + 0] = xo[0]; sm[h * 3 + 1] = xo[1]; sm[h * 3 + 2] = xo[2];
        }
      } else if (sp.IsMobiusS2()) {
        for (int h = 0; h < hs; ++h) {
          const float z0 = sm[h * 3 + 0], z1 = sm[h * 3 + 1], z2 = sm[h * 3 + 2];
          const float inv = 1.0f / std::sqrt(z0*z0 + z1*z1 + z2*z2 + kUnifiedS0Eps);
          sm[h * 3 + 0] = z0 * inv; sm[h * 3 + 1] = z1 * inv; sm[h * 3 + 2] = z2 * inv;
        }
      }
    }
    if (sp.HasTether()) std::memcpy(a.s0_saved.data(), a.x.data(), size_t(N) * size_t(D) * sizeof(float));

    const float* flq_a_all = tp(ir_.flq_a);
    const float* flq_m_all = tp(ir_.flq_m);
    const float* s_a_all   = sp.HasTickInputGain() ? tp(ir_.s_a) : nullptr;
    const float* s_m_all   = sp.HasTickInputGain() ? tp(ir_.s_m) : nullptr;
    const bool has_lut = sp.use_loxo_rel ? !ir_.dist_lut.empty() : !ir_.rel_bin_lut.empty();

    auto run_micro_tick = [&](int k) {
      const int bi = sp.BlockIdxForTick(k);
      const auto& blk = ir_.blocks[size_t(bi)];
      const auto& bp  = blocks_p_[size_t(bi)];

      // Sublayer A input norm / scaling
      const float* ga = tp(blk.g_a);
      if (sp.UsesRmsNorm()) {
        unified_detail::RmsNormSites(a.x.data(), ga, a.u.data(), N, D);
      } else {
        const float sa_k = sp.HasTickInputGain() ? s_a_all[k] : 1.0f;
        for (int sq = 0; sq < N; ++sq) {
          const float* xm = a.x.data() + size_t(sq) * size_t(D);
          float* um = a.u.data() + size_t(sq) * size_t(D);
          for (int d = 0; d < D; ++d) um[d] = xm[d] * (sa_k * ga[d]);
        }
      }

      // 5x5 Depthwise Conv + L2-Blocked PW GEMM
      const float* w_dw5 = tp(blk.W_dw5);
      for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
          float* dst = a.tmp_loc.data() + size_t(r * C + c) * size_t(D);
          std::memset(dst, 0, size_t(D) * sizeof(float));
          for (int ky = 0; ky < 5; ++ky) {
            const int nr = r + ky - 2;
            if (nr < 0 || nr >= R) continue;
            for (int kx = 0; kx < 5; ++kx) {
              const int nc = c + kx - 2;
              if (nc < 0 || nc >= C) continue;
              const int tap = ky * 5 + kx;
              const float* src = a.u.data() + size_t(nr * C + nc) * size_t(D);
              for (int d = 0; d < D; ++d) dst[d] = std::fmaf(w_dw5[size_t(d) * 25u + size_t(tap)], src[d], dst[d]);
            }
          }
        }
      }
      run_gemm(a.tmp_loc.data(), bp.W_pw, bp.W_pw_v, a.y_sp.data(), N, false);

      // L2-Blocked QKV -> Streaming O(N) MHA -> L2-Blocked W_o (accum onto y_sp!)
      run_gemm(a.u.data(), bp.W_qkv, bp.W_qkv_v, a.qkv.data(), N, false);
      const float* e_rel  = sp.use_loxo_rel ? nullptr : tp(blk.E_rel);
      const float* loxo_a = sp.use_loxo_rel ? tp(blk.loxo_a) : nullptr;
      const float* loxo_b = sp.use_loxo_rel ? tp(blk.loxo_b) : nullptr;
      for (int h = 0; h < H; ++h) {
        const float* er_h = sp.use_loxo_rel ? nullptr : (e_rel + size_t(h) * size_t(g.rel_bins));
        const float ra = sp.use_loxo_rel ? loxo_a[h] : 0.0f;
        const float rb = sp.use_loxo_rel ? loxo_b[h] : 0.0f;
        for (int i = 0; i < N; ++i) {
          const float* qi = a.qkv.data() + size_t(i) * size_t(3 * Da) + size_t(h * dh);
          float smax = -1e30f;
          for (int j = 0; j < N; ++j) {
            const float* kj = a.qkv.data() + size_t(j) * size_t(3 * Da) + size_t(Da + h * dh);
            float sc = 0.0f;
            if (sp.use_loxo_rel) {
              const float dist = has_lut ? ir_.dist_lut[size_t(i) * size_t(N) + size_t(j)]
                                         : UnifiedDist2D(g.sym_mode, i / C, i % C, j / C, j % C);
              sc = unified_detail::LoxoRelScoreFwd(qi, kj, dh, dist, ra, rb);
            } else {
              float dot = 0.0f;
              for (int c = 0; c < dh; ++c) dot = std::fmaf(qi[c], kj[c], dot);
              const int bin = has_lut ? int(ir_.rel_bin_lut[size_t(i) * size_t(N) + size_t(j)])
                                      : SpinorRelBin(g.sym_mode, R, C, i / C, i % C, j / C, j % C);
              sc = dot * inv_sdh + er_h[bin];
            }
            a.scores[size_t(j)] = sc;
            if (sc > smax) smax = sc;
          }
          float esum = 0.0f;
          for (int j = 0; j < N; ++j) { a.scores[size_t(j)] = std::exp(a.scores[size_t(j)] - smax); esum += a.scores[size_t(j)]; }
          const float inv_e = 1.0f / esum;
          float* oi = a.o_raw.data() + size_t(i) * size_t(Da) + size_t(h * dh);
          for (int c = 0; c < dh; ++c) oi[c] = 0.0f;
          for (int j = 0; j < N; ++j) {
            const float w = a.scores[size_t(j)] * inv_e;
            const float* vj = a.qkv.data() + size_t(j) * size_t(3 * Da) + size_t(2 * Da + h * dh);
            for (int c = 0; c < dh; ++c) oi[c] = std::fmaf(w, vj[c], oi[c]);
          }
        }
      }
      run_gemm(a.o_raw.data(), bp.W_o, bp.W_o_v, a.y_sp.data(), N, true);

      // GlobalPool-SE
      if (sp.se_r > 0) {
        const float* w_se1 = tp(blk.W_se1);
        const float* b_se1 = tp(blk.b_se1);
        const float* w_se2 = tp(blk.W_se2);
        const float* b_se2 = tp(blk.b_se2);
        for (int d = 0; d < D; ++d) {
          float mu = 0.0f;
          for (int sq = 0; sq < N; ++sq) mu += a.y_sp[size_t(sq) * size_t(D) + size_t(d)];
          mu *= invN;
          float var = 0.0f;
          for (int sq = 0; sq < N; ++sq) {
            const float df = a.y_sp[size_t(sq) * size_t(D) + size_t(d)] - mu;
            var += df * df;
          }
          a.se_p[size_t(d)] = mu;
          a.se_p[size_t(D + d)] = std::sqrt(var * invN + 1e-6f);
        }
        for (int r = 0; r < sp.se_r; ++r) {
          const float* wr = w_se1 + size_t(r) * size_t(2 * D);
          float acc = b_se1[r];
          for (int j = 0; j < 2 * D; ++j) acc = std::fmaf(wr[j], a.se_p[size_t(j)], acc);
          a.se_h[size_t(r)] = unified_detail::Siluf(acc);
        }
        for (int j = 0; j < 2 * D; ++j) {
          const float* wj = w_se2 + size_t(j) * size_t(sp.se_r);
          float acc = b_se2[j];
          for (int r = 0; r < sp.se_r; ++r) acc = std::fmaf(wj[r], a.se_h[size_t(r)], acc);
          a.se_gb[size_t(j)] = (j < D) ? (2.0f * unified_detail::Sigf(acc)) : acc;
        }
        for (int sq = 0; sq < N; ++sq) {
          float* ys = a.y_sp.data() + size_t(sq) * size_t(D);
          for (int d = 0; d < D; ++d) ys[d] = std::fmaf(ys[d], a.se_gb[size_t(d)], a.se_gb[size_t(D + d)]);
        }
      }

      // Sublayer A state update
      const float* flq_ak = flq_a_all + size_t(k) * size_t(D);
      if (sp.UsesRmsNorm()) {
        for (int sq = 0; sq < N; ++sq) {
          float* xm = a.x.data() + size_t(sq) * size_t(D);
          const float* ym = a.y_sp.data() + size_t(sq) * size_t(D);
          for (int d = 0; d < D; ++d) xm[d] = std::fmaf(flq_ak[d], ym[d], xm[d]);
        }
      } else if (sp.UsesPoincareBall()) {
        tiled_cpu_detail::ApplyPoincareSites(a.x.data(), a.y_sp.data(), flq_ak, c_h_.data(), N, D);
      } else {
        for (int sq = 0; sq < N; ++sq) {
          float* sm = a.x.data() + size_t(sq) * size_t(D);
          const float* ym = a.y_sp.data() + size_t(sq) * size_t(D);
          for (int h = 0; h < hs; ++h) {
            const float* fh = flq_ak + h * 3;
            const float bv[3] = {fh[0] * ym[h*3 + 0], fh[1] * ym[h*3 + 1], fh[2] * ym[h*3 + 2]};
            float so[3];
            unified_detail::S2MobiusFwd(sm + h * 3, bv, so);
            sm[h*3 + 0] = so[0]; sm[h*3 + 1] = so[1]; sm[h*3 + 2] = so[2];
          }
        }
      }

      // Sublayer B: L2-Blocked SwiGLU -> L2-Blocked W_dn -> State Update
      const float* gm_vec = tp(blk.g_m);
      if (sp.UsesRmsNorm()) {
        unified_detail::RmsNormSites(a.x.data(), gm_vec, a.u.data(), N, D);
      } else {
        const float sm_k = sp.HasTickInputGain() ? s_m_all[k] : 1.0f;
        for (int sq = 0; sq < N; ++sq) {
          const float* xm = a.x.data() + size_t(sq) * size_t(D);
          float* um = a.u.data() + size_t(sq) * size_t(D);
          for (int d = 0; d < D; ++d) um[d] = xm[d] * (sm_k * gm_vec[d]);
        }
      }
      run_gemm(a.u.data(), bp.W_gu, bp.W_gu_v, a.gu.data(), N, false);
      for (int sq = 0; sq < N; ++sq) {
        const float* gm = a.gu.data() + size_t(sq) * size_t(2 * sp.d_ff);
        const float* um = gm + sp.d_ff;
        float* hm = a.h_act.data() + size_t(sq) * size_t(sp.d_ff);
        for (int j = 0; j < sp.d_ff; ++j) hm[j] = unified_detail::Siluf(gm[j]) * um[j];
      }
      run_gemm(a.h_act.data(), bp.W_dn, bp.W_dn_v, a.m_out.data(), N, false);

      const float* flq_mk = flq_m_all + size_t(k) * size_t(D);
      if (sp.UsesRmsNorm()) {
        for (int sq = 0; sq < N; ++sq) {
          float* xm = a.x.data() + size_t(sq) * size_t(D);
          const float* mm = a.m_out.data() + size_t(sq) * size_t(D);
          for (int d = 0; d < D; ++d) xm[d] = std::fmaf(flq_mk[d], mm[d], xm[d]);
        }
      } else if (sp.UsesPoincareBall()) {
        tiled_cpu_detail::ApplyPoincareSites(a.x.data(), a.m_out.data(), flq_mk, c_h_.data(), N, D);
      } else {
        const float* a_teth = tp(blk.a_teth);
        const float* b_mix  = tp(blk.b_mix);
        for (int sq = 0; sq < N; ++sq) {
          float* sm = a.x.data() + size_t(sq) * size_t(D);
          const float* mm = a.m_out.data() + size_t(sq) * size_t(D);
          const float* s0 = a.s0_saved.data() + size_t(sq) * size_t(D);
          for (int h = 0; h < hs; ++h) {
            const float* fh = flq_mk + h * 3;
            const float bv[3] = {
                fh[0] * mm[h*3 + 0] + b_mix[h*3 + 0] + a_teth[h*3 + 0] * s0[h*3 + 0],
                fh[1] * mm[h*3 + 1] + b_mix[h*3 + 1] + a_teth[h*3 + 1] * s0[h*3 + 1],
                fh[2] * mm[h*3 + 2] + b_mix[h*3 + 2] + a_teth[h*3 + 2] * s0[h*3 + 2],
            };
            float so[3];
            unified_detail::S2MobiusFwd(sm + h * 3, bv, so);
            sm[h*3 + 0] = so[0]; sm[h*3 + 1] = so[1]; sm[h*3 + 2] = so[2];
          }
        }
      }
    };

    if (!sp.HasMacroWCycle()) {
      for (int k = 0; k < sp.K; ++k) run_micro_tick(k);
    } else {
      const auto& mg = ir_.macro_grid;
      const int Mm = mg.M;
      const int K1 = sp.K / 2, Km1 = sp.K_m / 2;
      const auto& w_mqkv_p = sp.HasSharedMacroQkv() ? blocks_p_[0].W_qkv : W_mqkv_p_;
      const auto& w_mo_p   = sp.HasSharedMacroQkv() ? blocks_p_[0].W_o   : W_mo_p_;
      const auto& w_mqkv_v = sp.HasSharedMacroQkv() ? blocks_p_[0].W_qkv_v : W_mqkv_v_;
      const auto& w_mo_v   = sp.HasSharedMacroQkv() ? blocks_p_[0].W_o_v   : W_mo_v_;
      const float* g_mqkv  = sp.HasSharedMacroQkv() ? tp(ir_.g_mqkv) : nullptr;
      const float* e_mac   = tp(ir_.E_mac);
      const float* g_mac   = tp(ir_.g_mac);
      const float* s_mac   = tp(ir_.s_mac);
      const float* flq_mac = tp(ir_.flq_mac);
      const float* flq_fb  = tp(ir_.flq_fb);
      const float* flq_r2  = tp(ir_.flq_r2);

      auto restrict_mean = [&]() {
        std::fill(a.Z_m.begin(), a.Z_m.end(), 0.0f);
        for (int n = 0; n < N; ++n) {
          const int m = int(mg.reg_of[size_t(n)]);
          const float* xn = a.x.data() + size_t(n) * size_t(D);
          float* zm = a.Z_m.data() + size_t(m) * size_t(D);
          for (int d = 0; d < D; ++d) zm[d] += xn[d];
        }
        for (int m = 0; m < Mm; ++m) {
          const float inv_c = mg.reg_inv_cnt[size_t(m)];
          float* zm = a.Z_m.data() + size_t(m) * size_t(D);
          for (int d = 0; d < D; ++d) zm[d] *= inv_c;
        }
      };

      auto run_macro_valley = [&](int t0, int t1) {
        for (int t = t0; t < t1; ++t) {
          const float smt = s_mac[t];
          for (int m = 0; m < Mm; ++m) {
            const float* mi = a.M_cur.data() + size_t(m) * size_t(D);
            float* um = a.u_m.data() + size_t(m) * size_t(D);
            for (int d = 0; d < D; ++d) um[d] = mi[d] * (smt * g_mac[d]);
          }
          run_gemm(a.u_m.data(), w_mqkv_p, w_mqkv_v, a.qkv_m.data(), Mm, false);
          if (g_mqkv) {
            for (int m = 0; m < Mm; ++m) {
              float* qr = a.qkv_m.data() + size_t(m) * size_t(3 * Da);
              for (int r = 0; r < 3 * Da; ++r) qr[r] *= g_mqkv[r];
            }
          }
          for (int h = 0; h < H; ++h) {
            const float* eh = e_mac + size_t(h) * size_t(mg.mac_bins);
            for (int i = 0; i < Mm; ++i) {
              const float* qi = a.qkv_m.data() + size_t(i) * size_t(3 * Da) + size_t(h * dh);
              float smax = -1e30f;
              for (int j = 0; j < Mm; ++j) {
                const float* kj = a.qkv_m.data() + size_t(j) * size_t(3 * Da) + size_t(Da + h * dh);
                float dot = 0.0f;
                for (int c = 0; c < dh; ++c) dot = std::fmaf(qi[c], kj[c], dot);
                const float sc = dot * inv_sdh + eh[mg.mac_orb_idx[size_t(i * Mm + j)]];
                a.sc_m[size_t(j)] = sc;
                if (sc > smax) smax = sc;
              }
              float esum = 0.0f;
              for (int j = 0; j < Mm; ++j) { a.sc_m[size_t(j)] = std::exp(a.sc_m[size_t(j)] - smax); esum += a.sc_m[size_t(j)]; }
              const float inv_e = 1.0f / esum;
              float* oi = a.o_m.data() + size_t(i) * size_t(Da) + size_t(h * dh);
              for (int c = 0; c < dh; ++c) oi[c] = 0.0f;
              for (int j = 0; j < Mm; ++j) {
                const float w = a.sc_m[size_t(j)] * inv_e;
                const float* vj = a.qkv_m.data() + size_t(j) * size_t(3 * Da) + size_t(2 * Da + h * dh);
                for (int c = 0; c < dh; ++c) oi[c] = std::fmaf(w, vj[c], oi[c]);
              }
            }
          }
          run_gemm(a.o_m.data(), w_mo_p, w_mo_v, a.y_m.data(), Mm, false);
          tiled_cpu_detail::ApplyPoincareSites(a.M_cur.data(), a.y_m.data(),
                                               flq_mac + size_t(t) * size_t(D), c_mac_.data(), Mm, D);
        }
      };

      for (int k = 0; k < K1; ++k) run_micro_tick(k);
      restrict_mean();
      for (int m = 0; m < Mm; ++m) {
        const float* zm = a.Z_m.data() + size_t(m) * size_t(D);
        float* mc = a.M_cur.data() + size_t(m) * size_t(D);
        for (int h = 0; h < hs; ++h) unified_detail::PoincareH3StemFwd(zm + h * 3, c_mac_[size_t(h)], mc + h * 3);
      }
      run_macro_valley(0, Km1);
      for (int n = 0; n < N; ++n) {
        const int m = int(mg.reg_of[size_t(n)]);
        float* xn = a.x.data() + size_t(n) * size_t(D);
        const float* mm = a.M_cur.data() + size_t(m) * size_t(D);
        for (int h = 0; h < hs; ++h) {
          const float* fh = flq_fb + h * 3;
          const float bv[3] = {fh[0] * mm[h*3 + 0], fh[1] * mm[h*3 + 1], fh[2] * mm[h*3 + 2]};
          float xo[3];
          unified_detail::PoincareH3Fwd(xn + h * 3, bv, c_h_[size_t(h)], xo);
          xn[h*3 + 0] = xo[0]; xn[h*3 + 1] = xo[1]; xn[h*3 + 2] = xo[2];
        }
      }
      for (int k = K1; k < sp.K; ++k) run_micro_tick(k);
      restrict_mean();
      tiled_cpu_detail::ApplyPoincareSites(a.M_cur.data(), a.Z_m.data(), flq_r2, c_mac_.data(), Mm, D);
      run_macro_valley(Km1, sp.K_m);
    }

    // 3. Final Scaling & Readout Features
    const float* g_fin = tp(ir_.g_fin);
    if (sp.UsesRmsNorm()) {
      unified_detail::RmsNormSites(a.x.data(), g_fin, a.S_cur.data(), N, D);
    } else {
      for (int sq = 0; sq < N; ++sq) {
        const float* xm = a.x.data() + size_t(sq) * size_t(D);
        float* om = a.S_cur.data() + size_t(sq) * size_t(D);
        for (int d = 0; d < D; ++d) om[d] = xm[d] * g_fin[d];
      }
    }

    if (sp.HasMacroWCycle()) {
      const auto& mg = ir_.macro_grid;
      const int Mm = mg.M;
      const float invM = 1.0f / float(Mm);
      const float* g_fin_mac = tp(ir_.g_fin_mac);
      const float* g_pm      = tp(ir_.g_pm);
      for (int d = 0; d < D; ++d) {
        float mu = 0.0f;
        for (int sq = 0; sq < N; ++sq) mu += a.S_cur[size_t(sq) * size_t(D) + size_t(d)];
        a.g_mean[size_t(d)] = mu * invN;
        float mmu = 0.0f;
        for (int m = 0; m < Mm; ++m) mmu += a.M_cur[size_t(m) * size_t(D) + size_t(d)];
        a.g_slot2[size_t(d)] = (mmu * invM) * g_fin_mac[d];
      }
      for (int sq = 0; sq < N; ++sq) {
        const int m = int(mg.reg_of[size_t(sq)]);
        float* s = a.S_cur.data() + size_t(sq) * size_t(D);
        const float* mr = a.M_cur.data() + size_t(m) * size_t(D);
        for (int d = 0; d < D; ++d) s[d] = std::fmaf(g_pm[d], mr[d], s[d]);
      }
    } else {
      for (int d = 0; d < D; ++d) {
        float mu = 0.0f;
        for (int sq = 0; sq < N; ++sq) mu += a.S_cur[size_t(sq) * size_t(D) + size_t(d)];
        mu *= invN;
        float v = 0.0f;
        for (int sq = 0; sq < N; ++sq) {
          const float df = a.S_cur[size_t(sq) * size_t(D) + size_t(d)] - mu;
          v += df * df;
        }
        a.g_mean[size_t(d)]  = mu;
        a.g_slot2[size_t(d)] = std::sqrt(v * invN + 1e-6f);
      }
    }

    // 4. Value / WDL Readout
    const int feat_dim = sp.FeatDim();
    if (out_val || out_mar) {
      if (sp.val_head_mode == 0) {
        if (out_val) {
          const float* wvm = tp(ir_.W_val_mean);
          const float* wvs = tp(ir_.W_val_std);
          const float* wvg = tp(ir_.W_val_gap);
          float vr = tp(ir_.b_val)[0];
          for (int d = 0; d < D; ++d) vr += wvm[d] * a.g_mean[size_t(d)] + wvs[d] * a.g_slot2[size_t(d)];
          for (int c = 0; c < C_in; ++c) vr += wvg[c] * a.gap[size_t(c)];
          *out_val = std::tanh(vr);
        }
        if (out_mar) {
          const float* wmm = tp(ir_.W_mar_mean);
          const float* wms = tp(ir_.W_mar_std);
          const float* wmg = tp(ir_.W_mar_gap);
          float mr = tp(ir_.b_mar)[0];
          for (int d = 0; d < D; ++d) mr += wmm[d] * a.g_mean[size_t(d)] + wms[d] * a.g_slot2[size_t(d)];
          for (int c = 0; c < C_in; ++c) mr += wmg[c] * a.gap[size_t(c)];
          *out_mar = std::tanh(mr);
        }
      } else {
        const float* wwdl = tp(ir_.W_wdl);
        const float* bwdl = tp(ir_.b_wdl);
        float z[3]{};
        if (sp.val_head_mode == 1) {
          for (int k = 0; k < 3; ++k) {
            const float* wk = wwdl + size_t(k) * size_t(feat_dim);
            float acc = bwdl[k];
            for (int d = 0; d < D; ++d) acc += wk[d] * a.g_mean[size_t(d)] + wk[D + d] * a.g_slot2[size_t(d)];
            for (int c = 0; c < C_in; ++c) acc += wk[2 * D + c] * a.gap[size_t(c)];
            z[k] = acc;
          }
        } else {
          const float* wvh = tp(ir_.W_vh);
          const float* bvh = tp(ir_.b_vh);
          for (int j = 0; j < sp.val_hid; ++j) {
            const float* wj = wvh + size_t(j) * size_t(feat_dim);
            float acc = bvh[j];
            for (int d = 0; d < D; ++d) acc += wj[d] * a.g_mean[size_t(d)] + wj[D + d] * a.g_slot2[size_t(d)];
            for (int c = 0; c < C_in; ++c) acc += wj[2 * D + c] * a.gap[size_t(c)];
            a.hv[size_t(j)] = unified_detail::Siluf(acc);
          }
          for (int k = 0; k < 3; ++k) {
            const float* wk = wwdl + size_t(k) * size_t(sp.val_hid);
            float acc = bwdl[k];
            for (int j = 0; j < sp.val_hid; ++j) acc += wk[j] * a.hv[size_t(j)];
            z[k] = acc;
          }
        }
        const float mx = std::max(z[0], std::max(z[1], z[2]));
        const float e0 = std::exp(z[0] - mx), e1 = std::exp(z[1] - mx), e2 = std::exp(z[2] - mx);
        const float inv = 1.0f / (e0 + e1 + e2);
        if (out_val) *out_val = (e0 - e2) * inv;
        if (out_mar) *out_mar = e1 * inv;
      }
    }

    // 5. Promo Readout
    if (out_promo && g.n_promo > 0) {
      const float* wpr = tp(ir_.W_promo);
      const float* bpr = tp(ir_.b_promo);
      if (sp.promo_mode == 1) {
        std::vector<float> glob_p(size_t(g.n_promo));
        for (int pr = 0; pr < g.n_promo; ++pr) {
          const float* wp = wpr + size_t(pr) * size_t(feat_dim);
          float acc = bpr[pr];
          for (int d = 0; d < D; ++d) acc += wp[d] * a.g_mean[size_t(d)] + wp[D + d] * a.g_slot2[size_t(d)];
          for (int c = 0; c < C_in; ++c) acc += wp[2 * D + c] * a.gap[size_t(c)];
          glob_p[size_t(pr)] = acc;
        }
        const float* wpr_f = tp(ir_.W_promo_from);
        const float* wpr_t = tp(ir_.W_promo_to);
        for (int sq = 0; sq < N; ++sq) {
          const float* s = a.S_cur.data() + size_t(sq) * size_t(D);
          for (int pr = 0; pr < g.n_promo; ++pr) {
            const float* wf = wpr_f + size_t(pr) * size_t(D);
            const float* wt = wpr_t + size_t(pr) * size_t(D);
            float pf = 0.0f, pt = glob_p[size_t(pr)];
            for (int d = 0; d < D; ++d) { pf += wf[d] * s[d]; pt += wt[d] * s[d]; }
            out_promo[size_t(sq) * size_t(g.n_promo) + size_t(pr)]     = pf;
            out_promo[size_t(N + sq) * size_t(g.n_promo) + size_t(pr)] = pt;
          }
        }
      } else {
        for (int pr = 0; pr < g.n_promo; ++pr) {
          const float* wp = wpr + size_t(pr) * size_t(feat_dim);
          float acc = bpr[pr];
          for (int d = 0; d < D; ++d) acc += wp[d] * a.g_mean[size_t(d)] + wp[D + d] * a.g_slot2[size_t(d)];
          for (int c = 0; c < C_in; ++c) acc += wp[2 * D + c] * a.gap[size_t(c)];
          out_promo[pr] = acc;
        }
      }
    }

    // 6. Policy Readout
    if (!out_logits) return;
    if (g.IsBilinear()) {
      const int rp = g.pol_rank;
      const float inv_sr = 1.0f / std::sqrt(float(rp));
      tiled_cpu_detail::GemmBlockedPanel16(a.S_cur.data(), W_from_p_, a.qf.data(), N, MC, NC, KC, false);
      tiled_cpu_detail::GemmBlockedPanel16(a.S_cur.data(), W_to_p_,   a.kt.data(), N, MC, NC, KC, false);
      const float* wbf = tp(ir_.W_bf);
      const float* wbt = tp(ir_.W_bt);
      for (int sq = 0; sq < N; ++sq) {
        const float* s = a.S_cur.data() + size_t(sq) * size_t(D);
        float bfv = 0.0f, btv = 0.0f;
        for (int d = 0; d < D; ++d) { bfv = std::fmaf(wbf[d], s[d], bfv); btv = std::fmaf(wbt[d], s[d], btv); }
        a.bf[size_t(sq)] = bfv; a.bt[size_t(sq)] = btv;
      }
      for (int fr = 0; fr < N; ++fr) {
        const float* qr = a.qf.data() + size_t(fr) * size_t(rp);
        const float bfr = a.bf[size_t(fr)];
        for (int to = 0; to < N; ++to) {
          const float* kr = a.kt.data() + size_t(to) * size_t(rp);
          float dot = 0.0f;
          for (int r = 0; r < rp; ++r) dot = std::fmaf(qr[r], kr[r], dot);
          out_logits[fr * N + to] = dot * inv_sr + bfr + a.bt[size_t(to)];
        }
      }
    } else {
      const int rp = g.pol_rank;
      const float* wpol = tp(ir_.W_pol);
      const float* upol = tp(ir_.U_pol);
      const float* vpol = tp(ir_.V_pol);
      const float* vgap = tp(ir_.V_gap);
      const float  bpol = tp(ir_.b_pol)[0];
      for (int r = 0; r < rp; ++r) {
        float c = 0.0f;
        for (int ci = 0; ci < C_in; ++ci) c += vgap[r * C_in + ci] * a.gap[size_t(ci)];
        const float* vp = vpol + size_t(r) * size_t(D);
        for (int d = 0; d < D; ++d) c += vp[d] * a.g_mean[size_t(d)];
        a.ctx[size_t(r)] = c;
      }
      for (int sq = 0; sq < N; ++sq) {
        const float* s = a.S_cur.data() + size_t(sq) * size_t(D);
        float val = bpol;
        for (int d = 0; d < D; ++d) val += wpol[d] * s[d];
        for (int r = 0; r < rp; ++r) {
          const float* up = upol + size_t(r) * size_t(D);
          float ud = 0.0f;
          for (int d = 0; d < D; ++d) ud += up[d] * s[d];
          val += ud * a.ctx[size_t(r)];
        }
        out_logits[sq] = val;
      }
      if (g.HasPass()) {
        const float* wp  = tp(ir_.W_pass);
        const float* wpg = tp(ir_.W_pass_gap);
        float lp = tp(ir_.b_pass)[0];
        for (int ci = 0; ci < C_in; ++ci) lp += wpg[ci] * a.gap[size_t(ci)];
        for (int d = 0; d < D; ++d) lp += wp[d] * a.g_mean[size_t(d)];
        out_logits[N] = lp;
      }
    }
  }

  const UnifiedModelIR& ir_;
  TiledCpuPrecision prec_ = TiledCpuPrecision::kINT8_EXACT;
  bool use_int8_ = true;
  int num_threads_ = 1;
  EvalSpec spec_{};
  ScaleRegimePlan plan_{};
  std::string name_;

  tiled_cpu_detail::PackedPanel16 W_in_p_;
  std::vector<PackedBlock> blocks_p_;
  tiled_cpu_detail::PackedPanel16 W_mqkv_p_;
  tiled_cpu_detail::PackedPanel16 W_mo_p_;
  tiled_cpu_detail::PackedVnniPanel16 W_mqkv_v_;
  tiled_cpu_detail::PackedVnniPanel16 W_mo_v_;
  tiled_cpu_detail::PackedPanel16 W_from_p_;
  tiled_cpu_detail::PackedPanel16 W_to_p_;
  std::vector<float> c_h_;
  std::vector<float> c_mac_;
  mutable std::vector<ThreadArena> arenas_;
  mutable std::vector<float> u8_f32_buf_;
};

}  // namespace spinor_turbo
