#pragma once

// =============================================================================
// SpinorFlow v2 :: Persistent-SMEM sm_89 Tensor-Core Fused PTX Runtime
//                  (`mobius_fused_ptx.cuh`)
//
//   Unified Zero-cuBLAS Single-Persistent-CTA-Per-Board `sm_89` Fused Engine
//   supporting ALL THREE 4-term Hybrid architectures on an EXACT 1-for-1
//   hardware basis (ZERO systems-vs-unfused asterisk!):
//     - `kArchMode = 0`: `mobius_s2`       (`type 12`, pure S^2 SO^+(3,1) Mobius + diag tether, 0 RMSNorm!)
//     - `kArchMode = 1`: `poincare_h3`     (`type 13`, 3D hyperbolic B^3_{c_h} gyrovector, 0 RMSNorm, 0 tether!)
//     - `kArchMode = 2`: `hybrid_conv_vit` (`type 7`,  exact Euclidean Pre-RMSNorm + LayerScale twin!)
//
//   Full Size Ladder Coverage (ALL 8 geometries x {erel, loxo2d} x 3 archs):
//     1. Go9 / Hex9  16K : <9,  9,  30,  3, 8, 12>  (35-40 KiB SMEM -> 2 CTAs/SM!)
//     2. Chess       32K : <8,  8,  48,  4, 8, 16>  (40-46 KiB SMEM -> 2 CTAs/SM!)
//     3. Go9 / Hex9  32K : <9,  9,  48,  4, 8, 16>  (48-58 KiB SMEM -> 2 CTAs/SM erel / 64K L1!)
//     4. Hex11 32K + ZS  : <11, 11, 48,  4, 8, 16>  (75-87 KiB SMEM, auto Hex9->Hex11 zero-shot!)
//     5. Chess       60K : <8,  8,  60,  6, 8, 16>  (54-62 KiB SMEM -> 64K L1!)
//     6. Chess      130K : <8,  8,  96,  8, 8, 24>  (72-84 KiB SMEM, 2x4-head chunking!)
//     7. Go9 / Hex9 130K : <9,  9,  96,  8, 8, 24>  (91 KiB SMEM, 2x4-head chunking!)
//     8. Chess      256K : <8,  8, 144, 12, 8, 32>  (96 KiB SMEM, 3x4-head chunking!)
//
//   Features:
//     - Pre-swizzled `m16n8k16` Per-Row INT8 B-operand tiles (4-op PTX dequant)
//     - 0-bank-conflict SMEM activation strides (`pad16 + 8` halves)
//     - Zero-`logf`, Zero-`expf(-phi)`, branchless `d==0` 2D Loxo-Rel Flash MHA
//     - Coalesced transposed `W_dw5_T [25, D]` and `rel_lut_T / dist_bin_T [j*N + i]`
//     - 0-SMEM 3-tile `__shfl_sync` fused `W_dn + flq_m_eff + Mobius/Poincare`
//     - Exact warp-reduced `Pre-RMSNorm` for `hybrid_conv_vit`
//     - Fused Unified Readout (PerSite / PerSitePass / Chess Fusion #4 factor_f16 / Promo)
//     - 4-slot pinned host ring buffer + per-slot non-blocking streams + CUDA Graphs
//     - Optional game-specific compile filters (`SPINOR_FUSED_ONLY_9X9`, `_11X11`, `_8X8`)
// =============================================================================

#include "ctrl_gpu_evaluator.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace spinor_turbo {

namespace mobius_ptx_detail {

// -----------------------------------------------------------------------------
// Inline PTX Primitives (sm_80/86/89/90 HMMA m16n8k16, 4-op INT8 Dequant, SFU)
//   - On sm_80+ (without SPINOR_PTX_PORTABLE_FALLBACK): preserves exact 0/0 B
//     spill sm_89 inline PTX fast path verbatim!
//   - On pre-sm_80 or with `-DSPINOR_PTX_PORTABLE_FALLBACK=1`: pure CUDA C++
//     warp-shuffle fallback for cross-architecture portability!
// -----------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
#define SPINORFLOW_USE_SM80_PTX 1
#else
#define SPINORFLOW_USE_SM80_PTX 0
#endif

__device__ __forceinline__ float ptx_ex2(float x) {
#if SPINORFLOW_USE_SM80_PTX
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return exp2f(x);
#endif
}

__device__ __forceinline__ float ptx_rcp(float x) {
#if SPINORFLOW_USE_SM80_PTX
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return 1.0f / x;
#endif
}

__device__ __forceinline__ float ptx_silu(float x) {
  return x * ptx_rcp(1.0f + ptx_ex2(-x * 1.44269504088896341f));
}

__device__ __forceinline__ uint32_t ptx_pack_f16x2(float lo, float hi) {
#if SPINORFLOW_USE_SM80_PTX
  uint32_t out;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
#else
  const __half2 h2 = __floats2half2_rn(lo, hi);
  uint32_t out;
  std::memcpy(&out, &h2, sizeof(out));
  return out;
#endif
}

// 4-instruction exact biased-uint8 (q + 128) -> 2x FP16x2 dequant for m16n8k16 B operand!
__device__ __forceinline__ void ptx_dequant_u8x4_to_f16x2x2(
    uint32_t w4, uint32_t& b0, uint32_t& b1) {
#if SPINORFLOW_USE_SM80_PTX
  constexpr uint32_t kExp  = 0x64646464u;
  constexpr uint32_t kSel0 = 0x5140u;
  constexpr uint32_t kSel1 = 0x5342u;
  constexpr uint32_t kBias = 0x64806480u;
  uint32_t lo, hi;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(w4), "r"(kExp), "r"(kSel0));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(w4), "r"(kExp), "r"(kSel1));
  asm("sub.f16x2 %0, %1, %2;"    : "=r"(b0) : "r"(lo), "r"(kBias));
  asm("sub.f16x2 %0, %1, %2;"    : "=r"(b1) : "r"(hi), "r"(kBias));
#else
  const float q0 = float(int(w4 & 0xFFu) - 128);
  const float q1 = float(int((w4 >> 8) & 0xFFu) - 128);
  const float q2 = float(int((w4 >> 16) & 0xFFu) - 128);
  const float q3 = float(int((w4 >> 24) & 0xFFu) - 128);
  b0 = ptx_pack_f16x2(q0, q1);
  b1 = ptx_pack_f16x2(q2, q3);
#endif
}

__device__ __forceinline__ void ptx_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
#if SPINORFLOW_USE_SM80_PTX
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
  // Portable warp-shuffle C++ emulation of HMMA m16n8k16.row.col.f32.f16.f16.f32
  const int lane = threadIdx.x & 31;
  const int gid  = lane >> 2;
  const int tg   = lane & 3;
  const int n0   = tg * 2;
  const int n1   = n0 + 1;
  float r0 = c0, r1 = c1, r2 = c2, r3 = c3;
  #pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int src_a = gid * 4 + t;
    const uint32_t a0_t = __shfl_sync(0xFFFFFFFFu, a0, src_a);
    const uint32_t a1_t = __shfl_sync(0xFFFFFFFFu, a1, src_a);
    const uint32_t a2_t = __shfl_sync(0xFFFFFFFFu, a2, src_a);
    const uint32_t a3_t = __shfl_sync(0xFFFFFFFFu, a3, src_a);
    const float2 fa0 = __half22float2(*reinterpret_cast<const __half2*>(&a0_t));
    const float2 fa1 = __half22float2(*reinterpret_cast<const __half2*>(&a1_t));
    const float2 fa2 = __half22float2(*reinterpret_cast<const __half2*>(&a2_t));
    const float2 fa3 = __half22float2(*reinterpret_cast<const __half2*>(&a3_t));

    const uint32_t b0_n0 = __shfl_sync(0xFFFFFFFFu, b0, n0 * 4 + t);
    const uint32_t b1_n0 = __shfl_sync(0xFFFFFFFFu, b1, n0 * 4 + t);
    const uint32_t b0_n1 = __shfl_sync(0xFFFFFFFFu, b0, n1 * 4 + t);
    const uint32_t b1_n1 = __shfl_sync(0xFFFFFFFFu, b1, n1 * 4 + t);
    const float2 fb0_n0 = __half22float2(*reinterpret_cast<const __half2*>(&b0_n0));
    const float2 fb1_n0 = __half22float2(*reinterpret_cast<const __half2*>(&b1_n0));
    const float2 fb0_n1 = __half22float2(*reinterpret_cast<const __half2*>(&b0_n1));
    const float2 fb1_n1 = __half22float2(*reinterpret_cast<const __half2*>(&b1_n1));

    r0 = fmaf(fa0.x, fb0_n0.x, fmaf(fa0.y, fb0_n0.y, fmaf(fa2.x, fb1_n0.x, fmaf(fa2.y, fb1_n0.y, r0))));
    r1 = fmaf(fa0.x, fb0_n1.x, fmaf(fa0.y, fb0_n1.y, fmaf(fa2.x, fb1_n1.x, fmaf(fa2.y, fb1_n1.y, r1))));
    r2 = fmaf(fa1.x, fb0_n0.x, fmaf(fa1.y, fb0_n0.y, fmaf(fa3.x, fb1_n0.x, fmaf(fa3.y, fb1_n0.y, r2))));
    r3 = fmaf(fa1.x, fb0_n1.x, fmaf(fa1.y, fb0_n1.y, fmaf(fa3.x, fb1_n1.x, fmaf(fa3.y, fb1_n1.y, r3))));
  }
  d0 = r0; d1 = r1; d2 = r2; d3 = r3;
#endif
}

// Load [16, 16] FP16 SMEM slice (stride in __half, 0 bank conflicts when stride % 16 == 8!)
template <int kN, int kStrideH>
__device__ __forceinline__ void load_f16_a_tile(
    const __half* smem_a, int m0, int gid, int tg, int k0,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const int r0 = m0 + gid;
  const int r1 = r0 + 8;
  const int c0 = k0 + tg * 2;
  const int c1 = c0 + 8;
  if (r0 < kN) {
    const __half* p0 = smem_a + r0 * kStrideH;
    a0 = *reinterpret_cast<const uint32_t*>(p0 + c0);
    a2 = *reinterpret_cast<const uint32_t*>(p0 + c1);
  } else {
    a0 = 0u;
    a2 = 0u;
  }
  if (r1 < kN) {
    const __half* p1 = smem_a + r1 * kStrideH;
    a1 = *reinterpret_cast<const uint32_t*>(p1 + c0);
    a3 = *reinterpret_cast<const uint32_t*>(p1 + c1);
  } else {
    a1 = 0u;
    a3 = 0u;
  }
}

template <int kN>
__device__ __forceinline__ void load_f16_a_tile_dyn(
    const __half* smem_a, int stride_h, int m0, int gid, int tg, int k0,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const int r0 = m0 + gid;
  const int r1 = r0 + 8;
  const int c0 = k0 + tg * 2;
  const int c1 = c0 + 8;
  if (r0 < kN) {
    const __half* p0 = smem_a + r0 * stride_h;
    a0 = *reinterpret_cast<const uint32_t*>(p0 + c0);
    a2 = *reinterpret_cast<const uint32_t*>(p0 + c1);
  } else {
    a0 = 0u;
    a2 = 0u;
  }
  if (r1 < kN) {
    const __half* p1 = smem_a + r1 * stride_h;
    a1 = *reinterpret_cast<const uint32_t*>(p1 + c0);
    a3 = *reinterpret_cast<const uint32_t*>(p1 + c1);
  } else {
    a1 = 0u;
    a3 = 0u;
  }
}

// Exact Pure Hyperbolic SO^+(3,1) Mobius Boost (type 12: mobius_s2, 0 Rot3, gam=1.0 exact!)
__device__ __forceinline__ void d_s2_mobius_pure_ptx(
    float s0, float s1, float s2,
    float b0, float b1, float b2,
    float& o0, float& o1, float& o2) {
  const float b2_sq = fmaf(b0, b0, fmaf(b1, b1, b2 * b2));
  const float b = sqrtf(b2_sq);
  const float sig = (b < 1e-4f)
      ? (0.5f * (1.0f - (1.0f / 12.0f) * b2_sq))
      : (tanhf(0.5f * b) / b);

  const float px = sig * b0, py = sig * b1, pz = sig * b2;
  const float p2 = fmaf(px, px, fmaf(py, py, pz * pz));
  const float p0 = 1.0f + 0.25f * p2;
  const float ps = fmaf(px, s0, fmaf(py, s1, pz * s2));
  const float k1 = p0 * p0 - p2;
  const float k2 = 2.0f * (ps + p0);
  const float inv_den = ptx_rcp(fmaf(2.0f * p0, ps, p0 * p0 + p2));
  o0 = fmaf(k1, s0, k2 * px) * inv_den;
  o1 = fmaf(k1, s1, k2 * py) * inv_den;
  o2 = fmaf(k1, s2, k2 * pz) * inv_den;
}

// Exact 3D Hyperbolic Poincare Ball B^3_{c_h} v2 (type 13: poincare_h3)
//   Branchless algebraic squash sc(u)=rsqrt(1+(25/9)*u) (0 tanh, 0 sqrt, 0 Horner, 0 branch!)
//   + conformal pre-damping x_tilde=x/(1+0.15*c*x^2) (trapping ball c*x^2<0.9178, 1/den<4.09x!)
__device__ __forceinline__ float d_poincare_scale_ptx(float u) {
  return rsqrtf(fmaf(mg_ctrl::kCtrlPoincareInvR2, u, 1.0f));
}

__device__ __forceinline__ void d_poincare_h3_fwd_ptx(
    float x0, float x1, float x2,
    float b0, float b1, float b2,
    float c,
    float& o0, float& o1, float& o2) {
  const float b2_sq   = fmaf(b0, b0, fmaf(b1, b1, b2 * b2));
  const float sc      = d_poincare_scale_ptx(c * b2_sq);
  const float v0      = sc * b0, v1 = sc * b1, v2 = sc * b2;

  const float x2_sq   = fmaf(x0, x0, fmaf(x1, x1, x2 * x2));
  const float inv_d   = ptx_rcp(fmaf(mg_ctrl::kCtrlPoincareDamp * c, x2_sq, 1.0f));
  const float xt0     = inv_d * x0, xt1 = inv_d * x1, xt2 = inv_d * x2;
  const float xt2_sq  = x2_sq * inv_d * inv_d;
  const float v2_sq   = fmaf(v0, v0, fmaf(v1, v1, v2 * v2));
  const float xv      = fmaf(xt0, v0, fmaf(xt1, v1, xt2 * v2));
  const float cxt2    = c * xt2_sq;
  const float cv2     = c * v2_sq;
  const float two_cxv = 2.0f * c * xv;
  const float c1      = 1.0f + two_cxv + cv2;
  const float c2      = 1.0f - cxt2;
  const float inv_den = ptx_rcp(fmaf(cxt2, cv2, 1.0f + two_cxv));
  o0 = fmaf(c1, xt0, c2 * v0) * inv_den;
  o1 = fmaf(c1, xt1, c2 * v1) * inv_den;
  o2 = fmaf(c1, xt2, c2 * v2) * inv_den;
}

// Warp-parallel SMEM Pre-RMSNorm for `hybrid_conv_vit` (type 7; 0 B stack, 8 warps across kN sites!)
template <int kN, int kD, int kDPad, int kUStride, bool kWriteF32>
__device__ __forceinline__ void rmsnorm_smem_all(
    float* s_state, const float* g, __half* s_u, int wid, int lane) {
  constexpr float kInvD = 1.0f / float(kD);
  for (int sq = wid; sq < kN; sq += 8) {
    float* xs = s_state + sq * kD;
    float sq_sum = 0.0f;
    for (int d = lane; d < kD; d += 32) {
      const float v = xs[d];
      sq_sum = fmaf(v, v, sq_sum);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq_sum += __shfl_xor_sync(0xFFFFFFFFu, sq_sum, off);
    const float inv = rsqrtf(sq_sum * kInvD + 1e-6f);
    if constexpr (kWriteF32) {
      for (int d = lane; d < kD; d += 32) {
        xs[d] = xs[d] * inv * __ldg(g + d);
      }
    } else {
      __half* us = s_u + sq * kUStride;
      for (int d = lane; d < kD; d += 32) {
        us[d] = __float2half(xs[d] * inv * __ldg(g + d));
      }
      if constexpr (kDPad > kD) {
        for (int d = kD + lane; d < kDPad; d += 32) us[d] = __float2half(0.0f);
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Device Parameter Bundle (100% Read-Only L1/L2 Pointers!)
// -----------------------------------------------------------------------------
struct MobiusDeviceWeights {
  int K = 8;
  int d_ff = 102;
  int d_ff_pad = 112;   // ceil(d_ff / 16) * 16
  int h_stride = 120;   // d_ff_pad + 8 (0 bank conflicts!)
  int n_ff_tiles = 14;  // d_ff_pad / 8
  int n_ff_k16 = 7;     // d_ff_pad / 16
  int rel_bins = 0;
  int dist_bins = 0;

  // Flat exact-quantized FP32 parameter vector
  const float* p_f32 = nullptr;

  int off_w_in = 0;
  int off_b_in = 0;
  int off_g_a = 0;
  int off_w_dw5 = 0;
  int off_e_rel = -1;
  int off_w_se1 = 0;
  int off_b_se1 = 0;
  int off_w_se2 = 0;
  int off_b_se2 = 0;
  int off_g_m = 0;
  int off_a_teth = -1;   // mobius_s2 only
  int off_b_mix  = -1;   // mobius_s2 only
  int off_flq_a  = -1;   // flq_a (12, 13) OR alpha_a (7)
  int off_g_fin  = 0;
  int off_sa     = -1;   // poincare_h3 v2 / wcycle per-tick input gain s_a[K]
  int off_sm     = -1;   // poincare_h3 v2 / wcycle per-tick input gain s_m[K]

  // Layer-2 Crystallized Poincare W-Cycle (`type 15: poincare_wcycle_l2`) metadata & pointers
  int K_m           = 0;
  int mac_bins      = 0;
  int off_e_mac     = -1;
  int off_g_mac     = -1;
  int off_s_mac     = -1;
  int off_flq_mac   = -1;
  int off_flq_fb    = -1;
  int off_flq_r2    = -1;
  int off_g_fin_mac = -1;
  int off_g_pm      = -1;

  // Pre-computed / transposed tensors
  const float*    w_dw5_T     = nullptr;  // [25, D] coalesced (pre-expanded from W_st*B_st for type 15!)
  const float*    c_curv      = nullptr;  // [H_spin]: 0.25*sigmoid(kap[h])
  const float*    c_curv_mac  = nullptr;  // [H_spin]: 0.25*sigmoid(kap_mac[h]) (type 15)
  const uint32_t* w_pw_i8     = nullptr;  // [DPad/8, DPad/16, 32]
  const float*    s_pw        = nullptr;  // [DPad]
  const uint32_t* w_qkv_i8    = nullptr;  // [HGroups, 3*HChunk, DPad/16, 32]
  const float*    s_qkv       = nullptr;  // [HGroups, 3*HChunk*8]
  const float*    s_mqkv      = nullptr;  // [HGroups, 3*HChunk*8]: s_qkv * g_mqkv (type 15 shared QKV!)
  const uint32_t* w_o_i8      = nullptr;  // [HGroups, DPad/8, DaChkPad/16, 32]
  const float*    s_wo        = nullptr;  // [DPad]
  const uint32_t* w_gate_i8   = nullptr;  // [n_ff_tiles, DPad/16, 32]
  const float*    s_gate      = nullptr;  // [d_ff_pad]
  const uint32_t* w_up_i8     = nullptr;  // [n_ff_tiles, DPad/16, 32]
  const float*    s_up        = nullptr;  // [d_ff_pad]
  const uint32_t* w_dn_i8     = nullptr;  // [DPad/8, n_ff_k16, 32]
  const float*    flq_m_eff   = nullptr;  // [K, DPad]: s_dn[d] * (flq_m[k,d] or alpha_m[k,d])

  // Transposed Attention geometry LUTs ([j * N + i] for 100% coalesced warp loads!)
  const uint16_t* rel_lut_T   = nullptr;
  const uint16_t* dist_bin_T  = nullptr;
  const float4*   loxo_lut    = nullptr;

  // W-Cycle Macro Grid CSR & Transposed Orbit LUT ([j * M + i] coalesced!)
  const uint8_t*  reg_of      = nullptr;  // [N]
  const uint8_t*  reg_off     = nullptr;  // [M + 1]
  const uint8_t*  reg_sites   = nullptr;  // [N]
  const float*    reg_inv_cnt = nullptr;  // [M]
  const uint16_t* mac_orb_T   = nullptr;  // [M * M]

  ctrl_gpu_detail::ReadoutOffsets ro{};
};

__host__ __device__ __forceinline__ size_t Align16(size_t x) {
  return (x + 15u) & ~size_t(15u);
}

// Compile-time head-chunk helper: 4 heads/chunk whenever H >= 8 (shrinks s_qkv 2x-3x on 130K/256K!)
template <int kH>
__host__ __device__ constexpr int HeadChunkFor() {
  return (kH >= 8 && (kH % 4 == 0)) ? 4 : kH;
}

// Compile-time Macro region count: 16 (4x4) for Chess 8x8, 9 (3x3) for Go9/Hex9/Hex11!
template <int kR, int kC>
__host__ __device__ constexpr int MacroMFor() {
  return (kR == 8 && kC == 8) ? 16 : 9;
}

// Whether mobius_s2 keeps s_t0 in SMEM (false ONLY on giant 130K Go9/Hex9 & 256K Chess where L2 d_t0 saves 15-18 KiB!)
template <int kR, int kC, int kD, int kArchMode>
__host__ __device__ constexpr bool T0InSmemFor() {
  if constexpr (kArchMode != 0) return false;
  else if constexpr (kD >= 144 || (kR * kC >= 81 && kD >= 96)) return false;
  else return true;
}

// Whether poincare_wcycle_l2 keeps persistent FP32 M_cur in SMEM (true on 32K/60K/130K, L2 spill-only on 256K D=144!)
template <int kD, int kArchMode>
__host__ __device__ constexpr bool McurInSmemFor() {
  return (kArchMode == 3 && kD < 144);
}

template <int kR, int kC, int kD, int kH, int kDh, int kSeR, bool kLoxo, int kArchMode>
struct FusedSmemLayout {
  static constexpr int  kN           = kR * kC;
  static constexpr int  kM           = MacroMFor<kR, kC>();
  static constexpr int  kDPad        = ((kD + 15) / 16) * 16;
  static constexpr int  kUStride     = kDPad + 8;
  static constexpr int  kHChunk      = HeadChunkFor<kH>();
  static constexpr int  kHGroups     = kH / kHChunk;
  static constexpr int  kDaChk       = kHChunk * kDh;
  static constexpr int  kDaChkPad    = ((kDaChk + 15) / 16) * 16;
  static constexpr int  kOChkStride  = kDaChkPad + 8;
  static constexpr bool kT0InSmem    = T0InSmemFor<kR, kC, kD, kArchMode>();
  static constexpr bool kMcurInSmem  = McurInSmemFor<kD, kArchMode>();

  size_t off_state;
  size_t off_t0;
  size_t off_mcur;
  size_t off_u;
  size_t off_gap;
  size_t off_scratch;
  size_t off_qkv;
  size_t off_nju;
  size_t off_o_chunk;
  size_t off_mac_ymac;
  size_t off_mac_qkv;
  size_t off_mac_o;
  size_t off_ro_scratch;
  size_t total_bytes;

  __host__ __device__ static FusedSmemLayout Compute(int C_in, int h_stride, int val_hid,
                                                     int pol_rank, int n_promo) {
    FusedSmemLayout l{};
    size_t cur = 0;
    l.off_state = cur;
    cur = Align16(cur + size_t(kN) * size_t(kD) * sizeof(float));
    l.off_t0 = cur;
    if constexpr (kT0InSmem) {
      cur = Align16(cur + size_t(kN) * size_t(kD) * sizeof(__half));
    }
    l.off_mcur = cur;
    if constexpr (kMcurInSmem) {
      cur = Align16(cur + size_t(kM) * size_t(kD) * sizeof(float));
    }
    l.off_u = cur;
    cur = Align16(cur + size_t(kN) * size_t(kUStride) * sizeof(__half));
    l.off_gap = cur;
    cur = Align16(cur + size_t(C_in) * sizeof(float));
    l.off_scratch = cur;

    const size_t ysp_bytes  = Align16(size_t(kN) * size_t(kDPad) * sizeof(__half));
    const size_t dw_bytes   = Align16(size_t(kN) * size_t(kUStride) * sizeof(__half));
    const size_t qkv_bytes  = Align16(size_t(3 * kDaChk) * size_t(kN) * sizeof(__half));
    const size_t nju_bytes  = kLoxo ? Align16(size_t(kHChunk * kN) * sizeof(float2)) : 0u;
    const size_t ochk_bytes = (kHGroups > 1) ? Align16(size_t(kN) * size_t(kOChkStride) * sizeof(__half)) : 0u;
    const size_t mha_bytes  = qkv_bytes + nju_bytes + ochk_bytes;
    const size_t se_bytes   = Align16(size_t(4 * kD + kSeR) * sizeof(float));
    size_t sub_a_tail = (dw_bytes > mha_bytes) ? dw_bytes : mha_bytes;
    if (se_bytes > sub_a_tail) sub_a_tail = se_bytes;
    const size_t sub_a_tot  = ysp_bytes + sub_a_tail;

    const size_t sub_b_tot  = Align16(size_t(kN) * size_t(h_stride) * sizeof(__half));
    const size_t stem_tot   = Align16(size_t(kN) * size_t(C_in));
    const int aux_len = (val_hid > pol_rank ? (val_hid > n_promo ? val_hid : n_promo)
                                            : (pol_rank > n_promo ? pol_rank : n_promo));
    const size_t mcur_sc_prefix = (kArchMode == 3 && !kMcurInSmem)
        ? Align16(size_t(kM) * size_t(kD) * sizeof(float))
        : 0u;
    const size_t ro_tot = mcur_sc_prefix + Align16(size_t(3 * kD + (aux_len > 1 ? aux_len : 1)) * sizeof(float));

    const size_t mac_ymac_b = Align16(size_t(kM) * size_t(kDPad) * sizeof(__half));
    const size_t mac_qkv_b  = Align16(size_t(3 * kDaChk) * size_t(kM) * sizeof(__half));
    const size_t mac_o_b    = Align16(size_t(kM) * size_t(kOChkStride) * sizeof(__half));
    const size_t mac_tot    = (kArchMode == 3) ? (mcur_sc_prefix + mac_ymac_b + mac_qkv_b + mac_o_b) : 0u;

    size_t sc = sub_a_tot;
    if (sub_b_tot > sc) sc = sub_b_tot;
    if (stem_tot > sc)  sc = stem_tot;
    if (ro_tot > sc)    sc = ro_tot;
    if constexpr (kArchMode == 3) {
      if (mac_tot > sc) sc = mac_tot;
    }

    l.off_qkv        = l.off_scratch + ysp_bytes;
    l.off_nju        = l.off_qkv + qkv_bytes;
    l.off_o_chunk    = (kHGroups > 1) ? (l.off_nju + nju_bytes) : l.off_u;
    l.off_mac_ymac   = l.off_scratch + mcur_sc_prefix;
    l.off_mac_qkv    = l.off_mac_ymac + mac_ymac_b;
    l.off_mac_o      = l.off_mac_qkv + mac_qkv_b;
    l.off_ro_scratch = l.off_scratch + mcur_sc_prefix;
    l.total_bytes    = Align16(l.off_scratch + sc);
    return l;
  }
};

// -----------------------------------------------------------------------------
// Device Helper: Persistent-SMEM Macro Valley for `poincare_wcycle_l2` (`kArchMode == 3`)
//   Runs t = t_begin .. t_end - 1 completely inside SMEM (kMacroMTiles == 1!),
//   reusing the EXACT L1-resident shared Micro `w_qkv_i8` & `w_o_i8` weights!
// -----------------------------------------------------------------------------
template <int kM, int kD, int kH, int kDh>
__device__ __forceinline__ void run_wcycle_macro_valley(
    float* s_mcur, __half* s_u_m, __half* s_ymac, __half* s_qkv_m, __half* s_o_m,
    const MobiusDeviceWeights& w, const float* p,
    int t_begin, int t_end, int tid, int wid, int lane, int gid, int tg) {
  constexpr int kHSpin      = kD / 3;
  constexpr int kDPad       = ((kD + 15) / 16) * 16;
  constexpr int kDK16       = kDPad / 16;
  constexpr int kDNT        = kDPad / 8;
  constexpr int kUStride    = kDPad + 8;
  constexpr int kHChunk     = HeadChunkFor<kH>();
  constexpr int kHGroups    = kH / kHChunk;
  constexpr int kDaChk      = kHChunk * kDh;
  constexpr int kDaChkPad   = ((kDaChk + 15) / 16) * 16;
  constexpr int kDaChkK16   = kDaChkPad / 16;
  constexpr int kOChkStride = kDaChkPad + 8;
  constexpr int kNTChunkD   = (kDNT % 3 == 0) ? 3 : 2;
  constexpr int kNChunksD   = kDNT / kNTChunkD;
  constexpr float kInvSdh   = 0.35355339059327376f;
  constexpr float kLog2e    = 1.44269504088896341f;

  const float* g_mac = p + w.off_g_mac;

  for (int t = t_begin; t < t_end; ++t) {
    // Head-chunked Shared QKV -> Macro MHA (E_mac) -> Shared W_o -> s_ymac
    #pragma unroll
    for (int hg = 0; hg < kHGroups; ++hg) {
      const int h_off = hg * kHChunk;

      // M2A: Shared W_qkv (`m16n8k16`, M_tiles == 1!) with pre-folded `s_mqkv = s_qkv * g_mqkv`!
      {
        constexpr int kQkvNT   = 3 * kHChunk;
        constexpr int kNChunks = kQkvNT / 3;
        const uint32_t* w_qkv_hg = w.w_qkv_i8 + size_t(hg) * size_t(kQkvNT * kDK16 * 32);
        const float*    s_mq_hg  = w.s_mqkv   + size_t(hg) * size_t(kQkvNT * 8);

        for (int nc = wid; nc < kNChunks; nc += 8) {
          const int nt0 = nc * 3;
          float acc[3][4];
          #pragma unroll
          for (int c = 0; c < 3; ++c) {
            acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
          }
          #pragma unroll
          for (int kt = 0; kt < kDK16; ++kt) {
            uint32_t a0, a1, a2, a3;
            load_f16_a_tile<kM, kUStride>(s_u_m, 0, gid, tg, kt * 16, a0, a1, a2, a3);
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
              uint32_t b0, b1;
              ptx_dequant_u8x4_to_f16x2x2(__ldg(w_qkv_hg + ((nt0 + c) * kDK16 + kt) * 32 + lane), b0, b1);
              ptx_mma_m16n8k16(acc[c][0], acc[c][1], acc[c][2], acc[c][3],
                               a0, a1, a2, a3, b0, b1,
                               acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
            }
          }
          const int r0 = gid;
          const int r1 = gid + 8;
          #pragma unroll
          for (int c = 0; c < 3; ++c) {
            const int nt  = nt0 + c;
            const int col = nt * 8 + tg * 2;
            const float sc0 = __ldg(s_mq_hg + col + 0);
            const float sc1 = __ldg(s_mq_hg + col + 1);
            __half* dst_base = s_qkv_m + nt * (kM * 8);
            if (r0 < kM) {
              *reinterpret_cast<uint32_t*>(dst_base + r0 * 8 + tg * 2) =
                  ptx_pack_f16x2(acc[c][0] * sc0, acc[c][1] * sc1);
            }
            if (r1 < kM) {
              *reinterpret_cast<uint32_t*>(dst_base + r1 * 8 + tg * 2) =
                  ptx_pack_f16x2(acc[c][2] * sc0, acc[c][3] * sc1);
            }
          }
        }
        __syncthreads();
      }

      // M2B: Macro Flash MHA (1 warp per head, ALL kM<=16 queries live in lanes 0..kM-1!)
      {
        if (wid < kHChunk && lane < kM) {
          const int lh = wid;
          const int h  = h_off + lh;
          const int i  = lane;
          const __half* s_Kh = s_qkv_m + (kHChunk + lh) * (kM * 8);
          const __half* s_Vh = s_qkv_m + (2 * kHChunk + lh) * (kM * 8);

          const uint4 qv4 = *reinterpret_cast<const uint4*>(s_qkv_m + (lh * kM + i) * 8);
          const float2 q01 = __half22float2(*reinterpret_cast<const __half2*>(&qv4.x));
          const float2 q23 = __half22float2(*reinterpret_cast<const __half2*>(&qv4.y));
          const float2 q45 = __half22float2(*reinterpret_cast<const __half2*>(&qv4.z));
          const float2 q67 = __half22float2(*reinterpret_cast<const __half2*>(&qv4.w));
          const float q0 = q01.x * kInvSdh, q1 = q01.y * kInvSdh;
          const float q2 = q23.x * kInvSdh, q3 = q23.y * kInvSdh;
          const float q4 = q45.x * kInvSdh, q5 = q45.y * kInvSdh;
          const float q6 = q67.x * kInvSdh, q7 = q67.y * kInvSdh;

          float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
          float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
          float m_cur = -1e30f;
          float l_cur = 0.0f;

          const float*    emac_h = p + w.off_e_mac + h * w.mac_bins;
          const uint16_t* orb_col = w.mac_orb_T + i;

          for (int j = 0; j < kM; ++j) {
            const uint4 kv4 = *reinterpret_cast<const uint4*>(s_Kh + j * 8);
            const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.x));
            const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.y));
            const float2 k45 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.z));
            const float2 k67 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.w));

            const float dot = fmaf(q0, k01.x, fmaf(q1, k01.y, fmaf(q2, k23.x, fmaf(q3, k23.y,
                              fmaf(q4, k45.x, fmaf(q5, k45.y, fmaf(q6, k67.x, q7 * k67.y)))))));
            const float sc = dot + __ldg(emac_h + __ldg(orb_col + j * kM));

            const float m_new   = fmaxf(m_cur, sc);
            const float rescale = ptx_ex2((m_cur - m_new) * kLog2e);
            const float wt      = ptx_ex2((sc - m_new) * kLog2e);
            l_cur = fmaf(l_cur, rescale, wt);

            const uint4 vv4 = *reinterpret_cast<const uint4*>(s_Vh + j * 8);
            const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vv4.x));
            const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vv4.y));
            const float2 v45 = __half22float2(*reinterpret_cast<const __half2*>(&vv4.z));
            const float2 v67 = __half22float2(*reinterpret_cast<const __half2*>(&vv4.w));

            o0 = fmaf(o0, rescale, wt * v01.x);
            o1 = fmaf(o1, rescale, wt * v01.y);
            o2 = fmaf(o2, rescale, wt * v23.x);
            o3 = fmaf(o3, rescale, wt * v23.y);
            o4 = fmaf(o4, rescale, wt * v45.x);
            o5 = fmaf(o5, rescale, wt * v45.y);
            o6 = fmaf(o6, rescale, wt * v67.x);
            o7 = fmaf(o7, rescale, wt * v67.y);
            m_cur = m_new;
          }

          const float inv_l = ptx_rcp(l_cur);
          uint4 out4;
          out4.x = ptx_pack_f16x2(o0 * inv_l, o1 * inv_l);
          out4.y = ptx_pack_f16x2(o2 * inv_l, o3 * inv_l);
          out4.z = ptx_pack_f16x2(o4 * inv_l, o5 * inv_l);
          out4.w = ptx_pack_f16x2(o6 * inv_l, o7 * inv_l);
          *reinterpret_cast<uint4*>(s_o_m + i * kOChkStride + lh * 8) = out4;
        }
        if constexpr (kDaChkPad > kDaChk) {
          constexpr int kOTail = kDaChkPad - kDaChk;
          for (int idx = tid; idx < kM * kOTail; idx += 256) {
            const int sq = idx / kOTail;
            const int dc = kDaChk + (idx - sq * kOTail);
            s_o_m[sq * kOChkStride + dc] = __float2half(0.0f);
          }
        }
        __syncthreads();
      }

      // M2C: Shared W_o (`m16n8k16`, M_tiles == 1!): write on hg==0, += on hg>0!
      {
        const uint32_t* w_o_hg = w.w_o_i8 + size_t(hg) * size_t(kDNT * kDaChkK16 * 32);
        for (int nc = wid; nc < kNChunksD; nc += 8) {
          const int nt0 = nc * kNTChunkD;
          float acc[kNTChunkD][4];
          #pragma unroll
          for (int c = 0; c < kNTChunkD; ++c) {
            acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
          }
          #pragma unroll
          for (int kt = 0; kt < kDaChkK16; ++kt) {
            uint32_t a0, a1, a2, a3;
            load_f16_a_tile<kM, kOChkStride>(s_o_m, 0, gid, tg, kt * 16, a0, a1, a2, a3);
            #pragma unroll
            for (int c = 0; c < kNTChunkD; ++c) {
              uint32_t b0, b1;
              ptx_dequant_u8x4_to_f16x2x2(__ldg(w_o_hg + ((nt0 + c) * kDaChkK16 + kt) * 32 + lane), b0, b1);
              ptx_mma_m16n8k16(acc[c][0], acc[c][1], acc[c][2], acc[c][3],
                               a0, a1, a2, a3, b0, b1,
                               acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
            }
          }
          const int r0 = gid;
          const int r1 = gid + 8;
          #pragma unroll
          for (int c = 0; c < kNTChunkD; ++c) {
            const int col = (nt0 + c) * 8 + tg * 2;
            const float sc0 = __ldg(w.s_wo + col + 0);
            const float sc1 = __ldg(w.s_wo + col + 1);
            if (r0 < kM) {
              uint32_t* p0 = reinterpret_cast<uint32_t*>(s_ymac + r0 * kDPad + col);
              if (hg == 0) {
                *p0 = ptx_pack_f16x2(acc[c][0] * sc0, acc[c][1] * sc1);
              } else {
                const float2 loc0 = __half22float2(*reinterpret_cast<const __half2*>(p0));
                *p0 = ptx_pack_f16x2(fmaf(acc[c][0], sc0, loc0.x), fmaf(acc[c][1], sc1, loc0.y));
              }
            }
            if (r1 < kM) {
              uint32_t* p1 = reinterpret_cast<uint32_t*>(s_ymac + r1 * kDPad + col);
              if (hg == 0) {
                *p1 = ptx_pack_f16x2(acc[c][2] * sc0, acc[c][3] * sc1);
              } else {
                const float2 loc1 = __half22float2(*reinterpret_cast<const __half2*>(p1));
                *p1 = ptx_pack_f16x2(fmaf(acc[c][2], sc0, loc1.x), fmaf(acc[c][3], sc1, loc1.y));
              }
            }
          }
        }
        __syncthreads();
      }
    }

    // M2D: Macro Poincare B^3_{c_mac} Gyrovector Update + Next s_u_m
    {
      const bool write_u = (t + 1 < t_end);
      const float* flq_mt = p + w.off_flq_mac + t * kD;
      const float s_mac_next = write_u ? __ldg(p + w.off_s_mac + t + 1) : 1.0f;
      constexpr int kTotMacHeads = kM * kHSpin;
      for (int idx = tid; idx < kTotMacHeads; idx += 256) {
        const int m  = idx / kHSpin;
        const int h  = idx - m * kHSpin;
        const int d0 = h * 3;
        const int yb = m * kDPad + d0;
        const float b0 = __ldg(flq_mt + d0 + 0) * __half2float(s_ymac[yb + 0]);
        const float b1 = __ldg(flq_mt + d0 + 1) * __half2float(s_ymac[yb + 1]);
        const float b2 = __ldg(flq_mt + d0 + 2) * __half2float(s_ymac[yb + 2]);
        const int mb = m * kD + d0;
        float o0, o1, o2;
        d_poincare_h3_fwd_ptx(s_mcur[mb + 0], s_mcur[mb + 1], s_mcur[mb + 2],
                              b0, b1, b2, __ldg(w.c_curv_mac + h), o0, o1, o2);
        s_mcur[mb + 0] = o0;
        s_mcur[mb + 1] = o1;
        s_mcur[mb + 2] = o2;
        if (write_u) {
          const int ub = m * kUStride + d0;
          s_u_m[ub + 0] = __float2half((s_mac_next * __ldg(g_mac + d0 + 0)) * o0);
          s_u_m[ub + 1] = __float2half((s_mac_next * __ldg(g_mac + d0 + 1)) * o1);
          s_u_m[ub + 2] = __float2half((s_mac_next * __ldg(g_mac + d0 + 2)) * o2);
        }
      }
      if constexpr (kDPad > kD) {
        if (write_u) {
          constexpr int kTail = kDPad - kD;
          for (int idx = tid; idx < kM * kTail; idx += 256) {
            const int m  = idx / kTail;
            const int dc = kD + (idx - m * kTail);
            s_u_m[m * kUStride + dc] = __float2half(0.0f);
          }
        }
      }
      __syncthreads();
    }
  }
}

// -----------------------------------------------------------------------------
// Unified Persistent-SMEM sm_89 Tensor-Core Fused Kernel (1 CTA = 1 Board!)
//   kArchMode: 0 = mobius_s2 (12), 1 = poincare_h3 (13), 2 = hybrid_conv_vit (7),
//              3 = poincare_wcycle_l2 (15)
// -----------------------------------------------------------------------------
template <int kR, int kC, int kD, int kH, int kDh, int kSeR, bool kLoxo, int kArchMode>
__global__ __launch_bounds__(256, (kR <= 9 && kD <= 48 && kArchMode != 3) ? 2 : 1)
void k_hybrid_fused_ptx(const uint8_t* __restrict__ planes_u8,
                        MobiusDeviceWeights w,
                        __half* __restrict__ d_t0_g,
                        float* __restrict__ d_mcur_g,
                        float* __restrict__ out_logits,
                        uint16_t* __restrict__ out_factor_f16,
                        float* __restrict__ out_val,
                        float* __restrict__ out_mar,
                        float* __restrict__ out_promo,
                        int B) {
  static_assert(kD % 3 == 0, "Hybrid fused PTX requires D % 3 == 0");
  static_assert(kDh == 8, "Hybrid fused PTX requires bottleneck head dim == 8");

  constexpr int  kN           = kR * kC;
  constexpr int  kM           = MacroMFor<kR, kC>();
  constexpr int  kHSpin       = kD / 3;
  constexpr int  kDPad        = ((kD + 15) / 16) * 16;
  constexpr int  kDK16        = kDPad / 16;
  constexpr int  kDNT         = kDPad / 8;
  constexpr int  kUStride     = kDPad + 8;
  constexpr int  kHChunk      = HeadChunkFor<kH>();
  constexpr int  kHGroups     = kH / kHChunk;
  constexpr int  kDaChk       = kHChunk * kDh;
  constexpr int  kDaChkPad    = ((kDaChk + 15) / 16) * 16;
  constexpr int  kDaChkK16    = kDaChkPad / 16;
  constexpr int  kOChkStride  = kDaChkPad + 8;
  constexpr int  kMTiles      = (kN + 15) / 16;
  constexpr int  kDGroups     = (kDNT + 2) / 3;
  constexpr int  kNTChunkD    = (kDNT % 3 == 0) ? 3 : 2;
  constexpr int  kNChunksD    = kDNT / kNTChunkD;
  constexpr bool kT0InSmem    = T0InSmemFor<kR, kC, kD, kArchMode>();
  constexpr bool kMcurInSmem  = McurInSmemFor<kD, kArchMode>();
  constexpr bool kIsPoincare  = (kArchMode == 1 || kArchMode == 3);
  constexpr float kInvN       = 1.0f / float(kN);
  constexpr float kInvM       = 1.0f / float(kM);

  const int b = blockIdx.x;
  if (b >= B) return;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int gid  = lane >> 2;
  const int tg   = lane & 3;

  extern __shared__ uint8_t smem_raw[];
  const auto lay = FusedSmemLayout<kR, kC, kD, kH, kDh, kSeR, kLoxo, kArchMode>::Compute(
      w.ro.C_in, w.h_stride, w.ro.val_hid, w.ro.pol_rank, w.ro.n_promo);

  float*  s_state = reinterpret_cast<float*>(smem_raw + lay.off_state);
  __half* t0_ptr  = nullptr;
  if constexpr (kArchMode == 0) {
    t0_ptr = kT0InSmem ? reinterpret_cast<__half*>(smem_raw + lay.off_t0)
                       : (d_t0_g + size_t(b) * size_t(kN * kD));
  }
  float*  s_mcur  = nullptr;
  if constexpr (kArchMode == 3) {
    s_mcur = kMcurInSmem ? reinterpret_cast<float*>(smem_raw + lay.off_mcur)
                         : reinterpret_cast<float*>(smem_raw + lay.off_scratch);
  }
  __half* s_u     = reinterpret_cast<__half*>(smem_raw + lay.off_u);
  float*  s_gap   = reinterpret_cast<float*>(smem_raw + lay.off_gap);
  __half* s_ysp   = reinterpret_cast<__half*>(smem_raw + lay.off_scratch);
  __half* s_dw    = reinterpret_cast<__half*>(smem_raw + lay.off_qkv);
  __half* s_qkv   = reinterpret_cast<__half*>(smem_raw + lay.off_qkv);
  float2* s_nju   = reinterpret_cast<float2*>(smem_raw + lay.off_nju);
  __half* s_o     = reinterpret_cast<__half*>(smem_raw + lay.off_o_chunk);
  __half* s_h     = reinterpret_cast<__half*>(smem_raw + lay.off_scratch);

  const float* p = w.p_f32;
  const int C_in = w.ro.C_in;

  const float* g_a   = p + w.off_g_a;
  const float* g_m   = p + w.off_g_m;
  const float* g_fin = p + w.off_g_fin;

  // ===========================================================================
  // STAGE 0: Binary Input Planes -> s_gap + 1x1 Stem -> Initial State & s_u
  // ===========================================================================
  {
    const uint8_t* pb_g = planes_u8 + size_t(b) * size_t(C_in * kN);
    uint8_t* s_pl = smem_raw + lay.off_scratch;
    const int pl_bytes = C_in * kN;
    for (int i = tid; i < pl_bytes; i += 256) s_pl[i] = pb_g[i];
    __syncthreads();

    for (int c = tid; c < C_in; c += 256) {
      int sum = 0;
      const uint8_t* pc = s_pl + c * kN;
      for (int sq = 0; sq < kN; ++sq) sum += int(pc[sq]);
      s_gap[c] = float(sum) * kInvN;
    }

    const float* w_in = p + w.off_w_in;
    const float* b_in = p + w.off_b_in;

    if constexpr (kArchMode == 2) {
      // Euclidean hybrid_conv_vit: raw stem -> s_state, then exact Pre-RMSNorm(g_a) -> s_u!
      constexpr int kTot = kN * kD;
      for (int idx = tid; idx < kTot; idx += 256) {
        const int sq = idx / kD;
        const int d  = idx - sq * kD;
        float z = __ldg(b_in + d);
        const float* wd = w_in + size_t(d) * size_t(C_in);
        for (int c = 0; c < C_in; ++c) {
          if (s_pl[c * kN + sq] != 0u) z += __ldg(wd + c);
        }
        s_state[idx] = z;
      }
      __syncthreads();
      rmsnorm_smem_all<kN, kD, kDPad, kUStride, false>(s_state, g_a, s_u, wid, lane);
      __syncthreads();
    } else {
      // Manifold stem: S^2 + diag tether (kArchMode=0) OR Poincare B^3_{c_h} (kArchMode=1,3)
      const float* a_teth = (kArchMode == 0) ? (p + w.off_a_teth) : nullptr;
      const float* b_mix  = (kArchMode == 0) ? (p + w.off_b_mix)  : nullptr;
      const float  sa0    = kIsPoincare ? __ldg(p + w.off_sa) : 1.0f;
      constexpr int kTotHeads = kN * kHSpin;
      for (int idx = tid; idx < kTotHeads; idx += 256) {
        const int sq = idx / kHSpin;
        const int h  = idx - sq * kHSpin;
        const int d0 = h * 3;
        float z0 = __ldg(b_in + d0 + 0);
        float z1 = __ldg(b_in + d0 + 1);
        float z2 = __ldg(b_in + d0 + 2);
        const float* w0 = w_in + size_t(d0 + 0) * size_t(C_in);
        const float* w1 = w_in + size_t(d0 + 1) * size_t(C_in);
        const float* w2 = w_in + size_t(d0 + 2) * size_t(C_in);
        for (int c = 0; c < C_in; ++c) {
          if (s_pl[c * kN + sq] != 0u) {
            z0 += __ldg(w0 + c);
            z1 += __ldg(w1 + c);
            z2 += __ldg(w2 + c);
          }
        }
        float scale;
        if constexpr (kIsPoincare) {
          const float z2_sq = fmaf(z0, z0, fmaf(z1, z1, z2 * z2));
          scale = d_poincare_scale_ptx(__ldg(w.c_curv + h) * z2_sq);
        } else {
          scale = rsqrtf(fmaf(z0, z0, fmaf(z1, z1, fmaf(z2, z2, mg_ctrl::kCtrlS0Eps))));
        }
        const float s0 = z0 * scale, s1 = z1 * scale, s2 = z2 * scale;

        const int sb = sq * kD + d0;
        s_state[sb + 0] = s0;
        s_state[sb + 1] = s1;
        s_state[sb + 2] = s2;

        if constexpr (kArchMode == 0) {
          t0_ptr[sb + 0] = __float2half(fmaf(__ldg(a_teth + d0 + 0), s0, __ldg(b_mix + d0 + 0)));
          t0_ptr[sb + 1] = __float2half(fmaf(__ldg(a_teth + d0 + 1), s1, __ldg(b_mix + d0 + 1)));
          t0_ptr[sb + 2] = __float2half(fmaf(__ldg(a_teth + d0 + 2), s2, __ldg(b_mix + d0 + 2)));
        }

        const int ub = sq * kUStride + d0;
        if constexpr (kIsPoincare) {
          s_u[ub + 0] = __float2half((sa0 * __ldg(g_a + d0 + 0)) * s0);
          s_u[ub + 1] = __float2half((sa0 * __ldg(g_a + d0 + 1)) * s1);
          s_u[ub + 2] = __float2half((sa0 * __ldg(g_a + d0 + 2)) * s2);
        } else {
          s_u[ub + 0] = __float2half(__ldg(g_a + d0 + 0) * s0);
          s_u[ub + 1] = __float2half(__ldg(g_a + d0 + 1) * s1);
          s_u[ub + 2] = __float2half(__ldg(g_a + d0 + 2) * s2);
        }
      }

      if constexpr (kDPad > kD) {
        constexpr int kTail = kDPad - kD;
        for (int idx = tid; idx < kN * kTail; idx += 256) {
          const int sq = idx / kTail;
          const int dc = kD + (idx - sq * kTail);
          s_u[sq * kUStride + dc] = __float2half(0.0f);
        }
      }
      __syncthreads();
    }
  }

  const float* w_dw5_T = w.w_dw5_T;
  const float* w_se1   = p + w.off_w_se1;
  const float* b_se1   = p + w.off_b_se1;
  const float* w_se2   = p + w.off_w_se2;
  const float* b_se2   = p + w.off_b_se2;

  // ===========================================================================
  // K BACKBONE TICKS (100% SMEM-RESIDENT STATE, ZERO GLOBAL ROUND-TRIPS!)
  // ===========================================================================
  for (int k = 0; k < w.K; ++k) {
    // -------------------------------------------------------------------------
    // STAGE 1A: 5x5 Zero-Padded Depthwise Conv (SMEM s_u -> s_dw)
    // -------------------------------------------------------------------------
    {
      constexpr int kTot = kN * kD;
      for (int idx = tid; idx < kTot; idx += 256) {
        const int sq = idx / kD;
        const int d  = idx - sq * kD;
        const int r  = sq / kC;
        const int c  = sq - r * kC;
        float acc = 0.0f;
        #pragma unroll
        for (int ky = 0; ky < 5; ++ky) {
          const int nr = r + ky - 2;
          if (nr >= 0 && nr < kR) {
            const int row_base = nr * kC;
            #pragma unroll
            for (int kx = 0; kx < 5; ++kx) {
              const int nc = c + kx - 2;
              if (nc >= 0 && nc < kC) {
                acc = fmaf(__ldg(w_dw5_T + (ky * 5 + kx) * kD + d),
                           __half2float(s_u[(row_base + nc) * kUStride + d]),
                           acc);
              }
            }
          }
        }
        s_dw[sq * kUStride + d] = __float2half(acc);
      }
      if constexpr (kDPad > kD) {
        constexpr int kTail = kDPad - kD;
        for (int idx = tid; idx < kN * kTail; idx += 256) {
          const int sq = idx / kTail;
          const int dc = kD + (idx - sq * kTail);
          s_dw[sq * kUStride + dc] = __float2half(0.0f);
        }
      }
      __syncthreads();
    }

    // -------------------------------------------------------------------------
    // STAGE 1B: 1x1 Pointwise Conv (`m16n8k16` TC: s_dw @ W_pw^T -> s_ysp FP16)
    // -------------------------------------------------------------------------
    {
      constexpr int kJobs = kMTiles * kNChunksD;
      for (int job = wid; job < kJobs; job += 8) {
        const int mt  = job / kNChunksD;
        const int nc  = job - mt * kNChunksD;
        const int m0  = mt * 16;
        const int nt0 = nc * kNTChunkD;

        float acc[kNTChunkD][4];
        #pragma unroll
        for (int c = 0; c < kNTChunkD; ++c) {
          acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < kDK16; ++kt) {
          uint32_t a0, a1, a2, a3;
          load_f16_a_tile<kN, kUStride>(s_dw, m0, gid, tg, kt * 16, a0, a1, a2, a3);
          #pragma unroll
          for (int c = 0; c < kNTChunkD; ++c) {
            const uint32_t w4 = __ldg(w.w_pw_i8 + ((nt0 + c) * kDK16 + kt) * 32 + lane);
            uint32_t b0, b1;
            ptx_dequant_u8x4_to_f16x2x2(w4, b0, b1);
            ptx_mma_m16n8k16(acc[c][0], acc[c][1], acc[c][2], acc[c][3],
                             a0, a1, a2, a3, b0, b1,
                             acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
          }
        }
        const int r0 = m0 + gid;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int c = 0; c < kNTChunkD; ++c) {
          const int col = (nt0 + c) * 8 + tg * 2;
          const float sc0 = __ldg(w.s_pw + col + 0);
          const float sc1 = __ldg(w.s_pw + col + 1);
          if (r0 < kN) {
            *reinterpret_cast<uint32_t*>(s_ysp + r0 * kDPad + col) =
                ptx_pack_f16x2(acc[c][0] * sc0, acc[c][1] * sc1);
          }
          if (r1 < kN) {
            *reinterpret_cast<uint32_t*>(s_ysp + r1 * kDPad + col) =
                ptx_pack_f16x2(acc[c][2] * sc0, acc[c][3] * sc1);
          }
        }
      }
      __syncthreads();  // s_dw is now dead -> s_qkv reuses its memory!
    }

    // -------------------------------------------------------------------------
    // STAGE 2: Head-Chunked QKV -> Flash MHA (E_rel / Zero-logf Loxo) -> W_o += s_ysp
    //   kHGroups=1 for H<=6; kHGroups=2 for H=8 (130K); kHGroups=3 for H=12 (256K)!
    // -------------------------------------------------------------------------
    #pragma unroll
    for (int hg = 0; hg < kHGroups; ++hg) {
      const int h_off = hg * kHChunk;

      // 2A: QKV for kHChunk heads (3 * kHChunk N-tiles -> always mult of 3!)
      {
        constexpr int kQkvNT   = 3 * kHChunk;
        constexpr int kNChunks = kQkvNT / 3;
        constexpr int kJobs    = kMTiles * kNChunks;
        const uint32_t* w_qkv_hg = w.w_qkv_i8 + size_t(hg) * size_t(kQkvNT * kDK16 * 32);
        const float*    s_qkv_hg = w.s_qkv    + size_t(hg) * size_t(kQkvNT * 8);

        for (int job = wid; job < kJobs; job += 8) {
          const int mt  = job / kNChunks;
          const int nc  = job - mt * kNChunks;
          const int m0  = mt * 16;
          const int nt0 = nc * 3;

          float acc[3][4];
          #pragma unroll
          for (int c = 0; c < 3; ++c) {
            acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
          }
          #pragma unroll
          for (int kt = 0; kt < kDK16; ++kt) {
            uint32_t a0, a1, a2, a3;
            load_f16_a_tile<kN, kUStride>(s_u, m0, gid, tg, kt * 16, a0, a1, a2, a3);
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
              const uint32_t w4 = __ldg(w_qkv_hg + ((nt0 + c) * kDK16 + kt) * 32 + lane);
              uint32_t b0, b1;
              ptx_dequant_u8x4_to_f16x2x2(w4, b0, b1);
              ptx_mma_m16n8k16(acc[c][0], acc[c][1], acc[c][2], acc[c][3],
                               a0, a1, a2, a3, b0, b1,
                               acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
            }
          }
          const int r0 = m0 + gid;
          const int r1 = r0 + 8;
          #pragma unroll
          for (int c = 0; c < 3; ++c) {
            const int nt  = nt0 + c;
            const int col = nt * 8 + tg * 2;
            const float sc0 = __ldg(s_qkv_hg + col + 0);
            const float sc1 = __ldg(s_qkv_hg + col + 1);
            __half* dst_base = s_qkv + nt * (kN * 8);
            if (r0 < kN) {
              *reinterpret_cast<uint32_t*>(dst_base + r0 * 8 + tg * 2) =
                  ptx_pack_f16x2(acc[c][0] * sc0, acc[c][1] * sc1);
            }
            if (r1 < kN) {
              *reinterpret_cast<uint32_t*>(dst_base + r1 * 8 + tg * 2) =
                  ptx_pack_f16x2(acc[c][2] * sc0, acc[c][3] * sc1);
            }
          }
        }
        __syncthreads();
      }

      // 2B: Warp-Coherent Flash MHA -> s_o[kN, kOChkStride]
      {
        if constexpr (kLoxo) {
          constexpr int kTotK = kHChunk * kN;
          for (int idx = tid; idx < kTotK; idx += 256) {
            const int lh = idx / kN;
            const int j  = idx - lh * kN;
            const uint4 kv4 = *reinterpret_cast<const uint4*>(s_qkv + ((kHChunk + lh) * kN + j) * 8);
            const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.x));
            const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.y));
            const float2 k45 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.z));
            const float2 k67 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.w));
            const float ksq = fmaf(k01.x, k01.x, fmaf(k01.y, k01.y,
                              fmaf(k23.x, k23.x, fmaf(k23.y, k23.y,
                              fmaf(k45.x, k45.x, fmaf(k45.y, k45.y,
                              fmaf(k67.x, k67.x, fmaf(k67.y, k67.y, 1e-12f))))))));
            const float nj = sqrtf(ksq);
            const float uj = fminf(fmaxf(k01.x / nj, -0.999999f), 0.999999f);
            s_nju[idx] = make_float2(nj, uj);
          }
          __syncthreads();
        }

        constexpr int kQWarpsPerH = (kN + 31) / 32;
        constexpr int kMhaJobs    = kHChunk * kQWarpsPerH;
        constexpr float kInvSdh   = 0.35355339059327376f;
        constexpr float kLog2e    = 1.44269504088896341f;

        for (int job = wid; job < kMhaJobs; job += 8) {
          const int lh = job / kQWarpsPerH;
          const int qw = job - lh * kQWarpsPerH;
          const int i  = qw * 32 + lane;
          const int h  = h_off + lh;

          const __half* s_Kh = s_qkv + (kHChunk + lh) * (kN * 8);
          const __half* s_Vh = s_qkv + (2 * kHChunk + lh) * (kN * 8);

          if (i < kN) {
            const uint4 qv4 = *reinterpret_cast<const uint4*>(s_qkv + (lh * kN + i) * 8);
            const float2 q01 = __half22float2(*reinterpret_cast<const __half2*>(&qv4.x));
            const float2 q23 = __half22float2(*reinterpret_cast<const __half2*>(&qv4.y));
            const float2 q45 = __half22float2(*reinterpret_cast<const __half2*>(&qv4.z));
            const float2 q67 = __half22float2(*reinterpret_cast<const __half2*>(&qv4.w));
            const float q0 = q01.x * kInvSdh, q1 = q01.y * kInvSdh;
            const float q2 = q23.x * kInvSdh, q3 = q23.y * kInvSdh;
            const float q4 = q45.x * kInvSdh, q5 = q45.y * kInvSdh;
            const float q6 = q67.x * kInvSdh, q7 = q67.y * kInvSdh;

            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
            float m_cur = -1e30f;
            float l_cur = 0.0f;

            const uint16_t* lut_col_base = kLoxo ? (w.dist_bin_T + i) : (w.rel_lut_T + i);
            const float4*   loxo_h = kLoxo ? (w.loxo_lut + h * w.dist_bins) : nullptr;
            const float*    erel_h = kLoxo ? nullptr : (p + w.off_e_rel + h * w.rel_bins);
            const float2*   nju_h  = kLoxo ? (s_nju + lh * kN) : nullptr;

            for (int j = 0; j < kN; ++j) {
              const uint4 kv4 = *reinterpret_cast<const uint4*>(s_Kh + j * 8);
              const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.x));
              const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.y));
              const float2 k45 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.z));
              const float2 k67 = __half22float2(*reinterpret_cast<const __half2*>(&kv4.w));

              const float s_prp = fmaf(q1, k01.y, fmaf(q2, k23.x, fmaf(q3, k23.y,
                                  fmaf(q4, k45.x, fmaf(q5, k45.y, fmaf(q6, k67.x, q7 * k67.y))))));
              float sc;
              float den_w = 1.0f;
              if constexpr (kLoxo) {
                const uint16_t bin = __ldg(lut_col_base + j * kN);
                const float4 lv    = __ldg(loxo_h + bin);
                const float2 nju   = nju_h[j];
                const float den    = fmaf(nju.y, lv.x, 1.0f);
                const float inv_d  = ptx_rcp(den);
                const float a_par  = (nju.y + lv.x) * inv_d;
                const float a_prp  = lv.y * inv_d;
                sc    = fmaf(a_par, nju.x * q0, fmaf(a_prp, s_prp, lv.z));
                den_w = den;
              } else {
                sc = fmaf(q0, k01.x, s_prp) + __ldg(erel_h + __ldg(lut_col_base + j * kN));
              }

              const float m_new   = fmaxf(m_cur, sc);
              const float rescale = ptx_ex2((m_cur - m_new) * kLog2e);
              const float wt      = den_w * ptx_ex2((sc - m_new) * kLog2e);
              l_cur = fmaf(l_cur, rescale, wt);

              const uint4 vv4 = *reinterpret_cast<const uint4*>(s_Vh + j * 8);
              const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vv4.x));
              const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vv4.y));
              const float2 v45 = __half22float2(*reinterpret_cast<const __half2*>(&vv4.z));
              const float2 v67 = __half22float2(*reinterpret_cast<const __half2*>(&vv4.w));

              o0 = fmaf(o0, rescale, wt * v01.x);
              o1 = fmaf(o1, rescale, wt * v01.y);
              o2 = fmaf(o2, rescale, wt * v23.x);
              o3 = fmaf(o3, rescale, wt * v23.y);
              o4 = fmaf(o4, rescale, wt * v45.x);
              o5 = fmaf(o5, rescale, wt * v45.y);
              o6 = fmaf(o6, rescale, wt * v67.x);
              o7 = fmaf(o7, rescale, wt * v67.y);
              m_cur = m_new;
            }

            const float inv_l = ptx_rcp(l_cur);
            uint4 out4;
            out4.x = ptx_pack_f16x2(o0 * inv_l, o1 * inv_l);
            out4.y = ptx_pack_f16x2(o2 * inv_l, o3 * inv_l);
            out4.z = ptx_pack_f16x2(o4 * inv_l, o5 * inv_l);
            out4.w = ptx_pack_f16x2(o6 * inv_l, o7 * inv_l);
            *reinterpret_cast<uint4*>(s_o + i * kOChkStride + lh * 8) = out4;
          }
        }
        if constexpr (kDaChkPad > kDaChk) {
          constexpr int kOTail = kDaChkPad - kDaChk;
          for (int idx = tid; idx < kN * kOTail; idx += 256) {
            const int sq = idx / kOTail;
            const int dc = kDaChk + (idx - sq * kOTail);
            s_o[sq * kOChkStride + dc] = __float2half(0.0f);
          }
        }
        __syncthreads();
      }

      // 2C: W_o_chunk (`m16n8k16` TC: s_o @ W_o_hg^T) FUSED `+=` ONTO s_ysp!
      {
        constexpr int kJobs = kMTiles * kNChunksD;
        const uint32_t* w_o_hg = w.w_o_i8 + size_t(hg) * size_t(kDNT * kDaChkK16 * 32);
        for (int job = wid; job < kJobs; job += 8) {
          const int mt  = job / kNChunksD;
          const int nc  = job - mt * kNChunksD;
          const int m0  = mt * 16;
          const int nt0 = nc * kNTChunkD;

          float acc[kNTChunkD][4];
          #pragma unroll
          for (int c = 0; c < kNTChunkD; ++c) {
            acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
          }
          #pragma unroll
          for (int kt = 0; kt < kDaChkK16; ++kt) {
            uint32_t a0, a1, a2, a3;
            load_f16_a_tile<kN, kOChkStride>(s_o, m0, gid, tg, kt * 16, a0, a1, a2, a3);
            #pragma unroll
            for (int c = 0; c < kNTChunkD; ++c) {
              const uint32_t w4 = __ldg(w_o_hg + ((nt0 + c) * kDaChkK16 + kt) * 32 + lane);
              uint32_t b0, b1;
              ptx_dequant_u8x4_to_f16x2x2(w4, b0, b1);
              ptx_mma_m16n8k16(acc[c][0], acc[c][1], acc[c][2], acc[c][3],
                               a0, a1, a2, a3, b0, b1,
                               acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
            }
          }
          const int r0 = m0 + gid;
          const int r1 = r0 + 8;
          #pragma unroll
          for (int c = 0; c < kNTChunkD; ++c) {
            const int col = (nt0 + c) * 8 + tg * 2;
            const float sc0 = __ldg(w.s_wo + col + 0);
            const float sc1 = __ldg(w.s_wo + col + 1);
            if (r0 < kN) {
              uint32_t* p0 = reinterpret_cast<uint32_t*>(s_ysp + r0 * kDPad + col);
              const float2 loc0 = __half22float2(*reinterpret_cast<const __half2*>(p0));
              *p0 = ptx_pack_f16x2(fmaf(acc[c][0], sc0, loc0.x), fmaf(acc[c][1], sc1, loc0.y));
            }
            if (r1 < kN) {
              uint32_t* p1 = reinterpret_cast<uint32_t*>(s_ysp + r1 * kDPad + col);
              const float2 loc1 = __half22float2(*reinterpret_cast<const __half2*>(p1));
              *p1 = ptx_pack_f16x2(fmaf(acc[c][2], sc0, loc1.x), fmaf(acc[c][3], sc1, loc1.y));
            }
          }
        }
        __syncthreads();
      }
    }

    // -------------------------------------------------------------------------
    // STAGE 3: Fused GlobalPool-SE + State Update (Mobius / Poincare / Euclidean+RMSNorm) -> s_u
    // -------------------------------------------------------------------------
    {
      float* s_se_p  = reinterpret_cast<float*>(smem_raw + lay.off_qkv);
      float* s_se_h  = s_se_p + 2 * kD;
      float* s_se_gb = s_se_h + kSeR;

      for (int d = tid; d < kD; d += 256) {
        float mu = 0.0f;
        for (int sq = 0; sq < kN; ++sq) mu += __half2float(s_ysp[sq * kDPad + d]);
        mu *= kInvN;
        float var = 0.0f;
        for (int sq = 0; sq < kN; ++sq) {
          const float df = __half2float(s_ysp[sq * kDPad + d]) - mu;
          var = fmaf(df, df, var);
        }
        s_se_p[d]      = mu;
        s_se_p[kD + d] = sqrtf(var * kInvN + 1e-6f);
      }
      __syncthreads();

      if (tid < kSeR) {
        const float* wr = w_se1 + tid * (2 * kD);
        float acc = __ldg(b_se1 + tid);
        for (int j = 0; j < 2 * kD; ++j) acc = fmaf(__ldg(wr + j), s_se_p[j], acc);
        s_se_h[tid] = ptx_silu(acc);
      }
      __syncthreads();

      for (int j = tid; j < 2 * kD; j += 256) {
        const float* wj = w_se2 + j * kSeR;
        float acc = __ldg(b_se2 + j);
        #pragma unroll
        for (int r = 0; r < kSeR; ++r) acc = fmaf(__ldg(wj + r), s_se_h[r], acc);
        s_se_gb[j] = (j < kD) ? (2.0f * ptx_rcp(1.0f + expf(-acc))) : acc;
      }
      __syncthreads();

      const float* flq_ak = p + w.off_flq_a + k * kD;
      if constexpr (kArchMode == 2) {
        // Euclidean hybrid_conv_vit: LayerScale residual add -> Pre-RMSNorm(g_m) -> s_u!
        constexpr int kTot = kN * kD;
        for (int idx = tid; idx < kTot; idx += 256) {
          const int sq = idx / kD;
          const int d  = idx - sq * kD;
          const float y_se = fmaf(__half2float(s_ysp[sq * kDPad + d]), s_se_gb[d], s_se_gb[kD + d]);
          s_state[idx] = fmaf(__ldg(flq_ak + d), y_se, s_state[idx]);
        }
        __syncthreads();
        rmsnorm_smem_all<kN, kD, kDPad, kUStride, false>(s_state, g_m, s_u, wid, lane);
        __syncthreads();
      } else {
        const float sm_k = kIsPoincare ? __ldg(p + w.off_sm + k) : 1.0f;
        constexpr int kTotHeads = kN * kHSpin;
        for (int idx = tid; idx < kTotHeads; idx += 256) {
          const int sq = idx / kHSpin;
          const int h  = idx - sq * kHSpin;
          const int d0 = h * 3;
          const int yb = sq * kDPad + d0;
          const float y0 = __half2float(s_ysp[yb + 0]);
          const float y1 = __half2float(s_ysp[yb + 1]);
          const float y2 = __half2float(s_ysp[yb + 2]);

          const float b0 = __ldg(flq_ak + d0 + 0) * fmaf(y0, s_se_gb[d0 + 0], s_se_gb[kD + d0 + 0]);
          const float b1 = __ldg(flq_ak + d0 + 1) * fmaf(y1, s_se_gb[d0 + 1], s_se_gb[kD + d0 + 1]);
          const float b2 = __ldg(flq_ak + d0 + 2) * fmaf(y2, s_se_gb[d0 + 2], s_se_gb[kD + d0 + 2]);

          const int sb = sq * kD + d0;
          float o0, o1, o2;
          if constexpr (kIsPoincare) {
            d_poincare_h3_fwd_ptx(s_state[sb + 0], s_state[sb + 1], s_state[sb + 2],
                                  b0, b1, b2, __ldg(w.c_curv + h), o0, o1, o2);
          } else {
            d_s2_mobius_pure_ptx(s_state[sb + 0], s_state[sb + 1], s_state[sb + 2],
                                 b0, b1, b2, o0, o1, o2);
          }
          s_state[sb + 0] = o0;
          s_state[sb + 1] = o1;
          s_state[sb + 2] = o2;

          const int ub = sq * kUStride + d0;
          if constexpr (kIsPoincare) {
            s_u[ub + 0] = __float2half((sm_k * __ldg(g_m + d0 + 0)) * o0);
            s_u[ub + 1] = __float2half((sm_k * __ldg(g_m + d0 + 1)) * o1);
            s_u[ub + 2] = __float2half((sm_k * __ldg(g_m + d0 + 2)) * o2);
          } else {
            s_u[ub + 0] = __float2half(__ldg(g_m + d0 + 0) * o0);
            s_u[ub + 1] = __float2half(__ldg(g_m + d0 + 1) * o1);
            s_u[ub + 2] = __float2half(__ldg(g_m + d0 + 2) * o2);
          }
        }
        if constexpr (kDPad > kD) {
          constexpr int kTail = kDPad - kD;
          for (int idx = tid; idx < kN * kTail; idx += 256) {
            const int sq = idx / kTail;
            const int dc = kD + (idx - sq * kTail);
            s_u[sq * kUStride + dc] = __float2half(0.0f);
          }
        }
        __syncthreads();
      }
    }

    // -------------------------------------------------------------------------
    // STAGE 4: Fused SwiGLU (`m16n8k16` TC: W_gate & W_up paired + SiLU(g)*u -> s_h)
    // -------------------------------------------------------------------------
    {
      const int n_ff_pairs = w.n_ff_tiles >> 1;
      const int jobs       = kMTiles * n_ff_pairs;
      const int h_stride   = w.h_stride;
      for (int job = wid; job < jobs; job += 8) {
        const int mt  = job / n_ff_pairs;
        const int np  = job - mt * n_ff_pairs;
        const int m0  = mt * 16;
        const int nt0 = np * 2;
        const int nt1 = nt0 + 1;

        float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
        float u00 = 0.0f, u01 = 0.0f, u02 = 0.0f, u03 = 0.0f;
        float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
        float u10 = 0.0f, u11 = 0.0f, u12 = 0.0f, u13 = 0.0f;

        #pragma unroll
        for (int kt = 0; kt < kDK16; ++kt) {
          uint32_t a0, a1, a2, a3, b0, b1;
          load_f16_a_tile<kN, kUStride>(s_u, m0, gid, tg, kt * 16, a0, a1, a2, a3);

          ptx_dequant_u8x4_to_f16x2x2(__ldg(w.w_gate_i8 + (nt0 * kDK16 + kt) * 32 + lane), b0, b1);
          ptx_mma_m16n8k16(g00, g01, g02, g03, a0, a1, a2, a3, b0, b1, g00, g01, g02, g03);

          ptx_dequant_u8x4_to_f16x2x2(__ldg(w.w_up_i8   + (nt0 * kDK16 + kt) * 32 + lane), b0, b1);
          ptx_mma_m16n8k16(u00, u01, u02, u03, a0, a1, a2, a3, b0, b1, u00, u01, u02, u03);

          ptx_dequant_u8x4_to_f16x2x2(__ldg(w.w_gate_i8 + (nt1 * kDK16 + kt) * 32 + lane), b0, b1);
          ptx_mma_m16n8k16(g10, g11, g12, g13, a0, a1, a2, a3, b0, b1, g10, g11, g12, g13);

          ptx_dequant_u8x4_to_f16x2x2(__ldg(w.w_up_i8   + (nt1 * kDK16 + kt) * 32 + lane), b0, b1);
          ptx_mma_m16n8k16(u10, u11, u12, u13, a0, a1, a2, a3, b0, b1, u10, u11, u12, u13);
        }

        const int r0 = m0 + gid;
        const int r1 = r0 + 8;
        const int c0 = nt0 * 8 + tg * 2;
        const int c1 = nt1 * 8 + tg * 2;

        const float sg00 = __ldg(w.s_gate + c0 + 0), sg01 = __ldg(w.s_gate + c0 + 1);
        const float su00 = __ldg(w.s_up   + c0 + 0), su01 = __ldg(w.s_up   + c0 + 1);
        const float sg10 = __ldg(w.s_gate + c1 + 0), sg11 = __ldg(w.s_gate + c1 + 1);
        const float su10 = __ldg(w.s_up   + c1 + 0), su11 = __ldg(w.s_up   + c1 + 1);

        if (r0 < kN) {
          *reinterpret_cast<uint32_t*>(s_h + r0 * h_stride + c0) =
              ptx_pack_f16x2(ptx_silu(g00 * sg00) * (u00 * su00),
                             ptx_silu(g01 * sg01) * (u01 * su01));
          *reinterpret_cast<uint32_t*>(s_h + r0 * h_stride + c1) =
              ptx_pack_f16x2(ptx_silu(g10 * sg10) * (u10 * su10),
                             ptx_silu(g11 * sg11) * (u11 * su11));
        }
        if (r1 < kN) {
          *reinterpret_cast<uint32_t*>(s_h + r1 * h_stride + c0) =
              ptx_pack_f16x2(ptx_silu(g02 * sg00) * (u02 * su00),
                             ptx_silu(g03 * sg01) * (u03 * su01));
          *reinterpret_cast<uint32_t*>(s_h + r1 * h_stride + c1) =
              ptx_pack_f16x2(ptx_silu(g12 * sg10) * (u12 * su10),
                             ptx_silu(g13 * sg11) * (u13 * su11));
        }
      }
      __syncthreads();
    }

    // -------------------------------------------------------------------------
    // STAGE 5: Fused W_dn (`m16n8k16` TC) + State Update -> Next s_u / Final s_state
    // -------------------------------------------------------------------------
    {
      const bool is_last = (k + 1 == w.K);
      const bool wc_mid  = (kArchMode == 3) && (k + 1 == (w.K >> 1));
      const bool write_u = !is_last && !wc_mid;
      const float* flq_meff_k = w.flq_m_eff + k * kDPad;
      const float* g_next = is_last ? g_fin : g_a;
      const float  s_next = (kIsPoincare && !is_last) ? __ldg(p + w.off_sa + k + 1) : 1.0f;
      const int n_ff_k16 = w.n_ff_k16;
      const int h_stride = w.h_stride;

      if constexpr (kArchMode == 2) {
        // Euclidean hybrid_conv_vit: direct in-place LayerScale residual add -> Pre-RMSNorm!
        constexpr int kJobs = kMTiles * kNChunksD;
        for (int job = wid; job < kJobs; job += 8) {
          const int mt  = job / kNChunksD;
          const int nc  = job - mt * kNChunksD;
          const int m0  = mt * 16;
          const int nt0 = nc * kNTChunkD;

          float acc[kNTChunkD][4];
          #pragma unroll
          for (int c = 0; c < kNTChunkD; ++c) {
            acc[c][0] = 0.0f; acc[c][1] = 0.0f; acc[c][2] = 0.0f; acc[c][3] = 0.0f;
          }
          for (int kt = 0; kt < n_ff_k16; ++kt) {
            uint32_t a0, a1, a2, a3;
            load_f16_a_tile_dyn<kN>(s_h, h_stride, m0, gid, tg, kt * 16, a0, a1, a2, a3);
            #pragma unroll
            for (int c = 0; c < kNTChunkD; ++c) {
              uint32_t b0, b1;
              ptx_dequant_u8x4_to_f16x2x2(__ldg(w.w_dn_i8 + ((nt0 + c) * n_ff_k16 + kt) * 32 + lane), b0, b1);
              ptx_mma_m16n8k16(acc[c][0], acc[c][1], acc[c][2], acc[c][3],
                               a0, a1, a2, a3, b0, b1,
                               acc[c][0], acc[c][1], acc[c][2], acc[c][3]);
            }
          }
          const int r0 = m0 + gid;
          const int r1 = r0 + 8;
          #pragma unroll
          for (int c = 0; c < kNTChunkD; ++c) {
            const int col = (nt0 + c) * 8 + tg * 2;
            const float sc0 = __ldg(flq_meff_k + col + 0);
            const float sc1 = __ldg(flq_meff_k + col + 1);
            if (col < kD) {
              if (r0 < kN) s_state[r0 * kD + col + 0] = fmaf(acc[c][0], sc0, s_state[r0 * kD + col + 0]);
              if (r1 < kN) s_state[r1 * kD + col + 0] = fmaf(acc[c][2], sc0, s_state[r1 * kD + col + 0]);
            }
            if (col + 1 < kD) {
              if (r0 < kN) s_state[r0 * kD + col + 1] = fmaf(acc[c][1], sc1, s_state[r0 * kD + col + 1]);
              if (r1 < kN) s_state[r1 * kD + col + 1] = fmaf(acc[c][3], sc1, s_state[r1 * kD + col + 1]);
            }
          }
        }
        __syncthreads();
        if (is_last) {
          rmsnorm_smem_all<kN, kD, kDPad, kUStride, true>(s_state, g_fin, nullptr, wid, lane);
        } else {
          rmsnorm_smem_all<kN, kD, kDPad, kUStride, false>(s_state, g_a, s_u, wid, lane);
        }
        __syncthreads();
      } else {
        // Manifold (kArchMode=0 mobius_s2, kArchMode=1 poincare_h3): 0-SMEM 3-tile __shfl_sync!
        const int base = gid * 4;
        const int l_p0 = base + ((tg * 3) & 3);
        const int l_p1 = base + ((tg * 3 + 1) & 3);
        const int l_p2 = base + ((tg * 3 + 2) & 3);

        constexpr int kJobs = kMTiles * kDGroups;
        for (int job = wid; job < kJobs; job += 8) {
          const int mt  = job / kDGroups;
          const int grp = job - mt * kDGroups;
          const int m0  = mt * 16;
          const int nt0 = grp * 3;
          const bool has_t1 = (nt0 + 1 < kDNT);
          const bool has_t2 = (nt0 + 2 < kDNT);

          float bm00 = 0.0f, bm01 = 0.0f, bm02 = 0.0f, bm03 = 0.0f;
          float bm10 = 0.0f, bm11 = 0.0f, bm12 = 0.0f, bm13 = 0.0f;
          float bm20 = 0.0f, bm21 = 0.0f, bm22 = 0.0f, bm23 = 0.0f;

          for (int kt = 0; kt < n_ff_k16; ++kt) {
            uint32_t a0, a1, a2, a3, b0, b1;
            load_f16_a_tile_dyn<kN>(s_h, h_stride, m0, gid, tg, kt * 16, a0, a1, a2, a3);

            ptx_dequant_u8x4_to_f16x2x2(__ldg(w.w_dn_i8 + ((nt0 + 0) * n_ff_k16 + kt) * 32 + lane), b0, b1);
            ptx_mma_m16n8k16(bm00, bm01, bm02, bm03, a0, a1, a2, a3, b0, b1, bm00, bm01, bm02, bm03);

            if (has_t1) {
              ptx_dequant_u8x4_to_f16x2x2(__ldg(w.w_dn_i8 + ((nt0 + 1) * n_ff_k16 + kt) * 32 + lane), b0, b1);
              ptx_mma_m16n8k16(bm10, bm11, bm12, bm13, a0, a1, a2, a3, b0, b1, bm10, bm11, bm12, bm13);
            }
            if (has_t2) {
              ptx_dequant_u8x4_to_f16x2x2(__ldg(w.w_dn_i8 + ((nt0 + 2) * n_ff_k16 + kt) * 32 + lane), b0, b1);
              ptx_mma_m16n8k16(bm20, bm21, bm22, bm23, a0, a1, a2, a3, b0, b1, bm20, bm21, bm22, bm23);
            }
          }

          const int col0 = (nt0 + 0) * 8 + tg * 2;
          const float s00 = __ldg(flq_meff_k + col0 + 0), s01 = __ldg(flq_meff_k + col0 + 1);
          bm00 *= s00; bm01 *= s01; bm02 *= s00; bm03 *= s01;
          if (has_t1) {
            const int col1 = (nt0 + 1) * 8 + tg * 2;
            const float s10 = __ldg(flq_meff_k + col1 + 0), s11 = __ldg(flq_meff_k + col1 + 1);
            bm10 *= s10; bm11 *= s11; bm12 *= s10; bm13 *= s11;
          }
          if (has_t2) {
            const int col2 = (nt0 + 2) * 8 + tg * 2;
            const float s20 = __ldg(flq_meff_k + col2 + 0), s21 = __ldg(flq_meff_k + col2 + 1);
            bm20 *= s20; bm21 *= s21; bm22 *= s20; bm23 *= s21;
          }

          const int h_base = grp * 8;
          const int ha = h_base + tg * 2;
          const int hb = ha + 1;

          #pragma unroll
          for (int r_idx = 0; r_idx < 2; ++r_idx) {
            const int sq = m0 + gid + r_idx * 8;
            const float v00 = (r_idx == 0) ? bm00 : bm02;
            const float v01 = (r_idx == 0) ? bm01 : bm03;
            const float v10 = (r_idx == 0) ? bm10 : bm12;
            const float v11 = (r_idx == 0) ? bm11 : bm13;
            const float v20 = (r_idx == 0) ? bm20 : bm22;
            const float v21 = (r_idx == 0) ? bm21 : bm23;

            const float t0p0_0 = __shfl_sync(0xFFFFFFFFu, v00, l_p0);
            const float t0p0_1 = __shfl_sync(0xFFFFFFFFu, v01, l_p0);
            const float t1p0_0 = __shfl_sync(0xFFFFFFFFu, v10, l_p0);
            const float t1p0_1 = __shfl_sync(0xFFFFFFFFu, v11, l_p0);
            const float t2p0_0 = __shfl_sync(0xFFFFFFFFu, v20, l_p0);
            const float t2p0_1 = __shfl_sync(0xFFFFFFFFu, v21, l_p0);

            const float t0p1_0 = __shfl_sync(0xFFFFFFFFu, v00, l_p1);
            const float t0p1_1 = __shfl_sync(0xFFFFFFFFu, v01, l_p1);
            const float t1p1_0 = __shfl_sync(0xFFFFFFFFu, v10, l_p1);
            const float t1p1_1 = __shfl_sync(0xFFFFFFFFu, v11, l_p1);
            const float t2p1_0 = __shfl_sync(0xFFFFFFFFu, v20, l_p1);
            const float t2p1_1 = __shfl_sync(0xFFFFFFFFu, v21, l_p1);

            const float t0p2_0 = __shfl_sync(0xFFFFFFFFu, v00, l_p2);
            const float t0p2_1 = __shfl_sync(0xFFFFFFFFu, v01, l_p2);
            const float t1p2_0 = __shfl_sync(0xFFFFFFFFu, v10, l_p2);
            const float t1p2_1 = __shfl_sync(0xFFFFFFFFu, v11, l_p2);
            const float t2p2_0 = __shfl_sync(0xFFFFFFFFu, v20, l_p2);
            const float t2p2_1 = __shfl_sync(0xFFFFFFFFu, v21, l_p2);

            if (sq < kN) {
              const float ma0 = (tg <= 1) ? t0p0_0 : ((tg == 2) ? t1p0_0 : t2p0_0);
              const float ma1 = (tg <= 1) ? t0p0_1 : ((tg == 2) ? t1p0_1 : t2p0_1);
              const float ma2 = (tg == 0) ? t0p1_0 : ((tg <= 2) ? t1p1_0 : t2p1_0);
              const float mb0 = (tg == 0) ? t0p1_1 : ((tg <= 2) ? t1p1_1 : t2p1_1);
              const float mb1 = (tg == 0) ? t0p2_0 : ((tg == 1) ? t1p2_0 : t2p2_0);
              const float mb2 = (tg == 0) ? t0p2_1 : ((tg == 1) ? t1p2_1 : t2p2_1);

              if (ha < kHSpin) {
                const int da = ha * 3;
                const int sb = sq * kD + da;
                float o0, o1, o2;
                if constexpr (kIsPoincare) {
                  d_poincare_h3_fwd_ptx(s_state[sb + 0], s_state[sb + 1], s_state[sb + 2],
                                        ma0, ma1, ma2, __ldg(w.c_curv + ha), o0, o1, o2);
                } else {
                  const float ba0 = ma0 + __half2float(t0_ptr[sb + 0]);
                  const float ba1 = ma1 + __half2float(t0_ptr[sb + 1]);
                  const float ba2 = ma2 + __half2float(t0_ptr[sb + 2]);
                  d_s2_mobius_pure_ptx(s_state[sb + 0], s_state[sb + 1], s_state[sb + 2],
                                       ba0, ba1, ba2, o0, o1, o2);
                }
                if constexpr (kArchMode == 3) {
                  s_state[sb + 0] = o0;
                  s_state[sb + 1] = o1;
                  s_state[sb + 2] = o2;
                  if (write_u) {
                    const int ub = sq * kUStride + da;
                    s_u[ub + 0] = __float2half((s_next * __ldg(g_a + da + 0)) * o0);
                    s_u[ub + 1] = __float2half((s_next * __ldg(g_a + da + 1)) * o1);
                    s_u[ub + 2] = __float2half((s_next * __ldg(g_a + da + 2)) * o2);
                  }
                } else {
                  const float gn0 = (kArchMode == 1) ? (s_next * __ldg(g_next + da + 0)) : __ldg(g_next + da + 0);
                  const float gn1 = (kArchMode == 1) ? (s_next * __ldg(g_next + da + 1)) : __ldg(g_next + da + 1);
                  const float gn2 = (kArchMode == 1) ? (s_next * __ldg(g_next + da + 2)) : __ldg(g_next + da + 2);
                  if (is_last) {
                    s_state[sb + 0] = gn0 * o0;
                    s_state[sb + 1] = gn1 * o1;
                    s_state[sb + 2] = gn2 * o2;
                  } else {
                    s_state[sb + 0] = o0;
                    s_state[sb + 1] = o1;
                    s_state[sb + 2] = o2;
                    const int ub = sq * kUStride + da;
                    s_u[ub + 0] = __float2half(gn0 * o0);
                    s_u[ub + 1] = __float2half(gn1 * o1);
                    s_u[ub + 2] = __float2half(gn2 * o2);
                  }
                }
              }
              if (hb < kHSpin) {
                const int db = hb * 3;
                const int sb = sq * kD + db;
                float o0, o1, o2;
                if constexpr (kIsPoincare) {
                  d_poincare_h3_fwd_ptx(s_state[sb + 0], s_state[sb + 1], s_state[sb + 2],
                                        mb0, mb1, mb2, __ldg(w.c_curv + hb), o0, o1, o2);
                } else {
                  const float bb0 = mb0 + __half2float(t0_ptr[sb + 0]);
                  const float bb1 = mb1 + __half2float(t0_ptr[sb + 1]);
                  const float bb2 = mb2 + __half2float(t0_ptr[sb + 2]);
                  d_s2_mobius_pure_ptx(s_state[sb + 0], s_state[sb + 1], s_state[sb + 2],
                                       bb0, bb1, bb2, o0, o1, o2);
                }
                if constexpr (kArchMode == 3) {
                  s_state[sb + 0] = o0;
                  s_state[sb + 1] = o1;
                  s_state[sb + 2] = o2;
                  if (write_u) {
                    const int ub = sq * kUStride + db;
                    s_u[ub + 0] = __float2half((s_next * __ldg(g_a + db + 0)) * o0);
                    s_u[ub + 1] = __float2half((s_next * __ldg(g_a + db + 1)) * o1);
                    s_u[ub + 2] = __float2half((s_next * __ldg(g_a + db + 2)) * o2);
                  }
                } else {
                  const float gn0 = (kArchMode == 1) ? (s_next * __ldg(g_next + db + 0)) : __ldg(g_next + db + 0);
                  const float gn1 = (kArchMode == 1) ? (s_next * __ldg(g_next + db + 1)) : __ldg(g_next + db + 1);
                  const float gn2 = (kArchMode == 1) ? (s_next * __ldg(g_next + db + 2)) : __ldg(g_next + db + 2);
                  if (is_last) {
                    s_state[sb + 0] = gn0 * o0;
                    s_state[sb + 1] = gn1 * o1;
                    s_state[sb + 2] = gn2 * o2;
                  } else {
                    s_state[sb + 0] = o0;
                    s_state[sb + 1] = o1;
                    s_state[sb + 2] = o2;
                    const int ub = sq * kUStride + db;
                    s_u[ub + 0] = __float2half(gn0 * o0);
                    s_u[ub + 1] = __float2half(gn1 * o1);
                    s_u[ub + 2] = __float2half(gn2 * o2);
                  }
                }
              }
            }
          }
        }
        if constexpr (kDPad > kD) {
          if (write_u) {
            constexpr int kTail = kDPad - kD;
            for (int idx = tid; idx < kN * kTail; idx += 256) {
              const int sq = idx / kTail;
              const int dc = kD + (idx - sq * kTail);
              s_u[sq * kUStride + dc] = __float2half(0.0f);
            }
          }
        }
        __syncthreads();
      }

      // W-Cycle Mid-Bridge after Micro Leg 1 (`k == K/2 - 1`): Restrict1 -> Macro Valley 1 -> Prolong1!
      if constexpr (kArchMode == 3) {
        if (wc_mid) {
          __half* s_ymac  = reinterpret_cast<__half*>(smem_raw + lay.off_mac_ymac);
          __half* s_qkv_m = reinterpret_cast<__half*>(smem_raw + lay.off_mac_qkv);
          __half* s_o_m   = reinterpret_cast<__half*>(smem_raw + lay.off_mac_o);
          const float* g_mac = p + w.off_g_mac;
          const float  sm0   = __ldg(p + w.off_s_mac);

          constexpr int kTotMacHeads = kM * kHSpin;
          for (int idx = tid; idx < kTotMacHeads; idx += 256) {
            const int m  = idx / kHSpin;
            const int h  = idx - m * kHSpin;
            const int d0 = h * 3;
            const int p0 = int(__ldg(w.reg_off + m));
            const int p1 = int(__ldg(w.reg_off + m + 1));
            float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f;
            for (int rp = p0; rp < p1; ++rp) {
              const int sq = int(__ldg(w.reg_sites + rp));
              const int sb = sq * kD + d0;
              z0 += s_state[sb + 0];
              z1 += s_state[sb + 1];
              z2 += s_state[sb + 2];
            }
            const float inv = __ldg(w.reg_inv_cnt + m);
            z0 *= inv; z1 *= inv; z2 *= inv;
            const float z2_sq = fmaf(z0, z0, fmaf(z1, z1, z2 * z2));
            const float sc = d_poincare_scale_ptx(__ldg(w.c_curv_mac + h) * z2_sq);
            const float o0 = sc * z0, o1 = sc * z1, o2 = sc * z2;
            const int mb = m * kD + d0;
            s_mcur[mb + 0] = o0; s_mcur[mb + 1] = o1; s_mcur[mb + 2] = o2;
            const int ub = m * kUStride + d0;
            s_u[ub + 0] = __float2half((sm0 * __ldg(g_mac + d0 + 0)) * o0);
            s_u[ub + 1] = __float2half((sm0 * __ldg(g_mac + d0 + 1)) * o1);
            s_u[ub + 2] = __float2half((sm0 * __ldg(g_mac + d0 + 2)) * o2);
          }
          if constexpr (kDPad > kD) {
            constexpr int kTail = kDPad - kD;
            for (int idx = tid; idx < kM * kTail; idx += 256) {
              const int m  = idx / kTail;
              const int dc = kD + (idx - m * kTail);
              s_u[m * kUStride + dc] = __float2half(0.0f);
            }
          }
          __syncthreads();

          const int km1 = w.K_m >> 1;
          run_wcycle_macro_valley<kM, kD, kH, kDh>(
              s_mcur, s_u, s_ymac, s_qkv_m, s_o_m, w, p, 0, km1, tid, wid, lane, gid, tg);

          // Prolong 1: X[n] = PoincareH3(X[n], flq_fb * M_cur[reg_of[n]], c_h) + s_u for Micro Leg 2!
          const float* flq_fb = p + w.off_flq_fb;
          const float  sa_leg2 = __ldg(p + w.off_sa + k + 1);
          constexpr int kTotHeads = kN * kHSpin;
          for (int idx = tid; idx < kTotHeads; idx += 256) {
            const int sq = idx / kHSpin;
            const int h  = idx - sq * kHSpin;
            const int d0 = h * 3;
            const int m  = int(__ldg(w.reg_of + sq));
            const int sb = sq * kD + d0;
            const int mb = m * kD + d0;
            float o0, o1, o2;
            d_poincare_h3_fwd_ptx(
                s_state[sb + 0], s_state[sb + 1], s_state[sb + 2],
                __ldg(flq_fb + d0 + 0) * s_mcur[mb + 0],
                __ldg(flq_fb + d0 + 1) * s_mcur[mb + 1],
                __ldg(flq_fb + d0 + 2) * s_mcur[mb + 2],
                __ldg(w.c_curv + h), o0, o1, o2);
            s_state[sb + 0] = o0; s_state[sb + 1] = o1; s_state[sb + 2] = o2;
            const int ub = sq * kUStride + d0;
            s_u[ub + 0] = __float2half((sa_leg2 * __ldg(g_a + d0 + 0)) * o0);
            s_u[ub + 1] = __float2half((sa_leg2 * __ldg(g_a + d0 + 1)) * o1);
            s_u[ub + 2] = __float2half((sa_leg2 * __ldg(g_a + d0 + 2)) * o2);
          }
          if constexpr (kDPad > kD) {
            constexpr int kTail = kDPad - kD;
            for (int idx = tid; idx < kN * kTail; idx += 256) {
              const int sq = idx / kTail;
              const int dc = kD + (idx - sq * kTail);
              s_u[sq * kUStride + dc] = __float2half(0.0f);
            }
          }
          if constexpr (!kMcurInSmem) {
            float* dst_m = d_mcur_g + size_t(b) * size_t(kM * kD);
            for (int i = tid; i < kM * kD; i += 256) dst_m[i] = s_mcur[i];
          }
          __syncthreads();
        }
      }
    }
  }

  // W-Cycle Open Front after Micro Leg 2 (`kArchMode == 3`): Restrict2 Drive -> Macro Valley 2!
  if constexpr (kArchMode == 3) {
    if constexpr (!kMcurInSmem) {
      const float* src_m = d_mcur_g + size_t(b) * size_t(kM * kD);
      for (int i = tid; i < kM * kD; i += 256) s_mcur[i] = src_m[i];
      __syncthreads();
    }
    __half* s_ymac  = reinterpret_cast<__half*>(smem_raw + lay.off_mac_ymac);
    __half* s_qkv_m = reinterpret_cast<__half*>(smem_raw + lay.off_mac_qkv);
    __half* s_o_m   = reinterpret_cast<__half*>(smem_raw + lay.off_mac_o);
    const int    km1    = w.K_m >> 1;
    const float* g_mac  = p + w.off_g_mac;
    const float* flq_r2 = p + w.off_flq_r2;
    const float  sm_v2  = __ldg(p + w.off_s_mac + km1);

    constexpr int kTotMacHeads = kM * kHSpin;
    for (int idx = tid; idx < kTotMacHeads; idx += 256) {
      const int m  = idx / kHSpin;
      const int h  = idx - m * kHSpin;
      const int d0 = h * 3;
      const int p0 = int(__ldg(w.reg_off + m));
      const int p1 = int(__ldg(w.reg_off + m + 1));
      float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f;
      for (int rp = p0; rp < p1; ++rp) {
        const int sq = int(__ldg(w.reg_sites + rp));
        const int sb = sq * kD + d0;
        z0 += s_state[sb + 0];
        z1 += s_state[sb + 1];
        z2 += s_state[sb + 2];
      }
      const float inv = __ldg(w.reg_inv_cnt + m);
      z0 *= inv; z1 *= inv; z2 *= inv;
      const int mb = m * kD + d0;
      float o0, o1, o2;
      d_poincare_h3_fwd_ptx(
          s_mcur[mb + 0], s_mcur[mb + 1], s_mcur[mb + 2],
          __ldg(flq_r2 + d0 + 0) * z0,
          __ldg(flq_r2 + d0 + 1) * z1,
          __ldg(flq_r2 + d0 + 2) * z2,
          __ldg(w.c_curv_mac + h), o0, o1, o2);
      s_mcur[mb + 0] = o0; s_mcur[mb + 1] = o1; s_mcur[mb + 2] = o2;
      const int ub = m * kUStride + d0;
      s_u[ub + 0] = __float2half((sm_v2 * __ldg(g_mac + d0 + 0)) * o0);
      s_u[ub + 1] = __float2half((sm_v2 * __ldg(g_mac + d0 + 1)) * o1);
      s_u[ub + 2] = __float2half((sm_v2 * __ldg(g_mac + d0 + 2)) * o2);
    }
    if constexpr (kDPad > kD) {
      constexpr int kTail = kDPad - kD;
      for (int idx = tid; idx < kM * kTail; idx += 256) {
        const int m  = idx / kTail;
        const int dc = kD + (idx - m * kTail);
        s_u[m * kUStride + dc] = __float2half(0.0f);
      }
    }
    __syncthreads();

    run_wcycle_macro_valley<kM, kD, kH, kDh>(
        s_mcur, s_u, s_ymac, s_qkv_m, s_o_m, w, p, km1, w.K_m, tid, wid, lane, gid, tg);
  }

  // ===========================================================================
  // STAGE 6: Fused Unified Readout (Directly from SMEM s_state & s_gap!)
  // ===========================================================================
  {
    const auto& ro = w.ro;
    const int feat_dim = 2 * kD + C_in;
    float* s_gmean = reinterpret_cast<float*>(smem_raw + lay.off_ro_scratch);
    float* s_gstd  = s_gmean + kD;
    float* s_aux   = s_gstd + kD;
    const int aux_len = max(max(ro.val_hid, ro.pol_rank), max(ro.n_promo, 1));
    float* s_weff  = s_aux + aux_len;

    if constexpr (kArchMode == 3) {
      // Unburied W-Cycle Readout Prep:
      //   s_gmean = mean_n(g_fin * X), s_gstd = mean_m(g_fin_mac * M_cur)
      //   s_state <- S_pol = g_fin * X + g_pm * M_cur[reg_of[n]]
      const float* g_fin_mac = p + w.off_g_fin_mac;
      const float* g_pm      = p + w.off_g_pm;
      for (int d = tid; d < kD; d += 256) {
        const float gf = __ldg(g_fin + d);
        float mu = 0.0f;
        for (int sq = 0; sq < kN; ++sq) mu += s_state[sq * kD + d];
        s_gmean[d] = mu * (gf * kInvN);
        const float gfm = __ldg(g_fin_mac + d);
        float mmu = 0.0f;
        for (int m = 0; m < kM; ++m) mmu += s_mcur[m * kD + d];
        s_gstd[d] = mmu * (gfm * kInvM);
      }
      __syncthreads();
      constexpr int kTot = kN * kD;
      for (int idx = tid; idx < kTot; idx += 256) {
        const int sq = idx / kD;
        const int d  = idx - sq * kD;
        const int m  = int(__ldg(w.reg_of + sq));
        s_state[idx] = fmaf(__ldg(g_pm + d), s_mcur[m * kD + d], __ldg(g_fin + d) * s_state[idx]);
      }
      __syncthreads();
    } else {
      for (int d = tid; d < kD; d += 256) {
        float mu = 0.0f;
        for (int sq = 0; sq < kN; ++sq) mu += s_state[sq * kD + d];
        mu *= kInvN;
        float var = 0.0f;
        for (int sq = 0; sq < kN; ++sq) {
          const float df = s_state[sq * kD + d] - mu;
          var = fmaf(df, df, var);
        }
        s_gmean[d] = mu;
        s_gstd[d]  = sqrtf(var * kInvN + 1e-6f);
      }
      __syncthreads();
    }

    // 2. Value & Margin Head (0 = tanh-MSE, 1 = WDL3A, 2 = WDL3B)
    if (ro.val_head_mode == 0) {
      if (tid == 0) {
        const float* wv = p + ro.off_wval;
        const float* wm = p + ro.off_wmar;
        float vr = __ldg(p + ro.off_bval);
        float mr = __ldg(p + ro.off_bmar);
        for (int d = 0; d < kD; ++d) {
          vr = fmaf(__ldg(wv + d), s_gmean[d], fmaf(__ldg(wv + kD + d), s_gstd[d], vr));
          mr = fmaf(__ldg(wm + d), s_gmean[d], fmaf(__ldg(wm + kD + d), s_gstd[d], mr));
        }
        for (int c = 0; c < C_in; ++c) {
          vr = fmaf(__ldg(wv + 2 * kD + c), s_gap[c], vr);
          mr = fmaf(__ldg(wm + 2 * kD + c), s_gap[c], mr);
        }
        out_val[b] = tanhf(vr);
        if (out_mar) out_mar[b] = tanhf(mr);
      }
    } else if (ro.val_head_mode == 1) {
      if (tid == 0) {
        const float* wwdl = p + ro.off_wwdl;
        const float* bwdl = p + ro.off_bwdl;
        float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f;
        for (int k_c = 0; k_c < 3; ++k_c) {
          const float* wk = wwdl + size_t(k_c) * feat_dim;
          float acc = __ldg(bwdl + k_c);
          for (int d = 0; d < kD; ++d) {
            acc = fmaf(__ldg(wk + d), s_gmean[d], fmaf(__ldg(wk + kD + d), s_gstd[d], acc));
          }
          for (int c = 0; c < C_in; ++c) acc = fmaf(__ldg(wk + 2 * kD + c), s_gap[c], acc);
          if (k_c == 0) z0 = acc;
          else if (k_c == 1) z1 = acc;
          else z2 = acc;
        }
        const float mx = fmaxf(z0, fmaxf(z1, z2));
        const float e0 = expf(z0 - mx), e1 = expf(z1 - mx), e2 = expf(z2 - mx);
        const float inv = ptx_rcp(e0 + e1 + e2);
        out_val[b] = (e0 - e2) * inv;
        if (out_mar) out_mar[b] = e1 * inv;
      }
    } else {
      for (int j = tid; j < ro.val_hid; j += 256) {
        const float* wj = p + ro.off_wvh + size_t(j) * feat_dim;
        float acc = __ldg(p + ro.off_bvh + j);
        for (int d = 0; d < kD; ++d) {
          acc = fmaf(__ldg(wj + d), s_gmean[d], fmaf(__ldg(wj + kD + d), s_gstd[d], acc));
        }
        for (int c = 0; c < C_in; ++c) acc = fmaf(__ldg(wj + 2 * kD + c), s_gap[c], acc);
        s_aux[j] = ptx_silu(acc);
      }
      __syncthreads();
      if (tid == 0) {
        const float* wwdl = p + ro.off_wwdl;
        const float* bwdl = p + ro.off_bwdl;
        float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f;
        for (int k_c = 0; k_c < 3; ++k_c) {
          const float* wk = wwdl + size_t(k_c) * ro.val_hid;
          float acc = __ldg(bwdl + k_c);
          for (int j = 0; j < ro.val_hid; ++j) acc = fmaf(__ldg(wk + j), s_aux[j], acc);
          if (k_c == 0) z0 = acc;
          else if (k_c == 1) z1 = acc;
          else z2 = acc;
        }
        const float mx = fmaxf(z0, fmaxf(z1, z2));
        const float e0 = expf(z0 - mx), e1 = expf(z1 - mx), e2 = expf(z2 - mx);
        const float inv = ptx_rcp(e0 + e1 + e2);
        out_val[b] = (e0 - e2) * inv;
        if (out_mar) out_mar[b] = e1 * inv;
      }
    }
    __syncthreads();

    // 3. Promotion Head
    if (out_promo && ro.n_promo > 0) {
      for (int pr = tid; pr < ro.n_promo; pr += 256) {
        const float* wp = p + ro.off_wpromo + size_t(pr) * feat_dim;
        float acc = __ldg(p + ro.off_bpromo + pr);
        for (int d = 0; d < kD; ++d) {
          acc = fmaf(__ldg(wp + d), s_gmean[d], fmaf(__ldg(wp + kD + d), s_gstd[d], acc));
        }
        for (int c = 0; c < C_in; ++c) acc = fmaf(__ldg(wp + 2 * kD + c), s_gap[c], acc);
        s_aux[pr] = acc;
      }
      __syncthreads();
      if (ro.promo_mode == 1) {
        float* pb = out_promo + size_t(b) * size_t(2 * kN * ro.n_promo);
        const float* wpf = p + ro.off_wpromo_from;
        const float* wpt = p + ro.off_wpromo_to;
        const int tot = kN * ro.n_promo;
        for (int idx = tid; idx < tot; idx += 256) {
          const int sq = idx / ro.n_promo;
          const int pr = idx - sq * ro.n_promo;
          const float* s = s_state + sq * kD;
          const float* wf = wpf + pr * kD;
          const float* wt = wpt + pr * kD;
          float pf = 0.0f, pt = s_aux[pr];
          for (int d = 0; d < kD; ++d) {
            pf = fmaf(__ldg(wf + d), s[d], pf);
            pt = fmaf(__ldg(wt + d), s[d], pt);
          }
          pb[idx]       = pf;
          pb[tot + idx] = pt;
        }
      } else if (tid < ro.n_promo) {
        out_promo[size_t(b) * size_t(ro.n_promo) + tid] = s_aux[tid];
      }
      __syncthreads();
    }

    // 4. Policy Head
    if (ro.policy_mode == kPolicyBilinear) {
      const int rp = ro.pol_rank;
      const float inv_sr = rsqrtf(float(rp));
      const size_t fstride = size_t(kN) * size_t(2 * rp + 2);
      uint16_t* fb = out_factor_f16 + size_t(b) * fstride;
      const float* wf  = p + ro.off_wfrom;
      const float* wt  = p + ro.off_wto;
      const float* wbf = p + ro.off_wbf;
      const float* wbt = p + ro.off_wbt;

      const int n_nr = kN * rp;
      for (int idx = tid; idx < n_nr; idx += 256) {
        const int sq = idx / rp;
        const int r  = idx - sq * rp;
        const float* s   = s_state + sq * kD;
        const float* wfr = wf + r * kD;
        const float* wtr = wt + r * kD;
        float qv = 0.0f, kv = 0.0f;
        for (int d = 0; d < kD; ++d) {
          qv = fmaf(__ldg(wfr + d), s[d], qv);
          kv = fmaf(__ldg(wtr + d), s[d], kv);
        }
        fb[idx]        = __half_as_ushort(__float2half(qv * inv_sr));
        fb[n_nr + idx] = __half_as_ushort(__float2half(kv));
      }
      const size_t bias_off = size_t(2 * n_nr);
      if (tid < kN) {
        const float* s = s_state + tid * kD;
        float bv = 0.0f, tv = 0.0f;
        for (int d = 0; d < kD; ++d) {
          bv = fmaf(__ldg(wbf + d), s[d], bv);
          tv = fmaf(__ldg(wbt + d), s[d], tv);
        }
        fb[bias_off + tid]      = __half_as_ushort(__float2half(bv));
        fb[bias_off + kN + tid] = __half_as_ushort(__float2half(tv));
      }
    } else {
      const int rp = ro.pol_rank;
      const float* vgap = p + ro.off_vgap;
      const float* vpol = p + ro.off_vpol;
      const float* upol = p + ro.off_upol;
      const float* wpol = p + ro.off_wpol;
      for (int r = tid; r < rp; r += 256) {
        float c = 0.0f;
        for (int ci = 0; ci < C_in; ++ci) c = fmaf(__ldg(vgap + r * C_in + ci), s_gap[ci], c);
        const float* vp = vpol + r * kD;
        for (int d = 0; d < kD; ++d) c = fmaf(__ldg(vp + d), s_gmean[d], c);
        s_aux[r] = c;
      }
      __syncthreads();
      for (int d = tid; d < kD; d += 256) {
        float we = __ldg(wpol + d);
        for (int r = 0; r < rp; ++r) we = fmaf(s_aux[r], __ldg(upol + r * kD + d), we);
        s_weff[d] = we;
      }
      __syncthreads();
      float* lg = out_logits + size_t(b) * size_t(ro.n_actions);
      const float bpol = __ldg(p + ro.off_bpol);
      if (tid < kN) {
        const float* s = s_state + tid * kD;
        float lv = bpol;
        for (int d = 0; d < kD; ++d) lv = fmaf(s_weff[d], s[d], lv);
        lg[tid] = lv;
      }
      if (ro.policy_mode == kPolicyPerSitePass && tid == 0) {
        const float* wp = p + ro.off_wpass;
        const float* wg = p + ro.off_wpass_gap;
        float lp = __ldg(p + ro.off_bpass);
        for (int ci = 0; ci < C_in; ++ci) lp = fmaf(__ldg(wg + ci), s_gap[ci], lp);
        for (int d = 0; d < kD; ++d) lp = fmaf(__ldg(wp + d), s_gmean[d], lp);
        lg[kN] = lp;
      }
    }
  }
}

}  // namespace mobius_ptx_detail

// =============================================================================
// MobiusFusedEvaluator : IEvaluator (Unified SpinorFlow v2 Fused PTX Runtime!)
//   Supports `mobius_s2 (12)`, `poincare_h3 (13)`, and `hybrid_conv_vit (7)`
//   across ALL 8 Size-Ladder geometries (16K / 32K / 60K / 130K / 256K)!
// =============================================================================
class MobiusFusedEvaluator final : public IEvaluator {
 public:
  static constexpr int kMaxSlots = 8;

  static int ArchModeFor(const mg_ctrl::CtrlSpec& sp) noexcept {
    if (sp.IsMobiusS2()) return 0;
    if (sp.IsPoincareH3()) return 1;
    if (sp.ctrl_type == mg_ctrl::kCtrlHybridConvVit) return 2;
    if (sp.IsPoincareWCycleL2()) return 3;
    return -1;
  }

  static bool SupportsSpec(const mg_ctrl::CtrlSpec& sp) noexcept {
    const int mode = ArchModeFor(sp);
    if (mode < 0 || sp.L != 1 || sp.HeadDim() != 8) return false;
    const int R = sp.game.R, C = sp.game.C, D = sp.D, H = sp.H, se_r = sp.se_r;
#if !defined(SPINOR_FUSED_ONLY_8X8) && !defined(SPINOR_FUSED_ONLY_11X11)
    if (mode != 3 && R == 9  && C == 9  && D == 30 && H == 3 && se_r == 12) return true;
    if (R == 9  && C == 9  && D == 48 && H == 4 && se_r == 16) return true;
    if (mode != 3 && R == 9  && C == 9  && D == 96 && H == 8 && se_r == 24) return true;
#endif
#if !defined(SPINOR_FUSED_ONLY_8X8) && !defined(SPINOR_FUSED_ONLY_9X9)
    if (mode != 3 && R == 11 && C == 11 && D == 30 && H == 3 && se_r == 12) return true;
    if (R == 11 && C == 11 && D == 48 && H == 4 && se_r == 16) return true;
#endif
#if !defined(SPINOR_FUSED_ONLY_9X9) && !defined(SPINOR_FUSED_ONLY_11X11)
    if (mode != 3 && R == 8  && C == 8  && D == 48  && H == 4  && se_r == 16) return true;
    if (R == 8  && C == 8  && D == 60  && H == 6  && se_r == 16) return true;
    if (R == 8  && C == 8  && D == 96  && H == 8  && se_r == 24) return true;
    if (R == 8  && C == 8  && D == 144 && H == 12 && se_r == 32) return true;
#endif
    return false;
  }

  static std::string DiagnoseSupport(const mg_ctrl::CtrlSpec& sp,
                                     size_t max_optin_smem = 101376u) {
    const int mode = ArchModeFor(sp);
    if (mode < 0) {
      return "RegimeB_Required: ctrl_type=" + std::string(mg_ctrl::CtrlArchName(sp.ctrl_type)) +
             " is not handled by single-CTA persistent-SMEM MobiusFusedEvaluator; route to CtrlGpuEvaluator.";
    }
    if (sp.L != 1) {
      return "RegimeB_Required: multi-layer model L=" + std::to_string(sp.L) +
             " exceeds single-CTA Regime A persistence (L==1); route to CtrlGpuEvaluator (Regime B) or CpuTiledEngine.";
    }
    if (sp.HeadDim() != 8) {
      return "RegimeB_Required: head_dim dh=" + std::to_string(sp.HeadDim()) +
             " != 8 (compiled HMMA attention specialization requires dh==8); route to CtrlGpuEvaluator.";
    }
    const int D_pad = ((sp.D + 15) / 16) * 16;
    const int d_ff_pad = ((sp.d_ff + 15) / 16) * 16;
    const size_t approx_smem = size_t(sp.game.N) * (size_t(sp.D) * 4u + size_t(D_pad + 8) * 2u) +
                               std::max(size_t(sp.game.N) * size_t(d_ff_pad + 8) * 2u,
                                        size_t(sp.game.N) * size_t(D_pad + 8) * 4u);
    if (approx_smem > max_optin_smem) {
      return "RegimeB_Required: estimated single-CTA dynamic SMEM (~" + std::to_string(approx_smem) +
             " B) exceeds device opt-in limit (" + std::to_string(max_optin_smem) +
             " B); route to CtrlGpuEvaluator (multi-CTA tiled/FlashAttention Regime B).";
    }
    if (!SupportsSpec(sp)) {
      return "RegimeA_ShapeNotInstantiated: geometry (" + std::to_string(sp.game.R) + "x" +
             std::to_string(sp.game.C) + ", D=" + std::to_string(sp.D) +
             ", H=" + std::to_string(sp.H) + ", se_r=" + std::to_string(sp.se_r) +
             ", arch=" + std::string(mg_ctrl::CtrlArchName(sp.ctrl_type)) +
             ") is not in the compiled Regime A dispatch table; add a template instantiation or route to CtrlGpuEvaluator.";
    }
    return "RegimeA_OK";
  }

  MobiusFusedEvaluator(const std::string& ckpt_path, const CtrlGpuConfig& cfg = CtrlGpuConfig{})
      : cfg_(cfg), num_slots_(std::clamp(cfg.num_slots, 1, kMaxSlots)) {
    std::vector<float> params;
    mg_ctrl::LoadCtrl1(ckpt_path, ctrl_spec_, params);
    if (cfg_.adapt_game_id != UINT32_MAX && ctrl_spec_.game.game_id != cfg_.adapt_game_id) {
      mg_ctrl::CtrlAdaptBoardGeometry(ctrl_spec_, cfg_.adapt_game_id);
    }
    InitFromLoaded(params);
  }

  MobiusFusedEvaluator(const mg_ctrl::CtrlSpec& sp, const std::vector<float>& params,
                       const CtrlGpuConfig& cfg = CtrlGpuConfig{})
      : cfg_(cfg), num_slots_(std::clamp(cfg.num_slots, 1, kMaxSlots)), ctrl_spec_(sp) {
    if (cfg_.adapt_game_id != UINT32_MAX && ctrl_spec_.game.game_id != cfg_.adapt_game_id) {
      mg_ctrl::CtrlAdaptBoardGeometry(ctrl_spec_, cfg_.adapt_game_id);
    }
    InitFromLoaded(params);
  }

  ~MobiusFusedEvaluator() override {
    for (int s = 0; s < num_slots_; ++s) {
      auto& sl = slots_[static_cast<size_t>(s)];
      if (sl.stream) cudaStreamSynchronize(sl.stream);
      for (auto& ex : sl.execs) {
        if (ex) cudaGraphExecDestroy(ex);
      }
      for (auto& gr : sl.graphs) {
        if (gr) cudaGraphDestroy(gr);
      }
      if (sl.done_ev) cudaEventDestroy(sl.done_ev);
      if (sl.stream) cudaStreamDestroy(sl.stream);
      if (sl.h_planes) cudaFreeHost(sl.h_planes);
      if (sl.h_logits) cudaFreeHost(sl.h_logits);
      if (sl.h_factor_f16) cudaFreeHost(sl.h_factor_f16);
      if (sl.h_val) cudaFreeHost(sl.h_val);
      if (sl.h_mar) cudaFreeHost(sl.h_mar);
      if (sl.h_promo) cudaFreeHost(sl.h_promo);
      if (sl.d_planes) cudaFree(sl.d_planes);
      if (sl.d_t0) cudaFree(sl.d_t0);
      if (sl.d_mcur) cudaFree(sl.d_mcur);
      if (sl.d_logits) cudaFree(sl.d_logits);
      if (sl.d_factor_f16) cudaFree(sl.d_factor_f16);
      if (sl.d_val) cudaFree(sl.d_val);
      if (sl.d_mar) cudaFree(sl.d_mar);
      if (sl.d_promo) cudaFree(sl.d_promo);
    }
    if (d_params_f32_) cudaFree(d_params_f32_);
    if (d_w_dw5_T_) cudaFree(d_w_dw5_T_);
    if (d_curv_) cudaFree(d_curv_);
    if (d_curv_mac_) cudaFree(d_curv_mac_);
    if (d_w_pw_i8_) cudaFree(d_w_pw_i8_);
    if (d_s_pw_) cudaFree(d_s_pw_);
    if (d_w_qkv_i8_) cudaFree(d_w_qkv_i8_);
    if (d_s_qkv_) cudaFree(d_s_qkv_);
    if (d_s_mqkv_) cudaFree(d_s_mqkv_);
    if (d_w_o_i8_) cudaFree(d_w_o_i8_);
    if (d_s_wo_) cudaFree(d_s_wo_);
    if (d_w_gate_i8_) cudaFree(d_w_gate_i8_);
    if (d_s_gate_) cudaFree(d_s_gate_);
    if (d_w_up_i8_) cudaFree(d_w_up_i8_);
    if (d_s_up_) cudaFree(d_s_up_);
    if (d_w_dn_i8_) cudaFree(d_w_dn_i8_);
    if (d_flq_m_eff_) cudaFree(d_flq_m_eff_);
    if (d_rel_lut_) cudaFree(d_rel_lut_);
    if (d_dist_bin_) cudaFree(d_dist_bin_);
    if (d_loxo_lut_) cudaFree(d_loxo_lut_);
    if (d_reg_of_) cudaFree(d_reg_of_);
    if (d_reg_off_) cudaFree(d_reg_off_);
    if (d_reg_sites_) cudaFree(d_reg_sites_);
    if (d_reg_inv_cnt_) cudaFree(d_reg_inv_cnt_);
    if (d_mac_orb_T_) cudaFree(d_mac_orb_T_);
  }

  MobiusFusedEvaluator(const MobiusFusedEvaluator&) = delete;
  MobiusFusedEvaluator& operator=(const MobiusFusedEvaluator&) = delete;

  const EvalSpec& Spec() const override { return eval_spec_; }
  const mg_ctrl::CtrlSpec& CtrlSpecInfo() const { return ctrl_spec_; }
  const char* BackendName() const override { return backend_name_.c_str(); }
  bool IsGpuBackend() const override { return true; }
  int NumSlots() const override { return num_slots_; }
  bool IsSlotFactorized(int /*slot_id*/) const override { return is_factorized_; }
  size_t SmemBytes() const noexcept { return smem_bytes_; }

  EvalBuffer AcquireSlot(int slot_id = 0) override {
    const int s = ((slot_id % num_slots_) + num_slots_) % num_slots_;
    auto& sl = slots_[static_cast<size_t>(s)];
    EvalBuffer buf{};
    buf.planes_u8  = sl.h_planes;
    buf.logits     = sl.h_logits;
    buf.val        = sl.h_val;
    buf.mar        = sl.h_mar;
    buf.promo      = sl.h_promo;
    buf.factor_f16 = sl.h_factor_f16;
    buf.max_batch  = eval_spec_.max_batch;
    buf.slot_id    = s;
    return buf;
  }

  void SubmitSlotAsync(int slot_id, int B) override {
    if (B <= 0) return;
    const int s = ((slot_id % num_slots_) + num_slots_) % num_slots_;
    auto& sl = slots_[static_cast<size_t>(s)];
    if (B > eval_spec_.max_batch) {
      std::fprintf(stderr, "MobiusFusedEvaluator::SubmitSlotAsync: B=%d > max_batch=%d\n",
                   B, eval_spec_.max_batch);
      std::abort();
    }
    if (cfg_.use_graphs) {
      EnsureGraphCaptured(sl, B);
      SPINOR_CTRL_CUDA_CHECK(cudaGraphLaunch(sl.execs[static_cast<size_t>(B)], sl.stream));
    } else {
      EnqueueSlotWork(sl, B);
    }
    SPINOR_CTRL_CUDA_CHECK(cudaEventRecord(sl.done_ev, sl.stream));
    sl.in_flight = true;
  }

  void WaitSlot(int slot_id) override {
    const int s = ((slot_id % num_slots_) + num_slots_) % num_slots_;
    auto& sl = slots_[static_cast<size_t>(s)];
    if (!sl.in_flight) return;
    if (cfg_.spin_wait) {
      cudaError_t q = cudaErrorNotReady;
      while ((q = cudaEventQuery(sl.done_ev)) == cudaErrorNotReady) {}
      SPINOR_CTRL_CUDA_CHECK(q);
    } else {
      SPINOR_CTRL_CUDA_CHECK(cudaEventSynchronize(sl.done_ev));
    }
    sl.in_flight = false;
  }

  void EvalBatch(const uint8_t* planes_u8, int B,
                 float* out_logits, float* out_val,
                 float* out_mar = nullptr,
                 float* out_promo = nullptr) override {
    if (B <= 0) return;
    const size_t pb = static_cast<size_t>(eval_spec_.PlaneBytes());
    const size_t na = static_cast<size_t>(eval_spec_.n_actions);
    const size_t np = static_cast<size_t>(eval_spec_.PromoFloats());

    if (B <= eval_spec_.max_batch) {
      EvalBuffer buf = AcquireSlot(0);
      std::memcpy(buf.planes_u8, planes_u8, size_t(B) * pb);
      SubmitSlotAsync(0, B);
      WaitSlot(0);
      if (out_logits) {
        if (is_factorized_ && buf.factor_f16) {
          ctrl_gpu_detail::ExpandCtrlFactorizedF16ToDense(
              buf.factor_f16, B, eval_spec_.N, eval_spec_.pol_rank, out_logits);
        } else if (buf.logits) {
          std::memcpy(out_logits, buf.logits, size_t(B) * na * sizeof(float));
        }
      }
      if (out_val) std::memcpy(out_val, buf.val, size_t(B) * sizeof(float));
      if (out_mar) std::memcpy(out_mar, buf.mar, size_t(B) * sizeof(float));
      if (out_promo && np > 0u) std::memcpy(out_promo, buf.promo, size_t(B) * np * sizeof(float));
      return;
    }

    const int pipe_slots = std::min(2, num_slots_);
    int off = 0, pending_slot = -1, pending_off = 0, pending_cnt = 0, cur_slot = 0;
    auto drain = [&]() {
      if (pending_slot < 0) return;
      WaitSlot(pending_slot);
      EvalBuffer b = AcquireSlot(pending_slot);
      if (out_logits) {
        if (is_factorized_ && b.factor_f16) {
          ctrl_gpu_detail::ExpandCtrlFactorizedF16ToDense(
              b.factor_f16, pending_cnt, eval_spec_.N, eval_spec_.pol_rank,
              out_logits + size_t(pending_off) * na);
        } else if (b.logits) {
          std::memcpy(out_logits + size_t(pending_off) * na, b.logits,
                      size_t(pending_cnt) * na * sizeof(float));
        }
      }
      if (out_val) std::memcpy(out_val + pending_off, b.val, size_t(pending_cnt) * sizeof(float));
      if (out_mar) std::memcpy(out_mar + pending_off, b.mar, size_t(pending_cnt) * sizeof(float));
      if (out_promo && np > 0u) {
        std::memcpy(out_promo + size_t(pending_off) * np, b.promo,
                    size_t(pending_cnt) * np * sizeof(float));
      }
      pending_slot = -1;
    };
    while (off < B) {
      const int cnt = std::min(eval_spec_.max_batch, B - off);
      if (pipe_slots == 1) drain();
      EvalBuffer b = AcquireSlot(cur_slot);
      std::memcpy(b.planes_u8, planes_u8 + size_t(off) * pb, size_t(cnt) * pb);
      SubmitSlotAsync(cur_slot, cnt);
      drain();
      pending_slot = cur_slot;
      pending_off = off;
      pending_cnt = cnt;
      off += cnt;
      cur_slot = (cur_slot + 1) % pipe_slots;
    }
    drain();
  }

 private:
  struct Slot {
    cudaStream_t   stream       = nullptr;
    cudaEvent_t    done_ev      = nullptr;
    uint8_t*       h_planes     = nullptr;
    float*         h_logits     = nullptr;
    uint16_t*      h_factor_f16 = nullptr;
    float*         h_val        = nullptr;
    float*         h_mar        = nullptr;
    float*         h_promo      = nullptr;
    uint8_t*       d_planes     = nullptr;
    __half*        d_t0         = nullptr;  // used only for mobius_s2 on 130K Go9/Hex9 & 256K Chess
    float*         d_mcur       = nullptr;  // used only for wcycle_l2 on 256K Chess (D=144)
    float*         d_logits     = nullptr;
    uint16_t*      d_factor_f16 = nullptr;
    float*         d_val        = nullptr;
    float*         d_mar        = nullptr;
    float*         d_promo      = nullptr;
    bool           in_flight    = false;
    std::vector<cudaGraph_t>     graphs;
    std::vector<cudaGraphExec_t> execs;
  };

  static void QuantizeRowsU8(const float* src, int rows, int cols,
                             int rows_pad8, int cols_pad16,
                             std::vector<uint8_t>& h_q, std::vector<float>& h_sc) {
    h_q.assign(size_t(rows_pad8) * size_t(cols_pad16), 128u);
    h_sc.assign(size_t(rows_pad8), 0.0f);
    for (int r = 0; r < rows; ++r) {
      const float* row = src + size_t(r) * size_t(cols);
      float amax = 0.0f;
      for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(row[c]));
      if (amax <= 1e-12f) {
        h_sc[size_t(r)] = 0.0f;
      } else {
        uint16_t s16 = mg_ctrl::CtrlFloatToFp16Bits(amax / 127.0f);
        float s32 = mg_ctrl::CtrlFp16BitsToFloat(s16);
        if (s32 <= 0.0f) { s16 = 0x0001u; s32 = mg_ctrl::CtrlFp16BitsToFloat(s16); }
        const float inv_s = 1.0f / s32;
        h_sc[size_t(r)] = s32;
        for (int c = 0; c < cols; ++c) {
          const int qi = int(std::round(std::clamp(row[c] * inv_s, -127.0f, 127.0f)));
          h_q[size_t(r) * size_t(cols_pad16) + size_t(c)] = static_cast<uint8_t>(qi + 128);
        }
      }
    }
  }

  static void PackMmaU8Tiles(const std::vector<uint8_t>& h_q, int rows_pad8, int cols_pad16,
                             std::vector<uint32_t>& h_pack) {
    const int n_tiles = rows_pad8 / 8;
    const int k_tiles = cols_pad16 / 16;
    h_pack.assign(size_t(n_tiles) * size_t(k_tiles) * 32u, 0x80808080u);
    for (int nt = 0; nt < n_tiles; ++nt) {
      const int n0 = nt * 8;
      for (int kt = 0; kt < k_tiles; ++kt) {
        const int k0 = kt * 16;
        uint32_t* dst = h_pack.data() + (size_t(nt) * size_t(k_tiles) + size_t(kt)) * 32u;
        for (int lane = 0; lane < 32; ++lane) {
          const int gid = lane >> 2;
          const int tg  = lane & 3;
          const uint8_t* rptr = h_q.data() + size_t(n0 + gid) * size_t(cols_pad16) + size_t(k0);
          const uint32_t b0 = rptr[tg * 2 + 0];
          const uint32_t b1 = rptr[tg * 2 + 1];
          const uint32_t b2 = rptr[tg * 2 + 8];
          const uint32_t b3 = rptr[tg * 2 + 9];
          dst[lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
      }
    }
  }

  static void UploadPackedMmaInt8(const float* src, int rows, int cols,
                                  int rows_pad8, int cols_pad16,
                                  uint32_t*& d_packed, float*& d_scales,
                                  std::vector<float>* h_scales_out = nullptr) {
    std::vector<uint8_t> h_q;
    std::vector<float> h_sc;
    std::vector<uint32_t> h_pack;
    QuantizeRowsU8(src, rows, cols, rows_pad8, cols_pad16, h_q, h_sc);
    PackMmaU8Tiles(h_q, rows_pad8, cols_pad16, h_pack);

    SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_packed, h_pack.size() * sizeof(uint32_t)));
    SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_packed, h_pack.data(), h_pack.size() * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice));
    if (h_scales_out) {
      *h_scales_out = std::move(h_sc);
      d_scales = nullptr;
    } else {
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_scales, h_sc.size() * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_scales, h_sc.data(), h_sc.size() * sizeof(float),
                                        cudaMemcpyHostToDevice));
    }
  }

  // Head-group reordered QKV packing: [HGroups][qkv 0..2][local_h 0..HChunk-1]
  //   If g_mqkv != nullptr (`type 15`), also builds pre-folded d_s_mqkv = s_qkv * g_mqkv in exact chunked order!
  static void UploadPackedQkvChunked(const float* src, int H, int D, int D_pad, int H_chunk,
                                     uint32_t*& d_packed, float*& d_scales,
                                     const float* g_mqkv = nullptr, float** d_s_mqkv_out = nullptr) {
    const int Da = H * 8;
    const int H_groups = H / H_chunk;
    std::vector<float> reordered(size_t(3 * Da) * size_t(D), 0.0f);
    std::vector<float> g_reord;
    if (g_mqkv) g_reord.assign(size_t(3 * Da), 1.0f);
    int dst_row = 0;
    for (int hg = 0; hg < H_groups; ++hg) {
      const int h0 = hg * H_chunk;
      for (int qkv = 0; qkv < 3; ++qkv) {
        for (int lh = 0; lh < H_chunk; ++lh) {
          const int src_row0 = (qkv * H + (h0 + lh)) * 8;
          std::memcpy(reordered.data() + size_t(dst_row) * size_t(D),
                      src + size_t(src_row0) * size_t(D),
                      size_t(8 * D) * sizeof(float));
          if (g_mqkv) {
            std::memcpy(g_reord.data() + size_t(dst_row),
                        g_mqkv + size_t(src_row0),
                        8u * sizeof(float));
          }
          dst_row += 8;
        }
      }
    }
    if (g_mqkv && d_s_mqkv_out) {
      std::vector<float> h_sc;
      float* dummy_sc = nullptr;
      UploadPackedMmaInt8(reordered.data(), 3 * Da, D, 3 * Da, D_pad, d_packed, dummy_sc, &h_sc);
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_scales, h_sc.size() * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_scales, h_sc.data(), h_sc.size() * sizeof(float),
                                        cudaMemcpyHostToDevice));
      std::vector<float> h_smq(h_sc.size(), 0.0f);
      for (size_t r = 0; r < size_t(3 * Da); ++r) h_smq[r] = h_sc[r] * g_reord[r];
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(d_s_mqkv_out, h_smq.size() * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(*d_s_mqkv_out, h_smq.data(), h_smq.size() * sizeof(float),
                                        cudaMemcpyHostToDevice));
    } else {
      UploadPackedMmaInt8(reordered.data(), 3 * Da, D, 3 * Da, D_pad, d_packed, d_scales);
    }
  }

  // Head-group split W_o packing: quantize FULL rows [D, Da] first (exact 0-drift scales!),
  // then slice each head-group's K-columns [hg*DaChk .. (hg+1)*DaChk) into contiguous MMA tiles!
  static void UploadPackedWoChunked(const float* src, int D, int D_pad, int H, int H_chunk,
                                    uint32_t*& d_packed, float*& d_scales) {
    const int Da        = H * 8;
    const int H_groups  = H / H_chunk;
    const int Da_chk    = H_chunk * 8;
    const int Da_chkpad = ((Da_chk + 15) / 16) * 16;
    const int n_tiles   = D_pad / 8;
    const int k_tiles   = Da_chkpad / 16;

    std::vector<uint8_t> h_q_full;
    std::vector<float>   h_sc;
    QuantizeRowsU8(src, D, Da, D_pad, Da, h_q_full, h_sc);

    std::vector<uint32_t> h_pack_all(size_t(H_groups) * size_t(n_tiles) * size_t(k_tiles) * 32u, 0x80808080u);
    for (int hg = 0; hg < H_groups; ++hg) {
      const int c_off = hg * Da_chk;
      std::vector<uint8_t> h_q_sub(size_t(D_pad) * size_t(Da_chkpad), 128u);
      for (int r = 0; r < D; ++r) {
        std::memcpy(h_q_sub.data() + size_t(r) * size_t(Da_chkpad),
                    h_q_full.data() + size_t(r) * size_t(Da) + size_t(c_off),
                    size_t(Da_chk));
      }
      std::vector<uint32_t> h_pack_sub;
      PackMmaU8Tiles(h_q_sub, D_pad, Da_chkpad, h_pack_sub);
      std::memcpy(h_pack_all.data() + size_t(hg) * h_pack_sub.size(),
                  h_pack_sub.data(), h_pack_sub.size() * sizeof(uint32_t));
    }

    SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_packed, h_pack_all.size() * sizeof(uint32_t)));
    SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_packed, h_pack_all.data(), h_pack_all.size() * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice));
    SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_scales, h_sc.size() * sizeof(float)));
    SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_scales, h_sc.data(), h_sc.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
  }

  template <int kR, int kC, int kD, int kH, int kDh, int kSeR, bool kLoxo, int kArchMode>
  void ConfigureKernelAttr() {
    const auto lay = mobius_ptx_detail::FusedSmemLayout<kR, kC, kD, kH, kDh, kSeR, kLoxo, kArchMode>::Compute(
        ctrl_spec_.game.C_in, dw_.h_stride, ctrl_spec_.val_hid,
        ctrl_spec_.game.pol_rank, ctrl_spec_.game.n_promo);
    smem_bytes_   = lay.total_bytes;
    t0_in_smem_   = mobius_ptx_detail::T0InSmemFor<kR, kC, kD, kArchMode>();
    mcur_in_smem_ = mobius_ptx_detail::McurInSmemFor<kD, kArchMode>();
    auto fn = mobius_ptx_detail::k_hybrid_fused_ptx<kR, kC, kD, kH, kDh, kSeR, kLoxo, kArchMode>;
    int dev = 0;
    int max_optin_smem = 101376;
    int cc_major = 8;
    int cc_minor = 9;
    if (cudaGetDevice(&dev) == cudaSuccess) {
      int q_smem = 0, q_maj = 0, q_min = 0;
      if (cudaDeviceGetAttribute(&q_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && q_smem > 0) {
        max_optin_smem = q_smem;
      }
      if (cudaDeviceGetAttribute(&q_maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) cc_major = q_maj;
      if (cudaDeviceGetAttribute(&q_min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) cc_minor = q_min;
    }
    if (smem_bytes_ > static_cast<size_t>(max_optin_smem)) {
      throw std::runtime_error(
          "MobiusFusedEvaluator [RegimeB_Required]: kernel dynamic SMEM (" + std::to_string(smem_bytes_) +
          " B) exceeds device sm_" + std::to_string(cc_major * 10 + cc_minor) +
          " opt-in SMEM ceiling (" + std::to_string(max_optin_smem) +
          " B). Fall back to CtrlGpuEvaluator (Regime B multi-CTA) for this model.");
    }
    SPINOR_CTRL_CUDA_CHECK(cudaFuncSetAttribute(
        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes_)));
    // Architecture-aware L1/SMEM carveout (preserves exact sm_89/sm_120 50% vs MaxShared tuning):
    //   sm_86 / sm_89 / sm_120 (128 KiB unified): <=45 KiB MaxShared (2 CTAs/SM); 45..64 KiB 50% (64 KiB L1); >64 KiB MaxShared.
    //   sm_80 (164 KiB opt-in) / sm_90 (228 KiB opt-in): MaxShared cleanly accommodates 1-2 CTAs/SM.
    const bool is_128k_unified =
        (cc_major == 8 && (cc_minor == 6 || cc_minor == 9)) ||
        (cc_major == 12 && cc_minor == 0);
    const int carveout = (is_128k_unified &&
                          smem_bytes_ > 46080u && smem_bytes_ <= 65536u)
        ? 50
        : int(cudaSharedmemCarveoutMaxShared);
    SPINOR_CTRL_CUDA_CHECK(cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout));
  }

  template <int kR, int kC, int kD, int kH, int kDh, int kSeR, bool kLoxo, bool kHasWCycle = false>
  void DispatchConfigureArch() {
    if (arch_mode_ == 0)      ConfigureKernelAttr<kR, kC, kD, kH, kDh, kSeR, kLoxo, 0>();
    else if (arch_mode_ == 1) ConfigureKernelAttr<kR, kC, kD, kH, kDh, kSeR, kLoxo, 1>();
    else if (arch_mode_ == 2) ConfigureKernelAttr<kR, kC, kD, kH, kDh, kSeR, kLoxo, 2>();
    else if constexpr (kHasWCycle) {
      ConfigureKernelAttr<kR, kC, kD, kH, kDh, kSeR, kLoxo, 3>();
    }
  }

  template <int kR, int kC, int kD, int kH, int kDh, int kSeR, bool kLoxo, bool kHasWCycle = false>
  void DispatchLaunchArch(Slot& sl, int B) {
    if (arch_mode_ == 0) {
      mobius_ptx_detail::k_hybrid_fused_ptx<kR, kC, kD, kH, kDh, kSeR, kLoxo, 0>
          <<<B, 256, smem_bytes_, sl.stream>>>(
              sl.d_planes, dw_, sl.d_t0, nullptr, sl.d_logits, sl.d_factor_f16, sl.d_val, sl.d_mar, sl.d_promo, B);
    } else if (arch_mode_ == 1) {
      mobius_ptx_detail::k_hybrid_fused_ptx<kR, kC, kD, kH, kDh, kSeR, kLoxo, 1>
          <<<B, 256, smem_bytes_, sl.stream>>>(
              sl.d_planes, dw_, nullptr, nullptr, sl.d_logits, sl.d_factor_f16, sl.d_val, sl.d_mar, sl.d_promo, B);
    } else if (arch_mode_ == 2) {
      mobius_ptx_detail::k_hybrid_fused_ptx<kR, kC, kD, kH, kDh, kSeR, kLoxo, 2>
          <<<B, 256, smem_bytes_, sl.stream>>>(
              sl.d_planes, dw_, nullptr, nullptr, sl.d_logits, sl.d_factor_f16, sl.d_val, sl.d_mar, sl.d_promo, B);
    } else if constexpr (kHasWCycle) {
      mobius_ptx_detail::k_hybrid_fused_ptx<kR, kC, kD, kH, kDh, kSeR, kLoxo, 3>
          <<<B, 256, smem_bytes_, sl.stream>>>(
              sl.d_planes, dw_, nullptr, sl.d_mcur, sl.d_logits, sl.d_factor_f16, sl.d_val, sl.d_mar, sl.d_promo, B);
    }
  }

  void InitFromLoaded(const std::vector<float>& params_in) {
    if (!SupportsSpec(ctrl_spec_)) {
      throw std::runtime_error(
          "MobiusFusedEvaluator: " + DiagnoseSupport(ctrl_spec_) +
          " [type=" + std::string(mg_ctrl::CtrlArchName(ctrl_spec_.ctrl_type)) +
          ", L=" + std::to_string(ctrl_spec_.L) +
          ", R=" + std::to_string(ctrl_spec_.game.R) +
          ", D=" + std::to_string(ctrl_spec_.D) +
          ", H=" + std::to_string(ctrl_spec_.H) +
          ", dh=" + std::to_string(ctrl_spec_.HeadDim()) +
          ", se_r=" + std::to_string(ctrl_spec_.se_r) + "]");
    }
    arch_mode_ = ArchModeFor(ctrl_spec_);

    const auto& g = ctrl_spec_.game;
    eval_spec_.game_id     = g.game_id;
    eval_spec_.policy_mode = g.policy_mode;
    eval_spec_.R           = g.R;
    eval_spec_.C           = g.C;
    eval_spec_.N           = g.N;
    eval_spec_.C_in        = g.C_in;
    eval_spec_.n_actions   = g.n_actions;
    eval_spec_.n_promo     = g.n_promo;
    eval_spec_.promo_mode  = static_cast<uint32_t>(ctrl_spec_.promo_mode);
    eval_spec_.pol_rank    = (g.policy_mode == kPolicyBilinear) ? g.pol_rank : 0;
    eval_spec_.max_batch   = std::max(1, cfg_.max_batch);
    is_factorized_         = (g.policy_mode == kPolicyBilinear) && (g.pol_rank > 0);

    const char* pfx = (arch_mode_ == 0) ? "MOBIUS-PTX("
                    : (arch_mode_ == 1) ? "POINCARE-PTX("
                    : (arch_mode_ == 2) ? "HYBRID-PTX("
                                        : "WCYCLE-L2-PTX(";
    backend_name_ = std::string(pfx) +
                    (ctrl_spec_.use_loxo_rel ? "loxo2d," : "erel,") +
                    "D" + std::to_string(ctrl_spec_.D) +
                    ",ff" + std::to_string(ctrl_spec_.d_ff) +
                    ",K" + std::to_string(ctrl_spec_.K) + ")";

    std::vector<float> params = params_in;
    if (!ctrl_spec_.prequantized) {
      mg_ctrl::CtrlQuantizeInPlace(ctrl_spec_, params.data(), true, true, nullptr);
    }

    SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_params_f32_, params.size() * sizeof(float)));
    SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_params_f32_, params.data(), params.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));

    const int D        = ctrl_spec_.D;
    const int D_pad    = ((D + 15) / 16) * 16;
    const int H        = ctrl_spec_.H;
    const int H_chunk  = (H >= 8 && (H % 4 == 0)) ? 4 : H;
    const int d_ff     = ctrl_spec_.d_ff;
    const int d_ff_pad = ((d_ff + 15) / 16) * 16;
    const auto& blk0   = ctrl_spec_.blocks[0];

    // Transpose W_dw5 [D, 25] -> [25, D] for 100% coalesced L1 warp loads!
    //   For type 15 (`poincare_wcycle_l2`), pre-expand W_dw5_eff = W_st * B_st ONCE at load time (0 extra runtime FLOPs!)
    {
      std::vector<float> h_dw5_eff;
      const float* src_dw = nullptr;
      if (ctrl_spec_.HasDw5Stencil()) {
        const auto sb = mg_ctrl::CtrlBuildDw5StencilBasis(g);
        h_dw5_eff.assign(size_t(D) * 25u, 0.0f);
        mg_ctrl::detail::CtrlDw5ExpandStencil(sb, params.data() + blk0.off_w_st, D, h_dw5_eff.data());
        src_dw = h_dw5_eff.data();
      } else {
        src_dw = params.data() + blk0.off_w_dw5;
      }
      std::vector<float> h_dw5_T(size_t(25) * size_t(D));
      for (int d = 0; d < D; ++d) {
        for (int tap = 0; tap < 25; ++tap) {
          h_dw5_T[size_t(tap) * size_t(D) + size_t(d)] = src_dw[size_t(d) * 25u + size_t(tap)];
        }
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_w_dw5_T_, h_dw5_T.size() * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_w_dw5_T_, h_dw5_T.data(), h_dw5_T.size() * sizeof(float),
                                        cudaMemcpyHostToDevice));
    }

    if (ctrl_spec_.HasCurvature()) {
      const int hs = ctrl_spec_.HSpin();
      std::vector<float> h_curv(static_cast<size_t>(hs));
      for (int h = 0; h < hs; ++h) {
        h_curv[size_t(h)] = mg_ctrl::kCtrlPoincareCMax * mg_ctrl::detail::Sigf(params[size_t(ctrl_spec_.off_kap + h)]);
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_curv_, h_curv.size() * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_curv_, h_curv.data(), h_curv.size() * sizeof(float),
                                        cudaMemcpyHostToDevice));
    }

    int mac_bins = 0;
    int mac_M    = 0;
    if (arch_mode_ == 3) {
      const int hs = ctrl_spec_.HSpin();
      std::vector<float> h_curv_mac(static_cast<size_t>(hs));
      for (int h = 0; h < hs; ++h) {
        h_curv_mac[size_t(h)] = mg_ctrl::kCtrlPoincareCMax * mg_ctrl::detail::Sigf(params[size_t(ctrl_spec_.off_kap_mac + h)]);
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_curv_mac_, h_curv_mac.size() * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_curv_mac_, h_curv_mac.data(), h_curv_mac.size() * sizeof(float),
                                        cudaMemcpyHostToDevice));

      const auto mg = mg_ctrl::CtrlBuildMacroGrid(g.R, g.C, g.sym_mode);
      mac_M    = mg.M;
      mac_bins = mg.mac_bins;
      std::vector<uint8_t> h_reg_off(size_t(mac_M + 1), 0u);
      for (int m = 0; m < mac_M; ++m) {
        h_reg_off[size_t(m + 1)] = static_cast<uint8_t>(h_reg_off[size_t(m)] + mg.reg_cnt[size_t(m)]);
      }
      std::vector<uint8_t> h_reg_sites(size_t(g.N), 0u);
      std::vector<uint8_t> cur_pos(h_reg_off.begin(), h_reg_off.begin() + mac_M);
      for (int sq = 0; sq < g.N; ++sq) {
        const int m = int(mg.reg_of[size_t(sq)]);
        h_reg_sites[cur_pos[size_t(m)]++] = static_cast<uint8_t>(sq);
      }
      std::vector<uint16_t> h_orb_T(size_t(mac_M * mac_M), 0u);
      for (int i = 0; i < mac_M; ++i) {
        for (int j = 0; j < mac_M; ++j) {
          h_orb_T[size_t(j * mac_M + i)] = mg.mac_orb_idx[size_t(i * mac_M + j)];
        }
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_reg_of_, mg.reg_of.size() * sizeof(uint8_t)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_reg_of_, mg.reg_of.data(), mg.reg_of.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_reg_off_, h_reg_off.size() * sizeof(uint8_t)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_reg_off_, h_reg_off.data(), h_reg_off.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_reg_sites_, h_reg_sites.size() * sizeof(uint8_t)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_reg_sites_, h_reg_sites.data(), h_reg_sites.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_reg_inv_cnt_, mg.reg_inv_cnt.size() * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_reg_inv_cnt_, mg.reg_inv_cnt.data(), mg.reg_inv_cnt.size() * sizeof(float), cudaMemcpyHostToDevice));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_mac_orb_T_, h_orb_T.size() * sizeof(uint16_t)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_mac_orb_T_, h_orb_T.data(), h_orb_T.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }

    // Pack ALL 5 Tensor-Core GEMM matrices into pre-swizzled m16n8k16 INT8 tiles!
    UploadPackedMmaInt8(params.data() + blk0.off_w_pw, D, D, D_pad, D_pad, d_w_pw_i8_, d_s_pw_);
    UploadPackedQkvChunked(params.data() + blk0.off_w_qkv, H, D, D_pad, H_chunk, d_w_qkv_i8_, d_s_qkv_,
                           (arch_mode_ == 3) ? (params.data() + ctrl_spec_.off_g_mqkv) : nullptr,
                           (arch_mode_ == 3) ? &d_s_mqkv_ : nullptr);
    UploadPackedWoChunked(params.data() + blk0.off_w_o, D, D_pad, H, H_chunk, d_w_o_i8_, d_s_wo_);
    UploadPackedMmaInt8(params.data() + blk0.off_w_gu,                    d_ff, D, d_ff_pad, D_pad, d_w_gate_i8_, d_s_gate_);
    UploadPackedMmaInt8(params.data() + blk0.off_w_gu + size_t(d_ff) * D, d_ff, D, d_ff_pad, D_pad, d_w_up_i8_,   d_s_up_);

    std::vector<float> h_s_dn;
    float* dummy_sdn = nullptr;
    UploadPackedMmaInt8(params.data() + blk0.off_w_dn, D, d_ff, D_pad, d_ff_pad, d_w_dn_i8_, dummy_sdn, &h_s_dn);

    // Pre-multiply flq_m_eff[k, d] = s_dn[d] * (flq_m[k, d] for types 12/13 OR alpha_m[k, d] for type 7)!
    const int off_scale_m = (arch_mode_ == 2) ? ctrl_spec_.off_alpha_m : ctrl_spec_.off_flq_m;
    std::vector<float> h_flq_meff(size_t(ctrl_spec_.K) * size_t(D_pad), 0.0f);
    for (int k = 0; k < ctrl_spec_.K; ++k) {
      for (int d = 0; d < D; ++d) {
        h_flq_meff[size_t(k) * size_t(D_pad) + size_t(d)] =
            h_s_dn[size_t(d)] * params[size_t(off_scale_m + k * D + d)];
      }
    }
    SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_flq_m_eff_, h_flq_meff.size() * sizeof(float)));
    SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_flq_m_eff_, h_flq_meff.data(), h_flq_meff.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));

    int dist_bins = 0;
    if (ctrl_spec_.use_loxo_rel) {
      auto dlut = mg_ctrl::CtrlBuildDistLut(g.sym_mode, g.R, g.C);
      std::vector<float> uniq_d;
      uniq_d.push_back(0.0f);
      for (float d : dlut) {
        if (d > 0.0f) uniq_d.push_back(d);
      }
      std::sort(uniq_d.begin() + 1, uniq_d.end());
      uniq_d.erase(std::unique(uniq_d.begin() + 1, uniq_d.end()), uniq_d.end());
      dist_bins = static_cast<int>(uniq_d.size());

      std::vector<uint16_t> h_dbin_T(dlut.size(), 0u);
      for (int i = 0; i < g.N; ++i) {
        for (int j = 0; j < g.N; ++j) {
          const float d = dlut[size_t(i) * size_t(g.N) + size_t(j)];
          uint16_t b_id = 0u;
          if (d > 0.0f) {
            auto it = std::lower_bound(uniq_d.begin() + 1, uniq_d.end(), d);
            b_id = static_cast<uint16_t>(it - uniq_d.begin());
          }
          h_dbin_T[size_t(j) * size_t(g.N) + size_t(i)] = b_id;
        }
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_dist_bin_, h_dbin_T.size() * sizeof(uint16_t)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_dist_bin_, h_dbin_T.data(), h_dbin_T.size() * sizeof(uint16_t),
                                        cudaMemcpyHostToDevice));

      std::vector<float4> h_lut(size_t(H) * size_t(dist_bins));
      for (int h = 0; h < H; ++h) {
        const float eta   = mg_ctrl::detail::Spf(params[size_t(blk0.off_loxo_a + h)]);
        const float delta = mg_ctrl::detail::Spf(params[size_t(blk0.off_loxo_b + h)]);
        h_lut[size_t(h * dist_bins + 0)] = make_float4(0.0f, 1.0f, 0.0f, 0.0f);
        for (int u = 1; u < dist_bins; ++u) {
          const float d = uniq_d[size_t(u)];
          const float phi = std::min(eta * d, 8.0f);
          const float e1 = std::exp(-phi);
          const float e2 = e1 * e1;
          const float inv_1pe2 = 1.0f / (1.0f + e2);
          const float t = (1.0f - e2) * inv_1pe2;
          const float s = (2.0f * e1) * inv_1pe2;
          const float c_bias = -delta * d + std::log(0.5f * (1.0f + e2));
          h_lut[size_t(h * dist_bins + u)] = make_float4(t, s, c_bias, 0.0f);
        }
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_loxo_lut_, h_lut.size() * sizeof(float4)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_loxo_lut_, h_lut.data(), h_lut.size() * sizeof(float4),
                                        cudaMemcpyHostToDevice));
    } else {
      auto lut = mg_ctrl::CtrlBuildRelBinLut(g.sym_mode, g.R, g.C);
      std::vector<uint16_t> lut_T(lut.size(), 0u);
      for (int i = 0; i < g.N; ++i) {
        for (int j = 0; j < g.N; ++j) {
          lut_T[size_t(j) * size_t(g.N) + size_t(i)] = lut[size_t(i) * size_t(g.N) + size_t(j)];
        }
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_rel_lut_, lut_T.size() * sizeof(uint16_t)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_rel_lut_, lut_T.data(), lut_T.size() * sizeof(uint16_t),
                                        cudaMemcpyHostToDevice));
    }

    dw_ = mobius_ptx_detail::MobiusDeviceWeights{};
    dw_.K          = ctrl_spec_.K;
    dw_.d_ff       = d_ff;
    dw_.d_ff_pad   = d_ff_pad;
    dw_.h_stride   = d_ff_pad + 8;
    dw_.n_ff_tiles = d_ff_pad / 8;
    dw_.n_ff_k16   = d_ff_pad / 16;
    dw_.rel_bins   = g.rel_bins;
    dw_.dist_bins  = dist_bins;
    dw_.p_f32      = d_params_f32_;
    dw_.off_w_in   = ctrl_spec_.off_w_in;
    dw_.off_b_in   = ctrl_spec_.off_b_in;
    dw_.off_g_a    = blk0.off_g_a;
    dw_.off_w_dw5  = blk0.off_w_dw5;
    dw_.off_e_rel  = blk0.off_e_rel;
    dw_.off_w_se1  = blk0.off_w_se1;
    dw_.off_b_se1  = blk0.off_b_se1;
    dw_.off_w_se2  = blk0.off_w_se2;
    dw_.off_b_se2  = blk0.off_b_se2;
    dw_.off_g_m    = blk0.off_g_m;
    dw_.off_a_teth = blk0.off_a_teth;
    dw_.off_b_mix  = blk0.off_b_mix;
    dw_.off_flq_a  = (arch_mode_ == 2) ? ctrl_spec_.off_alpha_a : ctrl_spec_.off_flq_a;
    dw_.off_g_fin  = ctrl_spec_.off_g_fin;
    dw_.off_sa        = ctrl_spec_.off_sa;
    dw_.off_sm        = ctrl_spec_.off_sm;
    dw_.K_m           = ctrl_spec_.K_m;
    dw_.mac_bins      = mac_bins;
    dw_.off_e_mac     = ctrl_spec_.off_e_mac;
    dw_.off_g_mac     = ctrl_spec_.off_g_mac;
    dw_.off_s_mac     = ctrl_spec_.off_s_mac;
    dw_.off_flq_mac   = ctrl_spec_.off_flq_mac;
    dw_.off_flq_fb    = ctrl_spec_.off_flq_fb;
    dw_.off_flq_r2    = ctrl_spec_.off_flq_r2;
    dw_.off_g_fin_mac = ctrl_spec_.off_g_fin_mac;
    dw_.off_g_pm      = ctrl_spec_.off_g_pm;
    dw_.w_dw5_T       = d_w_dw5_T_;
    dw_.c_curv        = d_curv_;
    dw_.c_curv_mac    = d_curv_mac_;
    dw_.w_pw_i8       = d_w_pw_i8_;
    dw_.s_pw          = d_s_pw_;
    dw_.w_qkv_i8      = d_w_qkv_i8_;
    dw_.s_qkv         = d_s_qkv_;
    dw_.s_mqkv        = d_s_mqkv_;
    dw_.w_o_i8        = d_w_o_i8_;
    dw_.s_wo          = d_s_wo_;
    dw_.w_gate_i8     = d_w_gate_i8_;
    dw_.s_gate        = d_s_gate_;
    dw_.w_up_i8       = d_w_up_i8_;
    dw_.s_up          = d_s_up_;
    dw_.w_dn_i8       = d_w_dn_i8_;
    dw_.flq_m_eff     = d_flq_m_eff_;
    dw_.rel_lut_T     = d_rel_lut_;
    dw_.dist_bin_T    = d_dist_bin_;
    dw_.loxo_lut      = d_loxo_lut_;
    dw_.reg_of        = d_reg_of_;
    dw_.reg_off       = d_reg_off_;
    dw_.reg_sites     = d_reg_sites_;
    dw_.reg_inv_cnt   = d_reg_inv_cnt_;
    dw_.mac_orb_T     = d_mac_orb_T_;
    dw_.ro = ctrl_gpu_detail::ReadoutOffsets{
        g.N, g.C_in, D, g.pol_rank, g.n_actions, g.n_promo,
        g.policy_mode, ctrl_spec_.val_head_mode, ctrl_spec_.val_hid, ctrl_spec_.promo_mode,
        ctrl_spec_.off_wpol, ctrl_spec_.off_upol, ctrl_spec_.off_vpol, ctrl_spec_.off_vgap, ctrl_spec_.off_bpol,
        ctrl_spec_.off_wpass, ctrl_spec_.off_wpass_gap, ctrl_spec_.off_bpass,
        ctrl_spec_.off_wfrom, ctrl_spec_.off_wto, ctrl_spec_.off_wbf, ctrl_spec_.off_wbt,
        ctrl_spec_.off_wval, ctrl_spec_.off_bval, ctrl_spec_.off_wmar, ctrl_spec_.off_bmar,
        ctrl_spec_.off_wvh, ctrl_spec_.off_bvh, ctrl_spec_.off_wwdl, ctrl_spec_.off_bwdl,
        ctrl_spec_.off_wpromo, ctrl_spec_.off_bpromo, ctrl_spec_.off_wpromo_from, ctrl_spec_.off_wpromo_to
    };

    // Configure dynamic SMEM & L1 carveout for exact (geometry, loxo, arch_mode) kernel!
    const bool loxo = ctrl_spec_.use_loxo_rel;
#if !defined(SPINOR_FUSED_ONLY_8X8) && !defined(SPINOR_FUSED_ONLY_11X11)
    if (g.R == 9 && D == 30) {
      if (loxo) DispatchConfigureArch<9, 9, 30, 3, 8, 12, true, false>();
      else      DispatchConfigureArch<9, 9, 30, 3, 8, 12, false, false>();
    } else if (g.R == 9 && D == 48) {
      if (loxo) DispatchConfigureArch<9, 9, 48, 4, 8, 16, true, true>();
      else      DispatchConfigureArch<9, 9, 48, 4, 8, 16, false, true>();
    } else if (g.R == 9 && D == 96) {
      if (loxo) DispatchConfigureArch<9, 9, 96, 8, 8, 24, true, false>();
      else      DispatchConfigureArch<9, 9, 96, 8, 8, 24, false, false>();
    } else
#endif
#if !defined(SPINOR_FUSED_ONLY_8X8) && !defined(SPINOR_FUSED_ONLY_9X9)
    if (g.R == 11 && D == 30) {
      if (loxo) DispatchConfigureArch<11, 11, 30, 3, 8, 12, true, false>();
      else      DispatchConfigureArch<11, 11, 30, 3, 8, 12, false, false>();
    } else if (g.R == 11 && D == 48) {
      if (loxo) DispatchConfigureArch<11, 11, 48, 4, 8, 16, true, true>();
      else      DispatchConfigureArch<11, 11, 48, 4, 8, 16, false, true>();
    } else
#endif
#if !defined(SPINOR_FUSED_ONLY_9X9) && !defined(SPINOR_FUSED_ONLY_11X11)
    if (g.R == 8 && D == 48) {
      if (loxo) DispatchConfigureArch<8, 8, 48, 4, 8, 16, true, false>();
      else      DispatchConfigureArch<8, 8, 48, 4, 8, 16, false, false>();
    } else if (g.R == 8 && D == 60) {
      if (loxo) DispatchConfigureArch<8, 8, 60, 6, 8, 16, true, true>();
      else      DispatchConfigureArch<8, 8, 60, 6, 8, 16, false, true>();
    } else if (g.R == 8 && D == 96) {
      if (loxo) DispatchConfigureArch<8, 8, 96, 8, 8, 24, true, true>();
      else      DispatchConfigureArch<8, 8, 96, 8, 8, 24, false, true>();
    } else if (g.R == 8 && D == 144) {
      if (loxo) DispatchConfigureArch<8, 8, 144, 12, 8, 32, true, true>();
      else      DispatchConfigureArch<8, 8, 144, 12, 8, 32, false, true>();
    } else
#endif
    {
      throw std::runtime_error("MobiusFusedEvaluator: kernel geometry not compiled into this binary!");
    }

    const size_t mb = static_cast<size_t>(eval_spec_.max_batch);
    const size_t plane_bytes  = mb * size_t(eval_spec_.PlaneBytes());
    const size_t logit_bytes  = mb * size_t(g.n_actions) * sizeof(float);
    const size_t factor_bytes = is_factorized_ ? (mb * size_t(eval_spec_.FactorF16Stride()) * sizeof(uint16_t)) : 0u;
    const size_t val_bytes    = mb * sizeof(float);
    const size_t promo_floats = static_cast<size_t>(eval_spec_.PromoFloats());
    const size_t promo_bytes  = (promo_floats > 0u) ? (mb * promo_floats * sizeof(float)) : 0u;
    const size_t t0_g_bytes   = (arch_mode_ == 0 && !t0_in_smem_) ? (mb * size_t(g.N * D) * sizeof(__half)) : 0u;
    const size_t mcur_g_bytes = (arch_mode_ == 3 && !mcur_in_smem_) ? (mb * size_t(mac_M * D) * sizeof(float)) : 0u;

    for (int s = 0; s < num_slots_; ++s) {
      auto& sl = slots_[static_cast<size_t>(s)];
      SPINOR_CTRL_CUDA_CHECK(cudaStreamCreateWithFlags(&sl.stream, cudaStreamNonBlocking));
      SPINOR_CTRL_CUDA_CHECK(cudaEventCreateWithFlags(&sl.done_ev, cudaEventDisableTiming));

      SPINOR_CTRL_CUDA_CHECK(cudaMallocHost(&sl.h_planes, plane_bytes));
      if (is_factorized_) {
        SPINOR_CTRL_CUDA_CHECK(cudaMallocHost(&sl.h_factor_f16, factor_bytes));
      } else {
        SPINOR_CTRL_CUDA_CHECK(cudaMallocHost(&sl.h_logits, logit_bytes));
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMallocHost(&sl.h_val, val_bytes));
      SPINOR_CTRL_CUDA_CHECK(cudaMallocHost(&sl.h_mar, val_bytes));
      if (promo_bytes > 0u) SPINOR_CTRL_CUDA_CHECK(cudaMallocHost(&sl.h_promo, promo_bytes));

      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_planes, plane_bytes));
      if (t0_g_bytes > 0u) SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_t0, t0_g_bytes));
      if (mcur_g_bytes > 0u) SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_mcur, mcur_g_bytes));
      if (is_factorized_) {
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_factor_f16, factor_bytes));
      } else {
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_logits, logit_bytes));
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_val, val_bytes));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_mar, val_bytes));
      if (promo_bytes > 0u) SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_promo, promo_bytes));

      std::memset(sl.h_planes, 0, plane_bytes);
      SPINOR_CTRL_CUDA_CHECK(cudaMemset(sl.d_planes, 0, plane_bytes));
      sl.graphs.assign(mb + 1u, nullptr);
      sl.execs.assign(mb + 1u, nullptr);
    }

    if (cfg_.use_graphs && cfg_.precapture) {
      static constexpr int kFixedBs[] = {1, 4, 8, 16, 32, 64};
      for (int s = 0; s < num_slots_; ++s) {
        for (int b : kFixedBs) {
          if (b <= eval_spec_.max_batch) {
            EnsureGraphCaptured(slots_[static_cast<size_t>(s)], b);
          }
        }
      }
      SubmitSlotAsync(0, 1);
      WaitSlot(0);
    }
  }

  void LaunchFusedKernel(Slot& sl, int B) {
    const int R = ctrl_spec_.game.R;
    const int D = ctrl_spec_.D;
    const bool loxo = ctrl_spec_.use_loxo_rel;
#if !defined(SPINOR_FUSED_ONLY_8X8) && !defined(SPINOR_FUSED_ONLY_11X11)
    if (R == 9 && D == 30) {
      if (loxo) DispatchLaunchArch<9, 9, 30, 3, 8, 12, true, false>(sl, B);
      else      DispatchLaunchArch<9, 9, 30, 3, 8, 12, false, false>(sl, B);
      return;
    }
    if (R == 9 && D == 48) {
      if (loxo) DispatchLaunchArch<9, 9, 48, 4, 8, 16, true, true>(sl, B);
      else      DispatchLaunchArch<9, 9, 48, 4, 8, 16, false, true>(sl, B);
      return;
    }
    if (R == 9 && D == 96) {
      if (loxo) DispatchLaunchArch<9, 9, 96, 8, 8, 24, true, false>(sl, B);
      else      DispatchLaunchArch<9, 9, 96, 8, 8, 24, false, false>(sl, B);
      return;
    }
#endif
#if !defined(SPINOR_FUSED_ONLY_8X8) && !defined(SPINOR_FUSED_ONLY_9X9)
    if (R == 11 && D == 30) {
      if (loxo) DispatchLaunchArch<11, 11, 30, 3, 8, 12, true, false>(sl, B);
      else      DispatchLaunchArch<11, 11, 30, 3, 8, 12, false, false>(sl, B);
      return;
    }
    if (R == 11 && D == 48) {
      if (loxo) DispatchLaunchArch<11, 11, 48, 4, 8, 16, true, true>(sl, B);
      else      DispatchLaunchArch<11, 11, 48, 4, 8, 16, false, true>(sl, B);
      return;
    }
#endif
#if !defined(SPINOR_FUSED_ONLY_9X9) && !defined(SPINOR_FUSED_ONLY_11X11)
    if (R == 8 && D == 48) {
      if (loxo) DispatchLaunchArch<8, 8, 48, 4, 8, 16, true, false>(sl, B);
      else      DispatchLaunchArch<8, 8, 48, 4, 8, 16, false, false>(sl, B);
      return;
    }
    if (R == 8 && D == 60) {
      if (loxo) DispatchLaunchArch<8, 8, 60, 6, 8, 16, true, true>(sl, B);
      else      DispatchLaunchArch<8, 8, 60, 6, 8, 16, false, true>(sl, B);
      return;
    }
    if (R == 8 && D == 96) {
      if (loxo) DispatchLaunchArch<8, 8, 96, 8, 8, 24, true, true>(sl, B);
      else      DispatchLaunchArch<8, 8, 96, 8, 8, 24, false, true>(sl, B);
      return;
    }
    if (R == 8 && D == 144) {
      if (loxo) DispatchLaunchArch<8, 8, 144, 12, 8, 32, true, true>(sl, B);
      else      DispatchLaunchArch<8, 8, 144, 12, 8, 32, false, true>(sl, B);
      return;
    }
#endif
  }

  void EnqueueSlotWork(Slot& sl, int B) {
    const size_t pb = size_t(B) * size_t(eval_spec_.PlaneBytes());
    const size_t vb = size_t(B) * sizeof(float);
    SPINOR_CTRL_CUDA_CHECK(cudaMemcpyAsync(sl.d_planes, sl.h_planes, pb, cudaMemcpyHostToDevice, sl.stream));
    LaunchFusedKernel(sl, B);
    if (is_factorized_) {
      const size_t fb = size_t(B) * size_t(eval_spec_.FactorF16Stride()) * sizeof(uint16_t);
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpyAsync(sl.h_factor_f16, sl.d_factor_f16, fb, cudaMemcpyDeviceToHost, sl.stream));
    } else {
      const size_t lb = size_t(B) * size_t(eval_spec_.n_actions) * sizeof(float);
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpyAsync(sl.h_logits, sl.d_logits, lb, cudaMemcpyDeviceToHost, sl.stream));
    }
    SPINOR_CTRL_CUDA_CHECK(cudaMemcpyAsync(sl.h_val, sl.d_val, vb, cudaMemcpyDeviceToHost, sl.stream));
    SPINOR_CTRL_CUDA_CHECK(cudaMemcpyAsync(sl.h_mar, sl.d_mar, vb, cudaMemcpyDeviceToHost, sl.stream));
    const size_t pf = static_cast<size_t>(eval_spec_.PromoFloats());
    if (pf > 0u) {
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpyAsync(sl.h_promo, sl.d_promo, size_t(B) * pf * sizeof(float),
                                             cudaMemcpyDeviceToHost, sl.stream));
    }
  }

  void EnsureGraphCaptured(Slot& sl, int B) {
    const size_t bi = static_cast<size_t>(B);
    if (sl.execs[bi] != nullptr) return;
    SPINOR_CTRL_CUDA_CHECK(cudaStreamBeginCapture(sl.stream, cudaStreamCaptureModeRelaxed));
    EnqueueSlotWork(sl, B);
    SPINOR_CTRL_CUDA_CHECK(cudaStreamEndCapture(sl.stream, &sl.graphs[bi]));
    SPINOR_CTRL_CUDA_CHECK(cudaGraphInstantiate(&sl.execs[bi], sl.graphs[bi], nullptr, nullptr, 0));
  }

  CtrlGpuConfig cfg_;
  int num_slots_ = 4;
  int arch_mode_ = 0;  // 0=mobius_s2, 1=poincare_h3, 2=hybrid_conv_vit, 3=poincare_wcycle_l2
  mg_ctrl::CtrlSpec ctrl_spec_{};
  EvalSpec eval_spec_{};
  bool is_factorized_ = false;
  bool t0_in_smem_    = true;
  bool mcur_in_smem_  = false;
  std::string backend_name_;
  size_t smem_bytes_ = 0u;
  mobius_ptx_detail::MobiusDeviceWeights dw_{};

  float*    d_params_f32_  = nullptr;
  float*    d_w_dw5_T_     = nullptr;
  float*    d_curv_        = nullptr;
  float*    d_curv_mac_    = nullptr;
  uint32_t* d_w_pw_i8_     = nullptr;
  float*    d_s_pw_        = nullptr;
  uint32_t* d_w_qkv_i8_    = nullptr;
  float*    d_s_qkv_       = nullptr;
  float*    d_s_mqkv_      = nullptr;
  uint32_t* d_w_o_i8_      = nullptr;
  float*    d_s_wo_        = nullptr;
  uint32_t* d_w_gate_i8_   = nullptr;
  float*    d_s_gate_      = nullptr;
  uint32_t* d_w_up_i8_     = nullptr;
  float*    d_s_up_        = nullptr;
  uint32_t* d_w_dn_i8_     = nullptr;
  float*    d_flq_m_eff_   = nullptr;
  uint16_t* d_rel_lut_     = nullptr;
  uint16_t* d_dist_bin_    = nullptr;
  float4*   d_loxo_lut_    = nullptr;
  uint8_t*  d_reg_of_      = nullptr;
  uint8_t*  d_reg_off_     = nullptr;
  uint8_t*  d_reg_sites_   = nullptr;
  float*    d_reg_inv_cnt_ = nullptr;
  uint16_t* d_mac_orb_T_   = nullptr;

  std::array<Slot, kMaxSlots> slots_{};
};

using PoincareFusedEvaluator = MobiusFusedEvaluator;
using HybridFusedEvaluator   = MobiusFusedEvaluator;
using WCycleL2FusedEvaluator = MobiusFusedEvaluator;

}  // namespace spinor_turbo
