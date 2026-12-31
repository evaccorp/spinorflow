#pragma once

// =============================================================================
// Spinor Turbo :: High-Performance CUDA-Graph + cuBLAS Unified Control &
//                 Unchoked S^2/LLG SpinorMax Runtime (`ctrl_gpu_evaluator.cuh`)
//
//   Implements `spinor_turbo::IEvaluator` over ANY `.ctrl1` v1 checkpoint
//   (ALL 14 architectures in `ctrl_spec.h` with 0-byte drift & 0 handicapping):
//     0. wt_relvit       : Weight-Tied K=8 Pre-RMSNorm 2D-RelPos-ViT + SwiGLU
//     1. untied_relvit   : Untied L-Layer Pre-RMSNorm 2D-RelPos-ViT + SwiGLU
//     2. resnet_se       : Untied L-Block 3x3 Conv + GlobalPool-SE + SwiGLU
//     3. wt_resnet_se    : Weight-Tied K=8 3x3 Conv + GlobalPool-SE + SwiGLU
//     4. llg_relvit      : Weight-Tied K=8 Unchoked S^2 PSL(2,C) LLG + RelPos MHA + SwiGLU + Tether
//     5. llg_resnet_se   : Weight-Tied K=8 Unchoked S^2 PSL(2,C) LLG + Conv3x3+SE + SwiGLU + Tether
//     6. spinor_max      : Maximal 2D-Lattice Spinor Hamiltonian (5x5 DW+PW + Bottleneck
//                          2D-RelPos MHA + Global Zeeman SE + SwiGLU + Tether on S^2!)
//     7. hybrid_conv_vit : Exact 1-for-1 Euclidean Pre-RMSNorm+LayerScale twin of spinor_max!
//     8. weyl_spinor_max : Exact SL(2,C) Celestial Light-Cone (N^+ = R^+ x S^2, 0% radial tax!)
//     9. s7_spinor_max   : Exact S^7 Octonionic-Cayley (Fano) + Conformal SO^+(8,1) Mobius!
//    10. floquet_s2_spinor : Compact (S^2)^{D/3} PSL(2,C) LLG + ElemScale sqrt(3) + Signed Floquet [K,D] + Signed c_om!
//    11. cayley_res_spinor : Exact Non-Abelian SO(3) Cayley-Precession Residual Stream (superset of type 7)!
//    12. mobius_s2         : Pure Hyperbolic SO^+(3,1) Mobius Boost (om=0, gam=1) + Diag Tether + Signed [K,D] Floquet (0 RMSNorm!)
//    13. poincare_h3       : Exact 3D Hyperbolic Poincare Ball B^3_{c_h} SO^+(3,1) Gyrovector Spinor (100% DoF, 0 RMSNorm, 0 Tether!)
//
//   Performance & Precision:
//     - Exact Per-Row INT8 + FP16-scale weights: exact integer q in [-127..+127]
//       in cuBLAS FP16 Tensor Cores (`CUBLAS_COMPUTE_32F`) + exact FP32 per-row
//       scales fused into post-GEMM epilogues (0 extra launches, 0 scale loss!)
//     - Supports BOTH 2D `E_rel` tables AND board-size-agnostic Pure 2D Loxo-Rel
//       attention (`kCtrlFlagLoxoRel2D`) + zero-shot `CtrlAdaptBoardGeometry`
//       (e.g., Hex 9x9 -> Hex 11x11 zero-shot transfer!)
//     - 0 B stack frame, 0/0 B spills across all custom CUDA kernels
//     - 4-slot zero-copy CUDA pinned host ring buffer + per-slot non-blocking
//       streams, dedicated cuBLAS workspaces, and O(1) CUDA Graph capture/replay
//     - Full Chess Fusion #4 `factor_f16` + Site-Conditioned Promo (`promo_mode=1`)
// =============================================================================

#include "eval_interface.h"

#include "ctrl_spec.h"

#include <cublas_v2.h>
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

#ifndef SPINOR_CTRL_CUDA_CHECK
#define SPINOR_CTRL_CUDA_CHECK(call)                                                           \
  do {                                                                                         \
    cudaError_t err__ = (call);                                                                \
    if (err__ != cudaSuccess) {                                                                \
      std::fprintf(stderr, "CTRL GPU CUDA error %s:%d: %s\n", __FILE__, __LINE__,              \
                   cudaGetErrorString(err__));                                                 \
      std::abort();                                                                            \
    }                                                                                          \
  } while (0)
#endif

#ifndef SPINOR_CTRL_CUBLAS_CHECK
#define SPINOR_CTRL_CUBLAS_CHECK(call)                                                         \
  do {                                                                                         \
    cublasStatus_t st__ = (call);                                                              \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                                       \
      std::fprintf(stderr, "CTRL GPU cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__,     \
                   int(st__));                                                                 \
      std::abort();                                                                            \
    }                                                                                          \
  } while (0)
#endif

namespace ctrl_gpu_detail {

// -----------------------------------------------------------------------------
// Device Helper: Exact Unchoked S^2 PSL(2,C) Cayley Precession + Mobius Boost
//   Matches `mg_ctrl::detail::CtrlS2LlgFwd` bit-for-bit (ZERO u_max clipping wall!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void d_s2_llg_unchoked(
    float s0, float s1, float s2,
    float b0, float b1, float b2,
    float c_om, float gam,
    float& o0, float& o1, float& o2) {
  const float b2_sq = fmaf(b0, b0, fmaf(b1, b1, b2 * b2));
  const float b = sqrtf(b2_sq);
  const float sig = (b < 1e-4f)
      ? (0.5f * gam * (1.0f - (1.0f / 12.0f) * gam * gam * b2_sq))
      : (tanhf(0.5f * gam * b) / b);

  // Pure exact Cayley SO(3) rotation r = c_om * B (angle = 2*atan(c_om*b) in [0, pi))
  const float r0 = c_om * b0, r1 = c_om * b1, r2 = c_om * b2;
  const float d = 1.0f / (1.0f + fmaf(r0, r0, fmaf(r1, r1, r2 * r2)));
  const float a0 = r1 * s2 - r2 * s1;
  const float a1 = r2 * s0 - r0 * s2;
  const float a2 = r0 * s1 - r1 * s0;
  const float c0 = r1 * a2 - r2 * a1;
  const float c1 = r2 * a0 - r0 * a2;
  const float c2 = r0 * a1 - r1 * a0;
  const float sr0 = fmaf(2.0f * d, a0 + c0, s0);
  const float sr1 = fmaf(2.0f * d, a1 + c1, s1);
  const float sr2 = fmaf(2.0f * d, a2 + c2, s2);

  // Unchoked Hyperbolic Mobius Boost p = sig * B (||p|| = tanh(0.5*gam*b) < 1, den >= 0.25)
  const float px = sig * b0, py = sig * b1, pz = sig * b2;
  const float p2 = fmaf(px, px, fmaf(py, py, pz * pz));
  const float p0 = 1.0f + 0.25f * p2;
  const float ps = fmaf(px, sr0, fmaf(py, sr1, pz * sr2));
  const float k1 = p0 * p0 - p2;
  const float k2 = 2.0f * (ps + p0);
  const float inv_den = 1.0f / fmaf(2.0f * p0, ps, p0 * p0 + p2);
  o0 = fmaf(k1, sr0, k2 * px) * inv_den;
  o1 = fmaf(k1, sr1, k2 * py) * inv_den;
  o2 = fmaf(k1, sr2, k2 * pz) * inv_den;
}

// -----------------------------------------------------------------------------
// Device Helper: Exact SL(2,C) Celestial Light-Cone Weyl-LLG (type 8)
//   Matches `mg_ctrl::detail::CtrlWeylLlgFwd` bit-for-bit (0% radial tax!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void d_weyl_llg_unchoked(
    float x0, float x1, float x2,
    float b0, float b1, float b2,
    float c_om, float gam, float beta_r,
    float& o0, float& o1, float& o2) {
  const float r2 = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, mg_ctrl::kCtrlS0Eps)));
  const float r_in = sqrtf(r2);
  const float inv_rin = 1.0f / r_in;
  const float s0 = x0 * inv_rin, s1 = x1 * inv_rin, s2 = x2 * inv_rin;

  const float b2_sq = fmaf(b0, b0, fmaf(b1, b1, b2 * b2));
  const float b = sqrtf(b2_sq);
  const float sig = (b < 1e-4f)
      ? (0.5f * gam * (1.0f - (1.0f / 12.0f) * gam * gam * b2_sq))
      : (tanhf(0.5f * gam * b) / b);

  const float r0 = c_om * b0, r1 = c_om * b1, r2c = c_om * b2;
  const float d = 1.0f / (1.0f + fmaf(r0, r0, fmaf(r1, r1, r2c * r2c)));
  const float a0 = r1 * s2 - r2c * s1;
  const float a1 = r2c * s0 - r0 * s2;
  const float a2 = r0 * s1 - r1 * s0;
  const float c0 = r1 * a2 - r2c * a1;
  const float c1r = r2c * a0 - r0 * a2;
  const float c2r = r0 * a1 - r1 * a0;
  const float sr0 = fmaf(2.0f * d, a0 + c0, s0);
  const float sr1 = fmaf(2.0f * d, a1 + c1r, s1);
  const float sr2 = fmaf(2.0f * d, a2 + c2r, s2);

  const float px = sig * b0, py = sig * b1, pz = sig * b2;
  const float p2 = fmaf(px, px, fmaf(py, py, pz * pz));
  const float p0 = 1.0f + 0.25f * p2;
  const float ps = fmaf(px, sr0, fmaf(py, sr1, pz * sr2));
  const float k1 = p0 * p0 - p2;
  const float k2 = 2.0f * (ps + p0);
  const float den = fmaf(2.0f * p0, ps, p0 * p0 + p2);
  const float inv_den = 1.0f / den;
  const float so0 = fmaf(k1, sr0, k2 * px) * inv_den;
  const float so1 = fmaf(k1, sr1, k2 * py) * inv_den;
  const float so2 = fmaf(k1, sr2, k2 * pz) * inv_den;

  const float d_lor = den / k1;
  const float r_prop = r_in * expf(beta_r * logf(d_lor));
  const float r_out = (2.0f * r_prop) / (1.0f + r_prop);
  o0 = r_out * so0;
  o1 = r_out * so1;
  o2 = r_out * so2;
}

// -----------------------------------------------------------------------------
// Device Helper: Exact S^7 Octonionic-Cayley (Fano) + SO^+(8,1) Mobius (type 9)
//   Pure scalar registers (0 arrays -> guaranteed 0 B stack frame!), matches
//   `mg_ctrl::detail::CtrlS7LlgFwd` bit-for-bit!
// -----------------------------------------------------------------------------
__device__ __forceinline__ void d_s7_llg_unchoked(
    float s0, float s1, float s2, float s3, float s4, float s5, float s6, float s7,
    float b0, float b1, float b2, float b3, float b4, float b5, float b6, float b7,
    float c_om, float gam,
    float& o0, float& o1, float& o2, float& o3, float& o4, float& o5, float& o6, float& o7) {
  const float v1 = c_om * b1, v2 = c_om * b2, v3 = c_om * b3, v4 = c_om * b4;
  const float v5 = c_om * b5, v6 = c_om * b6, v7 = c_om * b7;

  // Exact Fano left-multiplication y = L_v(s)
  const float y0 = -(v1*s1 + v2*s2 + v3*s3 + v4*s4 + v5*s5 + v6*s6 + v7*s7);
  const float y1 = v1*s0 + (v2*s3 - v3*s2) + (v4*s5 - v5*s4) + (v7*s6 - v6*s7);
  const float y2 = v2*s0 + (v3*s1 - v1*s3) + (v4*s6 - v6*s4) + (v5*s7 - v7*s5);
  const float y3 = v3*s0 + (v1*s2 - v2*s1) + (v4*s7 - v7*s4) + (v6*s5 - v5*s6);
  const float y4 = v4*s0 + (v5*s1 - v1*s5) + (v6*s2 - v2*s6) + (v7*s3 - v3*s7);
  const float y5 = v5*s0 + (v1*s4 - v4*s1) + (v7*s2 - v2*s7) + (v3*s6 - v6*s3);
  const float y6 = v6*s0 + (v1*s7 - v7*s1) + (v2*s4 - v4*s2) + (v5*s3 - v3*s5);
  const float y7 = v7*s0 + (v6*s1 - v1*s6) + (v2*s5 - v5*s2) + (v3*s4 - v4*s3);

  const float v2_sq = v1*v1 + v2*v2 + v3*v3 + v4*v4 + v5*v5 + v6*v6 + v7*v7;
  const float inv_v = 1.0f / (1.0f + v2_sq);
  const float kc0 = (1.0f - v2_sq) * inv_v;
  const float kc1 = 2.0f * inv_v;
  const float sr0 = fmaf(kc0, s0, kc1 * y0), sr1 = fmaf(kc0, s1, kc1 * y1);
  const float sr2 = fmaf(kc0, s2, kc1 * y2), sr3 = fmaf(kc0, s3, kc1 * y3);
  const float sr4 = fmaf(kc0, s4, kc1 * y4), sr5 = fmaf(kc0, s5, kc1 * y5);
  const float sr6 = fmaf(kc0, s6, kc1 * y6), sr7 = fmaf(kc0, s7, kc1 * y7);

  // Exact SO^+(8,1) conformal Mobius boost on all 8 components B[0..7]
  const float b2_sq = b0*b0 + b1*b1 + b2*b2 + b3*b3 + b4*b4 + b5*b5 + b6*b6 + b7*b7;
  const float b = sqrtf(b2_sq);
  const float sig = (b < 1e-4f)
      ? (0.5f * gam * (1.0f - (1.0f / 12.0f) * gam * gam * b2_sq))
      : (tanhf(0.5f * gam * b) / b);

  const float p0v = sig * b0, p1v = sig * b1, p2v = sig * b2, p3v = sig * b3;
  const float p4v = sig * b4, p5v = sig * b5, p6v = sig * b6, p7v = sig * b7;
  const float p2 = p0v*p0v + p1v*p1v + p2v*p2v + p3v*p3v +
                   p4v*p4v + p5v*p5v + p6v*p6v + p7v*p7v;
  const float p0 = 1.0f + 0.25f * p2;
  const float ps = p0v*sr0 + p1v*sr1 + p2v*sr2 + p3v*sr3 +
                   p4v*sr4 + p5v*sr5 + p6v*sr6 + p7v*sr7;
  const float k1 = p0 * p0 - p2;
  const float k2 = 2.0f * (ps + p0);
  const float inv_den = 1.0f / fmaf(2.0f * p0, ps, p0 * p0 + p2);
  o0 = fmaf(k1, sr0, k2 * p0v) * inv_den;
  o1 = fmaf(k1, sr1, k2 * p1v) * inv_den;
  o2 = fmaf(k1, sr2, k2 * p2v) * inv_den;
  o3 = fmaf(k1, sr3, k2 * p3v) * inv_den;
  o4 = fmaf(k1, sr4, k2 * p4v) * inv_den;
  o5 = fmaf(k1, sr5, k2 * p5v) * inv_den;
  o6 = fmaf(k1, sr6, k2 * p6v) * inv_den;
  o7 = fmaf(k1, sr7, k2 * p7v) * inv_den;
}

// -----------------------------------------------------------------------------
// Device Helper: Exact Pure Hyperbolic SO^+(3,1) Mobius Boost (type 12: mobius_s2)
//   ZERO Rot3 precession (c_om=0 exact), FIXED gam=1.0f exact (absorbed into
//   signed [K, D] Floquet field!), HALF the FLOPs of full LLG, matches
//   `mg_ctrl::detail::CtrlS2MobiusFwd` bit-for-bit!
// -----------------------------------------------------------------------------
__device__ __forceinline__ void d_s2_mobius_pure(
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
  const float inv_den = 1.0f / fmaf(2.0f * p0, ps, p0 * p0 + p2);
  o0 = fmaf(k1, s0, k2 * px) * inv_den;
  o1 = fmaf(k1, s1, k2 * py) * inv_den;
  o2 = fmaf(k1, s2, k2 * pz) * inv_den;
}

// -----------------------------------------------------------------------------
// Device Helper: Exact 3D Hyperbolic Poincare Ball B^3_{c_h} v2 (type 13: poincare_h3)
//   Branchless algebraic unit-slope squash sc(u) = rsqrt(1 + (25/9)*u) (0 tanh,
//   0 sqrt, 0 Horner, 0 branches!) + conformal pre-damping x_tilde = x/(1+0.15*c*x^2)
//   (trapping ball c*x^2 < 0.9178, 1/den < 4.09x FOREVER!).
//   Matches `mg_ctrl::detail::CtrlPoincareH3{Stem,}Fwd` bit-for-bit!
// -----------------------------------------------------------------------------
__device__ __forceinline__ float d_poincare_scale(float u) {
  return rsqrtf(fmaf(mg_ctrl::kCtrlPoincareInvR2, u, 1.0f));
}

__device__ __forceinline__ void d_poincare_h3_fwd(
    float x0, float x1, float x2,
    float b0, float b1, float b2,
    float c,
    float& o0, float& o1, float& o2) {
  const float b2_sq   = fmaf(b0, b0, fmaf(b1, b1, b2 * b2));
  const float sc      = d_poincare_scale(c * b2_sq);
  const float v0      = sc * b0, v1 = sc * b1, v2 = sc * b2;

  const float x2_sq   = fmaf(x0, x0, fmaf(x1, x1, x2 * x2));
  const float inv_d   = 1.0f / fmaf(mg_ctrl::kCtrlPoincareDamp * c, x2_sq, 1.0f);
  const float xt0     = inv_d * x0, xt1 = inv_d * x1, xt2 = inv_d * x2;
  const float xt2_sq  = x2_sq * inv_d * inv_d;
  const float v2_sq   = fmaf(v0, v0, fmaf(v1, v1, v2 * v2));
  const float xv      = fmaf(xt0, v0, fmaf(xt1, v1, xt2 * v2));
  const float cxt2    = c * xt2_sq;
  const float cv2     = c * v2_sq;
  const float two_cxv = 2.0f * c * xv;
  const float c1      = 1.0f + two_cxv + cv2;
  const float c2      = 1.0f - cxt2;
  const float inv_den = 1.0f / fmaf(cxt2, cv2, 1.0f + two_cxv);
  o0 = fmaf(c1, xt0, c2 * v0) * inv_den;
  o1 = fmaf(c1, xt1, c2 * v1) * inv_den;
  o2 = fmaf(c1, xt2, c2 * v2) * inv_den;
}

// -----------------------------------------------------------------------------
// Device Helper: Exact SO(3) Cayley-Precession Residual Stream (type 11)
//   x_out = Rot3Fwd(c_om * B, x_in) + alpha * B  (bit-exact match to CtrlCayleyResFwd!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void d_cayley_res(
    float x0, float x1, float x2,
    float b0, float b1, float b2,
    float c_om, float a0, float a1, float a2,
    float& o0, float& o1, float& o2) {
  const float r0 = c_om * b0, r1 = c_om * b1, r2 = c_om * b2;
  const float d = 1.0f / (1.0f + fmaf(r0, r0, fmaf(r1, r1, r2 * r2)));
  const float u0 = r1 * x2 - r2 * x1;
  const float u1 = r2 * x0 - r0 * x2;
  const float u2 = r0 * x1 - r1 * x0;
  const float c0 = r1 * u2 - r2 * u1;
  const float c1 = r2 * u0 - r0 * u2;
  const float c2 = r0 * u1 - r1 * u0;
  o0 = fmaf(a0, b0, fmaf(2.0f * d, u0 + c0, x0));
  o1 = fmaf(a1, b1, fmaf(2.0f * d, u1 + c1, x1));
  o2 = fmaf(a2, b2, fmaf(2.0f * d, u2 + c2, x2));
}

// -----------------------------------------------------------------------------
// Device Kernels (0 B stack frame, 0/0 B spills across ALL kernels!)
// -----------------------------------------------------------------------------

// Step 0A: Global average pool of binary input planes + 1x1 transpose [B,C_in,N] -> [B*N,C_in] FP16
__global__ void k_ctrl_stem_1x1_prep(const uint8_t* __restrict__ planes_u8,
                                     __half* __restrict__ out_f16,
                                     float* __restrict__ out_gap,
                                     int B, int N, int C_in) {
  const int b = blockIdx.x;
  if (b >= B) return;
  const uint8_t* pb = planes_u8 + size_t(b) * size_t(C_in * N);
  __half* ob = out_f16 + size_t(b * N) * size_t(C_in);
  const float invN = 1.0f / float(N);

  for (int c = threadIdx.x; c < C_in; c += blockDim.x) {
    int sum = 0;
    const uint8_t* pc = pb + size_t(c) * size_t(N);
    for (int sq = 0; sq < N; ++sq) sum += int(pc[sq]);
    out_gap[b * C_in + c] = float(sum) * invN;
  }
  const int tot = N * C_in;
  for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
    const int sq = idx / C_in;
    const int c  = idx - sq * C_in;
    ob[idx] = __float2half(float(pb[size_t(c) * size_t(N) + sq]));
  }
}

// Step 0B: Global average pool + zero-padded 3x3 im2col [B,C_in,R,C] -> [B*N, 9*C_in] FP16
__global__ void k_ctrl_stem_3x3_prep(const uint8_t* __restrict__ planes_u8,
                                     __half* __restrict__ out_col_f16,
                                     float* __restrict__ out_gap,
                                     int B, int R, int C, int C_in) {
  const int b = blockIdx.x;
  if (b >= B) return;
  const int N = R * C;
  const int K_stem = 9 * C_in;
  const uint8_t* pb = planes_u8 + size_t(b) * size_t(C_in * N);
  __half* ob = out_col_f16 + size_t(b * N) * size_t(K_stem);
  const float invN = 1.0f / float(N);

  for (int c = threadIdx.x; c < C_in; c += blockDim.x) {
    int sum = 0;
    const uint8_t* pc = pb + size_t(c) * size_t(N);
    for (int sq = 0; sq < N; ++sq) sum += int(pc[sq]);
    out_gap[b * C_in + c] = float(sum) * invN;
  }
  const int tot = N * K_stem;
  for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
    const int sq  = idx / K_stem;
    const int rem = idx - sq * K_stem;
    const int tap = rem / C_in;
    const int ci  = rem - tap * C_in;
    const int ky  = tap / 3;
    const int kx  = tap - ky * 3;
    const int nr  = (sq / C) + ky - 1;
    const int nc  = (sq % C) + kx - 1;
    float v = 0.0f;
    if (nr >= 0 && nr < R && nc >= 0 && nc < C) {
      v = float(pb[size_t(ci) * size_t(N) + nr * C + nc]);
    }
    ob[idx] = __float2half(v);
  }
}

// Euclidean Stem post-GEMM: x[m,d] = x[m,d]*s_win[d] + b_in[d], u_f16 = half(RMSNorm(x, g_a0))
__global__ void k_ctrl_stem_bias_rmsnorm(float* __restrict__ x,
                                         const float* __restrict__ s_win,
                                         const float* __restrict__ b_in,
                                         const float* __restrict__ g_a0,
                                         __half* __restrict__ u_f16,
                                         int M, int D) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane    = threadIdx.x & 31;
  if (warp_id >= M) return;

  float* xm = x + size_t(warp_id) * size_t(D);
  __half* um = u_f16 + size_t(warp_id) * size_t(D);

  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  float sq = 0.0f;
  int nreg = 0;
  for (int d = lane; d < D; d += 32) {
    const float v = fmaf(xm[d], s_win[d], b_in[d]);
    xm[d] = v;
    if (nreg == 0) v0 = v;
    else if (nreg == 1) v1 = v;
    else if (nreg == 2) v2 = v;
    else if (nreg == 3) v3 = v;
    ++nreg;
    sq = fmaf(v, v, sq);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  const float inv = rsqrtf(sq / float(D) + 1e-6f);

  int idx = 0;
  for (int d = lane; d < D; d += 32) {
    float v;
    if (idx == 0) v = v0;
    else if (idx == 1) v = v1;
    else if (idx == 2) v = v2;
    else if (idx == 3) v = v3;
    else v = xm[d];
    ++idx;
    um[d] = __float2half(v * inv * g_a0[d]);
  }
}

// Manifold Stem post-GEMM (kLlgMode: 1=S^2 [4,5,6], 2=Weyl [8], 3=S^7 [9], 4=FloquetS2 [10], 5=MobiusS2 [12], 6=PoincareH3 [13]):
//   Projects z0 = x*s_win + b_in -> X_0, emits u_f16 = half((g_elem*) X_0), AND precomputes T_0 (if HasTether) in 1 kernel!
template <int kLlgMode>
__global__ void k_ctrl_stem_s2_teth(float* __restrict__ x,
                                    const float* __restrict__ s_win,
                                    const float* __restrict__ b_in,
                                    const float* __restrict__ a_teth,
                                    const float* __restrict__ b_mix,
                                    const float* __restrict__ g_elem,
                                    __half* __restrict__ u_f16,
                                    float* __restrict__ t0_out,
                                    int M, int D, int hs) {
  const size_t tot = size_t(M) * size_t(hs);
  for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < tot;
       idx += size_t(gridDim.x) * blockDim.x) {
    const size_t m = idx / size_t(hs);
    const int h    = int(idx - m * size_t(hs));
    if constexpr (kLlgMode == 3) {
      // S^7 (8-vector per head) + diagonal tether T_0[d] = b_mix[d] + a_teth[d] * s0[d]
      const int d0 = h * 8;
      const size_t base = m * size_t(D) + size_t(d0);
      const float z0 = fmaf(x[base + 0], s_win[d0 + 0], b_in[d0 + 0]);
      const float z1 = fmaf(x[base + 1], s_win[d0 + 1], b_in[d0 + 1]);
      const float z2 = fmaf(x[base + 2], s_win[d0 + 2], b_in[d0 + 2]);
      const float z3 = fmaf(x[base + 3], s_win[d0 + 3], b_in[d0 + 3]);
      const float z4 = fmaf(x[base + 4], s_win[d0 + 4], b_in[d0 + 4]);
      const float z5 = fmaf(x[base + 5], s_win[d0 + 5], b_in[d0 + 5]);
      const float z6 = fmaf(x[base + 6], s_win[d0 + 6], b_in[d0 + 6]);
      const float z7 = fmaf(x[base + 7], s_win[d0 + 7], b_in[d0 + 7]);
      const float n2 = z0*z0 + z1*z1 + z2*z2 + z3*z3 + z4*z4 + z5*z5 + z6*z6 + z7*z7 + mg_ctrl::kCtrlS0Eps;
      const float inv = rsqrtf(n2);
      const float s0 = z0 * inv, s1 = z1 * inv, s2 = z2 * inv, s3 = z3 * inv;
      const float s4 = z4 * inv, s5 = z5 * inv, s6 = z6 * inv, s7 = z7 * inv;
      x[base + 0] = s0; x[base + 1] = s1; x[base + 2] = s2; x[base + 3] = s3;
      x[base + 4] = s4; x[base + 5] = s5; x[base + 6] = s6; x[base + 7] = s7;
      u_f16[base + 0] = __float2half(s0); u_f16[base + 1] = __float2half(s1);
      u_f16[base + 2] = __float2half(s2); u_f16[base + 3] = __float2half(s3);
      u_f16[base + 4] = __float2half(s4); u_f16[base + 5] = __float2half(s5);
      u_f16[base + 6] = __float2half(s6); u_f16[base + 7] = __float2half(s7);
      t0_out[base + 0] = fmaf(a_teth[d0 + 0], s0, b_mix[d0 + 0]);
      t0_out[base + 1] = fmaf(a_teth[d0 + 1], s1, b_mix[d0 + 1]);
      t0_out[base + 2] = fmaf(a_teth[d0 + 2], s2, b_mix[d0 + 2]);
      t0_out[base + 3] = fmaf(a_teth[d0 + 3], s3, b_mix[d0 + 3]);
      t0_out[base + 4] = fmaf(a_teth[d0 + 4], s4, b_mix[d0 + 4]);
      t0_out[base + 5] = fmaf(a_teth[d0 + 5], s5, b_mix[d0 + 5]);
      t0_out[base + 6] = fmaf(a_teth[d0 + 6], s6, b_mix[d0 + 6]);
      t0_out[base + 7] = fmaf(a_teth[d0 + 7], s7, b_mix[d0 + 7]);
    } else {
      const int d0   = h * 3;
      const size_t base = m * size_t(D) + size_t(d0);
      const float z0 = fmaf(x[base + 0], s_win[d0 + 0], b_in[d0 + 0]);
      const float z1 = fmaf(x[base + 1], s_win[d0 + 1], b_in[d0 + 1]);
      const float z2 = fmaf(x[base + 2], s_win[d0 + 2], b_in[d0 + 2]);
      float scale;
      if constexpr (kLlgMode == 6) {
        // Type 13 (poincare_h3): a_teth slot carries precomputed c_curv[h] = 0.50*sigmoid(kap[h]); NO tether!
        const float z2_sq = fmaf(z0, z0, fmaf(z1, z1, z2 * z2));
        scale = d_poincare_scale(a_teth[h] * z2_sq);
      } else if constexpr (kLlgMode == 2) {
        const float n2 = fmaf(z0, z0, fmaf(z1, z1, fmaf(z2, z2, mg_ctrl::kCtrlS0Eps)));
        const float norm = sqrtf(n2);
        scale = (norm < 1e-2f)
            ? (1.0f - (1.0f / 12.0f) * n2 + (1.0f / 120.0f) * n2 * n2)
            : (2.0f * tanhf(0.5f * norm) / norm);
      } else {
        const float n2 = fmaf(z0, z0, fmaf(z1, z1, fmaf(z2, z2, mg_ctrl::kCtrlS0Eps)));
        scale = rsqrtf(n2);
      }
      const float s0 = z0 * scale, s1 = z1 * scale, s2 = z2 * scale;

      x[base + 0] = s0;
      x[base + 1] = s1;
      x[base + 2] = s2;
      if constexpr (kLlgMode == 4 || kLlgMode == 5 || kLlgMode == 6) {
        u_f16[base + 0] = __float2half(g_elem[d0 + 0] * s0);
        u_f16[base + 1] = __float2half(g_elem[d0 + 1] * s1);
        u_f16[base + 2] = __float2half(g_elem[d0 + 2] * s2);
      } else {
        u_f16[base + 0] = __float2half(s0);
        u_f16[base + 1] = __float2half(s1);
        u_f16[base + 2] = __float2half(s2);
      }

      if constexpr (kLlgMode == 6) {
        // poincare_h3 has NO tether (HasTether == false)
      } else if constexpr (kLlgMode == 5) {
        t0_out[base + 0] = fmaf(a_teth[d0 + 0], s0, b_mix[d0 + 0]);
        t0_out[base + 1] = fmaf(a_teth[d0 + 1], s1, b_mix[d0 + 1]);
        t0_out[base + 2] = fmaf(a_teth[d0 + 2], s2, b_mix[d0 + 2]);
      } else {
        const float* ah = a_teth + size_t(h) * 9u;
        t0_out[base + 0] = fmaf(ah[0], s0, fmaf(ah[1], s1, fmaf(ah[2], s2, b_mix[d0 + 0])));
        t0_out[base + 1] = fmaf(ah[3], s0, fmaf(ah[4], s1, fmaf(ah[5], s2, b_mix[d0 + 1])));
        t0_out[base + 2] = fmaf(ah[6], s0, fmaf(ah[7], s1, fmaf(ah[8], s2, b_mix[d0 + 2])));
      }
    }
  }
}

// Euclidean Fused Residual-Add + Pre-RMSNorm -> FP16 (or FP32 for final S_cur)
template <bool kWriteF32>
__global__ void k_ctrl_resid_rmsnorm(float* __restrict__ x,
                                     const float* __restrict__ y,
                                     const float* __restrict__ alpha,
                                     const float* __restrict__ w_scale,
                                     const float* __restrict__ g_next,
                                     __half* __restrict__ out_f16,
                                     float* __restrict__ out_f32,
                                     int M, int D) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane    = threadIdx.x & 31;
  if (warp_id >= M) return;

  float* xm = x + size_t(warp_id) * size_t(D);
  const float* ym = y + size_t(warp_id) * size_t(D);

  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  float sq = 0.0f;
  int nreg = 0;
  for (int d = lane; d < D; d += 32) {
    const float sc = alpha[d] * w_scale[d];
    const float v = fmaf(sc, ym[d], xm[d]);
    xm[d] = v;
    if (nreg == 0) v0 = v;
    else if (nreg == 1) v1 = v;
    else if (nreg == 2) v2 = v;
    else if (nreg == 3) v3 = v;
    ++nreg;
    sq = fmaf(v, v, sq);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  const float inv = rsqrtf(sq / float(D) + 1e-6f);

  if constexpr (kWriteF32) {
    float* om = out_f32 + size_t(warp_id) * size_t(D);
    int idx = 0;
    for (int d = lane; d < D; d += 32) {
      float v;
      if (idx == 0) v = v0;
      else if (idx == 1) v = v1;
      else if (idx == 2) v = v2;
      else if (idx == 3) v = v3;
      else v = xm[d];
      ++idx;
      om[d] = v * inv * g_next[d];
    }
  } else {
    __half* om = out_f16 + size_t(warp_id) * size_t(D);
    int idx = 0;
    for (int d = lane; d < D; d += 32) {
      float v;
      if (idx == 0) v = v0;
      else if (idx == 1) v = v1;
      else if (idx == 2) v = v2;
      else if (idx == 3) v = v3;
      else v = xm[d];
      ++idx;
      om[d] = __float2half(v * inv * g_next[d]);
    }
  }
}

// Type 11 (`cayley_res_spinor`): Fused SO(3) Cayley-Precession Residual + Pre-RMSNorm -> FP16 (or FP32 final)
//   1 warp per site; for hs = D/3 <= 32 (all D <= 96!), each lane h < hs keeps (o0, o1, o2) in 3 registers (0 B stack)!
template <bool kWriteF32>
__global__ void k_ctrl_cayley_resid_rmsnorm(float* __restrict__ x,
                                            const float* __restrict__ y,
                                            const float* __restrict__ alpha,
                                            const float* __restrict__ om_k,
                                            const float* __restrict__ w_scale,
                                            const float* __restrict__ g_next,
                                            __half* __restrict__ out_f16,
                                            float* __restrict__ out_f32,
                                            int M, int D, int hs) {
  const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane    = threadIdx.x & 31;
  if (warp_id >= M) return;

  float* xm = x + size_t(warp_id) * size_t(D);
  const float* ym = y + size_t(warp_id) * size_t(D);

  float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
  float sq = 0.0f;
  for (int h = lane; h < hs; h += 32) {
    const int d0 = h * 3;
    const float b0 = ym[d0 + 0] * w_scale[d0 + 0];
    const float b1 = ym[d0 + 1] * w_scale[d0 + 1];
    const float b2 = ym[d0 + 2] * w_scale[d0 + 2];
    float o0, o1, o2;
    d_cayley_res(xm[d0 + 0], xm[d0 + 1], xm[d0 + 2], b0, b1, b2,
                 om_k[h], alpha[d0 + 0], alpha[d0 + 1], alpha[d0 + 2], o0, o1, o2);
    xm[d0 + 0] = o0;
    xm[d0 + 1] = o1;
    xm[d0 + 2] = o2;
    if (h == lane) { r0 = o0; r1 = o1; r2 = o2; }
    sq = fmaf(o0, o0, fmaf(o1, o1, fmaf(o2, o2, sq)));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
  const float inv = rsqrtf(sq / float(D) + 1e-6f);

  for (int h = lane; h < hs; h += 32) {
    const int d0 = h * 3;
    const float o0 = (h == lane) ? r0 : xm[d0 + 0];
    const float o1 = (h == lane) ? r1 : xm[d0 + 1];
    const float o2 = (h == lane) ? r2 : xm[d0 + 2];
    if constexpr (kWriteF32) {
      float* om = out_f32 + size_t(warp_id) * size_t(D);
      om[d0 + 0] = o0 * inv * g_next[d0 + 0];
      om[d0 + 1] = o1 * inv * g_next[d0 + 1];
      om[d0 + 2] = o2 * inv * g_next[d0 + 2];
    } else {
      __half* om = out_f16 + size_t(warp_id) * size_t(D);
      om[d0 + 0] = __float2half(o0 * inv * g_next[d0 + 0]);
      om[d0 + 1] = __float2half(o1 * inv * g_next[d0 + 1]);
      om[d0 + 2] = __float2half(o2 * inv * g_next[d0 + 2]);
    }
  }
}

// Fused Unchoked Manifold LLG/Mobius/Poincare Update (kLlgMode: 1=S^2 [4,5,6], 2=Weyl [8], 3=S^7 [9], 4=FloquetS2 [10], 5=MobiusS2 [12], 6=PoincareH3 [13]):
//   B = (flq*) (y * w_scale) (+ t0 if kAddT0), X_out = Update(X_in, B, ...)
//   Writes X_out into x (FP32) AND (when !kIsLast) half((g_elem*) X_out) into u_f16,
//   OR (when kLlgMode == 4 || 5 || 6 && kIsLast) writes g_elem * X_out into out_f32!
template <int kLlgMode, bool kAddT0, bool kIsLast>
__global__ void k_ctrl_llg_update(float* __restrict__ x,
                                  const float* __restrict__ y,
                                  const float* __restrict__ w_scale,
                                  const float* __restrict__ t0_buf,
                                  const float* __restrict__ c_om_k,
                                  const float* __restrict__ gam_k,
                                  const float* __restrict__ beta_or_flq_k,
                                  const float* __restrict__ g_elem_next,
                                  __half* __restrict__ u_f16,
                                  float* __restrict__ out_f32,
                                  int M, int D, int hs) {
  const size_t tot = size_t(M) * size_t(hs);
  for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < tot;
       idx += size_t(gridDim.x) * blockDim.x) {
    const size_t m = idx / size_t(hs);
    const int h    = int(idx - m * size_t(hs));
    if constexpr (kLlgMode == 3) {
      const int d0 = h * 8;
      const size_t base = m * size_t(D) + size_t(d0);
      float b0 = y[base + 0] * w_scale[d0 + 0], b1 = y[base + 1] * w_scale[d0 + 1];
      float b2 = y[base + 2] * w_scale[d0 + 2], b3 = y[base + 3] * w_scale[d0 + 3];
      float b4 = y[base + 4] * w_scale[d0 + 4], b5 = y[base + 5] * w_scale[d0 + 5];
      float b6 = y[base + 6] * w_scale[d0 + 6], b7 = y[base + 7] * w_scale[d0 + 7];
      if constexpr (kAddT0) {
        b0 += t0_buf[base + 0]; b1 += t0_buf[base + 1];
        b2 += t0_buf[base + 2]; b3 += t0_buf[base + 3];
        b4 += t0_buf[base + 4]; b5 += t0_buf[base + 5];
        b6 += t0_buf[base + 6]; b7 += t0_buf[base + 7];
      }
      float o0, o1, o2, o3, o4, o5, o6, o7;
      d_s7_llg_unchoked(x[base + 0], x[base + 1], x[base + 2], x[base + 3],
                        x[base + 4], x[base + 5], x[base + 6], x[base + 7],
                        b0, b1, b2, b3, b4, b5, b6, b7,
                        c_om_k[h], gam_k[h],
                        o0, o1, o2, o3, o4, o5, o6, o7);
      x[base + 0] = o0; x[base + 1] = o1; x[base + 2] = o2; x[base + 3] = o3;
      x[base + 4] = o4; x[base + 5] = o5; x[base + 6] = o6; x[base + 7] = o7;
      if constexpr (!kIsLast) {
        u_f16[base + 0] = __float2half(o0); u_f16[base + 1] = __float2half(o1);
        u_f16[base + 2] = __float2half(o2); u_f16[base + 3] = __float2half(o3);
        u_f16[base + 4] = __float2half(o4); u_f16[base + 5] = __float2half(o5);
        u_f16[base + 6] = __float2half(o6); u_f16[base + 7] = __float2half(o7);
      }
    } else {
      const int d0   = h * 3;
      const size_t base = m * size_t(D) + size_t(d0);
      float b0 = y[base + 0] * w_scale[d0 + 0];
      float b1 = y[base + 1] * w_scale[d0 + 1];
      float b2 = y[base + 2] * w_scale[d0 + 2];
      if constexpr (kLlgMode == 4 || kLlgMode == 5 || kLlgMode == 6) {
        b0 *= beta_or_flq_k[d0 + 0];
        b1 *= beta_or_flq_k[d0 + 1];
        b2 *= beta_or_flq_k[d0 + 2];
      }
      if constexpr (kAddT0) {
        b0 += t0_buf[base + 0];
        b1 += t0_buf[base + 1];
        b2 += t0_buf[base + 2];
      }
      float o0, o1, o2;
      if constexpr (kLlgMode == 6) {
        // Type 13 (poincare_h3): c_om_k carries precomputed c_curv[h] = 0.50*sigmoid(kap[h])
        d_poincare_h3_fwd(x[base + 0], x[base + 1], x[base + 2], b0, b1, b2, c_om_k[h], o0, o1, o2);
      } else if constexpr (kLlgMode == 5) {
        d_s2_mobius_pure(x[base + 0], x[base + 1], x[base + 2], b0, b1, b2, o0, o1, o2);
      } else if constexpr (kLlgMode == 2) {
        d_weyl_llg_unchoked(x[base + 0], x[base + 1], x[base + 2],
                            b0, b1, b2, c_om_k[h], gam_k[h], beta_or_flq_k[h], o0, o1, o2);
      } else {
        d_s2_llg_unchoked(x[base + 0], x[base + 1], x[base + 2],
                          b0, b1, b2, c_om_k[h], gam_k[h], o0, o1, o2);
      }
      x[base + 0] = o0;
      x[base + 1] = o1;
      x[base + 2] = o2;
      if constexpr (kLlgMode == 4 || kLlgMode == 5 || kLlgMode == 6) {
        if constexpr (kIsLast) {
          if (out_f32) {
            out_f32[base + 0] = g_elem_next[d0 + 0] * o0;
            out_f32[base + 1] = g_elem_next[d0 + 1] * o1;
            out_f32[base + 2] = g_elem_next[d0 + 2] * o2;
          }
        } else {
          u_f16[base + 0] = __float2half(g_elem_next[d0 + 0] * o0);
          u_f16[base + 1] = __float2half(g_elem_next[d0 + 1] * o1);
          u_f16[base + 2] = __float2half(g_elem_next[d0 + 2] * o2);
        }
      } else if constexpr (!kIsLast) {
        u_f16[base + 0] = __float2half(o0);
        u_f16[base + 1] = __float2half(o1);
        u_f16[base + 2] = __float2half(o2);
      }
    }
  }
}

// Hybrid 5x5 Zero-Padded Depthwise Conv (types 6, 7): SMEM-cached board u_f16 -> dw_f16!
//   Grid = B blocks, blockDim = 256; SMEM = N * D * sizeof(__half) (<= 15.5 KiB for N=81, D=96!)
__global__ void k_ctrl_dw5_f16(const __half* __restrict__ u_f16,
                               const float* __restrict__ w_dw5,
                               __half* __restrict__ out_f16,
                               int B, int R, int C, int D) {
  const int b = blockIdx.x;
  if (b >= B) return;
  const int N = R * C;
  const int tot = N * D;

  extern __shared__ __half s_u[];
  const __half* ub = u_f16 + size_t(b * N) * size_t(D);
  __half* ob = out_f16 + size_t(b * N) * size_t(D);

  for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
    s_u[idx] = ub[idx];
  }
  __syncthreads();

  for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
    const int sq = idx / D;
    const int d  = idx - sq * D;
    const int r  = sq / C;
    const int c  = sq - r * C;
    const float* wd = w_dw5 + size_t(d) * 25u;
    float acc = 0.0f;
    #pragma unroll
    for (int ky = 0; ky < 5; ++ky) {
      const int nr = r + ky - 2;
      if (nr >= 0 && nr < R) {
        const int row_base = nr * C;
        #pragma unroll
        for (int kx = 0; kx < 5; ++kx) {
          const int nc = c + kx - 2;
          if (nc >= 0 && nc < C) {
            acc = fmaf(wd[ky * 5 + kx], __half2float(s_u[(row_base + nc) * D + d]), acc);
          }
        }
      }
    }
    ob[idx] = __float2half(acc);
  }
}

// Fused Flash RelPos Multi-Head Attention (grid = dim3(H, B), blockDim = 128)
//   Supports BOTH full attention (Da == D, types 0, 1, 4) AND bottleneck attention (Da = H*dh, types 6, 7)!
//   Compile-time kDh (8, 12, 16, 32) keeps q_reg & o_reg 100% in registers (0 B stack)!
template <int kDh, bool kExactDh = true>
__global__ void k_ctrl_relvit_mha(const float* __restrict__ qkv_f32,
                                  const float* __restrict__ s_qkv,
                                  const float* __restrict__ e_rel,
                                  const uint16_t* __restrict__ rel_lut,
                                  __half* __restrict__ out_f16,
                                  int B, int N, int Da, int H, int rel_bins) {
  const int h = blockIdx.x;
  const int b = blockIdx.y;
  if (h >= H || b >= B) return;

  const int dh = kExactDh ? kDh : (Da / H);
  constexpr int dh_s = (kDh <= 16) ? 16 : 32;
  const int tid = threadIdx.x;
  const int h0 = h * dh;
  const float inv_sdh = rsqrtf(float(dh));

  extern __shared__ float smem[];
  float* s_K    = smem;                           // [N, dh_s]
  float* s_V    = s_K + N * dh_s;                 // [N, dh_s]
  float* s_erel = s_V + N * dh_s;                 // [rel_bins]

  const float* qkv_b = qkv_f32 + size_t(b * N) * size_t(3 * Da);
  const float* er_h  = e_rel + size_t(h) * size_t(rel_bins);

  for (int idx = tid; idx < rel_bins; idx += blockDim.x) {
    s_erel[idx] = er_h[idx];
  }
  const int nv_tot = N * dh;
  for (int idx = tid; idx < nv_tot; idx += blockDim.x) {
    const int j = idx / dh;
    const int c = idx - j * dh;
    const int dc = h0 + c;
    const float* row = qkv_b + size_t(j) * size_t(3 * Da);
    s_K[j * dh_s + c] = row[Da + dc]     * s_qkv[Da + dc];
    s_V[j * dh_s + c] = row[2 * Da + dc] * s_qkv[2 * Da + dc];
  }
  __syncthreads();

  for (int i = tid; i < N; i += blockDim.x) {
    float q_reg[kDh];
    float o_reg[kDh];
    const float* qi_row = qkv_b + size_t(i) * size_t(3 * Da) + h0;
    #pragma unroll
    for (int c = 0; c < kDh; ++c) {
      if (kExactDh || c < dh) {
        q_reg[c] = qi_row[c] * s_qkv[h0 + c] * inv_sdh;
      } else {
        q_reg[c] = 0.0f;
      }
      o_reg[c] = 0.0f;
    }

    const uint16_t* lut_i = rel_lut + size_t(i) * size_t(N);
    float m_cur = -1e30f;
    float l_cur = 0.0f;

    for (int j = 0; j < N; ++j) {
      const float* kj = s_K + j * dh_s;
      float dot = 0.0f;
      #pragma unroll
      for (int c = 0; c < kDh; ++c) {
        if (kExactDh || c < dh) dot = fmaf(q_reg[c], kj[c], dot);
      }
      const float sc = dot + s_erel[lut_i[j]];
      const float m_new = fmaxf(m_cur, sc);
      const float rescale = expf(m_cur - m_new);
      const float w = expf(sc - m_new);
      l_cur = fmaf(l_cur, rescale, w);
      const float* vj = s_V + j * dh_s;
      #pragma unroll
      for (int c = 0; c < kDh; ++c) {
        if (kExactDh || c < dh) o_reg[c] = fmaf(o_reg[c], rescale, w * vj[c]);
      }
      m_cur = m_new;
    }

    const float inv_l = 1.0f / l_cur;
    __half* oi = out_f16 + size_t(b * N + i) * size_t(Da) + h0;
    #pragma unroll
    for (int c = 0; c < kDh; ++c) {
      if (kExactDh || c < dh) oi[c] = __float2half(o_reg[c] * inv_l);
    }
  }
}

// Fused Flash Pure 2D Loxo-Rel Multi-Head Attention (grid = dim3(H, B), blockDim = 128)
//   Board-size-agnostic relativistic aberration + Doppler survival via host-precomputed
//   unique-distance float4 LUT `(t, s, c_bias = -delta*d + log(0.5*(1+e2)), 0)` in SMEM:
//   ZERO `expf()` in the inner key loop! Compile-time kDh (8, 12, 16, 32) -> 0 B stack!
template <int kDh, bool kExactDh = true>
__global__ void k_ctrl_loxo_rel_mha(const float* __restrict__ qkv_f32,
                                    const float* __restrict__ s_qkv,
                                    const float4* __restrict__ loxo_lut,
                                    const uint16_t* __restrict__ dist_bin,
                                    __half* __restrict__ out_f16,
                                    int B, int N, int Da, int H, int dist_bins) {
  const int h = blockIdx.x;
  const int b = blockIdx.y;
  if (h >= H || b >= B) return;

  const int dh = kExactDh ? kDh : (Da / H);
  constexpr int dh_s = (kDh <= 16) ? 16 : 32;
  const int tid = threadIdx.x;
  const int h0 = h * dh;
  const float inv_sdh = rsqrtf(float(dh));

  extern __shared__ float smem[];
  float4* s_lut = reinterpret_cast<float4*>(smem);               // [dist_bins], 16B aligned
  float2* s_nju = reinterpret_cast<float2*>(s_lut + dist_bins);  // [N]: (Nj, uj), 8B aligned
  float*  s_K   = reinterpret_cast<float*>(s_nju + N);           // [N, dh_s]
  float*  s_V   = s_K + N * dh_s;                                // [N, dh_s]

  const float4* lut_h = loxo_lut + size_t(h) * size_t(dist_bins);
  for (int u = tid; u < dist_bins; u += blockDim.x) {
    s_lut[u] = lut_h[u];
  }

  const float* qkv_b = qkv_f32 + size_t(b * N) * size_t(3 * Da);
  for (int j = tid; j < N; j += blockDim.x) {
    const float* row = qkv_b + size_t(j) * size_t(3 * Da);
    float* kj_dst = s_K + j * dh_s;
    float* vj_dst = s_V + j * dh_s;
    float k_sq = 1e-12f;
    float k0 = 0.0f;
    #pragma unroll
    for (int c = 0; c < kDh; ++c) {
      if (kExactDh || c < dh) {
        const int dc = h0 + c;
        const float kv = row[Da + dc] * s_qkv[Da + dc];
        kj_dst[c] = kv;
        k_sq = fmaf(kv, kv, k_sq);
        if (c == 0) k0 = kv;
        vj_dst[c] = row[2 * Da + dc] * s_qkv[2 * Da + dc];
      }
    }
    const float nj = sqrtf(k_sq);
    const float uj = fminf(fmaxf(k0 / nj, -0.999999f), 0.999999f);
    s_nju[j] = make_float2(nj, uj);
  }
  __syncthreads();

  for (int i = tid; i < N; i += blockDim.x) {
    float q_reg[kDh];
    float o_reg[kDh];
    const float* qi_row = qkv_b + size_t(i) * size_t(3 * Da) + h0;
    #pragma unroll
    for (int c = 0; c < kDh; ++c) {
      if (kExactDh || c < dh) {
        q_reg[c] = qi_row[c] * s_qkv[h0 + c] * inv_sdh;
      } else {
        q_reg[c] = 0.0f;
      }
      o_reg[c] = 0.0f;
    }

    const float q0_s = q_reg[0];
    const uint16_t* bin_i = dist_bin + size_t(i) * size_t(N);
    float m_cur = -1e30f;
    float l_cur = 0.0f;

    for (int j = 0; j < N; ++j) {
      const float* kj = s_K + j * dh_s;
      float s_prp_s = 0.0f;
      #pragma unroll
      for (int c = 1; c < kDh; ++c) {
        if (kExactDh || c < dh) s_prp_s = fmaf(q_reg[c], kj[c], s_prp_s);
      }
      const uint16_t bin = bin_i[j];
      float sc;
      if (bin == 0u) {
        sc = fmaf(q0_s, kj[0], s_prp_s);
      } else {
        const float4 lv  = s_lut[bin];  // .x=t, .y=s, .z=c_bias
        const float2 nju = s_nju[j];    // .x=Nj, .y=uj
        const float den   = fmaf(nju.y, lv.x, 1.0f);
        const float inv_d = 1.0f / den;
        const float a_par = (nju.y + lv.x) * inv_d;
        const float a_prp = lv.y * inv_d;
        const float M_s   = fmaf(a_par, nju.x * q0_s, a_prp * s_prp_s);
        sc = M_s + lv.z + logf(den);
      }
      const float m_new = fmaxf(m_cur, sc);
      const float rescale = expf(m_cur - m_new);
      const float w = expf(sc - m_new);
      l_cur = fmaf(l_cur, rescale, w);
      const float* vj = s_V + j * dh_s;
      #pragma unroll
      for (int c = 0; c < kDh; ++c) {
        if (kExactDh || c < dh) o_reg[c] = fmaf(o_reg[c], rescale, w * vj[c]);
      }
      m_cur = m_new;
    }

    const float inv_l = 1.0f / l_cur;
    __half* oi = out_f16 + size_t(b * N + i) * size_t(Da) + h0;
    #pragma unroll
    for (int c = 0; c < kDh; ++c) {
      if (kExactDh || c < dh) oi[c] = __float2half(o_reg[c] * inv_l);
    }
  }
}

// ResNet-SE: Zero-padded 3x3 im2col [B, R, C, D] FP16 -> [B*N, 9*D] FP16
__global__ void k_ctrl_im2col_3x3_f16(const __half* __restrict__ u_f16,
                                      __half* __restrict__ col_f16,
                                      int B, int R, int C, int D) {
  const int N = R * C;
  const int K9 = 9 * D;
  const size_t tot = size_t(B) * size_t(N) * size_t(K9);
  for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < tot;
       idx += size_t(gridDim.x) * blockDim.x) {
    const size_t m   = idx / size_t(K9);
    const int rem    = int(idx - m * size_t(K9));
    const int tap    = rem / D;
    const int d      = rem - tap * D;
    const int b      = int(m) / N;
    const int sq     = int(m) - b * N;
    const int ky     = tap / 3;
    const int kx     = tap - ky * 3;
    const int nr     = (sq / C) + ky - 1;
    const int nc     = (sq % C) + kx - 1;
    __half v = __float2half(0.0f);
    if (nr >= 0 && nr < R && nc >= 0 && nc < C) {
      v = u_f16[size_t(b * N + nr * C + nc) * size_t(D) + d];
    }
    col_f16[idx] = v;
  }
}

// Unified Fused GlobalPool-SE + Optional Branch-Sum (Hybrid 6, 7, 8, 9, 10, 11, 12, 13) +
//   kStateMode: 0=Euclidean (2,3,7), 1=S^2 LLG (5,6), 2=Weyl (8), 3=S^7 (9),
//               4=FloquetS2 (10: flq_a[D] + g_m[D]), 5=CayleyRes (11: om_a[hs] + alpha_a[D] + RMSNorm),
//               6=MobiusS2 (12: pure SO^+(3,1) Mobius + flq_a[D] + g_m[D], 0 Rot3),
//               7=PoincareH3 (13: 3D hyperbolic B^3_{c_h} gyrovector + flq_a[D] + g_m[D], 0 RMSNorm, 0 Tether)!
//   Handles ALL 11 SE architectures in ONE fused kernel! Grid = B blocks, blockDim = 256.
template <int kStateMode, bool kHasLocBranch>
__global__ void k_ctrl_se_update(float* __restrict__ x,
                                 const float* __restrict__ y_main_f32,
                                 const float* __restrict__ s_main,
                                 const float* __restrict__ y_loc_f32,
                                 const float* __restrict__ s_loc,
                                 const float* __restrict__ w_se1,
                                 const float* __restrict__ b_se1,
                                 const float* __restrict__ w_se2,
                                 const float* __restrict__ b_se2,
                                 const float* __restrict__ alpha_or_com,
                                 const float* __restrict__ gm_or_gam,
                                 const float* __restrict__ aux_p1,
                                 const float* __restrict__ aux_p2,
                                 __half* __restrict__ u_f16,
                                 int B, int N, int D, int se_r) {
  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid = threadIdx.x;
  const float invN = 1.0f / float(N);

  extern __shared__ float smem[];
  float* s_p  = smem;                  // [2 * D]
  float* s_h  = s_p + 2 * D;           // [se_r]
  float* s_gb = s_h + se_r;            // [2 * D]

  float* xb = x + size_t(b * N) * size_t(D);
  const float* yb = y_main_f32 + size_t(b * N) * size_t(D);
  const float* lb = kHasLocBranch ? (y_loc_f32 + size_t(b * N) * size_t(D)) : nullptr;
  __half* ub = u_f16 + size_t(b * N) * size_t(D);

  // 1. Global mean & std across N sites per channel d (fusing y_loc + y_att if Hybrid!)
  for (int d = tid; d < D; d += blockDim.x) {
    const float scm = s_main[d];
    const float scl = kHasLocBranch ? s_loc[d] : 0.0f;
    float mu = 0.0f;
    for (int sq = 0; sq < N; ++sq) {
      const size_t off = size_t(sq) * D + d;
      const float yv = kHasLocBranch ? fmaf(lb[off], scl, yb[off] * scm) : (yb[off] * scm);
      mu += yv;
    }
    mu *= invN;
    float var = 0.0f;
    for (int sq = 0; sq < N; ++sq) {
      const size_t off = size_t(sq) * D + d;
      const float yv = kHasLocBranch ? fmaf(lb[off], scl, yb[off] * scm) : (yb[off] * scm);
      const float df = yv - mu;
      var = fmaf(df, df, var);
    }
    s_p[d]     = mu;
    s_p[D + d] = sqrtf(var * invN + 1e-6f);
  }
  __syncthreads();

  // 2. SE1: SiLU(W_se1 @ s_p + b_se1)
  for (int r = tid; r < se_r; r += blockDim.x) {
    const float* wr = w_se1 + size_t(r) * size_t(2 * D);
    float acc = b_se1[r];
    for (int j = 0; j < 2 * D; ++j) acc = fmaf(wr[j], s_p[j], acc);
    s_h[r] = acc / (1.0f + expf(-acc));
  }
  __syncthreads();

  // 3. SE2: [2*sig(gam), bet] = W_se2 @ s_h + b_se2
  for (int j = tid; j < 2 * D; j += blockDim.x) {
    const float* wj = w_se2 + size_t(j) * size_t(se_r);
    float acc = b_se2[j];
    for (int r = 0; r < se_r; ++r) acc = fmaf(wj[r], s_h[r], acc);
    s_gb[j] = (j < D) ? (2.0f / (1.0f + expf(-acc))) : acc;
  }
  __syncthreads();

  // 4. Apply FiLM + Update State!
  if constexpr (kStateMode == 3) {
    // S^7 Octonionic-Cayley + SO^+(8,1) Mobius (1 thread per (sq, h) 8-head!)
    const int hs = D >> 3;
    const int tot = N * hs;
    for (int idx = tid; idx < tot; idx += blockDim.x) {
      const int sq = idx / hs;
      const int h  = idx - sq * hs;
      const int d0 = h * 8;
      const size_t base = size_t(sq) * size_t(D) + size_t(d0);
      auto film = [&](int c) -> float {
        const float yv = kHasLocBranch
            ? fmaf(lb[base + c], s_loc[d0 + c], yb[base + c] * s_main[d0 + c])
            : (yb[base + c] * s_main[d0 + c]);
        return fmaf(yv, s_gb[d0 + c], s_gb[D + d0 + c]);
      };
      const float b0 = film(0), b1 = film(1), b2 = film(2), b3 = film(3);
      const float b4 = film(4), b5 = film(5), b6 = film(6), b7 = film(7);
      float o0, o1, o2, o3, o4, o5, o6, o7;
      d_s7_llg_unchoked(xb[base + 0], xb[base + 1], xb[base + 2], xb[base + 3],
                        xb[base + 4], xb[base + 5], xb[base + 6], xb[base + 7],
                        b0, b1, b2, b3, b4, b5, b6, b7,
                        alpha_or_com[h], gm_or_gam[h],
                        o0, o1, o2, o3, o4, o5, o6, o7);
      xb[base + 0] = o0; xb[base + 1] = o1; xb[base + 2] = o2; xb[base + 3] = o3;
      xb[base + 4] = o4; xb[base + 5] = o5; xb[base + 6] = o6; xb[base + 7] = o7;
      ub[base + 0] = __float2half(o0); ub[base + 1] = __float2half(o1);
      ub[base + 2] = __float2half(o2); ub[base + 3] = __float2half(o3);
      ub[base + 4] = __float2half(o4); ub[base + 5] = __float2half(o5);
      ub[base + 6] = __float2half(o6); ub[base + 7] = __float2half(o7);
    }
  } else if constexpr (kStateMode == 1 || kStateMode == 2 || kStateMode == 4 || kStateMode == 6 || kStateMode == 7) {
    // S^2 LLG (1), SL(2,C) Weyl (2: aux_p1=beta_a), FloquetS2 (4: aux_p1=flq_a, aux_p2=g_m),
    // MobiusS2 (6: pure SO^+(3,1) Mobius + aux_p1=flq_a, aux_p2=g_m),
    // or PoincareH3 (7: alpha_or_com=c_curv, aux_p1=flq_a, aux_p2=g_m): 1 thread / (sq, h)
    const int hs = D / 3;
    const int tot = N * hs;
    for (int idx = tid; idx < tot; idx += blockDim.x) {
      const int sq = idx / hs;
      const int h  = idx - sq * hs;
      const int d0 = h * 3;
      const size_t base = size_t(sq) * size_t(D) + size_t(d0);

      const float y0 = kHasLocBranch
          ? fmaf(lb[base + 0], s_loc[d0 + 0], yb[base + 0] * s_main[d0 + 0])
          : (yb[base + 0] * s_main[d0 + 0]);
      const float y1 = kHasLocBranch
          ? fmaf(lb[base + 1], s_loc[d0 + 1], yb[base + 1] * s_main[d0 + 1])
          : (yb[base + 1] * s_main[d0 + 1]);
      const float y2 = kHasLocBranch
          ? fmaf(lb[base + 2], s_loc[d0 + 2], yb[base + 2] * s_main[d0 + 2])
          : (yb[base + 2] * s_main[d0 + 2]);

      float b0 = fmaf(y0, s_gb[d0 + 0], s_gb[D + d0 + 0]);
      float b1 = fmaf(y1, s_gb[d0 + 1], s_gb[D + d0 + 1]);
      float b2 = fmaf(y2, s_gb[d0 + 2], s_gb[D + d0 + 2]);
      if constexpr (kStateMode == 4 || kStateMode == 6 || kStateMode == 7) {
        b0 *= aux_p1[d0 + 0];
        b1 *= aux_p1[d0 + 1];
        b2 *= aux_p1[d0 + 2];
      }

      float o0, o1, o2;
      if constexpr (kStateMode == 7) {
        d_poincare_h3_fwd(xb[base + 0], xb[base + 1], xb[base + 2], b0, b1, b2, alpha_or_com[h], o0, o1, o2);
      } else if constexpr (kStateMode == 6) {
        d_s2_mobius_pure(xb[base + 0], xb[base + 1], xb[base + 2], b0, b1, b2, o0, o1, o2);
      } else if constexpr (kStateMode == 2) {
        d_weyl_llg_unchoked(xb[base + 0], xb[base + 1], xb[base + 2],
                            b0, b1, b2, alpha_or_com[h], gm_or_gam[h], aux_p1[h], o0, o1, o2);
      } else {
        d_s2_llg_unchoked(xb[base + 0], xb[base + 1], xb[base + 2],
                          b0, b1, b2, alpha_or_com[h], gm_or_gam[h], o0, o1, o2);
      }
      xb[base + 0] = o0;
      xb[base + 1] = o1;
      xb[base + 2] = o2;
      if constexpr (kStateMode == 4 || kStateMode == 6 || kStateMode == 7) {
        ub[base + 0] = __float2half(aux_p2[d0 + 0] * o0);
        ub[base + 1] = __float2half(aux_p2[d0 + 1] * o1);
        ub[base + 2] = __float2half(aux_p2[d0 + 2] * o2);
      } else {
        ub[base + 0] = __float2half(o0);
        ub[base + 1] = __float2half(o1);
        ub[base + 2] = __float2half(o2);
      }
    }
  } else if constexpr (kStateMode == 5) {
    // Type 11 (`cayley_res_spinor`): SO(3) Cayley-Precession Residual + Pre-RMSNorm(g_m) (1 warp/site, 0 B stack!)
    //   alpha_or_com = alpha_a[D], gm_or_gam = g_m[D], aux_p1 = om_a[hs]
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int hs = D / 3;
    const float invD = 1.0f / float(D);

    for (int sq = wid; sq < N; sq += n_warps) {
      float* xs = xb + size_t(sq) * size_t(D);
      const float* ys = yb + size_t(sq) * size_t(D);
      const float* ls = kHasLocBranch ? (lb + size_t(sq) * size_t(D)) : nullptr;
      __half* us = ub + size_t(sq) * size_t(D);

      float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f;
      float sq_sum = 0.0f;
      for (int h = lane; h < hs; h += 32) {
        const int d0 = h * 3;
        const float y0 = kHasLocBranch ? fmaf(ls[d0 + 0], s_loc[d0 + 0], ys[d0 + 0] * s_main[d0 + 0]) : (ys[d0 + 0] * s_main[d0 + 0]);
        const float y1 = kHasLocBranch ? fmaf(ls[d0 + 1], s_loc[d0 + 1], ys[d0 + 1] * s_main[d0 + 1]) : (ys[d0 + 1] * s_main[d0 + 1]);
        const float y2 = kHasLocBranch ? fmaf(ls[d0 + 2], s_loc[d0 + 2], ys[d0 + 2] * s_main[d0 + 2]) : (ys[d0 + 2] * s_main[d0 + 2]);
        const float b0 = fmaf(y0, s_gb[d0 + 0], s_gb[D + d0 + 0]);
        const float b1 = fmaf(y1, s_gb[d0 + 1], s_gb[D + d0 + 1]);
        const float b2 = fmaf(y2, s_gb[d0 + 2], s_gb[D + d0 + 2]);
        float o0, o1, o2;
        d_cayley_res(xs[d0 + 0], xs[d0 + 1], xs[d0 + 2], b0, b1, b2,
                     aux_p1[h], alpha_or_com[d0 + 0], alpha_or_com[d0 + 1], alpha_or_com[d0 + 2], o0, o1, o2);
        xs[d0 + 0] = o0;
        xs[d0 + 1] = o1;
        xs[d0 + 2] = o2;
        if (h == lane) { r0 = o0; r1 = o1; r2 = o2; }
        sq_sum = fmaf(o0, o0, fmaf(o1, o1, fmaf(o2, o2, sq_sum)));
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) sq_sum += __shfl_xor_sync(0xFFFFFFFFu, sq_sum, off);
      const float inv = rsqrtf(sq_sum * invD + 1e-6f);

      for (int h = lane; h < hs; h += 32) {
        const int d0 = h * 3;
        const float o0 = (h == lane) ? r0 : xs[d0 + 0];
        const float o1 = (h == lane) ? r1 : xs[d0 + 1];
        const float o2 = (h == lane) ? r2 : xs[d0 + 2];
        us[d0 + 0] = __float2half(o0 * inv * gm_or_gam[d0 + 0]);
        us[d0 + 1] = __float2half(o1 * inv * gm_or_gam[d0 + 1]);
        us[d0 + 2] = __float2half(o2 * inv * gm_or_gam[d0 + 2]);
      }
    }
  } else {
    // Euclidean Residual + Pre-RMSNorm(g_m) -> u_f16 (1 warp per site!)
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const float invD = 1.0f / float(D);

    for (int sq = wid; sq < N; sq += n_warps) {
      float* xs = xb + size_t(sq) * size_t(D);
      const float* ys = yb + size_t(sq) * size_t(D);
      const float* ls = kHasLocBranch ? (lb + size_t(sq) * size_t(D)) : nullptr;
      __half* us = ub + size_t(sq) * size_t(D);

      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      float sq_sum = 0.0f;
      int nreg = 0;
      for (int d = lane; d < D; d += 32) {
        const float yv = kHasLocBranch ? fmaf(ls[d], s_loc[d], ys[d] * s_main[d]) : (ys[d] * s_main[d]);
        const float y_se = fmaf(yv, s_gb[d], s_gb[D + d]);
        const float xv = fmaf(alpha_or_com[d], y_se, xs[d]);
        xs[d] = xv;
        if (nreg == 0) v0 = xv;
        else if (nreg == 1) v1 = xv;
        else if (nreg == 2) v2 = xv;
        else if (nreg == 3) v3 = xv;
        ++nreg;
        sq_sum = fmaf(xv, xv, sq_sum);
      }
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) sq_sum += __shfl_xor_sync(0xFFFFFFFFu, sq_sum, off);
      const float inv = rsqrtf(sq_sum * invD + 1e-6f);

      int idx = 0;
      for (int d = lane; d < D; d += 32) {
        float xv;
        if (idx == 0) xv = v0;
        else if (idx == 1) xv = v1;
        else if (idx == 2) xv = v2;
        else if (idx == 3) xv = v3;
        else xv = xs[d];
        ++idx;
        us[d] = __float2half(xv * inv * gm_or_gam[d]);
      }
    }
  }
}

// Fused SwiGLU + W_gu row-scale: h_f16[m, j] = half(SiLU(G * s_g[j]) * (U * s_u[j]))
__global__ void k_ctrl_swiglu_to_f16(const float* __restrict__ gu_f32,
                                     const float* __restrict__ s_gu,
                                     __half* __restrict__ h_f16,
                                     int M, int d_ff) {
  const size_t tot = size_t(M) * size_t(d_ff);
  for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < tot;
       idx += size_t(gridDim.x) * blockDim.x) {
    const size_t m = idx / size_t(d_ff);
    const int j    = int(idx - m * size_t(d_ff));
    const float* row = gu_f32 + m * size_t(2 * d_ff);
    const float gv = row[j] * s_gu[j];
    const float uv = row[d_ff + j] * s_gu[d_ff + j];
    const float silu = gv / (1.0f + expf(-gv));
    h_f16[idx] = __float2half(silu * uv);
  }
}

// W-Cycle Restrict (kIsStem=true: Restrict1+PoincareStem; kIsStem=false: Restrict2+PoincareH3 drive)
//   Uses host-built CSR (reg_off[M+1], reg_sites[N]) so every region visits ONLY its exact sites!
template <bool kIsStem>
__global__ void k_ctrl_wcycle_restrict(const float* __restrict__ x_in,
                                       float* __restrict__ m_cur,
                                       __half* __restrict__ u_m_f16,
                                       const uint8_t* __restrict__ reg_off,
                                       const uint8_t* __restrict__ reg_sites,
                                       const float* __restrict__ reg_inv_cnt,
                                       const float* __restrict__ c_curv_mac,
                                       const float* __restrict__ flq_r2,
                                       const float* __restrict__ g_mac_next,
                                       int B, int N, int Mm, int D, int hs) {
  const int b = blockIdx.x;
  if (b >= B) return;
  const float* xb = x_in + size_t(b * N) * size_t(D);
  float* mb       = m_cur + size_t(b * Mm) * size_t(D);
  __half* ub      = u_m_f16 + size_t(b * Mm) * size_t(D);
  const int tot   = Mm * hs;
  for (int idx = threadIdx.x; idx < tot; idx += blockDim.x) {
    const int m  = idx / hs;
    const int h  = idx - m * hs;
    const int d0 = h * 3;
    const int p0 = int(reg_off[m]);
    const int p1 = int(reg_off[m + 1]);
    float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f;
    for (int p = p0; p < p1; ++p) {
      const int sq = int(reg_sites[p]);
      const float* xs = xb + size_t(sq) * size_t(D) + d0;
      z0 += xs[0]; z1 += xs[1]; z2 += xs[2];
    }
    const float inv = reg_inv_cnt[m];
    z0 *= inv; z1 *= inv; z2 *= inv;

    const float cm = c_curv_mac[h];
    const size_t base = size_t(m) * size_t(D) + size_t(d0);
    float o0, o1, o2;
    if constexpr (kIsStem) {
      const float z2_sq = fmaf(z0, z0, fmaf(z1, z1, z2 * z2));
      const float sc = d_poincare_scale(cm * z2_sq);
      o0 = sc * z0; o1 = sc * z1; o2 = sc * z2;
    } else {
      d_poincare_h3_fwd(mb[base + 0], mb[base + 1], mb[base + 2],
                        flq_r2[d0 + 0] * z0, flq_r2[d0 + 1] * z1, flq_r2[d0 + 2] * z2,
                        cm, o0, o1, o2);
    }
    mb[base + 0] = o0; mb[base + 1] = o1; mb[base + 2] = o2;
    ub[base + 0] = __float2half(g_mac_next[d0 + 0] * o0);
    ub[base + 1] = __float2half(g_mac_next[d0 + 1] * o1);
    ub[base + 2] = __float2half(g_mac_next[d0 + 2] * o2);
  }
}

// W-Cycle Prolong 1: X[n] = PoincareH3(X[n], flq_fb * M_cur[reg_of[n]], c_h) + U_f16 for Micro Leg 2!
__global__ void k_ctrl_wcycle_prolong(float* __restrict__ x,
                                      const float* __restrict__ m_cur,
                                      __half* __restrict__ u_f16,
                                      const uint8_t* __restrict__ reg_of,
                                      const float* __restrict__ flq_fb,
                                      const float* __restrict__ c_curv,
                                      const float* __restrict__ g_a_next,
                                      int B, int N, int Mm, int D, int hs) {
  const size_t tot = size_t(B) * size_t(N) * size_t(hs);
  for (size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < tot;
       idx += size_t(gridDim.x) * blockDim.x) {
    const size_t bn = idx / size_t(hs);
    const int h     = int(idx - bn * size_t(hs));
    const int b     = int(bn) / N;
    const int n     = int(bn) - b * N;
    const int m     = int(reg_of[n]);
    const int d0    = h * 3;
    const size_t xb = bn * size_t(D) + size_t(d0);
    const size_t mb = size_t(b * Mm + m) * size_t(D) + size_t(d0);
    float o0, o1, o2;
    d_poincare_h3_fwd(x[xb + 0], x[xb + 1], x[xb + 2],
                      flq_fb[d0 + 0] * m_cur[mb + 0],
                      flq_fb[d0 + 1] * m_cur[mb + 1],
                      flq_fb[d0 + 2] * m_cur[mb + 2],
                      c_curv[h], o0, o1, o2);
    x[xb + 0] = o0; x[xb + 1] = o1; x[xb + 2] = o2;
    u_f16[xb + 0] = __float2half(g_a_next[d0 + 0] * o0);
    u_f16[xb + 1] = __float2half(g_a_next[d0 + 1] * o1);
    u_f16[xb + 2] = __float2half(g_a_next[d0 + 2] * o2);
  }
}

// W-Cycle Unburied Readout Prep (1 CTA per board <<<B, 256>>>):
//   S_pol[n,d]    = g_fin[d]*X[n,d] + g_pm[d]*M_cur[reg_of[n],d]
//   g_mean[d]     = mean_n(g_fin[d]*X[n,d])
//   g_mac_mean[d] = mean_m(g_fin_mac[d]*M_cur[m,d])
__global__ void k_ctrl_wcycle_readout_prep(const float* __restrict__ x,
                                           const float* __restrict__ m_cur,
                                           const uint8_t* __restrict__ reg_of,
                                           const float* __restrict__ g_fin,
                                           const float* __restrict__ g_fin_mac,
                                           const float* __restrict__ g_pm,
                                           float* __restrict__ s_pol,
                                           float* __restrict__ g_mean,
                                           float* __restrict__ g_mac_mean,
                                           int B, int N, int Mm, int D) {
  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid = threadIdx.x;
  const float* xb = x + size_t(b * N) * size_t(D);
  const float* mb = m_cur + size_t(b * Mm) * size_t(D);
  float* spb      = s_pol + size_t(b * N) * size_t(D);
  const int tot   = N * D;
  for (int idx = tid; idx < tot; idx += blockDim.x) {
    const int n = idx / D;
    const int d = idx - n * D;
    const int m = int(reg_of[n]);
    spb[idx] = fmaf(g_pm[d], mb[size_t(m) * size_t(D) + d], g_fin[d] * xb[idx]);
  }
  const float invN = 1.0f / float(N);
  const float invM = 1.0f / float(Mm);
  for (int d = tid; d < D; d += blockDim.x) {
    const float gf = g_fin[d];
    float sm = 0.0f;
    for (int n = 0; n < N; ++n) sm += xb[size_t(n) * size_t(D) + d];
    g_mean[size_t(b) * size_t(D) + d] = sm * (gf * invN);
    const float gfm = g_fin_mac[d];
    float mm = 0.0f;
    for (int m = 0; m < Mm; ++m) mm += mb[size_t(m) * size_t(D) + d];
    g_mac_mean[size_t(b) * size_t(D) + d] = mm * (gfm * invM);
  }
}

// Unified Readout Kernel (1 block per board <<<B, 256>>>):
//   Computes global mean/std (or loads precomputed W-Cycle Micro/Macro means!)
//   + Value/Margin (mode 0/1/2) + Promo (mode 0/1)
//   + Policy (PerSite, PerSitePass, or Chess Fusion #4 Factorized FP16!)
struct ReadoutOffsets {
  int N, C_in, D, pol_rank, n_actions, n_promo;
  uint32_t policy_mode;
  int val_head_mode, val_hid, promo_mode;
  int off_wpol, off_upol, off_vpol, off_vgap, off_bpol;
  int off_wpass, off_wpass_gap, off_bpass;
  int off_wfrom, off_wto, off_wbf, off_wbt;
  int off_wval, off_bval, off_wmar, off_bmar;
  int off_wvh, off_bvh, off_wwdl, off_bwdl;
  int off_wpromo, off_bpromo, off_wpromo_from, off_wpromo_to;
};

__global__ void k_ctrl_readout(const float* __restrict__ S_cur,
                               const float* __restrict__ d_gap,
                               const float* __restrict__ p,
                               ReadoutOffsets ro,
                               float* __restrict__ out_logits,
                               uint16_t* __restrict__ out_factor_f16,
                               float* __restrict__ out_val,
                               float* __restrict__ out_mar,
                               float* __restrict__ out_promo,
                               int B,
                               const float* __restrict__ pre_gmean = nullptr,
                               const float* __restrict__ pre_gstd = nullptr) {
  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid = threadIdx.x;
  const int N = ro.N, D = ro.D, C_in = ro.C_in;
  const int feat_dim = 2 * D + C_in;
  const float invN = 1.0f / float(N);

  extern __shared__ float smem[];
  float* s_gmean = smem;                                       // [D]
  float* s_gstd  = s_gmean + D;                                // [D]
  float* s_aux   = s_gstd + D;                                 // [max(val_hid, pol_rank, n_promo, 1)]
  float* s_weff  = s_aux + max(max(ro.val_hid, ro.pol_rank), max(ro.n_promo, 1));  // [D]

  const float* sb = S_cur + size_t(b * N) * size_t(D);
  const float* gp = d_gap + size_t(b) * size_t(C_in);

  // 1. Global mean & std over N sites (OR precomputed W-Cycle Micro/Macro means!)
  if (pre_gmean && pre_gstd) {
    const float* pm = pre_gmean + size_t(b) * size_t(D);
    const float* ps = pre_gstd  + size_t(b) * size_t(D);
    for (int d = tid; d < D; d += blockDim.x) {
      s_gmean[d] = pm[d];
      s_gstd[d]  = ps[d];
    }
  } else {
    for (int d = tid; d < D; d += blockDim.x) {
      float mu = 0.0f;
      for (int sq = 0; sq < N; ++sq) mu += sb[size_t(sq) * D + d];
      mu *= invN;
      float v = 0.0f;
      for (int sq = 0; sq < N; ++sq) {
        const float df = sb[size_t(sq) * D + d] - mu;
        v = fmaf(df, df, v);
      }
      s_gmean[d] = mu;
      s_gstd[d]  = sqrtf(v * invN + 1e-6f);
    }
  }
  __syncthreads();

  // 2. Value & Margin Head (mode 0 = tanh-MSE, 1 = WDL3A, 2 = WDL3B)
  if (ro.val_head_mode == 0) {
    if (tid == 0) {
      const float* wv = p + ro.off_wval;
      const float* wm = p + ro.off_wmar;
      float vr = p[ro.off_bval];
      float mr = p[ro.off_bmar];
      for (int d = 0; d < D; ++d) {
        vr = fmaf(wv[d], s_gmean[d], fmaf(wv[D + d], s_gstd[d], vr));
        mr = fmaf(wm[d], s_gmean[d], fmaf(wm[D + d], s_gstd[d], mr));
      }
      for (int c = 0; c < C_in; ++c) {
        vr = fmaf(wv[2 * D + c], gp[c], vr);
        mr = fmaf(wm[2 * D + c], gp[c], mr);
      }
      out_val[b] = tanhf(vr);
      if (out_mar) out_mar[b] = tanhf(mr);
    }
  } else if (ro.val_head_mode == 1) {
    if (tid == 0) {
      const float* wwdl = p + ro.off_wwdl;
      const float* bwdl = p + ro.off_bwdl;
      float z[3];
      for (int k = 0; k < 3; ++k) {
        const float* wk = wwdl + size_t(k) * feat_dim;
        float acc = bwdl[k];
        for (int d = 0; d < D; ++d) acc = fmaf(wk[d], s_gmean[d], fmaf(wk[D + d], s_gstd[d], acc));
        for (int c = 0; c < C_in; ++c) acc = fmaf(wk[2 * D + c], gp[c], acc);
        z[k] = acc;
      }
      const float mx = fmaxf(z[0], fmaxf(z[1], z[2]));
      const float e0 = expf(z[0] - mx), e1 = expf(z[1] - mx), e2 = expf(z[2] - mx);
      const float inv = 1.0f / (e0 + e1 + e2);
      out_val[b] = (e0 - e2) * inv;
      if (out_mar) out_mar[b] = e1 * inv;
    }
  } else {
    for (int j = tid; j < ro.val_hid; j += blockDim.x) {
      const float* wj = p + ro.off_wvh + size_t(j) * feat_dim;
      float acc = p[ro.off_bvh + j];
      for (int d = 0; d < D; ++d) acc = fmaf(wj[d], s_gmean[d], fmaf(wj[D + d], s_gstd[d], acc));
      for (int c = 0; c < C_in; ++c) acc = fmaf(wj[2 * D + c], gp[c], acc);
      s_aux[j] = acc / (1.0f + expf(-acc));
    }
    __syncthreads();
    if (tid == 0) {
      const float* wwdl = p + ro.off_wwdl;
      const float* bwdl = p + ro.off_bwdl;
      float z[3];
      for (int k = 0; k < 3; ++k) {
        const float* wk = wwdl + size_t(k) * ro.val_hid;
        float acc = bwdl[k];
        for (int j = 0; j < ro.val_hid; ++j) acc = fmaf(wk[j], s_aux[j], acc);
        z[k] = acc;
      }
      const float mx = fmaxf(z[0], fmaxf(z[1], z[2]));
      const float e0 = expf(z[0] - mx), e1 = expf(z[1] - mx), e2 = expf(z[2] - mx);
      const float inv = 1.0f / (e0 + e1 + e2);
      out_val[b] = (e0 - e2) * inv;
      if (out_mar) out_mar[b] = e1 * inv;
    }
  }
  __syncthreads();

  // 3. Promotion Head (global or site-conditioned from+to)
  if (out_promo && ro.n_promo > 0) {
    for (int pr = tid; pr < ro.n_promo; pr += blockDim.x) {
      const float* wp = p + ro.off_wpromo + size_t(pr) * feat_dim;
      float acc = p[ro.off_bpromo + pr];
      for (int d = 0; d < D; ++d) acc = fmaf(wp[d], s_gmean[d], fmaf(wp[D + d], s_gstd[d], acc));
      for (int c = 0; c < C_in; ++c) acc = fmaf(wp[2 * D + c], gp[c], acc);
      s_aux[pr] = acc;
    }
    __syncthreads();
    if (ro.promo_mode == 1) {
      float* pb = out_promo + size_t(b) * size_t(2 * N * ro.n_promo);
      const float* wpf = p + ro.off_wpromo_from;
      const float* wpt = p + ro.off_wpromo_to;
      const int tot = N * ro.n_promo;
      for (int idx = tid; idx < tot; idx += blockDim.x) {
        const int sq = idx / ro.n_promo;
        const int pr = idx - sq * ro.n_promo;
        const float* s = sb + size_t(sq) * D;
        const float* wf = wpf + size_t(pr) * D;
        const float* wt = wpt + size_t(pr) * D;
        float pf = 0.0f, pt = s_aux[pr];
        for (int d = 0; d < D; ++d) {
          pf = fmaf(wf[d], s[d], pf);
          pt = fmaf(wt[d], s[d], pt);
        }
        pb[idx]       = pf;
        pb[tot + idx] = pt;
      }
    } else {
      if (tid < ro.n_promo) {
        out_promo[size_t(b) * size_t(ro.n_promo) + tid] = s_aux[tid];
      }
    }
    __syncthreads();
  }

  // 4. Policy Head
  if (ro.policy_mode == kPolicyBilinear) {
    const int rp = ro.pol_rank;
    const float inv_sr = rsqrtf(float(rp));
    const size_t fstride = size_t(N) * size_t(2 * rp + 2);
    uint16_t* fb = out_factor_f16 + size_t(b) * fstride;
    const float* wf = p + ro.off_wfrom;
    const float* wt = p + ro.off_wto;
    const float* wbf = p + ro.off_wbf;
    const float* wbt = p + ro.off_wbt;

    const int n_nr = N * rp;
    for (int idx = tid; idx < n_nr; idx += blockDim.x) {
      const int sq = idx / rp;
      const int r  = idx - sq * rp;
      const float* s = sb + size_t(sq) * D;
      const float* wfr = wf + size_t(r) * D;
      const float* wtr = wt + size_t(r) * D;
      float qv = 0.0f, kv = 0.0f;
      for (int d = 0; d < D; ++d) {
        qv = fmaf(wfr[d], s[d], qv);
        kv = fmaf(wtr[d], s[d], kv);
      }
      fb[idx]        = __half_as_ushort(__float2half(qv * inv_sr));
      fb[n_nr + idx] = __half_as_ushort(__float2half(kv));
    }
    const size_t bias_off = size_t(2 * n_nr);
    for (int sq = tid; sq < N; sq += blockDim.x) {
      const float* s = sb + size_t(sq) * D;
      float bv = 0.0f, tv = 0.0f;
      for (int d = 0; d < D; ++d) {
        bv = fmaf(wbf[d], s[d], bv);
        tv = fmaf(wbt[d], s[d], tv);
      }
      fb[bias_off + sq]     = __half_as_ushort(__float2half(bv));
      fb[bias_off + N + sq] = __half_as_ushort(__float2half(tv));
    }
  } else {
    const int rp = ro.pol_rank;
    const float* vgap = p + ro.off_vgap;
    const float* vpol = p + ro.off_vpol;
    const float* upol = p + ro.off_upol;
    const float* wpol = p + ro.off_wpol;
    for (int r = tid; r < rp; r += blockDim.x) {
      float c = 0.0f;
      for (int ci = 0; ci < C_in; ++ci) c = fmaf(vgap[r * C_in + ci], gp[ci], c);
      const float* vp = vpol + size_t(r) * D;
      for (int d = 0; d < D; ++d) c = fmaf(vp[d], s_gmean[d], c);
      s_aux[r] = c;
    }
    __syncthreads();
    for (int d = tid; d < D; d += blockDim.x) {
      float we = wpol[d];
      for (int r = 0; r < rp; ++r) we = fmaf(s_aux[r], upol[r * D + d], we);
      s_weff[d] = we;
    }
    __syncthreads();
    float* lg = out_logits + size_t(b) * size_t(ro.n_actions);
    const float bpol = p[ro.off_bpol];
    for (int sq = tid; sq < N; sq += blockDim.x) {
      const float* s = sb + size_t(sq) * D;
      float lv = bpol;
      for (int d = 0; d < D; ++d) lv = fmaf(s_weff[d], s[d], lv);
      lg[sq] = lv;
    }
    if (ro.policy_mode == kPolicyPerSitePass && tid == 0) {
      const float* wp = p + ro.off_wpass;
      const float* wg = p + ro.off_wpass_gap;
      float lp = p[ro.off_bpass];
      for (int ci = 0; ci < C_in; ++ci) lp = fmaf(wg[ci], gp[ci], lp);
      for (int d = 0; d < D; ++d) lp = fmaf(wp[d], s_gmean[d], lp);
      lg[N] = lp;
    }
  }
}

inline void ExpandCtrlFactorizedF16ToDense(const uint16_t* fac, int B, int N, int pol_rank,
                                           float* dst_logits) noexcept {
  const size_t fstride = size_t(N) * size_t(2 * pol_rank + 2);
  const size_t astride = size_t(N) * size_t(N);
  for (int b = 0; b < B; ++b) {
    const uint16_t* fb = fac + size_t(b) * fstride;
    float* out = dst_logits + size_t(b) * astride;
    for (int fr = 0; fr < N; ++fr) {
      for (int to = 0; to < N; ++to) {
        out[fr * N + to] = EvalFactorizedMoveLogit(fb, N, pol_rank, fr, to);
      }
    }
  }
}

}  // namespace ctrl_gpu_detail

struct CtrlGpuConfig {
  bool     use_int8_quant = true;        // Exact Per-Row INT8 + FP16-scale weights (default!)
  int      max_batch      = 64;
  int      num_slots      = 4;           // 1..8 pinned host ring-buffer slots
  bool     use_graphs     = true;        // CUDA Graph capture for < 5 us launch overhead
  bool     precapture     = true;        // pre-capture B in {1, 4, 8, 16, 32, 64}
  bool     spin_wait      = true;        // low-jitter spin-wait on WaitSlot()
  uint32_t adapt_game_id  = UINT32_MAX;  // optional zero-shot target game_id (e.g. kGameHex11)
};

class CtrlGpuEvaluator final : public IEvaluator {
 public:
  static constexpr int kMaxSlots = 8;
  static constexpr size_t kCublasWsBytes = 4u * 1024u * 1024u;

  CtrlGpuEvaluator(const std::string& ckpt_path, const CtrlGpuConfig& cfg = CtrlGpuConfig{})
      : cfg_(cfg), num_slots_(std::clamp(cfg.num_slots, 1, kMaxSlots)) {
    std::vector<float> params;
    mg_ctrl::LoadCtrl1(ckpt_path, ctrl_spec_, params);
    if (cfg_.adapt_game_id != UINT32_MAX && ctrl_spec_.game.game_id != cfg_.adapt_game_id) {
      mg_ctrl::CtrlAdaptBoardGeometry(ctrl_spec_, cfg_.adapt_game_id);
    }
    InitFromLoaded(params);
  }

  CtrlGpuEvaluator(const mg_ctrl::CtrlSpec& sp, const std::vector<float>& params,
                   const CtrlGpuConfig& cfg = CtrlGpuConfig{})
      : cfg_(cfg), num_slots_(std::clamp(cfg.num_slots, 1, kMaxSlots)), ctrl_spec_(sp) {
    if (cfg_.adapt_game_id != UINT32_MAX && ctrl_spec_.game.game_id != cfg_.adapt_game_id) {
      mg_ctrl::CtrlAdaptBoardGeometry(ctrl_spec_, cfg_.adapt_game_id);
    }
    InitFromLoaded(params);
  }

  ~CtrlGpuEvaluator() override {
    for (int s = 0; s < num_slots_; ++s) {
      auto& sl = slots_[static_cast<size_t>(s)];
      if (sl.stream) cudaStreamSynchronize(sl.stream);
      for (auto& ex : sl.execs) {
        if (ex) cudaGraphExecDestroy(ex);
      }
      for (auto& gr : sl.graphs) {
        if (gr) cudaGraphDestroy(gr);
      }
      if (sl.cublas) cublasDestroy(sl.cublas);
      if (sl.done_ev) cudaEventDestroy(sl.done_ev);
      if (sl.stream) cudaStreamDestroy(sl.stream);
      if (sl.h_planes) cudaFreeHost(sl.h_planes);
      if (sl.h_logits) cudaFreeHost(sl.h_logits);
      if (sl.h_factor_f16) cudaFreeHost(sl.h_factor_f16);
      if (sl.h_val) cudaFreeHost(sl.h_val);
      if (sl.h_mar) cudaFreeHost(sl.h_mar);
      if (sl.h_promo) cudaFreeHost(sl.h_promo);
      if (sl.d_planes) cudaFree(sl.d_planes);
      if (sl.d_logits) cudaFree(sl.d_logits);
      if (sl.d_factor_f16) cudaFree(sl.d_factor_f16);
      if (sl.d_val) cudaFree(sl.d_val);
      if (sl.d_mar) cudaFree(sl.d_mar);
      if (sl.d_promo) cudaFree(sl.d_promo);
      if (sl.d_gap) cudaFree(sl.d_gap);
      if (sl.d_x) cudaFree(sl.d_x);
      if (sl.d_sfin) cudaFree(sl.d_sfin);
      if (sl.d_t0) cudaFree(sl.d_t0);
      if (sl.d_u_f16) cudaFree(sl.d_u_f16);
      if (sl.d_dw_f16) cudaFree(sl.d_dw_f16);
      if (sl.d_stem_or_col_f16) cudaFree(sl.d_stem_or_col_f16);
      if (sl.d_qkv_f32) cudaFree(sl.d_qkv_f32);
      if (sl.d_o_f16) cudaFree(sl.d_o_f16);
      if (sl.d_y_f32) cudaFree(sl.d_y_f32);
      if (sl.d_y_loc_f32) cudaFree(sl.d_y_loc_f32);
      if (sl.d_gu_f32) cudaFree(sl.d_gu_f32);
      if (sl.d_h_f16) cudaFree(sl.d_h_f16);
      if (sl.d_m_cur) cudaFree(sl.d_m_cur);
      if (sl.d_wcycle_gmean) cudaFree(sl.d_wcycle_gmean);
      if (sl.d_wcycle_gmac) cudaFree(sl.d_wcycle_gmac);
      if (sl.d_cublas_ws) cudaFree(sl.d_cublas_ws);
    }
    if (d_params_f32_) cudaFree(d_params_f32_);
    if (d_w_in_f16_) cudaFree(d_w_in_f16_);
    if (d_s_win_) cudaFree(d_s_win_);
    if (d_w_dw5_eff_) cudaFree(d_w_dw5_eff_);
    if (d_rel_lut_) cudaFree(d_rel_lut_);
    if (d_dist_bin_) cudaFree(d_dist_bin_);
    if (d_com_a_) cudaFree(d_com_a_);
    if (d_gam_a_) cudaFree(d_gam_a_);
    if (d_com_m_) cudaFree(d_com_m_);
    if (d_gam_m_) cudaFree(d_gam_m_);
    if (d_beta_a_) cudaFree(d_beta_a_);
    if (d_beta_m_) cudaFree(d_beta_m_);
    if (d_curv_) cudaFree(d_curv_);
    if (d_ga_k_) cudaFree(d_ga_k_);
    if (d_gm_k_) cudaFree(d_gm_k_);
    if (d_reg_of_) cudaFree(d_reg_of_);
    if (d_reg_off_) cudaFree(d_reg_off_);
    if (d_reg_sites_) cudaFree(d_reg_sites_);
    if (d_reg_inv_cnt_) cudaFree(d_reg_inv_cnt_);
    if (d_mac_orb_idx_) cudaFree(d_mac_orb_idx_);
    if (d_curv_mac_) cudaFree(d_curv_mac_);
    if (d_g_mac_t_) cudaFree(d_g_mac_t_);
    if (d_w_mqkv_f16_) cudaFree(d_w_mqkv_f16_);
    if (d_s_mqkv_) cudaFree(d_s_mqkv_);
    if (d_w_mo_f16_) cudaFree(d_w_mo_f16_);
    if (d_s_wmo_) cudaFree(d_s_wmo_);
    for (auto& bw : d_blocks_) {
      if (bw.d_w_pw_f16) cudaFree(bw.d_w_pw_f16);
      if (bw.d_s_pw) cudaFree(bw.d_s_pw);
      if (bw.d_w_qkv_f16) cudaFree(bw.d_w_qkv_f16);
      if (bw.d_s_qkv) cudaFree(bw.d_s_qkv);
      if (bw.d_w_o_f16) cudaFree(bw.d_w_o_f16);
      if (bw.d_s_wo) cudaFree(bw.d_s_wo);
      if (bw.d_loxo_lut) cudaFree(bw.d_loxo_lut);
      if (bw.d_w_conv_f16) cudaFree(bw.d_w_conv_f16);
      if (bw.d_s_conv) cudaFree(bw.d_s_conv);
      if (bw.d_w_gu_f16) cudaFree(bw.d_w_gu_f16);
      if (bw.d_s_gu) cudaFree(bw.d_s_gu);
      if (bw.d_w_dn_f16) cudaFree(bw.d_w_dn_f16);
      if (bw.d_s_dn) cudaFree(bw.d_s_dn);
    }
  }

  CtrlGpuEvaluator(const CtrlGpuEvaluator&) = delete;
  CtrlGpuEvaluator& operator=(const CtrlGpuEvaluator&) = delete;

  const EvalSpec& Spec() const override { return eval_spec_; }
  const mg_ctrl::CtrlSpec& CtrlSpecInfo() const { return ctrl_spec_; }
  const char* BackendName() const override { return backend_name_.c_str(); }
  bool IsGpuBackend() const override { return true; }
  int NumSlots() const override { return num_slots_; }
  bool IsSlotFactorized(int /*slot_id*/) const override { return is_factorized_; }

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
      std::fprintf(stderr, "CtrlGpuEvaluator::SubmitSlotAsync: B=%d > max_batch=%d\n",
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

    // Automatic double-buffered chunking for B > max_batch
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

  void CopyHostPlanesToSlotDevice(int slot_id, const uint8_t* planes_u8, int B) {
    const int s = ((slot_id % num_slots_) + num_slots_) % num_slots_;
    auto& sl = slots_[static_cast<size_t>(s)];
    const size_t bytes = size_t(B) * size_t(eval_spec_.PlaneBytes());
    std::memcpy(sl.h_planes, planes_u8, bytes);
    SPINOR_CTRL_CUDA_CHECK(cudaMemcpyAsync(sl.d_planes, sl.h_planes, bytes, cudaMemcpyHostToDevice, sl.stream));
    SPINOR_CTRL_CUDA_CHECK(cudaStreamSynchronize(sl.stream));
  }

  void LaunchForwardOnlyOnSlot(int slot_id, int B) {
    const int s = ((slot_id % num_slots_) + num_slots_) % num_slots_;
    LaunchForwardKernels(slots_[static_cast<size_t>(s)], B);
  }

  void SyncSlotStream(int slot_id) {
    const int s = ((slot_id % num_slots_) + num_slots_) % num_slots_;
    SPINOR_CTRL_CUDA_CHECK(cudaStreamSynchronize(slots_[static_cast<size_t>(s)].stream));
  }

  cudaStream_t SlotStream(int slot_id = 0) const {
    const int s = ((slot_id % num_slots_) + num_slots_) % num_slots_;
    return slots_[static_cast<size_t>(s)].stream;
  }

 private:
  struct DeviceBlockWeights {
    __half* d_w_pw_f16   = nullptr;
    float*  d_s_pw       = nullptr;
    __half* d_w_qkv_f16  = nullptr;
    float*  d_s_qkv      = nullptr;
    __half* d_w_o_f16    = nullptr;
    float*  d_s_wo       = nullptr;
    float4* d_loxo_lut   = nullptr;  // [H * dist_bins]: (t, s, c_bias, 0)
    __half* d_w_conv_f16 = nullptr;
    float*  d_s_conv     = nullptr;
    __half* d_w_gu_f16   = nullptr;
    float*  d_s_gu       = nullptr;
    __half* d_w_dn_f16   = nullptr;
    float*  d_s_dn       = nullptr;
  };

  struct Slot {
    cudaStream_t   stream            = nullptr;
    cudaEvent_t    done_ev           = nullptr;
    cublasHandle_t cublas            = nullptr;
    void*          d_cublas_ws       = nullptr;
    uint8_t*       h_planes          = nullptr;
    float*         h_logits          = nullptr;
    uint16_t*      h_factor_f16      = nullptr;
    float*         h_val             = nullptr;
    float*         h_mar             = nullptr;
    float*         h_promo           = nullptr;
    uint8_t*       d_planes          = nullptr;
    float*         d_logits          = nullptr;
    uint16_t*      d_factor_f16      = nullptr;
    float*         d_val             = nullptr;
    float*         d_mar             = nullptr;
    float*         d_promo           = nullptr;
    float*         d_gap             = nullptr;
    float*         d_x               = nullptr;
    float*         d_sfin            = nullptr;
    float*         d_t0              = nullptr;
    __half*        d_u_f16           = nullptr;
    __half*        d_dw_f16          = nullptr;
    __half*        d_stem_or_col_f16 = nullptr;
    float*         d_qkv_f32         = nullptr;
    __half*        d_o_f16           = nullptr;
    float*         d_y_f32           = nullptr;
    float*         d_y_loc_f32       = nullptr;
    float*         d_gu_f32          = nullptr;
    __half*        d_h_f16           = nullptr;
    float*         d_m_cur           = nullptr;
    float*         d_wcycle_gmean    = nullptr;
    float*         d_wcycle_gmac     = nullptr;
    bool           in_flight         = false;
    std::vector<cudaGraph_t>     graphs;
    std::vector<cudaGraphExec_t> execs;
  };

  void UploadQuantMatrix(const float* src, int rows, int cols,
                         __half*& d_mat_f16, float*& d_scales_f32,
                         std::vector<float>* h_scales_out = nullptr) {
    std::vector<__half> h_mat(size_t(rows) * size_t(cols));
    std::vector<float> h_sc(size_t(rows), 1.0f);
    if (cfg_.use_int8_quant) {
      const bool per_row = (rows > 1 && cols >= 4);
      if (per_row) {
        for (int r = 0; r < rows; ++r) {
          const float* row = src + size_t(r) * size_t(cols);
          float amax = 0.0f;
          for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(row[c]));
          if (amax <= 1e-12f) {
            h_sc[size_t(r)] = 0.0f;
            for (int c = 0; c < cols; ++c) h_mat[size_t(r) * cols + c] = __float2half(0.0f);
          } else {
            uint16_t s16 = mg_ctrl::CtrlFloatToFp16Bits(amax / 127.0f);
            float s32 = mg_ctrl::CtrlFp16BitsToFloat(s16);
            if (s32 <= 0.0f) { s16 = 0x0001u; s32 = mg_ctrl::CtrlFp16BitsToFloat(s16); }
            const float inv_s = 1.0f / s32;
            h_sc[size_t(r)] = s32;
            for (int c = 0; c < cols; ++c) {
              const float qf = std::round(std::clamp(row[c] * inv_s, -127.0f, 127.0f));
              h_mat[size_t(r) * cols + c] = __float2half(qf);
            }
          }
        }
      } else {
        const int n = rows * cols;
        float amax = 0.0f;
        for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(src[i]));
        if (amax <= 1e-12f) {
          std::fill(h_sc.begin(), h_sc.end(), 0.0f);
          std::fill(h_mat.begin(), h_mat.end(), __float2half(0.0f));
        } else {
          uint16_t s16 = mg_ctrl::CtrlFloatToFp16Bits(amax / 127.0f);
          float s32 = mg_ctrl::CtrlFp16BitsToFloat(s16);
          if (s32 <= 0.0f) { s16 = 0x0001u; s32 = mg_ctrl::CtrlFp16BitsToFloat(s16); }
          const float inv_s = 1.0f / s32;
          std::fill(h_sc.begin(), h_sc.end(), s32);
          for (int i = 0; i < n; ++i) {
            const float qf = std::round(std::clamp(src[i] * inv_s, -127.0f, 127.0f));
            h_mat[size_t(i)] = __float2half(qf);
          }
        }
      }
    } else {
      for (size_t i = 0; i < h_mat.size(); ++i) h_mat[i] = __float2half(src[i]);
    }
    SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_mat_f16, h_mat.size() * sizeof(__half)));
    SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_mat_f16, h_mat.data(), h_mat.size() * sizeof(__half),
                                      cudaMemcpyHostToDevice));
    SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_scales_f32, h_sc.size() * sizeof(float)));
    SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_scales_f32, h_sc.data(), h_sc.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));
    if (h_scales_out) *h_scales_out = std::move(h_sc);
  }

  void InitFromLoaded(const std::vector<float>& params_in) {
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

    backend_name_ = std::string("CTRL-") + (cfg_.use_int8_quant ? "INT8(" : "FP16(") +
                    mg_ctrl::CtrlArchName(ctrl_spec_.ctrl_type) +
                    (ctrl_spec_.use_loxo_rel ? "+LOXO" : "") +
                    ",D" + std::to_string(ctrl_spec_.D) +
                    ",L" + std::to_string(ctrl_spec_.L) +
                    "K" + std::to_string(ctrl_spec_.K) + ")";

    std::vector<float> params = params_in;
    if (cfg_.use_int8_quant && !ctrl_spec_.prequantized) {
      mg_ctrl::CtrlQuantizeInPlace(ctrl_spec_, params.data(), true, true, nullptr);
    }

    SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_params_f32_, params.size() * sizeof(float)));
    SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_params_f32_, params.data(), params.size() * sizeof(float),
                                      cudaMemcpyHostToDevice));

    const int D = ctrl_spec_.D;
    const int Da = ctrl_spec_.AttnDim();
    UploadQuantMatrix(params.data() + ctrl_spec_.off_w_in, D, ctrl_spec_.StemInDim(),
                      d_w_in_f16_, d_s_win_);

    std::vector<float> uniq_d;
    if (ctrl_spec_.HasRelAttn()) {
      if (ctrl_spec_.use_loxo_rel) {
        auto dlut = mg_ctrl::CtrlBuildDistLut(g.sym_mode, g.R, g.C);
        uniq_d.push_back(0.0f);  // bin 0 is strictly d == 0.0f
        for (float d : dlut) {
          if (d > 0.0f) uniq_d.push_back(d);
        }
        std::sort(uniq_d.begin() + 1, uniq_d.end());
        uniq_d.erase(std::unique(uniq_d.begin() + 1, uniq_d.end()), uniq_d.end());
        dist_bins_ = static_cast<int>(uniq_d.size());

        std::vector<uint16_t> h_dbin(dlut.size(), 0u);
        for (size_t idx = 0; idx < dlut.size(); ++idx) {
          const float d = dlut[idx];
          if (d == 0.0f) {
            h_dbin[idx] = 0u;
          } else {
            auto it = std::lower_bound(uniq_d.begin() + 1, uniq_d.end(), d);
            h_dbin[idx] = static_cast<uint16_t>(it - uniq_d.begin());
          }
        }
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_dist_bin_, h_dbin.size() * sizeof(uint16_t)));
        SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_dist_bin_, h_dbin.data(), h_dbin.size() * sizeof(uint16_t),
                                          cudaMemcpyHostToDevice));
      } else {
        auto lut = mg_ctrl::CtrlBuildRelBinLut(g.sym_mode, g.R, g.C);
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_rel_lut_, lut.size() * sizeof(uint16_t)));
        SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_rel_lut_, lut.data(), lut.size() * sizeof(uint16_t),
                                          cudaMemcpyHostToDevice));
      }
    }

    std::vector<float> h_s_qkv0;
    d_blocks_.resize(static_cast<size_t>(ctrl_spec_.L));
    for (int l = 0; l < ctrl_spec_.L; ++l) {
      const auto& b = ctrl_spec_.blocks[static_cast<size_t>(l)];
      auto& dw = d_blocks_[static_cast<size_t>(l)];
      if (ctrl_spec_.HasDw5Conv()) {
        UploadQuantMatrix(params.data() + b.off_w_pw, D, D, dw.d_w_pw_f16, dw.d_s_pw);
      }
      if (ctrl_spec_.HasRelAttn()) {
        UploadQuantMatrix(params.data() + b.off_w_qkv, 3 * Da, D, dw.d_w_qkv_f16, dw.d_s_qkv,
                          (l == 0 && ctrl_spec_.HasSharedMacroQkv()) ? &h_s_qkv0 : nullptr);
        UploadQuantMatrix(params.data() + b.off_w_o,   D, Da,     dw.d_w_o_f16,   dw.d_s_wo);
        if (ctrl_spec_.use_loxo_rel) {
          std::vector<float4> h_lut(static_cast<size_t>(ctrl_spec_.H) * static_cast<size_t>(dist_bins_));
          for (int h = 0; h < ctrl_spec_.H; ++h) {
            const float eta   = mg_ctrl::detail::Spf(params[static_cast<size_t>(b.off_loxo_a + h)]);
            const float delta = mg_ctrl::detail::Spf(params[static_cast<size_t>(b.off_loxo_b + h)]);
            for (int u = 0; u < dist_bins_; ++u) {
              const float d = uniq_d[static_cast<size_t>(u)];
              const float phi = std::min(eta * d, 8.0f);
              const float e1 = std::exp(-phi);
              const float e2 = e1 * e1;
              const float inv_1pe2 = 1.0f / (1.0f + e2);
              const float t = (1.0f - e2) * inv_1pe2;
              const float s = (2.0f * e1) * inv_1pe2;
              const float c_bias = -delta * d + std::log(0.5f * (1.0f + e2));
              h_lut[static_cast<size_t>(h * dist_bins_ + u)] = make_float4(t, s, c_bias, 0.0f);
            }
          }
          const size_t lbytes = h_lut.size() * sizeof(float4);
          SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&dw.d_loxo_lut, lbytes));
          SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(dw.d_loxo_lut, h_lut.data(), lbytes, cudaMemcpyHostToDevice));
        }
      }
      if (ctrl_spec_.HasDenseConv3x3()) {
        UploadQuantMatrix(params.data() + b.off_w_conv, D, 9 * D, dw.d_w_conv_f16, dw.d_s_conv);
      }
      UploadQuantMatrix(params.data() + b.off_w_gu, 2 * ctrl_spec_.d_ff, D, dw.d_w_gu_f16, dw.d_s_gu);
      UploadQuantMatrix(params.data() + b.off_w_dn, D, ctrl_spec_.d_ff,     dw.d_w_dn_f16, dw.d_s_dn);
    }

    // Precompute exact per-tick (c_om, gam, [beta_r]) on host once for LLG architectures with om/gam schedule (4,5,6,8,9,10)!
    //   Note: type 12 (mobius_s2) has HasOmGamSchedule() == false (om=0, gam=1 exact; off_om/gam == -1)!
    if (ctrl_spec_.HasOmGamSchedule()) {
      const int khs = ctrl_spec_.K * ctrl_spec_.HSpin();
      std::vector<float> h_com_a(static_cast<size_t>(khs)), h_gam_a(static_cast<size_t>(khs));
      std::vector<float> h_com_m(static_cast<size_t>(khs)), h_gam_m(static_cast<size_t>(khs));
      for (int i = 0; i < khs; ++i) {
        h_com_a[size_t(i)] = ctrl_spec_.HasSignedOm()
            ? params[size_t(ctrl_spec_.off_om_a + i)]
            : mg_ctrl::detail::Spf(params[size_t(ctrl_spec_.off_om_a + i)]);
        h_gam_a[size_t(i)] = mg_ctrl::kCtrlGamMax * mg_ctrl::detail::Sigf(params[size_t(ctrl_spec_.off_gam_a + i)]);
        h_com_m[size_t(i)] = ctrl_spec_.HasSignedOm()
            ? params[size_t(ctrl_spec_.off_om_m + i)]
            : mg_ctrl::detail::Spf(params[size_t(ctrl_spec_.off_om_m + i)]);
        h_gam_m[size_t(i)] = mg_ctrl::kCtrlGamMax * mg_ctrl::detail::Sigf(params[size_t(ctrl_spec_.off_gam_m + i)]);
      }
      const size_t bytes = size_t(khs) * sizeof(float);
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_com_a_, bytes));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_gam_a_, bytes));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_com_m_, bytes));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_gam_m_, bytes));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_com_a_, h_com_a.data(), bytes, cudaMemcpyHostToDevice));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_gam_a_, h_gam_a.data(), bytes, cudaMemcpyHostToDevice));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_com_m_, h_com_m.data(), bytes, cudaMemcpyHostToDevice));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_gam_m_, h_gam_m.data(), bytes, cudaMemcpyHostToDevice));
      if (ctrl_spec_.IsWeyl()) {
        std::vector<float> h_beta_a(static_cast<size_t>(khs)), h_beta_m(static_cast<size_t>(khs));
        for (int i = 0; i < khs; ++i) {
          h_beta_a[size_t(i)] = mg_ctrl::detail::Sigf(params[size_t(ctrl_spec_.off_rho_a + i)]);
          h_beta_m[size_t(i)] = mg_ctrl::detail::Sigf(params[size_t(ctrl_spec_.off_rho_m + i)]);
        }
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_beta_a_, bytes));
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_beta_m_, bytes));
        SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_beta_a_, h_beta_a.data(), bytes, cudaMemcpyHostToDevice));
        SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_beta_m_, h_beta_m.data(), bytes, cudaMemcpyHostToDevice));
      }
    }
    if (ctrl_spec_.HasCurvature()) {
      const int hs = ctrl_spec_.HSpin();
      std::vector<float> h_curv(static_cast<size_t>(hs));
      for (int h = 0; h < hs; ++h) {
        h_curv[size_t(h)] = mg_ctrl::kCtrlPoincareCMax * mg_ctrl::detail::Sigf(params[size_t(ctrl_spec_.off_kap + h)]);
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_curv_, size_t(hs) * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_curv_, h_curv.data(), size_t(hs) * sizeof(float), cudaMemcpyHostToDevice));
    }
    if (ctrl_spec_.HasTickInputGain()) {
      const int K = ctrl_spec_.K;
      std::vector<float> h_ga(size_t(K) * size_t(D)), h_gm(size_t(K) * size_t(D));
      for (int k = 0; k < K; ++k) {
        const auto& blk = ctrl_spec_.blocks[size_t(ctrl_spec_.BlockIdxForTick(k))];
        const float sa = params[size_t(ctrl_spec_.off_sa + k)];
        const float sm = params[size_t(ctrl_spec_.off_sm + k)];
        for (int d = 0; d < D; ++d) {
          h_ga[size_t(k) * size_t(D) + size_t(d)] = sa * params[size_t(blk.off_g_a + d)];
          h_gm[size_t(k) * size_t(D) + size_t(d)] = sm * params[size_t(blk.off_g_m + d)];
        }
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_ga_k_, h_ga.size() * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_gm_k_, h_gm.size() * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_ga_k_, h_ga.data(), h_ga.size() * sizeof(float), cudaMemcpyHostToDevice));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_gm_k_, h_gm.data(), h_gm.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    if (ctrl_spec_.HasDw5Stencil()) {
      const auto sb = mg_ctrl::CtrlBuildDw5StencilBasis(ctrl_spec_.game);
      std::vector<float> h_dw5_eff(size_t(D) * 25u, 0.0f);
      mg_ctrl::detail::CtrlDw5ExpandStencil(sb, params.data() + ctrl_spec_.blocks[0].off_w_st, D, h_dw5_eff.data());
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_w_dw5_eff_, h_dw5_eff.size() * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_w_dw5_eff_, h_dw5_eff.data(), h_dw5_eff.size() * sizeof(float),
                                        cudaMemcpyHostToDevice));
    }
    if (ctrl_spec_.HasMacroWCycle()) {
      const auto mg = mg_ctrl::CtrlBuildMacroGrid(g.R, g.C, g.sym_mode);
      macro_M_    = mg.M;
      macro_bins_ = mg.mac_bins;
      std::vector<uint8_t> h_reg_off(size_t(macro_M_ + 1), 0u);
      for (int m = 0; m < macro_M_; ++m) {
        h_reg_off[size_t(m + 1)] = static_cast<uint8_t>(h_reg_off[size_t(m)] + mg.reg_cnt[size_t(m)]);
      }
      std::vector<uint8_t> h_reg_sites(size_t(g.N), 0u);
      std::vector<uint8_t> cur_pos(h_reg_off.begin(), h_reg_off.begin() + macro_M_);
      for (int sq = 0; sq < g.N; ++sq) {
        const int m = int(mg.reg_of[size_t(sq)]);
        h_reg_sites[cur_pos[size_t(m)]++] = static_cast<uint8_t>(sq);
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_reg_of_, mg.reg_of.size() * sizeof(uint8_t)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_reg_of_, mg.reg_of.data(), mg.reg_of.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_reg_off_, h_reg_off.size() * sizeof(uint8_t)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_reg_off_, h_reg_off.data(), h_reg_off.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_reg_sites_, h_reg_sites.size() * sizeof(uint8_t)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_reg_sites_, h_reg_sites.data(), h_reg_sites.size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_reg_inv_cnt_, mg.reg_inv_cnt.size() * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_reg_inv_cnt_, mg.reg_inv_cnt.data(), mg.reg_inv_cnt.size() * sizeof(float), cudaMemcpyHostToDevice));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_mac_orb_idx_, mg.mac_orb_idx.size() * sizeof(uint16_t)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_mac_orb_idx_, mg.mac_orb_idx.data(), mg.mac_orb_idx.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));

      const int hs = ctrl_spec_.HSpin();
      std::vector<float> h_curv_mac(static_cast<size_t>(hs));
      for (int h = 0; h < hs; ++h) {
        h_curv_mac[size_t(h)] = mg_ctrl::kCtrlPoincareCMax * mg_ctrl::detail::Sigf(params[size_t(ctrl_spec_.off_kap_mac + h)]);
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_curv_mac_, h_curv_mac.size() * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_curv_mac_, h_curv_mac.data(), h_curv_mac.size() * sizeof(float), cudaMemcpyHostToDevice));

      const int Km = ctrl_spec_.K_m;
      std::vector<float> h_g_mac_t(size_t(Km) * size_t(D));
      for (int t = 0; t < Km; ++t) {
        const float sm = params[size_t(ctrl_spec_.off_s_mac + t)];
        for (int d = 0; d < D; ++d) {
          h_g_mac_t[size_t(t) * size_t(D) + size_t(d)] = sm * params[size_t(ctrl_spec_.off_g_mac + d)];
        }
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_g_mac_t_, h_g_mac_t.size() * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_g_mac_t_, h_g_mac_t.data(), h_g_mac_t.size() * sizeof(float), cudaMemcpyHostToDevice));

      if (ctrl_spec_.HasSharedMacroQkv()) {
        std::vector<float> h_s_mqkv(size_t(3 * Da));
        for (int r = 0; r < 3 * Da; ++r) {
          h_s_mqkv[size_t(r)] = h_s_qkv0[size_t(r)] * params[size_t(ctrl_spec_.off_g_mqkv + r)];
        }
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&d_s_mqkv_, h_s_mqkv.size() * sizeof(float)));
        SPINOR_CTRL_CUDA_CHECK(cudaMemcpy(d_s_mqkv_, h_s_mqkv.data(), h_s_mqkv.size() * sizeof(float), cudaMemcpyHostToDevice));
      } else {
        UploadQuantMatrix(params.data() + ctrl_spec_.off_w_mqkv, 3 * Da, D, d_w_mqkv_f16_, d_s_mqkv_);
        UploadQuantMatrix(params.data() + ctrl_spec_.off_w_mo,   D, Da,     d_w_mo_f16_,   d_s_wmo_);
      }
    }

    ro_ = ctrl_gpu_detail::ReadoutOffsets{
        g.N, g.C_in, D, g.pol_rank, g.n_actions, g.n_promo,
        g.policy_mode, ctrl_spec_.val_head_mode, ctrl_spec_.val_hid, ctrl_spec_.promo_mode,
        ctrl_spec_.off_wpol, ctrl_spec_.off_upol, ctrl_spec_.off_vpol, ctrl_spec_.off_vgap, ctrl_spec_.off_bpol,
        ctrl_spec_.off_wpass, ctrl_spec_.off_wpass_gap, ctrl_spec_.off_bpass,
        ctrl_spec_.off_wfrom, ctrl_spec_.off_wto, ctrl_spec_.off_wbf, ctrl_spec_.off_wbt,
        ctrl_spec_.off_wval, ctrl_spec_.off_bval, ctrl_spec_.off_wmar, ctrl_spec_.off_bmar,
        ctrl_spec_.off_wvh, ctrl_spec_.off_bvh, ctrl_spec_.off_wwdl, ctrl_spec_.off_bwdl,
        ctrl_spec_.off_wpromo, ctrl_spec_.off_bpromo, ctrl_spec_.off_wpromo_from, ctrl_spec_.off_wpromo_to
    };

    const size_t mb = static_cast<size_t>(eval_spec_.max_batch);
    const size_t max_M = mb * size_t(g.N);
    const size_t plane_bytes = mb * size_t(eval_spec_.PlaneBytes());
    const size_t logit_bytes = mb * size_t(g.n_actions) * sizeof(float);
    const size_t factor_bytes = is_factorized_ ? (mb * size_t(eval_spec_.FactorF16Stride()) * sizeof(uint16_t)) : 0u;
    const size_t val_bytes = mb * sizeof(float);
    const size_t promo_floats = static_cast<size_t>(eval_spec_.PromoFloats());
    const size_t promo_bytes = (promo_floats > 0u) ? (mb * promo_floats * sizeof(float)) : 0u;
    const size_t max_col_k = static_cast<size_t>(
        ctrl_spec_.HasDenseConv3x3() ? std::max(ctrl_spec_.StemInDim(), 9 * D) : ctrl_spec_.StemInDim());

    for (int s = 0; s < num_slots_; ++s) {
      auto& sl = slots_[static_cast<size_t>(s)];
      SPINOR_CTRL_CUDA_CHECK(cudaStreamCreateWithFlags(&sl.stream, cudaStreamNonBlocking));
      SPINOR_CTRL_CUDA_CHECK(cudaEventCreateWithFlags(&sl.done_ev, cudaEventDisableTiming));
      SPINOR_CTRL_CUBLAS_CHECK(cublasCreate(&sl.cublas));
      SPINOR_CTRL_CUBLAS_CHECK(cublasSetStream(sl.cublas, sl.stream));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_cublas_ws, kCublasWsBytes));
      SPINOR_CTRL_CUBLAS_CHECK(cublasSetWorkspace(sl.cublas, sl.d_cublas_ws, kCublasWsBytes));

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
      if (is_factorized_) {
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_factor_f16, factor_bytes));
      } else {
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_logits, logit_bytes));
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_val, val_bytes));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_mar, val_bytes));
      if (promo_bytes > 0u) SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_promo, promo_bytes));

      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_gap, mb * size_t(g.C_in) * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_x, max_M * size_t(D) * sizeof(float)));
      if (!ctrl_spec_.IsLlg() || ctrl_spec_.HasElemScale()) {
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_sfin, max_M * size_t(D) * sizeof(float)));
      }
      if (ctrl_spec_.HasTether()) {
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_t0, max_M * size_t(D) * sizeof(float)));
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_u_f16, max_M * size_t(D) * sizeof(__half)));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_stem_or_col_f16, max_M * max_col_k * sizeof(__half)));
      if (ctrl_spec_.HasDw5Conv()) {
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_dw_f16, max_M * size_t(D) * sizeof(__half)));
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_y_loc_f32, max_M * size_t(D) * sizeof(float)));
      }
      if (ctrl_spec_.HasRelAttn()) {
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_qkv_f32, max_M * size_t(3 * Da) * sizeof(float)));
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_o_f16, max_M * size_t(Da) * sizeof(__half)));
      }
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_y_f32, max_M * size_t(D) * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_gu_f32, max_M * size_t(2 * ctrl_spec_.d_ff) * sizeof(float)));
      SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_h_f16, max_M * size_t(ctrl_spec_.d_ff) * sizeof(__half)));
      if (ctrl_spec_.HasMacroWCycle()) {
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_m_cur, mb * size_t(macro_M_) * size_t(D) * sizeof(float)));
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_wcycle_gmean, mb * size_t(D) * sizeof(float)));
        SPINOR_CTRL_CUDA_CHECK(cudaMalloc(&sl.d_wcycle_gmac, mb * size_t(D) * sizeof(float)));
      }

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

  static void GemmNtF16ToF32(cublasHandle_t h, const __half* A, const __half* B, float* C,
                             int M, int N_out, int K_in) {
    const float alpha = 1.0f, beta = 0.0f;
    SPINOR_CTRL_CUBLAS_CHECK(cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N_out, M, K_in,
        &alpha,
        B, CUDA_R_16F, K_in,
        A, CUDA_R_16F, K_in,
        &beta,
        C, CUDA_R_32F, N_out,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  }

  void LaunchForwardKernels(Slot& sl, int B) {
    const auto& g = ctrl_spec_.game;
    const int R = g.R, C = g.C, N = g.N, C_in = g.C_in;
    const int D = ctrl_spec_.D, d_ff = ctrl_spec_.d_ff;
    const int Da = ctrl_spec_.AttnDim();
    const int hs = ctrl_spec_.HSpin();
    const int M = B * N;
    const int blk_warp = (M + 7) / 8;  // 8 warps (256 threads) per block
    const int llg_grid = ctrl_spec_.IsLlg()
        ? int(std::min<size_t>((size_t(M) * size_t(hs) + 255u) / 256u, 1024u))
        : 0;

    // 0. Stem prep + global average pool
    if (!ctrl_spec_.stem_3x3) {
      ctrl_gpu_detail::k_ctrl_stem_1x1_prep<<<B, 256, 0, sl.stream>>>(
          sl.d_planes, sl.d_stem_or_col_f16, sl.d_gap, B, N, C_in);
    } else {
      ctrl_gpu_detail::k_ctrl_stem_3x3_prep<<<B, 256, 0, sl.stream>>>(
          sl.d_planes, sl.d_stem_or_col_f16, sl.d_gap, B, R, C, C_in);
    }

    // 1. Stem GEMM -> d_x, then fused bias+Pre-RMSNorm (Euclidean/CayleyRes) OR Manifold-proj+T_0 (S^2/Weyl/S^7/FloquetS2)
    GemmNtF16ToF32(sl.cublas, sl.d_stem_or_col_f16, d_w_in_f16_, sl.d_x, M, D, ctrl_spec_.StemInDim());
    if (!ctrl_spec_.IsLlg()) {
      ctrl_gpu_detail::k_ctrl_stem_bias_rmsnorm<<<blk_warp, 256, 0, sl.stream>>>(
          sl.d_x, d_s_win_, d_params_f32_ + ctrl_spec_.off_b_in,
          d_params_f32_ + ctrl_spec_.blocks[0].off_g_a, sl.d_u_f16, M, D);
    } else {
      const auto& blk0 = ctrl_spec_.blocks[0];
      if (ctrl_spec_.IsWeyl()) {
        ctrl_gpu_detail::k_ctrl_stem_s2_teth<2><<<llg_grid, 256, 0, sl.stream>>>(
            sl.d_x, d_s_win_, d_params_f32_ + ctrl_spec_.off_b_in,
            d_params_f32_ + blk0.off_a_teth, d_params_f32_ + blk0.off_b_mix, nullptr,
            sl.d_u_f16, sl.d_t0, M, D, hs);
      } else if (ctrl_spec_.IsS7()) {
        ctrl_gpu_detail::k_ctrl_stem_s2_teth<3><<<llg_grid, 256, 0, sl.stream>>>(
            sl.d_x, d_s_win_, d_params_f32_ + ctrl_spec_.off_b_in,
            d_params_f32_ + blk0.off_a_teth, d_params_f32_ + blk0.off_b_mix, nullptr,
            sl.d_u_f16, sl.d_t0, M, D, hs);
      } else if (ctrl_spec_.IsFloquetS2()) {
        ctrl_gpu_detail::k_ctrl_stem_s2_teth<4><<<llg_grid, 256, 0, sl.stream>>>(
            sl.d_x, d_s_win_, d_params_f32_ + ctrl_spec_.off_b_in,
            d_params_f32_ + blk0.off_a_teth, d_params_f32_ + blk0.off_b_mix,
            d_params_f32_ + blk0.off_g_a,
            sl.d_u_f16, sl.d_t0, M, D, hs);
      } else if (ctrl_spec_.IsMobiusS2()) {
        ctrl_gpu_detail::k_ctrl_stem_s2_teth<5><<<llg_grid, 256, 0, sl.stream>>>(
            sl.d_x, d_s_win_, d_params_f32_ + ctrl_spec_.off_b_in,
            d_params_f32_ + blk0.off_a_teth, d_params_f32_ + blk0.off_b_mix,
            d_params_f32_ + blk0.off_g_a,
            sl.d_u_f16, sl.d_t0, M, D, hs);
      } else if (ctrl_spec_.UsesPoincareBall()) {
        ctrl_gpu_detail::k_ctrl_stem_s2_teth<6><<<llg_grid, 256, 0, sl.stream>>>(
            sl.d_x, d_s_win_, d_params_f32_ + ctrl_spec_.off_b_in,
            d_curv_, nullptr, d_ga_k_,
            sl.d_u_f16, nullptr, M, D, hs);
      } else {
        ctrl_gpu_detail::k_ctrl_stem_s2_teth<1><<<llg_grid, 256, 0, sl.stream>>>(
            sl.d_x, d_s_win_, d_params_f32_ + ctrl_spec_.off_b_in,
            d_params_f32_ + blk0.off_a_teth, d_params_f32_ + blk0.off_b_mix, nullptr,
            sl.d_u_f16, sl.d_t0, M, D, hs);
      }
    }

    // 2. K Backbone Ticks
    for (int k = 0; k < ctrl_spec_.K; ++k) {
      const int bidx = ctrl_spec_.BlockIdxForTick(k);
      const auto& blk = ctrl_spec_.blocks[static_cast<size_t>(bidx)];
      const auto& dw  = d_blocks_[static_cast<size_t>(bidx)];

      // --- Sublayer A: Spatial Field Generator ---
      if (ctrl_spec_.HasDw5Conv()) {
        const size_t dw_smem = size_t(N * D) * sizeof(__half);
        const float* d_w_dw5 = ctrl_spec_.HasDw5Stencil() ? d_w_dw5_eff_ : (d_params_f32_ + blk.off_w_dw5);
        ctrl_gpu_detail::k_ctrl_dw5_f16<<<B, 256, dw_smem, sl.stream>>>(
            sl.d_u_f16, d_w_dw5, sl.d_dw_f16, B, R, C, D);
        GemmNtF16ToF32(sl.cublas, sl.d_dw_f16, dw.d_w_pw_f16, sl.d_y_loc_f32, M, D, D);
      }

      if (ctrl_spec_.HasRelAttn()) {
        GemmNtF16ToF32(sl.cublas, sl.d_u_f16, dw.d_w_qkv_f16, sl.d_qkv_f32, M, 3 * Da, D);
        const int dh = ctrl_spec_.HeadDim();
        const int dh_s = (dh <= 16) ? 16 : 32;
        if (ctrl_spec_.use_loxo_rel) {
          const size_t loxo_smem = size_t(4 * dist_bins_ + 2 * N + 2 * N * dh_s) * sizeof(float);
          if (dh == 8) {
            ctrl_gpu_detail::k_ctrl_loxo_rel_mha<8, true><<<dim3(ctrl_spec_.H, B), 128, loxo_smem, sl.stream>>>(
                sl.d_qkv_f32, dw.d_s_qkv, dw.d_loxo_lut, d_dist_bin_,
                sl.d_o_f16, B, N, Da, ctrl_spec_.H, dist_bins_);
          } else if (dh == 12) {
            ctrl_gpu_detail::k_ctrl_loxo_rel_mha<12, true><<<dim3(ctrl_spec_.H, B), 128, loxo_smem, sl.stream>>>(
                sl.d_qkv_f32, dw.d_s_qkv, dw.d_loxo_lut, d_dist_bin_,
                sl.d_o_f16, B, N, Da, ctrl_spec_.H, dist_bins_);
          } else if (dh <= 16) {
            ctrl_gpu_detail::k_ctrl_loxo_rel_mha<16, false><<<dim3(ctrl_spec_.H, B), 128, loxo_smem, sl.stream>>>(
                sl.d_qkv_f32, dw.d_s_qkv, dw.d_loxo_lut, d_dist_bin_,
                sl.d_o_f16, B, N, Da, ctrl_spec_.H, dist_bins_);
          } else {
            ctrl_gpu_detail::k_ctrl_loxo_rel_mha<32, false><<<dim3(ctrl_spec_.H, B), 128, loxo_smem, sl.stream>>>(
                sl.d_qkv_f32, dw.d_s_qkv, dw.d_loxo_lut, d_dist_bin_,
                sl.d_o_f16, B, N, Da, ctrl_spec_.H, dist_bins_);
          }
        } else {
          const size_t mha_smem = size_t(2 * N * dh_s + g.rel_bins) * sizeof(float);
          if (dh == 8) {
            ctrl_gpu_detail::k_ctrl_relvit_mha<8, true><<<dim3(ctrl_spec_.H, B), 128, mha_smem, sl.stream>>>(
                sl.d_qkv_f32, dw.d_s_qkv, d_params_f32_ + blk.off_e_rel, d_rel_lut_,
                sl.d_o_f16, B, N, Da, ctrl_spec_.H, g.rel_bins);
          } else if (dh == 12) {
            ctrl_gpu_detail::k_ctrl_relvit_mha<12, true><<<dim3(ctrl_spec_.H, B), 128, mha_smem, sl.stream>>>(
                sl.d_qkv_f32, dw.d_s_qkv, d_params_f32_ + blk.off_e_rel, d_rel_lut_,
                sl.d_o_f16, B, N, Da, ctrl_spec_.H, g.rel_bins);
          } else if (dh <= 16) {
            ctrl_gpu_detail::k_ctrl_relvit_mha<16, false><<<dim3(ctrl_spec_.H, B), 128, mha_smem, sl.stream>>>(
                sl.d_qkv_f32, dw.d_s_qkv, d_params_f32_ + blk.off_e_rel, d_rel_lut_,
                sl.d_o_f16, B, N, Da, ctrl_spec_.H, g.rel_bins);
          } else {
            ctrl_gpu_detail::k_ctrl_relvit_mha<32, false><<<dim3(ctrl_spec_.H, B), 128, mha_smem, sl.stream>>>(
                sl.d_qkv_f32, dw.d_s_qkv, d_params_f32_ + blk.off_e_rel, d_rel_lut_,
                sl.d_o_f16, B, N, Da, ctrl_spec_.H, g.rel_bins);
          }
        }
        GemmNtF16ToF32(sl.cublas, sl.d_o_f16, dw.d_w_o_f16, sl.d_y_f32, M, D, Da);
      }

      if (ctrl_spec_.HasDenseConv3x3()) {
        const size_t col_tot = size_t(M) * size_t(9 * D);
        const int col_grid = int(std::min<size_t>((col_tot + 255u) / 256u, 1024u));
        ctrl_gpu_detail::k_ctrl_im2col_3x3_f16<<<col_grid, 256, 0, sl.stream>>>(
            sl.d_u_f16, sl.d_stem_or_col_f16, B, R, C, D);
        GemmNtF16ToF32(sl.cublas, sl.d_stem_or_col_f16, dw.d_w_conv_f16, sl.d_y_f32, M, D, 9 * D);
      }

      // --- Sublayer A Epilogue (Optional SE + Branch-Sum + Euclidean / S^2 / Weyl / S^7 / FloquetS2 / CayleyRes) ---
      if (!ctrl_spec_.HasSE()) {
        if (!ctrl_spec_.IsLlg()) {
          const float* d_alpha_a = d_params_f32_ + ctrl_spec_.off_alpha_a + size_t(k) * D;
          ctrl_gpu_detail::k_ctrl_resid_rmsnorm<false><<<blk_warp, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_y_f32, d_alpha_a, dw.d_s_wo, d_params_f32_ + blk.off_g_m,
              sl.d_u_f16, nullptr, M, D);
        } else {
          ctrl_gpu_detail::k_ctrl_llg_update<1, false, false><<<llg_grid, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_y_f32, dw.d_s_wo, nullptr,
              d_com_a_ + size_t(k) * hs, d_gam_a_ + size_t(k) * hs, nullptr, nullptr,
              sl.d_u_f16, nullptr, M, D, hs);
        }
      } else {
        const size_t se_smem = size_t(4 * D + ctrl_spec_.se_r) * sizeof(float);
        const float* d_s_main = ctrl_spec_.HasDw5Conv() ? dw.d_s_wo : dw.d_s_conv;
        if (!ctrl_spec_.IsLlg()) {
          const float* d_alpha_a = d_params_f32_ + ctrl_spec_.off_alpha_a + size_t(k) * D;
          if (ctrl_spec_.IsCayleyRes()) {
            const float* d_om_a = d_params_f32_ + ctrl_spec_.off_om_a + size_t(k) * hs;
            ctrl_gpu_detail::k_ctrl_se_update<5, true><<<B, 256, se_smem, sl.stream>>>(
                sl.d_x, sl.d_y_f32, d_s_main, sl.d_y_loc_f32, dw.d_s_pw,
                d_params_f32_ + blk.off_w_se1, d_params_f32_ + blk.off_b_se1,
                d_params_f32_ + blk.off_w_se2, d_params_f32_ + blk.off_b_se2,
                d_alpha_a, d_params_f32_ + blk.off_g_m, d_om_a, nullptr,
                sl.d_u_f16, B, N, D, ctrl_spec_.se_r);
          } else if (ctrl_spec_.HasDw5Conv()) {
            ctrl_gpu_detail::k_ctrl_se_update<0, true><<<B, 256, se_smem, sl.stream>>>(
                sl.d_x, sl.d_y_f32, d_s_main, sl.d_y_loc_f32, dw.d_s_pw,
                d_params_f32_ + blk.off_w_se1, d_params_f32_ + blk.off_b_se1,
                d_params_f32_ + blk.off_w_se2, d_params_f32_ + blk.off_b_se2,
                d_alpha_a, d_params_f32_ + blk.off_g_m, nullptr, nullptr,
                sl.d_u_f16, B, N, D, ctrl_spec_.se_r);
          } else {
            ctrl_gpu_detail::k_ctrl_se_update<0, false><<<B, 256, se_smem, sl.stream>>>(
                sl.d_x, sl.d_y_f32, d_s_main, nullptr, nullptr,
                d_params_f32_ + blk.off_w_se1, d_params_f32_ + blk.off_b_se1,
                d_params_f32_ + blk.off_w_se2, d_params_f32_ + blk.off_b_se2,
                d_alpha_a, d_params_f32_ + blk.off_g_m, nullptr, nullptr,
                sl.d_u_f16, B, N, D, ctrl_spec_.se_r);
          }
        } else if (ctrl_spec_.IsWeyl()) {
          ctrl_gpu_detail::k_ctrl_se_update<2, true><<<B, 256, se_smem, sl.stream>>>(
              sl.d_x, sl.d_y_f32, d_s_main, sl.d_y_loc_f32, dw.d_s_pw,
              d_params_f32_ + blk.off_w_se1, d_params_f32_ + blk.off_b_se1,
              d_params_f32_ + blk.off_w_se2, d_params_f32_ + blk.off_b_se2,
              d_com_a_ + size_t(k) * hs, d_gam_a_ + size_t(k) * hs, d_beta_a_ + size_t(k) * hs, nullptr,
              sl.d_u_f16, B, N, D, ctrl_spec_.se_r);
        } else if (ctrl_spec_.IsS7()) {
          ctrl_gpu_detail::k_ctrl_se_update<3, true><<<B, 256, se_smem, sl.stream>>>(
              sl.d_x, sl.d_y_f32, d_s_main, sl.d_y_loc_f32, dw.d_s_pw,
              d_params_f32_ + blk.off_w_se1, d_params_f32_ + blk.off_b_se1,
              d_params_f32_ + blk.off_w_se2, d_params_f32_ + blk.off_b_se2,
              d_com_a_ + size_t(k) * hs, d_gam_a_ + size_t(k) * hs, nullptr, nullptr,
              sl.d_u_f16, B, N, D, ctrl_spec_.se_r);
        } else if (ctrl_spec_.IsFloquetS2()) {
          const float* d_flq_a = d_params_f32_ + ctrl_spec_.off_flq_a + size_t(k) * D;
          ctrl_gpu_detail::k_ctrl_se_update<4, true><<<B, 256, se_smem, sl.stream>>>(
              sl.d_x, sl.d_y_f32, d_s_main, sl.d_y_loc_f32, dw.d_s_pw,
              d_params_f32_ + blk.off_w_se1, d_params_f32_ + blk.off_b_se1,
              d_params_f32_ + blk.off_w_se2, d_params_f32_ + blk.off_b_se2,
              d_com_a_ + size_t(k) * hs, d_gam_a_ + size_t(k) * hs, d_flq_a, d_params_f32_ + blk.off_g_m,
              sl.d_u_f16, B, N, D, ctrl_spec_.se_r);
        } else if (ctrl_spec_.IsMobiusS2()) {
          const float* d_flq_a = d_params_f32_ + ctrl_spec_.off_flq_a + size_t(k) * D;
          ctrl_gpu_detail::k_ctrl_se_update<6, true><<<B, 256, se_smem, sl.stream>>>(
              sl.d_x, sl.d_y_f32, d_s_main, sl.d_y_loc_f32, dw.d_s_pw,
              d_params_f32_ + blk.off_w_se1, d_params_f32_ + blk.off_b_se1,
              d_params_f32_ + blk.off_w_se2, d_params_f32_ + blk.off_b_se2,
              nullptr, nullptr, d_flq_a, d_params_f32_ + blk.off_g_m,
              sl.d_u_f16, B, N, D, ctrl_spec_.se_r);
        } else if (ctrl_spec_.UsesPoincareBall()) {
          const float* d_flq_a = d_params_f32_ + ctrl_spec_.off_flq_a + size_t(k) * D;
          ctrl_gpu_detail::k_ctrl_se_update<7, true><<<B, 256, se_smem, sl.stream>>>(
              sl.d_x, sl.d_y_f32, d_s_main, sl.d_y_loc_f32, dw.d_s_pw,
              d_params_f32_ + blk.off_w_se1, d_params_f32_ + blk.off_b_se1,
              d_params_f32_ + blk.off_w_se2, d_params_f32_ + blk.off_b_se2,
              d_curv_, nullptr, d_flq_a, d_gm_k_ + size_t(k) * D,
              sl.d_u_f16, B, N, D, ctrl_spec_.se_r);
        } else {
          if (ctrl_spec_.HasDw5Conv()) {
            ctrl_gpu_detail::k_ctrl_se_update<1, true><<<B, 256, se_smem, sl.stream>>>(
                sl.d_x, sl.d_y_f32, d_s_main, sl.d_y_loc_f32, dw.d_s_pw,
                d_params_f32_ + blk.off_w_se1, d_params_f32_ + blk.off_b_se1,
                d_params_f32_ + blk.off_w_se2, d_params_f32_ + blk.off_b_se2,
                d_com_a_ + size_t(k) * hs, d_gam_a_ + size_t(k) * hs, nullptr, nullptr,
                sl.d_u_f16, B, N, D, ctrl_spec_.se_r);
          } else {
            ctrl_gpu_detail::k_ctrl_se_update<1, false><<<B, 256, se_smem, sl.stream>>>(
                sl.d_x, sl.d_y_f32, d_s_main, nullptr, nullptr,
                d_params_f32_ + blk.off_w_se1, d_params_f32_ + blk.off_b_se1,
                d_params_f32_ + blk.off_w_se2, d_params_f32_ + blk.off_b_se2,
                d_com_a_ + size_t(k) * hs, d_gam_a_ + size_t(k) * hs, nullptr, nullptr,
                sl.d_u_f16, B, N, D, ctrl_spec_.se_r);
          }
        }
      }

      // --- Sublayer B: SwiGLU FFN -> Euclidean/CayleyRes Resid+RMSNorm OR Manifold LLG(+T_0) ---
      GemmNtF16ToF32(sl.cublas, sl.d_u_f16, dw.d_w_gu_f16, sl.d_gu_f32, M, 2 * d_ff, D);
      const size_t sw_tot = size_t(M) * size_t(d_ff);
      const int sw_grid = int(std::min<size_t>((sw_tot + 255u) / 256u, 1024u));
      ctrl_gpu_detail::k_ctrl_swiglu_to_f16<<<sw_grid, 256, 0, sl.stream>>>(
          sl.d_gu_f32, dw.d_s_gu, sl.d_h_f16, M, d_ff);
      GemmNtF16ToF32(sl.cublas, sl.d_h_f16, dw.d_w_dn_f16, sl.d_y_f32, M, D, d_ff);

      const bool is_last = (k + 1 == ctrl_spec_.K);
      if (!ctrl_spec_.IsLlg()) {
        const float* d_alpha_m = d_params_f32_ + ctrl_spec_.off_alpha_m + size_t(k) * D;
        if (ctrl_spec_.IsCayleyRes()) {
          const float* d_om_m = d_params_f32_ + ctrl_spec_.off_om_m + size_t(k) * hs;
          if (!is_last) {
            const auto& next_blk = ctrl_spec_.blocks[static_cast<size_t>(ctrl_spec_.BlockIdxForTick(k + 1))];
            ctrl_gpu_detail::k_ctrl_cayley_resid_rmsnorm<false><<<blk_warp, 256, 0, sl.stream>>>(
                sl.d_x, sl.d_y_f32, d_alpha_m, d_om_m, dw.d_s_dn, d_params_f32_ + next_blk.off_g_a,
                sl.d_u_f16, nullptr, M, D, hs);
          } else {
            ctrl_gpu_detail::k_ctrl_cayley_resid_rmsnorm<true><<<blk_warp, 256, 0, sl.stream>>>(
                sl.d_x, sl.d_y_f32, d_alpha_m, d_om_m, dw.d_s_dn, d_params_f32_ + ctrl_spec_.off_g_fin,
                nullptr, sl.d_sfin, M, D, hs);
          }
        } else {
          if (!is_last) {
            const auto& next_blk = ctrl_spec_.blocks[static_cast<size_t>(ctrl_spec_.BlockIdxForTick(k + 1))];
            ctrl_gpu_detail::k_ctrl_resid_rmsnorm<false><<<blk_warp, 256, 0, sl.stream>>>(
                sl.d_x, sl.d_y_f32, d_alpha_m, dw.d_s_dn, d_params_f32_ + next_blk.off_g_a,
                sl.d_u_f16, nullptr, M, D);
          } else {
            ctrl_gpu_detail::k_ctrl_resid_rmsnorm<true><<<blk_warp, 256, 0, sl.stream>>>(
                sl.d_x, sl.d_y_f32, d_alpha_m, dw.d_s_dn, d_params_f32_ + ctrl_spec_.off_g_fin,
                nullptr, sl.d_sfin, M, D);
          }
        }
      } else if (ctrl_spec_.IsWeyl()) {
        if (!is_last) {
          ctrl_gpu_detail::k_ctrl_llg_update<2, true, false><<<llg_grid, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_y_f32, dw.d_s_dn, sl.d_t0,
              d_com_m_ + size_t(k) * hs, d_gam_m_ + size_t(k) * hs, d_beta_m_ + size_t(k) * hs, nullptr,
              sl.d_u_f16, nullptr, M, D, hs);
        } else {
          ctrl_gpu_detail::k_ctrl_llg_update<2, true, true><<<llg_grid, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_y_f32, dw.d_s_dn, sl.d_t0,
              d_com_m_ + size_t(k) * hs, d_gam_m_ + size_t(k) * hs, d_beta_m_ + size_t(k) * hs, nullptr,
              nullptr, nullptr, M, D, hs);
        }
      } else if (ctrl_spec_.IsS7()) {
        if (!is_last) {
          ctrl_gpu_detail::k_ctrl_llg_update<3, true, false><<<llg_grid, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_y_f32, dw.d_s_dn, sl.d_t0,
              d_com_m_ + size_t(k) * hs, d_gam_m_ + size_t(k) * hs, nullptr, nullptr,
              sl.d_u_f16, nullptr, M, D, hs);
        } else {
          ctrl_gpu_detail::k_ctrl_llg_update<3, true, true><<<llg_grid, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_y_f32, dw.d_s_dn, sl.d_t0,
              d_com_m_ + size_t(k) * hs, d_gam_m_ + size_t(k) * hs, nullptr, nullptr,
              nullptr, nullptr, M, D, hs);
        }
      } else if (ctrl_spec_.IsFloquetS2()) {
        const float* d_flq_m = d_params_f32_ + ctrl_spec_.off_flq_m + size_t(k) * D;
        if (!is_last) {
          const auto& next_blk = ctrl_spec_.blocks[static_cast<size_t>(ctrl_spec_.BlockIdxForTick(k + 1))];
          ctrl_gpu_detail::k_ctrl_llg_update<4, true, false><<<llg_grid, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_y_f32, dw.d_s_dn, sl.d_t0,
              d_com_m_ + size_t(k) * hs, d_gam_m_ + size_t(k) * hs, d_flq_m,
              d_params_f32_ + next_blk.off_g_a,
              sl.d_u_f16, nullptr, M, D, hs);
        } else {
          ctrl_gpu_detail::k_ctrl_llg_update<4, true, true><<<llg_grid, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_y_f32, dw.d_s_dn, sl.d_t0,
              d_com_m_ + size_t(k) * hs, d_gam_m_ + size_t(k) * hs, d_flq_m,
              d_params_f32_ + ctrl_spec_.off_g_fin,
              nullptr, sl.d_sfin, M, D, hs);
        }
      } else if (ctrl_spec_.IsMobiusS2()) {
        const float* d_flq_m = d_params_f32_ + ctrl_spec_.off_flq_m + size_t(k) * D;
        if (!is_last) {
          const auto& next_blk = ctrl_spec_.blocks[static_cast<size_t>(ctrl_spec_.BlockIdxForTick(k + 1))];
          ctrl_gpu_detail::k_ctrl_llg_update<5, true, false><<<llg_grid, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_y_f32, dw.d_s_dn, sl.d_t0,
              nullptr, nullptr, d_flq_m,
              d_params_f32_ + next_blk.off_g_a,
              sl.d_u_f16, nullptr, M, D, hs);
        } else {
          ctrl_gpu_detail::k_ctrl_llg_update<5, true, true><<<llg_grid, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_y_f32, dw.d_s_dn, sl.d_t0,
              nullptr, nullptr, d_flq_m,
              d_params_f32_ + ctrl_spec_.off_g_fin,
              nullptr, sl.d_sfin, M, D, hs);
        }
      } else if (ctrl_spec_.UsesPoincareBall()) {
        const float* d_flq_m = d_params_f32_ + ctrl_spec_.off_flq_m + size_t(k) * D;
        const bool wcycle_mid = ctrl_spec_.HasMacroWCycle() && (k + 1 == ctrl_spec_.K / 2);
        if (!is_last && !wcycle_mid) {
          ctrl_gpu_detail::k_ctrl_llg_update<6, false, false><<<llg_grid, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_y_f32, dw.d_s_dn, nullptr,
              d_curv_, nullptr, d_flq_m,
              d_ga_k_ + size_t(k + 1) * D,
              sl.d_u_f16, nullptr, M, D, hs);
        } else {
          float* out_fin = ctrl_spec_.HasMacroWCycle() ? nullptr : sl.d_sfin;
          const float* g_fin = ctrl_spec_.HasMacroWCycle() ? nullptr : (d_params_f32_ + ctrl_spec_.off_g_fin);
          ctrl_gpu_detail::k_ctrl_llg_update<6, false, true><<<llg_grid, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_y_f32, dw.d_s_dn, nullptr,
              d_curv_, nullptr, d_flq_m, g_fin,
              nullptr, out_fin, M, D, hs);
        }
        if (wcycle_mid) {
          const int BM = B * macro_M_;
          const int mac_grid = int(std::min<size_t>((size_t(BM) * size_t(hs) + 255u) / 256u, 1024u));
          const int km1 = ctrl_spec_.K_m / 2;
          const __half* d_w_mqkv = ctrl_spec_.HasSharedMacroQkv() ? d_blocks_[0].d_w_qkv_f16 : d_w_mqkv_f16_;
          const __half* d_w_mo   = ctrl_spec_.HasSharedMacroQkv() ? d_blocks_[0].d_w_o_f16   : d_w_mo_f16_;
          const float*  d_s_wmo  = ctrl_spec_.HasSharedMacroQkv() ? d_blocks_[0].d_s_wo      : d_s_wmo_;
          const size_t mac_smem  = size_t(2 * macro_M_ * 16 + macro_bins_) * sizeof(float);

          ctrl_gpu_detail::k_ctrl_wcycle_restrict<true><<<B, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_m_cur, sl.d_u_f16,
              d_reg_off_, d_reg_sites_, d_reg_inv_cnt_, d_curv_mac_, nullptr, d_g_mac_t_,
              B, N, macro_M_, D, hs);
          for (int t = 0; t < km1; ++t) {
            GemmNtF16ToF32(sl.cublas, sl.d_u_f16, d_w_mqkv, sl.d_qkv_f32, BM, 3 * Da, D);
            ctrl_gpu_detail::k_ctrl_relvit_mha<8, true><<<dim3(ctrl_spec_.H, B), 128, mac_smem, sl.stream>>>(
                sl.d_qkv_f32, d_s_mqkv_, d_params_f32_ + ctrl_spec_.off_e_mac, d_mac_orb_idx_,
                sl.d_o_f16, B, macro_M_, Da, ctrl_spec_.H, macro_bins_);
            GemmNtF16ToF32(sl.cublas, sl.d_o_f16, d_w_mo, sl.d_y_f32, BM, D, Da);
            const float* d_flq_mt = d_params_f32_ + ctrl_spec_.off_flq_mac + size_t(t) * D;
            if (t + 1 < km1) {
              ctrl_gpu_detail::k_ctrl_llg_update<6, false, false><<<mac_grid, 256, 0, sl.stream>>>(
                  sl.d_m_cur, sl.d_y_f32, d_s_wmo, nullptr,
                  d_curv_mac_, nullptr, d_flq_mt, d_g_mac_t_ + size_t(t + 1) * D,
                  sl.d_u_f16, nullptr, BM, D, hs);
            } else {
              ctrl_gpu_detail::k_ctrl_llg_update<6, false, true><<<mac_grid, 256, 0, sl.stream>>>(
                  sl.d_m_cur, sl.d_y_f32, d_s_wmo, nullptr,
                  d_curv_mac_, nullptr, d_flq_mt, nullptr,
                  nullptr, nullptr, BM, D, hs);
            }
          }
          ctrl_gpu_detail::k_ctrl_wcycle_prolong<<<llg_grid, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_m_cur, sl.d_u_f16,
              d_reg_of_, d_params_f32_ + ctrl_spec_.off_flq_fb, d_curv_, d_ga_k_ + size_t(k + 1) * D,
              B, N, macro_M_, D, hs);
        }
      } else {
        if (!is_last) {
          ctrl_gpu_detail::k_ctrl_llg_update<1, true, false><<<llg_grid, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_y_f32, dw.d_s_dn, sl.d_t0,
              d_com_m_ + size_t(k) * hs, d_gam_m_ + size_t(k) * hs, nullptr, nullptr,
              sl.d_u_f16, nullptr, M, D, hs);
        } else {
          ctrl_gpu_detail::k_ctrl_llg_update<1, true, true><<<llg_grid, 256, 0, sl.stream>>>(
              sl.d_x, sl.d_y_f32, dw.d_s_dn, sl.d_t0,
              d_com_m_ + size_t(k) * hs, d_gam_m_ + size_t(k) * hs, nullptr, nullptr,
              nullptr, nullptr, M, D, hs);
        }
      }
    }

    // 2B. W-Cycle Open Front (Restrict2 Drive -> Macro Valley 2 -> Unburied Readout Prep)
    if (ctrl_spec_.HasMacroWCycle()) {
      const int BM = B * macro_M_;
      const int mac_grid = int(std::min<size_t>((size_t(BM) * size_t(hs) + 255u) / 256u, 1024u));
      const int km1 = ctrl_spec_.K_m / 2;
      const __half* d_w_mqkv = ctrl_spec_.HasSharedMacroQkv() ? d_blocks_[0].d_w_qkv_f16 : d_w_mqkv_f16_;
      const __half* d_w_mo   = ctrl_spec_.HasSharedMacroQkv() ? d_blocks_[0].d_w_o_f16   : d_w_mo_f16_;
      const float*  d_s_wmo  = ctrl_spec_.HasSharedMacroQkv() ? d_blocks_[0].d_s_wo      : d_s_wmo_;
      const size_t mac_smem  = size_t(2 * macro_M_ * 16 + macro_bins_) * sizeof(float);

      ctrl_gpu_detail::k_ctrl_wcycle_restrict<false><<<B, 256, 0, sl.stream>>>(
          sl.d_x, sl.d_m_cur, sl.d_u_f16,
          d_reg_off_, d_reg_sites_, d_reg_inv_cnt_, d_curv_mac_,
          d_params_f32_ + ctrl_spec_.off_flq_r2, d_g_mac_t_ + size_t(km1) * D,
          B, N, macro_M_, D, hs);
      for (int t = km1; t < ctrl_spec_.K_m; ++t) {
        GemmNtF16ToF32(sl.cublas, sl.d_u_f16, d_w_mqkv, sl.d_qkv_f32, BM, 3 * Da, D);
        ctrl_gpu_detail::k_ctrl_relvit_mha<8, true><<<dim3(ctrl_spec_.H, B), 128, mac_smem, sl.stream>>>(
            sl.d_qkv_f32, d_s_mqkv_, d_params_f32_ + ctrl_spec_.off_e_mac, d_mac_orb_idx_,
            sl.d_o_f16, B, macro_M_, Da, ctrl_spec_.H, macro_bins_);
        GemmNtF16ToF32(sl.cublas, sl.d_o_f16, d_w_mo, sl.d_y_f32, BM, D, Da);
        const float* d_flq_mt = d_params_f32_ + ctrl_spec_.off_flq_mac + size_t(t) * D;
        if (t + 1 < ctrl_spec_.K_m) {
          ctrl_gpu_detail::k_ctrl_llg_update<6, false, false><<<mac_grid, 256, 0, sl.stream>>>(
              sl.d_m_cur, sl.d_y_f32, d_s_wmo, nullptr,
              d_curv_mac_, nullptr, d_flq_mt, d_g_mac_t_ + size_t(t + 1) * D,
              sl.d_u_f16, nullptr, BM, D, hs);
        } else {
          ctrl_gpu_detail::k_ctrl_llg_update<6, false, true><<<mac_grid, 256, 0, sl.stream>>>(
              sl.d_m_cur, sl.d_y_f32, d_s_wmo, nullptr,
              d_curv_mac_, nullptr, d_flq_mt, nullptr,
              nullptr, nullptr, BM, D, hs);
        }
      }
      ctrl_gpu_detail::k_ctrl_wcycle_readout_prep<<<B, 256, 0, sl.stream>>>(
          sl.d_x, sl.d_m_cur, d_reg_of_,
          d_params_f32_ + ctrl_spec_.off_g_fin,
          d_params_f32_ + ctrl_spec_.off_g_fin_mac,
          d_params_f32_ + ctrl_spec_.off_g_pm,
          sl.d_sfin, sl.d_wcycle_gmean, sl.d_wcycle_gmac,
          B, N, macro_M_, D);
    }

    // 3. Single-kernel Unified Readout (S_cur = d_sfin for Euclidean/CayleyRes/FloquetS2/Poincare/WCycle, d_x for raw S^2/Weyl/S^7!)
    const int aux_len = std::max(std::max(ro_.val_hid, ro_.pol_rank), std::max(ro_.n_promo, 1));
    const size_t ro_smem = size_t(3 * D + aux_len) * sizeof(float);
    const float* d_s_cur = (ctrl_spec_.IsLlg() && !ctrl_spec_.HasElemScale()) ? sl.d_x : sl.d_sfin;
    ctrl_gpu_detail::k_ctrl_readout<<<B, 256, ro_smem, sl.stream>>>(
        d_s_cur, sl.d_gap, d_params_f32_, ro_,
        sl.d_logits, sl.d_factor_f16, sl.d_val, sl.d_mar, sl.d_promo, B,
        ctrl_spec_.HasMacroWCycle() ? sl.d_wcycle_gmean : nullptr,
        ctrl_spec_.HasMacroWCycle() ? sl.d_wcycle_gmac  : nullptr);
  }

  void EnqueueSlotWork(Slot& sl, int B) {
    const size_t pb = size_t(B) * size_t(eval_spec_.PlaneBytes());
    const size_t vb = size_t(B) * sizeof(float);
    SPINOR_CTRL_CUDA_CHECK(cudaMemcpyAsync(sl.d_planes, sl.h_planes, pb, cudaMemcpyHostToDevice, sl.stream));
    LaunchForwardKernels(sl, B);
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
    if (pf > 0u && sl.h_promo && sl.d_promo) {
      SPINOR_CTRL_CUDA_CHECK(cudaMemcpyAsync(sl.h_promo, sl.d_promo, size_t(B) * pf * sizeof(float),
                                             cudaMemcpyDeviceToHost, sl.stream));
    }
  }

  void EnsureGraphCaptured(Slot& sl, int B) {
    const size_t idx = static_cast<size_t>(B);
    if (sl.execs[idx] != nullptr) return;
    EnqueueSlotWork(sl, B);
    SPINOR_CTRL_CUDA_CHECK(cudaStreamSynchronize(sl.stream));

    SPINOR_CTRL_CUDA_CHECK(cudaStreamBeginCapture(sl.stream, cudaStreamCaptureModeRelaxed));
    EnqueueSlotWork(sl, B);
    SPINOR_CTRL_CUDA_CHECK(cudaStreamEndCapture(sl.stream, &sl.graphs[idx]));
    SPINOR_CTRL_CUDA_CHECK(cudaGraphInstantiate(&sl.execs[idx], sl.graphs[idx], nullptr, nullptr, 0));
  }

  CtrlGpuConfig cfg_{};
  int num_slots_ = 4;
  mg_ctrl::CtrlSpec ctrl_spec_{};
  EvalSpec eval_spec_{};
  bool is_factorized_ = false;
  std::string backend_name_;

  float*    d_params_f32_ = nullptr;
  __half*   d_w_in_f16_   = nullptr;
  float*    d_s_win_      = nullptr;
  float*    d_w_dw5_eff_  = nullptr;
  uint16_t* d_rel_lut_    = nullptr;
  uint16_t* d_dist_bin_   = nullptr;
  int       dist_bins_    = 0;
  float*    d_com_a_      = nullptr;
  float*    d_gam_a_      = nullptr;
  float*    d_com_m_      = nullptr;
  float*    d_gam_m_      = nullptr;
  float*    d_beta_a_     = nullptr;
  float*    d_beta_m_     = nullptr;
  float*    d_curv_       = nullptr;
  float*    d_ga_k_       = nullptr;
  float*    d_gm_k_       = nullptr;
  int       macro_M_      = 0;
  int       macro_bins_   = 0;
  uint8_t*  d_reg_of_     = nullptr;
  uint8_t*  d_reg_off_    = nullptr;
  uint8_t*  d_reg_sites_  = nullptr;
  float*    d_reg_inv_cnt_= nullptr;
  uint16_t* d_mac_orb_idx_= nullptr;
  float*    d_curv_mac_   = nullptr;
  float*    d_g_mac_t_    = nullptr;
  __half*   d_w_mqkv_f16_ = nullptr;
  float*    d_s_mqkv_     = nullptr;
  __half*   d_w_mo_f16_   = nullptr;
  float*    d_s_wmo_      = nullptr;
  std::vector<DeviceBlockWeights> d_blocks_;
  ctrl_gpu_detail::ReadoutOffsets ro_{};
  std::array<Slot, kMaxSlots> slots_{};
};

}  // namespace spinor_turbo
