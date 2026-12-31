#pragma once

// =============================================================================
// Multi-Game Iso-Byte Non-LLG Control Shootout Specification (`.ctrl1` v1)
//
//   100% self-contained, host C++17/20 & nvcc-safe (zero CUDA/SIMD deps).
//   Shared contract between:
//     - `mg_ctrl_shootout.cu`     (BF16 TC + MP-2S/AdamW + STE INT8 QAT trainer)
//     - `ctrl_gpu_evaluator.cuh`  (CUDA-Graph + cuBLAS IEvaluator for TurboMcts)
//
//   Supports ALL 8 fair, maximized (98.8%–100.0% cap) architectures in `.ctrl1`:
//     0. wt_relvit       : Weight-Tied K=8 Pre-RMSNorm 2D-RelPos-ViT + SwiGLU
//     1. untied_relvit   : Untied L-Layer Pre-RMSNorm 2D-RelPos-ViT + SwiGLU
//     2. resnet_se       : Modern KataGo Untied L-Block 3x3 Conv + GlobalPool-SE + SwiGLU
//     3. wt_resnet_se    : Weight-Tied K=8 3x3 Conv + GlobalPool-SE + SwiGLU
//     4. llg_relvit      : Weight-Tied K=8 S^2 PSL(2,C) LLG(MHA+2D-RelPos) + LLG(SwiGLU+Tether)
//     5. llg_resnet_se   : Weight-Tied K=8 S^2 PSL(2,C) LLG(Conv3x3+SE)    + LLG(SwiGLU+Tether)
//     6. spinor_max      : Hand-Designed Maximal 2D-Lattice Spinor Hamiltonian (5x5 DW+PW +
//                          Compact 2D-RelPos Attn + Global Zeeman SE + SwiGLU+Tether on S^2!)
//     7. hybrid_conv_vit : Exact 1-for-1 Euclidean/RMSNorm/LayerScale Twin of `spinor_max`!
//
//   Exact Per-Row INT8 + FP16-scale + FP16-1D byte accounting rule matching
//   `mg_train_v4_w2.cu` (`MgBuildWarmQuantSpans` / `MgBytesFromSpans`) to the byte:
//     - kind == 0: 2D weight matrix [r, c] (r > 1 && c >= 4) -> r*c + 2*r bytes
//     - kind == 1: 1D vector / narrow matrix [r, c]          -> r*c + 2   bytes
//     - kind == 2: exact IEEE-754 FP16 (RMSNorm g, LayerScale alpha, backbone 1D biases)
//                                                            -> 2 * (r*c) bytes
//   Readout heads (PerSite, PerSitePass, Bilinear Chess pol_rank=16 + Site-Conditioned
//   Promo, tanh-MSE / WDL3A / WDL3B) are 100% BIT-IDENTICAL to `.mgv4` / `spinor_ir.h`.
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace mg_ctrl {

// Canonical magic & version for `.ctrl1` flat binary checkpoints
static constexpr char kCtrl1Magic[8] = {'C', 'T', 'R', 'L', '1', 0, 0, 0};
static constexpr uint32_t kCtrl1Version = 1u;

// `.ctrl1` header flags bitmask (bits 15:8 carry bottleneck d_h_attn)
static constexpr uint32_t kCtrlFlagStem3x3   = 1u;
static constexpr uint32_t kCtrlFlagPrequant  = 2u;
static constexpr uint32_t kCtrlFlagOptMp2s   = 4u;
static constexpr uint32_t kCtrlFlagLoxoRel2D = 8u;

// Exact S^2 PSL(2,C) Cayley-LLG physical constants (ZERO u_max clipping wall! gam in (0, 2.0) => den >= 0.25 strictly!)
static constexpr float kCtrlGamMax = 2.0f;
static constexpr float kCtrlS0Eps  = 1e-8f;

// Exact 3D Hyperbolic Poincare Ball B^3_{c_h} v2 physical constants (`type 13: poincare_h3`):
//   c_h     = kCtrlPoincareCMax * sigmoid(kap[h]) in (0, 0.25), kap_init = 0.0f => c_0 = 0.125f
//   x_tilde = x / (1 + kCtrlPoincareDamp * c * ||x||^2)  [0 SFU, c*||x_tilde||^2 < 0.7091]
//   v       = B * rsqrt(1 + kCtrlPoincareInvR2 * c * ||B||^2)  [1 rsqrt, sc(0)==1.0, c*||v||^2 < 0.36]
//   Positively invariant trapping ball: c*||x||^2 < 0.9178, c2 > 0.2909, den > 0.2448 (1/den < 4.09x) FOREVER!
static constexpr float kCtrlPoincareCMax      = 0.25f;
static constexpr float kCtrlPoincareDamp      = 0.15f;
static constexpr float kCtrlPoincareRStep     = 0.60f;
static constexpr float kCtrlPoincareInvR2     = 25.0f / 9.0f;
static constexpr float kCtrlPoincareHalfInvR2 = 25.0f / 18.0f;
static constexpr int   kCtrlWCycleKm          = 4;  // Open Macro-Poincare W-Cycle ticks (K_m1=2 + K_m2=2)

// Canonical game / policy / symmetry IDs (bit-identical to MGD1 / MGV4 / spinor_ir.h)
enum CtrlGameId : uint32_t {
  kGameTTT   = 0u,
  kGameHex9  = 1u,
  kGameGo9   = 2u,
  kGameChess = 3u,
  kGameHex11 = 4u,
};

enum CtrlSymMode : int {
  kSymD4              = 0,  // Square D4: L*(L+1)/2 bins (3->6, 9->45)
  kSymHexC2           = 1,  // Hex 180-deg C2: ((2L-1)^2 + 1)/2 bins (9->145, 11->221)
  kSymSignedRowAbsCol = 2,  // Chess H-sym: (2R-1)*C bins (8->120)
};

enum CtrlPolicyMode : uint32_t {
  kPolicyPerSite     = 0u,
  kPolicyPerSitePass = 1u,
  kPolicyBilinear    = 2u,
};

enum CtrlArchType : uint32_t {
  kCtrlWtRelVit      = 0u,  // L=1, K=8, 1x1 stem, Pre-RMSNorm MHA+2D-RelPos + SwiGLU
  kCtrlUntiedRelVit  = 1u,  // L=K,      1x1 stem, Pre-RMSNorm MHA+2D-RelPos + SwiGLU
  kCtrlResNetSE      = 2u,  // L=K,      3x3 stem, Pre-RMSNorm Conv3x3+GlobalPool-SE + SwiGLU
  kCtrlWtResNetSE    = 3u,  // L=1, K=8, 3x3 stem, Pre-RMSNorm Conv3x3+GlobalPool-SE + SwiGLU
  kCtrlLlgRelVit     = 4u,  // L=1, K=8, 1x1 stem, S^2 PSL(2,C) LLG(MHA+2D-RelPos) + LLG(SwiGLU+Tether)
  kCtrlLlgResNetSE   = 5u,  // L=1, K=8, 3x3 stem, S^2 PSL(2,C) LLG(Conv3x3+SE)    + LLG(SwiGLU+Tether)
  kCtrlSpinorMax     = 6u,  // L=1, K=8, 1x1 stem, S^2 PSL(2,C) LLG(5x5 DW+PW + Bottleneck RelPos MHA + SE) + LLG(SwiGLU+Tether)
  kCtrlHybridConvVit = 7u,  // L=1, K=8, 1x1 stem, Exact Euclidean Pre-RMSNorm+LayerScale twin of spinor_max!
  kCtrlWeylSpinorMax  = 8u,   // L=1, K=8, 1x1 stem, SL(2,C) Celestial Light-Cone N^+ = R^+ x S^2 (48/48 DoF!) Hybrid
  kCtrlS7SpinorMax    = 9u,   // L=1, K=8, 1x1 stem, S^7 Octonionic-Cayley + SO^+(8,1) Mobius Hybrid (D%8==0!)
  kCtrlFloquetS2Spinor = 10u, // L=1, K=8, 1x1 stem, Compact (S^2)^{D/3} LLG + Unit-RMS elem scale + Signed [K,D] Floquet + Signed c_om (0 RMSNorm!)
  kCtrlCayleyResSpinor = 11u, // L=1, K=8, 1x1 stem, Non-Abelian SO(3) Cayley-Precession Residual Stream (strict superset of hybrid_conv_vit!)
  kCtrlMobiusS2        = 12u, // L=1, K=8, 1x1 stem, Pure Hyperbolic SO^+(3,1) Mobius Boost (om=0, gam=1) + Diag Tether + Signed [K,D] Floquet (0 RMSNorm!)
  kCtrlPoincareH3      = 13u, // L=1, K=8, 1x1 stem, Exact 3D Hyperbolic Poincare Ball B^3_{c_h} SO^+(3,1) Gyrovector Spinor (0 RMSNorm, 0 Rot3, 0 Tether!)
  kCtrlPoincareWCycle  = 14u, // L=1, K=8 (4+4) + Open Macro-Poincare W-Cycle K_m=4 (2+2) with Exact Symmetry Orbits & Unburied Front Readouts!
  kCtrlPoincareWCycleL2 = 15u,// Layer-2 Crystallized Poincare W-Cycle: RG Shared QKV+O + Diag Adapter g_mqkv[3*Da] + 0-Param Orthonormal DW5 Stencils W_st[D,K_st]!
};

inline const char* CtrlArchName(uint32_t ctrl_type) noexcept {
  switch (ctrl_type) {
    case kCtrlWtRelVit:        return "wt_relvit";
    case kCtrlUntiedRelVit:    return "untied_relvit";
    case kCtrlResNetSE:        return "resnet_se";
    case kCtrlWtResNetSE:      return "wt_resnet_se";
    case kCtrlLlgRelVit:       return "llg_relvit";
    case kCtrlLlgResNetSE:     return "llg_resnet_se";
    case kCtrlSpinorMax:       return "spinor_max";
    case kCtrlHybridConvVit:   return "hybrid_conv_vit";
    case kCtrlWeylSpinorMax:   return "weyl_spinor_max";
    case kCtrlS7SpinorMax:     return "s7_spinor_max";
    case kCtrlFloquetS2Spinor: return "floquet_s2_spinor";
    case kCtrlCayleyResSpinor: return "cayley_res_spinor";
    case kCtrlMobiusS2:        return "mobius_s2";
    case kCtrlPoincareH3:      return "poincare_h3";
    case kCtrlPoincareWCycle:  return "poincare_wcycle";
    case kCtrlPoincareWCycleL2:return "poincare_wcycle_l2";
    default:                   return "unknown";
  }
}

inline uint32_t ParseCtrlArchType(const std::string& name) {
  if (name == "wt_relvit")         return kCtrlWtRelVit;
  if (name == "untied_relvit")     return kCtrlUntiedRelVit;
  if (name == "resnet_se")         return kCtrlResNetSE;
  if (name == "wt_resnet_se")      return kCtrlWtResNetSE;
  if (name == "llg_relvit")        return kCtrlLlgRelVit;
  if (name == "llg_resnet_se")     return kCtrlLlgResNetSE;
  if (name == "spinor_max")        return kCtrlSpinorMax;
  if (name == "hybrid_conv_vit")   return kCtrlHybridConvVit;
  if (name == "weyl_spinor_max")   return kCtrlWeylSpinorMax;
  if (name == "s7_spinor_max")     return kCtrlS7SpinorMax;
  if (name == "floquet_s2_spinor") return kCtrlFloquetS2Spinor;
  if (name == "cayley_res_spinor") return kCtrlCayleyResSpinor;
  if (name == "mobius_s2")         return kCtrlMobiusS2;
  if (name == "poincare_h3")       return kCtrlPoincareH3;
  if (name == "poincare_wcycle")   return kCtrlPoincareWCycle;
  if (name == "poincare_wcycle_l2")return kCtrlPoincareWCycleL2;
  throw std::runtime_error("Unknown --ctrl arch: " + name);
}

inline bool CtrlIsWeyl(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlWeylSpinorMax;
}
inline bool CtrlIsS7(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlS7SpinorMax;
}
inline bool CtrlIsFloquetS2(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlFloquetS2Spinor;
}
inline bool CtrlIsCayleyRes(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlCayleyResSpinor;
}
inline bool CtrlIsMobiusS2(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlMobiusS2;
}
inline bool CtrlIsPoincareH3(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlPoincareH3;
}
inline bool CtrlIsPoincareWCycle(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlPoincareWCycle;
}
inline bool CtrlIsPoincareWCycleL2(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlPoincareWCycleL2;
}
inline bool CtrlHasMacroWCycle(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlPoincareWCycle || ctrl_type == kCtrlPoincareWCycleL2;
}
inline bool CtrlHasSharedMacroQkv(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlPoincareWCycleL2;
}
inline bool CtrlHasDw5Stencil(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlPoincareWCycleL2;
}
inline bool CtrlUsesPoincareBall(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlPoincareH3 || ctrl_type == kCtrlPoincareWCycle ||
         ctrl_type == kCtrlPoincareWCycleL2;
}
inline bool CtrlIsLlg(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlLlgRelVit || ctrl_type == kCtrlLlgResNetSE ||
         ctrl_type == kCtrlSpinorMax || ctrl_type == kCtrlWeylSpinorMax ||
         ctrl_type == kCtrlS7SpinorMax || ctrl_type == kCtrlFloquetS2Spinor ||
         ctrl_type == kCtrlMobiusS2 || ctrl_type == kCtrlPoincareH3 ||
         ctrl_type == kCtrlPoincareWCycle || ctrl_type == kCtrlPoincareWCycleL2;
}
inline bool CtrlIsHybrid(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlSpinorMax || ctrl_type == kCtrlHybridConvVit ||
         ctrl_type == kCtrlWeylSpinorMax || ctrl_type == kCtrlS7SpinorMax ||
         ctrl_type == kCtrlFloquetS2Spinor || ctrl_type == kCtrlCayleyResSpinor ||
         ctrl_type == kCtrlMobiusS2 || ctrl_type == kCtrlPoincareH3 ||
         ctrl_type == kCtrlPoincareWCycle || ctrl_type == kCtrlPoincareWCycleL2;
}
inline bool CtrlHasRelAttn(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlWtRelVit || ctrl_type == kCtrlUntiedRelVit ||
         ctrl_type == kCtrlLlgRelVit || CtrlIsHybrid(ctrl_type);
}
inline bool CtrlHasDenseConv3x3(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlResNetSE || ctrl_type == kCtrlWtResNetSE || ctrl_type == kCtrlLlgResNetSE;
}
inline bool CtrlHasDw5Conv(uint32_t ctrl_type) noexcept {
  return CtrlIsHybrid(ctrl_type);
}
inline bool CtrlHasSE(uint32_t ctrl_type) noexcept {
  return CtrlHasDenseConv3x3(ctrl_type) || CtrlIsHybrid(ctrl_type);
}
// Legacy aliases preserved for backwards compatibility with existing callers
inline bool CtrlIsRelVit(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlWtRelVit || ctrl_type == kCtrlUntiedRelVit || ctrl_type == kCtrlLlgRelVit;
}
inline bool CtrlIsResNetSE(uint32_t ctrl_type) noexcept {
  return CtrlHasDenseConv3x3(ctrl_type);
}
inline bool CtrlIsWeightTied(uint32_t ctrl_type) noexcept {
  return ctrl_type == kCtrlWtRelVit || ctrl_type == kCtrlWtResNetSE ||
         ctrl_type == kCtrlLlgRelVit || ctrl_type == kCtrlLlgResNetSE ||
         CtrlIsHybrid(ctrl_type);
}

// -----------------------------------------------------------------------------
// Exact Relative Position Mapping (bit-identical to SpinorRelBin / mg_rel_bin)
// -----------------------------------------------------------------------------
inline int CtrlRelBin(int sym_mode, int R, int C, int ri, int ci, int rj, int cj) noexcept {
  const int dr = ri - rj;
  const int dc = ci - cj;
  if (sym_mode == kSymD4) {
    const int adr = (dr < 0) ? -dr : dr;
    const int adc = (dc < 0) ? -dc : dc;
    const int a = (adr < adc) ? adr : adc;
    const int b = (adr < adc) ? adc : adr;
    return ((a * (2 * R - 1 - a)) >> 1) + b;
  } else if (sym_mode == kSymHexC2) {
    int sdr = dr, sdc = dc;
    if (sdr < 0 || (sdr == 0 && sdc < 0)) {
      sdr = -sdr;
      sdc = -sdc;
    }
    if (sdr == 0) return sdc;
    return C + (sdr - 1) * (2 * C - 1) + (sdc + C - 1);
  } else {
    const int adc = (dc < 0) ? -dc : dc;
    return (dr + (R - 1)) * C + adc;
  }
}

inline std::vector<uint16_t> CtrlBuildRelBinLut(int sym_mode, int R, int C) {
  const int N = R * C;
  std::vector<uint16_t> lut(static_cast<size_t>(N) * static_cast<size_t>(N));
  for (int i = 0; i < N; ++i) {
    const int ri = i / C, ci = i % C;
    for (int j = 0; j < N; ++j) {
      const int rj = j / C, cj = j % C;
      lut[static_cast<size_t>(i) * N + j] = static_cast<uint16_t>(
          CtrlRelBin(sym_mode, R, C, ri, ci, rj, cj));
    }
  }
  return lut;
}

// -----------------------------------------------------------------------------
// Board-Size-Agnostic 2D Metric Distance LUT for Pure 2D Loxo-Rel Attention
//   - Hex (kSymHexC2): exact 6-neighbor lattice metric d = sqrt(dr^2 + dc^2 + dr*dc)
//     (all 6 neighbors d = 1, all 6 two-bridges d = sqrt(3), exact C2 & transpose invariance!)
//   - Square / Chess (kSymD4, kSymSignedRowAbsCol): exact Euclidean d = sqrt(dr^2 + dc^2)
// -----------------------------------------------------------------------------
inline float CtrlDist2D(int sym_mode, int ri, int ci, int rj, int cj) noexcept {
  const int dr = ri - rj;
  const int dc = ci - cj;
  if (dr == 0 && dc == 0) return 0.0f;
  if (sym_mode == kSymHexC2) {
    return std::sqrt(float(dr * dr + dc * dc + dr * dc));
  }
  return std::sqrt(float(dr * dr + dc * dc));
}

inline std::vector<float> CtrlBuildDistLut(int sym_mode, int R, int C) {
  const int N = R * C;
  std::vector<float> lut(static_cast<size_t>(N) * static_cast<size_t>(N), 0.0f);
  for (int i = 0; i < N; ++i) {
    const int ri = i / C, ci = i % C;
    for (int j = 0; j < N; ++j) {
      const int rj = j / C, cj = j % C;
      lut[static_cast<size_t>(i) * N + j] = CtrlDist2D(sym_mode, ri, ci, rj, cj);
    }
  }
  return lut;
}

// -----------------------------------------------------------------------------
// Exact Symmetry-Preserving Coarse Macro Grid & Directed Pair Orbits (`type 14: poincare_wcycle`)
//   - 8x8  (Chess):           G=4, M=16 (2x2 blocks, cnt=4),  256 unconstrained pairs (Per-Head INT8)
//   - 9x9  (Go9 D4):          G=3, M=9  (3x3 blocks, cnt=9),  15 exact directed D4 orbits (FP16)
//   - 9x9  (Hex9 C2):         G=3, M=9  (3x3 blocks, cnt=9),  41 exact directed C2 orbits (FP16)
//   - 11x11 (Hex11 C2):       G=3, M=9  ([0..3],[4..6],[7..10] C2-exact bands), 41 exact C2 orbits (FP16)
// -----------------------------------------------------------------------------
struct CtrlMacroGrid {
  int G = 3;
  int M = 9;
  int mac_bins = 15;
  bool e_mac_is_int8 = false;
  std::vector<uint8_t>  reg_of;      // [N] fine square -> macro region m in [0, M)
  std::vector<uint8_t>  reg_cnt;     // [M] fine square count per macro region
  std::vector<float>    reg_inv_cnt; // [M] 1.0f / float(reg_cnt[m])
  std::vector<uint16_t> mac_orb_idx; // [M * M] directed pair (m, m') -> orbit in [0, mac_bins)
};

inline CtrlMacroGrid CtrlBuildMacroGrid(int R, int C, int sym_mode) {
  CtrlMacroGrid mg;
  const int N = R * C;
  mg.reg_of.assign(static_cast<size_t>(N), 0u);
  if (R == 8 && C == 8) {
    mg.G = 4;
    mg.M = 16;
    for (int r = 0; r < 8; ++r) {
      for (int c = 0; c < 8; ++c) {
        mg.reg_of[static_cast<size_t>(r * 8 + c)] = static_cast<uint8_t>((r / 2) * 4 + (c / 2));
      }
    }
  } else if (R == 9 && C == 9) {
    mg.G = 3;
    mg.M = 9;
    for (int r = 0; r < 9; ++r) {
      for (int c = 0; c < 9; ++c) {
        mg.reg_of[static_cast<size_t>(r * 9 + c)] = static_cast<uint8_t>((r / 3) * 3 + (c / 3));
      }
    }
  } else if (R == 11 && C == 11) {
    mg.G = 3;
    mg.M = 9;
    auto band11 = [](int i) noexcept { return (i < 4) ? 0 : ((i < 7) ? 1 : 2); };
    for (int r = 0; r < 11; ++r) {
      for (int c = 0; c < 11; ++c) {
        mg.reg_of[static_cast<size_t>(r * 11 + c)] = static_cast<uint8_t>(band11(r) * 3 + band11(c));
      }
    }
  } else if (R == 3 && C == 3) {
    mg.G = 3;
    mg.M = 9;
    for (int i = 0; i < 9; ++i) mg.reg_of[static_cast<size_t>(i)] = static_cast<uint8_t>(i);
  } else {
    throw std::runtime_error("CtrlBuildMacroGrid: unsupported board geometry " +
                             std::to_string(R) + "x" + std::to_string(C));
  }

  mg.reg_cnt.assign(static_cast<size_t>(mg.M), 0u);
  for (int n = 0; n < N; ++n) ++mg.reg_cnt[static_cast<size_t>(mg.reg_of[static_cast<size_t>(n)])];
  mg.reg_inv_cnt.resize(static_cast<size_t>(mg.M));
  for (int m = 0; m < mg.M; ++m) {
    mg.reg_inv_cnt[static_cast<size_t>(m)] = 1.0f / float(std::max(1, int(mg.reg_cnt[static_cast<size_t>(m)])));
  }

  mg.mac_orb_idx.assign(static_cast<size_t>(mg.M * mg.M), 0u);
  if (mg.M == 16) {
    // Chess 4x4: full unconstrained 256 directed pairs (Per-Head INT8!)
    mg.mac_bins = 256;
    mg.e_mac_is_int8 = true;
    for (int i = 0; i < 256; ++i) mg.mac_orb_idx[static_cast<size_t>(i)] = static_cast<uint16_t>(i);
  } else if (sym_mode == kSymD4) {
    // Go9/TTT 3x3: exact 15 directed D4 pair orbits (FP16!)
    auto map_d4 = [](int s, int m) noexcept -> int {
      const int r = m / 3, c = m % 3;
      int nr = r, nc = c;
      switch (s) {
        case 0: nr = r;     nc = c;     break;
        case 1: nr = c;     nc = 2 - r; break;
        case 2: nr = 2 - r; nc = 2 - c; break;
        case 3: nr = 2 - c; nc = r;     break;
        case 4: nr = r;     nc = 2 - c; break;
        case 5: nr = 2 - r; nc = c;     break;
        case 6: nr = c;     nc = r;     break;
        case 7: nr = 2 - c; nc = 2 - r; break;
        default: break;
      }
      return nr * 3 + nc;
    };
    int canon[81]{};
    std::vector<int> uniq;
    uniq.reserve(16);
    for (int m = 0; m < 9; ++m) {
      for (int mp = 0; mp < 9; ++mp) {
        int best = 999;
        for (int s = 0; s < 8; ++s) {
          const int k = map_d4(s, m) * 9 + map_d4(s, mp);
          if (k < best) best = k;
        }
        canon[m * 9 + mp] = best;
        uniq.push_back(best);
      }
    }
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    mg.mac_bins = int(uniq.size());  // exact 15!
    mg.e_mac_is_int8 = false;
    for (int idx = 0; idx < 81; ++idx) {
      const auto it = std::lower_bound(uniq.begin(), uniq.end(), canon[idx]);
      mg.mac_orb_idx[static_cast<size_t>(idx)] = static_cast<uint16_t>(it - uniq.begin());
    }
  } else {
    // Hex9 / Hex11 3x3: exact 41 directed C2 (rot180: m <-> 8-m) pair orbits (FP16!)
    int canon[81]{};
    std::vector<int> uniq;
    uniq.reserve(48);
    for (int m = 0; m < 9; ++m) {
      for (int mp = 0; mp < 9; ++mp) {
        const int a = m * 9 + mp;
        const int b = (8 - m) * 9 + (8 - mp);
        const int best = (a < b) ? a : b;
        canon[a] = best;
        uniq.push_back(best);
      }
    }
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    mg.mac_bins = int(uniq.size());  // exact 41!
    mg.e_mac_is_int8 = false;
    for (int idx = 0; idx < 81; ++idx) {
      const auto it = std::lower_bound(uniq.begin(), uniq.end(), canon[idx]);
      mg.mac_orb_idx[static_cast<size_t>(idx)] = static_cast<uint16_t>(it - uniq.begin());
    }
  }
  return mg;
}

// -----------------------------------------------------------------------------
// 0-Parameter Orthonormal Analytical 5x5 DW5 Stencil Bank (`type 15: poincare_wcycle_l2`)
//   Exact Mars-style Layer-1 SVD-peeled subspaces (`layer1_svd_xray`, 91.7%-99.5% R^2):
//     - Go9 / TTT (K_st = 9,  99.5% R^2): 6 exact D4 rings + 3 C2-even quadrupoles
//     - Hex9 / 11 (K_st = 10, 92.9% R^2): Center + 3 even d=1 axes + 3 odd d=1 dipoles + 3 even 2-bridges
//     - Chess     (K_st = 11, 91.7% R^2): Center + RookCross(r=1,2) + BishopX(r=sqrt2,2sqrt2) + KnightL + 5 ortho PawnRankAsym
//   Tap index = (dy + 2) * 5 + (dx + 2), dy,dx in {-2..+2}. Two-pass FP64 MGS => B_st @ B_st^T == I_{K_st}!
// -----------------------------------------------------------------------------
struct CtrlDw5StencilBasis {
  int K_st = 0;                // 9 (Go9/TTT), 10 (Hex9/Hex11), 11 (Chess)
  std::vector<float> B_st;     // [K_st * 25] row-major orthonormal basis
};

inline int CtrlDw5StencilK(uint32_t game_id) {
  if (game_id == kGameGo9 || game_id == kGameTTT)   return 9;
  if (game_id == kGameHex9 || game_id == kGameHex11) return 10;
  if (game_id == kGameChess)                         return 11;
  throw std::runtime_error("CtrlDw5StencilK: unsupported game_id " + std::to_string(game_id));
}

inline CtrlDw5StencilBasis CtrlBuildDw5StencilBasis(uint32_t game_id) {
  std::vector<std::vector<double>> raw;
  auto push_mask = [&](auto fn) {
    std::vector<double> v(25, 0.0);
    for (int dy = -2; dy <= 2; ++dy) {
      for (int dx = -2; dx <= 2; ++dx) {
        v[static_cast<size_t>((dy + 2) * 5 + (dx + 2))] = fn(dy, dx);
      }
    }
    raw.push_back(std::move(v));
  };
  auto push_sq_ring = [&](int d2) {
    push_mask([d2](int dy, int dx) { return (dy * dy + dx * dx == d2) ? 1.0 : 0.0; });
  };

  if (game_id == kGameGo9 || game_id == kGameTTT) {
    // 6 exact D4 rings (b0..b5) + 3 C2-even quadrupoles (b6..b8) -> exact 9 orthonormal dims!
    push_sq_ring(0);
    push_sq_ring(1);
    push_sq_ring(2);
    push_sq_ring(4);
    push_sq_ring(5);
    push_sq_ring(8);
    push_mask([](int dy, int dx) { return (dy * dy + dx * dx == 1) ? double(dy * dy - dx * dx) : 0.0; });
    push_mask([](int dy, int dx) { return (dy * dy + dx * dx == 2) ? double(dy * dx) : 0.0; });
    push_mask([](int dy, int dx) { return (dy * dy + dx * dx == 4) ? double(dy * dy - dx * dx) : 0.0; });
  } else if (game_id == kGameHex9 || game_id == kGameHex11) {
    // Center (b0) + 3 even d=1 Hex axes (b1..b3) + 3 odd d=1 Hex dipoles (b4..b6) + 3 even 2-bridges (b7..b9) -> exact 10 dims!
    push_sq_ring(0);
    push_mask([](int dy, int dx) { return (dx == 0 && std::abs(dy) == 1) ? 1.0 : 0.0; });
    push_mask([](int dy, int dx) { return (dy == 0 && std::abs(dx) == 1) ? 1.0 : 0.0; });
    push_mask([](int dy, int dx) { return (dy * dx == -1) ? 1.0 : 0.0; });
    push_mask([](int dy, int dx) { return (dx == 0 && std::abs(dy) == 1) ? double(dy) : 0.0; });
    push_mask([](int dy, int dx) { return (dy == 0 && std::abs(dx) == 1) ? double(dx) : 0.0; });
    push_mask([](int dy, int dx) { return (dy * dx == -1) ? double(dy) : 0.0; });
    push_mask([](int dy, int dx) { return (dy == dx && std::abs(dy) == 1) ? 1.0 : 0.0; });
    push_mask([](int dy, int dx) { return ((dy == -2 && dx == 1) || (dy == 2 && dx == -1)) ? 1.0 : 0.0; });
    push_mask([](int dy, int dx) { return ((dy == -1 && dx == 2) || (dy == 1 && dx == -2)) ? 1.0 : 0.0; });
  } else if (game_id == kGameChess) {
    // Center + RookCross(r=1,2) + BishopX(r=sqrt2,2sqrt2) + KnightL + 6 PawnRankAsym -> 11 exact orthonormal dims!
    push_sq_ring(0);
    push_sq_ring(1);
    push_sq_ring(4);
    push_sq_ring(2);
    push_sq_ring(8);
    push_sq_ring(5);
    push_mask([](int dy, int dx) { return (dy == 1 && dx == 0) ? 1.0 : 0.0; });
    push_mask([](int dy, int dx) { return (dy == -1 && dx == 0) ? 1.0 : 0.0; });
    push_mask([](int dy, int dx) { return (dy == 1 && std::abs(dx) == 1) ? 1.0 : 0.0; });
    push_mask([](int dy, int dx) { return (dy == -1 && std::abs(dx) == 1) ? 1.0 : 0.0; });
    push_mask([](int dy, int dx) { return (dy == 2 && dx == 0) ? 1.0 : 0.0; });
    push_mask([](int dy, int dx) { return (dy == -2 && dx == 0) ? 1.0 : 0.0; });
  } else {
    throw std::runtime_error("CtrlBuildDw5StencilBasis: unsupported game_id " + std::to_string(game_id));
  }

  // Two-pass Modified Gram-Schmidt in FP64 -> exact orthonormal basis [K_st, 25]
  std::vector<std::vector<double>> Q;
  Q.reserve(raw.size());
  for (auto v : raw) {
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& q : Q) {
        double dot = 0.0;
        for (int t = 0; t < 25; ++t) dot += v[static_cast<size_t>(t)] * q[static_cast<size_t>(t)];
        for (int t = 0; t < 25; ++t) v[static_cast<size_t>(t)] -= dot * q[static_cast<size_t>(t)];
      }
    }
    double n2 = 0.0;
    for (int t = 0; t < 25; ++t) n2 += v[static_cast<size_t>(t)] * v[static_cast<size_t>(t)];
    if (n2 > 1e-16) {
      const double inv = 1.0 / std::sqrt(n2);
      for (int t = 0; t < 25; ++t) v[static_cast<size_t>(t)] *= inv;
      Q.push_back(std::move(v));
    }
  }

  CtrlDw5StencilBasis sb;
  sb.K_st = int(Q.size());
  if (sb.K_st != CtrlDw5StencilK(game_id)) {
    throw std::runtime_error("CtrlBuildDw5StencilBasis: orthonormal rank mismatch");
  }
  sb.B_st.resize(static_cast<size_t>(sb.K_st) * 25u, 0.0f);
  for (int s = 0; s < sb.K_st; ++s) {
    for (int t = 0; t < 25; ++t) {
      sb.B_st[static_cast<size_t>(s * 25 + t)] = static_cast<float>(Q[static_cast<size_t>(s)][static_cast<size_t>(t)]);
    }
  }
  return sb;
}

// -----------------------------------------------------------------------------
// Exact IEEE-754 Binary16 (FP16) Round-to-Nearest-Even (bit-identical to spinor_ir.h)
// -----------------------------------------------------------------------------
inline uint16_t CtrlFloatToFp16Bits(float x) noexcept {
  uint32_t f = 0;
  std::memcpy(&f, &x, sizeof(f));
  const uint32_t sign = (f >> 16) & 0x8000u;
  const uint32_t exp  = (f >> 23) & 0xFFu;
  const uint32_t mant = f & 0x7FFFFFu;

  if (exp == 0xFFu) {
    return (mant == 0) ? static_cast<uint16_t>(sign | 0x7BFFu)
                       : static_cast<uint16_t>(sign | 0x7E00u);
  }
  int exp16 = int(exp) - 127 + 15;
  if (exp16 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  if (exp16 <= 0) {
    if (exp16 < -10) return static_cast<uint16_t>(sign);
    const uint32_t sig = mant | 0x800000u;
    const int shift = 14 - exp16;
    uint32_t h_mant = sig >> shift;
    const uint32_t rem_mask = (1u << shift) - 1u;
    const uint32_t rem = sig & rem_mask;
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h_mant & 1u))) ++h_mant;
    return static_cast<uint16_t>(sign | h_mant);
  }
  uint32_t h_mant = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
    ++h_mant;
    if (h_mant == 0x400u) {
      h_mant = 0;
      ++exp16;
      if (exp16 >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    }
  }
  return static_cast<uint16_t>(sign | (uint32_t(exp16) << 10) | h_mant);
}

inline float CtrlFp16BitsToFloat(uint16_t h) noexcept {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t exp  = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  uint32_t f = 0;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      float v = std::ldexp(float(mant), -24);
      return (sign != 0) ? -v : v;
    }
  } else if (exp == 31) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

inline float CtrlRoundToFp16(float x) noexcept {
  return CtrlFp16BitsToFloat(CtrlFloatToFp16Bits(x));
}

// -----------------------------------------------------------------------------
// Quantization Span & MP-2S Matrix Descriptor (bit-identical to MgGpuQuantSpan!)
// -----------------------------------------------------------------------------
struct CtrlQuantSpan {
  int offset = 0;
  int rows   = 0;
  int cols   = 0;
  int kind   = 0;  // 0=Per-Row INT8+FP16scale, 1=Per-Span INT8+FP16scale, 2=Exact FP16
};

struct CtrlMatSpan {
  std::string name;
  int offset = 0;
  int rows   = 0;
  int cols   = 0;
};

// -----------------------------------------------------------------------------
// Game Geometry Descriptor (matches MgGameSpec / SpinorGameSpec bit-for-bit)
// -----------------------------------------------------------------------------
struct CtrlGameSpec {
  uint32_t game_id       = kGameGo9;
  std::string name       = "go9";
  int R                  = 9;
  int C                  = 9;
  int N                  = 81;
  int Rm                 = 3;
  int Cm                 = 3;
  int C_in               = 4;
  int sym_mode           = kSymD4;
  int macro_sym_mode     = kSymD4;
  int rel_bins           = 45;
  int macro_rel_bins     = 0;
  uint32_t policy_mode   = kPolicyPerSitePass;
  int pol_rank           = 8;
  int n_actions          = 82;
  int n_promo            = 0;
  int aug_fold           = 8;
  float margin_scale     = 1.0f;

  int HasPass() const noexcept { return (policy_mode == kPolicyPerSitePass) ? 1 : 0; }
  bool IsBilinear() const noexcept { return policy_mode == kPolicyBilinear; }
};

inline CtrlGameSpec MakeCtrlGameSpec(uint32_t gid) {
  CtrlGameSpec g;
  g.game_id = gid;
  if (gid == kGameTTT) {
    g.name = "ttt"; g.R = 3; g.C = 3; g.N = 9; g.Rm = 1; g.Cm = 1; g.C_in = 3;
    g.sym_mode = kSymD4; g.macro_sym_mode = kSymD4; g.rel_bins = 6;
    g.policy_mode = kPolicyPerSite; g.pol_rank = 8; g.n_actions = 9; g.n_promo = 0; g.aug_fold = 8;
  } else if (gid == kGameHex9) {
    g.name = "hex9"; g.R = 9; g.C = 9; g.N = 81; g.Rm = 3; g.Cm = 3; g.C_in = 3;
    g.sym_mode = kSymHexC2; g.macro_sym_mode = kSymHexC2; g.rel_bins = 145;
    g.policy_mode = kPolicyPerSite; g.pol_rank = 8; g.n_actions = 81; g.n_promo = 0; g.aug_fold = 2;
  } else if (gid == kGameGo9) {
    g.name = "go9"; g.R = 9; g.C = 9; g.N = 81; g.Rm = 3; g.Cm = 3; g.C_in = 4;
    g.sym_mode = kSymD4; g.macro_sym_mode = kSymD4; g.rel_bins = 45;
    g.policy_mode = kPolicyPerSitePass; g.pol_rank = 8; g.n_actions = 82; g.n_promo = 0; g.aug_fold = 8;
  } else if (gid == kGameChess) {
    g.name = "chess"; g.R = 8; g.C = 8; g.N = 64; g.Rm = 4; g.Cm = 4; g.C_in = 18;
    g.sym_mode = kSymSignedRowAbsCol; g.macro_sym_mode = kSymSignedRowAbsCol; g.rel_bins = 120;
    g.policy_mode = kPolicyBilinear; g.pol_rank = 16; g.n_actions = 4096; g.n_promo = 4; g.aug_fold = 1;
  } else if (gid == kGameHex11) {
    g.name = "hex11"; g.R = 11; g.C = 11; g.N = 121; g.Rm = 3; g.Cm = 3; g.C_in = 3;
    g.sym_mode = kSymHexC2; g.macro_sym_mode = kSymHexC2; g.rel_bins = 221;
    g.policy_mode = kPolicyPerSite; g.pol_rank = 8; g.n_actions = 121; g.n_promo = 0; g.aug_fold = 2;
  } else {
    throw std::runtime_error("Unknown game_id: " + std::to_string(gid));
  }
  return g;
}

inline CtrlDw5StencilBasis CtrlBuildDw5StencilBasis(const CtrlGameSpec& g) {
  return CtrlBuildDw5StencilBasis(g.game_id);
}

// -----------------------------------------------------------------------------
// Per-Block Flat Parameter Offsets
// -----------------------------------------------------------------------------
struct CtrlBlockOffsets {
  int off_g_a    = -1;  // [D]              FP16 Pre-RMSNorm gain (Euclidean 0,1,2,3,7; -1 for LLG 4,5,6!)
  // Hybrid 5x5 Depthwise-Separable Local Exchange + DM (ctrl_type 6..15; type 15 uses W_st[D, K_st]!)
  int off_w_dw5  = -1;  // [D, 25]          Per-Row INT8 zero-padded 5x5 depthwise conv (types 6..14; -1 for type 15!)
  int off_w_st   = -1;  // [D, dw5_st_k]    Per-Row INT8 orthonormal stencil coeffs (type 15 ONLY; -1 for types 0..14!)
  int off_w_pw   = -1;  // [D, D]           Per-Row INT8 pointwise channel mixing
  // RelPos MHA spatial mixer (ctrl_type 0, 1, 4 full D_attn=D; ctrl_type 6, 7 bottleneck D_attn=H*d_h_attn)
  int off_w_qkv  = -1;  // [3*D_attn, D]    Per-Row INT8 (W_q, W_k, W_v stacked by row)
  int off_e_rel  = -1;  // [H, rel_bins]    Per-Row INT8 (when !use_loxo_rel; -1 when use_loxo_rel)
  int off_loxo_a = -1;  // [H]              FP16 raw_a -> eta_h = softplus(raw_a) (when use_loxo_rel)
  int off_loxo_b = -1;  // [H]              FP16 raw_b -> delta_h = softplus(raw_b) (when use_loxo_rel)
  int off_w_o    = -1;  // [D, D_attn]      Per-Row INT8
  // Dense 3x3 Conv spatial mixer (ctrl_type 2, 3, 5)
  int off_w_conv = -1;  // [D, 9*D]         Per-Row INT8, col=(ky*3+kx)*D + d_in
  // GlobalPool-SE (ctrl_type 2, 3, 5, 6, 7)
  int off_w_se1  = -1;  // [se_r, 2*D]      Per-Row INT8
  int off_b_se1  = -1;  // [se_r]           FP16
  int off_w_se2  = -1;  // [2*D, se_r]      Per-Row INT8 (gamma_se[D], beta_se[D])
  int off_b_se2  = -1;  // [2*D]            FP16
  // Shared SwiGLU FFN (ALL 10 controls!)
  int off_g_m    = -1;  // [D]              FP16 Pre-RMSNorm gain (Euclidean 0,1,2,3,7; -1 for LLG 4,5,6,8,9!)
  int off_w_gu   = -1;  // [2*d_ff, D]      Per-Row INT8 (W_gate, W_up stacked by row)
  int off_w_dn   = -1;  // [D, d_ff]        Per-Row INT8
  // LLG-only Reality Tether & External Zeeman Field (ctrl_type 4, 5, 6, 8, 9)
  int off_a_teth = -1;  // [H_spin, 9] FP16 for 4,5,6,8; [D] diagonal FP16 for 9 (s7_spinor_max)!
  int off_b_mix  = -1;  // [D]              FP16 constant external Zeeman field added to B_mix
};

// -----------------------------------------------------------------------------
// Complete Control Model Specification & Layout
// -----------------------------------------------------------------------------
struct CtrlSpec {
  CtrlGameSpec game;
  uint32_t ctrl_type   = kCtrlWtRelVit;
  int D                = 48;
  int H                = 6;    // >0 when HasRelAttn(), 0 for pure ResNet-SE
  int d_h_attn         = 0;    // 0 => D/H (full attn for 0,1,4); >0 => bottleneck head dim (6,7: D_attn=H*d_h_attn), packed in flags[15:8]!
  int d_ff             = 128;
  int L                = 1;    // unique blocks: 1 for wt_*, K for untied_*
  int K                = 8;    // forward ticks/layers executed
  int se_r             = 0;    // >0 for ResNet-SE, 0 for RelViT
  int val_head_mode    = 1;    // 0=tanh val+mar (Hex9), 1=WDL3A (Go9), 2=WDL3B (Chess)
  int val_hid          = 0;    // 0 for modes 0/1, 16 for mode 2
  int promo_mode       = 0;    // 0=global (or n_promo==0), 1=site-conditioned (from,to)
  bool stem_3x3        = false;
  bool prequantized    = false;
  bool opt_used_mp2s   = true;
  bool use_loxo_rel    = false;  // flags bit 3 (kCtrlFlagLoxoRel2D): board-size-agnostic 2D Loxo-Rel!

  // Stem offsets
  int off_w_in = 0;
  int off_b_in = 0;

  // L unique blocks
  std::vector<CtrlBlockOffsets> blocks;

  // Per-tick LayerScale ([K, D] each, FP16) + Final RMSNorm ([D], FP16) — Euclidean 0..3 only!
  int off_alpha_a = -1;
  int off_alpha_m = -1;
  int off_g_fin   = -1;

  // Per-tick Unchoked LLG Dynamics Schedules ([K, H_spin] each, FP16) — LLG 4, 5, 6, 8, 9, 10 (+ om_a/m on 11)!
  //   c_om   = softplus(om_raw) [4,5,6,8,9] OR unconstrained signed om_raw [10,11] (om==0 on 12)
  //   gam    = 2.0f * sigmoid(gam_raw)  (strictly in (0, 2.0), den >= 1/16!; gam==1.0f exact on 12)
  //   beta_r = sigmoid(rho_raw)         (Weyl type 8 ONLY: relativistic Doppler radius exponent!)
  //   flq    = unconstrained signed [K, D] per-tick Floquet field tensor (types 10 & 12 ONLY!)
  int off_om_a    = -1;
  int off_gam_a   = -1;
  int off_om_m    = -1;
  int off_gam_m   = -1;
  int off_rho_a   = -1;  // [K, H_spin] FP16 (ctrl_type 8 weyl_spinor_max only, else -1)
  int off_rho_m   = -1;  // [K, H_spin] FP16 (ctrl_type 8 weyl_spinor_max only, else -1)
  int off_flq_a   = -1;  // [K, D]      FP16 (ctrl_type 10, 12, 13 only, else -1)
  int off_flq_m   = -1;  // [K, D]      FP16 (ctrl_type 10, 12, 13 only, else -1)
  int off_kap     = -1;  // [H_spin]    FP16 (ctrl_type 13, 14: c_h = 0.25*sigmoid(kap[h]), else -1)
  int off_sa      = -1;  // [K]         FP16 (ctrl_type 13, 14: per-tick spatial input scalar gain, else -1)
  int off_sm      = -1;  // [K]         FP16 (ctrl_type 13, 14: per-tick MLP input scalar gain, else -1)

  // Open Macro-Poincare W-Cycle (`ctrl_type 14: poincare_wcycle` & `15: poincare_wcycle_l2`, else -1 / 0!)
  int dw5_st_k         = 0;     // 9 (Go9/TTT), 10 (Hex9/11), 11 (Chess) for type 15, else 0
  int K_m              = 0;     // 4 (K_m1=2 + K_m2=2) for types 14/15, else 0
  int macro_M          = 0;     // 9 (Go9/Hex9/Hex11) or 16 (Chess) for types 14/15, else 0
  int macro_bins       = 0;     // 15 (Go9 D4), 41 (Hex9/11 C2), 256 (Chess) for types 14/15, else 0
  bool macro_e_mac_int8 = false;// true for Chess 256 (Per-Head INT8), false for FP16 Go9/Hex orbits
  int off_w_mqkv       = -1;    // [3*Da, D]       Per-Row INT8 (type 14 ONLY; -1 for type 15 which shares blocks[0].off_w_qkv!)
  int off_g_mqkv       = -1;    // [3*Da]          FP16 diagonal Q/K/V macro adapter (type 15 ONLY, init 1.0f, wd=0; else -1!)
  int off_e_mac        = -1;    // [H, macro_bins] FP16 (Go9/Hex) OR Per-Row INT8 (Chess)
  int off_w_mo         = -1;    // [D, Da]         Per-Row INT8 (type 14 ONLY; -1 for type 15 which shares blocks[0].off_w_o!)
  int off_g_mac        = -1;    // [D]             FP16 (init 1.25f)
  int off_s_mac        = -1;    // [K_m]           FP16 (init 1.20 -> 0.85 geometric ramp)
  int off_flq_mac      = -1;    // [K_m, D]        FP16 (init 0.25f)
  int off_kap_mac      = -1;    // [H_spin]        FP16 (init 0.0f -> c_mac_0 = 0.125f)
  int off_flq_fb       = -1;    // [D]             FP16 (Prolong 1 top-down feedback gain, init 0.20f)
  int off_flq_r2       = -1;    // [D]             FP16 (Restrict 2 leg-2 drive gain, init 0.35f)
  int off_g_fin_mac    = -1;    // [D]             FP16 (Open Front-Macro value gain, init 1.0f)
  int off_g_pm         = -1;    // [D]             FP16 (Macro -> Policy broadcast gain, init 0.25f)

  // Readout offsets (BIT-IDENTICAL order to MgWarmSpinorSpecW2!)
  int off_readout_start = 0;
  int off_wpol = -1, off_upol = -1, off_vpol = -1, off_vgap = -1, off_bpol = -1;
  int off_wpass = -1, off_wpass_gap = -1, off_bpass = -1;
  int off_wfrom = -1, off_wto = -1, off_wbf = -1, off_wbt = -1;

  int off_wval = -1, off_bval = -1, off_wmar = -1, off_bmar = -1;
  int off_wvh = -1, off_bvh = -1, off_wwdl = -1, off_bwdl = -1;
  int off_wpromo = -1, off_bpromo = -1, off_wpromo_from = -1, off_wpromo_to = -1;

  int total_params = 0;

  bool IsWeyl() const noexcept { return CtrlIsWeyl(ctrl_type); }
  bool IsS7() const noexcept { return CtrlIsS7(ctrl_type); }
  bool IsFloquetS2() const noexcept { return CtrlIsFloquetS2(ctrl_type); }
  bool IsCayleyRes() const noexcept { return CtrlIsCayleyRes(ctrl_type); }
  bool IsMobiusS2() const noexcept { return CtrlIsMobiusS2(ctrl_type); }
  bool IsPoincareH3() const noexcept { return CtrlIsPoincareH3(ctrl_type); }
  bool IsPoincareWCycle() const noexcept { return CtrlIsPoincareWCycle(ctrl_type); }
  bool IsPoincareWCycleL2() const noexcept { return CtrlIsPoincareWCycleL2(ctrl_type); }
  bool UsesPoincareBall() const noexcept { return CtrlUsesPoincareBall(ctrl_type); }
  bool HasMacroWCycle() const noexcept { return CtrlHasMacroWCycle(ctrl_type); }
  bool HasSharedMacroQkv() const noexcept { return CtrlHasSharedMacroQkv(ctrl_type); }
  bool HasDw5Stencil() const noexcept { return CtrlHasDw5Stencil(ctrl_type); }
  int Dw5StencilK() const noexcept { return HasDw5Stencil() ? dw5_st_k : 0; }
  bool IsLlg() const noexcept { return CtrlIsLlg(ctrl_type); }
  bool UsesRmsNorm() const noexcept { return !IsLlg(); }
  bool HasElemScale() const noexcept { return IsFloquetS2() || IsMobiusS2() || UsesPoincareBall(); }
  bool HasGains() const noexcept { return UsesRmsNorm() || HasElemScale(); }
  bool HasFloquet() const noexcept { return IsFloquetS2() || IsMobiusS2() || UsesPoincareBall(); }
  bool HasTether() const noexcept { return IsLlg() && !UsesPoincareBall(); }
  bool HasDiagTether() const noexcept { return IsS7() || IsMobiusS2(); }
  bool HasOmGamSchedule() const noexcept { return IsLlg() && !IsMobiusS2() && !UsesPoincareBall(); }
  bool HasCurvature() const noexcept { return UsesPoincareBall(); }
  bool HasTickInputGain() const noexcept { return UsesPoincareBall(); }
  bool HasSignedOm() const noexcept { return IsFloquetS2() || IsCayleyRes(); }
  bool IsHybrid() const noexcept { return CtrlIsHybrid(ctrl_type); }
  bool HasRelAttn() const noexcept { return CtrlHasRelAttn(ctrl_type); }
  bool HasDenseConv3x3() const noexcept { return CtrlHasDenseConv3x3(ctrl_type); }
  bool HasDw5Conv() const noexcept { return CtrlHasDw5Conv(ctrl_type); }
  bool HasSE() const noexcept { return CtrlHasSE(ctrl_type); }
  bool IsRelVit() const noexcept { return CtrlIsRelVit(ctrl_type); }
  bool IsResNetSE() const noexcept { return CtrlIsResNetSE(ctrl_type); }
  bool IsWeightTied() const noexcept { return CtrlIsWeightTied(ctrl_type); }
  int SpinDim() const noexcept { return IsS7() ? 8 : ((IsLlg() || IsCayleyRes()) ? 3 : 0); }
  int HSpin() const noexcept { return IsS7() ? (D / 8) : ((IsLlg() || IsCayleyRes()) ? (D / 3) : 0); }
  int TetherFloats() const noexcept { return HasTether() ? (HasDiagTether() ? D : (HSpin() * 9)) : 0; }
  int HeadDim() const noexcept {
    if (!HasRelAttn() || H <= 0) return 0;
    return (d_h_attn > 0) ? d_h_attn : (D / H);
  }
  int AttnDim() const noexcept {
    if (!HasRelAttn() || H <= 0) return 0;
    return (d_h_attn > 0) ? (H * d_h_attn) : D;
  }
  int FeatDim() const noexcept { return 2 * D + game.C_in; }
  int StemInDim() const noexcept { return stem_3x3 ? (9 * game.C_in) : game.C_in; }
  int BlockIdxForTick(int k) const noexcept { return (L == 1) ? 0 : k; }
  int PromoFloats() const noexcept {
    return (game.n_promo <= 0) ? 0 : ((promo_mode == 1) ? (2 * game.N * game.n_promo) : game.n_promo);
  }

  void BuildLayout() {
    if (D <= 0 || d_ff <= 0 || L <= 0 || K <= 0) {
      throw std::runtime_error("CtrlSpec: D, d_ff, L, K must be > 0");
    }
    if (IsWeightTied() && L != 1) {
      throw std::runtime_error("CtrlSpec: weight-tied control requires L == 1");
    }
    if (!IsWeightTied() && L != K) {
      throw std::runtime_error("CtrlSpec: untied control requires L == K");
    }
    if (IsS7() && (D % 8) != 0) {
      throw std::runtime_error("CtrlSpec: s7_spinor_max requires D divisible by 8 (H_s7 = D/8)");
    }
    if (((IsLlg() && !IsS7()) || IsCayleyRes()) && (D % 3) != 0) {
      throw std::runtime_error("CtrlSpec: S^2/Weyl/Floquet/CayleyRes control requires D divisible by 3 (H_spin = D/3)");
    }
    if (IsRelVit()) {
      if (H <= 0 || (D % H) != 0) {
        throw std::runtime_error("CtrlSpec: RelViT requires H > 0 and D % H == 0");
      }
      d_h_attn = 0;
      se_r = 0;
      stem_3x3 = false;
    } else if (IsResNetSE()) {
      if (se_r <= 0) {
        throw std::runtime_error("CtrlSpec: ResNet-SE requires se_r > 0");
      }
      H = 0;
      d_h_attn = 0;
      stem_3x3 = true;
    } else if (IsHybrid()) {
      if (H <= 0 || se_r <= 0) {
        throw std::runtime_error("CtrlSpec: Hybrid (spinor_max / hybrid_conv_vit) requires H > 0 and se_r > 0");
      }
      if (d_h_attn <= 0) {
        if ((D % H) != 0) throw std::runtime_error("CtrlSpec: Hybrid with d_h_attn==0 requires D % H == 0");
        d_h_attn = D / H;
      }
      if (H * d_h_attn > D) {
        throw std::runtime_error("CtrlSpec: Hybrid requires H * d_h_attn <= D");
      }
      stem_3x3 = false;  // 1x1 stem; 5x5 DW+PW runs inside EVERY tick k=0..K-1!
    } else {
      throw std::runtime_error("CtrlSpec: unknown ctrl_type");
    }

    if (val_head_mode == 2 && val_hid <= 0) val_hid = 16;
    if (val_head_mode != 2) val_hid = 0;
    if (game.n_promo <= 0) promo_mode = 0;
    if (!HasRelAttn()) use_loxo_rel = false;

    int cur = 0;
    auto add = [&](int sz) { int o = cur; cur += sz; return o; };

    // 1. Stem
    off_w_in = add(D * StemInDim());
    off_b_in = add(D);

    // 2. L unique blocks
    const int hs = HSpin();
    const int Da = AttnDim();
    dw5_st_k = HasDw5Stencil() ? CtrlDw5StencilK(game.game_id) : 0;
    blocks.assign(static_cast<size_t>(L), CtrlBlockOffsets{});
    for (int l = 0; l < L; ++l) {
      auto& b = blocks[static_cast<size_t>(l)];
      if (HasGains()) b.off_g_a = add(D);
      if (HasDw5Conv()) {
        if (HasDw5Stencil()) {
          b.off_w_dw5 = -1;
          b.off_w_st  = add(D * dw5_st_k);
        } else {
          b.off_w_dw5 = add(D * 25);
          b.off_w_st  = -1;
        }
        b.off_w_pw = add(D * D);
      }
      if (HasRelAttn()) {
        b.off_w_qkv = add(3 * Da * D);
        if (use_loxo_rel) {
          b.off_e_rel  = -1;
          b.off_loxo_a = add(H);
          b.off_loxo_b = add(H);
        } else {
          b.off_e_rel  = add(H * game.rel_bins);
          b.off_loxo_a = -1;
          b.off_loxo_b = -1;
        }
        b.off_w_o   = add(D * Da);
      }
      if (HasDenseConv3x3()) {
        b.off_w_conv = add(D * 9 * D);
      }
      if (HasSE()) {
        b.off_w_se1 = add(se_r * 2 * D);
        b.off_b_se1 = add(se_r);
        b.off_w_se2 = add(2 * D * se_r);
        b.off_b_se2 = add(2 * D);
      }
      if (HasGains()) b.off_g_m = add(D);
      b.off_w_gu = add(2 * d_ff * D);
      b.off_w_dn = add(D * d_ff);
      if (HasTether()) {
        b.off_a_teth = add(TetherFloats());
        b.off_b_mix  = add(D);
      }
    }

    // 3. Per-tick LayerScale + Final Gain (Euclidean 0,1,2,3,7,11) OR LLG/Mobius/Poincare Schedules (4,5,6,8,9,10,12,13)
    off_alpha_a = off_alpha_m = off_g_fin = -1;
    off_om_a = off_gam_a = off_om_m = off_gam_m = -1;
    off_rho_a = off_rho_m = -1;
    off_flq_a = off_flq_m = -1;
    off_kap = -1;
    off_sa = off_sm = -1;
    K_m = macro_M = macro_bins = 0;
    macro_e_mac_int8 = false;
    off_w_mqkv = off_g_mqkv = off_e_mac = off_w_mo = -1;
    off_g_mac = off_s_mac = off_flq_mac = off_kap_mac = -1;
    off_flq_fb = off_flq_r2 = off_g_fin_mac = off_g_pm = -1;
    if (!IsLlg()) {
      off_alpha_a = add(K * D);
      off_alpha_m = add(K * D);
      off_g_fin   = add(D);
      if (IsCayleyRes()) {
        off_om_a = add(K * hs);
        off_om_m = add(K * hs);
      }
    } else {
      if (HasOmGamSchedule()) {
        off_om_a  = add(K * hs);
        off_gam_a = add(K * hs);
        off_om_m  = add(K * hs);
        off_gam_m = add(K * hs);
      }
      if (IsWeyl()) {
        off_rho_a = add(K * hs);
        off_rho_m = add(K * hs);
      }
      if (HasFloquet()) {
        off_flq_a = add(K * D);
        off_flq_m = add(K * D);
        off_g_fin = add(D);
      }
      if (HasCurvature()) {
        off_kap = add(hs);
      }
      if (HasTickInputGain()) {
        off_sa = add(K);
        off_sm = add(K);
      }
      if (HasMacroWCycle()) {
        if ((K & 1) != 0 || K < 2) {
          throw std::runtime_error("CtrlSpec: poincare_wcycle requires even K >= 2 (K_1 + K_2)");
        }
        const CtrlMacroGrid mg = CtrlBuildMacroGrid(game.R, game.C, game.sym_mode);
        K_m              = kCtrlWCycleKm;
        macro_M          = mg.M;
        macro_bins       = mg.mac_bins;
        macro_e_mac_int8 = mg.e_mac_is_int8;
        if (HasSharedMacroQkv()) {
          off_w_mqkv = -1;
          off_g_mqkv = add(3 * Da);
          off_e_mac  = add(H * macro_bins);
          off_w_mo   = -1;
        } else {
          off_w_mqkv = add(3 * Da * D);
          off_g_mqkv = -1;
          off_e_mac  = add(H * macro_bins);
          off_w_mo   = add(D * Da);
        }
        off_g_mac        = add(D);
        off_s_mac        = add(K_m);
        off_flq_mac      = add(K_m * D);
        off_kap_mac      = add(hs);
        off_flq_fb       = add(D);
        off_flq_r2       = add(D);
        off_g_fin_mac    = add(D);
        off_g_pm         = add(D);
      }
    }

    // 4. Shared Readout Heads (exact `.mgv4` order!)
    off_readout_start = cur;
    off_wpol = off_upol = off_vpol = off_vgap = off_bpol = -1;
    off_wpass = off_wpass_gap = off_bpass = -1;
    off_wfrom = off_wto = off_wbf = off_wbt = -1;
    if (game.IsBilinear()) {
      off_wfrom = add(game.pol_rank * D);
      off_wto   = add(game.pol_rank * D);
      off_wbf   = add(D);
      off_wbt   = add(D);
    } else {
      off_wpol = add(D);
      off_upol = add(game.pol_rank * D);
      off_vpol = add(game.pol_rank * D);
      off_vgap = add(game.pol_rank * game.C_in);
      off_bpol = add(1);
      if (game.HasPass()) {
        off_wpass     = add(D);
        off_wpass_gap = add(game.C_in);
        off_bpass     = add(1);
      }
    }

    const int feat_dim = FeatDim();
    off_wval = off_bval = off_wmar = off_bmar = -1;
    off_wvh = off_bvh = off_wwdl = off_bwdl = -1;
    if (val_head_mode == 0) {
      off_wval = add(feat_dim);
      off_bval = add(1);
      off_wmar = add(feat_dim);
      off_bmar = add(1);
    } else if (val_head_mode == 1) {
      off_wwdl = add(3 * feat_dim);
      off_bwdl = add(3);
    } else {
      off_wvh  = add(val_hid * feat_dim);
      off_bvh  = add(val_hid);
      off_wwdl = add(3 * val_hid);
      off_bwdl = add(3);
    }

    off_wpromo = off_bpromo = off_wpromo_from = off_wpromo_to = -1;
    if (game.n_promo > 0) {
      off_wpromo = add(game.n_promo * feat_dim);
      off_bpromo = add(game.n_promo);
      if (promo_mode == 1) {
        off_wpromo_from = add(game.n_promo * D);
        off_wpromo_to   = add(game.n_promo * D);
      }
    }

    total_params = cur;
  }

  // Exact forward FLOPs per board (MACs * 2, backbone + stem + readout)
  double EstimateFwdFlopsPerBoard() const noexcept {
    const double N = double(game.N);
    const double Dd = double(D);
    const double df = double(d_ff);
    double f = 2.0 * N * Dd * double(StemInDim());
    double blk_f = 2.0 * N * 3.0 * Dd * df;  // SwiGLU
    if (HasDw5Conv())      blk_f += 2.0 * N * 25.0 * Dd + 2.0 * N * Dd * Dd;
    if (HasRelAttn()) {
      const double Da = double(AttnDim());
      blk_f += 2.0 * N * 3.0 * Da * Dd + 4.0 * N * N * Da + 2.0 * N * Dd * Da;
      if (use_loxo_rel) blk_f += 15.0 * N * N * double(H);
    }
    if (HasDenseConv3x3()) blk_f += 2.0 * N * 9.0 * Dd * Dd;
    if (HasSE())           blk_f += 2.0 * 4.0 * Dd * double(se_r);
    if (IsLlg()) {
      const double per_head_ops = IsS7() ? 140.0
          : (IsWeyl() ? 55.0 : (UsesPoincareBall() ? 24.0 : (IsMobiusS2() ? 28.0 : (IsFloquetS2() ? 51.0 : 45.0))));
      blk_f += 2.0 * N * double(HSpin()) * per_head_ops;
    } else if (IsCayleyRes()) {
      blk_f += 2.0 * N * double(HSpin()) * 27.0;  // 2 SO(3) Cayley precessions + LayerScale
    }
    f += double(K) * blk_f;
    if (HasMacroWCycle()) {
      const double Mm = double(macro_M);
      const double Da = double(AttnDim());
      const double hs_d = double(HSpin());
      const double mac_tick = 2.0 * Mm * 3.0 * Da * Dd + (HasSharedMacroQkv() ? (3.0 * Mm * Da) : 0.0) +
                              4.0 * Mm * Mm * Da + 2.0 * Mm * Dd * Da + Mm * hs_d * 24.0;
      // Restrict1 + MacroStem + K_m MacroTicks + Prolong1 + Restrict2 + PolicyBroadcast
      f += 2.0 * N * Dd + Mm * hs_d * 10.0 + double(K_m) * mac_tick +
           N * hs_d * 24.0 + Mm * hs_d * 24.0 + 2.0 * N * Dd;
    }
    if (HasTether()) {
      f += HasDiagTether() ? (2.0 * N * Dd) : (N * 18.0 * double(HSpin()));
    }
    f += 2.0 * N * Dd * (1.0 + double(game.pol_rank));
    if (game.IsBilinear()) f += 2.0 * N * N * double(game.pol_rank);
    return f;
  }
};

// -----------------------------------------------------------------------------
// Exact 0-Byte-Drift Quantization Span Builder & Accounting
//   Matches `MgBuildWarmQuantSpans` / `MgBytesFromSpans` rule-for-rule!
// -----------------------------------------------------------------------------
inline std::vector<CtrlQuantSpan> CtrlBuildQuantSpans(const CtrlSpec& sp, bool per_row_2d = true) {
  std::vector<CtrlQuantSpan> out;
  const auto& g = sp.game;
  const int D = sp.D;
  auto add_mat = [&](int off, int r, int c) {
    if (off < 0 || r <= 0 || c <= 0) return;
    const int k = (per_row_2d && r > 1 && c >= 4) ? 0 : 1;
    out.push_back(CtrlQuantSpan{off, r, c, k});
  };
  auto add_vec_i8 = [&](int off, int len) {
    if (off < 0 || len <= 0) return;
    out.push_back(CtrlQuantSpan{off, 1, len, 1});
  };
  auto add_fp16 = [&](int off, int len) {
    if (off < 0 || len <= 0) return;
    out.push_back(CtrlQuantSpan{off, 1, len, 2});
  };

  // 1. Stem
  add_mat(sp.off_w_in, D, sp.StemInDim());
  add_fp16(sp.off_b_in, D);

  // 2. L unique blocks
  const int hs = sp.HSpin();
  const int Da = sp.AttnDim();
  for (int l = 0; l < sp.L; ++l) {
    const auto& b = sp.blocks[static_cast<size_t>(l)];
    if (sp.HasGains()) add_fp16(b.off_g_a, D);
    if (sp.HasDw5Conv()) {
      if (sp.HasDw5Stencil()) {
        add_mat(b.off_w_st, D, sp.dw5_st_k);
      } else {
        add_mat(b.off_w_dw5, D, 25);
      }
      add_mat(b.off_w_pw,  D, D);
    }
    if (sp.HasRelAttn()) {
      add_mat(b.off_w_qkv, 3 * Da, D);
      if (sp.use_loxo_rel) {
        add_fp16(b.off_loxo_a, sp.H);
        add_fp16(b.off_loxo_b, sp.H);
      } else {
        add_mat(b.off_e_rel, sp.H, g.rel_bins);
      }
      add_mat(b.off_w_o,   D, Da);
    }
    if (sp.HasDenseConv3x3()) {
      add_mat(b.off_w_conv, D, 9 * D);
    }
    if (sp.HasSE()) {
      add_mat(b.off_w_se1,  sp.se_r, 2 * D);
      add_fp16(b.off_b_se1, sp.se_r);
      add_mat(b.off_w_se2,  2 * D, sp.se_r);
      add_fp16(b.off_b_se2, 2 * D);
    }
    if (sp.HasGains()) add_fp16(b.off_g_m, D);
    add_mat(b.off_w_gu, 2 * sp.d_ff, D);
    add_mat(b.off_w_dn, D, sp.d_ff);
    if (sp.HasTether()) {
      add_fp16(b.off_a_teth, sp.TetherFloats());
      add_fp16(b.off_b_mix,  D);
    }
  }

  // 3. Per-tick LayerScale + Final Gain (0,1,2,3,7,11) OR LLG/Mobius/Poincare Schedules (4,5,6,8,9,10,12,13)
  if (!sp.IsLlg()) {
    add_fp16(sp.off_alpha_a, sp.K * D);
    add_fp16(sp.off_alpha_m, sp.K * D);
    add_fp16(sp.off_g_fin,   D);
    if (sp.IsCayleyRes()) {
      add_fp16(sp.off_om_a, sp.K * hs);
      add_fp16(sp.off_om_m, sp.K * hs);
    }
  } else {
    if (sp.HasOmGamSchedule()) {
      add_fp16(sp.off_om_a,  sp.K * hs);
      add_fp16(sp.off_gam_a, sp.K * hs);
      add_fp16(sp.off_om_m,  sp.K * hs);
      add_fp16(sp.off_gam_m, sp.K * hs);
    }
    if (sp.IsWeyl()) {
      add_fp16(sp.off_rho_a, sp.K * hs);
      add_fp16(sp.off_rho_m, sp.K * hs);
    }
    if (sp.HasFloquet()) {
      add_fp16(sp.off_flq_a, sp.K * D);
      add_fp16(sp.off_flq_m, sp.K * D);
      add_fp16(sp.off_g_fin, D);
    }
    if (sp.HasCurvature()) {
      add_fp16(sp.off_kap, hs);
    }
    if (sp.HasTickInputGain()) {
      add_fp16(sp.off_sa, sp.K);
      add_fp16(sp.off_sm, sp.K);
    }
    if (sp.HasMacroWCycle()) {
      if (sp.HasSharedMacroQkv()) {
        add_fp16(sp.off_g_mqkv, 3 * Da);
      } else {
        add_mat(sp.off_w_mqkv, 3 * Da, D);
      }
      if (sp.macro_e_mac_int8) {
        add_mat(sp.off_e_mac, sp.H, sp.macro_bins);
      } else {
        add_fp16(sp.off_e_mac, sp.H * sp.macro_bins);
      }
      if (!sp.HasSharedMacroQkv()) {
        add_mat(sp.off_w_mo, D, Da);
      }
      add_fp16(sp.off_g_mac,     D);
      add_fp16(sp.off_s_mac,     sp.K_m);
      add_fp16(sp.off_flq_mac,   sp.K_m * D);
      add_fp16(sp.off_kap_mac,   hs);
      add_fp16(sp.off_flq_fb,    D);
      add_fp16(sp.off_flq_r2,    D);
      add_fp16(sp.off_g_fin_mac, D);
      add_fp16(sp.off_g_pm,      D);
    }
  }

  // 4. Shared Readout Heads (EXACT match to MgBuildWarmQuantSpans!)
  if (g.IsBilinear()) {
    add_mat(sp.off_wfrom, g.pol_rank, D);
    add_mat(sp.off_wto,   g.pol_rank, D);
    add_vec_i8(sp.off_wbf, D);
    add_vec_i8(sp.off_wbt, D);
  } else {
    add_vec_i8(sp.off_wpol, D);
    add_mat(sp.off_upol, g.pol_rank, D);
    add_mat(sp.off_vpol, g.pol_rank, D);
    add_vec_i8(sp.off_vgap, g.pol_rank * g.C_in);
    add_vec_i8(sp.off_bpol, 1);
    if (g.HasPass()) {
      add_vec_i8(sp.off_wpass,     D);
      add_vec_i8(sp.off_wpass_gap, g.C_in);
      add_vec_i8(sp.off_bpass,     1);
    }
  }

  const int feat_dim = sp.FeatDim();
  if (sp.val_head_mode == 0) {
    add_vec_i8(sp.off_wval, D);
    add_vec_i8(sp.off_wval + D, D);
    add_vec_i8(sp.off_wval + 2 * D, g.C_in);
    add_vec_i8(sp.off_bval, 1);
    add_vec_i8(sp.off_wmar, D);
    add_vec_i8(sp.off_wmar + D, D);
    add_vec_i8(sp.off_wmar + 2 * D, g.C_in);
    add_vec_i8(sp.off_bmar, 1);
  } else if (sp.val_head_mode == 1) {
    add_mat(sp.off_wwdl, 3, feat_dim);
    add_vec_i8(sp.off_bwdl, 3);
  } else {
    add_mat(sp.off_wvh,  sp.val_hid, feat_dim);
    add_vec_i8(sp.off_bvh,  sp.val_hid);
    add_mat(sp.off_wwdl, 3, sp.val_hid);
    add_vec_i8(sp.off_bwdl, 3);
  }

  if (g.n_promo > 0) {
    add_mat(sp.off_wpromo, g.n_promo, feat_dim);
    add_vec_i8(sp.off_bpromo, g.n_promo);
    if (sp.promo_mode == 1) {
      add_mat(sp.off_wpromo_from, g.n_promo, D);
      add_mat(sp.off_wpromo_to,   g.n_promo, D);
    }
  }
  return out;
}

struct CtrlByteBreakdown {
  int total_params = 0;
  int n_int8       = 0;
  int n_fp16       = 0;
  int n_scales     = 0;
  size_t total_bytes = 0;  // n_int8 + 2*n_fp16 + 2*n_scales
};

inline CtrlByteBreakdown CtrlExactByteBreakdown(const CtrlSpec& sp, bool per_row_2d = true) {
  const auto spans = CtrlBuildQuantSpans(sp, per_row_2d);
  CtrlByteBreakdown b{};
  for (const auto& s : spans) {
    const int n = s.rows * s.cols;
    if (s.kind == 2) {
      b.n_fp16 += n;
    } else if (s.kind == 0) {
      b.n_int8 += n;
      b.n_scales += s.rows;
    } else {
      b.n_int8 += n;
      b.n_scales += 1;
    }
  }
  b.total_params = b.n_int8 + b.n_fp16;
  b.total_bytes = size_t(b.n_int8) + size_t(b.n_fp16) * 2u + size_t(b.n_scales) * 2u;
  return b;
}

inline size_t CtrlExactInt8Bytes(const CtrlSpec& sp, bool per_row_2d = true) {
  return CtrlExactByteBreakdown(sp, per_row_2d).total_bytes;
}

// In-place exact Per-Row INT8 + FP16-scale + FP16-1D quantization (0-byte drift vs GPU STE!)
inline size_t CtrlQuantizeInPlace(const CtrlSpec& sp, float* p, bool per_row_2d = true,
                                  bool check_coverage = true,
                                  double* out_max_abs_err = nullptr) {
  const auto spans = CtrlBuildQuantSpans(sp, per_row_2d);
  std::vector<uint8_t> cov;
  if (check_coverage) cov.assign(static_cast<size_t>(sp.total_params), 0u);
  double max_err = 0.0;

  auto quant_1d = [&](float* ptr, int len) {
    float amax = 0.0f;
    for (int i = 0; i < len; ++i) amax = std::max(amax, std::fabs(ptr[i]));
    if (amax <= 1e-12f) {
      for (int i = 0; i < len; ++i) ptr[i] = 0.0f;
      return;
    }
    uint16_t s16 = CtrlFloatToFp16Bits(amax / 127.0f);
    float s32 = CtrlFp16BitsToFloat(s16);
    if (s32 <= 0.0f) {
      s16 = 0x0001u;
      s32 = CtrlFp16BitsToFloat(s16);
    }
    const float inv_s = 1.0f / s32;
    for (int i = 0; i < len; ++i) {
      const float orig = ptr[i];
      const float qf = std::round(std::clamp(orig * inv_s, -127.0f, 127.0f));
      const float dq = qf * s32;
      ptr[i] = dq;
      max_err = std::max(max_err, double(std::fabs(orig - dq)));
    }
  };

  for (const auto& s : spans) {
    const int n = s.rows * s.cols;
    if (s.kind == 2) {
      for (int i = 0; i < n; ++i) {
        const float orig = p[s.offset + i];
        const float dq = CtrlRoundToFp16(orig);
        p[s.offset + i] = dq;
        max_err = std::max(max_err, double(std::fabs(orig - dq)));
      }
    } else if (s.kind == 0) {
      for (int r = 0; r < s.rows; ++r) {
        quant_1d(p + s.offset + r * s.cols, s.cols);
      }
    } else {
      quant_1d(p + s.offset, n);
    }
    if (check_coverage) {
      for (int i = 0; i < n; ++i) {
        const size_t idx = static_cast<size_t>(s.offset + i);
        if (idx >= cov.size() || cov[idx] != 0u) {
          throw std::runtime_error("CtrlQuantizeInPlace: overlap or OOB at param " + std::to_string(idx));
        }
        cov[idx] = 1u;
      }
    }
  }
  if (check_coverage) {
    for (size_t i = 0; i < cov.size(); ++i) {
      if (cov[i] == 0u) {
        throw std::runtime_error("CtrlQuantizeInPlace: uncovered param " + std::to_string(i));
      }
    }
  }
  if (out_max_abs_err) *out_max_abs_err = max_err;
  return CtrlExactInt8Bytes(sp, per_row_2d);
}

// -----------------------------------------------------------------------------
// MP-2S Matrix Registry (splits Q/K/V and Gate/Up for optimal orthogonalization!)
//   and Weight-Decay Mask (0 on RMSNorm gains, LayerScales, and all biases!)
// -----------------------------------------------------------------------------
inline std::vector<CtrlMatSpan> CtrlBuildMp2sMatrices(const CtrlSpec& sp) {
  std::vector<CtrlMatSpan> mats;
  const int D = sp.D;
  const int Da = sp.AttnDim();
  auto push = [&](const std::string& nm, int off, int r, int c) {
    if (off >= 0 && r >= 2 && c >= 2) mats.push_back(CtrlMatSpan{nm, off, r, c});
  };
  push("W_in", sp.off_w_in, D, sp.StemInDim());
  for (int l = 0; l < sp.L; ++l) {
    const auto& b = sp.blocks[static_cast<size_t>(l)];
    const std::string pfx = "b" + std::to_string(l) + "_";
    if (sp.HasDw5Conv()) {
      if (sp.HasDw5Stencil()) {
        push(pfx + "W_st", b.off_w_st, D, sp.dw5_st_k);
      } else {
        push(pfx + "W_dw5", b.off_w_dw5, D, 25);
      }
      push(pfx + "W_pw",  b.off_w_pw,  D, D);
    }
    if (sp.HasRelAttn()) {
      // Split Q, K, V independently for Muon/MP-2S orthogonalization (row-contiguous inside W_qkv!)
      push(pfx + "W_q", b.off_w_qkv + 0 * Da * D, Da, D);
      push(pfx + "W_k", b.off_w_qkv + 1 * Da * D, Da, D);
      push(pfx + "W_v", b.off_w_qkv + 2 * Da * D, Da, D);
      push(pfx + "W_o", b.off_w_o, D, Da);
    }
    if (sp.HasDenseConv3x3()) {
      push(pfx + "W_conv", b.off_w_conv, D, 9 * D);
    }
    if (sp.HasSE()) {
      push(pfx + "W_se1", b.off_w_se1, sp.se_r, 2 * D);
      push(pfx + "W_se2", b.off_w_se2, 2 * D, sp.se_r);
    }
    // Split Gate & Up independently for Muon/MP-2S (row-contiguous inside W_gu!)
    push(pfx + "W_gate", b.off_w_gu + 0 * sp.d_ff * D, sp.d_ff, D);
    push(pfx + "W_up",   b.off_w_gu + 1 * sp.d_ff * D, sp.d_ff, D);
    push(pfx + "W_dn",   b.off_w_dn, D, sp.d_ff);
  }
  if (sp.HasMacroWCycle() && !sp.HasSharedMacroQkv()) {
    push("mac_W_q", sp.off_w_mqkv + 0 * Da * D, Da, D);
    push("mac_W_k", sp.off_w_mqkv + 1 * Da * D, Da, D);
    push("mac_W_v", sp.off_w_mqkv + 2 * Da * D, Da, D);
    push("mac_W_o", sp.off_w_mo, D, Da);
  }
  const auto& g = sp.game;
  if (g.IsBilinear()) {
    push("W_from", sp.off_wfrom, g.pol_rank, D);
    push("W_to",   sp.off_wto,   g.pol_rank, D);
  } else {
    push("U_pol", sp.off_upol, g.pol_rank, D);
    push("V_pol", sp.off_vpol, g.pol_rank, D);
  }
  if (sp.val_head_mode == 2) {
    push("W_vh", sp.off_wvh, sp.val_hid, sp.FeatDim());
  }
  return mats;
}

inline std::vector<uint8_t> CtrlBuildDecayMask(const CtrlSpec& sp) {
  std::vector<uint8_t> m(static_cast<size_t>(sp.total_params), 0u);
  auto mark = [&](int off, int n) {
    if (off < 0 || n <= 0) return;
    for (int i = 0; i < n; ++i) m[static_cast<size_t>(off + i)] = 1u;
  };
  const int D = sp.D;
  const int Da = sp.AttnDim();
  mark(sp.off_w_in, D * sp.StemInDim());
  for (int l = 0; l < sp.L; ++l) {
    const auto& b = sp.blocks[static_cast<size_t>(l)];
    if (sp.HasDw5Conv()) {
      if (sp.HasDw5Stencil()) {
        mark(b.off_w_st, D * sp.dw5_st_k);
      } else {
        mark(b.off_w_dw5, D * 25);
      }
      mark(b.off_w_pw,  D * D);
    }
    if (sp.HasRelAttn()) {
      mark(b.off_w_qkv, 3 * Da * D);
      if (!sp.use_loxo_rel) {
        mark(b.off_e_rel, sp.H * sp.game.rel_bins);
      }
      mark(b.off_w_o,   D * Da);
    }
    if (sp.HasDenseConv3x3()) {
      mark(b.off_w_conv, D * 9 * D);
    }
    if (sp.HasSE()) {
      mark(b.off_w_se1, sp.se_r * 2 * D);
      mark(b.off_w_se2, 2 * D * sp.se_r);
    }
    mark(b.off_w_gu, 2 * sp.d_ff * D);
    mark(b.off_w_dn, D * sp.d_ff);
  }
  if (sp.HasMacroWCycle()) {
    if (!sp.HasSharedMacroQkv()) {
      mark(sp.off_w_mqkv, 3 * Da * D);
      mark(sp.off_w_mo, D * Da);
    }
    if (sp.macro_e_mac_int8) {
      mark(sp.off_e_mac, sp.H * sp.macro_bins);
    }
  }
  const auto& g = sp.game;
  if (g.IsBilinear()) {
    mark(sp.off_wfrom, g.pol_rank * D);
    mark(sp.off_wto,   g.pol_rank * D);
    mark(sp.off_wbf,   D);
    mark(sp.off_wbt,   D);
  } else {
    mark(sp.off_wpol, D);
    mark(sp.off_upol, g.pol_rank * D);
    mark(sp.off_vpol, g.pol_rank * D);
    mark(sp.off_vgap, g.pol_rank * g.C_in);
    if (g.HasPass()) {
      mark(sp.off_wpass,     D);
      mark(sp.off_wpass_gap, g.C_in);
    }
  }
  const int feat_dim = sp.FeatDim();
  if (sp.val_head_mode == 0) {
    mark(sp.off_wval, feat_dim);
    mark(sp.off_wmar, feat_dim);
  } else if (sp.val_head_mode == 1) {
    mark(sp.off_wwdl, 3 * feat_dim);
  } else {
    mark(sp.off_wvh,  sp.val_hid * feat_dim);
    mark(sp.off_wwdl, 3 * sp.val_hid);
  }
  if (g.n_promo > 0) {
    mark(sp.off_wpromo, g.n_promo * feat_dim);
    if (sp.promo_mode == 1) {
      mark(sp.off_wpromo_from, g.n_promo * D);
      mark(sp.off_wpromo_to,   g.n_promo * D);
    }
  }
  return m;
}

// -----------------------------------------------------------------------------
// Clean Modern Parameter Initialization (Pre-RMSNorm + SwiGLU + LayerScale)
// -----------------------------------------------------------------------------
inline std::vector<float> CtrlInitParams(const CtrlSpec& sp, uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> p(static_cast<size_t>(sp.total_params), 0.0f);
  auto fn = [&](int o, int n, float sd) {
    if (o < 0 || n <= 0) return;
    for (int i = 0; i < n; ++i) p[static_cast<size_t>(o + i)] = nd(rng) * sd;
  };
  auto fill = [&](int o, int n, float val) {
    if (o < 0 || n <= 0) return;
    for (int i = 0; i < n; ++i) p[static_cast<size_t>(o + i)] = val;
  };

  const int D = sp.D;
  fn(sp.off_w_in, D * sp.StemInDim(), 1.0f / std::sqrt(float(std::max(1, sp.StemInDim()))));
  if (sp.HasTether()) {
    // Diverse norm-0.25f per-head bias guarantees ||z_0[h]|| > 0 even on all-zero input squares!
    //   S^2/Weyl/Floquet/Mobius (4,5,6,8,10,12): sd=3; S^7 (9): sd=8! (PoincareH3 has 0 singularity at z=0 -> b_in=0!)
    const int hs0 = sp.HSpin();
    const int sd  = sp.SpinDim();
    for (int h = 0; h < hs0; ++h) {
      float bv[8]{};
      float bsq = 1e-12f;
      for (int q = 0; q < sd; ++q) {
        bv[q] = nd(rng);
        bsq += bv[q] * bv[q];
      }
      const float inv = 0.25f / std::sqrt(bsq);
      for (int q = 0; q < sd; ++q) {
        p[static_cast<size_t>(sp.off_b_in + h * sd + q)] = bv[q] * inv;
      }
    }
  }

  const float resid_scale = 1.0f / std::sqrt(float(std::max(1, 2 * sp.K)));
  const float gain_init   = sp.UsesPoincareBall() ? 1.25f : (sp.HasElemScale() ? std::sqrt(3.0f) : 1.0f);
  const int hs = sp.HSpin();
  const int Da = sp.AttnDim();
  for (int l = 0; l < sp.L; ++l) {
    const auto& b = sp.blocks[static_cast<size_t>(l)];
    if (sp.HasGains()) fill(b.off_g_a, D, gain_init);
    if (sp.HasDw5Conv()) {
      if (sp.HasDw5Stencil()) {
        // B_st is orthonormal => ||W_dw5_eff[d]||_2^2 == ||W_st[d]||_2^2; std=1/sqrt(K_st) preserves unit row variance!
        fn(b.off_w_st, D * sp.dw5_st_k, 1.0f / std::sqrt(float(std::max(1, sp.dw5_st_k))));
      } else {
        fn(b.off_w_dw5, D * 25, 1.0f / 5.0f);
      }
      fn(b.off_w_pw,  D * D,  0.7071f / std::sqrt(float(D)));
    }
    if (sp.HasRelAttn()) {
      // #305/#308 catch: kCtrlLlgRelVit uses full 1.0/sqrt(Da) (raises healthy spatial boost);
      // LLG Hybrids (spinor_max, weyl, s7, floquet_s2) use 0.50/sqrt(Da) to balance 5x5 DW+PW;
      // Euclidean/CayleyRes/MobiusS2/Poincare Hybrids (7, 11, 12, 13, 14) use 0.7071/sqrt(Da) (#355 fix!).
      const float o_scale = (sp.IsLlg() && sp.IsHybrid() && !sp.IsMobiusS2() && !sp.UsesPoincareBall())
          ? (0.50f / std::sqrt(float(Da)))
          : (sp.IsHybrid() ? (0.7071f / std::sqrt(float(Da))) : (1.0f / std::sqrt(float(Da))));
      fn(b.off_w_qkv, 3 * Da * D, 1.0f / std::sqrt(float(D)));
      if (sp.use_loxo_rel) {
        const float loxo_init = std::log(std::expm1(0.05f));  // eta_0 = delta_0 = 0.05
        fill(b.off_loxo_a, sp.H, loxo_init);
        fill(b.off_loxo_b, sp.H, loxo_init);
      } else {
        fn(b.off_e_rel, sp.H * sp.game.rel_bins, 0.05f);
      }
      fn(b.off_w_o,   D * Da, o_scale);
    }
    if (sp.HasDenseConv3x3()) {
      fn(b.off_w_conv, D * 9 * D, 1.0f / std::sqrt(float(9 * D)));
    }
    if (sp.HasSE()) {
      fn(b.off_w_se1, sp.se_r * 2 * D, 1.0f / std::sqrt(float(2 * D)));
      fn(b.off_w_se2, 2 * D * sp.se_r, 0.05f / std::sqrt(float(sp.se_r)));
    }
    if (sp.HasGains()) fill(b.off_g_m, D, gain_init);
    fn(b.off_w_gu, 2 * sp.d_ff * D, 1.0f / std::sqrt(float(D)));
    fn(b.off_w_dn, D * sp.d_ff,     1.0f / std::sqrt(float(sp.d_ff)));
    if (sp.HasTether()) {
      if (sp.HasDiagTether()) {
        // Diagonal reality tether A_teth[D]: 0.15f for mobius_s2 (12), 0.25f for s7 (9); b_mix = 0
        fill(b.off_a_teth, D, sp.IsMobiusS2() ? 0.15f : 0.25f);
      } else {
        // Gentle reality tether A_teth[h] = 0.25 * I_3 + N(0, 0.05), b_mix = 0
        fn(b.off_a_teth, hs * 9, 0.05f);
        for (int h = 0; h < hs; ++h) {
          p[static_cast<size_t>(b.off_a_teth + h * 9 + 0)] += 0.25f;
          p[static_cast<size_t>(b.off_a_teth + h * 9 + 4)] += 0.25f;
          p[static_cast<size_t>(b.off_a_teth + h * 9 + 8)] += 0.25f;
        }
      }
    }
  }

  if (!sp.IsLlg()) {
    fill(sp.off_alpha_a, sp.K * D, resid_scale);
    fill(sp.off_alpha_m, sp.K * D, resid_scale);
    fill(sp.off_g_fin,   D, 1.0f);
    if (sp.IsCayleyRes()) {
      // Unconstrained signed SO(3) Cayley precession init: c_om = om_raw = 0.15f
      fill(sp.off_om_a, sp.K * hs, 0.15f);
      fill(sp.off_om_m, sp.K * hs, 0.15f);
    }
  } else if (sp.UsesPoincareBall()) {
    // Type 13 (poincare_h3 v2), Type 14 (poincare_wcycle), Type 15 (poincare_wcycle_l2): 3D Poincare Ball B^3_{c_h}
    //   flq_a = 0.25f; flq_m = 0.25f (t13) OR 0.25f*min(1, sqrt(48/D)) (t14/t15 #460 fan-in cure!)
    //   g_fin = 1.25f, c_h = 0.25*sigmoid(kap) -> kap_init = 0.0f => c_0 = 0.125f!
    //   s_a[K], s_m[K] = smooth descending geometric ramp 1.30 -> 0.80 (k=0..K-1)
    const float flq_m_init = sp.HasMacroWCycle()
        ? (0.25f * std::min(1.0f, std::sqrt(48.0f / float(std::max(1, D)))))
        : 0.25f;
    fill(sp.off_flq_a, sp.K * D, 0.25f);
    fill(sp.off_flq_m, sp.K * D, flq_m_init);
    fill(sp.off_g_fin, D,        gain_init);
    fill(sp.off_kap,   hs,       0.0f);
    for (int k = 0; k < sp.K; ++k) {
      const float sk = (sp.K > 1)
          ? (1.30f * std::pow(0.80f / 1.30f, float(k) / float(sp.K - 1)))
          : 1.0f;
      p[static_cast<size_t>(sp.off_sa + k)] = sk;
      p[static_cast<size_t>(sp.off_sm + k)] = sk;
    }
    if (sp.HasMacroWCycle()) {
      if (sp.HasSharedMacroQkv()) {
        fill(sp.off_g_mqkv, 3 * Da, 1.0f);
      } else {
        fn(sp.off_w_mqkv, 3 * Da * D, 1.0f / std::sqrt(float(D)));
        fn(sp.off_w_mo,   D * Da,     0.7071f / std::sqrt(float(Da)));
      }
      fn(sp.off_e_mac,  sp.H * sp.macro_bins, 0.05f);
      fill(sp.off_g_mac,     D,              1.25f);
      for (int t = 0; t < sp.K_m; ++t) {
        const float sm = (sp.K_m > 1)
            ? (1.20f * std::pow(0.85f / 1.20f, float(t) / float(sp.K_m - 1)))
            : 1.0f;
        p[static_cast<size_t>(sp.off_s_mac + t)] = sm;
      }
      fill(sp.off_flq_mac,   sp.K_m * D,     0.25f);
      fill(sp.off_kap_mac,   hs,             0.0f);
      fill(sp.off_flq_fb,    D,              0.20f);
      fill(sp.off_flq_r2,    D,              0.35f);
      fill(sp.off_g_fin_mac, D,              1.0f);
      fill(sp.off_g_pm,      D,              0.25f);
    }
  } else if (sp.IsMobiusS2()) {
    // Type 12 (mobius_s2): pure hyperbolic SO^+(3,1) Mobius boost (om=0, gam=1.0 exact!)
    //   ONLY signed per-tick Floquet field tensor flq = 0.25f, final unit-RMS gain = sqrt(3)!
    fill(sp.off_flq_a, sp.K * D, 0.25f);
    fill(sp.off_flq_m, sp.K * D, 0.25f);
    fill(sp.off_g_fin, D,        gain_init);
  } else if (sp.IsFloquetS2()) {
    // Type 10 (floquet_s2_spinor): signed c_om = 0.25f, unchoked gam_0 = 0.60f,
    // signed per-tick Floquet field tensor flq = 1.0f, final unit-RMS gain = sqrt(3)!
    const float gam_init = std::log(0.60f / (kCtrlGamMax - 0.60f));
    fill(sp.off_om_a,  sp.K * hs, 0.25f);
    fill(sp.off_gam_a, sp.K * hs, gam_init);
    fill(sp.off_om_m,  sp.K * hs, 0.25f);
    fill(sp.off_gam_m, sp.K * hs, gam_init);
    fill(sp.off_flq_a, sp.K * D,  1.0f);
    fill(sp.off_flq_m, sp.K * D,  1.0f);
    fill(sp.off_g_fin, D,         gain_init);
  } else {
    // Unchoked LLG schedule init (4,5,6,8,9): c_om = softplus(om_raw) ~ 0.35, gam = 2*sig(gam_raw) ~ 0.15
    const float om_init  = std::log(std::expm1(0.35f));
    const float gam_init = std::log(0.15f / (kCtrlGamMax - 0.15f));
    fill(sp.off_om_a,  sp.K * hs, om_init);
    fill(sp.off_gam_a, sp.K * hs, gam_init);
    fill(sp.off_om_m,  sp.K * hs, om_init);
    fill(sp.off_gam_m, sp.K * hs, gam_init);
    if (sp.IsWeyl()) {
      // Relativistic Doppler radius exponent init: rho_raw = 0.0f => beta_r = sigmoid(0) = 0.5f
      fill(sp.off_rho_a, sp.K * hs, 0.0f);
      fill(sp.off_rho_m, sp.K * hs, 0.0f);
    }
  }

  // Readout init (matches MgWarmSpinorSpecW2::InitParams!)
  const auto& g = sp.game;
  if (g.IsBilinear()) {
    fn(sp.off_wfrom, g.pol_rank * D, 0.5f / std::sqrt(float(D)));
    fn(sp.off_wto,   g.pol_rank * D, 0.5f / std::sqrt(float(D)));
    fn(sp.off_wbf,   D, 0.35f / std::sqrt(float(D)));
    fn(sp.off_wbt,   D, 0.35f / std::sqrt(float(D)));
  } else {
    fn(sp.off_wpol, D, 1.0f / std::sqrt(float(D)));
    fn(sp.off_upol, g.pol_rank * D, 0.25f / std::sqrt(float(D)));
    fn(sp.off_vpol, g.pol_rank * D, 0.25f / std::sqrt(float(D)));
    fn(sp.off_vgap, g.pol_rank * g.C_in, 0.15f);
    if (g.HasPass()) fn(sp.off_wpass, D, 0.5f / std::sqrt(float(D)));
  }
  const int feat_dim = sp.FeatDim();
  if (sp.val_head_mode == 0) {
    fn(sp.off_wval, feat_dim, 0.5f / std::sqrt(float(feat_dim)));
    fn(sp.off_wmar, feat_dim, 0.5f / std::sqrt(float(feat_dim)));
  } else if (sp.val_head_mode == 1) {
    fn(sp.off_wwdl, 3 * feat_dim, 0.5f / std::sqrt(float(feat_dim)));
  } else {
    fn(sp.off_wvh,  sp.val_hid * feat_dim, 1.0f / std::sqrt(float(feat_dim)));
    fn(sp.off_wwdl, 3 * sp.val_hid,        0.5f / std::sqrt(float(sp.val_hid)));
  }
  if (g.n_promo > 0) {
    fn(sp.off_wpromo, g.n_promo * feat_dim, 0.35f / std::sqrt(float(feat_dim)));
    if (sp.promo_mode == 1) {
      fn(sp.off_wpromo_from, g.n_promo * D, 0.25f / std::sqrt(float(D)));
      fn(sp.off_wpromo_to,   g.n_promo * D, 0.25f / std::sqrt(float(D)));
    }
  }
  return p;
}

// -----------------------------------------------------------------------------
// Zero-Shot Board-Geometry Transfer (e.g., Hex 9x9 <-> Hex 11x11!)
//   Valid for ALL pure-conv models (2, 3, 5) AND ALL 2D Loxo-Rel models (0, 1, 4, 6, 7)!
// -----------------------------------------------------------------------------
inline void CtrlAdaptBoardGeometry(CtrlSpec& sp, uint32_t new_game_id) {
  if (sp.HasRelAttn() && !sp.use_loxo_rel) {
    throw std::runtime_error(
        "CtrlAdaptBoardGeometry: E_rel attention model depends on rel_bins; requires use_loxo_rel=true");
  }
  CtrlGameSpec ng = MakeCtrlGameSpec(new_game_id);
  if (ng.C_in != sp.game.C_in || ng.policy_mode != sp.game.policy_mode ||
      ng.pol_rank != sp.game.pol_rank || ng.n_promo != sp.game.n_promo) {
    throw std::runtime_error(
        "CtrlAdaptBoardGeometry: incompatible game head/input spec (" +
        sp.game.name + " -> " + ng.name + ")");
  }
  ng.margin_scale = sp.game.margin_scale;
  const int old_total = sp.total_params;
  sp.game = ng;
  sp.BuildLayout();
  if (sp.total_params != old_total) {
    throw std::runtime_error(
        "CtrlAdaptBoardGeometry: total_params changed (" + std::to_string(old_total) +
        " -> " + std::to_string(sp.total_params) + ")");
  }
}

// -----------------------------------------------------------------------------
// Locked Maximized Iso-Byte Preset Factory (98.0%–99.99% of Cap!)
//   target_kib: 32 (Go9 / Hex9 / Hex11), 60 (Chess 60 KiB), 130 (Chess 130 KiB)
//   use_loxo_rel: when true (and HasRelAttn()), replaces E_rel[H, rel_bins] with
//                 4*H bytes of 2D Loxo-Rel (raw_a, raw_b) and automatically
//                 reinvests EVERY freed byte into wider even d_ff!
// -----------------------------------------------------------------------------
inline CtrlSpec MakeIsoByteCtrlPreset(uint32_t ctrl_type, uint32_t game_id, int target_kib,
                                      bool use_loxo_rel = false) {
  CtrlSpec sp;
  sp.game = MakeCtrlGameSpec(game_id);
  sp.ctrl_type = ctrl_type;

  // Match exact Wave 3b Spinor readout heads per game!
  if (game_id == kGameGo9) {
    sp.val_head_mode = 1; sp.val_hid = 0; sp.promo_mode = 0;  // WDL3A
  } else if (game_id == kGameHex9 || game_id == kGameHex11) {
    sp.val_head_mode = 0; sp.val_hid = 0; sp.promo_mode = 0;  // tanh-MSE
  } else if (game_id == kGameChess) {
    sp.val_head_mode = 2; sp.val_hid = 16; sp.promo_mode = 1; // WDL3B hv=16 + site promo
  } else {
    sp.val_head_mode = 0; sp.val_hid = 0; sp.promo_mode = 0;
  }

  sp.D = 0;
  if (game_id == kGameGo9 && target_kib == 16) {
    if (ctrl_type == kCtrlWtRelVit)        { sp.L=1; sp.K=8; sp.D=32; sp.H=4;  sp.d_h_attn=0; sp.d_ff=94;  sp.se_r=0;  }
    if (ctrl_type == kCtrlHybridConvVit)   { sp.L=1; sp.K=8; sp.D=30; sp.H=3;  sp.d_h_attn=8; sp.d_ff=78;  sp.se_r=12; }
    if (ctrl_type == kCtrlMobiusS2)        { sp.L=1; sp.K=8; sp.D=30; sp.H=3;  sp.d_h_attn=8; sp.d_ff=76;  sp.se_r=12; }
    if (ctrl_type == kCtrlPoincareH3)      { sp.L=1; sp.K=8; sp.D=30; sp.H=3;  sp.d_h_attn=8; sp.d_ff=78;  sp.se_r=12; }
  } else if (game_id == kGameGo9 && target_kib == 32) {
    if (ctrl_type == kCtrlWtRelVit)        { sp.L=1; sp.K=8; sp.D=48; sp.H=6;  sp.d_h_attn=0; sp.d_ff=128; sp.se_r=0;  }
    if (ctrl_type == kCtrlUntiedRelVit)    { sp.L=6; sp.K=6; sp.D=24; sp.H=2;  sp.d_h_attn=0; sp.d_ff=32;  sp.se_r=0;  }
    if (ctrl_type == kCtrlResNetSE)        { sp.L=6; sp.K=6; sp.D=16; sp.H=0;  sp.d_h_attn=0; sp.d_ff=40;  sp.se_r=8;  }
    if (ctrl_type == kCtrlWtResNetSE)      { sp.L=1; sp.K=8; sp.D=40; sp.H=0;  sp.d_h_attn=0; sp.d_ff=88;  sp.se_r=16; }
    if (ctrl_type == kCtrlLlgRelVit)       { sp.L=1; sp.K=8; sp.D=48; sp.H=6;  sp.d_h_attn=0; sp.d_ff=132; sp.se_r=0;  }
    if (ctrl_type == kCtrlLlgResNetSE)     { sp.L=1; sp.K=8; sp.D=42; sp.H=0;  sp.d_h_attn=0; sp.d_ff=72;  sp.se_r=16; }
    if (ctrl_type == kCtrlSpinorMax)       { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=106; sp.se_r=16; }
    if (ctrl_type == kCtrlHybridConvVit)   { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=102; sp.se_r=16; }
    if (ctrl_type == kCtrlWeylSpinorMax)   { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=102; sp.se_r=16; }
    if (ctrl_type == kCtrlS7SpinorMax)     { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=112; sp.se_r=16; }
    if (ctrl_type == kCtrlFloquetS2Spinor) { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=94;  sp.se_r=16; }
    if (ctrl_type == kCtrlCayleyResSpinor) { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=100; sp.se_r=16; }
    if (ctrl_type == kCtrlMobiusS2)        { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=102; sp.se_r=16; }
    if (ctrl_type == kCtrlPoincareH3)      { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=102; sp.se_r=16; }
    if (ctrl_type == kCtrlPoincareWCycle)  { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=52;  sp.se_r=16; }
    if (ctrl_type == kCtrlPoincareWCycleL2){ sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=100; sp.se_r=16; }
  } else if (game_id == kGameGo9 && target_kib == 130) {
    if (ctrl_type == kCtrlWtRelVit)        { sp.L=1; sp.K=8; sp.D=96; sp.H=12; sp.d_h_attn=0; sp.d_ff=300; sp.se_r=0;  }
    if (ctrl_type == kCtrlHybridConvVit)   { sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=268; sp.se_r=24; }
    if (ctrl_type == kCtrlMobiusS2)        { sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=266; sp.se_r=24; }
    if (ctrl_type == kCtrlPoincareH3)      { sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=268; sp.se_r=24; }
  } else if (game_id == kGameHex9 && target_kib == 16) {
    if (ctrl_type == kCtrlWtRelVit)        { sp.L=1; sp.K=8; sp.D=32; sp.H=4;  sp.d_h_attn=0; sp.d_ff=92;  sp.se_r=0;  }
    if (ctrl_type == kCtrlHybridConvVit)   { sp.L=1; sp.K=8; sp.D=30; sp.H=3;  sp.d_h_attn=8; sp.d_ff=76;  sp.se_r=12; }
    if (ctrl_type == kCtrlMobiusS2)        { sp.L=1; sp.K=8; sp.D=30; sp.H=3;  sp.d_h_attn=8; sp.d_ff=76;  sp.se_r=12; }
    if (ctrl_type == kCtrlPoincareH3)      { sp.L=1; sp.K=8; sp.D=30; sp.H=3;  sp.d_h_attn=8; sp.d_ff=76;  sp.se_r=12; }
  } else if (game_id == kGameHex9 && target_kib == 32) {
    if (ctrl_type == kCtrlWtRelVit)        { sp.L=1; sp.K=8; sp.D=48; sp.H=6;  sp.d_h_attn=0; sp.d_ff=128; sp.se_r=0;  }
    if (ctrl_type == kCtrlUntiedRelVit)    { sp.L=6; sp.K=6; sp.D=24; sp.H=3;  sp.d_h_attn=0; sp.d_ff=28;  sp.se_r=0;  }
    if (ctrl_type == kCtrlResNetSE)        { sp.L=6; sp.K=6; sp.D=16; sp.H=0;  sp.d_h_attn=0; sp.d_ff=40;  sp.se_r=8;  }
    if (ctrl_type == kCtrlWtResNetSE)      { sp.L=1; sp.K=8; sp.D=40; sp.H=0;  sp.d_h_attn=0; sp.d_ff=72;  sp.se_r=32; }
    if (ctrl_type == kCtrlLlgRelVit)       { sp.L=1; sp.K=8; sp.D=48; sp.H=6;  sp.d_h_attn=0; sp.d_ff=130; sp.se_r=0;  }
    if (ctrl_type == kCtrlLlgResNetSE)     { sp.L=1; sp.K=8; sp.D=42; sp.H=0;  sp.d_h_attn=0; sp.d_ff=76;  sp.se_r=16; }
    if (ctrl_type == kCtrlSpinorMax)       { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=106; sp.se_r=16; }
    if (ctrl_type == kCtrlHybridConvVit)   { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=102; sp.se_r=16; }
    if (ctrl_type == kCtrlWeylSpinorMax)   { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=102; sp.se_r=16; }
    if (ctrl_type == kCtrlS7SpinorMax)     { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=110; sp.se_r=16; }
    if (ctrl_type == kCtrlFloquetS2Spinor) { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=92;  sp.se_r=16; }
    if (ctrl_type == kCtrlCayleyResSpinor) { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=98;  sp.se_r=16; }
    if (ctrl_type == kCtrlMobiusS2)        { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=100; sp.se_r=16; }
    if (ctrl_type == kCtrlPoincareH3)      { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=102; sp.se_r=16; }
    if (ctrl_type == kCtrlPoincareWCycle)  { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=50;  sp.se_r=16; }
    if (ctrl_type == kCtrlPoincareWCycleL2){ sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=98;  sp.se_r=16; }
  } else if (game_id == kGameHex9 && target_kib == 130) {
    if (ctrl_type == kCtrlWtRelVit)        { sp.L=1; sp.K=8; sp.D=96; sp.H=12; sp.d_h_attn=0; sp.d_ff=298; sp.se_r=0;  }
    if (ctrl_type == kCtrlHybridConvVit)   { sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=268; sp.se_r=24; }
    if (ctrl_type == kCtrlMobiusS2)        { sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=266; sp.se_r=24; }
    if (ctrl_type == kCtrlPoincareH3)      { sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=266; sp.se_r=24; }
  } else if (game_id == kGameHex11 && target_kib == 32) {
    if (ctrl_type == kCtrlWtRelVit)        { sp.L=1; sp.K=8; sp.D=48; sp.H=6;  sp.d_h_attn=0; sp.d_ff=124; sp.se_r=0;  }
    if (ctrl_type == kCtrlUntiedRelVit)    { sp.L=6; sp.K=6; sp.D=24; sp.H=3;  sp.d_h_attn=0; sp.d_ff=24;  sp.se_r=0;  }
    if (ctrl_type == kCtrlResNetSE)        { sp.L=6; sp.K=6; sp.D=16; sp.H=0;  sp.d_h_attn=0; sp.d_ff=40;  sp.se_r=8;  }
    if (ctrl_type == kCtrlWtResNetSE)      { sp.L=1; sp.K=8; sp.D=40; sp.H=0;  sp.d_h_attn=0; sp.d_ff=72;  sp.se_r=32; }
    if (ctrl_type == kCtrlLlgRelVit)       { sp.L=1; sp.K=8; sp.D=48; sp.H=6;  sp.d_h_attn=0; sp.d_ff=128; sp.se_r=0;  }
    if (ctrl_type == kCtrlLlgResNetSE)     { sp.L=1; sp.K=8; sp.D=42; sp.H=0;  sp.d_h_attn=0; sp.d_ff=76;  sp.se_r=16; }
    if (ctrl_type == kCtrlSpinorMax)       { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=102; sp.se_r=16; }
    if (ctrl_type == kCtrlHybridConvVit)   { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=100; sp.se_r=16; }
    if (ctrl_type == kCtrlWeylSpinorMax)   { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=100; sp.se_r=16; }
    if (ctrl_type == kCtrlS7SpinorMax)     { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=108; sp.se_r=16; }
    if (ctrl_type == kCtrlFloquetS2Spinor) { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=90;  sp.se_r=16; }
    if (ctrl_type == kCtrlCayleyResSpinor) { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=96;  sp.se_r=16; }
    if (ctrl_type == kCtrlMobiusS2)        { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=98;  sp.se_r=16; }
    if (ctrl_type == kCtrlPoincareH3)      { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=100; sp.se_r=16; }
    if (ctrl_type == kCtrlPoincareWCycle)  { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=48;  sp.se_r=16; }
    if (ctrl_type == kCtrlPoincareWCycleL2){ sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=94;  sp.se_r=16; }
  } else if (game_id == kGameChess && target_kib == 32) {
    if (ctrl_type == kCtrlWtRelVit)        { sp.L=1; sp.K=8; sp.D=48; sp.H=6;  sp.d_h_attn=0; sp.d_ff=100; sp.se_r=0;  }
    if (ctrl_type == kCtrlHybridConvVit)   { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=74;  sp.se_r=16; }
    if (ctrl_type == kCtrlMobiusS2)        { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=74;  sp.se_r=16; }
    if (ctrl_type == kCtrlPoincareH3)      { sp.L=1; sp.K=8; sp.D=48; sp.H=4;  sp.d_h_attn=8; sp.d_ff=74;  sp.se_r=16; }
  } else if (game_id == kGameChess && target_kib == 60) {
    if (ctrl_type == kCtrlWtRelVit)        { sp.L=1; sp.K=8; sp.D=64; sp.H=8;  sp.d_h_attn=0; sp.d_ff=172; sp.se_r=0;  }
    if (ctrl_type == kCtrlUntiedRelVit)    { sp.L=6; sp.K=6; sp.D=32; sp.H=4;  sp.d_h_attn=0; sp.d_ff=44;  sp.se_r=0;  }
    if (ctrl_type == kCtrlResNetSE)        { sp.L=5; sp.K=5; sp.D=24; sp.H=0;  sp.d_h_attn=0; sp.d_ff=48;  sp.se_r=16; }
    if (ctrl_type == kCtrlWtResNetSE)      { sp.L=1; sp.K=8; sp.D=48; sp.H=0;  sp.d_h_attn=0; sp.d_ff=128; sp.se_r=32; }
    if (ctrl_type == kCtrlLlgRelVit)       { sp.L=1; sp.K=8; sp.D=72; sp.H=9;  sp.d_h_attn=0; sp.d_ff=128; sp.se_r=0;  }
    if (ctrl_type == kCtrlLlgResNetSE)     { sp.L=1; sp.K=8; sp.D=48; sp.H=0;  sp.d_h_attn=0; sp.d_ff=132; sp.se_r=32; }
    if (ctrl_type == kCtrlSpinorMax)       { sp.L=1; sp.K=8; sp.D=60; sp.H=6;  sp.d_h_attn=8; sp.d_ff=164; sp.se_r=16; }
    if (ctrl_type == kCtrlHybridConvVit)   { sp.L=1; sp.K=8; sp.D=60; sp.H=6;  sp.d_h_attn=8; sp.d_ff=162; sp.se_r=16; }
    if (ctrl_type == kCtrlWeylSpinorMax)   { sp.L=1; sp.K=8; sp.D=60; sp.H=6;  sp.d_h_attn=8; sp.d_ff=160; sp.se_r=16; }
    if (ctrl_type == kCtrlS7SpinorMax)     { sp.L=1; sp.K=8; sp.D=64; sp.H=6;  sp.d_h_attn=8; sp.d_ff=148; sp.se_r=16; }
    if (ctrl_type == kCtrlFloquetS2Spinor) { sp.L=1; sp.K=8; sp.D=60; sp.H=6;  sp.d_h_attn=8; sp.d_ff=152; sp.se_r=16; }
    if (ctrl_type == kCtrlCayleyResSpinor) { sp.L=1; sp.K=8; sp.D=60; sp.H=6;  sp.d_h_attn=8; sp.d_ff=158; sp.se_r=16; }
    if (ctrl_type == kCtrlMobiusS2)        { sp.L=1; sp.K=8; sp.D=60; sp.H=6;  sp.d_h_attn=8; sp.d_ff=160; sp.se_r=16; }
    if (ctrl_type == kCtrlPoincareH3)      { sp.L=1; sp.K=8; sp.D=60; sp.H=6;  sp.d_h_attn=8; sp.d_ff=160; sp.se_r=16; }
    if (ctrl_type == kCtrlPoincareWCycle)  { sp.L=1; sp.K=8; sp.D=60; sp.H=6;  sp.d_h_attn=8; sp.d_ff=82;  sp.se_r=16; }
    if (ctrl_type == kCtrlPoincareWCycleL2){ sp.L=1; sp.K=8; sp.D=60; sp.H=6;  sp.d_h_attn=8; sp.d_ff=150; sp.se_r=16; }
  } else if (game_id == kGameChess && target_kib == 130) {
    if (ctrl_type == kCtrlWtRelVit)        { sp.L=1; sp.K=8; sp.D=96; sp.H=12; sp.d_h_attn=0; sp.d_ff=272; sp.se_r=0;  }
    if (ctrl_type == kCtrlUntiedRelVit)    { sp.L=6; sp.K=6; sp.D=48; sp.H=4;  sp.d_h_attn=0; sp.d_ff=72;  sp.se_r=0;  }
    if (ctrl_type == kCtrlResNetSE)        { sp.L=6; sp.K=6; sp.D=32; sp.H=0;  sp.d_h_attn=0; sp.d_ff=76;  sp.se_r=24; }
    if (ctrl_type == kCtrlWtResNetSE)      { sp.L=1; sp.K=8; sp.D=80; sp.H=0;  sp.d_h_attn=0; sp.d_ff=164; sp.se_r=32; }
    if (ctrl_type == kCtrlLlgRelVit)       { sp.L=1; sp.K=8; sp.D=96; sp.H=12; sp.d_h_attn=0; sp.d_ff=272; sp.se_r=0;  }
    if (ctrl_type == kCtrlLlgResNetSE)     { sp.L=1; sp.K=8; sp.D=78; sp.H=0;  sp.d_h_attn=0; sp.d_ff=188; sp.se_r=32; }
    if (ctrl_type == kCtrlSpinorMax)       { sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=244; sp.se_r=24; }
    if (ctrl_type == kCtrlHybridConvVit)   { sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=240; sp.se_r=24; }
    if (ctrl_type == kCtrlWeylSpinorMax)   { sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=240; sp.se_r=24; }
    if (ctrl_type == kCtrlS7SpinorMax)     { sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=250; sp.se_r=24; }
    if (ctrl_type == kCtrlFloquetS2Spinor) { sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=230; sp.se_r=24; }
    if (ctrl_type == kCtrlCayleyResSpinor) { sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=238; sp.se_r=24; }
    if (ctrl_type == kCtrlMobiusS2)        { sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=240; sp.se_r=24; }
    if (ctrl_type == kCtrlPoincareH3)      { sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=240; sp.se_r=24; }
    if (ctrl_type == kCtrlPoincareWCycle)  { sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=140; sp.se_r=24; }
    if (ctrl_type == kCtrlPoincareWCycleL2){ sp.L=1; sp.K=8; sp.D=96; sp.H=8;  sp.d_h_attn=8; sp.d_ff=230; sp.se_r=24; }
  } else if (game_id == kGameChess && target_kib == 256) {
    if (ctrl_type == kCtrlWtRelVit)        { sp.L=1; sp.K=8; sp.D=144; sp.H=12; sp.d_h_attn=0; sp.d_ff=356; sp.se_r=0;  }
    if (ctrl_type == kCtrlHybridConvVit)   { sp.L=1; sp.K=8; sp.D=144; sp.H=12; sp.d_h_attn=8; sp.d_ff=316; sp.se_r=32; }
    if (ctrl_type == kCtrlMobiusS2)        { sp.L=1; sp.K=8; sp.D=144; sp.H=12; sp.d_h_attn=8; sp.d_ff=316; sp.se_r=32; }
    if (ctrl_type == kCtrlPoincareH3)      { sp.L=1; sp.K=8; sp.D=144; sp.H=12; sp.d_h_attn=8; sp.d_ff=316; sp.se_r=32; }
    if (ctrl_type == kCtrlPoincareWCycle)  { sp.L=1; sp.K=8; sp.D=144; sp.H=12; sp.d_h_attn=8; sp.d_ff=174; sp.se_r=32; }
    if (ctrl_type == kCtrlPoincareWCycleL2){ sp.L=1; sp.K=8; sp.D=144; sp.H=12; sp.d_h_attn=8; sp.d_ff=306; sp.se_r=32; }
  }
  if (sp.D == 0) {
    throw std::runtime_error("Unsupported preset (ctrl=" + std::string(CtrlArchName(ctrl_type)) +
                             ", game_id=" + std::to_string(game_id) +
                             ", target_kib=" + std::to_string(target_kib) + ")");
  }

  sp.use_loxo_rel = use_loxo_rel && sp.HasRelAttn();
  sp.BuildLayout();
  if (sp.use_loxo_rel) {
    const size_t cap_bytes = size_t(target_kib) * 1024u;
    if ((sp.d_ff & 1) != 0) {
      sp.d_ff -= 1;
      sp.BuildLayout();
    }
    while (true) {
      CtrlSpec cand = sp;
      cand.d_ff += 2;
      cand.BuildLayout();
      if (CtrlExactInt8Bytes(cand, true) <= cap_bytes) {
        sp = std::move(cand);
      } else {
        break;
      }
    }
  }
  return sp;
}

// -----------------------------------------------------------------------------
// Locked `.ctrl1` v1 Binary Checkpoint Save / Load (120B Header + Flat FP32 Payload)
// -----------------------------------------------------------------------------
inline void SaveCtrl1(const std::string& path, const CtrlSpec& sp,
                      const std::vector<float>& params) {
  if (int(params.size()) != sp.total_params) {
    throw std::runtime_error("SaveCtrl1: params.size() != sp.total_params");
  }
  const auto parent = std::filesystem::path(path).parent_path();
  if (!parent.empty()) std::filesystem::create_directories(parent);
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot write CTRL1 ckpt: " + path);

  f.write(kCtrl1Magic, 8);
  const uint32_t ver = kCtrl1Version;
  f.write(reinterpret_cast<const char*>(&ver), 4);

  const auto& g = sp.game;
  const uint32_t ghdr[14] = {
      g.game_id, uint32_t(g.R), uint32_t(g.C), uint32_t(g.Rm), uint32_t(g.Cm),
      uint32_t(g.C_in), uint32_t(g.sym_mode), uint32_t(g.macro_sym_mode),
      uint32_t(g.rel_bins), uint32_t(g.macro_rel_bins), g.policy_mode,
      uint32_t(g.pol_rank), uint32_t(g.n_actions), uint32_t(g.n_promo)
  };
  f.write(reinterpret_cast<const char*>(ghdr), sizeof(ghdr));
  f.write(reinterpret_cast<const char*>(&g.margin_scale), sizeof(float));

  const uint32_t flags = (sp.stem_3x3 ? kCtrlFlagStem3x3 : 0u)
                       | (sp.prequantized ? kCtrlFlagPrequant : 0u)
                       | (sp.opt_used_mp2s ? kCtrlFlagOptMp2s : 0u)
                       | (sp.use_loxo_rel ? kCtrlFlagLoxoRel2D : 0u)
                       | ((uint32_t(std::clamp(sp.d_h_attn, 0, 255)) & 0xFFu) << 8);
  const uint32_t chdr[12] = {
      sp.ctrl_type,
      uint32_t(sp.D),
      uint32_t(sp.H),
      uint32_t(sp.d_ff),
      uint32_t(sp.L),
      uint32_t(sp.K),
      uint32_t(sp.se_r),
      uint32_t(sp.val_head_mode),
      uint32_t(sp.val_hid),
      uint32_t(sp.promo_mode),
      flags,
      uint32_t(sp.total_params)
  };
  f.write(reinterpret_cast<const char*>(chdr), sizeof(chdr));
  f.write(reinterpret_cast<const char*>(params.data()),
          static_cast<std::streamsize>(params.size() * sizeof(float)));
  if (!f) throw std::runtime_error("Write failed on CTRL1 ckpt: " + path);
}

inline void LoadCtrl1(const std::string& path, CtrlSpec& sp, std::vector<float>& params) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("Cannot open CTRL1 ckpt: " + path);

  char magic[8]{};
  f.read(magic, 8);
  if (!f || std::memcmp(magic, kCtrl1Magic, 8) != 0) {
    throw std::runtime_error("Bad CTRL1 magic: " + path);
  }
  uint32_t ver = 0;
  f.read(reinterpret_cast<char*>(&ver), 4);
  if (!f || ver != kCtrl1Version) {
    throw std::runtime_error("Unsupported CTRL1 version: " + std::to_string(ver));
  }

  uint32_t ghdr[14]{};
  f.read(reinterpret_cast<char*>(ghdr), sizeof(ghdr));
  float mscale = 1.0f;
  f.read(reinterpret_cast<char*>(&mscale), sizeof(float));
  uint32_t chdr[12]{};
  f.read(reinterpret_cast<char*>(chdr), sizeof(chdr));
  if (!f) throw std::runtime_error("Truncated CTRL1 header: " + path);

  sp = CtrlSpec{};
  sp.game = MakeCtrlGameSpec(ghdr[0]);
  sp.game.R              = int(ghdr[1]);
  sp.game.C              = int(ghdr[2]);
  sp.game.N              = sp.game.R * sp.game.C;
  sp.game.Rm             = int(ghdr[3]);
  sp.game.Cm             = int(ghdr[4]);
  sp.game.C_in           = int(ghdr[5]);
  sp.game.sym_mode       = int(ghdr[6]);
  sp.game.macro_sym_mode = int(ghdr[7]);
  sp.game.rel_bins       = int(ghdr[8]);
  sp.game.macro_rel_bins = int(ghdr[9]);
  sp.game.policy_mode    = ghdr[10];
  sp.game.pol_rank       = int(ghdr[11]);
  sp.game.n_actions      = int(ghdr[12]);
  sp.game.n_promo        = int(ghdr[13]);
  sp.game.margin_scale   = mscale;

  sp.ctrl_type     = chdr[0];
  sp.D             = int(chdr[1]);
  sp.H             = int(chdr[2]);
  sp.d_ff          = int(chdr[3]);
  sp.L             = int(chdr[4]);
  sp.K             = int(chdr[5]);
  sp.se_r          = int(chdr[6]);
  sp.val_head_mode = int(chdr[7]);
  sp.val_hid       = int(chdr[8]);
  sp.promo_mode    = int(chdr[9]);
  const uint32_t flags = chdr[10];
  sp.stem_3x3      = (flags & kCtrlFlagStem3x3) != 0u;
  sp.prequantized  = (flags & kCtrlFlagPrequant) != 0u;
  sp.opt_used_mp2s = (flags & kCtrlFlagOptMp2s) != 0u;
  sp.use_loxo_rel  = (flags & kCtrlFlagLoxoRel2D) != 0u;
  sp.d_h_attn      = int((flags >> 8) & 0xFFu);
  const int file_params = int(chdr[11]);

  sp.BuildLayout();
  if (file_params != sp.total_params) {
    throw std::runtime_error("CTRL1 param count mismatch: file=" + std::to_string(file_params) +
                             " vs layout=" + std::to_string(sp.total_params));
  }

  params.resize(static_cast<size_t>(sp.total_params));
  f.read(reinterpret_cast<char*>(params.data()),
         static_cast<std::streamsize>(params.size() * sizeof(float)));
  if (!f) throw std::runtime_error("Truncated CTRL1 payload: " + path);
}

// -----------------------------------------------------------------------------
// Bit-Exact Host Reference Forward Oracle (FP32 or Per-Row INT8 + FP16-1D)
//   Use to verify BOTH `mg_ctrl_shootout` AND `CtrlGpuEvaluator` to < 1e-4!
// -----------------------------------------------------------------------------
namespace detail {

inline float Sigf(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float Spf(float x) noexcept { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }
inline float Siluf(float x) noexcept { return x * Sigf(x); }

// Exact Cayley SO(3) rotation + analytical backward (bit-identical to mg_kernels_v4_w2.cuh)
inline void Rot3Fwd(const float v[3], const float s[3], float y[3]) noexcept {
  const float d = 1.0f / (1.0f + v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
  const float a0 = v[1]*s[2] - v[2]*s[1];
  const float a1 = v[2]*s[0] - v[0]*s[2];
  const float a2 = v[0]*s[1] - v[1]*s[0];
  const float b0 = v[1]*a2 - v[2]*a1;
  const float b1 = v[2]*a0 - v[0]*a2;
  const float b2 = v[0]*a1 - v[1]*a0;
  y[0] = s[0] + 2.0f * d * (a0 + b0);
  y[1] = s[1] + 2.0f * d * (a1 + b1);
  y[2] = s[2] + 2.0f * d * (a2 + b2);
}

inline void Rot3BwdAdd(const float v[3], const float s[3], const float gy[3],
                       float gv[3], float gs[3]) noexcept {
  const float d = 1.0f / (1.0f + v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
  const float a[3] = {v[1]*s[2] - v[2]*s[1], v[2]*s[0] - v[0]*s[2], v[0]*s[1] - v[1]*s[0]};
  const float b[3] = {v[1]*a[2] - v[2]*a[1], v[2]*a[0] - v[0]*a[2], v[0]*a[1] - v[1]*a[0]};
  const float gd = 2.0f * (gy[0]*(a[0] + b[0]) + gy[1]*(a[1] + b[1]) + gy[2]*(a[2] + b[2]));
  const float dvd = -2.0f * d * d * gd;
  const float gc[3] = {2.0f * d * gy[0], 2.0f * d * gy[1], 2.0f * d * gy[2]};
  const float gcxv[3] = {gc[1]*v[2] - gc[2]*v[1], gc[2]*v[0] - gc[0]*v[2], gc[0]*v[1] - gc[1]*v[0]};
  const float axgc[3] = {a[1]*gc[2] - a[2]*gc[1], a[2]*gc[0] - a[0]*gc[2], a[0]*gc[1] - a[1]*gc[0]};
  const float ga[3] = {gc[0] + gcxv[0], gc[1] + gcxv[1], gc[2] + gcxv[2]};
  const float gaxv[3] = {ga[1]*v[2] - ga[2]*v[1], ga[2]*v[0] - ga[0]*v[2], ga[0]*v[1] - ga[1]*v[0]};
  const float sxga[3] = {s[1]*ga[2] - s[2]*ga[1], s[2]*ga[0] - s[0]*ga[2], s[0]*ga[1] - s[1]*ga[0]};
  gv[0] += dvd * v[0] + axgc[0] + sxga[0];
  gv[1] += dvd * v[1] + axgc[1] + sxga[1];
  gv[2] += dvd * v[2] + axgc[2] + sxga[2];
  gs[0] += gy[0] + gaxv[0];
  gs[1] += gy[1] + gaxv[1];
  gs[2] += gy[2] + gaxv[2];
}

// Exact Unchoked S^2 PSL(2,C) Pure Cayley SO(3) Precession + Hyperbolic Mobius Boost (`k_halves = 0`)
//   NO artificial u_max clipping wall (fixes #281 100% mix saturation & 20x MLP grad collapse!):
//     r   = c_om * B   => exact SO(3) rotation by 2*atan(c_om*||B||) in [0, pi), smooth rational decay!
//     sig = tanh(0.5f * gam * b) / b  (exact C^\infty Taylor limit at b < 1e-4f -> zero cusp!)
//     c_om = softplus(om_raw) >= 0, gam = 2.0f * sigmoid(gam_raw) in (0, 2.0)
//   => ||p|| = tanh(0.5*gam*b) < 1.0 strictly => den >= 0.25 strictly, ||s_out|| == 1 to 1e-7!
inline float CtrlLlgSig(float gam, float b, float b2) noexcept {
  if (b < 1e-4f) {
    return 0.5f * gam * (1.0f - (1.0f / 12.0f) * gam * gam * b2);
  }
  return std::tanh(0.5f * gam * b) / b;
}

inline void CtrlS2LlgFwd(const float s_in[3], const float B[3],
                         float c_om, float gam, float s_out[3]) noexcept {
  const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
  const float b = std::sqrt(b2);
  const float sig = CtrlLlgSig(gam, b, b2);

  const float r[3] = {c_om * B[0], c_om * B[1], c_om * B[2]};
  float sr[3];
  Rot3Fwd(r, s_in, sr);

  const float px = sig * B[0], py = sig * B[1], pz = sig * B[2];
  const float p2 = px*px + py*py + pz*pz;
  const float p0 = 1.0f + 0.25f * p2;
  const float ps = px*sr[0] + py*sr[1] + pz*sr[2];
  const float c1 = p0 * p0 - p2;
  const float c2 = 2.0f * (ps + p0);
  const float inv_den = 1.0f / ((p0 * p0 + p2) + 2.0f * p0 * ps);
  s_out[0] = (c1 * sr[0] + c2 * px) * inv_den;
  s_out[1] = (c1 * sr[1] + c2 * py) * inv_den;
  s_out[2] = (c1 * sr[2] + c2 * pz) * inv_den;
}

// Exact Analytical Backward for CtrlS2LlgFwd (verified to < 1e-5 vs FP64 central FD across b in [0, 20]!)
//   Note on raw parameter chain rule:
//     g_om_raw  += g_com * sigmoid(om_raw)
//     g_gam_raw += g_gam * gam * (1.0f - 0.5f * gam)   [since gam = 2 * sigmoid(gam_raw)]
inline void CtrlS2LlgBwd(const float s_in[3], const float B[3],
                         float c_om, float gam, const float gy[3],
                         float gs_in[3], float gB_add[3],
                         float& g_com_add, float& g_gam_add) noexcept {
  const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
  const float b = std::sqrt(b2);
  const float u_boost = 0.5f * gam * b;
  const float th = std::tanh(u_boost);
  const float sech2 = 1.0f - th * th;
  const float sig = CtrlLlgSig(gam, b, b2);

  const float r[3] = {c_om * B[0], c_om * B[1], c_om * B[2]};
  float sr[3];
  Rot3Fwd(r, s_in, sr);

  const float p[3] = {sig * B[0], sig * B[1], sig * B[2]};
  const float p2 = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
  const float p0 = 1.0f + 0.25f * p2;
  const float ps = p[0]*sr[0] + p[1]*sr[1] + p[2]*sr[2];
  const float c1 = p0 * p0 - p2;
  const float c2 = 2.0f * (ps + p0);
  const float inv_den = 1.0f / ((p0 * p0 + p2) + 2.0f * p0 * ps);
  const float sout[3] = {(c1*sr[0] + c2*p[0]) * inv_den,
                         (c1*sr[1] + c2*p[1]) * inv_den,
                         (c1*sr[2] + c2*p[2]) * inv_den};

  const float gnum[3] = {inv_den * gy[0], inv_den * gy[1], inv_den * gy[2]};
  const float gden = -inv_den * (gy[0]*sout[0] + gy[1]*sout[1] + gy[2]*sout[2]);
  const float gc1 = gnum[0]*sr[0] + gnum[1]*sr[1] + gnum[2]*sr[2];
  const float gc2 = gnum[0]*p[0]  + gnum[1]*p[1]  + gnum[2]*p[2];
  const float gps = 2.0f * gc2 + 2.0f * p0 * gden;
  const float gp0 = 2.0f * p0 * (gc1 + gden) + 2.0f * gc2 + 2.0f * ps * gden;
  const float gp2 = (-gc1 + gden) + 0.25f * gp0;
  const float gsr[3] = {c1*gnum[0] + gps*p[0], c1*gnum[1] + gps*p[1], c1*gnum[2] + gps*p[2]};
  const float gp[3]  = {c2*gnum[0] + gps*sr[0] + 2.0f*gp2*p[0],
                        c2*gnum[1] + gps*sr[1] + 2.0f*gp2*p[1],
                        c2*gnum[2] + gps*sr[2] + 2.0f*gp2*p[2]};

  // d(sig)/d(gam) = 0.5 * sech^2(0.5*gam*b) [exact for all b >= 0!]
  // d(sig)/d(b^2) = (0.5*gam*sech^2 - sig) / (2*b^2) [limit -(1/24)*gam^3 at b->0!]
  const float gsig = gp[0]*B[0] + gp[1]*B[1] + gp[2]*B[2];
  g_gam_add += 0.5f * sech2 * gsig;
  const float dsig_db2 = (b < 1e-4f)
      ? (-(1.0f / 24.0f) * gam * gam * gam)
      : ((0.5f * gam * sech2 - sig) / (2.0f * b2));
  const float cb_p = 2.0f * dsig_db2 * gsig;
  gB_add[0] += sig * gp[0] + cb_p * B[0];
  gB_add[1] += sig * gp[1] + cb_p * B[1];
  gB_add[2] += sig * gp[2] + cb_p * B[2];

  float gr[3] = {0.0f, 0.0f, 0.0f};
  gs_in[0] = 0.0f; gs_in[1] = 0.0f; gs_in[2] = 0.0f;
  Rot3BwdAdd(r, s_in, gsr, gr, gs_in);
  g_com_add += gr[0]*B[0] + gr[1]*B[1] + gr[2]*B[2];
  gB_add[0] += c_om * gr[0];
  gB_add[1] += c_om * gr[1];
  gB_add[2] += c_om * gr[2];
}

// =============================================================================
// Candidate A (type 8: weyl_spinor_max): Exact SL(2,C) Celestial Light-Cone
//   N^+ = R^+ x S^2 (48/48 full DoF = 0% radial tax!)
//   - Bounded C^\infty Stem: x_0 = (2*tanh(0.5*norm)/norm) * z_0, norm = sqrt(||z_0||^2 + 1e-8)
//   - Per-Tick Relativistic Doppler Radius Update:
//       D_lor  = den / c1 in (1/9, 9) strictly!
//       r_prop = r_in * exp(beta_r * log(D_lor)),  beta_r = sigmoid(rho_raw)
//       r_out  = 2 * r_prop / (1 + r_prop) in (0, 2) strictly!
//       x_out  = r_out * s_out
// =============================================================================
inline void CtrlWeylStemFwd(const float z[3], float x[3]) noexcept {
  const float n2   = z[0]*z[0] + z[1]*z[1] + z[2]*z[2] + kCtrlS0Eps;
  const float norm = std::sqrt(n2);
  const float scale = (norm < 1e-2f)
      ? (1.0f - (1.0f / 12.0f) * n2 + (1.0f / 120.0f) * n2 * n2)
      : (2.0f * std::tanh(0.5f * norm) / norm);
  x[0] = scale * z[0];
  x[1] = scale * z[1];
  x[2] = scale * z[2];
}

inline void CtrlWeylStemBwd(const float z[3], const float gx[3], float gz[3]) noexcept {
  const float n2   = z[0]*z[0] + z[1]*z[1] + z[2]*z[2] + kCtrlS0Eps;
  const float norm = std::sqrt(n2);
  float scale = 0.0f, dscale_dn2 = 0.0f;
  if (norm < 1e-2f) {
    scale      = 1.0f - (1.0f / 12.0f) * n2 + (1.0f / 120.0f) * n2 * n2;
    dscale_dn2 = -(1.0f / 12.0f) + (1.0f / 60.0f) * n2;
  } else {
    const float th    = std::tanh(0.5f * norm);
    const float sech2 = 1.0f - th * th;
    scale             = 2.0f * th / norm;
    dscale_dn2        = (sech2 - scale) / (2.0f * n2);
  }
  const float g_scale = gx[0]*z[0] + gx[1]*z[1] + gx[2]*z[2];
  const float c_n = 2.0f * dscale_dn2 * g_scale;
  gz[0] = scale * gx[0] + c_n * z[0];
  gz[1] = scale * gx[1] + c_n * z[1];
  gz[2] = scale * gx[2] + c_n * z[2];
}

inline void CtrlWeylLlgFwd(const float x_in[3], const float B[3],
                           float c_om, float gam, float beta_r,
                           float x_out[3]) noexcept {
  const float r2 = x_in[0]*x_in[0] + x_in[1]*x_in[1] + x_in[2]*x_in[2] + kCtrlS0Eps;
  const float r_in = std::sqrt(r2);
  const float inv_rin = 1.0f / r_in;
  const float s_in[3] = {x_in[0] * inv_rin, x_in[1] * inv_rin, x_in[2] * inv_rin};

  const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
  const float b = std::sqrt(b2);
  const float sig = CtrlLlgSig(gam, b, b2);

  const float r[3] = {c_om * B[0], c_om * B[1], c_om * B[2]};
  float sr[3];
  Rot3Fwd(r, s_in, sr);

  const float p[3] = {sig * B[0], sig * B[1], sig * B[2]};
  const float p2 = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
  const float p0 = 1.0f + 0.25f * p2;
  const float ps = p[0]*sr[0] + p[1]*sr[1] + p[2]*sr[2];
  const float c1 = p0 * p0 - p2;
  const float c2 = 2.0f * (ps + p0);
  const float den = (p0 * p0 + p2) + 2.0f * p0 * ps;
  const float inv_den = 1.0f / den;
  const float s_out[3] = {(c1 * sr[0] + c2 * p[0]) * inv_den,
                          (c1 * sr[1] + c2 * p[1]) * inv_den,
                          (c1 * sr[2] + c2 * p[2]) * inv_den};

  const float d_lor  = den / c1;
  const float r_prop = r_in * std::exp(beta_r * std::log(d_lor));
  const float r_out  = (2.0f * r_prop) / (1.0f + r_prop);
  x_out[0] = r_out * s_out[0];
  x_out[1] = r_out * s_out[1];
  x_out[2] = r_out * s_out[2];
}

// Exact Analytical Backward for CtrlWeylLlgFwd (verified to < 1e-6 vs FP64 FD!)
//   Raw schedule chain rules:
//     g_om_raw  += g_com   * sigmoid(om_raw)
//     g_gam_raw += g_gam   * gam * (1.0f - 0.5f * gam)
//     g_rho_raw += g_betar * beta_r * (1.0f - beta_r)
inline void CtrlWeylLlgBwd(const float x_in[3], const float B[3],
                           float c_om, float gam, float beta_r,
                           const float gy[3],
                           float gx_in[3], float gB_add[3],
                           float& g_com_add, float& g_gam_add, float& g_betar_add) noexcept {
  const float r2 = x_in[0]*x_in[0] + x_in[1]*x_in[1] + x_in[2]*x_in[2] + kCtrlS0Eps;
  const float r_in = std::sqrt(r2);
  const float inv_rin = 1.0f / r_in;
  const float s_in[3] = {x_in[0] * inv_rin, x_in[1] * inv_rin, x_in[2] * inv_rin};

  const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
  const float b = std::sqrt(b2);
  const float u_boost = 0.5f * gam * b;
  const float th = std::tanh(u_boost);
  const float sech2 = 1.0f - th * th;
  const float sig = CtrlLlgSig(gam, b, b2);

  const float r[3] = {c_om * B[0], c_om * B[1], c_om * B[2]};
  float sr[3];
  Rot3Fwd(r, s_in, sr);

  const float p[3] = {sig * B[0], sig * B[1], sig * B[2]};
  const float p2 = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
  const float p0 = 1.0f + 0.25f * p2;
  const float ps = p[0]*sr[0] + p[1]*sr[1] + p[2]*sr[2];
  const float c1 = p0 * p0 - p2;
  const float c2 = 2.0f * (ps + p0);
  const float den = (p0 * p0 + p2) + 2.0f * p0 * ps;
  const float inv_den = 1.0f / den;
  const float s_out[3] = {(c1 * sr[0] + c2 * p[0]) * inv_den,
                          (c1 * sr[1] + c2 * p[1]) * inv_den,
                          (c1 * sr[2] + c2 * p[2]) * inv_den};

  const float log_d   = std::log(den / c1);
  const float r_prop  = r_in * std::exp(beta_r * log_d);
  const float inv_1pr = 1.0f / (1.0f + r_prop);
  const float r_out   = 2.0f * r_prop * inv_1pr;

  // Split x_out = r_out * s_out
  const float g_rout = gy[0]*s_out[0] + gy[1]*s_out[1] + gy[2]*s_out[2];
  const float g_sout[3] = {r_out * gy[0], r_out * gy[1], r_out * gy[2]};

  // Backprop Doppler radius update -> g_rin_rad, g_betar, g_den_rad, g_c1_rad
  const float g_rprop   = g_rout * (2.0f * inv_1pr * inv_1pr);
  const float g_rin_rad = g_rprop * (r_prop * inv_rin);
  g_betar_add          += g_rprop * (r_prop * log_d);
  const float g_logd    = g_rprop * (r_prop * beta_r);
  const float g_den_rad =  g_logd * inv_den;
  const float g_c1_rad  = -g_logd / c1;

  // Exact Mobius backward (merging radial Doppler terms cleanly into gden & gc1!)
  const float gnum[3] = {inv_den * g_sout[0], inv_den * g_sout[1], inv_den * g_sout[2]};
  const float gden = -inv_den * (g_sout[0]*s_out[0] + g_sout[1]*s_out[1] + g_sout[2]*s_out[2]) + g_den_rad;
  const float gc1  = (gnum[0]*sr[0] + gnum[1]*sr[1] + gnum[2]*sr[2]) + g_c1_rad;
  const float gc2  = gnum[0]*p[0]   + gnum[1]*p[1]   + gnum[2]*p[2];
  const float gps  = 2.0f * gc2 + 2.0f * p0 * gden;
  const float gp0  = 2.0f * p0 * (gc1 + gden) + 2.0f * gc2 + 2.0f * ps * gden;
  const float gp2  = (-gc1 + gden) + 0.25f * gp0;
  const float gsr[3] = {c1*gnum[0] + gps*p[0], c1*gnum[1] + gps*p[1], c1*gnum[2] + gps*p[2]};
  const float gp[3]  = {c2*gnum[0] + gps*sr[0] + 2.0f*gp2*p[0],
                        c2*gnum[1] + gps*sr[1] + 2.0f*gp2*p[1],
                        c2*gnum[2] + gps*sr[2] + 2.0f*gp2*p[2]};

  const float gsig = gp[0]*B[0] + gp[1]*B[1] + gp[2]*B[2];
  g_gam_add += 0.5f * sech2 * gsig;
  const float dsig_db2 = (b < 1e-4f)
      ? (-(1.0f / 24.0f) * gam * gam * gam)
      : ((0.5f * gam * sech2 - sig) / (2.0f * b2));
  const float cb_p = 2.0f * dsig_db2 * gsig;
  gB_add[0] += sig * gp[0] + cb_p * B[0];
  gB_add[1] += sig * gp[1] + cb_p * B[1];
  gB_add[2] += sig * gp[2] + cb_p * B[2];

  float gr[3] = {0.0f, 0.0f, 0.0f};
  float gs_in[3] = {0.0f, 0.0f, 0.0f};
  Rot3BwdAdd(r, s_in, gsr, gr, gs_in);
  g_com_add += gr[0]*B[0] + gr[1]*B[1] + gr[2]*B[2];
  gB_add[0] += c_om * gr[0];
  gB_add[1] += c_om * gr[1];
  gB_add[2] += c_om * gr[2];

  // Backprop (gs_in, g_rin_rad) through r_in = sqrt(||x_in||^2 + eps), s_in = x_in / r_in
  const float c_rad = g_rin_rad - (gs_in[0]*s_in[0] + gs_in[1]*s_in[1] + gs_in[2]*s_in[2]) * inv_rin;
  gx_in[0] = gs_in[0] * inv_rin + c_rad * s_in[0];
  gx_in[1] = gs_in[1] * inv_rin + c_rad * s_in[1];
  gx_in[2] = gs_in[2] * inv_rin + c_rad * s_in[2];
}

// =============================================================================
// Candidate B (type 9: s7_spinor_max): Exact S^7 Octonionic-Cayley + SO^+(8,1)
//   Fano triples: (1,2,3),(1,4,5),(1,7,6),(2,4,6),(2,5,7),(3,4,7),(3,6,5)
//   Strict skew-symmetry M(v)^T = -M(v) & M(v)^2 = -||v||^2 I_8 =>
//     sr = ((1 - v^2) s + 2 L_v(s)) / (1 + v^2) is an EXACT SO(8) rotation (0 sin/cos!)
//   Followed by exact SO^+(8,1) conformal Mobius boost on ALL 8 components B[0..7]!
// =============================================================================
inline void OctLeftMul(const float v[7], const float s[8], float y[8]) noexcept {
  const float v1 = v[0], v2 = v[1], v3 = v[2], v4 = v[3], v5 = v[4], v6 = v[5], v7 = v[6];
  const float s0 = s[0], s1 = s[1], s2 = s[2], s3 = s[3], s4 = s[4], s5 = s[5], s6 = s[6], s7 = s[7];
  y[0] = -(v1*s1 + v2*s2 + v3*s3 + v4*s4 + v5*s5 + v6*s6 + v7*s7);
  y[1] = v1*s0 + (v2*s3 - v3*s2) + (v4*s5 - v5*s4) + (v7*s6 - v6*s7);
  y[2] = v2*s0 + (v3*s1 - v1*s3) + (v4*s6 - v6*s4) + (v5*s7 - v7*s5);
  y[3] = v3*s0 + (v1*s2 - v2*s1) + (v4*s7 - v7*s4) + (v6*s5 - v5*s6);
  y[4] = v4*s0 + (v5*s1 - v1*s5) + (v6*s2 - v2*s6) + (v7*s3 - v3*s7);
  y[5] = v5*s0 + (v1*s4 - v4*s1) + (v7*s2 - v2*s7) + (v3*s6 - v6*s3);
  y[6] = v6*s0 + (v1*s7 - v7*s1) + (v2*s4 - v4*s2) + (v5*s3 - v3*s5);
  y[7] = v7*s0 + (v6*s1 - v1*s6) + (v2*s5 - v5*s2) + (v3*s4 - v4*s3);
}

inline void OctCayleyFwd(const float v[7], const float s[8], float sr[8]) noexcept {
  float y[8];
  OctLeftMul(v, s, y);
  const float v2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3] +
                   v[4]*v[4] + v[5]*v[5] + v[6]*v[6];
  const float inv = 1.0f / (1.0f + v2);
  const float c0 = (1.0f - v2) * inv;
  const float c1 = 2.0f * inv;
  for (int c = 0; c < 8; ++c) sr[c] = c0 * s[c] + c1 * y[c];
}

inline void OctCayleyBwdAdd(const float v[7], const float s[8], const float gsr[8],
                            float gv_add[7], float gs_add[8]) noexcept {
  float y[8];
  OctLeftMul(v, s, y);
  const float v2 = v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3] +
                   v[4]*v[4] + v[5]*v[5] + v[6]*v[6];
  const float inv = 1.0f / (1.0f + v2);
  const float c0 = (1.0f - v2) * inv;
  const float c1 = 2.0f * inv;

  float gv2 = 0.0f;
  float gy[8];
  for (int c = 0; c < 8; ++c) {
    const float sr_c = c0 * s[c] + c1 * y[c];
    gv2 -= inv * gsr[c] * (s[c] + sr_c);
    gy[c] = c1 * gsr[c];
  }
  // Skew-symmetry M(v)^T = -M(v) => d(L_v(s))/ds^T * gy = -L_v(gy)
  float mty[8];
  OctLeftMul(v, gy, mty);
  for (int c = 0; c < 8; ++c) gs_add[c] += c0 * gsr[c] - mty[c];

  // Exact octonion inner-product adjoint: d(<gy, v*s>)/dv_a = (gy * conj(s))[a]
  const float s_conj[8] = {s[0], -s[1], -s[2], -s[3], -s[4], -s[5], -s[6], -s[7]};
  const float gy_im[7]  = {gy[1], gy[2], gy[3], gy[4], gy[5], gy[6], gy[7]};
  float gv_mul[8];
  OctLeftMul(gy_im, s_conj, gv_mul);
  for (int a = 0; a < 7; ++a) {
    gv_add[a] += 2.0f * gv2 * v[a] + (gv_mul[a + 1] - gy[0] * s[a + 1]);
  }
}

inline void CtrlS7LlgFwd(const float s_in[8], const float B[8],
                         float c_om, float gam, float s_out[8]) noexcept {
  const float v[7] = {c_om * B[1], c_om * B[2], c_om * B[3], c_om * B[4],
                      c_om * B[5], c_om * B[6], c_om * B[7]};
  float sr[8];
  OctCayleyFwd(v, s_in, sr);

  float b2 = 0.0f;
  for (int c = 0; c < 8; ++c) b2 += B[c] * B[c];
  const float b = std::sqrt(b2);
  const float sig = CtrlLlgSig(gam, b, b2);

  float p[8];
  float p2 = 0.0f, ps = 0.0f;
  for (int c = 0; c < 8; ++c) {
    p[c] = sig * B[c];
    p2 += p[c] * p[c];
    ps += p[c] * sr[c];
  }
  const float p0 = 1.0f + 0.25f * p2;
  const float c1 = p0 * p0 - p2;
  const float c2 = 2.0f * (ps + p0);
  const float inv_den = 1.0f / ((p0 * p0 + p2) + 2.0f * p0 * ps);
  for (int c = 0; c < 8; ++c) s_out[c] = (c1 * sr[c] + c2 * p[c]) * inv_den;
}

inline void CtrlS7LlgBwd(const float s_in[8], const float B[8],
                         float c_om, float gam, const float gy[8],
                         float gs_in[8], float gB_add[8],
                         float& g_com_add, float& g_gam_add) noexcept {
  const float v[7] = {c_om * B[1], c_om * B[2], c_om * B[3], c_om * B[4],
                      c_om * B[5], c_om * B[6], c_om * B[7]};
  float sr[8];
  OctCayleyFwd(v, s_in, sr);

  float b2 = 0.0f;
  for (int c = 0; c < 8; ++c) b2 += B[c] * B[c];
  const float b = std::sqrt(b2);
  const float u_boost = 0.5f * gam * b;
  const float th = std::tanh(u_boost);
  const float sech2 = 1.0f - th * th;
  const float sig = CtrlLlgSig(gam, b, b2);

  float p[8];
  float p2 = 0.0f, ps = 0.0f;
  for (int c = 0; c < 8; ++c) {
    p[c] = sig * B[c];
    p2 += p[c] * p[c];
    ps += p[c] * sr[c];
  }
  const float p0 = 1.0f + 0.25f * p2;
  const float c1 = p0 * p0 - p2;
  const float c2 = 2.0f * (ps + p0);
  const float inv_den = 1.0f / ((p0 * p0 + p2) + 2.0f * p0 * ps);

  float gnum[8];
  float gden = 0.0f, gc1 = 0.0f, gc2 = 0.0f;
  for (int c = 0; c < 8; ++c) {
    const float so_c = (c1 * sr[c] + c2 * p[c]) * inv_den;
    gnum[c] = inv_den * gy[c];
    gden   -= inv_den * gy[c] * so_c;
    gc1    += gnum[c] * sr[c];
    gc2    += gnum[c] * p[c];
  }
  const float gps = 2.0f * gc2 + 2.0f * p0 * gden;
  const float gp0 = 2.0f * p0 * (gc1 + gden) + 2.0f * gc2 + 2.0f * ps * gden;
  const float gp2 = (-gc1 + gden) + 0.25f * gp0;

  float gsr[8], gp[8];
  float gsig = 0.0f;
  for (int c = 0; c < 8; ++c) {
    gsr[c] = c1 * gnum[c] + gps * p[c];
    gp[c]  = c2 * gnum[c] + gps * sr[c] + 2.0f * gp2 * p[c];
    gsig  += gp[c] * B[c];
  }
  g_gam_add += 0.5f * sech2 * gsig;
  const float dsig_db2 = (b < 1e-4f)
      ? (-(1.0f / 24.0f) * gam * gam * gam)
      : ((0.5f * gam * sech2 - sig) / (2.0f * b2));
  const float cb_p = 2.0f * dsig_db2 * gsig;
  for (int c = 0; c < 8; ++c) {
    gB_add[c] += sig * gp[c] + cb_p * B[c];
  }

  float gv[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int c = 0; c < 8; ++c) gs_in[c] = 0.0f;
  OctCayleyBwdAdd(v, s_in, gsr, gv, gs_in);
  for (int a = 0; a < 7; ++a) {
    g_com_add     += gv[a] * B[a + 1];
    gB_add[a + 1] += c_om * gv[a];
  }
}

// =============================================================================
// Type 12 (`mobius_s2`): Exact Pure Hyperbolic SO^+(3,1) Mobius Boost on S^2
//   ZERO Rot3 precession (c_om == 0 exact), FIXED gam == 1.0f exact (absorbed into
//   signed [K, D] Floquet field!), NO saturation wall, ||s_out|| == 1 to 1e-7,
//   den >= 1/16 strictly, HALF the FLOPs of full LLG!
// =============================================================================
inline void CtrlS2MobiusFwd(const float s_in[3], const float B[3], float s_out[3]) noexcept {
  const float b2  = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
  const float b   = std::sqrt(b2);
  const float sig = CtrlLlgSig(1.0f, b, b2);

  const float px = sig * B[0], py = sig * B[1], pz = sig * B[2];
  const float p2 = px*px + py*py + pz*pz;
  const float p0 = 1.0f + 0.25f * p2;
  const float ps = px*s_in[0] + py*s_in[1] + pz*s_in[2];
  const float c1 = p0 * p0 - p2;
  const float c2 = 2.0f * (ps + p0);
  const float inv_den = 1.0f / ((p0 * p0 + p2) + 2.0f * p0 * ps);
  s_out[0] = (c1 * s_in[0] + c2 * px) * inv_den;
  s_out[1] = (c1 * s_in[1] + c2 * py) * inv_den;
  s_out[2] = (c1 * s_in[2] + c2 * pz) * inv_den;
}

inline void CtrlS2MobiusBwd(const float s_in[3], const float B[3], const float gy[3],
                            float gs_in[3], float gB_add[3]) noexcept {
  const float b2    = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
  const float b     = std::sqrt(b2);
  const float th    = std::tanh(0.5f * b);
  const float sech2 = 1.0f - th * th;
  const float sig   = CtrlLlgSig(1.0f, b, b2);

  const float p[3]  = {sig * B[0], sig * B[1], sig * B[2]};
  const float p2    = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
  const float p0    = 1.0f + 0.25f * p2;
  const float ps    = p[0]*s_in[0] + p[1]*s_in[1] + p[2]*s_in[2];
  const float c1    = p0 * p0 - p2;
  const float c2    = 2.0f * (ps + p0);
  const float inv_den = 1.0f / ((p0 * p0 + p2) + 2.0f * p0 * ps);
  const float sout[3] = {(c1*s_in[0] + c2*p[0]) * inv_den,
                         (c1*s_in[1] + c2*p[1]) * inv_den,
                         (c1*s_in[2] + c2*p[2]) * inv_den};

  const float gnum[3] = {inv_den * gy[0], inv_den * gy[1], inv_den * gy[2]};
  const float gden = -inv_den * (gy[0]*sout[0] + gy[1]*sout[1] + gy[2]*sout[2]);
  const float gc1  = gnum[0]*s_in[0] + gnum[1]*s_in[1] + gnum[2]*s_in[2];
  const float gc2  = gnum[0]*p[0]    + gnum[1]*p[1]    + gnum[2]*p[2];
  const float gps  = 2.0f * gc2 + 2.0f * p0 * gden;
  const float gp0  = 2.0f * p0 * (gc1 + gden) + 2.0f * gc2 + 2.0f * ps * gden;
  const float gp2  = (-gc1 + gden) + 0.25f * gp0;

  gs_in[0] = c1 * gnum[0] + gps * p[0];
  gs_in[1] = c1 * gnum[1] + gps * p[1];
  gs_in[2] = c1 * gnum[2] + gps * p[2];

  const float gp[3] = {c2*gnum[0] + gps*s_in[0] + 2.0f*gp2*p[0],
                       c2*gnum[1] + gps*s_in[1] + 2.0f*gp2*p[1],
                       c2*gnum[2] + gps*s_in[2] + 2.0f*gp2*p[2]};

  const float gsig = gp[0]*B[0] + gp[1]*B[1] + gp[2]*B[2];
  const float dsig_db2 = (b < 1e-2f)
      ? (-(1.0f / 24.0f) + (1.0f / 120.0f) * b2)
      : ((0.5f * sech2 - sig) / (2.0f * b2));
  const float cb_p = 2.0f * dsig_db2 * gsig;
  gB_add[0] += sig * gp[0] + cb_p * B[0];
  gB_add[1] += sig * gp[1] + cb_p * B[1];
  gB_add[2] += sig * gp[2] + cb_p * B[2];
}

// =============================================================================
// Type 13 (`poincare_h3` v2): Exact 3D Hyperbolic Poincare Ball B^3_{c_h}
//   SO^+(3,1) Einstein-Ungar Gyrovector Spinor (100% DoF, 0 RMSNorm, 0 Rot3, 0 Tether!)
//   - Curvature: c_h = 0.25f * sigmoid(kap[h]) in (0, 0.25), kap_init = 0.0f => c_0 = 0.125f
//       raw chain rule: g_kap_add += g_c * c * (1.0f - 4.0f * c)
//   - Conformal Pre-Damping (0 SFU): x_tilde = x / (1 + 0.15f * c * ||x||^2)
//   - Branchless Algebraic Unit-Slope Step/Stem Squash (1 rsqrt, 0 tanh, 0 Horner, 0 branch!):
//       scale(u) = 1 / sqrt(1 + (25/9)*u),  u = c * ||z||^2   [sc(0) == 1.0f, c*||v||^2 < 0.36]
//       dsc/du   = (-25/18) * sc^3          [exact at u == 0, ZERO cancellation!]
//   - Positively invariant trapping ball: c*||x_out||^2 < 0.9178, c*||x_tilde||^2 < 0.7091,
//       c2 = 1 - c*||x_tilde||^2 > 0.2909, den > 0.2448 (1/den < 4.09x) FOREVER!
//   - Exact c -> 0 limit: x_out = x + B (exact unit-gain Euclidean residual highway!)
// =============================================================================
inline float CtrlPoincareScale(float u) noexcept {
  return 1.0f / std::sqrt(1.0f + kCtrlPoincareInvR2 * u);
}

inline void CtrlPoincareScaleAndDeriv(float u, float& sc, float& dsc_du) noexcept {
  sc     = 1.0f / std::sqrt(1.0f + kCtrlPoincareInvR2 * u);
  dsc_du = (-kCtrlPoincareHalfInvR2) * sc * sc * sc;
}

inline void CtrlPoincareH3StemFwd(const float z[3], float c, float x_out[3]) noexcept {
  const float z2 = z[0]*z[0] + z[1]*z[1] + z[2]*z[2];
  const float sc = CtrlPoincareScale(c * z2);
  x_out[0] = sc * z[0];
  x_out[1] = sc * z[1];
  x_out[2] = sc * z[2];
}

// Raw curvature parameter chain rule: g_kap_add += g_c * c * (1.0f - 4.0f * c)
inline void CtrlPoincareH3StemBwd(const float z[3], float c, const float gy[3],
                                  float gz[3], float& g_c_add) noexcept {
  const float z2 = z[0]*z[0] + z[1]*z[1] + z[2]*z[2];
  float sc = 0.0f, dsc_du = 0.0f;
  CtrlPoincareScaleAndDeriv(c * z2, sc, dsc_du);
  const float g_sc = gy[0]*z[0] + gy[1]*z[1] + gy[2]*z[2];
  const float g_u  = g_sc * dsc_du;
  g_c_add += g_u * z2;
  const float cz = 2.0f * c * g_u;
  gz[0] = sc * gy[0] + cz * z[0];
  gz[1] = sc * gy[1] + cz * z[1];
  gz[2] = sc * gy[2] + cz * z[2];
}

inline void CtrlPoincareH3Fwd(const float x[3], const float B[3], float c, float x_out[3]) noexcept {
  const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
  const float sc = CtrlPoincareScale(c * b2);
  const float v0 = sc * B[0], v1 = sc * B[1], v2 = sc * B[2];

  const float x2    = x[0]*x[0] + x[1]*x[1] + x[2]*x[2];
  const float inv_d = 1.0f / (1.0f + (kCtrlPoincareDamp * c) * x2);
  const float xt0   = inv_d * x[0], xt1 = inv_d * x[1], xt2 = inv_d * x[2];

  const float xt_sq   = x2 * (inv_d * inv_d);
  const float vv      = v0*v0 + v1*v1 + v2*v2;
  const float xv      = xt0*v0 + xt1*v1 + xt2*v2;
  const float cxt2    = c * xt_sq;
  const float cv2     = c * vv;
  const float two_cxv = 2.0f * c * xv;
  const float c1      = 1.0f + two_cxv + cv2;
  const float c2      = 1.0f - cxt2;
  const float inv_den = 1.0f / (1.0f + two_cxv + cxt2 * cv2);
  x_out[0] = (c1 * xt0 + c2 * v0) * inv_den;
  x_out[1] = (c1 * xt1 + c2 * v1) * inv_den;
  x_out[2] = (c1 * xt2 + c2 * v2) * inv_den;
}

// Exact Analytical Backward for CtrlPoincareH3Fwd v2 (verified to < 1e-6 vs FP64 FD across b in [0..20], c in [0..0.24]!)
//   Raw curvature chain rule: g_kap_add += g_c * c * (1.0f - 4.0f * c)
inline void CtrlPoincareH3Bwd(const float x[3], const float B[3], float c, const float gy[3],
                              float gx_in[3], float gB_add[3], float& g_c_add) noexcept {
  const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
  float sc = 0.0f, dsc_du = 0.0f;
  CtrlPoincareScaleAndDeriv(c * b2, sc, dsc_du);
  const float v[3] = {sc * B[0], sc * B[1], sc * B[2]};

  const float x2    = x[0]*x[0] + x[1]*x[1] + x[2]*x[2];
  const float inv_d = 1.0f / (1.0f + (kCtrlPoincareDamp * c) * x2);
  const float xt[3] = {inv_d * x[0], inv_d * x[1], inv_d * x[2]};

  const float xt_sq   = x2 * (inv_d * inv_d);
  const float vv      = v[0]*v[0] + v[1]*v[1] + v[2]*v[2];
  const float xv      = xt[0]*v[0] + xt[1]*v[1] + xt[2]*v[2];
  const float cxt2    = c * xt_sq;
  const float cv2     = c * vv;
  const float two_cxv = 2.0f * c * xv;
  const float c1      = 1.0f + two_cxv + cv2;
  const float c2      = 1.0f - cxt2;
  const float inv_den = 1.0f / (1.0f + two_cxv + cxt2 * cv2);
  const float xout[3] = {(c1 * xt[0] + c2 * v[0]) * inv_den,
                         (c1 * xt[1] + c2 * v[1]) * inv_den,
                         (c1 * xt[2] + c2 * v[2]) * inv_den};

  const float gnum[3] = {inv_den * gy[0], inv_den * gy[1], inv_den * gy[2]};
  const float gden  = -inv_den * (gy[0]*xout[0] + gy[1]*xout[1] + gy[2]*xout[2]);
  const float gc1   = gnum[0]*xt[0] + gnum[1]*xt[1] + gnum[2]*xt[2];
  const float gc2   = gnum[0]*v[0]  + gnum[1]*v[1]  + gnum[2]*v[2];

  const float g_cxv  = 2.0f * (gc1 + gden);
  const float g_cxt2 = -gc2 + cv2 * gden;
  const float g_cv2  =  gc1 + cxt2 * gden;

  const float c_gxv   = c * g_cxv;
  const float c2_gxt2 = 2.0f * c * g_cxt2;
  const float c2_gv2  = 2.0f * c * g_cv2;
  const float gxt[3]  = {c1 * gnum[0] + c_gxv * v[0] + c2_gxt2 * xt[0],
                         c1 * gnum[1] + c_gxv * v[1] + c2_gxt2 * xt[1],
                         c1 * gnum[2] + c_gxv * v[2] + c2_gxt2 * xt[2]};

  // Backprop through conformal pre-damping: x_tilde = inv_d * x, inv_d = 1 / (1 + 0.15*c*x^2)
  const float g_cx2_damp = -kCtrlPoincareDamp * inv_d *
      (gxt[0]*xt[0] + gxt[1]*xt[1] + gxt[2]*xt[2]);
  const float c2_gd = 2.0f * c * g_cx2_damp;
  gx_in[0] = inv_d * gxt[0] + c2_gd * x[0];
  gx_in[1] = inv_d * gxt[1] + c2_gd * x[1];
  gx_in[2] = inv_d * gxt[2] + c2_gd * x[2];

  const float gv[3] = {c2 * gnum[0] + c_gxv * xt[0] + c2_gv2 * v[0],
                       c2 * gnum[1] + c_gxv * xt[1] + c2_gv2 * v[1],
                       c2 * gnum[2] + c_gxv * xt[2] + c2_gv2 * v[2]};

  const float g_sc = gv[0]*B[0] + gv[1]*B[1] + gv[2]*B[2];
  const float g_u  = g_sc * dsc_du;
  g_c_add += (g_cxv * xv + g_cxt2 * xt_sq + g_cv2 * vv) + g_cx2_damp * x2 + g_u * b2;
  const float cb = 2.0f * c * g_u;
  gB_add[0] += sc * gv[0] + cb * B[0];
  gB_add[1] += sc * gv[1] + cb * B[1];
  gB_add[2] += sc * gv[2] + cb * B[2];
}

// =============================================================================
// Type 10/12/13 Helper: Pure Elementwise Unit-RMS Scaling (ZERO Warp Reduction!)
//   Optional per-tick scalar s_tick folds into g[d] once per tick (poincare_h3 v2)!
// =============================================================================
inline void ElemScaleSites(const float* x, const float* g, float* out, int M, int D,
                           float s_tick = 1.0f) noexcept {
  if (s_tick == 1.0f) {
    for (int m = 0; m < M; ++m) {
      const float* xm = x + size_t(m) * D;
      float* om = out + size_t(m) * D;
      for (int d = 0; d < D; ++d) om[d] = xm[d] * g[d];
    }
    return;
  }
  for (int m = 0; m < M; ++m) {
    const float* xm = x + size_t(m) * D;
    float* om = out + size_t(m) * D;
    for (int d = 0; d < D; ++d) om[d] = xm[d] * (s_tick * g[d]);
  }
}

// =============================================================================
// Type 11 (`cayley_res_spinor`): Exact Non-Abelian SO(3) Cayley-Precession Residual Stream
//   r[q]     = c_om * B[q]          (c_om = om_raw, unconstrained signed real!)
//   x_out[q] = Rot3Fwd(r, x_in)[q] + alpha[q] * B[q]
//   Exact bit-identical reduction to Euclidean LayerScale (`hybrid_conv_vit`) when c_om == 0!
// =============================================================================
inline void CtrlCayleyResFwd(const float x_in[3], const float B[3],
                             float c_om, const float alpha[3],
                             float x_out[3]) noexcept {
  const float r[3] = {c_om * B[0], c_om * B[1], c_om * B[2]};
  float xr[3];
  Rot3Fwd(r, x_in, xr);
  x_out[0] = std::fmaf(alpha[0], B[0], xr[0]);
  x_out[1] = std::fmaf(alpha[1], B[1], xr[1]);
  x_out[2] = std::fmaf(alpha[2], B[2], xr[2]);
}

inline void CtrlCayleyResBwd(const float x_in[3], const float B[3],
                             float c_om, const float alpha[3],
                             const float gy[3],
                             float gx_in[3], float gB_add[3],
                             float& g_com_add, float g_alpha_add[3]) noexcept {
  const float r[3] = {c_om * B[0], c_om * B[1], c_om * B[2]};
  float gr[3] = {0.0f, 0.0f, 0.0f};
  gx_in[0] = 0.0f; gx_in[1] = 0.0f; gx_in[2] = 0.0f;
  Rot3BwdAdd(r, x_in, gy, gr, gx_in);
  g_com_add += gr[0]*B[0] + gr[1]*B[1] + gr[2]*B[2];
  for (int q = 0; q < 3; ++q) {
    g_alpha_add[q] += gy[q] * B[q];
    gB_add[q]      += c_om * gr[q] + alpha[q] * gy[q];
  }
}

inline void RmsNormSites(const float* x, const float* g, float* out, int M, int D) noexcept {
  const float invD = 1.0f / float(D);
  for (int m = 0; m < M; ++m) {
    const float* xm = x + size_t(m) * D;
    float* om = out + size_t(m) * D;
    float sq = 0.0f;
    for (int d = 0; d < D; ++d) sq = std::fmaf(xm[d], xm[d], sq);
    const float inv = 1.0f / std::sqrt(sq * invD + 1e-6f);
    for (int d = 0; d < D; ++d) om[d] = xm[d] * inv * g[d];
  }
}

inline void GemmNt(const float* A, const float* B, float* C, int M, int N, int K) noexcept {
  for (int m = 0; m < M; ++m) {
    const float* am = A + size_t(m) * K;
    float* cm = C + size_t(m) * N;
    for (int n = 0; n < N; ++n) {
      const float* bn = B + size_t(n) * K;
      float s = 0.0f;
      for (int k = 0; k < K; ++k) s = std::fmaf(am[k], bn[k], s);
      cm[n] = s;
    }
  }
}

// Exact 2D Pure Loxo-Rel Attention Score Forward & Analytical Backward (NO 1D RoPE; coord 0 is boost axis!)
//   - eta_h   = softplus(raw_a), delta_h = softplus(raw_b)
//   - phi     = min(eta_h * d, 8.0f), e1 = exp(-phi), e2 = e1 * e1
//   - t       = tanh(phi) = (1 - e2)/(1 + e2), s = sech(phi) = 2*e1/(1 + e2)  [zero cancellation at phi<=8!]
//   - inv_d   = 1 / (1 + u_j * t), a_par = (u_j + t) * inv_d, a_prp = s * inv_d
//   - M       = a_par * (Nj * q_{i,0}) + a_prp * (dot(q_i, k_j) - q_{i,0} * k_{j,0})
//   - K_arg   = 0.5 * ((1 + e2) + u_j * (1 - e2)) >= 1.12e-7
//   - score   = M / sqrt(dh) - delta_h * d + log(K_arg)  (exact dot(q,k)/sqrt(dh) at d == 0!)
inline float CtrlLoxoRelScoreFwd(const float* qi, const float* kj, int dh,
                                 float d, float raw_a, float raw_b) noexcept {
  const float inv_sdh = 1.0f / std::sqrt(float(dh));
  float s_dot = 0.0f;
  float n2 = 1e-12f;
  for (int c = 0; c < dh; ++c) {
    s_dot = std::fmaf(qi[c], kj[c], s_dot);
    n2 = std::fmaf(kj[c], kj[c], n2);
  }
  if (d == 0.0f) {
    return s_dot * inv_sdh;
  }
  const float eta      = Spf(raw_a);
  const float delta    = Spf(raw_b);
  const float Nj       = std::sqrt(n2);
  const float u_j      = std::clamp(kj[0] / Nj, -0.999999f, 0.999999f);
  const float phi      = std::min(eta * d, 8.0f);
  const float e1       = std::exp(-phi);
  const float e2       = e1 * e1;
  const float inv_1pe2 = 1.0f / (1.0f + e2);
  const float t        = (1.0f - e2) * inv_1pe2;
  const float s        = (2.0f * e1) * inv_1pe2;
  const float inv_d    = 1.0f / (1.0f + u_j * t);
  const float a_par    = (u_j + t) * inv_d;
  const float a_prp    = s * inv_d;
  const float s_prp    = s_dot - qi[0] * kj[0];
  const float M        = a_par * (Nj * qi[0]) + a_prp * s_prp;
  const float K_arg    = 0.5f * ((1.0f + e2) + u_j * (1.0f - e2));
  const float lnK      = -delta * d + std::log(K_arg);
  return M * inv_sdh + lnK;
}

inline void CtrlLoxoRelScoreBwd(const float* qi, const float* kj, int dh,
                                float d, float raw_a, float raw_b, float g_sc,
                                float* g_q_add, float* g_k_add,
                                float& g_raw_a_add, float& g_raw_b_add) noexcept {
  const float inv_sdh = 1.0f / std::sqrt(float(dh));
  if (d == 0.0f) {
    const float gs = g_sc * inv_sdh;
    for (int c = 0; c < dh; ++c) {
      g_q_add[c] += gs * kj[c];
      g_k_add[c] += gs * qi[c];
    }
    return;
  }
  float s_dot = 0.0f;
  float n2 = 1e-12f;
  for (int c = 0; c < dh; ++c) {
    s_dot = std::fmaf(qi[c], kj[c], s_dot);
    n2 = std::fmaf(kj[c], kj[c], n2);
  }
  const float eta      = Spf(raw_a);
  const float Nj       = std::sqrt(n2);
  const float inv_Nj   = 1.0f / Nj;
  const float u_raw    = kj[0] * inv_Nj;
  const float u_j      = std::clamp(u_raw, -0.999999f, 0.999999f);
  const float phi_raw  = eta * d;
  const float phi      = std::min(phi_raw, 8.0f);
  const float e1       = std::exp(-phi);
  const float e2       = e1 * e1;
  const float inv_1pe2 = 1.0f / (1.0f + e2);
  const float t        = (1.0f - e2) * inv_1pe2;
  const float s        = (2.0f * e1) * inv_1pe2;
  const float s2       = s * s;
  const float inv_d    = 1.0f / (1.0f + u_j * t);
  const float inv_d2   = inv_d * inv_d;
  const float a_par    = (u_j + t) * inv_d;
  const float a_prp    = s * inv_d;
  const float s_prp    = s_dot - qi[0] * kj[0];
  const float K_arg    = 0.5f * ((1.0f + e2) + u_j * (1.0f - e2));

  const float g_M   = g_sc * inv_sdh;
  const float g_lnK = g_sc;
  g_raw_b_add += (-d * g_lnK) * Sigf(raw_b);

  const float g_K     = g_lnK / K_arg;
  const float g_u_K   = g_K * 0.5f * (1.0f - e2);
  const float g_phi_K = -e2 * (1.0f - u_j) * g_K;

  const float g_apar = g_M * (Nj * qi[0]);
  const float g_aprp = g_M * s_prp;
  const float g_Nj_M = g_M * a_par * qi[0];

  g_q_add[0] += g_M * (a_par * Nj);
  for (int c = 1; c < dh; ++c) {
    g_q_add[c] += g_M * a_prp * kj[c];
    g_k_add[c] += g_M * a_prp * qi[c];
  }

  const float g_u = g_u_K + (g_apar * s2 - g_aprp * s * t) * inv_d2;
  // Exact phi derivative: d(a_par)/dphi = (1 - u_j^2)*a_prp^2, d(a_prp)/dphi = -a_prp*a_par
  const float g_phi = g_phi_K + g_apar * (1.0f - u_j * u_j) * (a_prp * a_prp) - g_aprp * (a_prp * a_par);
  if (phi_raw < 8.0f) {
    g_raw_a_add += (d * g_phi) * Sigf(raw_a);
  }

  const float g_u_eff = (u_raw > -0.999999f && u_raw < 0.999999f) ? g_u : 0.0f;
  const float g_Nj = g_Nj_M - g_u_eff * (u_raw * inv_Nj);
  const float c_nj = g_Nj * inv_Nj;
  g_k_add[0] += g_u_eff * inv_Nj + c_nj * kj[0];
  for (int c = 1; c < dh; ++c) {
    g_k_add[c] += c_nj * kj[c];
  }
}

// Exact 0-Param Orthonormal DW5 Stencil Expansion & Adjoint (`type 15: poincare_wcycle_l2`)
//   Fwd: W_dw5_eff[d, t] = sum_{s=0}^{K_st-1} W_st[d, s] * B_st[s, t]
//   Bwd: gW_st[d, s]    += sum_{t=0}^{24}     gW_dw5_eff[d, t] * B_st[s, t]
inline void CtrlDw5ExpandStencil(const CtrlDw5StencilBasis& sb,
                                 const float* w_st,
                                 int D,
                                 float* w_dw5_eff) noexcept {
  const int K_st = sb.K_st;
  const float* B = sb.B_st.data();
  for (int d = 0; d < D; ++d) {
    const float* ws = w_st + size_t(d) * K_st;
    float* wd = w_dw5_eff + size_t(d) * 25u;
    for (int t = 0; t < 25; ++t) {
      float acc = 0.0f;
      for (int s = 0; s < K_st; ++s) acc = std::fmaf(ws[s], B[size_t(s) * 25u + t], acc);
      wd[t] = acc;
    }
  }
}

inline void CtrlDw5ProjectStencilBwdAdd(const CtrlDw5StencilBasis& sb,
                                        const float* gw_dw5_eff,
                                        int D,
                                        float* gw_st_add) noexcept {
  const int K_st = sb.K_st;
  const float* B = sb.B_st.data();
  for (int d = 0; d < D; ++d) {
    const float* gwd = gw_dw5_eff + size_t(d) * 25u;
    float* gws = gw_st_add + size_t(d) * K_st;
    for (int s = 0; s < K_st; ++s) {
      const float* bs = B + size_t(s) * 25u;
      float acc = 0.0f;
      for (int t = 0; t < 25; ++t) acc = std::fmaf(gwd[t], bs[t], acc);
      gws[s] += acc;
    }
  }
}

// Unified Spatial Mixer Forward (used by BOTH CtrlReferenceForward & CtrlAuditLlgHealth -> 0 drift!)
//   Handles ALL 16 ctrl_types (both E_rel and 2D Loxo-Rel, dense DW5 and stencil DW5):
//     - RelViT (0, 1, 4):        MHA(D_attn=D) -> W_o
//     - ResNet-SE (2, 3, 5):     Dense Conv3x3 -> GlobalPool-SE
//     - Hybrid (6..15):          DW5+PW (y_loc) + Bottleneck RelPos MHA (y_att) -> y_sum -> GlobalPool-SE
inline void CtrlSpatialSublayerFwd(const CtrlSpec& sp,
                                   const CtrlBlockOffsets& blk,
                                   const float* p,
                                   const float* sp_in,
                                   const std::vector<uint16_t>& rel_lut,
                                   const std::vector<float>& dist_lut,
                                   int B,
                                   float* y_sp,
                                   std::vector<float>& qkv,
                                   std::vector<float>& o_raw,
                                   std::vector<float>& scores,
                                   std::vector<float>& tmp_loc,
                                   std::vector<float>& im2col_buf,
                                   std::vector<float>& se_p,
                                   std::vector<float>& se_h,
                                   std::vector<float>& se_gb,
                                   const float* w_dw5_override = nullptr) {
  const auto& g = sp.game;
  const int R = g.R, C = g.C, N = g.N, D = sp.D, M = B * N;
  const float invN = 1.0f / float(N);

  // 1. Optional 5x5 Depthwise + Pointwise Local Exchange (types 6..15; type 15 expands W_st * B_st!)
  if (sp.HasDw5Conv()) {
    std::vector<float> w_dw5_local;
    const float* w_dw5 = w_dw5_override;
    if (!w_dw5) {
      if (sp.HasDw5Stencil()) {
        const auto sb = CtrlBuildDw5StencilBasis(g);
        w_dw5_local.resize(size_t(D) * 25u);
        CtrlDw5ExpandStencil(sb, p + blk.off_w_st, D, w_dw5_local.data());
        w_dw5 = w_dw5_local.data();
      } else {
        w_dw5 = p + blk.off_w_dw5;
      }
    }
    for (int b = 0; b < B; ++b) {
      const float* xb = sp_in + size_t(b) * N * D;
      float* zb = tmp_loc.data() + size_t(b) * N * D;
      for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
          float* dst = zb + size_t(r * C + c) * D;
          for (int d = 0; d < D; ++d) dst[d] = 0.0f;
          for (int ky = 0; ky < 5; ++ky) {
            const int nr = r + ky - 2;
            if (nr < 0 || nr >= R) continue;
            for (int kx = 0; kx < 5; ++kx) {
              const int nc = c + kx - 2;
              if (nc < 0 || nc >= C) continue;
              const int tap = ky * 5 + kx;
              const float* src = xb + size_t(nr * C + nc) * D;
              for (int d = 0; d < D; ++d) {
                dst[d] = std::fmaf(w_dw5[size_t(d) * 25u + tap], src[d], dst[d]);
              }
            }
          }
        }
      }
    }
    GemmNt(tmp_loc.data(), p + blk.off_w_pw, y_sp, M, D, D);
  }

  // 2. Optional 2D-RelPos / 2D-Loxo-Rel Multi-Head Attention (types 0, 1, 4 full D_attn=D; types 6, 7 bottleneck D_attn)
  if (sp.HasRelAttn()) {
    const int H = sp.H, dh = sp.HeadDim(), Da = sp.AttnDim();
    const float inv_sdh = 1.0f / std::sqrt(float(dh));
    GemmNt(sp_in, p + blk.off_w_qkv, qkv.data(), M, 3 * Da, D);
    const float* e_rel  = sp.use_loxo_rel ? nullptr : (p + blk.off_e_rel);
    const float* loxo_a = sp.use_loxo_rel ? (p + blk.off_loxo_a) : nullptr;
    const float* loxo_b = sp.use_loxo_rel ? (p + blk.off_loxo_b) : nullptr;
    for (int b = 0; b < B; ++b) {
      const float* qkv_b = qkv.data() + size_t(b) * N * 3 * Da;
      float* ob = o_raw.data() + size_t(b) * N * Da;
      for (int h = 0; h < H; ++h) {
        const float* er_h = sp.use_loxo_rel ? nullptr : (e_rel + size_t(h) * g.rel_bins);
        const float raw_a = sp.use_loxo_rel ? loxo_a[h] : 0.0f;
        const float raw_b = sp.use_loxo_rel ? loxo_b[h] : 0.0f;
        for (int i = 0; i < N; ++i) {
          const float* qi = qkv_b + size_t(i) * 3 * Da + h * dh;
          float smax = -1e30f;
          for (int j = 0; j < N; ++j) {
            const float* kj = qkv_b + size_t(j) * 3 * Da + Da + h * dh;
            float sc = 0.0f;
            if (sp.use_loxo_rel) {
              sc = CtrlLoxoRelScoreFwd(qi, kj, dh, dist_lut[size_t(i) * N + j], raw_a, raw_b);
            } else {
              float dot = 0.0f;
              for (int c = 0; c < dh; ++c) dot = std::fmaf(qi[c], kj[c], dot);
              sc = dot * inv_sdh + er_h[rel_lut[size_t(i) * N + j]];
            }
            scores[static_cast<size_t>(j)] = sc;
            if (sc > smax) smax = sc;
          }
          float esum = 0.0f;
          for (int j = 0; j < N; ++j) {
            const float e = std::exp(scores[static_cast<size_t>(j)] - smax);
            scores[static_cast<size_t>(j)] = e;
            esum += e;
          }
          const float inv_e = 1.0f / esum;
          float* oi = ob + size_t(i) * Da + h * dh;
          for (int c = 0; c < dh; ++c) oi[c] = 0.0f;
          for (int j = 0; j < N; ++j) {
            const float w = scores[static_cast<size_t>(j)] * inv_e;
            const float* vj = qkv_b + size_t(j) * 3 * Da + 2 * Da + h * dh;
            for (int c = 0; c < dh; ++c) oi[c] = std::fmaf(w, vj[c], oi[c]);
          }
        }
      }
    }
    if (sp.HasDw5Conv()) {
      // Hybrid (6, 7): add attention branch onto local 5x5 DW+PW branch!
      GemmNt(o_raw.data(), p + blk.off_w_o, tmp_loc.data(), M, D, Da);
      const size_t tot = size_t(M) * D;
      for (size_t i = 0; i < tot; ++i) y_sp[i] += tmp_loc[i];
    } else {
      GemmNt(o_raw.data(), p + blk.off_w_o, y_sp, M, D, Da);
    }
  }

  // 3. Optional Dense 3x3 Conv (types 2, 3, 5)
  if (sp.HasDenseConv3x3()) {
    std::fill(im2col_buf.begin(), im2col_buf.end(), 0.0f);
    for (int b = 0; b < B; ++b) {
      const float* ub = sp_in + size_t(b) * N * D;
      for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
          float* dst = im2col_buf.data() + size_t(b * N + r * C + c) * 9 * D;
          for (int ky = 0; ky < 3; ++ky) {
            const int nr = r + ky - 1;
            if (nr < 0 || nr >= R) continue;
            for (int kx = 0; kx < 3; ++kx) {
              const int nc = c + kx - 1;
              if (nc < 0 || nc >= C) continue;
              std::memcpy(dst + (ky * 3 + kx) * D,
                          ub + size_t(nr * C + nc) * D,
                          size_t(D) * sizeof(float));
            }
          }
        }
      }
    }
    GemmNt(im2col_buf.data(), p + blk.off_w_conv, y_sp, M, D, 9 * D);
  }

  // 4. Optional GlobalPool-SE (types 2, 3, 5, 6, 7)
  if (sp.HasSE()) {
    const float* w_se1 = p + blk.off_w_se1;
    const float* b_se1 = p + blk.off_b_se1;
    const float* w_se2 = p + blk.off_w_se2;
    const float* b_se2 = p + blk.off_b_se2;
    for (int b = 0; b < B; ++b) {
      float* yb = y_sp + size_t(b) * N * D;
      for (int d = 0; d < D; ++d) {
        float mu = 0.0f;
        for (int sq = 0; sq < N; ++sq) mu += yb[size_t(sq) * D + d];
        mu *= invN;
        float var = 0.0f;
        for (int sq = 0; sq < N; ++sq) {
          const float df = yb[size_t(sq) * D + d] - mu;
          var += df * df;
        }
        se_p[static_cast<size_t>(d)]     = mu;
        se_p[static_cast<size_t>(D + d)] = std::sqrt(var * invN + 1e-6f);
      }
      for (int r = 0; r < sp.se_r; ++r) {
        const float* wr = w_se1 + size_t(r) * 2 * D;
        float acc = b_se1[r];
        for (int j = 0; j < 2 * D; ++j) acc = std::fmaf(wr[j], se_p[static_cast<size_t>(j)], acc);
        se_h[static_cast<size_t>(r)] = Siluf(acc);
      }
      for (int j = 0; j < 2 * D; ++j) {
        const float* wj = w_se2 + size_t(j) * sp.se_r;
        float acc = b_se2[j];
        for (int r = 0; r < sp.se_r; ++r) acc = std::fmaf(wj[r], se_h[static_cast<size_t>(r)], acc);
        se_gb[static_cast<size_t>(j)] = acc;
      }
      for (int sq = 0; sq < N; ++sq) {
        float* ys = yb + size_t(sq) * D;
        for (int d = 0; d < D; ++d) {
          const float scale = 2.0f * Sigf(se_gb[static_cast<size_t>(d)]);
          ys[d] = std::fmaf(ys[d], scale, se_gb[static_cast<size_t>(D + d)]);
        }
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Exact 3D Hyperbolic Poincare Ball W-Cycle Primitives (`type 14: poincare_wcycle`)
//   Forward + Analytical Backward (FP64 FD verified to < 1e-5!):
//     1) Restrict1 + MacroStem:   Z_m1 = mean_{n in m} X[n], M = PoincareStem(Z_m1, c_mac)
//     2) Macro Valley 1 & 2:      U_m = (s_mac[t]*g_mac)*M, Y_m = MacroMHA(U_m; W_mqkv, E_mac, W_mo),
//                                 M = PoincareH3(M, flq_mac[t]*Y_m, c_mac)
//     3) Prolong1 Feedback:       X[n] = PoincareH3(X[n], flq_fb * M[reg_of[n]], c_h)
//     4) Restrict2 Drive:         Z_m2 = mean_{n in m} X[n], M = PoincareH3(M, flq_r2 * Z_m2, c_mac)
//     5) Unburied Thin Readouts:  S_pol[n] = g_fin*X[n] + g_pm*M[reg_of[n]],
//                                 g_mean = mean_n(g_fin*X[n]), g_mac_mean = mean_m(g_fin_mac*M[m])
// -----------------------------------------------------------------------------
inline void CtrlWCycleRestrictFwd(const CtrlMacroGrid& mg,
                                  const float* x_in,
                                  int B, int D,
                                  float* z_out) noexcept {
  const int N = int(mg.reg_of.size());
  const int Mm = mg.M;
  if (B <= 0 || Mm <= 0 || D <= 0) return;
  const size_t n_tot = size_t(B) * size_t(Mm) * size_t(D);
  for (size_t i = 0; i < n_tot; ++i) z_out[i] = 0.0f;
  for (int b = 0; b < B; ++b) {
    const float* xb = x_in + size_t(b) * N * D;
    float* zb = z_out + size_t(b) * Mm * D;
    for (int n = 0; n < N; ++n) {
      const int m = int(mg.reg_of[static_cast<size_t>(n)]);
      const float* xn = xb + size_t(n) * D;
      float* zm = zb + size_t(m) * D;
      for (int d = 0; d < D; ++d) zm[d] += xn[d];
    }
    for (int m = 0; m < Mm; ++m) {
      const float inv = mg.reg_inv_cnt[static_cast<size_t>(m)];
      float* zm = zb + size_t(m) * D;
      for (int d = 0; d < D; ++d) zm[d] *= inv;
    }
  }
}

inline void CtrlWCycleRestrictBwdAdd(const CtrlMacroGrid& mg,
                                     const float* gz_in,
                                     int B, int D,
                                     float* gx_add) noexcept {
  const int N = int(mg.reg_of.size());
  const int Mm = mg.M;
  for (int b = 0; b < B; ++b) {
    const float* gzb = gz_in + size_t(b) * Mm * D;
    float* gxb = gx_add + size_t(b) * N * D;
    for (int n = 0; n < N; ++n) {
      const int m = int(mg.reg_of[static_cast<size_t>(n)]);
      const float inv = mg.reg_inv_cnt[static_cast<size_t>(m)];
      const float* gzm = gzb + size_t(m) * D;
      float* gxn = gxb + size_t(n) * D;
      for (int d = 0; d < D; ++d) gxn[d] += gzm[d] * inv;
    }
  }
}

inline void CtrlWCycleRestrictStemFwd(const CtrlMacroGrid& mg,
                                      const float* x_in,
                                      const float* kap_mac,
                                      int B, int D,
                                      float* z_m1_out,
                                      float* m_out) noexcept {
  const int Mm = mg.M;
  const int hs = D / 3;
  CtrlWCycleRestrictFwd(mg, x_in, B, D, z_m1_out);
  for (int h = 0; h < hs; ++h) {
    const float c_mac = kCtrlPoincareCMax * Sigf(kap_mac[h]);
    for (int bm = 0; bm < B * Mm; ++bm) {
      CtrlPoincareH3StemFwd(z_m1_out + size_t(bm) * D + h * 3, c_mac,
                            m_out + size_t(bm) * D + h * 3);
    }
  }
}

inline void CtrlWCycleRestrictStemBwd(const CtrlMacroGrid& mg,
                                      const float* x_in,
                                      const float* kap_mac,
                                      const float* gm_out,
                                      int B, int D,
                                      float* gx_add,
                                      float* g_kap_mac_add) {
  const int Mm = mg.M;
  const int hs = D / 3;
  std::vector<float> z_m1(size_t(B) * Mm * D);
  std::vector<float> gz_m1(size_t(B) * Mm * D, 0.0f);
  CtrlWCycleRestrictFwd(mg, x_in, B, D, z_m1.data());
  for (int h = 0; h < hs; ++h) {
    const float c_mac = kCtrlPoincareCMax * Sigf(kap_mac[h]);
    const float dc_dk = c_mac * (1.0f - 4.0f * c_mac);
    float g_c_sum = 0.0f;
    for (int bm = 0; bm < B * Mm; ++bm) {
      float g_c = 0.0f;
      CtrlPoincareH3StemBwd(z_m1.data() + size_t(bm) * D + h * 3, c_mac,
                            gm_out + size_t(bm) * D + h * 3,
                            gz_m1.data() + size_t(bm) * D + h * 3, g_c);
      g_c_sum += g_c;
    }
    g_kap_mac_add[h] += g_c_sum * dc_dk;
  }
  CtrlWCycleRestrictBwdAdd(mg, gz_m1.data(), B, D, gx_add);
}

inline void CtrlWCycleMacroMhaFwd(const CtrlMacroGrid& mg,
                                  const float* u_m,
                                  const float* w_mqkv,
                                  const float* e_mac,
                                  const float* w_mo,
                                  int B, int D, int H, int dh,
                                  float* y_m,
                                  std::vector<float>& qkv_m,
                                  std::vector<float>& o_m,
                                  std::vector<float>& scores_m,
                                  const float* g_mqkv = nullptr) {
  const int Mm = mg.M;
  if (B <= 0 || Mm <= 0 || D <= 0 || H <= 0 || dh <= 0) return;
  const int BM = B * Mm;
  const int Da = H * dh;
  const int mbins = mg.mac_bins;
  const float inv_sdh = 1.0f / std::sqrt(float(dh));
  qkv_m.resize(size_t(BM) * 3 * Da);
  o_m.resize(size_t(BM) * Da);
  scores_m.resize(static_cast<size_t>(Mm));
  GemmNt(u_m, w_mqkv, qkv_m.data(), BM, 3 * Da, D);
  if (g_mqkv) {
    for (int bm = 0; bm < BM; ++bm) {
      float* qrow = qkv_m.data() + size_t(bm) * 3 * Da;
      for (int r = 0; r < 3 * Da; ++r) qrow[r] *= g_mqkv[r];
    }
  }
  for (int b = 0; b < B; ++b) {
    const float* qkv_b = qkv_m.data() + size_t(b) * Mm * 3 * Da;
    float* ob = o_m.data() + size_t(b) * Mm * Da;
    for (int h = 0; h < H; ++h) {
      const float* eh = e_mac + size_t(h) * mbins;
      for (int i = 0; i < Mm; ++i) {
        const float* qi = qkv_b + size_t(i) * 3 * Da + h * dh;
        float smax = -1e30f;
        for (int j = 0; j < Mm; ++j) {
          const float* kj = qkv_b + size_t(j) * 3 * Da + Da + h * dh;
          float dot = 0.0f;
          for (int c = 0; c < dh; ++c) dot = std::fmaf(qi[c], kj[c], dot);
          const float sc = dot * inv_sdh + eh[mg.mac_orb_idx[size_t(i) * Mm + j]];
          scores_m[static_cast<size_t>(j)] = sc;
          if (sc > smax) smax = sc;
        }
        float esum = 0.0f;
        for (int j = 0; j < Mm; ++j) {
          const float e = std::exp(scores_m[static_cast<size_t>(j)] - smax);
          scores_m[static_cast<size_t>(j)] = e;
          esum += e;
        }
        const float inv_e = 1.0f / esum;
        float* oi = ob + size_t(i) * Da + h * dh;
        for (int c = 0; c < dh; ++c) oi[c] = 0.0f;
        for (int j = 0; j < Mm; ++j) {
          const float w = scores_m[static_cast<size_t>(j)] * inv_e;
          const float* vj = qkv_b + size_t(j) * 3 * Da + 2 * Da + h * dh;
          for (int c = 0; c < dh; ++c) oi[c] = std::fmaf(w, vj[c], oi[c]);
        }
      }
    }
  }
  GemmNt(o_m.data(), w_mo, y_m, BM, D, Da);
}

inline void CtrlWCycleMacroMhaBwd(const CtrlMacroGrid& mg,
                                  const float* u_m,
                                  const float* w_mqkv,
                                  const float* e_mac,
                                  const float* w_mo,
                                  int B, int D, int H, int dh,
                                  const float* gy_m,
                                  float* gu_m,
                                  float* g_w_mqkv_add,
                                  float* g_e_mac_add,
                                  float* g_w_mo_add,
                                  const float* g_mqkv = nullptr,
                                  float* g_g_mqkv_add = nullptr) {
  const int Mm = mg.M;
  if (B <= 0 || Mm <= 0 || D <= 0 || H <= 0 || dh <= 0) return;
  const int BM = B * Mm;
  const int Da = H * dh;
  const int mbins = mg.mac_bins;
  const float inv_sdh = 1.0f / std::sqrt(float(dh));

  std::vector<float> qkv_raw(size_t(BM) * 3 * Da);
  std::vector<float> qkv_m(size_t(BM) * 3 * Da);
  std::vector<float> o_m(size_t(BM) * Da, 0.0f);
  std::vector<float> w_attn(size_t(B) * H * Mm * Mm, 0.0f);
  GemmNt(u_m, w_mqkv, qkv_raw.data(), BM, 3 * Da, D);
  if (g_mqkv) {
    for (int bm = 0; bm < BM; ++bm) {
      const float* qr = qkv_raw.data() + size_t(bm) * 3 * Da;
      float* qm = qkv_m.data() + size_t(bm) * 3 * Da;
      for (int r = 0; r < 3 * Da; ++r) qm[r] = qr[r] * g_mqkv[r];
    }
  } else {
    std::memcpy(qkv_m.data(), qkv_raw.data(), qkv_raw.size() * sizeof(float));
  }
  for (int b = 0; b < B; ++b) {
    const float* qkv_b = qkv_m.data() + size_t(b) * Mm * 3 * Da;
    float* ob = o_m.data() + size_t(b) * Mm * Da;
    for (int h = 0; h < H; ++h) {
      const float* eh = e_mac + size_t(h) * mbins;
      for (int i = 0; i < Mm; ++i) {
        const float* qi = qkv_b + size_t(i) * 3 * Da + h * dh;
        float* wi = w_attn.data() + ((size_t(b) * H + h) * Mm + i) * Mm;
        float smax = -1e30f;
        for (int j = 0; j < Mm; ++j) {
          const float* kj = qkv_b + size_t(j) * 3 * Da + Da + h * dh;
          float dot = 0.0f;
          for (int c = 0; c < dh; ++c) dot = std::fmaf(qi[c], kj[c], dot);
          const float sc = dot * inv_sdh + eh[mg.mac_orb_idx[size_t(i) * Mm + j]];
          wi[j] = sc;
          if (sc > smax) smax = sc;
        }
        float esum = 0.0f;
        for (int j = 0; j < Mm; ++j) {
          wi[j] = std::exp(wi[j] - smax);
          esum += wi[j];
        }
        const float inv_e = 1.0f / esum;
        float* oi = ob + size_t(i) * Da + h * dh;
        for (int j = 0; j < Mm; ++j) {
          wi[j] *= inv_e;
          const float* vj = qkv_b + size_t(j) * 3 * Da + 2 * Da + h * dh;
          for (int c = 0; c < dh; ++c) oi[c] = std::fmaf(wi[j], vj[c], oi[c]);
        }
      }
    }
  }

  // Backward through Y_m = O_m @ W_mo^T
  std::vector<float> go_m(size_t(BM) * Da, 0.0f);
  for (int bm = 0; bm < BM; ++bm) {
    const float* gy = gy_m + size_t(bm) * D;
    const float* om = o_m.data() + size_t(bm) * Da;
    float* go = go_m.data() + size_t(bm) * Da;
    for (int d = 0; d < D; ++d) {
      const float gyd = gy[d];
      const float* wrow = w_mo + size_t(d) * Da;
      float* gwrow = g_w_mo_add + size_t(d) * Da;
      for (int a = 0; a < Da; ++a) {
        go[a]    += gyd * wrow[a];
        gwrow[a] += gyd * om[a];
      }
    }
  }

  // Backward through softmax attention
  std::vector<float> gqkv_m(size_t(BM) * 3 * Da, 0.0f);
  std::vector<float> gw_row(static_cast<size_t>(Mm));
  for (int b = 0; b < B; ++b) {
    const float* qkv_b  = qkv_m.data() + size_t(b) * Mm * 3 * Da;
    const float* gob    = go_m.data()  + size_t(b) * Mm * Da;
    float* gqkv_b       = gqkv_m.data() + size_t(b) * Mm * 3 * Da;
    for (int h = 0; h < H; ++h) {
      float* geh = g_e_mac_add + size_t(h) * mbins;
      for (int i = 0; i < Mm; ++i) {
        const float* qi  = qkv_b  + size_t(i) * 3 * Da + h * dh;
        const float* goi = gob    + size_t(i) * Da + h * dh;
        const float* wi  = w_attn.data() + ((size_t(b) * H + h) * Mm + i) * Mm;
        float* gqi       = gqkv_b + size_t(i) * 3 * Da + h * dh;
        float sum_wgw = 0.0f;
        for (int j = 0; j < Mm; ++j) {
          const float* vj = qkv_b  + size_t(j) * 3 * Da + 2 * Da + h * dh;
          float* gvj      = gqkv_b + size_t(j) * 3 * Da + 2 * Da + h * dh;
          float gwj = 0.0f;
          for (int c = 0; c < dh; ++c) {
            gwj += goi[c] * vj[c];
            gvj[c] += wi[j] * goi[c];
          }
          gw_row[static_cast<size_t>(j)] = gwj;
          sum_wgw += wi[j] * gwj;
        }
        for (int j = 0; j < Mm; ++j) {
          const float gsc = wi[j] * (gw_row[static_cast<size_t>(j)] - sum_wgw);
          geh[mg.mac_orb_idx[size_t(i) * Mm + j]] += gsc;
          const float gs = gsc * inv_sdh;
          const float* kj = qkv_b  + size_t(j) * 3 * Da + Da + h * dh;
          float* gkj      = gqkv_b + size_t(j) * 3 * Da + Da + h * dh;
          for (int c = 0; c < dh; ++c) {
            gqi[c] += gs * kj[c];
            gkj[c] += gs * qi[c];
          }
        }
      }
    }
  }

  // Optional diagonal Q/K/V adapter backward (`type 15: poincare_wcycle_l2`)
  if (g_mqkv) {
    for (int bm = 0; bm < BM; ++bm) {
      const float* qr = qkv_raw.data() + size_t(bm) * 3 * Da;
      float* gq = gqkv_m.data() + size_t(bm) * 3 * Da;
      for (int r = 0; r < 3 * Da; ++r) {
        if (g_g_mqkv_add) g_g_mqkv_add[r] += gq[r] * qr[r];
        gq[r] *= g_mqkv[r];
      }
    }
  }

  // Backward through QKV_raw = U_m @ W_mqkv^T
  const size_t gu_len = size_t(BM) * size_t(D);
  for (size_t i = 0; i < gu_len; ++i) gu_m[i] = 0.0f;
  for (int bm = 0; bm < BM; ++bm) {
    const float* gq = gqkv_m.data() + size_t(bm) * 3 * Da;
    const float* um = u_m + size_t(bm) * D;
    float* gu = gu_m + size_t(bm) * D;
    for (int r = 0; r < 3 * Da; ++r) {
      const float gqr = gq[r];
      const float* wrow = w_mqkv + size_t(r) * D;
      float* gwrow = g_w_mqkv_add + size_t(r) * D;
      for (int d = 0; d < D; ++d) {
        gu[d]    += gqr * wrow[d];
        gwrow[d] += gqr * um[d];
      }
    }
  }
}

inline void CtrlWCycleMacroTickFwd(const CtrlMacroGrid& mg,
                                   const float* m_in,
                                   const float* w_mqkv,
                                   const float* e_mac,
                                   const float* w_mo,
                                   const float* g_mac,
                                   float s_mac_t,
                                   const float* flq_mac_t,
                                   const float* kap_mac,
                                   int B, int D, int H, int dh,
                                   float* m_out,
                                   std::vector<float>& u_m,
                                   std::vector<float>& y_m,
                                   std::vector<float>& qkv_m,
                                   std::vector<float>& o_m,
                                   std::vector<float>& scores_m,
                                   double* out_boost_head = nullptr,
                                   double* out_bsp_head = nullptr,
                                   const float* g_mqkv = nullptr) {
  const int Mm = mg.M;
  if (B <= 0 || Mm <= 0 || D <= 0 || H <= 0 || dh <= 0) return;
  const int BM = B * Mm;
  const int hs = D / 3;
  u_m.resize(size_t(BM) * D);
  y_m.resize(size_t(BM) * D);
  ElemScaleSites(m_in, g_mac, u_m.data(), BM, D, s_mac_t);
  CtrlWCycleMacroMhaFwd(mg, u_m.data(), w_mqkv, e_mac, w_mo, B, D, H, dh,
                        y_m.data(), qkv_m, o_m, scores_m, g_mqkv);
  for (int h = 0; h < hs; ++h) {
    const float c_mac = kCtrlPoincareCMax * Sigf(kap_mac[h]);
    const float* fh = flq_mac_t + h * 3;
    double sum_boost = 0.0, sum_bn = 0.0;
    for (int bm = 0; bm < BM; ++bm) {
      const float* mi = m_in + size_t(bm) * D + h * 3;
      const float* yi = y_m.data() + size_t(bm) * D + h * 3;
      const float beff[3] = {fh[0] * yi[0], fh[1] * yi[1], fh[2] * yi[2]};
      if (out_boost_head || out_bsp_head) {
        const float b2 = beff[0]*beff[0] + beff[1]*beff[1] + beff[2]*beff[2];
        const float bn = std::sqrt(b2);
        sum_bn += double(bn);
        sum_boost += double(CtrlPoincareScale(c_mac * b2) * bn);
      }
      float xo[3];
      CtrlPoincareH3Fwd(mi, beff, c_mac, xo);
      float* mo = m_out + size_t(bm) * D + h * 3;
      mo[0] = xo[0]; mo[1] = xo[1]; mo[2] = xo[2];
    }
    if (out_boost_head) out_boost_head[h] += sum_boost / double(BM);
    if (out_bsp_head)   out_bsp_head[h]   += sum_bn / double(BM);
  }
}

inline void CtrlWCycleMacroTickBwd(const CtrlMacroGrid& mg,
                                   const float* m_in,
                                   const float* w_mqkv,
                                   const float* e_mac,
                                   const float* w_mo,
                                   const float* g_mac,
                                   float s_mac_t,
                                   const float* flq_mac_t,
                                   const float* kap_mac,
                                   int B, int D, int H, int dh,
                                   const float* gm_out,
                                   float* gm_in,
                                   float* g_w_mqkv_add,
                                   float* g_e_mac_add,
                                   float* g_w_mo_add,
                                   float* g_g_mac_add,
                                   float& g_s_mac_add,
                                   float* g_flq_mac_add,
                                   float* g_kap_mac_add,
                                   const float* g_mqkv = nullptr,
                                   float* g_g_mqkv_add = nullptr) {
  const int Mm = mg.M;
  if (B <= 0 || Mm <= 0 || D <= 0 || H <= 0 || dh <= 0) return;
  const int BM = B * Mm;
  const int hs = D / 3;
  std::vector<float> u_m(size_t(BM) * D), y_m(size_t(BM) * D);
  std::vector<float> qkv_m, o_m, scores_m;
  ElemScaleSites(m_in, g_mac, u_m.data(), BM, D, s_mac_t);
  CtrlWCycleMacroMhaFwd(mg, u_m.data(), w_mqkv, e_mac, w_mo, B, D, H, dh,
                        y_m.data(), qkv_m, o_m, scores_m, g_mqkv);

  std::vector<float> gy_m(size_t(BM) * D, 0.0f);
  for (int h = 0; h < hs; ++h) {
    const float c_mac = kCtrlPoincareCMax * Sigf(kap_mac[h]);
    const float dc_dk = c_mac * (1.0f - 4.0f * c_mac);
    const float* fh = flq_mac_t + h * 3;
    float g_c_sum = 0.0f;
    for (int bm = 0; bm < BM; ++bm) {
      const float* mi = m_in + size_t(bm) * D + h * 3;
      const float* yi = y_m.data() + size_t(bm) * D + h * 3;
      const float beff[3] = {fh[0] * yi[0], fh[1] * yi[1], fh[2] * yi[2]};
      float gmi[3]{}, gbeff[3]{};
      float g_c = 0.0f;
      CtrlPoincareH3Bwd(mi, beff, c_mac, gm_out + size_t(bm) * D + h * 3, gmi, gbeff, g_c);
      g_c_sum += g_c;
      float* dst_gm = gm_in + size_t(bm) * D + h * 3;
      float* dst_gy = gy_m.data() + size_t(bm) * D + h * 3;
      for (int q = 0; q < 3; ++q) {
        dst_gm[q] = gmi[q];
        g_flq_mac_add[h * 3 + q] += gbeff[q] * yi[q];
        dst_gy[q] = gbeff[q] * fh[q];
      }
    }
    g_kap_mac_add[h] += g_c_sum * dc_dk;
  }

  std::vector<float> gu_m(size_t(BM) * D, 0.0f);
  CtrlWCycleMacroMhaBwd(mg, u_m.data(), w_mqkv, e_mac, w_mo, B, D, H, dh,
                        gy_m.data(), gu_m.data(), g_w_mqkv_add, g_e_mac_add, g_w_mo_add,
                        g_mqkv, g_g_mqkv_add);

  for (int bm = 0; bm < BM; ++bm) {
    const float* mi = m_in + size_t(bm) * D;
    const float* gu = gu_m.data() + size_t(bm) * D;
    float* gmi = gm_in + size_t(bm) * D;
    for (int d = 0; d < D; ++d) {
      gmi[d]         += (s_mac_t * g_mac[d]) * gu[d];
      g_g_mac_add[d] += (s_mac_t * mi[d]) * gu[d];
      g_s_mac_add    += (g_mac[d] * mi[d]) * gu[d];
    }
  }
}

inline void CtrlWCycleProlongFwd(const CtrlMacroGrid& mg,
                                 const float* x_in,
                                 const float* m_cur,
                                 const float* flq_fb,
                                 const float* kap,
                                 int B, int D,
                                 float* x_out) noexcept {
  const int N = int(mg.reg_of.size());
  const int Mm = mg.M;
  const int hs = D / 3;
  for (int h = 0; h < hs; ++h) {
    const float c_h = kCtrlPoincareCMax * Sigf(kap[h]);
    const float* fh = flq_fb + h * 3;
    for (int b = 0; b < B; ++b) {
      const float* xb = x_in  + size_t(b) * N * D;
      const float* mb = m_cur + size_t(b) * Mm * D;
      float* xob      = x_out + size_t(b) * N * D;
      for (int n = 0; n < N; ++n) {
        const int m = int(mg.reg_of[static_cast<size_t>(n)]);
        const float* xn = xb + size_t(n) * D + h * 3;
        const float* mm = mb + size_t(m) * D + h * 3;
        const float beff[3] = {fh[0] * mm[0], fh[1] * mm[1], fh[2] * mm[2]};
        float xo[3];
        CtrlPoincareH3Fwd(xn, beff, c_h, xo);
        float* dst = xob + size_t(n) * D + h * 3;
        dst[0] = xo[0]; dst[1] = xo[1]; dst[2] = xo[2];
      }
    }
  }
}

inline void CtrlWCycleProlongBwd(const CtrlMacroGrid& mg,
                                 const float* x_in,
                                 const float* m_cur,
                                 const float* flq_fb,
                                 const float* kap,
                                 const float* gx_out,
                                 int B, int D,
                                 float* gx_in,
                                 float* gm_add,
                                 float* g_flq_fb_add,
                                 float* g_kap_add) noexcept {
  const int N = int(mg.reg_of.size());
  const int Mm = mg.M;
  const int hs = D / 3;
  for (int h = 0; h < hs; ++h) {
    const float c_h = kCtrlPoincareCMax * Sigf(kap[h]);
    const float dc_dk = c_h * (1.0f - 4.0f * c_h);
    const float* fh = flq_fb + h * 3;
    float g_c_sum = 0.0f;
    for (int b = 0; b < B; ++b) {
      const float* xb  = x_in   + size_t(b) * N * D;
      const float* mb  = m_cur  + size_t(b) * Mm * D;
      const float* gxb = gx_out + size_t(b) * N * D;
      float* gxib      = gx_in  + size_t(b) * N * D;
      float* gmb       = gm_add + size_t(b) * Mm * D;
      for (int n = 0; n < N; ++n) {
        const int m = int(mg.reg_of[static_cast<size_t>(n)]);
        const float* xn = xb + size_t(n) * D + h * 3;
        const float* mm = mb + size_t(m) * D + h * 3;
        const float beff[3] = {fh[0] * mm[0], fh[1] * mm[1], fh[2] * mm[2]};
        float gxi[3]{}, gbeff[3]{};
        float g_c = 0.0f;
        CtrlPoincareH3Bwd(xn, beff, c_h, gxb + size_t(n) * D + h * 3, gxi, gbeff, g_c);
        g_c_sum += g_c;
        float* dst_gx = gxib + size_t(n) * D + h * 3;
        float* dst_gm = gmb  + size_t(m) * D + h * 3;
        for (int q = 0; q < 3; ++q) {
          dst_gx[q] = gxi[q];
          g_flq_fb_add[h * 3 + q] += gbeff[q] * mm[q];
          dst_gm[q] += gbeff[q] * fh[q];
        }
      }
    }
    g_kap_add[h] += g_c_sum * dc_dk;
  }
}

inline void CtrlWCycleRestrictDriveFwd(const CtrlMacroGrid& mg,
                                       const float* x_in,
                                       const float* m_in,
                                       const float* flq_r2,
                                       const float* kap_mac,
                                       int B, int D,
                                       float* z_m2_out,
                                       float* m_out) noexcept {
  const int Mm = mg.M;
  if (B <= 0 || Mm <= 0 || D <= 0) return;
  const int BM = B * Mm;
  const int hs = D / 3;
  CtrlWCycleRestrictFwd(mg, x_in, B, D, z_m2_out);
  for (int h = 0; h < hs; ++h) {
    const float c_mac = kCtrlPoincareCMax * Sigf(kap_mac[h]);
    const float* fh = flq_r2 + h * 3;
    for (int bm = 0; bm < BM; ++bm) {
      const float* mi = m_in + size_t(bm) * D + h * 3;
      const float* zi = z_m2_out + size_t(bm) * D + h * 3;
      const float beff[3] = {fh[0] * zi[0], fh[1] * zi[1], fh[2] * zi[2]};
      float xo[3];
      CtrlPoincareH3Fwd(mi, beff, c_mac, xo);
      float* mo = m_out + size_t(bm) * D + h * 3;
      mo[0] = xo[0]; mo[1] = xo[1]; mo[2] = xo[2];
    }
  }
}

inline void CtrlWCycleRestrictDriveBwd(const CtrlMacroGrid& mg,
                                       const float* x_in,
                                       const float* m_in,
                                       const float* flq_r2,
                                       const float* kap_mac,
                                       const float* gm_out,
                                       int B, int D,
                                       float* gm_in,
                                       float* gx_add,
                                       float* g_flq_r2_add,
                                       float* g_kap_mac_add) {
  const int Mm = mg.M;
  if (B <= 0 || Mm <= 0 || D <= 0) return;
  const int BM = B * Mm;
  const int hs = D / 3;
  std::vector<float> z_m2(size_t(BM) * D);
  std::vector<float> gz_m2(size_t(BM) * D, 0.0f);
  CtrlWCycleRestrictFwd(mg, x_in, B, D, z_m2.data());
  for (int h = 0; h < hs; ++h) {
    const float c_mac = kCtrlPoincareCMax * Sigf(kap_mac[h]);
    const float dc_dk = c_mac * (1.0f - 4.0f * c_mac);
    const float* fh = flq_r2 + h * 3;
    float g_c_sum = 0.0f;
    for (int bm = 0; bm < BM; ++bm) {
      const float* mi = m_in + size_t(bm) * D + h * 3;
      const float* zi = z_m2.data() + size_t(bm) * D + h * 3;
      const float beff[3] = {fh[0] * zi[0], fh[1] * zi[1], fh[2] * zi[2]};
      float gmi[3]{}, gbeff[3]{};
      float g_c = 0.0f;
      CtrlPoincareH3Bwd(mi, beff, c_mac, gm_out + size_t(bm) * D + h * 3, gmi, gbeff, g_c);
      g_c_sum += g_c;
      float* dst_gm = gm_in + size_t(bm) * D + h * 3;
      float* dst_gz = gz_m2.data() + size_t(bm) * D + h * 3;
      for (int q = 0; q < 3; ++q) {
        dst_gm[q] = gmi[q];
        g_flq_r2_add[h * 3 + q] += gbeff[q] * zi[q];
        dst_gz[q] = gbeff[q] * fh[q];
      }
    }
    g_kap_mac_add[h] += g_c_sum * dc_dk;
  }
  CtrlWCycleRestrictBwdAdd(mg, gz_m2.data(), B, D, gx_add);
}

inline void CtrlWCycleReadoutPrepFwd(const CtrlMacroGrid& mg,
                                     const float* x_cur,
                                     const float* m_cur,
                                     const float* g_fin,
                                     const float* g_fin_mac,
                                     const float* g_pm,
                                     int B, int D,
                                     float* s_pol_out,
                                     float* g_mean_out,
                                     float* g_mac_mean_out) noexcept {
  const int N = int(mg.reg_of.size());
  const int Mm = mg.M;
  const float invN = 1.0f / float(N);
  const float invM = 1.0f / float(Mm);
  for (int b = 0; b < B; ++b) {
    const float* xb = x_cur + size_t(b) * N * D;
    const float* mb = m_cur + size_t(b) * Mm * D;
    float* spb      = s_pol_out + size_t(b) * N * D;
    float* gmb      = g_mean_out + size_t(b) * D;
    float* gmmb     = g_mac_mean_out + size_t(b) * D;
    for (int d = 0; d < D; ++d) {
      gmb[d]  = 0.0f;
      gmmb[d] = 0.0f;
    }
    for (int n = 0; n < N; ++n) {
      const int m = int(mg.reg_of[static_cast<size_t>(n)]);
      const float* xn = xb + size_t(n) * D;
      const float* mm = mb + size_t(m) * D;
      float* spn = spb + size_t(n) * D;
      for (int d = 0; d < D; ++d) {
        const float gx = g_fin[d] * xn[d];
        gmb[d] += gx;
        spn[d]  = std::fmaf(g_pm[d], mm[d], gx);
      }
    }
    for (int d = 0; d < D; ++d) gmb[d] *= invN;
    for (int m = 0; m < Mm; ++m) {
      const float* mm = mb + size_t(m) * D;
      for (int d = 0; d < D; ++d) gmmb[d] += g_fin_mac[d] * mm[d];
    }
    for (int d = 0; d < D; ++d) gmmb[d] *= invM;
  }
}

inline void CtrlWCycleReadoutPrepBwd(const CtrlMacroGrid& mg,
                                     const float* x_cur,
                                     const float* m_cur,
                                     const float* g_fin,
                                     const float* g_fin_mac,
                                     const float* g_pm,
                                     const float* gs_pol,
                                     const float* g_gmean,
                                     const float* g_gmac_mean,
                                     int B, int D,
                                     float* gx_add,
                                     float* gm_add,
                                     float* g_g_fin_add,
                                     float* g_g_fin_mac_add,
                                     float* g_g_pm_add) noexcept {
  const int N = int(mg.reg_of.size());
  const int Mm = mg.M;
  const float invN = 1.0f / float(N);
  const float invM = 1.0f / float(Mm);
  for (int b = 0; b < B; ++b) {
    const float* xb   = x_cur + size_t(b) * N * D;
    const float* mb   = m_cur + size_t(b) * Mm * D;
    const float* gspb = gs_pol + size_t(b) * N * D;
    const float* ggmb = g_gmean + size_t(b) * D;
    const float* ggmm = g_gmac_mean + size_t(b) * D;
    float* gxb        = gx_add + size_t(b) * N * D;
    float* gmb        = gm_add + size_t(b) * Mm * D;
    for (int n = 0; n < N; ++n) {
      const int m = int(mg.reg_of[static_cast<size_t>(n)]);
      const float* xn  = xb   + size_t(n) * D;
      const float* mm  = mb   + size_t(m) * D;
      const float* gsp = gspb + size_t(n) * D;
      float* gxn       = gxb  + size_t(n) * D;
      float* gmm       = gmb  + size_t(m) * D;
      for (int d = 0; d < D; ++d) {
        const float gx_s = gsp[d] + invN * ggmb[d];
        gxn[d]         += g_fin[d] * gx_s;
        g_g_fin_add[d] += xn[d] * gx_s;
        gmm[d]         += g_pm[d] * gsp[d];
        g_g_pm_add[d]  += mm[d] * gsp[d];
      }
    }
    for (int m = 0; m < Mm; ++m) {
      const float* mm = mb  + size_t(m) * D;
      float* gmm      = gmb + size_t(m) * D;
      for (int d = 0; d < D; ++d) {
        const float gm_s = invM * ggmm[d];
        gmm[d]             += g_fin_mac[d] * gm_s;
        g_g_fin_mac_add[d] += mm[d] * gm_s;
      }
    }
  }
}

}  // namespace detail

inline void CtrlReferenceForward(const CtrlSpec& sp,
                                 const std::vector<float>& params_in,
                                 const uint8_t* planes_u8,
                                 int B,
                                 float* out_logits,
                                 float* out_val,
                                 float* out_mar = nullptr,
                                 float* out_promo = nullptr,
                                 bool use_int8_quant = false,
                                 bool unscale_margin = false) {
  std::vector<float> q_buf;
  const float* p = params_in.data();
  if (use_int8_quant && !sp.prequantized) {
    q_buf = params_in;
    CtrlQuantizeInPlace(sp, q_buf.data(), true, false, nullptr);
    p = q_buf.data();
  }

  const auto& g = sp.game;
  const int R = g.R, C = g.C, N = g.N, C_in = g.C_in;
  const int D = sp.D, M = B * N;
  const float invN = 1.0f / float(N);

  // 0. Global average pool of raw input planes (`gap[B, C_in]`) — matches spinor_ir.h
  std::vector<float> gap(size_t(B) * C_in, 0.0f);
  for (int b = 0; b < B; ++b) {
    const uint8_t* pb = planes_u8 + size_t(b) * C_in * N;
    for (int c = 0; c < C_in; ++c) {
      int sum = 0;
      const uint8_t* pc = pb + size_t(c) * N;
      for (int sq = 0; sq < N; ++sq) sum += int(pc[sq]);
      gap[size_t(b) * C_in + c] = float(sum) * invN;
    }
  }

  // 1. Input Stem (1x1 for RelViT, zero-padded 3x3 for ResNet-SE)
  std::vector<float> x(size_t(M) * D, 0.0f);
  const float* w_in = p + sp.off_w_in;
  const float* b_in = p + sp.off_b_in;
  if (!sp.stem_3x3) {
    std::vector<float> x_in(size_t(M) * C_in, 0.0f);
    for (int b = 0; b < B; ++b) {
      const uint8_t* pb = planes_u8 + size_t(b) * C_in * N;
      for (int sq = 0; sq < N; ++sq) {
        float* dst = x_in.data() + size_t(b * N + sq) * C_in;
        for (int c = 0; c < C_in; ++c) dst[c] = float(pb[size_t(c) * N + sq]);
      }
    }
    detail::GemmNt(x_in.data(), w_in, x.data(), M, D, C_in);
  } else {
    const int K_stem = 9 * C_in;
    std::vector<float> col(size_t(M) * K_stem, 0.0f);
    for (int b = 0; b < B; ++b) {
      const uint8_t* pb = planes_u8 + size_t(b) * C_in * N;
      for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
          float* dst = col.data() + size_t(b * N + r * C + c) * K_stem;
          for (int ky = 0; ky < 3; ++ky) {
            const int nr = r + ky - 1;
            if (nr < 0 || nr >= R) continue;
            for (int kx = 0; kx < 3; ++kx) {
              const int nc = c + kx - 1;
              if (nc < 0 || nc >= C) continue;
              const int nsq = nr * C + nc;
              float* tap = dst + (ky * 3 + kx) * C_in;
              for (int ci = 0; ci < C_in; ++ci) tap[ci] = float(pb[size_t(ci) * N + nsq]);
            }
          }
        }
      }
    }
    detail::GemmNt(col.data(), w_in, x.data(), M, D, K_stem);
  }
  for (int m = 0; m < M; ++m) {
    float* xm = x.data() + size_t(m) * D;
    for (int d = 0; d < D; ++d) xm[d] += b_in[d];
  }

  // If LLG/Mobius/Poincare (ctrl_type 4,5,6,8,9,10,12,13,14): project stem onto manifold & optional T_0!
  const int hs = sp.HSpin();
  std::vector<float> t0_buf;
  if (sp.IsLlg()) {
    for (int m = 0; m < M; ++m) {
      float* sm = x.data() + size_t(m) * D;
      if (sp.UsesPoincareBall()) {
        const float* kap = p + sp.off_kap;
        for (int h = 0; h < hs; ++h) {
          const float c_h = kCtrlPoincareCMax * detail::Sigf(kap[h]);
          float xo[3];
          detail::CtrlPoincareH3StemFwd(sm + h * 3, c_h, xo);
          sm[h * 3 + 0] = xo[0]; sm[h * 3 + 1] = xo[1]; sm[h * 3 + 2] = xo[2];
        }
      } else if (sp.IsWeyl()) {
        for (int h = 0; h < hs; ++h) {
          float xo[3];
          detail::CtrlWeylStemFwd(sm + h * 3, xo);
          sm[h * 3 + 0] = xo[0]; sm[h * 3 + 1] = xo[1]; sm[h * 3 + 2] = xo[2];
        }
      } else if (sp.IsS7()) {
        for (int h = 0; h < hs; ++h) {
          float* sh = sm + h * 8;
          float n2 = kCtrlS0Eps;
          for (int q = 0; q < 8; ++q) n2 += sh[q] * sh[q];
          const float inv = 1.0f / std::sqrt(n2);
          for (int q = 0; q < 8; ++q) sh[q] *= inv;
        }
      } else {
        for (int h = 0; h < hs; ++h) {
          const float z0 = sm[h * 3 + 0], z1 = sm[h * 3 + 1], z2 = sm[h * 3 + 2];
          const float inv = 1.0f / std::sqrt(z0*z0 + z1*z1 + z2*z2 + kCtrlS0Eps);
          sm[h * 3 + 0] = z0 * inv;
          sm[h * 3 + 1] = z1 * inv;
          sm[h * 3 + 2] = z2 * inv;
        }
      }
    }
    if (sp.HasTether()) {
      t0_buf.resize(size_t(M) * D);
      const auto& blk0 = sp.blocks[0];
      const float* a_teth = p + blk0.off_a_teth;
      const float* b_mix  = p + blk0.off_b_mix;
      for (int m = 0; m < M; ++m) {
        const float* s0 = x.data() + size_t(m) * D;
        float* t0 = t0_buf.data() + size_t(m) * D;
        if (sp.HasDiagTether()) {
          for (int d = 0; d < D; ++d) t0[d] = b_mix[d] + a_teth[d] * s0[d];
        } else {
          for (int h = 0; h < hs; ++h) {
            const float* ah = a_teth + size_t(h) * 9u;
            const float* sh = s0 + h * 3;
            t0[h * 3 + 0] = b_mix[h * 3 + 0] + ah[0]*sh[0] + ah[1]*sh[1] + ah[2]*sh[2];
            t0[h * 3 + 1] = b_mix[h * 3 + 1] + ah[3]*sh[0] + ah[4]*sh[1] + ah[5]*sh[2];
            t0[h * 3 + 2] = b_mix[h * 3 + 2] + ah[6]*sh[0] + ah[7]*sh[1] + ah[8]*sh[2];
          }
        }
      }
    }
  }

  // 2. Backbone Ticks k = 0 .. K-1
  const std::vector<uint16_t> rel_lut = (sp.HasRelAttn() && !sp.use_loxo_rel)
      ? CtrlBuildRelBinLut(g.sym_mode, R, C)
      : std::vector<uint16_t>{};
  const std::vector<float> dist_lut = (sp.HasRelAttn() && sp.use_loxo_rel)
      ? CtrlBuildDistLut(g.sym_mode, R, C)
      : std::vector<float>{};

  std::vector<float> u(size_t(M) * D);
  std::vector<float> y_sp(size_t(M) * D);
  std::vector<float> gu(size_t(M) * 2 * sp.d_ff);
  std::vector<float> h_act(size_t(M) * sp.d_ff);
  std::vector<float> m_out(size_t(M) * D);

  std::vector<float> qkv, o_raw, scores, tmp_loc, im2col_buf, se_p, se_h, se_gb;
  if (sp.HasRelAttn()) {
    const int Da = sp.AttnDim();
    qkv.resize(size_t(M) * 3 * Da);
    o_raw.resize(size_t(M) * Da);
    scores.resize(static_cast<size_t>(N));
  }
  if (sp.HasDw5Conv())      tmp_loc.resize(size_t(M) * D);
  if (sp.HasDenseConv3x3()) im2col_buf.resize(size_t(M) * 9 * D);
  if (sp.HasSE()) {
    se_p.resize(static_cast<size_t>(2 * D));
    se_h.resize(static_cast<size_t>(sp.se_r));
    se_gb.resize(static_cast<size_t>(2 * D));
  }

  CtrlMacroGrid mg_wcycle;
  std::vector<float> m_wcycle, z_wcycle, u_mac, y_mac, qkv_mac, o_mac, scores_mac;
  std::vector<float> w_dw5_eff;
  const float* w_mqkv_p = nullptr;
  const float* w_mo_p   = nullptr;
  const float* g_mqkv_p = nullptr;
  if (sp.HasDw5Stencil()) {
    const auto sb = CtrlBuildDw5StencilBasis(g);
    w_dw5_eff.resize(size_t(D) * 25u);
    detail::CtrlDw5ExpandStencil(sb, p + sp.blocks[0].off_w_st, D, w_dw5_eff.data());
  }
  if (sp.HasMacroWCycle()) {
    mg_wcycle = CtrlBuildMacroGrid(R, C, g.sym_mode);
    m_wcycle.resize(size_t(B) * mg_wcycle.M * D, 0.0f);
    z_wcycle.resize(size_t(B) * mg_wcycle.M * D, 0.0f);
    w_mqkv_p = sp.HasSharedMacroQkv() ? (p + sp.blocks[0].off_w_qkv) : (p + sp.off_w_mqkv);
    w_mo_p   = sp.HasSharedMacroQkv() ? (p + sp.blocks[0].off_w_o)   : (p + sp.off_w_mo);
    g_mqkv_p = sp.HasSharedMacroQkv() ? (p + sp.off_g_mqkv)          : nullptr;
  }
  const int k_wcycle_mid = sp.K / 2;

  for (int k = 0; k < sp.K; ++k) {
    const auto& blk = sp.blocks[static_cast<size_t>(sp.BlockIdxForTick(k))];

    // --- Sublayer A: Spatial Mixer -> LayerScale / CayleyRes (0,1,2,3,7,11) OR Geometric LLG (4,5,6,8,9,10,12..15) ---
    const float* sp_in = x.data();
    if (sp.UsesRmsNorm()) {
      detail::RmsNormSites(x.data(), p + blk.off_g_a, u.data(), M, D);
      sp_in = u.data();
    } else if (sp.HasElemScale()) {
      const float sa_k = sp.HasTickInputGain() ? p[sp.off_sa + k] : 1.0f;
      detail::ElemScaleSites(x.data(), p + blk.off_g_a, u.data(), M, D, sa_k);
      sp_in = u.data();
    }

    detail::CtrlSpatialSublayerFwd(sp, blk, p, sp_in, rel_lut, dist_lut, B, y_sp.data(),
                                   qkv, o_raw, scores, tmp_loc, im2col_buf, se_p, se_h, se_gb,
                                   w_dw5_eff.empty() ? nullptr : w_dw5_eff.data());

    if (!sp.IsLlg()) {
      const float* alpha_a = p + sp.off_alpha_a + size_t(k) * D;
      if (sp.IsCayleyRes()) {
        const float* om_ak = p + sp.off_om_a + size_t(k) * hs;
        for (int h = 0; h < hs; ++h) {
          const float c_om = om_ak[h];  // unconstrained signed!
          const float* ah = alpha_a + h * 3;
          for (int m = 0; m < M; ++m) {
            float* xm = x.data() + size_t(m) * D + h * 3;
            const float* bm = y_sp.data() + size_t(m) * D + h * 3;
            float xo[3];
            detail::CtrlCayleyResFwd(xm, bm, c_om, ah, xo);
            xm[0] = xo[0]; xm[1] = xo[1]; xm[2] = xo[2];
          }
        }
      } else {
        for (int m = 0; m < M; ++m) {
          float* xm = x.data() + size_t(m) * D;
          const float* ym = y_sp.data() + size_t(m) * D;
          for (int d = 0; d < D; ++d) xm[d] = std::fmaf(alpha_a[d], ym[d], xm[d]);
        }
      }
    } else if (sp.UsesPoincareBall()) {
      const float* flq_ak = p + sp.off_flq_a + size_t(k) * D;
      const float* kap    = p + sp.off_kap;
      for (int h = 0; h < hs; ++h) {
        const float c_h = kCtrlPoincareCMax * detail::Sigf(kap[h]);
        const float* fh = flq_ak + h * 3;
        for (int m = 0; m < M; ++m) {
          float* xm = x.data() + size_t(m) * D + h * 3;
          const float* ym = y_sp.data() + size_t(m) * D + h * 3;
          const float beff[3] = {fh[0] * ym[0], fh[1] * ym[1], fh[2] * ym[2]};
          float xo[3];
          detail::CtrlPoincareH3Fwd(xm, beff, c_h, xo);
          xm[0] = xo[0]; xm[1] = xo[1]; xm[2] = xo[2];
        }
      }
    } else if (sp.IsMobiusS2()) {
      const float* flq_ak = p + sp.off_flq_a + size_t(k) * D;
      for (int h = 0; h < hs; ++h) {
        const float* fh = flq_ak + h * 3;
        for (int m = 0; m < M; ++m) {
          float* sm = x.data() + size_t(m) * D + h * 3;
          const float* ym = y_sp.data() + size_t(m) * D + h * 3;
          const float beff[3] = {fh[0] * ym[0], fh[1] * ym[1], fh[2] * ym[2]};
          float so[3];
          detail::CtrlS2MobiusFwd(sm, beff, so);
          sm[0] = so[0]; sm[1] = so[1]; sm[2] = so[2];
        }
      }
    } else {
      const float* om_ak  = p + sp.off_om_a  + size_t(k) * hs;
      const float* gam_ak = p + sp.off_gam_a + size_t(k) * hs;
      const float* rho_ak = sp.IsWeyl()      ? (p + sp.off_rho_a + size_t(k) * hs) : nullptr;
      const float* flq_ak = sp.IsFloquetS2() ? (p + sp.off_flq_a + size_t(k) * D)  : nullptr;
      for (int h = 0; h < hs; ++h) {
        const float c_om = sp.HasSignedOm() ? om_ak[h] : detail::Spf(om_ak[h]);
        const float gam  = kCtrlGamMax * detail::Sigf(gam_ak[h]);
        if (sp.IsWeyl()) {
          const float beta_r = detail::Sigf(rho_ak[h]);
          for (int m = 0; m < M; ++m) {
            float* xm = x.data() + size_t(m) * D + h * 3;
            const float* bm = y_sp.data() + size_t(m) * D + h * 3;
            float xo[3];
            detail::CtrlWeylLlgFwd(xm, bm, c_om, gam, beta_r, xo);
            xm[0] = xo[0]; xm[1] = xo[1]; xm[2] = xo[2];
          }
        } else if (sp.IsS7()) {
          for (int m = 0; m < M; ++m) {
            float* sm = x.data() + size_t(m) * D + h * 8;
            const float* bm = y_sp.data() + size_t(m) * D + h * 8;
            float so[8];
            detail::CtrlS7LlgFwd(sm, bm, c_om, gam, so);
            for (int q = 0; q < 8; ++q) sm[q] = so[q];
          }
        } else if (sp.IsFloquetS2()) {
          const float* fh = flq_ak + h * 3;
          for (int m = 0; m < M; ++m) {
            float* sm = x.data() + size_t(m) * D + h * 3;
            const float* ym = y_sp.data() + size_t(m) * D + h * 3;
            const float beff[3] = {fh[0] * ym[0], fh[1] * ym[1], fh[2] * ym[2]};
            float so[3];
            detail::CtrlS2LlgFwd(sm, beff, c_om, gam, so);
            sm[0] = so[0]; sm[1] = so[1]; sm[2] = so[2];
          }
        } else {
          for (int m = 0; m < M; ++m) {
            float* sm = x.data() + size_t(m) * D + h * 3;
            const float* bm = y_sp.data() + size_t(m) * D + h * 3;
            float so[3];
            detail::CtrlS2LlgFwd(sm, bm, c_om, gam, so);
            sm[0] = so[0]; sm[1] = so[1]; sm[2] = so[2];
          }
        }
      }
    }

    // --- Sublayer B: SwiGLU (+ Tether/Zeeman for LLG) -> LayerScale / CayleyRes OR Geometric LLG ---
    const float* mlp_in = x.data();
    if (sp.UsesRmsNorm()) {
      detail::RmsNormSites(x.data(), p + blk.off_g_m, u.data(), M, D);
      mlp_in = u.data();
    } else if (sp.HasElemScale()) {
      const float sm_k = sp.HasTickInputGain() ? p[sp.off_sm + k] : 1.0f;
      detail::ElemScaleSites(x.data(), p + blk.off_g_m, u.data(), M, D, sm_k);
      mlp_in = u.data();
    }
    detail::GemmNt(mlp_in, p + blk.off_w_gu, gu.data(), M, 2 * sp.d_ff, D);
    for (int m = 0; m < M; ++m) {
      const float* gm = gu.data() + size_t(m) * 2 * sp.d_ff;
      const float* um = gm + sp.d_ff;
      float* hm = h_act.data() + size_t(m) * sp.d_ff;
      for (int j = 0; j < sp.d_ff; ++j) hm[j] = detail::Siluf(gm[j]) * um[j];
    }
    detail::GemmNt(h_act.data(), p + blk.off_w_dn, m_out.data(), M, D, sp.d_ff);

    if (!sp.IsLlg()) {
      const float* alpha_m = p + sp.off_alpha_m + size_t(k) * D;
      if (sp.IsCayleyRes()) {
        const float* om_mk = p + sp.off_om_m + size_t(k) * hs;
        for (int h = 0; h < hs; ++h) {
          const float c_om = om_mk[h];  // unconstrained signed!
          const float* ah = alpha_m + h * 3;
          for (int m = 0; m < M; ++m) {
            float* xm = x.data() + size_t(m) * D + h * 3;
            const float* bm = m_out.data() + size_t(m) * D + h * 3;
            float xo[3];
            detail::CtrlCayleyResFwd(xm, bm, c_om, ah, xo);
            xm[0] = xo[0]; xm[1] = xo[1]; xm[2] = xo[2];
          }
        }
      } else {
        for (int m = 0; m < M; ++m) {
          float* xm = x.data() + size_t(m) * D;
          const float* mm = m_out.data() + size_t(m) * D;
          for (int d = 0; d < D; ++d) xm[d] = std::fmaf(alpha_m[d], mm[d], xm[d]);
        }
      }
    } else if (sp.UsesPoincareBall()) {
      const float* flq_mk = p + sp.off_flq_m + size_t(k) * D;
      const float* kap    = p + sp.off_kap;
      for (int h = 0; h < hs; ++h) {
        const float c_h = kCtrlPoincareCMax * detail::Sigf(kap[h]);
        const float* fh = flq_mk + h * 3;
        for (int m = 0; m < M; ++m) {
          float* xm = x.data() + size_t(m) * D + h * 3;
          const float* mm = m_out.data() + size_t(m) * D + h * 3;
          const float beff[3] = {fh[0] * mm[0], fh[1] * mm[1], fh[2] * mm[2]};
          float xo[3];
          detail::CtrlPoincareH3Fwd(xm, beff, c_h, xo);
          xm[0] = xo[0]; xm[1] = xo[1]; xm[2] = xo[2];
        }
      }
    } else if (sp.IsMobiusS2()) {
      const float* flq_mk = p + sp.off_flq_m + size_t(k) * D;
      for (int h = 0; h < hs; ++h) {
        const float* fh = flq_mk + h * 3;
        for (int m = 0; m < M; ++m) {
          float* sm = x.data() + size_t(m) * D + h * 3;
          const float* mm = m_out.data()  + size_t(m) * D + h * 3;
          const float* tm = t0_buf.data() + size_t(m) * D + h * 3;
          const float bvec[3] = {fh[0] * mm[0] + tm[0], fh[1] * mm[1] + tm[1], fh[2] * mm[2] + tm[2]};
          float so[3];
          detail::CtrlS2MobiusFwd(sm, bvec, so);
          sm[0] = so[0]; sm[1] = so[1]; sm[2] = so[2];
        }
      }
    } else {
      const float* om_mk  = p + sp.off_om_m  + size_t(k) * hs;
      const float* gam_mk = p + sp.off_gam_m + size_t(k) * hs;
      const float* rho_mk = sp.IsWeyl()      ? (p + sp.off_rho_m + size_t(k) * hs) : nullptr;
      const float* flq_mk = sp.IsFloquetS2() ? (p + sp.off_flq_m + size_t(k) * D)  : nullptr;
      for (int h = 0; h < hs; ++h) {
        const float c_om = sp.HasSignedOm() ? om_mk[h] : detail::Spf(om_mk[h]);
        const float gam  = kCtrlGamMax * detail::Sigf(gam_mk[h]);
        if (sp.IsWeyl()) {
          const float beta_r = detail::Sigf(rho_mk[h]);
          for (int m = 0; m < M; ++m) {
            float* xm = x.data() + size_t(m) * D + h * 3;
            const float* mm = m_out.data()  + size_t(m) * D + h * 3;
            const float* tm = t0_buf.data() + size_t(m) * D + h * 3;
            const float bvec[3] = {mm[0] + tm[0], mm[1] + tm[1], mm[2] + tm[2]};
            float xo[3];
            detail::CtrlWeylLlgFwd(xm, bvec, c_om, gam, beta_r, xo);
            xm[0] = xo[0]; xm[1] = xo[1]; xm[2] = xo[2];
          }
        } else if (sp.IsS7()) {
          for (int m = 0; m < M; ++m) {
            float* sm = x.data() + size_t(m) * D + h * 8;
            const float* mm = m_out.data()  + size_t(m) * D + h * 8;
            const float* tm = t0_buf.data() + size_t(m) * D + h * 8;
            float bvec[8];
            for (int q = 0; q < 8; ++q) bvec[q] = mm[q] + tm[q];
            float so[8];
            detail::CtrlS7LlgFwd(sm, bvec, c_om, gam, so);
            for (int q = 0; q < 8; ++q) sm[q] = so[q];
          }
        } else if (sp.IsFloquetS2()) {
          const float* fh = flq_mk + h * 3;
          for (int m = 0; m < M; ++m) {
            float* sm = x.data() + size_t(m) * D + h * 3;
            const float* mm = m_out.data()  + size_t(m) * D + h * 3;
            const float* tm = t0_buf.data() + size_t(m) * D + h * 3;
            const float bvec[3] = {fh[0] * mm[0] + tm[0], fh[1] * mm[1] + tm[1], fh[2] * mm[2] + tm[2]};
            float so[3];
            detail::CtrlS2LlgFwd(sm, bvec, c_om, gam, so);
            sm[0] = so[0]; sm[1] = so[1]; sm[2] = so[2];
          }
        } else {
          for (int m = 0; m < M; ++m) {
            float* sm = x.data() + size_t(m) * D + h * 3;
            const float* mm = m_out.data()  + size_t(m) * D + h * 3;
            const float* tm = t0_buf.data() + size_t(m) * D + h * 3;
            const float bvec[3] = {mm[0] + tm[0], mm[1] + tm[1], mm[2] + tm[2]};
            float so[3];
            detail::CtrlS2LlgFwd(sm, bvec, c_om, gam, so);
            sm[0] = so[0]; sm[1] = so[1]; sm[2] = so[2];
          }
        }
      }
    }

    // W-Cycle Mid-Bridge after Micro Leg 1 (k == K/2 - 1): Restrict1 -> Macro Valley 1 -> Prolong1 Feedback!
    if (sp.HasMacroWCycle() && k == k_wcycle_mid - 1) {
      detail::CtrlWCycleRestrictStemFwd(mg_wcycle, x.data(), p + sp.off_kap_mac, B, D,
                                        z_wcycle.data(), m_wcycle.data());
      const int km1 = sp.K_m / 2;
      for (int t = 0; t < km1; ++t) {
        detail::CtrlWCycleMacroTickFwd(
            mg_wcycle, m_wcycle.data(),
            w_mqkv_p, p + sp.off_e_mac, w_mo_p,
            p + sp.off_g_mac, p[sp.off_s_mac + t],
            p + sp.off_flq_mac + size_t(t) * D, p + sp.off_kap_mac,
            B, D, sp.H, sp.HeadDim(), m_wcycle.data(),
            u_mac, y_mac, qkv_mac, o_mac, scores_mac,
            nullptr, nullptr, g_mqkv_p);
      }
      detail::CtrlWCycleProlongFwd(mg_wcycle, x.data(), m_wcycle.data(),
                                   p + sp.off_flq_fb, p + sp.off_kap, B, D, x.data());
    }
  }

  // W-Cycle Open Front after Micro Leg 2: Restrict2 Drive -> Macro Valley 2!
  if (sp.HasMacroWCycle()) {
    detail::CtrlWCycleRestrictDriveFwd(mg_wcycle, x.data(), m_wcycle.data(),
                                       p + sp.off_flq_r2, p + sp.off_kap_mac, B, D,
                                       z_wcycle.data(), m_wcycle.data());
    const int km1 = sp.K_m / 2;
    for (int t = km1; t < sp.K_m; ++t) {
      detail::CtrlWCycleMacroTickFwd(
          mg_wcycle, m_wcycle.data(),
          w_mqkv_p, p + sp.off_e_mac, w_mo_p,
          p + sp.off_g_mac, p[sp.off_s_mac + t],
          p + sp.off_flq_mac + size_t(t) * D, p + sp.off_kap_mac,
          B, D, sp.H, sp.HeadDim(), m_wcycle.data(),
          u_mac, y_mac, qkv_mac, o_mac, scores_mac,
          nullptr, nullptr, g_mqkv_p);
    }
  }

  // 3. Final Readout Prep: Unburied W-Cycle (14,15) OR RMSNorm (0,1,2,3,7,11) OR ElemScale (10,12,13) OR direct (4,5,6,8,9)
  std::vector<float> S_cur(size_t(M) * D);
  std::vector<float> g_mean(size_t(B) * D);
  std::vector<float> g_std(size_t(B) * D);
  if (sp.HasMacroWCycle()) {
    detail::CtrlWCycleReadoutPrepFwd(
        mg_wcycle, x.data(), m_wcycle.data(),
        p + sp.off_g_fin, p + sp.off_g_fin_mac, p + sp.off_g_pm,
        B, D, S_cur.data(), g_mean.data(), g_std.data());
  } else {
    if (sp.UsesRmsNorm()) {
      detail::RmsNormSites(x.data(), p + sp.off_g_fin, S_cur.data(), M, D);
    } else if (sp.HasElemScale()) {
      detail::ElemScaleSites(x.data(), p + sp.off_g_fin, S_cur.data(), M, D);
    } else {
      std::memcpy(S_cur.data(), x.data(), S_cur.size() * sizeof(float));
    }

    // 4. Global Mean & Std + Shared Value / Margin / WDL / Promo Heads (BIT-IDENTICAL to spinor_ir.h)
    for (int b = 0; b < B; ++b) {
      const float* sb = S_cur.data() + size_t(b) * N * D;
      float* gm = g_mean.data() + size_t(b) * D;
      float* gs = g_std.data()  + size_t(b) * D;
      for (int d = 0; d < D; ++d) {
        float mu = 0.0f;
        for (int sq = 0; sq < N; ++sq) mu += sb[size_t(sq) * D + d];
        mu *= invN;
        float v = 0.0f;
        for (int sq = 0; sq < N; ++sq) {
          const float df = sb[size_t(sq) * D + d] - mu;
          v += df * df;
        }
        gm[d] = mu;
        gs[d] = std::sqrt(v * invN + 1e-6f);
      }
    }
  }

  const int feat_dim = sp.FeatDim();
  if (sp.val_head_mode == 0) {
    const float* wv = p + sp.off_wval;
    const float  bv = p[sp.off_bval];
    const float* wm = p + sp.off_wmar;
    const float  bm = p[sp.off_bmar];
    for (int b = 0; b < B; ++b) {
      const float* gm = g_mean.data() + size_t(b) * D;
      const float* gs = g_std.data()  + size_t(b) * D;
      const float* gp = gap.data()    + size_t(b) * C_in;
      if (out_val) {
        float vr = bv;
        for (int d = 0; d < D; ++d) vr += wv[d] * gm[d] + wv[D + d] * gs[d];
        for (int c = 0; c < C_in; ++c) vr += wv[2 * D + c] * gp[c];
        out_val[b] = std::tanh(vr);
      }
      if (out_mar) {
        float mr = bm;
        for (int d = 0; d < D; ++d) mr += wm[d] * gm[d] + wm[D + d] * gs[d];
        for (int c = 0; c < C_in; ++c) mr += wm[2 * D + c] * gp[c];
        const float mt = std::tanh(mr);
        out_mar[b] = unscale_margin ? (mt * g.margin_scale) : mt;
      }
    }
  } else {
    const float* wwdl = p + sp.off_wwdl;
    const float* bwdl = p + sp.off_bwdl;
    const float* wvh  = (sp.val_head_mode == 2) ? (p + sp.off_wvh) : nullptr;
    const float* bvh  = (sp.val_head_mode == 2) ? (p + sp.off_bvh) : nullptr;
    std::vector<float> hv(static_cast<size_t>(std::max(1, sp.val_hid)));
    for (int b = 0; b < B; ++b) {
      const float* gm = g_mean.data() + size_t(b) * D;
      const float* gs = g_std.data()  + size_t(b) * D;
      const float* gp = gap.data()    + size_t(b) * C_in;
      float z[3]{};
      if (sp.val_head_mode == 1) {
        for (int k = 0; k < 3; ++k) {
          const float* wk = wwdl + size_t(k) * feat_dim;
          float acc = bwdl[k];
          for (int d = 0; d < D; ++d) acc += wk[d] * gm[d] + wk[D + d] * gs[d];
          for (int c = 0; c < C_in; ++c) acc += wk[2 * D + c] * gp[c];
          z[k] = acc;
        }
      } else {
        for (int j = 0; j < sp.val_hid; ++j) {
          const float* wj = wvh + size_t(j) * feat_dim;
          float acc = bvh[j];
          for (int d = 0; d < D; ++d) acc += wj[d] * gm[d] + wj[D + d] * gs[d];
          for (int c = 0; c < C_in; ++c) acc += wj[2 * D + c] * gp[c];
          hv[static_cast<size_t>(j)] = detail::Siluf(acc);
        }
        for (int k = 0; k < 3; ++k) {
          const float* wk = wwdl + size_t(k) * sp.val_hid;
          float acc = bwdl[k];
          for (int j = 0; j < sp.val_hid; ++j) acc += wk[j] * hv[static_cast<size_t>(j)];
          z[k] = acc;
        }
      }
      const float mx = std::max(z[0], std::max(z[1], z[2]));
      const float e0 = std::exp(z[0] - mx), e1 = std::exp(z[1] - mx), e2 = std::exp(z[2] - mx);
      const float inv = 1.0f / (e0 + e1 + e2);
      if (out_val) out_val[b] = (e0 - e2) * inv;
      if (out_mar) out_mar[b] = e1 * inv;
    }
  }

  if (out_promo && g.n_promo > 0) {
    const float* wpr   = p + sp.off_wpromo;
    const float* bpr   = p + sp.off_bpromo;
    const float* wpr_f = (sp.promo_mode == 1) ? (p + sp.off_wpromo_from) : nullptr;
    const float* wpr_t = (sp.promo_mode == 1) ? (p + sp.off_wpromo_to)   : nullptr;
    for (int b = 0; b < B; ++b) {
      const float* gm = g_mean.data() + size_t(b) * D;
      const float* gs = g_std.data()  + size_t(b) * D;
      const float* gp = gap.data()    + size_t(b) * C_in;
      if (sp.promo_mode == 1) {
        std::vector<float> glob_p(static_cast<size_t>(g.n_promo));
        for (int pr = 0; pr < g.n_promo; ++pr) {
          const float* wp = wpr + size_t(pr) * feat_dim;
          float acc = bpr[pr];
          for (int d = 0; d < D; ++d) acc += wp[d] * gm[d] + wp[D + d] * gs[d];
          for (int c = 0; c < C_in; ++c) acc += wp[2 * D + c] * gp[c];
          glob_p[static_cast<size_t>(pr)] = acc;
        }
        const float* sb = S_cur.data() + size_t(b) * N * D;
        float* pb = out_promo + size_t(b) * (2 * N * g.n_promo);
        for (int sq = 0; sq < N; ++sq) {
          const float* s = sb + size_t(sq) * D;
          for (int pr = 0; pr < g.n_promo; ++pr) {
            const float* wf = wpr_f + size_t(pr) * D;
            const float* wt = wpr_t + size_t(pr) * D;
            float pf = 0.0f, pt = glob_p[static_cast<size_t>(pr)];
            for (int d = 0; d < D; ++d) {
              pf += wf[d] * s[d];
              pt += wt[d] * s[d];
            }
            pb[size_t(sq) * g.n_promo + pr]     = pf;
            pb[size_t(N + sq) * g.n_promo + pr] = pt;
          }
        }
      } else {
        for (int pr = 0; pr < g.n_promo; ++pr) {
          const float* wp = wpr + size_t(pr) * feat_dim;
          float acc = bpr[pr];
          for (int d = 0; d < D; ++d) acc += wp[d] * gm[d] + wp[D + d] * gs[d];
          for (int c = 0; c < C_in; ++c) acc += wp[2 * D + c] * gp[c];
          out_promo[size_t(b) * g.n_promo + pr] = acc;
        }
      }
    }
  }

  // 5. Policy Head (BIT-IDENTICAL to spinor_ir.h)
  if (!out_logits) return;
  if (g.IsBilinear()) {
    const int rp = g.pol_rank;
    const float inv_sr = 1.0f / std::sqrt(float(rp));
    std::vector<float> qf(size_t(M) * rp), kt(size_t(M) * rp);
    std::vector<float> bf(static_cast<size_t>(M)), bt(static_cast<size_t>(M));
    detail::GemmNt(S_cur.data(), p + sp.off_wfrom, qf.data(), M, rp, D);
    detail::GemmNt(S_cur.data(), p + sp.off_wto,   kt.data(), M, rp, D);
    detail::GemmNt(S_cur.data(), p + sp.off_wbf,   bf.data(), M, 1,  D);
    detail::GemmNt(S_cur.data(), p + sp.off_wbt,   bt.data(), M, 1,  D);
    for (int b = 0; b < B; ++b) {
      const float* qfb = qf.data() + size_t(b) * N * rp;
      const float* ktb = kt.data() + size_t(b) * N * rp;
      const float* bfb = bf.data() + size_t(b) * N;
      const float* btb = bt.data() + size_t(b) * N;
      float* lg = out_logits + size_t(b) * N * N;
      for (int fr = 0; fr < N; ++fr) {
        const float* qrow = qfb + size_t(fr) * rp;
        const float bfr = bfb[fr];
        for (int to = 0; to < N; ++to) {
          const float* krow = ktb + size_t(to) * rp;
          float dot = 0.0f;
          for (int r = 0; r < rp; ++r) dot += qrow[r] * krow[r];
          lg[fr * N + to] = dot * inv_sr + bfr + btb[to];
        }
      }
    }
  } else {
    const int rp = g.pol_rank;
    const int n_act = N + g.HasPass();
    const float* wpol = p + sp.off_wpol;
    const float* upol = p + sp.off_upol;
    const float* vpol = p + sp.off_vpol;
    const float* vgap = p + sp.off_vgap;
    const float  bpol = p[sp.off_bpol];
    const float* wpass     = g.HasPass() ? (p + sp.off_wpass)     : nullptr;
    const float* wpass_gap = g.HasPass() ? (p + sp.off_wpass_gap) : nullptr;
    const float  bpass     = g.HasPass() ? p[sp.off_bpass]        : 0.0f;
    std::vector<float> ctx(static_cast<size_t>(rp));
    for (int b = 0; b < B; ++b) {
      const float* sb = S_cur.data() + size_t(b) * N * D;
      const float* gm = g_mean.data() + size_t(b) * D;
      const float* gp = gap.data()    + size_t(b) * C_in;
      float* lg = out_logits + size_t(b) * n_act;
      for (int r = 0; r < rp; ++r) {
        float c = 0.0f;
        for (int ci = 0; ci < C_in; ++ci) c += vgap[r * C_in + ci] * gp[ci];
        const float* vp = vpol + size_t(r) * D;
        for (int d = 0; d < D; ++d) c += vp[d] * gm[d];
        ctx[static_cast<size_t>(r)] = c;
      }
      for (int sq = 0; sq < N; ++sq) {
        const float* s = sb + size_t(sq) * D;
        float val = bpol;
        for (int d = 0; d < D; ++d) val += wpol[d] * s[d];
        for (int r = 0; r < rp; ++r) {
          const float* up = upol + size_t(r) * D;
          float u_dot = 0.0f;
          for (int d = 0; d < D; ++d) u_dot += up[d] * s[d];
          val += u_dot * ctx[static_cast<size_t>(r)];
        }
        lg[sq] = val;
      }
      if (g.HasPass()) {
        float lp = bpass;
        for (int ci = 0; ci < C_in; ++ci) lp += wpass_gap[ci] * gp[ci];
        for (int d = 0; d < D; ++d) lp += wpass[d] * gm[d];
        lg[N] = lp;
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Mandatory Per-Head S^2/LLG Health & Dead-Head Spectroscope (Directive #3)
//   Audits EVERY spinor head h in 0..H_spin-1 x tick k in 0..K-1 on any
//   `llg_relvit (4)` or `llg_resnet_se (5)` checkpoint / live val batch:
//     - Spatial Polar-Collapse Index R_h = mean_b ||E_site[S_h]|| (>0.95 = dead/collapsed)
//     - Active Spatial Std std_h = mean_b sqrt(mean_site ||S_h - E[S_h]||^2)
//     - Per-tick omega_a/m(k,h), gamma_a/m(k,h), Q_a/m(k,h), mean precession dphi(k,h)
//       (<0.02 rad frozen, >2.5 rad aliased), mean boost sig*||B||
//     - Effective field norms ||B_sp[h]||, ||B_mix[h]|| & readout weight norm ||W_out[:,3h:3h+3]||
// -----------------------------------------------------------------------------
struct CtrlLlgTickHeadStats {
  double omega_a  = 0.0;
  double gamma_a  = 0.0;
  double q_a      = 0.0;
  double dphi_a   = 0.0;  // mean 2*atan(alpha*||B_sp||) in radians
  double boost_a  = 0.0;  // mean sig*||B_sp||
  double bnorm_sp = 0.0;  // mean ||B_sp[h]||

  double omega_m   = 0.0;
  double gamma_m   = 0.0;
  double q_m       = 0.0;
  double dphi_m    = 0.0;  // mean 2*atan(alpha*||B_mix||) in radians
  double boost_m   = 0.0;  // mean sig*||B_mix||
  double bnorm_mix = 0.0;  // mean ||B_mix[h]||
};

struct CtrlLlgHeadSummary {
  int head = 0;
  double R_collapse = 0.0;   // mean_b ||E_site[s_K[h]]||  (>0.95 => collapsed!)
  double std_site   = 0.0;   // mean_b sqrt(mean_site ||s_K - mu||^2)
  double w_out_norm = 0.0;   // Frobenius norm of readout weights reading head h
  double mean_dphi  = 0.0;   // avg precession angle across all 2*K sublayers
  double max_dphi   = 0.0;   // max tick sublayer precession angle
  double mean_boost = 0.0;   // avg sig*||B|| across all 2*K sublayers
  double mean_q     = 0.0;   // avg Q = omega / max(gamma, 1e-6)
  double mean_bsp   = 0.0;
  double mean_bmix  = 0.0;
  double mean_radius = 1.0;    // mean ||x_K[h]|| (1.0 for S^2/S^7; in (0,2) for Weyl; in [0, 1/sqrt(c)) for PoincareH3)
  double std_radius  = 0.0;    // spatial std of ||x_K[h]||
  double mean_beta_r = 0.0;    // avg sigmoid(rho) across 2*K sublayers (Weyl only!)
  double c_curv         = 0.0; // learned hyperbolic curvature c_h = 0.25*sigmoid(kap[h]) (PoincareH3 v2 only!)
  double mean_ball_frac = 0.0; // mean c_h * ||x_K[h]||^2 in [0, 1) (PoincareH3 only!)
  double max_ball_frac  = 0.0; // max  c_h * ||x_K[h]||^2 in [0, 1) (PoincareH3 only!)
  bool flag_collapsed = false;  // R_collapse > 0.95
  bool flag_frozen    = false;  // mean_dphi < 0.02 rad (or mean_boost < 0.01 for MobiusS2/PoincareH3)
  bool flag_aliased   = false;  // max_dphi > 2.50 rad
  bool flag_dead_ro   = false;  // w_out_norm < 1e-3 * median_ro_norm
};

struct CtrlLlgHealthReport {
  int H_spin          = 0;
  int spin_dim        = 3;      // 3 for S^2/Weyl/Floquet/CayleyRes/MobiusS2/PoincareH3 (4,5,6,8,10,11,12,13); 8 for S^7 (9)
  bool is_weyl            = false;
  bool is_cayley_res      = false;
  bool is_mobius_s2       = false;
  bool is_poincare_h3        = false;
  bool is_poincare_wcycle    = false;
  bool is_poincare_wcycle_l2 = false;
  int K                      = 0;
  int B                   = 0;
  std::vector<CtrlLlgHeadSummary> heads;        // [H_spin]
  std::vector<CtrlLlgTickHeadStats> tick_head;  // [K * H_spin]
  int n_collapsed = 0;
  int n_frozen    = 0;
  int n_aliased   = 0;
  int n_dead_ro   = 0;
  double max_unit_err   = 0.0;  // max | ||S_K[h]|| - 1 | (S^2/S^7/MobiusS2); bound viol (Weyl / PoincareH3 / WCycle); 0 (CayleyRes)
  double min_radius     = 1.0;  // min ||x_K[h]|| across all sites & heads
  double max_radius     = 1.0;  // max ||x_K[h]|| across all sites & heads
  double mean_curv      = 0.0;  // mean c_h across heads (PoincareH3/WCycle)
  double max_curv       = 0.0;  // max  c_h across heads (PoincareH3/WCycle)
  double mean_ball_frac = 0.0;  // mean c_h * ||x_K[h]||^2 (PoincareH3/WCycle)
  double max_ball_frac  = 0.0;  // max  c_h * ||x_K[h]||^2 (PoincareH3/WCycle)
  // Macro B^3_{c_mac} Open-Front Health (`type 14: poincare_wcycle` only!)
  int M_mac                 = 0;
  int K_m                   = 0;
  double mac_mean_curv      = 0.0;
  double mac_max_curv       = 0.0;
  double mac_mean_ball_frac = 0.0;
  double mac_max_ball_frac  = 0.0;
  double mac_min_radius     = 1.0;
  double mac_max_radius     = 0.0;
  double mac_max_viol       = 0.0;
  int mac_n_collapsed       = 0;
  int mac_n_frozen          = 0;
  std::vector<CtrlLlgHeadSummary> mac_heads;  // [H_spin]
};

inline CtrlLlgHealthReport CtrlAuditLlgHealth(const CtrlSpec& sp,
                                              const std::vector<float>& params_in,
                                              const uint8_t* planes_u8,
                                              int B,
                                              bool use_int8_quant = true) {
  if (!sp.IsLlg() && !sp.IsCayleyRes()) {
    throw std::runtime_error(
        "CtrlAuditLlgHealth requires ctrl_type 4, 5, 6, 8, 9, 10 (floquet_s2_spinor), 11 (cayley_res_spinor), 12 (mobius_s2), 13 (poincare_h3), 14 (poincare_wcycle), or 15 (poincare_wcycle_l2)");
  }
  std::vector<float> q_buf;
  const float* p = params_in.data();
  if (use_int8_quant && !sp.prequantized) {
    q_buf = params_in;
    CtrlQuantizeInPlace(sp, q_buf.data(), true, false, nullptr);
    p = q_buf.data();
  }

  const auto& g = sp.game;
  const int R = g.R, C = g.C, N = g.N, C_in = g.C_in;
  const int D = sp.D, M = B * N, hs = sp.HSpin(), sd = sp.SpinDim(), K = sp.K;
  const float invN = 1.0f / float(N);

  CtrlLlgHealthReport rep;
  rep.H_spin = hs;
  rep.spin_dim = sd;
  rep.is_weyl = sp.IsWeyl();
  rep.is_cayley_res = sp.IsCayleyRes();
  rep.is_mobius_s2 = sp.IsMobiusS2();
  rep.is_poincare_h3 = sp.UsesPoincareBall();
  rep.is_poincare_wcycle = sp.HasMacroWCycle();
  rep.is_poincare_wcycle_l2 = sp.IsPoincareWCycleL2();
  rep.K = K;
  rep.B = B;
  rep.min_radius = 1e9;
  rep.max_radius = 0.0;
  rep.heads.resize(static_cast<size_t>(hs));
  rep.tick_head.resize(static_cast<size_t>(K) * static_cast<size_t>(hs));

  // 1. Stem -> S_0 on (S^2)^{H_spin} + T_0 = A_teth @ S_0 + b_mix
  std::vector<float> x(size_t(M) * D, 0.0f);
  const float* w_in = p + sp.off_w_in;
  const float* b_in = p + sp.off_b_in;
  if (!sp.stem_3x3) {
    std::vector<float> x_in(size_t(M) * C_in, 0.0f);
    for (int b = 0; b < B; ++b) {
      const uint8_t* pb = planes_u8 + size_t(b) * C_in * N;
      for (int sq = 0; sq < N; ++sq) {
        float* dst = x_in.data() + size_t(b * N + sq) * C_in;
        for (int c = 0; c < C_in; ++c) dst[c] = float(pb[size_t(c) * N + sq]);
      }
    }
    detail::GemmNt(x_in.data(), w_in, x.data(), M, D, C_in);
  } else {
    const int K_stem = 9 * C_in;
    std::vector<float> col(size_t(M) * K_stem, 0.0f);
    for (int b = 0; b < B; ++b) {
      const uint8_t* pb = planes_u8 + size_t(b) * C_in * N;
      for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
          float* dst = col.data() + size_t(b * N + r * C + c) * K_stem;
          for (int ky = 0; ky < 3; ++ky) {
            const int nr = r + ky - 1;
            if (nr < 0 || nr >= R) continue;
            for (int kx = 0; kx < 3; ++kx) {
              const int nc = c + kx - 1;
              if (nc < 0 || nc >= C) continue;
              const int nsq = nr * C + nc;
              float* tap = dst + (ky * 3 + kx) * C_in;
              for (int ci = 0; ci < C_in; ++ci) tap[ci] = float(pb[size_t(ci) * N + nsq]);
            }
          }
        }
      }
    }
    detail::GemmNt(col.data(), w_in, x.data(), M, D, K_stem);
  }
  for (int m = 0; m < M; ++m) {
    float* sm = x.data() + size_t(m) * D;
    for (int d = 0; d < D; ++d) sm[d] += b_in[d];
    if (sp.IsLlg()) {
      if (sp.UsesPoincareBall()) {
        const float* kap = p + sp.off_kap;
        for (int h = 0; h < hs; ++h) {
          const float c_h = kCtrlPoincareCMax * detail::Sigf(kap[h]);
          float xo[3];
          detail::CtrlPoincareH3StemFwd(sm + h * 3, c_h, xo);
          sm[h*3 + 0] = xo[0]; sm[h*3 + 1] = xo[1]; sm[h*3 + 2] = xo[2];
        }
      } else if (sp.IsWeyl()) {
        for (int h = 0; h < hs; ++h) {
          float xo[3];
          detail::CtrlWeylStemFwd(sm + h * 3, xo);
          sm[h*3 + 0] = xo[0]; sm[h*3 + 1] = xo[1]; sm[h*3 + 2] = xo[2];
        }
      } else if (sp.IsS7()) {
        for (int h = 0; h < hs; ++h) {
          float* sh = sm + h * 8;
          float n2 = kCtrlS0Eps;
          for (int q = 0; q < 8; ++q) n2 += sh[q] * sh[q];
          const float inv = 1.0f / std::sqrt(n2);
          for (int q = 0; q < 8; ++q) sh[q] *= inv;
        }
      } else {
        for (int h = 0; h < hs; ++h) {
          const float z0 = sm[h*3 + 0], z1 = sm[h*3 + 1], z2 = sm[h*3 + 2];
          const float inv = 1.0f / std::sqrt(z0*z0 + z1*z1 + z2*z2 + kCtrlS0Eps);
          sm[h*3 + 0] = z0 * inv;
          sm[h*3 + 1] = z1 * inv;
          sm[h*3 + 2] = z2 * inv;
        }
      }
    }
  }

  std::vector<float> t0_buf;
  const auto& blk = sp.blocks[0];
  if (sp.HasTether()) {
    t0_buf.resize(size_t(M) * D);
    const float* a_teth = p + blk.off_a_teth;
    const float* b_mix  = p + blk.off_b_mix;
    for (int m = 0; m < M; ++m) {
      const float* s0 = x.data() + size_t(m) * D;
      float* t0 = t0_buf.data() + size_t(m) * D;
      if (sp.HasDiagTether()) {
        for (int d = 0; d < D; ++d) t0[d] = b_mix[d] + a_teth[d] * s0[d];
      } else {
        for (int h = 0; h < hs; ++h) {
          const float* ah = a_teth + size_t(h) * 9u;
          const float* sh = s0 + h * 3;
          t0[h*3 + 0] = b_mix[h*3 + 0] + ah[0]*sh[0] + ah[1]*sh[1] + ah[2]*sh[2];
          t0[h*3 + 1] = b_mix[h*3 + 1] + ah[3]*sh[0] + ah[4]*sh[1] + ah[5]*sh[2];
          t0[h*3 + 2] = b_mix[h*3 + 2] + ah[6]*sh[0] + ah[7]*sh[1] + ah[8]*sh[2];
        }
      }
    }
  }

  const std::vector<uint16_t> rel_lut = (sp.HasRelAttn() && !sp.use_loxo_rel)
      ? CtrlBuildRelBinLut(g.sym_mode, R, C)
      : std::vector<uint16_t>{};
  const std::vector<float> dist_lut = (sp.HasRelAttn() && sp.use_loxo_rel)
      ? CtrlBuildDistLut(g.sym_mode, R, C)
      : std::vector<float>{};

  std::vector<float> u(size_t(M) * D);
  std::vector<float> y_sp(size_t(M) * D), gu(size_t(M) * 2 * sp.d_ff);
  std::vector<float> h_act(size_t(M) * sp.d_ff), m_out(size_t(M) * D);
  std::vector<float> qkv, o_raw, scores, tmp_loc, im2col_buf, se_p, se_h, se_gb;
  if (sp.HasRelAttn()) {
    const int Da = sp.AttnDim();
    qkv.resize(size_t(M) * 3 * Da);
    o_raw.resize(size_t(M) * Da);
    scores.resize(static_cast<size_t>(N));
  }
  if (sp.HasDw5Conv())      tmp_loc.resize(size_t(M) * D);
  if (sp.HasDenseConv3x3()) im2col_buf.resize(size_t(M) * 9 * D);
  if (sp.HasSE()) {
    se_p.resize(static_cast<size_t>(2 * D));
    se_h.resize(static_cast<size_t>(sp.se_r));
    se_gb.resize(static_cast<size_t>(2 * D));
  }

  CtrlMacroGrid mg_wcycle;
  std::vector<float> m_wcycle, z_wcycle, u_mac, y_mac, qkv_mac, o_mac, scores_mac;
  std::vector<double> mac_boost_sum, mac_bsp_sum;
  std::vector<float> w_dw5_eff;
  const float* w_mqkv_p = nullptr;
  const float* w_mo_p   = nullptr;
  const float* g_mqkv_p = nullptr;
  if (sp.HasDw5Stencil()) {
    const auto sb = CtrlBuildDw5StencilBasis(g);
    w_dw5_eff.resize(size_t(D) * 25u);
    detail::CtrlDw5ExpandStencil(sb, p + blk.off_w_st, D, w_dw5_eff.data());
  }
  if (sp.HasMacroWCycle()) {
    mg_wcycle = CtrlBuildMacroGrid(R, C, g.sym_mode);
    rep.M_mac = mg_wcycle.M;
    rep.K_m   = sp.K_m;
    rep.mac_min_radius = 1e9;
    rep.mac_max_radius = 0.0;
    rep.mac_heads.resize(static_cast<size_t>(hs));
    m_wcycle.resize(size_t(B) * mg_wcycle.M * D, 0.0f);
    z_wcycle.resize(size_t(B) * mg_wcycle.M * D, 0.0f);
    mac_boost_sum.assign(static_cast<size_t>(hs), 0.0);
    mac_bsp_sum.assign(static_cast<size_t>(hs), 0.0);
    w_mqkv_p = sp.HasSharedMacroQkv() ? (p + blk.off_w_qkv) : (p + sp.off_w_mqkv);
    w_mo_p   = sp.HasSharedMacroQkv() ? (p + blk.off_w_o)   : (p + sp.off_w_mo);
    g_mqkv_p = sp.HasSharedMacroQkv() ? (p + sp.off_g_mqkv) : nullptr;
  }
  const int k_wcycle_mid = K / 2;

  for (int k = 0; k < K; ++k) {
    // Sublayer A
    const float* sp_in = x.data();
    if (sp.UsesRmsNorm()) {
      detail::RmsNormSites(x.data(), p + blk.off_g_a, u.data(), M, D);
      sp_in = u.data();
    } else if (sp.HasElemScale()) {
      const float sa_k = sp.HasTickInputGain() ? p[sp.off_sa + k] : 1.0f;
      detail::ElemScaleSites(x.data(), p + blk.off_g_a, u.data(), M, D, sa_k);
      sp_in = u.data();
    }
    detail::CtrlSpatialSublayerFwd(sp, blk, p, sp_in, rel_lut, dist_lut, B, y_sp.data(),
                                   qkv, o_raw, scores, tmp_loc, im2col_buf, se_p, se_h, se_gb,
                                   w_dw5_eff.empty() ? nullptr : w_dw5_eff.data());

    const float* om_ak  = (sp.HasOmGamSchedule() || sp.IsCayleyRes()) ? (p + sp.off_om_a + size_t(k) * hs) : nullptr;
    const float* gam_ak = sp.HasOmGamSchedule() ? (p + sp.off_gam_a + size_t(k) * hs) : nullptr;
    const float* rho_ak = sp.IsWeyl()           ? (p + sp.off_rho_a + size_t(k) * hs) : nullptr;
    const float* flq_ak = sp.HasFloquet()       ? (p + sp.off_flq_a + size_t(k) * D)  : nullptr;
    const float* alp_ak = sp.IsCayleyRes()      ? (p + sp.off_alpha_a + size_t(k) * D) : nullptr;
    const float* kap    = sp.UsesPoincareBall() ? (p + sp.off_kap) : nullptr;
    for (int h = 0; h < hs; ++h) {
      const float c_om   = (sp.IsMobiusS2() || sp.UsesPoincareBall()) ? 0.0f : (sp.HasSignedOm() ? om_ak[h] : detail::Spf(om_ak[h]));
      const float gam    = (sp.IsMobiusS2() || sp.UsesPoincareBall()) ? 1.0f : (sp.IsLlg() ? (kCtrlGamMax * detail::Sigf(gam_ak[h])) : 0.0f);
      const float beta_r = sp.IsWeyl() ? detail::Sigf(rho_ak[h]) : 0.0f;
      const float c_curv = sp.UsesPoincareBall() ? (kCtrlPoincareCMax * detail::Sigf(kap[h])) : 0.0f;
      double sum_dphi = 0.0, sum_boost = 0.0, sum_bn = 0.0;
      for (int m = 0; m < M; ++m) {
        float* sm = x.data() + size_t(m) * D + h * sd;
        const float* raw_bm = y_sp.data() + size_t(m) * D + h * sd;
        float bm[8]{};
        if (sp.HasFloquet()) {
          const float* fh = flq_ak + h * 3;
          bm[0] = fh[0] * raw_bm[0]; bm[1] = fh[1] * raw_bm[1]; bm[2] = fh[2] * raw_bm[2];
        } else {
          for (int q = 0; q < sd; ++q) bm[q] = raw_bm[q];
        }
        float b2 = 0.0f, b2_rot = 0.0f;
        for (int q = 0; q < sd; ++q) b2 += bm[q] * bm[q];
        if (sp.IsS7()) {
          for (int q = 1; q < 8; ++q) b2_rot += bm[q] * bm[q];
        } else {
          b2_rot = b2;
        }
        const float bn = std::sqrt(b2);
        sum_dphi += 2.0 * std::atan(std::fabs(double(c_om)) * std::sqrt(double(b2_rot)));
        sum_bn   += double(bn);
        if (sp.IsCayleyRes()) {
          const float* ah = alp_ak + h * 3;
          float xo[3];
          detail::CtrlCayleyResFwd(sm, bm, c_om, ah, xo);
          sm[0] = xo[0]; sm[1] = xo[1]; sm[2] = xo[2];
          sum_boost += std::sqrt(double(ah[0]*bm[0])*double(ah[0]*bm[0]) +
                                 double(ah[1]*bm[1])*double(ah[1]*bm[1]) +
                                 double(ah[2]*bm[2])*double(ah[2]*bm[2]));
        } else if (sp.UsesPoincareBall()) {
          const float sc = detail::CtrlPoincareScale(c_curv * b2);
          sum_boost += double(sc * bn);
          float xo[3];
          detail::CtrlPoincareH3Fwd(sm, bm, c_curv, xo);
          sm[0] = xo[0]; sm[1] = xo[1]; sm[2] = xo[2];
        } else {
          const float sig = detail::CtrlLlgSig(gam, bn, b2);
          sum_boost += double(sig * bn);
          if (sp.IsMobiusS2()) {
            float so[3];
            detail::CtrlS2MobiusFwd(sm, bm, so);
            sm[0] = so[0]; sm[1] = so[1]; sm[2] = so[2];
          } else if (sp.IsWeyl()) {
            float xo[3];
            detail::CtrlWeylLlgFwd(sm, bm, c_om, gam, beta_r, xo);
            sm[0] = xo[0]; sm[1] = xo[1]; sm[2] = xo[2];
          } else if (sp.IsS7()) {
            float so[8];
            detail::CtrlS7LlgFwd(sm, bm, c_om, gam, so);
            for (int q = 0; q < 8; ++q) sm[q] = so[q];
          } else {
            float so[3];
            detail::CtrlS2LlgFwd(sm, bm, c_om, gam, so);
            sm[0] = so[0]; sm[1] = so[1]; sm[2] = so[2];
          }
        }
      }
      auto& th = rep.tick_head[size_t(k) * hs + h];
      th.omega_a  = double(c_om);
      th.gamma_a  = double(gam);
      th.q_a      = sp.IsLlg() ? (std::fabs(double(c_om)) / std::max(1e-6, double(gam))) : std::fabs(double(c_om));
      th.dphi_a   = sum_dphi / double(M);
      th.boost_a  = sum_boost / double(M);
      th.bnorm_sp = sum_bn / double(M);
    }

    // Sublayer B
    const float* mlp_in = x.data();
    if (sp.UsesRmsNorm()) {
      detail::RmsNormSites(x.data(), p + blk.off_g_m, u.data(), M, D);
      mlp_in = u.data();
    } else if (sp.HasElemScale()) {
      const float sm_k = sp.HasTickInputGain() ? p[sp.off_sm + k] : 1.0f;
      detail::ElemScaleSites(x.data(), p + blk.off_g_m, u.data(), M, D, sm_k);
      mlp_in = u.data();
    }
    detail::GemmNt(mlp_in, p + blk.off_w_gu, gu.data(), M, 2 * sp.d_ff, D);
    for (int m = 0; m < M; ++m) {
      const float* gm = gu.data() + size_t(m) * 2 * sp.d_ff;
      const float* um = gm + sp.d_ff;
      float* hm = h_act.data() + size_t(m) * sp.d_ff;
      for (int j = 0; j < sp.d_ff; ++j) hm[j] = detail::Siluf(gm[j]) * um[j];
    }
    detail::GemmNt(h_act.data(), p + blk.off_w_dn, m_out.data(), M, D, sp.d_ff);

    const float* om_mk  = (sp.HasOmGamSchedule() || sp.IsCayleyRes()) ? (p + sp.off_om_m + size_t(k) * hs) : nullptr;
    const float* gam_mk = sp.HasOmGamSchedule() ? (p + sp.off_gam_m + size_t(k) * hs) : nullptr;
    const float* rho_mk = sp.IsWeyl()           ? (p + sp.off_rho_m + size_t(k) * hs) : nullptr;
    const float* flq_mk = sp.HasFloquet()       ? (p + sp.off_flq_m + size_t(k) * D)  : nullptr;
    const float* alp_mk = sp.IsCayleyRes()      ? (p + sp.off_alpha_m + size_t(k) * D) : nullptr;
    for (int h = 0; h < hs; ++h) {
      const float c_om   = (sp.IsMobiusS2() || sp.UsesPoincareBall()) ? 0.0f : (sp.HasSignedOm() ? om_mk[h] : detail::Spf(om_mk[h]));
      const float gam    = (sp.IsMobiusS2() || sp.UsesPoincareBall()) ? 1.0f : (sp.IsLlg() ? (kCtrlGamMax * detail::Sigf(gam_mk[h])) : 0.0f);
      const float beta_r = sp.IsWeyl() ? detail::Sigf(rho_mk[h]) : 0.0f;
      const float c_curv = sp.UsesPoincareBall() ? (kCtrlPoincareCMax * detail::Sigf(kap[h])) : 0.0f;
      double sum_dphi = 0.0, sum_boost = 0.0, sum_bn = 0.0;
      for (int m = 0; m < M; ++m) {
        float* sm = x.data() + size_t(m) * D + h * sd;
        const float* mm = m_out.data() + size_t(m) * D + h * sd;
        float bm[8]{};
        if (sp.IsCayleyRes()) {
          bm[0] = mm[0]; bm[1] = mm[1]; bm[2] = mm[2];
        } else if (sp.UsesPoincareBall()) {
          const float* fh = flq_mk + h * 3;
          bm[0] = fh[0] * mm[0];
          bm[1] = fh[1] * mm[1];
          bm[2] = fh[2] * mm[2];
        } else if (sp.HasFloquet()) {
          const float* tm = t0_buf.data() + size_t(m) * D + h * 3;
          const float* fh = flq_mk + h * 3;
          bm[0] = fh[0] * mm[0] + tm[0];
          bm[1] = fh[1] * mm[1] + tm[1];
          bm[2] = fh[2] * mm[2] + tm[2];
        } else {
          const float* tm = t0_buf.data() + size_t(m) * D + h * sd;
          for (int q = 0; q < sd; ++q) bm[q] = mm[q] + tm[q];
        }
        float b2 = 0.0f, b2_rot = 0.0f;
        for (int q = 0; q < sd; ++q) b2 += bm[q] * bm[q];
        if (sp.IsS7()) {
          for (int q = 1; q < 8; ++q) b2_rot += bm[q] * bm[q];
        } else {
          b2_rot = b2;
        }
        const float bn = std::sqrt(b2);
        sum_dphi += 2.0 * std::atan(std::fabs(double(c_om)) * std::sqrt(double(b2_rot)));
        sum_bn   += double(bn);
        if (sp.IsCayleyRes()) {
          const float* ah = alp_mk + h * 3;
          float xo[3];
          detail::CtrlCayleyResFwd(sm, bm, c_om, ah, xo);
          sm[0] = xo[0]; sm[1] = xo[1]; sm[2] = xo[2];
          sum_boost += std::sqrt(double(ah[0]*bm[0])*double(ah[0]*bm[0]) +
                                 double(ah[1]*bm[1])*double(ah[1]*bm[1]) +
                                 double(ah[2]*bm[2])*double(ah[2]*bm[2]));
        } else if (sp.UsesPoincareBall()) {
          const float sc = detail::CtrlPoincareScale(c_curv * b2);
          sum_boost += double(sc * bn);
          float xo[3];
          detail::CtrlPoincareH3Fwd(sm, bm, c_curv, xo);
          sm[0] = xo[0]; sm[1] = xo[1]; sm[2] = xo[2];
        } else {
          const float sig = detail::CtrlLlgSig(gam, bn, b2);
          sum_boost += double(sig * bn);
          if (sp.IsMobiusS2()) {
            float so[3];
            detail::CtrlS2MobiusFwd(sm, bm, so);
            sm[0] = so[0]; sm[1] = so[1]; sm[2] = so[2];
          } else if (sp.IsWeyl()) {
            float xo[3];
            detail::CtrlWeylLlgFwd(sm, bm, c_om, gam, beta_r, xo);
            sm[0] = xo[0]; sm[1] = xo[1]; sm[2] = xo[2];
          } else if (sp.IsS7()) {
            float so[8];
            detail::CtrlS7LlgFwd(sm, bm, c_om, gam, so);
            for (int q = 0; q < 8; ++q) sm[q] = so[q];
          } else {
            float so[3];
            detail::CtrlS2LlgFwd(sm, bm, c_om, gam, so);
            sm[0] = so[0]; sm[1] = so[1]; sm[2] = so[2];
          }
        }
      }
      auto& th = rep.tick_head[size_t(k) * hs + h];
      th.omega_m   = double(c_om);
      th.gamma_m   = double(gam);
      th.q_m       = sp.IsLlg() ? (std::fabs(double(c_om)) / std::max(1e-6, double(gam))) : std::fabs(double(c_om));
      th.dphi_m    = sum_dphi / double(M);
      th.boost_m   = sum_boost / double(M);
      th.bnorm_mix = sum_bn / double(M);
    }

    // W-Cycle Mid-Bridge after Micro Leg 1
    if (sp.HasMacroWCycle() && k == k_wcycle_mid - 1) {
      detail::CtrlWCycleRestrictStemFwd(mg_wcycle, x.data(), p + sp.off_kap_mac, B, D,
                                        z_wcycle.data(), m_wcycle.data());
      const int km1 = sp.K_m / 2;
      for (int t = 0; t < km1; ++t) {
        detail::CtrlWCycleMacroTickFwd(
            mg_wcycle, m_wcycle.data(),
            w_mqkv_p, p + sp.off_e_mac, w_mo_p,
            p + sp.off_g_mac, p[sp.off_s_mac + t],
            p + sp.off_flq_mac + size_t(t) * D, p + sp.off_kap_mac,
            B, D, sp.H, sp.HeadDim(), m_wcycle.data(),
            u_mac, y_mac, qkv_mac, o_mac, scores_mac,
            mac_boost_sum.data(), mac_bsp_sum.data(), g_mqkv_p);
      }
      detail::CtrlWCycleProlongFwd(mg_wcycle, x.data(), m_wcycle.data(),
                                   p + sp.off_flq_fb, p + sp.off_kap, B, D, x.data());
    }
  }

  // W-Cycle Open Front after Micro Leg 2
  if (sp.HasMacroWCycle()) {
    detail::CtrlWCycleRestrictDriveFwd(mg_wcycle, x.data(), m_wcycle.data(),
                                       p + sp.off_flq_r2, p + sp.off_kap_mac, B, D,
                                       z_wcycle.data(), m_wcycle.data());
    const int km1 = sp.K_m / 2;
    for (int t = km1; t < sp.K_m; ++t) {
      detail::CtrlWCycleMacroTickFwd(
          mg_wcycle, m_wcycle.data(),
          w_mqkv_p, p + sp.off_e_mac, w_mo_p,
          p + sp.off_g_mac, p[sp.off_s_mac + t],
          p + sp.off_flq_mac + size_t(t) * D, p + sp.off_kap_mac,
          B, D, sp.H, sp.HeadDim(), m_wcycle.data(),
          u_mac, y_mac, qkv_mac, o_mac, scores_mac,
          mac_boost_sum.data(), mac_bsp_sum.data(), g_mqkv_p);
    }
  }

  // For CayleyRes (type 11), apply final RMSNorm to inspect final readout representation
  if (sp.IsCayleyRes()) {
    detail::RmsNormSites(x.data(), p + sp.off_g_fin, u.data(), M, D);
    x.swap(u);
  }

  // 2. Per-head Spatial Polar-Collapse Index R_h, active std, manifold audit, & readout contribution norm
  std::vector<double> ro_norms(static_cast<size_t>(hs), 0.0);
  const int feat_dim = sp.FeatDim();
  const bool non_unit = sp.IsWeyl() || sp.IsCayleyRes() || sp.UsesPoincareBall();
  double sum_curv_all = 0.0, sum_bf_all = 0.0;
  for (int h = 0; h < hs; ++h) {
    const double c_h = sp.UsesPoincareBall() ? (double(kCtrlPoincareCMax) * double(detail::Sigf(p[sp.off_kap + h]))) : 0.0;
    double sum_R = 0.0, sum_std = 0.0, sum_rmean = 0.0, sum_rstd = 0.0;
    double sum_bf = 0.0, max_bf = 0.0;
    for (int b = 0; b < B; ++b) {
      const float* sb = x.data() + size_t(b) * N * D;
      double mu[8]{};
      double r_mu = 0.0;
      for (int sq = 0; sq < N; ++sq) {
        const float* s = sb + size_t(sq) * D + h * sd;
        double n2 = 0.0;
        for (int q = 0; q < sd; ++q) n2 += double(s[q]) * double(s[q]);
        const double nrm = std::sqrt(n2);
        rep.min_radius = std::min(rep.min_radius, nrm);
        rep.max_radius = std::max(rep.max_radius, nrm);
        r_mu += nrm;
        if (non_unit) {
          if (sp.IsWeyl()) {
            const double viol = std::max(0.0, nrm - 2.0) + std::max(0.0, -nrm);
            rep.max_unit_err = std::max(rep.max_unit_err, viol);
          } else if (sp.UsesPoincareBall()) {
            const double bf = c_h * n2;
            sum_bf += bf;
            max_bf  = std::max(max_bf, bf);
            rep.max_unit_err = std::max(rep.max_unit_err, std::max(0.0, bf - 1.0));
          }
          const double inv_n = 1.0 / std::max(nrm, 1e-12);
          for (int q = 0; q < sd; ++q) mu[q] += double(s[q]) * inv_n;
        } else {
          rep.max_unit_err = std::max(rep.max_unit_err, std::fabs(nrm - 1.0));
          for (int q = 0; q < sd; ++q) mu[q] += double(s[q]);
        }
      }
      r_mu *= invN;
      double r_norm2 = 0.0;
      for (int q = 0; q < sd; ++q) {
        mu[q] *= invN;
        r_norm2 += mu[q] * mu[q];
      }
      double var = 0.0, r_var = 0.0;
      for (int sq = 0; sq < N; ++sq) {
        const float* s = sb + size_t(sq) * D + h * sd;
        double n2 = 0.0;
        for (int q = 0; q < sd; ++q) n2 += double(s[q]) * double(s[q]);
        const double nrm = std::sqrt(n2);
        const double inv_n = non_unit ? (1.0 / std::max(nrm, 1e-12)) : 1.0;
        for (int q = 0; q < sd; ++q) {
          const double df = double(s[q]) * inv_n - mu[q];
          var += df * df;
        }
        const double dr = nrm - r_mu;
        r_var += dr * dr;
      }
      sum_R     += std::sqrt(r_norm2);
      sum_std   += std::sqrt(var * invN);
      sum_rmean += r_mu;
      sum_rstd  += std::sqrt(r_var * invN);
    }

    // Readout weight L2 contribution norm for columns h*sd..h*sd+sd-1 across policy + value (+ promo)
    double wsq = 0.0;
    auto acc_cols = [&](int off, int rows, int stride, int col_off) {
      if (off < 0) return;
      for (int r = 0; r < rows; ++r) {
        const float* row = p + off + size_t(r) * stride + col_off;
        for (int q = 0; q < sd; ++q) wsq += double(row[q]) * double(row[q]);
      }
    };
    if (g.IsBilinear()) {
      acc_cols(sp.off_wfrom, g.pol_rank, D, h * sd);
      acc_cols(sp.off_wto,   g.pol_rank, D, h * sd);
      acc_cols(sp.off_wbf,   1,          D, h * sd);
      acc_cols(sp.off_wbt,   1,          D, h * sd);
    } else {
      acc_cols(sp.off_wpol, 1,          D, h * sd);
      acc_cols(sp.off_upol, g.pol_rank, D, h * sd);
      acc_cols(sp.off_vpol, g.pol_rank, D, h * sd);
      if (g.HasPass()) acc_cols(sp.off_wpass, 1, D, h * sd);
    }
    if (sp.val_head_mode == 0) {
      acc_cols(sp.off_wval, 1, feat_dim, h * sd);
      if (!sp.HasMacroWCycle()) acc_cols(sp.off_wval, 1, feat_dim, D + h * sd);
      acc_cols(sp.off_wmar, 1, feat_dim, h * sd);
      if (!sp.HasMacroWCycle()) acc_cols(sp.off_wmar, 1, feat_dim, D + h * sd);
    } else if (sp.val_head_mode == 1) {
      acc_cols(sp.off_wwdl, 3, feat_dim, h * sd);
      if (!sp.HasMacroWCycle()) acc_cols(sp.off_wwdl, 3, feat_dim, D + h * sd);
    } else {
      acc_cols(sp.off_wvh, sp.val_hid, feat_dim, h * sd);
      if (!sp.HasMacroWCycle()) acc_cols(sp.off_wvh, sp.val_hid, feat_dim, D + h * sd);
    }
    ro_norms[static_cast<size_t>(h)] = std::sqrt(wsq);

    auto& hs_sum = rep.heads[static_cast<size_t>(h)];
    hs_sum.head = h;
    hs_sum.R_collapse  = sum_R / double(std::max(1, B));
    hs_sum.std_site    = sum_std / double(std::max(1, B));
    hs_sum.mean_radius = sum_rmean / double(std::max(1, B));
    hs_sum.std_radius  = sum_rstd / double(std::max(1, B));
    hs_sum.w_out_norm  = ro_norms[static_cast<size_t>(h)];
    double sdphi = 0.0, mxdphi = 0.0, sboost = 0.0, sq_acc = 0.0, sbsp = 0.0, sbmix = 0.0, sbr = 0.0;
    for (int k = 0; k < K; ++k) {
      const auto& th = rep.tick_head[size_t(k) * hs + h];
      sdphi  += th.dphi_a + th.dphi_m;
      mxdphi  = std::max(mxdphi, std::max(th.dphi_a, th.dphi_m));
      sboost += th.boost_a + th.boost_m;
      sq_acc += th.q_a + th.q_m;
      sbsp   += th.bnorm_sp;
      sbmix  += th.bnorm_mix;
      if (sp.IsWeyl()) {
        sbr += double(detail::Sigf(p[sp.off_rho_a + size_t(k) * hs + h])) +
               double(detail::Sigf(p[sp.off_rho_m + size_t(k) * hs + h]));
      }
    }
    hs_sum.mean_dphi   = sdphi / double(2 * K);
    hs_sum.max_dphi    = mxdphi;
    hs_sum.mean_boost  = sboost / double(2 * K);
    hs_sum.mean_q      = sq_acc / double(2 * K);
    hs_sum.mean_bsp       = sbsp / double(K);
    hs_sum.mean_bmix      = sbmix / double(K);
    hs_sum.mean_beta_r    = sp.IsWeyl() ? (sbr / double(2 * K)) : 0.0;
    hs_sum.c_curv         = c_h;
    hs_sum.mean_ball_frac = sp.UsesPoincareBall() ? (sum_bf / double(std::max(1, M))) : 0.0;
    hs_sum.max_ball_frac  = sp.UsesPoincareBall() ? max_bf : 0.0;
    if (sp.UsesPoincareBall()) {
      sum_curv_all += c_h;
      rep.max_curv = std::max(rep.max_curv, c_h);
      sum_bf_all  += hs_sum.mean_ball_frac;
      rep.max_ball_frac = std::max(rep.max_ball_frac, max_bf);
    }
  }
  if (sp.UsesPoincareBall() && hs > 0) {
    rep.mean_curv      = sum_curv_all / double(hs);
    rep.mean_ball_frac = sum_bf_all / double(hs);
  }

  std::vector<double> sorted_ro = ro_norms;
  std::sort(sorted_ro.begin(), sorted_ro.end());
  const double med_ro = sorted_ro.empty() ? 0.0 : sorted_ro[sorted_ro.size() / 2];

  for (auto& hs_sum : rep.heads) {
    hs_sum.flag_collapsed = (hs_sum.R_collapse > 0.95);
    hs_sum.flag_frozen    = (sp.IsMobiusS2() || sp.UsesPoincareBall()) ? (hs_sum.mean_boost < 0.01) : (hs_sum.mean_dphi < 0.02);
    hs_sum.flag_aliased   = (hs_sum.max_dphi > 2.50);
    hs_sum.flag_dead_ro   = (med_ro > 0.0 && hs_sum.w_out_norm < 1e-3 * med_ro);
    if (hs_sum.flag_collapsed) ++rep.n_collapsed;
    if (hs_sum.flag_frozen)    ++rep.n_frozen;
    if (hs_sum.flag_aliased)   ++rep.n_aliased;
    if (hs_sum.flag_dead_ro)   ++rep.n_dead_ro;
  }

  // 3. Macro B^3_{c_mac} Open-Front Health Audit (`types 14/15: poincare_wcycle[_l2]` only!)
  if (sp.HasMacroWCycle()) {
    const int Mm = mg_wcycle.M;
    const float invM = 1.0f / float(Mm);
    double sum_mc = 0.0, sum_mbf = 0.0;
    for (int h = 0; h < hs; ++h) {
      const double c_m = double(kCtrlPoincareCMax) * double(detail::Sigf(p[sp.off_kap_mac + h]));
      double sum_R = 0.0, sum_std = 0.0, sum_rm = 0.0, sum_rs = 0.0;
      double sum_bf = 0.0, max_bf = 0.0;
      for (int b = 0; b < B; ++b) {
        const float* mb = m_wcycle.data() + size_t(b) * Mm * D;
        double mu[3]{};
        double r_mu = 0.0;
        for (int m = 0; m < Mm; ++m) {
          const float* s = mb + size_t(m) * D + h * 3;
          const double n2 = double(s[0])*s[0] + double(s[1])*s[1] + double(s[2])*s[2];
          const double nrm = std::sqrt(n2);
          rep.mac_min_radius = std::min(rep.mac_min_radius, nrm);
          rep.mac_max_radius = std::max(rep.mac_max_radius, nrm);
          r_mu += nrm;
          const double bf = c_m * n2;
          sum_bf += bf;
          max_bf = std::max(max_bf, bf);
          rep.mac_max_viol = std::max(rep.mac_max_viol, std::max(0.0, bf - 1.0));
          const double inv_n = 1.0 / std::max(nrm, 1e-12);
          for (int q = 0; q < 3; ++q) mu[q] += double(s[q]) * inv_n;
        }
        r_mu *= invM;
        double r_norm2 = 0.0;
        for (int q = 0; q < 3; ++q) { mu[q] *= invM; r_norm2 += mu[q] * mu[q]; }
        double var = 0.0, r_var = 0.0;
        for (int m = 0; m < Mm; ++m) {
          const float* s = mb + size_t(m) * D + h * 3;
          const double n2 = double(s[0])*s[0] + double(s[1])*s[1] + double(s[2])*s[2];
          const double nrm = std::sqrt(n2);
          const double inv_n = 1.0 / std::max(nrm, 1e-12);
          for (int q = 0; q < 3; ++q) {
            const double df = double(s[q]) * inv_n - mu[q];
            var += df * df;
          }
          const double dr = nrm - r_mu;
          r_var += dr * dr;
        }
        sum_R   += std::sqrt(r_norm2);
        sum_std += std::sqrt(var * invM);
        sum_rm  += r_mu;
        sum_rs  += std::sqrt(r_var * invM);
      }
      // Macro readout L2 norm: Open Front value cols [D + 3h : D + 3h + 3] + policy projection g_pm[3h:3h+3]
      double mwsq = 0.0;
      auto acc_mcols = [&](int off, int rows, int stride, int col_off) {
        if (off < 0) return;
        for (int r = 0; r < rows; ++r) {
          const float* row = p + off + size_t(r) * stride + col_off;
          for (int q = 0; q < 3; ++q) mwsq += double(row[q]) * double(row[q]);
        }
      };
      if (sp.val_head_mode == 0) {
        acc_mcols(sp.off_wval, 1, feat_dim, D + h * 3);
        acc_mcols(sp.off_wmar, 1, feat_dim, D + h * 3);
      } else if (sp.val_head_mode == 1) {
        acc_mcols(sp.off_wwdl, 3, feat_dim, D + h * 3);
      } else {
        acc_mcols(sp.off_wvh, sp.val_hid, feat_dim, D + h * 3);
      }
      for (int q = 0; q < 3; ++q) {
        const double gpm = double(p[sp.off_g_pm + h * 3 + q]);
        mwsq += gpm * gpm;
      }

      auto& mh = rep.mac_heads[static_cast<size_t>(h)];
      mh.head           = h;
      mh.R_collapse     = sum_R / double(std::max(1, B));
      mh.std_site       = sum_std / double(std::max(1, B));
      mh.mean_radius    = sum_rm / double(std::max(1, B));
      mh.std_radius     = sum_rs / double(std::max(1, B));
      mh.w_out_norm     = std::sqrt(mwsq);
      mh.mean_boost     = mac_boost_sum[static_cast<size_t>(h)] / double(std::max(1, sp.K_m));
      mh.mean_bsp       = mac_bsp_sum[static_cast<size_t>(h)]   / double(std::max(1, sp.K_m));
      mh.c_curv         = c_m;
      mh.mean_ball_frac = sum_bf / double(std::max(1, B * Mm));
      mh.max_ball_frac  = max_bf;
      mh.flag_collapsed = (mh.R_collapse > 0.95);
      mh.flag_frozen    = (mh.mean_boost < 0.01);
      if (mh.flag_collapsed) ++rep.mac_n_collapsed;
      if (mh.flag_frozen)    ++rep.mac_n_frozen;
      sum_mc  += c_m;
      sum_mbf += mh.mean_ball_frac;
      rep.mac_max_curv      = std::max(rep.mac_max_curv, c_m);
      rep.mac_max_ball_frac = std::max(rep.mac_max_ball_frac, max_bf);
    }
    if (hs > 0) {
      rep.mac_mean_curv      = sum_mc / double(hs);
      rep.mac_mean_ball_frac = sum_mbf / double(hs);
    }
    rep.max_unit_err = std::max(rep.max_unit_err, rep.mac_max_viol);
  }
  return rep;
}

inline void CtrlPrintLlgHealth(const CtrlLlgHealthReport& rep, const char* label = "LLG") {
  if (rep.is_poincare_h3) {
    const char* tag = rep.is_poincare_wcycle_l2
        ? "Poincare W-Cycle L2 Micro B^3"
        : (rep.is_poincare_wcycle ? "Poincare W-Cycle Micro B^3" : "Poincare B^3");
    std::printf("[%s %s Health] H_spin=%d K=%d B=%d | collapsed=%d frozen=%d aliased=%d dead_ro=%d | c=%.3f(mx %.3f) c*r^2=%.3f(mx %.3f) viol=%.2e\n",
                label, tag, rep.H_spin, rep.K, rep.B,
                rep.n_collapsed, rep.n_frozen, rep.n_aliased, rep.n_dead_ro,
                rep.mean_curv, rep.max_curv, rep.mean_ball_frac, rep.max_ball_frac, rep.max_unit_err);
    std::printf("  head |   R_col   std   c_h  cr2_m cr2_mx  r_mu r_std |  boost | ||Bsp|| ||Bmx|| ||Wro|| | flags\n");
    for (const auto& h : rep.heads) {
      std::string fl;
      if (h.flag_collapsed) fl += "COLLAPSED ";
      if (h.flag_frozen)    fl += "FROZEN ";
      if (h.flag_aliased)   fl += "ALIASED ";
      if (h.flag_dead_ro)   fl += "DEAD_RO ";
      if (fl.empty()) fl = "OK";
      std::printf("  h=%2d | %7.4f %5.3f %5.3f  %5.3f  %5.3f %5.3f %5.3f | %6.3f | %7.3f %7.3f %7.3f | %s\n",
                  h.head, h.R_collapse, h.std_site, h.c_curv, h.mean_ball_frac, h.max_ball_frac,
                  h.mean_radius, h.std_radius, h.mean_boost, h.mean_bsp, h.mean_bmix, h.w_out_norm, fl.c_str());
    }
    if (rep.is_poincare_wcycle && !rep.mac_heads.empty()) {
      std::printf("[%s Poincare W-Cycle Macro B^3 Health] H_spin=%d M=%d K_m=%d B=%d | collapsed=%d frozen=%d | c_m=%.3f(mx %.3f) c*r^2=%.3f(mx %.3f) viol=%.2e\n",
                  label, rep.H_spin, rep.M_mac, rep.K_m, rep.B,
                  rep.mac_n_collapsed, rep.mac_n_frozen,
                  rep.mac_mean_curv, rep.mac_max_curv, rep.mac_mean_ball_frac, rep.mac_max_ball_frac, rep.mac_max_viol);
      std::printf("  head |   R_col   std   c_m  cr2_m cr2_mx  r_mu r_std |  boost | ||Bmac|| ||Wro|| | flags\n");
      for (const auto& h : rep.mac_heads) {
        std::string fl;
        if (h.flag_collapsed) fl += "COLLAPSED ";
        if (h.flag_frozen)    fl += "FROZEN ";
        if (fl.empty()) fl = "OK";
        std::printf("  h=%2d | %7.4f %5.3f %5.3f  %5.3f  %5.3f %5.3f %5.3f | %6.3f |  %7.3f %7.3f | %s\n",
                    h.head, h.R_collapse, h.std_site, h.c_curv, h.mean_ball_frac, h.max_ball_frac,
                    h.mean_radius, h.std_radius, h.mean_boost, h.mean_bsp, h.w_out_norm, fl.c_str());
      }
    }
    return;
  }
  if (rep.is_weyl || rep.is_cayley_res) {
    const char* hdr = rep.is_weyl ? "Weyl N^+ Health" : "CayleyRes SO(3) Health";
    std::printf("[%s %s] H_spin=%d K=%d B=%d | collapsed=%d frozen=%d aliased=%d dead_ro=%d | r=[%.3f..%.3f] viol=%.2e\n",
                label, hdr, rep.H_spin, rep.K, rep.B,
                rep.n_collapsed, rep.n_frozen, rep.n_aliased, rep.n_dead_ro,
                rep.min_radius, rep.max_radius, rep.max_unit_err);
    std::printf("  head |   R_col   std  r_mu r_std  b_r | dphi_m dphi_mx  boost     Q | ||Bsp|| ||Bmx|| ||Wro|| | flags\n");
    for (const auto& h : rep.heads) {
      std::string fl;
      if (h.flag_collapsed) fl += "COLLAPSED ";
      if (h.flag_frozen)    fl += "FROZEN ";
      if (h.flag_aliased)   fl += "ALIASED ";
      if (h.flag_dead_ro)   fl += "DEAD_RO ";
      if (fl.empty()) fl = "OK";
      std::printf("  h=%2d | %7.4f %5.3f %5.3f %5.3f %4.2f | %6.3f  %6.3f %6.3f %5.2f | %7.3f %7.3f %7.3f | %s\n",
                  h.head, h.R_collapse, h.std_site, h.mean_radius, h.std_radius, h.mean_beta_r,
                  h.mean_dphi, h.max_dphi, h.mean_boost, h.mean_q,
                  h.mean_bsp, h.mean_bmix, h.w_out_norm, fl.c_str());
    }
    return;
  }
  const char* man = rep.is_mobius_s2 ? "S^2-Mobius" : ((rep.spin_dim == 8) ? "S^7" : "S^2");
  std::printf("[%s %s/LLG Health] H_spin=%d K=%d B=%d | collapsed=%d frozen=%d aliased=%d dead_ro=%d | max|S-1|=%.2e\n",
              label, man, rep.H_spin, rep.K, rep.B,
              rep.n_collapsed, rep.n_frozen, rep.n_aliased, rep.n_dead_ro, rep.max_unit_err);
  std::printf("  head |   R_col   std | dphi_m dphi_mx  boost     Q | ||Bsp|| ||Bmx|| ||Wro|| | flags\n");
  for (const auto& h : rep.heads) {
    std::string fl;
    if (h.flag_collapsed) fl += "COLLAPSED ";
    if (h.flag_frozen)    fl += "FROZEN ";
    if (h.flag_aliased)   fl += "ALIASED ";
    if (h.flag_dead_ro)   fl += "DEAD_RO ";
    if (fl.empty()) fl = "OK";
    std::printf("  h=%2d | %7.4f %5.3f | %6.3f  %6.3f %6.3f %5.2f | %7.3f %7.3f %7.3f | %s\n",
                h.head, h.R_collapse, h.std_site, h.mean_dphi, h.max_dphi, h.mean_boost, h.mean_q,
                h.mean_bsp, h.mean_bmix, h.w_out_norm, fl.c_str());
  }
}

}  // namespace mg_ctrl
