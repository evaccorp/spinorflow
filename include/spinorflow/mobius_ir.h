#pragma once

// =============================================================================
// SpinorFlow IR v2 :: Canonical `.ctrl1` (`type 12: mobius_s2`,
//                     `type 13: poincare_h3` v2, `type 14: poincare_wcycle`,
//                     `type 15: poincare_wcycle_l2`) Importer, Packed Tensors,
//                     2D Loxo-Rel Geometry Transfer, & Bit-Exact Reference Oracle
//
//   Self-contained, host C++20 & nvcc-safe (zero SIMD/CUDA header dependencies).
//   Requires `spinor_ir.h` (included automatically when included standalone).
//
//   Supports ALL `types 12, 13, 14, 15` geometries & features:
//     - Type 12 (`mobius_s2`): Pure Hyperbolic SO^+(3,1) Mobius Boost on (S^2)^{D/3}
//     - Type 13 (`poincare_h3` v2): Exact 3D Hyperbolic Poincare Ball B^3_{c_h}
//       (c_h = 0.25*sigmoid(kap[h]), Rat(0.15), branchless AlgRsqrt(0.60), s_a[K]/s_m[K])
//     - Type 14 (`poincare_wcycle`): Open-Front 8-Step Macro-Poincare W-Cycle
//     - Type 15 (`poincare_wcycle_l2`): Layer-2 Crystallized Poincare W-Cycle
//       (RG shared W_qkv/W_o + diagonal adapter g_mqkv[3*Da] + 0-param orthonormal
//        analytical DW5 stencil bank W_st[D, K_st] * B_st[K_st, 25], 0 extra FLOPs!)
//     - Zero-Shot Board Geometry Transfer (`MobiusAdaptBoardGeometry`, Hex 9x9 <-> Hex 11x11)
//     - All Readout Modes: PerSite, PerSitePass, Bilinear (Chess 64x64) + tanh/WDL3A/WDL3B + Promo
// =============================================================================

#include "spinor_ir.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace spinor_turbo {

constexpr uint32_t kCtrlTypeMobiusS2        = 12u;
constexpr uint32_t kCtrlTypePoincareH3      = 13u;
constexpr uint32_t kCtrlTypePoincareWCycle  = 14u;
constexpr uint32_t kCtrlTypePoincareWCycleL2 = 15u;
constexpr uint32_t kCtrl1FlagStem3x3        = 1u;
constexpr uint32_t kCtrl1FlagPrequant       = 2u;
constexpr uint32_t kCtrl1FlagOptMp2s        = 4u;
constexpr uint32_t kCtrl1FlagLoxoRel2D      = 8u;
constexpr float    kMobiusS0Eps             = 1e-8f;
constexpr float    kPoincareCMax            = 0.25f;
constexpr float    kPoincareDamp            = 0.15f;
constexpr float    kPoincareRStep           = 0.60f;
constexpr float    kPoincareInvR2           = 25.0f / 9.0f;
constexpr int      kWCycleKm                = 4;

// Exact Symmetry-Preserving Coarse Macro Grid & Directed Pair Orbits (`types 14, 15`)
struct MobiusMacroGrid {
  int G = 3;
  int M = 9;
  int mac_bins = 15;
  bool e_mac_is_int8 = false;
  std::vector<uint8_t>  reg_of;      // [N]
  std::vector<uint8_t>  reg_cnt;     // [M]
  std::vector<float>    reg_inv_cnt; // [M]
  std::vector<uint16_t> mac_orb_idx; // [M * M]
};

inline MobiusMacroGrid BuildMobiusMacroGrid(int R, int C, int sym_mode) {
  MobiusMacroGrid mg;
  const int N = R * C;
  mg.reg_of.assign(static_cast<size_t>(N), 0u);
  if (R == 8 && C == 8) {
    mg.G = 4; mg.M = 16;
    for (int r = 0; r < 8; ++r)
      for (int c = 0; c < 8; ++c)
        mg.reg_of[size_t(r * 8 + c)] = static_cast<uint8_t>((r / 2) * 4 + (c / 2));
  } else if (R == 9 && C == 9) {
    mg.G = 3; mg.M = 9;
    for (int r = 0; r < 9; ++r)
      for (int c = 0; c < 9; ++c)
        mg.reg_of[size_t(r * 9 + c)] = static_cast<uint8_t>((r / 3) * 3 + (c / 3));
  } else if (R == 11 && C == 11) {
    mg.G = 3; mg.M = 9;
    auto band11 = [](int i) noexcept { return (i < 4) ? 0 : ((i < 7) ? 1 : 2); };
    for (int r = 0; r < 11; ++r)
      for (int c = 0; c < 11; ++c)
        mg.reg_of[size_t(r * 11 + c)] = static_cast<uint8_t>(band11(r) * 3 + band11(c));
  } else if (R == 3 && C == 3) {
    mg.G = 3; mg.M = 9;
    for (int i = 0; i < 9; ++i) mg.reg_of[size_t(i)] = static_cast<uint8_t>(i);
  } else {
    throw std::runtime_error("BuildMobiusMacroGrid: unsupported board " +
                             std::to_string(R) + "x" + std::to_string(C));
  }
  mg.reg_cnt.assign(static_cast<size_t>(mg.M), 0u);
  for (int n = 0; n < N; ++n) ++mg.reg_cnt[mg.reg_of[size_t(n)]];
  mg.reg_inv_cnt.resize(static_cast<size_t>(mg.M));
  for (int m = 0; m < mg.M; ++m) mg.reg_inv_cnt[size_t(m)] = 1.0f / float(std::max(1, int(mg.reg_cnt[size_t(m)])));

  mg.mac_orb_idx.assign(static_cast<size_t>(mg.M * mg.M), 0u);
  if (mg.M == 16) {
    mg.mac_bins = 256;
    mg.e_mac_is_int8 = true;
    for (int i = 0; i < 256; ++i) mg.mac_orb_idx[size_t(i)] = static_cast<uint16_t>(i);
  } else if (sym_mode == kSymD4) {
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
    mg.mac_bins = int(uniq.size());
    mg.e_mac_is_int8 = false;
    for (int idx = 0; idx < 81; ++idx) {
      const auto it = std::lower_bound(uniq.begin(), uniq.end(), canon[idx]);
      mg.mac_orb_idx[size_t(idx)] = static_cast<uint16_t>(it - uniq.begin());
    }
  } else {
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
    mg.mac_bins = int(uniq.size());
    mg.e_mac_is_int8 = false;
    for (int idx = 0; idx < 81; ++idx) {
      const auto it = std::lower_bound(uniq.begin(), uniq.end(), canon[idx]);
      mg.mac_orb_idx[size_t(idx)] = static_cast<uint16_t>(it - uniq.begin());
    }
  }
  return mg;
}

// 0-Parameter Orthonormal Analytical 5x5 DW5 Stencil Bank (`type 15: poincare_wcycle_l2`)
struct MobiusDw5StencilBasis {
  int K_st = 0;
  std::vector<float> B_st;  // [K_st * 25]
};

inline int MobiusDw5StencilK(uint32_t game_id) {
  if (game_id == kGameGo9 || game_id == kGameTTT)   return 9;
  if (game_id == kGameHex9 || game_id == kGameHex11) return 10;
  if (game_id == kGameChess)                         return 11;
  throw std::runtime_error("MobiusDw5StencilK: unsupported game_id " + std::to_string(game_id));
}

inline MobiusDw5StencilBasis BuildMobiusDw5StencilBasis(uint32_t game_id) {
  std::vector<std::vector<double>> raw;
  auto push_mask = [&](auto fn) {
    std::vector<double> v(25, 0.0);
    for (int dy = -2; dy <= 2; ++dy)
      for (int dx = -2; dx <= 2; ++dx)
        v[size_t((dy + 2) * 5 + (dx + 2))] = fn(dy, dx);
    raw.push_back(std::move(v));
  };
  auto push_sq_ring = [&](int d2) {
    push_mask([d2](int dy, int dx) { return (dy * dy + dx * dx == d2) ? 1.0 : 0.0; });
  };
  if (game_id == kGameGo9 || game_id == kGameTTT) {
    push_sq_ring(0); push_sq_ring(1); push_sq_ring(2);
    push_sq_ring(4); push_sq_ring(5); push_sq_ring(8);
    push_mask([](int dy, int dx) { return (dy * dy + dx * dx == 1) ? double(dy * dy - dx * dx) : 0.0; });
    push_mask([](int dy, int dx) { return (dy * dy + dx * dx == 2) ? double(dy * dx) : 0.0; });
    push_mask([](int dy, int dx) { return (dy * dy + dx * dx == 4) ? double(dy * dy - dx * dx) : 0.0; });
  } else if (game_id == kGameHex9 || game_id == kGameHex11) {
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
    push_sq_ring(0); push_sq_ring(1); push_sq_ring(4);
    push_sq_ring(2); push_sq_ring(8); push_sq_ring(5);
    push_mask([](int dy, int dx) { return (dy == 1 && dx == 0) ? 1.0 : 0.0; });
    push_mask([](int dy, int dx) { return (dy == -1 && dx == 0) ? 1.0 : 0.0; });
    push_mask([](int dy, int dx) { return (dy == 1 && std::abs(dx) == 1) ? 1.0 : 0.0; });
    push_mask([](int dy, int dx) { return (dy == -1 && std::abs(dx) == 1) ? 1.0 : 0.0; });
    push_mask([](int dy, int dx) { return (dy == 2 && dx == 0) ? 1.0 : 0.0; });
    push_mask([](int dy, int dx) { return (dy == -2 && dx == 0) ? 1.0 : 0.0; });
  } else {
    throw std::runtime_error("BuildMobiusDw5StencilBasis: unsupported game_id " + std::to_string(game_id));
  }
  std::vector<std::vector<double>> Q;
  Q.reserve(raw.size());
  for (auto v : raw) {
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& q : Q) {
        double dot = 0.0;
        for (int t = 0; t < 25; ++t) dot += v[size_t(t)] * q[size_t(t)];
        for (int t = 0; t < 25; ++t) v[size_t(t)] -= dot * q[size_t(t)];
      }
    }
    double n2 = 0.0;
    for (int t = 0; t < 25; ++t) n2 += v[size_t(t)] * v[size_t(t)];
    if (n2 > 1e-16) {
      const double inv = 1.0 / std::sqrt(n2);
      for (int t = 0; t < 25; ++t) v[size_t(t)] *= inv;
      Q.push_back(std::move(v));
    }
  }
  MobiusDw5StencilBasis sb;
  sb.K_st = int(Q.size());
  if (sb.K_st != MobiusDw5StencilK(game_id)) {
    throw std::runtime_error("BuildMobiusDw5StencilBasis: orthonormal rank mismatch");
  }
  sb.B_st.resize(size_t(sb.K_st) * 25u, 0.0f);
  for (int s = 0; s < sb.K_st; ++s)
    for (int t = 0; t < 25; ++t)
      sb.B_st[size_t(s * 25 + t)] = static_cast<float>(Q[size_t(s)][size_t(t)]);
  return sb;
}

inline std::vector<float> ExpandMobiusDw5Stencil(const MobiusDw5StencilBasis& sb,
                                                 const float* w_st, int D) {
  std::vector<float> out(size_t(D) * 25u, 0.0f);
  const int K_st = sb.K_st;
  const float* B = sb.B_st.data();
  for (int d = 0; d < D; ++d) {
    const float* ws = w_st + size_t(d) * K_st;
    float* wd = out.data() + size_t(d) * 25u;
    for (int t = 0; t < 25; ++t) {
      float acc = 0.0f;
      for (int s = 0; s < K_st; ++s) acc = std::fmaf(ws[s], B[size_t(s) * 25u + t], acc);
      wd[t] = acc;
    }
  }
  return out;
}

// Exact 2D Metric Distance for Pure 2D Loxo-Rel Attention (bit-exact to ctrl_spec.h!)
inline float MobiusDist2D(int sym_mode, int ri, int ci, int rj, int cj) noexcept {
  const int dr = ri - rj;
  const int dc = ci - cj;
  if (dr == 0 && dc == 0) return 0.0f;
  if (sym_mode == kSymHexC2) {
    return std::sqrt(float(dr * dr + dc * dc + dr * dc));
  }
  return std::sqrt(float(dr * dr + dc * dc));
}

struct MobiusModelSpec {
  SpinorGameSpec game;
  uint32_t ctrl_type   = kCtrlTypeMobiusS2;
  int D                = 48;
  int H                = 4;
  int d_h_attn         = 8;
  int d_ff             = 100;
  int L                = 1;
  int K                = 8;
  int se_r             = 16;
  int val_head_mode    = 0;     // 0=tanh val+mar, 1=WDL3A, 2=WDL3B
  int val_hid          = 0;     // 16 for mode 2
  int promo_mode       = 0;     // 0=global, 1=site-conditioned (2*N*n_promo)
  bool stem_3x3        = false;
  bool prequantized    = false;
  bool opt_used_mp2s   = true;
  bool use_loxo_rel    = false;
  int K_m              = 0;     // 4 for types 14, 15 (K_m1=2 + K_m2=2)
  int macro_M          = 0;     // 9 (Go9/Hex9/Hex11) or 16 (Chess)
  int macro_bins       = 0;     // 15 (Go9 D4), 41 (Hex C2), 256 (Chess)
  bool macro_e_mac_int8 = false;
  int dw5_st_k         = 0;     // 9 (Go9), 10 (Hex), 11 (Chess) for type 15

  bool IsMobiusS2() const noexcept        { return ctrl_type == kCtrlTypeMobiusS2; }
  bool IsPoincareH3() const noexcept      { return ctrl_type == kCtrlTypePoincareH3; }
  bool IsPoincareWCycle() const noexcept  { return ctrl_type == kCtrlTypePoincareWCycle; }
  bool IsPoincareWCycleL2() const noexcept{ return ctrl_type == kCtrlTypePoincareWCycleL2; }
  bool UsesPoincareBall() const noexcept  { return IsPoincareH3() || IsPoincareWCycle() || IsPoincareWCycleL2(); }
  bool HasMacroWCycle() const noexcept    { return IsPoincareWCycle() || IsPoincareWCycleL2(); }
  bool HasSharedMacroQkv() const noexcept { return IsPoincareWCycleL2(); }
  bool HasDw5Stencil() const noexcept     { return IsPoincareWCycleL2(); }
  bool HasTether() const noexcept         { return IsMobiusS2(); }
  bool HasCurvature() const noexcept      { return UsesPoincareBall(); }
  bool HasTickInputGain() const noexcept  { return UsesPoincareBall(); }
  const char* ArchName() const noexcept {
    if (IsPoincareWCycleL2()) return "poincare_wcycle_l2";
    if (IsPoincareWCycle())   return "poincare_wcycle";
    if (IsPoincareH3())       return "poincare_h3";
    return "mobius_s2";
  }

  int HSpin() const noexcept { return D / 3; }
  int HeadDim() const noexcept { return (d_h_attn > 0) ? d_h_attn : (D / std::max(1, H)); }
  int AttnDim() const noexcept { return H * HeadDim(); }
  int FeatDim() const noexcept { return 2 * D + game.C_in; }
  int BlockIdxForTick(int k) const noexcept { return (L == 1) ? 0 : k; }
  int PromoFloats() const noexcept {
    return (game.n_promo <= 0) ? 0 : ((promo_mode == 1) ? (2 * game.N * game.n_promo) : game.n_promo);
  }
};

struct MobiusBlockIR {
  PackedTensor g_a;      // [D]         FP16
  PackedTensor W_dw5;    // [D, 25]     Per-Row INT8 (types 12, 13, 14)
  PackedTensor W_st;     // [D, K_st]   Per-Row INT8 orthonormal stencil coeffs (type 15)
  PackedTensor W_pw;     // [D, D]      Per-Row INT8
  PackedTensor W_qkv;    // [3*Da, D]   Per-Row INT8 (stacked W_q, W_k, W_v)
  PackedTensor E_rel;    // [H, rbins]  Per-Row INT8 (when !use_loxo_rel)
  PackedTensor loxo_a;   // [H]         FP16 (when use_loxo_rel)
  PackedTensor loxo_b;   // [H]         FP16 (when use_loxo_rel)
  PackedTensor W_o;      // [D, Da]     Per-Row INT8
  PackedTensor W_se1;    // [se_r, 2*D] Per-Row INT8
  PackedTensor b_se1;    // [se_r]      FP16
  PackedTensor W_se2;    // [2*D, se_r] Per-Row INT8
  PackedTensor b_se2;    // [2*D]       FP16
  PackedTensor g_m;      // [D]         FP16
  PackedTensor W_gu;     // [2*d_ff, D] Per-Row INT8 (stacked W_gate, W_up)
  PackedTensor W_dn;     // [D, d_ff]   Per-Row INT8
  PackedTensor a_teth;   // [D]         FP16 diagonal tether
  PackedTensor b_mix;    // [D]         FP16 external Zeeman bias
};

struct MobiusModelIR {
  std::string ckpt_path;
  MobiusModelSpec spec;
  std::vector<float> raw_params;

  // Stem
  PackedTensor W_in;   // [D, C_in] Per-Row INT8
  PackedTensor b_in;   // [D]       FP16

  // L unique blocks (L == 1 for weight-tied mobius_s2)
  std::vector<MobiusBlockIR> blocks;

  // Per-tick signed Floquet fields + final unit-RMS gain
  PackedTensor flq_a;  // [K, D]   FP16
  PackedTensor flq_m;  // [K, D]   FP16
  PackedTensor g_fin;  // [D]      FP16
  // Types 13, 14, 15: per-spinor curvature + per-tick input scalar gains
  PackedTensor kap;    // [H_spin] FP16 (c_h = 0.25*sigmoid(kap[h]))
  PackedTensor s_a;    // [K]      FP16 (spatial input tick scalar gain)
  PackedTensor s_m;    // [K]      FP16 (MLP input tick scalar gain)

  // Types 14, 15: Open-Front Macro-Poincare W-Cycle tensors
  PackedTensor W_mqkv;     // [3*Da, D]   Per-Row INT8 (type 14 only)
  PackedTensor g_mqkv;     // [3*Da]      FP16 diagonal Q/K/V macro adapter (type 15 only)
  PackedTensor E_mac;      // [H, mbins]  FP16 (Go9/Hex) OR Per-Row INT8 (Chess)
  PackedTensor W_mo;       // [D, Da]     Per-Row INT8 (type 14 only)
  PackedTensor g_mac;      // [D]         FP16
  PackedTensor s_mac;      // [K_m]       FP16
  PackedTensor flq_mac;    // [K_m, D]    FP16
  PackedTensor kap_mac;    // [H_spin]    FP16
  PackedTensor flq_fb;     // [D]         FP16 (Prolong 1 feedback gain)
  PackedTensor flq_r2;     // [D]         FP16 (Restrict 2 drive gain)
  PackedTensor g_fin_mac;  // [D]         FP16 (Unburied Macro value readout gain)
  PackedTensor g_pm;       // [D]         FP16 (Macro -> Policy broadcast gain)

  // Readout Heads (exact match to .mgv4 / .ctrl1)
  PackedTensor W_pol, U_pol, V_pol, V_gap, b_pol;
  PackedTensor W_pass, W_pass_gap, b_pass;
  PackedTensor W_from, W_to, W_bf, W_bt;

  PackedTensor W_val_mean, W_val_std, W_val_gap, b_val;
  PackedTensor W_mar_mean, W_mar_std, W_mar_gap, b_mar;
  PackedTensor W_vh, b_vh, W_wdl, b_wdl;

  PackedTensor W_promo, b_promo, W_promo_from, W_promo_to;

  // Precomputed LUTs & Analytical Bases
  std::vector<uint16_t> rel_bin_lut;  // [N * N] when !use_loxo_rel
  std::vector<float>    dist_lut;     // [N * N] when use_loxo_rel
  MobiusMacroGrid       macro_grid;   // populated when HasMacroWCycle()
  MobiusDw5StencilBasis stencil_basis;// populated when HasDw5Stencil()

  int total_params     = 0;
  int total_int8_scales = 0;
  int total_fp16_params = 0;
  size_t total_int8_bytes = 0;

  EvalSpec ToEvalSpec(int max_batch = 64) const noexcept {
    EvalSpec s = spec.game.ToEvalSpec(max_batch);
    s.promo_mode = uint32_t(spec.promo_mode);
    return s;
  }

  double EstimateFwdFlopsPerBoard() const noexcept {
    const double N  = double(spec.game.N);
    const double Dd = double(spec.D);
    const double df = double(spec.d_ff);
    const double Da = double(spec.AttnDim());
    double f = 2.0 * N * Dd * double(spec.game.C_in);
    double blk_f = 2.0 * N * 3.0 * Dd * df
                 + 2.0 * N * 25.0 * Dd + 2.0 * N * Dd * Dd
                 + 2.0 * N * 3.0 * Da * Dd + 4.0 * N * N * Da + 2.0 * N * Dd * Da
                 + 2.0 * 4.0 * Dd * double(spec.se_r)
                 + 2.0 * N * double(spec.HSpin()) * (spec.UsesPoincareBall() ? 24.0 : 28.0);
    if (spec.use_loxo_rel) blk_f += 15.0 * N * N * double(spec.H);
    f += double(spec.K) * blk_f;
    if (spec.HasMacroWCycle()) {
      const double Mm = double(spec.macro_M);
      const double hs_d = double(spec.HSpin());
      const double mac_tick = 2.0 * Mm * 3.0 * Da * Dd + (spec.HasSharedMacroQkv() ? (3.0 * Mm * Da) : 0.0) +
                              4.0 * Mm * Mm * Da + 2.0 * Mm * Dd * Da + Mm * hs_d * 24.0;
      f += 2.0 * N * Dd + Mm * hs_d * 10.0 + double(spec.K_m) * mac_tick +
           N * hs_d * 24.0 + Mm * hs_d * 24.0 + 2.0 * N * Dd;
    }
    if (spec.HasTether()) f += 2.0 * N * Dd;
    f += 2.0 * N * Dd * (1.0 + double(spec.game.pol_rank));
    if (spec.game.IsBilinear()) f += 2.0 * N * N * double(spec.game.pol_rank);
    return f;
  }
};

namespace mobius_detail {

inline PackedTensor PackFp16(const std::string& nm, const float* src, int r, int c) {
  PackedTensor t;
  t.name = nm;
  t.rows = r;
  t.cols = c;
  t.per_row = false;
  const int n = r * c;
  if (n <= 0 || !src) return t;
  t.fp32.assign(src, src + n);
  t.fp16.resize(static_cast<size_t>(n));
  t.dequant.resize(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    t.fp16[size_t(i)]    = FloatToFp16Bits(src[i]);
    t.dequant[size_t(i)] = Fp16BitsToFloat(t.fp16[size_t(i)]);
  }
  return t;
}

inline const float* TPtr(const PackedTensor& t, bool use_int8) noexcept {
  return use_int8 ? t.dequant.data() : t.fp32.data();
}

inline float Sigf(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float Spf(float x) noexcept  { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }
inline float Siluf(float x) noexcept { return x * Sigf(x); }

inline float MobiusSig(float b, float b2) noexcept {
  if (b < 1e-4f) {
    return 0.5f * (1.0f - (1.0f / 12.0f) * b2);
  }
  return std::tanh(0.5f * b) / b;
}

inline void S2MobiusFwd(const float s_in[3], const float B[3], float s_out[3]) noexcept {
  const float b2  = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
  const float b   = std::sqrt(b2);
  const float sig = MobiusSig(b, b2);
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

inline float PoincareScale(float u) noexcept {
  return 1.0f / std::sqrt(1.0f + kPoincareInvR2 * u);
}

inline void PoincareH3StemFwd(const float z[3], float c, float x_out[3]) noexcept {
  const float z2 = z[0]*z[0] + z[1]*z[1] + z[2]*z[2];
  const float sc = PoincareScale(c * z2);
  x_out[0] = sc * z[0];
  x_out[1] = sc * z[1];
  x_out[2] = sc * z[2];
}

inline void PoincareH3Fwd(const float x[3], const float B[3], float c, float x_out[3]) noexcept {
  const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
  const float sc = PoincareScale(c * b2);
  const float v0 = sc * B[0], v1 = sc * B[1], v2 = sc * B[2];

  const float x2    = x[0]*x[0] + x[1]*x[1] + x[2]*x[2];
  const float inv_d = 1.0f / (1.0f + (kPoincareDamp * c) * x2);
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

inline float LoxoRelScoreFwd(const float* qi, const float* kj, int dh,
                             float d, float raw_a, float raw_b) noexcept {
  const float inv_sdh = 1.0f / std::sqrt(float(dh));
  float s_dot = 0.0f, n2 = 1e-12f;
  for (int c = 0; c < dh; ++c) {
    s_dot = std::fmaf(qi[c], kj[c], s_dot);
    n2    = std::fmaf(kj[c], kj[c], n2);
  }
  if (d == 0.0f) return s_dot * inv_sdh;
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

inline void RebuildLuts(MobiusModelIR& ir) {
  const auto& g = ir.spec.game;
  const int N = g.N;
  ir.rel_bin_lut.clear();
  ir.dist_lut.clear();
  if (ir.spec.use_loxo_rel) {
    ir.dist_lut.resize(size_t(N) * size_t(N));
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < N; ++j) {
        ir.dist_lut[size_t(i) * N + j] = MobiusDist2D(g.sym_mode, i / g.C, i % g.C, j / g.C, j % g.C);
      }
    }
  } else {
    ir.rel_bin_lut.resize(size_t(N) * size_t(N));
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < N; ++j) {
        ir.rel_bin_lut[size_t(i) * N + j] =
            uint16_t(SpinorRelBin(g.sym_mode, g.R, g.C, i / g.C, i % g.C, j / g.C, j % g.C));
      }
    }
  }
  if (ir.spec.HasMacroWCycle()) {
    ir.macro_grid = BuildMobiusMacroGrid(g.R, g.C, g.sym_mode);
  }
  if (ir.spec.HasDw5Stencil()) {
    ir.stencil_basis = BuildMobiusDw5StencilBasis(g.game_id);
  }
}

inline void WCycleRestrictFwd(const MobiusMacroGrid& mg, const float* x_in,
                              int B, int D, float* z_out) noexcept {
  const int N = int(mg.reg_of.size());
  const int Mm = mg.M;
  std::fill(z_out, z_out + size_t(B) * Mm * D, 0.0f);
  for (int b = 0; b < B; ++b) {
    const float* xb = x_in + size_t(b) * N * D;
    float* zb = z_out + size_t(b) * Mm * D;
    for (int n = 0; n < N; ++n) {
      const int m = int(mg.reg_of[size_t(n)]);
      const float* xn = xb + size_t(n) * D;
      float* zm = zb + size_t(m) * D;
      for (int d = 0; d < D; ++d) zm[d] += xn[d];
    }
    for (int m = 0; m < Mm; ++m) {
      const float inv = mg.reg_inv_cnt[size_t(m)];
      float* zm = zb + size_t(m) * D;
      for (int d = 0; d < D; ++d) zm[d] *= inv;
    }
  }
}

inline void WCycleMacroTickFwd(const MobiusMacroGrid& mg,
                               const float* m_in,
                               const float* w_mqkv,
                               const float* e_mac,
                               const float* w_mo,
                               const float* g_mac,
                               float s_mac_t,
                               const float* flq_mac_t,
                               const float* c_mac_vec,
                               int B, int D, int H, int dh,
                               float* m_out,
                               std::vector<float>& u_m,
                               std::vector<float>& y_m,
                               std::vector<float>& qkv_m,
                               std::vector<float>& o_m,
                               std::vector<float>& scores_m,
                               const float* g_mqkv) {
  const int Mm = mg.M, BM = B * Mm, Da = H * dh, hs = D / 3, mbins = mg.mac_bins;
  const float inv_sdh = 1.0f / std::sqrt(float(dh));
  u_m.resize(size_t(BM) * D);
  y_m.resize(size_t(BM) * D);
  qkv_m.resize(size_t(BM) * 3 * Da);
  o_m.resize(size_t(BM) * Da);
  scores_m.resize(static_cast<size_t>(Mm));
  for (int bm = 0; bm < BM; ++bm) {
    const float* mi = m_in + size_t(bm) * D;
    float* um = u_m.data() + size_t(bm) * D;
    if (s_mac_t == 1.0f) {
      for (int d = 0; d < D; ++d) um[d] = mi[d] * g_mac[d];
    } else {
      for (int d = 0; d < D; ++d) um[d] = mi[d] * (s_mac_t * g_mac[d]);
    }
  }
  GemmNt(u_m.data(), w_mqkv, qkv_m.data(), BM, 3 * Da, D);
  if (g_mqkv) {
    for (int bm = 0; bm < BM; ++bm) {
      float* qr = qkv_m.data() + size_t(bm) * 3 * Da;
      for (int r = 0; r < 3 * Da; ++r) qr[r] *= g_mqkv[r];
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
          scores_m[size_t(j)] = sc;
          if (sc > smax) smax = sc;
        }
        float esum = 0.0f;
        for (int j = 0; j < Mm; ++j) {
          const float e = std::exp(scores_m[size_t(j)] - smax);
          scores_m[size_t(j)] = e;
          esum += e;
        }
        const float inv_e = 1.0f / esum;
        float* oi = ob + size_t(i) * Da + h * dh;
        for (int c = 0; c < dh; ++c) oi[c] = 0.0f;
        for (int j = 0; j < Mm; ++j) {
          const float w = scores_m[size_t(j)] * inv_e;
          const float* vj = qkv_b + size_t(j) * 3 * Da + 2 * Da + h * dh;
          for (int c = 0; c < dh; ++c) oi[c] = std::fmaf(w, vj[c], oi[c]);
        }
      }
    }
  }
  GemmNt(o_m.data(), w_mo, y_m.data(), BM, D, Da);
  for (int h = 0; h < hs; ++h) {
    const float c_mac = c_mac_vec[h];
    const float* fh = flq_mac_t + h * 3;
    for (int bm = 0; bm < BM; ++bm) {
      const float* mi = m_in + size_t(bm) * D + h * 3;
      const float* yi = y_m.data() + size_t(bm) * D + h * 3;
      const float beff[3] = {fh[0] * yi[0], fh[1] * yi[1], fh[2] * yi[2]};
      float xo[3];
      PoincareH3Fwd(mi, beff, c_mac, xo);
      float* mo = m_out + size_t(bm) * D + h * 3;
      mo[0] = xo[0]; mo[1] = xo[1]; mo[2] = xo[2];
    }
  }
}

inline void EvalMobiusRefImpl(const MobiusModelIR& ir, const float* planes_chw_f32, int B,
                              bool use_int8, float* out_logits, float* out_val,
                              float* out_mar, float* out_promo, bool unscale_margin) {
  if (B <= 0) return;
  const auto& sp = ir.spec;
  const auto& g  = sp.game;
  const int R = g.R, C = g.C, N = g.N, C_in = g.C_in;
  const int D = sp.D, H = sp.H, dh = sp.HeadDim(), Da = sp.AttnDim();
  const int hs = sp.HSpin(), M = B * N;
  const float invN = 1.0f / float(N);
  const float inv_sdh = 1.0f / std::sqrt(float(dh));

  // 0. GAP + X_in [M, C_in]
  std::vector<float> gap(size_t(B) * C_in, 0.0f);
  std::vector<float> x_in(size_t(M) * C_in, 0.0f);
  for (int b = 0; b < B; ++b) {
    const float* pb = planes_chw_f32 + size_t(b) * C_in * N;
    for (int c = 0; c < C_in; ++c) {
      float sum = 0.0f;
      const float* pc = pb + size_t(c) * N;
      for (int sq = 0; sq < N; ++sq) {
        const float v = pc[sq];
        x_in[size_t(b * N + sq) * C_in + c] = v;
        sum += v;
      }
      gap[size_t(b) * C_in + c] = sum * invN;
    }
  }

  // 1. 1x1 Stem + Manifold Projection -> x[M, D], optional t0[M, D]
  std::vector<float> x(size_t(M) * D, 0.0f);
  GemmNt(x_in.data(), TPtr(ir.W_in, use_int8), x.data(), M, D, C_in);
  const float* b_in = TPtr(ir.b_in, use_int8);
  std::vector<float> c_h_vec, c_mac_vec;
  if (sp.UsesPoincareBall()) {
    const float* kap = TPtr(ir.kap, use_int8);
    c_h_vec.resize(static_cast<size_t>(hs));
    for (int h = 0; h < hs; ++h) c_h_vec[size_t(h)] = kPoincareCMax * Sigf(kap[h]);
  }
  if (sp.HasMacroWCycle()) {
    const float* kap_mac = TPtr(ir.kap_mac, use_int8);
    c_mac_vec.resize(static_cast<size_t>(hs));
    for (int h = 0; h < hs; ++h) c_mac_vec[size_t(h)] = kPoincareCMax * Sigf(kap_mac[h]);
  }
  for (int m = 0; m < M; ++m) {
    float* sm = x.data() + size_t(m) * D;
    for (int d = 0; d < D; ++d) sm[d] += b_in[d];
    if (sp.UsesPoincareBall()) {
      for (int h = 0; h < hs; ++h) {
        float xo[3];
        PoincareH3StemFwd(sm + h * 3, c_h_vec[size_t(h)], xo);
        sm[h * 3 + 0] = xo[0];
        sm[h * 3 + 1] = xo[1];
        sm[h * 3 + 2] = xo[2];
      }
    } else {
      for (int h = 0; h < hs; ++h) {
        const float z0 = sm[h * 3 + 0], z1 = sm[h * 3 + 1], z2 = sm[h * 3 + 2];
        const float inv = 1.0f / std::sqrt(z0*z0 + z1*z1 + z2*z2 + kMobiusS0Eps);
        sm[h * 3 + 0] = z0 * inv;
        sm[h * 3 + 1] = z1 * inv;
        sm[h * 3 + 2] = z2 * inv;
      }
    }
  }

  std::vector<float> t0_buf;
  if (sp.HasTether()) {
    t0_buf.resize(size_t(M) * D);
    const float* a_teth = TPtr(ir.blocks[0].a_teth, use_int8);
    const float* b_mix  = TPtr(ir.blocks[0].b_mix,  use_int8);
    for (int m = 0; m < M; ++m) {
      const float* s0 = x.data() + size_t(m) * D;
      float* t0 = t0_buf.data() + size_t(m) * D;
      for (int d = 0; d < D; ++d) t0[d] = b_mix[d] + a_teth[d] * s0[d];
    }
  }

  // 2. K Backbone Ticks
  std::vector<float> u(size_t(M) * D);
  std::vector<float> tmp_loc(size_t(M) * D);
  std::vector<float> y_sp(size_t(M) * D);
  std::vector<float> qkv(size_t(M) * 3 * Da);
  std::vector<float> o_raw(size_t(M) * Da);
  std::vector<float> scores(static_cast<size_t>(N));
  std::vector<float> se_p(static_cast<size_t>(2 * D));
  std::vector<float> se_h(static_cast<size_t>(sp.se_r));
  std::vector<float> se_gb(static_cast<size_t>(2 * D));
  std::vector<float> gu(size_t(M) * 2 * sp.d_ff);
  std::vector<float> h_act(size_t(M) * sp.d_ff);
  std::vector<float> m_out(size_t(M) * D);

  const float* flq_a_all = TPtr(ir.flq_a, use_int8);
  const float* flq_m_all = TPtr(ir.flq_m, use_int8);
  const float* s_a_all   = sp.HasTickInputGain() ? TPtr(ir.s_a, use_int8) : nullptr;
  const float* s_m_all   = sp.HasTickInputGain() ? TPtr(ir.s_m, use_int8) : nullptr;

  std::vector<float> w_dw5_eff;
  if (sp.HasDw5Stencil()) {
    w_dw5_eff = ExpandMobiusDw5Stencil(ir.stencil_basis, TPtr(ir.blocks[0].W_st, use_int8), D);
  }
  std::vector<float> m_wcycle, z_wcycle, u_mac, y_mac, qkv_mac, o_mac, scores_mac;
  const float* w_mqkv_p = nullptr;
  const float* w_mo_p   = nullptr;
  const float* g_mqkv_p = nullptr;
  if (sp.HasMacroWCycle()) {
    m_wcycle.resize(size_t(B) * ir.macro_grid.M * D, 0.0f);
    z_wcycle.resize(size_t(B) * ir.macro_grid.M * D, 0.0f);
    w_mqkv_p = sp.HasSharedMacroQkv() ? TPtr(ir.blocks[0].W_qkv, use_int8) : TPtr(ir.W_mqkv, use_int8);
    w_mo_p   = sp.HasSharedMacroQkv() ? TPtr(ir.blocks[0].W_o,   use_int8) : TPtr(ir.W_mo,   use_int8);
    g_mqkv_p = sp.HasSharedMacroQkv() ? TPtr(ir.g_mqkv,          use_int8) : nullptr;
  }
  const int k_wcycle_mid = sp.K / 2;

  for (int k = 0; k < sp.K; ++k) {
    const auto& blk = ir.blocks[size_t(sp.BlockIdxForTick(k))];

    // Sublayer A: ElemScale (with optional per-tick scalar s_a[k]) -> DW5+PW + Bottleneck MHA -> SE -> Manifold Step
    const float* ga = TPtr(blk.g_a, use_int8);
    const float sa_k = sp.HasTickInputGain() ? s_a_all[k] : 1.0f;
    if (sa_k == 1.0f) {
      for (int m = 0; m < M; ++m) {
        const float* xm = x.data() + size_t(m) * D;
        float* um = u.data() + size_t(m) * D;
        for (int d = 0; d < D; ++d) um[d] = xm[d] * ga[d];
      }
    } else {
      for (int m = 0; m < M; ++m) {
        const float* xm = x.data() + size_t(m) * D;
        float* um = u.data() + size_t(m) * D;
        for (int d = 0; d < D; ++d) um[d] = xm[d] * (sa_k * ga[d]);
      }
    }

    const float* w_dw5 = sp.HasDw5Stencil() ? w_dw5_eff.data() : TPtr(blk.W_dw5, use_int8);
    for (int b = 0; b < B; ++b) {
      const float* xb = u.data() + size_t(b) * N * D;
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
    GemmNt(tmp_loc.data(), TPtr(blk.W_pw, use_int8), y_sp.data(), M, D, D);

    GemmNt(u.data(), TPtr(blk.W_qkv, use_int8), qkv.data(), M, 3 * Da, D);
    const float* e_rel  = sp.use_loxo_rel ? nullptr : TPtr(blk.E_rel,  use_int8);
    const float* loxo_a = sp.use_loxo_rel ? TPtr(blk.loxo_a, use_int8) : nullptr;
    const float* loxo_b = sp.use_loxo_rel ? TPtr(blk.loxo_b, use_int8) : nullptr;
    for (int b = 0; b < B; ++b) {
      const float* qkv_b = qkv.data() + size_t(b) * N * 3 * Da;
      float* ob = o_raw.data() + size_t(b) * N * Da;
      for (int h = 0; h < H; ++h) {
        const float* er_h = sp.use_loxo_rel ? nullptr : (e_rel + size_t(h) * g.rel_bins);
        const float ra = sp.use_loxo_rel ? loxo_a[h] : 0.0f;
        const float rb = sp.use_loxo_rel ? loxo_b[h] : 0.0f;
        for (int i = 0; i < N; ++i) {
          const float* qi = qkv_b + size_t(i) * 3 * Da + h * dh;
          float smax = -1e30f;
          for (int j = 0; j < N; ++j) {
            const float* kj = qkv_b + size_t(j) * 3 * Da + Da + h * dh;
            float sc = 0.0f;
            if (sp.use_loxo_rel) {
              sc = LoxoRelScoreFwd(qi, kj, dh, ir.dist_lut[size_t(i) * N + j], ra, rb);
            } else {
              float dot = 0.0f;
              for (int c = 0; c < dh; ++c) dot = std::fmaf(qi[c], kj[c], dot);
              sc = dot * inv_sdh + er_h[ir.rel_bin_lut[size_t(i) * N + j]];
            }
            scores[size_t(j)] = sc;
            if (sc > smax) smax = sc;
          }
          float esum = 0.0f;
          for (int j = 0; j < N; ++j) {
            const float e = std::exp(scores[size_t(j)] - smax);
            scores[size_t(j)] = e;
            esum += e;
          }
          const float inv_e = 1.0f / esum;
          float* oi = ob + size_t(i) * Da + h * dh;
          for (int c = 0; c < dh; ++c) oi[c] = 0.0f;
          for (int j = 0; j < N; ++j) {
            const float w = scores[size_t(j)] * inv_e;
            const float* vj = qkv_b + size_t(j) * 3 * Da + 2 * Da + h * dh;
            for (int c = 0; c < dh; ++c) oi[c] = std::fmaf(w, vj[c], oi[c]);
          }
        }
      }
    }
    GemmNt(o_raw.data(), TPtr(blk.W_o, use_int8), tmp_loc.data(), M, D, Da);
    for (size_t i = 0; i < size_t(M) * D; ++i) y_sp[i] += tmp_loc[i];

    // GlobalPool-SE
    const float* w_se1 = TPtr(blk.W_se1, use_int8);
    const float* b_se1 = TPtr(blk.b_se1, use_int8);
    const float* w_se2 = TPtr(blk.W_se2, use_int8);
    const float* b_se2 = TPtr(blk.b_se2, use_int8);
    for (int b = 0; b < B; ++b) {
      float* yb = y_sp.data() + size_t(b) * N * D;
      for (int d = 0; d < D; ++d) {
        float mu = 0.0f;
        for (int sq = 0; sq < N; ++sq) mu += yb[size_t(sq) * D + d];
        mu *= invN;
        float var = 0.0f;
        for (int sq = 0; sq < N; ++sq) {
          const float df = yb[size_t(sq) * D + d] - mu;
          var += df * df;
        }
        se_p[size_t(d)]     = mu;
        se_p[size_t(D + d)] = std::sqrt(var * invN + 1e-6f);
      }
      for (int r = 0; r < sp.se_r; ++r) {
        const float* wr = w_se1 + size_t(r) * 2 * D;
        float acc = b_se1[r];
        for (int j = 0; j < 2 * D; ++j) acc = std::fmaf(wr[j], se_p[size_t(j)], acc);
        se_h[size_t(r)] = Siluf(acc);
      }
      for (int j = 0; j < 2 * D; ++j) {
        const float* wj = w_se2 + size_t(j) * sp.se_r;
        float acc = b_se2[j];
        for (int r = 0; r < sp.se_r; ++r) acc = std::fmaf(wj[r], se_h[size_t(r)], acc);
        se_gb[size_t(j)] = acc;
      }
      for (int sq = 0; sq < N; ++sq) {
        float* ys = yb + size_t(sq) * D;
        for (int d = 0; d < D; ++d) {
          const float scale = 2.0f * Sigf(se_gb[size_t(d)]);
          ys[d] = std::fmaf(ys[d], scale, se_gb[size_t(D + d)]);
        }
      }
    }

    // Manifold Step (Sublayer A: Poincare B^3_{c_h} OR Pure S^2 Mobius Boost)
    const float* flq_ak = flq_a_all + size_t(k) * D;
    for (int m = 0; m < M; ++m) {
      float* sm = x.data() + size_t(m) * D;
      const float* ym = y_sp.data() + size_t(m) * D;
      for (int h = 0; h < hs; ++h) {
        const float* fh = flq_ak + h * 3;
        const float beff[3] = {fh[0] * ym[h*3 + 0], fh[1] * ym[h*3 + 1], fh[2] * ym[h*3 + 2]};
        float so[3];
        if (sp.UsesPoincareBall()) {
          PoincareH3Fwd(sm + h * 3, beff, c_h_vec[size_t(h)], so);
        } else {
          S2MobiusFwd(sm + h * 3, beff, so);
        }
        sm[h*3 + 0] = so[0]; sm[h*3 + 1] = so[1]; sm[h*3 + 2] = so[2];
      }
    }

    // Sublayer B: ElemScale (with optional s_m[k]) -> SwiGLU -> Floquet (+ Tether for Mobius) -> Manifold Step
    const float* gm_vec = TPtr(blk.g_m, use_int8);
    const float sm_k = sp.HasTickInputGain() ? s_m_all[k] : 1.0f;
    if (sm_k == 1.0f) {
      for (int m = 0; m < M; ++m) {
        const float* xm = x.data() + size_t(m) * D;
        float* um = u.data() + size_t(m) * D;
        for (int d = 0; d < D; ++d) um[d] = xm[d] * gm_vec[d];
      }
    } else {
      for (int m = 0; m < M; ++m) {
        const float* xm = x.data() + size_t(m) * D;
        float* um = u.data() + size_t(m) * D;
        for (int d = 0; d < D; ++d) um[d] = xm[d] * (sm_k * gm_vec[d]);
      }
    }
    GemmNt(u.data(), TPtr(blk.W_gu, use_int8), gu.data(), M, 2 * sp.d_ff, D);
    for (int m = 0; m < M; ++m) {
      const float* gm = gu.data() + size_t(m) * 2 * sp.d_ff;
      const float* um = gm + sp.d_ff;
      float* hm = h_act.data() + size_t(m) * sp.d_ff;
      for (int j = 0; j < sp.d_ff; ++j) hm[j] = Siluf(gm[j]) * um[j];
    }
    GemmNt(h_act.data(), TPtr(blk.W_dn, use_int8), m_out.data(), M, D, sp.d_ff);

    const float* flq_mk = flq_m_all + size_t(k) * D;
    for (int m = 0; m < M; ++m) {
      float* sm = x.data() + size_t(m) * D;
      const float* mm = m_out.data() + size_t(m) * D;
      if (sp.UsesPoincareBall()) {
        for (int h = 0; h < hs; ++h) {
          const float* fh = flq_mk + h * 3;
          const float bvec[3] = {fh[0] * mm[h*3 + 0], fh[1] * mm[h*3 + 1], fh[2] * mm[h*3 + 2]};
          float so[3];
          PoincareH3Fwd(sm + h * 3, bvec, c_h_vec[size_t(h)], so);
          sm[h*3 + 0] = so[0]; sm[h*3 + 1] = so[1]; sm[h*3 + 2] = so[2];
        }
      } else {
        const float* tm = t0_buf.data() + size_t(m) * D;
        for (int h = 0; h < hs; ++h) {
          const float* fh = flq_mk + h * 3;
          const float bvec[3] = {
              fh[0] * mm[h*3 + 0] + tm[h*3 + 0],
              fh[1] * mm[h*3 + 1] + tm[h*3 + 1],
              fh[2] * mm[h*3 + 2] + tm[h*3 + 2],
          };
          float so[3];
          S2MobiusFwd(sm + h * 3, bvec, so);
          sm[h*3 + 0] = so[0]; sm[h*3 + 1] = so[1]; sm[h*3 + 2] = so[2];
        }
      }
    }

    // W-Cycle Mid-Bridge after Micro Leg 1 (k == K/2 - 1): Restrict1 -> Macro Valley 1 -> Prolong1 Feedback
    if (sp.HasMacroWCycle() && k == k_wcycle_mid - 1) {
      const auto& mg = ir.macro_grid;
      const int Mm = mg.M;
      WCycleRestrictFwd(mg, x.data(), B, D, z_wcycle.data());
      for (int h = 0; h < hs; ++h) {
        const float c_mac = c_mac_vec[size_t(h)];
        for (int bm = 0; bm < B * Mm; ++bm) {
          PoincareH3StemFwd(z_wcycle.data() + size_t(bm) * D + h * 3, c_mac,
                            m_wcycle.data() + size_t(bm) * D + h * 3);
        }
      }
      const float* e_mac   = TPtr(ir.E_mac,   use_int8);
      const float* g_mac   = TPtr(ir.g_mac,   use_int8);
      const float* s_mac   = TPtr(ir.s_mac,   use_int8);
      const float* flq_mac = TPtr(ir.flq_mac, use_int8);
      const int km1 = sp.K_m / 2;
      for (int t = 0; t < km1; ++t) {
        WCycleMacroTickFwd(mg, m_wcycle.data(), w_mqkv_p, e_mac, w_mo_p, g_mac,
                           s_mac[t], flq_mac + size_t(t) * D, c_mac_vec.data(),
                           B, D, H, dh, m_wcycle.data(),
                           u_mac, y_mac, qkv_mac, o_mac, scores_mac, g_mqkv_p);
      }
      const float* flq_fb = TPtr(ir.flq_fb, use_int8);
      for (int h = 0; h < hs; ++h) {
        const float c_h = c_h_vec[size_t(h)];
        const float* fh = flq_fb + h * 3;
        for (int b = 0; b < B; ++b) {
          float* xb = x.data() + size_t(b) * N * D;
          const float* mb = m_wcycle.data() + size_t(b) * Mm * D;
          for (int n = 0; n < N; ++n) {
            const int reg = int(mg.reg_of[size_t(n)]);
            float* xn = xb + size_t(n) * D + h * 3;
            const float* mn = mb + size_t(reg) * D + h * 3;
            const float beff[3] = {fh[0] * mn[0], fh[1] * mn[1], fh[2] * mn[2]};
            float xo[3];
            PoincareH3Fwd(xn, beff, c_h, xo);
            xn[0] = xo[0]; xn[1] = xo[1]; xn[2] = xo[2];
          }
        }
      }
    }
  }

  // W-Cycle Open Front after Micro Leg 2: Restrict2 Drive -> Macro Valley 2
  if (sp.HasMacroWCycle()) {
    const auto& mg = ir.macro_grid;
    const int Mm = mg.M;
    WCycleRestrictFwd(mg, x.data(), B, D, z_wcycle.data());
    const float* flq_r2 = TPtr(ir.flq_r2, use_int8);
    for (int h = 0; h < hs; ++h) {
      const float c_mac = c_mac_vec[size_t(h)];
      const float* fh = flq_r2 + h * 3;
      for (int bm = 0; bm < B * Mm; ++bm) {
        float* mi = m_wcycle.data() + size_t(bm) * D + h * 3;
        const float* zi = z_wcycle.data() + size_t(bm) * D + h * 3;
        const float beff[3] = {fh[0] * zi[0], fh[1] * zi[1], fh[2] * zi[2]};
        float xo[3];
        PoincareH3Fwd(mi, beff, c_mac, xo);
        mi[0] = xo[0]; mi[1] = xo[1]; mi[2] = xo[2];
      }
    }
    const float* e_mac   = TPtr(ir.E_mac,   use_int8);
    const float* g_mac   = TPtr(ir.g_mac,   use_int8);
    const float* s_mac   = TPtr(ir.s_mac,   use_int8);
    const float* flq_mac = TPtr(ir.flq_mac, use_int8);
    const int km1 = sp.K_m / 2;
    for (int t = km1; t < sp.K_m; ++t) {
      WCycleMacroTickFwd(mg, m_wcycle.data(), w_mqkv_p, e_mac, w_mo_p, g_mac,
                         s_mac[t], flq_mac + size_t(t) * D, c_mac_vec.data(),
                         B, D, H, dh, m_wcycle.data(),
                         u_mac, y_mac, qkv_mac, o_mac, scores_mac, g_mqkv_p);
    }
  }

  // 3. Final Readout Prep -> S_cur[M, D], g_mean[B, D], g_std[B, D] (g_mac_mean for W-Cycle!)
  const float* g_fin = TPtr(ir.g_fin, use_int8);
  std::vector<float> S_cur(size_t(M) * D);
  std::vector<float> g_mean(size_t(B) * D), g_std(size_t(B) * D);
  if (sp.HasMacroWCycle()) {
    const auto& mg = ir.macro_grid;
    const int Mm = mg.M;
    const float invM = 1.0f / float(Mm);
    const float* g_fin_mac = TPtr(ir.g_fin_mac, use_int8);
    const float* g_pm      = TPtr(ir.g_pm,      use_int8);
    for (int b = 0; b < B; ++b) {
      const float* xb = x.data() + size_t(b) * N * D;
      const float* mb = m_wcycle.data() + size_t(b) * Mm * D;
      float* spb      = S_cur.data() + size_t(b) * N * D;
      float* gmb      = g_mean.data() + size_t(b) * D;
      float* gmmb     = g_std.data()  + size_t(b) * D;
      for (int d = 0; d < D; ++d) { gmb[d] = 0.0f; gmmb[d] = 0.0f; }
      for (int n = 0; n < N; ++n) {
        const int reg = int(mg.reg_of[size_t(n)]);
        const float* xn = xb + size_t(n) * D;
        const float* mn = mb + size_t(reg) * D;
        float* spn = spb + size_t(n) * D;
        for (int d = 0; d < D; ++d) {
          const float gx = g_fin[d] * xn[d];
          gmb[d] += gx;
          spn[d]  = std::fmaf(g_pm[d], mn[d], gx);
        }
      }
      for (int d = 0; d < D; ++d) gmb[d] *= invN;
      for (int m = 0; m < Mm; ++m) {
        const float* mm = mb + size_t(m) * D;
        for (int d = 0; d < D; ++d) gmmb[d] += g_fin_mac[d] * mm[d];
      }
      for (int d = 0; d < D; ++d) gmmb[d] *= invM;
    }
  } else {
    for (int m = 0; m < M; ++m) {
      const float* xm = x.data() + size_t(m) * D;
      float* om = S_cur.data() + size_t(m) * D;
      for (int d = 0; d < D; ++d) om[d] = xm[d] * g_fin[d];
    }

    // 4. Global Mean/Std + Shared Readout Heads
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
    const float* wvm = TPtr(ir.W_val_mean, use_int8);
    const float* wvs = TPtr(ir.W_val_std,  use_int8);
    const float* wvg = TPtr(ir.W_val_gap,  use_int8);
    const float  bv  = TPtr(ir.b_val,      use_int8)[0];
    const float* wmm = TPtr(ir.W_mar_mean, use_int8);
    const float* wms = TPtr(ir.W_mar_std,  use_int8);
    const float* wmg = TPtr(ir.W_mar_gap,  use_int8);
    const float  bm  = TPtr(ir.b_mar,      use_int8)[0];
    for (int b = 0; b < B; ++b) {
      const float* gm = g_mean.data() + size_t(b) * D;
      const float* gs = g_std.data()  + size_t(b) * D;
      const float* gp = gap.data()    + size_t(b) * C_in;
      if (out_val) {
        float vr = bv;
        for (int d = 0; d < D; ++d) vr += wvm[d] * gm[d] + wvs[d] * gs[d];
        for (int c = 0; c < C_in; ++c) vr += wvg[c] * gp[c];
        out_val[b] = std::tanh(vr);
      }
      if (out_mar) {
        float mr = bm;
        for (int d = 0; d < D; ++d) mr += wmm[d] * gm[d] + wms[d] * gs[d];
        for (int c = 0; c < C_in; ++c) mr += wmg[c] * gp[c];
        const float mt = std::tanh(mr);
        out_mar[b] = unscale_margin ? (mt * g.margin_scale) : mt;
      }
    }
  } else {
    const float* wwdl = TPtr(ir.W_wdl, use_int8);
    const float* bwdl = TPtr(ir.b_wdl, use_int8);
    const float* wvh  = (sp.val_head_mode == 2) ? TPtr(ir.W_vh, use_int8) : nullptr;
    const float* bvh  = (sp.val_head_mode == 2) ? TPtr(ir.b_vh, use_int8) : nullptr;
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
          hv[size_t(j)] = Siluf(acc);
        }
        for (int k = 0; k < 3; ++k) {
          const float* wk = wwdl + size_t(k) * sp.val_hid;
          float acc = bwdl[k];
          for (int j = 0; j < sp.val_hid; ++j) acc += wk[j] * hv[size_t(j)];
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
    const float* wpr   = TPtr(ir.W_promo, use_int8);
    const float* bpr   = TPtr(ir.b_promo, use_int8);
    const float* wpr_f = (sp.promo_mode == 1) ? TPtr(ir.W_promo_from, use_int8) : nullptr;
    const float* wpr_t = (sp.promo_mode == 1) ? TPtr(ir.W_promo_to,   use_int8) : nullptr;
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
          glob_p[size_t(pr)] = acc;
        }
        const float* sb = S_cur.data() + size_t(b) * N * D;
        float* pb = out_promo + size_t(b) * (2 * N * g.n_promo);
        for (int sq = 0; sq < N; ++sq) {
          const float* s = sb + size_t(sq) * D;
          for (int pr = 0; pr < g.n_promo; ++pr) {
            const float* wf = wpr_f + size_t(pr) * D;
            const float* wt = wpr_t + size_t(pr) * D;
            float pf = 0.0f, pt = glob_p[size_t(pr)];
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

  if (!out_logits) return;
  if (g.IsBilinear()) {
    const int rp = g.pol_rank;
    const float inv_sr = 1.0f / std::sqrt(float(rp));
    std::vector<float> qf(size_t(M) * rp), kt(size_t(M) * rp);
    std::vector<float> bf(static_cast<size_t>(M)), bt(static_cast<size_t>(M));
    GemmNt(S_cur.data(), TPtr(ir.W_from, use_int8), qf.data(), M, rp, D);
    GemmNt(S_cur.data(), TPtr(ir.W_to,   use_int8), kt.data(), M, rp, D);
    GemmNt(S_cur.data(), TPtr(ir.W_bf,   use_int8), bf.data(), M, 1,  D);
    GemmNt(S_cur.data(), TPtr(ir.W_bt,   use_int8), bt.data(), M, 1,  D);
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
    const float* wpol = TPtr(ir.W_pol, use_int8);
    const float* upol = TPtr(ir.U_pol, use_int8);
    const float* vpol = TPtr(ir.V_pol, use_int8);
    const float* vgap = TPtr(ir.V_gap, use_int8);
    const float  bpol = TPtr(ir.b_pol, use_int8)[0];
    const float* wpass     = g.HasPass() ? TPtr(ir.W_pass,     use_int8) : nullptr;
    const float* wpass_gap = g.HasPass() ? TPtr(ir.W_pass_gap, use_int8) : nullptr;
    const float  bpass     = g.HasPass() ? TPtr(ir.b_pass,     use_int8)[0] : 0.0f;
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
        ctx[size_t(r)] = c;
      }
      for (int sq = 0; sq < N; ++sq) {
        const float* s = sb + size_t(sq) * D;
        float val = bpol;
        for (int d = 0; d < D; ++d) val += wpol[d] * s[d];
        for (int r = 0; r < rp; ++r) {
          const float* up = upol + size_t(r) * D;
          float ud = 0.0f;
          for (int d = 0; d < D; ++d) ud += up[d] * s[d];
          val += ud * ctx[size_t(r)];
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

}  // namespace mobius_detail

// -----------------------------------------------------------------------------
// Canonical `.ctrl1` (`type 12: mobius_s2`) Binary Importer
// -----------------------------------------------------------------------------
inline MobiusModelIR LoadMobiusCtrl1(const std::string& path) {
  static constexpr char kMagic[8] = {'C', 'T', 'R', 'L', '1', 0, 0, 0};
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("LoadMobiusCtrl1: cannot open " + path);

  char mag[8]{};
  f.read(mag, 8);
  if (!f || std::memcmp(mag, kMagic, 8) != 0) {
    throw std::runtime_error("LoadMobiusCtrl1: bad CTRL1 magic in " + path);
  }
  uint32_t ver = 0u;
  f.read(reinterpret_cast<char*>(&ver), 4);
  if (!f || ver != 1u) {
    throw std::runtime_error("LoadMobiusCtrl1: unsupported CTRL1 version " + std::to_string(ver));
  }

  uint32_t ghdr[14]{};
  float mscale = 1.0f;
  uint32_t chdr[12]{};
  f.read(reinterpret_cast<char*>(ghdr), sizeof(ghdr));
  f.read(reinterpret_cast<char*>(&mscale), sizeof(float));
  f.read(reinterpret_cast<char*>(chdr), sizeof(chdr));
  if (!f) throw std::runtime_error("LoadMobiusCtrl1: truncated header in " + path);

  if (chdr[0] != kCtrlTypeMobiusS2 && chdr[0] != kCtrlTypePoincareH3 &&
      chdr[0] != kCtrlTypePoincareWCycle && chdr[0] != kCtrlTypePoincareWCycleL2) {
    throw std::runtime_error("LoadMobiusCtrl1: expected ctrl_type in {12, 13, 14, 15}, got " +
                             std::to_string(chdr[0]) + " in " + path);
  }

  MobiusModelIR ir;
  ir.ckpt_path = path;
  auto& sp = ir.spec;
  auto& g  = sp.game;

  g.game_id = ghdr[0];
  g.name = (g.game_id == kGameTTT)   ? "ttt"
         : (g.game_id == kGameHex9)  ? "hex9"
         : (g.game_id == kGameGo9)   ? "go9"
         : (g.game_id == kGameChess) ? "chess"
         : (g.game_id == kGameHex11) ? "hex11"
                                     : "unknown";
  g.R = int(ghdr[1]); g.C = int(ghdr[2]); g.N = g.R * g.C;
  g.Rm = int(ghdr[3]); g.Cm = int(ghdr[4]); g.Nm = g.Rm * g.Cm;
  g.C_in = int(ghdr[5]);
  g.sym_mode = int(ghdr[6]); g.macro_sym_mode = int(ghdr[7]);
  g.rel_bins = int(ghdr[8]); g.macro_rel_bins = int(ghdr[9]);
  g.policy_mode = ghdr[10]; g.pol_rank = int(ghdr[11]);
  g.n_actions = int(ghdr[12]); g.n_promo = int(ghdr[13]);
  g.margin_scale = mscale;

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
  g.promo_mode     = uint32_t(sp.promo_mode);
  const uint32_t flags = chdr[10];
  sp.stem_3x3      = (flags & kCtrl1FlagStem3x3) != 0u;
  sp.prequantized  = (flags & kCtrl1FlagPrequant) != 0u;
  sp.opt_used_mp2s = (flags & kCtrl1FlagOptMp2s) != 0u;
  sp.use_loxo_rel  = (flags & kCtrl1FlagLoxoRel2D) != 0u;
  sp.d_h_attn      = int((flags >> 8) & 0xFFu);
  if (sp.d_h_attn <= 0) sp.d_h_attn = sp.D / std::max(1, sp.H);
  const int file_params = int(chdr[11]);

  if (sp.stem_3x3 || sp.L != 1 || (sp.D % 3) != 0) {
    throw std::runtime_error("LoadMobiusCtrl1: invalid layout (L=" + std::to_string(sp.L) +
                             ", D=" + std::to_string(sp.D) + ")");
  }
  if (sp.HasMacroWCycle()) {
    if ((sp.K & 1) != 0 || sp.K < 2) {
      throw std::runtime_error("LoadMobiusCtrl1: poincare_wcycle requires even K >= 2");
    }
    const MobiusMacroGrid mg = BuildMobiusMacroGrid(g.R, g.C, g.sym_mode);
    sp.K_m              = kWCycleKm;
    sp.macro_M          = mg.M;
    sp.macro_bins       = mg.mac_bins;
    sp.macro_e_mac_int8 = mg.e_mac_is_int8;
  }
  if (sp.HasDw5Stencil()) {
    sp.dw5_st_k = MobiusDw5StencilK(g.game_id);
  }

  ir.raw_params.resize(static_cast<size_t>(file_params));
  f.read(reinterpret_cast<char*>(ir.raw_params.data()),
         static_cast<std::streamsize>(ir.raw_params.size() * sizeof(float)));
  if (!f) throw std::runtime_error("LoadMobiusCtrl1: truncated payload in " + path);

  const float* p = ir.raw_params.data();
  int cur = 0;
  auto take = [&](int sz) -> const float* {
    if (cur + sz > file_params) {
      throw std::runtime_error("LoadMobiusCtrl1: layout exceeds file_params in " + path);
    }
    const float* ptr = p + cur;
    cur += sz;
    return ptr;
  };

  const int D = sp.D, H = sp.H, Da = sp.AttnDim(), df = sp.d_ff, ser = sp.se_r;
  int n_scales = 0, n_fp16 = 0;
  size_t n_bytes = 0;
  auto acc_i8 = [&](const PackedTensor& t) {
    n_scales += t.NumScales();
    n_bytes  += t.Int8Bytes();
  };
  auto acc_f16 = [&](const PackedTensor& t) {
    n_fp16  += t.Size();
    n_bytes += size_t(t.Size()) * 2u;
  };

  // 1. Stem
  ir.W_in = PackedTensor::Pack("W_in", take(D * g.C_in), D, g.C_in, true);
  ir.b_in = mobius_detail::PackFp16("b_in", take(D), 1, D);
  acc_i8(ir.W_in); acc_f16(ir.b_in);

  // 2. Blocks
  ir.blocks.resize(static_cast<size_t>(sp.L));
  for (int l = 0; l < sp.L; ++l) {
    auto& blk = ir.blocks[size_t(l)];
    const std::string pfx = "b" + std::to_string(l) + "_";
    blk.g_a = mobius_detail::PackFp16(pfx + "g_a", take(D), 1, D);
    acc_f16(blk.g_a);
    if (sp.HasDw5Stencil()) {
      blk.W_st = PackedTensor::Pack(pfx + "W_st", take(D * sp.dw5_st_k), D, sp.dw5_st_k, true);
      acc_i8(blk.W_st);
    } else {
      blk.W_dw5 = PackedTensor::Pack(pfx + "W_dw5", take(D * 25), D, 25, true);
      acc_i8(blk.W_dw5);
    }
    blk.W_pw  = PackedTensor::Pack(pfx + "W_pw",  take(D * D),  D, D,  true);
    blk.W_qkv = PackedTensor::Pack(pfx + "W_qkv", take(3 * Da * D), 3 * Da, D, true);
    acc_i8(blk.W_pw); acc_i8(blk.W_qkv);
    if (sp.use_loxo_rel) {
      blk.loxo_a = mobius_detail::PackFp16(pfx + "loxo_a", take(H), 1, H);
      blk.loxo_b = mobius_detail::PackFp16(pfx + "loxo_b", take(H), 1, H);
      acc_f16(blk.loxo_a); acc_f16(blk.loxo_b);
    } else {
      blk.E_rel = PackedTensor::Pack(pfx + "E_rel", take(H * g.rel_bins), H, g.rel_bins, true);
      acc_i8(blk.E_rel);
    }
    blk.W_o   = PackedTensor::Pack(pfx + "W_o",   take(D * Da), D, Da, true);
    blk.W_se1 = PackedTensor::Pack(pfx + "W_se1", take(ser * 2 * D), ser, 2 * D, true);
    blk.b_se1 = mobius_detail::PackFp16(pfx + "b_se1", take(ser), 1, ser);
    blk.W_se2 = PackedTensor::Pack(pfx + "W_se2", take(2 * D * ser), 2 * D, ser, true);
    blk.b_se2 = mobius_detail::PackFp16(pfx + "b_se2", take(2 * D), 1, 2 * D);
    blk.g_m   = mobius_detail::PackFp16(pfx + "g_m",   take(D), 1, D);
    blk.W_gu  = PackedTensor::Pack(pfx + "W_gu",  take(2 * df * D), 2 * df, D, true);
    blk.W_dn  = PackedTensor::Pack(pfx + "W_dn",  take(D * df), D, df, true);
    acc_i8(blk.W_o); acc_i8(blk.W_se1); acc_f16(blk.b_se1); acc_i8(blk.W_se2); acc_f16(blk.b_se2);
    acc_f16(blk.g_m); acc_i8(blk.W_gu); acc_i8(blk.W_dn);
    if (sp.HasTether()) {
      blk.a_teth = mobius_detail::PackFp16(pfx + "a_teth", take(D), 1, D);
      blk.b_mix  = mobius_detail::PackFp16(pfx + "b_mix",  take(D), 1, D);
      acc_f16(blk.a_teth); acc_f16(blk.b_mix);
    }
  }

  // 3. Per-Tick Floquet Fields + Final Gain (+ PoincareH3 v2 curvature & per-tick scalar gains)
  ir.flq_a = mobius_detail::PackFp16("flq_a", take(sp.K * D), sp.K, D);
  ir.flq_m = mobius_detail::PackFp16("flq_m", take(sp.K * D), sp.K, D);
  ir.g_fin = mobius_detail::PackFp16("g_fin", take(D), 1, D);
  acc_f16(ir.flq_a); acc_f16(ir.flq_m); acc_f16(ir.g_fin);
  if (sp.HasCurvature()) {
    ir.kap = mobius_detail::PackFp16("kap", take(sp.HSpin()), 1, sp.HSpin());
    acc_f16(ir.kap);
  }
  if (sp.HasTickInputGain()) {
    ir.s_a = mobius_detail::PackFp16("s_a", take(sp.K), 1, sp.K);
    ir.s_m = mobius_detail::PackFp16("s_m", take(sp.K), 1, sp.K);
    acc_f16(ir.s_a); acc_f16(ir.s_m);
  }
  if (sp.HasMacroWCycle()) {
    if (sp.HasSharedMacroQkv()) {
      ir.g_mqkv = mobius_detail::PackFp16("g_mqkv", take(3 * Da), 1, 3 * Da);
      acc_f16(ir.g_mqkv);
    } else {
      ir.W_mqkv = PackedTensor::Pack("W_mqkv", take(3 * Da * D), 3 * Da, D, true);
      acc_i8(ir.W_mqkv);
    }
    if (sp.macro_e_mac_int8) {
      ir.E_mac = PackedTensor::Pack("E_mac", take(H * sp.macro_bins), H, sp.macro_bins, true);
      acc_i8(ir.E_mac);
    } else {
      ir.E_mac = mobius_detail::PackFp16("E_mac", take(H * sp.macro_bins), H, sp.macro_bins);
      acc_f16(ir.E_mac);
    }
    if (!sp.HasSharedMacroQkv()) {
      ir.W_mo = PackedTensor::Pack("W_mo", take(D * Da), D, Da, true);
      acc_i8(ir.W_mo);
    }
    ir.g_mac     = mobius_detail::PackFp16("g_mac",     take(D),            1, D);
    ir.s_mac     = mobius_detail::PackFp16("s_mac",     take(sp.K_m),       1, sp.K_m);
    ir.flq_mac   = mobius_detail::PackFp16("flq_mac",   take(sp.K_m * D),   sp.K_m, D);
    ir.kap_mac   = mobius_detail::PackFp16("kap_mac",   take(sp.HSpin()),   1, sp.HSpin());
    ir.flq_fb    = mobius_detail::PackFp16("flq_fb",    take(D),            1, D);
    ir.flq_r2    = mobius_detail::PackFp16("flq_r2",    take(D),            1, D);
    ir.g_fin_mac = mobius_detail::PackFp16("g_fin_mac", take(D),            1, D);
    ir.g_pm      = mobius_detail::PackFp16("g_pm",      take(D),            1, D);
    acc_f16(ir.g_mac); acc_f16(ir.s_mac); acc_f16(ir.flq_mac); acc_f16(ir.kap_mac);
    acc_f16(ir.flq_fb); acc_f16(ir.flq_r2); acc_f16(ir.g_fin_mac); acc_f16(ir.g_pm);
  }

  // 4. Readout Heads (exact match to ctrl_spec.h / spinor_ir.h!)
  if (g.IsBilinear()) {
    ir.W_from = PackedTensor::Pack("W_from", take(g.pol_rank * D), g.pol_rank, D, true);
    ir.W_to   = PackedTensor::Pack("W_to",   take(g.pol_rank * D), g.pol_rank, D, true);
    ir.W_bf   = PackedTensor::Pack("W_bf",   take(D), 1, D, false);
    ir.W_bt   = PackedTensor::Pack("W_bt",   take(D), 1, D, false);
    acc_i8(ir.W_from); acc_i8(ir.W_to); acc_i8(ir.W_bf); acc_i8(ir.W_bt);
  } else {
    ir.W_pol = PackedTensor::Pack("W_pol", take(D), 1, D, false);
    ir.U_pol = PackedTensor::Pack("U_pol", take(g.pol_rank * D), g.pol_rank, D, true);
    ir.V_pol = PackedTensor::Pack("V_pol", take(g.pol_rank * D), g.pol_rank, D, true);
    ir.V_gap = PackedTensor::Pack("V_gap", take(g.pol_rank * g.C_in), 1, g.pol_rank * g.C_in, false);
    ir.b_pol = PackedTensor::Pack("b_pol", take(1), 1, 1, false);
    acc_i8(ir.W_pol); acc_i8(ir.U_pol); acc_i8(ir.V_pol); acc_i8(ir.V_gap); acc_i8(ir.b_pol);
    if (g.HasPass()) {
      ir.W_pass     = PackedTensor::Pack("W_pass",     take(D), 1, D, false);
      ir.W_pass_gap = PackedTensor::Pack("W_pass_gap", take(g.C_in), 1, g.C_in, false);
      ir.b_pass     = PackedTensor::Pack("b_pass",     take(1), 1, 1, false);
      acc_i8(ir.W_pass); acc_i8(ir.W_pass_gap); acc_i8(ir.b_pass);
    }
  }

  const int feat_dim = sp.FeatDim();
  if (sp.val_head_mode == 1) {
    ir.W_wdl = PackedTensor::Pack("W_wdl", take(3 * feat_dim), 3, feat_dim, true);
    ir.b_wdl = PackedTensor::Pack("b_wdl", take(3), 1, 3, false);
    acc_i8(ir.W_wdl); acc_i8(ir.b_wdl);
  } else if (sp.val_head_mode == 2) {
    ir.W_vh  = PackedTensor::Pack("W_vh",  take(sp.val_hid * feat_dim), sp.val_hid, feat_dim, true);
    ir.b_vh  = PackedTensor::Pack("b_vh",  take(sp.val_hid), 1, sp.val_hid, false);
    ir.W_wdl = PackedTensor::Pack("W_wdl", take(3 * sp.val_hid), 3, sp.val_hid, true);
    ir.b_wdl = PackedTensor::Pack("b_wdl", take(3), 1, 3, false);
    acc_i8(ir.W_vh); acc_i8(ir.b_vh); acc_i8(ir.W_wdl); acc_i8(ir.b_wdl);
  } else {
    ir.W_val_mean = PackedTensor::Pack("W_val_mean", take(D), 1, D, false);
    ir.W_val_std  = PackedTensor::Pack("W_val_std",  take(D), 1, D, false);
    ir.W_val_gap  = PackedTensor::Pack("W_val_gap",  take(g.C_in), 1, g.C_in, false);
    ir.b_val      = PackedTensor::Pack("b_val",      take(1), 1, 1, false);
    ir.W_mar_mean = PackedTensor::Pack("W_mar_mean", take(D), 1, D, false);
    ir.W_mar_std  = PackedTensor::Pack("W_mar_std",  take(D), 1, D, false);
    ir.W_mar_gap  = PackedTensor::Pack("W_mar_gap",  take(g.C_in), 1, g.C_in, false);
    ir.b_mar      = PackedTensor::Pack("b_mar",      take(1), 1, 1, false);
    acc_i8(ir.W_val_mean); acc_i8(ir.W_val_std); acc_i8(ir.W_val_gap); acc_i8(ir.b_val);
    acc_i8(ir.W_mar_mean); acc_i8(ir.W_mar_std); acc_i8(ir.W_mar_gap); acc_i8(ir.b_mar);
  }

  if (g.n_promo > 0) {
    ir.W_promo = PackedTensor::Pack("W_promo", take(g.n_promo * feat_dim), g.n_promo, feat_dim, true);
    ir.b_promo = PackedTensor::Pack("b_promo", take(g.n_promo), 1, g.n_promo, false);
    acc_i8(ir.W_promo); acc_i8(ir.b_promo);
    if (sp.promo_mode == 1) {
      ir.W_promo_from = PackedTensor::Pack("W_promo_from", take(g.n_promo * D), g.n_promo, D, true);
      ir.W_promo_to   = PackedTensor::Pack("W_promo_to",   take(g.n_promo * D), g.n_promo, D, true);
      acc_i8(ir.W_promo_from); acc_i8(ir.W_promo_to);
    }
  }

  if (cur != file_params) {
    throw std::runtime_error("LoadMobiusCtrl1: consumed " + std::to_string(cur) +
                             " != file_params " + std::to_string(file_params) + " in " + path);
  }

  ir.total_params      = file_params;
  ir.total_int8_scales = n_scales;
  ir.total_fp16_params = n_fp16;
  ir.total_int8_bytes  = n_bytes;
  mobius_detail::RebuildLuts(ir);
  return ir;
}

// Zero-Shot Board Geometry Transfer (e.g. Hex 9x9 <-> Hex 11x11 for 2D Loxo-Rel models!)
inline void MobiusAdaptBoardGeometry(MobiusModelIR& ir, uint32_t new_game_id) {
  if (!ir.spec.use_loxo_rel) {
    throw std::runtime_error("MobiusAdaptBoardGeometry: requires use_loxo_rel == true");
  }
  SpinorGameSpec ng;
  ng.game_id = new_game_id;
  if (new_game_id == kGameHex9) {
    ng.name = "hex9"; ng.R = 9; ng.C = 9; ng.N = 81; ng.Rm = 3; ng.Cm = 3; ng.Nm = 9;
    ng.C_in = 3; ng.sym_mode = kSymHexC2; ng.macro_sym_mode = kSymHexC2;
    ng.rel_bins = 145; ng.policy_mode = kPolicyPerSite; ng.pol_rank = 8; ng.n_actions = 81;
  } else if (new_game_id == kGameHex11) {
    ng.name = "hex11"; ng.R = 11; ng.C = 11; ng.N = 121; ng.Rm = 3; ng.Cm = 3; ng.Nm = 9;
    ng.C_in = 3; ng.sym_mode = kSymHexC2; ng.macro_sym_mode = kSymHexC2;
    ng.rel_bins = 221; ng.policy_mode = kPolicyPerSite; ng.pol_rank = 8; ng.n_actions = 121;
  } else if (new_game_id == kGameGo9) {
    ng.name = "go9"; ng.R = 9; ng.C = 9; ng.N = 81; ng.Rm = 3; ng.Cm = 3; ng.Nm = 9;
    ng.C_in = 4; ng.sym_mode = kSymD4; ng.macro_sym_mode = kSymD4;
    ng.rel_bins = 45; ng.policy_mode = kPolicyPerSitePass; ng.pol_rank = 8; ng.n_actions = 82;
  } else {
    throw std::runtime_error("MobiusAdaptBoardGeometry: unsupported target game_id " + std::to_string(new_game_id));
  }
  const auto& og = ir.spec.game;
  if (ng.C_in != og.C_in || ng.policy_mode != og.policy_mode ||
      ng.pol_rank != og.pol_rank || ng.n_promo != og.n_promo) {
    throw std::runtime_error("MobiusAdaptBoardGeometry: incompatible head/C_in (" + og.name + " -> " + ng.name + ")");
  }
  ng.promo_mode   = og.promo_mode;
  ng.margin_scale = og.margin_scale;
  ir.spec.game = ng;
  mobius_detail::RebuildLuts(ir);
}

// Golden Reference Evaluators for MobiusModelIR (bit-exact to mg_ctrl::CtrlReferenceForward!)
inline void EvalMobiusReferenceFP32Float(const MobiusModelIR& ir, const float* planes_chw_f32, int B,
                                         float* out_logits, float* out_val,
                                         float* out_mar = nullptr, float* out_promo = nullptr,
                                         bool unscale_margin = false) {
  mobius_detail::EvalMobiusRefImpl(ir, planes_chw_f32, B, false, out_logits, out_val,
                                   out_mar, out_promo, unscale_margin);
}

inline void EvalMobiusReferenceINT8Float(const MobiusModelIR& ir, const float* planes_chw_f32, int B,
                                         float* out_logits, float* out_val,
                                         float* out_mar = nullptr, float* out_promo = nullptr,
                                         bool unscale_margin = false) {
  mobius_detail::EvalMobiusRefImpl(ir, planes_chw_f32, B, true, out_logits, out_val,
                                   out_mar, out_promo, unscale_margin);
}

inline void EvalMobiusReferenceFP32(const MobiusModelIR& ir, const uint8_t* planes_chw_u8, int B,
                                    float* out_logits, float* out_val,
                                    float* out_mar = nullptr, float* out_promo = nullptr,
                                    bool unscale_margin = false) {
  const size_t n = size_t(B) * size_t(ir.spec.game.C_in) * size_t(ir.spec.game.N);
  std::vector<float> f(n);
  for (size_t i = 0; i < n; ++i) f[i] = float(planes_chw_u8[i]);
  mobius_detail::EvalMobiusRefImpl(ir, f.data(), B, false, out_logits, out_val,
                                   out_mar, out_promo, unscale_margin);
}

inline void EvalMobiusReferenceINT8(const MobiusModelIR& ir, const uint8_t* planes_chw_u8, int B,
                                    float* out_logits, float* out_val,
                                    float* out_mar = nullptr, float* out_promo = nullptr,
                                    bool unscale_margin = false) {
  const size_t n = size_t(B) * size_t(ir.spec.game.C_in) * size_t(ir.spec.game.N);
  std::vector<float> f(n);
  for (size_t i = 0; i < n; ++i) f[i] = float(planes_chw_u8[i]);
  mobius_detail::EvalMobiusRefImpl(ir, f.data(), B, true, out_logits, out_val,
                                   out_mar, out_promo, unscale_margin);
}

class MobiusReferenceEvaluator final : public IEvaluator {
 public:
  explicit MobiusReferenceEvaluator(const MobiusModelIR& ir, bool use_int8 = true, int max_batch = 64)
      : ir_(ir), use_int8_(use_int8), spec_(ir.ToEvalSpec(max_batch)) {}

  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override {
    if (ir_.spec.IsPoincareWCycleL2()) return use_int8_ ? "WCycleL2Ref-INT8" : "WCycleL2Ref-FP32";
    if (ir_.spec.IsPoincareWCycle())   return use_int8_ ? "WCycleRef-INT8"   : "WCycleRef-FP32";
    if (ir_.spec.IsPoincareH3())       return use_int8_ ? "PoincareRef-INT8" : "PoincareRef-FP32";
    return use_int8_ ? "MobiusRef-INT8" : "MobiusRef-FP32";
  }

  void EvalBatch(const uint8_t* planes_u8, int B,
                 float* out_logits, float* out_val,
                 float* out_mar = nullptr, float* out_promo = nullptr) override {
    if (use_int8_) EvalMobiusReferenceINT8(ir_, planes_u8, B, out_logits, out_val, out_mar, out_promo);
    else           EvalMobiusReferenceFP32(ir_, planes_u8, B, out_logits, out_val, out_mar, out_promo);
  }

  void EvalBatchFloat(const float* planes_f32, int B,
                      float* out_logits, float* out_val,
                      float* out_mar = nullptr, float* out_promo = nullptr) override {
    if (use_int8_) EvalMobiusReferenceINT8Float(ir_, planes_f32, B, out_logits, out_val, out_mar, out_promo);
    else           EvalMobiusReferenceFP32Float(ir_, planes_f32, B, out_logits, out_val, out_mar, out_promo);
  }

 private:
  const MobiusModelIR& ir_;
  bool use_int8_ = true;
  EvalSpec spec_{};
};

}  // namespace spinor_turbo
