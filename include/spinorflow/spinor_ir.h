#pragma once

// =============================================================================
// Spinor Turbo :: Canonical `.mgv3` / `.mgv4` ExecutionGraphIR Loader, Packed
//                 Tensors (FP32 / FP16 / Per-Row INT8+FP16-scale), & Bit-Exact Oracles
//
//   Strictly read-only parser for ANY `.mgv3` or `.mgv4` (Wave 2) checkpoint.
//   Supports ALL bare-board geometries & topologies:
//     - TTT   (3x3,   C_in=3,  D4(6),        PER_SITE(9),       n_promo=0)
//     - Hex9  (9x9,   C_in=3,  HEX_C2(145),  PER_SITE(81),      n_promo=0)
//     - Go9   (9x9,   C_in=4,  D4(45),       PER_SITE_PASS(82), n_promo=0)
//     - Chess (8x8,   C_in=18, HFLIP(120),   BILINEAR(4096),    n_promo=4)
//     - Hex11 (11x11, C_in=3,  HEX_C2(221),  PER_SITE(121),     n_promo=0)
//   Supports arbitrary g frozen F0..F_{g-1} layers (legacy 3x3 d=1,2,4 AND Wave 2
//   5x5 d=1 + 3x3 d=3/4 + LR-FiLM + export-folded W_orth), optional candidate,
//   Factored Reality Tether (A_teth FP16 + opt U_s0@V_s0), LR-E_rel, G=2 Grouped
//   MLP + r_c cross-mixer, WDL Option 3A/3B readout, site-conditioned Chess promo,
//   and centered palindromic Kadanoff pooling for prime board sizes (Hex 11x11).
//
//   Host C++20 & nvcc-safe (zero SIMD/CUDA header dependencies).
// =============================================================================

#include "eval_interface.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace spinor_turbo {

constexpr float kSpinorUMaxS2 = 1.25f;

enum RelSymMode : int {
  kSymD4              = 0,  // Square D4: L*(L+1)/2 bins (3->6, 8->36, 9->45)
  kSymHexC2           = 1,  // Hex 180-deg C2: ((2L-1)^2 + 1)/2 bins (3->13, 9->145)
  kSymSignedRowAbsCol = 2,  // Chess H-sym: (2R-1)*C bins (4->28, 8->120)
};

// Exact relative position bin mapping (bit-identical to mg_v3::mg_rel_bin)
inline int SpinorRelBin(int sym_mode, int R, int C, int ri, int ci, int rj, int cj) noexcept {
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

inline int SpinorComputeRelBins(int sym_mode, int R, int C) noexcept {
  if (sym_mode == kSymD4) return R * (R + 1) / 2;
  if (sym_mode == kSymHexC2) return ((2 * R - 1) * (2 * C - 1) + 1) / 2;
  return (2 * R - 1) * C;
}

inline int SpinorKadanoffVMidTick(int K) noexcept { return K / 2; }

// -----------------------------------------------------------------------------
// Exact IEEE-754 Binary16 (FP16) Round-to-Nearest-Even (bit-exact to gen10_v3)
// -----------------------------------------------------------------------------
inline uint16_t FloatToFp16Bits(float x) noexcept {
  uint32_t f = 0;
  std::memcpy(&f, &x, sizeof(f));
  const uint32_t sign = (f >> 16) & 0x8000u;
  const uint32_t exp  = (f >> 23) & 0xFFu;
  const uint32_t mant = f & 0x7FFFFFu;

  if (exp == 0xFFu) {
    return (mant == 0) ? uint16_t(sign | 0x7BFFu) : uint16_t(sign | 0x7E00u);
  }
  int exp16 = int(exp) - 127 + 15;
  if (exp16 >= 31) return uint16_t(sign | 0x7BFFu);
  if (exp16 <= 0) {
    if (exp16 < -10) return uint16_t(sign);
    const uint32_t sig = mant | 0x800000u;
    const int shift = 14 - exp16;
    uint32_t h_mant = sig >> shift;
    const uint32_t rem_mask = (1u << shift) - 1u;
    const uint32_t rem = sig & rem_mask;
    const uint32_t half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h_mant & 1u))) ++h_mant;
    return uint16_t(sign | h_mant);
  }
  uint32_t h_mant = mant >> 13;
  const uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
    ++h_mant;
    if (h_mant == 0x400u) {
      h_mant = 0;
      ++exp16;
      if (exp16 >= 31) return uint16_t(sign | 0x7BFFu);
    }
  }
  return uint16_t(sign | (uint32_t(exp16) << 10) | h_mant);
}

inline float Fp16BitsToFloat(uint16_t h) noexcept {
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

inline float RoundToFp16(float x) noexcept { return Fp16BitsToFloat(FloatToFp16Bits(x)); }

// -----------------------------------------------------------------------------
// Pre-Packed Weight Tensor (FP32 + FP16 + Per-Row/Per-Span INT8+FP16-Scale)
// -----------------------------------------------------------------------------
struct PackedTensor {
  std::string name;
  int rows = 0;
  int cols = 0;
  bool per_row = false;              // true iff 2D matrix with rows > 1 && cols >= 4

  std::vector<float>    fp32;        // [rows * cols]
  std::vector<uint16_t> fp16;        // [rows * cols] IEEE-754 binary16 bits
  std::vector<int8_t>   int8;        // [rows * cols] symmetric [-127, 127]
  std::vector<uint16_t> scales_fp16; // [n_scales] IEEE-754 binary16 bits
  std::vector<float>    scales_f32;  // [n_scales] Fp16BitsToFloat(scales_fp16[i])
  std::vector<float>    dequant;     // [rows * cols] exact int8 * scale_f32 (matches mg_train_v3!)

  int Size() const noexcept { return rows * cols; }
  int NumScales() const noexcept { return int(scales_f32.size()); }
  size_t Int8Bytes() const noexcept { return int8.size() + scales_fp16.size() * 2u; }
  bool Empty() const noexcept { return fp32.empty(); }

  static PackedTensor Pack(const std::string& nm, const float* src, int r, int c, bool is_2d_mat) {
    PackedTensor t;
    t.name = nm;
    t.rows = r;
    t.cols = c;
    const int n = r * c;
    if (n <= 0 || !src) return t;
    t.per_row = is_2d_mat && (r > 1) && (c >= 4);
    t.fp32.assign(src, src + n);
    t.fp16.resize(static_cast<size_t>(n));
    t.int8.resize(static_cast<size_t>(n));
    t.dequant.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) t.fp16[size_t(i)] = FloatToFp16Bits(src[i]);

    auto quant_span = [&](const float* in_ptr, int8_t* q_out, float* dq_out, int len,
                          uint16_t& s16_out, float& s32_out) {
      float amax = 0.0f;
      for (int i = 0; i < len; ++i) amax = std::max(amax, std::fabs(in_ptr[i]));
      if (amax <= 1e-12f) {
        s16_out = 0u;
        s32_out = 0.0f;
        for (int i = 0; i < len; ++i) {
          q_out[i] = 0;
          dq_out[i] = 0.0f;
        }
        return;
      }
      uint16_t s16 = FloatToFp16Bits(amax / 127.0f);
      float s32 = Fp16BitsToFloat(s16);
      if (s32 <= 0.0f) {
        s16 = 0x0001u;
        s32 = Fp16BitsToFloat(s16);
      }
      s16_out = s16;
      s32_out = s32;
      const float inv_s = 1.0f / s32;
      for (int i = 0; i < len; ++i) {
        const float qf = std::round(std::clamp(in_ptr[i] * inv_s, -127.0f, 127.0f));
        q_out[i] = static_cast<int8_t>(int(qf));
        dq_out[i] = qf * s32;
      }
    };

    if (t.per_row) {
      t.scales_fp16.resize(static_cast<size_t>(r));
      t.scales_f32.resize(static_cast<size_t>(r));
      for (int row = 0; row < r; ++row) {
        quant_span(src + size_t(row) * c,
                   t.int8.data() + size_t(row) * c,
                   t.dequant.data() + size_t(row) * c,
                   c, t.scales_fp16[size_t(row)], t.scales_f32[size_t(row)]);
      }
    } else {
      t.scales_fp16.resize(1);
      t.scales_f32.resize(1);
      quant_span(src, t.int8.data(), t.dequant.data(), n, t.scales_fp16[0], t.scales_f32[0]);
    }
    return t;
  }
};

// -----------------------------------------------------------------------------
// Exact Geometry, Synth Layer, and Warm Spinor Specifications (matching MGV3)
// -----------------------------------------------------------------------------
struct SpinorGameSpec {
  uint32_t game_id = kGameTTT;
  std::string name = "ttt";
  int R = 3, C = 3, N = 9;
  int Rm = 1, Cm = 1, Nm = 1;
  int C_in = 3;
  int sym_mode = kSymD4;
  int macro_sym_mode = kSymD4;
  int rel_bins = 6;
  int macro_rel_bins = 0;
  uint32_t policy_mode = kPolicyPerSite;
  int pol_rank = 8;
  int n_actions = 9;
  int n_promo = 0;
  uint32_t promo_mode = 0u;  // 0=legacy global, 1=site-conditioned (from,to)
  float margin_scale = 1.0f;

  int HasPass() const noexcept { return (policy_mode == kPolicyPerSitePass) ? 1 : 0; }
  bool IsBilinear() const noexcept { return policy_mode == kPolicyBilinear; }
  int PromoFloats() const noexcept {
    return (promo_mode == 1u && n_promo > 0) ? (2 * N * n_promo) : n_promo;
  }

  EvalSpec ToEvalSpec(int max_batch = 64) const noexcept {
    EvalSpec s;
    s.game_id     = game_id;
    s.policy_mode = policy_mode;
    s.R           = R;
    s.C           = C;
    s.N           = N;
    s.C_in        = C_in;
    s.n_actions   = n_actions;
    s.n_promo     = n_promo;
    s.promo_mode  = promo_mode;
    s.pol_rank    = pol_rank;
    s.max_batch   = max_batch;
    return s;
  }
};

struct SpinorSynthLayerSpec {
  int c_in = 3;
  int c_mid = 24;
  int c_out = 28;
  int c_gap = 3;
  int f0_type = 0;      // 0=legacy 3x3(d=1,2,4), 1=5x5(d=1)+3x3(d=d_far)
  int d_far = 3;        // dilation of far 3x3 branch when f0_type==1 (3 for R<=9, 4 for R>=11)
  int r_gap = 0;        // 0=direct FiLM, >0=shared W_film_in[r_gap,c_gap] -> W_fg/W_fb[C_conv,r_gap]
  int equiv_fold = 1;   // metadata from .mgv4 lflags bits 4..7 (weights stored expanded)
  bool is_frozen = true;
  bool has_worth = true;  // .mgv3: is_frozen; .mgv4: lflags bit 0 (0=export-folded W_orth!)

  int off_wmix = 0, off_bmix = 0;
  int off_wdw = -1, off_wdw5 = -1, off_wdw3 = -1;
  int off_wfilm_in = -1, off_wfg = 0, off_wfb = 0;
  int off_wva = 0, off_bva = 0, off_wvg = 0, off_bvg = 0;
  int off_worth = -1;
  int total_params = 0;

  int ConvChannels() const noexcept { return (f0_type == 1) ? (2 * c_mid) : (3 * c_mid); }
  int EffGapDim() const noexcept { return (r_gap > 0) ? r_gap : c_gap; }

  void BuildLayout() noexcept {
    int cur = 0;
    auto add = [&](int sz) { int o = cur; cur += sz; return o; };
    const int C_conv = ConvChannels();
    const int eff_gap = EffGapDim();
    off_wmix = add(c_mid * c_in);
    off_bmix = add(c_mid);
    if (f0_type == 1) {
      off_wdw  = -1;
      off_wdw5 = add(c_mid * 25);
      off_wdw3 = add(c_mid * 9);
    } else {
      off_wdw  = add(C_conv * 9);
      off_wdw5 = -1;
      off_wdw3 = -1;
    }
    off_wfilm_in = (r_gap > 0) ? add(r_gap * c_gap) : -1;
    off_wfg  = add(C_conv * eff_gap);
    off_wfb  = add(C_conv * eff_gap);
    off_wva  = add(c_out * C_conv);
    off_bva  = add(c_out);
    off_wvg  = add(c_out * C_conv);
    off_bvg  = add(c_out);
    off_worth = has_worth ? add(c_out * c_out) : -1;
    total_params = cur;
  }
};

struct SpinorSynthLayerIR {
  SpinorSynthLayerSpec spec;
  std::vector<float> raw_params;  // exact flat float buffer from .mgv3/.mgv4

  PackedTensor W_mix;      // [c_mid, c_in]
  PackedTensor b_mix;      // [1, c_mid]
  PackedTensor W_dw;       // [3*c_mid, 9] (f0_type==0)
  PackedTensor W_dw5;      // [c_mid, 25]  (f0_type==1)
  PackedTensor W_dw3;      // [c_mid, 9]   (f0_type==1)
  PackedTensor W_film_in;  // [r_gap, c_gap] (r_gap>0)
  PackedTensor W_fg;       // [C_conv, eff_gap]
  PackedTensor W_fb;       // [C_conv, eff_gap]
  PackedTensor W_va;       // [c_out, C_conv]
  PackedTensor b_va;       // [1, c_out]
  PackedTensor W_vg;       // [c_out, C_conv]
  PackedTensor b_vg;       // [1, c_out]
  PackedTensor W_orth;     // [c_out, c_out] (empty if !has_worth)

  size_t Int8Bytes() const noexcept {
    return W_mix.Int8Bytes() + b_mix.Int8Bytes() + W_dw.Int8Bytes() +
           W_dw5.Int8Bytes() + W_dw3.Int8Bytes() + W_film_in.Int8Bytes() +
           W_fg.Int8Bytes() + W_fb.Int8Bytes() + W_va.Int8Bytes() +
           b_va.Int8Bytes() + W_vg.Int8Bytes() + b_vg.Int8Bytes() +
           W_orth.Int8Bytes();
  }
  int NumScales() const noexcept {
    return W_mix.NumScales() + b_mix.NumScales() + W_dw.NumScales() +
           W_dw5.NumScales() + W_dw3.NumScales() + W_film_in.NumScales() +
           W_fg.NumScales() + W_fb.NumScales() + W_va.NumScales() +
           b_va.NumScales() + W_vg.NumScales() + b_vg.NumScales() +
           W_orth.NumScales();
  }
};

struct SpinorWarmSpec {
  SpinorGameSpec game;
  int H = 8, D = 24, d_hid = 32, K = 4, Km = 2;
  int k_halves = 0;
  bool has_macro = true;
  bool vcycle = true;
  bool is_swa = false;
  bool pool_centered_sym = false;  // .mgv4 flags bit 8 (exact C2/D4 palindromic pooling)
  int tether_mode = 0;             // 0=dense W_up_s0, 1=Factored A_teth FP16 + opt U_s0@V_s0
  int tether_rank = 0;             // r0 (0 for Blueprint B, 8..16 for A-Hybrid)
  int mlp_groups = 1;              // G=1 dense or G=2 grouped (H & d_hid even)
  int mlp_cross_rank = 0;          // r_c (0 none, 16/24 cross-mixer)
  int erel_rank = 0;               // r_rel (0 dense E_rel, 6..8 U_erel@V_erel)
  int val_head_mode = 0;           // 0=legacy tanh val+mar, 1=Opt3A 3-WDL, 2=Opt3B SiLU(h_v)->3-WDL
  int val_hid = 0;                 // h_v (0 for modes 0/1, 8/16 for mode 2)
  int promo_mode = 0;              // 0=legacy global, 1=site-conditioned (from,to)
  std::vector<int> sock_dims;

  int off_win_base = 0, off_bin = 0;
  std::vector<int> off_wsock;

  int off_mqk_abw = 0, off_mqk_ang = 0, off_vscale = 0, off_rv = 0;
  int off_erel = -1, off_u_erel = -1, off_v_erel = -1;
  int off_beta = 0, off_omega = 0, off_gamma = 0;

  int off_wup = -1, off_wup_cur = -1, off_wup_s0 = -1;
  int off_a_teth = -1, off_u_s0 = -1, off_v_s0 = -1;
  int off_bup = 0, off_wdn = 0, off_bdn = 0;
  int off_vc = -1, off_bc = -1, off_uc = -1;
  int off_om_mix = 0, off_gam_mix = 0;

  int off_mac_mqk_abw = -1, off_mac_mqk_ang = -1, off_mac_vscale = -1;
  int off_mac_rv = -1, off_mac_erel = -1;
  int off_mac_beta = -1, off_mac_omega = -1, off_mac_gamma = -1;
  int off_mac_om_prol = -1, off_mac_gam_prol = -1;

  int off_readout_start = 0;
  int off_wpol = -1, off_upol = -1, off_vpol = -1, off_vgap = -1, off_bpol = -1;
  int off_wpass = -1, off_wpass_gap = -1, off_bpass = -1;
  int off_wfrom = -1, off_wto = -1, off_wbf = -1, off_wbt = -1;

  int off_wval = -1, off_bval = -1, off_wmar = -1, off_bmar = -1;
  int off_wvh = -1, off_bvh = -1, off_wwdl = -1, off_bwdl = -1;
  int off_wpromo = -1, off_bpromo = -1;
  int off_wpromo_from = -1, off_wpromo_to = -1;
  int total_params = 0;

  bool UseVCycle() const noexcept { return has_macro && vcycle && Km >= 2 && K >= 2; }
  float Dt() const noexcept { return 1.0f / float(1 << k_halves); }

  void BuildLayout() {
    D = 3 * H;
    const int G = std::max(1, mlp_groups);
    const int D_g = D / G;
    const int d_g = d_hid / G;
    int cur = 0;
    auto add = [&](int sz) { int o = cur; cur += sz; return o; };

    off_win_base = add(D * game.C_in);
    off_bin      = add(D);
    off_wsock.clear();
    for (int cd : sock_dims) off_wsock.push_back(add(D * cd));

    off_mqk_abw = add(H * 5);
    off_mqk_ang = add(H * 2);
    off_vscale  = add(H);
    off_rv      = add(H * 3);
    if (erel_rank > 0) {
      off_u_erel = add(H * erel_rank);
      off_v_erel = add(erel_rank * game.rel_bins);
      off_erel   = -1;
    } else {
      off_erel   = add(H * game.rel_bins);
      off_u_erel = -1;
      off_v_erel = -1;
    }
    off_beta    = add(H);
    off_omega   = add(H);
    off_gamma   = add(H);

    off_wup = off_wup_cur = off_wup_s0 = off_a_teth = off_u_s0 = off_v_s0 = -1;
    if (tether_mode == 0 && G == 1) {
      off_wup = add(d_hid * 2 * D);
    } else {
      off_wup_cur = add(G * d_g * D_g);
      if (tether_mode == 1) {
        off_a_teth = add(H * 9);
        if (tether_rank > 0) {
          off_u_s0 = add(d_hid * tether_rank);
          off_v_s0 = add(tether_rank * D);
        }
      } else {
        off_wup_s0 = add(G * d_g * D_g);
      }
    }
    off_bup = add(d_hid);
    off_wdn = add(G * D_g * d_g);
    off_bdn = add(D);
    if (mlp_cross_rank > 0) {
      off_vc = add(mlp_cross_rank * D);
      off_bc = add(mlp_cross_rank);
      off_uc = add(D * mlp_cross_rank);
    } else {
      off_vc = off_bc = off_uc = -1;
    }
    off_om_mix  = add(H);
    off_gam_mix = add(H);

    if (has_macro && game.macro_rel_bins > 0) {
      off_mac_mqk_abw  = add(H * 5);
      off_mac_mqk_ang  = add(H * 2);
      off_mac_vscale   = add(H);
      off_mac_rv       = add(H * 3);
      off_mac_erel     = add(H * game.macro_rel_bins);
      off_mac_beta     = add(H);
      off_mac_omega    = add(H);
      off_mac_gamma    = add(H);
      off_mac_om_prol  = add(H);
      off_mac_gam_prol = add(H);
    } else {
      has_macro = false;
      Km = 0;
      off_mac_mqk_abw = off_mac_mqk_ang = off_mac_vscale = -1;
      off_mac_rv = off_mac_erel = -1;
      off_mac_beta = off_mac_omega = off_mac_gamma = -1;
      off_mac_om_prol = off_mac_gam_prol = -1;
    }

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

    const int feat_dim = 2 * D + game.C_in;
    off_wval = off_bval = off_wmar = off_bmar = -1;
    off_wvh = off_bvh = off_wwdl = off_bwdl = -1;
    if (val_head_mode == 1) {
      off_wwdl = add(3 * feat_dim);
      off_bwdl = add(3);
    } else if (val_head_mode == 2) {
      off_wvh  = add(val_hid * feat_dim);
      off_bvh  = add(val_hid);
      off_wwdl = add(3 * val_hid);
      off_bwdl = add(3);
    } else {
      off_wval = add(feat_dim);
      off_bval = add(1);
      off_wmar = add(feat_dim);
      off_bmar = add(1);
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
};

// Precomputed per-head operators (eliminates sin/cos/exp/log1p/rot3 at runtime!)
struct SpinorHeadPrecomp {
  std::vector<float> M_qk;    // [H * 9] Cartan SO(3) 3x3 matrix
  std::vector<float> Q_mat;   // [H * 9] beta[h] * M_qk[h]^T -> q = Q_mat[h] * s
  std::vector<float> V_mat;   // [H * 9] v_scale[h] * R_V(r_V[h]) -> v = V_mat[h] * s
  std::vector<float> beta;    // [H] softplus(beta_raw)
  std::vector<float> c_om;    // [H] softplus(omega_raw)
  std::vector<float> gam;     // [H] 0.8 * sigmoid(gamma_raw)
  std::vector<float> c_om2;   // [H] softplus(om_mix or mac_om_prol)
  std::vector<float> gam2;    // [H] 0.8 * sigmoid(gam_mix or mac_gam_prol)
};

struct SpinorWarmIR {
  SpinorWarmSpec spec;
  std::vector<float> raw_params;  // exact flat float buffer from .mgv3

  // Input + frozen/cand sockets
  PackedTensor W_in;                 // [D, C_in]
  PackedTensor b_in;                 // [1, D]
  std::vector<PackedTensor> W_sock;  // each [D, sock_dims[k]]

  // Fine S^2 Spinor Attention
  PackedTensor mqk_abw;   // [H, 5]
  PackedTensor mqk_ang;   // [1, H*2]
  PackedTensor v_scale;   // [1, H]
  PackedTensor r_V;       // [H, 3]
  PackedTensor E_rel;     // [H, rel_bins] (dense OR materialized U_erel @ V_erel!)
  PackedTensor U_erel;    // [H, erel_rank] (if erel_rank > 0)
  PackedTensor V_erel;    // [erel_rank, rel_bins] (if erel_rank > 0)
  PackedTensor beta;      // [1, H]
  PackedTensor omega;     // [1, H]
  PackedTensor gamma;     // [1, H]

  // Reaction MLP (Legacy Split-W_up OR Wave 2 Factored Tether / G=2 Grouped + r_c Cross-Mixer)
  PackedTensor W_up;      // [d_hid, 2*D] (legacy tether_mode==0 && G==1)
  PackedTensor W_up_cur;  // [d_hid, D_g] (grouped/factored)
  PackedTensor W_up_s0;   // [d_hid, D_g] (tether_mode==0 && G>1)
  PackedTensor A_teth;    // [H, 9] (IEEE FP16 per-head 3x3 tether, tether_mode==1)
  PackedTensor U_s0;      // [d_hid, r0] (tether_mode==1 && r0>0)
  PackedTensor V_s0;      // [r0, D]     (tether_mode==1 && r0>0)
  PackedTensor b_up;      // [1, d_hid]
  PackedTensor W_dn;      // [D, d_g]    (G=1 -> [D, d_hid], G=2 -> [2*D_g, d_g])
  PackedTensor b_dn;      // [1, D]
  PackedTensor V_c;       // [r_c, D]    (mlp_cross_rank > 0)
  PackedTensor b_c;       // [1, r_c]    (mlp_cross_rank > 0)
  PackedTensor U_c;       // [D, r_c]    (mlp_cross_rank > 0)
  PackedTensor om_mix;    // [1, H]
  PackedTensor gam_mix;   // [1, H]

  // Optional Kadanoff Coarse Macro S^2 Spinor
  PackedTensor mac_mqk_abw;   // [H, 5]
  PackedTensor mac_mqk_ang;   // [1, H*2]
  PackedTensor mac_v_scale;   // [1, H]
  PackedTensor mac_r_V;       // [H, 3]
  PackedTensor mac_E_rel;     // [H, macro_rel_bins]
  PackedTensor mac_beta;      // [1, H]
  PackedTensor mac_omega;     // [1, H]
  PackedTensor mac_gamma;     // [1, H]
  PackedTensor mac_om_prol;   // [1, H]
  PackedTensor mac_gam_prol;  // [1, H]

  // Policy Readout (PerSite / PerSitePass OR Bilinear Chess)
  PackedTensor W_pol;       // [1, D]
  PackedTensor U_pol;       // [pol_rank, D]
  PackedTensor V_pol;       // [pol_rank, D]
  PackedTensor V_gap;       // [1, pol_rank * C_in]
  PackedTensor b_pol;       // [1, 1]
  PackedTensor W_pass;      // [1, D]
  PackedTensor W_pass_gap;  // [1, C_in]
  PackedTensor b_pass;      // [1, 1]
  PackedTensor W_from;      // [pol_rank, D]
  PackedTensor W_to;        // [pol_rank, D]
  PackedTensor W_bf;        // [1, D]
  PackedTensor W_bt;        // [1, D]

  // Shared Value, Margin (legacy mode 0), OR Wave 2 WDL Opt 3A/3B (mode 1/2), & Promo
  PackedTensor W_val_mean, W_val_std, W_val_gap, b_val;
  PackedTensor W_mar_mean, W_mar_std, W_mar_gap, b_mar;
  PackedTensor W_vh;        // [h_v, feat_dim] (val_head_mode==2)
  PackedTensor b_vh;        // [1, h_v]        (val_head_mode==2)
  PackedTensor W_wdl;       // [3, feat_dim or h_v] (val_head_mode>=1)
  PackedTensor b_wdl;       // [1, 3]               (val_head_mode>=1)
  PackedTensor W_promo;     // [n_promo, 2*D + C_in]
  PackedTensor b_promo;     // [1, n_promo]
  PackedTensor W_promo_from;// [n_promo, D] (promo_mode==1)
  PackedTensor W_promo_to;  // [n_promo, D] (promo_mode==1)

  // Precomputed per-head operators for FP32, legacy INT8, & Spec-02 FP16-ODE INT8
  SpinorHeadPrecomp fine_fp32, fine_int8, fine_int8_fp16ode;
  SpinorHeadPrecomp macro_fp32, macro_int8, macro_int8_fp16ode;
};

// -----------------------------------------------------------------------------
// Top-Level Canonical SpinorModelIR
// -----------------------------------------------------------------------------
struct SpinorModelIR {
  std::string ckpt_path;
  uint32_t format_version = 3u;  // 3=.mgv3, 4=.mgv4
  SpinorGameSpec game;
  std::vector<SpinorSynthLayerIR> frozen;
  bool has_cand = false;
  SpinorSynthLayerIR cand;
  std::vector<float> cand_aux_params;
  SpinorWarmIR warm;

  // Precomputed relative-position LUTs: [N * N] and [Nm * Nm]
  std::vector<uint16_t> rel_bin_lut;
  std::vector<uint16_t> macro_rel_bin_lut;

  int total_params = 0;
  int total_int8_scales = 0;
  size_t total_int8_bytes = 0;

  int FrozenOutChannels() const noexcept {
    int c = game.C_in;
    for (const auto& f : frozen) c += f.spec.c_out;
    return c;
  }

  EvalSpec ToEvalSpec(int max_batch = 64) const noexcept { return game.ToEvalSpec(max_batch); }
};

// -----------------------------------------------------------------------------
// Scalar Math Helpers (bit-exact to mg_kernels.cuh)
// -----------------------------------------------------------------------------
namespace ir_detail {

inline float Sigf(float x) noexcept { return 1.0f / (1.0f + std::exp(-x)); }
inline float Spf(float x) noexcept { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }

inline void Rot3Fwd(const float v[3], const float s[3], float y[3]) noexcept {
  const float rr = std::fmaf(v[0], v[0], std::fmaf(v[1], v[1], v[2] * v[2]));
  const float d2 = 2.0f / (1.0f + rr);
  const float a0 = std::fmaf(v[1], s[2], -(v[2] * s[1]));
  const float a1 = std::fmaf(v[2], s[0], -(v[0] * s[2]));
  const float a2 = std::fmaf(v[0], s[1], -(v[1] * s[0]));
  const float b0 = std::fmaf(v[1], a2, -(v[2] * a1));
  const float b1 = std::fmaf(v[2], a0, -(v[0] * a2));
  const float b2 = std::fmaf(v[0], a1, -(v[1] * a0));
  y[0] = std::fmaf(d2, a0 + b0, s[0]);
  y[1] = std::fmaf(d2, a1 + b1, s[1]);
  y[2] = std::fmaf(d2, a2 + b2, s[2]);
}

inline void S2LlgFwd(const float s_in[3], const float B[3],
                     float c_om, float gam, float s_out[3], int k_halves = 0) noexcept {
  constexpr float kInvU2 = 1.0f / (kSpinorUMaxS2 * kSpinorUMaxS2);
  const float b2 = std::fmaf(B[0], B[0], std::fmaf(B[1], B[1], B[2] * B[2]));
  const float c_om2_invU2 = c_om * c_om * kInvU2;
  const float t = 1.0f / std::sqrt(std::fmaf(c_om2_invU2, b2, 1.0f));
  float alpha = c_om * t;
  const float beta = 1.0f / std::sqrt(1.0f + b2);
  float sig = (0.5f * gam) * beta;

  if (k_halves > 0) {
    const int kh = (k_halves > 4) ? 4 : k_halves;
    for (int k = 0; k < kh; ++k) {
      const float r2 = (alpha * alpha) * b2;
      alpha = alpha / (1.0f + std::sqrt(1.0f + r2));
      const float p2_k = (sig * sig) * b2;
      const float rad = std::max(1e-20f, std::fmaf(-0.25f, p2_k, 1.0f));
      sig = sig / (1.0f + std::sqrt(rad));
    }
  }

  const float r[3] = {alpha * B[0], alpha * B[1], alpha * B[2]};
  float sr[3];
  Rot3Fwd(r, s_in, sr);

  const float px = sig * B[0], py = sig * B[1], pz = sig * B[2];
  const float p2 = std::fmaf(px, px, std::fmaf(py, py, pz * pz));
  const float p0 = std::fmaf(0.25f, p2, 1.0f);
  const float ps = std::fmaf(px, sr[0], std::fmaf(py, sr[1], pz * sr[2]));
  const float p02 = p0 * p0;
  const float c1 = p02 - p2;
  const float c2 = 2.0f * (ps + p0);
  const float inv_den = 1.0f / std::fmaf(2.0f * p0, ps, p02 + p2);
  s_out[0] = std::fmaf(c1, sr[0], c2 * px) * inv_den;
  s_out[1] = std::fmaf(c1, sr[1], c2 * py) * inv_den;
  s_out[2] = std::fmaf(c1, sr[2], c2 * pz) * inv_den;
}

inline SpinorHeadPrecomp BuildHeadPrecomp(int H, const float* abw, const float* ang,
                                          const float* vsc, const float* rv,
                                          const float* beta_r, const float* om_r, const float* gam_r,
                                          const float* om2_r, const float* gam2_r) {
  SpinorHeadPrecomp pc;
  pc.M_qk.resize(size_t(H) * 9u);
  pc.Q_mat.resize(size_t(H) * 9u);
  pc.V_mat.resize(size_t(H) * 9u);
  pc.beta.resize(size_t(H));
  pc.c_om.resize(size_t(H));
  pc.gam.resize(size_t(H));
  pc.c_om2.resize(size_t(H));
  pc.gam2.resize(size_t(H));

  auto sp_d  = [](double x) { return (x > 20.0) ? x : std::log1p(std::exp(x)); };
  auto sig_d = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };

  for (int h = 0; h < H; ++h) {
    const double a  = abw[h*5 + 0], b = abw[h*5 + 1];
    const double wx = abw[h*5 + 2], wy = abw[h*5 + 3], wz = abw[h*5 + 4];
    const double th = ang[h*2 + 0], ph = ang[h*2 + 1];
    const double sth = std::sin(th), cth = std::cos(th);
    const double sph = std::sin(ph), cph = std::cos(ph);
    const double u0 = sth * cph, u1 = sth * sph, u2 = cth;

    const double md[9] = {
      a + b*u0*u0,      b*u0*u1 - wz,     b*u0*u2 + wy,
      b*u1*u0 + wz,     a + b*u1*u1,      b*u1*u2 - wx,
      b*u2*u0 - wy,     b*u2*u1 + wx,     a + b*u2*u2
    };
    float* m = pc.M_qk.data() + size_t(h) * 9u;
    for (int i = 0; i < 9; ++i) m[i] = float(md[i]);

    const double bt = sp_d(beta_r[h]);
    pc.beta[size_t(h)]  = float(bt);
    pc.c_om[size_t(h)]  = float(sp_d(om_r[h]));
    pc.gam[size_t(h)]   = float(0.8 * sig_d(gam_r[h]));
    pc.c_om2[size_t(h)] = float(sp_d(om2_r[h]));
    pc.gam2[size_t(h)]  = float(0.8 * sig_d(gam2_r[h]));

    // q[k] = bt * (s[0]*m[0*3+k] + s[1]*m[1*3+k] + s[2]*m[2*3+k]) => Q_mat = bt * M^T
    float* qm = pc.Q_mat.data() + size_t(h) * 9u;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        qm[r*3 + c] = float(bt * md[c*3 + r]);
      }
    }

    // V_mat[h] * s == vsc[h] * Rot3Fwd(r_V[h], s)
    const double vx = rv[h*3 + 0], vy = rv[h*3 + 1], vz = rv[h*3 + 2];
    const double d2 = 2.0 / (1.0 + vx*vx + vy*vy + vz*vz);
    const double vs = vsc[h];
    float* vm = pc.V_mat.data() + size_t(h) * 9u;
    vm[0] = float(vs * (1.0 + d2 * (-(vy*vy + vz*vz))));
    vm[1] = float(vs * (      d2 * (-vz + vx*vy)));
    vm[2] = float(vs * (      d2 * ( vy + vx*vz)));
    vm[3] = float(vs * (      d2 * ( vz + vy*vx)));
    vm[4] = float(vs * (1.0 + d2 * (-(vx*vx + vz*vz))));
    vm[5] = float(vs * (      d2 * (-vx + vy*vz)));
    vm[6] = float(vs * (      d2 * (-vy + vz*vx)));
    vm[7] = float(vs * (      d2 * ( vx + vz*vy)));
    vm[8] = float(vs * (1.0 + d2 * (-(vx*vx + vy*vy))));
  }
  return pc;
}

inline std::vector<float> Fp16DequantVec(const PackedTensor& t) {
  std::vector<float> out(t.fp16.size());
  for (size_t i = 0; i < t.fp16.size(); ++i) out[i] = Fp16BitsToFloat(t.fp16[i]);
  return out;
}

inline void PackSynthLayerIR(SpinorSynthLayerIR& layer, const std::string& prefix) {
  const auto& sp = layer.spec;
  const float* p = layer.raw_params.data();
  const int C_conv = sp.ConvChannels();
  const int eff_gap = sp.EffGapDim();
  layer.W_mix = PackedTensor::Pack(prefix + "_W_mix", p + sp.off_wmix, sp.c_mid, sp.c_in, true);
  layer.b_mix = PackedTensor::Pack(prefix + "_b_mix", p + sp.off_bmix, 1, sp.c_mid, false);
  if (sp.f0_type == 1) {
    layer.W_dw5 = PackedTensor::Pack(prefix + "_W_dw5", p + sp.off_wdw5, sp.c_mid, 25, true);
    layer.W_dw3 = PackedTensor::Pack(prefix + "_W_dw3", p + sp.off_wdw3, sp.c_mid, 9, true);
  } else {
    layer.W_dw  = PackedTensor::Pack(prefix + "_W_dw",  p + sp.off_wdw,  C_conv, 9, true);
  }
  if (sp.r_gap > 0 && sp.off_wfilm_in >= 0) {
    layer.W_film_in = PackedTensor::Pack(prefix + "_W_film_in", p + sp.off_wfilm_in, sp.r_gap, sp.c_gap, true);
  }
  layer.W_fg  = PackedTensor::Pack(prefix + "_W_fg",  p + sp.off_wfg,  C_conv, eff_gap, true);
  layer.W_fb  = PackedTensor::Pack(prefix + "_W_fb",  p + sp.off_wfb,  C_conv, eff_gap, true);
  layer.W_va  = PackedTensor::Pack(prefix + "_W_va",  p + sp.off_wva,  sp.c_out, C_conv, true);
  layer.b_va  = PackedTensor::Pack(prefix + "_b_va",  p + sp.off_bva,  1, sp.c_out, false);
  layer.W_vg  = PackedTensor::Pack(prefix + "_W_vg",  p + sp.off_wvg,  sp.c_out, C_conv, true);
  layer.b_vg  = PackedTensor::Pack(prefix + "_b_vg",  p + sp.off_bvg,  1, sp.c_out, false);
  if (sp.has_worth && sp.off_worth >= 0) {
    layer.W_orth = PackedTensor::Pack(prefix + "_W_orth", p + sp.off_worth, sp.c_out, sp.c_out, true);
  }
}

inline const float* TData(const PackedTensor& t, bool use_int8) noexcept {
  return use_int8 ? t.dequant.data() : t.fp32.data();
}

// Row-major GEMM: C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C[M, N] (IEEE FMA)
inline void RefGemmNt(const float* A, int lda, const float* B, int ldb,
                      float* C, int ldc, int M, int N, int K,
                      float alpha = 1.0f, float beta = 0.0f) noexcept {
  for (int m = 0; m < M; ++m) {
    const float* am = A + size_t(m) * lda;
    float* cm = C + size_t(m) * ldc;
    for (int n = 0; n < N; ++n) {
      const float* bn = B + size_t(n) * ldb;
      float s = 0.0f;
      for (int k = 0; k < K; ++k) s = std::fmaf(am[k], bn[k], s);
      cm[n] = (beta == 0.0f) ? (alpha * s) : std::fmaf(alpha, s, beta * cm[n]);
    }
  }
}

inline void RefS2Attn(const float* S_in, const SpinorHeadPrecomp& pc,
                      const float* E_rel, const uint16_t* rel_lut,
                      float* S_out, int B, int H, int N, int rel_bins, int k_halves) {
  const int D = 3 * H;
  std::vector<float> v_buf(size_t(N) * 3u);
  std::vector<float> sc(static_cast<size_t>(N));
  for (int b = 0; b < B; ++b) {
    const float* sb = S_in + size_t(b) * N * D;
    float* ob = S_out + size_t(b) * N * D;
    for (int h = 0; h < H; ++h) {
      const float* qm = pc.Q_mat.data() + size_t(h) * 9u;
      const float* vm = pc.V_mat.data() + size_t(h) * 9u;
      const float* er = E_rel + size_t(h) * rel_bins;
      const float c_om = pc.c_om[size_t(h)];
      const float gam  = pc.gam[size_t(h)];

      for (int j = 0; j < N; ++j) {
        const float* sj = sb + size_t(j) * D + h * 3;
        v_buf[size_t(j)*3 + 0] = std::fmaf(vm[0], sj[0], std::fmaf(vm[1], sj[1], vm[2] * sj[2]));
        v_buf[size_t(j)*3 + 1] = std::fmaf(vm[3], sj[0], std::fmaf(vm[4], sj[1], vm[5] * sj[2]));
        v_buf[size_t(j)*3 + 2] = std::fmaf(vm[6], sj[0], std::fmaf(vm[7], sj[1], vm[8] * sj[2]));
      }

      for (int i = 0; i < N; ++i) {
        const float* si = sb + size_t(i) * D + h * 3;
        const float q0 = std::fmaf(qm[0], si[0], std::fmaf(qm[1], si[1], qm[2] * si[2]));
        const float q1 = std::fmaf(qm[3], si[0], std::fmaf(qm[4], si[1], qm[5] * si[2]));
        const float q2 = std::fmaf(qm[6], si[0], std::fmaf(qm[7], si[1], qm[8] * si[2]));
        const uint16_t* lut_i = rel_lut + size_t(i) * N;

        float mx = -1e30f;
        for (int j = 0; j < N; ++j) {
          const float* sj = sb + size_t(j) * D + h * 3;
          const float s = std::fmaf(q2, sj[2], std::fmaf(q1, sj[1], q0 * sj[0])) + er[lut_i[j]];
          sc[size_t(j)] = s;
          if (s > mx) mx = s;
        }
        double z = 0.0, b0 = 0.0, b1 = 0.0, b2 = 0.0;
        for (int j = 0; j < N; ++j) {
          const double w = std::exp(double(sc[size_t(j)] - mx));
          z  += w;
          b0 += w * double(v_buf[size_t(j)*3 + 0]);
          b1 += w * double(v_buf[size_t(j)*3 + 1]);
          b2 += w * double(v_buf[size_t(j)*3 + 2]);
        }
        const double inv_z = 1.0 / z;
        const float B_fld[3] = {float(b0 * inv_z), float(b1 * inv_z), float(b2 * inv_z)};
        S2LlgFwd(si, B_fld, c_om, gam, ob + size_t(i) * D + h * 3, k_halves);
      }
    }
  }
}

inline void RefKadanoffPool(const float* S_fine, float* M_0,
                            int B, int H, int R, int C, int Rm, int Cm,
                            bool centered_sym = false) noexcept {
  const int N = R * C, Nm = Rm * Cm, D = 3 * H;
  const bool use_centered = centered_sym || (R % Rm != 0) || (C % Cm != 0);
  const int pr = R / Rm, pc = C / Cm;
  for (int b = 0; b < B; ++b) {
    const float* sb = S_fine + size_t(b) * N * D;
    float* mb = M_0 + size_t(b) * Nm * D;
    for (int m = 0; m < Nm; ++m) {
      const int mr = m / Cm, mc = m % Cm;
      const int r_lo = use_centered ? ((2 * mr * R + Rm - 1) / (2 * Rm)) : (mr * pr);
      const int r_hi = use_centered ? ((2 * (mr + 1) * R + Rm - 1) / (2 * Rm)) : ((mr + 1) * pr);
      const int c_lo = use_centered ? ((2 * mc * C + Cm - 1) / (2 * Cm)) : (mc * pc);
      const int c_hi = use_centered ? ((2 * (mc + 1) * C + Cm - 1) / (2 * Cm)) : ((mc + 1) * pc);
      for (int h = 0; h < H; ++h) {
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
        for (int rr = r_lo; rr < r_hi; ++rr) {
          for (int cc = c_lo; cc < c_hi; ++cc) {
            const int sq = rr * C + cc;
            const float* sp = sb + size_t(sq) * D + h * 3;
            u0 += sp[0]; u1 += sp[1]; u2 += sp[2];
          }
        }
        const float inv = 1.0f / std::sqrt(u0*u0 + u1*u1 + u2*u2 + 1e-8f);
        float* dst = mb + size_t(m) * D + h * 3;
        dst[0] = u0 * inv; dst[1] = u1 * inv; dst[2] = u2 * inv;
      }
    }
  }
}

inline void RefKadanoffProlong(const float* S_fine, const float* M_fin,
                               const SpinorHeadPrecomp& mac_pc, float* S_fused,
                               int B, int H, int R, int C, int Rm, int Cm,
                               bool centered_sym = false) noexcept {
  const int N = R * C, Nm = Rm * Cm, D = 3 * H;
  const bool use_centered = centered_sym || (R % Rm != 0) || (C % Cm != 0);
  const int pr = R / Rm, pc = C / Cm;
  for (int b = 0; b < B; ++b) {
    const float* sb = S_fine  + size_t(b) * N  * D;
    const float* mb = M_fin   + size_t(b) * Nm * D;
    float*       ob = S_fused + size_t(b) * N  * D;
    for (int sq = 0; sq < N; ++sq) {
      const int r = sq / C, c = sq % C;
      const int mr = use_centered ? (((2 * r + 1) * Rm) / (2 * R)) : (r / pr);
      const int mc = use_centered ? (((2 * c + 1) * Cm) / (2 * C)) : (c / pc);
      const int m = mr * Cm + mc;
      for (int h = 0; h < H; ++h) {
        S2LlgFwd(sb + size_t(sq) * D + h * 3,
                 mb + size_t(m)  * D + h * 3,
                 mac_pc.c_om2[size_t(h)], mac_pc.gam2[size_t(h)],
                 ob + size_t(sq) * D + h * 3, 0);
      }
    }
  }
}

inline void RefSynthLayerFwd(const SpinorSynthLayerIR& lyr, bool use_int8,
                             const float* Z, int Z_stride, const float* gap,
                             float* out_F, int B, int R, int C) {
  const auto& sp = lyr.spec;
  const int N = R * C, M = B * N;
  const int C_conv = sp.ConvChannels();
  const int eff_gap = sp.EffGapDim();
  std::vector<float> U(size_t(M) * sp.c_mid);
  std::vector<float> H_film(size_t(M) * C_conv);
  std::vector<float> A(size_t(M) * sp.c_out);
  std::vector<float> G(size_t(M) * sp.c_out);
  std::vector<float> F_pre(size_t(M) * sp.c_out);

  const float* wmix = TData(lyr.W_mix, use_int8);
  const float* bmix = TData(lyr.b_mix, use_int8);
  const float* wdw  = (sp.f0_type == 0) ? TData(lyr.W_dw, use_int8) : nullptr;
  const float* wdw5 = (sp.f0_type == 1) ? TData(lyr.W_dw5, use_int8) : nullptr;
  const float* wdw3 = (sp.f0_type == 1) ? TData(lyr.W_dw3, use_int8) : nullptr;
  const float* wfin = (sp.r_gap > 0) ? TData(lyr.W_film_in, use_int8) : nullptr;
  const float* wfg  = TData(lyr.W_fg,  use_int8);
  const float* wfb  = TData(lyr.W_fb,  use_int8);
  const float* wva  = TData(lyr.W_va,  use_int8);
  const float* bva  = TData(lyr.b_va,  use_int8);
  const float* wvg  = TData(lyr.W_vg,  use_int8);
  const float* bvg  = TData(lyr.b_vg,  use_int8);

  RefGemmNt(Z, Z_stride, wmix, sp.c_in, U.data(), sp.c_mid, M, sp.c_mid, sp.c_in);
  for (int m = 0; m < M; ++m) {
    float* um = U.data() + size_t(m) * sp.c_mid;
    for (int c = 0; c < sp.c_mid; ++c) um[c] += bmix[c];
  }

  std::vector<float> z_gap(static_cast<size_t>(eff_gap));
  for (int b = 0; b < B; ++b) {
    const float* ub = U.data() + size_t(b) * N * sp.c_mid;
    const float* gp = gap + size_t(b) * sp.c_gap;
    if (sp.r_gap > 0) {
      for (int r = 0; r < sp.r_gap; ++r) {
        const float* wf = wfin + size_t(r) * sp.c_gap;
        float s = 0.0f;
        for (int g = 0; g < sp.c_gap; ++g) s = std::fmaf(wf[g], gp[g], s);
        z_gap[size_t(r)] = s;
      }
    } else {
      for (int g = 0; g < sp.c_gap; ++g) z_gap[size_t(g)] = gp[g];
    }
    float* hb = H_film.data() + size_t(b) * N * C_conv;
    for (int oc = 0; oc < C_conv; ++oc) {
      const float* fgw = wfg + size_t(oc) * eff_gap;
      const float* fbw = wfb + size_t(oc) * eff_gap;
      float fg = 0.0f, fb = 0.0f;
      for (int g = 0; g < eff_gap; ++g) {
        fg += fgw[g] * z_gap[size_t(g)];
        fb += fbw[g] * z_gap[size_t(g)];
      }
      const float gain = 1.0f + std::tanh(fg);
      if (sp.f0_type == 1) {
        if (oc < sp.c_mid) {
          // 5x5 (dil=1) depthwise branch
          const int ch = oc;
          const float* w = wdw5 + size_t(ch) * 25;
          for (int sq = 0; sq < N; ++sq) {
            const int r0 = sq / C, c0 = sq % C;
            float cv = 0.0f;
            for (int dr = -2; dr <= 2; ++dr) {
              const int rr = r0 + dr;
              if (rr < 0 || rr >= R) continue;
              for (int dc = -2; dc <= 2; ++dc) {
                const int cc = c0 + dc;
                if (cc < 0 || cc >= C) continue;
                cv += w[(dr + 2) * 5 + (dc + 2)] * ub[size_t(rr * C + cc) * sp.c_mid + ch];
              }
            }
            hb[size_t(sq) * C_conv + oc] = gain * cv + fb;
          }
        } else {
          // 3x3 (dil=d_far) depthwise branch
          const int ch = oc - sp.c_mid;
          const int dil = sp.d_far;
          const float* w = wdw3 + size_t(ch) * 9;
          for (int sq = 0; sq < N; ++sq) {
            const int r0 = sq / C, c0 = sq % C;
            float cv = 0.0f;
            for (int dr = -1; dr <= 1; ++dr) {
              const int rr = r0 + dr * dil;
              if (rr < 0 || rr >= R) continue;
              for (int dc = -1; dc <= 1; ++dc) {
                const int cc = c0 + dc * dil;
                if (cc < 0 || cc >= C) continue;
                cv += w[(dr + 1) * 3 + (dc + 1)] * ub[size_t(rr * C + cc) * sp.c_mid + ch];
              }
            }
            hb[size_t(sq) * C_conv + oc] = gain * cv + fb;
          }
        }
      } else {
        const int sc  = oc / sp.c_mid;
        const int ch  = oc % sp.c_mid;
        const int dil = 1 << sc;
        const float* w = wdw + size_t(oc) * 9;
        for (int sq = 0; sq < N; ++sq) {
          const int r0 = sq / C, c0 = sq % C;
          float cv = 0.0f;
          for (int dr = -1; dr <= 1; ++dr) {
            const int rr = r0 + dr * dil;
            if (rr < 0 || rr >= R) continue;
            for (int dc = -1; dc <= 1; ++dc) {
              const int cc = c0 + dc * dil;
              if (cc < 0 || cc >= C) continue;
              cv += w[(dr + 1) * 3 + (dc + 1)] * ub[size_t(rr * C + cc) * sp.c_mid + ch];
            }
          }
          hb[size_t(sq) * C_conv + oc] = gain * cv + fb;
        }
      }
    }
  }

  RefGemmNt(H_film.data(), C_conv, wva, C_conv, A.data(), sp.c_out, M, sp.c_out, C_conv);
  RefGemmNt(H_film.data(), C_conv, wvg, C_conv, G.data(), sp.c_out, M, sp.c_out, C_conv);
  float* glu_dst = sp.has_worth ? F_pre.data() : out_F;
  for (int m = 0; m < M; ++m) {
    for (int c = 0; c < sp.c_out; ++c) {
      const size_t idx = size_t(m) * sp.c_out + c;
      const float a = A[idx] + bva[c];
      const float g = G[idx] + bvg[c];
      glu_dst[idx] = a * (g * Sigf(g));
    }
  }
  if (sp.has_worth) {
    const float* worth = TData(lyr.W_orth, use_int8);
    RefGemmNt(F_pre.data(), sp.c_out, worth, sp.c_out, out_F, sp.c_out, M, sp.c_out, sp.c_out);
  }
}

inline void EvalReferenceImpl(const SpinorModelIR& ir, const float* planes_chw_f32, int B,
                              bool use_int8, float* out_logits, float* out_val,
                              float* out_mar, float* out_promo, bool unscale_margin,
                              bool fp16_ode = false) {
  if (B <= 0) return;
  const auto& g = ir.game;
  const auto& w = ir.warm;
  const auto& ws = w.spec;
  const int R = g.R, C = g.C, N = g.N, C_in = g.C_in;
  const int Rm = g.Rm, Cm = g.Cm, Nm = g.Nm;
  const int H = ws.H, D = ws.D, dh = ws.d_hid, K = ws.K;
  const int M = B * N;
  const int C_z_tot = ir.FrozenOutChannels();

  // 1. CHW [B, C_in, N] -> X0 [B*N, C_in] + GAP [B, C_in] + Z [B*N, C_z_tot]
  std::vector<float> X0(size_t(M) * C_in);
  std::vector<float> gap(size_t(B) * C_in, 0.0f);
  std::vector<float> Z(size_t(M) * C_z_tot, 0.0f);
  const float invN = 1.0f / float(N);
  for (int b = 0; b < B; ++b) {
    const float* src_b = planes_chw_f32 + size_t(b) * C_in * N;
    float* x0_b = X0.data() + size_t(b) * N * C_in;
    float* z_b  = Z.data()  + size_t(b) * N * C_z_tot;
    float* gp_b = gap.data() + size_t(b) * C_in;
    for (int c = 0; c < C_in; ++c) {
      float sum = 0.0f;
      const float* src_c = src_b + size_t(c) * N;
      for (int sq = 0; sq < N; ++sq) {
        const float v = src_c[sq];
        x0_b[size_t(sq) * C_in + c] = v;
        z_b[size_t(sq) * C_z_tot + c] = v;
        sum += v;
      }
      gp_b[c] = sum * invN;
    }
  }

  // 2. X_pre = X0 @ W_in^T + sum_k F_k @ W_sock[k]^T
  std::vector<float> X_pre(size_t(M) * D, 0.0f);
  RefGemmNt(X0.data(), C_in, TData(w.W_in, use_int8), C_in, X_pre.data(), D, M, D, C_in, 1.0f, 0.0f);

  int col_off = C_in;
  for (size_t k = 0; k < ir.frozen.size(); ++k) {
    const int c_out = ir.frozen[k].spec.c_out;
    std::vector<float> F_orth(size_t(M) * c_out);
    RefSynthLayerFwd(ir.frozen[k], use_int8, Z.data(), C_z_tot, gap.data(), F_orth.data(), B, R, C);
    for (int m = 0; m < M; ++m) {
      std::memcpy(Z.data() + size_t(m) * C_z_tot + col_off,
                  F_orth.data() + size_t(m) * c_out, size_t(c_out) * sizeof(float));
    }
    RefGemmNt(F_orth.data(), c_out, TData(w.W_sock[k], use_int8), c_out,
              X_pre.data(), D, M, D, c_out, 1.0f, 1.0f);
    col_off += c_out;
  }
  if (ir.has_cand) {
    const int c_out = ir.cand.spec.c_out;
    std::vector<float> F_cand(size_t(M) * c_out);
    RefSynthLayerFwd(ir.cand, use_int8, Z.data(), C_z_tot, gap.data(), F_cand.data(), B, R, C);
    const size_t sock_idx = ir.frozen.size();
    RefGemmNt(F_cand.data(), c_out, TData(w.W_sock[sock_idx], use_int8), c_out,
              X_pre.data(), D, M, D, c_out, 1.0f, 1.0f);
  }

  // 3. S^2 Unit Normalization -> S_0 [M, D]
  std::vector<float> S_0(size_t(M) * D);
  const float* b_in = TData(w.b_in, use_int8);
  for (int m = 0; m < M; ++m) {
    const float* xp = X_pre.data() + size_t(m) * D;
    float* s0 = S_0.data() + size_t(m) * D;
    for (int h = 0; h < H; ++h) {
      const float x0 = xp[h*3 + 0] + b_in[h*3 + 0];
      const float x1 = xp[h*3 + 1] + b_in[h*3 + 1];
      const float x2 = xp[h*3 + 2] + b_in[h*3 + 2];
      const float inv = 1.0f / std::sqrt(std::fmaf(x0, x0, std::fmaf(x1, x1, std::fmaf(x2, x2, 1e-8f))));
      s0[h*3 + 0] = x0 * inv;
      s0[h*3 + 1] = x1 * inv;
      s0[h*3 + 2] = x2 * inv;
    }
  }

  // 4. Phase 1 Tether + Phase 2 Reaction MLP (Legacy Split-W_up OR Wave 2 Factored/Grouped + r_c Cross-Mixer)
  const int G_mlp = std::max(1, ws.mlp_groups);
  const int D_g = D / G_mlp;
  const int d_g = dh / G_mlp;
  const int r0 = ws.tether_rank;
  const int r_c = ws.mlp_cross_rank;
  const bool is_legacy_wup = (ws.tether_mode == 0 && G_mlp == 1);

  const float* b_up = TData(w.b_up, use_int8);
  const float* W_dn = TData(w.W_dn, use_int8);
  const float* b_dn = TData(w.b_dn, use_int8);
  const float* E_rel = TData(w.E_rel, use_int8);
  const SpinorHeadPrecomp& fine_pc = !use_int8 ? w.fine_fp32 : (fp16_ode ? w.fine_int8_fp16ode : w.fine_int8);

  std::vector<float> a_teth_fp16;
  const float* A_teth_ptr = nullptr;
  if (ws.tether_mode == 1) {
    if (use_int8) {
      a_teth_fp16 = Fp16DequantVec(w.A_teth);
      A_teth_ptr = a_teth_fp16.data();
    } else {
      A_teth_ptr = w.A_teth.fp32.data();
    }
  }

  std::vector<float> T_0;
  if (ws.tether_mode == 1) {
    T_0.resize(size_t(M) * D);
    for (int m = 0; m < M; ++m) {
      const float* s0 = S_0.data() + size_t(m) * D;
      float* t0 = T_0.data() + size_t(m) * D;
      for (int h = 0; h < H; ++h) {
        const float* ah = A_teth_ptr + size_t(h) * 9u;
        const float* sh = s0 + h * 3;
        t0[h * 3 + 0] = std::fmaf(ah[0], sh[0], std::fmaf(ah[1], sh[1], ah[2] * sh[2]));
        t0[h * 3 + 1] = std::fmaf(ah[3], sh[0], std::fmaf(ah[4], sh[1], ah[5] * sh[2]));
        t0[h * 3 + 2] = std::fmaf(ah[6], sh[0], std::fmaf(ah[7], sh[1], ah[8] * sh[2]));
      }
    }
  }

  std::vector<float> up_s0(size_t(M) * dh, 0.0f);
  if (is_legacy_wup) {
    const float* W_up = TData(w.W_up, use_int8);
    RefGemmNt(S_0.data(), D, W_up + D, 2 * D, up_s0.data(), dh, M, dh, D, 1.0f, 0.0f);
  } else if (ws.tether_mode == 1) {
    const float* W_up_cur = TData(w.W_up_cur, use_int8);
    for (int grp = 0; grp < G_mlp; ++grp) {
      RefGemmNt(T_0.data() + grp * D_g, D,
                W_up_cur + size_t(grp) * d_g * D_g, D_g,
                up_s0.data() + grp * d_g, dh, M, d_g, D_g, 1.0f, 0.0f);
    }
    if (r0 > 0) {
      std::vector<float> tmp_r0(size_t(M) * r0);
      RefGemmNt(S_0.data(), D, TData(w.V_s0, use_int8), D, tmp_r0.data(), r0, M, r0, D, 1.0f, 0.0f);
      RefGemmNt(tmp_r0.data(), r0, TData(w.U_s0, use_int8), r0, up_s0.data(), dh, M, dh, r0, 1.0f, 1.0f);
    }
  } else {
    const float* W_up_s0 = TData(w.W_up_s0, use_int8);
    for (int grp = 0; grp < G_mlp; ++grp) {
      RefGemmNt(S_0.data() + grp * D_g, D,
                W_up_s0 + size_t(grp) * d_g * D_g, D_g,
                up_s0.data() + grp * d_g, dh, M, d_g, D_g, 1.0f, 0.0f);
    }
  }
  for (int m = 0; m < M; ++m) {
    float* u = up_s0.data() + size_t(m) * dh;
    for (int j = 0; j < dh; ++j) u[j] += b_up[j];
  }

  std::vector<float> cross_s0;
  std::vector<float> cross_act;
  const float* V_c = (r_c > 0) ? TData(w.V_c, use_int8) : nullptr;
  const float* b_c = (r_c > 0) ? TData(w.b_c, use_int8) : nullptr;
  const float* U_c = (r_c > 0) ? TData(w.U_c, use_int8) : nullptr;
  if (r_c > 0) {
    cross_s0.resize(size_t(M) * r_c);
    cross_act.resize(size_t(M) * r_c);
    const float* t_src = (ws.tether_mode == 1) ? T_0.data() : S_0.data();
    RefGemmNt(t_src, D, V_c, D, cross_s0.data(), r_c, M, r_c, D, 1.0f, 0.0f);
    for (int m = 0; m < M; ++m) {
      float* cs = cross_s0.data() + size_t(m) * r_c;
      for (int j = 0; j < r_c; ++j) cs[j] += b_c[j];
    }
  }

  std::vector<float> S_a = S_0;
  std::vector<float> S_b(size_t(M) * D);
  std::vector<float> S_mid(size_t(M) * D);
  std::vector<float> up_act(size_t(M) * dh);
  std::vector<float> B_mix(size_t(M) * D);

  auto run_fine_tick = [&](const float* s_in, float* s_out) {
    RefS2Attn(s_in, fine_pc, E_rel, ir.rel_bin_lut.data(), S_mid.data(),
              B, H, N, g.rel_bins, ws.k_halves);
    if (is_legacy_wup) {
      const float* W_up = TData(w.W_up, use_int8);
      RefGemmNt(S_mid.data(), D, W_up, 2 * D, up_act.data(), dh, M, dh, D, 1.0f, 0.0f);
    } else {
      const float* W_up_cur = TData(w.W_up_cur, use_int8);
      for (int grp = 0; grp < G_mlp; ++grp) {
        RefGemmNt(S_mid.data() + grp * D_g, D,
                  W_up_cur + size_t(grp) * d_g * D_g, D_g,
                  up_act.data() + grp * d_g, dh, M, d_g, D_g, 1.0f, 0.0f);
      }
    }
    for (size_t i = 0; i < up_act.size(); ++i) {
      const float x = up_act[i] + up_s0[i];
      up_act[i] = x * Sigf(x);
    }
    for (int grp = 0; grp < G_mlp; ++grp) {
      RefGemmNt(up_act.data() + grp * d_g, dh,
                W_dn + size_t(grp) * D_g * d_g, d_g,
                B_mix.data() + grp * D_g, D, M, D_g, d_g, 1.0f, 0.0f);
    }
    if (r_c > 0) {
      RefGemmNt(S_mid.data(), D, V_c, D, cross_act.data(), r_c, M, r_c, D, 1.0f, 0.0f);
      for (size_t i = 0; i < cross_act.size(); ++i) {
        const float x = cross_act[i] + cross_s0[i];
        cross_act[i] = x * Sigf(x);
      }
      RefGemmNt(cross_act.data(), r_c, U_c, r_c, B_mix.data(), D, M, D, r_c, 1.0f, 1.0f);
    }
    for (int m = 0; m < M; ++m) {
      const float* sm = S_mid.data() + size_t(m) * D;
      const float* bm = B_mix.data() + size_t(m) * D;
      float* so = s_out + size_t(m) * D;
      for (int h = 0; h < H; ++h) {
        const float bvec[3] = {bm[h*3 + 0] + b_dn[h*3 + 0],
                               bm[h*3 + 1] + b_dn[h*3 + 1],
                               bm[h*3 + 2] + b_dn[h*3 + 2]};
        S2LlgFwd(sm + h * 3, bvec, fine_pc.c_om2[size_t(h)], fine_pc.gam2[size_t(h)],
                 so + h * 3, ws.k_halves);
      }
    }
  };

  float* S_cur = S_a.data();
  float* S_nxt = S_b.data();
  std::vector<float> M_mac0, M_mac1, S_fused;
  const SpinorHeadPrecomp& mac_pc = !use_int8 ? w.macro_fp32 : (fp16_ode ? w.macro_int8_fp16ode : w.macro_int8);
  const float* mac_E_rel = ws.has_macro ? TData(w.mac_E_rel, use_int8) : nullptr;
  const bool pcs = ws.pool_centered_sym;

  if (ws.UseVCycle()) {
    const int k_mid = SpinorKadanoffVMidTick(K);
    M_mac0.resize(size_t(B) * Nm * D);
    M_mac1.resize(size_t(B) * Nm * D);
    S_fused.resize(size_t(M) * D);

    for (int k = 0; k < k_mid; ++k) {
      run_fine_tick(S_cur, S_nxt);
      std::swap(S_cur, S_nxt);
    }
    // Mid-cycle Macro pulse 0
    RefKadanoffPool(S_cur, M_mac0.data(), B, H, R, C, Rm, Cm, pcs);
    RefS2Attn(M_mac0.data(), mac_pc, mac_E_rel, ir.macro_rel_bin_lut.data(), M_mac1.data(),
              B, H, Nm, g.macro_rel_bins, 0);
    RefKadanoffProlong(S_cur, M_mac1.data(), mac_pc, S_nxt, B, H, R, C, Rm, Cm, pcs);
    std::swap(S_cur, S_nxt);

    for (int k = k_mid; k < K; ++k) {
      run_fine_tick(S_cur, S_nxt);
      std::swap(S_cur, S_nxt);
    }
    // Final Macro pulse 1
    RefKadanoffPool(S_cur, M_mac0.data(), B, H, R, C, Rm, Cm, pcs);
    RefS2Attn(M_mac0.data(), mac_pc, mac_E_rel, ir.macro_rel_bin_lut.data(), M_mac1.data(),
              B, H, Nm, g.macro_rel_bins, 0);
    RefKadanoffProlong(S_cur, M_mac1.data(), mac_pc, S_fused.data(), B, H, R, C, Rm, Cm, pcs);
    S_cur = S_fused.data();
  } else {
    for (int k = 0; k < K; ++k) {
      run_fine_tick(S_cur, S_nxt);
      std::swap(S_cur, S_nxt);
    }
    if (ws.has_macro && ws.Km > 0) {
      M_mac0.resize(size_t(B) * Nm * D);
      M_mac1.resize(size_t(B) * Nm * D);
      S_fused.resize(size_t(M) * D);
      RefKadanoffPool(S_cur, M_mac0.data(), B, H, R, C, Rm, Cm, pcs);
      float* mc = M_mac0.data();
      float* mn = M_mac1.data();
      for (int m = 0; m < ws.Km; ++m) {
        RefS2Attn(mc, mac_pc, mac_E_rel, ir.macro_rel_bin_lut.data(), mn,
                  B, H, Nm, g.macro_rel_bins, 0);
        std::swap(mc, mn);
      }
      RefKadanoffProlong(S_cur, mc, mac_pc, S_fused.data(), B, H, R, C, Rm, Cm, pcs);
      S_cur = S_fused.data();
    }
  }

  // 5. Global Mean & Std + Shared Value / Margin (or WDL Opt 3A/3B) / Promo Heads
  std::vector<float> g_mean(size_t(B) * D);
  std::vector<float> g_std(size_t(B) * D);
  for (int b = 0; b < B; ++b) {
    const float* sb = S_cur + size_t(b) * N * D;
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

  const int feat_dim = 2 * D + C_in;
  const float* wpr = (g.n_promo > 0) ? TData(w.W_promo, use_int8) : nullptr;
  const float* bpr = (g.n_promo > 0) ? TData(w.b_promo, use_int8) : nullptr;
  const float* wpr_f = (g.n_promo > 0 && ws.promo_mode == 1) ? TData(w.W_promo_from, use_int8) : nullptr;
  const float* wpr_t = (g.n_promo > 0 && ws.promo_mode == 1) ? TData(w.W_promo_to, use_int8) : nullptr;

  if (ws.val_head_mode == 0) {
    const float* wvm = TData(w.W_val_mean, use_int8);
    const float* wvs = TData(w.W_val_std,  use_int8);
    const float* wvg = TData(w.W_val_gap,  use_int8);
    const float  bv  = TData(w.b_val,      use_int8)[0];
    const float* wmm = TData(w.W_mar_mean, use_int8);
    const float* wms = TData(w.W_mar_std,  use_int8);
    const float* wmg = TData(w.W_mar_gap,  use_int8);
    const float  bm  = TData(w.b_mar,      use_int8)[0];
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
        const float m_tanh = std::tanh(mr);
        out_mar[b] = unscale_margin ? (m_tanh * g.margin_scale) : m_tanh;
      }
    }
  } else {
    const float* wwdl = TData(w.W_wdl, use_int8);
    const float* bwdl = TData(w.b_wdl, use_int8);
    const float* wvh  = (ws.val_head_mode == 2) ? TData(w.W_vh, use_int8) : nullptr;
    const float* bvh  = (ws.val_head_mode == 2) ? TData(w.b_vh, use_int8) : nullptr;
    std::vector<float> hv(static_cast<size_t>(std::max(1, ws.val_hid)));
    for (int b = 0; b < B; ++b) {
      const float* gm = g_mean.data() + size_t(b) * D;
      const float* gs = g_std.data()  + size_t(b) * D;
      const float* gp = gap.data()    + size_t(b) * C_in;
      float z[3]{};
      if (ws.val_head_mode == 1) {
        for (int k = 0; k < 3; ++k) {
          const float* wk = wwdl + size_t(k) * feat_dim;
          float acc = bwdl[k];
          for (int d = 0; d < D; ++d) acc += wk[d] * gm[d] + wk[D + d] * gs[d];
          for (int c = 0; c < C_in; ++c) acc += wk[2 * D + c] * gp[c];
          z[k] = acc;
        }
      } else {
        for (int j = 0; j < ws.val_hid; ++j) {
          const float* wj = wvh + size_t(j) * feat_dim;
          float acc = bvh[j];
          for (int d = 0; d < D; ++d) acc += wj[d] * gm[d] + wj[D + d] * gs[d];
          for (int c = 0; c < C_in; ++c) acc += wj[2 * D + c] * gp[c];
          hv[size_t(j)] = acc * Sigf(acc);
        }
        for (int k = 0; k < 3; ++k) {
          const float* wk = wwdl + size_t(k) * ws.val_hid;
          float acc = bwdl[k];
          for (int j = 0; j < ws.val_hid; ++j) acc += wk[j] * hv[size_t(j)];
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
    for (int b = 0; b < B; ++b) {
      const float* gm = g_mean.data() + size_t(b) * D;
      const float* gs = g_std.data()  + size_t(b) * D;
      const float* gp = gap.data()    + size_t(b) * C_in;
      if (ws.promo_mode == 1) {
        std::vector<float> glob_p(static_cast<size_t>(g.n_promo));
        for (int p = 0; p < g.n_promo; ++p) {
          const float* wp = wpr + size_t(p) * feat_dim;
          float pr = bpr[p];
          for (int d = 0; d < D; ++d) pr += wp[d] * gm[d] + wp[D + d] * gs[d];
          for (int c = 0; c < C_in; ++c) pr += wp[2 * D + c] * gp[c];
          glob_p[size_t(p)] = pr;
        }
        const float* sb = S_cur + size_t(b) * N * D;
        float* pb = out_promo + size_t(b) * (2 * N * g.n_promo);
        for (int sq = 0; sq < N; ++sq) {
          const float* s = sb + size_t(sq) * D;
          for (int p = 0; p < g.n_promo; ++p) {
            const float* wf = wpr_f + size_t(p) * D;
            const float* wt = wpr_t + size_t(p) * D;
            float pf = 0.0f, pt = glob_p[size_t(p)];
            for (int d = 0; d < D; ++d) {
              pf += wf[d] * s[d];
              pt += wt[d] * s[d];
            }
            pb[size_t(sq) * g.n_promo + p] = pf;
            pb[size_t(N + sq) * g.n_promo + p] = pt;
          }
        }
      } else {
        for (int p = 0; p < g.n_promo; ++p) {
          const float* wp = wpr + size_t(p) * feat_dim;
          float pr = bpr[p];
          for (int d = 0; d < D; ++d) pr += wp[d] * gm[d] + wp[D + d] * gs[d];
          for (int c = 0; c < C_in; ++c) pr += wp[2 * D + c] * gp[c];
          out_promo[size_t(b) * g.n_promo + p] = pr;
        }
      }
    }
  }

  // 6. Policy Head (PerSite / PerSitePass OR Bilinear Chess)
  if (!out_logits) return;
  if (g.IsBilinear()) {
    const int rp = g.pol_rank;
    const float inv_sr = 1.0f / std::sqrt(float(rp));
    std::vector<float> qf(static_cast<size_t>(M) * rp), kt(static_cast<size_t>(M) * rp);
    std::vector<float> bf(static_cast<size_t>(M)), bt(static_cast<size_t>(M));
    RefGemmNt(S_cur, D, TData(w.W_from, use_int8), D, qf.data(), rp, M, rp, D);
    RefGemmNt(S_cur, D, TData(w.W_to,   use_int8), D, kt.data(), rp, M, rp, D);
    RefGemmNt(S_cur, D, TData(w.W_bf,   use_int8), D, bf.data(), 1,  M, 1,  D);
    RefGemmNt(S_cur, D, TData(w.W_bt,   use_int8), D, bt.data(), 1,  M, 1,  D);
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
          for (int p = 0; p < rp; ++p) dot += qrow[p] * krow[p];
          lg[fr * N + to] = dot * inv_sr + bfr + btb[to];
        }
      }
    }
  } else {
    const int rp = g.pol_rank;
    const int n_act = N + g.HasPass();
    const float* wpol = TData(w.W_pol, use_int8);
    const float* upol = TData(w.U_pol, use_int8);
    const float* vpol = TData(w.V_pol, use_int8);
    const float* vgap = TData(w.V_gap, use_int8);
    const float  bpol = TData(w.b_pol, use_int8)[0];
    const float* wpass     = g.HasPass() ? TData(w.W_pass, use_int8)     : nullptr;
    const float* wpass_gap = g.HasPass() ? TData(w.W_pass_gap, use_int8) : nullptr;
    const float  bpass     = g.HasPass() ? TData(w.b_pass, use_int8)[0]  : 0.0f;
    std::vector<float> ctx(static_cast<size_t>(rp));
    for (int b = 0; b < B; ++b) {
      const float* sb = S_cur + size_t(b) * N * D;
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
          float u = 0.0f;
          for (int d = 0; d < D; ++d) u += up[d] * s[d];
          val += u * ctx[size_t(r)];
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

}  // namespace ir_detail

// -----------------------------------------------------------------------------
// Canonical Binary Loader: LoadMgV3 / LoadMgV4(path) -> SpinorModelIR
//   Transparently loads BOTH `.mgv3` and `.mgv4` (Wave 2 v1) checkpoints!
// -----------------------------------------------------------------------------
inline SpinorModelIR LoadMgV3(const std::string& path) {
  static constexpr char kMagicV3[8] = {'M', 'G', 'V', '3', 0, 0, 0, 0};
  static constexpr char kMagicV4[8] = {'M', 'G', 'V', '4', 0, 0, 0, 0};
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("LoadMgV3: cannot open " + path);
  char mag8[8]{};
  f.read(mag8, 8);
  const bool is_v3 = (f && std::memcmp(mag8, kMagicV3, 8) == 0);
  const bool is_v4 = (f && std::memcmp(mag8, kMagicV4, 8) == 0);
  if (!is_v3 && !is_v4) {
    throw std::runtime_error("LoadMgV3: bad MGV3/MGV4 magic in " + path);
  }
  uint32_t v4_ver = 0u;
  if (is_v4) {
    f.read(reinterpret_cast<char*>(&v4_ver), 4);
    if (!f || v4_ver != 1u) {
      throw std::runtime_error("LoadMgV3: unsupported MGV4 version " + std::to_string(v4_ver) + " in " + path);
    }
  }

  uint32_t ghdr[14]{};
  float mscale = 1.0f;
  f.read(reinterpret_cast<char*>(ghdr), sizeof(ghdr));
  f.read(reinterpret_cast<char*>(&mscale), sizeof(float));

  SpinorModelIR ir;
  ir.ckpt_path = path;
  ir.format_version = is_v4 ? 4u : 3u;
  auto& g = ir.game;
  g.game_id = ghdr[0];
  g.name = (g.game_id == kGameTTT)         ? "ttt"
         : (g.game_id == kGameHex9)        ? "hex9"
         : (g.game_id == kGameGo9)         ? "go9"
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

  uint32_t nf = 0u, hc = 0u, hm = 0u, flags = 0u;
  uint32_t w2hdr[12]{};
  if (is_v4) {
    f.read(reinterpret_cast<char*>(w2hdr), sizeof(w2hdr));
    nf = w2hdr[0]; hc = w2hdr[1]; hm = w2hdr[2]; flags = w2hdr[3];
    g.promo_mode = w2hdr[11];
  } else {
    uint32_t fmeta[4]{};
    f.read(reinterpret_cast<char*>(fmeta), sizeof(fmeta));
    nf = fmeta[0]; hc = fmeta[1]; hm = fmeta[2]; flags = fmeta[3];
    g.promo_mode = 0u;
  }

  auto read_synth = [&](SpinorSynthLayerIR& lyr, bool is_frz, const std::string& pfx) {
    if (is_v4) {
      int32_t lm[8]{};
      f.read(reinterpret_cast<char*>(lm), sizeof(lm));
      lyr.spec.c_in       = lm[0];
      lyr.spec.c_mid      = lm[1];
      lyr.spec.c_out      = lm[2];
      lyr.spec.c_gap      = lm[3];
      lyr.spec.f0_type    = lm[4];
      lyr.spec.d_far      = (lm[5] > 0) ? lm[5] : 3;
      lyr.spec.r_gap      = lm[6];
      lyr.spec.is_frozen  = is_frz;
      lyr.spec.has_worth  = ((lm[7] & 1) != 0);
      lyr.spec.equiv_fold = std::max(1, (lm[7] >> 4) & 0xF);
    } else {
      int32_t meta[4]{};
      f.read(reinterpret_cast<char*>(meta), sizeof(meta));
      lyr.spec.c_in       = meta[0];
      lyr.spec.c_mid      = meta[1];
      lyr.spec.c_out      = meta[2];
      lyr.spec.c_gap      = meta[3];
      lyr.spec.f0_type    = 0;
      lyr.spec.d_far      = 3;
      lyr.spec.r_gap      = 0;
      lyr.spec.is_frozen  = is_frz;
      lyr.spec.has_worth  = is_frz;
      lyr.spec.equiv_fold = 1;
    }
    lyr.spec.BuildLayout();
    lyr.raw_params.resize(static_cast<size_t>(lyr.spec.total_params));
    f.read(reinterpret_cast<char*>(lyr.raw_params.data()),
           std::streamsize(lyr.raw_params.size() * sizeof(float)));
    ir_detail::PackSynthLayerIR(lyr, pfx);
  };

  ir.frozen.resize(nf);
  for (uint32_t k = 0; k < nf; ++k) {
    read_synth(ir.frozen[k], true, "F" + std::to_string(k));
  }

  ir.has_cand = (hc != 0);
  if (ir.has_cand) {
    read_synth(ir.cand, false, "Cand");
    uint32_t aux_sz = 0;
    f.read(reinterpret_cast<char*>(&aux_sz), 4);
    if (aux_sz > 0) {
      ir.cand_aux_params.resize(aux_sz);
      f.read(reinterpret_cast<char*>(ir.cand_aux_params.data()),
             std::streamsize(aux_sz * sizeof(float)));
    }
  }

  int32_t wmeta[5]{};
  f.read(reinterpret_cast<char*>(wmeta), sizeof(wmeta));
  auto& ws = ir.warm.spec;
  ws.game              = g;
  ws.H                 = wmeta[0];
  ws.d_hid             = wmeta[1];
  ws.K                 = wmeta[2];
  ws.Km                = wmeta[3];
  ws.has_macro         = (hm != 0);
  ws.vcycle            = ((flags & 1u) != 0u);
  ws.is_swa            = ((flags & 2u) != 0u);
  ws.k_halves          = int((flags >> 4) & 0xFu);
  ws.pool_centered_sym = ((flags & (1u << 8)) != 0u) || (g.Rm > 0 && g.R % g.Rm != 0) || (g.Cm > 0 && g.C % g.Cm != 0);
  if (is_v4) {
    ws.tether_mode    = int(w2hdr[4]);
    ws.tether_rank    = int(w2hdr[5]);
    ws.mlp_groups     = std::max(1, int(w2hdr[6]));
    ws.mlp_cross_rank = int(w2hdr[7]);
    ws.erel_rank      = int(w2hdr[8]);
    ws.val_head_mode  = int(w2hdr[9]);
    ws.val_hid        = int(w2hdr[10]);
    ws.promo_mode     = int(w2hdr[11]);
  }
  ws.sock_dims.resize(static_cast<size_t>(wmeta[4]));
  for (int32_t i = 0; i < wmeta[4]; ++i) {
    int32_t v = 0;
    f.read(reinterpret_cast<char*>(&v), 4);
    ws.sock_dims[size_t(i)] = v;
  }
  ws.BuildLayout();
  ir.warm.raw_params.resize(static_cast<size_t>(ws.total_params));
  f.read(reinterpret_cast<char*>(ir.warm.raw_params.data()),
         std::streamsize(ir.warm.raw_params.size() * sizeof(float)));
  if (!f) throw std::runtime_error("LoadMgV3: truncated checkpoint " + path);

  // Pack Warm Spinor Tensors (0-byte drift vs MgQuantizeModelPerMatrixInt8 / MGV4 spec!)
  auto& w = ir.warm;
  const float* wp = w.raw_params.data();
  const int H = ws.H, D = ws.D, dh = ws.d_hid;
  const int G_mlp = std::max(1, ws.mlp_groups);
  const int D_g = D / G_mlp;
  const int d_g = dh / G_mlp;

  w.W_in = PackedTensor::Pack("W_in", wp + ws.off_win_base, D, g.C_in, true);
  w.b_in = PackedTensor::Pack("b_in", wp + ws.off_bin, 1, D, false);
  w.W_sock.resize(ws.sock_dims.size());
  for (size_t k = 0; k < ws.sock_dims.size(); ++k) {
    w.W_sock[k] = PackedTensor::Pack("W_sock_" + std::to_string(k),
                                     wp + ws.off_wsock[k], D, ws.sock_dims[k], true);
  }

  w.mqk_abw = PackedTensor::Pack("mqk_abw", wp + ws.off_mqk_abw, H, 5, true);
  w.mqk_ang = PackedTensor::Pack("mqk_ang", wp + ws.off_mqk_ang, 1, H * 2, false);
  w.v_scale = PackedTensor::Pack("v_scale", wp + ws.off_vscale,  1, H, false);
  w.r_V     = PackedTensor::Pack("r_V",     wp + ws.off_rv,      H, 3, true);
  if (ws.erel_rank > 0) {
    w.U_erel = PackedTensor::Pack("U_erel", wp + ws.off_u_erel, H, ws.erel_rank, true);
    w.V_erel = PackedTensor::Pack("V_erel", wp + ws.off_v_erel, ws.erel_rank, g.rel_bins, true);
    // Materialize E_rel = U_erel @ V_erel ONCE at model load (0% eval latency!)
    w.E_rel.name = "E_rel_mat";
    w.E_rel.rows = H;
    w.E_rel.cols = g.rel_bins;
    w.E_rel.per_row = true;
    const size_t n_er = size_t(H) * size_t(g.rel_bins);
    w.E_rel.fp32.assign(n_er, 0.0f);
    w.E_rel.fp16.resize(n_er);
    w.E_rel.dequant.assign(n_er, 0.0f);
    for (int h = 0; h < H; ++h) {
      for (int b = 0; b < g.rel_bins; ++b) {
        float sf = 0.0f, sq = 0.0f;
        for (int r = 0; r < ws.erel_rank; ++r) {
          sf = std::fmaf(w.U_erel.fp32[size_t(h) * ws.erel_rank + r],
                         w.V_erel.fp32[size_t(r) * g.rel_bins + b], sf);
          sq = std::fmaf(w.U_erel.dequant[size_t(h) * ws.erel_rank + r],
                         w.V_erel.dequant[size_t(r) * g.rel_bins + b], sq);
        }
        w.E_rel.fp32[size_t(h) * g.rel_bins + b] = sf;
        w.E_rel.fp16[size_t(h) * g.rel_bins + b] = FloatToFp16Bits(sf);
        w.E_rel.dequant[size_t(h) * g.rel_bins + b] = sq;
      }
    }
  } else {
    w.E_rel = PackedTensor::Pack("E_rel", wp + ws.off_erel, H, g.rel_bins, true);
  }
  w.beta    = PackedTensor::Pack("beta",    wp + ws.off_beta,    1, H, false);
  w.omega   = PackedTensor::Pack("omega",   wp + ws.off_omega,   1, H, false);
  w.gamma   = PackedTensor::Pack("gamma",   wp + ws.off_gamma,   1, H, false);

  if (ws.tether_mode == 0 && G_mlp == 1) {
    w.W_up = PackedTensor::Pack("W_up", wp + ws.off_wup, dh, 2 * D, true);
  } else {
    w.W_up_cur = PackedTensor::Pack("W_up_cur", wp + ws.off_wup_cur, dh, D_g, true);
    if (ws.tether_mode == 1) {
      w.A_teth = PackedTensor::Pack("A_teth", wp + ws.off_a_teth, H, 9, true);
      if (ws.tether_rank > 0) {
        w.U_s0 = PackedTensor::Pack("U_s0", wp + ws.off_u_s0, dh, ws.tether_rank, true);
        w.V_s0 = PackedTensor::Pack("V_s0", wp + ws.off_v_s0, ws.tether_rank, D, true);
      }
    } else {
      w.W_up_s0 = PackedTensor::Pack("W_up_s0", wp + ws.off_wup_s0, dh, D_g, true);
    }
  }
  w.b_up = PackedTensor::Pack("b_up", wp + ws.off_bup, 1, dh, false);
  w.W_dn = PackedTensor::Pack("W_dn", wp + ws.off_wdn, D, d_g, true);
  w.b_dn = PackedTensor::Pack("b_dn", wp + ws.off_bdn, 1, D, false);
  if (ws.mlp_cross_rank > 0) {
    w.V_c = PackedTensor::Pack("V_c", wp + ws.off_vc, ws.mlp_cross_rank, D, true);
    w.b_c = PackedTensor::Pack("b_c", wp + ws.off_bc, 1, ws.mlp_cross_rank, false);
    w.U_c = PackedTensor::Pack("U_c", wp + ws.off_uc, D, ws.mlp_cross_rank, true);
  }
  w.om_mix  = PackedTensor::Pack("om_mix",  wp + ws.off_om_mix,  1, H, false);
  w.gam_mix = PackedTensor::Pack("gam_mix", wp + ws.off_gam_mix, 1, H, false);

  if (ws.has_macro) {
    w.mac_mqk_abw  = PackedTensor::Pack("mac_mqk_abw",  wp + ws.off_mac_mqk_abw,  H, 5, true);
    w.mac_mqk_ang  = PackedTensor::Pack("mac_mqk_ang",  wp + ws.off_mac_mqk_ang,  1, H * 2, false);
    w.mac_v_scale  = PackedTensor::Pack("mac_v_scale",  wp + ws.off_mac_vscale,   1, H, false);
    w.mac_r_V      = PackedTensor::Pack("mac_r_V",      wp + ws.off_mac_rv,       H, 3, true);
    w.mac_E_rel    = PackedTensor::Pack("mac_E_rel",    wp + ws.off_mac_erel,     H, g.macro_rel_bins, true);
    w.mac_beta     = PackedTensor::Pack("mac_beta",     wp + ws.off_mac_beta,     1, H, false);
    w.mac_omega    = PackedTensor::Pack("mac_omega",    wp + ws.off_mac_omega,    1, H, false);
    w.mac_gamma    = PackedTensor::Pack("mac_gamma",    wp + ws.off_mac_gamma,    1, H, false);
    w.mac_om_prol  = PackedTensor::Pack("mac_om_prol",  wp + ws.off_mac_om_prol,  1, H, false);
    w.mac_gam_prol = PackedTensor::Pack("mac_gam_prol", wp + ws.off_mac_gam_prol, 1, H, false);
  }

  if (g.IsBilinear()) {
    w.W_from = PackedTensor::Pack("W_from", wp + ws.off_wfrom, g.pol_rank, D, true);
    w.W_to   = PackedTensor::Pack("W_to",   wp + ws.off_wto,   g.pol_rank, D, true);
    w.W_bf   = PackedTensor::Pack("W_bf",   wp + ws.off_wbf,   1, D, false);
    w.W_bt   = PackedTensor::Pack("W_bt",   wp + ws.off_wbt,   1, D, false);
  } else {
    w.W_pol = PackedTensor::Pack("W_pol", wp + ws.off_wpol, 1, D, false);
    w.U_pol = PackedTensor::Pack("U_pol", wp + ws.off_upol, g.pol_rank, D, true);
    w.V_pol = PackedTensor::Pack("V_pol", wp + ws.off_vpol, g.pol_rank, D, true);
    w.V_gap = PackedTensor::Pack("V_gap", wp + ws.off_vgap, 1, g.pol_rank * g.C_in, false);
    w.b_pol = PackedTensor::Pack("b_pol", wp + ws.off_bpol, 1, 1, false);
    if (g.HasPass()) {
      w.W_pass     = PackedTensor::Pack("W_pass",     wp + ws.off_wpass,     1, D, false);
      w.W_pass_gap = PackedTensor::Pack("W_pass_gap", wp + ws.off_wpass_gap, 1, g.C_in, false);
      w.b_pass     = PackedTensor::Pack("b_pass",     wp + ws.off_bpass,     1, 1, false);
    }
  }

  const int feat_dim = 2 * D + g.C_in;
  if (ws.val_head_mode == 1) {
    w.W_wdl = PackedTensor::Pack("W_wdl", wp + ws.off_wwdl, 3, feat_dim, true);
    w.b_wdl = PackedTensor::Pack("b_wdl", wp + ws.off_bwdl, 1, 3, false);
  } else if (ws.val_head_mode == 2) {
    w.W_vh  = PackedTensor::Pack("W_vh",  wp + ws.off_wvh,  ws.val_hid, feat_dim, true);
    w.b_vh  = PackedTensor::Pack("b_vh",  wp + ws.off_bvh,  1, ws.val_hid, false);
    w.W_wdl = PackedTensor::Pack("W_wdl", wp + ws.off_wwdl, 3, ws.val_hid, true);
    w.b_wdl = PackedTensor::Pack("b_wdl", wp + ws.off_bwdl, 1, 3, false);
  } else {
    w.W_val_mean = PackedTensor::Pack("W_val_mean", wp + ws.off_wval,         1, D, false);
    w.W_val_std  = PackedTensor::Pack("W_val_std",  wp + ws.off_wval + D,     1, D, false);
    w.W_val_gap  = PackedTensor::Pack("W_val_gap",  wp + ws.off_wval + 2 * D, 1, g.C_in, false);
    w.b_val      = PackedTensor::Pack("b_val",      wp + ws.off_bval,         1, 1, false);

    w.W_mar_mean = PackedTensor::Pack("W_mar_mean", wp + ws.off_wmar,         1, D, false);
    w.W_mar_std  = PackedTensor::Pack("W_mar_std",  wp + ws.off_wmar + D,     1, D, false);
    w.W_mar_gap  = PackedTensor::Pack("W_mar_gap",  wp + ws.off_wmar + 2 * D, 1, g.C_in, false);
    w.b_mar      = PackedTensor::Pack("b_mar",      wp + ws.off_bmar,         1, 1, false);
  }

  if (g.n_promo > 0) {
    w.W_promo = PackedTensor::Pack("W_promo", wp + ws.off_wpromo, g.n_promo, feat_dim, true);
    w.b_promo = PackedTensor::Pack("b_promo", wp + ws.off_bpromo, 1, g.n_promo, false);
    if (ws.promo_mode == 1) {
      w.W_promo_from = PackedTensor::Pack("W_promo_from", wp + ws.off_wpromo_from, g.n_promo, D, true);
      w.W_promo_to   = PackedTensor::Pack("W_promo_to",   wp + ws.off_wpromo_to,   g.n_promo, D, true);
    }
  }

  // Precompute per-head operators for FP32, legacy INT8, & Spec-02 FP16-ODE INT8
  w.fine_fp32 = ir_detail::BuildHeadPrecomp(
      H, w.mqk_abw.fp32.data(), w.mqk_ang.fp32.data(), w.v_scale.fp32.data(),
      w.r_V.fp32.data(), w.beta.fp32.data(), w.omega.fp32.data(), w.gamma.fp32.data(),
      w.om_mix.fp32.data(), w.gam_mix.fp32.data());
  w.fine_int8 = ir_detail::BuildHeadPrecomp(
      H, w.mqk_abw.dequant.data(), w.mqk_ang.dequant.data(), w.v_scale.dequant.data(),
      w.r_V.dequant.data(), w.beta.dequant.data(), w.omega.dequant.data(), w.gamma.dequant.data(),
      w.om_mix.dequant.data(), w.gam_mix.dequant.data());
  {
    auto abw16 = ir_detail::Fp16DequantVec(w.mqk_abw);
    auto ang16 = ir_detail::Fp16DequantVec(w.mqk_ang);
    auto vsc16 = ir_detail::Fp16DequantVec(w.v_scale);
    auto rv16  = ir_detail::Fp16DequantVec(w.r_V);
    auto bt16  = ir_detail::Fp16DequantVec(w.beta);
    auto om16  = ir_detail::Fp16DequantVec(w.omega);
    auto gm16  = ir_detail::Fp16DequantVec(w.gamma);
    auto omm16 = ir_detail::Fp16DequantVec(w.om_mix);
    auto gmm16 = ir_detail::Fp16DequantVec(w.gam_mix);
    w.fine_int8_fp16ode = ir_detail::BuildHeadPrecomp(
        H, abw16.data(), ang16.data(), vsc16.data(), rv16.data(),
        bt16.data(), om16.data(), gm16.data(), omm16.data(), gmm16.data());
  }

  if (ws.has_macro) {
    w.macro_fp32 = ir_detail::BuildHeadPrecomp(
        H, w.mac_mqk_abw.fp32.data(), w.mac_mqk_ang.fp32.data(), w.mac_v_scale.fp32.data(),
        w.mac_r_V.fp32.data(), w.mac_beta.fp32.data(), w.mac_omega.fp32.data(), w.mac_gamma.fp32.data(),
        w.mac_om_prol.fp32.data(), w.mac_gam_prol.fp32.data());
    w.macro_int8 = ir_detail::BuildHeadPrecomp(
        H, w.mac_mqk_abw.dequant.data(), w.mac_mqk_ang.dequant.data(), w.mac_v_scale.dequant.data(),
        w.mac_r_V.dequant.data(), w.mac_beta.dequant.data(), w.mac_omega.dequant.data(), w.mac_gamma.dequant.data(),
        w.mac_om_prol.dequant.data(), w.mac_gam_prol.dequant.data());
    auto abw16 = ir_detail::Fp16DequantVec(w.mac_mqk_abw);
    auto ang16 = ir_detail::Fp16DequantVec(w.mac_mqk_ang);
    auto vsc16 = ir_detail::Fp16DequantVec(w.mac_v_scale);
    auto rv16  = ir_detail::Fp16DequantVec(w.mac_r_V);
    auto bt16  = ir_detail::Fp16DequantVec(w.mac_beta);
    auto om16  = ir_detail::Fp16DequantVec(w.mac_omega);
    auto gm16  = ir_detail::Fp16DequantVec(w.mac_gamma);
    auto omp16 = ir_detail::Fp16DequantVec(w.mac_om_prol);
    auto gmp16 = ir_detail::Fp16DequantVec(w.mac_gam_prol);
    w.macro_int8_fp16ode = ir_detail::BuildHeadPrecomp(
        H, abw16.data(), ang16.data(), vsc16.data(), rv16.data(),
        bt16.data(), om16.data(), gm16.data(), omp16.data(), gmp16.data());
  }

  // Precompute relative-position LUTs
  ir.rel_bin_lut.resize(size_t(g.N) * g.N);
  for (int i = 0; i < g.N; ++i) {
    for (int j = 0; j < g.N; ++j) {
      ir.rel_bin_lut[size_t(i) * g.N + j] =
          uint16_t(SpinorRelBin(g.sym_mode, g.R, g.C, i / g.C, i % g.C, j / g.C, j % g.C));
    }
  }
  if (ws.has_macro && g.Nm > 0) {
    ir.macro_rel_bin_lut.resize(size_t(g.Nm) * g.Nm);
    for (int i = 0; i < g.Nm; ++i) {
      for (int j = 0; j < g.Nm; ++j) {
        ir.macro_rel_bin_lut[size_t(i) * g.Nm + j] =
            uint16_t(SpinorRelBin(g.macro_sym_mode, g.Rm, g.Cm, i / g.Cm, i % g.Cm, j / g.Cm, j % g.Cm));
      }
    }
  }

  // Exact parameter & INT8+fp16sc (+ FP16 ODE/A_teth for .mgv4) byte accounting
  int np = ws.total_params;
  int ns = 0;
  size_t nb = 0;
  auto acc = [&](const PackedTensor& t) {
    ns += t.NumScales();
    nb += t.Int8Bytes();
  };
  auto acc_fp16 = [&](const PackedTensor& t) {
    nb += size_t(t.Size()) * 2u;
  };
  for (const auto& fl : ir.frozen) {
    np += fl.spec.total_params;
    ns += fl.NumScales();
    nb += fl.Int8Bytes();
  }
  if (ir.has_cand) {
    np += ir.cand.spec.total_params;
    ns += ir.cand.NumScales();
    nb += ir.cand.Int8Bytes();
  }
  acc(w.W_in); acc(w.b_in);
  for (const auto& wsock : w.W_sock) acc(wsock);
  if (is_v4) {
    acc_fp16(w.mqk_abw); acc_fp16(w.mqk_ang); acc_fp16(w.v_scale); acc_fp16(w.r_V);
    acc_fp16(w.beta); acc_fp16(w.omega); acc_fp16(w.gamma);
  } else {
    acc(w.mqk_abw); acc(w.mqk_ang); acc(w.v_scale); acc(w.r_V);
    acc(w.beta); acc(w.omega); acc(w.gamma);
  }
  if (ws.erel_rank > 0) { acc(w.U_erel); acc(w.V_erel); }
  else                  { acc(w.E_rel); }

  if (ws.tether_mode == 0 && G_mlp == 1) {
    acc(w.W_up);
  } else {
    acc(w.W_up_cur);
    if (ws.tether_mode == 1) {
      acc_fp16(w.A_teth);
      if (ws.tether_rank > 0) { acc(w.U_s0); acc(w.V_s0); }
    } else {
      acc(w.W_up_s0);
    }
  }
  acc(w.b_up); acc(w.W_dn); acc(w.b_dn);
  if (ws.mlp_cross_rank > 0) { acc(w.V_c); acc(w.b_c); acc(w.U_c); }
  if (is_v4) { acc_fp16(w.om_mix); acc_fp16(w.gam_mix); }
  else       { acc(w.om_mix); acc(w.gam_mix); }

  if (ws.has_macro) {
    if (is_v4) {
      acc_fp16(w.mac_mqk_abw); acc_fp16(w.mac_mqk_ang); acc_fp16(w.mac_v_scale); acc_fp16(w.mac_r_V);
      acc(w.mac_E_rel);
      acc_fp16(w.mac_beta); acc_fp16(w.mac_omega); acc_fp16(w.mac_gamma);
      acc_fp16(w.mac_om_prol); acc_fp16(w.mac_gam_prol);
    } else {
      acc(w.mac_mqk_abw); acc(w.mac_mqk_ang); acc(w.mac_v_scale); acc(w.mac_r_V); acc(w.mac_E_rel);
      acc(w.mac_beta); acc(w.mac_omega); acc(w.mac_gamma); acc(w.mac_om_prol); acc(w.mac_gam_prol);
    }
  }
  if (g.IsBilinear()) {
    acc(w.W_from); acc(w.W_to); acc(w.W_bf); acc(w.W_bt);
  } else {
    acc(w.W_pol); acc(w.U_pol); acc(w.V_pol); acc(w.V_gap); acc(w.b_pol);
    if (g.HasPass()) { acc(w.W_pass); acc(w.W_pass_gap); acc(w.b_pass); }
  }
  if (ws.val_head_mode == 1) {
    acc(w.W_wdl); acc(w.b_wdl);
  } else if (ws.val_head_mode == 2) {
    acc(w.W_vh); acc(w.b_vh); acc(w.W_wdl); acc(w.b_wdl);
  } else {
    acc(w.W_val_mean); acc(w.W_val_std); acc(w.W_val_gap); acc(w.b_val);
    acc(w.W_mar_mean); acc(w.W_mar_std); acc(w.W_mar_gap); acc(w.b_mar);
  }
  if (g.n_promo > 0) {
    acc(w.W_promo); acc(w.b_promo);
    if (ws.promo_mode == 1) { acc(w.W_promo_from); acc(w.W_promo_to); }
  }

  ir.total_params = np;
  ir.total_int8_scales = ns;
  ir.total_int8_bytes = nb;
  return ir;
}

inline SpinorModelIR LoadMgV4(const std::string& path) { return LoadMgV3(path); }
inline SpinorModelIR LoadSpinorCheckpoint(const std::string& path) { return LoadMgV3(path); }

// -----------------------------------------------------------------------------
// Golden Reference Evaluators (FP32 & Exact Per-Row INT8+FP16-Scale)
// -----------------------------------------------------------------------------
inline void EvalReferenceFP32Float(const SpinorModelIR& ir, const float* planes_chw_f32, int B,
                                   float* out_logits, float* out_val,
                                   float* out_mar = nullptr, float* out_promo = nullptr,
                                   bool unscale_margin = false) {
  ir_detail::EvalReferenceImpl(ir, planes_chw_f32, B, false, out_logits, out_val,
                               out_mar, out_promo, unscale_margin);
}

inline void EvalReferenceINT8Float(const SpinorModelIR& ir, const float* planes_chw_f32, int B,
                                   float* out_logits, float* out_val,
                                   float* out_mar = nullptr, float* out_promo = nullptr,
                                   bool unscale_margin = false) {
  ir_detail::EvalReferenceImpl(ir, planes_chw_f32, B, true, out_logits, out_val,
                               out_mar, out_promo, unscale_margin);
}

inline void EvalReferenceFP32(const SpinorModelIR& ir, const uint8_t* planes_chw_u8, int B,
                              float* out_logits, float* out_val,
                              float* out_mar = nullptr, float* out_promo = nullptr,
                              bool unscale_margin = false) {
  const size_t n = size_t(B) * size_t(ir.game.C_in) * size_t(ir.game.N);
  std::vector<float> f(n);
  for (size_t i = 0; i < n; ++i) f[i] = float(planes_chw_u8[i]);
  ir_detail::EvalReferenceImpl(ir, f.data(), B, false, out_logits, out_val,
                               out_mar, out_promo, unscale_margin);
}

inline void EvalReferenceINT8(const SpinorModelIR& ir, const uint8_t* planes_chw_u8, int B,
                              float* out_logits, float* out_val,
                              float* out_mar = nullptr, float* out_promo = nullptr,
                              bool unscale_margin = false) {
  const size_t n = size_t(B) * size_t(ir.game.C_in) * size_t(ir.game.N);
  std::vector<float> f(n);
  for (size_t i = 0; i < n; ++i) f[i] = float(planes_chw_u8[i]);
  ir_detail::EvalReferenceImpl(ir, f.data(), B, true, out_logits, out_val,
                               out_mar, out_promo, unscale_margin, false);
}

// Spec 02 §1 Guard: Per-Row INT8 matrices + IEEE FP16 32*H ODE/SO(3) dynamics scalars!
inline void EvalReferenceINT8_FP16ODEFloat(const SpinorModelIR& ir, const float* planes_chw_f32, int B,
                                           float* out_logits, float* out_val,
                                           float* out_mar = nullptr, float* out_promo = nullptr,
                                           bool unscale_margin = false) {
  ir_detail::EvalReferenceImpl(ir, planes_chw_f32, B, true, out_logits, out_val,
                               out_mar, out_promo, unscale_margin, true);
}

inline void EvalReferenceINT8_FP16ODE(const SpinorModelIR& ir, const uint8_t* planes_chw_u8, int B,
                                      float* out_logits, float* out_val,
                                      float* out_mar = nullptr, float* out_promo = nullptr,
                                      bool unscale_margin = false) {
  const size_t n = size_t(B) * size_t(ir.game.C_in) * size_t(ir.game.N);
  std::vector<float> f(n);
  for (size_t i = 0; i < n; ++i) f[i] = float(planes_chw_u8[i]);
  ir_detail::EvalReferenceImpl(ir, f.data(), B, true, out_logits, out_val,
                               out_mar, out_promo, unscale_margin, true);
}

// Drop-in IEvaluator adapter backed by the Golden Reference Oracle
class SpinorReferenceEvaluator final : public IEvaluator {
 public:
  explicit SpinorReferenceEvaluator(const SpinorModelIR& ir, bool use_int8 = false, int max_batch = 64)
      : ir_(ir), use_int8_(use_int8), spec_(ir.ToEvalSpec(max_batch)) {}

  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override { return use_int8_ ? "Ref-INT8" : "Ref-FP32"; }

  void EvalBatch(const uint8_t* planes_u8, int B,
                 float* out_logits, float* out_val,
                 float* out_mar = nullptr, float* out_promo = nullptr) override {
    if (use_int8_) EvalReferenceINT8(ir_, planes_u8, B, out_logits, out_val, out_mar, out_promo);
    else           EvalReferenceFP32(ir_, planes_u8, B, out_logits, out_val, out_mar, out_promo);
  }

  void EvalBatchFloat(const float* planes_f32, int B,
                      float* out_logits, float* out_val,
                      float* out_mar = nullptr, float* out_promo = nullptr) override {
    if (use_int8_) EvalReferenceINT8Float(ir_, planes_f32, B, out_logits, out_val, out_mar, out_promo);
    else           EvalReferenceFP32Float(ir_, planes_f32, B, out_logits, out_val, out_mar, out_promo);
  }

 private:
  const SpinorModelIR& ir_;
  bool use_int8_ = false;
  EvalSpec spec_{};
};

}  // namespace spinor_turbo

// SpinorFlow IR v2: `.ctrl1` (`type 12: mobius_s2` + `2D Loxo-Rel`) importer & reference oracle
#include "mobius_ir.h"
