#pragma once

// =============================================================================
// SpinorFlow v2 :: Unified Multi-Scale IR, Generic W-Cycle & Stencil Primitives,
//                  Exact Scale-Regime Planner, & Reference Oracles (`ir.h`)
//
//   Unifies SpinorFlow v1 (`.mgv3` / `.mgv4` LLG `types 0..11`) AND SpinorFlow v2
//   (`.ctrl1` `types 7: hybrid_conv_vit`, `12: mobius_s2`, `13: poincare_h3`,
//    `14: poincare_wcycle`, `15: poincare_wcycle_l2`) with:
//     - Arbitrary multi-layer depth `L >= 1` (weight-tied `L=1` AND untied `L>1`)
//     - Arbitrary geometry & dimensions `(R, C, N, M, C_in, D, H, d_h_attn, d_ff, se_r, K)`
//     - First-class Topology descriptors (`Grid2D`, `Hex2D`, `Seq1D`, `GraphSparse`, `WCycle`)
//     - Generic symmetry-preserving W-Cycle coarsener (`BuildGenericMacroGrid`)
//     - 0-parameter orthonormal analytical 5x5 DW5 stencil bank (`BuildDw5StencilBasis`)
//     - Quantitative Scale-Regime Planner (`PlanExecutionRegime`) automatically routing:
//         * GPU Regime A : Single-CTA Persistent-SMEM PTX (`L==1`, `SMEM <= optin_cap`)
//         * GPU Regime B : Multi-CTA Tiled / FlashAttention + GEMM (`L>1` or `SMEM > cap`)
//         * GPU Regime C : HBM-Streaming Split-K / KV-Cache (`weights > 4 * L2`)
//         * CPU Regime 1 : Embedded Zero-Heap L1/L2 AVX2+VNNI Codegen (`<= 512 KiB`)
//         * CPU Regime 2 : Aligned Heap-Arena `(MC, NC, KC)` L1/L2 Cache-Blocked Runtime
//
//   100% self-contained C++20 & nvcc-safe (zero SIMD/CUDA header dependencies).
// =============================================================================

#include "eval_interface.h"
#include "fusion_ir.h"

#if __has_include("spinor_ir.h")
#include "spinor_ir.h"
#define SPINORFLOW_HAS_LEGACY_V1_IR 1
#else
#define SPINORFLOW_HAS_LEGACY_V1_IR 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace spinor_turbo {

#if !SPINORFLOW_HAS_LEGACY_V1_IR
// Standalone fallback definitions when `ir.h` is compiled without `spinor_ir.h`.
enum RelSymMode : int {
  kSymD4              = 0,
  kSymHexC2           = 1,
  kSymSignedRowAbsCol = 2,
};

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
    if (sdr < 0 || (sdr == 0 && sdc < 0)) { sdr = -sdr; sdc = -sdc; }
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

inline uint16_t FloatToFp16Bits(float x) noexcept {
  uint32_t f = 0;
  std::memcpy(&f, &x, sizeof(f));
  const uint32_t sign = (f >> 16) & 0x8000u;
  const uint32_t exp  = (f >> 23) & 0xFFu;
  const uint32_t mant = f & 0x7FFFFFu;
  if (exp == 0xFFu) return (mant == 0) ? uint16_t(sign | 0x7BFFu) : uint16_t(sign | 0x7E00u);
  int exp16 = int(exp) - 127 + 15;
  if (exp16 >= 31) return uint16_t(sign | 0x7BFFu);
  if (exp16 <= 0) {
    if (exp16 < -10) return uint16_t(sign);
    const uint32_t sig = mant | 0x800000u;
    const int shift = 14 - exp16;
    uint32_t h_mant = sig >> shift;
    const uint32_t rem = sig & ((1u << shift) - 1u);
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
    if (mant == 0) f = sign;
    else { float v = std::ldexp(float(mant), -24); return (sign != 0) ? -v : v; }
  } else if (exp == 31) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + 127u - 15u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

struct PackedTensor {
  std::string name;
  int rows = 0;
  int cols = 0;
  bool per_row = false;
  std::vector<float>    fp32;
  std::vector<uint16_t> fp16;
  std::vector<int8_t>   int8;
  std::vector<uint16_t> scales_fp16;
  std::vector<float>    scales_f32;
  std::vector<float>    dequant;

  int Size() const noexcept { return rows * cols; }
  int NumScales() const noexcept { return int(scales_f32.size()); }
  size_t Int8Bytes() const noexcept { return int8.size() + scales_fp16.size() * 2u; }
  bool Empty() const noexcept { return fp32.empty(); }

  static PackedTensor Pack(const std::string& nm, const float* src, int r, int c, bool is_2d_mat) {
    PackedTensor t;
    t.name = nm; t.rows = r; t.cols = c;
    const int n = r * c;
    if (n <= 0 || !src) return t;
    t.per_row = is_2d_mat && (r > 1) && (c >= 4);
    t.fp32.assign(src, src + n);
    t.fp16.resize(static_cast<size_t>(n));
    t.int8.resize(static_cast<size_t>(n));
    t.dequant.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) t.fp16[size_t(i)] = FloatToFp16Bits(src[i]);
    auto qspan = [&](const float* in_ptr, int8_t* q_out, float* dq_out, int len,
                     uint16_t& s16_out, float& s32_out) {
      float amax = 0.0f;
      for (int i = 0; i < len; ++i) amax = std::max(amax, std::fabs(in_ptr[i]));
      if (amax <= 1e-12f) {
        s16_out = 0u; s32_out = 0.0f;
        for (int i = 0; i < len; ++i) { q_out[i] = 0; dq_out[i] = 0.0f; }
        return;
      }
      uint16_t s16 = FloatToFp16Bits(amax / 127.0f);
      float s32 = Fp16BitsToFloat(s16);
      if (s32 <= 0.0f) { s16 = 0x0001u; s32 = Fp16BitsToFloat(s16); }
      s16_out = s16; s32_out = s32;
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
        qspan(src + size_t(row) * c, t.int8.data() + size_t(row) * c,
              t.dequant.data() + size_t(row) * c, c, t.scales_fp16[size_t(row)], t.scales_f32[size_t(row)]);
      }
    } else {
      t.scales_fp16.resize(1); t.scales_f32.resize(1);
      qspan(src, t.int8.data(), t.dequant.data(), n, t.scales_fp16[0], t.scales_f32[0]);
    }
    return t;
  }
};

struct SpinorGameSpec {
  uint32_t game_id = kGameGo9;
  std::string name = "go9";
  int R = 9, C = 9, N = 81;
  int Rm = 3, Cm = 3, Nm = 9;
  int C_in = 4;
  int sym_mode = kSymD4;
  int macro_sym_mode = kSymD4;
  int rel_bins = 45;
  int macro_rel_bins = 0;
  uint32_t policy_mode = kPolicyPerSitePass;
  int pol_rank = 8;
  int n_actions = 82;
  int n_promo = 0;
  uint32_t promo_mode = 0u;
  float margin_scale = 1.0f;

  int HasPass() const noexcept { return (policy_mode == kPolicyPerSitePass) ? 1 : 0; }
  bool IsBilinear() const noexcept { return policy_mode == kPolicyBilinear; }
  int PromoFloats() const noexcept {
    return (promo_mode == 1u && n_promo > 0) ? (2 * N * n_promo) : n_promo;
  }
  EvalSpec ToEvalSpec(int max_batch = 64) const noexcept {
    EvalSpec s;
    s.game_id = game_id; s.policy_mode = policy_mode;
    s.R = R; s.C = C; s.N = N; s.C_in = C_in;
    s.n_actions = n_actions; s.n_promo = n_promo; s.promo_mode = promo_mode;
    s.pol_rank = pol_rank; s.max_batch = max_batch;
    return s;
  }
};
#endif  // !SPINORFLOW_HAS_LEGACY_V1_IR

// =============================================================================
// 1. Unified Architecture, Topology, and Multi-Scale Execution Regime Constants
// =============================================================================
constexpr uint32_t kUnifiedTypeHybridConvVit    = 7u;
constexpr uint32_t kUnifiedTypeMobiusS2         = 12u;
constexpr uint32_t kUnifiedTypePoincareH3       = 13u;
constexpr uint32_t kUnifiedTypePoincareWCycle   = 14u;
constexpr uint32_t kUnifiedTypePoincareWCycleL2 = 15u;

constexpr uint32_t kUnifiedFlagStem3x3     = 1u;
constexpr uint32_t kUnifiedFlagPrequant    = 2u;
constexpr uint32_t kUnifiedFlagOptMp2s     = 4u;
constexpr uint32_t kUnifiedFlagLoxoRel2D   = 8u;

constexpr float kUnifiedS0Eps          = 1e-8f;
constexpr float kUnifiedPoincareCMax   = 0.25f;
constexpr float kUnifiedPoincareDamp   = 0.15f;
constexpr float kUnifiedPoincareRStep  = 0.60f;
constexpr float kUnifiedPoincareInvR2  = 25.0f / 9.0f;
constexpr int   kUnifiedWCycleKm       = 4;

enum class IrFormat : uint32_t {
  kLegacyMgV3V4 = 0u,
  kUnifiedCtrl1 = 1u,
};

enum class TopologyKind : uint32_t {
  kGrid2D      = 0u,  // 2D rectangular lattice (D4 / HFlip / 2D Euclidean Loxo-Rel)
  kHex2D       = 1u,  // 6-neighbor triangular/hex lattice (C2 / Hex-metric Loxo-Rel)
  kSeq1D       = 2u,  // 1D sequence (R == 1, C == N; 1D distance / Loxo-Rel)
  kGraphSparse = 3u,  // General sparse graph (CSR adjacency descriptor)
  kWCycle      = 4u,  // Two-level fine+coarse Poincaré W-Cycle hierarchy
};

inline const char* TopologyName(TopologyKind t) noexcept {
  switch (t) {
    case TopologyKind::kGrid2D:      return "grid_2d";
    case TopologyKind::kHex2D:       return "hex_2d";
    case TopologyKind::kSeq1D:       return "seq_1d";
    case TopologyKind::kGraphSparse: return "graph_sparse";
    case TopologyKind::kWCycle:      return "wcycle_2level";
    default:                         return "unknown";
  }
}

enum class GpuRegime : uint32_t {
  kRegimeA_SingleCtaPersistentSmem = 0u,  // L==1, SMEM <= optin_cap, weights <= L2
  kRegimeB_MultiCtaTiledFlash      = 1u,  // L>1 or SMEM > optin_cap, weights <= 4*L2
  kRegimeC_HbmStreamingSplitK      = 2u,  // weights > 4*L2 (100 MB .. 10 GB scale)
};

inline const char* GpuRegimeName(GpuRegime r) noexcept {
  switch (r) {
    case GpuRegime::kRegimeA_SingleCtaPersistentSmem: return "RegimeA_SingleCtaPersistentSmem";
    case GpuRegime::kRegimeB_MultiCtaTiledFlash:      return "RegimeB_MultiCtaTiledFlash";
    case GpuRegime::kRegimeC_HbmStreamingSplitK:      return "RegimeC_HbmStreamingSplitK";
    default:                                          return "Unknown";
  }
}

enum class CpuRegime : uint32_t {
  kRegime1_L1L2EmbeddedCodegen   = 0u,  // L==1, weights <= 512 KiB, workspace <= 256 KiB
  kRegime2_L2CacheBlockedRuntime = 1u,  // L>1 or weights > 512 KiB or workspace > 256 KiB
};

inline const char* CpuRegimeName(CpuRegime r) noexcept {
  switch (r) {
    case CpuRegime::kRegime1_L1L2EmbeddedCodegen:   return "Regime1_L1L2EmbeddedCodegen";
    case CpuRegime::kRegime2_L2CacheBlockedRuntime: return "Regime2_L2CacheBlockedRuntime";
    default:                                        return "Unknown";
  }
}

inline const char* UnifiedArchName(uint32_t ctrl_type) noexcept {
  switch (ctrl_type) {
    case 0u:  return "wt_relvit";
    case 1u:  return "untied_relvit";
    case 2u:  return "resnet_se";
    case 3u:  return "wt_resnet_se";
    case 4u:  return "llg_relvit";
    case 5u:  return "llg_resnet_se";
    case 6u:  return "spinor_max";
    case 7u:  return "hybrid_conv_vit";
    case 8u:  return "weyl_spinor_max";
    case 9u:  return "s7_spinor_max";
    case 10u: return "floquet_s2_spinor";
    case 11u: return "cayley_res_spinor";
    case 12u: return "mobius_s2";
    case 13u: return "poincare_h3";
    case 14u: return "poincare_wcycle";
    case 15u: return "poincare_wcycle_l2";
    default:  return "unknown";
  }
}

// =============================================================================
// 2. Hardware Profiles & Exact Multi-Scale Execution Regime Planner
// =============================================================================
struct GpuHardwareProfile {
  std::string arch             = "sm_89";
  int sm_version               = 89;
  int num_sms                  = 128;
  size_t max_optin_smem_bytes  = 101376u;    // 99 KiB on Ada sm_89
  size_t l1_smem_unified_bytes = 131072u;    // 128 KiB unified SRAM on sm_89
  size_t l2_bytes              = 75497472u;  // 72 MiB L2 on RTX 4090
  double tc_fp16_tflops        = 165.2;
  double hbm_gbs               = 1008.0;

  static GpuHardwareProfile Sm80() {
    return GpuHardwareProfile{"sm_80", 80, 108, 166912u, 196608u, 41943040u, 312.0, 1935.0};
  }
  static GpuHardwareProfile Sm86() {
    return GpuHardwareProfile{"sm_86", 86, 82, 101376u, 131072u, 6291456u, 71.0, 936.0};
  }
  static GpuHardwareProfile Sm89() {
    return GpuHardwareProfile{"sm_89", 89, 128, 101376u, 131072u, 75497472u, 165.2, 1008.0};
  }
  static GpuHardwareProfile Sm90() {
    return GpuHardwareProfile{"sm_90", 90, 132, 232448u, 262144u, 52428800u, 495.0, 3350.0};
  }
  static GpuHardwareProfile Sm120() {
    // Blackwell consumer GB202 (RTX 5090): 170 SMs, 99 KiB opt-in SMEM (128 KiB unified),
    // 96 MiB L2 cache, 1,792 GB/s GDDR7, native FP16/FP8/NVFP4 Tensor Cores.
    return GpuHardwareProfile{"sm_120", 120, 170, 101376u, 131072u, 100663296u, 209.5, 1792.0};
  }
  static GpuHardwareProfile FromArch(const std::string& arch_name) {
    if (arch_name == "sm_80") return Sm80();
    if (arch_name == "sm_86") return Sm86();
    if (arch_name == "sm_90") return Sm90();
    if (arch_name == "sm_120" || arch_name == "sm_120a") return Sm120();
    return Sm89();
  }
};

struct CpuHardwareProfile {
  std::string isa_name      = "x86_64_avx2_vnni";
  size_t l1d_bytes          = 49152u;     // 48 KiB L1d (Raptor Cove / Golden Cove)
  size_t l2_bytes           = 2097152u;   // 2 MiB per P-core L2
  size_t l3_bytes           = 37748736u;  // 36 MiB L3
  bool has_avx2_fma         = true;
  bool has_avx_vnni         = true;
  bool has_avx512           = false;
  bool has_arm_neon         = false;

  static CpuHardwareProfile Avx2Vnni() { return CpuHardwareProfile{}; }
  static CpuHardwareProfile Avx512() {
    return CpuHardwareProfile{"x86_64_avx512", 49152u, 2097152u, 37748736u, true, true, true, false};
  }
  static CpuHardwareProfile Zen5Avx512() {
    return CpuHardwareProfile{"x86_64_zen5_avx512", 49152u, 1048576u, 100663296u, true, true, true, false};
  }
  static CpuHardwareProfile ArmNeon() {
    return CpuHardwareProfile{"arm64_neon", 65536u, 4194304u, 33554432u, false, false, false, true};
  }
  static CpuHardwareProfile PortableScalar() {
    return CpuHardwareProfile{"portable_scalar", 32768u, 1048576u, 16777216u, false, false, false, false};
  }
};

struct ModelShapeDescriptor {
  IrFormat format        = IrFormat::kUnifiedCtrl1;
  uint32_t ctrl_type     = kUnifiedTypePoincareWCycleL2;
  TopologyKind topology  = TopologyKind::kWCycle;
  int R                  = 8;
  int C                  = 8;
  int N                  = 64;
  int M                  = 16;  // coarse macro nodes (0 if non-W-Cycle)
  int C_in               = 18;
  int D                  = 60;
  int H                  = 6;
  int dh                 = 8;
  int d_ff               = 150;
  int se_r               = 16;
  int L                  = 1;
  int K                  = 8;
  int K_m                = 4;
  int val_hid            = 16;
  int pol_rank           = 16;
  int n_promo            = 4;
  bool use_loxo_rel      = false;
  size_t weight_bytes_i8 = 0u;
  double flops_per_sample = 0.0;
};

struct ScaleRegimePlan {
  GpuRegime gpu_regime           = GpuRegime::kRegimeA_SingleCtaPersistentSmem;
  CpuRegime cpu_regime           = CpuRegime::kRegime1_L1L2EmbeddedCodegen;
  size_t single_cta_smem_bytes   = 0u;
  size_t cpu_workspace_bytes     = 0u;
  size_t weight_bytes_int8       = 0u;
  size_t weight_bytes_fp16       = 0u;
  size_t attn_table_bytes        = 0u;
  int h_chunk                    = 4;
  bool t0_in_smem                = false;
  bool mcur_in_smem              = false;
  int l1_carveout_pct            = 50;
  int estimated_ctas_per_sm      = 1;
  bool has_compiled_sm89_kernel  = false;
  bool use_streaming_attention   = false;
  // Recommended cache-blocking tiles
  int cpu_tile_mc                = 48;
  int cpu_tile_nc                = 64;
  int cpu_tile_kc                = 64;
  int gpu_tile_bm                = 64;
  int gpu_tile_bn                = 64;
  int gpu_tile_bk                = 32;
  std::string gpu_reason;
  std::string cpu_reason;

  std::string ToJson() const {
    std::ostringstream os;
    os << "{"
       << "\"gpu_regime\":\"" << GpuRegimeName(gpu_regime) << "\","
       << "\"cpu_regime\":\"" << CpuRegimeName(cpu_regime) << "\","
       << "\"single_cta_smem_bytes\":" << single_cta_smem_bytes << ","
       << "\"cpu_workspace_bytes\":" << cpu_workspace_bytes << ","
       << "\"weight_bytes_int8\":" << weight_bytes_int8 << ","
       << "\"weight_bytes_fp16\":" << weight_bytes_fp16 << ","
       << "\"attn_table_bytes\":" << attn_table_bytes << ","
       << "\"h_chunk\":" << h_chunk << ","
       << "\"t0_in_smem\":" << (t0_in_smem ? "true" : "false") << ","
       << "\"mcur_in_smem\":" << (mcur_in_smem ? "true" : "false") << ","
       << "\"l1_carveout_pct\":" << l1_carveout_pct << ","
       << "\"estimated_ctas_per_sm\":" << estimated_ctas_per_sm << ","
       << "\"has_compiled_sm89_kernel\":" << (has_compiled_sm89_kernel ? "true" : "false") << ","
       << "\"use_streaming_attention\":" << (use_streaming_attention ? "true" : "false") << ","
       << "\"cpu_tiles\":{\"MC\":" << cpu_tile_mc << ",\"NC\":" << cpu_tile_nc << ",\"KC\":" << cpu_tile_kc << "},"
       << "\"gpu_tiles\":{\"BM\":" << gpu_tile_bm << ",\"BN\":" << gpu_tile_bn << ",\"BK\":" << gpu_tile_bk << "},"
       << "\"gpu_reason\":\"" << gpu_reason << "\","
       << "\"cpu_reason\":\"" << cpu_reason << "\""
       << "}";
    return os.str();
  }
};

namespace unified_detail {

inline size_t Align16(size_t x) noexcept { return (x + 15u) & ~size_t(15u); }

inline size_t EstimateInt8BytesFromShape(const ModelShapeDescriptor& s) noexcept {
  if (s.weight_bytes_i8 > 0u) return s.weight_bytes_i8;
  const size_t D   = size_t(std::max(1, s.D));
  const size_t Da  = size_t(std::max(1, s.H * s.dh));
  const size_t df  = size_t(std::max(1, s.d_ff));
  const size_t ser = size_t(std::max(0, s.se_r));
  const size_t L   = size_t(std::max(1, s.L));
  const size_t blk_p =
      D * 25u + D * D + 3u * Da * D + D * Da +
      ser * 2u * D + 2u * D * ser + 2u * df * D + D * df;
  const size_t tot_p = D * size_t(std::max(1, s.C_in)) + L * blk_p + 4u * D * size_t(std::max(1, s.K));
  return tot_p + (tot_p / 32u);
}

inline bool MatchesCompiledSm89Table(const ModelShapeDescriptor& s) noexcept {
  if (s.L != 1 || s.dh != 8) return false;
  const bool is_wcycle_l2 = (s.ctrl_type == kUnifiedTypePoincareWCycleL2);
  const bool is_supported_arch =
      (s.ctrl_type == kUnifiedTypeHybridConvVit || s.ctrl_type == kUnifiedTypeMobiusS2 ||
       s.ctrl_type == kUnifiedTypePoincareH3 || is_wcycle_l2);
  if (!is_supported_arch) return false;
  if (!is_wcycle_l2 && s.R == 9  && s.C == 9  && s.D == 30  && s.H == 3  && s.se_r == 12) return true;
  if (                 s.R == 9  && s.C == 9  && s.D == 48  && s.H == 4  && s.se_r == 16) return true;
  if (!is_wcycle_l2 && s.R == 9  && s.C == 9  && s.D == 96  && s.H == 8  && s.se_r == 24) return true;
  if (!is_wcycle_l2 && s.R == 11 && s.C == 11 && s.D == 30  && s.H == 3  && s.se_r == 12) return true;
  if (                 s.R == 11 && s.C == 11 && s.D == 48  && s.H == 4  && s.se_r == 16) return true;
  if (!is_wcycle_l2 && s.R == 8  && s.C == 8  && s.D == 48  && s.H == 4  && s.se_r == 16) return true;
  if (                 s.R == 8  && s.C == 8  && s.D == 60  && s.H == 6  && s.se_r == 16) return true;
  if (                 s.R == 8  && s.C == 8  && s.D == 96  && s.H == 8  && s.se_r == 24) return true;
  if (                 s.R == 8  && s.C == 8  && s.D == 144 && s.H == 12 && s.se_r == 32) return true;
  return false;
}

}  // namespace unified_detail

// Exact Scale-Regime Planner matching `mobius_fused_ptx.cuh::FusedSmemLayout` to the byte!
inline ScaleRegimePlan PlanExecutionRegime(
    const ModelShapeDescriptor& s,
    const GpuHardwareProfile& gpu = GpuHardwareProfile::Sm89(),
    const CpuHardwareProfile& cpu = CpuHardwareProfile::Avx2Vnni()) noexcept {
  ScaleRegimePlan plan;
  const int N        = std::max(1, s.N);
  const int D        = std::max(1, s.D);
  const int H        = std::max(1, s.H);
  const int dh       = std::max(1, s.dh);
  const int df       = std::max(1, s.d_ff);
  const int Da       = H * dh;
  const int D_pad    = ((D + 15) / 16) * 16;
  const int u_stride = D_pad + 8;
  const int h_stride = (((df + 15) / 16) * 16) + 8;
  const int h_chunk  = (H >= 8 && (H % 4 == 0)) ? 4 : H;
  const int h_groups = std::max(1, H / std::max(1, h_chunk));
  const int da_chk   = h_chunk * dh;
  const int da_pad   = ((da_chk + 15) / 16) * 16;
  const int o_stride = da_pad + 8;
  const bool is_mob  = (s.ctrl_type == kUnifiedTypeMobiusS2);
  const bool is_wc   = (s.ctrl_type == kUnifiedTypePoincareWCycle || s.ctrl_type == kUnifiedTypePoincareWCycleL2);
  const int M_mac    = is_wc ? std::max(1, s.M) : 0;

  const bool t0_smem   = is_mob && !(D >= 144 || (N >= 81 && D >= 96));
  const bool mcur_smem = is_wc && (D < 144);

  size_t cur = 0u;
  cur = unified_detail::Align16(cur + size_t(N) * size_t(D) * sizeof(float));
  if (t0_smem)   cur = unified_detail::Align16(cur + size_t(N) * size_t(D) * 2u);
  if (mcur_smem) cur = unified_detail::Align16(cur + size_t(M_mac) * size_t(D) * sizeof(float));
  cur = unified_detail::Align16(cur + size_t(N) * size_t(u_stride) * 2u);
  cur = unified_detail::Align16(cur + size_t(std::max(1, s.C_in)) * sizeof(float));

  const size_t ysp_b  = unified_detail::Align16(size_t(N) * size_t(D_pad) * 2u);
  const size_t dw_b   = unified_detail::Align16(size_t(N) * size_t(u_stride) * 2u);
  const size_t qkv_b  = unified_detail::Align16(size_t(3 * da_chk) * size_t(N) * 2u);
  const size_t nju_b  = s.use_loxo_rel ? unified_detail::Align16(size_t(h_chunk * N) * 8u) : 0u;
  const size_t ochk_b = (h_groups > 1) ? unified_detail::Align16(size_t(N) * size_t(o_stride) * 2u) : 0u;
  const size_t mha_b  = qkv_b + nju_b + ochk_b;
  const size_t se_b   = unified_detail::Align16(size_t(4 * D + std::max(0, s.se_r)) * sizeof(float));
  const size_t sub_a  = ysp_b + std::max(dw_b, std::max(mha_b, se_b));
  const size_t sub_b  = unified_detail::Align16(size_t(N) * size_t(h_stride) * 2u);
  const size_t stem_b = unified_detail::Align16(size_t(N) * size_t(std::max(1, s.C_in)));
  const int aux_len   = std::max(1, std::max(s.val_hid, std::max(s.pol_rank, s.n_promo)));
  const size_t mcur_p = (is_wc && !mcur_smem)
      ? unified_detail::Align16(size_t(M_mac) * size_t(D) * sizeof(float))
      : 0u;
  const size_t ro_b   = mcur_p + unified_detail::Align16(size_t(3 * D + aux_len) * sizeof(float));
  size_t mac_b = 0u;
  if (is_wc) {
    mac_b = mcur_p
          + unified_detail::Align16(size_t(M_mac) * size_t(D_pad) * 2u)
          + unified_detail::Align16(size_t(3 * da_chk) * size_t(M_mac) * 2u)
          + unified_detail::Align16(size_t(M_mac) * size_t(o_stride) * 2u);
  }
  const size_t scratch_b = std::max(std::max(sub_a, sub_b), std::max(std::max(stem_b, ro_b), mac_b));
  plan.single_cta_smem_bytes = unified_detail::Align16(cur + scratch_b);
  plan.h_chunk               = h_chunk;
  plan.t0_in_smem            = t0_smem;
  plan.mcur_in_smem          = mcur_smem;
  plan.weight_bytes_int8     = unified_detail::EstimateInt8BytesFromShape(s);
  plan.weight_bytes_fp16     = plan.weight_bytes_int8 * 2u;

  // CPU per-sample workspace footprint (FP32 activations + attention buffers)
  const size_t n_pad = size_t(((N + 7) / 8) * 8);
  plan.cpu_workspace_bytes =
      sizeof(float) * (size_t(4 * D) * n_pad + size_t(3 * Da + Da) * n_pad + size_t(2 * df) * n_pad);
  plan.attn_table_bytes =
      size_t(H) * size_t(N) * n_pad * sizeof(float) * (s.use_loxo_rel ? 3u : 1u);
  plan.use_streaming_attention = (plan.attn_table_bytes > 524288u) || (N >= 160);
  plan.has_compiled_sm89_kernel = unified_detail::MatchesCompiledSm89Table(s);

  // Classify GPU execution regime
  if (plan.weight_bytes_int8 > gpu.l2_bytes * 4u) {
    plan.gpu_regime = GpuRegime::kRegimeC_HbmStreamingSplitK;
    plan.gpu_tile_bm = 128; plan.gpu_tile_bn = 128; plan.gpu_tile_bk = 32;
    plan.gpu_reason = "INT8 weights (" + std::to_string(plan.weight_bytes_int8 / 1048576u) +
                      " MiB) exceed 4x GPU L2 (" + std::to_string((gpu.l2_bytes * 4u) / 1048576u) +
                      " MiB); requires Regime C HBM-streaming Split-K + KV-cache.";
  } else if (s.L > 1 || plan.single_cta_smem_bytes > gpu.max_optin_smem_bytes) {
    plan.gpu_regime = GpuRegime::kRegimeB_MultiCtaTiledFlash;
    plan.gpu_tile_bm = (N >= 256) ? 128 : 64;
    plan.gpu_tile_bn = (D >= 256) ? 128 : 64;
    plan.gpu_tile_bk = 32;
    if (s.L > 1 && plan.single_cta_smem_bytes > gpu.max_optin_smem_bytes) {
      plan.gpu_reason = "Untied L=" + std::to_string(s.L) + " AND single-CTA SMEM (" +
                        std::to_string(plan.single_cta_smem_bytes) + " B) exceeds " + gpu.arch +
                        " opt-in cap (" + std::to_string(gpu.max_optin_smem_bytes) + " B); using Regime B Multi-CTA Tiled.";
    } else if (s.L > 1) {
      plan.gpu_reason = "Untied multi-layer stack L=" + std::to_string(s.L) +
                        " (> 1) requires Regime B Multi-CTA layer-by-layer tiled execution.";
    } else {
      plan.gpu_reason = "Single-CTA SMEM (" + std::to_string(plan.single_cta_smem_bytes) +
                        " B) exceeds " + gpu.arch + " opt-in cap (" +
                        std::to_string(gpu.max_optin_smem_bytes) + " B); using Regime B Multi-CTA Tiled.";
    }
  } else {
    plan.gpu_regime = GpuRegime::kRegimeA_SingleCtaPersistentSmem;
    plan.l1_carveout_pct = (plan.single_cta_smem_bytes > 46080u && plan.single_cta_smem_bytes <= 65536u) ? 50 : 100;
    plan.estimated_ctas_per_sm = (plan.single_cta_smem_bytes * 2u <= gpu.max_optin_smem_bytes && s.D <= 48) ? 2 : 1;
    plan.gpu_tile_bm = 16; plan.gpu_tile_bn = 8; plan.gpu_tile_bk = 16;
    plan.gpu_reason = "Fits single-CTA persistent SMEM (" + std::to_string(plan.single_cta_smem_bytes) +
                      " B <= " + std::to_string(gpu.max_optin_smem_bytes) + " B on " + gpu.arch +
                      ") and GPU L2; Regime A zero-spill PTX eligible" +
                      (plan.has_compiled_sm89_kernel ? " (precompiled kernel ready)." : " (parametric codegen/fallback).");
  }

  // Classify CPU execution regime & compute L1/L2 cache-blocking tiles
  constexpr size_t kEmbeddedWeightCap = 524288u;  // 512 KiB max for static constexpr header embedding
  constexpr size_t kEmbeddedWorkCap   = 262144u;  // 256 KiB max for stack workspace
  if (s.L == 1 && plan.weight_bytes_int8 <= kEmbeddedWeightCap && plan.cpu_workspace_bytes <= kEmbeddedWorkCap) {
    plan.cpu_regime = CpuRegime::kRegime1_L1L2EmbeddedCodegen;
    plan.cpu_tile_mc = 48;
    plan.cpu_tile_nc = std::min(N, 64);
    plan.cpu_tile_kc = 64;
    plan.cpu_reason = "L=1, weights (" + std::to_string(plan.weight_bytes_int8 / 1024u) +
                      " KiB <= 512 KiB) & workspace (" + std::to_string(plan.cpu_workspace_bytes / 1024u) +
                      " KiB <= 256 KiB) fit Regime 1 embedded zero-heap AVX2/VNNI codegen.";
  } else {
    plan.cpu_regime = CpuRegime::kRegime2_L2CacheBlockedRuntime;
    // Size KC & MC so packed weight panel MC * KC * 4B fits comfortably in ~50% of L1d!
    const size_t l1_half = std::max<size_t>(16384u, cpu.l1d_bytes / 2u);
    plan.cpu_tile_kc = (D >= 256) ? 64 : ((D >= 128) ? 64 : std::max(16, D));
    int mc_target = int(l1_half / (size_t(plan.cpu_tile_kc) * sizeof(float)));
    mc_target = std::clamp((mc_target / 6) * 6, 24, 96);
    plan.cpu_tile_mc = mc_target;
    plan.cpu_tile_nc = (N >= 256) ? 64 : ((N >= 64) ? 64 : N);
    plan.cpu_reason = "Multi-layer (L=" + std::to_string(s.L) + ") or footprint (weights=" +
                      std::to_string(plan.weight_bytes_int8 / 1024u) + " KiB, work=" +
                      std::to_string(plan.cpu_workspace_bytes / 1024u) +
                      " KiB) selects Regime 2 aligned heap-arena L1/L2 cache-blocked runtime.";
  }
  return plan;
}

// =============================================================================
// 3. Generic Symmetry-Preserving W-Cycle Coarsener & 0-Param Stencil Bank
// =============================================================================
struct GenericMacroGrid {
  int G_r = 3;
  int G_c = 3;
  int M   = 9;
  int mac_bins = 15;
  bool e_mac_is_int8 = false;
  std::vector<uint8_t>  reg_of;      // [N] fine site -> macro region m in [0, M)
  std::vector<uint8_t>  reg_cnt;     // [M] fine sites per region
  std::vector<float>    reg_inv_cnt; // [M] 1.0f / reg_cnt[m]
  std::vector<uint16_t> mac_orb_idx; // [M * M] directed pair (m, m') -> orbit in [0, mac_bins)
};

// Bit-exact on 8x8 (G=4,M=16,256), 9x9 (G=3,M=9,15/41), 11x11 (G=3,M=9,41 C2-bands),
// AND generalized cleanly to arbitrary R x C grids (e.g., 13x13, 16x16, 19x19, 1xN 1D sequences)!
inline GenericMacroGrid BuildGenericMacroGrid(int R, int C, int sym_mode, int G_override = 0) {
  GenericMacroGrid mg;
  const int N = R * C;
  mg.reg_of.assign(static_cast<size_t>(N), 0u);

  if (G_override <= 0 && R == 8 && C == 8) {
    mg.G_r = 4; mg.G_c = 4; mg.M = 16;
    for (int r = 0; r < 8; ++r)
      for (int c = 0; c < 8; ++c)
        mg.reg_of[size_t(r * 8 + c)] = uint8_t((r / 2) * 4 + (c / 2));
  } else if (G_override <= 0 && R == 9 && C == 9) {
    mg.G_r = 3; mg.G_c = 3; mg.M = 9;
    for (int r = 0; r < 9; ++r)
      for (int c = 0; c < 9; ++c)
        mg.reg_of[size_t(r * 9 + c)] = uint8_t((r / 3) * 3 + (c / 3));
  } else if (G_override <= 0 && R == 11 && C == 11) {
    mg.G_r = 3; mg.G_c = 3; mg.M = 9;
    auto band11 = [](int i) noexcept { return (i < 4) ? 0 : ((i < 7) ? 1 : 2); };
    for (int r = 0; r < 11; ++r)
      for (int c = 0; c < 11; ++c)
        mg.reg_of[size_t(r * 11 + c)] = uint8_t(band11(r) * 3 + band11(c));
  } else {
    // General symmetric coarsening for ANY R x C (including 1D R=1, 13x13, 16x16, 19x19!)
    auto choose_g = [&](int dim) -> int {
      if (G_override > 0) return std::min(dim, G_override);
      if (dim == 1) return 1;
      if (dim <= 4) return dim;
      if (dim <= 12) return 3;
      return 4;
    };
    mg.G_r = choose_g(R);
    mg.G_c = choose_g(C);
    mg.M   = mg.G_r * mg.G_c;
    // Palindromic balanced band assignment: band(i) + band(dim - 1 - i) == G - 1 exact!
    auto sym_band = [](int i, int dim, int G) noexcept -> int {
      if (G <= 1) return 0;
      const int b = (2 * i * G + G) / (2 * dim);
      return std::clamp(b, 0, G - 1);
    };
    for (int r = 0; r < R; ++r) {
      const int br = sym_band(r, R, mg.G_r);
      for (int c = 0; c < C; ++c) {
        const int bc = sym_band(c, C, mg.G_c);
        mg.reg_of[size_t(r * C + c)] = uint8_t(br * mg.G_c + bc);
      }
    }
  }

  mg.reg_cnt.assign(static_cast<size_t>(mg.M), 0u);
  for (int n = 0; n < N; ++n) ++mg.reg_cnt[size_t(mg.reg_of[size_t(n)])];
  mg.reg_inv_cnt.resize(static_cast<size_t>(mg.M));
  for (int m = 0; m < mg.M; ++m) {
    mg.reg_inv_cnt[size_t(m)] = 1.0f / float(std::max(1, int(mg.reg_cnt[size_t(m)])));
  }

  mg.mac_orb_idx.assign(static_cast<size_t>(mg.M * mg.M), 0u);
  if (mg.G_r == 3 && mg.G_c == 3 && sym_mode == kSymD4) {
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
    mg.mac_bins = int(uniq.size());  // exact 15
    mg.e_mac_is_int8 = false;
    for (int idx = 0; idx < 81; ++idx) {
      const auto it = std::lower_bound(uniq.begin(), uniq.end(), canon[idx]);
      mg.mac_orb_idx[size_t(idx)] = uint16_t(it - uniq.begin());
    }
  } else if (mg.G_r == 3 && mg.G_c == 3 && sym_mode == kSymHexC2) {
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
    mg.mac_bins = int(uniq.size());  // exact 41
    mg.e_mac_is_int8 = false;
    for (int idx = 0; idx < 81; ++idx) {
      const auto it = std::lower_bound(uniq.begin(), uniq.end(), canon[idx]);
      mg.mac_orb_idx[size_t(idx)] = uint16_t(it - uniq.begin());
    }
  } else {
    mg.mac_bins = mg.M * mg.M;
    mg.e_mac_is_int8 = (mg.mac_bins >= 64);
    for (int i = 0; i < mg.mac_bins; ++i) mg.mac_orb_idx[size_t(i)] = uint16_t(i);
  }
  return mg;
}

// 0-Parameter Orthonormal Analytical 5x5 DW5 Stencil Bank (`type 15: poincare_wcycle_l2`)
struct Dw5StencilBasis {
  int K_st = 9;
  std::vector<float> B_st;  // [K_st * 25] row-major orthonormal basis
};

inline int UnifiedDw5StencilK(uint32_t game_id) noexcept {
  if (game_id == kGameHex9 || game_id == kGameHex11) return 10;
  if (game_id == kGameChess)                         return 11;
  return 9;  // Go9 & generic D4 square grids
}

inline Dw5StencilBasis BuildDw5StencilBasis(uint32_t game_id) {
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

  if (game_id == kGameHex9 || game_id == kGameHex11) {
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
    push_sq_ring(0); push_sq_ring(1); push_sq_ring(2);
    push_sq_ring(4); push_sq_ring(5); push_sq_ring(8);
    push_mask([](int dy, int dx) { return (dy * dy + dx * dx == 1) ? double(dy * dy - dx * dx) : 0.0; });
    push_mask([](int dy, int dx) { return (dy * dy + dx * dx == 2) ? double(dy * dx) : 0.0; });
    push_mask([](int dy, int dx) { return (dy * dy + dx * dx == 4) ? double(dy * dy - dx * dx) : 0.0; });
  }

  // Two-pass FP64 Modified Gram-Schmidt -> exact B_st @ B_st^T == I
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
  Dw5StencilBasis sb;
  sb.K_st = int(Q.size());
  sb.B_st.resize(size_t(sb.K_st) * 25u, 0.0f);
  for (int s = 0; s < sb.K_st; ++s)
    for (int t = 0; t < 25; ++t)
      sb.B_st[size_t(s * 25 + t)] = float(Q[size_t(s)][size_t(t)]);
  return sb;
}

inline void ExpandDw5Stencil(const Dw5StencilBasis& sb, const float* w_st, int D, float* w_dw5_eff) noexcept {
  const int K_st = sb.K_st;
  const float* B = sb.B_st.data();
  for (int d = 0; d < D; ++d) {
    const float* ws = w_st + size_t(d) * size_t(K_st);
    float* wd = w_dw5_eff + size_t(d) * 25u;
    for (int t = 0; t < 25; ++t) {
      float acc = 0.0f;
      for (int s = 0; s < K_st; ++s) acc = std::fmaf(ws[s], B[size_t(s) * 25u + size_t(t)], acc);
      wd[t] = acc;
    }
  }
}

// =============================================================================
// 4. Unified Multi-Layer (`L >= 1`) Block/Graph IR (`UnifiedModelIR`)
// =============================================================================
inline float UnifiedDist2D(int sym_mode, int ri, int ci, int rj, int cj) noexcept {
  const int dr = ri - rj;
  const int dc = ci - cj;
  if (dr == 0 && dc == 0) return 0.0f;
  if (sym_mode == kSymHexC2) return std::sqrt(float(dr * dr + dc * dc + dr * dc));
  return std::sqrt(float(dr * dr + dc * dc));
}

struct UnifiedModelSpec {
  SpinorGameSpec game;
  TopologyKind topology = TopologyKind::kGrid2D;
  uint32_t ctrl_type    = kUnifiedTypePoincareH3;
  int D                 = 48;
  int H                 = 4;
  int d_h_attn          = 8;
  int d_ff              = 100;
  int L                 = 1;     // Supports ANY L >= 1 (weight-tied L=1 OR untied deep stacks L>1!)
  int K                 = 8;     // Execution ticks/layers (for untied L>1, typically K == L)
  int se_r              = 16;
  int val_head_mode     = 0;     // 0=tanh val+mar, 1=WDL3A, 2=WDL3B
  int val_hid           = 0;
  int promo_mode        = 0;     // 0=global, 1=site-conditioned
  bool stem_3x3         = false;
  bool prequantized     = false;
  bool opt_used_mp2s    = true;
  bool use_loxo_rel     = false;

  // W-Cycle & Stencil metadata (types 14 & 15)
  int dw5_st_k          = 0;
  int K_m               = 0;
  int macro_M           = 0;
  int macro_bins        = 0;
  bool macro_e_mac_int8 = false;

  bool IsHybridConvVit() const noexcept    { return ctrl_type == kUnifiedTypeHybridConvVit; }
  bool IsMobiusS2() const noexcept         { return ctrl_type == kUnifiedTypeMobiusS2; }
  bool IsPoincareH3() const noexcept       { return ctrl_type == kUnifiedTypePoincareH3; }
  bool IsPoincareWCycle() const noexcept   { return ctrl_type == kUnifiedTypePoincareWCycle; }
  bool IsPoincareWCycleL2() const noexcept { return ctrl_type == kUnifiedTypePoincareWCycleL2; }
  bool UsesPoincareBall() const noexcept   { return IsPoincareH3() || IsPoincareWCycle() || IsPoincareWCycleL2(); }
  bool HasMacroWCycle() const noexcept     { return IsPoincareWCycle() || IsPoincareWCycleL2(); }
  bool HasSharedMacroQkv() const noexcept  { return IsPoincareWCycleL2(); }
  bool HasDw5Stencil() const noexcept      { return IsPoincareWCycleL2(); }
  bool UsesRmsNorm() const noexcept        { return IsHybridConvVit(); }
  bool HasTether() const noexcept          { return IsMobiusS2(); }
  bool HasCurvature() const noexcept       { return UsesPoincareBall(); }
  bool HasTickInputGain() const noexcept   { return UsesPoincareBall(); }
  const char* ArchName() const noexcept    { return UnifiedArchName(ctrl_type); }

  int HSpin() const noexcept { return D / 3; }
  int HeadDim() const noexcept { return (d_h_attn > 0) ? d_h_attn : (D / std::max(1, H)); }
  int AttnDim() const noexcept { return H * HeadDim(); }
  int FeatDim() const noexcept { return 2 * D + game.C_in; }
  int BlockIdxForTick(int k) const noexcept { return (L <= 1) ? 0 : (k % L); }
  int PromoFloats() const noexcept {
    return (game.n_promo <= 0) ? 0 : ((promo_mode == 1) ? (2 * game.N * game.n_promo) : game.n_promo);
  }
};

struct UnifiedBlockIR {
  PackedTensor g_a;      // [D]         FP16
  PackedTensor W_dw5;    // [D, 25]     Per-Row INT8 (for type 15, pre-expanded from W_st * B_st!)
  PackedTensor W_st;     // [D, K_st]   Per-Row INT8 (type 15 only)
  PackedTensor W_pw;     // [D, D]      Per-Row INT8
  PackedTensor W_qkv;    // [3*Da, D]   Per-Row INT8
  PackedTensor E_rel;    // [H, rbins]  Per-Row INT8 (when !use_loxo_rel)
  PackedTensor loxo_a;   // [H]         FP16 (when use_loxo_rel)
  PackedTensor loxo_b;   // [H]         FP16 (when use_loxo_rel)
  PackedTensor W_o;      // [D, Da]     Per-Row INT8
  PackedTensor W_se1;    // [se_r, 2*D] Per-Row INT8
  PackedTensor b_se1;    // [se_r]      FP16
  PackedTensor W_se2;    // [2*D, se_r] Per-Row INT8
  PackedTensor b_se2;    // [2*D]       FP16
  PackedTensor g_m;      // [D]         FP16
  PackedTensor W_gu;     // [2*d_ff, D] Per-Row INT8
  PackedTensor W_dn;     // [D, d_ff]   Per-Row INT8
  PackedTensor a_teth;   // [D]         FP16 (type 12)
  PackedTensor b_mix;    // [D]         FP16 (type 12)
};

struct UnifiedModelIR {
  std::string ckpt_path;
  UnifiedModelSpec spec;
  std::vector<float> raw_params;

  // Stem
  PackedTensor W_in;   // [D, C_in] Per-Row INT8
  PackedTensor b_in;   // [D]       FP16

  // L >= 1 unique blocks (L == 1 weight-tied OR L > 1 untied multi-layer stack!)
  std::vector<UnifiedBlockIR> blocks;

  // Per-tick schedules (flq_a/m for types 12..15; alpha_a/m for type 7) + g_fin
  PackedTensor flq_a;  // [K, D]   FP16
  PackedTensor flq_m;  // [K, D]   FP16
  PackedTensor g_fin;  // [D]      FP16
  // Poincare Ball (types 13..15)
  PackedTensor kap;    // [H_spin] FP16
  PackedTensor s_a;    // [K]      FP16
  PackedTensor s_m;    // [K]      FP16
  // Macro W-Cycle (types 14 & 15)
  PackedTensor W_mqkv;     // [3*Da, D]       Per-Row INT8 (type 14)
  PackedTensor g_mqkv;     // [3*Da]          FP16         (type 15)
  PackedTensor E_mac;      // [H, macro_bins] FP16 or INT8
  PackedTensor W_mo;       // [D, Da]         Per-Row INT8 (type 14)
  PackedTensor g_mac;      // [D]             FP16
  PackedTensor s_mac;      // [K_m]           FP16
  PackedTensor flq_mac;    // [K_m, D]        FP16
  PackedTensor kap_mac;    // [H_spin]        FP16
  PackedTensor flq_fb;     // [D]             FP16
  PackedTensor flq_r2;     // [D]             FP16
  PackedTensor g_fin_mac;  // [D]             FP16
  PackedTensor g_pm;       // [D]             FP16

  // Readout Heads
  PackedTensor W_pol, U_pol, V_pol, V_gap, b_pol;
  PackedTensor W_pass, W_pass_gap, b_pass;
  PackedTensor W_from, W_to, W_bf, W_bt;
  PackedTensor W_val_mean, W_val_std, W_val_gap, b_val;
  PackedTensor W_mar_mean, W_mar_std, W_mar_gap, b_mar;
  PackedTensor W_vh, b_vh, W_wdl, b_wdl;
  PackedTensor W_promo, b_promo, W_promo_from, W_promo_to;

  // Precomputed geometry & coarsening LUTs
  std::vector<uint16_t> rel_bin_lut;
  std::vector<float>    dist_lut;
  GenericMacroGrid      macro_grid;
  Dw5StencilBasis       stencil_basis;

  int total_params      = 0;
  int total_int8_scales = 0;
  int total_fp16_params = 0;
  size_t total_int8_bytes = 0u;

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
                 + 2.0 * 4.0 * Dd * double(spec.se_r);
    if (!spec.UsesRmsNorm()) {
      blk_f += 2.0 * N * double(spec.HSpin()) * (spec.UsesPoincareBall() ? 24.0 : 28.0);
    }
    if (spec.use_loxo_rel) blk_f += 15.0 * N * N * double(spec.H);
    f += double(spec.K) * blk_f + 2.0 * N * Dd;
    if (spec.HasMacroWCycle()) {
      const double Mm = double(std::max(1, spec.macro_M));
      const double mac_t = 2.0 * Mm * 3.0 * Da * Dd + 4.0 * Mm * Mm * Da + 2.0 * Mm * Dd * Da
                         + Mm * double(spec.HSpin()) * 24.0;
      f += 2.0 * N * Dd + double(spec.K_m) * mac_t + N * double(spec.HSpin()) * 24.0;
    }
    f += 2.0 * N * Dd * (1.0 + double(spec.game.pol_rank));
    if (spec.game.IsBilinear()) f += 2.0 * N * N * double(spec.game.pol_rank);
    return f;
  }

  ModelShapeDescriptor ToShapeDescriptor() const noexcept {
    ModelShapeDescriptor s;
    s.format           = IrFormat::kUnifiedCtrl1;
    s.ctrl_type        = spec.ctrl_type;
    s.topology         = spec.topology;
    s.R                = spec.game.R;
    s.C                = spec.game.C;
    s.N                = spec.game.N;
    s.M                = spec.macro_M;
    s.C_in             = spec.game.C_in;
    s.D                = spec.D;
    s.H                = spec.H;
    s.dh               = spec.HeadDim();
    s.d_ff             = spec.d_ff;
    s.se_r             = spec.se_r;
    s.L                = spec.L;
    s.K                = spec.K;
    s.K_m              = spec.K_m;
    s.val_hid          = spec.val_hid;
    s.pol_rank         = spec.game.pol_rank;
    s.n_promo          = spec.game.n_promo;
    s.use_loxo_rel     = spec.use_loxo_rel;
    s.weight_bytes_i8  = total_int8_bytes;
    s.flops_per_sample = EstimateFwdFlopsPerBoard();
    return s;
  }
};

namespace unified_detail {

inline PackedTensor PackFp16(const std::string& nm, const float* src, int r, int c) {
  PackedTensor t;
  t.name = nm; t.rows = r; t.cols = c; t.per_row = false;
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

inline float Sigf(float x) noexcept  { return 1.0f / (1.0f + std::exp(-x)); }
inline float Spf(float x) noexcept   { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }
inline float Siluf(float x) noexcept { return x * Sigf(x); }

inline void S2MobiusFwd(const float s_in[3], const float B[3], float s_out[3]) noexcept {
  const float b2  = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
  const float b   = std::sqrt(b2);
  const float sig = (b < 1e-4f) ? (0.5f * (1.0f - (1.0f / 12.0f) * b2)) : (std::tanh(0.5f * b) / b);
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
  return 1.0f / std::sqrt(1.0f + kUnifiedPoincareInvR2 * u);
}

inline void PoincareH3StemFwd(const float z[3], float c, float x_out[3]) noexcept {
  const float z2 = z[0]*z[0] + z[1]*z[1] + z[2]*z[2];
  const float sc = PoincareScale(c * z2);
  x_out[0] = sc * z[0]; x_out[1] = sc * z[1]; x_out[2] = sc * z[2];
}

inline void PoincareH3Fwd(const float x[3], const float B[3], float c, float x_out[3]) noexcept {
  const float b2 = B[0]*B[0] + B[1]*B[1] + B[2]*B[2];
  const float sc = PoincareScale(c * b2);
  const float v0 = sc * B[0], v1 = sc * B[1], v2 = sc * B[2];
  const float x2    = x[0]*x[0] + x[1]*x[1] + x[2]*x[2];
  const float inv_d = 1.0f / (1.0f + (kUnifiedPoincareDamp * c) * x2);
  const float xt0   = inv_d * x[0], xt1 = inv_d * x[1], xt2 = inv_d * x[2];
  const float xt_sq = x2 * (inv_d * inv_d);
  const float vv    = v0*v0 + v1*v1 + v2*v2;
  const float xv    = xt0*v0 + xt1*v1 + xt2*v2;
  const float cxt2  = c * xt_sq;
  const float cv2   = c * vv;
  const float two_cxv = 2.0f * c * xv;
  const float c1    = 1.0f + two_cxv + cv2;
  const float c2    = 1.0f - cxt2;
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
  return M * inv_sdh + (-delta * d + std::log(K_arg));
}

inline void GemmNt(const float* A, const float* B, float* C, int M, int N, int K) noexcept {
  for (int m = 0; m < M; ++m) {
    const float* am = A + size_t(m) * size_t(K);
    float* cm = C + size_t(m) * size_t(N);
    for (int n = 0; n < N; ++n) {
      const float* bn = B + size_t(n) * size_t(K);
      float s = 0.0f;
      for (int k = 0; k < K; ++k) s = std::fmaf(am[k], bn[k], s);
      cm[n] = s;
    }
  }
}

inline void RmsNormSites(const float* x, const float* g, float* out, int M, int D) noexcept {
  const float invD = 1.0f / float(D);
  for (int m = 0; m < M; ++m) {
    const float* xm = x + size_t(m) * size_t(D);
    float* om = out + size_t(m) * size_t(D);
    float sq = 0.0f;
    for (int d = 0; d < D; ++d) sq = std::fmaf(xm[d], xm[d], sq);
    const float inv = 1.0f / std::sqrt(sq * invD + 1e-6f);
    for (int d = 0; d < D; ++d) om[d] = xm[d] * inv * g[d];
  }
}

inline void RebuildUnifiedLuts(UnifiedModelIR& ir) {
  const auto& g = ir.spec.game;
  const int N = g.N;
  ir.rel_bin_lut.clear();
  ir.dist_lut.clear();
  // Avoid materializing giant N*N tables when N is huge (engine uses on-the-fly streaming!)
  if (N <= 512) {
    if (ir.spec.use_loxo_rel) {
      ir.dist_lut.resize(size_t(N) * size_t(N));
      for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
          ir.dist_lut[size_t(i) * size_t(N) + size_t(j)] =
              UnifiedDist2D(g.sym_mode, i / g.C, i % g.C, j / g.C, j % g.C);
    } else {
      ir.rel_bin_lut.resize(size_t(N) * size_t(N));
      for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
          ir.rel_bin_lut[size_t(i) * size_t(N) + size_t(j)] =
              uint16_t(SpinorRelBin(g.sym_mode, g.R, g.C, i / g.C, i % g.C, j / g.C, j % g.C));
    }
  }
  if (ir.spec.HasMacroWCycle()) {
    ir.macro_grid = BuildGenericMacroGrid(g.R, g.C, g.sym_mode);
    ir.spec.macro_M          = ir.macro_grid.M;
    ir.spec.macro_bins       = ir.macro_grid.mac_bins;
    ir.spec.macro_e_mac_int8 = ir.macro_grid.e_mac_is_int8;
  }
  if (ir.spec.HasDw5Stencil()) {
    ir.stencil_basis = BuildDw5StencilBasis(g.game_id);
    ir.spec.dw5_st_k = ir.stencil_basis.K_st;
    // Expand W_dw5 from W_st * B_st for EVERY block (both fp32 and dequant exact!)
    for (auto& blk : ir.blocks) {
      if (!blk.W_st.Empty()) {
        blk.W_dw5.name    = blk.W_st.name + "_expanded";
        blk.W_dw5.rows    = ir.spec.D;
        blk.W_dw5.cols    = 25;
        blk.W_dw5.per_row = true;
        blk.W_dw5.fp32.assign(size_t(ir.spec.D) * 25u, 0.0f);
        blk.W_dw5.dequant.assign(size_t(ir.spec.D) * 25u, 0.0f);
        ExpandDw5Stencil(ir.stencil_basis, blk.W_st.fp32.data(), ir.spec.D, blk.W_dw5.fp32.data());
        ExpandDw5Stencil(ir.stencil_basis, blk.W_st.dequant.data(), ir.spec.D, blk.W_dw5.dequant.data());
      }
    }
  }
}

inline void EvalUnifiedRefImpl(const UnifiedModelIR& ir, const float* planes_chw_f32, int B,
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
  std::vector<float> gap(size_t(B) * size_t(C_in), 0.0f);
  std::vector<float> x_in(size_t(M) * size_t(C_in), 0.0f);
  for (int b = 0; b < B; ++b) {
    const float* pb = planes_chw_f32 + size_t(b) * size_t(C_in) * size_t(N);
    for (int c = 0; c < C_in; ++c) {
      float sum = 0.0f;
      const float* pc = pb + size_t(c) * size_t(N);
      for (int sq = 0; sq < N; ++sq) {
        const float v = pc[sq];
        x_in[size_t(b * N + sq) * size_t(C_in) + size_t(c)] = v;
        sum += v;
      }
      gap[size_t(b) * size_t(C_in) + size_t(c)] = sum * invN;
    }
  }

  // 1. 1x1 Stem + Manifold Projection
  std::vector<float> x(size_t(M) * size_t(D), 0.0f);
  GemmNt(x_in.data(), TPtr(ir.W_in, use_int8), x.data(), M, D, C_in);
  const float* b_in = TPtr(ir.b_in, use_int8);
  std::vector<float> c_h_vec, c_mac_vec;
  if (sp.UsesPoincareBall()) {
    const float* kap = TPtr(ir.kap, use_int8);
    c_h_vec.resize(size_t(hs));
    for (int h = 0; h < hs; ++h) c_h_vec[size_t(h)] = kUnifiedPoincareCMax * Sigf(kap[h]);
  }
  if (sp.HasMacroWCycle()) {
    const float* km = TPtr(ir.kap_mac, use_int8);
    c_mac_vec.resize(size_t(hs));
    for (int h = 0; h < hs; ++h) c_mac_vec[size_t(h)] = kUnifiedPoincareCMax * Sigf(km[h]);
  }
  for (int m = 0; m < M; ++m) {
    float* sm = x.data() + size_t(m) * size_t(D);
    for (int d = 0; d < D; ++d) sm[d] += b_in[d];
    if (sp.UsesPoincareBall()) {
      for (int h = 0; h < hs; ++h) {
        float xo[3];
        PoincareH3StemFwd(sm + h * 3, c_h_vec[size_t(h)], xo);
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

  std::vector<float> s0_saved;
  if (sp.HasTether()) s0_saved = x;

  // Scratch buffers
  std::vector<float> u(size_t(M) * size_t(D));
  std::vector<float> tmp_loc(size_t(M) * size_t(D));
  std::vector<float> y_sp(size_t(M) * size_t(D));
  std::vector<float> qkv(size_t(M) * size_t(3 * Da));
  std::vector<float> o_raw(size_t(M) * size_t(Da));
  std::vector<float> scores(static_cast<size_t>(N));
  std::vector<float> se_p(static_cast<size_t>(2 * D));
  std::vector<float> se_h(static_cast<size_t>(std::max(1, sp.se_r)));
  std::vector<float> se_gb(static_cast<size_t>(2 * D));
  std::vector<float> gu(size_t(M) * size_t(2 * sp.d_ff));
  std::vector<float> h_act(size_t(M) * size_t(sp.d_ff));
  std::vector<float> m_out(size_t(M) * size_t(D));

  const float* flq_a_all = TPtr(ir.flq_a, use_int8);
  const float* flq_m_all = TPtr(ir.flq_m, use_int8);
  const float* s_a_all   = sp.HasTickInputGain() ? TPtr(ir.s_a, use_int8) : nullptr;
  const float* s_m_all   = sp.HasTickInputGain() ? TPtr(ir.s_m, use_int8) : nullptr;

  auto run_micro_tick = [&](int k) {
    const auto& blk = ir.blocks[size_t(sp.BlockIdxForTick(k))];
    const float* ga = TPtr(blk.g_a, use_int8);
    if (sp.UsesRmsNorm()) {
      RmsNormSites(x.data(), ga, u.data(), M, D);
    } else {
      const float sa_k = sp.HasTickInputGain() ? s_a_all[k] : 1.0f;
      for (int m = 0; m < M; ++m) {
        const float* xm = x.data() + size_t(m) * size_t(D);
        float* um = u.data() + size_t(m) * size_t(D);
        for (int d = 0; d < D; ++d) um[d] = xm[d] * (sa_k * ga[d]);
      }
    }

    // 5x5 DW + PW
    const float* w_dw5 = TPtr(blk.W_dw5, use_int8);
    for (int b = 0; b < B; ++b) {
      const float* xb = u.data() + size_t(b) * size_t(N) * size_t(D);
      float* zb = tmp_loc.data() + size_t(b) * size_t(N) * size_t(D);
      for (int r = 0; r < R; ++r) {
        for (int c = 0; c < C; ++c) {
          float* dst = zb + size_t(r * C + c) * size_t(D);
          for (int d = 0; d < D; ++d) dst[d] = 0.0f;
          for (int ky = 0; ky < 5; ++ky) {
            const int nr = r + ky - 2;
            if (nr < 0 || nr >= R) continue;
            for (int kx = 0; kx < 5; ++kx) {
              const int nc = c + kx - 2;
              if (nc < 0 || nc >= C) continue;
              const int tap = ky * 5 + kx;
              const float* src = xb + size_t(nr * C + nc) * size_t(D);
              for (int d = 0; d < D; ++d) dst[d] = std::fmaf(w_dw5[size_t(d) * 25u + size_t(tap)], src[d], dst[d]);
            }
          }
        }
      }
    }
    GemmNt(tmp_loc.data(), TPtr(blk.W_pw, use_int8), y_sp.data(), M, D, D);

    // RelPos / 2D Loxo-Rel MHA
    GemmNt(u.data(), TPtr(blk.W_qkv, use_int8), qkv.data(), M, 3 * Da, D);
    const float* e_rel  = sp.use_loxo_rel ? nullptr : TPtr(blk.E_rel, use_int8);
    const float* loxo_a = sp.use_loxo_rel ? TPtr(blk.loxo_a, use_int8) : nullptr;
    const float* loxo_b = sp.use_loxo_rel ? TPtr(blk.loxo_b, use_int8) : nullptr;
    const bool has_lut = sp.use_loxo_rel ? !ir.dist_lut.empty() : !ir.rel_bin_lut.empty();
    for (int b = 0; b < B; ++b) {
      const float* qkv_b = qkv.data() + size_t(b) * size_t(N) * size_t(3 * Da);
      float* ob = o_raw.data() + size_t(b) * size_t(N) * size_t(Da);
      for (int h = 0; h < H; ++h) {
        const float* er_h = sp.use_loxo_rel ? nullptr : (e_rel + size_t(h) * size_t(g.rel_bins));
        const float ra = sp.use_loxo_rel ? loxo_a[h] : 0.0f;
        const float rb = sp.use_loxo_rel ? loxo_b[h] : 0.0f;
        for (int i = 0; i < N; ++i) {
          const float* qi = qkv_b + size_t(i) * size_t(3 * Da) + size_t(h * dh);
          float smax = -1e30f;
          for (int j = 0; j < N; ++j) {
            const float* kj = qkv_b + size_t(j) * size_t(3 * Da) + size_t(Da + h * dh);
            float sc = 0.0f;
            if (sp.use_loxo_rel) {
              const float dist = has_lut ? ir.dist_lut[size_t(i) * size_t(N) + size_t(j)]
                                         : UnifiedDist2D(g.sym_mode, i / C, i % C, j / C, j % C);
              sc = LoxoRelScoreFwd(qi, kj, dh, dist, ra, rb);
            } else {
              float dot = 0.0f;
              for (int c = 0; c < dh; ++c) dot = std::fmaf(qi[c], kj[c], dot);
              const int bin = has_lut ? int(ir.rel_bin_lut[size_t(i) * size_t(N) + size_t(j)])
                                      : SpinorRelBin(g.sym_mode, R, C, i / C, i % C, j / C, j % C);
              sc = dot * inv_sdh + er_h[bin];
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
          float* oi = ob + size_t(i) * size_t(Da) + size_t(h * dh);
          for (int c = 0; c < dh; ++c) oi[c] = 0.0f;
          for (int j = 0; j < N; ++j) {
            const float w = scores[size_t(j)] * inv_e;
            const float* vj = qkv_b + size_t(j) * size_t(3 * Da) + size_t(2 * Da + h * dh);
            for (int c = 0; c < dh; ++c) oi[c] = std::fmaf(w, vj[c], oi[c]);
          }
        }
      }
    }
    GemmNt(o_raw.data(), TPtr(blk.W_o, use_int8), tmp_loc.data(), M, D, Da);
    for (size_t i = 0; i < size_t(M) * size_t(D); ++i) y_sp[i] += tmp_loc[i];

    // GlobalPool-SE
    if (sp.se_r > 0) {
      const float* w_se1 = TPtr(blk.W_se1, use_int8);
      const float* b_se1 = TPtr(blk.b_se1, use_int8);
      const float* w_se2 = TPtr(blk.W_se2, use_int8);
      const float* b_se2 = TPtr(blk.b_se2, use_int8);
      for (int b = 0; b < B; ++b) {
        float* yb = y_sp.data() + size_t(b) * size_t(N) * size_t(D);
        for (int d = 0; d < D; ++d) {
          float mu = 0.0f;
          for (int sq = 0; sq < N; ++sq) mu += yb[size_t(sq) * size_t(D) + size_t(d)];
          mu *= invN;
          float var = 0.0f;
          for (int sq = 0; sq < N; ++sq) {
            const float df = yb[size_t(sq) * size_t(D) + size_t(d)] - mu;
            var += df * df;
          }
          se_p[size_t(d)]     = mu;
          se_p[size_t(D + d)] = std::sqrt(var * invN + 1e-6f);
        }
        for (int r = 0; r < sp.se_r; ++r) {
          const float* wr = w_se1 + size_t(r) * size_t(2 * D);
          float acc = b_se1[r];
          for (int j = 0; j < 2 * D; ++j) acc = std::fmaf(wr[j], se_p[size_t(j)], acc);
          se_h[size_t(r)] = Siluf(acc);
        }
        for (int j = 0; j < 2 * D; ++j) {
          const float* wj = w_se2 + size_t(j) * size_t(sp.se_r);
          float acc = b_se2[j];
          for (int r = 0; r < sp.se_r; ++r) acc = std::fmaf(wj[r], se_h[size_t(r)], acc);
          se_gb[size_t(j)] = acc;
        }
        for (int sq = 0; sq < N; ++sq) {
          float* ys = yb + size_t(sq) * size_t(D);
          for (int d = 0; d < D; ++d) ys[d] = std::fmaf(ys[d], 2.0f * Sigf(se_gb[size_t(d)]), se_gb[size_t(D + d)]);
        }
      }
    }

    // Sublayer A state update
    const float* flq_ak = flq_a_all + size_t(k) * size_t(D);
    if (sp.UsesRmsNorm()) {
      for (int m = 0; m < M; ++m) {
        float* xm = x.data() + size_t(m) * size_t(D);
        const float* ym = y_sp.data() + size_t(m) * size_t(D);
        for (int d = 0; d < D; ++d) xm[d] = std::fmaf(flq_ak[d], ym[d], xm[d]);
      }
    } else {
      for (int m = 0; m < M; ++m) {
        float* sm = x.data() + size_t(m) * size_t(D);
        const float* ym = y_sp.data() + size_t(m) * size_t(D);
        for (int h = 0; h < hs; ++h) {
          const float* fh = flq_ak + h * 3;
          const float beff[3] = {fh[0] * ym[h*3 + 0], fh[1] * ym[h*3 + 1], fh[2] * ym[h*3 + 2]};
          float so[3];
          if (sp.UsesPoincareBall()) PoincareH3Fwd(sm + h * 3, beff, c_h_vec[size_t(h)], so);
          else                       S2MobiusFwd(sm + h * 3, beff, so);
          sm[h*3 + 0] = so[0]; sm[h*3 + 1] = so[1]; sm[h*3 + 2] = so[2];
        }
      }
    }

    // Sublayer B: SwiGLU
    const float* gm_vec = TPtr(blk.g_m, use_int8);
    if (sp.UsesRmsNorm()) {
      RmsNormSites(x.data(), gm_vec, u.data(), M, D);
    } else {
      const float sm_k = sp.HasTickInputGain() ? s_m_all[k] : 1.0f;
      for (int m = 0; m < M; ++m) {
        const float* xm = x.data() + size_t(m) * size_t(D);
        float* um = u.data() + size_t(m) * size_t(D);
        for (int d = 0; d < D; ++d) um[d] = xm[d] * (sm_k * gm_vec[d]);
      }
    }
    GemmNt(u.data(), TPtr(blk.W_gu, use_int8), gu.data(), M, 2 * sp.d_ff, D);
    for (int m = 0; m < M; ++m) {
      const float* gm = gu.data() + size_t(m) * size_t(2 * sp.d_ff);
      const float* um = gm + sp.d_ff;
      float* hm = h_act.data() + size_t(m) * size_t(sp.d_ff);
      for (int j = 0; j < sp.d_ff; ++j) hm[j] = Siluf(gm[j]) * um[j];
    }
    GemmNt(h_act.data(), TPtr(blk.W_dn, use_int8), m_out.data(), M, D, sp.d_ff);

    const float* flq_mk = flq_m_all + size_t(k) * size_t(D);
    if (sp.UsesRmsNorm()) {
      for (int m = 0; m < M; ++m) {
        float* xm = x.data() + size_t(m) * size_t(D);
        const float* mm = m_out.data() + size_t(m) * size_t(D);
        for (int d = 0; d < D; ++d) xm[d] = std::fmaf(flq_mk[d], mm[d], xm[d]);
      }
    } else if (sp.UsesPoincareBall()) {
      for (int m = 0; m < M; ++m) {
        float* sm = x.data() + size_t(m) * size_t(D);
        const float* mm = m_out.data() + size_t(m) * size_t(D);
        for (int h = 0; h < hs; ++h) {
          const float* fh = flq_mk + h * 3;
          const float bv[3] = {fh[0] * mm[h*3 + 0], fh[1] * mm[h*3 + 1], fh[2] * mm[h*3 + 2]};
          float so[3];
          PoincareH3Fwd(sm + h * 3, bv, c_h_vec[size_t(h)], so);
          sm[h*3 + 0] = so[0]; sm[h*3 + 1] = so[1]; sm[h*3 + 2] = so[2];
        }
      }
    } else {
      const float* a_teth = TPtr(blk.a_teth, use_int8);
      const float* b_mix  = TPtr(blk.b_mix,  use_int8);
      for (int m = 0; m < M; ++m) {
        float* sm = x.data() + size_t(m) * size_t(D);
        const float* mm = m_out.data() + size_t(m) * size_t(D);
        const float* s0 = s0_saved.data() + size_t(m) * size_t(D);
        for (int h = 0; h < hs; ++h) {
          const float* fh = flq_mk + h * 3;
          const float bv[3] = {
              fh[0] * mm[h*3 + 0] + b_mix[h*3 + 0] + a_teth[h*3 + 0] * s0[h*3 + 0],
              fh[1] * mm[h*3 + 1] + b_mix[h*3 + 1] + a_teth[h*3 + 1] * s0[h*3 + 1],
              fh[2] * mm[h*3 + 2] + b_mix[h*3 + 2] + a_teth[h*3 + 2] * s0[h*3 + 2],
          };
          float so[3];
          S2MobiusFwd(sm + h * 3, bv, so);
          sm[h*3 + 0] = so[0]; sm[h*3 + 1] = so[1]; sm[h*3 + 2] = so[2];
        }
      }
    }
  };

  std::vector<float> M_cur;
  if (!sp.HasMacroWCycle()) {
    for (int k = 0; k < sp.K; ++k) run_micro_tick(k);
  } else {
    // Exact 8-Step Poincare W-Cycle (`type 14` & `type 15`!)
    const auto& mg = ir.macro_grid;
    const int Mm = mg.M;
    const int BM = B * Mm;
    const int K1 = sp.K / 2;
    const int Km1 = sp.K_m / 2;
    M_cur.assign(size_t(BM) * size_t(D), 0.0f);
    std::vector<float> Z_m(size_t(BM) * size_t(D), 0.0f);
    std::vector<float> u_m(size_t(BM) * size_t(D), 0.0f);
    std::vector<float> y_m(size_t(BM) * size_t(D), 0.0f);
    std::vector<float> qkv_m(size_t(BM) * size_t(3 * Da), 0.0f);
    std::vector<float> o_m(size_t(BM) * size_t(Da), 0.0f);
    std::vector<float> sc_m(size_t(Mm), 0.0f);

    const float* w_mqkv  = sp.HasSharedMacroQkv() ? TPtr(ir.blocks[0].W_qkv, use_int8) : TPtr(ir.W_mqkv, use_int8);
    const float* g_mqkv  = sp.HasSharedMacroQkv() ? TPtr(ir.g_mqkv, use_int8) : nullptr;
    const float* e_mac   = TPtr(ir.E_mac, use_int8);
    const float* w_mo    = sp.HasSharedMacroQkv() ? TPtr(ir.blocks[0].W_o, use_int8) : TPtr(ir.W_mo, use_int8);
    const float* g_mac   = TPtr(ir.g_mac, use_int8);
    const float* s_mac   = TPtr(ir.s_mac, use_int8);
    const float* flq_mac = TPtr(ir.flq_mac, use_int8);
    const float* flq_fb  = TPtr(ir.flq_fb, use_int8);
    const float* flq_r2  = TPtr(ir.flq_r2, use_int8);

    auto restrict_mean = [&]() {
      std::fill(Z_m.begin(), Z_m.end(), 0.0f);
      for (int b = 0; b < B; ++b) {
        const float* xb = x.data() + size_t(b) * size_t(N) * size_t(D);
        float* zb = Z_m.data() + size_t(b) * size_t(Mm) * size_t(D);
        for (int n = 0; n < N; ++n) {
          const int m = int(mg.reg_of[size_t(n)]);
          const float* xn = xb + size_t(n) * size_t(D);
          float* zm = zb + size_t(m) * size_t(D);
          for (int d = 0; d < D; ++d) zm[d] += xn[d];
        }
        for (int m = 0; m < Mm; ++m) {
          const float inv_c = mg.reg_inv_cnt[size_t(m)];
          float* zm = zb + size_t(m) * size_t(D);
          for (int d = 0; d < D; ++d) zm[d] *= inv_c;
        }
      }
    };

    auto run_macro_valley = [&](int t_begin, int t_end) {
      for (int t = t_begin; t < t_end; ++t) {
        const float smt = s_mac[t];
        for (int bm = 0; bm < BM; ++bm) {
          const float* mi = M_cur.data() + size_t(bm) * size_t(D);
          float* um = u_m.data() + size_t(bm) * size_t(D);
          for (int d = 0; d < D; ++d) um[d] = mi[d] * (smt * g_mac[d]);
        }
        GemmNt(u_m.data(), w_mqkv, qkv_m.data(), BM, 3 * Da, D);
        if (g_mqkv) {
          for (int bm = 0; bm < BM; ++bm) {
            float* qr = qkv_m.data() + size_t(bm) * size_t(3 * Da);
            for (int r = 0; r < 3 * Da; ++r) qr[r] *= g_mqkv[r];
          }
        }
        for (int b = 0; b < B; ++b) {
          const float* qb = qkv_m.data() + size_t(b) * size_t(Mm) * size_t(3 * Da);
          float* ob = o_m.data() + size_t(b) * size_t(Mm) * size_t(Da);
          for (int h = 0; h < H; ++h) {
            const float* eh = e_mac + size_t(h) * size_t(mg.mac_bins);
            for (int i = 0; i < Mm; ++i) {
              const float* qi = qb + size_t(i) * size_t(3 * Da) + size_t(h * dh);
              float smax = -1e30f;
              for (int j = 0; j < Mm; ++j) {
                const float* kj = qb + size_t(j) * size_t(3 * Da) + size_t(Da + h * dh);
                float dot = 0.0f;
                for (int c = 0; c < dh; ++c) dot = std::fmaf(qi[c], kj[c], dot);
                const float sc = dot * inv_sdh + eh[mg.mac_orb_idx[size_t(i * Mm + j)]];
                sc_m[size_t(j)] = sc;
                if (sc > smax) smax = sc;
              }
              float esum = 0.0f;
              for (int j = 0; j < Mm; ++j) { sc_m[size_t(j)] = std::exp(sc_m[size_t(j)] - smax); esum += sc_m[size_t(j)]; }
              const float inv_e = 1.0f / esum;
              float* oi = ob + size_t(i) * size_t(Da) + size_t(h * dh);
              for (int c = 0; c < dh; ++c) oi[c] = 0.0f;
              for (int j = 0; j < Mm; ++j) {
                const float w = sc_m[size_t(j)] * inv_e;
                const float* vj = qb + size_t(j) * size_t(3 * Da) + size_t(2 * Da + h * dh);
                for (int c = 0; c < dh; ++c) oi[c] = std::fmaf(w, vj[c], oi[c]);
              }
            }
          }
        }
        GemmNt(o_m.data(), w_mo, y_m.data(), BM, D, Da);
        const float* fmt = flq_mac + size_t(t) * size_t(D);
        for (int bm = 0; bm < BM; ++bm) {
          float* mi = M_cur.data() + size_t(bm) * size_t(D);
          const float* yi = y_m.data() + size_t(bm) * size_t(D);
          for (int h = 0; h < hs; ++h) {
            const float* fh = fmt + h * 3;
            const float bv[3] = {fh[0] * yi[h*3 + 0], fh[1] * yi[h*3 + 1], fh[2] * yi[h*3 + 2]};
            float xo[3];
            PoincareH3Fwd(mi + h * 3, bv, c_mac_vec[size_t(h)], xo);
            mi[h*3 + 0] = xo[0]; mi[h*3 + 1] = xo[1]; mi[h*3 + 2] = xo[2];
          }
        }
      }
    };

    // Step 2: Micro Leg 1
    for (int k = 0; k < K1; ++k) run_micro_tick(k);
    // Step 3: Restrict 1 + Macro Stem
    restrict_mean();
    for (int bm = 0; bm < BM; ++bm) {
      const float* zm = Z_m.data() + size_t(bm) * size_t(D);
      float* mc = M_cur.data() + size_t(bm) * size_t(D);
      for (int h = 0; h < hs; ++h) PoincareH3StemFwd(zm + h * 3, c_mac_vec[size_t(h)], mc + h * 3);
    }
    // Step 4: Macro Valley 1
    run_macro_valley(0, Km1);
    // Step 5: Prolong 1
    for (int b = 0; b < B; ++b) {
      float* xb = x.data() + size_t(b) * size_t(N) * size_t(D);
      const float* mb = M_cur.data() + size_t(b) * size_t(Mm) * size_t(D);
      for (int n = 0; n < N; ++n) {
        const int m = int(mg.reg_of[size_t(n)]);
        float* xn = xb + size_t(n) * size_t(D);
        const float* mm = mb + size_t(m) * size_t(D);
        for (int h = 0; h < hs; ++h) {
          const float* fh = flq_fb + h * 3;
          const float bv[3] = {fh[0] * mm[h*3 + 0], fh[1] * mm[h*3 + 1], fh[2] * mm[h*3 + 2]};
          float xo[3];
          PoincareH3Fwd(xn + h * 3, bv, c_h_vec[size_t(h)], xo);
          xn[h*3 + 0] = xo[0]; xn[h*3 + 1] = xo[1]; xn[h*3 + 2] = xo[2];
        }
      }
    }
    // Step 6: Micro Leg 2
    for (int k = K1; k < sp.K; ++k) run_micro_tick(k);
    // Step 7: Restrict 2 Drive
    restrict_mean();
    for (int bm = 0; bm < BM; ++bm) {
      const float* zm = Z_m.data() + size_t(bm) * size_t(D);
      float* mc = M_cur.data() + size_t(bm) * size_t(D);
      for (int h = 0; h < hs; ++h) {
        const float* fh = flq_r2 + h * 3;
        const float bv[3] = {fh[0] * zm[h*3 + 0], fh[1] * zm[h*3 + 1], fh[2] * zm[h*3 + 2]};
        float xo[3];
        PoincareH3Fwd(mc + h * 3, bv, c_mac_vec[size_t(h)], xo);
        mc[h*3 + 0] = xo[0]; mc[h*3 + 1] = xo[1]; mc[h*3 + 2] = xo[2];
      }
    }
    // Step 8: Macro Valley 2 (Open Front)
    run_macro_valley(Km1, sp.K_m);
  }

  // 3. Final Scaling & Readout Features
  const float* g_fin = TPtr(ir.g_fin, use_int8);
  std::vector<float> S_cur(size_t(M) * size_t(D));
  std::vector<float> g_mean(size_t(B) * size_t(D), 0.0f);
  std::vector<float> g_slot2(size_t(B) * size_t(D), 0.0f);

  if (sp.UsesRmsNorm()) {
    RmsNormSites(x.data(), g_fin, S_cur.data(), M, D);
  } else {
    for (int m = 0; m < M; ++m) {
      const float* xm = x.data() + size_t(m) * size_t(D);
      float* om = S_cur.data() + size_t(m) * size_t(D);
      for (int d = 0; d < D; ++d) om[d] = xm[d] * g_fin[d];
    }
  }

  if (sp.HasMacroWCycle()) {
    const auto& mg = ir.macro_grid;
    const int Mm = mg.M;
    const float invM = 1.0f / float(Mm);
    const float* g_fin_mac = TPtr(ir.g_fin_mac, use_int8);
    const float* g_pm      = TPtr(ir.g_pm, use_int8);
    for (int b = 0; b < B; ++b) {
      float* sb = S_cur.data() + size_t(b) * size_t(N) * size_t(D);
      const float* mb = M_cur.data() + size_t(b) * size_t(Mm) * size_t(D);
      float* gm = g_mean.data()  + size_t(b) * size_t(D);
      float* g2 = g_slot2.data() + size_t(b) * size_t(D);
      for (int d = 0; d < D; ++d) {
        float mu = 0.0f;
        for (int sq = 0; sq < N; ++sq) mu += sb[size_t(sq) * size_t(D) + size_t(d)];
        gm[d] = mu * invN;
        float mmu = 0.0f;
        for (int m = 0; m < Mm; ++m) mmu += mb[size_t(m) * size_t(D) + size_t(d)];
        g2[d] = (mmu * invM) * g_fin_mac[d];
      }
      // S_pol[n, d] = g_fin * X[n, d] + g_pm * M_cur[reg_of[n], d]
      for (int sq = 0; sq < N; ++sq) {
        const int m = int(mg.reg_of[size_t(sq)]);
        float* s = sb + size_t(sq) * size_t(D);
        const float* mr = mb + size_t(m) * size_t(D);
        for (int d = 0; d < D; ++d) s[d] = std::fmaf(g_pm[d], mr[d], s[d]);
      }
    }
  } else {
    for (int b = 0; b < B; ++b) {
      const float* sb = S_cur.data() + size_t(b) * size_t(N) * size_t(D);
      float* gm = g_mean.data()  + size_t(b) * size_t(D);
      float* gs = g_slot2.data() + size_t(b) * size_t(D);
      for (int d = 0; d < D; ++d) {
        float mu = 0.0f;
        for (int sq = 0; sq < N; ++sq) mu += sb[size_t(sq) * size_t(D) + size_t(d)];
        mu *= invN;
        float v = 0.0f;
        for (int sq = 0; sq < N; ++sq) {
          const float df = sb[size_t(sq) * size_t(D) + size_t(d)] - mu;
          v += df * df;
        }
        gm[d] = mu;
        gs[d] = std::sqrt(v * invN + 1e-6f);
      }
    }
  }

  // 4. Value / WDL Readout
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
      const float* gm = g_mean.data()  + size_t(b) * size_t(D);
      const float* gs = g_slot2.data() + size_t(b) * size_t(D);
      const float* gp = gap.data()     + size_t(b) * size_t(C_in);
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
      const float* gm = g_mean.data()  + size_t(b) * size_t(D);
      const float* gs = g_slot2.data() + size_t(b) * size_t(D);
      const float* gp = gap.data()     + size_t(b) * size_t(C_in);
      float z[3]{};
      if (sp.val_head_mode == 1) {
        for (int k = 0; k < 3; ++k) {
          const float* wk = wwdl + size_t(k) * size_t(feat_dim);
          float acc = bwdl[k];
          for (int d = 0; d < D; ++d) acc += wk[d] * gm[d] + wk[D + d] * gs[d];
          for (int c = 0; c < C_in; ++c) acc += wk[2 * D + c] * gp[c];
          z[k] = acc;
        }
      } else {
        for (int j = 0; j < sp.val_hid; ++j) {
          const float* wj = wvh + size_t(j) * size_t(feat_dim);
          float acc = bvh[j];
          for (int d = 0; d < D; ++d) acc += wj[d] * gm[d] + wj[D + d] * gs[d];
          for (int c = 0; c < C_in; ++c) acc += wj[2 * D + c] * gp[c];
          hv[size_t(j)] = Siluf(acc);
        }
        for (int k = 0; k < 3; ++k) {
          const float* wk = wwdl + size_t(k) * size_t(sp.val_hid);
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

  // 5. Promo Readout
  if (out_promo && g.n_promo > 0) {
    const float* wpr   = TPtr(ir.W_promo, use_int8);
    const float* bpr   = TPtr(ir.b_promo, use_int8);
    const float* wpr_f = (sp.promo_mode == 1) ? TPtr(ir.W_promo_from, use_int8) : nullptr;
    const float* wpr_t = (sp.promo_mode == 1) ? TPtr(ir.W_promo_to,   use_int8) : nullptr;
    for (int b = 0; b < B; ++b) {
      const float* gm = g_mean.data()  + size_t(b) * size_t(D);
      const float* gs = g_slot2.data() + size_t(b) * size_t(D);
      const float* gp = gap.data()     + size_t(b) * size_t(C_in);
      if (sp.promo_mode == 1) {
        std::vector<float> glob_p(static_cast<size_t>(g.n_promo));
        for (int pr = 0; pr < g.n_promo; ++pr) {
          const float* wp = wpr + size_t(pr) * size_t(feat_dim);
          float acc = bpr[pr];
          for (int d = 0; d < D; ++d) acc += wp[d] * gm[d] + wp[D + d] * gs[d];
          for (int c = 0; c < C_in; ++c) acc += wp[2 * D + c] * gp[c];
          glob_p[size_t(pr)] = acc;
        }
        const float* sb = S_cur.data() + size_t(b) * size_t(N) * size_t(D);
        float* pb = out_promo + size_t(b) * size_t(2 * N * g.n_promo);
        for (int sq = 0; sq < N; ++sq) {
          const float* s = sb + size_t(sq) * size_t(D);
          for (int pr = 0; pr < g.n_promo; ++pr) {
            const float* wf = wpr_f + size_t(pr) * size_t(D);
            const float* wt = wpr_t + size_t(pr) * size_t(D);
            float pf = 0.0f, pt = glob_p[size_t(pr)];
            for (int d = 0; d < D; ++d) { pf += wf[d] * s[d]; pt += wt[d] * s[d]; }
            pb[size_t(sq) * size_t(g.n_promo) + size_t(pr)]     = pf;
            pb[size_t(N + sq) * size_t(g.n_promo) + size_t(pr)] = pt;
          }
        }
      } else {
        for (int pr = 0; pr < g.n_promo; ++pr) {
          const float* wp = wpr + size_t(pr) * size_t(feat_dim);
          float acc = bpr[pr];
          for (int d = 0; d < D; ++d) acc += wp[d] * gm[d] + wp[D + d] * gs[d];
          for (int c = 0; c < C_in; ++c) acc += wp[2 * D + c] * gp[c];
          out_promo[size_t(b) * size_t(g.n_promo) + size_t(pr)] = acc;
        }
      }
    }
  }

  // 6. Policy Readout
  if (!out_logits) return;
  if (g.IsBilinear()) {
    const int rp = g.pol_rank;
    const float inv_sr = 1.0f / std::sqrt(float(rp));
    std::vector<float> qf(size_t(M) * size_t(rp)), kt(size_t(M) * size_t(rp));
    std::vector<float> bf(static_cast<size_t>(M)), bt(static_cast<size_t>(M));
    GemmNt(S_cur.data(), TPtr(ir.W_from, use_int8), qf.data(), M, rp, D);
    GemmNt(S_cur.data(), TPtr(ir.W_to,   use_int8), kt.data(), M, rp, D);
    GemmNt(S_cur.data(), TPtr(ir.W_bf,   use_int8), bf.data(), M, 1,  D);
    GemmNt(S_cur.data(), TPtr(ir.W_bt,   use_int8), bt.data(), M, 1,  D);
    for (int b = 0; b < B; ++b) {
      const float* qfb = qf.data() + size_t(b) * size_t(N) * size_t(rp);
      const float* ktb = kt.data() + size_t(b) * size_t(N) * size_t(rp);
      const float* bfb = bf.data() + size_t(b) * size_t(N);
      const float* btb = bt.data() + size_t(b) * size_t(N);
      float* lg = out_logits + size_t(b) * size_t(N * N);
      for (int fr = 0; fr < N; ++fr) {
        const float* qrow = qfb + size_t(fr) * size_t(rp);
        const float bfr = bfb[fr];
        for (int to = 0; to < N; ++to) {
          const float* krow = ktb + size_t(to) * size_t(rp);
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
      const float* sb = S_cur.data() + size_t(b) * size_t(N) * size_t(D);
      const float* gm = g_mean.data() + size_t(b) * size_t(D);
      const float* gp = gap.data()    + size_t(b) * size_t(C_in);
      float* lg = out_logits + size_t(b) * size_t(n_act);
      for (int r = 0; r < rp; ++r) {
        float c = 0.0f;
        for (int ci = 0; ci < C_in; ++ci) c += vgap[r * C_in + ci] * gp[ci];
        const float* vp = vpol + size_t(r) * size_t(D);
        for (int d = 0; d < D; ++d) c += vp[d] * gm[d];
        ctx[size_t(r)] = c;
      }
      for (int sq = 0; sq < N; ++sq) {
        const float* s = sb + size_t(sq) * size_t(D);
        float val = bpol;
        for (int d = 0; d < D; ++d) val += wpol[d] * s[d];
        for (int r = 0; r < rp; ++r) {
          const float* up = upol + size_t(r) * size_t(D);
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

}  // namespace unified_detail

// =============================================================================
// 5. Unified `.ctrl1` Loader & Serializer (`types 7, 12, 13, 14, 15`, ANY `L >= 1`!)
// =============================================================================
inline UnifiedModelIR LoadUnifiedCtrl1(const std::string& path) {
  static constexpr char kMagic[8] = {'C', 'T', 'R', 'L', '1', 0, 0, 0};
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("LoadUnifiedCtrl1: cannot open " + path);

  char mag[8]{};
  f.read(mag, 8);
  if (!f || std::memcmp(mag, kMagic, 8) != 0)
    throw std::runtime_error("LoadUnifiedCtrl1: bad CTRL1 magic in " + path);
  uint32_t ver = 0u;
  f.read(reinterpret_cast<char*>(&ver), 4);
  if (!f || ver != 1u)
    throw std::runtime_error("LoadUnifiedCtrl1: unsupported CTRL1 version " + std::to_string(ver));

  uint32_t ghdr[14]{};
  float mscale = 1.0f;
  uint32_t chdr[12]{};
  f.read(reinterpret_cast<char*>(ghdr), sizeof(ghdr));
  f.read(reinterpret_cast<char*>(&mscale), sizeof(float));
  f.read(reinterpret_cast<char*>(chdr), sizeof(chdr));
  if (!f) throw std::runtime_error("LoadUnifiedCtrl1: truncated header in " + path);

  const uint32_t ct = chdr[0];
  if (ct != kUnifiedTypeHybridConvVit && ct != kUnifiedTypeMobiusS2 &&
      ct != kUnifiedTypePoincareH3 && ct != kUnifiedTypePoincareWCycle &&
      ct != kUnifiedTypePoincareWCycleL2) {
    throw std::runtime_error("LoadUnifiedCtrl1: unsupported ctrl_type=" + std::to_string(ct) +
                             " (supported unified types: 7, 12, 13, 14, 15) in " + path);
  }

  UnifiedModelIR ir;
  ir.ckpt_path = path;
  auto& sp = ir.spec;
  auto& g  = sp.game;

  g.game_id = ghdr[0];
  g.name = (g.game_id == kGameHex9)  ? "hex9"
         : (g.game_id == kGameGo9)   ? "go9"
         : (g.game_id == kGameChess) ? "chess"
         : (g.game_id == kGameHex11) ? "hex11"
                                     : "custom";
  g.R = int(ghdr[1]); g.C = int(ghdr[2]); g.N = g.R * g.C;
  g.Rm = int(ghdr[3]); g.Cm = int(ghdr[4]); g.Nm = g.Rm * g.Cm;
  g.C_in = int(ghdr[5]);
  g.sym_mode = int(ghdr[6]); g.macro_sym_mode = int(ghdr[7]);
  g.rel_bins = int(ghdr[8]); g.macro_rel_bins = int(ghdr[9]);
  g.policy_mode = ghdr[10]; g.pol_rank = int(ghdr[11]);
  g.n_actions = int(ghdr[12]); g.n_promo = int(ghdr[13]);
  g.margin_scale = mscale;

  sp.ctrl_type     = ct;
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
  sp.stem_3x3      = (flags & kUnifiedFlagStem3x3) != 0u;
  sp.prequantized  = (flags & kUnifiedFlagPrequant) != 0u;
  sp.opt_used_mp2s = (flags & kUnifiedFlagOptMp2s) != 0u;
  sp.use_loxo_rel  = (flags & kUnifiedFlagLoxoRel2D) != 0u;
  sp.d_h_attn      = int((flags >> 8) & 0xFFu);
  if (sp.d_h_attn <= 0) sp.d_h_attn = sp.D / std::max(1, sp.H);
  const int file_params = int(chdr[11]);

  if (sp.L < 1 || sp.K < 1 || sp.D <= 0) {
    throw std::runtime_error("LoadUnifiedCtrl1: invalid L/K/D in " + path);
  }
  if (!sp.UsesRmsNorm() && (sp.D % 3) != 0) {
    throw std::runtime_error("LoadUnifiedCtrl1: manifold arch requires D % 3 == 0 in " + path);
  }

  sp.topology = sp.HasMacroWCycle() ? TopologyKind::kWCycle
              : (g.R == 1)          ? TopologyKind::kSeq1D
              : (g.sym_mode == kSymHexC2) ? TopologyKind::kHex2D
                                          : TopologyKind::kGrid2D;

  ir.raw_params.resize(size_t(file_params));
  f.read(reinterpret_cast<char*>(ir.raw_params.data()),
         static_cast<std::streamsize>(ir.raw_params.size() * sizeof(float)));
  if (!f) throw std::runtime_error("LoadUnifiedCtrl1: truncated payload in " + path);

  const float* p = ir.raw_params.data();
  int cur = 0;
  auto take = [&](int sz) -> const float* {
    if (cur + sz > file_params)
      throw std::runtime_error("LoadUnifiedCtrl1: layout exceeds file_params in " + path);
    const float* ptr = p + cur;
    cur += sz;
    return ptr;
  };

  const int D = sp.D, H = sp.H, Da = sp.AttnDim(), df = sp.d_ff, ser = sp.se_r;
  int n_scales = 0, n_fp16 = 0;
  size_t n_bytes = 0u;
  auto acc_i8  = [&](const PackedTensor& t) { n_scales += t.NumScales(); n_bytes += t.Int8Bytes(); };
  auto acc_f16 = [&](const PackedTensor& t) { n_fp16 += t.Size(); n_bytes += size_t(t.Size()) * 2u; };

  // 1. Stem
  ir.W_in = PackedTensor::Pack("W_in", take(D * g.C_in), D, g.C_in, true);
  ir.b_in = unified_detail::PackFp16("b_in", take(D), 1, D);
  acc_i8(ir.W_in); acc_f16(ir.b_in);

  // 2. L >= 1 Blocks
  if (sp.HasDw5Stencil()) sp.dw5_st_k = UnifiedDw5StencilK(g.game_id);
  ir.blocks.resize(size_t(sp.L));
  for (int l = 0; l < sp.L; ++l) {
    auto& blk = ir.blocks[size_t(l)];
    const std::string pfx = "b" + std::to_string(l) + "_";
    blk.g_a = unified_detail::PackFp16(pfx + "g_a", take(D), 1, D);
    acc_f16(blk.g_a);
    if (sp.HasDw5Stencil()) {
      blk.W_st = PackedTensor::Pack(pfx + "W_st", take(D * sp.dw5_st_k), D, sp.dw5_st_k, true);
      acc_i8(blk.W_st);
    } else {
      blk.W_dw5 = PackedTensor::Pack(pfx + "W_dw5", take(D * 25), D, 25, true);
      acc_i8(blk.W_dw5);
    }
    blk.W_pw  = PackedTensor::Pack(pfx + "W_pw",  take(D * D),      D,      D, true);
    blk.W_qkv = PackedTensor::Pack(pfx + "W_qkv", take(3 * Da * D), 3 * Da, D, true);
    acc_i8(blk.W_pw); acc_i8(blk.W_qkv);
    if (sp.use_loxo_rel) {
      blk.loxo_a = unified_detail::PackFp16(pfx + "loxo_a", take(H), 1, H);
      blk.loxo_b = unified_detail::PackFp16(pfx + "loxo_b", take(H), 1, H);
      acc_f16(blk.loxo_a); acc_f16(blk.loxo_b);
    } else {
      blk.E_rel = PackedTensor::Pack(pfx + "E_rel", take(H * g.rel_bins), H, g.rel_bins, true);
      acc_i8(blk.E_rel);
    }
    blk.W_o = PackedTensor::Pack(pfx + "W_o", take(D * Da), D, Da, true);
    acc_i8(blk.W_o);
    if (ser > 0) {
      blk.W_se1 = PackedTensor::Pack(pfx + "W_se1", take(ser * 2 * D), ser, 2 * D, true);
      blk.b_se1 = unified_detail::PackFp16(pfx + "b_se1", take(ser), 1, ser);
      blk.W_se2 = PackedTensor::Pack(pfx + "W_se2", take(2 * D * ser), 2 * D, ser, true);
      blk.b_se2 = unified_detail::PackFp16(pfx + "b_se2", take(2 * D), 1, 2 * D);
      acc_i8(blk.W_se1); acc_f16(blk.b_se1); acc_i8(blk.W_se2); acc_f16(blk.b_se2);
    }
    blk.g_m  = unified_detail::PackFp16(pfx + "g_m", take(D), 1, D);
    blk.W_gu = PackedTensor::Pack(pfx + "W_gu", take(2 * df * D), 2 * df, D, true);
    blk.W_dn = PackedTensor::Pack(pfx + "W_dn", take(D * df), D, df, true);
    acc_f16(blk.g_m); acc_i8(blk.W_gu); acc_i8(blk.W_dn);
    if (sp.HasTether()) {
      blk.a_teth = unified_detail::PackFp16(pfx + "a_teth", take(D), 1, D);
      blk.b_mix  = unified_detail::PackFp16(pfx + "b_mix",  take(D), 1, D);
      acc_f16(blk.a_teth); acc_f16(blk.b_mix);
    }
  }

  // 3. Per-Tick Schedules & Macro W-Cycle
  ir.flq_a = unified_detail::PackFp16("flq_a", take(sp.K * D), sp.K, D);
  ir.flq_m = unified_detail::PackFp16("flq_m", take(sp.K * D), sp.K, D);
  ir.g_fin = unified_detail::PackFp16("g_fin", take(D), 1, D);
  acc_f16(ir.flq_a); acc_f16(ir.flq_m); acc_f16(ir.g_fin);
  if (sp.HasCurvature()) {
    ir.kap = unified_detail::PackFp16("kap", take(sp.HSpin()), 1, sp.HSpin());
    acc_f16(ir.kap);
  }
  if (sp.HasTickInputGain()) {
    ir.s_a = unified_detail::PackFp16("s_a", take(sp.K), 1, sp.K);
    ir.s_m = unified_detail::PackFp16("s_m", take(sp.K), 1, sp.K);
    acc_f16(ir.s_a); acc_f16(ir.s_m);
  }
  if (sp.HasMacroWCycle()) {
    const auto mg = BuildGenericMacroGrid(g.R, g.C, g.sym_mode);
    sp.K_m              = kUnifiedWCycleKm;
    sp.macro_M          = mg.M;
    sp.macro_bins       = mg.mac_bins;
    sp.macro_e_mac_int8 = mg.e_mac_is_int8;
    if (sp.HasSharedMacroQkv()) {
      ir.g_mqkv = unified_detail::PackFp16("g_mqkv", take(3 * Da), 1, 3 * Da);
      acc_f16(ir.g_mqkv);
    } else {
      ir.W_mqkv = PackedTensor::Pack("W_mqkv", take(3 * Da * D), 3 * Da, D, true);
      acc_i8(ir.W_mqkv);
    }
    if (sp.macro_e_mac_int8) {
      ir.E_mac = PackedTensor::Pack("E_mac", take(H * sp.macro_bins), H, sp.macro_bins, true);
      acc_i8(ir.E_mac);
    } else {
      ir.E_mac = unified_detail::PackFp16("E_mac", take(H * sp.macro_bins), H, sp.macro_bins);
      acc_f16(ir.E_mac);
    }
    if (!sp.HasSharedMacroQkv()) {
      ir.W_mo = PackedTensor::Pack("W_mo", take(D * Da), D, Da, true);
      acc_i8(ir.W_mo);
    }
    ir.g_mac     = unified_detail::PackFp16("g_mac",     take(D),          1,      D);
    ir.s_mac     = unified_detail::PackFp16("s_mac",     take(sp.K_m),     1,      sp.K_m);
    ir.flq_mac   = unified_detail::PackFp16("flq_mac",   take(sp.K_m * D), sp.K_m, D);
    ir.kap_mac   = unified_detail::PackFp16("kap_mac",   take(sp.HSpin()), 1,      sp.HSpin());
    ir.flq_fb    = unified_detail::PackFp16("flq_fb",    take(D),          1,      D);
    ir.flq_r2    = unified_detail::PackFp16("flq_r2",    take(D),          1,      D);
    ir.g_fin_mac = unified_detail::PackFp16("g_fin_mac", take(D),          1,      D);
    ir.g_pm      = unified_detail::PackFp16("g_pm",      take(D),          1,      D);
    acc_f16(ir.g_mac); acc_f16(ir.s_mac); acc_f16(ir.flq_mac); acc_f16(ir.kap_mac);
    acc_f16(ir.flq_fb); acc_f16(ir.flq_r2); acc_f16(ir.g_fin_mac); acc_f16(ir.g_pm);
  }

  // 4. Readout Heads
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
    throw std::runtime_error("LoadUnifiedCtrl1: consumed " + std::to_string(cur) +
                             " != file_params " + std::to_string(file_params) + " in " + path);
  }

  ir.total_params      = file_params;
  ir.total_int8_scales = n_scales;
  ir.total_fp16_params = n_fp16;
  ir.total_int8_bytes  = n_bytes;
  unified_detail::RebuildUnifiedLuts(ir);
  return ir;
}

inline void SaveUnifiedCtrl1(const UnifiedModelIR& ir, const std::string& path) {
  static constexpr char kMagic[8] = {'C', 'T', 'R', 'L', '1', 0, 0, 0};
  const uint32_t ver = 1u;
  const auto& sp = ir.spec;
  const auto& g  = sp.game;
  const uint32_t ghdr[14] = {
      g.game_id, uint32_t(g.R), uint32_t(g.C), uint32_t(g.Rm), uint32_t(g.Cm),
      uint32_t(g.C_in), uint32_t(g.sym_mode), uint32_t(g.macro_sym_mode),
      uint32_t(g.rel_bins), uint32_t(g.macro_rel_bins), g.policy_mode,
      uint32_t(g.pol_rank), uint32_t(g.n_actions), uint32_t(g.n_promo)
  };
  uint32_t flags = (sp.stem_3x3 ? kUnifiedFlagStem3x3 : 0u)
                 | (sp.prequantized ? kUnifiedFlagPrequant : 0u)
                 | (sp.opt_used_mp2s ? kUnifiedFlagOptMp2s : 0u)
                 | (sp.use_loxo_rel ? kUnifiedFlagLoxoRel2D : 0u)
                 | (uint32_t(sp.d_h_attn & 0xFF) << 8);
  const uint32_t chdr[12] = {
      sp.ctrl_type, uint32_t(sp.D), uint32_t(sp.H), uint32_t(sp.d_ff),
      uint32_t(sp.L), uint32_t(sp.K), uint32_t(sp.se_r),
      uint32_t(sp.val_head_mode), uint32_t(sp.val_hid), uint32_t(sp.promo_mode),
      flags, uint32_t(ir.raw_params.size())
  };
  std::ofstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("SaveUnifiedCtrl1: cannot open " + path);
  f.write(kMagic, 8);
  f.write(reinterpret_cast<const char*>(&ver), 4);
  f.write(reinterpret_cast<const char*>(ghdr), sizeof(ghdr));
  f.write(reinterpret_cast<const char*>(&g.margin_scale), sizeof(float));
  f.write(reinterpret_cast<const char*>(chdr), sizeof(chdr));
  f.write(reinterpret_cast<const char*>(ir.raw_params.data()),
          static_cast<std::streamsize>(ir.raw_params.size() * sizeof(float)));
  if (!f) throw std::runtime_error("SaveUnifiedCtrl1: write failed for " + path);
}

// Zero-Shot Board Geometry Transfer (e.g., Hex 9x9 <-> Hex 11x11!)
inline void UnifiedAdaptBoardGeometry(UnifiedModelIR& ir, uint32_t new_game_id) {
  if (!ir.spec.use_loxo_rel)
    throw std::runtime_error("UnifiedAdaptBoardGeometry: requires use_loxo_rel == true");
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
    throw std::runtime_error("UnifiedAdaptBoardGeometry: unsupported target game_id " + std::to_string(new_game_id));
  }
  const auto& og = ir.spec.game;
  if (ng.C_in != og.C_in || ng.policy_mode != og.policy_mode ||
      ng.pol_rank != og.pol_rank || ng.n_promo != og.n_promo) {
    throw std::runtime_error("UnifiedAdaptBoardGeometry: incompatible head/C_in");
  }
  ng.promo_mode   = og.promo_mode;
  ng.margin_scale = og.margin_scale;
  ir.spec.game = ng;
  unified_detail::RebuildUnifiedLuts(ir);
}

inline void EvalUnifiedReferenceFP32Float(const UnifiedModelIR& ir, const float* planes_chw_f32, int B,
                                          float* out_logits, float* out_val,
                                          float* out_mar = nullptr, float* out_promo = nullptr,
                                          bool unscale_margin = false) {
  unified_detail::EvalUnifiedRefImpl(ir, planes_chw_f32, B, false, out_logits, out_val,
                                     out_mar, out_promo, unscale_margin);
}

inline void EvalUnifiedReferenceINT8Float(const UnifiedModelIR& ir, const float* planes_chw_f32, int B,
                                          float* out_logits, float* out_val,
                                          float* out_mar = nullptr, float* out_promo = nullptr,
                                          bool unscale_margin = false) {
  unified_detail::EvalUnifiedRefImpl(ir, planes_chw_f32, B, true, out_logits, out_val,
                                     out_mar, out_promo, unscale_margin);
}

inline void EvalUnifiedReferenceFP32(const UnifiedModelIR& ir, const uint8_t* planes_chw_u8, int B,
                                     float* out_logits, float* out_val,
                                     float* out_mar = nullptr, float* out_promo = nullptr,
                                     bool unscale_margin = false) {
  const size_t n = size_t(B) * size_t(ir.spec.game.C_in) * size_t(ir.spec.game.N);
  std::vector<float> f(n);
  for (size_t i = 0; i < n; ++i) f[i] = float(planes_chw_u8[i]);
  unified_detail::EvalUnifiedRefImpl(ir, f.data(), B, false, out_logits, out_val,
                                     out_mar, out_promo, unscale_margin);
}

inline void EvalUnifiedReferenceINT8(const UnifiedModelIR& ir, const uint8_t* planes_chw_u8, int B,
                                     float* out_logits, float* out_val,
                                     float* out_mar = nullptr, float* out_promo = nullptr,
                                     bool unscale_margin = false) {
  const size_t n = size_t(B) * size_t(ir.spec.game.C_in) * size_t(ir.spec.game.N);
  std::vector<float> f(n);
  for (size_t i = 0; i < n; ++i) f[i] = float(planes_chw_u8[i]);
  unified_detail::EvalUnifiedRefImpl(ir, f.data(), B, true, out_logits, out_val,
                                     out_mar, out_promo, unscale_margin);
}

class UnifiedReferenceEvaluator final : public IEvaluator {
 public:
  explicit UnifiedReferenceEvaluator(const UnifiedModelIR& ir, bool use_int8 = true, int max_batch = 64)
      : ir_(ir), use_int8_(use_int8), spec_(ir.ToEvalSpec(max_batch)),
        name_(std::string("UnifiedRef-") + ir.spec.ArchName() + (use_int8 ? "-INT8" : "-FP32")) {}

  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override { return name_.c_str(); }

  void EvalBatch(const uint8_t* planes_u8, int B,
                 float* out_logits, float* out_val,
                 float* out_mar = nullptr, float* out_promo = nullptr) override {
    if (use_int8_) EvalUnifiedReferenceINT8(ir_, planes_u8, B, out_logits, out_val, out_mar, out_promo);
    else           EvalUnifiedReferenceFP32(ir_, planes_u8, B, out_logits, out_val, out_mar, out_promo);
  }

  void EvalBatchFloat(const float* planes_f32, int B,
                      float* out_logits, float* out_val,
                      float* out_mar = nullptr, float* out_promo = nullptr) override {
    if (use_int8_) EvalUnifiedReferenceINT8Float(ir_, planes_f32, B, out_logits, out_val, out_mar, out_promo);
    else           EvalUnifiedReferenceFP32Float(ir_, planes_f32, B, out_logits, out_val, out_mar, out_promo);
  }

 private:
  const UnifiedModelIR& ir_;
  bool use_int8_ = true;
  EvalSpec spec_{};
  std::string name_;
};

}  // namespace spinor_turbo

namespace spinorflow {
using namespace spinor_turbo;
}  // namespace spinorflow
