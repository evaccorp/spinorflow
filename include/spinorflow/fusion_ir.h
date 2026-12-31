#pragma once

// =============================================================================
// SpinorFlow v3 :: General Fusion Graph IR, Mixed-Precision Codebook Registry
//                  (`NF3_G16`, `NF4_G32`, `ROW_I8`, `VEC_I8`, `FP16`, `FP32`),
//                  Auxiliary Head DCE, Producer-Consumer Fusion, SMEM Coloring,
//                  & Constant-Bank Packing (`fusion_ir.h`)
//
//   Architecture-agnostic compiler IR for ANY spinor PDE, multi-stage coupled
//   fixed-point cascade, or standard neural network (e.g., S7 PDEC1, S8
//   SpinorFlow, KataHex-128k b10c64nbt, ConvNeXt-SE-128k, Looped-ViT-128k).
//
//   Self-contained C++20 & nvcc-safe (zero CUDA/SIMD/PyTorch dependencies).
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace spinor_turbo {

// =============================================================================
// 1. General Fusion Op Primitives & Mixed-Precision Quantization Descriptors
// =============================================================================
enum class FusionOpKind : uint32_t {
  kHexStencilR1          = 0u,   // 7-tap radius-1 hex stencil (sym + chiral antisym orbits)
  kHexStencilR2          = 1u,   // 19-tap radius-2 / 2-bridge local hex coupling
  kS2LlgStep             = 2u,   // Exact Cayley-retracted S^2-LLG spinor PDE step
  kVariationalHuberPhi4  = 3u,   // Exact -grad Phi_4^Huber(x_e, x_o) + cubic/O*O block
  kYukawaAttn2D          = 4u,   // 2D Yukawa / RelPos FlashAttention-2
  kMultiAnchorSkip       = 5u,   // Arbitrary DAG skip / multi-anchor blend edge
  kCoupledFixedPointLoop = 6u,   // Cold/warm coupled fixed-point cascade (e.g., ExactXAXB)
  kMixedQuantMatmul      = 7u,   // General mixed-precision matmul (NF3/NF4/INT8/FP16/FP32)
  kGlobalPoolSe          = 8u,   // Global pooling + Squeeze-Excite / KataGo GPool modulation
  kRmsNorm               = 9u,   // Channel RMSNorm / Fixup norm
  kSwiGlu                = 10u,  // Gated SwiGLU / GELU / SiLU pointwise MLP
  kReadoutHead           = 11u,  // Policy + Value + Margin readout head
  kAuxDiscardHead        = 12u,  // Training-only auxiliary head (DCE-pruned at deploy!)
  // SpinorFlow v3 LLG-LLM (`LLGLAB01` v2) 1D geometric sequence operators
  kUvByteConvPack        = 13u,  // Stride-4 UV Byte Embed + Causal Conv1D + Pack4 + W_in + Manifold Stem
  kLoxoRelCausal1D       = 14u,  // 1D Causal d_head=64 RoPE / SO(63) Damped / 32-plane Gilbert Loxo-Rel (+ 2:1 Chiral GQA)
  kSu2PovmSoftmax        = 15u,  // Chiral SU(2) POVM 2x2 Born-Lowdin matrix softmax (Z^{-1/2} W Z^{-1/2})
  kHypersphereGyroStep   = 16u,  // S^{D-1} / (S^{63})^H half-Larmor + commuting Gyro(F) + Mobius boost + SO(64)^H bridge
  kTrueLlbGyroStep       = 17u,  // True LLB (B^{64}_c)^H hyperbolic geodesic anchor + Gyro(F) + boost + radial relax + log_0^c
  kUvCausalScribe        = 18u,  // ShiftRight(s_bos) + W_unpatch + IntraCellCausal(6 pairs) + W_lm
};

inline const char* FusionOpName(FusionOpKind op) noexcept {
  switch (op) {
    case FusionOpKind::kHexStencilR1:          return "HEX_STENCIL_R1";
    case FusionOpKind::kHexStencilR2:          return "HEX_STENCIL_R2";
    case FusionOpKind::kS2LlgStep:             return "S2_LLG_STEP";
    case FusionOpKind::kVariationalHuberPhi4:  return "VARIATIONAL_HUBER_PHI4";
    case FusionOpKind::kYukawaAttn2D:          return "YUKAWA_ATTN_2D";
    case FusionOpKind::kMultiAnchorSkip:       return "MULTI_ANCHOR_SKIP";
    case FusionOpKind::kCoupledFixedPointLoop: return "COUPLED_FIXED_POINT_LOOP";
    case FusionOpKind::kMixedQuantMatmul:      return "MIXED_QUANT_MATMUL";
    case FusionOpKind::kGlobalPoolSe:          return "GLOBAL_POOL_SE";
    case FusionOpKind::kRmsNorm:               return "RMS_NORM";
    case FusionOpKind::kSwiGlu:                return "SWIGLU";
    case FusionOpKind::kReadoutHead:           return "READOUT_HEAD";
    case FusionOpKind::kAuxDiscardHead:        return "AUX_DISCARD_HEAD";
    case FusionOpKind::kUvByteConvPack:        return "UV_BYTE_CONV_PACK";
    case FusionOpKind::kLoxoRelCausal1D:       return "LOXO_REL_CAUSAL_1D";
    case FusionOpKind::kSu2PovmSoftmax:        return "SU2_POVM_SOFTMAX";
    case FusionOpKind::kHypersphereGyroStep:   return "HYPERSPHERE_GYRO_STEP";
    case FusionOpKind::kTrueLlbGyroStep:       return "TRUE_LLB_GYRO_STEP";
    case FusionOpKind::kUvCausalScribe:        return "UV_CAUSAL_SCRIBE";
    default:                                   return "UNKNOWN_OP";
  }
}

enum class QuantFormat : uint32_t {
  kFp32     = 0u,  // 32-bit raw float
  kFp16     = 1u,  // 16-bit IEEE-754 binary16
  kRowI8    = 2u,  // per-row symmetric INT8 + FP16 scale
  kVecI8    = 3u,  // per-tensor symmetric INT8 + FP16 scale
  kNf4G32   = 4u,  // 4-bit Dettmers QLoRA NF4 (g=32, lo/hi nibble + FP16 scale)
  kNf3G16   = 5u,  // 3-bit 8-level Lloyd-Max NF3 (g=16, 48b LSB bitstream + FP16 scale)
  kNf3G16U8 = 6u,  // 3-bit 8-level Lloyd-Max NF3 double-quant (1 FP16 macro + ng u8 sub-scales + 6*ng 48b bitstream)
  kNvfp4G16 = 7u,  // 4-bit Blackwell sm_120a native E2M1 FP4 (g=16, 8B nibbles + 1B UE4M3 scale = 9B/group)
};

inline const char* QuantFormatName(QuantFormat q) noexcept {
  switch (q) {
    case QuantFormat::kFp32:     return "FP32";
    case QuantFormat::kFp16:     return "FP16";
    case QuantFormat::kRowI8:    return "ROW_I8";
    case QuantFormat::kVecI8:    return "VEC_I8";
    case QuantFormat::kNf4G32:   return "NF4_G32";
    case QuantFormat::kNf3G16:   return "NF3_G16";
    case QuantFormat::kNf3G16U8: return "NF3_G16_U8";
    case QuantFormat::kNvfp4G16: return "NVFP4_G16";
    default:                     return "UNKNOWN_QUANT";
  }
}

// Canonical 16-level Dettmers QLoRA NF4 codebook in [-1, +1] (0 stored codebook bytes)
inline constexpr std::array<float, 16> kSpinorNf4Lut = {
    -1.0f,
    -0.6961928009986877f,
    -0.5250730514526367f,
    -0.39491748809814453f,
    -0.28444138169288635f,
    -0.18477343022823334f,
    -0.09105003625154495f,
     0.0f,
     0.07958029955625534f,
     0.16093020141124725f,
     0.24611230194568634f,
     0.33791524171829224f,
     0.44070982933044434f,
     0.5626170039176941f,
     0.7229568362236023f,
     1.0f,
};

// Canonical 8-level Symmetric Lloyd-Max Optimal N(0,1) quantizer normalized to [-1, +1]
// (Sign-symmetric: kSpinorNf3Lut[7 - q] == -kSpinorNf3Lut[q]; 0 stored codebook bytes!)
inline constexpr std::array<float, 8> kSpinorNf3Lut = {
    -1.0000000000000000f,
    -0.6245087004971314f,
    -0.3513122541179007f,
    -0.1138941218785230f,
     0.1138941218785230f,
     0.3513122541179007f,
     0.6245087004971314f,
     1.0000000000000000f,
};

inline size_t QuantPackedBytes(int rows, int cols, QuantFormat q, int group_size = 0) noexcept {
  const size_t n = size_t(std::max(0, rows)) * size_t(std::max(0, cols));
  if (n == 0u) return 0u;
  switch (q) {
    case QuantFormat::kFp32:  return 4u * n;
    case QuantFormat::kFp16:  return 2u * n;
    case QuantFormat::kRowI8: return n + 2u * size_t(std::max(1, rows));
    case QuantFormat::kVecI8: return n + 2u;
    case QuantFormat::kNf4G32: {
      const size_t g = size_t((group_size > 0) ? group_size : 32);
      const size_t n_groups = (n + g - 1u) / g;
      return ((n + 1u) / 2u) + 2u * n_groups;
    }
    case QuantFormat::kNf3G16: {
      const size_t g = size_t((group_size > 0) ? group_size : 16);
      const size_t n_groups = (n + g - 1u) / g;
      // 3 bits per weight (packed LSB bitstream: 16 weights = 48 bits = 6 B) + FP16 scale (2 B) = 8 B/group!
      return ((3u * n + 7u) / 8u) + 2u * n_groups;
    }
    case QuantFormat::kNf3G16U8: {
      const size_t g = size_t((group_size > 0) ? group_size : 16);
      const size_t n_groups = (n + g - 1u) / g;
      // 1 FP16 macro-scale (2 B) + ng uint8 sub-scales (ng B) + 6*ng packed 48-bit LSB bitstreams = 2 + 7*ng B!
      return 2u + n_groups + ((3u * n + 7u) / 8u);
    }
    case QuantFormat::kNvfp4G16: {
      const size_t g = size_t((group_size > 0) ? group_size : 16);
      const size_t n_groups = (n + g - 1u) / g;
      // Blackwell NVFP4: 4-bit E2M1 nibbles + 1 B UE4M3 scale per 16 weights (+ 4 B FP32 tensor scale)
      return 4u + n_groups + ((n + 1u) / 2u);
    }
    default:
      return 4u * n;
  }
}

// Canonical 16-level Blackwell E2M1 FP4 values (signed 4-bit nibbles, 0..7 positive, 8..15 negative)
inline constexpr std::array<float, 16> kSpinorNvfp4Lut = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

struct QuantCodebookSpec {
  std::string lut_id;
  QuantFormat format = QuantFormat::kFp32;
  int pack_bits      = 32;
  int group_size     = 0;
  std::string scale_dtype = "none";   // "none" | "fp16" | "fp32"
  std::string pack_layout = "dense";  // "dense" | "lo_hi_nibble" | "lsb_bitstream"
  std::vector<float> lut;
};

struct WeightTensorDesc {
  std::string name;
  int tensor_index = -1;
  int rows = 1;
  int cols = 1;
  QuantFormat quant = QuantFormat::kFp32;
  int group_size = 0;
  std::string lut_id;
  size_t packed_bytes = 0u;
  size_t expanded_fp32_bytes = 0u;
  bool prefer_cmem = false;   // high-reuse small stencils/scalars -> cmem[3] candidate
  bool is_aux_only = false;   // training-only tensor -> auto-DCE'd at inference deploy
  int stage_id = -1;          // -1 = global/shared, 0..S-1 = stage-local

  void FinalizeBytes() noexcept {
    const size_t n = size_t(std::max(0, rows)) * size_t(std::max(0, cols));
    expanded_fp32_bytes = n * sizeof(float);
    packed_bytes = QuantPackedBytes(rows, cols, quant, group_size);
    if (lut_id.empty()) {
      if (quant == QuantFormat::kNf4G32) lut_id = "nf4_g32";
      else if (quant == QuantFormat::kNf3G16) lut_id = "nf3_g16";
      else if (quant == QuantFormat::kNf3G16U8) lut_id = "nf3_g16_u8";
      else if (quant == QuantFormat::kNvfp4G16) lut_id = "nvfp4_g16";
    }
    if (group_size == 0) {
      if (quant == QuantFormat::kNf4G32) group_size = 32;
      else if (quant == QuantFormat::kNf3G16 || quant == QuantFormat::kNf3G16U8 ||
               quant == QuantFormat::kNvfp4G16) group_size = 16;
    }
  }
};

struct EpilogueSpec {
  std::string act;           // "", "silu", "gelu", "tanh", "cubic_huber"
  std::string bias_weight;
  std::string scale_weight;
  std::string residual_src;
  bool fold_in_reg = true;
};

struct FusionOpNode {
  std::string id;
  FusionOpKind op = FusionOpKind::kMixedQuantMatmul;
  std::string phase = "main";        // "pde", "stem", "stage_2a", "stage_2b", "trunk", "readout", "aux"
  int stage_idx = -1;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  std::vector<std::string> weights;
  EpilogueSpec epilogue;
  std::map<std::string, std::string> attrs;  // generic stringified attributes
  size_t smem_scratch_bytes = 0u;    // peak scratch bytes inside this op
  size_t live_out_bytes     = 0u;    // persistent activation bytes produced by this op
  int est_gpu_regs          = 64;    // conservative sm_89 register pressure estimate
  int est_avx2_ymms         = 14;    // conservative AVX2 YMM live register count (<= 16)
  double flops_per_board    = 0.0;
  bool in_reg_dequant       = false;
  bool vnni_eligible        = false;
  bool is_live_output       = false; // true for deployed policy/value/margin/state outputs
};

struct StateChannelSlice {
  std::string name;      // e.g. "S", "X_A", "X_B", "u_stem"
  int channels = 0;
  int offset_ch = 0;
  std::string sym_map;   // "spin_opp" | "catcher_opp" | "none"
};

// Binary-exact POD configuration matching `LLGLAB01` v2 checkpoint headers
// (arms E0..E6 across 10M & 40M scales, Lie-Trotter & Macaron-Strang splitting).
enum class LlgArmId : int32_t {
  kE0_ControlRopeSwiGlu     = 0,
  kE1_Sphere383DopplerGlu   = 1,
  kE2_Sphere383PureBilinear = 2,
  kE3_Lattice6x64Macaron    = 3,
  kE4_Lattice6x64EtaZero    = 4,
  kE5_Poincare6x64Macaron   = 5,
  kE6_Sphere383ChiralGqa    = 6,
};

enum class LlgManifoldKind : int32_t {
  kEuclideanRmsNorm = 0,
  kSingleSphere     = 1,
  kHeadSpheres      = 2,
  kPoincareBall     = 3,
};

enum class LlgAttnKind : int32_t {
  kRopeControl    = 0,
  kSo63Damped     = 1,
  kLoxoRelSu2Povm = 2,
  kLoxoChiralGqa  = 3,
  kLoxoNaiveGqa   = 4,
};

enum class LlgLocalFieldKind : int32_t {
  kSwiGlu       = 0,
  kTwoStateGlu  = 1,
  kPureBilinear = 2,
};

enum class LlgSplittingKind : int32_t {
  kLieTrotter    = 0,
  kMacaronStrang = 1,
};

struct LlgLabCkptConfig {
  LlgArmId arm                  = LlgArmId::kE2_Sphere383PureBilinear;
  LlgManifoldKind manifold      = LlgManifoldKind::kSingleSphere;
  LlgAttnKind attn              = LlgAttnKind::kLoxoRelSu2Povm;
  LlgLocalFieldKind local_field = LlgLocalFieldKind::kPureBilinear;
  LlgSplittingKind splitting    = LlgSplittingKind::kLieTrotter;

  int32_t vocab_size    = 256;
  int32_t stride        = 4;
  int32_t d_byte        = 128;
  int32_t conv_k        = 5;
  int32_t d_model       = 384;
  int32_t n_heads       = 6;
  int32_t d_head        = 64;
  int32_t d_ff          = 960;
  int32_t n_pre         = 1;
  int32_t n_core        = 3;
  int32_t n_loops       = 3;
  int32_t n_coda        = 1;
  int32_t n_nope_heads  = 2;
  float rope_theta          = 10000.0f;
  float poincare_c_min      = 0.15f;
  float poincare_c_max      = 0.75f;
  float poincare_stem_scale = 0.75f;
  float poincare_me_sq_min  = 0.15f;
  float poincare_me_sq_max  = 0.75f;
  float mobius_vmax         = 0.40f;
  float loxo_eps_sq         = 1.0e-4f;
  bool use_pure_bilinear_in_e5 = false;
  bool use_su2_povm            = true;
  bool use_procrustes_bridge   = true;
  bool use_unit_norm_ao        = true;
  bool use_tf32                = false;
  bool force_adamw             = false;

  bool IsGqa2To1() const noexcept {
    return attn == LlgAttnKind::kLoxoChiralGqa || attn == LlgAttnKind::kLoxoNaiveGqa;
  }
  bool IsSu2Loxo() const noexcept {
    return attn == LlgAttnKind::kLoxoRelSu2Povm || IsGqa2To1();
  }
  int32_t NKvHeads() const noexcept { return IsGqa2To1() ? (n_heads / 2) : n_heads; }
  int32_t DKv() const noexcept { return NKvHeads() * d_head; }
  int32_t NUniqueBlocks() const noexcept { return n_pre + n_core + n_coda; }
  int32_t NEffectiveBlocks(int32_t loops_override = -1) const noexcept {
    const int32_t R = (loops_override > 0) ? loops_override : n_loops;
    return n_pre + n_core * R + n_coda;
  }
  int32_t NCycleSlots() const noexcept { return n_pre + n_core * n_loops + n_coda; }
  int32_t NVGroups() const noexcept {
    return (manifold == LlgManifoldKind::kSingleSphere) ? 1 : n_heads;
  }
};
static_assert(sizeof(LlgLabCkptConfig) == 112u, "LlgLabCkptConfig must match LLGLAB01 v2 POD layout (112 B)");

struct FusionGraphIR {
  std::string model_name;
  std::string format_tag;     // "pdec1_v4" | "b128_v1" | "ctrl1" | "mgv3" | "llglab_v2"
  int board_r = 11;
  int board_c = 11;
  int board_n = 121;
  int in_channels = 8;
  size_t byte_cap_payload = 127390u;
  std::vector<QuantCodebookSpec> quant_luts;
  std::vector<WeightTensorDesc> weights;
  std::vector<FusionOpNode> ops;
  std::vector<StateChannelSlice> state_layout;
  int state_channels_total = 0;
  bool supports_warm_start = false;
  bool has_llglab_cfg = false;
  LlgLabCkptConfig llglab_cfg{};
};

struct FusionGroup {
  std::string group_id;
  std::string phase;
  std::vector<std::string> op_ids;
  std::vector<std::string> fused_quant_formats;
  bool in_reg_dequant = false;
  bool single_cta_eligible = true;
  size_t peak_smem_bytes = 0u;
  int est_gpu_regs = 64;
  int est_avx2_ymms = 14;
};

struct SmemBufferAlloc {
  std::string name;
  std::string phase;
  size_t offset_bytes = 0u;
  size_t size_bytes = 0u;
  int swizzle_xor_mask = 0;
  int stride_elems = 0;
  std::string dtype = "fp16";
};

struct CmemPlacement {
  std::string weight_name;
  size_t offset_bytes = 0u;
  size_t size_bytes = 0u;
};

struct GeneralFusionPlan {
  std::string schema_version = "spinorflow.v3.fused_plan";
  std::string model_name;
  std::string gpu_arch = "sm_89";
  std::string cpu_isa  = "avx2_fma_vnni";

  // DCE results
  std::vector<std::string> dce_removed_ops;
  std::vector<std::string> dce_removed_weights;
  size_t dce_saved_bytes = 0u;

  // Deployed footprint
  size_t deployed_params = 0u;
  size_t deployed_payload_bytes = 0u;
  bool within_byte_cap = true;
  double total_flops_per_board = 0.0;

  // Fusion groups & memory coloring
  std::vector<FusionGroup> fusion_groups;
  std::vector<SmemBufferAlloc> smem_allocs;
  size_t total_smem_bytes = 0u;
  size_t gpu_smem_limit_bytes = 101376u;

  std::vector<CmemPlacement> cmem_allocs;
  std::vector<std::string> l2_overflow_weights;
  size_t total_cmem_bytes = 0u;
  size_t gpu_cmem_limit_bytes = 65536u;

  // Register & tile verdicts
  int peak_gpu_regs = 0;
  int gpu_reg_limit = 128;
  int peak_avx2_ymms = 0;
  int avx2_ymm_limit = 16;
  int gpu_block_threads = 512;
  int cpu_tile_c = 32;
  int cpu_l1_k_blk = 64;
  std::vector<std::string> vnni_eligible_ops;

  // Combinatorial Schedule Autotuner parameters (populated by schedule_autotuner.h)
  int tile_m = 16;
  int tile_n = 16;
  int tile_k = 16;
  int smem_swizzle = 2;              // 0=linear, 1=xor2, 2=SwizH2(xor4), 3=xor8
  size_t cmem_split_bytes = 65536u;
  bool in_reg_dequant_enabled = true;
  uint64_t vnni_mask = ~uint64_t(0);
  uint64_t autotune_evaluated = 0u;
  uint64_t autotune_valid = 0u;
  double autotune_schedules_per_sec = 0.0;
  double autotune_est_gpu_us = 0.0;
  double autotune_est_cpu_us = 0.0;

  bool gpu_fits_single_cta = true;
  bool gpu_zero_spill_verified = true;
  bool cpu_zero_spill_verified = true;
  std::string verdict = "PASS";

  std::string ToJson(const FusionGraphIR& g) const {
    auto esc = [](const std::string& s) {
      std::string out;
      out.reserve(s.size() + 4);
      for (char ch : s) {
        if (ch == '"' || ch == '\\') out.push_back('\\');
        out.push_back(ch);
      }
      return out;
    };
    std::ostringstream os;
    os << std::setprecision(9);
    os << "{\n"
       << "  \"schema_version\": \"" << schema_version << "\",\n"
       << "  \"model_name\": \"" << esc(model_name) << "\",\n"
       << "  \"format_tag\": \"" << esc(g.format_tag) << "\",\n"
       << "  \"board\": {\"R\": " << g.board_r << ", \"C\": " << g.board_c
       << ", \"N\": " << g.board_n << ", \"C_in\": " << g.in_channels << "},\n"
       << "  \"quant_luts\": {\n";
    for (size_t i = 0; i < g.quant_luts.size(); ++i) {
      const auto& q = g.quant_luts[i];
      os << "    \"" << esc(q.lut_id) << "\": {\"format\": \"" << QuantFormatName(q.format)
         << "\", \"pack_bits\": " << q.pack_bits << ", \"group_size\": " << q.group_size
         << ", \"scale_dtype\": \"" << q.scale_dtype << "\", \"pack_layout\": \"" << q.pack_layout
         << "\", \"values\": [";
      for (size_t j = 0; j < q.lut.size(); ++j) {
        if (j) os << ", ";
        os << q.lut[j];
      }
      os << "]}" << (i + 1 < g.quant_luts.size() ? "," : "") << "\n";
    }
    os << "  },\n"
       << "  \"dce\": {\"removed_ops\": [";
    for (size_t i = 0; i < dce_removed_ops.size(); ++i) {
      if (i) os << ", ";
      os << "\"" << esc(dce_removed_ops[i]) << "\"";
    }
    os << "], \"removed_weights\": [";
    for (size_t i = 0; i < dce_removed_weights.size(); ++i) {
      if (i) os << ", ";
      os << "\"" << esc(dce_removed_weights[i]) << "\"";
    }
    os << "], \"saved_bytes\": " << dce_saved_bytes << "},\n"
       << "  \"footprint\": {\"deployed_params\": " << deployed_params
       << ", \"deployed_payload_bytes\": " << deployed_payload_bytes
       << ", \"byte_cap_payload\": " << g.byte_cap_payload
       << ", \"within_byte_cap\": " << (within_byte_cap ? "true" : "false")
       << ", \"flops_per_board\": " << std::fixed << std::setprecision(1) << total_flops_per_board
       << std::defaultfloat << std::setprecision(9) << "},\n"
       << "  \"fusion_groups\": [\n";
    for (size_t i = 0; i < fusion_groups.size(); ++i) {
      const auto& fg = fusion_groups[i];
      os << "    {\"group_id\": \"" << esc(fg.group_id) << "\", \"phase\": \"" << esc(fg.phase)
         << "\", \"in_reg_dequant\": " << (fg.in_reg_dequant ? "true" : "false")
         << ", \"peak_smem_bytes\": " << fg.peak_smem_bytes
         << ", \"est_gpu_regs\": " << fg.est_gpu_regs
         << ", \"est_avx2_ymms\": " << fg.est_avx2_ymms
         << ", \"op_ids\": [";
      for (size_t j = 0; j < fg.op_ids.size(); ++j) {
        if (j) os << ", ";
        os << "\"" << esc(fg.op_ids[j]) << "\"";
      }
      os << "]}" << (i + 1 < fusion_groups.size() ? "," : "") << "\n";
    }
    os << "  ],\n"
       << "  \"gpu_schedule\": {\"arch\": \"" << gpu_arch
       << "\", \"block_threads\": " << gpu_block_threads
       << ", \"tile_m\": " << tile_m
       << ", \"tile_n\": " << tile_n
       << ", \"tile_k\": " << tile_k
       << ", \"smem_swizzle\": " << smem_swizzle
       << ", \"cmem_split_bytes\": " << cmem_split_bytes
       << ", \"in_reg_dequant\": " << (in_reg_dequant_enabled ? "true" : "false")
       << ", \"total_smem_bytes\": " << total_smem_bytes
       << ", \"smem_limit_bytes\": " << gpu_smem_limit_bytes
       << ", \"total_cmem_bytes\": " << total_cmem_bytes
       << ", \"cmem_limit_bytes\": " << gpu_cmem_limit_bytes
       << ", \"peak_regs\": " << peak_gpu_regs
       << ", \"reg_limit\": " << gpu_reg_limit
       << ", \"fits_single_cta\": " << (gpu_fits_single_cta ? "true" : "false")
       << ", \"zero_spill_verified\": " << (gpu_zero_spill_verified ? "true" : "false") << "},\n"
       << "  \"cpu_schedule\": {\"isa\": \"" << cpu_isa
       << "\", \"tile_c\": " << cpu_tile_c
       << ", \"l1_k_blk\": " << cpu_l1_k_blk
       << ", \"vnni_mask\": " << vnni_mask
       << ", \"peak_ymms\": " << peak_avx2_ymms
       << ", \"ymm_limit\": " << avx2_ymm_limit
       << ", \"zero_spill_verified\": " << (cpu_zero_spill_verified ? "true" : "false")
       << ", \"state_channels_total\": " << g.state_channels_total
       << ", \"supports_warm_start\": " << (g.supports_warm_start ? "true" : "false") << "},\n"
       << "  \"autotune\": {\"evaluated\": " << autotune_evaluated
       << ", \"valid\": " << autotune_valid
       << ", \"schedules_per_sec\": " << std::fixed << std::setprecision(1) << autotune_schedules_per_sec
       << ", \"est_gpu_us\": " << std::setprecision(3) << autotune_est_gpu_us
       << ", \"est_cpu_us\": " << autotune_est_cpu_us
       << std::defaultfloat << std::setprecision(9) << "},\n"
       << "  \"verdict\": \"" << verdict << "\"\n"
       << "}";
    return os.str();
  }
};

// =============================================================================
// 2. Generic Producer-Consumer Fusion, Aux-Head DCE, SMEM Coloring & cmem[3] Packer
// =============================================================================
inline GeneralFusionPlan PlanGeneralFusionGraph(
    const FusionGraphIR& graph,
    const std::string& gpu_arch = "sm_89",
    const std::string& cpu_isa  = "avx2_fma_vnni",
    size_t gpu_smem_limit = 101376u,
    size_t gpu_cmem_limit = 65536u) {
  GeneralFusionPlan plan;
  plan.model_name           = graph.model_name;
  plan.gpu_arch             = gpu_arch;
  plan.cpu_isa              = cpu_isa;
  plan.gpu_smem_limit_bytes = gpu_smem_limit;
  plan.gpu_cmem_limit_bytes = gpu_cmem_limit;

  // Map weights by name for O(1) lookup
  std::unordered_map<std::string, WeightTensorDesc> wmap;
  for (auto w : graph.weights) {
    w.FinalizeBytes();
    wmap[w.name] = w;
  }

  // Pass 1: Dead-Code Elimination (DCE) — automatically strip AUX_DISCARD_HEAD
  // ops and any weight exclusively referenced by dead aux ops (+0 B deployed!).
  std::unordered_set<std::string> live_weights;
  std::vector<const FusionOpNode*> live_ops;
  for (const auto& op : graph.ops) {
    if (op.op == FusionOpKind::kAuxDiscardHead) {
      plan.dce_removed_ops.push_back(op.id);
      continue;
    }
    live_ops.push_back(&op);
    for (const auto& wn : op.weights) live_weights.insert(wn);
    if (!op.epilogue.bias_weight.empty()) live_weights.insert(op.epilogue.bias_weight);
    if (!op.epilogue.scale_weight.empty()) live_weights.insert(op.epilogue.scale_weight);
  }

  for (const auto& w_raw : graph.weights) {
    const auto& w = wmap[w_raw.name];
    if (w.is_aux_only || (live_weights.count(w.name) == 0u && !graph.ops.empty())) {
      plan.dce_removed_weights.push_back(w.name);
      plan.dce_saved_bytes += w.packed_bytes;
    } else {
      plan.deployed_params += size_t(std::max(0, w.rows)) * size_t(std::max(0, w.cols));
      plan.deployed_payload_bytes += w.packed_bytes;
    }
  }
  plan.within_byte_cap = (graph.byte_cap_payload == 0u) || (plan.deployed_payload_bytes <= graph.byte_cap_payload);

  // Pass 2: Producer-Consumer Phase Grouping & In-Register Quant-Dequant Fusion
  std::map<std::string, FusionGroup> phase_groups;
  std::vector<std::string> phase_order;
  for (const auto* op : live_ops) {
    plan.total_flops_per_board += op->flops_per_board;
    if (phase_groups.find(op->phase) == phase_groups.end()) {
      FusionGroup fg;
      fg.group_id = "fuse_" + op->phase;
      fg.phase    = op->phase;
      fg.est_gpu_regs = 0;
      fg.est_avx2_ymms = 0;
      phase_groups[op->phase] = fg;
      phase_order.push_back(op->phase);
    }
    auto& fg = phase_groups[op->phase];
    fg.op_ids.push_back(op->id);
    fg.est_gpu_regs  = std::max(fg.est_gpu_regs, op->est_gpu_regs);
    fg.est_avx2_ymms = std::max(fg.est_avx2_ymms, op->est_avx2_ymms);
    fg.peak_smem_bytes = std::max(fg.peak_smem_bytes, op->live_out_bytes + op->smem_scratch_bytes);
    if (op->in_reg_dequant) fg.in_reg_dequant = true;
    for (const auto& wn : op->weights) {
      auto it = wmap.find(wn);
      if (it != wmap.end()) {
        if (it->second.quant == QuantFormat::kNf3G16 ||
            it->second.quant == QuantFormat::kNf3G16U8 ||
            it->second.quant == QuantFormat::kNf4G32 ||
            it->second.quant == QuantFormat::kNvfp4G16) {
          fg.in_reg_dequant = true;
        }
        const std::string qn = QuantFormatName(it->second.quant);
        if (std::find(fg.fused_quant_formats.begin(), fg.fused_quant_formats.end(), qn) ==
            fg.fused_quant_formats.end()) {
          fg.fused_quant_formats.push_back(qn);
        }
      }
    }
    if (op->vnni_eligible) plan.vnni_eligible_ops.push_back(op->id);
  }

  // Pass 3: SMEM Liveness & Union Buffer Coloring across non-overlapping phases
  //   Persistent metadata (ct_s, inv_rms, se/readout scalars, task ptrs) + union_p(phase_smem[p]).
  auto align16 = [](size_t b) noexcept -> size_t { return (b + 15u) & ~size_t(15u); };
  const size_t persistent_meta_bytes = align16(4976u);
  plan.smem_allocs.push_back(SmemBufferAlloc{"persistent_meta", "global", 0u, persistent_meta_bytes, 0, 0, "u8/fp32"});

  size_t union_phase_peak = 0u;
  for (const auto& ph : phase_order) {
    auto& fg = phase_groups[ph];
    const size_t sz = align16(fg.peak_smem_bytes);
    union_phase_peak = std::max(union_phase_peak, sz);
    plan.smem_allocs.push_back(SmemBufferAlloc{
        "phase_" + ph + "_union", ph, persistent_meta_bytes, sz, 4, 0, "fp16/fp32"});
    plan.peak_gpu_regs  = std::max(plan.peak_gpu_regs, fg.est_gpu_regs);
    plan.peak_avx2_ymms = std::max(plan.peak_avx2_ymms, fg.est_avx2_ymms);
    plan.fusion_groups.push_back(std::move(fg));
  }
  plan.total_smem_bytes = align16(persistent_meta_bytes + union_phase_peak);

  // Pass 4: Constant-Memory (`cmem[3] <= 64 KiB`) Greedy Priority Packing
  //   Prefer small high-reuse stencils/scalars/ODE coeffs; overflow large matrices to L2-hot global.
  std::vector<WeightTensorDesc> cmem_cands;
  for (const auto& w_raw : graph.weights) {
    const auto& w = wmap[w_raw.name];
    if (w.is_aux_only || (live_weights.count(w.name) == 0u && !graph.ops.empty())) continue;
    if (w.prefer_cmem) cmem_cands.push_back(w);
  }
  std::stable_sort(cmem_cands.begin(), cmem_cands.end(),
                   [](const WeightTensorDesc& a, const WeightTensorDesc& b) {
                     return a.expanded_fp32_bytes < b.expanded_fp32_bytes;
                   });
  size_t cmem_cur = 0u;
  for (const auto& w : cmem_cands) {
    const size_t need = align16(w.expanded_fp32_bytes);
    if (cmem_cur + need <= gpu_cmem_limit) {
      plan.cmem_allocs.push_back(CmemPlacement{w.name, cmem_cur, need});
      cmem_cur += need;
    } else {
      plan.l2_overflow_weights.push_back(w.name);
    }
  }
  plan.total_cmem_bytes = cmem_cur;

  // Pass 5: Hardware Resource & Zero-Spill Gate Verdict
  plan.gpu_fits_single_cta     = (plan.total_smem_bytes <= plan.gpu_smem_limit_bytes) &&
                                 (plan.total_cmem_bytes <= plan.gpu_cmem_limit_bytes);
  plan.gpu_zero_spill_verified = (plan.peak_gpu_regs <= plan.gpu_reg_limit);
  plan.cpu_zero_spill_verified = (plan.peak_avx2_ymms <= plan.avx2_ymm_limit);
  plan.cpu_tile_c              = 32;  // 3x4 FMA = 12 accum + 3 bcast + 1 x = 16 YMMs (0 spills)
  plan.cpu_l1_k_blk            = 64;

  if (plan.within_byte_cap && plan.gpu_fits_single_cta &&
      plan.gpu_zero_spill_verified && plan.cpu_zero_spill_verified) {
    plan.verdict = "PASS";
  } else {
    std::ostringstream rs;
    rs << "FAIL(";
    if (!plan.within_byte_cap) rs << "BYTE_CAP_EXCEEDED;";
    if (!plan.gpu_fits_single_cta) rs << "GPU_SMEM_OR_CMEM_EXCEEDED;";
    if (!plan.gpu_zero_spill_verified) rs << "GPU_REG_SPILL_RISK;";
    if (!plan.cpu_zero_spill_verified) rs << "CPU_YMM_SPILL_RISK;";
    rs << ")";
    plan.verdict = rs.str();
  }
  return plan;
}

// =============================================================================
// 3. Canonical C++20 Graph Builders (S7 PDEC1, S8 Mixed-Quant, KataHex b10c64nbt)
//    Proves bit-exact C++ <-> Python parity of PlanGeneralFusionGraph().
// =============================================================================
inline FusionGraphIR BuildPdecDualStageFusionIR(
    const std::string& model_name,
    int de_h = 40, int do_h = 16, int me = 160, int mo = 48, int moo = 32,
    bool has_r2_collinear = false, int r2_taps = 2,
    bool has_u_to_2b_skip = false,
    bool has_aux_heads = false,
    int hp = 2,
    QuantFormat cb_oo_q = QuantFormat::kNf4G32,
    QuantFormat se_q = QuantFormat::kRowI8,
    QuantFormat pu_q = QuantFormat::kRowI8,
    size_t byte_cap = 127390u,
    int hs = 12, int m_on = 48, int se_r = 32, int se_pm_r = 16,
    int dh = 4, int dve = 16, int pr = 32,
    int k_pde = 24, int kw_pde = 4, int k_2a = 4, int k_2b = 4, int kw_2a = 1, int kw_2b = 1,
    float dt_pde = 0.18f, float huber_a = 0.05f, float ls2_cap = 0.85f) {
  FusionGraphIR g;
  g.model_name = model_name;
  g.format_tag = "pdec1_v4";
  g.board_r = 11; g.board_c = 11; g.board_n = 121; g.in_channels = 8;
  g.byte_cap_payload = byte_cap;
  g.supports_warm_start = true;

  QuantCodebookSpec qnf3u8{"nf3_g16_u8", QuantFormat::kNf3G16U8, 3, 16, "fp16_u8", "lsb_bitstream_48b_u8scale",
                           std::vector<float>(kSpinorNf3Lut.begin(), kSpinorNf3Lut.end())};
  QuantCodebookSpec qnf3{"nf3_g16", QuantFormat::kNf3G16, 3, 16, "fp16", "lsb_bitstream",
                         std::vector<float>(kSpinorNf3Lut.begin(), kSpinorNf3Lut.end())};
  QuantCodebookSpec qnf4{"nf4_g32", QuantFormat::kNf4G32, 4, 32, "fp16", "lo_hi_nibble",
                         std::vector<float>(kSpinorNf4Lut.begin(), kSpinorNf4Lut.end())};
  g.quant_luts.push_back(std::move(qnf3u8));
  g.quant_luts.push_back(std::move(qnf3));
  g.quant_luts.push_back(std::move(qnf4));

  const int Hs = hs, P = hs / 2, D = 3 * hs, Mon = m_on;
  const int De = 2 * de_h, Do = 2 * do_h, Dtot = De + Do;
  const int C_pp = 3 * de_h + 2 * do_h;
  const int Z = 2 * De + Do + 3, Z_val = 2 * De;
  const int in_pw_e = de_h + 2 * do_h, in_pw_o = do_h + 2 * de_h;
  const int Ns = 128;
  const int N = g.board_n;
  auto tri = [](int n) noexcept { return (n * (n + 1)) / 2; };

  int tidx = 0;
  auto add_w = [&](const std::string& nm, int r, int c, QuantFormat q,
                   bool cmem = false, int stg = -1, bool aux = false) -> std::string {
    WeightTensorDesc w;
    w.name = nm; w.tensor_index = aux ? -1 : tidx++;
    w.rows = r; w.cols = c; w.quant = q;
    w.prefer_cmem = cmem; w.stage_id = stg; w.is_aux_only = aux;
    w.FinalizeBytes();
    g.weights.push_back(w);
    return nm;
  };

  std::vector<std::string> pde_ws = {
      add_w("pde_SA_EE", 1, tri(2*P), QuantFormat::kVecI8, true),
      add_w("pde_SA_OO", 1, tri(4*P), QuantFormat::kVecI8, true),
      add_w("pde_SB_pp", 1, tri(P),   QuantFormat::kVecI8, true),
      add_w("pde_SB_pm", 1, tri(P),   QuantFormat::kVecI8, true),
      add_w("pde_SB_mp", 1, tri(2*P), QuantFormat::kVecI8, true),
      add_w("pde_SB_mm", 1, tri(2*P), QuantFormat::kVecI8, true),
      add_w("pde_SC_pp", 1, tri(P),   QuantFormat::kVecI8, true),
      add_w("pde_SC_pm", 1, tri(P),   QuantFormat::kVecI8, true),
      add_w("pde_SC_mp", 1, tri(2*P), QuantFormat::kVecI8, true),
      add_w("pde_SC_mm", 1, tri(2*P), QuantFormat::kVecI8, true),
      add_w("pde_SD_EE", 1, tri(2*P), QuantFormat::kVecI8, true),
      add_w("pde_SD_OO", 1, tri(4*P), QuantFormat::kVecI8, true),
      add_w("pde_dm_r1", 2*P, 2*P,    QuantFormat::kRowI8, true),
      add_w("pde_dm_b2", 2*P, 2*P,    QuantFormat::kRowI8, true),
      add_w("pde_Am_EE", 1, tri(2*P), QuantFormat::kVecI8, true),
      add_w("pde_Am_OO", 1, tri(4*P), QuantFormat::kVecI8, true),
      add_w("pde_Ae_pp", 1, tri(P),   QuantFormat::kVecI8, true),
      add_w("pde_Ae_pm", 1, tri(P),   QuantFormat::kVecI8, true),
      add_w("pde_Ae_mp", 1, tri(2*P), QuantFormat::kVecI8, true),
      add_w("pde_Ae_mm", 1, tri(2*P), QuantFormat::kVecI8, true),
      add_w("pde_hz",    1, P,        QuantFormat::kFp16,  true),
      add_w("pde_bT",    Hs, 3,       QuantFormat::kFp16,  true),
      add_w("pde_om",    1, P,        QuantFormat::kFp16,  true),
      add_w("pde_gam",   1, P,        QuantFormat::kFp16,  true),
      add_w("on_Wpp",    Mon, P,      QuantFormat::kRowI8, true),
      add_w("on_Wpm",    Mon, P,      QuantFormat::kRowI8, true),
      add_w("on_Wmp",    Mon, 2*P,    QuantFormat::kRowI8, true),
      add_w("on_Wmm",    Mon, 2*P,    QuantFormat::kRowI8, true),
      add_w("on_bocc",   1, Mon,      QuantFormat::kFp16,  true),
      add_w("on_bemp",   1, Mon,      QuantFormat::kFp16,  true),
      add_w("on_bsgn",   1, Mon,      QuantFormat::kFp16,  true),
      add_w("on_al",     1, Mon,      QuantFormat::kFp16,  true),
  };
  std::vector<std::string> stem_ws = {
      add_w("st_Wpp", de_h, 6*P+3, QuantFormat::kRowI8),
      add_w("st_bpp", 1,    de_h,  QuantFormat::kFp16, true),
      add_w("st_Wpm", de_h, 6*P+2, QuantFormat::kRowI8),
      add_w("st_Wmp", do_h, 6*P+1, QuantFormat::kRowI8),
      add_w("st_Wmm", do_h, 6*P+1, QuantFormat::kRowI8),
  };

  FusionOpNode pde_op;
  pde_op.id = "stage1_s2_llg_pde"; pde_op.op = FusionOpKind::kS2LlgStep; pde_op.phase = "pde";
  pde_op.inputs = {"board_ct"}; pde_op.outputs = {"S", "Bf"};
  pde_op.weights = pde_ws; pde_op.live_out_bytes = size_t(D) * Ns * 4u;
  pde_op.smem_scratch_bytes = size_t(D + 96) * Ns * 4u; pde_op.est_gpu_regs = 118; pde_op.est_avx2_ymms = 15;
  pde_op.flops_per_board = double(k_pde) * (2.0 * N * D * (12.0 * D + D) + 4.0 * N * Mon * D + 30.0 * N * D);
  pde_op.attrs = {
      {"Hs", std::to_string(Hs)}, {"P", std::to_string(P)}, {"D", std::to_string(D)},
      {"M_on", std::to_string(Mon)}, {"K_cold", std::to_string(k_pde)}, {"K_warm", std::to_string(kw_pde)},
      {"dt", std::to_string(double(dt_pde))},
  };
  g.ops.push_back(std::move(pde_op));

  FusionOpNode stem_op;
  stem_op.id = "stem_proj"; stem_op.op = FusionOpKind::kMixedQuantMatmul; stem_op.phase = "pde";
  stem_op.inputs = {"S", "Bf", "board_ct"}; stem_op.outputs = {"u_stem"};
  stem_op.weights = stem_ws; stem_op.live_out_bytes = size_t(Ns) * Dtot * 2u;
  stem_op.smem_scratch_bytes = size_t(78) * Ns * 4u; stem_op.est_gpu_regs = 96; stem_op.est_avx2_ymms = 14;
  stem_op.vnni_eligible = true;
  stem_op.flops_per_board = 2.0 * N * (double(de_h) * (6 * P + 3) + double(de_h) * (6 * P + 2) + 2.0 * do_h * (6 * P + 1));
  stem_op.attrs = {
      {"de_h", std::to_string(de_h)}, {"do_h", std::to_string(do_h)},
      {"De", std::to_string(De)}, {"Do", std::to_string(Do)}, {"Dtot", std::to_string(Dtot)},
  };
  g.ops.push_back(std::move(stem_op));

  const size_t cat_live = 2u * size_t(Ns) * size_t(Dtot) * 2u;
  const size_t att_scr  = size_t(4 * hp * dh + 2 * hp * dve) * size_t(Ns) * 2u;
  const size_t cat_scr  = std::max(att_scr, 2u * size_t(Ns) * 72u * 2u);
  for (int st = 0; st < 2; ++st) {
    const std::string p = "s" + std::to_string(st) + "_";
    const int k_st = (st == 0) ? k_2a : k_2b;
    FusionOpNode r1;
    r1.id = p + "hex_stencil_r1"; r1.op = FusionOpKind::kHexStencilR1; r1.phase = "catcher"; r1.stage_idx = st;
    r1.weights = {
        add_w(p+"cat_eta", 1, Dtot, QuantFormat::kFp16, true, st),
        add_w(p+"cat_dtc", 1, Dtot, QuantFormat::kFp16, true, st),
        add_w(p+"cat_g1",  1, Dtot, QuantFormat::kFp16, true, st),
        add_w(p+"dw_pp",   de_h, 5, QuantFormat::kRowI8, true, st),
        add_w(p+"dw_pm",   de_h, 5, QuantFormat::kRowI8, true, st),
        add_w(p+"dw_mp",   do_h, 5, QuantFormat::kRowI8, true, st),
        add_w(p+"dw_mm",   do_h, 5, QuantFormat::kRowI8, true, st),
        add_w(p+"dr_mp_e", De,   3, QuantFormat::kRowI8, true, st),
        add_w(p+"dr_mm_e", De,   3, QuantFormat::kRowI8, true, st),
        add_w(p+"dr_mp_o", Do,   3, QuantFormat::kRowI8, true, st),
        add_w(p+"dr_mm_o", Do,   3, QuantFormat::kRowI8, true, st),
    };
    r1.live_out_bytes = cat_live; r1.smem_scratch_bytes = 4u * Ns * 16u * 2u;
    r1.est_gpu_regs = 112; r1.est_avx2_ymms = 14;
    r1.flops_per_board = double(k_st) * (2.0 * N * (11.0 * De + 11.0 * Do));
    g.ops.push_back(std::move(r1));

    if (has_r2_collinear) {
      FusionOpNode r2;
      r2.id = p + "hex_stencil_r2_collinear"; r2.op = FusionOpKind::kHexStencilR2; r2.phase = "catcher"; r2.stage_idx = st;
      r2.weights = {
          add_w(p+"dw2_pp", de_h, r2_taps, QuantFormat::kVecI8, true, st),
          add_w(p+"dw2_pm", de_h, r2_taps, QuantFormat::kVecI8, true, st),
          add_w(p+"dw2_mp", do_h, r2_taps, QuantFormat::kVecI8, true, st),
          add_w(p+"dw2_mm", do_h, r2_taps, QuantFormat::kVecI8, true, st),
      };
      r2.live_out_bytes = cat_live; r2.smem_scratch_bytes = 4u * Ns * 16u * 2u;
      r2.est_gpu_regs = 112; r2.est_avx2_ymms = 14;
      r2.flops_per_board = double(k_st) * (6.0 * N * Dtot);
      r2.attrs = {{"r2_taps", std::to_string(r2_taps)}};
      g.ops.push_back(std::move(r2));
    }

    FusionOpNode pw;
    pw.id = p + "local_pw_mm"; pw.op = FusionOpKind::kMixedQuantMatmul; pw.phase = "catcher"; pw.stage_idx = st;
    pw.weights = {
        add_w(p+"pw_pp",   de_h, in_pw_e, QuantFormat::kNf4G32, false, st),
        add_w(p+"pw_pm",   de_h, in_pw_e, QuantFormat::kNf4G32, false, st),
        add_w(p+"pw_mp",   do_h, in_pw_o, QuantFormat::kNf4G32, false, st),
        add_w(p+"pw_mm",   do_h, in_pw_o, QuantFormat::kNf4G32, false, st),
        add_w(p+"pw_diag", 1,    Dtot,    QuantFormat::kFp16, true, st),
        add_w(p+"ls1",     1,    Dtot,    QuantFormat::kFp16, true, st),
    };
    pw.live_out_bytes = cat_live; pw.smem_scratch_bytes = 4u * Ns * 16u * 2u;
    pw.est_gpu_regs = 124; pw.est_avx2_ymms = 16; pw.in_reg_dequant = true; pw.vnni_eligible = true;
    pw.flops_per_board = double(k_st) * (2.0 * N * (2.0 * de_h * in_pw_e + 2.0 * do_h * in_pw_o));
    g.ops.push_back(std::move(pw));

    FusionOpNode att;
    att.id = p + "yukawa_attn_2d"; att.op = FusionOpKind::kYukawaAttn2D; att.phase = "catcher"; att.stage_idx = st;
    att.weights = {
        add_w(p+"cat_g3",     1,       De,     QuantFormat::kFp16, true, st),
        add_w(p+"att_Wq",     hp*dh,   De,     QuantFormat::kRowI8, false, st),
        add_w(p+"att_Wk",     hp*dh,   De,     QuantFormat::kRowI8, false, st),
        add_w(p+"att_Wve",    hp*dve,  De,     QuantFormat::kNf4G32, false, st),
        add_w(p+"att_Woe_pp", de_h,    hp*dve, QuantFormat::kNf4G32, false, st),
        add_w(p+"att_Woe_pm", de_h,    hp*dve, QuantFormat::kNf4G32, false, st),
        add_w(p+"att_yk_b",   1,       hp,     QuantFormat::kFp16, true, st),
        add_w(p+"att_yk_xi",  1,       hp,     QuantFormat::kFp16, true, st),
        add_w(p+"ls3",        1,       De,     QuantFormat::kFp16, true, st),
    };
    att.live_out_bytes = cat_live; att.smem_scratch_bytes = att_scr;
    att.est_gpu_regs = 128; att.est_avx2_ymms = 15; att.in_reg_dequant = true;
    att.flops_per_board = double(k_st) * (2.0 * N * (double(hp) * (2 * dh + dve) * De + double(hp) * dve * De) +
                                          4.0 * hp * N * N * (dh + dve));
    att.attrs = {
        {"Hp", std::to_string(hp)}, {"dh", std::to_string(dh)}, {"dve", std::to_string(dve)},
        {"yukawa_axes_deg", (hp == 3) ? "150,60,30" : "150,60,150,30"},
    };
    g.ops.push_back(std::move(att));

    FusionOpNode se;
    se.id = p + "global_pool_se"; se.op = FusionOpKind::kGlobalPoolSe; se.phase = "catcher"; se.stage_idx = st;
    se.weights = {
        add_w(p+"cat_g2",  1,       Dtot,    QuantFormat::kFp16, true, st),
        add_w(p+"se_W1pp", se_r,    C_pp,    se_q, false, st),
        add_w(p+"se_W2pp", C_pp,    se_r,    se_q, false, st),
        add_w(p+"se_bpp",  1,       C_pp,    QuantFormat::kFp16, true, st),
        add_w(p+"se_W1pm", se_pm_r, de_h,    se_q, false, st),
        add_w(p+"se_W2pm", de_h,    se_pm_r, se_q, false, st),
    };
    se.live_out_bytes = cat_live; se.smem_scratch_bytes = 4096u; se.est_gpu_regs = 96; se.est_avx2_ymms = 14;
    se.in_reg_dequant = (se_q == QuantFormat::kNf4G32);
    se.flops_per_board = double(k_st) * (4.0 * C_pp * se_r + 4.0 * de_h * se_pm_r + 6.0 * N * Dtot);
    se.attrs = {{"se_r", std::to_string(se_r)}, {"se_pm_r", std::to_string(se_pm_r)}};
    g.ops.push_back(std::move(se));

    FusionOpNode phi;
    phi.id = p + "variational_huber_phi4"; phi.op = FusionOpKind::kVariationalHuberPhi4; phi.phase = "catcher"; phi.stage_idx = st;
    phi.weights = {
        add_w(p+"cb_Wge",    me,   De,   cb_oo_q, false, st),
        add_w(p+"cb_Wue",    me,   De,   cb_oo_q, false, st),
        add_w(p+"cb_ce",     me,   2,    QuantFormat::kFp16, true, st),
        add_w(p+"cb_Wde_pp", de_h, me,   cb_oo_q, false, st),
        add_w(p+"cb_Wde_pm", de_h, me,   cb_oo_q, false, st),
        add_w(p+"cb_Wgo",    mo,   De,   cb_oo_q, false, st),
        add_w(p+"cb_Wuo",    mo,   Do,   cb_oo_q, false, st),
        add_w(p+"cb_co",     mo,   2,    QuantFormat::kFp16, true, st),
        add_w(p+"cb_Wdo_mp", do_h, mo,   cb_oo_q, false, st),
        add_w(p+"cb_Wdo_mm", do_h, mo,   cb_oo_q, false, st),
        add_w(p+"oo_W1",     moo,  Do,   cb_oo_q, false, st),
        add_w(p+"oo_W2",     moo,  Do,   cb_oo_q, false, st),
        add_w(p+"oo_Wpp",    de_h, moo,  cb_oo_q, false, st),
        add_w(p+"oo_Wpm",    de_h, moo,  cb_oo_q, false, st),
        add_w(p+"ls2",       1,    Dtot, QuantFormat::kFp16, true, st),
        add_w(p+"cb_kap_e",  1,    me,   QuantFormat::kFp16, true, st),
        add_w(p+"cb_kap_o",  1,    mo,   QuantFormat::kFp16, true, st),
    };
    phi.live_out_bytes = cat_live; phi.smem_scratch_bytes = cat_scr;
    phi.est_gpu_regs = 128; phi.est_avx2_ymms = 16; phi.in_reg_dequant = true; phi.vnni_eligible = true;
    phi.flops_per_board = double(k_st) * (2.0 * N * (4.0 * me * De + 2.0 * mo * (De + Do) + 2.0 * mo * Do +
                                                     4.0 * moo * Do + 2.0 * moo * De));
    phi.attrs = {
        {"Me", std::to_string(me)}, {"Mo", std::to_string(mo)}, {"Moo", std::to_string(moo)},
        {"huber_a", std::to_string(double(huber_a))}, {"ls2_cap", std::to_string(double(ls2_cap))},
    };
    g.ops.push_back(std::move(phi));
  }

  // Exact tensor indices 143..144: Stage 1 (u_stem) -> Stage 2B Direct Skip Anchor (0 B extra SMEM!)
  if (has_u_to_2b_skip) {
    FusionOpNode sk;
    sk.id = "s1_u_stem_direct_skip_anchor"; sk.op = FusionOpKind::kMultiAnchorSkip; sk.phase = "catcher"; sk.stage_idx = 1;
    sk.weights = {
        add_w("s1_skip_u_gate",  1, Dtot, QuantFormat::kFp16, true, 1),
        add_w("s1_skip_u_scale", 1, Dtot, QuantFormat::kFp16, true, 1),
    };
    sk.live_out_bytes = cat_live; sk.smem_scratch_bytes = 0u; sk.est_gpu_regs = 96; sk.est_avx2_ymms = 14;
    sk.flops_per_board = 4.0 * N * Dtot;
    sk.attrs = {{"u_skip_rank", "0"}, {"mode", "boundary_blend_half_sigmoid"}};
    g.ops.push_back(std::move(sk));
  }

  FusionOpNode loop_op;
  loop_op.id = "exact_xaxb_cascade"; loop_op.op = FusionOpKind::kCoupledFixedPointLoop; loop_op.phase = "catcher";
  loop_op.live_out_bytes = cat_live; loop_op.smem_scratch_bytes = cat_scr;
  loop_op.est_gpu_regs = 128; loop_op.est_avx2_ymms = 16;
  loop_op.attrs = {
      {"mode", "ExactXAXB"}, {"n_stages", "2"},
      {"k_2a", std::to_string(k_2a)}, {"k_2b", std::to_string(k_2b)},
      {"kw_2a", std::to_string(kw_2a)}, {"kw_2b", std::to_string(kw_2b)},
  };
  g.ops.push_back(std::move(loop_op));

  FusionOpNode rd;
  rd.id = "readout_head"; rd.op = FusionOpKind::kReadoutHead; rd.phase = "readout"; rd.is_live_output = true;
  rd.inputs = {"X_B", "board_ct"}; rd.outputs = {"logits", "value", "margin"};
  rd.weights = {
      add_w("gf",   1,  Dtot,  QuantFormat::kFp16,  true),
      add_w("h_wv", 1,  Z_val, QuantFormat::kFp16,  true),
      add_w("h_bv", 1,  1,     QuantFormat::kFp16,  true),
      add_w("h_wm", 1,  Z_val, QuantFormat::kFp16,  true),
      add_w("h_bm", 1,  1,     QuantFormat::kFp16,  true),
      add_w("p_w",  1,  De,    QuantFormat::kFp16,  true),
      add_w("p_U",  pr, De,    pu_q,                false),
      add_w("p_V",  pr, Z,     QuantFormat::kRowI8, false),
      add_w("p_b",  1,  1,     QuantFormat::kFp16,  true),
  };
  rd.live_out_bytes = size_t(Ns) * Dtot * 2u; rd.smem_scratch_bytes = 4096u;
  rd.est_gpu_regs = 96; rd.est_avx2_ymms = 14;
  rd.in_reg_dequant = (pu_q == QuantFormat::kNf4G32);
  rd.flops_per_board = 2.0 * N * De + 2.0 * pr * (De + Z) + 4.0 * Z_val;
  rd.attrs = {{"pr", std::to_string(pr)}, {"Z", std::to_string(Z)}, {"Z_val", std::to_string(Z_val)}};
  g.ops.push_back(std::move(rd));

  if (has_aux_heads) {
    // Training-Only AuxPdeHead (8 tensors, 12,915 params) + AuxOwn121 (aux_own_w[40], NO bias) -> auto-DCE'd (+0 B!)
    FusionOpNode aux_pde;
    aux_pde.id = "aux_pde_head"; aux_pde.op = FusionOpKind::kAuxDiscardHead; aux_pde.phase = "aux";
    aux_pde.weights = {
        add_w("aux_pol_w1", 48, 72,  QuantFormat::kFp16, false, -1, true),
        add_w("aux_pol_b1", 1,  48,  QuantFormat::kFp16, false, -1, true),
        add_w("aux_pol_w2", 1,  48,  QuantFormat::kFp16, false, -1, true),
        add_w("aux_pol_b2", 1,  1,   QuantFormat::kFp16, false, -1, true),
        add_w("aux_val_w1", 48, 192, QuantFormat::kFp16, false, -1, true),
        add_w("aux_val_b1", 1,  48,  QuantFormat::kFp16, false, -1, true),
        add_w("aux_val_w2", 2,  48,  QuantFormat::kFp16, false, -1, true),
        add_w("aux_val_b2", 1,  2,   QuantFormat::kFp16, false, -1, true),
    };
    aux_pde.est_gpu_regs = 0; aux_pde.est_avx2_ymms = 0;
    g.ops.push_back(std::move(aux_pde));

    FusionOpNode aux_own;
    aux_own.id = "aux_ownership_121_head"; aux_own.op = FusionOpKind::kAuxDiscardHead; aux_own.phase = "aux";
    aux_own.weights = {
        add_w("aux_own_w", 1, de_h, QuantFormat::kFp16, false, -1, true),
    };
    aux_own.est_gpu_regs = 0; aux_own.est_avx2_ymms = 0;
    g.ops.push_back(std::move(aux_own));
  }

  g.state_layout = {
      {"S",   D,    0,        "spin_opp"},
      {"X_A", Dtot, D,        "catcher_opp"},
      {"X_B", Dtot, D + Dtot, "catcher_opp"},
  };
  g.state_channels_total = D + 2 * Dtot;
  return g;
}

inline FusionGraphIR BuildS8SpinorFlowFusionIR(const std::string& model_name = "S8_spinorflow_128k") {
  return BuildPdecDualStageFusionIR(
      model_name,
      /*de_h=*/40, /*do_h=*/16, /*me=*/224, /*mo=*/64, /*moo=*/48,
      /*has_r2_collinear=*/true, /*r2_taps=*/2,
      /*has_u_to_2b_skip=*/true,
      /*has_aux_heads=*/true,
      /*hp=*/3,
      /*cb_oo_q=*/QuantFormat::kNf3G16U8,
      /*se_q=*/QuantFormat::kNf4G32,
      /*pu_q=*/QuantFormat::kNf4G32,
      /*byte_cap=*/127390u);
}

inline FusionGraphIR BuildKataHex128kFusionIR(
    const std::string& model_name = "KataHex-128k",
    int C = 64, int n_blocks = 10, int Cmid = 32, int Cgp = 16,
    int gp_mask = (1 << 1) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 9),
    int Cpol = 32, int Cval = 48,
    size_t byte_cap = 127390u) {
  FusionGraphIR g;
  g.model_name = model_name;
  g.format_tag = "b128_v1";
  g.board_r = 11; g.board_c = 11; g.board_n = 121; g.in_channels = 8;
  g.byte_cap_payload = byte_cap;
  g.supports_warm_start = false;
  g.quant_luts.push_back(QuantCodebookSpec{
      "nf4_g32", QuantFormat::kNf4G32, 4, 32, "fp16", "lo_hi_nibble",
      std::vector<float>(kSpinorNf4Lut.begin(), kSpinorNf4Lut.end())});
  g.quant_luts.push_back(QuantCodebookSpec{
      "nf3_g16", QuantFormat::kNf3G16, 3, 16, "fp16", "lsb_bitstream",
      std::vector<float>(kSpinorNf3Lut.begin(), kSpinorNf3Lut.end())});

  const int B = n_blocks, Ns = 128, N = g.board_n;
  const size_t live_b = size_t(Ns) * size_t(C) * 2u;
  const size_t scr_b  = size_t(Ns) * size_t(Cmid) * 2u * 4u;
  int tidx = 0;
  auto add_w = [&](const std::string& nm, int r, int c, QuantFormat q, bool cmem = false, int stg = -1) {
    WeightTensorDesc w;
    w.name = nm; w.tensor_index = tidx++; w.rows = r; w.cols = c; w.quant = q;
    w.prefer_cmem = cmem; w.stage_id = stg; w.FinalizeBytes();
    g.weights.push_back(w);
    return nm;
  };

  FusionOpNode st;
  st.id = "stem_hex_conv7"; st.op = FusionOpKind::kHexStencilR1; st.phase = "trunk";
  st.inputs = {"board_ct"}; st.outputs = {"x_0"};
  st.weights = {add_w("stem_W", C, 7 * g.in_channels, QuantFormat::kNf4G32), add_w("stem_b", 1, C, QuantFormat::kRowI8, true)};
  st.live_out_bytes = live_b; st.smem_scratch_bytes = scr_b; st.est_gpu_regs = 96; st.est_avx2_ymms = 14;
  st.in_reg_dequant = true; st.vnni_eligible = true;
  st.flops_per_board = 2.0 * N * C * 7.0 * g.in_channels;
  st.attrs = {{"n_taps", "7"}, {"in_ch", std::to_string(g.in_channels)}, {"out_ch", std::to_string(C)}};
  g.ops.push_back(std::move(st));

  for (int b = 0; b < B; ++b) {
    const std::string p = "b" + std::to_string(b) + "_";
    const bool has_gp = (((gp_mask >> b) & 1) != 0);
    FusionOpNode op;
    op.id = p + "nbt_block"; op.op = FusionOpKind::kHexStencilR1; op.phase = "trunk"; op.stage_idx = b;
    op.inputs = {"x_" + std::to_string(b)}; op.outputs = {"x_" + std::to_string(b + 1)};
    op.weights = {
        add_w(p+"g0",    1,    C,       QuantFormat::kRowI8,  true,  b),
        add_w(p+"W_in",  Cmid, C,       QuantFormat::kNf4G32, false, b),
        add_w(p+"g1",    1,    Cmid,    QuantFormat::kRowI8,  true,  b),
        add_w(p+"W_c1",  Cmid, 7*Cmid,  QuantFormat::kNf4G32, false, b),
    };
    if (has_gp) {
      op.weights.push_back(add_w(p+"W_cg",  Cgp,  Cmid,   QuantFormat::kNf4G32, false, b));
      op.weights.push_back(add_w(p+"W_g2m", Cmid, 3*Cgp,  QuantFormat::kNf4G32, false, b));
      op.weights.push_back(add_w(p+"b_g2m", 1,    Cmid,   QuantFormat::kRowI8,  true,  b));
    }
    op.weights.push_back(add_w(p+"g2",    1,    Cmid,    QuantFormat::kRowI8,  true,  b));
    op.weights.push_back(add_w(p+"W_c2",  Cmid, 7*Cmid,  QuantFormat::kNf4G32, false, b));
    op.weights.push_back(add_w(p+"g3",    1,    Cmid,    QuantFormat::kRowI8,  true,  b));
    op.weights.push_back(add_w(p+"W_out", C,    Cmid,    QuantFormat::kNf4G32, false, b));
    op.weights.push_back(add_w(p+"ls",    1,    C,       QuantFormat::kRowI8,  true,  b));
    op.live_out_bytes = live_b; op.smem_scratch_bytes = scr_b; op.est_gpu_regs = 112; op.est_avx2_ymms = 16;
    op.in_reg_dequant = true; op.vnni_eligible = true;
    op.flops_per_board = 2.0 * N * (2.0 * Cmid * C + 14.0 * Cmid * Cmid) +
                         (has_gp ? (2.0 * N * Cgp * Cmid + 2.0 * Cmid * 3.0 * Cgp) : 0.0);
    op.attrs = {
        {"C", std::to_string(C)}, {"C_mid", std::to_string(Cmid)},
        {"C_gpool", std::to_string(Cgp)}, {"has_gp", has_gp ? "1" : "0"}, {"n_taps", "7"},
    };
    g.ops.push_back(std::move(op));
  }

  const int G = 3 * C;
  FusionOpNode rd;
  rd.id = "katago_readout_head"; rd.op = FusionOpKind::kReadoutHead; rd.phase = "readout"; rd.is_live_output = true;
  rd.inputs = {"x_" + std::to_string(B)}; rd.outputs = {"logits", "value", "margin"};
  rd.weights = {
      add_w("rd_gf",    1,    C,    QuantFormat::kRowI8,  true),
      add_w("rd_W_pg",  Cpol, G,    QuantFormat::kNf4G32),
      add_w("rd_b_pg",  1,    Cpol, QuantFormat::kRowI8,  true),
      add_w("rd_W_pg2", Cpol, Cpol, QuantFormat::kNf4G32),
      add_w("rd_W_ps",  Cpol, C,    QuantFormat::kNf4G32),
      add_w("rd_b_ps",  1,    Cpol, QuantFormat::kRowI8,  true),
      add_w("rd_w_pol", 1,    Cpol, QuantFormat::kFp16,   true),
      add_w("rd_b_pol", 1,    1,    QuantFormat::kFp16,   true),
      add_w("rd_W_v1",  Cval, G,    QuantFormat::kNf4G32),
      add_w("rd_b_v1",  1,    Cval, QuantFormat::kRowI8,  true),
      add_w("rd_w_val", 1,    Cval, QuantFormat::kFp16,   true),
      add_w("rd_b_val", 1,    1,    QuantFormat::kFp16,   true),
      add_w("rd_w_mar", 1,    Cval, QuantFormat::kFp16,   true),
      add_w("rd_b_mar", 1,    1,    QuantFormat::kFp16,   true),
  };
  rd.live_out_bytes = live_b; rd.smem_scratch_bytes = 8192u; rd.est_gpu_regs = 96; rd.est_avx2_ymms = 14;
  rd.in_reg_dequant = true;
  rd.flops_per_board = 2.0 * N * Cpol * C + 2.0 * Cpol * (G + Cpol) + 2.0 * Cval * G;
  rd.attrs = {{"C_pol", std::to_string(Cpol)}, {"C_val", std::to_string(Cval)}, {"C", std::to_string(C)}};
  g.ops.push_back(std::move(rd));
  return g;
}

// =============================================================================
// 4. Zero-Exception Native C++20 Binary Importers (PDEC1 v4 & B128 v1 -> FusionGraphIR)
// =============================================================================
namespace detail_ir {

inline bool ReadWholeBinaryFile(const char* path, std::vector<uint8_t>& buf, std::string* err) noexcept {
  if (!path || !*path) {
    if (err) *err = "empty path";
    return false;
  }
  FILE* f = std::fopen(path, "rb");
  if (!f) {
    if (err) *err = std::string("cannot open file: ") + path;
    return false;
  }
  if (std::fseek(f, 0, SEEK_END) != 0) {
    std::fclose(f);
    if (err) *err = "fseek failed";
    return false;
  }
  const long sz = std::ftell(f);
  if (sz < 0) {
    std::fclose(f);
    if (err) *err = "ftell failed";
    return false;
  }
  std::rewind(f);
  buf.resize(static_cast<size_t>(sz));
  if (sz > 0 && std::fread(buf.data(), 1u, static_cast<size_t>(sz), f) != static_cast<size_t>(sz)) {
    std::fclose(f);
    if (err) *err = "short read";
    return false;
  }
  std::fclose(f);
  return true;
}

inline std::string PathStemString(const char* path) noexcept {
  std::string s = path ? std::string(path) : std::string("model");
  const size_t slash = s.find_last_of("/\\");
  if (slash != std::string::npos) s = s.substr(slash + 1u);
  const size_t dot = s.find_last_of('.');
  if (dot != std::string::npos && dot > 0u) s = s.substr(0u, dot);
  return s.empty() ? std::string("model") : s;
}

}  // namespace detail_ir

inline bool ImportPdec1BinaryToFusionIR(const char* path, FusionGraphIR& out,
                                        std::string* err = nullptr) noexcept {
  std::vector<uint8_t> raw;
  if (!detail_ir::ReadWholeBinaryFile(path, raw, err)) return false;
  if (raw.size() < 64u || std::memcmp(raw.data(), "PDEC1\0\0\0", 8u) != 0) {
    if (err) *err = "not a PDEC1 binary file";
    return false;
  }
  uint32_t ver = 0u, ncfg = 0u;
  std::memcpy(&ver, raw.data() + 8u, 4u);
  std::memcpy(&ncfg, raw.data() + 12u, 4u);
  if (ver != 4u || ncfg < 38u || raw.size() < 16u + size_t(ncfg) * 4u + 32u) {
    if (err) *err = "unsupported PDEC1 version or truncated header";
    return false;
  }
  std::vector<int32_t> iv(ncfg);
  std::memcpy(iv.data(), raw.data() + 16u, size_t(ncfg) * 4u);
  float fc[8];
  std::memcpy(fc, raw.data() + 16u + size_t(ncfg) * 4u, 32u);
  size_t off = 16u + size_t(ncfg) * 4u + 32u;

  const int flags = (ncfg > 46u) ? iv[46] : 0;
  const bool has_r2 = ((flags & (1 << 5)) != 0);
  bool has_u_skip = ((flags & (1 << 6)) != 0);
  const int nf4_g = (ncfg > 48u && iv[48] > 0) ? iv[48] : 32;
  const int nf3_g = (ncfg > 55u && iv[55] > 0) ? iv[55] : 16;
  const int nf3_mode = (ncfg > 56u) ? iv[56] : 2;
  const int r2_taps = (ncfg > 57u && iv[57] > 0) ? iv[57] : (has_r2 ? 2 : 0);
  if (ncfg > 58u && iv[58] > 0) has_u_skip = true;
  const int n_tensors_hdr = iv[37];

  FusionGraphIR gir = BuildPdecDualStageFusionIR(
      detail_ir::PathStemString(path),
      /*de_h=*/iv[4], /*do_h=*/iv[5], /*me=*/iv[6], /*mo=*/iv[7], /*moo=*/iv[8],
      /*has_r2_collinear=*/has_r2, /*r2_taps=*/r2_taps,
      /*has_u_to_2b_skip=*/has_u_skip,
      /*has_aux_heads=*/false,
      /*hp=*/iv[13],
      /*cb_oo_q=*/QuantFormat::kNf4G32,
      /*se_q=*/QuantFormat::kRowI8,
      /*pu_q=*/QuantFormat::kRowI8,
      /*byte_cap=*/127390u,
      /*hs=*/iv[0], /*m_on=*/iv[3],
      /*se_r=*/iv[10], /*se_pm_r=*/(ncfg > 42u && iv[42] > 0) ? iv[42] : 16,
      /*dh=*/iv[14], /*dve=*/iv[15], /*pr=*/iv[17],
      /*k_pde=*/iv[1], /*kw_pde=*/iv[2],
      /*k_2a=*/(ncfg > 51u) ? iv[51] : 4, /*k_2b=*/(ncfg > 52u) ? iv[52] : 4,
      /*kw_2a=*/(ncfg > 53u) ? iv[53] : 1, /*kw_2b=*/(ncfg > 54u) ? iv[54] : 1,
      /*dt_pde=*/(fc[0] > 0.0f) ? fc[0] : 0.18f,
      /*huber_a=*/(fc[4] > 0.0f) ? fc[4] : 0.05f,
      /*ls2_cap=*/(fc[3] > 0.0f) ? fc[3] : 0.85f);

  if (static_cast<int>(gir.weights.size()) != n_tensors_hdr) {
    if (err) {
      *err = "PDEC1 tensor count mismatch: header=" + std::to_string(n_tensors_hdr) +
             ", topology=" + std::to_string(gir.weights.size());
    }
    return false;
  }

  for (auto& w : gir.weights) {
    if (off + 12u > raw.size()) {
      if (err) *err = "truncated PDEC1 tensor header on " + w.name;
      return false;
    }
    uint32_t kind = 0u, rows = 0u, cols = 0u;
    std::memcpy(&kind, raw.data() + off, 4u); off += 4u;
    std::memcpy(&rows, raw.data() + off, 4u); off += 4u;
    std::memcpy(&cols, raw.data() + off, 4u); off += 4u;
    const size_t n = size_t(rows) * size_t(cols);
    const size_t expect_n = size_t(w.rows) * size_t(w.cols);
    if (n != expect_n) {
      if (err) *err = "PDEC1 tensor size mismatch on " + w.name;
      return false;
    }
    size_t b = 0u;
    if (kind == 0u) {
      w.quant = QuantFormat::kFp32; w.group_size = 0; w.lut_id.clear(); b = 4u * n;
    } else if (kind == 2u) {
      w.quant = QuantFormat::kFp16; w.group_size = 0; w.lut_id.clear(); b = 2u * n;
    } else if (kind == 1u) {
      w.quant = (rows > 1u) ? QuantFormat::kRowI8 : QuantFormat::kVecI8;
      w.group_size = 0; w.lut_id.clear(); b = 2u * size_t(rows) + n;
    } else if (kind == 3u) {
      w.quant = QuantFormat::kNf4G32; w.group_size = nf4_g; w.lut_id = "nf4_g32";
      const size_t ng = (n + size_t(nf4_g) - 1u) / size_t(nf4_g);
      b = 2u * ng + (n + 1u) / 2u;
    } else if (kind == 4u || kind == 5u) {
      const bool is_u8 = (kind == 5u) || (nf3_mode == 2);
      w.quant = is_u8 ? QuantFormat::kNf3G16U8 : QuantFormat::kNf3G16;
      w.group_size = nf3_g;
      w.lut_id = is_u8 ? "nf3_g16_u8" : "nf3_g16";
      const size_t ng = (n + size_t(nf3_g) - 1u) / size_t(nf3_g);
      const size_t nb = (3u * n + 7u) / 8u;
      b = is_u8 ? (2u + ng + nb) : (2u * ng + nb);
    } else {
      if (err) *err = "unknown PDEC1 tensor kind=" + std::to_string(kind);
      return false;
    }
    if (off + b > raw.size()) {
      if (err) *err = "truncated PDEC1 tensor payload on " + w.name;
      return false;
    }
    off += b;
    w.FinalizeBytes();
  }
  if (off != raw.size()) {
    if (err) *err = "trailing bytes in PDEC1 file";
    return false;
  }
  out = std::move(gir);
  return true;
}

inline bool ImportB128BinaryToFusionIR(const char* path, FusionGraphIR& out,
                                       std::string* err = nullptr) noexcept {
  std::vector<uint8_t> raw;
  if (!detail_ir::ReadWholeBinaryFile(path, raw, err)) return false;
  if (raw.size() < 64u || std::memcmp(raw.data(), "B128\0\0\0\0", 8u) != 0) {
    if (err) *err = "not a B128 binary file";
    return false;
  }
  uint32_t ver = 0u, arch = 0u, quant = 0u, nf4_g = 0u, n_tens = 0u;
  std::memcpy(&ver, raw.data() + 8u, 4u);
  std::memcpy(&arch, raw.data() + 12u, 4u);
  std::memcpy(&quant, raw.data() + 16u, 4u);
  std::memcpy(&nf4_g, raw.data() + 20u, 4u);
  std::memcpy(&n_tens, raw.data() + 24u, 4u);
  (void)quant;
  if (ver != 1u || arch != 0u) {
    if (err) *err = "unsupported B128 ver/arch";
    return false;
  }
  int32_t cfg[9];
  std::memcpy(cfg, raw.data() + 28u, 36u);

  FusionGraphIR gir = BuildKataHex128kFusionIR(
      detail_ir::PathStemString(path),
      /*C=*/cfg[0], /*n_blocks=*/cfg[1], /*Cmid=*/cfg[2], /*Cgp=*/cfg[3],
      /*gp_mask=*/cfg[4], /*Cpol=*/cfg[5], /*Cval=*/cfg[6]);
  if (gir.weights.size() != size_t(n_tens)) {
    if (err) *err = "B128 tensor count mismatch";
    return false;
  }
  const size_t g4 = nf4_g ? size_t(nf4_g) : 32u;
  size_t off = 64u;
  for (auto& w : gir.weights) {
    if (off + 12u > raw.size()) {
      if (err) *err = "truncated B128 tensor header on " + w.name;
      return false;
    }
    uint32_t kind = 0u, rows = 0u, cols = 0u;
    std::memcpy(&kind, raw.data() + off, 4u); off += 4u;
    std::memcpy(&rows, raw.data() + off, 4u); off += 4u;
    std::memcpy(&cols, raw.data() + off, 4u); off += 4u;
    const size_t n = size_t(rows) * size_t(cols);
    if (n != size_t(w.rows) * size_t(w.cols)) {
      if (err) *err = "B128 tensor size mismatch on " + w.name;
      return false;
    }
    size_t b = 0u;
    if (kind == 0u) {
      w.quant = QuantFormat::kFp32; w.group_size = 0; w.lut_id.clear(); b = 4u * n;
    } else if (kind == 2u) {
      w.quant = QuantFormat::kFp16; w.group_size = 0; w.lut_id.clear(); b = 2u * n;
    } else if (kind == 1u) {
      w.quant = QuantFormat::kRowI8; w.group_size = 0; w.lut_id.clear(); b = 2u * size_t(rows) + n;
    } else if (kind == 3u) {
      w.quant = QuantFormat::kNf4G32; w.group_size = int(g4); w.lut_id = "nf4_g32";
      const size_t ng = (n + g4 - 1u) / g4;
      b = 2u * ng + (n + 1u) / 2u;
    } else if (kind == 4u) {
      w.quant = QuantFormat::kNf3G16; w.group_size = 16; w.lut_id = "nf3_g16";
      const size_t ng = (n + 15u) / 16u;
      b = 2u * ng + (3u * n + 7u) / 8u;
    } else {
      if (err) *err = "unknown B128 tensor kind=" + std::to_string(kind);
      return false;
    }
    if (off + b > raw.size()) {
      if (err) *err = "truncated B128 tensor payload on " + w.name;
      return false;
    }
    off += b;
    w.FinalizeBytes();
  }
  if (off != raw.size()) {
    if (err) *err = "trailing bytes in B128 file";
    return false;
  }
  out = std::move(gir);
  return true;
}

// =============================================================================
// 5. LLG-LLM (`LLGLAB01` v2) Presets & Zero-Exception Binary Importer
//    Covers all 7 arms (E0..E6 + E6 naive GQA) across 10M & 40M scales.
//    Linear projection matrices use L2-resident `linear_quant` (default
//    `NVFP4_G16`: 10M ~ 5.5 MiB, 40M ~ 22.6 MiB -> 100% L2-resident on sm_120a
//    96 MiB L2!), while `SO(64)^H` cycle bridges & manifold physics scalars stay
//    strict FP32 for exact isometric norm conservation (`||s|| == 1`).
// =============================================================================
inline LlgLabCkptConfig MakeLlgLabPresetConfig(
    LlgArmId arm, bool scale_40m = false,
    bool e5_pure_bilinear = false, bool use_macaron = false,
    bool naive_gqa = false) noexcept {
  LlgLabCkptConfig c;
  c.arm = arm;
  switch (arm) {
    case LlgArmId::kE0_ControlRopeSwiGlu:
      c.manifold = LlgManifoldKind::kEuclideanRmsNorm;
      c.attn = LlgAttnKind::kRopeControl;
      c.local_field = LlgLocalFieldKind::kSwiGlu;
      c.splitting = LlgSplittingKind::kLieTrotter;
      c.d_ff = 1088;
      c.n_nope_heads = 0;
      c.use_su2_povm = false;
      c.use_procrustes_bridge = false;
      c.use_unit_norm_ao = false;
      break;
    case LlgArmId::kE1_Sphere383DopplerGlu:
      c.manifold = LlgManifoldKind::kSingleSphere;
      c.attn = LlgAttnKind::kLoxoRelSu2Povm;
      c.local_field = LlgLocalFieldKind::kTwoStateGlu;
      c.splitting = use_macaron ? LlgSplittingKind::kMacaronStrang : LlgSplittingKind::kLieTrotter;
      c.d_ff = 1088;
      c.use_su2_povm = true;
      break;
    case LlgArmId::kE2_Sphere383PureBilinear:
      c.manifold = LlgManifoldKind::kSingleSphere;
      c.attn = LlgAttnKind::kLoxoRelSu2Povm;
      c.local_field = LlgLocalFieldKind::kPureBilinear;
      c.splitting = use_macaron ? LlgSplittingKind::kMacaronStrang : LlgSplittingKind::kLieTrotter;
      c.d_ff = 960;
      c.use_su2_povm = true;
      break;
    case LlgArmId::kE3_Lattice6x64Macaron:
      c.manifold = LlgManifoldKind::kHeadSpheres;
      c.attn = LlgAttnKind::kLoxoRelSu2Povm;
      c.local_field = LlgLocalFieldKind::kTwoStateGlu;
      c.splitting = use_macaron ? LlgSplittingKind::kMacaronStrang : LlgSplittingKind::kLieTrotter;
      c.d_ff = 1088;
      c.use_su2_povm = true;
      break;
    case LlgArmId::kE4_Lattice6x64EtaZero:
      c.manifold = LlgManifoldKind::kHeadSpheres;
      c.attn = LlgAttnKind::kSo63Damped;
      c.local_field = LlgLocalFieldKind::kTwoStateGlu;
      c.splitting = use_macaron ? LlgSplittingKind::kMacaronStrang : LlgSplittingKind::kLieTrotter;
      c.d_ff = 1088;
      c.use_su2_povm = false;
      break;
    case LlgArmId::kE5_Poincare6x64Macaron:
      c.manifold = LlgManifoldKind::kPoincareBall;
      c.attn = LlgAttnKind::kLoxoRelSu2Povm;
      c.local_field = e5_pure_bilinear ? LlgLocalFieldKind::kPureBilinear : LlgLocalFieldKind::kTwoStateGlu;
      c.splitting = use_macaron ? LlgSplittingKind::kMacaronStrang : LlgSplittingKind::kLieTrotter;
      c.d_ff = e5_pure_bilinear ? 960 : 1088;
      c.use_pure_bilinear_in_e5 = e5_pure_bilinear;
      c.use_su2_povm = true;
      break;
    case LlgArmId::kE6_Sphere383ChiralGqa:
      c.manifold = LlgManifoldKind::kSingleSphere;
      c.attn = naive_gqa ? LlgAttnKind::kLoxoNaiveGqa : LlgAttnKind::kLoxoChiralGqa;
      c.local_field = LlgLocalFieldKind::kPureBilinear;
      c.splitting = use_macaron ? LlgSplittingKind::kMacaronStrang : LlgSplittingKind::kLieTrotter;
      c.d_ff = 1088;
      c.use_su2_povm = true;
      break;
  }
  if (scale_40m) {
    c.d_model = 768;
    c.n_heads = 12;
    c.d_head = 64;
    c.d_byte = 192;
    c.n_nope_heads = (arm == LlgArmId::kE0_ControlRopeSwiGlu) ? 0 : 4;
    if (arm == LlgArmId::kE6_Sphere383ChiralGqa) {
      c.d_ff = 2304;
    } else {
      c.d_ff = (c.local_field == LlgLocalFieldKind::kPureBilinear) ? 2048 : 2304;
    }
  }
  return c;
}

inline FusionGraphIR BuildLlgLabFusionIR(
    const LlgLabCkptConfig& cfg,
    const std::string& model_name = "llg_10m_e2",
    QuantFormat linear_quant = QuantFormat::kNvfp4G16) {
  FusionGraphIR g;
  g.model_name = model_name;
  g.format_tag = "llglab_v2";
  g.board_r = 1;
  g.board_c = cfg.stride;
  g.board_n = cfg.stride;
  g.in_channels = cfg.d_byte;
  g.byte_cap_payload = 0u;  // L2-resident LLM (not 128 KB game board cap)
  g.supports_warm_start = true;
  g.has_llglab_cfg = true;
  g.llglab_cfg = cfg;

  g.quant_luts.push_back(QuantCodebookSpec{
      "nvfp4_g16", QuantFormat::kNvfp4G16, 4, 16, "ue4m3_f32", "lo_hi_e2m1",
      std::vector<float>(kSpinorNvfp4Lut.begin(), kSpinorNvfp4Lut.end())});
  g.quant_luts.push_back(QuantCodebookSpec{
      "nf4_g32", QuantFormat::kNf4G32, 4, 32, "fp16", "lo_hi_nibble",
      std::vector<float>(kSpinorNf4Lut.begin(), kSpinorNf4Lut.end())});

  const int D = cfg.d_model;
  const int H = cfg.n_heads;
  const int H_kv = cfg.NKvHeads();
  const int d_h = cfg.d_head;
  const int D_kv = cfg.DKv();
  const int d_ff = cfg.d_ff;
  const int d_byte = cfg.d_byte;
  const int P_dim = cfg.stride * d_byte;
  const int V = cfg.vocab_size;
  const int n_unique = cfg.NUniqueBlocks();
  const int n_slots = cfg.NCycleSlots();
  const int n_vgroups = cfg.NVGroups();
  const bool is_e0 = (cfg.manifold == LlgManifoldKind::kEuclideanRmsNorm);
  const bool is_poincare = (cfg.manifold == LlgManifoldKind::kPoincareBall);
  const bool is_macaron = (cfg.splitting == LlgSplittingKind::kMacaronStrang);
  const int n_eff = cfg.NEffectiveBlocks();

  int tidx = 0;
  auto add_w = [&](const std::string& nm, int r, int c, QuantFormat q,
                   bool cmem = false, int stg = -1) -> std::string {
    WeightTensorDesc w;
    w.name = nm;
    w.tensor_index = tidx++;
    w.rows = r;
    w.cols = c;
    w.quant = q;
    w.prefer_cmem = cmem;
    w.stage_id = stg;
    w.FinalizeBytes();
    g.weights.push_back(w);
    return nm;
  };

  // 1. UV Front-End
  {
    FusionOpNode uv_in;
    uv_in.id = "uv_byte_conv_pack";
    uv_in.op = FusionOpKind::kUvByteConvPack;
    uv_in.phase = "uv_front";
    uv_in.inputs = {"tokens_u8"};
    uv_in.outputs = {"s0"};
    uv_in.weights = {
        add_w("uv.E_in",   V,      d_byte,     QuantFormat::kFp32, false),
        add_w("uv.conv_w", d_byte, cfg.conv_k, QuantFormat::kFp32, true),
        add_w("uv.conv_b", d_byte, 1,          QuantFormat::kFp32, true),
        add_w("uv.W_in",   P_dim,  D,          linear_quant,       false),
    };
    uv_in.live_out_bytes = size_t(D) * 4u;
    uv_in.smem_scratch_bytes = size_t(P_dim) * 4u + 4096u;
    uv_in.est_gpu_regs = 96;
    uv_in.est_avx2_ymms = 14;
    uv_in.in_reg_dequant = (linear_quant == QuantFormat::kNvfp4G16 || linear_quant == QuantFormat::kNf4G32);
    uv_in.flops_per_board = 2.0 * double(P_dim) * double(D) + 2.0 * double(cfg.stride) * double(d_byte) * double(cfg.conv_k);
    uv_in.attrs = {
        {"stride", std::to_string(cfg.stride)},
        {"d_byte", std::to_string(d_byte)},
        {"conv_k", std::to_string(cfg.conv_k)},
        {"D", std::to_string(D)},
    };
    g.ops.push_back(std::move(uv_in));
  }

  // 2. Shared Poincare curvature / LLB parameters (E5) and SO(64)^H cycle bridge (E1..E6)
  std::vector<std::string> poincare_shared_ws;
  if (is_poincare) {
    poincare_shared_ws.push_back(add_w("poincare.raw_curv",    H, 1, QuantFormat::kFp32, true));
    poincare_shared_ws.push_back(add_w("poincare.raw_me_sq",   H, 1, QuantFormat::kFp32, true));
    poincare_shared_ws.push_back(add_w("poincare.raw_lam_par", H, 1, QuantFormat::kFp32, true));
  }
  std::vector<std::string> bridge_ws;
  if (!is_e0 && cfg.use_procrustes_bridge) {
    for (int h = 0; h < H; ++h) {
      bridge_ws.push_back(add_w("cyc.U_h" + std::to_string(h), d_h, d_h, QuantFormat::kFp32, false));
    }
  }

  // 3. Unique Block Definitions (Prelude + Floquet Core + Coda)
  for (int b = 0; b < n_unique; ++b) {
    const std::string pfx = "blk" + std::to_string(b) + ".";
    const bool is_core_blk = (b >= cfg.n_pre && b < cfg.n_pre + cfg.n_core);
    const double visits = is_core_blk ? double(cfg.n_loops) : 1.0;

    // 3a. Attention + Optional SU(2) POVM Softmax
    FusionOpNode att;
    att.id = "blk" + std::to_string(b) + "_attn";
    att.op = cfg.IsSu2Loxo() ? FusionOpKind::kSu2PovmSoftmax : FusionOpKind::kLoxoRelCausal1D;
    att.phase = "attn";
    att.stage_idx = b;
    att.inputs = {"s_in"};
    att.outputs = {"o_proj"};
    att.weights = {
        add_w(pfx + "W_q", D, D,    linear_quant, false, b),
        add_w(pfx + "W_k", D, D_kv, linear_quant, false, b),
        add_w(pfx + "W_v", D, D_kv, linear_quant, false, b),
        add_w(pfx + "W_o", D, D,    linear_quant, false, b),
    };
    if (cfg.attn == LlgAttnKind::kRopeControl) {
      att.weights.push_back(add_w(pfx + "q_norm_w", d_h, 1, QuantFormat::kFp32, true, b));
      att.weights.push_back(add_w(pfx + "k_norm_w", d_h, 1, QuantFormat::kFp32, true, b));
    } else {
      att.weights.push_back(add_w(pfx + "raw_beta",    H,    1, QuantFormat::kFp32, true, b));
      att.weights.push_back(add_w(pfx + "raw_gamma_0", H_kv, 1, QuantFormat::kFp32, true, b));
      if (cfg.IsSu2Loxo()) {
        att.weights.push_back(add_w(pfx + "raw_alpha_g",     H_kv, 1,  QuantFormat::kFp32, true, b));
        att.weights.push_back(add_w(pfx + "raw_plane_decay", H_kv, 32, QuantFormat::kFp32, true, b));
        att.weights.push_back(add_w(pfx + "su2_kappa_xy",    H,    1,  QuantFormat::kFp32, true, b));
      }
    }
    att.live_out_bytes = size_t(D) * 4u;
    att.smem_scratch_bytes = 49152u;  // 48 KiB tiled causal attention SMEM
    att.est_gpu_regs = 120;
    att.est_avx2_ymms = 16;
    att.in_reg_dequant = (linear_quant == QuantFormat::kNvfp4G16 || linear_quant == QuantFormat::kNf4G32);
    att.flops_per_board = visits * (2.0 * double(D) * (2.0 * D + 2.0 * D_kv));
    att.attrs = {
        {"H", std::to_string(H)}, {"H_kv", std::to_string(H_kv)},
        {"d_head", std::to_string(d_h)}, {"attn_kind", std::to_string(int(cfg.attn))},
    };
    g.ops.push_back(std::move(att));

    // 3b. Local Field FFN + Vertical Manifold Transport Step
    FusionOpNode ffn;
    ffn.id = "blk" + std::to_string(b) + "_ffn_transport";
    ffn.op = is_e0 ? FusionOpKind::kSwiGlu
                   : (is_poincare ? FusionOpKind::kTrueLlbGyroStep : FusionOpKind::kHypersphereGyroStep);
    ffn.phase = "ffn";
    ffn.stage_idx = b;
    ffn.inputs = {"s_mid", "s_anchor"};
    ffn.outputs = {"s_out"};
    ffn.weights = {
        add_w(pfx + "W_g", D,    d_ff, linear_quant, false, b),
        add_w(pfx + "W_1", D,    d_ff, linear_quant, false, b),
        add_w(pfx + "W_2", d_ff, D,    linear_quant, false, b),
    };
    if (cfg.local_field == LlgLocalFieldKind::kPureBilinear) {
      ffn.weights.push_back(add_w(pfx + "W_lin", D, D, linear_quant, false, b));
    }
    if (cfg.local_field == LlgLocalFieldKind::kTwoStateGlu) {
      ffn.weights.push_back(add_w(pfx + "raw_beta_ch", d_ff, 1, QuantFormat::kFp32, false, b));
    }
    if (is_e0) {
      ffn.weights.push_back(add_w(pfx + "pre_att_rms",  D, 1, QuantFormat::kFp32, false, b));
      ffn.weights.push_back(add_w(pfx + "post_att_rms", D, 1, QuantFormat::kFp32, false, b));
      ffn.weights.push_back(add_w(pfx + "pre_ffn_rms",  D, 1, QuantFormat::kFp32, false, b));
      ffn.weights.push_back(add_w(pfx + "post_ffn_rms", D, 1, QuantFormat::kFp32, false, b));
    } else {
      ffn.weights.push_back(add_w(pfx + "omega_att",      D / 2,     1, QuantFormat::kFp32, false, b));
      ffn.weights.push_back(add_w(pfx + "omega_ffn",      D / 2,     1, QuantFormat::kFp32, false, b));
      ffn.weights.push_back(add_w(pfx + "omega_gyro_att", n_vgroups, 1, QuantFormat::kFp32, true,  b));
      ffn.weights.push_back(add_w(pfx + "omega_gyro_ffn", n_vgroups, 1, QuantFormat::kFp32, true,  b));
    }
    if (b == 0) {
      for (const auto& wn : poincare_shared_ws) ffn.weights.push_back(wn);
      for (const auto& wn : bridge_ws) ffn.weights.push_back(wn);
    }
    ffn.live_out_bytes = size_t(D) * 4u;
    ffn.smem_scratch_bytes = 32768u;
    ffn.est_gpu_regs = 112;
    ffn.est_avx2_ymms = 16;
    ffn.in_reg_dequant = (linear_quant == QuantFormat::kNvfp4G16 || linear_quant == QuantFormat::kNf4G32);
    const double ffn_passes = visits * (is_macaron ? 2.0 : 1.0);
    ffn.flops_per_board = ffn_passes * (6.0 * double(D) * double(d_ff) +
        (cfg.local_field == LlgLocalFieldKind::kPureBilinear ? 2.0 * double(D) * double(D) : 0.0));
    ffn.attrs = {
        {"D", std::to_string(D)}, {"d_ff", std::to_string(d_ff)},
        {"manifold", std::to_string(int(cfg.manifold))},
        {"local_field", std::to_string(int(cfg.local_field))},
        {"splitting", std::to_string(int(cfg.splitting))},
    };
    g.ops.push_back(std::move(ffn));
  }

  // 4. Per-stage Floquet cycle scalar slots
  {
    FusionOpNode stg_op;
    stg_op.id = "floquet_cycle_slots";
    stg_op.op = is_e0 ? FusionOpKind::kMultiAnchorSkip
                      : (is_poincare ? FusionOpKind::kTrueLlbGyroStep : FusionOpKind::kHypersphereGyroStep);
    stg_op.phase = "ffn";
    stg_op.inputs = {"s_core"};
    stg_op.outputs = {"s_top"};
    for (int st = 0; st < n_slots; ++st) {
      const std::string spfx = "stg" + std::to_string(st) + ".";
      const bool is_core_slot = (st >= cfg.n_pre && st < cfg.n_pre + cfg.n_core * cfg.n_loops);
      if (is_e0) {
        stg_op.weights.push_back(add_w(spfx + "ls_att",     D, 1, QuantFormat::kFp32, false, st));
        stg_op.weights.push_back(add_w(spfx + "ls_ffn",     D, 1, QuantFormat::kFp32, false, st));
        stg_op.weights.push_back(add_w(spfx + "alpha_skip", D, 1, QuantFormat::kFp32, false, st));
      } else {
        stg_op.weights.push_back(add_w(spfx + "raw_gamma_att", n_vgroups, 1, QuantFormat::kFp32, true, st));
        stg_op.weights.push_back(add_w(spfx + "raw_gamma_ffn", n_vgroups, 1, QuantFormat::kFp32, true, st));
        if (is_core_slot) {
          stg_op.weights.push_back(add_w(spfx + "raw_lambda_anc", n_vgroups, 1, QuantFormat::kFp32, true, st));
        }
      }
    }
    if (is_e0) {
      stg_op.weights.push_back(add_w("final_rms", D, 1, QuantFormat::kFp32, false));
    }
    stg_op.live_out_bytes = size_t(D) * 4u;
    stg_op.smem_scratch_bytes = 8192u;
    stg_op.est_gpu_regs = 96;
    stg_op.est_avx2_ymms = 14;
    stg_op.attrs = {
        {"n_pre", std::to_string(cfg.n_pre)},
        {"n_core", std::to_string(cfg.n_core)},
        {"n_loops", std::to_string(cfg.n_loops)},
        {"n_coda", std::to_string(cfg.n_coda)},
        {"n_eff", std::to_string(n_eff)},
    };
    g.ops.push_back(std::move(stg_op));
  }

  // 5. UV Causal Scribe Output
  {
    FusionOpNode sc;
    sc.id = "uv_causal_scribe";
    sc.op = FusionOpKind::kUvCausalScribe;
    sc.phase = "uv_scribe";
    sc.is_live_output = true;
    sc.inputs = {"s_top", "tokens_u8"};
    sc.outputs = {"logits_256"};
    sc.weights = {
        add_w("uv.s_bos",     D,          1,      QuantFormat::kFp32, false),
        add_w("uv.W_unpatch", D,          P_dim,  linear_quant,       false),
        add_w("uv.W_intra",   6 * d_byte, d_byte, linear_quant,       false),
        add_w("uv.W_lm",      d_byte,     V,      linear_quant,       false),
    };
    sc.live_out_bytes = size_t(cfg.stride) * size_t(V) * 4u;
    sc.smem_scratch_bytes = size_t(P_dim) * 4u + 4096u;
    sc.est_gpu_regs = 96;
    sc.est_avx2_ymms = 14;
    sc.in_reg_dequant = (linear_quant == QuantFormat::kNvfp4G16 || linear_quant == QuantFormat::kNf4G32);
    sc.flops_per_board = 2.0 * double(D) * double(P_dim) +
                         12.0 * double(d_byte) * double(d_byte) +
                         2.0 * double(cfg.stride) * double(d_byte) * double(V);
    sc.attrs = {
        {"vocab_size", std::to_string(V)},
        {"stride", std::to_string(cfg.stride)},
        {"d_byte", std::to_string(d_byte)},
    };
    g.ops.push_back(std::move(sc));
  }

  g.state_layout = {
      {"kv_k_cache", n_eff * D_kv, 0,            "none"},
      {"kv_v_cache", n_eff * D_kv, n_eff * D_kv, "none"},
  };
  g.state_channels_total = 2 * n_eff * D_kv;
  return g;
}

inline bool BuildLlgLabPresetFusionIR(
    const std::string& preset_name,
    FusionGraphIR& out,
    QuantFormat linear_quant = QuantFormat::kNvfp4G16) noexcept {
  bool scale_40m = false;
  bool naive_gqa = false;
  bool macaron = false;
  std::string p = preset_name;
  for (char& ch : p) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch - 'A' + 'a');
  }
  if (p.find("40m") != std::string::npos) scale_40m = true;
  if (p.find("naive") != std::string::npos) naive_gqa = true;
  if (p.find("macaron") != std::string::npos) macaron = true;

  LlgArmId arm = LlgArmId::kE2_Sphere383PureBilinear;
  bool matched = false;
  if (p.find("_e0") != std::string::npos)      { arm = LlgArmId::kE0_ControlRopeSwiGlu;     matched = true; }
  else if (p.find("_e1") != std::string::npos) { arm = LlgArmId::kE1_Sphere383DopplerGlu;   matched = true; }
  else if (p.find("_e2") != std::string::npos) { arm = LlgArmId::kE2_Sphere383PureBilinear; matched = true; }
  else if (p.find("_e3") != std::string::npos) { arm = LlgArmId::kE3_Lattice6x64Macaron;    matched = true; }
  else if (p.find("_e4") != std::string::npos) { arm = LlgArmId::kE4_Lattice6x64EtaZero;    matched = true; }
  else if (p.find("_e5") != std::string::npos) { arm = LlgArmId::kE5_Poincare6x64Macaron;   matched = true; }
  else if (p.find("_e6") != std::string::npos) { arm = LlgArmId::kE6_Sphere383ChiralGqa;    matched = true; }
  if (!matched) return false;

  const LlgLabCkptConfig cfg = MakeLlgLabPresetConfig(arm, scale_40m, false, macaron, naive_gqa);
  out = BuildLlgLabFusionIR(cfg, preset_name, linear_quant);
  return true;
}

inline bool ImportLlgLabBinaryToFusionIR(
    const char* path,
    FusionGraphIR& out,
    QuantFormat linear_quant = QuantFormat::kNvfp4G16,
    std::string* err = nullptr) noexcept {
  if (!path || !*path) {
    if (err) *err = "empty LLGLAB01 path";
    return false;
  }
  FILE* f = std::fopen(path, "rb");
  if (!f) {
    if (err) *err = std::string("cannot open LLGLAB01 file: ") + path;
    return false;
  }
  auto fail = [&](const std::string& msg) noexcept -> bool {
    std::fclose(f);
    if (err) *err = msg;
    return false;
  };

  char magic[8] = {};
  uint32_t ver = 0u, cfg_sz = 0u;
  if (std::fread(magic, 1u, 8u, f) != 8u || std::memcmp(magic, "LLGLAB01", 8u) != 0) {
    return fail("not an LLGLAB01 binary checkpoint");
  }
  if (std::fread(&ver, sizeof(ver), 1u, f) != 1u || ver != 2u) {
    return fail("unsupported LLGLAB01 version (expected v2)");
  }
  if (std::fread(&cfg_sz, sizeof(cfg_sz), 1u, f) != 1u || cfg_sz != sizeof(LlgLabCkptConfig)) {
    return fail("LLGLAB01 config size mismatch: file=" + std::to_string(cfg_sz) +
                " expected=" + std::to_string(sizeof(LlgLabCkptConfig)));
  }
  LlgLabCkptConfig cfg{};
  if (std::fread(&cfg, sizeof(cfg), 1u, f) != 1u) {
    return fail("truncated LLGLAB01 config header");
  }
  uint64_t num_params = 0u, total_numel = 0u;
  if (std::fread(&num_params, sizeof(num_params), 1u, f) != 1u ||
      std::fread(&total_numel, sizeof(total_numel), 1u, f) != 1u) {
    return fail("truncated LLGLAB01 parameter count header");
  }

  FusionGraphIR gir = BuildLlgLabFusionIR(cfg, detail_ir::PathStemString(path), linear_quant);
  std::unordered_map<std::string, size_t> expected;
  expected.reserve(gir.weights.size() * 2u);
  for (size_t i = 0; i < gir.weights.size(); ++i) {
    expected[gir.weights[i].name] = i;
  }

  uint64_t seen_numel = 0u;
  size_t matched_count = 0u;
  for (uint64_t i = 0u; i < num_params; ++i) {
    uint32_t nlen = 0u;
    if (std::fread(&nlen, sizeof(nlen), 1u, f) != 1u || nlen == 0u || nlen > 256u) {
      return fail("corrupt LLGLAB01 tensor name length");
    }
    std::string nm(nlen, '\0');
    if (std::fread(nm.data(), 1u, nlen, f) != nlen) {
      return fail("truncated LLGLAB01 tensor name");
    }
    int32_t rows = 0, cols = 0;
    uint64_t numel = 0u;
    if (std::fread(&rows, sizeof(rows), 1u, f) != 1u ||
        std::fread(&cols, sizeof(cols), 1u, f) != 1u ||
        std::fread(&numel, sizeof(numel), 1u, f) != 1u) {
      return fail("truncated LLGLAB01 tensor shape on " + nm);
    }
    if (numel != uint64_t(std::max(0, rows)) * uint64_t(std::max(0, cols))) {
      return fail("shape/numel mismatch on " + nm);
    }
    const auto it = expected.find(nm);
    if (it != expected.end()) {
      const auto& w = gir.weights[it->second];
      if (w.rows != rows || w.cols != cols) {
        return fail("tensor dimension mismatch on " + nm);
      }
      ++matched_count;
    }
    // Skip float payload without loading huge 160 MB checkpoints into compiler RAM
    const uint64_t skip_bytes = numel * sizeof(float);
#if defined(_MSC_VER)
    if (_fseeki64(f, static_cast<__int64>(skip_bytes), SEEK_CUR) != 0) {
      return fail("truncated LLGLAB01 payload on " + nm);
    }
#else
    if (fseeko(f, static_cast<off_t>(skip_bytes), SEEK_CUR) != 0) {
      return fail("truncated LLGLAB01 payload on " + nm);
    }
#endif
    seen_numel += numel;
  }
  std::fclose(f);

  if (seen_numel != total_numel) {
    if (err) *err = "LLGLAB01 total_numel mismatch";
    return false;
  }
  if (matched_count != gir.weights.size()) {
    if (err) {
      *err = "LLGLAB01 missing expected tensors: matched=" + std::to_string(matched_count) +
             " expected=" + std::to_string(gir.weights.size());
    }
    return false;
  }
  out = std::move(gir);
  return true;
}

}  // namespace spinor_turbo
