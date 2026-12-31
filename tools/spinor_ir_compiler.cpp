// =============================================================================
// SpinorFlow v2/v3 :: Standalone Zero-Python C++20 Compiler & Heavy Combinatorial
//                     Schedule Autotuner (`spinor_ir_compiler`)
//
//   1. SpinorFlow v3 Standalone Zero-Python Pipeline (-fno-exceptions -fno-rtti safe):
//        spinor_ir_compiler --preset <katahex_128k|s7_xaxb_128k|s8_spinorflow_128k>
//                           [--pdec1 <model.bin>] [--b128 <model.b128>]
//                           [--autotune] [--autotune-budget 120000]
//                           [--autotune-json <pareto.json>]
//                           [--emit-avx2 <out_avx2.h>]
//                           [--emit-ptx <out_ptx.cu>] [--ptx-deq-mode auto|in_reg|fp16|l2_fp16]
//                           [--plan-out <plan.json>] [--name <tag>]
//                           [--gpu-arch sm_80|sm_86|sm_89|sm_90]
//                           [--cpu-isa avx2_fma_vnni|avx2_fma|portable_scalar]
//
//   2. SpinorFlow v2 `.ctrl1` (`types 12..15`) Pipeline:
//        spinor_ir_compiler --ckpt <model.ctrl1> --name <tag> --out <tag_avx2.h>
//                           [--adapt-game hex11|hex9|go9]
//                           [--mode auto|embedded-avx2|tiled-runtime]
// =============================================================================

#include "spinorflow/codegen_avx2_cpp.h"
#include "spinorflow/codegen_ptx_cpp.h"
#include "spinorflow/fusion_ir.h"
#include "spinorflow/schedule_autotuner.h"

#if !defined(SPINORFLOW_V3_STANDALONE) && defined(__cpp_exceptions) && __has_include("spinorflow/ir.h")
#define SPINORFLOW_HAS_V2_CTRL1 1
#include "spinorflow/ir.h"
#include "spinorflow/spinor_ir.h"
#else
#define SPINORFLOW_HAS_V2_CTRL1 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#if SPINORFLOW_HAS_V2_CTRL1
#include <stdexcept>
#endif
#include <string>
#include <system_error>
#include <vector>

namespace {

using namespace spinor_turbo;

static bool WriteTextFileZeroExc(const std::string& path, const std::string& content,
                                 std::string* err) noexcept {
  if (path.empty()) {
    if (err) *err = "empty output path";
    return false;
  }
  std::error_code ec;
  const std::filesystem::path p(path);
  const std::filesystem::path parent = p.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      if (err) *err = "cannot create directory: " + parent.string();
      return false;
    }
  }
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) {
    if (err) *err = "cannot open file for write: " + path;
    return false;
  }
  if (!content.empty() && std::fwrite(content.data(), 1u, content.size(), f) != content.size()) {
    std::fclose(f);
    if (err) *err = "short write on: " + path;
    return false;
  }
  std::fclose(f);
  return true;
}

static size_t GpuOptinSmemForArch(const std::string& arch) noexcept {
  if (arch == "sm_80") return 167936u;
  if (arch == "sm_90") return 233472u;
  if (arch == "sm_120" || arch == "sm_120a") return 101376u;
  return 101376u;  // sm_86 / sm_89
}

#if SPINORFLOW_HAS_V2_CTRL1

static std::string F32Lit(float v) {
  if (!std::isfinite(v) || v == 0.0f) return "0.0f";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.9g", double(v));
  std::string s(buf);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
    s += ".0";
  }
  s += "f";
  return s;
}

static std::vector<float> PackFp32Mr6(const std::vector<float>& mat, int O, int I) {
  std::vector<float> out;
  out.reserve(static_cast<size_t>(O) * static_cast<size_t>(I));
  int o = 0;
  for (; o + 6 <= O; o += 6) {
    for (int k = 0; k < I; ++k) {
      for (int r = 0; r < 6; ++r) {
        out.push_back(mat[size_t(o + r) * I + k]);
      }
    }
  }
  const int rem = O - o;
  if (rem > 0) {
    for (int k = 0; k < I; ++k) {
      for (int r = 0; r < rem; ++r) {
        out.push_back(mat[size_t(o + r) * I + k]);
      }
    }
  }
  return out;
}

struct VnniPacked {
  std::vector<int8_t>  q;
  std::vector<int32_t> neg128_cs;
  std::vector<float>   rscales;
};

static VnniPacked PackVnniNr16(const PackedTensor& t, int row_off, int O, int I) {
  const int O_pad = ((O + 15) / 16) * 16;
  const int K4    = (I + 3) / 4;
  VnniPacked vp;
  vp.q.assign(static_cast<size_t>(O_pad) * K4 * 4u, 0);
  vp.neg128_cs.assign(static_cast<size_t>(O_pad), 0);
  vp.rscales.assign(static_cast<size_t>(O_pad), 0.0f);

  for (int o = 0; o < O; ++o) {
    const int gr = row_off + o;
    vp.rscales[size_t(o)] = t.per_row ? t.scales_f32[size_t(gr)] : t.scales_f32[0];
    int32_t cs = 0;
    for (int k = 0; k < I; ++k) cs += int32_t(t.int8[size_t(gr) * I + k]);
    vp.neg128_cs[size_t(o)] = -128 * cs;
  }

  size_t idx = 0;
  for (int ob = 0; ob < O_pad; ob += 16) {
    for (int k4 = 0; k4 < K4; ++k4) {
      for (int half = 0; half < 2; ++half) {
        for (int r = 0; r < 8; ++r) {
          const int o = ob + half * 8 + r;
          for (int s = 0; s < 4; ++s) {
            const int k = k4 * 4 + s;
            if (o < O && k < I) {
              vp.q[idx] = t.int8[size_t(row_off + o) * I + k];
            } else {
              vp.q[idx] = 0;
            }
            ++idx;
          }
        }
      }
    }
  }
  return vp;
}

static void EmitF32Array(std::ostringstream& os, const std::string& name,
                         const std::vector<float>& vals, int per_line = 8) {
  if (vals.empty()) {
    os << "alignas(64) inline constexpr float " << name << "[1] = {0.0f};\n";
    return;
  }
  os << "alignas(64) inline constexpr float " << name << "[" << vals.size() << "] = {\n";
  for (size_t i = 0; i < vals.size(); i += size_t(per_line)) {
    os << "  ";
    const size_t end = std::min(vals.size(), i + size_t(per_line));
    for (size_t j = i; j < end; ++j) {
      if (j > i) os << ", ";
      os << F32Lit(vals[j]);
    }
    os << ",\n";
  }
  os << "};\n";
}

static void EmitI8Array(std::ostringstream& os, const std::string& name,
                        const std::vector<int8_t>& vals, int per_line = 24) {
  if (vals.empty()) {
    os << "alignas(64) inline constexpr int8_t " << name << "[1] = {0};\n";
    return;
  }
  os << "alignas(64) inline constexpr int8_t " << name << "[" << vals.size() << "] = {\n";
  for (size_t i = 0; i < vals.size(); i += size_t(per_line)) {
    os << "  ";
    const size_t end = std::min(vals.size(), i + size_t(per_line));
    for (size_t j = i; j < end; ++j) {
      if (j > i) os << ",";
      os << int(vals[j]);
    }
    os << ",\n";
  }
  os << "};\n";
}

static void EmitU8Array(std::ostringstream& os, const std::string& name,
                        const std::vector<uint8_t>& vals, int per_line = 24) {
  if (vals.empty()) {
    os << "alignas(64) inline constexpr uint8_t " << name << "[1] = {0};\n";
    return;
  }
  os << "alignas(64) inline constexpr uint8_t " << name << "[" << vals.size() << "] = {\n";
  for (size_t i = 0; i < vals.size(); i += size_t(per_line)) {
    os << "  ";
    const size_t end = std::min(vals.size(), i + size_t(per_line));
    for (size_t j = i; j < end; ++j) {
      if (j > i) os << ",";
      os << int(vals[j]);
    }
    os << ",\n";
  }
  os << "};\n";
}

static void EmitI32Array(std::ostringstream& os, const std::string& name,
                         const std::vector<int32_t>& vals, int per_line = 16) {
  if (vals.empty()) {
    os << "alignas(64) inline constexpr int32_t " << name << "[1] = {0};\n";
    return;
  }
  os << "alignas(64) inline constexpr int32_t " << name << "[" << vals.size() << "] = {\n";
  for (size_t i = 0; i < vals.size(); i += size_t(per_line)) {
    os << "  ";
    const size_t end = std::min(vals.size(), i + size_t(per_line));
    for (size_t j = i; j < end; ++j) {
      if (j > i) os << ",";
      os << vals[j];
    }
    os << ",\n";
  }
  os << "};\n";
}

static std::vector<float> MulRowsByColScale(const std::vector<float>& mat, int O, int I,
                                            const std::vector<float>& col_scale) {
  std::vector<float> out(static_cast<size_t>(O) * size_t(I));
  for (int o = 0; o < O; ++o) {
    for (int i = 0; i < I; ++i) {
      out[size_t(o) * I + i] = mat[size_t(o) * I + i] * col_scale[size_t(i)];
    }
  }
  return out;
}

static std::vector<float> MulEachRowByScalar(const std::vector<float>& mat, int O, int I,
                                             const std::vector<float>& row_scale) {
  std::vector<float> out(static_cast<size_t>(O) * size_t(I));
  for (int o = 0; o < O; ++o) {
    const float sc = row_scale[size_t(o)];
    for (int i = 0; i < I; ++i) {
      out[size_t(o) * I + i] = mat[size_t(o) * I + i] * sc;
    }
  }
  return out;
}

static std::vector<float> SliceVec(const std::vector<float>& v, size_t off, size_t n) {
  return std::vector<float>(v.begin() + static_cast<std::ptrdiff_t>(off),
                            v.begin() + static_cast<std::ptrdiff_t>(off + n));
}

static std::string GenerateMobiusAvx2Header(const MobiusModelIR& ir, const std::string& tag) {
  const auto& sp = ir.spec;
  const auto& g  = sp.game;
  const bool is_poincare = sp.UsesPoincareBall();
  const bool has_wcycle  = sp.HasMacroWCycle();
  const bool shared_mqkv = sp.HasSharedMacroQkv();
  const int R = g.R, C = g.C, N = g.N, C_in = g.C_in;
  const int D = sp.D, H = sp.H, dh = sp.HeadDim(), Da = sp.AttnDim();
  const int hs = sp.HSpin(), df = sp.d_ff, ser = sp.se_r, K = sp.K;
  const int Km        = has_wcycle ? sp.K_m : 0;
  const int Mm        = has_wcycle ? ir.macro_grid.M : 0;
  const int Mm_pad    = has_wcycle ? (((Mm + 7) / 8) * 8) : 0;
  const int N_pad     = ((N + 7) / 8) * 8;
  const int D_pad16   = ((D + 15) / 16) * 16;
  const int D_k4      = (D + 3) / 4;
  const int Da_pad16  = ((Da + 15) / 16) * 16;
  const int Da_k4     = (Da + 3) / 4;
  const int Qkv_pad16 = ((3 * Da + 15) / 16) * 16;
  const int Df_pad16  = ((df + 15) / 16) * 16;
  const int Df_k4     = (df + 3) / 4;
  const int pol_mode  = int(g.policy_mode);
  const int pol_rank  = g.pol_rank;
  const int n_actions = g.n_actions;
  const int n_promo   = g.n_promo;
  const int promo_fl  = sp.PromoFloats();
  const std::string ns = "avx2_" + tag;
  const std::string base_name = std::filesystem::path(ir.ckpt_path).filename().string();

  std::ostringstream os;
  os << "#pragma once\n\n"
     << "// =============================================================================\n"
     << "// AUTO-GENERATED BY spinor_ir_compiler (SpinorFlow IR v2) — DO NOT EDIT!\n"
     << "//   Source ckpt : " << base_name << " (CTRL1 type " << sp.ctrl_type << ": " << sp.ArchName() << ")\n"
     << "//   Tag         : " << tag << "\n"
     << "//   Topology    : game=" << g.name << " " << R << "x" << C << " (N=" << N << ", N_pad=" << N_pad << ") C_in=" << C_in << "\n"
     << "//                 D=" << D << " (H_spin=" << hs << ") H_attn=" << H << " dh=" << dh << " (Da=" << Da << ") d_ff=" << df << " se_r=" << ser << " K=" << K;
  if (has_wcycle) {
    os << " WCycle(M=" << Mm << ",Km=" << Km << ",mbins=" << ir.macro_grid.mac_bins
       << ",shared_qkv=" << (shared_mqkv ? 1 : 0) << ",K_st=" << sp.dw5_st_k << ")";
  }
  os << "\n"
     << "//                 pos=" << (sp.use_loxo_rel ? "loxo_rel_2d" : "erel") << " val_m=" << sp.val_head_mode
     << "(vh=" << sp.val_hid << ") pol_m=" << pol_mode << "(r=" << pol_rank << ") promo=" << n_promo << "(m=" << sp.promo_mode << ")\n"
     << "//   Footprint   : " << ir.total_params << " params | " << ir.total_int8_bytes << " B ("
     << std::fixed << std::setprecision(2) << (double(ir.total_int8_bytes) / 1024.0) << " KiB) INT8+FP16\n"
     << "//   Target ISA  : x86-64 AVX2 + FMA + AVX-VNNI (_mm256_dpbusd_epi32) + F16C\n"
     << "// =============================================================================\n\n"
     << "#include \"eval_interface.h\"\n\n"
     << "#include <immintrin.h>\n"
     << "#if defined(_MSC_VER) && !defined(__restrict__)\n"
     << "#define __restrict__ __restrict\n"
     << "#endif\n"
     << "#include <algorithm>\n"
     << "#include <cmath>\n"
     << "#include <cstdint>\n"
     << "#include <cstring>\n"
     << "#include <thread>\n"
     << "#include <type_traits>\n"
     << "#include <vector>\n\n"
     << "namespace spinor_turbo {\n"
     << "namespace " << ns << " {\n\n"
     << "inline constexpr uint32_t kCtrlType       = " << sp.ctrl_type << "u;\n"
     << "inline constexpr bool     kIsPoincareH3   = " << (is_poincare ? "true" : "false") << ";\n"
     << "inline constexpr bool     kHasMacroWCycle = " << (has_wcycle ? "true" : "false") << ";\n"
     << "inline constexpr int      kMacroM         = " << Mm << ";\n"
     << "inline constexpr int      kMacroMPad      = " << Mm_pad << ";\n"
     << "inline constexpr int      kMacroKm        = " << Km << ";\n"
     << "inline constexpr uint32_t kGameId         = " << g.game_id << "u;\n"
     << "inline constexpr uint32_t kPolicyMode    = " << pol_mode << "u;\n"
     << "inline constexpr uint32_t kPromoMode     = " << sp.promo_mode << "u;\n"
     << "inline constexpr int      kSymMode       = " << g.sym_mode << ";\n"
     << "inline constexpr int      kRelBins       = " << g.rel_bins << ";\n"
     << "inline constexpr bool     kUseLoxoRel    = " << (sp.use_loxo_rel ? "true" : "false") << ";\n"
     << "inline constexpr int      kR             = " << R << ";\n"
     << "inline constexpr int      kC             = " << C << ";\n"
     << "inline constexpr int      kN             = " << N << ";\n"
     << "inline constexpr int      kNPad          = " << N_pad << ";\n"
     << "inline constexpr int      kCIn           = " << C_in << ";\n"
     << "inline constexpr int      kD             = " << D << ";\n"
     << "inline constexpr int      kDPad16        = " << D_pad16 << ";\n"
     << "inline constexpr int      kDK4           = " << D_k4 << ";\n"
     << "inline constexpr int      kHSpin         = " << hs << ";\n"
     << "inline constexpr int      kHAttn         = " << H << ";\n"
     << "inline constexpr int      kHeadDim       = " << dh << ";\n"
     << "inline constexpr int      kDa            = " << Da << ";\n"
     << "inline constexpr int      kDaPad16       = " << Da_pad16 << ";\n"
     << "inline constexpr int      kDaK4          = " << Da_k4 << ";\n"
     << "inline constexpr int      kQkvPad16      = " << Qkv_pad16 << ";\n"
     << "inline constexpr int      kDff           = " << df << ";\n"
     << "inline constexpr int      kDffPad16      = " << Df_pad16 << ";\n"
     << "inline constexpr int      kDffK4         = " << Df_k4 << ";\n"
     << "inline constexpr int      kSeR           = " << ser << ";\n"
     << "inline constexpr int      kK             = " << K << ";\n"
     << "inline constexpr int      kValHeadMode   = " << sp.val_head_mode << ";\n"
     << "inline constexpr int      kValHid        = " << sp.val_hid << ";\n"
     << "inline constexpr int      kPolRank       = " << pol_rank << ";\n"
     << "inline constexpr int      kNActions      = " << n_actions << ";\n"
     << "inline constexpr int      kNPromo        = " << n_promo << ";\n"
     << "inline constexpr int      kPromoFloats   = " << promo_fl << ";\n"
     << "inline constexpr float    kMarginScale   = " << F32Lit(g.margin_scale) << ";\n\n"
     << "enum class Precision : int {\n"
     << "  kFP32           = 0,  // Exact FP32 AVX2+FMA\n"
     << "  kINT8_VNNI      = 1,  // Exact Per-Row INT8+FP16 AVX-VNNI W8A24 (< 1e-4 vs CtrlReferenceForward)\n"
     << "  kINT8_FP16ODE   = 2,  // Alias for kINT8_VNNI (mobius_s2 keeps all 1D/Floquet/Tether/Loxo in FP16!)\n"
     << "  kINT8_VNNI_FAST = 3,  // Ultra-Fast Per-Row INT8+FP16 AVX-VNNI W8A8\n"
     << "};\n\n"
     << "namespace weights {\n";

  auto emit_weights = [&](const std::string& suf, bool use_int8) {
    auto td = [&](const PackedTensor& t) -> const std::vector<float>& {
      return use_int8 ? t.dequant : t.fp32;
    };
    const auto& blk = ir.blocks[0];

    // Stem
    EmitF32Array(os, "W_in_p6_" + suf, PackFp32Mr6(td(ir.W_in), D, C_in));
    EmitF32Array(os, "b_in_" + suf, td(ir.b_in));

    // Block 0 (weight-tied L == 1)
    if (is_poincare) {
      // PoincareH3 / WCycle fuses (s_a[k]*g_a) and (s_m[k]*g_m) directly into register output U_buf!
      // Type 15 pre-expands 0-param orthonormal DW5 stencil bank W_dw5_eff = W_st * B_st at compile time -> 0 runtime FLOPs!
      EmitF32Array(os, "g_a_" + suf, td(blk.g_a));
      EmitF32Array(os, "g_m_" + suf, td(blk.g_m));
      if (sp.HasDw5Stencil()) {
        EmitF32Array(os, "W_dw5_" + suf, ExpandMobiusDw5Stencil(ir.stencil_basis, td(blk.W_st).data(), D));
      } else {
        EmitF32Array(os, "W_dw5_" + suf, td(blk.W_dw5));
      }
      if (!use_int8) {
        EmitF32Array(os, "W_pw_p6_f32",   PackFp32Mr6(td(blk.W_pw),  D,      D));
        EmitF32Array(os, "W_qkv_p6_f32",  PackFp32Mr6(td(blk.W_qkv), 3 * Da, D));
        EmitF32Array(os, "W_o_p6_f32",    PackFp32Mr6(td(blk.W_o),   D,      Da));
        EmitF32Array(os, "W_gate_p6_f32", PackFp32Mr6(SliceVec(td(blk.W_gu), 0, size_t(df) * D), df, D));
        EmitF32Array(os, "W_up_p6_f32",   PackFp32Mr6(SliceVec(td(blk.W_gu), size_t(df) * D, size_t(df) * D), df, D));
        EmitF32Array(os, "W_dn_p6_f32",   PackFp32Mr6(td(blk.W_dn),  D,      df));
      } else {
        auto emit_vnni = [&](const std::string& nm, const PackedTensor& t, int roff, int O, int I) {
          VnniPacked vp = PackVnniNr16(t, roff, O, I);
          EmitI8Array(os,  nm + "_vnni_i8", vp.q);
          EmitI32Array(os, nm + "_cs_i8",   vp.neg128_cs);
          EmitF32Array(os, nm + "_sc_i8",   vp.rscales);
        };
        emit_vnni("W_pw",   blk.W_pw,  0,  D,      D);
        emit_vnni("W_qkv",  blk.W_qkv, 0,  3 * Da, D);
        emit_vnni("W_o",    blk.W_o,   0,  D,      Da);
        emit_vnni("W_gate", blk.W_gu,  0,  df,     D);
        emit_vnni("W_up",   blk.W_gu,  df, df,     D);
        emit_vnni("W_dn",   blk.W_dn,  0,  D,      df);
      }
    } else {
      // MobiusS2: pre-fold g_a into W_dw5 in BOTH FP32 and INT8 (100% exact!)
      EmitF32Array(os, "W_dw5_eff_" + suf, MulEachRowByScalar(td(blk.W_dw5), D, 25, td(blk.g_a)));
      if (!use_int8) {
        // Pre-fold g_a into W_qkv and g_m into W_gate/W_up in FP32 -> ZERO ElemScale pass!
        EmitF32Array(os, "W_pw_p6_f32", PackFp32Mr6(td(blk.W_pw), D, D));
        EmitF32Array(os, "W_qkv_eff_p6_f32",
                     PackFp32Mr6(MulRowsByColScale(td(blk.W_qkv), 3 * Da, D, td(blk.g_a)), 3 * Da, D));
        EmitF32Array(os, "W_o_p6_f32", PackFp32Mr6(td(blk.W_o), D, Da));
        auto w_gate_eff = MulRowsByColScale(SliceVec(td(blk.W_gu), 0, size_t(df) * D), df, D, td(blk.g_m));
        auto w_up_eff   = MulRowsByColScale(SliceVec(td(blk.W_gu), size_t(df) * D, size_t(df) * D), df, D, td(blk.g_m));
        EmitF32Array(os, "W_gate_eff_p6_f32", PackFp32Mr6(w_gate_eff, df, D));
        EmitF32Array(os, "W_up_eff_p6_f32",   PackFp32Mr6(w_up_eff,   df, D));
        EmitF32Array(os, "W_dn_p6_f32", PackFp32Mr6(td(blk.W_dn), D, df));
      } else {
        // Exact Per-Row INT8 AVX-VNNI weights + FP16 g_a/g_m fused directly inside quantizer!
        EmitF32Array(os, "g_a_i8", td(blk.g_a));
        EmitF32Array(os, "g_m_i8", td(blk.g_m));
        auto emit_vnni = [&](const std::string& nm, const PackedTensor& t, int roff, int O, int I) {
          VnniPacked vp = PackVnniNr16(t, roff, O, I);
          EmitI8Array(os,  nm + "_vnni_i8", vp.q);
          EmitI32Array(os, nm + "_cs_i8",   vp.neg128_cs);
          EmitF32Array(os, nm + "_sc_i8",   vp.rscales);
        };
        emit_vnni("W_pw",   blk.W_pw,  0,  D,      D);
        emit_vnni("W_qkv",  blk.W_qkv, 0,  3 * Da, D);
        emit_vnni("W_o",    blk.W_o,   0,  D,      Da);
        emit_vnni("W_gate", blk.W_gu,  0,  df,     D);
        emit_vnni("W_up",   blk.W_gu,  df, df,     D);
        emit_vnni("W_dn",   blk.W_dn,  0,  D,      df);
      }
    }

    if (sp.use_loxo_rel) {
      EmitF32Array(os, "loxo_a_" + suf, td(blk.loxo_a));
      EmitF32Array(os, "loxo_b_" + suf, td(blk.loxo_b));
    } else {
      EmitF32Array(os, "E_rel_" + suf, td(blk.E_rel));
    }
    EmitF32Array(os, "W_se1_" + suf, td(blk.W_se1));
    EmitF32Array(os, "b_se1_" + suf, td(blk.b_se1));
    EmitF32Array(os, "W_se2_" + suf, td(blk.W_se2));
    EmitF32Array(os, "b_se2_" + suf, td(blk.b_se2));
    if (is_poincare) {
      // Precompute exact c_h = 0.25 * sigmoid(kap[h]) at compile time -> 0 runtime expf!
      std::vector<float> ch(static_cast<size_t>(hs));
      const auto& kv = td(ir.kap);
      for (int h = 0; h < hs; ++h) ch[size_t(h)] = kPoincareCMax / (1.0f + std::exp(-kv[size_t(h)]));
      EmitF32Array(os, "c_h_" + suf, ch);
      EmitF32Array(os, "s_a_" + suf, td(ir.s_a));
      EmitF32Array(os, "s_m_" + suf, td(ir.s_m));
    } else {
      EmitF32Array(os, "a_teth_" + suf, td(blk.a_teth));
      EmitF32Array(os, "b_mix_" + suf,  td(blk.b_mix));
    }
    EmitF32Array(os, "flq_a_" + suf,  td(ir.flq_a));
    EmitF32Array(os, "flq_m_" + suf,  td(ir.flq_m));
    EmitF32Array(os, "g_fin_" + suf,  td(ir.g_fin));

    if (has_wcycle) {
      const auto& mg = ir.macro_grid;
      if (!use_int8) {
        EmitU8Array(os, "wcycle_reg_of", mg.reg_of);
        EmitF32Array(os, "wcycle_reg_inv_cnt", mg.reg_inv_cnt);
      }
      // Pre-expand directed macro bias E_mac_dense[H, Mm, Mm_pad] (padding j>=Mm = -1e30f) -> 0 gather in AVX2!
      const auto& em_v = td(ir.E_mac);
      std::vector<float> em_dense(size_t(H) * Mm * Mm_pad, -1e30f);
      for (int h = 0; h < H; ++h) {
        for (int i = 0; i < Mm; ++i) {
          for (int j = 0; j < Mm; ++j) {
            em_dense[(size_t(h) * Mm + i) * Mm_pad + j] =
                em_v[size_t(h) * mg.mac_bins + mg.mac_orb_idx[size_t(i) * Mm + j]];
          }
        }
      }
      EmitF32Array(os, "E_mac_dense_" + suf, em_dense);
      if (shared_mqkv) {
        // Compile-time fold diagonal adapter g_mqkv[3*Da] into shared W_qkv -> ZERO extra runtime FLOPs!
        if (!use_int8) {
          EmitF32Array(os, "W_mqkv_p6_f32",
                       PackFp32Mr6(MulEachRowByScalar(td(blk.W_qkv), 3 * Da, D, td(ir.g_mqkv)), 3 * Da, D));
          // Macro W_o reuses W_o_p6_f32 directly!
        } else {
          // Exact Per-Row INT8 VNNI: reuse W_qkv_vnni_i8 & W_qkv_cs_i8 directly, emit folded row scales W_mqkv_sc_i8!
          VnniPacked vp = PackVnniNr16(blk.W_qkv, 0, 3 * Da, D);
          const auto& gm = td(ir.g_mqkv);
          for (int r = 0; r < 3 * Da; ++r) vp.rscales[size_t(r)] *= gm[size_t(r)];
          EmitF32Array(os, "W_mqkv_sc_i8", vp.rscales);
        }
      } else {
        if (!use_int8) {
          EmitF32Array(os, "W_mqkv_p6_f32", PackFp32Mr6(td(ir.W_mqkv), 3 * Da, D));
          EmitF32Array(os, "W_mo_p6_f32",   PackFp32Mr6(td(ir.W_mo),   D,      Da));
        } else {
          auto emit_vnni_m = [&](const std::string& nm, const PackedTensor& t, int O, int I) {
            VnniPacked vp = PackVnniNr16(t, 0, O, I);
            EmitI8Array(os,  nm + "_vnni_i8", vp.q);
            EmitI32Array(os, nm + "_cs_i8",   vp.neg128_cs);
            EmitF32Array(os, nm + "_sc_i8",   vp.rscales);
          };
          emit_vnni_m("W_mqkv", ir.W_mqkv, 3 * Da, D);
          emit_vnni_m("W_mo",   ir.W_mo,   D,      Da);
        }
      }
      std::vector<float> cm(static_cast<size_t>(hs));
      const auto& kmv = td(ir.kap_mac);
      for (int h = 0; h < hs; ++h) cm[size_t(h)] = kPoincareCMax / (1.0f + std::exp(-kmv[size_t(h)]));
      EmitF32Array(os, "c_mac_" + suf,     cm);
      EmitF32Array(os, "g_mac_" + suf,     td(ir.g_mac));
      EmitF32Array(os, "s_mac_" + suf,     td(ir.s_mac));
      EmitF32Array(os, "flq_mac_" + suf,   td(ir.flq_mac));
      EmitF32Array(os, "flq_fb_" + suf,    td(ir.flq_fb));
      EmitF32Array(os, "flq_r2_" + suf,    td(ir.flq_r2));
      EmitF32Array(os, "g_fin_mac_" + suf, td(ir.g_fin_mac));
      EmitF32Array(os, "g_pm_" + suf,      td(ir.g_pm));
    }

    // Policy Readout
    if (pol_mode == 2) {
      const float inv_sr = 1.0f / std::sqrt(float(pol_rank));
      std::vector<float> wto_sc = td(ir.W_to);
      for (float& v : wto_sc) v *= inv_sr;
      EmitF32Array(os, "W_from_p6_" + suf,  PackFp32Mr6(td(ir.W_from), pol_rank, D));
      EmitF32Array(os, "W_to_sc_p6_" + suf, PackFp32Mr6(wto_sc, pol_rank, D));
      EmitF32Array(os, "W_bf_" + suf, td(ir.W_bf));
      EmitF32Array(os, "W_bt_" + suf, td(ir.W_bt));
    } else {
      EmitF32Array(os, "W_pol_" + suf, td(ir.W_pol));
      EmitF32Array(os, "U_pol_" + suf, td(ir.U_pol));
      EmitF32Array(os, "V_pol_" + suf, td(ir.V_pol));
      EmitF32Array(os, "V_gap_" + suf, td(ir.V_gap));
      EmitF32Array(os, "b_pol_" + suf, td(ir.b_pol));
      if (pol_mode == 1) {
        EmitF32Array(os, "W_pass_" + suf,     td(ir.W_pass));
        EmitF32Array(os, "W_pass_gap_" + suf, td(ir.W_pass_gap));
        EmitF32Array(os, "b_pass_" + suf,     td(ir.b_pass));
      }
    }

    // Value / WDL Readout
    if (sp.val_head_mode == 1) {
      EmitF32Array(os, "W_wdl_" + suf, td(ir.W_wdl));
      EmitF32Array(os, "b_wdl_" + suf, td(ir.b_wdl));
    } else if (sp.val_head_mode == 2) {
      EmitF32Array(os, "W_vh_" + suf,  td(ir.W_vh));
      EmitF32Array(os, "b_vh_" + suf,  td(ir.b_vh));
      EmitF32Array(os, "W_wdl_" + suf, td(ir.W_wdl));
      EmitF32Array(os, "b_wdl_" + suf, td(ir.b_wdl));
    } else {
      EmitF32Array(os, "W_val_mean_" + suf, td(ir.W_val_mean));
      EmitF32Array(os, "W_val_std_" + suf,  td(ir.W_val_std));
      EmitF32Array(os, "W_val_gap_" + suf,  td(ir.W_val_gap));
      EmitF32Array(os, "b_val_" + suf,      td(ir.b_val));
      EmitF32Array(os, "W_mar_mean_" + suf, td(ir.W_mar_mean));
      EmitF32Array(os, "W_mar_std_" + suf,  td(ir.W_mar_std));
      EmitF32Array(os, "W_mar_gap_" + suf,  td(ir.W_mar_gap));
      EmitF32Array(os, "b_mar_" + suf,      td(ir.b_mar));
    }

    // Promo Readout
    if (n_promo > 0) {
      EmitF32Array(os, "W_promo_" + suf, td(ir.W_promo));
      EmitF32Array(os, "b_promo_" + suf, td(ir.b_promo));
      if (sp.promo_mode == 1) {
        EmitF32Array(os, "W_promo_from_" + suf, td(ir.W_promo_from));
        EmitF32Array(os, "W_promo_to_" + suf,   td(ir.W_promo_to));
      }
    }
  };

  emit_weights("f32", false);
  emit_weights("i8",  true);
  os << "}  // namespace weights\n\n";

  // ---------------------------------------------------------------------------
  // Emit Specialized AVX2 + FMA + AVX-VNNI Fused `mobius_s2` Microkernels
  // ---------------------------------------------------------------------------
  os << R"(namespace detail {

static inline __m256 fast_exp256_ps(__m256 x) noexcept {
  const __m256 lo = _mm256_set1_ps(-87.33654475f);
  const __m256 hi = _mm256_set1_ps(88.72283905f);
  const __m256 alive = _mm256_cmp_ps(x, lo, _CMP_GT_OQ);
  x = _mm256_max_ps(_mm256_min_ps(x, hi), lo);
  const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
  const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187e-6f);
  __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r  = _mm256_fnmadd_ps(fx, ln2_hi, x);
  r = _mm256_fnmadd_ps(fx, ln2_lo, r);
  __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(2.48015873e-5f), r, _mm256_set1_ps(1.98412698e-4f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.38888889e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.33333333e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.16666667e-2f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.66666667e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.00000000e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  __m256i emm0 = _mm256_cvttps_epi32(fx);
  emm0 = _mm256_slli_epi32(_mm256_add_epi32(emm0, _mm256_set1_epi32(127)), 23);
  return _mm256_and_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(emm0)), alive);
}

static inline __m256 fast_silu256_ps(__m256 x) noexcept {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 e   = fast_exp256_ps(_mm256_xor_ps(x, _mm256_set1_ps(-0.0f)));
  return _mm256_mul_ps(x, _mm256_div_ps(one, _mm256_add_ps(one, e)));
}

static inline float hsum256_ps(__m256 v) noexcept {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s  = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

static inline float hmax256_ps(__m256 v) noexcept {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 m  = _mm_max_ps(lo, hi);
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
  return _mm_cvtss_f32(m);
}
)";

  if (is_poincare) {
    os << R"(
// Exact 23-bit 1/sqrt(a) via _mm256_rsqrt_ps + 1 Newton-Raphson step (0 vsqrtps, 0 vdivps, < 1.5 ULP!)
static inline __m256 rsqrt_nr256_ps(__m256 a) noexcept {
  const __m256 y          = _mm256_rsqrt_ps(a);
  const __m256 half_a     = _mm256_mul_ps(_mm256_set1_ps(0.5f), a);
  const __m256 three_half = _mm256_set1_ps(1.5f);
  return _mm256_mul_ps(y, _mm256_fnmadd_ps(_mm256_mul_ps(half_a, y), y, three_half));
}

// Exact 23-bit 1/a via _mm256_rcp_ps + 1 Newton-Raphson step (0 vdivps, < 1.5 ULP for bounded a!)
static inline __m256 rcp_nr256_ps(__m256 a) noexcept {
  const __m256 y   = _mm256_rcp_ps(a);
  const __m256 two = _mm256_set1_ps(2.0f);
  return _mm256_mul_ps(y, _mm256_fnmadd_ps(a, y, two));
}

// 8-wide Branchless Zero-tanh Zero-sqrt Zero-div Exact 3D Poincare Ball B^3_{c_h} v2 Gyrovector Step:
//   v       = B * rsqrt(1 + (25/9)*c*||B||^2)           [sc(0) == 1.0f, c*||v||^2 < 0.36]
//   x_tilde = x / (1 + 0.15*c*||x||^2)                  [c*||x_tilde||^2 < 0.7091]
//   x_out   = ((1 + 2*c*xt.v + c*v^2)*xt + (1 - c*xt^2)*v) / (1 + 2*c*xt.v + (c*xt^2)*(c*v^2))
static inline void poincare_h3_avx2(__m256 x0, __m256 x1, __m256 x2,
                                    __m256 B0, __m256 B1, __m256 B2,
                                    __m256 vc,
                                    __m256& o0, __m256& o1, __m256& o2) noexcept {
  const __m256 one    = _mm256_set1_ps(1.0f);
  const __m256 two    = _mm256_set1_ps(2.0f);
  const __m256 inv_r2 = _mm256_set1_ps(25.0f / 9.0f);
  const __m256 damp_c = _mm256_mul_ps(_mm256_set1_ps(0.15f), vc);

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
)";
  } else {
    os << R"(
// 8-wide Exact Pure Hyperbolic SO^+(3,1) Mobius Boost on S^2 (ZERO Rot3, gam == 1.0f!)
//   4-term Taylor blend for b < 0.25f (< 4e-10 err) + exact (1 - exp(-b))/((1 + exp(-b))*b) (< 3e-7 err)!
static inline void s2_mobius_avx2(__m256 s0, __m256 s1, __m256 s2,
                                  __m256 B0, __m256 B1, __m256 B2,
                                  __m256& o0, __m256& o1, __m256& o2) noexcept {
  const __m256 one  = _mm256_set1_ps(1.0f);
  const __m256 two  = _mm256_set1_ps(2.0f);
  const __m256 qtr  = _mm256_set1_ps(0.25f);
  const __m256 half = _mm256_set1_ps(0.5f);

  const __m256 b2 = _mm256_fmadd_ps(B0, B0, _mm256_fmadd_ps(B1, B1, _mm256_mul_ps(B2, B2)));
  const __m256 b  = _mm256_sqrt_ps(b2);
  __m256 tay = _mm256_fmadd_ps(_mm256_set1_ps(-17.0f / 20160.0f), b2, _mm256_set1_ps(1.0f / 120.0f));
  tay = _mm256_fmadd_ps(tay, b2, _mm256_set1_ps(-1.0f / 12.0f));
  const __m256 sig_tay = _mm256_mul_ps(half, _mm256_fmadd_ps(tay, b2, one));
  const __m256 eb = fast_exp256_ps(_mm256_xor_ps(b, _mm256_set1_ps(-0.0f)));
  const __m256 b_safe = _mm256_max_ps(b, _mm256_set1_ps(1e-12f));
  const __m256 sig_exp = _mm256_div_ps(_mm256_sub_ps(one, eb), _mm256_mul_ps(_mm256_add_ps(one, eb), b_safe));
  const __m256 is_small = _mm256_cmp_ps(b, _mm256_set1_ps(0.25f), _CMP_LT_OQ);
  const __m256 sig = _mm256_blendv_ps(sig_exp, sig_tay, is_small);

  const __m256 px = _mm256_mul_ps(sig, B0);
  const __m256 py = _mm256_mul_ps(sig, B1);
  const __m256 pz = _mm256_mul_ps(sig, B2);
  const __m256 p2 = _mm256_fmadd_ps(px, px, _mm256_fmadd_ps(py, py, _mm256_mul_ps(pz, pz)));
  const __m256 p0 = _mm256_fmadd_ps(qtr, p2, one);
  const __m256 ps = _mm256_fmadd_ps(px, s0, _mm256_fmadd_ps(py, s1, _mm256_mul_ps(pz, s2)));
  const __m256 p02 = _mm256_mul_ps(p0, p0);
  const __m256 c1  = _mm256_sub_ps(p02, p2);
  const __m256 c2  = _mm256_mul_ps(two, _mm256_add_ps(ps, p0));
  const __m256 inv_den = _mm256_div_ps(one, _mm256_fmadd_ps(_mm256_mul_ps(two, p0), ps, _mm256_add_ps(p02, p2)));
  o0 = _mm256_mul_ps(_mm256_fmadd_ps(c1, s0, _mm256_mul_ps(c2, px)), inv_den);
  o1 = _mm256_mul_ps(_mm256_fmadd_ps(c1, s1, _mm256_mul_ps(c2, py)), inv_den);
  o2 = _mm256_mul_ps(_mm256_fmadd_ps(c1, s2, _mm256_mul_ps(c2, pz)), inv_den);
}
)";
  }

  os << R"(

// =============================================================================
// L1-Cache-Resident FP32 AVX2+FMA GEMM: Y[O, NPAD] = W_p6[O, I] @ X[I, NPAD]
//   MR=6 x NR=16 = 12 ymm accs, ZERO spills!
//   BIAS_MODE: 0=none, 1=+aux[o], 3=fast_silu256_ps(aux[o,n])*c (fused SwiGLU!)
// =============================================================================
template <int O, int I, int NPAD, bool ADD_ACCUM = false, int BIAS_MODE = 0>
static inline void gemm_fp32_cm(const float* __restrict__ W_p6,
                                const float* __restrict__ X,
                                float* __restrict__ Y,
                                const float* __restrict__ aux = nullptr) noexcept {
  constexpr int kKB = (I > 96) ? 64 : I;
  constexpr int kNFull16 = (NPAD / 16) * 16;
  constexpr bool kHasRem8 = (NPAD - kNFull16) >= 8;

  for (int k0 = 0; k0 < I; k0 += kKB) {
    const int k1 = (k0 + kKB < I) ? (k0 + kKB) : I;
    const bool first_k = (k0 == 0);
    const bool last_k  = (k1 == I);
    const bool do_accum = ADD_ACCUM || !first_k;

    int o = 0;
    for (; o + 6 <= O; o += 6) {
      const float* wp_base = W_p6 + o * I;
      for (int n0 = 0; n0 < kNFull16; n0 += 16) {
        __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
        if (do_accum) {
          c00 = _mm256_load_ps(Y + (o + 0) * NPAD + n0); c01 = _mm256_load_ps(Y + (o + 0) * NPAD + n0 + 8);
          c10 = _mm256_load_ps(Y + (o + 1) * NPAD + n0); c11 = _mm256_load_ps(Y + (o + 1) * NPAD + n0 + 8);
          c20 = _mm256_load_ps(Y + (o + 2) * NPAD + n0); c21 = _mm256_load_ps(Y + (o + 2) * NPAD + n0 + 8);
          c30 = _mm256_load_ps(Y + (o + 3) * NPAD + n0); c31 = _mm256_load_ps(Y + (o + 3) * NPAD + n0 + 8);
          c40 = _mm256_load_ps(Y + (o + 4) * NPAD + n0); c41 = _mm256_load_ps(Y + (o + 4) * NPAD + n0 + 8);
          c50 = _mm256_load_ps(Y + (o + 5) * NPAD + n0); c51 = _mm256_load_ps(Y + (o + 5) * NPAD + n0 + 8);
        } else {
          c00 = c01 = c10 = c11 = c20 = c21 = _mm256_setzero_ps();
          c30 = c31 = c40 = c41 = c50 = c51 = _mm256_setzero_ps();
        }
        const float* wp = wp_base + k0 * 6;
        for (int k = k0; k < k1; ++k, wp += 6) {
          const __m256 x0 = _mm256_load_ps(X + k * NPAD + n0);
          const __m256 x1 = _mm256_load_ps(X + k * NPAD + n0 + 8);
          __m256 w0 = _mm256_broadcast_ss(wp + 0); c00 = _mm256_fmadd_ps(w0, x0, c00); c01 = _mm256_fmadd_ps(w0, x1, c01);
          __m256 w1 = _mm256_broadcast_ss(wp + 1); c10 = _mm256_fmadd_ps(w1, x0, c10); c11 = _mm256_fmadd_ps(w1, x1, c11);
          __m256 w2 = _mm256_broadcast_ss(wp + 2); c20 = _mm256_fmadd_ps(w2, x0, c20); c21 = _mm256_fmadd_ps(w2, x1, c21);
          __m256 w3 = _mm256_broadcast_ss(wp + 3); c30 = _mm256_fmadd_ps(w3, x0, c30); c31 = _mm256_fmadd_ps(w3, x1, c31);
          __m256 w4 = _mm256_broadcast_ss(wp + 4); c40 = _mm256_fmadd_ps(w4, x0, c40); c41 = _mm256_fmadd_ps(w4, x1, c41);
          __m256 w5 = _mm256_broadcast_ss(wp + 5); c50 = _mm256_fmadd_ps(w5, x0, c50); c51 = _mm256_fmadd_ps(w5, x1, c51);
        }
        if (last_k) {
          if constexpr (BIAS_MODE == 1) {
            const __m256 b0 = _mm256_set1_ps(aux[o + 0]); c00 = _mm256_add_ps(c00, b0); c01 = _mm256_add_ps(c01, b0);
            const __m256 b1 = _mm256_set1_ps(aux[o + 1]); c10 = _mm256_add_ps(c10, b1); c11 = _mm256_add_ps(c11, b1);
            const __m256 b2 = _mm256_set1_ps(aux[o + 2]); c20 = _mm256_add_ps(c20, b2); c21 = _mm256_add_ps(c21, b2);
            const __m256 b3 = _mm256_set1_ps(aux[o + 3]); c30 = _mm256_add_ps(c30, b3); c31 = _mm256_add_ps(c31, b3);
            const __m256 b4 = _mm256_set1_ps(aux[o + 4]); c40 = _mm256_add_ps(c40, b4); c41 = _mm256_add_ps(c41, b4);
            const __m256 b5 = _mm256_set1_ps(aux[o + 5]); c50 = _mm256_add_ps(c50, b5); c51 = _mm256_add_ps(c51, b5);
          } else if constexpr (BIAS_MODE == 3) {
            c00 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 0) * NPAD + n0)),     c00);
            c01 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 0) * NPAD + n0 + 8)), c01);
            c10 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 1) * NPAD + n0)),     c10);
            c11 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 1) * NPAD + n0 + 8)), c11);
            c20 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 2) * NPAD + n0)),     c20);
            c21 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 2) * NPAD + n0 + 8)), c21);
            c30 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 3) * NPAD + n0)),     c30);
            c31 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 3) * NPAD + n0 + 8)), c31);
            c40 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 4) * NPAD + n0)),     c40);
            c41 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 4) * NPAD + n0 + 8)), c41);
            c50 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 5) * NPAD + n0)),     c50);
            c51 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 5) * NPAD + n0 + 8)), c51);
          }
        }
        _mm256_store_ps(Y + (o + 0) * NPAD + n0, c00); _mm256_store_ps(Y + (o + 0) * NPAD + n0 + 8, c01);
        _mm256_store_ps(Y + (o + 1) * NPAD + n0, c10); _mm256_store_ps(Y + (o + 1) * NPAD + n0 + 8, c11);
        _mm256_store_ps(Y + (o + 2) * NPAD + n0, c20); _mm256_store_ps(Y + (o + 2) * NPAD + n0 + 8, c21);
        _mm256_store_ps(Y + (o + 3) * NPAD + n0, c30); _mm256_store_ps(Y + (o + 3) * NPAD + n0 + 8, c31);
        _mm256_store_ps(Y + (o + 4) * NPAD + n0, c40); _mm256_store_ps(Y + (o + 4) * NPAD + n0 + 8, c41);
        _mm256_store_ps(Y + (o + 5) * NPAD + n0, c50); _mm256_store_ps(Y + (o + 5) * NPAD + n0 + 8, c51);
      }
      if constexpr (kHasRem8) {
        constexpr int n0 = kNFull16;
        __m256 c0, c1, c2, c3, c4, c5;
        if (do_accum) {
          c0 = _mm256_load_ps(Y + (o + 0) * NPAD + n0); c1 = _mm256_load_ps(Y + (o + 1) * NPAD + n0);
          c2 = _mm256_load_ps(Y + (o + 2) * NPAD + n0); c3 = _mm256_load_ps(Y + (o + 3) * NPAD + n0);
          c4 = _mm256_load_ps(Y + (o + 4) * NPAD + n0); c5 = _mm256_load_ps(Y + (o + 5) * NPAD + n0);
        } else {
          c0 = c1 = c2 = c3 = c4 = c5 = _mm256_setzero_ps();
        }
        const float* wp = wp_base + k0 * 6;
        for (int k = k0; k < k1; ++k, wp += 6) {
          const __m256 x0 = _mm256_load_ps(X + k * NPAD + n0);
          c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 0), x0, c0);
          c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 1), x0, c1);
          c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 2), x0, c2);
          c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 3), x0, c3);
          c4 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 4), x0, c4);
          c5 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 5), x0, c5);
        }
        if (last_k) {
          if constexpr (BIAS_MODE == 1) {
            c0 = _mm256_add_ps(c0, _mm256_set1_ps(aux[o + 0])); c1 = _mm256_add_ps(c1, _mm256_set1_ps(aux[o + 1]));
            c2 = _mm256_add_ps(c2, _mm256_set1_ps(aux[o + 2])); c3 = _mm256_add_ps(c3, _mm256_set1_ps(aux[o + 3]));
            c4 = _mm256_add_ps(c4, _mm256_set1_ps(aux[o + 4])); c5 = _mm256_add_ps(c5, _mm256_set1_ps(aux[o + 5]));
          } else if constexpr (BIAS_MODE == 3) {
            c0 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 0) * NPAD + n0)), c0);
            c1 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 1) * NPAD + n0)), c1);
            c2 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 2) * NPAD + n0)), c2);
            c3 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 3) * NPAD + n0)), c3);
            c4 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 4) * NPAD + n0)), c4);
            c5 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + 5) * NPAD + n0)), c5);
          }
        }
        _mm256_store_ps(Y + (o + 0) * NPAD + n0, c0); _mm256_store_ps(Y + (o + 1) * NPAD + n0, c1);
        _mm256_store_ps(Y + (o + 2) * NPAD + n0, c2); _mm256_store_ps(Y + (o + 3) * NPAD + n0, c3);
        _mm256_store_ps(Y + (o + 4) * NPAD + n0, c4); _mm256_store_ps(Y + (o + 5) * NPAD + n0, c5);
      }
    }
    constexpr int kRemO = O % 6;
    if constexpr (kRemO > 0) {
      const float* wp_base = W_p6 + o * I;
      for (int n0 = 0; n0 < NPAD; n0 += 8) {
        __m256 cr[kRemO];
        for (int r = 0; r < kRemO; ++r) {
          cr[r] = do_accum ? _mm256_load_ps(Y + (o + r) * NPAD + n0) : _mm256_setzero_ps();
        }
        const float* wp = wp_base + k0 * kRemO;
        for (int k = k0; k < k1; ++k, wp += kRemO) {
          const __m256 x0 = _mm256_load_ps(X + k * NPAD + n0);
          for (int r = 0; r < kRemO; ++r) cr[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + r), x0, cr[r]);
        }
        for (int r = 0; r < kRemO; ++r) {
          if (last_k) {
            if constexpr (BIAS_MODE == 1) cr[r] = _mm256_add_ps(cr[r], _mm256_set1_ps(aux[o + r]));
            else if constexpr (BIAS_MODE == 3) cr[r] = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + (o + r) * NPAD + n0)), cr[r]);
          }
          _mm256_store_ps(Y + (o + r) * NPAD + n0, cr[r]);
        }
      }
    }
  }
  if constexpr (BIAS_MODE == 0) (void)aux;
}
)";
  os << R"(
// =============================================================================
// AVX-VNNI (_mm256_dpbusd_epi32) Centered 3-Byte W8A24 & Ultra-Fast W8A8 GEMMs
//   EPILOGUE_MODE: 0=none, 3=fast_silu256_ps(aux[m, ob]) * f (fused SwiGLU!)
// =============================================================================
template <int N_SQ, int O_PAD16, int K4, int EPILOGUE_MODE = 0>
static inline void gemm_vnni_w8a24(const uint32_t* __restrict__ A_b2,
                                   const uint32_t* __restrict__ A_b1,
                                   const uint32_t* __restrict__ A_b0,
                                   const float* __restrict__ sx,
                                   const int8_t* __restrict__ B_vnni,
                                   const int32_t* __restrict__ neg128_cs,
                                   const float* __restrict__ w_sc,
                                   float* __restrict__ Y,
                                   const float* __restrict__ aux = nullptr) noexcept {
  const __m256 c65536 = _mm256_set1_ps(65536.0f);
  const __m256 c256   = _mm256_set1_ps(256.0f);
  constexpr int kMFull2 = (N_SQ / 2) * 2;
  for (int m = 0; m < kMFull2; m += 2) {
    const uint32_t* a2_0 = A_b2 + (m + 0) * K4; const uint32_t* a1_0 = A_b1 + (m + 0) * K4; const uint32_t* a0_0 = A_b0 + (m + 0) * K4;
    const uint32_t* a2_1 = A_b2 + (m + 1) * K4; const uint32_t* a1_1 = A_b1 + (m + 1) * K4; const uint32_t* a0_1 = A_b0 + (m + 1) * K4;
    const __m256 sx0 = _mm256_set1_ps(sx[m + 0]);
    const __m256 sx1 = _mm256_set1_ps(sx[m + 1]);
    float* y0 = Y + (m + 0) * O_PAD16;
    float* y1 = Y + (m + 1) * O_PAD16;
    for (int ob = 0; ob < O_PAD16; ob += 16) {
      const __m256i cs0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob));
      const __m256i cs1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob + 8));
      __m256i r2_00 = cs0, r2_01 = cs1, r1_00 = cs0, r1_01 = cs1, r0_00 = cs0, r0_01 = cs1;
      __m256i r2_10 = cs0, r2_11 = cs1, r1_10 = cs0, r1_11 = cs1, r0_10 = cs0, r0_11 = cs1;
      const __m256i* bp = reinterpret_cast<const __m256i*>(B_vnni + ob * K4 * 4);
      for (int k = 0; k < K4; ++k, bp += 2) {
        const __m256i b0 = _mm256_load_si256(bp);
        const __m256i b1 = _mm256_load_si256(bp + 1);
        __m256i u;
        u = _mm256_set1_epi32(int32_t(a2_0[k])); r2_00 = _mm256_dpbusd_epi32(r2_00, u, b0); r2_01 = _mm256_dpbusd_epi32(r2_01, u, b1);
        u = _mm256_set1_epi32(int32_t(a1_0[k])); r1_00 = _mm256_dpbusd_epi32(r1_00, u, b0); r1_01 = _mm256_dpbusd_epi32(r1_01, u, b1);
        u = _mm256_set1_epi32(int32_t(a0_0[k])); r0_00 = _mm256_dpbusd_epi32(r0_00, u, b0); r0_01 = _mm256_dpbusd_epi32(r0_01, u, b1);
        u = _mm256_set1_epi32(int32_t(a2_1[k])); r2_10 = _mm256_dpbusd_epi32(r2_10, u, b0); r2_11 = _mm256_dpbusd_epi32(r2_11, u, b1);
        u = _mm256_set1_epi32(int32_t(a1_1[k])); r1_10 = _mm256_dpbusd_epi32(r1_10, u, b0); r1_11 = _mm256_dpbusd_epi32(r1_11, u, b1);
        u = _mm256_set1_epi32(int32_t(a0_1[k])); r0_10 = _mm256_dpbusd_epi32(r0_10, u, b0); r0_11 = _mm256_dpbusd_epi32(r0_11, u, b1);
      }
      const __m256 ws0 = _mm256_load_ps(w_sc + ob);
      const __m256 ws1 = _mm256_load_ps(w_sc + ob + 8);
      auto finish = [&](__m256i v2, __m256i v1, __m256i v0, __m256 sxv, __m256 wsv, int r_idx, int col_off) -> __m256 {
        __m256 f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v2), c65536,
                   _mm256_fmadd_ps(_mm256_cvtepi32_ps(v1), c256, _mm256_cvtepi32_ps(v0)));
        f = _mm256_mul_ps(f, _mm256_mul_ps(sxv, wsv));
        if constexpr (EPILOGUE_MODE == 3) {
          f = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + r_idx * O_PAD16 + col_off)), f);
        } else {
          (void)r_idx; (void)col_off;
        }
        return f;
      };
      _mm256_store_ps(y0 + ob,     finish(r2_00, r1_00, r0_00, sx0, ws0, m + 0, ob));
      _mm256_store_ps(y0 + ob + 8, finish(r2_01, r1_01, r0_01, sx0, ws1, m + 0, ob + 8));
      _mm256_store_ps(y1 + ob,     finish(r2_10, r1_10, r0_10, sx1, ws0, m + 1, ob));
      _mm256_store_ps(y1 + ob + 8, finish(r2_11, r1_11, r0_11, sx1, ws1, m + 1, ob + 8));
    }
  }
  if constexpr (kMFull2 < N_SQ) {
    constexpr int m = kMFull2;
    const uint32_t* a2_0 = A_b2 + m * K4; const uint32_t* a1_0 = A_b1 + m * K4; const uint32_t* a0_0 = A_b0 + m * K4;
    const __m256 sx0 = _mm256_set1_ps(sx[m]);
    float* y0 = Y + m * O_PAD16;
    for (int ob = 0; ob < O_PAD16; ob += 16) {
      const __m256i cs0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob));
      const __m256i cs1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob + 8));
      __m256i r2_0 = cs0, r2_1 = cs1, r1_0 = cs0, r1_1 = cs1, r0_0 = cs0, r0_1 = cs1;
      const __m256i* bp = reinterpret_cast<const __m256i*>(B_vnni + ob * K4 * 4);
      for (int k = 0; k < K4; ++k, bp += 2) {
        const __m256i b0 = _mm256_load_si256(bp);
        const __m256i b1 = _mm256_load_si256(bp + 1);
        __m256i u;
        u = _mm256_set1_epi32(int32_t(a2_0[k])); r2_0 = _mm256_dpbusd_epi32(r2_0, u, b0); r2_1 = _mm256_dpbusd_epi32(r2_1, u, b1);
        u = _mm256_set1_epi32(int32_t(a1_0[k])); r1_0 = _mm256_dpbusd_epi32(r1_0, u, b0); r1_1 = _mm256_dpbusd_epi32(r1_1, u, b1);
        u = _mm256_set1_epi32(int32_t(a0_0[k])); r0_0 = _mm256_dpbusd_epi32(r0_0, u, b0); r0_1 = _mm256_dpbusd_epi32(r0_1, u, b1);
      }
      __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(r2_0), c65536,
                  _mm256_fmadd_ps(_mm256_cvtepi32_ps(r1_0), c256, _mm256_cvtepi32_ps(r0_0)));
      __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(r2_1), c65536,
                  _mm256_fmadd_ps(_mm256_cvtepi32_ps(r1_1), c256, _mm256_cvtepi32_ps(r0_1)));
      f0 = _mm256_mul_ps(f0, _mm256_mul_ps(sx0, _mm256_load_ps(w_sc + ob)));
      f1 = _mm256_mul_ps(f1, _mm256_mul_ps(sx0, _mm256_load_ps(w_sc + ob + 8)));
      if constexpr (EPILOGUE_MODE == 3) {
        f0 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + m * O_PAD16 + ob)), f0);
        f1 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + m * O_PAD16 + ob + 8)), f1);
      }
      _mm256_store_ps(y0 + ob, f0);
      _mm256_store_ps(y0 + ob + 8, f1);
    }
  }
  if constexpr (EPILOGUE_MODE == 0) (void)aux;
}

template <int N_SQ, int O_PAD16, int K4, int EPILOGUE_MODE = 0>
static inline void gemm_vnni_w8a8(const uint32_t* __restrict__ A_u8,
                                  const float* __restrict__ sx,
                                  const int8_t* __restrict__ B_vnni,
                                  const int32_t* __restrict__ neg128_cs,
                                  const float* __restrict__ w_sc,
                                  float* __restrict__ Y,
                                  const float* __restrict__ aux = nullptr) noexcept {
  constexpr int kMFull6 = (N_SQ / 6) * 6;
  for (int m = 0; m < kMFull6; m += 6) {
    const uint32_t* a0 = A_u8 + (m + 0) * K4; const uint32_t* a1 = A_u8 + (m + 1) * K4;
    const uint32_t* a2 = A_u8 + (m + 2) * K4; const uint32_t* a3 = A_u8 + (m + 3) * K4;
    const uint32_t* a4 = A_u8 + (m + 4) * K4; const uint32_t* a5 = A_u8 + (m + 5) * K4;
    for (int ob = 0; ob < O_PAD16; ob += 16) {
      const __m256i cs0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob));
      const __m256i cs1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob + 8));
      __m256i c00 = cs0, c01 = cs1, c10 = cs0, c11 = cs1, c20 = cs0, c21 = cs1;
      __m256i c30 = cs0, c31 = cs1, c40 = cs0, c41 = cs1, c50 = cs0, c51 = cs1;
      const __m256i* bp = reinterpret_cast<const __m256i*>(B_vnni + ob * K4 * 4);
      for (int k = 0; k < K4; ++k, bp += 2) {
        const __m256i b0 = _mm256_load_si256(bp);
        const __m256i b1 = _mm256_load_si256(bp + 1);
        __m256i u;
        u = _mm256_set1_epi32(int32_t(a0[k])); c00 = _mm256_dpbusd_epi32(c00, u, b0); c01 = _mm256_dpbusd_epi32(c01, u, b1);
        u = _mm256_set1_epi32(int32_t(a1[k])); c10 = _mm256_dpbusd_epi32(c10, u, b0); c11 = _mm256_dpbusd_epi32(c11, u, b1);
        u = _mm256_set1_epi32(int32_t(a2[k])); c20 = _mm256_dpbusd_epi32(c20, u, b0); c21 = _mm256_dpbusd_epi32(c21, u, b1);
        u = _mm256_set1_epi32(int32_t(a3[k])); c30 = _mm256_dpbusd_epi32(c30, u, b0); c31 = _mm256_dpbusd_epi32(c31, u, b1);
        u = _mm256_set1_epi32(int32_t(a4[k])); c40 = _mm256_dpbusd_epi32(c40, u, b0); c41 = _mm256_dpbusd_epi32(c41, u, b1);
        u = _mm256_set1_epi32(int32_t(a5[k])); c50 = _mm256_dpbusd_epi32(c50, u, b0); c51 = _mm256_dpbusd_epi32(c51, u, b1);
      }
      const __m256 ws0 = _mm256_load_ps(w_sc + ob);
      const __m256 ws1 = _mm256_load_ps(w_sc + ob + 8);
      auto store_pair = [&](__m256i v0, __m256i v1, int r_idx) {
        const __m256 sxv = _mm256_set1_ps(sx[r_idx]);
        __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(v0), _mm256_mul_ps(sxv, ws0));
        __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(v1), _mm256_mul_ps(sxv, ws1));
        if constexpr (EPILOGUE_MODE == 3) {
          f0 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + r_idx * O_PAD16 + ob)), f0);
          f1 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + r_idx * O_PAD16 + ob + 8)), f1);
        }
        _mm256_store_ps(Y + r_idx * O_PAD16 + ob, f0);
        _mm256_store_ps(Y + r_idx * O_PAD16 + ob + 8, f1);
      };
      store_pair(c00, c01, m + 0); store_pair(c10, c11, m + 1); store_pair(c20, c21, m + 2);
      store_pair(c30, c31, m + 3); store_pair(c40, c41, m + 4); store_pair(c50, c51, m + 5);
    }
  }
  if constexpr (kMFull6 < N_SQ) {
    for (int m = kMFull6; m < N_SQ; ++m) {
      const uint32_t* a0 = A_u8 + m * K4;
      const __m256 sxv = _mm256_set1_ps(sx[m]);
      for (int ob = 0; ob < O_PAD16; ob += 16) {
        __m256i c00 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob));
        __m256i c01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob + 8));
        const __m256i* bp = reinterpret_cast<const __m256i*>(B_vnni + ob * K4 * 4);
        for (int k = 0; k < K4; ++k, bp += 2) {
          const __m256i u = _mm256_set1_epi32(int32_t(a0[k]));
          c00 = _mm256_dpbusd_epi32(c00, u, _mm256_load_si256(bp));
          c01 = _mm256_dpbusd_epi32(c01, u, _mm256_load_si256(bp + 1));
        }
        __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(c00), _mm256_mul_ps(sxv, _mm256_load_ps(w_sc + ob)));
        __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(c01), _mm256_mul_ps(sxv, _mm256_load_ps(w_sc + ob + 8)));
        if constexpr (EPILOGUE_MODE == 3) {
          f0 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + m * O_PAD16 + ob)), f0);
          f1 = _mm256_mul_ps(fast_silu256_ps(_mm256_load_ps(aux + m * O_PAD16 + ob + 8)), f1);
        }
        _mm256_store_ps(Y + m * O_PAD16 + ob, f0);
        _mm256_store_ps(Y + m * O_PAD16 + ob + 8, f1);
      }
    }
  }
  if constexpr (EPILOGUE_MODE == 0) (void)aux;
}
)";
  os << R"(
template <bool W8A24, int N_SQ, int STRIDE_IN, int C_DIM, int K4_DIM, bool APPLY_GAIN>
static inline void quantize_cm_to_vnni_n(const float* __restrict__ X_cm,
                                         const float* __restrict__ gain,
                                         uint32_t* __restrict__ out_b2,
                                         uint32_t* __restrict__ out_b1,
                                         uint32_t* __restrict__ out_b0,
                                         float* __restrict__ out_sx) noexcept {
  if constexpr (!APPLY_GAIN) (void)gain;
  for (int sq = 0; sq < N_SQ; ++sq) {
    float amax = 0.0f;
    for (int d = 0; d < C_DIM; ++d) {
      const float v = APPLY_GAIN ? (X_cm[d * STRIDE_IN + sq] * gain[d]) : X_cm[d * STRIDE_IN + sq];
      amax = std::max(amax, std::fabs(v));
    }
    if constexpr (W8A24) {
      if (amax <= 1e-12f) {
        out_sx[sq] = 0.0f;
        std::memset(out_b2 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
        std::memset(out_b1 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
        std::memset(out_b0 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
        continue;
      }
      constexpr float kMaxQ = 8355711.0f;
      constexpr int32_t kOff = 8421504;
      out_sx[sq] = amax * (1.0f / kMaxQ);
      const float inv = kMaxQ / amax;
      uint8_t* pb2 = reinterpret_cast<uint8_t*>(out_b2 + sq * K4_DIM);
      uint8_t* pb1 = reinterpret_cast<uint8_t*>(out_b1 + sq * K4_DIM);
      uint8_t* pb0 = reinterpret_cast<uint8_t*>(out_b0 + sq * K4_DIM);
      for (int d = 0; d < C_DIM; ++d) {
        const float v = APPLY_GAIN ? (X_cm[d * STRIDE_IN + sq] * gain[d]) : X_cm[d * STRIDE_IN + sq];
        const int32_t u = int32_t(std::lrintf(std::clamp(v * inv, -kMaxQ, kMaxQ))) + kOff;
        pb2[d] = uint8_t(u >> 16);
        pb1[d] = uint8_t((u >> 8) & 0xFF);
        pb0[d] = uint8_t(u & 0xFF);
      }
      for (int d = C_DIM; d < K4_DIM * 4; ++d) { pb2[d] = 128; pb1[d] = 128; pb0[d] = 128; }
    } else {
      (void)out_b1; (void)out_b0;
      if (amax <= 1e-12f) {
        out_sx[sq] = 0.0f;
        std::memset(out_b2 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
        continue;
      }
      out_sx[sq] = amax * (1.0f / 127.0f);
      const float inv = 127.0f / amax;
      uint8_t* p = reinterpret_cast<uint8_t*>(out_b2 + sq * K4_DIM);
      for (int d = 0; d < C_DIM; ++d) {
        const float v = APPLY_GAIN ? (X_cm[d * STRIDE_IN + sq] * gain[d]) : X_cm[d * STRIDE_IN + sq];
        p[d] = uint8_t(int(std::lrintf(std::clamp(v * inv, -127.0f, 127.0f))) + 128);
      }
      for (int d = C_DIM; d < K4_DIM * 4; ++d) p[d] = 128;
    }
  }
}

template <bool W8A24, int C_DIM, int K4_DIM, bool APPLY_GAIN>
static inline void quantize_cm_to_vnni(const float* __restrict__ X_cm,
                                       const float* __restrict__ gain,
                                       uint32_t* __restrict__ out_b2,
                                       uint32_t* __restrict__ out_b1,
                                       uint32_t* __restrict__ out_b0,
                                       float* __restrict__ out_sx) noexcept {
  quantize_cm_to_vnni_n<W8A24, kN, kNPad, C_DIM, K4_DIM, APPLY_GAIN>(X_cm, gain, out_b2, out_b1, out_b0, out_sx);
}

template <bool W8A24, int C_DIM, int STRIDE_PAD16, int K4_DIM>
static inline void quantize_rm_to_vnni(const float* __restrict__ act_rm,
                                       uint32_t* __restrict__ out_b2,
                                       uint32_t* __restrict__ out_b1,
                                       uint32_t* __restrict__ out_b0,
                                       float* __restrict__ out_sx) noexcept {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  for (int sq = 0; sq < kN; ++sq) {
    const float* row = act_rm + sq * STRIDE_PAD16;
    __m256 vm = _mm256_setzero_ps();
    int j = 0;
    for (; j + 8 <= C_DIM; j += 8) vm = _mm256_max_ps(vm, _mm256_and_ps(_mm256_load_ps(row + j), abs_mask));
    float amax = hmax256_ps(vm);
    for (; j < C_DIM; ++j) amax = std::max(amax, std::fabs(row[j]));
    if constexpr (W8A24) {
      if (amax <= 1e-12f) {
        out_sx[sq] = 0.0f;
        std::memset(out_b2 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
        std::memset(out_b1 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
        std::memset(out_b0 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
        continue;
      }
      constexpr float kMaxQ = 8355711.0f;
      constexpr int32_t kOff = 8421504;
      out_sx[sq] = amax * (1.0f / kMaxQ);
      const float inv = kMaxQ / amax;
      const __m256 vinv = _mm256_set1_ps(inv), vhi = _mm256_set1_ps(kMaxQ), vlo = _mm256_set1_ps(-kMaxQ);
      const __m256i voff = _mm256_set1_epi32(kOff);
      uint8_t* pb2 = reinterpret_cast<uint8_t*>(out_b2 + sq * K4_DIM);
      uint8_t* pb1 = reinterpret_cast<uint8_t*>(out_b1 + sq * K4_DIM);
      uint8_t* pb0 = reinterpret_cast<uint8_t*>(out_b0 + sq * K4_DIM);
      int k = 0;
      for (; k + 8 <= C_DIM; k += 8) {
        const __m256 vf = _mm256_max_ps(vlo, _mm256_min_ps(vhi, _mm256_mul_ps(_mm256_load_ps(row + k), vinv)));
        const __m256i vi = _mm256_add_epi32(_mm256_cvtps_epi32(vf), voff);
        alignas(32) int32_t tmp[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), vi);
        for (int t = 0; t < 8; ++t) {
          const int32_t u = tmp[t];
          pb2[k + t] = uint8_t(u >> 16);
          pb1[k + t] = uint8_t((u >> 8) & 0xFF);
          pb0[k + t] = uint8_t(u & 0xFF);
        }
      }
      for (; k < C_DIM; ++k) {
        const int32_t u = int32_t(std::lrintf(std::clamp(row[k] * inv, -kMaxQ, kMaxQ))) + kOff;
        pb2[k] = uint8_t(u >> 16); pb1[k] = uint8_t((u >> 8) & 0xFF); pb0[k] = uint8_t(u & 0xFF);
      }
      for (int t = C_DIM; t < K4_DIM * 4; ++t) { pb2[t] = 128; pb1[t] = 128; pb0[t] = 128; }
    } else {
      (void)out_b1; (void)out_b0;
      if (amax <= 1e-12f) {
        out_sx[sq] = 0.0f;
        std::memset(out_b2 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
        continue;
      }
      out_sx[sq] = amax * (1.0f / 127.0f);
      const float inv = 127.0f / amax;
      const __m256 vinv = _mm256_set1_ps(inv), v127 = _mm256_set1_ps(127.0f), vn127 = _mm256_set1_ps(-127.0f);
      const __m256i voff = _mm256_set1_epi32(128);
      uint8_t* p = reinterpret_cast<uint8_t*>(out_b2 + sq * K4_DIM);
      int k = 0;
      for (; k + 8 <= C_DIM; k += 8) {
        const __m256 vf = _mm256_max_ps(vn127, _mm256_min_ps(v127, _mm256_mul_ps(_mm256_load_ps(row + k), vinv)));
        const __m256i vi = _mm256_add_epi32(_mm256_cvtps_epi32(vf), voff);
        alignas(32) int32_t tmp[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), vi);
        for (int t = 0; t < 8; ++t) p[k + t] = uint8_t(tmp[t]);
      }
      for (; k < C_DIM; ++k) p[k] = uint8_t(int(std::lrintf(std::clamp(row[k] * inv, -127.0f, 127.0f))) + 128);
      for (int t = C_DIM; t < K4_DIM * 4; ++t) p[t] = 128;
    }
  }
}

// =============================================================================
// Zero-Branch L1-Tile AVX2 5x5 Depthwise Conv (`g_a` pre-folded into `W_dw5_eff`!)
// =============================================================================
static inline void dw5_conv_cm(const float* __restrict__ S_in,
                               const float* __restrict__ W_dw5_eff,
                               float* __restrict__ out_loc) noexcept {
  constexpr int kPadStride = ((kC + 4 + 7) / 8) * 8;
  alignas(32) float pad[(kR + 4) * kPadStride];
  for (int d = 0; d < kD; ++d) {
    std::memset(pad, 0, sizeof(pad));
    const float* src_d = S_in + d * kNPad;
    for (int r = 0; r < kR; ++r) {
      std::memcpy(pad + (r + 2) * kPadStride + 2, src_d + r * kC, size_t(kC) * sizeof(float));
    }
    const float* w = W_dw5_eff + d * 25;
    float* dst_d = out_loc + d * kNPad;
    for (int r = 0; r < kR; ++r) {
      float* dst_r = dst_d + r * kC;
      int c = 0;
      for (; c + 8 <= kC; c += 8) {
        __m256 acc = _mm256_setzero_ps();
        for (int ky = 0; ky < 5; ++ky) {
          const float* prow = pad + (r + ky) * kPadStride + c;
          const float* wk = w + ky * 5;
          acc = _mm256_fmadd_ps(_mm256_set1_ps(wk[0]), _mm256_loadu_ps(prow + 0), acc);
          acc = _mm256_fmadd_ps(_mm256_set1_ps(wk[1]), _mm256_loadu_ps(prow + 1), acc);
          acc = _mm256_fmadd_ps(_mm256_set1_ps(wk[2]), _mm256_loadu_ps(prow + 2), acc);
          acc = _mm256_fmadd_ps(_mm256_set1_ps(wk[3]), _mm256_loadu_ps(prow + 3), acc);
          acc = _mm256_fmadd_ps(_mm256_set1_ps(wk[4]), _mm256_loadu_ps(prow + 4), acc);
        }
        _mm256_storeu_ps(dst_r + c, acc);
      }
      if constexpr ((kC % 8) != 0) {
        for (; c < kC; ++c) {
          float acc = 0.0f;
          for (int ky = 0; ky < 5; ++ky) {
            const float* prow = pad + (r + ky) * kPadStride + c;
            const float* wk = w + ky * 5;
            acc = std::fmaf(wk[0], prow[0], acc);
            acc = std::fmaf(wk[1], prow[1], acc);
            acc = std::fmaf(wk[2], prow[2], acc);
            acc = std::fmaf(wk[3], prow[3], acc);
            acc = std::fmaf(wk[4], prow[4], acc);
          }
          dst_r[c] = acc;
        }
      }
    }
    for (int sq = kN; sq < kNPad; ++sq) dst_d[sq] = 0.0f;
  }
}
)";

  if (sp.use_loxo_rel) {
    os << R"(
// Zero-logf / Zero-expf(-phi) 2D Loxo-Rel Dense Tables:
//   Exact identity: K_arg = 0.5*(1+e2)*(1 + u_j*t) = 0.5*(1+e2)*den
//   => exp(M_s + cbias + log(den) - m) == den * exp((M_s + cbias) - m)!
//   cbias = -delta*d + log(0.5*(1+e2)) (0 at d==0, -1e30f for padding j>=kN)
struct alignas(64) LoxoDenseTables {
  alignas(64) float t[kHAttn * kN * kNPad];
  alignas(64) float s[kHAttn * kN * kNPad];
  alignas(64) float cbias[kHAttn * kN * kNPad];
};

static inline LoxoDenseTables BuildLoxoTables(const float* raw_a, const float* raw_b) noexcept {
  LoxoDenseTables tab{};
  auto spf = [](float x) noexcept { return (x > 20.0f) ? x : std::log1p(std::exp(x)); };
  for (int h = 0; h < kHAttn; ++h) {
    const float eta   = spf(raw_a[h]);
    const float delta = spf(raw_b[h]);
    for (int i = 0; i < kN; ++i) {
      const int ri = i / kC, ci = i % kC;
      const int row_base = (h * kN + i) * kNPad;
      for (int j = 0; j < kN; ++j) {
        const int rj = j / kC, cj = j % kC;
        const int dr = ri - rj, dc = ci - cj;
        if (dr == 0 && dc == 0) {
          tab.t[row_base + j]     = 0.0f;
          tab.s[row_base + j]     = 1.0f;
          tab.cbias[row_base + j] = 0.0f;
        } else {
          const float d = (kSymMode == 1)
              ? std::sqrt(float(dr * dr + dc * dc + dr * dc))
              : std::sqrt(float(dr * dr + dc * dc));
          const float phi = std::min(eta * d, 8.0f);
          const float e1  = std::exp(-phi);
          const float e2  = e1 * e1;
          const float inv = 1.0f / (1.0f + e2);
          tab.t[row_base + j]     = (1.0f - e2) * inv;
          tab.s[row_base + j]     = (2.0f * e1) * inv;
          tab.cbias[row_base + j] = -delta * d + std::log(0.5f * (1.0f + e2));
        }
      }
      for (int j = kN; j < kNPad; ++j) {
        tab.t[row_base + j]     = 0.0f;
        tab.s[row_base + j]     = 1.0f;
        tab.cbias[row_base + j] = -1e30f;
      }
    }
  }
  return tab;
}

template <bool USE_INT8>
static inline const LoxoDenseTables& GetLoxoTables() noexcept {
  static const LoxoDenseTables tab = BuildLoxoTables(
      USE_INT8 ? weights::loxo_a_i8 : weights::loxo_a_f32,
      USE_INT8 ? weights::loxo_b_i8 : weights::loxo_b_f32);
  return tab;
}

// Zero-logf / Zero-expf(-phi) / Zero-branch AVX2 2D Loxo-Rel Bottleneck Multi-Head Attention!
template <bool USE_INT8>
static inline void mha_loxo_cm(const float* __restrict__ Q,
                               const float* __restrict__ K,
                               const float* __restrict__ V,
                               float* __restrict__ O_raw) noexcept {
  const LoxoDenseTables& tab = GetLoxoTables<USE_INT8>();
  const float inv_sdh = 1.0f / std::sqrt(float(kHeadDim));
  const __m256 v_inv_sdh = _mm256_set1_ps(inv_sdh);
  const __m256 one  = _mm256_set1_ps(1.0f);
  const __m256 eps  = _mm256_set1_ps(1e-12f);
  const __m256 u_hi = _mm256_set1_ps(0.999999f);
  const __m256 u_lo = _mm256_set1_ps(-0.999999f);

  alignas(32) float Nj[kNPad], uj[kNPad], sc_buf[kNPad], den_buf[kNPad];

  for (int h = 0; h < kHAttn; ++h) {
    const float* Qh = Q + (h * kHeadDim) * kNPad;
    const float* Kh = K + (h * kHeadDim) * kNPad;
    const float* Vh = V + (h * kHeadDim) * kNPad;
    float* Oh       = O_raw + (h * kHeadDim) * kNPad;

    for (int j = 0; j < kNPad; j += 8) {
      __m256 n2 = eps;
      for (int c = 0; c < kHeadDim; ++c) {
        const __m256 kc = _mm256_load_ps(Kh + c * kNPad + j);
        n2 = _mm256_fmadd_ps(kc, kc, n2);
      }
      const __m256 nj = _mm256_sqrt_ps(n2);
      const __m256 k0 = _mm256_load_ps(Kh + j);
      const __m256 u  = _mm256_max_ps(u_lo, _mm256_min_ps(u_hi, _mm256_div_ps(k0, nj)));
      _mm256_store_ps(Nj + j, nj);
      _mm256_store_ps(uj + j, u);
    }
    for (int j = kN; j < kNPad; ++j) { Nj[j] = 1.0f; uj[j] = 0.0f; }

    for (int i = 0; i < kN; ++i) {
      __m256 qv[kHeadDim];
      for (int c = 0; c < kHeadDim; ++c) qv[c] = _mm256_set1_ps(Qh[c * kNPad + i]);
      const int row_base = (h * kN + i) * kNPad;
      const float* pt   = tab.t     + row_base;
      const float* ps   = tab.s     + row_base;
      const float* pcb  = tab.cbias + row_base;

      __m256 vmax = _mm256_set1_ps(-1e30f);
      for (int j = 0; j < kNPad; j += 8) {
        __m256 sprp = _mm256_setzero_ps();
        for (int c = 1; c < kHeadDim; ++c) {
          sprp = _mm256_fmadd_ps(qv[c], _mm256_load_ps(Kh + c * kNPad + j), sprp);
        }
        const __m256 tv  = _mm256_load_ps(pt + j);
        const __m256 sv  = _mm256_load_ps(ps + j);
        const __m256 cbv = _mm256_load_ps(pcb + j);
        const __m256 uv  = _mm256_load_ps(uj + j);
        const __m256 njv = _mm256_load_ps(Nj + j);
        const __m256 den = _mm256_fmadd_ps(uv, tv, one);
        const __m256 m_num = _mm256_fmadd_ps(_mm256_add_ps(uv, tv), _mm256_mul_ps(njv, qv[0]),
                                             _mm256_mul_ps(sv, sprp));
        const __m256 sc = _mm256_fmadd_ps(_mm256_div_ps(m_num, den), v_inv_sdh, cbv);
        _mm256_store_ps(den_buf + j, den);
        _mm256_store_ps(sc_buf + j, sc);
        vmax = _mm256_max_ps(vmax, sc);
      }

      const __m256 vmx = _mm256_set1_ps(hmax256_ps(vmax));
      __m256 vz = _mm256_setzero_ps();
      __m256 vo[kHeadDim];
      for (int c = 0; c < kHeadDim; ++c) vo[c] = _mm256_setzero_ps();
      for (int j = 0; j < kNPad; j += 8) {
        const __m256 w = _mm256_mul_ps(_mm256_load_ps(den_buf + j),
                                       fast_exp256_ps(_mm256_sub_ps(_mm256_load_ps(sc_buf + j), vmx)));
        vz = _mm256_add_ps(vz, w);
        for (int c = 0; c < kHeadDim; ++c) {
          vo[c] = _mm256_fmadd_ps(w, _mm256_load_ps(Vh + c * kNPad + j), vo[c]);
        }
      }
      const float inv_z = 1.0f / hsum256_ps(vz);
      for (int c = 0; c < kHeadDim; ++c) Oh[c * kNPad + i] = hsum256_ps(vo[c]) * inv_z;
    }
    for (int c = 0; c < kHeadDim; ++c) {
      for (int sq = kN; sq < kNPad; ++sq) Oh[c * kNPad + sq] = 0.0f;
    }
  }
}
)";
  } else {
    os << R"(
static inline int rel_bin_local(int ri, int ci, int rj, int cj) noexcept {
  const int dr = ri - rj, dc = ci - cj;
  if constexpr (kSymMode == 0) {
    const int adr = (dr < 0) ? -dr : dr, adc = (dc < 0) ? -dc : dc;
    const int a = (adr < adc) ? adr : adc, b = (adr < adc) ? adc : adr;
    return ((a * (2 * kR - 1 - a)) >> 1) + b;
  } else if constexpr (kSymMode == 1) {
    int sdr = dr, sdc = dc;
    if (sdr < 0 || (sdr == 0 && sdc < 0)) { sdr = -sdr; sdc = -sdc; }
    if (sdr == 0) return sdc;
    return kC + (sdr - 1) * (2 * kC - 1) + (sdc + kC - 1);
  } else {
    const int adc = (dc < 0) ? -dc : dc;
    return (dr + (kR - 1)) * kC + adc;
  }
}

struct alignas(64) ErelDenseTable {
  alignas(64) float data[kHAttn * kN * kNPad];
};

static inline ErelDenseTable BuildErelDense(const float* E_rel) noexcept {
  ErelDenseTable tab{};
  for (int h = 0; h < kHAttn; ++h) {
    const float* erh = E_rel + h * kRelBins;
    for (int i = 0; i < kN; ++i) {
      const int ri = i / kC, ci = i % kC;
      float* dst = tab.data + (h * kN + i) * kNPad;
      for (int j = 0; j < kN; ++j) {
        dst[j] = erh[rel_bin_local(ri, ci, j / kC, j % kC)];
      }
      for (int j = kN; j < kNPad; ++j) dst[j] = -1e30f;
    }
  }
  return tab;
}

template <bool USE_INT8>
static inline const ErelDenseTable& GetErelDense() noexcept {
  static const ErelDenseTable tab = BuildErelDense(USE_INT8 ? weights::E_rel_i8 : weights::E_rel_f32);
  return tab;
}

// Zero-Gather L1-Resident AVX2 2D-RelPos Bottleneck Multi-Head Attention!
template <bool USE_INT8>
static inline void mha_erel_cm(const float* __restrict__ Q,
                               const float* __restrict__ K,
                               const float* __restrict__ V,
                               float* __restrict__ O_raw) noexcept {
  const ErelDenseTable& tab = GetErelDense<USE_INT8>();
  const float inv_sdh = 1.0f / std::sqrt(float(kHeadDim));
  alignas(32) float sc_buf[kNPad];

  for (int h = 0; h < kHAttn; ++h) {
    const float* Qh = Q + (h * kHeadDim) * kNPad;
    const float* Kh = K + (h * kHeadDim) * kNPad;
    const float* Vh = V + (h * kHeadDim) * kNPad;
    float* Oh       = O_raw + (h * kHeadDim) * kNPad;

    for (int i = 0; i < kN; ++i) {
      __m256 qv[kHeadDim];
      for (int c = 0; c < kHeadDim; ++c) qv[c] = _mm256_set1_ps(Qh[c * kNPad + i] * inv_sdh);
      const float* er_hi = tab.data + (h * kN + i) * kNPad;

      __m256 vmax = _mm256_set1_ps(-1e30f);
      for (int j = 0; j < kNPad; j += 8) {
        __m256 sc = _mm256_load_ps(er_hi + j);
        for (int c = 0; c < kHeadDim; ++c) {
          sc = _mm256_fmadd_ps(qv[c], _mm256_load_ps(Kh + c * kNPad + j), sc);
        }
        _mm256_store_ps(sc_buf + j, sc);
        vmax = _mm256_max_ps(vmax, sc);
      }

      const __m256 vmx = _mm256_set1_ps(hmax256_ps(vmax));
      __m256 vz = _mm256_setzero_ps();
      __m256 vo[kHeadDim];
      for (int c = 0; c < kHeadDim; ++c) vo[c] = _mm256_setzero_ps();
      for (int j = 0; j < kNPad; j += 8) {
        const __m256 w = fast_exp256_ps(_mm256_sub_ps(_mm256_load_ps(sc_buf + j), vmx));
        vz = _mm256_add_ps(vz, w);
        for (int c = 0; c < kHeadDim; ++c) {
          vo[c] = _mm256_fmadd_ps(w, _mm256_load_ps(Vh + c * kNPad + j), vo[c]);
        }
      }
      const float inv_z = 1.0f / hsum256_ps(vz);
      for (int c = 0; c < kHeadDim; ++c) Oh[c * kNPad + i] = hsum256_ps(vo[c]) * inv_z;
    }
    for (int c = 0; c < kHeadDim; ++c) {
      for (int sq = kN; sq < kNPad; ++sq) Oh[c * kNPad + sq] = 0.0f;
    }
  }
}
)";
  }

  if (is_poincare) {
    os << R"(
// Fused GlobalPool-SE + Signed Floquet `flq_a[k, d]` + Poincare Ball B^3_{c_h} Step + Next `U = (s_m[k]*g_m)*S`!
static inline void se_and_poincare_a_and_scale(float* __restrict__ S,
                                               float* __restrict__ U_next,
                                               const float* __restrict__ y_sp,
                                               const float* __restrict__ W_se1,
                                               const float* __restrict__ b_se1,
                                               const float* __restrict__ W_se2,
                                               const float* __restrict__ b_se2,
                                               const float* __restrict__ flq_ak,
                                               const float* __restrict__ c_h,
                                               float sm_k,
                                               const float* __restrict__ g_m) noexcept {
  constexpr float kInvN = 1.0f / float(kN);
  alignas(32) float se_p[2 * kD];
  alignas(32) float se_h[kSeR];
  alignas(32) float eff_sc[kD], eff_bi[kD];

  for (int d = 0; d < kD; ++d) {
    const float* row = y_sp + d * kNPad;
    __m256 vsum = _mm256_setzero_ps();
    int sq = 0;
    for (; sq + 8 <= kN; sq += 8) vsum = _mm256_add_ps(vsum, _mm256_load_ps(row + sq));
    float mu = hsum256_ps(vsum);
    for (; sq < kN; ++sq) mu += row[sq];
    mu *= kInvN;
    const __m256 vmu = _mm256_set1_ps(mu);
    __m256 vvar = _mm256_setzero_ps();
    sq = 0;
    for (; sq + 8 <= kN; sq += 8) {
      const __m256 df = _mm256_sub_ps(_mm256_load_ps(row + sq), vmu);
      vvar = _mm256_fmadd_ps(df, df, vvar);
    }
    float var = hsum256_ps(vvar);
    for (; sq < kN; ++sq) { const float df = row[sq] - mu; var += df * df; }
    se_p[d]      = mu;
    se_p[kD + d] = std::sqrt(var * kInvN + 1e-6f);
  }
  for (int r = 0; r < kSeR; ++r) {
    const float* wr = W_se1 + r * 2 * kD;
    float acc = b_se1[r];
    for (int j = 0; j < 2 * kD; ++j) acc = std::fmaf(wr[j], se_p[j], acc);
    se_h[r] = acc / (1.0f + std::exp(-acc));
  }
  for (int d = 0; d < kD; ++d) {
    const float* wg = W_se2 + d * kSeR;
    const float* wb = W_se2 + (kD + d) * kSeR;
    float ag = b_se2[d], ab = b_se2[kD + d];
    for (int r = 0; r < kSeR; ++r) {
      ag = std::fmaf(wg[r], se_h[r], ag);
      ab = std::fmaf(wb[r], se_h[r], ab);
    }
    const float se_scale = 2.0f / (1.0f + std::exp(-ag));
    eff_sc[d] = flq_ak[d] * se_scale;
    eff_bi[d] = flq_ak[d] * ab;
  }

  for (int h = 0; h < kHSpin; ++h) {
    const __m256 vc  = _mm256_set1_ps(c_h[h]);
    const __m256 sc0 = _mm256_set1_ps(eff_sc[h * 3 + 0]), bi0 = _mm256_set1_ps(eff_bi[h * 3 + 0]);
    const __m256 sc1 = _mm256_set1_ps(eff_sc[h * 3 + 1]), bi1 = _mm256_set1_ps(eff_bi[h * 3 + 1]);
    const __m256 sc2 = _mm256_set1_ps(eff_sc[h * 3 + 2]), bi2 = _mm256_set1_ps(eff_bi[h * 3 + 2]);
    const __m256 um0 = _mm256_set1_ps(sm_k * g_m[h * 3 + 0]);
    const __m256 um1 = _mm256_set1_ps(sm_k * g_m[h * 3 + 1]);
    const __m256 um2 = _mm256_set1_ps(sm_k * g_m[h * 3 + 2]);
    float* s0 = S + (h * 3 + 0) * kNPad; float* u0 = U_next + (h * 3 + 0) * kNPad;
    float* s1 = S + (h * 3 + 1) * kNPad; float* u1 = U_next + (h * 3 + 1) * kNPad;
    float* s2 = S + (h * 3 + 2) * kNPad; float* u2 = U_next + (h * 3 + 2) * kNPad;
    const float* y0 = y_sp + (h * 3 + 0) * kNPad;
    const float* y1 = y_sp + (h * 3 + 1) * kNPad;
    const float* y2 = y_sp + (h * 3 + 2) * kNPad;
    for (int sq = 0; sq < kNPad; sq += 8) {
      const __m256 b0 = _mm256_fmadd_ps(sc0, _mm256_load_ps(y0 + sq), bi0);
      const __m256 b1 = _mm256_fmadd_ps(sc1, _mm256_load_ps(y1 + sq), bi1);
      const __m256 b2 = _mm256_fmadd_ps(sc2, _mm256_load_ps(y2 + sq), bi2);
      __m256 o0, o1, o2;
      poincare_h3_avx2(_mm256_load_ps(s0 + sq), _mm256_load_ps(s1 + sq), _mm256_load_ps(s2 + sq),
                       b0, b1, b2, vc, o0, o1, o2);
      _mm256_store_ps(s0 + sq, o0); _mm256_store_ps(s1 + sq, o1); _mm256_store_ps(s2 + sq, o2);
      _mm256_store_ps(u0 + sq, _mm256_mul_ps(um0, o0));
      _mm256_store_ps(u1 + sq, _mm256_mul_ps(um1, o1));
      _mm256_store_ps(u2 + sq, _mm256_mul_ps(um2, o2));
    }
    if constexpr (kN < kNPad) {
      for (int sq = kN; sq < kNPad; ++sq) {
        s0[sq] = s1[sq] = s2[sq] = 0.0f;
        u0[sq] = u1[sq] = u2[sq] = 0.0f;
      }
    }
  }
}

// Fused Signed Floquet `flq_m[k, d] * m_out` + Poincare Ball B^3_{c_h} Step + Next `U` (or Final `g_fin * S`)!
template <bool FINAL_TICK>
static inline void poincare_b_and_scale(float* __restrict__ S,
                                        float* __restrict__ U_next,
                                        const float* __restrict__ m_out,
                                        const float* __restrict__ flq_mk,
                                        const float* __restrict__ c_h,
                                        float s_next,
                                        const float* __restrict__ g_next) noexcept {
  if constexpr (FINAL_TICK) { (void)U_next; (void)s_next; }
  for (int h = 0; h < kHSpin; ++h) {
    const __m256 vc = _mm256_set1_ps(c_h[h]);
    const __m256 f0 = _mm256_set1_ps(flq_mk[h * 3 + 0]);
    const __m256 f1 = _mm256_set1_ps(flq_mk[h * 3 + 1]);
    const __m256 f2 = _mm256_set1_ps(flq_mk[h * 3 + 2]);
    const __m256 gn0 = _mm256_set1_ps(FINAL_TICK ? g_next[h * 3 + 0] : (s_next * g_next[h * 3 + 0]));
    const __m256 gn1 = _mm256_set1_ps(FINAL_TICK ? g_next[h * 3 + 1] : (s_next * g_next[h * 3 + 1]));
    const __m256 gn2 = _mm256_set1_ps(FINAL_TICK ? g_next[h * 3 + 2] : (s_next * g_next[h * 3 + 2]));
    float* s0 = S + (h * 3 + 0) * kNPad;
    float* s1 = S + (h * 3 + 1) * kNPad;
    float* s2 = S + (h * 3 + 2) * kNPad;
    const float* m0 = m_out + (h * 3 + 0) * kNPad;
    const float* m1 = m_out + (h * 3 + 1) * kNPad;
    const float* m2 = m_out + (h * 3 + 2) * kNPad;
    if constexpr (!FINAL_TICK) {
      float* u0 = U_next + (h * 3 + 0) * kNPad;
      float* u1 = U_next + (h * 3 + 1) * kNPad;
      float* u2 = U_next + (h * 3 + 2) * kNPad;
      for (int sq = 0; sq < kNPad; sq += 8) {
        const __m256 b0 = _mm256_mul_ps(f0, _mm256_load_ps(m0 + sq));
        const __m256 b1 = _mm256_mul_ps(f1, _mm256_load_ps(m1 + sq));
        const __m256 b2 = _mm256_mul_ps(f2, _mm256_load_ps(m2 + sq));
        __m256 o0, o1, o2;
        poincare_h3_avx2(_mm256_load_ps(s0 + sq), _mm256_load_ps(s1 + sq), _mm256_load_ps(s2 + sq),
                         b0, b1, b2, vc, o0, o1, o2);
        _mm256_store_ps(s0 + sq, o0); _mm256_store_ps(s1 + sq, o1); _mm256_store_ps(s2 + sq, o2);
        _mm256_store_ps(u0 + sq, _mm256_mul_ps(gn0, o0));
        _mm256_store_ps(u1 + sq, _mm256_mul_ps(gn1, o1));
        _mm256_store_ps(u2 + sq, _mm256_mul_ps(gn2, o2));
      }
      if constexpr (kN < kNPad) {
        for (int sq = kN; sq < kNPad; ++sq) {
          s0[sq] = s1[sq] = s2[sq] = 0.0f;
          u0[sq] = u1[sq] = u2[sq] = 0.0f;
        }
      }
    } else {
      for (int sq = 0; sq < kNPad; sq += 8) {
        const __m256 b0 = _mm256_mul_ps(f0, _mm256_load_ps(m0 + sq));
        const __m256 b1 = _mm256_mul_ps(f1, _mm256_load_ps(m1 + sq));
        const __m256 b2 = _mm256_mul_ps(f2, _mm256_load_ps(m2 + sq));
        __m256 o0, o1, o2;
        poincare_h3_avx2(_mm256_load_ps(s0 + sq), _mm256_load_ps(s1 + sq), _mm256_load_ps(s2 + sq),
                         b0, b1, b2, vc, o0, o1, o2);
        _mm256_store_ps(s0 + sq, _mm256_mul_ps(gn0, o0));
        _mm256_store_ps(s1 + sq, _mm256_mul_ps(gn1, o1));
        _mm256_store_ps(s2 + sq, _mm256_mul_ps(gn2, o2));
      }
      if constexpr (kN < kNPad) {
        for (int sq = kN; sq < kNPad; ++sq) { s0[sq] = s1[sq] = s2[sq] = 0.0f; }
      }
    }
  }
}
)";
    if (has_wcycle) {
      os << R"(
// =============================================================================
// Open-Front Macro-Poincare W-Cycle AVX2 Microkernels (Types 14 & 15)
//   Channel-major macro state M_cur[kD, kMacroMPad] (1.7–9.0 KiB -> 100% L1d!)
// =============================================================================
static inline void poincare_b_only_inplace(float* __restrict__ S,
                                           const float* __restrict__ m_out,
                                           const float* __restrict__ flq_mk,
                                           const float* __restrict__ c_h) noexcept {
  for (int h = 0; h < kHSpin; ++h) {
    const __m256 vc = _mm256_set1_ps(c_h[h]);
    const __m256 f0 = _mm256_set1_ps(flq_mk[h * 3 + 0]);
    const __m256 f1 = _mm256_set1_ps(flq_mk[h * 3 + 1]);
    const __m256 f2 = _mm256_set1_ps(flq_mk[h * 3 + 2]);
    float* s0 = S + (h * 3 + 0) * kNPad;
    float* s1 = S + (h * 3 + 1) * kNPad;
    float* s2 = S + (h * 3 + 2) * kNPad;
    const float* m0 = m_out + (h * 3 + 0) * kNPad;
    const float* m1 = m_out + (h * 3 + 1) * kNPad;
    const float* m2 = m_out + (h * 3 + 2) * kNPad;
    for (int sq = 0; sq < kNPad; sq += 8) {
      __m256 o0, o1, o2;
      poincare_h3_avx2(_mm256_load_ps(s0 + sq), _mm256_load_ps(s1 + sq), _mm256_load_ps(s2 + sq),
                       _mm256_mul_ps(f0, _mm256_load_ps(m0 + sq)),
                       _mm256_mul_ps(f1, _mm256_load_ps(m1 + sq)),
                       _mm256_mul_ps(f2, _mm256_load_ps(m2 + sq)),
                       vc, o0, o1, o2);
      _mm256_store_ps(s0 + sq, o0); _mm256_store_ps(s1 + sq, o1); _mm256_store_ps(s2 + sq, o2);
    }
    if constexpr (kN < kNPad) {
      for (int sq = kN; sq < kNPad; ++sq) { s0[sq] = s1[sq] = s2[sq] = 0.0f; }
    }
  }
}

static inline void wcycle_restrict_cm(const float* __restrict__ S,
                                      float* __restrict__ Z_m) noexcept {
  for (int d = 0; d < kD; ++d) {
    const float* srow = S + d * kNPad;
    float* zrow = Z_m + d * kMacroMPad;
    for (int m = 0; m < kMacroMPad; ++m) zrow[m] = 0.0f;
    for (int sq = 0; sq < kN; ++sq) zrow[weights::wcycle_reg_of[sq]] += srow[sq];
    for (int m = 0; m < kMacroM; ++m) zrow[m] *= weights::wcycle_reg_inv_cnt[m];
  }
}

static inline void wcycle_restrict_stem_cm(const float* __restrict__ S,
                                           const float* __restrict__ c_mac,
                                           float* __restrict__ M_cur) noexcept {
  alignas(64) float Z_m[kD * kMacroMPad];
  wcycle_restrict_cm(S, Z_m);
  const __m256 one    = _mm256_set1_ps(1.0f);
  const __m256 inv_r2 = _mm256_set1_ps(25.0f / 9.0f);
  for (int h = 0; h < kHSpin; ++h) {
    const __m256 vc_r2 = _mm256_mul_ps(inv_r2, _mm256_set1_ps(c_mac[h]));
    const float* z0 = Z_m   + (h * 3 + 0) * kMacroMPad;
    const float* z1 = Z_m   + (h * 3 + 1) * kMacroMPad;
    const float* z2 = Z_m   + (h * 3 + 2) * kMacroMPad;
    float* m0       = M_cur + (h * 3 + 0) * kMacroMPad;
    float* m1       = M_cur + (h * 3 + 1) * kMacroMPad;
    float* m2       = M_cur + (h * 3 + 2) * kMacroMPad;
    for (int m = 0; m < kMacroMPad; m += 8) {
      const __m256 v0 = _mm256_load_ps(z0 + m);
      const __m256 v1 = _mm256_load_ps(z1 + m);
      const __m256 v2 = _mm256_load_ps(z2 + m);
      const __m256 n2 = _mm256_fmadd_ps(v0, v0, _mm256_fmadd_ps(v1, v1, _mm256_mul_ps(v2, v2)));
      const __m256 sc = rsqrt_nr256_ps(_mm256_fmadd_ps(vc_r2, n2, one));
      _mm256_store_ps(m0 + m, _mm256_mul_ps(sc, v0));
      _mm256_store_ps(m1 + m, _mm256_mul_ps(sc, v1));
      _mm256_store_ps(m2 + m, _mm256_mul_ps(sc, v2));
    }
    for (int m = kMacroM; m < kMacroMPad; ++m) { m0[m] = m1[m] = m2[m] = 0.0f; }
  }
}

static inline void wcycle_restrict_drive_cm(const float* __restrict__ S,
                                            float* __restrict__ M_cur,
                                            const float* __restrict__ flq_r2,
                                            const float* __restrict__ c_mac) noexcept {
  alignas(64) float Z_m[kD * kMacroMPad];
  wcycle_restrict_cm(S, Z_m);
  for (int h = 0; h < kHSpin; ++h) {
    const __m256 vc = _mm256_set1_ps(c_mac[h]);
    const __m256 f0 = _mm256_set1_ps(flq_r2[h * 3 + 0]);
    const __m256 f1 = _mm256_set1_ps(flq_r2[h * 3 + 1]);
    const __m256 f2 = _mm256_set1_ps(flq_r2[h * 3 + 2]);
    const float* z0 = Z_m   + (h * 3 + 0) * kMacroMPad;
    const float* z1 = Z_m   + (h * 3 + 1) * kMacroMPad;
    const float* z2 = Z_m   + (h * 3 + 2) * kMacroMPad;
    float* m0       = M_cur + (h * 3 + 0) * kMacroMPad;
    float* m1       = M_cur + (h * 3 + 1) * kMacroMPad;
    float* m2       = M_cur + (h * 3 + 2) * kMacroMPad;
    for (int m = 0; m < kMacroMPad; m += 8) {
      __m256 o0, o1, o2;
      poincare_h3_avx2(_mm256_load_ps(m0 + m), _mm256_load_ps(m1 + m), _mm256_load_ps(m2 + m),
                       _mm256_mul_ps(f0, _mm256_load_ps(z0 + m)),
                       _mm256_mul_ps(f1, _mm256_load_ps(z1 + m)),
                       _mm256_mul_ps(f2, _mm256_load_ps(z2 + m)),
                       vc, o0, o1, o2);
      _mm256_store_ps(m0 + m, o0); _mm256_store_ps(m1 + m, o1); _mm256_store_ps(m2 + m, o2);
    }
    for (int m = kMacroM; m < kMacroMPad; ++m) { m0[m] = m1[m] = m2[m] = 0.0f; }
  }
}

static inline void wcycle_macro_mha_cm(const float* __restrict__ Q,
                                       const float* __restrict__ K,
                                       const float* __restrict__ V,
                                       const float* __restrict__ E_mac_dense,
                                       float* __restrict__ O_m) noexcept {
  const float inv_sdh = 1.0f / std::sqrt(float(kHeadDim));
  alignas(32) float sc_buf[kMacroMPad];
  for (int h = 0; h < kHAttn; ++h) {
    const float* Qh = Q + (h * kHeadDim) * kMacroMPad;
    const float* Kh = K + (h * kHeadDim) * kMacroMPad;
    const float* Vh = V + (h * kHeadDim) * kMacroMPad;
    float* Oh       = O_m + (h * kHeadDim) * kMacroMPad;
    for (int i = 0; i < kMacroM; ++i) {
      __m256 qv[kHeadDim];
      for (int c = 0; c < kHeadDim; ++c) qv[c] = _mm256_set1_ps(Qh[c * kMacroMPad + i] * inv_sdh);
      const float* em_hi = E_mac_dense + (h * kMacroM + i) * kMacroMPad;
      __m256 vmax = _mm256_set1_ps(-1e30f);
      for (int j = 0; j < kMacroMPad; j += 8) {
        __m256 sc = _mm256_load_ps(em_hi + j);
        for (int c = 0; c < kHeadDim; ++c) sc = _mm256_fmadd_ps(qv[c], _mm256_load_ps(Kh + c * kMacroMPad + j), sc);
        _mm256_store_ps(sc_buf + j, sc);
        vmax = _mm256_max_ps(vmax, sc);
      }
      const __m256 vmx = _mm256_set1_ps(hmax256_ps(vmax));
      __m256 vz = _mm256_setzero_ps();
      __m256 vo[kHeadDim];
      for (int c = 0; c < kHeadDim; ++c) vo[c] = _mm256_setzero_ps();
      for (int j = 0; j < kMacroMPad; j += 8) {
        const __m256 w = fast_exp256_ps(_mm256_sub_ps(_mm256_load_ps(sc_buf + j), vmx));
        vz = _mm256_add_ps(vz, w);
        for (int c = 0; c < kHeadDim; ++c) vo[c] = _mm256_fmadd_ps(w, _mm256_load_ps(Vh + c * kMacroMPad + j), vo[c]);
      }
      const float inv_z = 1.0f / hsum256_ps(vz);
      for (int c = 0; c < kHeadDim; ++c) Oh[c * kMacroMPad + i] = hsum256_ps(vo[c]) * inv_z;
    }
    for (int c = 0; c < kHeadDim; ++c)
      for (int m = kMacroM; m < kMacroMPad; ++m) Oh[c * kMacroMPad + m] = 0.0f;
  }
}

static inline void wcycle_macro_poincare_inplace(float* __restrict__ M_cur,
                                                 const float* __restrict__ Y_m,
                                                 const float* __restrict__ flq_mact,
                                                 const float* __restrict__ c_mac) noexcept {
  for (int h = 0; h < kHSpin; ++h) {
    const __m256 vc = _mm256_set1_ps(c_mac[h]);
    const __m256 f0 = _mm256_set1_ps(flq_mact[h * 3 + 0]);
    const __m256 f1 = _mm256_set1_ps(flq_mact[h * 3 + 1]);
    const __m256 f2 = _mm256_set1_ps(flq_mact[h * 3 + 2]);
    float* m0 = M_cur + (h * 3 + 0) * kMacroMPad;
    float* m1 = M_cur + (h * 3 + 1) * kMacroMPad;
    float* m2 = M_cur + (h * 3 + 2) * kMacroMPad;
    const float* y0 = Y_m + (h * 3 + 0) * kMacroMPad;
    const float* y1 = Y_m + (h * 3 + 1) * kMacroMPad;
    const float* y2 = Y_m + (h * 3 + 2) * kMacroMPad;
    for (int m = 0; m < kMacroMPad; m += 8) {
      __m256 o0, o1, o2;
      poincare_h3_avx2(_mm256_load_ps(m0 + m), _mm256_load_ps(m1 + m), _mm256_load_ps(m2 + m),
                       _mm256_mul_ps(f0, _mm256_load_ps(y0 + m)),
                       _mm256_mul_ps(f1, _mm256_load_ps(y1 + m)),
                       _mm256_mul_ps(f2, _mm256_load_ps(y2 + m)),
                       vc, o0, o1, o2);
      _mm256_store_ps(m0 + m, o0); _mm256_store_ps(m1 + m, o1); _mm256_store_ps(m2 + m, o2);
    }
    for (int m = kMacroM; m < kMacroMPad; ++m) { m0[m] = m1[m] = m2[m] = 0.0f; }
  }
}

static inline void wcycle_prolong_and_scale(float* __restrict__ S,
                                            float* __restrict__ U_next,
                                            const float* __restrict__ M_cur,
                                            const float* __restrict__ flq_fb,
                                            const float* __restrict__ c_h,
                                            float s_next,
                                            const float* __restrict__ g_next) noexcept {
  alignas(32) float b0_arr[kNPad], b1_arr[kNPad], b2_arr[kNPad];
  for (int h = 0; h < kHSpin; ++h) {
    const __m256 vc  = _mm256_set1_ps(c_h[h]);
    const float f0   = flq_fb[h * 3 + 0], f1 = flq_fb[h * 3 + 1], f2 = flq_fb[h * 3 + 2];
    const float* m0  = M_cur + (h * 3 + 0) * kMacroMPad;
    const float* m1  = M_cur + (h * 3 + 1) * kMacroMPad;
    const float* m2  = M_cur + (h * 3 + 2) * kMacroMPad;
    for (int sq = 0; sq < kN; ++sq) {
      const int reg = weights::wcycle_reg_of[sq];
      b0_arr[sq] = f0 * m0[reg];
      b1_arr[sq] = f1 * m1[reg];
      b2_arr[sq] = f2 * m2[reg];
    }
    for (int sq = kN; sq < kNPad; ++sq) { b0_arr[sq] = b1_arr[sq] = b2_arr[sq] = 0.0f; }
    const __m256 gn0 = _mm256_set1_ps(s_next * g_next[h * 3 + 0]);
    const __m256 gn1 = _mm256_set1_ps(s_next * g_next[h * 3 + 1]);
    const __m256 gn2 = _mm256_set1_ps(s_next * g_next[h * 3 + 2]);
    float* s0 = S + (h * 3 + 0) * kNPad; float* u0 = U_next + (h * 3 + 0) * kNPad;
    float* s1 = S + (h * 3 + 1) * kNPad; float* u1 = U_next + (h * 3 + 1) * kNPad;
    float* s2 = S + (h * 3 + 2) * kNPad; float* u2 = U_next + (h * 3 + 2) * kNPad;
    for (int sq = 0; sq < kNPad; sq += 8) {
      __m256 o0, o1, o2;
      poincare_h3_avx2(_mm256_load_ps(s0 + sq), _mm256_load_ps(s1 + sq), _mm256_load_ps(s2 + sq),
                       _mm256_load_ps(b0_arr + sq), _mm256_load_ps(b1_arr + sq), _mm256_load_ps(b2_arr + sq),
                       vc, o0, o1, o2);
      _mm256_store_ps(s0 + sq, o0); _mm256_store_ps(s1 + sq, o1); _mm256_store_ps(s2 + sq, o2);
      _mm256_store_ps(u0 + sq, _mm256_mul_ps(gn0, o0));
      _mm256_store_ps(u1 + sq, _mm256_mul_ps(gn1, o1));
      _mm256_store_ps(u2 + sq, _mm256_mul_ps(gn2, o2));
    }
    if constexpr (kN < kNPad) {
      for (int sq = kN; sq < kNPad; ++sq) {
        s0[sq] = s1[sq] = s2[sq] = 0.0f;
        u0[sq] = u1[sq] = u2[sq] = 0.0f;
      }
    }
  }
}
)";
    }
  } else {
    os << R"(
// Fused GlobalPool-SE + Signed Floquet `flq_a[k, d]` + Pure Hyperbolic SO^+(3,1) Mobius Boost (IN-PLACE!)
static inline void se_and_mobius_a_inplace(float* __restrict__ S,
                                           const float* __restrict__ y_sp,
                                           const float* __restrict__ W_se1,
                                           const float* __restrict__ b_se1,
                                           const float* __restrict__ W_se2,
                                           const float* __restrict__ b_se2,
                                           const float* __restrict__ flq_ak) noexcept {
  constexpr float kInvN = 1.0f / float(kN);
  alignas(32) float se_p[2 * kD];
  alignas(32) float se_h[kSeR];
  alignas(32) float eff_sc[kD], eff_bi[kD];

  for (int d = 0; d < kD; ++d) {
    const float* row = y_sp + d * kNPad;
    __m256 vsum = _mm256_setzero_ps();
    int sq = 0;
    for (; sq + 8 <= kN; sq += 8) vsum = _mm256_add_ps(vsum, _mm256_load_ps(row + sq));
    float mu = hsum256_ps(vsum);
    for (; sq < kN; ++sq) mu += row[sq];
    mu *= kInvN;
    const __m256 vmu = _mm256_set1_ps(mu);
    __m256 vvar = _mm256_setzero_ps();
    sq = 0;
    for (; sq + 8 <= kN; sq += 8) {
      const __m256 df = _mm256_sub_ps(_mm256_load_ps(row + sq), vmu);
      vvar = _mm256_fmadd_ps(df, df, vvar);
    }
    float var = hsum256_ps(vvar);
    for (; sq < kN; ++sq) { const float df = row[sq] - mu; var += df * df; }
    se_p[d]      = mu;
    se_p[kD + d] = std::sqrt(var * kInvN + 1e-6f);
  }
  for (int r = 0; r < kSeR; ++r) {
    const float* wr = W_se1 + r * 2 * kD;
    float acc = b_se1[r];
    for (int j = 0; j < 2 * kD; ++j) acc = std::fmaf(wr[j], se_p[j], acc);
    se_h[r] = acc / (1.0f + std::exp(-acc));
  }
  for (int d = 0; d < kD; ++d) {
    const float* wg = W_se2 + d * kSeR;
    const float* wb = W_se2 + (kD + d) * kSeR;
    float ag = b_se2[d], ab = b_se2[kD + d];
    for (int r = 0; r < kSeR; ++r) {
      ag = std::fmaf(wg[r], se_h[r], ag);
      ab = std::fmaf(wb[r], se_h[r], ab);
    }
    const float se_scale = 2.0f / (1.0f + std::exp(-ag));
    eff_sc[d] = flq_ak[d] * se_scale;
    eff_bi[d] = flq_ak[d] * ab;
  }

  for (int h = 0; h < kHSpin; ++h) {
    const __m256 sc0 = _mm256_set1_ps(eff_sc[h * 3 + 0]), bi0 = _mm256_set1_ps(eff_bi[h * 3 + 0]);
    const __m256 sc1 = _mm256_set1_ps(eff_sc[h * 3 + 1]), bi1 = _mm256_set1_ps(eff_bi[h * 3 + 1]);
    const __m256 sc2 = _mm256_set1_ps(eff_sc[h * 3 + 2]), bi2 = _mm256_set1_ps(eff_bi[h * 3 + 2]);
    float* s0 = S + (h * 3 + 0) * kNPad;
    float* s1 = S + (h * 3 + 1) * kNPad;
    float* s2 = S + (h * 3 + 2) * kNPad;
    const float* y0 = y_sp + (h * 3 + 0) * kNPad;
    const float* y1 = y_sp + (h * 3 + 1) * kNPad;
    const float* y2 = y_sp + (h * 3 + 2) * kNPad;
    for (int sq = 0; sq < kNPad; sq += 8) {
      const __m256 b0 = _mm256_fmadd_ps(sc0, _mm256_load_ps(y0 + sq), bi0);
      const __m256 b1 = _mm256_fmadd_ps(sc1, _mm256_load_ps(y1 + sq), bi1);
      const __m256 b2 = _mm256_fmadd_ps(sc2, _mm256_load_ps(y2 + sq), bi2);
      __m256 o0, o1, o2;
      s2_mobius_avx2(_mm256_load_ps(s0 + sq), _mm256_load_ps(s1 + sq), _mm256_load_ps(s2 + sq),
                     b0, b1, b2, o0, o1, o2);
      _mm256_store_ps(s0 + sq, o0); _mm256_store_ps(s1 + sq, o1); _mm256_store_ps(s2 + sq, o2);
    }
    for (int sq = kN; sq < kNPad; ++sq) { s0[sq] = 0.0f; s1[sq] = 0.0f; s2[sq] = 0.0f; }
  }
}

// Fused Signed Floquet `flq_m[k, d] * m_out + t0` + Pure Hyperbolic SO^+(3,1) Mobius Boost (IN-PLACE!)
static inline void mobius_b_inplace(float* __restrict__ S,
                                    const float* __restrict__ m_out,
                                    const float* __restrict__ T_0,
                                    const float* __restrict__ flq_mk) noexcept {
  for (int h = 0; h < kHSpin; ++h) {
    const __m256 f0 = _mm256_set1_ps(flq_mk[h * 3 + 0]);
    const __m256 f1 = _mm256_set1_ps(flq_mk[h * 3 + 1]);
    const __m256 f2 = _mm256_set1_ps(flq_mk[h * 3 + 2]);
    float* s0 = S + (h * 3 + 0) * kNPad;
    float* s1 = S + (h * 3 + 1) * kNPad;
    float* s2 = S + (h * 3 + 2) * kNPad;
    const float* m0 = m_out + (h * 3 + 0) * kNPad;
    const float* m1 = m_out + (h * 3 + 1) * kNPad;
    const float* m2 = m_out + (h * 3 + 2) * kNPad;
    const float* t0 = T_0   + (h * 3 + 0) * kNPad;
    const float* t1 = T_0   + (h * 3 + 1) * kNPad;
    const float* t2 = T_0   + (h * 3 + 2) * kNPad;
    for (int sq = 0; sq < kNPad; sq += 8) {
      const __m256 b0 = _mm256_fmadd_ps(f0, _mm256_load_ps(m0 + sq), _mm256_load_ps(t0 + sq));
      const __m256 b1 = _mm256_fmadd_ps(f1, _mm256_load_ps(m1 + sq), _mm256_load_ps(t1 + sq));
      const __m256 b2 = _mm256_fmadd_ps(f2, _mm256_load_ps(m2 + sq), _mm256_load_ps(t2 + sq));
      __m256 o0, o1, o2;
      s2_mobius_avx2(_mm256_load_ps(s0 + sq), _mm256_load_ps(s1 + sq), _mm256_load_ps(s2 + sq),
                     b0, b1, b2, o0, o1, o2);
      _mm256_store_ps(s0 + sq, o0); _mm256_store_ps(s1 + sq, o1); _mm256_store_ps(s2 + sq, o2);
    }
    for (int sq = kN; sq < kNPad; ++sq) { s0[sq] = 0.0f; s1[sq] = 0.0f; s2[sq] = 0.0f; }
  }
}
)";
  }

  os << R"(
inline constexpr int kMaxK4   = (kDffK4 > kDK4) ? kDffK4 : kDK4;
inline constexpr int kQkvBuf  = (3 * kDa * kNPad > kN * kQkvPad16) ? (3 * kDa * kNPad) : (kN * kQkvPad16);
inline constexpr int kGateBuf = (kDff * kNPad > kN * kDffPad16) ? (kDff * kNPad) : (kN * kDffPad16);

// Zero-Heap L1/L2-Resident Thread-Local Workspace
struct alignas(64) Workspace {
  alignas(64) float X0[kCIn * kNPad];
  alignas(64) float gap[kCIn];
  alignas(64) float S[kD * kNPad];       // Persistent manifold state across all K ticks!
  alignas(64) float T0[kD * kNPad];      // MobiusS2: tether T_0 | PoincareH3: fused scaled sublayer input U!
  alignas(64) float tmp_loc[kD * kNPad]; // 5x5 DW output / m_out reuse
  alignas(64) float y_sp[kD * kNPad];    // DW5+PW + MHA spatial sum
  alignas(64) float qkv[kQkvBuf];        // [3*Da, N_pad] channel-major OR [N, Qkv_pad16]
  alignas(64) float o_raw[kDa * kNPad];  // [Da, N_pad] MHA output
  alignas(64) float h_gate[kGateBuf];    // [d_ff, N_pad] OR [N, d_ff_pad16]
  alignas(64) float h_act[kGateBuf];     // SwiGLU activation
  // VNNI row-major & packed activation scratch
  alignas(64) float rm_d[kN * kDPad16];
  alignas(64) float rm_qkv[kN * kQkvPad16];
  alignas(64) uint32_t q_b2[kN * kMaxK4];
  alignas(64) uint32_t q_b1[kN * kMaxK4];
  alignas(64) uint32_t q_b0[kN * kMaxK4];
  alignas(64) float sx[kN];
  // Readout scratch
  alignas(64) float g_mean[kD];
  alignas(64) float g_std[kD];
)";
  if (has_wcycle) {
    os << "  // Macro-Poincare W-Cycle L1d scratch\n"
       << "  alignas(64) float M_cur[kD * kMacroMPad];\n"
       << "  alignas(64) float U_mac[kD * kMacroMPad];\n"
       << "  alignas(64) float Y_mac[kD * kMacroMPad];\n"
       << "  alignas(64) float qkv_mac[3 * kDa * kMacroMPad];\n"
       << "  alignas(64) float o_mac[kDa * kMacroMPad];\n";
  }
  os << R"(};

static inline Workspace& GetWorkspace() noexcept {
  static thread_local Workspace ws;
  return ws;
}

template <typename InputT>
static inline void encode_planes(const InputT* __restrict__ x_planes,
                                 float* __restrict__ X0,
                                 float* __restrict__ gap) noexcept {
  constexpr float kInvN = 1.0f / float(kN);
  for (int c = 0; c < kCIn; ++c) {
    const InputT* src = x_planes + c * kN;
    float* dst = X0 + c * kNPad;
    float sum = 0.0f;
    int sq = 0;
    if constexpr (std::is_same_v<InputT, uint8_t>) {
      __m256 vsum = _mm256_setzero_ps();
      for (; sq + 8 <= kN; sq += 8) {
        __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + sq));
        __m256 vf  = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b8));
        _mm256_store_ps(dst + sq, vf);
        vsum = _mm256_add_ps(vsum, vf);
      }
      sum = hsum256_ps(vsum);
    } else {
      __m256 vsum = _mm256_setzero_ps();
      for (; sq + 8 <= kN; sq += 8) {
        __m256 vf = _mm256_loadu_ps(src + sq);
        _mm256_store_ps(dst + sq, vf);
        vsum = _mm256_add_ps(vsum, vf);
      }
      sum = hsum256_ps(vsum);
    }
    for (; sq < kN; ++sq) {
      const float v = float(src[sq]);
      dst[sq] = v;
      sum += v;
    }
    for (; sq < kNPad; ++sq) dst[sq] = 0.0f;
    gap[c] = sum * kInvN;
  }
}
)";

  // ---------------------------------------------------------------------------
  // Emit Complete Forward Passes: FP32 AVX2+FMA, INT8 W8A24 VNNI, INT8 W8A8 VNNI
  // ---------------------------------------------------------------------------
  auto emit_eval_single = [&](const std::string& prec_name, bool use_int8, bool w8a24) {
    const std::string suf = use_int8 ? "i8" : "f32";
    const std::string mha_fn = sp.use_loxo_rel
        ? (std::string("mha_loxo_cm<") + (use_int8 ? "true" : "false") + ">")
        : (std::string("mha_erel_cm<") + (use_int8 ? "true" : "false") + ">");

    os << "\ntemplate <typename InputT>\n"
       << "static inline void eval_single_" << prec_name << "(const InputT* __restrict__ x_planes,\n"
       << "                                           float* __restrict__ out_logits,\n"
       << "                                           float* __restrict__ out_val,\n"
       << "                                           float* __restrict__ out_mar,\n"
       << "                                           float* __restrict__ out_promo) noexcept {\n"
       << "  Workspace& ws = GetWorkspace();\n"
       << "  encode_planes(x_planes, ws.X0, ws.gap);\n"
       << "  gemm_fp32_cm<kD, kCIn, kNPad, false, 1>(weights::W_in_p6_" << suf << ", ws.X0, ws.tmp_loc, weights::b_in_" << suf << ");\n\n";

    if (is_poincare) {
      os << "  // Poincare Ball B^3_{c_h} Stem Squash + Fused Sublayer-0 Input Scaling U = (s_a[0]*g_a)*S_0\n"
         << "  {\n"
         << "    const __m256 one    = _mm256_set1_ps(1.0f);\n"
         << "    const __m256 inv_r2 = _mm256_set1_ps(25.0f / 9.0f);\n"
         << "    const float sa0 = weights::s_a_" << suf << "[0];\n"
         << "    for (int h = 0; h < kHSpin; ++h) {\n"
         << "      const __m256 vc_r2 = _mm256_mul_ps(inv_r2, _mm256_set1_ps(weights::c_h_" << suf << "[h]));\n"
         << "      const __m256 ua0 = _mm256_set1_ps(sa0 * weights::g_a_" << suf << "[h * 3 + 0]);\n"
         << "      const __m256 ua1 = _mm256_set1_ps(sa0 * weights::g_a_" << suf << "[h * 3 + 1]);\n"
         << "      const __m256 ua2 = _mm256_set1_ps(sa0 * weights::g_a_" << suf << "[h * 3 + 2]);\n"
         << "      const float* xp0 = ws.tmp_loc + (h * 3 + 0) * kNPad;\n"
         << "      const float* xp1 = ws.tmp_loc + (h * 3 + 1) * kNPad;\n"
         << "      const float* xp2 = ws.tmp_loc + (h * 3 + 2) * kNPad;\n"
         << "      float* s0 = ws.S  + (h * 3 + 0) * kNPad; float* u0 = ws.T0 + (h * 3 + 0) * kNPad;\n"
         << "      float* s1 = ws.S  + (h * 3 + 1) * kNPad; float* u1 = ws.T0 + (h * 3 + 1) * kNPad;\n"
         << "      float* s2 = ws.S  + (h * 3 + 2) * kNPad; float* u2 = ws.T0 + (h * 3 + 2) * kNPad;\n"
         << "      for (int sq = 0; sq < kNPad; sq += 8) {\n"
         << "        const __m256 z0 = _mm256_load_ps(xp0 + sq);\n"
         << "        const __m256 z1 = _mm256_load_ps(xp1 + sq);\n"
         << "        const __m256 z2 = _mm256_load_ps(xp2 + sq);\n"
         << "        const __m256 z2_sq = _mm256_fmadd_ps(z0, z0, _mm256_fmadd_ps(z1, z1, _mm256_mul_ps(z2, z2)));\n"
         << "        const __m256 sc = rsqrt_nr256_ps(_mm256_fmadd_ps(vc_r2, z2_sq, one));\n"
         << "        const __m256 o0 = _mm256_mul_ps(sc, z0);\n"
         << "        const __m256 o1 = _mm256_mul_ps(sc, z1);\n"
         << "        const __m256 o2 = _mm256_mul_ps(sc, z2);\n"
         << "        _mm256_store_ps(s0 + sq, o0); _mm256_store_ps(s1 + sq, o1); _mm256_store_ps(s2 + sq, o2);\n"
         << "        _mm256_store_ps(u0 + sq, _mm256_mul_ps(ua0, o0));\n"
         << "        _mm256_store_ps(u1 + sq, _mm256_mul_ps(ua1, o1));\n"
         << "        _mm256_store_ps(u2 + sq, _mm256_mul_ps(ua2, o2));\n"
         << "      }\n"
         << "      if constexpr (kN < kNPad) {\n"
         << "        for (int sq = kN; sq < kNPad; ++sq) { s0[sq] = s1[sq] = s2[sq] = 0.0f; u0[sq] = u1[sq] = u2[sq] = 0.0f; }\n"
         << "      }\n"
         << "    }\n"
         << "  }\n\n"
         << "  // Persistent K-Tick Fused Poincare Ball B^3_{c_h} v2 Backbone (S & U stay 100% L1/L2 resident!)\n"
         << "  for (int k = 0; k < kK; ++k) {\n";

      auto emit_macro_valley = [&](const std::string& t_begin, const std::string& t_end) {
        const std::string w24  = w8a24 ? "true" : "false";
        const std::string gfn  = w8a24 ? "gemm_vnni_w8a24" : "gemm_vnni_w8a8";
        const std::string qarg = w8a24 ? "ws.q_b2, ws.q_b1, ws.q_b0, ws.sx" : "ws.q_b2, ws.sx";
        const std::string mqkv_vnni = shared_mqkv ? "weights::W_qkv_vnni_i8" : "weights::W_mqkv_vnni_i8";
        const std::string mqkv_cs   = shared_mqkv ? "weights::W_qkv_cs_i8"   : "weights::W_mqkv_cs_i8";
        const std::string mqkv_sc   = "weights::W_mqkv_sc_i8";
        const std::string mo_p6     = shared_mqkv ? "weights::W_o_p6_f32"    : "weights::W_mo_p6_f32";
        const std::string mo_vnni   = shared_mqkv ? "weights::W_o_vnni_i8"   : "weights::W_mo_vnni_i8";
        const std::string mo_cs     = shared_mqkv ? "weights::W_o_cs_i8"     : "weights::W_mo_cs_i8";
        const std::string mo_sc     = shared_mqkv ? "weights::W_o_sc_i8"     : "weights::W_mo_sc_i8";
        os << "      for (int tm = " << t_begin << "; tm < " << t_end << "; ++tm) {\n"
           << "        const float smt = weights::s_mac_" << suf << "[tm];\n"
           << "        for (int d = 0; d < kD; ++d) {\n"
           << "          const __m256 vg = _mm256_set1_ps(smt * weights::g_mac_" << suf << "[d]);\n"
           << "          const float* mr = ws.M_cur + d * kMacroMPad;\n"
           << "          float* ur       = ws.U_mac + d * kMacroMPad;\n"
           << "          for (int m = 0; m < kMacroMPad; m += 8) _mm256_store_ps(ur + m, _mm256_mul_ps(vg, _mm256_load_ps(mr + m)));\n"
           << "          for (int m = kMacroM; m < kMacroMPad; ++m) ur[m] = 0.0f;\n"
           << "        }\n";
        if (!use_int8) {
          os << "        gemm_fp32_cm<3 * kDa, kD, kMacroMPad, false, 0>(weights::W_mqkv_p6_f32, ws.U_mac, ws.qkv_mac);\n"
             << "        wcycle_macro_mha_cm(ws.qkv_mac, ws.qkv_mac + kDa * kMacroMPad, ws.qkv_mac + 2 * kDa * kMacroMPad, weights::E_mac_dense_f32, ws.o_mac);\n"
             << "        gemm_fp32_cm<kD, kDa, kMacroMPad, false, 0>(" << mo_p6 << ", ws.o_mac, ws.Y_mac);\n";
        } else {
          os << "        quantize_cm_to_vnni_n<" << w24 << ", kMacroM, kMacroMPad, kD, kDK4, false>(ws.U_mac, nullptr, ws.q_b2, ws.q_b1, ws.q_b0, ws.sx);\n"
             << "        " << gfn << "<kMacroM, kQkvPad16, kDK4, 0>(" << qarg << ", " << mqkv_vnni << ", " << mqkv_cs << ", " << mqkv_sc << ", ws.rm_qkv);\n"
             << "        for (int c = 0; c < 3 * kDa; ++c) {\n"
             << "          float* dst = ws.qkv_mac + c * kMacroMPad;\n"
             << "          for (int m = 0; m < kMacroM; ++m) dst[m] = ws.rm_qkv[m * kQkvPad16 + c];\n"
             << "          for (int m = kMacroM; m < kMacroMPad; ++m) dst[m] = 0.0f;\n"
             << "        }\n"
             << "        wcycle_macro_mha_cm(ws.qkv_mac, ws.qkv_mac + kDa * kMacroMPad, ws.qkv_mac + 2 * kDa * kMacroMPad, weights::E_mac_dense_i8, ws.o_mac);\n"
             << "        quantize_cm_to_vnni_n<" << w24 << ", kMacroM, kMacroMPad, kDa, kDaK4, false>(ws.o_mac, nullptr, ws.q_b2, ws.q_b1, ws.q_b0, ws.sx);\n"
             << "        " << gfn << "<kMacroM, kDPad16, kDaK4, 0>(" << qarg << ", " << mo_vnni << ", " << mo_cs << ", " << mo_sc << ", ws.rm_d);\n"
             << "        for (int d = 0; d < kD; ++d) {\n"
             << "          float* dst = ws.Y_mac + d * kMacroMPad;\n"
             << "          for (int m = 0; m < kMacroM; ++m) dst[m] = ws.rm_d[m * kDPad16 + d];\n"
             << "          for (int m = kMacroM; m < kMacroMPad; ++m) dst[m] = 0.0f;\n"
             << "        }\n";
        }
        os << "        wcycle_macro_poincare_inplace(ws.M_cur, ws.Y_mac, weights::flq_mac_" << suf << " + tm * kD, weights::c_mac_" << suf << ");\n"
           << "      }\n";
      };

      if (!use_int8) {
        os << "    // Sublayer A: DW5 -> PW + QKV -> MHA -> W_o (accum onto y_sp) -> Fused SE+Floquet+Poincare+Scale\n"
           << "    dw5_conv_cm(ws.T0, weights::W_dw5_f32, ws.tmp_loc);\n"
           << "    gemm_fp32_cm<kD, kD, kNPad, false, 0>(weights::W_pw_p6_f32, ws.tmp_loc, ws.y_sp);\n"
           << "    gemm_fp32_cm<3 * kDa, kD, kNPad, false, 0>(weights::W_qkv_p6_f32, ws.T0, ws.qkv);\n"
           << "    " << mha_fn << "(ws.qkv, ws.qkv + kDa * kNPad, ws.qkv + 2 * kDa * kNPad, ws.o_raw);\n"
           << "    gemm_fp32_cm<kD, kDa, kNPad, true, 0>(weights::W_o_p6_f32, ws.o_raw, ws.y_sp);\n"
           << "    se_and_poincare_a_and_scale(ws.S, ws.T0, ws.y_sp, weights::W_se1_f32, weights::b_se1_f32,\n"
           << "                                weights::W_se2_f32, weights::b_se2_f32, weights::flq_a_f32 + k * kD,\n"
           << "                                weights::c_h_f32, weights::s_m_f32[k], weights::g_m_f32);\n\n"
           << "    // Sublayer B: SwiGLU (fused SiLU*up) -> W_dn -> Fused Floquet+Poincare+NextScale\n"
           << "    gemm_fp32_cm<kDff, kD, kNPad, false, 0>(weights::W_gate_p6_f32, ws.T0, ws.h_gate);\n"
           << "    gemm_fp32_cm<kDff, kD, kNPad, false, 3>(weights::W_up_p6_f32, ws.T0, ws.h_act, ws.h_gate);\n"
           << "    gemm_fp32_cm<kD, kDff, kNPad, false, 0>(weights::W_dn_p6_f32, ws.h_act, ws.tmp_loc);\n";
        if (has_wcycle) {
          os << "    if (k == (kK / 2) - 1) {\n"
             << "      poincare_b_only_inplace(ws.S, ws.tmp_loc, weights::flq_m_f32 + k * kD, weights::c_h_f32);\n"
             << "      wcycle_restrict_stem_cm(ws.S, weights::c_mac_f32, ws.M_cur);\n";
          emit_macro_valley("0", "kMacroKm / 2");
          os << "      wcycle_prolong_and_scale(ws.S, ws.T0, ws.M_cur, weights::flq_fb_f32, weights::c_h_f32, weights::s_a_f32[k + 1], weights::g_a_f32);\n"
             << "    } else if (k + 1 < kK) {\n"
             << "      poincare_b_and_scale<false>(ws.S, ws.T0, ws.tmp_loc, weights::flq_m_f32 + k * kD,\n"
             << "                                  weights::c_h_f32, weights::s_a_f32[k + 1], weights::g_a_f32);\n"
             << "    } else {\n"
             << "      poincare_b_only_inplace(ws.S, ws.tmp_loc, weights::flq_m_f32 + k * kD, weights::c_h_f32);\n"
             << "    }\n";
        } else {
          os << "    if (k + 1 < kK) {\n"
             << "      poincare_b_and_scale<false>(ws.S, ws.T0, ws.tmp_loc, weights::flq_m_f32 + k * kD,\n"
             << "                                  weights::c_h_f32, weights::s_a_f32[k + 1], weights::g_a_f32);\n"
             << "    } else {\n"
             << "      poincare_b_and_scale<true>(ws.S, nullptr, ws.tmp_loc, weights::flq_m_f32 + k * kD,\n"
             << "                                 weights::c_h_f32, 1.0f, weights::g_fin_f32);\n"
             << "    }\n";
        }
      } else {
        const std::string w24  = w8a24 ? "true" : "false";
        const std::string gfn  = w8a24 ? "gemm_vnni_w8a24" : "gemm_vnni_w8a8";
        const std::string qarg = w8a24 ? "ws.q_b2, ws.q_b1, ws.q_b0, ws.sx" : "ws.q_b2, ws.sx";
        os << "    // Sublayer A (AVX-VNNI INT8): DW5(U) -> VNNI W_pw + VNNI W_qkv(U) -> MHA -> VNNI W_o -> Fused SE+Poincare+Scale\n"
           << "    dw5_conv_cm(ws.T0, weights::W_dw5_i8, ws.tmp_loc);\n"
           << "    quantize_cm_to_vnni<" << w24 << ", kD, kDK4, false>(ws.tmp_loc, nullptr, ws.q_b2, ws.q_b1, ws.q_b0, ws.sx);\n"
           << "    " << gfn << "<kN, kDPad16, kDK4, 0>(" << qarg << ", weights::W_pw_vnni_i8, weights::W_pw_cs_i8, weights::W_pw_sc_i8, ws.rm_d);\n"
           << "    for (int d = 0; d < kD; ++d) {\n"
           << "      float* dst = ws.y_sp + d * kNPad;\n"
           << "      for (int sq = 0; sq < kN; ++sq) dst[sq] = ws.rm_d[sq * kDPad16 + d];\n"
           << "      for (int sq = kN; sq < kNPad; ++sq) dst[sq] = 0.0f;\n"
           << "    }\n"
           << "    quantize_cm_to_vnni<" << w24 << ", kD, kDK4, false>(ws.T0, nullptr, ws.q_b2, ws.q_b1, ws.q_b0, ws.sx);\n"
           << "    " << gfn << "<kN, kQkvPad16, kDK4, 0>(" << qarg << ", weights::W_qkv_vnni_i8, weights::W_qkv_cs_i8, weights::W_qkv_sc_i8, ws.rm_qkv);\n"
           << "    for (int c = 0; c < 3 * kDa; ++c) {\n"
           << "      float* dst = ws.qkv + c * kNPad;\n"
           << "      for (int sq = 0; sq < kN; ++sq) dst[sq] = ws.rm_qkv[sq * kQkvPad16 + c];\n"
           << "      for (int sq = kN; sq < kNPad; ++sq) dst[sq] = 0.0f;\n"
           << "    }\n"
           << "    " << mha_fn << "(ws.qkv, ws.qkv + kDa * kNPad, ws.qkv + 2 * kDa * kNPad, ws.o_raw);\n"
           << "    quantize_cm_to_vnni<" << w24 << ", kDa, kDaK4, false>(ws.o_raw, nullptr, ws.q_b2, ws.q_b1, ws.q_b0, ws.sx);\n"
           << "    " << gfn << "<kN, kDPad16, kDaK4, 0>(" << qarg << ", weights::W_o_vnni_i8, weights::W_o_cs_i8, weights::W_o_sc_i8, ws.rm_d);\n"
           << "    for (int d = 0; d < kD; ++d) {\n"
           << "      float* dst = ws.y_sp + d * kNPad;\n"
           << "      for (int sq = 0; sq < kN; ++sq) dst[sq] += ws.rm_d[sq * kDPad16 + d];\n"
           << "    }\n"
           << "    se_and_poincare_a_and_scale(ws.S, ws.T0, ws.y_sp, weights::W_se1_i8, weights::b_se1_i8,\n"
           << "                                weights::W_se2_i8, weights::b_se2_i8, weights::flq_a_i8 + k * kD,\n"
           << "                                weights::c_h_i8, weights::s_m_i8[k], weights::g_m_i8);\n\n"
           << "    // Sublayer B (AVX-VNNI INT8): VNNI SwiGLU(U, fused SiLU*up) -> VNNI W_dn -> Fused Floquet+Poincare+Scale\n"
           << "    quantize_cm_to_vnni<" << w24 << ", kD, kDK4, false>(ws.T0, nullptr, ws.q_b2, ws.q_b1, ws.q_b0, ws.sx);\n"
           << "    " << gfn << "<kN, kDffPad16, kDK4, 0>(" << qarg << ", weights::W_gate_vnni_i8, weights::W_gate_cs_i8, weights::W_gate_sc_i8, ws.h_gate);\n"
           << "    " << gfn << "<kN, kDffPad16, kDK4, 3>(" << qarg << ", weights::W_up_vnni_i8, weights::W_up_cs_i8, weights::W_up_sc_i8, ws.h_act, ws.h_gate);\n"
           << "    quantize_rm_to_vnni<" << w24 << ", kDff, kDffPad16, kDffK4>(ws.h_act, ws.q_b2, ws.q_b1, ws.q_b0, ws.sx);\n"
           << "    " << gfn << "<kN, kDPad16, kDffK4, 0>(" << qarg << ", weights::W_dn_vnni_i8, weights::W_dn_cs_i8, weights::W_dn_sc_i8, ws.rm_d);\n"
           << "    for (int d = 0; d < kD; ++d) {\n"
           << "      float* dst = ws.tmp_loc + d * kNPad;\n"
           << "      for (int sq = 0; sq < kN; ++sq) dst[sq] = ws.rm_d[sq * kDPad16 + d];\n"
           << "      for (int sq = kN; sq < kNPad; ++sq) dst[sq] = 0.0f;\n"
           << "    }\n";
        if (has_wcycle) {
          os << "    if (k == (kK / 2) - 1) {\n"
             << "      poincare_b_only_inplace(ws.S, ws.tmp_loc, weights::flq_m_i8 + k * kD, weights::c_h_i8);\n"
             << "      wcycle_restrict_stem_cm(ws.S, weights::c_mac_i8, ws.M_cur);\n";
          emit_macro_valley("0", "kMacroKm / 2");
          os << "      wcycle_prolong_and_scale(ws.S, ws.T0, ws.M_cur, weights::flq_fb_i8, weights::c_h_i8, weights::s_a_i8[k + 1], weights::g_a_i8);\n"
             << "    } else if (k + 1 < kK) {\n"
             << "      poincare_b_and_scale<false>(ws.S, ws.T0, ws.tmp_loc, weights::flq_m_i8 + k * kD,\n"
             << "                                  weights::c_h_i8, weights::s_a_i8[k + 1], weights::g_a_i8);\n"
             << "    } else {\n"
             << "      poincare_b_only_inplace(ws.S, ws.tmp_loc, weights::flq_m_i8 + k * kD, weights::c_h_i8);\n"
             << "    }\n";
        } else {
          os << "    if (k + 1 < kK) {\n"
             << "      poincare_b_and_scale<false>(ws.S, ws.T0, ws.tmp_loc, weights::flq_m_i8 + k * kD,\n"
             << "                                  weights::c_h_i8, weights::s_a_i8[k + 1], weights::g_a_i8);\n"
             << "    } else {\n"
             << "      poincare_b_and_scale<true>(ws.S, nullptr, ws.tmp_loc, weights::flq_m_i8 + k * kD,\n"
             << "                                 weights::c_h_i8, 1.0f, weights::g_fin_i8);\n"
             << "    }\n";
        }
      }
      if (has_wcycle) {
        os << "  }\n\n"
           << "  // W-Cycle Open Front: Restrict2 Drive -> Macro Valley 2 -> Unburied Thin Readout Prep!\n"
           << "  {\n"
           << "    wcycle_restrict_drive_cm(ws.S, ws.M_cur, weights::flq_r2_" << suf << ", weights::c_mac_" << suf << ");\n";
        emit_macro_valley("kMacroKm / 2", "kMacroKm");
        os << "    constexpr float kInvN = 1.0f / float(kN);\n"
           << "    constexpr float kInvM = 1.0f / float(kMacroM);\n"
           << "    for (int d = 0; d < kD; ++d) {\n"
           << "      const float gf  = weights::g_fin_" << suf << "[d];\n"
           << "      const float gpm = weights::g_pm_" << suf << "[d];\n"
           << "      const float gfm = weights::g_fin_mac_" << suf << "[d];\n"
           << "      float* srow     = ws.S + d * kNPad;\n"
           << "      const float* mr = ws.M_cur + d * kMacroMPad;\n"
           << "      float sum_x = 0.0f;\n"
           << "      for (int sq = 0; sq < kN; ++sq) {\n"
           << "        const float gx = gf * srow[sq];\n"
           << "        sum_x += gx;\n"
           << "        srow[sq] = std::fmaf(gpm, mr[weights::wcycle_reg_of[sq]], gx);\n"
           << "      }\n"
           << "      for (int sq = kN; sq < kNPad; ++sq) srow[sq] = 0.0f;\n"
           << "      float sum_m = 0.0f;\n"
           << "      for (int m = 0; m < kMacroM; ++m) sum_m += gfm * mr[m];\n"
           << "      ws.g_mean[d] = sum_x * kInvN;\n"
           << "      ws.g_std[d]  = sum_m * kInvM;\n"
           << "    }\n"
           << "  }\n";
      }
    } else {
      os << "  // S^2 Unit Normalization + Diagonal Reality Tether T_0 = b_mix + a_teth * S_0\n"
         << "  {\n"
         << "    const __m256 one = _mm256_set1_ps(1.0f);\n"
         << "    const __m256 eps = _mm256_set1_ps(1e-8f);\n"
         << "    for (int h = 0; h < kHSpin; ++h) {\n"
         << "      const __m256 at0 = _mm256_set1_ps(weights::a_teth_" << suf << "[h * 3 + 0]), bm0 = _mm256_set1_ps(weights::b_mix_" << suf << "[h * 3 + 0]);\n"
         << "      const __m256 at1 = _mm256_set1_ps(weights::a_teth_" << suf << "[h * 3 + 1]), bm1 = _mm256_set1_ps(weights::b_mix_" << suf << "[h * 3 + 1]);\n"
         << "      const __m256 at2 = _mm256_set1_ps(weights::a_teth_" << suf << "[h * 3 + 2]), bm2 = _mm256_set1_ps(weights::b_mix_" << suf << "[h * 3 + 2]);\n"
         << "      const float* xp0 = ws.tmp_loc + (h * 3 + 0) * kNPad;\n"
         << "      const float* xp1 = ws.tmp_loc + (h * 3 + 1) * kNPad;\n"
         << "      const float* xp2 = ws.tmp_loc + (h * 3 + 2) * kNPad;\n"
         << "      float* s0 = ws.S  + (h * 3 + 0) * kNPad; float* t0 = ws.T0 + (h * 3 + 0) * kNPad;\n"
         << "      float* s1 = ws.S  + (h * 3 + 1) * kNPad; float* t1 = ws.T0 + (h * 3 + 1) * kNPad;\n"
         << "      float* s2 = ws.S  + (h * 3 + 2) * kNPad; float* t2 = ws.T0 + (h * 3 + 2) * kNPad;\n"
         << "      for (int sq = 0; sq < kNPad; sq += 8) {\n"
         << "        const __m256 x0 = _mm256_load_ps(xp0 + sq);\n"
         << "        const __m256 x1 = _mm256_load_ps(xp1 + sq);\n"
         << "        const __m256 x2 = _mm256_load_ps(xp2 + sq);\n"
         << "        const __m256 inv = _mm256_div_ps(one, _mm256_sqrt_ps(_mm256_fmadd_ps(x0, x0, _mm256_fmadd_ps(x1, x1, _mm256_fmadd_ps(x2, x2, eps)))));\n"
         << "        const __m256 u0 = _mm256_mul_ps(x0, inv);\n"
         << "        const __m256 u1 = _mm256_mul_ps(x1, inv);\n"
         << "        const __m256 u2 = _mm256_mul_ps(x2, inv);\n"
         << "        _mm256_store_ps(s0 + sq, u0); _mm256_store_ps(s1 + sq, u1); _mm256_store_ps(s2 + sq, u2);\n"
         << "        _mm256_store_ps(t0 + sq, _mm256_fmadd_ps(at0, u0, bm0));\n"
         << "        _mm256_store_ps(t1 + sq, _mm256_fmadd_ps(at1, u1, bm1));\n"
         << "        _mm256_store_ps(t2 + sq, _mm256_fmadd_ps(at2, u2, bm2));\n"
         << "      }\n"
         << "      for (int sq = kN; sq < kNPad; ++sq) { s0[sq] = s1[sq] = s2[sq] = 0.0f; t0[sq] = t1[sq] = t2[sq] = 0.0f; }\n"
         << "    }\n"
         << "  }\n\n"
         << "  // Persistent K-Tick Fused Mobius S^2 Backbone (s & T0 stay 100% L1/L2 resident!)\n"
         << "  for (int k = 0; k < kK; ++k) {\n";

      if (!use_int8) {
        os << "    // Sublayer A: DW5(g_a folded) -> PW + QKV(g_a folded) -> MHA -> W_o (accum onto y_sp) -> Fused SE+Floquet+Mobius\n"
           << "    dw5_conv_cm(ws.S, weights::W_dw5_eff_f32, ws.tmp_loc);\n"
           << "    gemm_fp32_cm<kD, kD, kNPad, false, 0>(weights::W_pw_p6_f32, ws.tmp_loc, ws.y_sp);\n"
           << "    gemm_fp32_cm<3 * kDa, kD, kNPad, false, 0>(weights::W_qkv_eff_p6_f32, ws.S, ws.qkv);\n"
           << "    " << mha_fn << "(ws.qkv, ws.qkv + kDa * kNPad, ws.qkv + 2 * kDa * kNPad, ws.o_raw);\n"
           << "    gemm_fp32_cm<kD, kDa, kNPad, true, 0>(weights::W_o_p6_f32, ws.o_raw, ws.y_sp);\n"
           << "    se_and_mobius_a_inplace(ws.S, ws.y_sp, weights::W_se1_f32, weights::b_se1_f32,\n"
           << "                            weights::W_se2_f32, weights::b_se2_f32, weights::flq_a_f32 + k * kD);\n\n"
           << "    // Sublayer B: SwiGLU(g_m folded, fused SiLU*up) -> W_dn -> Fused Floquet+Tether+Mobius\n"
           << "    gemm_fp32_cm<kDff, kD, kNPad, false, 0>(weights::W_gate_eff_p6_f32, ws.S, ws.h_gate);\n"
           << "    gemm_fp32_cm<kDff, kD, kNPad, false, 3>(weights::W_up_eff_p6_f32, ws.S, ws.h_act, ws.h_gate);\n"
           << "    gemm_fp32_cm<kD, kDff, kNPad, false, 0>(weights::W_dn_p6_f32, ws.h_act, ws.tmp_loc);\n"
           << "    mobius_b_inplace(ws.S, ws.tmp_loc, ws.T0, weights::flq_m_f32 + k * kD);\n";
      } else {
        const std::string w24  = w8a24 ? "true" : "false";
        const std::string gfn  = w8a24 ? "gemm_vnni_w8a24" : "gemm_vnni_w8a8";
        const std::string qarg = w8a24 ? "ws.q_b2, ws.q_b1, ws.q_b0, ws.sx" : "ws.q_b2, ws.sx";
        os << "    // Sublayer A (AVX-VNNI INT8): DW5 -> VNNI W_pw + VNNI W_qkv(fused g_a) -> MHA -> VNNI W_o -> Fused SE+Mobius\n"
           << "    dw5_conv_cm(ws.S, weights::W_dw5_eff_i8, ws.tmp_loc);\n"
           << "    quantize_cm_to_vnni<" << w24 << ", kD, kDK4, false>(ws.tmp_loc, nullptr, ws.q_b2, ws.q_b1, ws.q_b0, ws.sx);\n"
           << "    " << gfn << "<kN, kDPad16, kDK4, 0>(" << qarg << ", weights::W_pw_vnni_i8, weights::W_pw_cs_i8, weights::W_pw_sc_i8, ws.rm_d);\n"
           << "    for (int d = 0; d < kD; ++d) {\n"
           << "      float* dst = ws.y_sp + d * kNPad;\n"
           << "      for (int sq = 0; sq < kN; ++sq) dst[sq] = ws.rm_d[sq * kDPad16 + d];\n"
           << "      for (int sq = kN; sq < kNPad; ++sq) dst[sq] = 0.0f;\n"
           << "    }\n"
           << "    quantize_cm_to_vnni<" << w24 << ", kD, kDK4, true>(ws.S, weights::g_a_i8, ws.q_b2, ws.q_b1, ws.q_b0, ws.sx);\n"
           << "    " << gfn << "<kN, kQkvPad16, kDK4, 0>(" << qarg << ", weights::W_qkv_vnni_i8, weights::W_qkv_cs_i8, weights::W_qkv_sc_i8, ws.rm_qkv);\n"
           << "    for (int c = 0; c < 3 * kDa; ++c) {\n"
           << "      float* dst = ws.qkv + c * kNPad;\n"
           << "      for (int sq = 0; sq < kN; ++sq) dst[sq] = ws.rm_qkv[sq * kQkvPad16 + c];\n"
           << "      for (int sq = kN; sq < kNPad; ++sq) dst[sq] = 0.0f;\n"
           << "    }\n"
           << "    " << mha_fn << "(ws.qkv, ws.qkv + kDa * kNPad, ws.qkv + 2 * kDa * kNPad, ws.o_raw);\n"
           << "    quantize_cm_to_vnni<" << w24 << ", kDa, kDaK4, false>(ws.o_raw, nullptr, ws.q_b2, ws.q_b1, ws.q_b0, ws.sx);\n"
           << "    " << gfn << "<kN, kDPad16, kDaK4, 0>(" << qarg << ", weights::W_o_vnni_i8, weights::W_o_cs_i8, weights::W_o_sc_i8, ws.rm_d);\n"
           << "    for (int d = 0; d < kD; ++d) {\n"
           << "      float* dst = ws.y_sp + d * kNPad;\n"
           << "      for (int sq = 0; sq < kN; ++sq) dst[sq] += ws.rm_d[sq * kDPad16 + d];\n"
           << "    }\n"
           << "    se_and_mobius_a_inplace(ws.S, ws.y_sp, weights::W_se1_i8, weights::b_se1_i8,\n"
           << "                            weights::W_se2_i8, weights::b_se2_i8, weights::flq_a_i8 + k * kD);\n\n"
           << "    // Sublayer B (AVX-VNNI INT8): VNNI SwiGLU(fused g_m & SiLU*up) -> VNNI W_dn -> Fused Floquet+Tether+Mobius\n"
           << "    quantize_cm_to_vnni<" << w24 << ", kD, kDK4, true>(ws.S, weights::g_m_i8, ws.q_b2, ws.q_b1, ws.q_b0, ws.sx);\n"
           << "    " << gfn << "<kN, kDffPad16, kDK4, 0>(" << qarg << ", weights::W_gate_vnni_i8, weights::W_gate_cs_i8, weights::W_gate_sc_i8, ws.h_gate);\n"
           << "    " << gfn << "<kN, kDffPad16, kDK4, 3>(" << qarg << ", weights::W_up_vnni_i8, weights::W_up_cs_i8, weights::W_up_sc_i8, ws.h_act, ws.h_gate);\n"
           << "    quantize_rm_to_vnni<" << w24 << ", kDff, kDffPad16, kDffK4>(ws.h_act, ws.q_b2, ws.q_b1, ws.q_b0, ws.sx);\n"
           << "    " << gfn << "<kN, kDPad16, kDffK4, 0>(" << qarg << ", weights::W_dn_vnni_i8, weights::W_dn_cs_i8, weights::W_dn_sc_i8, ws.rm_d);\n"
           << "    for (int d = 0; d < kD; ++d) {\n"
           << "      float* dst = ws.tmp_loc + d * kNPad;\n"
           << "      for (int sq = 0; sq < kN; ++sq) dst[sq] = ws.rm_d[sq * kDPad16 + d];\n"
           << "      for (int sq = kN; sq < kNPad; ++sq) dst[sq] = 0.0f;\n"
           << "    }\n"
           << "    mobius_b_inplace(ws.S, ws.tmp_loc, ws.T0, weights::flq_m_i8 + k * kD);\n";
      }
    }

    if (!has_wcycle) {
      os << "  }\n\n"
         << "  // Final Elementwise Unit-RMS Scaling (already fused into final tick for PoincareH3!) + Global Mean & Std\n"
         << "  {\n"
         << "    constexpr float kInvN = 1.0f / float(kN);\n"
         << "    for (int d = 0; d < kD; ++d) {\n"
         << "      float* row = ws.S + d * kNPad;\n";
      if (!is_poincare) {
        os << "      const __m256 vg = _mm256_set1_ps(weights::g_fin_" << suf << "[d]);\n"
           << "      for (int sq = 0; sq < kNPad; sq += 8) _mm256_store_ps(row + sq, _mm256_mul_ps(_mm256_load_ps(row + sq), vg));\n"
           << "      for (int sq = kN; sq < kNPad; ++sq) row[sq] = 0.0f;\n";
      }
      os << "      __m256 vsum = _mm256_setzero_ps();\n"
         << "      int sq = 0;\n"
         << "      for (; sq + 8 <= kN; sq += 8) vsum = _mm256_add_ps(vsum, _mm256_load_ps(row + sq));\n"
         << "      float mu = hsum256_ps(vsum);\n"
         << "      for (; sq < kN; ++sq) mu += row[sq];\n"
         << "      mu *= kInvN;\n"
         << "      const __m256 vmu = _mm256_set1_ps(mu);\n"
         << "      __m256 vvar = _mm256_setzero_ps();\n"
         << "      sq = 0;\n"
         << "      for (; sq + 8 <= kN; sq += 8) {\n"
         << "        const __m256 df = _mm256_sub_ps(_mm256_load_ps(row + sq), vmu);\n"
         << "        vvar = _mm256_fmadd_ps(df, df, vvar);\n"
         << "      }\n"
         << "      float var = hsum256_ps(vvar);\n"
         << "      for (; sq < kN; ++sq) { const float df = row[sq] - mu; var += df * df; }\n"
         << "      ws.g_mean[d] = mu;\n"
         << "      ws.g_std[d]  = std::sqrt(var * kInvN + 1e-6f);\n"
         << "    }\n"
         << "  }\n";
    }

    // Value / WDL Readout
    if (sp.val_head_mode == 1) {
      os << "\n  if (out_val || out_mar) {\n"
         << "    constexpr int kFeat = 2 * kD + kCIn;\n"
         << "    float z[3]{};\n"
         << "    for (int k = 0; k < 3; ++k) {\n"
         << "      const float* wk = weights::W_wdl_" << suf << " + k * kFeat;\n"
         << "      float acc = weights::b_wdl_" << suf << "[k];\n"
         << "      for (int d = 0; d < kD; ++d) acc += wk[d] * ws.g_mean[d] + wk[kD + d] * ws.g_std[d];\n"
         << "      for (int c = 0; c < kCIn; ++c) acc += wk[2 * kD + c] * ws.gap[c];\n"
         << "      z[k] = acc;\n"
         << "    }\n"
         << "    const float mx = std::max(z[0], std::max(z[1], z[2]));\n"
         << "    const float e0 = std::exp(z[0] - mx), e1 = std::exp(z[1] - mx), e2 = std::exp(z[2] - mx);\n"
         << "    const float inv = 1.0f / (e0 + e1 + e2);\n"
         << "    if (out_val) *out_val = (e0 - e2) * inv;\n"
         << "    if (out_mar) *out_mar = e1 * inv;\n"
         << "  }\n";
    } else if (sp.val_head_mode == 2) {
      os << "\n  if (out_val || out_mar) {\n"
         << "    constexpr int kFeat = 2 * kD + kCIn;\n"
         << "    float hv[kValHid];\n"
         << "    for (int j = 0; j < kValHid; ++j) {\n"
         << "      const float* wj = weights::W_vh_" << suf << " + j * kFeat;\n"
         << "      float acc = weights::b_vh_" << suf << "[j];\n"
         << "      for (int d = 0; d < kD; ++d) acc += wj[d] * ws.g_mean[d] + wj[kD + d] * ws.g_std[d];\n"
         << "      for (int c = 0; c < kCIn; ++c) acc += wj[2 * kD + c] * ws.gap[c];\n"
         << "      hv[j] = acc / (1.0f + std::exp(-acc));\n"
         << "    }\n"
         << "    float z[3]{};\n"
         << "    for (int k = 0; k < 3; ++k) {\n"
         << "      const float* wk = weights::W_wdl_" << suf << " + k * kValHid;\n"
         << "      float acc = weights::b_wdl_" << suf << "[k];\n"
         << "      for (int j = 0; j < kValHid; ++j) acc += wk[j] * hv[j];\n"
         << "      z[k] = acc;\n"
         << "    }\n"
         << "    const float mx = std::max(z[0], std::max(z[1], z[2]));\n"
         << "    const float e0 = std::exp(z[0] - mx), e1 = std::exp(z[1] - mx), e2 = std::exp(z[2] - mx);\n"
         << "    const float inv = 1.0f / (e0 + e1 + e2);\n"
         << "    if (out_val) *out_val = (e0 - e2) * inv;\n"
         << "    if (out_mar) *out_mar = e1 * inv;\n"
         << "  }\n";
    } else {
      os << "\n  if (out_val) {\n"
         << "    float vr = weights::b_val_" << suf << "[0];\n"
         << "    for (int d = 0; d < kD; ++d) vr += weights::W_val_mean_" << suf << "[d] * ws.g_mean[d] + weights::W_val_std_" << suf << "[d] * ws.g_std[d];\n"
         << "    for (int c = 0; c < kCIn; ++c) vr += weights::W_val_gap_" << suf << "[c] * ws.gap[c];\n"
         << "    *out_val = std::tanh(vr);\n"
         << "  }\n"
         << "  if (out_mar) {\n"
         << "    float mr = weights::b_mar_" << suf << "[0];\n"
         << "    for (int d = 0; d < kD; ++d) mr += weights::W_mar_mean_" << suf << "[d] * ws.g_mean[d] + weights::W_mar_std_" << suf << "[d] * ws.g_std[d];\n"
         << "    for (int c = 0; c < kCIn; ++c) mr += weights::W_mar_gap_" << suf << "[c] * ws.gap[c];\n"
         << "    *out_mar = std::tanh(mr);\n"
         << "  }\n";
    }

    // Promo Readout
    if (n_promo > 0) {
      if (sp.promo_mode == 1) {
        os << "\n  if (out_promo) {\n"
           << "    constexpr int kFeat = 2 * kD + kCIn;\n"
           << "    float glob_p[kNPromo];\n"
           << "    for (int p = 0; p < kNPromo; ++p) {\n"
           << "      const float* wp = weights::W_promo_" << suf << " + p * kFeat;\n"
           << "      float pr = weights::b_promo_" << suf << "[p];\n"
           << "      for (int d = 0; d < kD; ++d) pr += wp[d] * ws.g_mean[d] + wp[kD + d] * ws.g_std[d];\n"
           << "      for (int c = 0; c < kCIn; ++c) pr += wp[2 * kD + c] * ws.gap[c];\n"
           << "      glob_p[p] = pr;\n"
           << "    }\n"
           << "    for (int p = 0; p < kNPromo; ++p) {\n"
           << "      const float* wf = weights::W_promo_from_" << suf << " + p * kD;\n"
           << "      const float* wt = weights::W_promo_to_" << suf << " + p * kD;\n"
           << "      const __m256 vglob = _mm256_set1_ps(glob_p[p]);\n"
           << "      alignas(32) float pf_buf[kNPad], pt_buf[kNPad];\n"
           << "      for (int sq = 0; sq < kNPad; sq += 8) {\n"
           << "        __m256 af = _mm256_setzero_ps(), at = vglob;\n"
           << "        for (int d = 0; d < kD; ++d) {\n"
           << "          const __m256 sd = _mm256_load_ps(ws.S + d * kNPad + sq);\n"
           << "          af = _mm256_fmadd_ps(_mm256_set1_ps(wf[d]), sd, af);\n"
           << "          at = _mm256_fmadd_ps(_mm256_set1_ps(wt[d]), sd, at);\n"
           << "        }\n"
           << "        _mm256_store_ps(pf_buf + sq, af); _mm256_store_ps(pt_buf + sq, at);\n"
           << "      }\n"
           << "      for (int sq = 0; sq < kN; ++sq) {\n"
           << "        out_promo[sq * kNPromo + p] = pf_buf[sq];\n"
           << "        out_promo[(kN + sq) * kNPromo + p] = pt_buf[sq];\n"
           << "      }\n"
           << "    }\n"
           << "  }\n";
      } else {
        os << "\n  if (out_promo) {\n"
           << "    constexpr int kFeat = 2 * kD + kCIn;\n"
           << "    for (int p = 0; p < kNPromo; ++p) {\n"
           << "      const float* wp = weights::W_promo_" << suf << " + p * kFeat;\n"
           << "      float pr = weights::b_promo_" << suf << "[p];\n"
           << "      for (int d = 0; d < kD; ++d) pr += wp[d] * ws.g_mean[d] + wp[kD + d] * ws.g_std[d];\n"
           << "      for (int c = 0; c < kCIn; ++c) pr += wp[2 * kD + c] * ws.gap[c];\n"
           << "      out_promo[p] = pr;\n"
           << "    }\n"
           << "  }\n";
      }
    } else {
      os << "  (void)out_promo;\n";
    }

    // Policy Readout
    if (pol_mode == 2) {
      os << "\n  if (out_logits) {\n"
         << "    alignas(64) float qf[kPolRank * kNPad], kt[kPolRank * kNPad];\n"
         << "    alignas(64) float bf[kNPad], bt[kNPad];\n"
         << "    gemm_fp32_cm<kPolRank, kD, kNPad, false, 0>(weights::W_from_p6_" << suf << ", ws.S, qf);\n"
         << "    gemm_fp32_cm<kPolRank, kD, kNPad, false, 0>(weights::W_to_sc_p6_" << suf << ", ws.S, kt);\n"
         << "    for (int sq = 0; sq < kNPad; sq += 8) {\n"
         << "      __m256 abf = _mm256_setzero_ps(), abt = _mm256_setzero_ps();\n"
         << "      for (int d = 0; d < kD; ++d) {\n"
         << "        const __m256 sd = _mm256_load_ps(ws.S + d * kNPad + sq);\n"
         << "        abf = _mm256_fmadd_ps(_mm256_set1_ps(weights::W_bf_" << suf << "[d]), sd, abf);\n"
         << "        abt = _mm256_fmadd_ps(_mm256_set1_ps(weights::W_bt_" << suf << "[d]), sd, abt);\n"
         << "      }\n"
         << "      _mm256_store_ps(bf + sq, abf); _mm256_store_ps(bt + sq, abt);\n"
         << "    }\n"
         << "    for (int fr = 0; fr < kN; ++fr) {\n"
         << "      const __m256 vbf = _mm256_set1_ps(bf[fr]);\n"
         << "      float* dst = out_logits + fr * kN;\n"
         << "      for (int to = 0; to < kN; to += 8) {\n"
         << "        __m256 acc = _mm256_add_ps(vbf, _mm256_load_ps(bt + to));\n"
         << "        for (int p = 0; p < kPolRank; ++p) {\n"
         << "          acc = _mm256_fmadd_ps(_mm256_set1_ps(qf[p * kNPad + fr]), _mm256_load_ps(kt + p * kNPad + to), acc);\n"
         << "        }\n"
         << "        _mm256_storeu_ps(dst + to, acc);\n"
         << "      }\n"
         << "    }\n"
         << "  }\n";
    } else {
      os << "\n  if (out_logits) {\n"
         << "    alignas(32) float w_eff[kD];\n"
         << "    for (int d = 0; d < kD; ++d) w_eff[d] = weights::W_pol_" << suf << "[d];\n"
         << "    for (int r = 0; r < kPolRank; ++r) {\n"
         << "      float ctx_r = 0.0f;\n"
         << "      for (int c = 0; c < kCIn; ++c) ctx_r += weights::V_gap_" << suf << "[r * kCIn + c] * ws.gap[c];\n"
         << "      const float* vp = weights::V_pol_" << suf << " + r * kD;\n"
         << "      for (int d = 0; d < kD; ++d) ctx_r += vp[d] * ws.g_mean[d];\n"
         << "      const float* up = weights::U_pol_" << suf << " + r * kD;\n"
         << "      for (int d = 0; d < kD; ++d) w_eff[d] += ctx_r * up[d];\n"
         << "    }\n"
         << "    const __m256 vbpol = _mm256_set1_ps(weights::b_pol_" << suf << "[0]);\n"
         << "    alignas(32) float tmp_lg[kNPad];\n"
         << "    for (int sq = 0; sq < kNPad; sq += 8) {\n"
         << "      __m256 acc = vbpol;\n"
         << "      for (int d = 0; d < kD; ++d) {\n"
         << "        acc = _mm256_fmadd_ps(_mm256_set1_ps(w_eff[d]), _mm256_load_ps(ws.S + d * kNPad + sq), acc);\n"
         << "      }\n"
         << "      _mm256_store_ps(tmp_lg + sq, acc);\n"
         << "    }\n"
         << "    std::memcpy(out_logits, tmp_lg, size_t(kN) * sizeof(float));\n";
      if (pol_mode == 1) {
        os << "    float lpass = weights::b_pass_" << suf << "[0];\n"
           << "    for (int c = 0; c < kCIn; ++c) lpass += weights::W_pass_gap_" << suf << "[c] * ws.gap[c];\n"
           << "    for (int d = 0; d < kD; ++d) lpass += weights::W_pass_" << suf << "[d] * ws.g_mean[d];\n"
           << "    out_logits[kN] = lpass;\n";
      }
      os << "  }\n";
    }
    os << "}\n";
  };

  emit_eval_single("fp32",      false, false);
  emit_eval_single("int8",      true,  true);
  emit_eval_single("int8_fast", true,  false);

  // Public API & Drop-in IEvaluator
  os << R"(
}  // namespace detail

inline void EvalSingle(const float* x_planes, float* out_logits, float* out_val,
                       float* out_mar = nullptr, float* out_promo = nullptr) noexcept {
  detail::eval_single_fp32<float>(x_planes, out_logits, out_val, out_mar, out_promo);
}
inline void EvalSingle(const uint8_t* x_planes, float* out_logits, float* out_val,
                       float* out_mar = nullptr, float* out_promo = nullptr) noexcept {
  detail::eval_single_fp32<uint8_t>(x_planes, out_logits, out_val, out_mar, out_promo);
}
inline void EvalSingleINT8(const float* x_planes, float* out_logits, float* out_val,
                           float* out_mar = nullptr, float* out_promo = nullptr) noexcept {
  detail::eval_single_int8<float>(x_planes, out_logits, out_val, out_mar, out_promo);
}
inline void EvalSingleINT8(const uint8_t* x_planes, float* out_logits, float* out_val,
                           float* out_mar = nullptr, float* out_promo = nullptr) noexcept {
  detail::eval_single_int8<uint8_t>(x_planes, out_logits, out_val, out_mar, out_promo);
}
inline void EvalSingleINT8_FP16ODE(const float* x_planes, float* out_logits, float* out_val,
                                   float* out_mar = nullptr, float* out_promo = nullptr) noexcept {
  detail::eval_single_int8<float>(x_planes, out_logits, out_val, out_mar, out_promo);
}
inline void EvalSingleINT8_FP16ODE(const uint8_t* x_planes, float* out_logits, float* out_val,
                                   float* out_mar = nullptr, float* out_promo = nullptr) noexcept {
  detail::eval_single_int8<uint8_t>(x_planes, out_logits, out_val, out_mar, out_promo);
}
inline void EvalSingleINT8Fast(const float* x_planes, float* out_logits, float* out_val,
                               float* out_mar = nullptr, float* out_promo = nullptr) noexcept {
  detail::eval_single_int8_fast<float>(x_planes, out_logits, out_val, out_mar, out_promo);
}
inline void EvalSingleINT8Fast(const uint8_t* x_planes, float* out_logits, float* out_val,
                               float* out_mar = nullptr, float* out_promo = nullptr) noexcept {
  detail::eval_single_int8_fast<uint8_t>(x_planes, out_logits, out_val, out_mar, out_promo);
}

template <typename InputT>
inline void EvalBatchGeneric(const InputT* x_planes, int B,
                             float* out_logits, float* out_val,
                             float* out_mar = nullptr, float* out_promo = nullptr,
                             Precision prec = Precision::kFP32,
                             int num_threads = 1) {
  if (B <= 0) return;
  auto run_one = [&](int b) noexcept {
    const InputT* xp = x_planes + size_t(b) * (kCIn * kN);
    float* lg = out_logits ? (out_logits + size_t(b) * kNActions) : nullptr;
    float* vl = out_val    ? (out_val + b) : nullptr;
    float* mr = out_mar    ? (out_mar + b) : nullptr;
    float* pr = (out_promo && kPromoFloats > 0) ? (out_promo + size_t(b) * kPromoFloats) : nullptr;
    if (prec == Precision::kFP32) {
      detail::eval_single_fp32<InputT>(xp, lg, vl, mr, pr);
    } else if (prec == Precision::kINT8_VNNI || prec == Precision::kINT8_FP16ODE) {
      detail::eval_single_int8<InputT>(xp, lg, vl, mr, pr);
    } else {
      detail::eval_single_int8_fast<InputT>(xp, lg, vl, mr, pr);
    }
  };
  if (B == 1) { run_one(0); return; }
  const int nt = std::min(B, std::max(1, num_threads));
  if (nt <= 1) { for (int b = 0; b < B; ++b) run_one(b); return; }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nt - 1));
  for (int t = 1; t < nt; ++t) {
    const int b0 = (B * t) / nt;
    const int b1 = (B * (t + 1)) / nt;
    pool.emplace_back([&, b0, b1]() noexcept {
      for (int b = b0; b < b1; ++b) run_one(b);
    });
  }
  const int b1_main = B / nt;
  for (int b = 0; b < b1_main; ++b) run_one(b);
  for (auto& th : pool) th.join();
}

inline void EvalBatch(const float* x_planes, int B, float* out_logits, float* out_val,
                      float* out_mar = nullptr, float* out_promo = nullptr, int num_threads = 1) {
  EvalBatchGeneric<float>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kFP32, num_threads);
}
inline void EvalBatch(const uint8_t* x_planes, int B, float* out_logits, float* out_val,
                      float* out_mar = nullptr, float* out_promo = nullptr, int num_threads = 1) {
  EvalBatchGeneric<uint8_t>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kFP32, num_threads);
}
inline void EvalBatchINT8(const float* x_planes, int B, float* out_logits, float* out_val,
                          float* out_mar = nullptr, float* out_promo = nullptr, int num_threads = 1) {
  EvalBatchGeneric<float>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kINT8_VNNI, num_threads);
}
inline void EvalBatchINT8(const uint8_t* x_planes, int B, float* out_logits, float* out_val,
                          float* out_mar = nullptr, float* out_promo = nullptr, int num_threads = 1) {
  EvalBatchGeneric<uint8_t>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kINT8_VNNI, num_threads);
}
inline void EvalBatchINT8_FP16ODE(const float* x_planes, int B, float* out_logits, float* out_val,
                                  float* out_mar = nullptr, float* out_promo = nullptr, int num_threads = 1) {
  EvalBatchGeneric<float>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kINT8_FP16ODE, num_threads);
}
inline void EvalBatchINT8_FP16ODE(const uint8_t* x_planes, int B, float* out_logits, float* out_val,
                                  float* out_mar = nullptr, float* out_promo = nullptr, int num_threads = 1) {
  EvalBatchGeneric<uint8_t>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kINT8_FP16ODE, num_threads);
}
inline void EvalBatchINT8Fast(const float* x_planes, int B, float* out_logits, float* out_val,
                              float* out_mar = nullptr, float* out_promo = nullptr, int num_threads = 1) {
  EvalBatchGeneric<float>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kINT8_VNNI_FAST, num_threads);
}
inline void EvalBatchINT8Fast(const uint8_t* x_planes, int B, float* out_logits, float* out_val,
                              float* out_mar = nullptr, float* out_promo = nullptr, int num_threads = 1) {
  EvalBatchGeneric<uint8_t>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kINT8_VNNI_FAST, num_threads);
}

class Evaluator final : public spinor_turbo::IEvaluator {
 public:
  explicit Evaluator(Precision prec = Precision::kINT8_VNNI, int num_threads = 1, int max_batch = 64)
      : prec_(prec), num_threads_(std::max(1, num_threads)) {
    spec_.game_id     = kGameId;
    spec_.policy_mode = kPolicyMode;
    spec_.R           = kR;
    spec_.C           = kC;
    spec_.N           = kN;
    spec_.C_in        = kCIn;
    spec_.n_actions   = kNActions;
    spec_.n_promo     = kNPromo;
    spec_.promo_mode  = kPromoMode;
    spec_.pol_rank    = kPolRank;
    spec_.max_batch   = max_batch;
  }

  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override {
)";
  const std::string arch_tag = sp.IsPoincareWCycleL2() ? "WCycleL2"
                             : (sp.IsPoincareWCycle()  ? "WCycle"
                             : (sp.IsPoincareH3()      ? "PoincareH3" : "MobiusS2"));
  os << "    if (prec_ == Precision::kFP32) return \"AVX2-FMA-" << arch_tag << "-FP32-" << tag << "\";\n"
     << "    if (prec_ == Precision::kINT8_VNNI || prec_ == Precision::kINT8_FP16ODE) return \"AVX-VNNI-" << arch_tag << "-INT8-" << tag << "\";\n"
     << "    return \"AVX-VNNI-" << arch_tag << "-W8A8-" << tag << "\";\n"
     << "  }\n\n"
     << "  void EvalBatch(const uint8_t* planes_u8, int B,\n"
     << "                 float* out_logits, float* out_val,\n"
     << "                 float* out_mar = nullptr, float* out_promo = nullptr) override {\n"
     << "    EvalBatchGeneric<uint8_t>(planes_u8, B, out_logits, out_val, out_mar, out_promo, prec_, num_threads_);\n"
     << "  }\n\n"
     << "  void EvalBatchFloat(const float* planes_f32, int B,\n"
     << "                      float* out_logits, float* out_val,\n"
     << "                      float* out_mar = nullptr, float* out_promo = nullptr) override {\n"
     << "    EvalBatchGeneric<float>(planes_f32, B, out_logits, out_val, out_mar, out_promo, prec_, num_threads_);\n"
     << "  }\n\n"
     << " private:\n"
     << "  Precision prec_ = Precision::kINT8_VNNI;\n"
     << "  int num_threads_ = 1;\n"
     << "  EvalSpec spec_{};\n"
     << "};\n\n"
     << "}  // namespace " << ns << "\n"
     << "}  // namespace spinor_turbo\n";

  return os.str();
}

static std::string GenerateTiledRuntimeHeader(const UnifiedModelIR& ir,
                                              const ScaleRegimePlan& plan,
                                              const std::string& tag) {
  const auto& sp = ir.spec;
  const auto& g  = sp.game;
  const std::string ns = "avx2_" + tag;
  const std::string base_name = std::filesystem::path(ir.ckpt_path).filename().string();
  std::ostringstream os;
  os << "#pragma once\n\n"
     << "// =============================================================================\n"
     << "// SpinorFlow v2 :: Auto-Lowered Regime 2 Multi-Scale Tiled CPU Wrapper\n"
     << "//   Generated by spinor_ir_compiler (--mode auto / tiled-runtime)\n"
     << "//   Model      : " << base_name << " (" << sp.ArchName() << ", L=" << sp.L << ", K=" << sp.K << ")\n"
     << "//   Geometry   : " << g.R << "x" << g.C << " (N=" << g.N << ", C_in=" << g.C_in << ")\n"
     << "//   Dimensions : D=" << sp.D << ", H=" << sp.H << ", dh=" << sp.HeadDim() << ", d_ff=" << sp.d_ff << "\n"
     << "//   Footprint  : " << ir.total_params << " params (" << (double(ir.total_int8_bytes) / 1024.0) << " KiB INT8)\n"
     << "//   GPU Regime : " << GpuRegimeName(plan.gpu_regime) << " (SMEM=" << plan.single_cta_smem_bytes << " B)\n"
     << "//   CPU Regime : " << CpuRegimeName(plan.cpu_regime)
     << " (MC=" << plan.cpu_tile_mc << ", NC=" << plan.cpu_tile_nc << ", KC=" << plan.cpu_tile_kc << ")\n"
     << "//   Rationale  : Avoids multi-MB ASCII constexpr header blowup; streams binary\n"
     << "//                `.ctrl1` weights into L1/L2 cache-blocked CpuTiledEngine.\n"
     << "// =============================================================================\n\n"
     << "#include \"spinorflow/cpu_tiled_engine.h\"\n"
     << "#include \"spinorflow/ir.h\"\n\n"
     << "#include <memory>\n"
     << "#include <string>\n\n"
     << "namespace spinor_turbo {\n"
     << "namespace " << ns << " {\n\n"
     << "inline constexpr const char* kTag        = \"" << tag << "\";\n"
     << "inline constexpr uint32_t    kCtrlType   = " << sp.ctrl_type << "u;\n"
     << "inline constexpr int         kLayers     = " << sp.L << ";\n"
     << "inline constexpr int         kTicks      = " << sp.K << ";\n"
     << "inline constexpr int         kR          = " << g.R << ";\n"
     << "inline constexpr int         kC          = " << g.C << ";\n"
     << "inline constexpr int         kN          = " << g.N << ";\n"
     << "inline constexpr int         kD          = " << sp.D << ";\n"
     << "inline constexpr int         kTileMC     = " << plan.cpu_tile_mc << ";\n"
     << "inline constexpr int         kTileNC     = " << plan.cpu_tile_nc << ";\n"
     << "inline constexpr int         kTileKC     = " << plan.cpu_tile_kc << ";\n"
     << "inline constexpr bool        kIsRegime2  = true;\n\n"
     << "enum class Precision : int { kFP32 = 0, kINT8_VNNI = 1, kINT8_FP16ODE = 2, kINT8_VNNI_FAST = 3 };\n\n"
     << "class Evaluator final : public spinor_turbo::IEvaluator {\n"
     << " public:\n"
     << "  explicit Evaluator(const std::string& ckpt_path,\n"
     << "                     Precision prec = Precision::kINT8_VNNI,\n"
     << "                     int num_threads = 1, int max_batch = 64)\n"
     << "      : ir_(LoadUnifiedCtrl1(ckpt_path)),\n"
     << "        eng_(ir_, (prec == Precision::kFP32) ? TiledCpuPrecision::kFP32 : TiledCpuPrecision::kINT8_EXACT,\n"
     << "             num_threads, max_batch) {}\n\n"
     << "  const EvalSpec& Spec() const override { return eng_.Spec(); }\n"
     << "  const char* BackendName() const override { return eng_.BackendName(); }\n"
     << "  const UnifiedModelIR& IR() const noexcept { return ir_; }\n\n"
     << "  void EvalBatch(const uint8_t* planes_u8, int B,\n"
     << "                 float* out_logits, float* out_val,\n"
     << "                 float* out_mar = nullptr, float* out_promo = nullptr) override {\n"
     << "    eng_.EvalBatch(planes_u8, B, out_logits, out_val, out_mar, out_promo);\n"
     << "  }\n\n"
     << "  void EvalBatchFloat(const float* planes_f32, int B,\n"
     << "                      float* out_logits, float* out_val,\n"
     << "                      float* out_mar = nullptr, float* out_promo = nullptr) override {\n"
     << "    eng_.EvalBatchFloat(planes_f32, B, out_logits, out_val, out_mar, out_promo);\n"
     << "  }\n\n"
     << " private:\n"
     << "  UnifiedModelIR ir_;\n"
     << "  CpuTiledEngine eng_;\n"
     << "};\n\n"
     << "}  // namespace " << ns << "\n"
     << "}  // namespace spinor_turbo\n";
  return os.str();
}

#endif  // SPINORFLOW_HAS_V2_CTRL1

}  // namespace

int main(int argc, char** argv) {
  std::string ckpt_path, tag, out_path, adapt_game, fusion_preset;
  std::string pdec1_path, b128_path, llglab_path;
  std::string emit_avx2_path, emit_ptx_path, plan_out_path, autotune_json_path;
  std::string mode = "auto";
  std::string gpu_arch = "sm_89";
  std::string cpu_isa = "avx2_fma_vnni";
  std::string ptx_deq_mode = "auto";
  uint64_t autotune_budget = 120000u;
  bool do_autotune = false;
  bool plan_only = false;
  bool quiet = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--ckpt" && i + 1 < argc)                      ckpt_path = argv[++i];
    else if (a == "--name" && i + 1 < argc)                 tag = argv[++i];
    else if (a == "--out" && i + 1 < argc)                  out_path = argv[++i];
    else if (a == "--adapt-game" && i + 1 < argc)           adapt_game = argv[++i];
    else if (a == "--mode" && i + 1 < argc)                 mode = argv[++i];
    else if (a == "--gpu-arch" && i + 1 < argc)             gpu_arch = argv[++i];
    else if (a == "--cpu-isa" && i + 1 < argc)              cpu_isa = argv[++i];
    else if ((a == "--preset" || a == "--fusion-preset") && i + 1 < argc) fusion_preset = argv[++i];
    else if (a == "--pdec1" && i + 1 < argc)                pdec1_path = argv[++i];
    else if (a == "--b128" && i + 1 < argc)                 b128_path = argv[++i];
    else if (a == "--llglab" && i + 1 < argc)               llglab_path = argv[++i];
    else if (a == "--autotune")                             do_autotune = true;
    else if (a == "--autotune-budget" && i + 1 < argc)      autotune_budget = std::strtoull(argv[++i], nullptr, 10);
    else if (a == "--autotune-json" && i + 1 < argc)        autotune_json_path = argv[++i];
    else if (a == "--emit-avx2" && i + 1 < argc)            emit_avx2_path = argv[++i];
    else if (a == "--emit-ptx" && i + 1 < argc)             emit_ptx_path = argv[++i];
    else if (a == "--ptx-deq-mode" && i + 1 < argc)         ptx_deq_mode = argv[++i];
    else if (a == "--plan-out" && i + 1 < argc)             plan_out_path = argv[++i];
    else if (a == "--plan-only" || a == "--plan-json")      plan_only = true;
    else if (a == "--quiet")                                quiet = true;
    else if (a == "--help" || a == "-h") {
      std::printf(
          "Usage:\n"
          "  [SpinorFlow v3 Standalone Zero-Python C++20 Compiler + Autotuner]\n"
          "    %s (--preset katahex_128k|s7_xaxb_128k|s8_spinorflow_128k|llg_10m_e0..e6|llg_40m_e0..e6 |\n"
          "        --pdec1 <model.bin> | --b128 <model.b128> | --llglab <ckpt.bin>)\n"
          "       [--name <tag>] [--gpu-arch sm_80|sm_86|sm_89|sm_90|sm_120|sm_120a]\n"
          "       [--cpu-isa avx2_fma_vnni|avx512_vnni|avx2_fma|portable_scalar]\n"
          "       [--autotune] [--autotune-budget <N>] [--autotune-json <pareto.json>]\n"
          "       [--emit-avx2 <out_avx2.h>] [--emit-ptx <out_ptx.cu>]\n"
          "       [--ptx-deq-mode auto|in_reg|fp32|fp16|l2_fp16|int8|nvfp4] [--plan-out <plan.json>] [--quiet]\n\n"
          "  [SpinorFlow v2 `.ctrl1` Compiler]\n"
          "    %s --ckpt <model.ctrl1> [--name <tag> --out <tag_avx2.h>]\n"
          "       [--adapt-game hex11|hex9|go9] [--mode auto|embedded-avx2|tiled-runtime]\n"
          "       [--gpu-arch sm_80|sm_86|sm_89|sm_90|sm_120|sm_120a] [--plan-only|--plan-json]\n",
          argv[0], argv[0]);
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
      return 1;
    }
  }

  // ===========================================================================
  // Path 1: Standalone Zero-Python C++20 SpinorFlow v3 Pipeline (-fno-exceptions!)
  // ===========================================================================
  if (!fusion_preset.empty() || !pdec1_path.empty() || !b128_path.empty() || !llglab_path.empty()) {
    FusionGraphIR gir;
    std::string err;
    const QuantFormat llg_q =
        (ptx_deq_mode == "fp32") ? QuantFormat::kFp32
        : ((ptx_deq_mode == "fp16" || ptx_deq_mode == "l2_fp16") ? QuantFormat::kFp16
        : ((ptx_deq_mode == "int8" || ptx_deq_mode == "row_i8") ? QuantFormat::kRowI8
                                                                : QuantFormat::kNvfp4G16));
    if (!pdec1_path.empty()) {
      if (!ImportPdec1BinaryToFusionIR(pdec1_path.c_str(), gir, &err)) {
        std::fprintf(stderr, "[spinor_ir_compiler] ERROR importing PDEC1: %s\n", err.c_str());
        return 1;
      }
    } else if (!b128_path.empty()) {
      if (!ImportB128BinaryToFusionIR(b128_path.c_str(), gir, &err)) {
        std::fprintf(stderr, "[spinor_ir_compiler] ERROR importing B128: %s\n", err.c_str());
        return 1;
      }
    } else if (!llglab_path.empty()) {
      if (!ImportLlgLabBinaryToFusionIR(llglab_path.c_str(), gir, llg_q, &err)) {
        std::fprintf(stderr, "[spinor_ir_compiler] ERROR importing LLGLAB01: %s\n", err.c_str());
        return 1;
      }
    } else if (fusion_preset == "s7_xaxb_128k") {
      gir = BuildPdecDualStageFusionIR("S7_xaxb_128k");
    } else if (fusion_preset == "s8_spinorflow_128k" || fusion_preset == "s8_spinorflow_128k_proto") {
      gir = BuildS8SpinorFlowFusionIR("S8_spinorflow_128k");
    } else if (fusion_preset == "katahex_128k") {
      gir = BuildKataHex128kFusionIR("KataHex-128k");
    } else if (BuildLlgLabPresetFusionIR(fusion_preset, gir, llg_q)) {
      // Loaded built-in LLG-LLM preset (10M/40M E0..E6)
    } else {
      std::fprintf(stderr, "[spinor_ir_compiler] ERROR: Unknown --preset: %s\n", fusion_preset.c_str());
      return 1;
    }

    const size_t smem_cap = GpuOptinSmemForArch(gpu_arch);
    GeneralFusionPlan fplan = PlanGeneralFusionGraph(gir, gpu_arch, cpu_isa, smem_cap, 65536u);

    AutotuneResult ares;
    if (do_autotune) {
      AutotuneConfig acfg;
      acfg.max_candidates = autotune_budget;
      acfg.gpu_smem_limit = smem_cap;
      acfg.gpu_cmem_limit = 65536u;
      ares = AutotuneFusionSchedule(gir, fplan, acfg);
      ApplyAutotunedSchedule(fplan, ares);
      if (!autotune_json_path.empty()) {
        if (!WriteTextFileZeroExc(autotune_json_path, ares.ToJson() + "\n", &err)) {
          std::fprintf(stderr, "[spinor_ir_compiler] ERROR writing autotune JSON: %s\n", err.c_str());
          return 1;
        }
      }
    }

    size_t avx2_bytes = 0u, ptx_bytes = 0u;
    if (!emit_avx2_path.empty()) {
      const std::string hdr = EmitAvx2HeaderFromFusionPlan(gir, fplan, tag);
      if (hdr.empty() || !WriteTextFileZeroExc(emit_avx2_path, hdr, &err)) {
        std::fprintf(stderr, "[spinor_ir_compiler] ERROR emitting AVX2 header: %s\n",
                     err.empty() ? "codegen returned empty header" : err.c_str());
        return 1;
      }
      avx2_bytes = hdr.size();
    }

    if (!emit_ptx_path.empty()) {
      std::string cu;
      if (!EmitPtxCudaFromFusionPlan(gir, fplan, cu, tag, ptx_deq_mode, &err) ||
          !WriteTextFileZeroExc(emit_ptx_path, cu, &err)) {
        std::fprintf(stderr, "[spinor_ir_compiler] ERROR emitting PTX header: %s\n", err.c_str());
        return 1;
      }
      ptx_bytes = cu.size();
    }

    const std::string plan_dest = !plan_out_path.empty()
                                      ? plan_out_path
                                      : ((emit_avx2_path.empty() && emit_ptx_path.empty()) ? out_path : std::string());
    const bool json_to_stdout =
        plan_dest.empty() && emit_avx2_path.empty() && emit_ptx_path.empty() && autotune_json_path.empty();
    if (!plan_dest.empty()) {
      if (!WriteTextFileZeroExc(plan_dest, fplan.ToJson(gir) + "\n", &err)) {
        std::fprintf(stderr, "[spinor_ir_compiler] ERROR writing fusion plan JSON: %s\n", err.c_str());
        return 1;
      }
    } else if (json_to_stdout) {
      const std::string js = fplan.ToJson(gir);
      std::printf("%s\n", js.c_str());
    }

    if (!quiet && !json_to_stdout) {
      std::printf(
          "[spinor_ir_compiler:v3] model=%s tag=%s arch=%s isa=%s | payload=%zu B (cap=%zu B) "
          "SMEM=%zu B cmem=%zu B regs=%d/%d ymms=%d/%d | tile=(%d,%d,%d) swiz=%d l1k=%d",
          gir.model_name.c_str(),
          (tag.empty() ? gir.model_name : tag).c_str(),
          gpu_arch.c_str(), cpu_isa.c_str(),
          fplan.deployed_payload_bytes, gir.byte_cap_payload,
          fplan.total_smem_bytes, fplan.total_cmem_bytes,
          fplan.peak_gpu_regs, fplan.gpu_reg_limit,
          fplan.peak_avx2_ymms, fplan.avx2_ymm_limit,
          fplan.tile_m, fplan.tile_n, fplan.tile_k, fplan.smem_swizzle, fplan.cpu_l1_k_blk);
      if (do_autotune) {
        std::printf(" | autotune=%llu evals (%llu valid, %.0f sched/s, %.2f ms, pareto=%zu, gpu=%.2f us, cpu=%.2f us)",
                    static_cast<unsigned long long>(ares.evaluated_candidates),
                    static_cast<unsigned long long>(ares.valid_candidates),
                    ares.schedules_per_sec, ares.elapsed_sec * 1000.0,
                    ares.pareto_frontier.size(),
                    fplan.autotune_est_gpu_us, fplan.autotune_est_cpu_us);
      }
      if (avx2_bytes > 0u) std::printf(" | avx2=%.1f KiB", double(avx2_bytes) / 1024.0);
      if (ptx_bytes > 0u)  std::printf(" | ptx=%.1f KiB", double(ptx_bytes) / 1024.0);
      std::printf(" | verdict=%s\n", fplan.verdict.c_str());
    }
    return (fplan.verdict == "PASS") ? 0 : 2;
  }

  // ===========================================================================
  // Path 2: Legacy SpinorFlow v2 `.ctrl1` Compiler Pipeline
  // ===========================================================================
#if !SPINORFLOW_HAS_V2_CTRL1
  (void)ckpt_path; (void)adapt_game; (void)mode; (void)plan_only;
  std::fprintf(stderr, "Error: compiled in SPINORFLOW_V3_STANDALONE mode; pass --preset, --pdec1, or --b128.\n");
  return 1;
#else
  if (ckpt_path.empty()) {
    std::fprintf(stderr, "Error: --ckpt, --preset, --pdec1, or --b128 is required.\n");
    return 1;
  }
  if (!plan_only && (tag.empty() || out_path.empty())) {
    std::fprintf(stderr, "Error: --name and --out are required unless --plan-only/--plan-json is set.\n");
    return 1;
  }

  try {
    UnifiedModelIR uir = LoadUnifiedCtrl1(ckpt_path);
    if (!adapt_game.empty()) {
      uint32_t ng = kGameHex11;
      if (adapt_game == "hex11")      ng = kGameHex11;
      else if (adapt_game == "hex9")  ng = kGameHex9;
      else if (adapt_game == "go9")   ng = kGameGo9;
      else throw std::runtime_error("Unsupported --adapt-game: " + adapt_game);
      UnifiedAdaptBoardGeometry(uir, ng);
    }
    const ScaleRegimePlan plan = PlanExecutionRegime(
        uir.ToShapeDescriptor(), GpuHardwareProfile::FromArch(gpu_arch), CpuHardwareProfile::Avx2Vnni());

    if (plan_only) {
      const std::string js = plan.ToJson();
      if (!out_path.empty()) {
        const auto parent = std::filesystem::path(out_path).parent_path();
        if (!parent.empty()) std::filesystem::create_directories(parent);
        std::ofstream f(out_path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot write plan JSON: " + out_path);
        f << js << "\n";
      } else {
        std::printf("%s\n", js.c_str());
      }
      return 0;
    }

    const bool can_embed =
        (uir.spec.L == 1) &&
        (uir.spec.ctrl_type == kUnifiedTypeMobiusS2 ||
         uir.spec.ctrl_type == kUnifiedTypePoincareH3 ||
         uir.spec.ctrl_type == kUnifiedTypePoincareWCycle ||
         uir.spec.ctrl_type == kUnifiedTypePoincareWCycleL2);
    const bool use_tiled =
        (mode == "tiled-runtime") ||
        (mode == "auto" && (!can_embed || plan.cpu_regime == CpuRegime::kRegime2_L2CacheBlockedRuntime));

    std::string hdr;
    if (use_tiled) {
      hdr = GenerateTiledRuntimeHeader(uir, plan, tag);
    } else {
      MobiusModelIR ir = LoadMobiusCtrl1(ckpt_path);
      if (!adapt_game.empty()) {
        uint32_t ng = (adapt_game == "hex11") ? kGameHex11 : (adapt_game == "hex9" ? kGameHex9 : kGameGo9);
        MobiusAdaptBoardGeometry(ir, ng);
      }
      hdr = GenerateMobiusAvx2Header(ir, tag);
    }

    const auto parent = std::filesystem::path(out_path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream f(out_path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot write output header: " + out_path);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    if (!f) throw std::runtime_error("Write failed on output header: " + out_path);

    const auto& sp = uir.spec;
    const auto& g  = sp.game;
    std::printf(
        "[spinor_ir_compiler] emitted %s (%.1f KiB, %s) | CTRL1 %s tag=%s game=%s %dx%d C_in=%d "
        "L=%d D=%d H=%d dh=%d d_ff=%d se=%d K=%d pos=%s | %d params %.2f KiB INT8+FP16 (%.2f MF/bd) | GPU=%s\n",
        out_path.c_str(), double(hdr.size()) / 1024.0,
        use_tiled ? "Regime2-TiledRuntime" : "Regime1-EmbeddedAVX2",
        sp.ArchName(), tag.c_str(), g.name.c_str(), g.R, g.C, g.C_in,
        sp.L, sp.D, sp.H, sp.HeadDim(), sp.d_ff, sp.se_r, sp.K, sp.use_loxo_rel ? "loxo2d" : "erel",
        uir.total_params, double(uir.total_int8_bytes) / 1024.0,
        uir.EstimateFwdFlopsPerBoard() / 1e6, GpuRegimeName(plan.gpu_regime));
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[spinor_ir_compiler] ERROR: %s\n", e.what());
    return 1;
  }
#endif
}
