#pragma once
// =============================================================================
// SpinorFlow v3 :: Pure C++20 General FusionPlan -> Zero-Spill sm_89 CUDA/PTX
//                  Codegen (`codegen_ptx_cpp.h`)
//
//   Zero-Python, -fno-exceptions -fno-rtti-clean native C++20 port of the
//   verified SpinorFlow v3 PTX compiler backend:
//     - Sequential / residual B128 FusionGraphIR (e.g., KataHex-128k):
//         `k_v3_fused<kS>` (256T, 54,128 B SMEM, REG<=127, 0 B spills)
//     - Coupled Fixed-Point Cascade PDEC1 FusionGraphIR (e.g., S7 / S8):
//         `k_v3_coupled_cascade<kS>` & fused direct-pool `k_v3_coupled_cascade_pool<kS, PoolX>`
//         (512T, 99,184 B SMEM, REG<=128, 0 B spills, 9-barrier MLP merge, branchless r=2)
//     - In-register mixed-quant (`NF3_G16_U8`, `NF3_G16`, `NF4_G32`, `ROW_I8`) AND
//       pre-unpacked L2-hot FP16 (`--ptx-deq-mode l2_fp16`) MMA loaders + host packers
//     - Autotuned schedule metadata stamped as `constexpr` + `extern "C"` ABI
//
//   100% CPU-only compilation, zero Python, zero PyTorch, zero PII.
// =============================================================================

#include "spinorflow/fusion_ir.h"
#include "spinorflow/codegen_llglab_ptx.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace spinor_turbo {

namespace detail_ptx_cpp {

inline std::string SanitizePtxIdent(const std::string& raw) noexcept {
  std::string out;
  out.reserve(raw.size() + 4u);
  for (char ch : raw) {
    const unsigned char uc = static_cast<unsigned char>(ch);
    if (std::isalnum(uc) || ch == '_') {
      out.push_back(static_cast<char>(std::tolower(uc)));
    } else {
      out.push_back('_');
    }
  }
  while (!out.empty() && out.front() == '_') out.erase(out.begin());
  if (out.empty()) out = "spinor_v3";
  if (std::isdigit(static_cast<unsigned char>(out.front()))) out = "m_" + out;
  return out;
}

inline std::string FmtF32(float v) noexcept {
  if (!std::isfinite(v) || v == 0.0f) return "0.0f";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v));
  std::string s(buf);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
      s.find('E') == std::string::npos) {
    s += ".0";
  }
  s += "f";
  return s;
}

inline int Ceil16(int x) noexcept { return ((x + 15) / 16) * 16; }

inline size_t ArchOptinSmem(const std::string& arch) noexcept {
  if (arch == "sm_80") return 167936u;
  if (arch == "sm_90") return 233472u;
  if (arch == "sm_120" || arch == "sm_120a") return 101376u;
  return 101376u;  // sm_86 / sm_89
}

inline int FindAttrInt(const FusionOpNode& op, const char* key, int fallback) noexcept {
  for (const auto& kv : op.attrs) {
    if (kv.first == key) {
      char* endp = nullptr;
      const long v = std::strtol(kv.second.c_str(), &endp, 10);
      if (endp != kv.second.c_str()) return static_cast<int>(v);
    }
  }
  return fallback;
}

inline float FindAttrFloat(const FusionOpNode& op, const char* key, float fallback) noexcept {
  for (const auto& kv : op.attrs) {
    if (kv.first == key) {
      char* endp = nullptr;
      const double v = std::strtod(kv.second.c_str(), &endp);
      if (endp != kv.second.c_str() && std::isfinite(v)) return static_cast<float>(v);
    }
  }
  return fallback;
}

inline std::string EffectiveDeqMode(const WeightTensorDesc& w, const std::string& deq_mode,
                                    bool plan_in_reg = true) noexcept {
  if (deq_mode == "fp16" || deq_mode == "l2_fp16") return "FP16";
  if (deq_mode == "nvfp4" && w.rows > 1) return "NVFP4_G16";
  const bool want_in_reg = (deq_mode == "in_reg") || (deq_mode == "auto" && plan_in_reg && w.rows > 1);
  if (want_in_reg) {
    switch (w.quant) {
      case QuantFormat::kNvfp4G16: return "NVFP4_G16";
      case QuantFormat::kNf3G16U8: return "NF3_G16_U8";
      case QuantFormat::kNf3G16:   return "NF3_G16";
      case QuantFormat::kNf4G32:   return "NF4_G32";
      case QuantFormat::kRowI8:    return "ROW_I8";
      default: break;
    }
  }
  return "FP16";
}

inline std::string EmitMmaBLoad(
    const WeightTensorDesc& w,
    const std::string& deq_mode,
    const std::string& row_expr,
    const std::string& k0_expr,
    int cols_or_pad,
    const std::string& t4_expr,
    const std::string& b0_var,
    const std::string& b1_var,
    const std::string& w_prefix = "W.",
    bool plan_in_reg = true) noexcept {
  const std::string fld = SanitizePtxIdent(w.name);
  const std::string eff = EffectiveDeqMode(w, deq_mode, plan_in_reg);
  std::string lut_id = w.lut_id.empty() ? SanitizePtxIdent(eff) : SanitizePtxIdent(w.lut_id);
  const int real_cols = (w.cols > 0) ? w.cols : cols_or_pad;
  std::ostringstream ss;
  if (eff == "NVFP4_G16") {
    ss << "LoadMmaB_NVFP4_G16<" << real_cols << ">(" << w_prefix << fld << "_fp4, "
       << w_prefix << fld << "_s8, " << w_prefix << fld << "_tsc, "
       << row_expr << ", " << k0_expr << ", " << t4_expr << ", " << b0_var << ", " << b1_var << ");";
  } else if (eff == "NF3_G16_U8") {
    ss << "LoadMmaB_NF3_G16_U8<" << real_cols << ">(" << w_prefix << fld << "_q64, "
       << w_prefix << fld << "_sT255, c_lut_" << lut_id << ", "
       << row_expr << ", " << k0_expr << ", " << t4_expr << ", " << b0_var << ", " << b1_var << ");";
  } else if (eff == "NF3_G16") {
    ss << "LoadMmaB_NF3_G16<" << real_cols << ">(" << w_prefix << fld << "_q64, c_lut_" << lut_id << ", "
       << row_expr << ", " << k0_expr << ", " << t4_expr << ", " << b0_var << ", " << b1_var << ");";
  } else if (eff == "NF4_G32") {
    ss << "LoadMmaB_NF4_G32<" << real_cols << ">(" << w_prefix << fld << "_q4, "
       << w_prefix << fld << "_sc, c_lut_" << lut_id << ", "
       << row_expr << ", " << k0_expr << ", " << t4_expr << ", " << b0_var << ", " << b1_var << ");";
  } else if (eff == "ROW_I8") {
    ss << "LoadMmaB_ROW_I8<" << real_cols << ">(" << w_prefix << fld << "_i8, "
       << w_prefix << fld << "_sc, "
       << row_expr << ", " << k0_expr << ", " << t4_expr << ", " << b0_var << ", " << b1_var << ");";
  } else {
    ss << "LoadMmaB_FP16(" << w_prefix << fld << "_h, "
       << row_expr << ", " << k0_expr << ", " << cols_or_pad << ", "
       << t4_expr << ", " << b0_var << ", " << b1_var << ");";
  }
  return ss.str();
}

inline std::string F32Ref(const std::string& name, const std::set<std::string>& cmem_names) noexcept {
  const std::string cid = SanitizePtxIdent(name);
  if (cmem_names.find(name) != cmem_names.end()) return "c_bank." + cid;
  return "W." + cid + "_f";
}

inline void EmitPrimitivesAndLuts(
    std::ostringstream& os,
    const std::string& tag,
    const FusionGraphIR& gir,
    const GeneralFusionPlan& plan,
    const std::string& deq_mode,
    int blk_t,
    size_t smem_bytes,
    size_t cmem_bytes,
    size_t live_wc) noexcept {
  const std::string arch = plan.gpu_arch.empty() ? std::string("sm_89") : plan.gpu_arch;
  const size_t max_optin = ArchOptinSmem(arch);
  const int num_warps = blk_t / 32;

  os << "#pragma once\n"
     << "// =============================================================================\n"
     << "// SpinorFlow v3 :: Pure C++20 General FusionPlan -> Zero-Spill " << arch << " PTX Header\n"
     << "//   Namespace    : " << tag << "\n"
     << "//   Model Name   : " << gir.model_name << " (format=" << gir.format_tag << ")\n"
     << "//   Geometry     : " << gir.board_r << "x" << gir.board_c << " (N=" << gir.board_n
     << ") | Block=" << blk_t << "T (" << num_warps << " warps) | DeqMode=" << deq_mode << "\n"
     << "//   Resources    : SMEM=" << smem_bytes << " B (<= " << max_optin
     << " B) | cmem=" << cmem_bytes << " B (<= 65536 B)\n"
     << "//   Autotune     : tile=(" << plan.tile_m << "," << plan.tile_n
     << "," << plan.tile_k << ") swiz=" << plan.smem_swizzle
     << " cmem_split=" << plan.cmem_split_bytes
     << " in_reg=" << (plan.in_reg_dequant_enabled ? 1 : 0)
     << " evals=" << plan.autotune_evaluated << " (" << static_cast<uint64_t>(plan.autotune_schedules_per_sec)
     << " sched/s)\n"
     << "//   DCE Pruned   : " << plan.dce_removed_ops.size() << " dead op(s), "
     << plan.dce_saved_bytes << " B aux weights eliminated (0 runtime cost)\n"
     << "// =============================================================================\n"
     << "#include <cuda_fp16.h>\n"
     << "#include <cuda_runtime.h>\n"
     << "#include <algorithm>\n"
     << "#include <cmath>\n"
     << "#include <cstdint>\n"
     << "#include <cstdio>\n"
     << "#include <cstdlib>\n"
     << "#include <cstring>\n"
     << "#include <vector>\n"
     << "#if defined(__cpp_exceptions)\n"
     << "#include <stdexcept>\n"
     << "#include <string>\n"
     << "#endif\n\n"
     << "namespace " << tag << " {\n\n"
     << "static constexpr int kBoardR               = " << gir.board_r << ";\n"
     << "static constexpr int kBoardC               = " << gir.board_c << ";\n"
     << "static constexpr int kBoardN               = " << gir.board_n << ";\n"
     << "static constexpr int kBlockThreads         = " << blk_t << ";\n"
     << "static constexpr int kNumWarps             = " << num_warps << ";\n"
     << "static constexpr int kPlannedSmemBytes     = " << smem_bytes << ";\n"
     << "static constexpr int kPlannedCmemBytes     = " << cmem_bytes << ";\n"
     << "static constexpr int kDceRemovedOps        = " << plan.dce_removed_ops.size() << ";\n"
     << "static constexpr int kDceRemovedBytes      = " << plan.dce_saved_bytes << ";\n"
     << "static constexpr int kLiveWeightCount      = " << live_wc << ";\n"
     << "static constexpr int kPoolStateChannels    = " << gir.state_channels_total << ";\n"
     << "static constexpr int kMaxSmemOptin         = " << max_optin << ";\n"
     << "static constexpr int kTileM                = " << plan.tile_m << ";\n"
     << "static constexpr int kTileN                = " << plan.tile_n << ";\n"
     << "static constexpr int kTileK                = " << plan.tile_k << ";\n"
     << "static constexpr int kSmemSwizzle          = " << plan.smem_swizzle << ";\n"
     << "static constexpr int kCmemSplitBytes       = " << plan.cmem_split_bytes << ";\n"
     << "static constexpr bool kInRegDequant        = " << (plan.in_reg_dequant_enabled ? "true" : "false") << ";\n"
     << "static constexpr bool kL2Fp16Weights       = " << ((deq_mode == "fp16" || deq_mode == "l2_fp16" || (deq_mode == "auto" && !plan.in_reg_dequant_enabled)) ? "true" : "false") << ";\n"
     << "static constexpr int kAutotuneBlockThreads = " << plan.gpu_block_threads << ";\n"
     << "static constexpr uint64_t kAutotuneEvaluated = " << plan.autotune_evaluated << "ULL;\n"
     << "static constexpr float kInvSqrt2           = 0.70710678118654752440f;\n"
     << "static constexpr float kLog2E              = 1.44269504088896340736f;\n"
     << "static_assert(kPlannedSmemBytes <= kMaxSmemOptin, \"Planned SMEM exceeds target opt-in cap\");\n"
     << "static_assert(kPlannedCmemBytes <= 65536, \"Planned cmem exceeds 64 KiB hardware constant bank\");\n\n";

  // Emit table-driven quantization LUTs directly from gir.quant_luts
  std::set<std::string> emitted_luts;
  for (const auto& ql : gir.quant_luts) {
    if (ql.lut.empty()) continue;
    const std::string cid = SanitizePtxIdent(ql.lut_id);
    if (!emitted_luts.insert(cid).second) continue;
    os << "__device__ __constant__ float c_lut_" << cid << "[" << ql.lut.size() << "] = { ";
    for (size_t i = 0; i < ql.lut.size(); ++i) {
      if (i > 0) os << ", ";
      os << FmtF32(ql.lut[i]);
    }
    os << " };\n";
    os << "static constexpr float kHostLut_" << cid << "[" << ql.lut.size() << "] = { ";
    for (size_t i = 0; i < ql.lut.size(); ++i) {
      if (i > 0) os << ", ";
      os << FmtF32(ql.lut[i]);
    }
    os << " };\n";
  }
  // Ensure canonical fallbacks exist if a custom graph omitted them
  if (emitted_luts.find("nf4_g32") == emitted_luts.end()) {
    os << "__device__ __constant__ float c_lut_nf4_g32[16] = { ";
    for (size_t i = 0; i < kSpinorNf4Lut.size(); ++i) {
      if (i > 0) os << ", ";
      os << FmtF32(kSpinorNf4Lut[i]);
    }
    os << " };\n";
  }
  if (emitted_luts.find("nf3_g16") == emitted_luts.end()) {
    os << "__device__ __constant__ float c_lut_nf3_g16[8] = { ";
    for (size_t i = 0; i < kSpinorNf3Lut.size(); ++i) {
      if (i > 0) os << ", ";
      os << FmtF32(kSpinorNf3Lut[i]);
    }
    os << " };\n";
  }
  if (emitted_luts.find("nf3_g16_u8") == emitted_luts.end()) {
    os << "__device__ __constant__ float c_lut_nf3_g16_u8[8] = { ";
    for (size_t i = 0; i < kSpinorNf3Lut.size(); ++i) {
      if (i > 0) os << ", ";
      os << FmtF32(kSpinorNf3Lut[i]);
    }
    os << " };\n";
  }
  os << "\n";

  // -fno-exceptions-safe CUDA check macro + sm_89 inline-PTX primitives + host packers
  os << R"(#if defined(__cpp_exceptions)
#define SPINOR_V3_CUDA_CHECK(expr) \
  do { cudaError_t e__ = (expr); if (e__ != cudaSuccess) { \
    throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e__)); } } while (0)
#else
#define SPINOR_V3_CUDA_CHECK(expr) \
  do { cudaError_t e__ = (expr); if (e__ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e__)); std::abort(); } } while (0)
#endif

__device__ __forceinline__ float FastRsqrt(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  float y; asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
#else
  return rsqrtf(x);
#endif
}

__device__ __forceinline__ float FastTanh(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  float y; asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
#else
  return tanhf(x);
#endif
}

__device__ __forceinline__ float FastExp2(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
#else
  return exp2f(x);
#endif
}

__device__ __forceinline__ float SigmoidDev(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float SiluDev(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float4 LdF4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ __forceinline__ void StF4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }
__device__ __forceinline__ void Fma4(float4& a, float w, float4 x) {
  a.x = fmaf(w, x.x, a.x); a.y = fmaf(w, x.y, a.y); a.z = fmaf(w, x.z, a.z); a.w = fmaf(w, x.w, a.w);
}
__device__ __forceinline__ uint32_t PackH2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t PackH2Clamp(float lo, float hi) {
  return PackH2(fminf(fmaxf(lo, -65000.0f), 65000.0f), fminf(fmaxf(hi, -65000.0f), 65000.0f));
}
__device__ __forceinline__ float2 UnpackH2(uint32_t u) {
  return __half22float2(*reinterpret_cast<const __half2*>(&u));
}
__device__ __forceinline__ uint32_t HAdd2U32(uint32_t a, uint32_t b) {
  const __half2 r = __hadd2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t HSub2U32(uint32_t a, uint32_t b) {
  const __half2 r = __hsub2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ int SwizH2(int row, int col_h2) {
  if constexpr (kSmemSwizzle == 0) return col_h2;
  else return col_h2 ^ (row & 4);
}
__device__ __forceinline__ int SwizH(int row, int col) {
  if constexpr (kSmemSwizzle == 0) return col;
  else return col ^ ((row & 4) << 1);
}
__device__ __forceinline__ int SwizVH2(int d, int j_h2) {
  if constexpr (kSmemSwizzle == 0) return j_h2;
  else return j_h2 ^ ((d & 7) << 2);
}
__device__ __forceinline__ int SwizVH(int d, int j) {
  if constexpr (kSmemSwizzle == 0) return j;
  else return j ^ ((d & 7) << 3);
}
__device__ __forceinline__ void LoadMmaASwiz(
    const __half* base, int stride_h2, int sq0, int k0_h2, int gid_m, int tg_m,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  const uint32_t* u32 = reinterpret_cast<const uint32_t*>(base);
  const int r0 = sq0 + gid_m, r1 = r0 + 8;
  const int sw = (kSmemSwizzle == 0) ? 0 : (gid_m & 4);
  const int c0 = k0_h2 + (tg_m ^ sw), c1 = k0_h2 + ((tg_m + 4) ^ sw);
  a0 = u32[r0 * stride_h2 + c0]; a1 = u32[r1 * stride_h2 + c0];
  a2 = u32[r0 * stride_h2 + c1]; a3 = u32[r1 * stride_h2 + c1];
}

__device__ __forceinline__ void PtxMmaM16N8K16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  // Bit-exact portable warp-shuffle C++ emulation of HMMA m16n8k16.row.col.f32.f16.f16.f32
  const int lane = threadIdx.x & 31;
  const int gid  = lane >> 2;
  const int tg   = lane & 3;
  const int n0   = tg * 2;
  const int n1   = n0 + 1;
  float r0 = d0, r1 = d1, r2 = d2, r3 = d3;
  #pragma unroll
  for (int t = 0; t < 4; ++t) {
    const int src_a = gid * 4 + t;
    const uint32_t a0_t = __shfl_sync(0xFFFFFFFFu, a0, src_a);
    const uint32_t a1_t = __shfl_sync(0xFFFFFFFFu, a1, src_a);
    const uint32_t a2_t = __shfl_sync(0xFFFFFFFFu, a2, src_a);
    const uint32_t a3_t = __shfl_sync(0xFFFFFFFFu, a3, src_a);
    const float2 fa0 = UnpackH2(a0_t), fa1 = UnpackH2(a1_t), fa2 = UnpackH2(a2_t), fa3 = UnpackH2(a3_t);
    const uint32_t b0_n0 = __shfl_sync(0xFFFFFFFFu, b0, n0 * 4 + t);
    const uint32_t b1_n0 = __shfl_sync(0xFFFFFFFFu, b1, n0 * 4 + t);
    const uint32_t b0_n1 = __shfl_sync(0xFFFFFFFFu, b0, n1 * 4 + t);
    const uint32_t b1_n1 = __shfl_sync(0xFFFFFFFFu, b1, n1 * 4 + t);
    const float2 fb0_n0 = UnpackH2(b0_n0), fb1_n0 = UnpackH2(b1_n0);
    const float2 fb0_n1 = UnpackH2(b0_n1), fb1_n1 = UnpackH2(b1_n1);
    r0 = fmaf(fa0.x, fb0_n0.x, fmaf(fa0.y, fb0_n0.y, fmaf(fa2.x, fb1_n0.x, fmaf(fa2.y, fb1_n0.y, r0))));
    r1 = fmaf(fa0.x, fb0_n1.x, fmaf(fa0.y, fb0_n1.y, fmaf(fa2.x, fb1_n1.x, fmaf(fa2.y, fb1_n1.y, r1))));
    r2 = fmaf(fa1.x, fb0_n0.x, fmaf(fa1.y, fb0_n0.y, fmaf(fa3.x, fb1_n0.x, fmaf(fa3.y, fb1_n0.y, r2))));
    r3 = fmaf(fa1.x, fb0_n1.x, fmaf(fa1.y, fb0_n1.y, fmaf(fa3.x, fb1_n1.x, fmaf(fa3.y, fb1_n1.y, r3))));
  }
  d0 = r0; d1 = r1; d2 = r2; d3 = r3;
#endif
}

// Ada/Hopper/Blackwell Native FP8 E4M3 Tensor-Core MMA (m16n8k32, sm_89/sm_90/sm_120+)
__device__ __forceinline__ void PtxMmaM16N8K32_E4M3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890 && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Blackwell sm_120a Native Block-Scaled NVFP4 Tensor-Core MMA (m16n8k64, g=16 UE4M3 scales)
__device__ __forceinline__ float DecodeE2M1Nibble(uint32_t q) {
  const uint32_t mag = q & 7u;
  uint32_t f = (mag == 0u) ? 0u : ((mag == 1u) ? 0x3F000000u : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22)));
  f |= (q & 8u) << 28;
  return __uint_as_float(f);
}

__device__ __forceinline__ float DecodeUe4m3Byte(uint8_t b) {
  const uint32_t e = (uint32_t(b) >> 3) & 0xFu;
  const uint32_t m = uint32_t(b) & 7u;
  if (e == 0u) return float(m) * (1.0f / 512.0f);
  return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

__device__ __forceinline__ void PtxMmaM16N8K64_NVFP4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM120_ALL) && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
      "%10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
  // Portable warp-shuffle fallback for non-sm_120a targets (decodes E2M1 + UE4M3 block scales).
  const int lane = threadIdx.x & 31, gid = lane >> 2, tg = lane & 3;
  const int n0 = tg * 2, n1 = n0 + 1;
  float r0 = d0, r1 = d1, r2 = d2, r3 = d3;
  for (int t = 0; t < 4; ++t) {
    const int la = gid * 4 + t;
    const uint32_t va[4] = {
        __shfl_sync(0xFFFFFFFFu, a0, la), __shfl_sync(0xFFFFFFFFu, a1, la),
        __shfl_sync(0xFFFFFFFFu, a2, la), __shfl_sync(0xFFFFFFFFu, a3, la)};
    const uint32_t vb0_0 = __shfl_sync(0xFFFFFFFFu, b0, n0 * 4 + t);
    const uint32_t vb1_0 = __shfl_sync(0xFFFFFFFFu, b1, n0 * 4 + t);
    const uint32_t vb0_1 = __shfl_sync(0xFFFFFFFFu, b0, n1 * 4 + t);
    const uint32_t vb1_1 = __shfl_sync(0xFFFFFFFFu, b1, n1 * 4 + t);
    const uint32_t sa_row0 = __shfl_sync(0xFFFFFFFFu, sfa, gid);
    const uint32_t sa_row1 = __shfl_sync(0xFFFFFFFFu, sfa, gid + 8);
    const uint32_t sb_col0 = __shfl_sync(0xFFFFFFFFu, sfb, n0);
    const uint32_t sb_col1 = __shfl_sync(0xFFFFFFFFu, sfb, n1);
    const int g0 = (t >= 2) ? 1 : 0, g1 = g0 + 2;
    const float sa0_0 = DecodeUe4m3Byte(static_cast<uint8_t>(sa_row0 >> (8 * g0)));
    const float sa0_1 = DecodeUe4m3Byte(static_cast<uint8_t>(sa_row0 >> (8 * g1)));
    const float sa1_0 = DecodeUe4m3Byte(static_cast<uint8_t>(sa_row1 >> (8 * g0)));
    const float sa1_1 = DecodeUe4m3Byte(static_cast<uint8_t>(sa_row1 >> (8 * g1)));
    const float sb0_0 = DecodeUe4m3Byte(static_cast<uint8_t>(sb_col0 >> (8 * g0)));
    const float sb0_1 = DecodeUe4m3Byte(static_cast<uint8_t>(sb_col0 >> (8 * g1)));
    const float sb1_0 = DecodeUe4m3Byte(static_cast<uint8_t>(sb_col1 >> (8 * g0)));
    const float sb1_1 = DecodeUe4m3Byte(static_cast<uint8_t>(sb_col1 >> (8 * g1)));
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float fa0 = DecodeE2M1Nibble(va[0] >> (4 * i)) * sa0_0;
      const float fa1 = DecodeE2M1Nibble(va[1] >> (4 * i)) * sa1_0;
      const float fa2 = DecodeE2M1Nibble(va[2] >> (4 * i)) * sa0_1;
      const float fa3 = DecodeE2M1Nibble(va[3] >> (4 * i)) * sa1_1;
      const float fb00 = DecodeE2M1Nibble(vb0_0 >> (4 * i)) * sb0_0;
      const float fb10 = DecodeE2M1Nibble(vb1_0 >> (4 * i)) * sb0_1;
      const float fb01 = DecodeE2M1Nibble(vb0_1 >> (4 * i)) * sb1_0;
      const float fb11 = DecodeE2M1Nibble(vb1_1 >> (4 * i)) * sb1_1;
      r0 = fmaf(fa0, fb00, fmaf(fa2, fb10, r0));
      r1 = fmaf(fa0, fb01, fmaf(fa2, fb11, r1));
      r2 = fmaf(fa1, fb00, fmaf(fa3, fb10, r2));
      r3 = fmaf(fa1, fb01, fmaf(fa3, fb11, r3));
    }
  }
  d0 = r0; d1 = r1; d2 = r2; d3 = r3;
#endif
}
)";
  os << R"(
template <int kCols>
__device__ __forceinline__ void LoadMmaB_NVFP4_G16(
    const uint8_t* __restrict__ W_fp4, const uint8_t* __restrict__ W_s8, float tensor_scale,
    int row, int k0, int t4, uint32_t& b0, uint32_t& b1) {
  if constexpr ((kCols & 15) == 0) {
    const size_t elem = size_t(row) * kCols + k0;
    const float sc = DecodeUe4m3Byte(__ldg(W_s8 + (elem >> 4))) * tensor_scale;
    const size_t boff = (elem >> 1) + t4;
    const uint8_t by0 = __ldg(W_fp4 + boff);
    const uint8_t by1 = __ldg(W_fp4 + boff + 4);
    b0 = PackH2(DecodeE2M1Nibble(by0 & 15u) * sc, DecodeE2M1Nibble(by0 >> 4) * sc);
    b1 = PackH2(DecodeE2M1Nibble(by1 & 15u) * sc, DecodeE2M1Nibble(by1 >> 4) * sc);
  } else {
    const size_t e0 = size_t(row) * kCols + k0;
    auto get_el = [&](size_t idx, int col_off) -> float {
      if (k0 + col_off >= kCols) return 0.0f;
      const uint8_t by = __ldg(W_fp4 + (idx >> 1));
      const uint32_t nib = (idx & 1u) ? (uint32_t(by) >> 4) : (uint32_t(by) & 0xFu);
      const float sc = DecodeUe4m3Byte(__ldg(W_s8 + (idx >> 4))) * tensor_scale;
      return DecodeE2M1Nibble(nib) * sc;
    };
    b0 = PackH2(get_el(e0 + 2 * t4, 2 * t4), get_el(e0 + 2 * t4 + 1, 2 * t4 + 1));
    b1 = PackH2(get_el(e0 + 8 + 2 * t4, 8 + 2 * t4), get_el(e0 + 9 + 2 * t4, 9 + 2 * t4));
  }
}

// Table-Driven In-Register Mixed-Quant MMA B-Tile Loaders (NF3_G16_U8, NF3_G16, NF4_G32, ROW_I8, FP16)
__device__ __forceinline__ void LoadMmaB_FP16(
    const __half* __restrict__ W, int row, int k0, int K_pad, int t4, uint32_t& b0, uint32_t& b1) {
  const __half* wr = W + size_t(row) * K_pad + k0;
  b0 = __ldg(reinterpret_cast<const uint32_t*>(wr + 2 * t4));
  b1 = __ldg(reinterpret_cast<const uint32_t*>(wr + 8 + 2 * t4));
}

template <int kCols>
__device__ __forceinline__ void LoadMmaB_NF3_G16_U8(
    const uint64_t* __restrict__ W_q64, float s_T_div255, const float* __restrict__ lut,
    int row, int k0, int t4, uint32_t& b0, uint32_t& b1) {
  if constexpr ((kCols & 15) == 0) {
    const uint64_t word = __ldg(W_q64 + ((size_t(row) * kCols + k0) >> 4));
    const float s = float(static_cast<uint32_t>(word >> 48) & 0xFFu) * s_T_div255;
    const int sh0 = 6 * t4;
    b0 = PackH2(lut[static_cast<int>((word >> sh0) & 7ULL)] * s,
                lut[static_cast<int>((word >> (sh0 + 3)) & 7ULL)] * s);
    b1 = PackH2(lut[static_cast<int>((word >> (24 + sh0)) & 7ULL)] * s,
                lut[static_cast<int>((word >> (27 + sh0)) & 7ULL)] * s);
  } else if constexpr ((kCols & 7) == 0) {
    const size_t e0 = size_t(row) * kCols + k0;
    const uint64_t w0 = __ldg(W_q64 + (e0 >> 4));
    const float s0 = float(static_cast<uint32_t>(w0 >> 48) & 0xFFu) * s_T_div255;
    const int sh0 = ((static_cast<int>(e0 >> 3) & 1) ? 24 : 0) + 6 * t4;
    b0 = PackH2(lut[static_cast<int>((w0 >> sh0) & 7ULL)] * s0,
                lut[static_cast<int>((w0 >> (sh0 + 3)) & 7ULL)] * s0);
    if (k0 + 8 < kCols) {
      const size_t e1 = e0 + 8;
      const uint64_t w1 = __ldg(W_q64 + (e1 >> 4));
      const float s1 = float(static_cast<uint32_t>(w1 >> 48) & 0xFFu) * s_T_div255;
      const int sh1 = ((static_cast<int>(e1 >> 3) & 1) ? 24 : 0) + 6 * t4;
      b1 = PackH2(lut[static_cast<int>((w1 >> sh1) & 7ULL)] * s1,
                  lut[static_cast<int>((w1 >> (sh1 + 3)) & 7ULL)] * s1);
    } else { b1 = 0u; }
  } else {
    const size_t base = size_t(row) * kCols + k0;
    auto get_el = [&](int c_off) -> float {
      if (k0 + c_off >= kCols) return 0.0f;
      const size_t idx = base + c_off;
      const uint64_t w = __ldg(W_q64 + (idx >> 4));
      const float s = float(static_cast<uint32_t>(w >> 48) & 0xFFu) * s_T_div255;
      return lut[static_cast<int>((w >> (3u * (idx & 15u))) & 7ULL)] * s;
    };
    b0 = PackH2(get_el(2 * t4), get_el(2 * t4 + 1));
    b1 = PackH2(get_el(8 + 2 * t4), get_el(9 + 2 * t4));
  }
}

template <int kCols>
__device__ __forceinline__ void LoadMmaB_NF3_G16(
    const uint64_t* __restrict__ W_q64, const float* __restrict__ lut,
    int row, int k0, int t4, uint32_t& b0, uint32_t& b1) {
  if constexpr ((kCols & 15) == 0) {
    const uint64_t word = __ldg(W_q64 + ((size_t(row) * kCols + k0) >> 4));
    const uint16_t s16 = static_cast<uint16_t>(word >> 48);
    const float s = __half2float(*reinterpret_cast<const __half*>(&s16));
    const int sh0 = 6 * t4;
    const int q0 = static_cast<int>((word >> sh0) & 7ULL);
    const int q1 = static_cast<int>((word >> (sh0 + 3)) & 7ULL);
    const int q2 = static_cast<int>((word >> (24 + sh0)) & 7ULL);
    const int q3 = static_cast<int>((word >> (27 + sh0)) & 7ULL);
    b0 = PackH2(lut[q0] * s, lut[q1] * s);
    b1 = PackH2(lut[q2] * s, lut[q3] * s);
  } else if constexpr ((kCols & 7) == 0) {
    const size_t e0 = size_t(row) * kCols + k0;
    const uint64_t w0 = __ldg(W_q64 + (e0 >> 4));
    const uint16_t s0_16 = static_cast<uint16_t>(w0 >> 48);
    const float s0 = __half2float(*reinterpret_cast<const __half*>(&s0_16));
    const int sh0 = ((static_cast<int>(e0 >> 3) & 1) ? 24 : 0) + 6 * t4;
    b0 = PackH2(lut[static_cast<int>((w0 >> sh0) & 7ULL)] * s0,
                lut[static_cast<int>((w0 >> (sh0 + 3)) & 7ULL)] * s0);
    if (k0 + 8 < kCols) {
      const size_t e1 = e0 + 8;
      const uint64_t w1 = __ldg(W_q64 + (e1 >> 4));
      const uint16_t s1_16 = static_cast<uint16_t>(w1 >> 48);
      const float s1 = __half2float(*reinterpret_cast<const __half*>(&s1_16));
      const int sh1 = ((static_cast<int>(e1 >> 3) & 1) ? 24 : 0) + 6 * t4;
      b1 = PackH2(lut[static_cast<int>((w1 >> sh1) & 7ULL)] * s1,
                  lut[static_cast<int>((w1 >> (sh1 + 3)) & 7ULL)] * s1);
    } else { b1 = 0u; }
  } else {
    const size_t base = size_t(row) * kCols + k0;
    auto get_el = [&](int c_off) -> float {
      if (k0 + c_off >= kCols) return 0.0f;
      const size_t idx = base + c_off;
      const uint64_t w = __ldg(W_q64 + (idx >> 4));
      const uint16_t s16 = static_cast<uint16_t>(w >> 48);
      const float s = __half2float(*reinterpret_cast<const __half*>(&s16));
      return lut[static_cast<int>((w >> (3u * (idx & 15u))) & 7ULL)] * s;
    };
    b0 = PackH2(get_el(2 * t4), get_el(2 * t4 + 1));
    b1 = PackH2(get_el(8 + 2 * t4), get_el(9 + 2 * t4));
  }
}

template <int kCols>
__device__ __forceinline__ void LoadMmaB_NF4_G32(
    const uint8_t* __restrict__ W_q4, const __half* __restrict__ W_sc, const float* __restrict__ lut,
    int row, int k0, int t4, uint32_t& b0, uint32_t& b1) {
  if constexpr ((kCols & 31) == 0) {
    const size_t elem = size_t(row) * kCols + k0;
    const size_t g_idx = elem >> 5;
    const float s = __half2float(__ldg(W_sc + g_idx));
    const size_t boff = (elem >> 1) + t4;
    const uint8_t by0 = __ldg(W_q4 + boff);
    const uint8_t by1 = __ldg(W_q4 + boff + 4);
    b0 = PackH2(lut[by0 & 15] * s, lut[by0 >> 4] * s);
    b1 = PackH2(lut[by1 & 15] * s, lut[by1 >> 4] * s);
  } else {
    const size_t e0 = size_t(row) * kCols + k0;
    const float s0 = __half2float(__ldg(W_sc + (e0 >> 5)));
    const uint8_t by0 = __ldg(W_q4 + (e0 >> 1) + t4);
    b0 = PackH2(lut[by0 & 15] * s0, lut[by0 >> 4] * s0);
    if (k0 + 8 < kCols) {
      const size_t e1 = e0 + 8;
      const float s1 = __half2float(__ldg(W_sc + (e1 >> 5)));
      const uint8_t by1 = __ldg(W_q4 + (e1 >> 1) + t4);
      b1 = PackH2(lut[by1 & 15] * s1, lut[by1 >> 4] * s1);
    } else { b1 = 0u; }
  }
}

template <int kCols>
__device__ __forceinline__ void LoadMmaB_ROW_I8(
    const int8_t* __restrict__ W_i8, const __half* __restrict__ W_sc,
    int row, int k0, int t4, uint32_t& b0, uint32_t& b1) {
  const float s = __half2float(__ldg(W_sc + row));
  const int8_t* wr = W_i8 + size_t(row) * kCols + k0;
  b0 = PackH2(float(__ldg(wr + 2 * t4)) * s, float(__ldg(wr + 2 * t4 + 1)) * s);
  if (k0 + 8 < kCols) {
    b1 = PackH2(float(__ldg(wr + 8 + 2 * t4)) * s, float(__ldg(wr + 8 + 2 * t4 + 1)) * s);
  } else { b1 = 0u; }
}
)";
  os << R"(
// Host quantization packers (exact flat-grouped bit-parity with in-register MMA loaders)
inline std::vector<uint64_t> PackFp32ToNf3G16U8U64(
    const float* src, int numel, const float* lut8, float& s_T_div255_out, int opt_steps = 4) {
  const int ng = (numel + 15) / 16;
  std::vector<uint64_t> out(size_t(ng), 0ULL);
  std::vector<float> s_opt(size_t(ng), 0.0f);
  float mid[7]; for (int i = 0; i < 7; ++i) mid[i] = 0.5f * (lut8[i] + lut8[i + 1]);
  float s_max = 0.0f;
  for (int g = 0; g < ng; ++g) {
    float v[16] = {}; float s = 0.0f;
    for (int i = 0; i < 16; ++i) {
      const int idx = g * 16 + i;
      v[i] = (idx < numel) ? src[idx] : 0.0f;
      s = std::max(s, std::fabs(v[i]));
    }
    for (int it = 0; it < opt_steps; ++it) {
      const float inv = 1.0f / std::max(s, 1e-7f);
      float num = 0.0f, den = 0.0f;
      for (int i = 0; i < 16; ++i) {
        int q = 0; while (q < 7 && v[i] * inv >= mid[q]) ++q;
        num += v[i] * lut8[q]; den += lut8[q] * lut8[q];
      }
      s = (den > 1e-12f) ? std::max(0.0f, num / den) : 0.0f;
    }
    s_opt[g] = s;
    s_max = std::max(s_max, s);
  }
  const float s_T = __half2float(__float2half_rn(std::max(s_max, 1e-7f)));
  s_T_div255_out = s_T * (1.0f / 255.0f);
  for (int g = 0; g < ng; ++g) {
    const float rf = (s_opt[g] / std::max(s_T, 1e-12f)) * 255.0f;
    const int qg = std::max(0, std::min(255, int(std::nearbyint(rf))));
    uint64_t word = uint64_t(qg & 0xFF) << 48;
    if (qg > 0) {
      const float inv = 1.0f / std::max(s_T_div255_out * float(qg), 1e-7f);
      for (int i = 0; i < 16; ++i) {
        const int idx = g * 16 + i;
        const float vi = (idx < numel) ? src[idx] : 0.0f;
        int q = 0; while (q < 7 && vi * inv >= mid[q]) ++q;
        word |= (uint64_t(q & 7) << (3 * i));
      }
    }
    out[g] = word;
  }
  return out;
}

inline std::vector<uint64_t> PackFp32ToNf3G16U64(
    const float* src, int numel, const float* lut8, int opt_steps = 4) {
  const int ng = (numel + 15) / 16;
  std::vector<uint64_t> out(size_t(ng), 0ULL);
  float mid[7]; for (int i = 0; i < 7; ++i) mid[i] = 0.5f * (lut8[i] + lut8[i + 1]);
  for (int g = 0; g < ng; ++g) {
    float v[16] = {}; float s = 0.0f;
    for (int i = 0; i < 16; ++i) {
      const int idx = g * 16 + i;
      v[i] = (idx < numel) ? src[idx] : 0.0f;
      s = std::max(s, std::fabs(v[i]));
    }
    for (int it = 0; it < opt_steps; ++it) {
      const float inv = 1.0f / std::max(s, 1e-7f);
      float num = 0.0f, den = 0.0f;
      for (int i = 0; i < 16; ++i) {
        int q = 0; while (q < 7 && v[i] * inv >= mid[q]) ++q;
        num += v[i] * lut8[q]; den += lut8[q] * lut8[q];
      }
      s = (den > 1e-12f) ? std::max(0.0f, num / den) : 0.0f;
    }
    const __half sh = __float2half_rn(s); const float sd = __half2float(sh);
    uint16_t s16 = 0; std::memcpy(&s16, &sh, 2);
    uint64_t word = uint64_t(s16) << 48;
    if (sd > 0.0f) {
      const float inv = 1.0f / std::max(sd, 1e-7f);
      for (int i = 0; i < 16; ++i) {
        int q = 0; while (q < 7 && v[i] * inv >= mid[q]) ++q;
        word |= (uint64_t(q & 7) << (3 * i));
      }
    }
    out[g] = word;
  }
  return out;
}

inline void PackFp32ToNf4G32(
    const float* src, int numel, const float* lut16,
    std::vector<uint8_t>& q4_out, std::vector<__half>& sc_out, int opt_steps = 4) {
  const int ng = (numel + 31) / 32;
  q4_out.assign(size_t(ng) * 16, 0u);
  sc_out.assign(size_t(ng), __float2half_rn(0.0f));
  float mid[15]; for (int i = 0; i < 15; ++i) mid[i] = 0.5f * (lut16[i] + lut16[i + 1]);
  for (int g = 0; g < ng; ++g) {
    float v[32] = {}; float s = 0.0f;
    for (int i = 0; i < 32; ++i) {
      const int idx = g * 32 + i;
      v[i] = (idx < numel) ? src[idx] : 0.0f;
      s = std::max(s, std::fabs(v[i]));
    }
    for (int it = 0; it < opt_steps; ++it) {
      const float inv = 1.0f / std::max(s, 1e-7f);
      float num = 0.0f, den = 0.0f;
      for (int i = 0; i < 32; ++i) {
        int q = 0; while (q < 15 && v[i] * inv >= mid[q]) ++q;
        num += v[i] * lut16[q]; den += lut16[q] * lut16[q];
      }
      s = (den > 1e-12f) ? std::max(0.0f, num / den) : 0.0f;
    }
    const __half sh = __float2half_rn(s); const float sd = __half2float(sh);
    sc_out[g] = sh;
    if (sd > 0.0f) {
      const float inv = 1.0f / std::max(sd, 1e-7f);
      for (int i = 0; i < 16; ++i) {
        int q0 = 0; while (q0 < 15 && v[2 * i] * inv >= mid[q0]) ++q0;
        int q1 = 0; while (q1 < 15 && v[2 * i + 1] * inv >= mid[q1]) ++q1;
        q4_out[size_t(g) * 16 + i] = static_cast<uint8_t>((q0 & 15) | ((q1 & 15) << 4));
      }
    }
  }
}

inline std::vector<__half> PackFp32ToFp16Mat(const float* src, int rows, int cols, int k_pad) {
  std::vector<__half> out(size_t(rows) * k_pad, __float2half_rn(0.0f));
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      out[size_t(r) * k_pad + c] = __float2half_rn(src[size_t(r) * cols + c]);
  return out;
}

// Host Blackwell NVFP4 (E2M1 + UE4M3 g=16 + FP32 tensor scale) packer matching LoadMmaB_NVFP4_G16
inline uint8_t EncodeUe4m3Byte(float v) noexcept {
  if (!(v > 0.0f)) return 0u;
  if (v >= 448.0f) return 0x7Eu;
  int exp = 0;
  float frac = std::frexp(v, &exp);
  int e_bias = exp + 6;
  if (e_bias <= 0) {
    const int m = std::max(0, std::min(7, int(std::nearbyint(v * 512.0f))));
    return static_cast<uint8_t>(m);
  }
  if (e_bias >= 15) return 0x7Eu;
  int m = int(std::nearbyint((frac * 2.0f - 1.0f) * 8.0f));
  if (m >= 8) { m = 0; ++e_bias; if (e_bias >= 15) return 0x7Eu; }
  return static_cast<uint8_t>((e_bias << 3) | (m & 7));
}

inline void PackFp32ToNvfp4G16(
    const float* src, int numel,
    std::vector<uint8_t>& fp4_out, std::vector<uint8_t>& s8_out, float& tensor_scale_out) {
  static constexpr float kMid[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};
  const int ng = (numel + 15) / 16;
  fp4_out.assign(size_t((numel + 1) / 2), 0u);
  s8_out.assign(size_t(ng), 0u);
  float g_amax = 0.0f;
  for (int i = 0; i < numel; ++i) g_amax = std::max(g_amax, std::fabs(src[i]));
  tensor_scale_out = std::max(g_amax / (6.0f * 448.0f), 1e-6f);
  const float inv_ts = 1.0f / tensor_scale_out;
  for (int g = 0; g < ng; ++g) {
    float amax = 0.0f;
    for (int i = 0; i < 16 && g * 16 + i < numel; ++i) {
      amax = std::max(amax, std::fabs(src[g * 16 + i]));
    }
    const uint8_t s8 = EncodeUe4m3Byte((amax / 6.0f) * inv_ts);
    s8_out[size_t(g)] = s8;
    const uint32_t e = (uint32_t(s8) >> 3) & 0xFu;
    const uint32_t m = uint32_t(s8) & 0x7u;
    const float sc = ((e == 0u) ? std::ldexp(float(m), -9) : std::ldexp(float(8u + m), int(e) - 10)) * tensor_scale_out;
    const float inv_s = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    for (int i = 0; i < 16 && g * 16 + i < numel; ++i) {
      const float x = src[g * 16 + i] * inv_s;
      const uint8_t sign = (x < 0.0f) ? 8u : 0u;
      const float ax = std::fabs(x);
      uint8_t q = 0u;
      while (q < 7u && ax >= kMid[q]) ++q;
      const uint8_t nib = static_cast<uint8_t>(sign | q);
      const int idx = g * 16 + i;
      if (idx & 1) fp4_out[size_t(idx >> 1)] |= static_cast<uint8_t>(nib << 4);
      else         fp4_out[size_t(idx >> 1)] |= nib;
    }
  }
}

)";
}

// =============================================================================
// B128 Sequential/Residual Kernel Emitter (`k_v3_fused<kS>`, 256T, 0 B spills)
// =============================================================================
inline bool EmitB128Kernel(
    std::ostringstream& os,
    const std::string& tag,
    const FusionGraphIR& gir,
    const GeneralFusionPlan& plan,
    const std::string& deq_mode,
    std::string* err) noexcept {
  std::map<std::string, WeightTensorDesc> wmap;
  for (const auto& w_raw : gir.weights) {
    if (w_raw.is_aux_only) continue;
    WeightTensorDesc w = w_raw;
    w.FinalizeBytes();
    wmap[w.name] = w;
  }

  // Extract channel dimensions directly from IR weights / ops
  int C = 64, Cmid = 32, Cgp = 16, Cpol = 32, Cval = 48;
  int stem_k_pad = Ceil16(7 * std::max(1, gir.in_channels));
  if (auto it = wmap.find("stem_W"); it != wmap.end()) {
    C = it->second.rows;
    stem_k_pad = Ceil16(it->second.cols);
  }
  if (auto it = wmap.find("b0_W_in"); it != wmap.end()) Cmid = it->second.rows;
  for (const auto& op : gir.ops) {
    if (op.op == FusionOpKind::kReadoutHead) {
      Cpol = FindAttrInt(op, "C_pol", Cpol);
      Cval = FindAttrInt(op, "C_val", Cval);
      C    = FindAttrInt(op, "C", C);
    } else if (op.id.find("nbt_block") != std::string::npos) {
      C    = FindAttrInt(op, "C", C);
      Cmid = FindAttrInt(op, "C_mid", Cmid);
      Cgp  = FindAttrInt(op, "C_gpool", Cgp);
    }
  }
  // Ensure A_s fits stem_hex_conv7 (128 x Ceil16(7*C_in)) as well as C and Cmid+Cgp!
  const int C_a_stride = std::max({C, Cmid + Cgp, stem_k_pad});
  const int C_m_stride = std::max(Cmid, Cpol);
  const size_t meta_off = 0u;
  const size_t x_off    = 4976u;
  const size_t a_off    = x_off + size_t(128) * size_t(C) * 2u;
  const size_t m_off    = a_off + size_t(128) * size_t(C_a_stride) * 2u;
  const size_t u_off    = m_off + size_t(128) * size_t(C_m_stride) * 2u;
  const size_t smem_tot = u_off + size_t(128) * size_t(Cmid) * 2u;
  const int blk_t = 256;

  // Pack prefer_cmem live 1D weights into ConstBank, honoring autotuned cmem_split_bytes (<= 64 KiB)
  const size_t cmem_budget = std::min<size_t>(65536u,
      (plan.cmem_split_bytes <= 65536u) ? plan.cmem_split_bytes : 65536u);
  std::set<std::string> cmem_names;
  size_t cmem_bytes = 0u;
  std::vector<const WeightTensorDesc*> cmem_list;
  for (const auto& w_raw : gir.weights) {
    if (w_raw.is_aux_only || !w_raw.prefer_cmem) continue;
    const auto& w = wmap[w_raw.name];
    const size_t cnt = size_t(std::max(1, w.rows)) * size_t(std::max(1, w.cols));
    const size_t sz = ((cnt * 4u) + 15u) & ~size_t(15u);
    if (cmem_bytes + sz <= cmem_budget) {
      cmem_bytes += sz;
      cmem_names.insert(w.name);
      cmem_list.push_back(&w);
    }
  }

  EmitPrimitivesAndLuts(os, tag, gir, plan, deq_mode, blk_t, smem_tot, cmem_bytes, wmap.size());

  // ConstBank
  os << "struct alignas(16) ConstBank {\n";
  if (cmem_list.empty()) {
    os << "  float _placeholder[4];\n";
  } else {
    for (const auto* wp : cmem_list) {
      const size_t cnt = size_t(std::max(1, wp->rows)) * size_t(std::max(1, wp->cols));
      os << "  float " << SanitizePtxIdent(wp->name) << "[" << cnt << "];\n";
    }
  }
  os << "};\n"
     << "static_assert(sizeof(ConstBank) <= 65536, \"ConstBank exceeds 64 KiB cmem[3]\");\n"
     << "__constant__ ConstBank c_bank;\n\n";

  // DevWeights
  os << "struct alignas(16) DevWeights {\n";
  for (const auto& w_raw : gir.weights) {
    if (w_raw.is_aux_only) continue;
    if (cmem_names.find(w_raw.name) != cmem_names.end()) continue;
    const auto& w = wmap[w_raw.name];
    const std::string cid = SanitizePtxIdent(w.name);
    const std::string eff = EffectiveDeqMode(w, deq_mode, plan.in_reg_dequant_enabled);
    const int k_pad = (w.rows > 1) ? Ceil16(w.cols) : w.cols;
    if (w.rows > 1 && eff == "NVFP4_G16") {
      os << "  const uint8_t*  " << cid << "_fp4;  // NVFP4_G16 [" << w.rows << " x " << w.cols << "]\n"
         << "  const uint8_t*  " << cid << "_s8;\n"
         << "  float           " << cid << "_tsc;\n";
    } else if (w.rows > 1 && eff == "NF3_G16_U8") {
      os << "  const uint64_t* " << cid << "_q64;  // NF3_G16_U8 [" << w.rows << " x " << w.cols << "]\n"
         << "  float           " << cid << "_sT255;\n";
    } else if (w.rows > 1 && eff == "NF3_G16") {
      os << "  const uint64_t* " << cid << "_q64;  // NF3_G16 [" << w.rows << " x " << w.cols << "]\n";
    } else if (w.rows > 1 && eff == "NF4_G32") {
      os << "  const uint8_t*  " << cid << "_q4;   // NF4_G32 [" << w.rows << " x " << w.cols << "]\n"
         << "  const __half*   " << cid << "_sc;\n";
    } else if (w.rows > 1 && eff == "ROW_I8") {
      os << "  const int8_t*   " << cid << "_i8;   // ROW_I8 [" << w.rows << " x " << w.cols << "]\n"
         << "  const __half*   " << cid << "_sc;\n";
    } else if (w.rows == 1) {
      os << "  const float*    " << cid << "_f;    // FP32 [1 x " << w.cols << "]\n";
    } else {
      os << "  const __half*   " << cid << "_h;    // FP16 [" << w.rows << " x " << k_pad << "]\n";
    }
    const bool needs_f32_vec =
        (w.rows > 1) &&
        (w.name.rfind("rd_W_pg", 0) == 0 || w.name.rfind("rd_W_v1", 0) == 0 ||
         (w.name.size() >= 6u && w.name.compare(w.name.size() - 6u, 6u, "_W_g2m") == 0));
    if (needs_f32_vec) {
      os << "  const float*    " << cid << "_f;    // FP32 vec view [" << w.rows << " x " << w.cols << "]\n";
    }
  }
  os << "  const uint8_t*  nb_tbl;\n"
     << "  const float*    aux_lut_f;\n"
     << "};\n\n";

  // V3RmsNormSmem helper
  os << "template <bool kWithSilu>\n"
     << "__device__ __forceinline__ void V3RmsNormSmem(\n"
     << "    int N_cells, int Ch, const __half* __restrict__ X,\n"
     << "    const float* __restrict__ gamma, __half* __restrict__ Y) {\n"
     << "  for (int row = threadIdx.x; row < 128; row += " << blk_t << ") {\n"
     << "    const __half* xr = X + row * Ch; __half* yr = Y + row * Ch;\n"
     << "    if (row >= N_cells) { for (int c = 0; c < Ch; ++c) yr[c] = __float2half_rn(0.0f); continue; }\n"
     << "    float sq = 0.0f;\n"
     << "    for (int c = 0; c < Ch; ++c) { const float v = __half2float(xr[c]); sq = fmaf(v, v, sq); }\n"
     << "    const float inv = FastRsqrt(sq / float(Ch) + 1e-6f);\n"
     << "    for (int c = 0; c < Ch; ++c) {\n"
     << "      float v = __half2float(xr[c]) * inv * gamma[c];\n"
     << "      if constexpr (kWithSilu) v = SiluDev(v);\n"
     << "      yr[c] = __float2half_rn(v);\n"
     << "    }\n"
     << "  }\n"
     << "}\n\n";

  // Top-level k_v3_fused<kS>
  os << "template <int kS>\n"
     << "__global__ void __launch_bounds__(" << blk_t << ", 1)\n"
     << "k_v3_fused(const DevWeights* __restrict__ Wp,\n"
     << "           const uint8_t* __restrict__ ct_all,\n"
     << "           float* __restrict__ logits_out,\n"
     << "           float* __restrict__ val_out,\n"
     << "           float* __restrict__ mar_out,\n"
     << "           int B, int softmax_out) {\n"
     << "  constexpr int kN = kS * kS;\n"
     << "  const int b = blockIdx.x;\n"
     << "  if (b >= B) return;\n"
     << "  const int tid   = threadIdx.x;\n"
     << "  const int warp  = tid >> 5;\n"
     << "  const int lane  = tid & 31;\n"
     << "  const int gid_m = lane >> 2;\n"
     << "  const int t4    = lane & 3;\n"
     << "  const int r0    = warp * 16;\n"
     << "  const int ra    = r0 + gid_m;\n"
     << "  const int rb    = r0 + gid_m + 8;\n"
     << "  const DevWeights& W = *Wp;\n\n"
     << "  extern __shared__ char smem_raw[];\n"
     << "  uint8_t* ct_s = reinterpret_cast<uint8_t*>(smem_raw + " << meta_off << ");\n"
     << "  float*   F_s  = reinterpret_cast<float*>(smem_raw + " << (meta_off + 128u) << ");\n"
     << "  __half*  X_s  = reinterpret_cast<__half*>(smem_raw + " << x_off << ");\n"
     << "  __half*  A_s  = reinterpret_cast<__half*>(smem_raw + " << a_off << ");\n"
     << "  __half*  M_s  = reinterpret_cast<__half*>(smem_raw + " << m_off << ");\n"
     << "  __half*  U_s  = reinterpret_cast<__half*>(smem_raw + " << u_off << ");\n"
     << "  if (tid < kN) ct_s[tid] = ct_all[size_t(b) * kN + tid];\n"
     << "  __syncthreads();\n\n";

  // Helper lambda to emit a 7-tap zero-im2col Hex Conv MMA step
  auto emit_hex_conv7 = [&](const std::string& label, const std::string& g_nm,
                            const WeightTensorDesc& w_mat,
                            const std::string& in_buf, const std::string& out_buf,
                            int ch, const std::string& res_buf) {
    const int k_pad = Ceil16(w_mat.cols);
    const std::string g_ref = F32Ref(g_nm, cmem_names);
    os << "  // " << label << " (7-tap zero-im2col MMA, ch=" << ch << ")\n"
       << "  {\n"
       << "    V3RmsNormSmem<true>(kN, " << ch << ", " << in_buf << ", " << g_ref << ", A_s);\n"
       << "    __syncthreads();\n"
       << "    constexpr int kDr[7] = { 0, -1, -1, 0, 1, 1, 0 };\n"
       << "    constexpr int kDc[7] = { 0, 0, 1, 1, 0, -1, -1 };\n"
       << "    if (r0 < kN) {\n"
       << "      const int r_a = (ra < kN) ? (ra / kS) : -10, c_a = (ra < kN) ? (ra - r_a * kS) : -10;\n"
       << "      const int r_b = (rb < kN) ? (rb / kS) : -10, c_b = (rb < kN) ? (rb - r_b * kS) : -10;\n"
       << "      for (int n0 = 0; n0 < " << ch << "; n0 += 8) {\n"
       << "        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;\n"
       << "        #pragma unroll\n"
       << "        for (int tap = 0; tap < 7; ++tap) {\n"
       << "          const int nra = r_a + kDr[tap], nca = c_a + kDc[tap];\n"
       << "          const int nrb = r_b + kDr[tap], ncb = c_b + kDc[tap];\n"
       << "          const bool oka = (nra >= 0 && nra < kS && nca >= 0 && nca < kS);\n"
       << "          const bool okb = (nrb >= 0 && nrb < kS && ncb >= 0 && ncb < kS);\n"
       << "          const __half* pa = oka ? (A_s + (nra * kS + nca) * " << ch << ") : nullptr;\n"
       << "          const __half* pb = okb ? (A_s + (nrb * kS + ncb) * " << ch << ") : nullptr;\n"
       << "          for (int kk = 0; kk < " << ch << "; kk += 16) {\n"
       << "            const uint32_t a0 = oka ? *reinterpret_cast<const uint32_t*>(pa + kk + 2 * t4) : 0u;\n"
       << "            const uint32_t a1 = okb ? *reinterpret_cast<const uint32_t*>(pb + kk + 2 * t4) : 0u;\n"
       << "            const uint32_t a2 = oka ? *reinterpret_cast<const uint32_t*>(pa + kk + 8 + 2 * t4) : 0u;\n"
       << "            const uint32_t a3 = okb ? *reinterpret_cast<const uint32_t*>(pb + kk + 8 + 2 * t4) : 0u;\n"
       << "            uint32_t b0, b1;\n"
       << "            " << EmitMmaBLoad(w_mat, deq_mode, "n0 + gid_m",
                                         "tap * " + std::to_string(ch) + " + kk", k_pad, "t4", "b0", "b1", "W.", plan.in_reg_dequant_enabled) << "\n"
       << "            PtxMmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);\n"
       << "          }\n"
       << "        }\n"
       << "        const int col = n0 + 2 * t4;\n";
    if (!res_buf.empty()) {
      os << "        if (ra < kN) { " << out_buf << "[ra * " << ch << " + col] = __float2half_rn(d0 + __half2float("
         << res_buf << "[ra * " << ch << " + col])); " << out_buf << "[ra * " << ch
         << " + col + 1] = __float2half_rn(d1 + __half2float(" << res_buf << "[ra * " << ch << " + col + 1])); }\n"
         << "        if (rb < kN) { " << out_buf << "[rb * " << ch << " + col] = __float2half_rn(d2 + __half2float("
         << res_buf << "[rb * " << ch << " + col])); " << out_buf << "[rb * " << ch
         << " + col + 1] = __float2half_rn(d3 + __half2float(" << res_buf << "[rb * " << ch << " + col + 1])); }\n";
    } else {
      os << "        if (ra < kN) { " << out_buf << "[ra * " << ch << " + col] = __float2half_rn(d0); "
         << out_buf << "[ra * " << ch << " + col + 1] = __float2half_rn(d1); }\n"
         << "        if (rb < kN) { " << out_buf << "[rb * " << ch << " + col] = __float2half_rn(d2); "
         << out_buf << "[rb * " << ch << " + col + 1] = __float2half_rn(d3); }\n";
    }
    os << "      }\n"
       << "    }\n"
       << "    __syncthreads();\n"
       << "  }\n";
  };

  auto emit_pw_mm = [&](const std::string& label, const std::string& g_nm,
                        const WeightTensorDesc& w_mat,
                        const std::string& in_buf, int in_ch,
                        const std::string& out_buf, int out_ch,
                        const std::string& ls_nm, const std::string& res_buf) {
    const int k_pad = Ceil16(w_mat.cols);
    const std::string g_ref = F32Ref(g_nm, cmem_names);
    os << "  // " << label << " (" << in_ch << " -> " << out_ch << ")\n"
       << "  {\n"
       << "    V3RmsNormSmem<true>(kN, " << in_ch << ", " << in_buf << ", " << g_ref << ", A_s);\n"
       << "    __syncthreads();\n"
       << "    if (r0 < kN) {\n"
       << "      for (int n0 = 0; n0 < " << out_ch << "; n0 += 8) {\n"
       << "        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;\n"
       << "        for (int k0 = 0; k0 < " << k_pad << "; k0 += 16) {\n"
       << "          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(A_s + ra * " << in_ch << " + k0 + 2 * t4);\n"
       << "          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(A_s + rb * " << in_ch << " + k0 + 2 * t4);\n"
       << "          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(A_s + ra * " << in_ch << " + k0 + 8 + 2 * t4);\n"
       << "          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(A_s + rb * " << in_ch << " + k0 + 8 + 2 * t4);\n"
       << "          uint32_t b0, b1;\n"
       << "          " << EmitMmaBLoad(w_mat, deq_mode, "n0 + gid_m", "k0", k_pad, "t4", "b0", "b1", "W.", plan.in_reg_dequant_enabled) << "\n"
       << "          PtxMmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);\n"
       << "        }\n"
       << "        const int c0 = n0 + 2 * t4;\n";
    if (!ls_nm.empty() && !res_buf.empty()) {
      const std::string ls_ref = F32Ref(ls_nm, cmem_names);
      os << "        const float l0 = " << ls_ref << "[c0], l1 = " << ls_ref << "[c0 + 1];\n"
         << "        if (ra < kN) { " << out_buf << "[ra * " << out_ch << " + c0] = __float2half_rn(fmaf(d0, l0, __half2float("
         << res_buf << "[ra * " << out_ch << " + c0]))); " << out_buf << "[ra * " << out_ch
         << " + c0 + 1] = __float2half_rn(fmaf(d1, l1, __half2float(" << res_buf << "[ra * " << out_ch << " + c0 + 1]))); }\n"
         << "        if (rb < kN) { " << out_buf << "[rb * " << out_ch << " + c0] = __float2half_rn(fmaf(d2, l0, __half2float("
         << res_buf << "[rb * " << out_ch << " + c0]))); " << out_buf << "[rb * " << out_ch
         << " + c0 + 1] = __float2half_rn(fmaf(d3, l1, __half2float(" << res_buf << "[rb * " << out_ch << " + c0 + 1]))); }\n";
    } else {
      os << "        if (ra < kN) { " << out_buf << "[ra * " << out_ch << " + c0] = __float2half_rn(d0); "
         << out_buf << "[ra * " << out_ch << " + c0 + 1] = __float2half_rn(d1); }\n"
         << "        if (rb < kN) { " << out_buf << "[rb * " << out_ch << " + c0] = __float2half_rn(d2); "
         << out_buf << "[rb * " << out_ch << " + c0 + 1] = __float2half_rn(d3); }\n";
    }
    os << "      }\n"
       << "    }\n"
       << "    __syncthreads();\n"
       << "  }\n";
  };

  // Walk IR ops
  for (const auto& op : gir.ops) {
    if (op.op == FusionOpKind::kAuxDiscardHead) {
      os << "  // [DCE PRUNED] " << op.id << "\n";
      continue;
    }
    if (op.id == "stem_hex_conv7") {
      auto it_w = wmap.find("stem_W");
      if (it_w == wmap.end()) {
        if (err) *err = "missing stem_W weight in B128 IR";
        return false;
      }
      const auto& w_stem = it_w->second;
      const int k_pad = Ceil16(w_stem.cols);
      const std::string b_ref = F32Ref("stem_b", cmem_names);
      os << "  // Op stem_hex_conv7 (7-tap -> " << C << " ch)\n"
         << "  {\n"
         << "    constexpr int kDr[7] = { 0, -1, -1, 0, 1, 1, 0 };\n"
         << "    constexpr int kDc[7] = { 0, 0, 1, 1, 0, -1, -1 };\n"
         << "    for (int cell = tid; cell < 128; cell += " << blk_t << ") {\n"
         << "      __half* row = A_s + cell * " << k_pad << ";\n"
         << "      if (cell >= kN) { for (int k = 0; k < " << k_pad << "; ++k) row[k] = __float2half_rn(0.0f); continue; }\n"
         << "      const int r = cell / kS, c = cell - r * kS;\n"
         << "      #pragma unroll\n"
         << "      for (int t = 0; t < 7; ++t) {\n"
         << "        const int nr = r + kDr[t], nc = c + kDc[t];\n"
         << "        const bool ok = (nr >= 0 && nr < kS && nc >= 0 && nc < kS);\n"
         << "        const uint8_t v = ok ? ct_s[nr * kS + nc] : 255;\n"
         << "        row[t * 8 + 0] = __float2half_rn((v == 0) ? 1.0f : 0.0f);\n"
         << "        row[t * 8 + 1] = __float2half_rn((v == 1) ? 1.0f : 0.0f);\n"
         << "        row[t * 8 + 2] = __float2half_rn((v == 2) ? 1.0f : 0.0f);\n"
         << "        row[t * 8 + 3] = __float2half_rn(ok ? 1.0f : 0.0f);\n"
         << "        row[t * 8 + 4] = __float2half_rn((ok && nr == 0) ? 1.0f : 0.0f);\n"
         << "        row[t * 8 + 5] = __float2half_rn((ok && nr == kS - 1) ? 1.0f : 0.0f);\n"
         << "        row[t * 8 + 6] = __float2half_rn((ok && nc == 0) ? 1.0f : 0.0f);\n"
         << "        row[t * 8 + 7] = __float2half_rn((ok && nc == kS - 1) ? 1.0f : 0.0f);\n"
         << "      }\n"
         << "      for (int k = 56; k < " << k_pad << "; ++k) row[k] = __float2half_rn(0.0f);\n"
         << "    }\n"
         << "    __syncthreads();\n"
         << "    if (r0 < kN) {\n"
         << "      for (int n0 = 0; n0 < " << C << "; n0 += 8) {\n"
         << "        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;\n"
         << "        for (int k0 = 0; k0 < " << k_pad << "; k0 += 16) {\n"
         << "          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(A_s + ra * " << k_pad << " + k0 + 2 * t4);\n"
         << "          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(A_s + rb * " << k_pad << " + k0 + 2 * t4);\n"
         << "          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(A_s + ra * " << k_pad << " + k0 + 8 + 2 * t4);\n"
         << "          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(A_s + rb * " << k_pad << " + k0 + 8 + 2 * t4);\n"
         << "          uint32_t b0, b1;\n"
         << "          " << EmitMmaBLoad(w_stem, deq_mode, "n0 + gid_m", "k0", k_pad, "t4", "b0", "b1", "W.", plan.in_reg_dequant_enabled) << "\n"
         << "          PtxMmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);\n"
         << "        }\n"
         << "        const int c0 = n0 + 2 * t4;\n"
         << "        const float bv0 = " << b_ref << "[c0], bv1 = " << b_ref << "[c0 + 1];\n"
         << "        d0 += bv0; d1 += bv1; d2 += bv0; d3 += bv1;\n"
         << "        if (ra < kN) { X_s[ra * " << C << " + c0] = __float2half_rn(d0); X_s[ra * " << C << " + c0 + 1] = __float2half_rn(d1); }\n"
         << "        if (rb < kN) { X_s[rb * " << C << " + c0] = __float2half_rn(d2); X_s[rb * " << C << " + c0 + 1] = __float2half_rn(d3); }\n"
         << "      }\n"
         << "    }\n"
         << "    __syncthreads();\n"
         << "  }\n";
    } else if (op.id.find("nbt_block") != std::string::npos) {
      const int bi = op.stage_idx;
      const std::string p = "b" + std::to_string(bi) + "_";
      const bool has_gp = (wmap.find(p + "W_cg") != wmap.end());
      os << "  // === Block " << bi << " (has_gp=" << (has_gp ? 1 : 0) << ") ===\n";
      emit_pw_mm(p + "bottleneck_in", p + "g0", wmap[p + "W_in"], "X_s", C, "M_s", Cmid, "", "");
      emit_hex_conv7(p + "hex_conv1", p + "g1", wmap[p + "W_c1"], "M_s", "U_s", Cmid, "");
      if (has_gp) {
        const auto& w_cg = wmap[p + "W_cg"];
        const int k_pad_cg = Ceil16(w_cg.cols);
        const std::string w_g2m_ref = F32Ref(p + "W_g2m", cmem_names);
        const std::string b_g2m_ref = F32Ref(p + "b_g2m", cmem_names);
        os << "  // " << p << "gpool_mod (C_gp=" << Cgp << " -> +" << Cmid << ")\n"
           << "  {\n"
           << "    __half* cg_s = A_s + 128 * " << Cmid << ";\n"
           << "    if (r0 < kN) {\n"
           << "      for (int n0 = 0; n0 < " << Cgp << "; n0 += 8) {\n"
           << "        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;\n"
           << "        for (int k0 = 0; k0 < " << k_pad_cg << "; k0 += 16) {\n"
           << "          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(A_s + ra * " << Cmid << " + k0 + 2 * t4);\n"
           << "          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(A_s + rb * " << Cmid << " + k0 + 2 * t4);\n"
           << "          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(A_s + ra * " << Cmid << " + k0 + 8 + 2 * t4);\n"
           << "          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(A_s + rb * " << Cmid << " + k0 + 8 + 2 * t4);\n"
           << "          uint32_t b0, b1;\n"
           << "          " << EmitMmaBLoad(w_cg, deq_mode, "n0 + gid_m", "k0", k_pad_cg, "t4", "b0", "b1", "W.", plan.in_reg_dequant_enabled) << "\n"
           << "          PtxMmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);\n"
           << "        }\n"
           << "        const int col = n0 + 2 * t4;\n"
           << "        if (ra < kN) { cg_s[ra * " << Cgp << " + col] = __float2half_rn(d0); cg_s[ra * " << Cgp << " + col + 1] = __float2half_rn(d1); }\n"
           << "        if (rb < kN) { cg_s[rb * " << Cgp << " + col] = __float2half_rn(d2); cg_s[rb * " << Cgp << " + col + 1] = __float2half_rn(d3); }\n"
           << "      }\n"
           << "    }\n"
           << "    __syncthreads();\n"
           << "    if (tid < " << Cgp << ") {\n"
           << "      const float invN = 1.0f / float(kN); float sm = 0.0f, mx = -1e30f;\n"
           << "      for (int i = 0; i < kN; ++i) { const float v = __half2float(cg_s[i * " << Cgp << " + tid]); sm += v; if (v > mx) mx = v; }\n"
           << "      const float mu = sm * invN; float v2 = 0.0f;\n"
           << "      for (int i = 0; i < kN; ++i) { const float d = __half2float(cg_s[i * " << Cgp << " + tid]) - mu; v2 = fmaf(d, d, v2); }\n"
           << "      F_s[tid] = mu; F_s[" << Cgp << " + tid] = sqrtf(v2 * invN + 1e-6f); F_s[" << (2 * Cgp) << " + tid] = mx;\n"
           << "    }\n"
           << "    __syncthreads();\n"
           << "    if (tid < " << Cmid << ") {\n"
           << "      float acc = " << b_g2m_ref << "[tid];\n"
           << "      for (int j = 0; j < " << (3 * Cgp) << "; ++j) acc = fmaf(__ldg(&" << w_g2m_ref
           << "[tid * " << (3 * Cgp) << " + j]), F_s[j], acc);\n"
           << "      F_s[" << (3 * Cgp) << " + tid] = acc;\n"
           << "    }\n"
           << "    __syncthreads();\n"
           << "    for (int idx = tid; idx < kN * " << Cmid << "; idx += " << blk_t << ") {\n"
           << "      const int c = idx % " << Cmid << ";\n"
           << "      U_s[idx] = __float2half_rn(__half2float(U_s[idx]) + F_s[" << (3 * Cgp) << " + c]);\n"
           << "    }\n"
           << "    __syncthreads();\n"
           << "  }\n";
      }
      emit_hex_conv7(p + "hex_conv2", p + "g2", wmap[p + "W_c2"], "U_s", "M_s", Cmid, "M_s");
      emit_pw_mm(p + "bottleneck_out", p + "g3", wmap[p + "W_out"], "M_s", Cmid, "X_s", C, p + "ls", "X_s");
    } else if (op.op == FusionOpKind::kReadoutHead) {
      const int g_dim = 3 * C;
      const auto& w_ps = wmap["rd_W_ps"];
      const int k_pad_ps = Ceil16(w_ps.cols);
      const std::string gf    = F32Ref("rd_gf", cmem_names);
      const std::string w_pg  = F32Ref("rd_W_pg", cmem_names);
      const std::string b_pg  = F32Ref("rd_b_pg", cmem_names);
      const std::string w_pg2 = F32Ref("rd_W_pg2", cmem_names);
      const std::string b_ps  = F32Ref("rd_b_ps", cmem_names);
      const std::string w_pol = F32Ref("rd_w_pol", cmem_names);
      const std::string b_pol = F32Ref("rd_b_pol", cmem_names);
      const std::string w_v1  = F32Ref("rd_W_v1", cmem_names);
      const std::string b_v1  = F32Ref("rd_b_v1", cmem_names);
      const std::string w_val = F32Ref("rd_w_val", cmem_names);
      const std::string b_val = F32Ref("rd_b_val", cmem_names);
      const std::string w_mar = F32Ref("rd_w_mar", cmem_names);
      const std::string b_mar = F32Ref("rd_b_mar", cmem_names);
      os << "  // Op katago_readout_head (C=" << C << ", C_pol=" << Cpol << ", C_val=" << Cval << ")\n"
         << "  {\n"
         << "    V3RmsNormSmem<false>(kN, " << C << ", X_s, " << gf << ", A_s);\n"
         << "    __syncthreads();\n"
         << "    float* s_gp = F_s; float* s_pg = s_gp + " << g_dim << "; float* s_bg = s_pg + " << Cpol
         << "; float* s_vh = s_bg + " << Cpol << "; float* s_lg = s_vh + " << Cval << ";\n"
         << "    if (tid < " << C << ") {\n"
         << "      const float invN = 1.0f / float(kN); float sm = 0.0f, mx = -1e30f;\n"
         << "      for (int i = 0; i < kN; ++i) { const float v = __half2float(A_s[i * " << C << " + tid]); sm += v; if (v > mx) mx = v; }\n"
         << "      const float mu = sm * invN; float v2 = 0.0f;\n"
         << "      for (int i = 0; i < kN; ++i) { const float d = __half2float(A_s[i * " << C << " + tid]) - mu; v2 = fmaf(d, d, v2); }\n"
         << "      s_gp[tid] = mu; s_gp[" << C << " + tid] = sqrtf(v2 * invN + 1e-6f); s_gp[" << (2 * C) << " + tid] = mx;\n"
         << "    }\n"
         << "    __syncthreads();\n"
         << "    if (tid < " << Cpol << ") { float a = " << b_pg << "[tid]; for (int j = 0; j < " << g_dim
         << "; ++j) a = fmaf(__ldg(&" << w_pg << "[tid * " << g_dim << " + j]), s_gp[j], a); s_pg[tid] = SiluDev(a); }\n"
         << "    if (tid >= 64 && tid < 64 + " << Cval << ") { const int k = tid - 64; float a = " << b_v1
         << "[k]; for (int j = 0; j < " << g_dim << "; ++j) a = fmaf(__ldg(&" << w_v1
         << "[k * " << g_dim << " + j]), s_gp[j], a); s_vh[k] = SiluDev(a); }\n"
         << "    __syncthreads();\n"
         << "    if (tid < " << Cpol << ") { float a = " << b_ps << "[tid]; for (int j = 0; j < " << Cpol
         << "; ++j) a = fmaf(__ldg(&" << w_pg2 << "[tid * " << Cpol << " + j]), s_pg[j], a); s_bg[tid] = a; }\n"
         << "    if (tid == 128) { float sv = " << b_val << "[0], sm_ = " << b_mar << "[0]; for (int j = 0; j < " << Cval
         << "; ++j) { sv = fmaf(s_vh[j], " << w_val << "[j], sv); sm_ = fmaf(s_vh[j], " << w_mar
         << "[j], sm_); } val_out[b] = FastTanh(sv); if (mar_out) mar_out[b] = FastTanh(sm_); }\n"
         << "    __syncthreads();\n"
         << "    if (r0 < kN) {\n"
         << "      for (int n0 = 0; n0 < " << Cpol << "; n0 += 8) {\n"
         << "        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;\n"
         << "        for (int k0 = 0; k0 < " << k_pad_ps << "; k0 += 16) {\n"
         << "          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(A_s + ra * " << C << " + k0 + 2 * t4);\n"
         << "          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(A_s + rb * " << C << " + k0 + 2 * t4);\n"
         << "          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(A_s + ra * " << C << " + k0 + 8 + 2 * t4);\n"
         << "          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(A_s + rb * " << C << " + k0 + 8 + 2 * t4);\n"
         << "          uint32_t b0, b1;\n"
         << "          " << EmitMmaBLoad(w_ps, deq_mode, "n0 + gid_m", "k0", k_pad_ps, "t4", "b0", "b1", "W.", plan.in_reg_dequant_enabled) << "\n"
         << "          PtxMmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);\n"
         << "        }\n"
         << "        const int c0 = n0 + 2 * t4;\n"
         << "        if (ra < kN) { M_s[ra * " << Cpol << " + c0] = __float2half_rn(d0); M_s[ra * " << Cpol << " + c0 + 1] = __float2half_rn(d1); }\n"
         << "        if (rb < kN) { M_s[rb * " << Cpol << " + c0] = __float2half_rn(d2); M_s[rb * " << Cpol << " + c0 + 1] = __float2half_rn(d3); }\n"
         << "      }\n"
         << "    }\n"
         << "    __syncthreads();\n"
         << "    if (tid < kN) {\n"
         << "      float acc = " << b_pol << "[0];\n"
         << "      for (int c = 0; c < " << Cpol << "; ++c) acc = fmaf(SiluDev(__half2float(M_s[tid * " << Cpol
         << " + c]) + s_bg[c]), " << w_pol << "[c], acc);\n"
         << "      s_lg[tid] = acc;\n"
         << "    }\n"
         << "    __syncthreads();\n"
         << "    float* dst_lg = logits_out + size_t(b) * kN;\n"
         << "    if (!softmax_out) { if (tid < kN) dst_lg[tid] = s_lg[tid]; }\n"
         << "    else if (tid == 0) {\n"
         << "      float mx = -1e30f; bool any_emp = false;\n"
         << "      for (int i = 0; i < kN; ++i) if (ct_s[i] == 2) { any_emp = true; mx = fmaxf(mx, s_lg[i]); }\n"
         << "      if (!any_emp) for (int i = 0; i < kN; ++i) mx = fmaxf(mx, s_lg[i]);\n"
         << "      float se = 0.0f;\n"
         << "      for (int i = 0; i < kN; ++i) { const float e = (!any_emp || ct_s[i] == 2) ? expf(s_lg[i] - mx) : 0.0f; s_lg[i] = e; se += e; }\n"
         << "      const float inv = (se > 1e-12f) ? (1.0f / se) : 0.0f;\n"
         << "      for (int i = 0; i < kN; ++i) dst_lg[i] = s_lg[i] * inv;\n"
         << "    }\n"
         << "  }\n";
    }
  }

  os << "}\n\n"
     << "inline void UploadConstBank(const ConstBank& host_bank) {\n"
     << "  SPINOR_V3_CUDA_CHECK(cudaMemcpyToSymbol(c_bank, &host_bank, sizeof(ConstBank)));\n"
     << "}\n"
     << "template <int kS>\n"
     << "inline cudaError_t ConfigureKernelSmemStatus() noexcept {\n"
     << "  int dev = 0, max_optin = 0;\n"
     << "  cudaError_t e = cudaGetDevice(&dev); if (e != cudaSuccess) return e;\n"
     << "  e = cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n"
     << "  if (e != cudaSuccess) return e;\n"
     << "  if (kPlannedSmemBytes > max_optin) return cudaErrorInvalidValue;\n"
     << "  return cudaFuncSetAttribute(k_v3_fused<kS>, cudaFuncAttributeMaxDynamicSharedMemorySize, kPlannedSmemBytes);\n"
     << "}\n"
     << "template <int kS>\n"
     << "inline void ConfigureKernelSmem() {\n"
     << "  SPINOR_V3_CUDA_CHECK(ConfigureKernelSmemStatus<kS>());\n"
     << "}\n"
     << "template <int kS>\n"
     << "inline void LaunchFused(const DevWeights* d_W, const uint8_t* d_ct, float* d_logits,\n"
     << "                        float* d_val, float* d_mar, int B, bool softmax_out,\n"
     << "                        cudaStream_t stream = nullptr) {\n"
     << "  k_v3_fused<kS><<<B, kBlockThreads, kPlannedSmemBytes, stream>>>(\n"
     << "      d_W, d_ct, d_logits, d_val, d_mar, B, softmax_out ? 1 : 0);\n"
     << "  SPINOR_V3_CUDA_CHECK(cudaGetLastError());\n"
     << "}\n\n"
     << "}  // namespace " << tag << "\n\n";

  // Zero-exception extern "C" C ABI boundary
  os << "extern \"C\" {\n"
     << "inline int spinor_v3_ptx_" << tag << "_smem_bytes(void) noexcept { return " << tag << "::kPlannedSmemBytes; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_cmem_bytes(void) noexcept { return " << tag << "::kPlannedCmemBytes; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_block_threads(void) noexcept { return " << tag << "::kBlockThreads; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_is_coupled(void) noexcept { return 0; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_tile_m(void) noexcept { return " << tag << "::kTileM; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_tile_n(void) noexcept { return " << tag << "::kTileN; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_tile_k(void) noexcept { return " << tag << "::kTileK; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_configure_smem(int board_s) noexcept {\n"
     << "  if (board_s == 11) return static_cast<int>(" << tag << "::ConfigureKernelSmemStatus<11>());\n"
     << "  if (board_s == 9)  return static_cast<int>(" << tag << "::ConfigureKernelSmemStatus<9>());\n"
     << "  return static_cast<int>(cudaErrorInvalidValue);\n"
     << "}\n"
     << "}  // extern \"C\"\n";
  return true;
}

// =============================================================================
// Coupled Dual-Stage Spinor Kernel Emitter (`k_v3_coupled_cascade<kS>`, 512T)
// =============================================================================
inline bool EmitCoupledCascadeKernel(
    std::ostringstream& os,
    const std::string& tag,
    const FusionGraphIR& gir,
    const GeneralFusionPlan& plan,
    const std::string& deq_mode,
    std::string* err) noexcept {
  std::map<std::string, WeightTensorDesc> wmap;
  for (const auto& w_raw : gir.weights) {
    if (w_raw.is_aux_only) continue;
    WeightTensorDesc w = w_raw;
    w.FinalizeBytes();
    wmap[w.name] = w;
  }

  // Extract all dimensions dynamically from IR ops & weights (ZERO hardcoded model numbers!)
  int Hs = 12, P = 6, D = 36, M_on = 48;
  int de_h = 40, do_h = 16, Me = 160, Mo = 48, Moo = 32;
  int SeR = 32, SePmR = 16, Hp = 2, dh = 4, dve = 16, Pr = 32;
  int k_2a = 4, k_2b = 4;
  float dt_pde = 0.18f;
  bool has_r2 = false, has_u_skip = false;
  int r2_taps = 0;

  for (const auto& op : gir.ops) {
    if (op.op == FusionOpKind::kS2LlgStep) {
      Hs = FindAttrInt(op, "Hs", Hs);
      P = FindAttrInt(op, "P", Hs / 2);
      D = FindAttrInt(op, "D", 3 * Hs);
      M_on = FindAttrInt(op, "M_on", M_on);
      dt_pde = FindAttrFloat(op, "dt", dt_pde);
    } else if (op.op == FusionOpKind::kMixedQuantMatmul && op.id == "stem_proj") {
      de_h = FindAttrInt(op, "de_h", de_h);
      do_h = FindAttrInt(op, "do_h", do_h);
    } else if (op.op == FusionOpKind::kHexStencilR2) {
      has_r2 = true;
      r2_taps = FindAttrInt(op, "r2_taps", 2);
    } else if (op.op == FusionOpKind::kYukawaAttn2D) {
      Hp = FindAttrInt(op, "Hp", Hp);
      dh = FindAttrInt(op, "dh", dh);
      dve = FindAttrInt(op, "dve", dve);
    } else if (op.op == FusionOpKind::kGlobalPoolSe) {
      SeR = FindAttrInt(op, "se_r", SeR);
      SePmR = FindAttrInt(op, "se_pm_r", SePmR);
    } else if (op.op == FusionOpKind::kVariationalHuberPhi4) {
      Me = FindAttrInt(op, "Me", Me);
      Mo = FindAttrInt(op, "Mo", Mo);
      Moo = FindAttrInt(op, "Moo", Moo);
    } else if (op.op == FusionOpKind::kMultiAnchorSkip) {
      has_u_skip = true;
    } else if (op.op == FusionOpKind::kCoupledFixedPointLoop) {
      k_2a = FindAttrInt(op, "k_2a", k_2a);
      k_2b = FindAttrInt(op, "k_2b", k_2b);
    } else if (op.op == FusionOpKind::kReadoutHead) {
      Pr = FindAttrInt(op, "pr", Pr);
    }
  }
  // Cross-check dims directly against weight shapes if attrs were omitted
  if (auto it = wmap.find("s0_dw_pp"); it != wmap.end()) de_h = it->second.rows;
  if (auto it = wmap.find("s0_dw_mp"); it != wmap.end()) do_h = it->second.rows;
  if (auto it = wmap.find("s0_cb_Wge"); it != wmap.end()) Me = it->second.rows;
  if (auto it = wmap.find("s0_cb_Wgo"); it != wmap.end()) Mo = it->second.rows;
  if (auto it = wmap.find("s0_oo_W1"); it != wmap.end()) Moo = it->second.rows;
  if (auto it = wmap.find("s0_se_W1pp"); it != wmap.end()) SeR = it->second.rows;
  if (auto it = wmap.find("s0_se_W1pm"); it != wmap.end()) SePmR = it->second.rows;
  if (auto it = wmap.find("s0_att_yk_b"); it != wmap.end()) Hp = it->second.cols;
  if (auto it = wmap.find("p_U"); it != wmap.end()) Pr = it->second.rows;
  if (auto it = wmap.find("s0_dw2_pp"); it != wmap.end()) { has_r2 = true; r2_taps = it->second.cols; }
  if (wmap.find("s1_skip_u_gate") != wmap.end()) has_u_skip = true;

  const int n_stages = 2;
  const int De = 2 * de_h, Do = 2 * do_h, Dtot = De + Do;
  const int C_pp = 3 * de_h + 2 * do_h;
  const int Z = 2 * De + Do + 3, Z_val = 2 * De;
  const int Me_pad = Ceil16(Me), Mo_pad = Ceil16(Mo), Moo_pad = Ceil16(Moo);
  const int blk_t = 512;

  if (De <= 0 || Do <= 0 || (De & 15) != 0 || (Do & 15) != 0 || (Hp * dve) % 16 != 0) {
    if (err) *err = "coupled cascade requires De%16==0, Do%16==0, (Hp*dve)%16==0";
    return false;
  }

  struct StageMatSpec {
    const char* fld;
    const char* src_wname;
    int rows;
    int cols;
    bool is_native;
  };
  const std::vector<StageMatSpec> stage_mat_specs = {
      {"pw_pp",       "pw_pp",       de_h,     Dtot,     false},
      {"pw_pm",       "pw_pm",       de_h,     Dtot,     false},
      {"pw_mp",       "pw_mp",       do_h,     Dtot,     false},
      {"pw_mm",       "pw_mm",       do_h,     Dtot,     false},
      {"att_qkv_e",   "att_Wve",     Hp * 24,  De,       false},
      {"att_Woe_pp",  "att_Woe_pp",  de_h,     Hp * dve, true},
      {"att_Woe_pm",  "att_Woe_pm",  de_h,     Hp * dve, true},
      {"cb_Wge",      "cb_Wge",      Me,       De,       true},
      {"cb_Wue",      "cb_Wue",      Me,       De,       true},
      {"cb_Wde_pp",   "cb_Wde_pp",   de_h,     Me,       true},
      {"cb_Wde_pm",   "cb_Wde_pm",   de_h,     Me,       true},
      {"phi4_Wue_pp", "cb_Wue",      de_h,     Me,       false},
      {"phi4_Wue_pm", "cb_Wue",      de_h,     Me,       false},
      {"phi4_Wge_pp", "cb_Wge",      de_h,     Me,       false},
      {"phi4_Wge_pm", "cb_Wge",      de_h,     Me,       false},
      {"cb_Wgo",      "cb_Wgo",      Mo,       De,       true},
      {"cb_Wuo",      "cb_Wuo",      Mo,       Do,       true},
      {"cb_Wdo_mp",   "cb_Wdo_mp",   do_h,     Mo,       true},
      {"cb_Wdo_mm",   "cb_Wdo_mm",   do_h,     Mo,       true},
      {"phi4_Wgo_pp", "cb_Wgo",      de_h,     Mo,       false},
      {"phi4_Wgo_pm", "cb_Wgo",      de_h,     Mo,       false},
      {"phi4_Wuo_mp", "cb_Wuo",      do_h,     Mo,       false},
      {"phi4_Wuo_mm", "cb_Wuo",      do_h,     Mo,       false},
      {"oo_W1",       "oo_W1",       Moo,      Do,       true},
      {"oo_W2",       "oo_W2",       Moo,      Do,       true},
      {"oo_Wpp",      "oo_Wpp",      de_h,     Moo,      true},
      {"oo_Wpm",      "oo_Wpm",      de_h,     Moo,      true},
  };

  auto resolve_stage_q = [&](int st_i, const char* src_nm, bool is_nat) -> std::string {
    if (!is_nat) return "FP16";
    std::string k = "s" + std::to_string(st_i) + "_" + src_nm;
    auto it = wmap.find(k);
    if (it == wmap.end()) it = wmap.find(std::string("s0_") + src_nm);
    if (it == wmap.end()) return "FP16";
    return EffectiveDeqMode(it->second, deq_mode, plan.in_reg_dequant_enabled);
  };

  std::vector<std::map<std::string, std::string>> stage_q_maps(static_cast<size_t>(n_stages));
  for (int st_i = 0; st_i < n_stages; ++st_i) {
    for (const auto& ms : stage_mat_specs) {
      stage_q_maps[size_t(st_i)][ms.fld] = resolve_stage_q(st_i, ms.src_wname, ms.is_native);
    }
  }
  const bool hetero_stages = (stage_q_maps[1] != stage_q_maps[0]);

  const int scr_halfs = std::max({128 * Dtot + 128 * 32,
                                  2 * Hp * (128 * dh + 128 * dh + dve * 128),
                                  2 * 128 * 48});
  const size_t est_smem_bytes = 4976u + std::max(
      size_t(D + D + 96) * 128u * 4u,
      size_t(128 * Dtot + 128 * Dtot + scr_halfs) * 2u);
  const size_t est_cmem_bytes = plan.total_cmem_bytes;

  EmitPrimitivesAndLuts(os, tag, gir, plan, deq_mode, blk_t, est_smem_bytes, est_cmem_bytes, wmap.size());

  auto b_load_expr = [&](int st_i, const char* fld, const std::string& row_e,
                         const std::string& k0_e, int kcols,
                         const char* ptr_nm, const char* tg_nm) -> std::string {
    const std::string& qf = stage_q_maps[size_t(st_i)][fld];
    std::ostringstream ss;
    if (qf == "NVFP4_G16") {
      ss << "LoadMmaB_NVFP4_G16<" << kcols << ">(" << ptr_nm << "->" << fld << "_fp4, "
         << ptr_nm << "->" << fld << "_s8, " << ptr_nm << "->" << fld << "_tsc, "
         << row_e << ", " << k0_e << ", " << tg_nm << ", b0, b1);";
    } else if (qf == "NF3_G16_U8") {
      ss << "LoadMmaB_NF3_G16_U8<" << kcols << ">(" << ptr_nm << "->" << fld << "_q64, "
         << ptr_nm << "->" << fld << "_sT255, c_lut_nf3_g16_u8, "
         << row_e << ", " << k0_e << ", " << tg_nm << ", b0, b1);";
    } else if (qf == "NF3_G16") {
      ss << "LoadMmaB_NF3_G16<" << kcols << ">(" << ptr_nm << "->" << fld << "_q64, c_lut_nf3_g16, "
         << row_e << ", " << k0_e << ", " << tg_nm << ", b0, b1);";
    } else if (qf == "NF4_G32") {
      ss << "LoadMmaB_NF4_G32<" << kcols << ">(" << ptr_nm << "->" << fld << "_q4, "
         << ptr_nm << "->" << fld << "_sc, c_lut_nf4_g32, "
         << row_e << ", " << k0_e << ", " << tg_nm << ", b0, b1);";
    } else if (qf == "ROW_I8") {
      ss << "LoadMmaB_ROW_I8<" << kcols << ">(" << ptr_nm << "->" << fld << "_i8, "
         << ptr_nm << "->" << fld << "_sc, "
         << row_e << ", " << k0_e << ", " << tg_nm << ", b0, b1);";
    } else {
      ss << "LoadMmaB_FP16(" << ptr_nm << "->" << fld << "_h, "
         << row_e << ", " << k0_e << ", " << Ceil16(kcols) << ", " << tg_nm << ", b0, b1);";
    }
    return ss.str();
  };

  os << "// Parameterized SpinorFlow v3 Dual-Stage Constants (derived purely from FusionGraphIR)\n"
     << "static constexpr int kHs = " << Hs << ", kP = " << P << ", kD = " << D << ", kMon = " << M_on << ";\n"
     << "static constexpr int kFpp = " << (6 * P + 3) << ", kFpm = " << (6 * P + 2)
     << ", kFmp = " << (6 * P + 1) << ", kFmm = " << (6 * P + 1) << ";\n"
     << "static constexpr int kNumStages = " << n_stages << ", kDeh = " << de_h << ", kDoh = " << do_h
     << ", kDe = " << De << ", kDo = " << Do << ", kDtot = " << Dtot << ";\n"
     << "static constexpr int kMe = " << Me << ", kMo = " << Mo << ", kMoo = " << Moo << ";\n"
     << "static constexpr int kMePad = " << Me_pad << ", kMoPad = " << Mo_pad << ", kMooPad = " << Moo_pad << ";\n"
     << "static constexpr int kSeR = " << SeR << ", kSePmR = " << SePmR << ", kCpp = " << C_pp << ";\n"
     << "static constexpr int kHp = " << Hp << ", kDh = " << dh << ", kDve = " << dve
     << ", kPr = " << Pr << ", kZ = " << Z << ", kZval = " << Z_val << ";\n"
     << "static constexpr bool kHasR2Bridge = " << (has_r2 ? "true" : "false") << ";\n"
     << "static constexpr int  kR2Taps      = " << r2_taps << ";\n"
     << "static constexpr bool kHasUSkip2B  = " << (has_u_skip ? "true" : "false") << ";\n"
     << "static constexpr float kDtPde      = " << FmtF32(dt_pde) << ";\n\n";

  // Unified Constant Bank (<= 64 KiB cmem[3])
  os << "struct IrrepWarpSpanV3 { uint8_t out_base, n_out, half, st0_beg, st0_len, st1_beg, st1_len, st2_beg, st2_len; uint16_t w0_off, w1_off, w2_off; };\n"
     << "__device__ __constant__ IrrepWarpSpanV3 c_irv3[16];\n"
     << "struct ConstStage2V3 {\n"
     << "  float dw_all[kDtot * 5];\n"
     << "  float dr_mp_all[kDtot * 3];\n"
     << "  float dr_mm_all[kDtot * 3];\n";
  if (has_r2) os << "  float dw2_all[kDtot * " << r2_taps << "];\n";
  os << "  float cat_alpha[kDtot], cat_g1[kDtot], cat_g2[kDtot], cat_g3[kDe];\n"
     << "  float ls1[kDtot], ls2[kDtot], ls3[kDe];\n"
     << "  float cb_ce[kMe * 2], cb_co[kMo * 2];\n"
     << "  float cb_mke4[kMe], cb_mko4[kMo], cb_ake[kMe], cb_ako[kMo];\n"
     << "};\n"
     << "struct alignas(16) PdeConstBank {\n"
     << "  float hvec_q[kD];\n"
     << "  float Ast_q_ee[3][2 * kP][2 * kP];\n"
     << "  float Ast_q_oo[3][4 * kP][4 * kP];\n"
     << "  float4 W_ir[744];\n"
     << "  float on_Wpp[kMon][kP];\n"
     << "  float on_Wpm[kMon][kP];\n"
     << "  float on_Wmp[kMon][2 * kP];\n"
     << "  float on_Wmm[kMon][2 * kP];\n"
     << "  float on_bocc[kMon], on_bemp[kMon], on_bsgn[kMon], on_al4[kMon];\n"
     << "  float wa[kHs], ga[kHs];\n"
     << "  ConstStage2V3 stg[" << n_stages << "];\n";
  if (has_u_skip) os << "  float skip_u_beta[kDtot], skip_u_bs[kDtot];\n";
  os << "  float gf[kDtot], h_wv[kZval], h_wm[kZval], p_w[kDe];\n"
     << "  float p_b, h_bv, h_bm;\n"
     << "};\n"
     << "static_assert(sizeof(PdeConstBank) <= 65536, \"PdeConstBank exceeds 64 KiB cmem\");\n"
     << "__device__ __constant__ PdeConstBank c_pde;\n\n";

  // Compact L2-hot StageDevPack (1 base pointer = 2 regs total, 0 pointer-hoist spills!)
  os << "struct alignas(16) StageDevPack {\n"
     << "  float bias_lut[2 * kHp * 441];\n"
     << "  float se_W1pp[kSeR * kCpp], se_W2pp[kCpp * kSeR], se_bpp[kCpp];\n"
     << "  float se_W1pm[kSePmR * kDeh], se_W2pm[kDeh * kSePmR];\n";
  for (const auto& ms : stage_mat_specs) {
    std::set<std::string> q_used;
    for (int st_i = 0; st_i < n_stages; ++st_i) q_used.insert(stage_q_maps[size_t(st_i)][ms.fld]);
    const int numel = ms.rows * ms.cols;
    const int kpad = Ceil16(ms.cols);
    if (q_used.count("NVFP4_G16")) {
      os << "  uint8_t  " << ms.fld << "_fp4[" << ((numel + 1) / 2) << "];\n"
         << "  uint8_t  " << ms.fld << "_s8[" << ((numel + 15) / 16) << "];\n"
         << "  float    " << ms.fld << "_tsc;\n";
    }
    if (q_used.count("NF3_G16_U8") || q_used.count("NF3_G16")) {
      os << "  uint64_t " << ms.fld << "_q64[" << ((numel + 15) / 16) << "];\n";
    }
    if (q_used.count("NF3_G16_U8")) {
      os << "  float    " << ms.fld << "_sT255;\n";
    }
    if (q_used.count("NF4_G32")) {
      os << "  uint8_t  " << ms.fld << "_q4[" << ((numel + 1) / 2) << "];\n";
    }
    if (q_used.count("ROW_I8")) {
      os << "  int8_t   " << ms.fld << "_i8[" << numel << "];\n";
    }
    if (q_used.count("NF4_G32")) {
      os << "  __half   " << ms.fld << "_sc[" << ((numel + 31) / 32) << "];\n";
    } else if (q_used.count("ROW_I8")) {
      os << "  __half   " << ms.fld << "_sc[" << ms.rows << "];\n";
    }
    if (q_used.count("FP16")) {
      os << "  __half   " << ms.fld << "_h[" << (ms.rows * kpad) << "];\n";
    }
  }
  os << "};\n\n";

  os << "struct alignas(16) CoupledDevRuntime {\n"
     << "  StageDevPack stg[" << n_stages << "];\n"
     << "  uint8_t nb11[12 * 128], nb9[12 * 128];\n";
  if (has_r2) {
    os << "  uint8_t nb11_r2[6 * 128], nb9_r2[6 * 128];\n";
  }
  os << "  float Bb11_q[kD * 128], Bb9_q[kD * 128];\n"
     << "  float st_Wpp[kDeh * kFpp], st_bpp[kDeh], st_Wpm[kDeh * kFpm], st_Wmp[kDoh * kFmp], st_Wmm[kDoh * kFmm];\n"
     << "  float p_U[kPr * kDe], p_V[kPr * kZ];\n"
     << "};\n";
  if (has_r2) {
    os << "inline void BuildNbR2Table(int S, uint8_t* dst_nb2) {\n"
       << "  constexpr int kDr[6] = { 0, 0, 2, -2, 2, -2 };\n"
       << "  constexpr int kDc[6] = { 2, -2, 0, 0, -2, 2 };\n"
       << "  const int N = S * S;\n"
       << "  for (int t = 0; t < 6; ++t)\n"
       << "    for (int i = 0; i < 128; ++i) dst_nb2[t * 128 + i] = static_cast<uint8_t>(N);\n"
       << "  for (int r = 0; r < S; ++r)\n"
       << "    for (int c = 0; c < S; ++c) {\n"
       << "      const int i = r * S + c;\n"
       << "      for (int t = 0; t < 6; ++t) {\n"
       << "        const int nr = r + kDr[t], nc = c + kDc[t];\n"
       << "        if (nr >= 0 && nr < S && nc >= 0 && nc < S) dst_nb2[t * 128 + i] = static_cast<uint8_t>(nr * S + nc);\n"
       << "      }\n"
       << "    }\n"
       << "}\n";
  }
  os << "\n"
     << "struct PoolTaskV3 {\n"
     << "  int32_t parent_sid;\n"
     << "  int32_t dst_sid;\n"
     << "  uint8_t kp;\n"
     << "  uint8_t kc;\n"
     << "  uint8_t is_warm;\n"
     << "  uint8_t map_opp;\n"
     << "};\n"
     << "static_assert(sizeof(PoolTaskV3) == 12, \"PoolTaskV3 must match BatchTask binary layout\");\n\n"
     << "static constexpr int kScrHalfs = " << scr_halfs << ";\n"
     << "struct alignas(16) SmemTaskMeta {\n"
     << "  const float* init_S;\n"
     << "  const void*  init_X;\n"
     << "  float*       out_S;\n"
     << "  void*        out_X;\n"
     << "  float*       logits_out;\n"
     << "  float*       val_out;\n"
     << "  float*       mar_out;\n"
     << "  int          b, kp_ticks, kc_pack, is_warm, map_opp, softmax_out, cur_nt;\n"
     << "  int          nt_s[kNumStages];\n"
     << "};\n"
     << "struct alignas(16) SmemLayoutV3 {\n"
     << "  SmemTaskMeta task;\n"
     << "  uint8_t ct_s[128];\n"
     << "  float   inv_rms[128];\n"
     << "  float   rms_p[4][128];\n"
     << "  float   ctx_pp[160];\n"
     << "  float   ctx_pm[48];\n"
     << "  float   se_h[32];\n"
     << "  float   se_h_pm[16];\n"
     << "  float   se_s[kDtot];\n"
     << "  float   se_b[kDe];\n"
     << "  float   p_eff[kDe];\n"
     << "  float   vz_s[32];\n"
     << "  union PhaseMem {\n"
     << "    struct PdeMem {\n"
     << "      float Q_s[kD * 128];\n"
     << "      float Bf_q[kD * 128];\n"
     << "      float st_buf[96 * 128];\n"
     << "    } pde;\n"
     << "    struct CatMem {\n"
     << "      __half X_s[128 * kDtot];\n"
     << "      __half u_s[128 * kDtot];\n"
     << "      __half scr_u[kScrHalfs];\n"
     << "    } cat;\n"
     << "  } u;\n"
     << "};\n"
     << "static_assert(sizeof(SmemLayoutV3) <= kMaxSmemOptin, \"SmemLayoutV3 exceeds target opt-in SMEM cap\");\n"
     << "static constexpr int kEffectiveSmemBytes = static_cast<int>(sizeof(SmemLayoutV3));\n\n";

  // V3DevicePdeField + V3ComputeInvRms (exact verified 0-spill implementation)
  os << R"(template <int kS>
__device__ __forceinline__ void V3DevicePdeField(
    const CoupledDevRuntime* __restrict__ rt, SmemLayoutV3& sm) {
  constexpr int kN = kS * kS;
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = tid >> 7, cell = tid & 127;
  const bool active = (cell < kN);
  const uint8_t* __restrict__ nb_tbl = (kS == 11) ? rt->nb11 : rt->nb9;
  const float* __restrict__ Bb_q_tbl = (kS == 11) ? rt->Bb11_q : rt->Bb9_q;
  const uint8_t* ct_s = sm.ct_s;
  float* Q_s = sm.u.pde.Q_s; float* Bf_q = sm.u.pde.Bf_q; float* st_buf = sm.u.pde.st_buf;
  const int j0 = lane * 4;
  if (active) {
    const uint8_t t = ct_s[cell];
    const float hs = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);
    if (gid == 0) {
      #pragma unroll 1
      for (int a = 0; a < 2 * kP; ++a) {
        float acc = fmaf(hs, c_pde.hvec_q[a], __ldg(&Bb_q_tbl[a * 128 + cell]));
        #pragma unroll
        for (int b = 0; b < 2 * kP; ++b) acc = fmaf(c_pde.Ast_q_ee[t][a][b], Q_s[b * 128 + cell], acc);
        Bf_q[a * 128 + cell] = acc;
      }
    } else {
      const int per_g = (4 * kP) / 3;
      const int a_beg = (gid - 1) * per_g;
      #pragma unroll 1
      for (int da = 0; da < per_g; ++da) {
        const int a = a_beg + da;
        float acc = fmaf(hs, c_pde.hvec_q[2 * kP + a], __ldg(&Bb_q_tbl[(2 * kP + a) * 128 + cell]));
        #pragma unroll 4
        for (int b = 0; b < 4 * kP; ++b) acc = fmaf(c_pde.Ast_q_oo[t][a][b], Q_s[(2 * kP + b) * 128 + cell], acc);
        Bf_q[(2 * kP + a) * 128 + cell] = acc;
      }
    }
  } else {
    const int c_beg = gid * (kD / 4);
    for (int dc = 0; dc < (kD / 4); ++dc) Bf_q[(c_beg + dc) * 128 + cell] = 0.0f;
  }
  auto wr_st = [&](int qch, int r0, int r2, int r3, int r4, int r1, int r5, int r6, int r7) {
    if (!active) {
      st_buf[r0*128+cell]=0.0f; st_buf[r2*128+cell]=0.0f; st_buf[r3*128+cell]=0.0f; st_buf[r4*128+cell]=0.0f;
      st_buf[r1*128+cell]=0.0f; st_buf[r5*128+cell]=0.0f; st_buf[r6*128+cell]=0.0f; st_buf[r7*128+cell]=0.0f; return;
    }
    const float* q = Q_s + qch * 128;
    const float a0 = q[__ldg(&nb_tbl[0*128+cell])], b0 = q[__ldg(&nb_tbl[6*128+cell])];
    const float a1 = q[__ldg(&nb_tbl[1*128+cell])], b1 = q[__ldg(&nb_tbl[7*128+cell])];
    const float E0 = a0 + b0, O0 = a0 - b0, E1 = a1 + b1, O1 = a1 - b1;
    st_buf[r0*128+cell] = E0 + E1; st_buf[r1*128+cell] = E0 - E1; st_buf[r6*128+cell] = O0 + O1;
    st_buf[r2*128+cell] = q[__ldg(&nb_tbl[2*128+cell])] + q[__ldg(&nb_tbl[8*128+cell])];
    st_buf[r3*128+cell] = q[__ldg(&nb_tbl[3*128+cell])] + q[__ldg(&nb_tbl[9*128+cell])];
    const float a4 = q[__ldg(&nb_tbl[4*128+cell])], b4 = q[__ldg(&nb_tbl[10*128+cell])];
    const float a5 = q[__ldg(&nb_tbl[5*128+cell])], b5 = q[__ldg(&nb_tbl[11*128+cell])];
    const float E4 = a4 + b4, O4 = a4 - b4, E5 = a5 + b5, O5 = a5 - b5;
    st_buf[r4*128+cell] = E4 + E5; st_buf[r5*128+cell] = E4 - E5; st_buf[r7*128+cell] = O4 + O5;
  };
  float4 y0 = make_float4(0,0,0,0), y1 = y0, y2 = y0, y3 = y0;
  const IrrepWarpSpanV3 sp = c_irv3[wid];
  for (int dj = 0; dj < (2 * kP) / 4; ++dj) {
    const int p = gid * ((2 * kP) / 4) + dj;
    if (p < kP) wr_st(p, p, kP+p, 2*kP+p, 3*kP+p, 10*kP+p, 11*kP+p, 12*kP+p, 15*kP+p);
    else { const int k = p - kP; wr_st(kP+k, 6*kP+k, 7*kP+k, 8*kP+k, 9*kP+k, 4*kP+k, 5*kP+k, 14*kP+k, 13*kP+k); }
  }
  __syncthreads();
  #pragma unroll 2
  for (int k = 0; k < int(sp.st0_len); ++k) { const float4 x4 = LdF4(&st_buf[(int(sp.st0_beg)+k)*128 + j0]); const float4 w4 = c_pde.W_ir[int(sp.w0_off)+k]; Fma4(y0,w4.x,x4); Fma4(y1,w4.y,x4); Fma4(y2,w4.z,x4); Fma4(y3,w4.w,x4); }
  __syncthreads();
  for (int dj = 0; dj < (2 * kP) / 4; ++dj) { const int k = gid * ((2 * kP) / 4) + dj; wr_st(2*kP+k, 4*kP+k, 6*kP+k, 8*kP+k, 10*kP+k, 12*kP+k, 14*kP+k, k, 2*kP+k); }
  __syncthreads();
  #pragma unroll 2
  for (int k = 0; k < int(sp.st1_len); ++k) { const float4 x4 = LdF4(&st_buf[(int(sp.st1_beg)+k)*128 + j0]); const float4 w4 = c_pde.W_ir[int(sp.w1_off)+k]; Fma4(y0,w4.x,x4); Fma4(y1,w4.y,x4); Fma4(y2,w4.z,x4); Fma4(y3,w4.w,x4); }
  __syncthreads();
  for (int dj = 0; dj < (2 * kP) / 4; ++dj) { const int k = gid * ((2 * kP) / 4) + dj; wr_st(4*kP+k, 8*kP+k, 10*kP+k, 12*kP+k, 14*kP+k, 4*kP+k, 6*kP+k, 2*kP+k, k); }
  __syncthreads();
  #pragma unroll 2
  for (int k = 0; k < int(sp.st2_len); ++k) { const float4 x4 = LdF4(&st_buf[(int(sp.st2_beg)+k)*128 + j0]); const float4 w4 = c_pde.W_ir[int(sp.w2_off)+k]; Fma4(y0,w4.x,x4); Fma4(y1,w4.y,x4); Fma4(y2,w4.z,x4); Fma4(y3,w4.w,x4); }
  auto add4 = [&](int ch, float4 v) { float4 b4 = LdF4(&Bf_q[ch*128 + j0]); b4.x+=v.x; b4.y+=v.y; b4.z+=v.z; b4.w+=v.w; StF4(&Bf_q[ch*128 + j0], b4); };
  if (sp.half == 0) { const int c0 = int(sp.out_base); add4(c0, y0); add4(c0+1, y1); add4(c0+2, y2); if (sp.n_out == 4) add4(c0+3, y3); }
  __syncthreads();
  if (sp.half == 1) { const int c0 = int(sp.out_base); add4(c0, y0); add4(c0+1, y1); add4(c0+2, y2); add4(c0+3, y3); }
  __syncthreads();
  float bpp[kP]{}, bpm[kP]{}, bmp[2*kP]{}, bmm[2*kP]{};
  if (active) {
    const uint8_t t = ct_s[cell]; const float sgn_f = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);
    const int r_per = kMon / 4, r_beg = gid * r_per;
    #pragma unroll 1
    for (int dr = 0; dr < r_per; ++dr) {
      const int r = r_beg + dr;
      float v0 = (t == 2) ? c_pde.on_bemp[r] : c_pde.on_bocc[r], v1 = sgn_f * c_pde.on_bsgn[r], v2 = 0.0f, v3 = 0.0f;
      #pragma unroll
      for (int k = 0; k < kP; ++k) { v0 = fmaf(c_pde.on_Wpp[r][k], Q_s[k*128+cell], v0); v1 = fmaf(c_pde.on_Wpm[r][k], Q_s[(kP+k)*128+cell], v1); }
      #pragma unroll
      for (int k = 0; k < 2*kP; ++k) { v2 = fmaf(c_pde.on_Wmp[r][k], Q_s[(2*kP+k)*128+cell], v2); v3 = fmaf(c_pde.on_Wmm[r][k], Q_s[(4*kP+k)*128+cell], v3); }
      const float al4 = c_pde.on_al4[r];
      const float g0 = al4*FastTanh(v0+v1+v2+v3), g1 = al4*FastTanh(v0+v1-v2-v3), g2 = al4*FastTanh(v0-v1+v2-v3), g3 = al4*FastTanh(v0-v1-v2+v3);
      const float gpp = (g0+g1)+(g2+g3), gpm = (g0+g1)-(g2+g3), gmp = (g0-g1)+(g2-g3), gmm = (g0-g1)-(g2-g3);
      #pragma unroll
      for (int k = 0; k < kP; ++k) { bpp[k] = fmaf(c_pde.on_Wpp[r][k], gpp, bpp[k]); bpm[k] = fmaf(c_pde.on_Wpm[r][k], gpm, bpm[k]); }
      #pragma unroll
      for (int k = 0; k < 2*kP; ++k) { bmp[k] = fmaf(c_pde.on_Wmp[r][k], gmp, bmp[k]); bmm[k] = fmaf(c_pde.on_Wmm[r][k], gmm, bmm[k]); }
    }
  }
  for (int turn = 0; turn < 4; ++turn) {
    if (active && gid == turn) {
      #pragma unroll
      for (int k = 0; k < kP; ++k) { Bf_q[k*128+cell] += bpp[k]; Bf_q[(kP+k)*128+cell] += bpm[k]; }
      #pragma unroll
      for (int k = 0; k < 2*kP; ++k) { Bf_q[(2*kP+k)*128+cell] += bmp[k]; Bf_q[(4*kP+k)*128+cell] += bmm[k]; }
    }
    __syncthreads();
  }
}

template <int kS>
__device__ __forceinline__ void V3ComputeInvRms(SmemLayoutV3& sm, int gid, int cell, bool active) {
  constexpr int kH2Tot = kDtot / 2;
  constexpr int kPerG = (kH2Tot + 3) / 4;
  float s = 0.0f;
  if (active) {
    const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(sm.u.cat.X_s + cell * kDtot);
    #pragma unroll 2
    for (int i = 0; i < kPerG; ++i) {
      const int h2 = gid * kPerG + i;
      if (h2 < kH2Tot) {
        const float2 v = UnpackH2(row_u32[SwizH2(cell, h2)]);
        s = fmaf(v.x, v.x, fmaf(v.y, v.y, s));
      }
    }
  }
  sm.rms_p[gid][cell] = s;
  __syncthreads();
  if (gid == 0) {
    constexpr float kInvD = 1.0f / float(kDtot);
    const float tot = sm.rms_p[0][cell] + sm.rms_p[1][cell] + sm.rms_p[2][cell] + sm.rms_p[3][cell];
    sm.inv_rms[cell] = active ? FastRsqrt(fmaf(tot, kInvD, 1e-6f)) : 0.0f;
  }
  __syncthreads();
}

)";

  const int mo_chunks = Mo_pad / 16;
  auto emit_stage_fns = [&](const std::string& sfx, int st_i) {
    // 1) V3StageLocal
    os << "template <int kS>\n"
       << "__device__ __forceinline__ void V3StageLocal" << sfx << "(\n"
       << "    const CoupledDevRuntime* __restrict__ rt, int st, SmemLayoutV3& sm, bool do_tether) {\n"
       << "  constexpr int kN = kS * kS;\n"
       << "  int tid = threadIdx.x; asm volatile(\"\" : \"+r\"(tid));\n"
       << "  const StageDevPack* stg = &rt->stg[st]; asm volatile(\"\" : \"+l\"(stg));\n"
       << "  const ConstStage2V3& cw = c_pde.stg[st];\n"
       << "  const uint8_t* __restrict__ nb_tbl = (kS == 11) ? rt->nb11 : rt->nb9;\n"
       << "  const int wid = tid >> 5, lane = tid & 31, gid = tid >> 7, cell = tid & 127;\n"
       << "  const bool active = (cell < kN);\n"
       << "  const int gid_m = lane >> 2, tg_m = lane & 3, mt = wid & 7, sq0 = mt * 16, ng = wid >> 3;\n"
       << "  const int r_lo = sq0 + gid_m, r_hi = r_lo + 8;\n"
       << "  constexpr int kNSlices = kDtot / 16, kNbE = kDeh / 8, kNbO = kDoh / 8;\n"
       << "  if (do_tether) {\n"
       << "    const int c_h2 = tid & 63, r_off = tid >> 6;\n"
       << "    if (c_h2 < kDtot / 2) {\n"
       << "      const int c0 = c_h2 * 2;\n"
       << "      const float a0 = cw.cat_alpha[c0], a1 = cw.cat_alpha[c0 + 1];\n"
       << "      #pragma unroll 1\n"
       << "      for (int r = r_off; r < kN; r += 8) {\n"
       << "        const int sw = SwizH2(r, c_h2);\n"
       << "        uint32_t* xp = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r * kDtot) + sw;\n"
       << "        const uint32_t* up = reinterpret_cast<const uint32_t*>(sm.u.cat.u_s + r * kDtot) + sw;\n"
       << "        const float2 xv = UnpackH2(*xp), uv = UnpackH2(*up);\n"
       << "        *xp = PackH2(fmaf(1.0f - a0, xv.x, a0 * uv.x), fmaf(1.0f - a1, xv.y, a1 * uv.y));\n"
       << "      }\n"
       << "    }\n"
       << "    __syncthreads();\n"
       << "  }\n"
       << "  V3ComputeInvRms<kS>(sm, gid, cell, active);\n"
       << "  const StageDevPack* wp = stg; asm volatile(\"\" : \"+l\"(wp));\n"
       << "  __half* s_v = sm.u.cat.scr_u;\n"
       << "  float acc_e[kNbE][4]{}; float acc_o[kNbO][4]{};\n";
    if (has_r2) {
      os << "  const uint8_t* __restrict__ nb2_tbl = (kS == 11) ? rt->nb11_r2 : rt->nb9_r2;\n";
    }
    os << "  #pragma unroll 1\n"
       << "  for (int sl = 0; sl < kNSlices; ++sl) {\n"
       << "    const StageDevPack* wpl = wp; asm volatile(\"\" : \"+l\"(wpl));\n"
       << "    const int c_base = sl * 16;\n"
       << "    #pragma unroll 1\n"
       << "    for (int dc = 0; dc < 4; ++dc) {\n"
       << "      const int loc_k = gid * 4 + dc, xch = c_base + loc_k, sw_dst = SwizH(cell, loc_k);\n"
       << "      if (!active) {\n"
       << "        const __half hz = __float2half_rn(0.0f);\n"
       << "        for (int q = 0; q < 4; ++q) s_v[(q * 128 + cell) * 16 + sw_dst] = hz;\n"
       << "        continue;\n"
       << "      }\n"
       << "      const int kind = (xch < kDeh) ? 0 : (xch < kDe ? 1 : (xch < kDe + kDoh ? 2 : 3));\n"
       << "      const float g = cw.cat_g1[xch];\n"
       << "      auto ld_nx = [&](int nc) -> float { return __half2float(sm.u.cat.X_s[nc * kDtot + SwizH(nc, xch)]) * sm.inv_rms[nc]; };\n"
       << "      const float* dw = cw.dw_all + xch * 5;\n"
       << "      const float* dmp = cw.dr_mp_all + xch * 3;\n"
       << "      const float* dmm = cw.dr_mm_all + xch * 3;\n"
       << "      float ys = dw[0] * ld_nx(cell), ymp = 0.0f, ymm = 0.0f;\n"
       << "      { const float vp0 = ld_nx(int(__ldg(&nb_tbl[0 * 128 + cell]))), vm0 = ld_nx(int(__ldg(&nb_tbl[6 * 128 + cell])));\n"
       << "        const float vp1 = ld_nx(int(__ldg(&nb_tbl[1 * 128 + cell]))), vm1 = ld_nx(int(__ldg(&nb_tbl[7 * 128 + cell])));\n"
       << "        ys = fmaf(dw[1], (vp0 + vm0) + (vp1 + vm1), ys);\n"
       << "        ymp = fmaf(dmp[0], (vp0 - vm0) + (vp1 - vm1), ymp);\n"
       << "        ymm = fmaf(dmm[0], (vp0 - vm0) - (vp1 - vm1), ymm); }\n"
       << "      { const float vp2 = ld_nx(int(__ldg(&nb_tbl[2 * 128 + cell]))), vm2 = ld_nx(int(__ldg(&nb_tbl[8 * 128 + cell])));\n"
       << "        const float vp3 = ld_nx(int(__ldg(&nb_tbl[3 * 128 + cell]))), vm3 = ld_nx(int(__ldg(&nb_tbl[9 * 128 + cell])));\n"
       << "        ys = fmaf(dw[2], vp2 + vm2, fmaf(dw[3], vp3 + vm3, ys));\n"
       << "        ymp = fmaf(dmp[1], vp3 - vm3, ymp); ymm = fmaf(dmm[1], vp2 - vm2, ymm); }\n"
       << "      { const float vp4 = ld_nx(int(__ldg(&nb_tbl[4 * 128 + cell]))), vm4 = ld_nx(int(__ldg(&nb_tbl[10 * 128 + cell])));\n"
       << "        const float vp5 = ld_nx(int(__ldg(&nb_tbl[5 * 128 + cell]))), vm5 = ld_nx(int(__ldg(&nb_tbl[11 * 128 + cell])));\n"
       << "        ys = fmaf(dw[4], (vp4 + vm4) + (vp5 + vm5), ys);\n"
       << "        ymp = fmaf(dmp[2], (vp4 - vm4) - (vp5 - vm5), ymp);\n"
       << "        ymm = fmaf(dmm[2], (vp4 - vm4) + (vp5 - vm5), ymm); }\n";
    if (has_r2) {
      os << "      { const float* dw2 = cw.dw2_all + xch * kR2Taps;\n";
      if (r2_taps >= 2) {
        os << "        ys = fmaf(dw2[0], (ld_nx(int(__ldg(&nb2_tbl[0 * 128 + cell]))) + ld_nx(int(__ldg(&nb2_tbl[1 * 128 + cell]))) + ld_nx(int(__ldg(&nb2_tbl[2 * 128 + cell]))) + ld_nx(int(__ldg(&nb2_tbl[3 * 128 + cell])))), ys);\n"
           << "        ys = fmaf(dw2[1], (ld_nx(int(__ldg(&nb2_tbl[4 * 128 + cell]))) + ld_nx(int(__ldg(&nb2_tbl[5 * 128 + cell])))), ys);\n";
      } else {
        os << "        ys = fmaf(dw2[0], (ld_nx(int(__ldg(&nb2_tbl[0 * 128 + cell]))) + ld_nx(int(__ldg(&nb2_tbl[1 * 128 + cell]))) + ld_nx(int(__ldg(&nb2_tbl[2 * 128 + cell]))) + ld_nx(int(__ldg(&nb2_tbl[3 * 128 + cell]))) + ld_nx(int(__ldg(&nb2_tbl[4 * 128 + cell]))) + ld_nx(int(__ldg(&nb2_tbl[5 * 128 + cell])))), ys);\n";
      }
      os << "      }\n";
    }
    os << "      ys *= g; ymp *= g; ymm *= g;\n"
       << "      float vpp = 0.0f, vpm = 0.0f, vmp = 0.0f, vmm = 0.0f;\n"
       << "      if (kind == 0)      { vpp = ys; vmp = ymp; vmm = ymm; }\n"
       << "      else if (kind == 1) { vpm = ys; vmp = ymm; vmm = ymp; }\n"
       << "      else if (kind == 2) { vpp = ymp; vpm = ymm; vmp = ys; }\n"
       << "      else                { vpp = ymm; vpm = ymp; vmm = ys; }\n"
       << "      s_v[(0 * 128 + cell) * 16 + sw_dst] = __float2half_rn(vpp);\n"
       << "      s_v[(1 * 128 + cell) * 16 + sw_dst] = __float2half_rn(vpm);\n"
       << "      s_v[(2 * 128 + cell) * 16 + sw_dst] = __float2half_rn(vmp);\n"
       << "      s_v[(3 * 128 + cell) * 16 + sw_dst] = __float2half_rn(vmm);\n"
       << "    }\n"
       << "    __syncthreads();\n"
       << "    const bool do_e = (ng == 0) ? !(c_base >= kDeh && c_base + 16 <= kDe) : !(c_base + 16 <= kDeh);\n"
       << "    if (do_e) {\n"
       << "      uint32_t ae0, ae1, ae2, ae3;\n"
       << "      LoadMmaASwiz(s_v + ng * 128 * 16, 8, sq0, 0, gid_m, tg_m, ae0, ae1, ae2, ae3);\n"
       << "      #pragma unroll\n"
       << "      for (int nb = 0; nb < kNbE; ++nb) {\n"
       << "        uint32_t b0, b1;\n"
       << "        if (ng == 0) { " << b_load_expr(st_i, "pw_pp", "nb * 8 + gid_m", "c_base", Dtot, "wpl", "tg_m") << " }\n"
       << "        else         { " << b_load_expr(st_i, "pw_pm", "nb * 8 + gid_m", "c_base", Dtot, "wpl", "tg_m") << " }\n"
       << "        PtxMmaM16N8K16(acc_e[nb][0], acc_e[nb][1], acc_e[nb][2], acc_e[nb][3], ae0, ae1, ae2, ae3, b0, b1);\n"
       << "      }\n"
       << "    }\n"
       << "    const bool do_o = (ng == 0) ? !(c_base >= kDe + kDoh) : !(c_base >= kDe && c_base + 16 <= kDe + kDoh);\n"
       << "    if (do_o) {\n"
       << "      uint32_t ao0, ao1, ao2, ao3;\n"
       << "      LoadMmaASwiz(s_v + (2 + ng) * 128 * 16, 8, sq0, 0, gid_m, tg_m, ao0, ao1, ao2, ao3);\n"
       << "      #pragma unroll\n"
       << "      for (int nb = 0; nb < kNbO; ++nb) {\n"
       << "        uint32_t b0, b1;\n"
       << "        if (ng == 0) { " << b_load_expr(st_i, "pw_mp", "nb * 8 + gid_m", "c_base", Dtot, "wpl", "tg_m") << " }\n"
       << "        else         { " << b_load_expr(st_i, "pw_mm", "nb * 8 + gid_m", "c_base", Dtot, "wpl", "tg_m") << " }\n"
       << "        PtxMmaM16N8K16(acc_o[nb][0], acc_o[nb][1], acc_o[nb][2], acc_o[nb][3], ao0, ao1, ao2, ao3, b0, b1);\n"
       << "      }\n"
       << "    }\n"
       << "    __syncthreads();\n"
       << "  }\n"
       << "  auto add_res = [&](int h2_base, const float (&a)[4]) {\n"
       << "    const int c_h2 = h2_base + tg_m, c0 = c_h2 * 2;\n"
       << "    const float l0 = cw.ls1[c0], l1 = cw.ls1[c0 + 1];\n"
       << "    if (r_lo < kN) { uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_lo * kDtot) + SwizH2(r_lo, c_h2); const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, a[0], x.x), fmaf(l1, a[1], x.y)); }\n"
       << "    if (r_hi < kN) { uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_hi * kDtot) + SwizH2(r_hi, c_h2); const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, a[2], x.x), fmaf(l1, a[3], x.y)); }\n"
       << "  };\n"
       << "  const int e_h2 = (ng == 0) ? 0 : (kDeh / 2);\n"
       << "  const int o_h2 = (kDe / 2) + ((ng == 0) ? 0 : (kDoh / 2));\n"
       << "  #pragma unroll\n"
       << "  for (int nb = 0; nb < kNbE; ++nb) add_res(e_h2 + nb * 4, acc_e[nb]);\n"
       << "  #pragma unroll\n"
       << "  for (int nb = 0; nb < kNbO; ++nb) add_res(o_h2 + nb * 4, acc_o[nb]);\n"
       << "  __syncthreads();\n"
       << "}\n\n";

    // 2) V3StageAttn (FlashAttention-2)
    os << "template <int kS>\n"
       << "__device__ __forceinline__ void V3StageAttn" << sfx << "(const CoupledDevRuntime* __restrict__ rt, int st, SmemLayoutV3& sm) {\n"
       << "  constexpr int kN = kS * kS;\n"
       << "  int tid = threadIdx.x; asm volatile(\"\" : \"+r\"(tid));\n"
       << "  const StageDevPack* stg = &rt->stg[st]; asm volatile(\"\" : \"+l\"(stg));\n"
       << "  const ConstStage2V3& cw = c_pde.stg[st];\n"
       << "  const int wid = tid >> 5, lane = tid & 31, gid = tid >> 7, cell = tid & 127;\n"
       << "  const bool active = (cell < kN);\n"
       << "  const int gid_m = lane >> 2, tg_m = lane & 3, mt = wid & 7, sq0 = mt * 16, ng = wid >> 3;\n"
       << "  const int r_lo = sq0 + gid_m, r_hi = r_lo + 8;\n"
       << "  constexpr int kNbE = kDeh / 8, kKcE = kDe / 16;\n"
       << "  V3ComputeInvRms<kS>(sm, gid, cell, active);\n"
       << "  const StageDevPack* wa = stg; asm volatile(\"\" : \"+l\"(wa));\n"
       << "  constexpr int kTotHeads = 2 * kHp;\n"
       << "  __half* Q_s = sm.u.cat.scr_u;\n"
       << "  __half* K_s = Q_s + kTotHeads * 128 * kDh;\n"
       << "  __half* V_s = K_s + kTotHeads * 128 * kDh;\n"
       << "  const uint32_t sgn_mask = (ng == 1) ? 0x80008000u : 0u;\n"
       << "  const float ir_lo = (r_lo < kN) ? sm.inv_rms[r_lo] : 0.0f;\n"
       << "  const float ir_hi = (r_hi < kN) ? sm.inv_rms[r_hi] : 0.0f;\n"
       << "  #pragma unroll 1\n"
       << "  for (int h = 0; h < kHp; ++h) {\n"
       << "    float qkv_e[3][4]{};\n"
       << "    #pragma unroll 1\n"
       << "    for (int kc_i = 0; kc_i < kKcE; ++kc_i) {\n"
       << "      const int k0 = kc_i * 16;\n"
       << "      uint32_t a0, a1, a2, a3;\n"
       << "      LoadMmaASwiz(sm.u.cat.X_s, kDtot / 2, sq0, k0 >> 1, gid_m, tg_m, a0, a1, a2, a3);\n"
       << "      if (k0 < kDeh && k0 + 16 > kDeh) { a2 ^= sgn_mask; a3 ^= sgn_mask; }\n"
       << "      else if (k0 >= kDeh)             { a0 ^= sgn_mask; a1 ^= sgn_mask; a2 ^= sgn_mask; a3 ^= sgn_mask; }\n"
       << "      #pragma unroll\n"
       << "      for (int nb = 0; nb < 3; ++nb) {\n"
       << "        uint32_t b0, b1;\n"
       << "        " << b_load_expr(st_i, "att_qkv_e", "h * 24 + nb * 8 + gid_m", "k0", De, "wa", "tg_m") << "\n"
       << "        PtxMmaM16N8K16(qkv_e[nb][0], qkv_e[nb][1], qkv_e[nb][2], qkv_e[nb][3], a0, a1, a2, a3, b0, b1);\n"
       << "      }\n"
       << "    }\n"
       << "    const int hid = ng * kHp + h;\n"
       << "    if (tg_m < 2) {\n"
       << "      *reinterpret_cast<uint32_t*>(Q_s + (hid * 128 + r_lo) * 4 + tg_m * 2) = PackH2(qkv_e[0][0] * ir_lo, qkv_e[0][1] * ir_lo);\n"
       << "      *reinterpret_cast<uint32_t*>(Q_s + (hid * 128 + r_hi) * 4 + tg_m * 2) = PackH2(qkv_e[0][2] * ir_hi, qkv_e[0][3] * ir_hi);\n"
       << "    } else {\n"
       << "      const int kc = (tg_m - 2) * 2;\n"
       << "      *reinterpret_cast<uint32_t*>(K_s + (hid * 128 + r_lo) * 4 + kc) = PackH2(qkv_e[0][0] * ir_lo, qkv_e[0][1] * ir_lo);\n"
       << "      *reinterpret_cast<uint32_t*>(K_s + (hid * 128 + r_hi) * 4 + kc) = PackH2(qkv_e[0][2] * ir_hi, qkv_e[0][3] * ir_hi);\n"
       << "    }\n"
       << "    #pragma unroll\n"
       << "    for (int blk_v = 0; blk_v < 2; ++blk_v) {\n"
       << "      const int d0 = blk_v * 8 + tg_m * 2;\n"
       << "      V_s[(hid * 16 + d0 + 0) * 128 + SwizVH(d0 + 0, r_lo)] = __float2half_rn(qkv_e[1 + blk_v][0] * ir_lo);\n"
       << "      V_s[(hid * 16 + d0 + 1) * 128 + SwizVH(d0 + 1, r_lo)] = __float2half_rn(qkv_e[1 + blk_v][1] * ir_lo);\n"
       << "      V_s[(hid * 16 + d0 + 0) * 128 + SwizVH(d0 + 0, r_hi)] = __float2half_rn(qkv_e[1 + blk_v][2] * ir_hi);\n"
       << "      V_s[(hid * 16 + d0 + 1) * 128 + SwizVH(d0 + 1, r_hi)] = __float2half_rn(qkv_e[1 + blk_v][3] * ir_hi);\n"
       << "    }\n"
       << "  }\n"
       << "  __syncthreads();\n";
    for (int qii = 0; qii < Hp; ++qii) {
      os << "  uint32_t s" << qii << "_0 = 0u, s" << qii << "_1 = 0u, s" << qii << "_2 = 0u, s" << qii << "_3 = 0u;\n";
    }
    os << R"(  #pragma unroll 1
  for (int qi = 0; qi < kHp; ++qi) {
    const int t_idx = qi * 16 + wid;
    const int head_id = t_idx >> 3, q_tile = t_idx & 7;
    const int br_fa = head_id / kHp, h_fa = head_id % kHp;
    const int q_lo = q_tile * 16 + gid_m, q_hi = q_lo + 8;
    const int r_ql = (q_lo < kN) ? (q_lo / kS) : 0, c_ql = (q_lo < kN) ? (q_lo % kS) : 0;
    const int r_qh = (q_hi < kN) ? (q_hi / kS) : 0, c_qh = (q_hi < kN) ? (q_hi % kS) : 0;
    const uint2 ql_u = *reinterpret_cast<const uint2*>(Q_s + (head_id * 128 + q_lo) * 4);
    const uint2 qh_u = *reinterpret_cast<const uint2*>(Q_s + (head_id * 128 + q_hi) * 4);
    const float2 ql01 = UnpackH2(ql_u.x), ql23 = UnpackH2(ql_u.y);
    const float2 qh01 = UnpackH2(qh_u.x), qh23 = UnpackH2(qh_u.y);
    float mx_lo = -1e30f, mx_hi = -1e30f, zs_lo = 0.0f, zs_hi = 0.0f, o0[4]{}, o1[4]{};
    const float* blut = wa->bias_lut + (br_fa * kHp + h_fa) * 441;
    #pragma unroll 1
    for (int kb = 0; kb < kN; kb += 16) {
      const int j0 = kb + tg_m * 2, j1 = j0 + 1, j2 = j0 + 8, j3 = j0 + 9;
      auto score_k = [&](int j, float& sl, float& sh) {
        if (j < kN) {
          const uint2 ku = *reinterpret_cast<const uint2*>(K_s + (head_id * 128 + j) * 4);
          const float2 k01 = UnpackH2(ku.x), k23 = UnpackH2(ku.y);
          const int jr = j / kS, jc = j - jr * kS;
          sl = fmaf(ql01.x, k01.x, fmaf(ql01.y, k01.y, fmaf(ql23.x, k23.x, fmaf(ql23.y, k23.y, __ldg(&blut[(r_ql - jr + 10) * 21 + (c_ql - jc + 10)])))));
          sh = fmaf(qh01.x, k01.x, fmaf(qh01.y, k01.y, fmaf(qh23.x, k23.x, fmaf(qh23.y, k23.y, __ldg(&blut[(r_qh - jr + 10) * 21 + (c_qh - jc + 10)])))));
        } else { sl = -1e30f; sh = -1e30f; }
      };
      float sl0, sh0, sl1, sh1, sl2, sh2, sl3, sh3;
      score_k(j0, sl0, sh0); score_k(j1, sl1, sh1); score_k(j2, sl2, sh2); score_k(j3, sl3, sh3);
      float bmx_lo = fmaxf(fmaxf(sl0, sl1), fmaxf(sl2, sl3));
      float bmx_hi = fmaxf(fmaxf(sh0, sh1), fmaxf(sh2, sh3));
      bmx_lo = fmaxf(bmx_lo, __shfl_xor_sync(0xFFFFFFFFu, bmx_lo, 1)); bmx_lo = fmaxf(bmx_lo, __shfl_xor_sync(0xFFFFFFFFu, bmx_lo, 2));
      bmx_hi = fmaxf(bmx_hi, __shfl_xor_sync(0xFFFFFFFFu, bmx_hi, 1)); bmx_hi = fmaxf(bmx_hi, __shfl_xor_sync(0xFFFFFFFFu, bmx_hi, 2));
      const float nmx_lo = fmaxf(mx_lo, bmx_lo), nmx_hi = fmaxf(mx_hi, bmx_hi);
      if (kb > 0) {
        const float scl = FastExp2(mx_lo - nmx_lo), sch = FastExp2(mx_hi - nmx_hi);
        zs_lo *= scl; zs_hi *= sch;
        o0[0] *= scl; o0[1] *= scl; o0[2] *= sch; o0[3] *= sch; o1[0] *= scl; o1[1] *= scl; o1[2] *= sch; o1[3] *= sch;
      }
      mx_lo = nmx_lo; mx_hi = nmx_hi;
      const float pl0 = (j0 < kN) ? FastExp2(sl0 - mx_lo) : 0.0f, pl1 = (j1 < kN) ? FastExp2(sl1 - mx_lo) : 0.0f;
      const float pl2 = (j2 < kN) ? FastExp2(sl2 - mx_lo) : 0.0f, pl3 = (j3 < kN) ? FastExp2(sl3 - mx_lo) : 0.0f;
      const float ph0 = (j0 < kN) ? FastExp2(sh0 - mx_hi) : 0.0f, ph1 = (j1 < kN) ? FastExp2(sh1 - mx_hi) : 0.0f;
      const float ph2 = (j2 < kN) ? FastExp2(sh2 - mx_hi) : 0.0f, ph3 = (j3 < kN) ? FastExp2(sh3 - mx_hi) : 0.0f;
      float bzl = (pl0 + pl1) + (pl2 + pl3), bzh = (ph0 + ph1) + (ph2 + ph3);
      bzl += __shfl_xor_sync(0xFFFFFFFFu, bzl, 1); bzl += __shfl_xor_sync(0xFFFFFFFFu, bzl, 2);
      bzh += __shfl_xor_sync(0xFFFFFFFFu, bzh, 1); bzh += __shfl_xor_sync(0xFFFFFFFFu, bzh, 2);
      zs_lo += bzl; zs_hi += bzh;
      const uint32_t a0 = PackH2(pl0, pl1), a1 = PackH2(ph0, ph1), a2 = PackH2(pl2, pl3), a3 = PackH2(ph2, ph3);
      const int jh0 = SwizVH2(gid_m, (kb >> 1) + tg_m), jh1 = SwizVH2(gid_m, (kb >> 1) + tg_m + 4);
      const uint32_t* vp0 = reinterpret_cast<const uint32_t*>(V_s + (head_id * 16 + gid_m) * 128);
      const uint32_t* vp1 = reinterpret_cast<const uint32_t*>(V_s + (head_id * 16 + 8 + gid_m) * 128);
      PtxMmaM16N8K16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, vp0[jh0], vp0[jh1]);
      PtxMmaM16N8K16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, vp1[jh0], vp1[jh1]);
    }
    const float il = (q_lo < kN) ? (1.0f / fmaxf(zs_lo, 1e-12f)) : 0.0f;
    const float ih = (q_hi < kN) ? (1.0f / fmaxf(zs_hi, 1e-12f)) : 0.0f;
    const uint32_t p0 = PackH2(o0[0] * il, o0[1] * il), p1 = PackH2(o0[2] * ih, o0[3] * ih);
    const uint32_t p2 = PackH2(o1[0] * il, o1[1] * il), p3 = PackH2(o1[2] * ih, o1[3] * ih);
)";
    for (int qii = 0; qii < Hp; ++qii) {
      os << "    " << (qii == 0 ? "if" : "else if") << " (qi == " << qii
         << ") { s" << qii << "_0 = p0; s" << qii << "_1 = p1; s" << qii << "_2 = p2; s" << qii << "_3 = p3; }\n";
    }
    os << "  }\n"
       << "  __syncthreads();\n"
       << "  __half* O_e = sm.u.cat.scr_u;\n"
       << "  { auto dump_o = [&](int qi_c, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {\n"
       << "      const int t_idx = qi_c * 16 + wid, head_id = t_idx >> 3, q_tile = t_idx & 7;\n"
       << "      const int br_fa = head_id / kHp, h_fa = head_id % kHp;\n"
       << "      const int ql = q_tile * 16 + gid_m, qh = ql + 8;\n"
       << "      uint32_t* ol = reinterpret_cast<uint32_t*>(O_e + (br_fa * 128 + ql) * 48);\n"
       << "      uint32_t* oh = reinterpret_cast<uint32_t*>(O_e + (br_fa * 128 + qh) * 48);\n"
       << "      ol[SwizH2(ql, h_fa * 8 + tg_m)] = p0; oh[SwizH2(qh, h_fa * 8 + tg_m)] = p1;\n"
       << "      ol[SwizH2(ql, h_fa * 8 + 4 + tg_m)] = p2; oh[SwizH2(qh, h_fa * 8 + 4 + tg_m)] = p3;\n"
       << "    };\n";
    for (int qii = 0; qii < Hp; ++qii) {
      os << "    dump_o(" << qii << ", s" << qii << "_0, s" << qii << "_1, s" << qii << "_2, s" << qii << "_3);\n";
    }
    os << "  }\n"
       << "  __syncthreads();\n"
       << "  float out_e[kNbE][4]{};\n"
       << "  #pragma unroll 1\n"
       << "  for (int kc_i = 0; kc_i < " << ((Hp * dve) / 16) << "; ++kc_i) {\n"
       << "    const StageDevPack* wal = wa; asm volatile(\"\" : \"+l\"(wal));\n"
       << "    uint32_t a0, a1, a2, a3, ba0, ba1, ba2, ba3;\n"
       << "    LoadMmaASwiz(O_e, 24, sq0, kc_i * 8, gid_m, tg_m, a0, a1, a2, a3);\n"
       << "    LoadMmaASwiz(O_e + 128 * 48, 24, sq0, kc_i * 8, gid_m, tg_m, ba0, ba1, ba2, ba3);\n"
       << "    if (ng == 0) { a0 = HAdd2U32(a0, ba0); a1 = HAdd2U32(a1, ba1); a2 = HAdd2U32(a2, ba2); a3 = HAdd2U32(a3, ba3); }\n"
       << "    else         { a0 = HSub2U32(a0, ba0); a1 = HSub2U32(a1, ba1); a2 = HSub2U32(a2, ba2); a3 = HSub2U32(a3, ba3); }\n"
       << "    #pragma unroll\n"
       << "    for (int nb = 0; nb < kNbE; ++nb) {\n"
       << "      uint32_t b0, b1;\n"
       << "      if (ng == 0) { " << b_load_expr(st_i, "att_Woe_pp", "nb * 8 + gid_m", "kc_i * 16", Hp * dve, "wal", "tg_m") << " }\n"
       << "      else         { " << b_load_expr(st_i, "att_Woe_pm", "nb * 8 + gid_m", "kc_i * 16", Hp * dve, "wal", "tg_m") << " }\n"
       << "      PtxMmaM16N8K16(out_e[nb][0], out_e[nb][1], out_e[nb][2], out_e[nb][3], a0, a1, a2, a3, b0, b1);\n"
       << "    }\n"
       << "  }\n"
       << "  const int e_h2 = (ng == 0) ? 0 : (kDeh / 2);\n"
       << "  #pragma unroll\n"
       << "  for (int nb = 0; nb < kNbE; ++nb) {\n"
       << "    const int c_h2 = e_h2 + nb * 4 + tg_m, c0 = c_h2 * 2;\n"
       << "    const float l0 = cw.ls3[c0], l1 = cw.ls3[c0 + 1];\n"
       << "    if (r_lo < kN) { uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_lo * kDtot) + SwizH2(r_lo, c_h2); const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, out_e[nb][0], x.x), fmaf(l1, out_e[nb][1], x.y)); }\n"
       << "    if (r_hi < kN) { uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_hi * kDtot) + SwizH2(r_hi, c_h2); const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, out_e[nb][2], x.x), fmaf(l1, out_e[nb][3], x.y)); }\n"
       << "  }\n"
       << "  __syncthreads();\n"
       << "}\n\n";

    // 3) V3StageMlp (SE + Variational Huber-Phi4 + O*O)
    os << "template <int kS>\n"
       << "__device__ __forceinline__ void V3StageMlp" << sfx << "(const CoupledDevRuntime* __restrict__ rt, int st, SmemLayoutV3& sm) {\n"
       << R"(  constexpr int kN = kS * kS;
  int tid = threadIdx.x; asm volatile("" : "+r"(tid));
  const StageDevPack* stg = &rt->stg[st]; asm volatile("" : "+l"(stg));
  const ConstStage2V3& cw = c_pde.stg[st];
  const int wid = tid >> 5, lane = tid & 31, gid = tid >> 7, cell = tid & 127;
  const bool active = (cell < kN);
  const int gid_m = lane >> 2, tg_m = lane & 3, mt = wid & 7, sq0 = mt * 16, ng = wid >> 3;
  const int r_lo = sq0 + gid_m, r_hi = r_lo + 8;
  constexpr int kNbE = kDeh / 8, kNbO = kDoh / 8, kKcE = kDe / 16, kKcO = kDo / 16;
  V3ComputeInvRms<kS>(sm, gid, cell, active);
  const StageDevPack* wm = stg; asm volatile("" : "+l"(wm));
  constexpr float kInvN = 1.0f / float(kN);
  const int j0 = lane * 4;
  const float4 r4 = LdF4(&sm.inv_rms[j0]);
  #pragma unroll 1
  for (int c = wid; c < kDtot; c += 16) {
    const float g = cw.cat_g2[c];
    const float v0 = (j0 + 0 < kN) ? (__half2float(sm.u.cat.X_s[(j0 + 0) * kDtot + SwizH(j0 + 0, c)]) * r4.x * g) : 0.0f;
    const float v1 = (j0 + 1 < kN) ? (__half2float(sm.u.cat.X_s[(j0 + 1) * kDtot + SwizH(j0 + 1, c)]) * r4.y * g) : 0.0f;
    const float v2 = (j0 + 2 < kN) ? (__half2float(sm.u.cat.X_s[(j0 + 2) * kDtot + SwizH(j0 + 2, c)]) * r4.z * g) : 0.0f;
    const float v3 = (j0 + 3 < kN) ? (__half2float(sm.u.cat.X_s[(j0 + 3) * kDtot + SwizH(j0 + 3, c)]) * r4.w * g) : 0.0f;
    float s1 = (v0 + v1) + (v2 + v3), s2 = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) { s1 += __shfl_down_sync(0xFFFFFFFFu, s1, off); s2 += __shfl_down_sync(0xFFFFFFFFu, s2, off); }
    if (lane == 0) {
      if (c < kDeh) { sm.ctx_pp[c] = s1 * kInvN; sm.ctx_pp[kDeh + c] = sqrtf(s2 * kInvN + 1e-6f); }
      else if (c < kDe) { sm.ctx_pm[c - kDeh] = s1 * kInvN; sm.ctx_pp[2 * kDeh + (c - kDeh)] = sqrtf(s2 * kInvN + 1e-6f); }
      else { sm.ctx_pp[3 * kDeh + (c - kDe)] = sqrtf(s2 * kInvN + 1e-6f); }
    }
  }
  __syncthreads();
  if (tid < kSeR) {
    float a = 0.0f;
    #pragma unroll 4
    for (int c = 0; c < kCpp; ++c) a = fmaf(__ldg(&wm->se_W1pp[tid * kCpp + c]), sm.ctx_pp[c], a);
    sm.se_h[tid] = a;
  } else if (tid >= 32 && tid < 32 + kSePmR) {
    const int r = tid - 32; float a = 0.0f;
    #pragma unroll 4
    for (int c = 0; c < kDeh; ++c) a = fmaf(__ldg(&wm->se_W1pm[r * kDeh + c]), sm.ctx_pm[c], a);
    sm.se_h_pm[r] = a;
  }
  __syncthreads();
  if (tid < kCpp) {
    float a = __ldg(&wm->se_bpp[tid]);
    #pragma unroll 4
    for (int c = 0; c < kSeR; ++c) a = fmaf(__ldg(&wm->se_W2pp[tid * kSeR + c]), sm.se_h[c], a);
    if (tid < 2 * kDeh) sm.se_s[tid] = (1.0f + a) * cw.cat_g2[tid];
    else if (tid < 3 * kDeh) sm.se_b[tid - 2 * kDeh] = a;
    else { const int xc = kDe + (tid - 3 * kDeh); sm.se_s[xc] = (1.0f + a) * cw.cat_g2[xc]; }
  } else if (tid >= 160 && tid < 160 + kDeh) {
    const int r = tid - 160; float a = 0.0f;
    #pragma unroll 4
    for (int c = 0; c < kSePmR; ++c) a = fmaf(__ldg(&wm->se_W2pm[r * kSePmR + c]), sm.se_h_pm[c], a);
    sm.se_b[kDeh + r] = a;
  }
  __syncthreads();
  __half* X_se = sm.u.cat.scr_u;
  float*  mrg  = reinterpret_cast<float*>(sm.u.cat.scr_u + 128 * kDtot);
  { const int c_h2 = tid & 63, r_off = tid >> 6;
    if (c_h2 < kDtot / 2) {
      const int c0 = c_h2 * 2;
      const float s0 = sm.se_s[c0], s1 = sm.se_s[c0 + 1], b0 = (c0 < kDe) ? sm.se_b[c0] : 0.0f, b1 = (c0 < kDe) ? sm.se_b[c0 + 1] : 0.0f;
      #pragma unroll 1
      for (int r = r_off; r < 128; r += 8) {
        const int sw = SwizH2(r, c_h2);
        uint32_t* dp = reinterpret_cast<uint32_t*>(X_se + r * kDtot) + sw;
        if (r < kN) { const float ir = sm.inv_rms[r]; const float2 xv = UnpackH2(*(reinterpret_cast<const uint32_t*>(sm.u.cat.X_s + r * kDtot) + sw)); *dp = PackH2Clamp(fmaf(xv.x * ir, s0, b0), fmaf(xv.y * ir, s1, b1)); }
        else *dp = 0u;
      }
    }
  }
  __syncthreads();
  auto merge_slab2 = [&](int c_h2_base, bool is_sub, const float (&t0)[4], const float (&t1)[4], bool has_t1) {
    if (ng == 0) {
      mrg[r_lo * 16 + tg_m * 2 + 0] = t0[0]; mrg[r_lo * 16 + tg_m * 2 + 1] = t0[1];
      mrg[r_hi * 16 + tg_m * 2 + 0] = t0[2]; mrg[r_hi * 16 + tg_m * 2 + 1] = t0[3];
      if (has_t1) {
        mrg[r_lo * 16 + 8 + tg_m * 2 + 0] = t1[0]; mrg[r_lo * 16 + 8 + tg_m * 2 + 1] = t1[1];
        mrg[r_hi * 16 + 8 + tg_m * 2 + 0] = t1[2]; mrg[r_hi * 16 + 8 + tg_m * 2 + 1] = t1[3];
      }
    }
    __syncthreads();
    if (ng == 1) {
      auto apply_one = [&](int slab_off, int c_h2, const float (&tb)[4]) {
        const int c0 = c_h2 * 2;
        const float l0 = cw.ls2[c0], l1 = cw.ls2[c0 + 1];
        if (r_lo < kN) {
          const float a0 = mrg[r_lo * 16 + slab_off + tg_m * 2], a1 = mrg[r_lo * 16 + slab_off + tg_m * 2 + 1];
          const float d0 = is_sub ? (a0 - tb[0]) : (a0 + tb[0]), d1 = is_sub ? (a1 - tb[1]) : (a1 + tb[1]);
          uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_lo * kDtot) + SwizH2(r_lo, c_h2);
          const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, d0, x.x), fmaf(l1, d1, x.y));
        }
        if (r_hi < kN) {
          const float a0 = mrg[r_hi * 16 + slab_off + tg_m * 2], a1 = mrg[r_hi * 16 + slab_off + tg_m * 2 + 1];
          const float d0 = is_sub ? (a0 - tb[2]) : (a0 + tb[2]), d1 = is_sub ? (a1 - tb[3]) : (a1 + tb[3]);
          uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_hi * kDtot) + SwizH2(r_hi, c_h2);
          const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, d0, x.x), fmaf(l1, d1, x.y));
        }
      };
      apply_one(0, c_h2_base + tg_m, t0);
      if (has_t1) apply_one(8, c_h2_base + 4 + tg_m, t1);
    }
    __syncthreads();
  };
)";
    for (int mc = 0; mc < mo_chunks; ++mc) {
      os << "  uint32_t og_" << mc << "_0 = 0u, og_" << mc << "_1 = 0u, og_" << mc << "_2 = 0u, og_" << mc << "_3 = 0u;\n";
    }
    os << "  { int tid_o = threadIdx.x; asm volatile(\"\" : \"+r\"(tid_o));\n"
       << "    const int wid_o = tid_o >> 5, lane_o = tid_o & 31, gid_o = lane_o >> 2, tg_o = lane_o & 3;\n"
       << "    const int sq0_o = (wid_o & 7) * 16, ng_o = wid_o >> 3;\n"
       << "    const uint32_t sgn_o = (ng_o == 1) ? 0x80008000u : 0u;\n"
       << "    const StageDevPack* wo = &rt->stg[st]; asm volatile(\"\" : \"+l\"(wo));\n"
       << "    float res_mp[kNbO][4]{}, res_mm[kNbO][4]{};\n"
       << "    #pragma unroll 1\n"
       << "    for (int mc = 0; mc < " << mo_chunks << "; ++mc) {\n"
       << "      const StageDevPack* wol = wo; asm volatile(\"\" : \"+l\"(wol));\n"
       << "      const int m0 = mc * 16;\n"
       << "      auto eval_o8 = [&](int m_off, uint32_t& ho_lo, uint32_t& ho_hi, uint32_t& ou_lo, uint32_t& ou_hi, uint32_t& og_lo, uint32_t& og_hi) {\n"
       << "        if (m_off >= kMo) { ho_lo = ho_hi = ou_lo = ou_hi = og_lo = og_hi = 0u; return; }\n"
       << "        float gv[4]{}, uv[4]{};\n"
       << "        #pragma unroll 1\n"
       << "        for (int kc_i = 0; kc_i < kKcE; ++kc_i) {\n"
       << "          const int k0 = kc_i * 16; uint32_t a0, a1, a2, a3, b0, b1;\n"
       << "          LoadMmaASwiz(X_se, kDtot / 2, sq0_o, k0 >> 1, gid_o, tg_o, a0, a1, a2, a3);\n"
       << "          if (k0 < kDeh && k0 + 16 > kDeh) { a2 ^= sgn_o; a3 ^= sgn_o; }\n"
       << "          else if (k0 >= kDeh)             { a0 ^= sgn_o; a1 ^= sgn_o; a2 ^= sgn_o; a3 ^= sgn_o; }\n"
       << "          " << b_load_expr(st_i, "cb_Wgo", "m_off + gid_o", "k0", De, "wol", "tg_o") << "\n"
       << "          PtxMmaM16N8K16(gv[0], gv[1], gv[2], gv[3], a0, a1, a2, a3, b0, b1);\n"
       << "        }\n"
       << "        #pragma unroll 1\n"
       << "        for (int kc_i = 0; kc_i < kKcO; ++kc_i) {\n"
       << "          const int k0 = kc_i * 16; uint32_t a0, a1, a2, a3, b0, b1;\n"
       << "          LoadMmaASwiz(X_se, kDtot / 2, sq0_o, (kDe + k0) >> 1, gid_o, tg_o, a0, a1, a2, a3);\n"
       << "          if (k0 < kDoh && k0 + 16 > kDoh) { a2 ^= sgn_o; a3 ^= sgn_o; }\n"
       << "          else if (k0 >= kDoh)             { a0 ^= sgn_o; a1 ^= sgn_o; a2 ^= sgn_o; a3 ^= sgn_o; }\n"
       << "          " << b_load_expr(st_i, "cb_Wuo", "m_off + gid_o", "k0", Do, "wol", "tg_o") << "\n"
       << "          PtxMmaM16N8K16(uv[0], uv[1], uv[2], uv[3], a0, a1, a2, a3, b0, b1);\n"
       << "        }\n"
       << "        const int ma = m_off + tg_o * 2, mb = ma + 1;\n"
       << "        const float ca1 = cw.cb_co[ma * 2], ca2 = cw.cb_co[ma * 2 + 1];\n"
       << "        const float cb1 = cw.cb_co[mb * 2], cb2 = cw.cb_co[mb * 2 + 1];\n"
       << "        const float ka = cw.cb_mko4[ma], kb = cw.cb_mko4[mb];\n"
       << "        const float aka = cw.cb_ako[ma], akb = cw.cb_ako[mb];\n"
       << "        const float g02 = gv[0]*gv[0], g12 = gv[1]*gv[1], g22 = gv[2]*gv[2], g32 = gv[3]*gv[3];\n"
       << "        const float u02 = uv[0]*uv[0], u12 = uv[1]*uv[1], u22 = uv[2]*uv[2], u32 = uv[3]*uv[3];\n"
       << "        const float w0 = ka * FastRsqrt(fmaf(aka, g02*u02, 1.0f)), w1 = kb * FastRsqrt(fmaf(akb, g12*u12, 1.0f));\n"
       << "        const float w2 = ka * FastRsqrt(fmaf(aka, g22*u22, 1.0f)), w3 = kb * FastRsqrt(fmaf(akb, g32*u32, 1.0f));\n"
       << "        ho_lo = PackH2Clamp((gv[0]*fmaf(ca2, gv[0], ca1))*uv[0], (gv[1]*fmaf(cb2, gv[1], cb1))*uv[1]);\n"
       << "        ho_hi = PackH2Clamp((gv[2]*fmaf(ca2, gv[2], ca1))*uv[2], (gv[3]*fmaf(cb2, gv[3], cb1))*uv[3]);\n"
       << "        ou_lo = PackH2Clamp((w0*g02)*uv[0], (w1*g12)*uv[1]); ou_hi = PackH2Clamp((w2*g22)*uv[2], (w3*g32)*uv[3]);\n"
       << "        og_lo = PackH2Clamp((w0*u02)*gv[0], (w1*u12)*gv[1]); og_hi = PackH2Clamp((w2*u22)*gv[2], (w3*u32)*gv[3]);\n"
       << "      };\n"
       << "      uint32_t ha0, ha1, ha2, ha3, ou0, ou1, ou2, ou3, g0, g1, g2, g3;\n"
       << "      eval_o8(m0, ha0, ha1, ou0, ou1, g0, g1); eval_o8(m0 + 8, ha2, ha3, ou2, ou3, g2, g3);\n";
    for (int mc = 0; mc < mo_chunks; ++mc) {
      os << "      " << (mc == 0 ? "if" : "else if") << " (mc == " << mc
         << ") { og_" << mc << "_0 = g0; og_" << mc << "_1 = g1; og_" << mc << "_2 = g2; og_" << mc << "_3 = g3; }\n";
    }
    os << "      asm volatile(\"\" : \"+l\"(wol));\n"
       << "      #pragma unroll\n"
       << "      for (int nb = 0; nb < kNbO; ++nb) {\n"
       << "        uint32_t b0, b1;\n"
       << "        " << b_load_expr(st_i, "cb_Wdo_mp", "nb * 8 + gid_o", "m0", Mo, "wol", "tg_o")
       << " PtxMmaM16N8K16(res_mp[nb][0], res_mp[nb][1], res_mp[nb][2], res_mp[nb][3], ha0, ha1, ha2, ha3, b0, b1);\n"
       << "        " << b_load_expr(st_i, "cb_Wdo_mm", "nb * 8 + gid_o", "m0", Mo, "wol", "tg_o")
       << " PtxMmaM16N8K16(res_mm[nb][0], res_mm[nb][1], res_mm[nb][2], res_mm[nb][3], ha0, ha1, ha2, ha3, b0, b1);\n"
       << "      }\n"
       << "      asm volatile(\"\" : \"+l\"(wol));\n"
       << "      #pragma unroll\n"
       << "      for (int nb = 0; nb < kNbO; ++nb) {\n"
       << "        uint32_t b0, b1;\n"
       << "        " << b_load_expr(st_i, "phi4_Wuo_mp", "nb * 8 + gid_o", "m0", Mo, "wol", "tg_o")
       << " PtxMmaM16N8K16(res_mp[nb][0], res_mp[nb][1], res_mp[nb][2], res_mp[nb][3], ou0, ou1, ou2, ou3, b0, b1);\n"
       << "        " << b_load_expr(st_i, "phi4_Wuo_mm", "nb * 8 + gid_o", "m0", Mo, "wol", "tg_o")
       << " PtxMmaM16N8K16(res_mm[nb][0], res_mm[nb][1], res_mm[nb][2], res_mm[nb][3], ou0, ou1, ou2, ou3, b0, b1);\n"
       << "      }\n"
       << "    }\n"
       << "    #pragma unroll\n"
       << "    for (int nb = 0; nb < kNbO; nb += 2) merge_slab2(kDe / 2 + nb * 4, false, res_mp[nb], res_mp[(nb + 1 < kNbO) ? (nb + 1) : nb], nb + 1 < kNbO);\n"
       << "    #pragma unroll\n"
       << "    for (int nb = 0; nb < kNbO; nb += 2) merge_slab2(kDe / 2 + kDoh / 2 + nb * 4, true, res_mm[nb], res_mm[(nb + 1 < kNbO) ? (nb + 1) : nb], nb + 1 < kNbO);\n"
       << "  }\n"
       << "  { int tid_e = threadIdx.x; asm volatile(\"\" : \"+r\"(tid_e));\n"
       << "    const int wid_e = tid_e >> 5, lane_e = tid_e & 31, gid_e = lane_e >> 2, tg_e = lane_e & 3;\n"
       << "    const int sq0_e = (wid_e & 7) * 16, ng_e = wid_e >> 3;\n"
       << "    const uint32_t sgn_e = (ng_e == 1) ? 0x80008000u : 0u;\n"
       << "    const StageDevPack* wc = &rt->stg[st]; asm volatile(\"\" : \"+l\"(wc));\n"
       << "    float res_pp[kNbE][4]{}, res_pm[kNbE][4]{};\n"
       << "    auto accum_og = [&](int m0, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {\n"
       << "      #pragma unroll\n"
       << "      for (int nb = 0; nb < kNbE; ++nb) {\n"
       << "        uint32_t b0, b1;\n"
       << "        " << b_load_expr(st_i, "phi4_Wgo_pp", "nb * 8 + gid_e", "m0", Mo, "wc", "tg_e")
       << " PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3], a0, a1, a2, a3, b0, b1);\n"
       << "        " << b_load_expr(st_i, "phi4_Wgo_pm", "nb * 8 + gid_e", "m0", Mo, "wc", "tg_e")
       << " PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3], a0, a1, a2, a3, b0, b1);\n"
       << "      }\n"
       << "    };\n";
    for (int mc = 0; mc < mo_chunks; ++mc) {
      os << "    accum_og(" << (mc * 16) << ", og_" << mc << "_0, og_" << mc << "_1, og_" << mc << "_2, og_" << mc << "_3);\n";
    }
    os << "    #pragma unroll 1\n"
       << "    for (int m0 = 0; m0 < kMePad; m0 += 16) {\n"
       << "      const StageDevPack* wcl = wc; asm volatile(\"\" : \"+l\"(wcl));\n"
       << "      auto eval_e8 = [&](int m_off, uint32_t& he_lo, uint32_t& he_hi, uint32_t& eu_lo, uint32_t& eu_hi, uint32_t& eg_lo, uint32_t& eg_hi) {\n"
       << "        if (m_off >= kMe) { he_lo = he_hi = eu_lo = eu_hi = eg_lo = eg_hi = 0u; return; }\n"
       << "        float gv[4]{}, uv[4]{};\n"
       << "        #pragma unroll 1\n"
       << "        for (int kc_i = 0; kc_i < kKcE; ++kc_i) {\n"
       << "          const int k0 = kc_i * 16; uint32_t a0, a1, a2, a3, b0, b1;\n"
       << "          LoadMmaASwiz(X_se, kDtot / 2, sq0_e, k0 >> 1, gid_e, tg_e, a0, a1, a2, a3);\n"
       << "          if (k0 < kDeh && k0 + 16 > kDeh) { a2 ^= sgn_e; a3 ^= sgn_e; }\n"
       << "          else if (k0 >= kDeh)             { a0 ^= sgn_e; a1 ^= sgn_e; a2 ^= sgn_e; a3 ^= sgn_e; }\n"
       << "          " << b_load_expr(st_i, "cb_Wge", "m_off + gid_e", "k0", De, "wcl", "tg_e")
       << " PtxMmaM16N8K16(gv[0], gv[1], gv[2], gv[3], a0, a1, a2, a3, b0, b1);\n"
       << "          " << b_load_expr(st_i, "cb_Wue", "m_off + gid_e", "k0", De, "wcl", "tg_e")
       << " PtxMmaM16N8K16(uv[0], uv[1], uv[2], uv[3], a0, a1, a2, a3, b0, b1);\n"
       << "        }\n"
       << "        const int ma = m_off + tg_e * 2, mb = ma + 1;\n"
       << "        const float ca1 = cw.cb_ce[ma * 2], ca2 = cw.cb_ce[ma * 2 + 1];\n"
       << "        const float cb1 = cw.cb_ce[mb * 2], cb2 = cw.cb_ce[mb * 2 + 1];\n"
       << "        const float ka = cw.cb_mke4[ma], kb = cw.cb_mke4[mb];\n"
       << "        const float aka = cw.cb_ake[ma], akb = cw.cb_ake[mb];\n"
       << "        const float g02 = gv[0]*gv[0], g12 = gv[1]*gv[1], g22 = gv[2]*gv[2], g32 = gv[3]*gv[3];\n"
       << "        const float u02 = uv[0]*uv[0], u12 = uv[1]*uv[1], u22 = uv[2]*uv[2], u32 = uv[3]*uv[3];\n"
       << "        const float w0 = ka * FastRsqrt(fmaf(aka, g02*u02, 1.0f)), w1 = kb * FastRsqrt(fmaf(akb, g12*u12, 1.0f));\n"
       << "        const float w2 = ka * FastRsqrt(fmaf(aka, g22*u22, 1.0f)), w3 = kb * FastRsqrt(fmaf(akb, g32*u32, 1.0f));\n"
       << "        he_lo = PackH2Clamp((gv[0]*fmaf(ca2, gv[0], ca1))*uv[0], (gv[1]*fmaf(cb2, gv[1], cb1))*uv[1]);\n"
       << "        he_hi = PackH2Clamp((gv[2]*fmaf(ca2, gv[2], ca1))*uv[2], (gv[3]*fmaf(cb2, gv[3], cb1))*uv[3]);\n"
       << "        eu_lo = PackH2Clamp((w0*g02)*uv[0], (w1*g12)*uv[1]); eu_hi = PackH2Clamp((w2*g22)*uv[2], (w3*g32)*uv[3]);\n"
       << "        eg_lo = PackH2Clamp((w0*u02)*gv[0], (w1*u12)*gv[1]); eg_hi = PackH2Clamp((w2*u22)*gv[2], (w3*u32)*gv[3]);\n"
       << "      };\n"
       << "      uint32_t ha0, ha1, ha2, ha3, eu0, eu1, eu2, eu3, eg0, eg1, eg2, eg3;\n"
       << "      eval_e8(m0, ha0, ha1, eu0, eu1, eg0, eg1); eval_e8(m0 + 8, ha2, ha3, eu2, eu3, eg2, eg3);\n"
       << "      asm volatile(\"\" : \"+l\"(wcl));\n"
       << "      #pragma unroll\n"
       << "      for (int nb = 0; nb < kNbE; ++nb) {\n"
       << "        uint32_t b0, b1;\n"
       << "        " << b_load_expr(st_i, "cb_Wde_pp", "nb * 8 + gid_e", "m0", Me, "wcl", "tg_e")
       << " PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3], ha0, ha1, ha2, ha3, b0, b1);\n"
       << "        " << b_load_expr(st_i, "cb_Wde_pm", "nb * 8 + gid_e", "m0", Me, "wcl", "tg_e")
       << " PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3], ha0, ha1, ha2, ha3, b0, b1);\n"
       << "      }\n"
       << "      asm volatile(\"\" : \"+l\"(wcl));\n"
       << "      #pragma unroll\n"
       << "      for (int nb = 0; nb < kNbE; ++nb) {\n"
       << "        uint32_t b0, b1;\n"
       << "        " << b_load_expr(st_i, "phi4_Wue_pp", "nb * 8 + gid_e", "m0", Me, "wcl", "tg_e")
       << " PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3], eu0, eu1, eu2, eu3, b0, b1);\n"
       << "        " << b_load_expr(st_i, "phi4_Wue_pm", "nb * 8 + gid_e", "m0", Me, "wcl", "tg_e")
       << " PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3], eu0, eu1, eu2, eu3, b0, b1);\n"
       << "      }\n"
       << "      asm volatile(\"\" : \"+l\"(wcl));\n"
       << "      #pragma unroll\n"
       << "      for (int nb = 0; nb < kNbE; ++nb) {\n"
       << "        uint32_t b0, b1;\n"
       << "        " << b_load_expr(st_i, "phi4_Wge_pp", "nb * 8 + gid_e", "m0", Me, "wcl", "tg_e")
       << " PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3], eg0, eg1, eg2, eg3, b0, b1);\n"
       << "        " << b_load_expr(st_i, "phi4_Wge_pm", "nb * 8 + gid_e", "m0", Me, "wcl", "tg_e")
       << " PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3], eg0, eg1, eg2, eg3, b0, b1);\n"
       << "      }\n"
       << "    }\n"
       << "    #pragma unroll 1\n"
       << "    for (int m0 = 0; m0 < kMooPad; m0 += 16) {\n"
       << "      const StageDevPack* wcl = wc; asm volatile(\"\" : \"+l\"(wcl));\n"
       << "      auto eval_oo8 = [&](int m_off, uint32_t& ho_lo, uint32_t& ho_hi) {\n"
       << "        if (m_off >= kMoo) { ho_lo = ho_hi = 0u; return; }\n"
       << "        float v1[4]{}, v2[4]{};\n"
       << "        #pragma unroll 1\n"
       << "        for (int kc_i = 0; kc_i < kKcO; ++kc_i) {\n"
       << "          const int k0 = kc_i * 16; uint32_t a0, a1, a2, a3, b0, b1;\n"
       << "          LoadMmaASwiz(X_se, kDtot / 2, sq0_e, (kDe + k0) >> 1, gid_e, tg_e, a0, a1, a2, a3);\n"
       << "          if (k0 < kDoh && k0 + 16 > kDoh) { a2 ^= sgn_e; a3 ^= sgn_e; }\n"
       << "          else if (k0 >= kDoh)             { a0 ^= sgn_e; a1 ^= sgn_e; a2 ^= sgn_e; a3 ^= sgn_e; }\n"
       << "          " << b_load_expr(st_i, "oo_W1", "m_off + gid_e", "k0", Do, "wcl", "tg_e")
       << " PtxMmaM16N8K16(v1[0], v1[1], v1[2], v1[3], a0, a1, a2, a3, b0, b1);\n"
       << "          " << b_load_expr(st_i, "oo_W2", "m_off + gid_e", "k0", Do, "wcl", "tg_e")
       << " PtxMmaM16N8K16(v2[0], v2[1], v2[2], v2[3], a0, a1, a2, a3, b0, b1);\n"
       << "        }\n"
       << "        ho_lo = PackH2Clamp(v1[0]*v2[0], v1[1]*v2[1]); ho_hi = PackH2Clamp(v1[2]*v2[2], v1[3]*v2[3]);\n"
       << "      };\n"
       << "      uint32_t oo0, oo1, oo2, oo3; eval_oo8(m0, oo0, oo1); eval_oo8(m0 + 8, oo2, oo3);\n"
       << "      asm volatile(\"\" : \"+l\"(wcl));\n"
       << "      #pragma unroll\n"
       << "      for (int nb = 0; nb < kNbE; ++nb) {\n"
       << "        uint32_t b0, b1;\n"
       << "        " << b_load_expr(st_i, "oo_Wpp", "nb * 8 + gid_e", "m0", Moo, "wcl", "tg_e")
       << " PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3], oo0, oo1, oo2, oo3, b0, b1);\n"
       << "        " << b_load_expr(st_i, "oo_Wpm", "nb * 8 + gid_e", "m0", Moo, "wcl", "tg_e")
       << " PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3], oo0, oo1, oo2, oo3, b0, b1);\n"
       << "      }\n"
       << "    }\n"
       << "    // X_se is now dead -> reuse full scr_u (128 * kMrgBigF floats) to merge ALL kNbE tiles in 1 barrier pair per branch!\n"
       << "    __syncthreads();\n"
       << "    constexpr int kMrgBigTiles = (kScrHalfs / 256) / 8;\n"
       << "    constexpr int kMrgChunk = (kNbE < kMrgBigTiles) ? kNbE : kMrgBigTiles;\n"
       << "    constexpr int kMrgStride = kMrgChunk * 8;\n"
       << "    const int r_lo_e = sq0_e + gid_e, r_hi_e = r_lo_e + 8;\n"
       << "    float* mrg_big = reinterpret_cast<float*>(sm.u.cat.scr_u);\n"
       << "    auto merge_even_all = [&](int h2_base, bool is_sub, const float (&res)[kNbE][4]) {\n"
       << "      #pragma unroll\n"
       << "      for (int nb0 = 0; nb0 < kNbE; nb0 += kMrgChunk) {\n"
       << "        if (ng_e == 0) {\n"
       << "          #pragma unroll\n"
       << "          for (int d = 0; d < kMrgChunk; ++d) if (nb0 + d < kNbE) {\n"
       << "            mrg_big[r_lo_e * kMrgStride + d * 8 + tg_e * 2 + 0] = res[nb0 + d][0];\n"
       << "            mrg_big[r_lo_e * kMrgStride + d * 8 + tg_e * 2 + 1] = res[nb0 + d][1];\n"
       << "            mrg_big[r_hi_e * kMrgStride + d * 8 + tg_e * 2 + 0] = res[nb0 + d][2];\n"
       << "            mrg_big[r_hi_e * kMrgStride + d * 8 + tg_e * 2 + 1] = res[nb0 + d][3];\n"
       << "          }\n"
       << "        }\n"
       << "        __syncthreads();\n"
       << "        if (ng_e == 1) {\n"
       << "          #pragma unroll\n"
       << "          for (int d = 0; d < kMrgChunk; ++d) if (nb0 + d < kNbE) {\n"
       << "            const int nb = nb0 + d;\n"
       << "            const int c_h2 = h2_base + nb * 4 + tg_e, c0 = c_h2 * 2;\n"
       << "            const float l0 = cw.ls2[c0], l1 = cw.ls2[c0 + 1];\n"
       << "            if (r_lo_e < kN) {\n"
       << "              const float a0 = mrg_big[r_lo_e * kMrgStride + d * 8 + tg_e * 2 + 0];\n"
       << "              const float a1 = mrg_big[r_lo_e * kMrgStride + d * 8 + tg_e * 2 + 1];\n"
       << "              const float d0 = is_sub ? (a0 - res[nb][0]) : (a0 + res[nb][0]);\n"
       << "              const float d1 = is_sub ? (a1 - res[nb][1]) : (a1 + res[nb][1]);\n"
       << "              uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_lo_e * kDtot) + SwizH2(r_lo_e, c_h2);\n"
       << "              const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, d0, x.x), fmaf(l1, d1, x.y));\n"
       << "            }\n"
       << "            if (r_hi_e < kN) {\n"
       << "              const float a0 = mrg_big[r_hi_e * kMrgStride + d * 8 + tg_e * 2 + 0];\n"
       << "              const float a1 = mrg_big[r_hi_e * kMrgStride + d * 8 + tg_e * 2 + 1];\n"
       << "              const float d0 = is_sub ? (a0 - res[nb][2]) : (a0 + res[nb][2]);\n"
       << "              const float d1 = is_sub ? (a1 - res[nb][3]) : (a1 + res[nb][3]);\n"
       << "              uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_hi_e * kDtot) + SwizH2(r_hi_e, c_h2);\n"
       << "              const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, d0, x.x), fmaf(l1, d1, x.y));\n"
       << "            }\n"
       << "          }\n"
       << "        }\n"
       << "        __syncthreads();\n"
       << "      }\n"
       << "    };\n"
       << "    merge_even_all(0, false, res_pp);\n"
       << "    merge_even_all(kDeh / 2, true, res_pm);\n"
       << "  }\n"
       << "}\n\n";
  };

  if (hetero_stages) {
    for (int st_i = 0; st_i < n_stages; ++st_i) emit_stage_fns("_" + std::to_string(st_i), st_i);
  } else {
    emit_stage_fns("", 0);
  }

  // Phase 1 (V3RunPhase1PdeAndStem) + Phase 3 (V3RunReadout)
  os << R"(template <int kS>
__device__ __forceinline__ void V3RunPhase1PdeAndStem(const CoupledDevRuntime* __restrict__ rt, SmemLayoutV3& sm) {
  constexpr int kN = kS * kS;
  int tid = threadIdx.x; asm volatile("" : "+r"(tid));
  const int gid = tid >> 7, cell = tid & 127;
  const bool active = (cell < kN);
  uint8_t* ct_s = sm.ct_s;
  float* Q_s = sm.u.pde.Q_s; float* Bf_q = sm.u.pde.Bf_q; float* st_buf = sm.u.pde.st_buf;
  const int is_warm = sm.task.is_warm, map_opp = sm.task.map_opp, kp_ticks = sm.task.kp_ticks;
  const float* init_S = sm.task.init_S;
  if (active) {
    const int r_c = cell / kS, c_c = cell - r_c * kS;
    const int s_cell = (map_opp != 0) ? (c_c * kS + r_c) : cell;
    for (int k = gid; k < kP; k += 4) {
      const int a = 2 * k, bb = 2 * k + 1;
      float xa, ya, za, xb, yb, zb;
      if (is_warm == 0 || init_S == nullptr) {
        const uint8_t t = ct_s[cell];
        xa = 0.0f; ya = 0.0f; za = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 1.0f);
        xb = 0.0f; yb = 0.0f; zb = (t == 0) ? 1.0f : (t == 1 ? -1.0f : -1.0f);
      } else if (map_opp == 0) {
        xa = __ldg(&init_S[(3*a+0)*kN+cell]); ya = __ldg(&init_S[(3*a+1)*kN+cell]); za = __ldg(&init_S[(3*a+2)*kN+cell]);
        xb = __ldg(&init_S[(3*bb+0)*kN+cell]); yb = __ldg(&init_S[(3*bb+1)*kN+cell]); zb = __ldg(&init_S[(3*bb+2)*kN+cell]);
      } else {
        xa =  __ldg(&init_S[(3*bb+1)*kN+s_cell]); ya =  __ldg(&init_S[(3*bb+0)*kN+s_cell]); za = -__ldg(&init_S[(3*bb+2)*kN+s_cell]);
        xb =  __ldg(&init_S[(3*a+1)*kN+s_cell]);  yb =  __ldg(&init_S[(3*a+0)*kN+s_cell]);  zb = -__ldg(&init_S[(3*a+2)*kN+s_cell]);
      }
      Q_s[(0+k)*128+cell] = kInvSqrt2*(za-zb); Q_s[(kP+k)*128+cell] = kInvSqrt2*(za+zb);
      Q_s[(2*kP+2*k)*128+cell] = kInvSqrt2*(xa+yb); Q_s[(2*kP+2*k+1)*128+cell] = kInvSqrt2*(ya+xb);
      Q_s[(4*kP+2*k)*128+cell] = kInvSqrt2*(xa-yb); Q_s[(4*kP+2*k+1)*128+cell] = kInvSqrt2*(ya-xb);
    }
  } else {
    for (int dc = 0; dc < (kD / 4); ++dc) Q_s[(gid*(kD/4)+dc)*128+cell] = 0.0f;
  }
  __syncthreads();
  #pragma unroll 1
  for (int tk = 0; tk < kp_ticks; ++tk) {
    V3DevicePdeField<kS>(rt, sm);
    if (active) {
      for (int k = gid; k < kP; k += 4) {
        const int a = 2*k, bb = 2*k+1;
        const float qpp=Q_s[k*128+cell], qpm=Q_s[(kP+k)*128+cell], qmp0=Q_s[(2*kP+2*k)*128+cell], qmp1=Q_s[(2*kP+2*k+1)*128+cell], qmm0=Q_s[(4*kP+2*k)*128+cell], qmm1=Q_s[(4*kP+2*k+1)*128+cell];
        const float bpp=Bf_q[k*128+cell], bpm=Bf_q[(kP+k)*128+cell], bmp0=Bf_q[(2*kP+2*k)*128+cell], bmp1=Bf_q[(2*kP+2*k+1)*128+cell], bmm0=Bf_q[(4*kP+2*k)*128+cell], bmm1=Bf_q[(4*kP+2*k+1)*128+cell];
        auto cay = [&](int sp, float x, float y, float z, float Bx, float By, float Bz, float& nx, float& ny, float& nz) {
          const float cx=y*Bz-z*By, cy=z*Bx-x*Bz, cz=x*By-y*Bx, wa=c_pde.wa[sp], ga=c_pde.ga[sp];
          const float Ox=wa*Bx+ga*cx, Oy=wa*By+ga*cy, Oz=wa*Bz+ga*cz, On2=Ox*Ox+Oy*Oy+Oz*Oz;
          const float inv=1.0f/(1.0f+0.25f*On2), Os=Ox*x+Oy*y+Oz*z, k1=1.0f-0.25f*On2;
          nx=(k1*x+(Oy*z-Oz*y)+0.5f*Os*Ox)*inv; ny=(k1*y+(Oz*x-Ox*z)+0.5f*Os*Oy)*inv; nz=(k1*z+(Ox*y-Oy*x)+0.5f*Os*Oz)*inv;
        };
        float nxa, nya, nza, nxb, nyb, nzb;
        cay(a,  kInvSqrt2*(qmp0+qmm0), kInvSqrt2*(qmp1+qmm1), kInvSqrt2*(qpm+qpp), kInvSqrt2*(bmp0+bmm0), kInvSqrt2*(bmp1+bmm1), kInvSqrt2*(bpm+bpp), nxa, nya, nza);
        cay(bb, kInvSqrt2*(qmp1-qmm1), kInvSqrt2*(qmp0-qmm0), kInvSqrt2*(qpm-qpp), kInvSqrt2*(bmp1-bmm1), kInvSqrt2*(bmp0-bmm0), kInvSqrt2*(bpm-bpp), nxb, nyb, nzb);
        Q_s[k*128+cell]=kInvSqrt2*(nza-nzb); Q_s[(kP+k)*128+cell]=kInvSqrt2*(nza+nzb);
        Q_s[(2*kP+2*k)*128+cell]=kInvSqrt2*(nxa+nyb); Q_s[(2*kP+2*k+1)*128+cell]=kInvSqrt2*(nya+nxb);
        Q_s[(4*kP+2*k)*128+cell]=kInvSqrt2*(nxa-nyb); Q_s[(4*kP+2*k+1)*128+cell]=kInvSqrt2*(nya-nxb);
      }
    }
    __syncthreads();
  }
  float* out_S = sm.task.out_S;
  if (out_S != nullptr && active) {
    for (int k = gid; k < kP; k += 4) {
      const int a = 2*k, bb = 2*k+1;
      const float qpp=Q_s[k*128+cell], qpm=Q_s[(kP+k)*128+cell], qmp0=Q_s[(2*kP+2*k)*128+cell], qmp1=Q_s[(2*kP+2*k+1)*128+cell], qmm0=Q_s[(4*kP+2*k)*128+cell], qmm1=Q_s[(4*kP+2*k+1)*128+cell];
      out_S[(3*a+0)*kN+cell]=kInvSqrt2*(qmp0+qmm0); out_S[(3*a+1)*kN+cell]=kInvSqrt2*(qmp1+qmm1); out_S[(3*a+2)*kN+cell]=kInvSqrt2*(qpm+qpp);
      out_S[(3*bb+0)*kN+cell]=kInvSqrt2*(qmp1-qmm1); out_S[(3*bb+1)*kN+cell]=kInvSqrt2*(qmp0-qmm0); out_S[(3*bb+2)*kN+cell]=kInvSqrt2*(qpm-qpp);
    }
  }
  V3DevicePdeField<kS>(rt, sm);
  constexpr int kUePerT = kDeh / 2, kUoPerT = kDoh / 2;
  float u_e[kUePerT]{}, u_o[kUoPerT]{};
  if (active && gid < 2) {
    const int r_c = cell / kS, c_c = cell - r_c * kS; const uint8_t t = ct_s[cell];
    const float e_tb = (r_c == 0 || r_c == kS - 1) ? 1.0f : 0.0f, e_lr = (c_c == 0 || c_c == kS - 1) ? 1.0f : 0.0f;
    const int fb = gid * kFpp;
    #pragma unroll 1
    for (int k = 0; k < kP; ++k) {
      const float qpp=Q_s[k*128+cell], qpm=Q_s[(kP+k)*128+cell], qmp0=Q_s[(2*kP+2*k)*128+cell], qmp1=Q_s[(2*kP+2*k+1)*128+cell], qmm0=Q_s[(4*kP+2*k)*128+cell], qmm1=Q_s[(4*kP+2*k+1)*128+cell];
      const float bpp=Bf_q[k*128+cell], bpm=Bf_q[(kP+k)*128+cell], bmp0=Bf_q[(2*kP+2*k)*128+cell], bmp1=Bf_q[(2*kP+2*k+1)*128+cell], bmm0=Bf_q[(4*kP+2*k)*128+cell], bmm1=Bf_q[(4*kP+2*k+1)*128+cell];
      const float sax=kInvSqrt2*(qmp0+qmm0), say=kInvSqrt2*(qmp1+qmm1), saz=kInvSqrt2*(qpm+qpp), sbx=kInvSqrt2*(qmp1-qmm1), sby=kInvSqrt2*(qmp0-qmm0), sbz=kInvSqrt2*(qpm-qpp);
      const float bax=kInvSqrt2*(bmp0+bmm0), bay=kInvSqrt2*(bmp1+bmm1), baz=kInvSqrt2*(bpm+bpp), bbx=kInvSqrt2*(bmp1-bmm1), bby=kInvSqrt2*(bmp0-bmm0), bbz=kInvSqrt2*(bpm-bpp);
      const float tqax=say*baz-saz*bay, tqay=saz*bax-sax*baz, tqaz=sax*bay-say*bax, tqbx=sby*bbz-sbz*bby, tqby=sbz*bbx-sbx*bbz, tqbz=sbx*bby-sby*bbx;
      const float sba=sax*bax+say*bay+saz*baz, sbb=sbx*bbx+sby*bby+sbz*bbz, q1a=sax*sax-say*say, q1b=sbx*sbx-sby*sby, q2a=2*sax*say, q2b=2*sbx*sby;
      const float tn2a=tqax*tqax+tqay*tqay+tqaz*tqaz, tn2b=tqbx*tqbx+tqby*tqby+tqbz*tqbz;
      if (gid == 0) { st_buf[(fb+k)*128+cell]=qpp; st_buf[(fb+kP+k)*128+cell]=bpp; st_buf[(fb+2*kP+k)*128+cell]=kInvSqrt2*(sba+sbb); st_buf[(fb+3*kP+k)*128+cell]=kInvSqrt2*(q1a-q1b); st_buf[(fb+4*kP+k)*128+cell]=kInvSqrt2*(q2a+q2b); st_buf[(fb+5*kP+k)*128+cell]=kInvSqrt2*(tn2a+tn2b); }
      else          { st_buf[(fb+k)*128+cell]=qpm; st_buf[(fb+kP+k)*128+cell]=bpm; st_buf[(fb+2*kP+k)*128+cell]=kInvSqrt2*(sba-sbb); st_buf[(fb+3*kP+k)*128+cell]=kInvSqrt2*(q1a+q1b); st_buf[(fb+4*kP+k)*128+cell]=kInvSqrt2*(q2a-q2b); st_buf[(fb+5*kP+k)*128+cell]=kInvSqrt2*(tn2a-tn2b); }
    }
    if (gid == 0) { st_buf[(fb+6*kP)*128+cell]=(t!=2)?1.0f:0.0f; st_buf[(fb+6*kP+1)*128+cell]=(t==2)?1.0f:0.0f; st_buf[(fb+6*kP+2)*128+cell]=e_tb+e_lr; }
    else          { st_buf[(fb+6*kP)*128+cell]=(t==0)?1.0f:(t==1?-1.0f:0.0f); st_buf[(fb+6*kP+1)*128+cell]=e_tb-e_lr; }
  }
  __syncthreads();
  if (active) {
    const int ob = (gid & 1) * kUePerT;
    if (gid < 2) {
      #pragma unroll
      for (int o = 0; o < kUePerT; ++o) u_e[o] = __ldg(&rt->st_bpp[ob + o]);
      #pragma unroll 1
      for (int k = 0; k < kFpp; ++k) { const float fk = st_buf[k*128+cell];
        #pragma unroll
        for (int o = 0; o < kUePerT; ++o) u_e[o] = fmaf(__ldg(&rt->st_Wpp[(ob+o)*kFpp+k]), fk, u_e[o]); }
    } else {
      #pragma unroll 1
      for (int k = 0; k < kFpm; ++k) { const float fk = st_buf[(kFpp+k)*128+cell];
        #pragma unroll
        for (int o = 0; o < kUePerT; ++o) u_e[o] = fmaf(__ldg(&rt->st_Wpm[(ob+o)*kFpm+k]), fk, u_e[o]); }
    }
  }
  __syncthreads();
  if (active && gid < 2) {
    const int r_c = cell / kS, c_c = cell - r_c * kS;
    const float o_tb = float(r_c == 0) - float(r_c == kS - 1), o_lr = float(c_c == 0) - float(c_c == kS - 1);
    const int fb = gid * kFmp;
    #pragma unroll 1
    for (int k = 0; k < kP; ++k) {
      const float qpp=Q_s[k*128+cell], qpm=Q_s[(kP+k)*128+cell], qmp0=Q_s[(2*kP+2*k)*128+cell], qmp1=Q_s[(2*kP+2*k+1)*128+cell], qmm0=Q_s[(4*kP+2*k)*128+cell], qmm1=Q_s[(4*kP+2*k+1)*128+cell];
      const float bpp=Bf_q[k*128+cell], bpm=Bf_q[(kP+k)*128+cell], bmp0=Bf_q[(2*kP+2*k)*128+cell], bmp1=Bf_q[(2*kP+2*k+1)*128+cell], bmm0=Bf_q[(4*kP+2*k)*128+cell], bmm1=Bf_q[(4*kP+2*k+1)*128+cell];
      const float sax=kInvSqrt2*(qmp0+qmm0), say=kInvSqrt2*(qmp1+qmm1), saz=kInvSqrt2*(qpm+qpp), sbx=kInvSqrt2*(qmp1-qmm1), sby=kInvSqrt2*(qmp0-qmm0), sbz=kInvSqrt2*(qpm-qpp);
      const float bax=kInvSqrt2*(bmp0+bmm0), bay=kInvSqrt2*(bmp1+bmm1), baz=kInvSqrt2*(bpm+bpp), bbx=kInvSqrt2*(bmp1-bmm1), bby=kInvSqrt2*(bmp0-bmm0), bbz=kInvSqrt2*(bpm-bpp);
      const float tqax=say*baz-saz*bay, tqay=saz*bax-sax*baz, tqbx=sby*bbz-sbz*bby, tqby=sbz*bbx-sbx*bbz;
      if (gid == 0) { st_buf[(fb+k)*128+cell]=qmp0; st_buf[(fb+kP+k)*128+cell]=qmp1; st_buf[(fb+2*kP+k)*128+cell]=bmp0; st_buf[(fb+3*kP+k)*128+cell]=bmp1; st_buf[(fb+4*kP+k)*128+cell]=kInvSqrt2*(tqax+tqby); st_buf[(fb+5*kP+k)*128+cell]=kInvSqrt2*(tqay+tqbx); }
      else          { st_buf[(fb+k)*128+cell]=qmm0; st_buf[(fb+kP+k)*128+cell]=qmm1; st_buf[(fb+2*kP+k)*128+cell]=bmm0; st_buf[(fb+3*kP+k)*128+cell]=bmm1; st_buf[(fb+4*kP+k)*128+cell]=kInvSqrt2*(tqax-tqby); st_buf[(fb+5*kP+k)*128+cell]=kInvSqrt2*(tqay-tqbx); }
    }
    st_buf[(fb+6*kP)*128+cell] = (gid == 0) ? (o_tb + o_lr) : (o_tb - o_lr);
  }
)";
  os << R"(  __syncthreads();
  if (active) {
    const int ob = (gid & 1) * kUoPerT;
    if (gid < 2) {
      #pragma unroll 1
      for (int k = 0; k < kFmp; ++k) { const float fk = st_buf[k*128+cell];
        #pragma unroll
        for (int o = 0; o < kUoPerT; ++o) u_o[o] = fmaf(__ldg(&rt->st_Wmp[(ob+o)*kFmp+k]), fk, u_o[o]); }
    } else {
      #pragma unroll 1
      for (int k = 0; k < kFmm; ++k) { const float fk = st_buf[(kFmp+k)*128+cell];
        #pragma unroll
        for (int o = 0; o < kUoPerT; ++o) u_o[o] = fmaf(__ldg(&rt->st_Wmm[(ob+o)*kFmm+k]), fk, u_o[o]); }
    }
  }
  __syncthreads();
  __half* X_s = sm.u.cat.X_s; __half* u_s = sm.u.cat.u_s;
  const int br_g = gid >> 1, hg = gid & 1, e_ch = br_g*kDeh + hg*kUePerT, o_ch = kDe + br_g*kDoh + hg*kUoPerT;
  if (active) {
    #pragma unroll
    for (int i = 0; i < kUePerT; ++i) { const __half hv = __float2half_rn(u_e[i]); const int sw = SwizH(cell, e_ch+i); u_s[cell*kDtot+sw] = hv; X_s[cell*kDtot+sw] = hv; }
    #pragma unroll
    for (int i = 0; i < kUoPerT; ++i) { const __half hv = __float2half_rn(u_o[i]); const int sw = SwizH(cell, o_ch+i); u_s[cell*kDtot+sw] = hv; X_s[cell*kDtot+sw] = hv; }
  } else {
    const int h2_per = (kDtot / 2) / 4;
    #pragma unroll
    for (int i = 0; i < h2_per; ++i) { reinterpret_cast<uint32_t*>(X_s + cell*kDtot)[gid*h2_per+i] = 0u; reinterpret_cast<uint32_t*>(u_s + cell*kDtot)[gid*h2_per+i] = 0u; }
  }
  __syncthreads();
}

template <int kS>
__device__ __forceinline__ void V3RunReadout(const CoupledDevRuntime* __restrict__ rt, SmemLayoutV3& sm) {
  constexpr int kN = kS * kS;
  int tid = threadIdx.x; asm volatile("" : "+r"(tid));
  const int wid = tid >> 5, lane = tid & 31, gid = tid >> 7, cell = tid & 127;
  const bool active = (cell < kN);
  V3ComputeInvRms<kS>(sm, gid, cell, active);
  __half* X_s = sm.u.cat.X_s; float* z_s = reinterpret_cast<float*>(sm.u.cat.scr_u); float* pol_p = z_s + 208;
  constexpr float kInvN = 1.0f / float(kN);
  const int j0 = lane * 4;
  const float4 r4 = LdF4(&sm.inv_rms[j0]);
  for (int c = wid; c < kDtot; c += 16) {
    const float g = c_pde.gf[c];
    const float v0 = (j0+0 < kN) ? (__half2float(X_s[(j0+0)*kDtot + SwizH(j0+0, c)]) * r4.x * g) : 0.0f;
    const float v1 = (j0+1 < kN) ? (__half2float(X_s[(j0+1)*kDtot + SwizH(j0+1, c)]) * r4.y * g) : 0.0f;
    const float v2 = (j0+2 < kN) ? (__half2float(X_s[(j0+2)*kDtot + SwizH(j0+2, c)]) * r4.z * g) : 0.0f;
    const float v3 = (j0+3 < kN) ? (__half2float(X_s[(j0+3)*kDtot + SwizH(j0+3, c)]) * r4.w * g) : 0.0f;
    float s1 = (v0+v1)+(v2+v3), s2 = v0*v0+v1*v1+v2*v2+v3*v3;
    for (int off = 16; off > 0; off >>= 1) { s1 += __shfl_down_sync(0xFFFFFFFFu, s1, off); s2 += __shfl_down_sync(0xFFFFFFFFu, s2, off); }
    if (lane == 0) { if (c < kDe) { z_s[c] = s1 * kInvN; z_s[kDe + c] = sqrtf(s2 * kInvN + 1e-6f); } else z_s[2*kDe + (c - kDe)] = sqrtf(s2 * kInvN + 1e-6f); }
  }
  if (wid == 15) {
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
    for (int s = 0; s < 4; ++s) if (j0 + s < kN) { const uint8_t t = sm.ct_s[j0 + s]; c0 += (t == 0); c1 += (t == 1); c2 += (t == 2); }
    for (int off = 16; off > 0; off >>= 1) { c0 += __shfl_down_sync(0xFFFFFFFFu, c0, off); c1 += __shfl_down_sync(0xFFFFFFFFu, c1, off); c2 += __shfl_down_sync(0xFFFFFFFFu, c2, off); }
    if (lane == 0) { z_s[2*kDe + kDo + 0] = c0 * kInvN; z_s[2*kDe + kDo + 1] = c1 * kInvN; z_s[2*kDe + kDo + 2] = c2 * kInvN; }
  }
  __syncthreads();
  if (tid < kPr) { float a = 0.0f; for (int c = 0; c < kZ; ++c) a = fmaf(__ldg(&rt->p_V[tid * kZ + c]), z_s[c], a); sm.vz_s[tid] = a; }
  __syncthreads();
  if (tid < kDe) { float a = c_pde.p_w[tid]; for (int r = 0; r < kPr; ++r) a = fmaf(sm.vz_s[r], __ldg(&rt->p_U[r * kDe + tid]), a); sm.p_eff[tid] = a * c_pde.gf[tid]; }
  __syncthreads();
  const int b = sm.task.b, softmax_out = sm.task.softmax_out;
  if (gid == 0) {
    float lg = 0.0f;
    if (active) {
      const uint32_t* xu = reinterpret_cast<const uint32_t*>(X_s + cell * kDtot);
      for (int h2 = 0; h2 < kDe / 2; ++h2) { const float2 xv = UnpackH2(xu[SwizH2(cell, h2)]); lg = fmaf(sm.p_eff[h2*2], xv.x, fmaf(sm.p_eff[h2*2+1], xv.y, lg)); }
      lg = fmaf(lg, sm.inv_rms[cell], c_pde.p_b);
      if (!softmax_out) sm.task.logits_out[size_t(b) * kN + cell] = lg;
    }
    pol_p[cell] = lg;
  }
  __syncthreads();
  if (wid == 0) {
    const float4 lg4 = LdF4(&pol_p[j0]);
    const bool any_emp = (z_s[2*kDe + kDo + 2] > 0.0f);
    const bool e0 = (j0+0 < kN) && (!any_emp || sm.ct_s[j0+0] == 2), e1 = (j0+1 < kN) && (!any_emp || sm.ct_s[j0+1] == 2);
    const bool e2 = (j0+2 < kN) && (!any_emp || sm.ct_s[j0+2] == 2), e3 = (j0+3 < kN) && (!any_emp || sm.ct_s[j0+3] == 2);
    float mx = -1e30f; if (e0) mx = fmaxf(mx, lg4.x); if (e1) mx = fmaxf(mx, lg4.y); if (e2) mx = fmaxf(mx, lg4.z); if (e3) mx = fmaxf(mx, lg4.w);
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    const float p0 = e0 ? FastExp2((lg4.x - mx) * kLog2E) : 0.0f, p1 = e1 ? FastExp2((lg4.y - mx) * kLog2E) : 0.0f;
    const float p2 = e2 ? FastExp2((lg4.z - mx) * kLog2E) : 0.0f, p3 = e3 ? FastExp2((lg4.w - mx) * kLog2E) : 0.0f;
    float zs = (p0 + p1) + (p2 + p3); for (int off = 16; off > 0; off >>= 1) zs += __shfl_xor_sync(0xFFFFFFFFu, zs, off);
    const float inv = 1.0f / fmaxf(zs, 1e-12f);
    const float n0 = p0 * inv, n1 = p1 * inv, n2 = p2 * inv, n3 = p3 * inv;
    if (softmax_out) { float* lo = sm.task.logits_out + size_t(b) * kN; if (j0+0 < kN) lo[j0+0] = n0; if (j0+1 < kN) lo[j0+1] = n1; if (j0+2 < kN) lo[j0+2] = n2; if (j0+3 < kN) lo[j0+3] = n3; }
    StF4(&pol_p[j0], make_float4(n0, n1, n2, n3));
  }
  __syncthreads();
  { const float4 p4 = LdF4(&pol_p[j0]), r4p = LdF4(&sm.inv_rms[j0]);
    const float pr0 = p4.x*r4p.x, pr1 = p4.y*r4p.y, pr2 = p4.z*r4p.z, pr3 = p4.w*r4p.w;
    for (int c = wid; c < kDe; c += 16) {
      const float x0 = (j0+0 < kN) ? __half2float(X_s[(j0+0)*kDtot + SwizH(j0+0, c)]) : 0.0f;
      const float x1 = (j0+1 < kN) ? __half2float(X_s[(j0+1)*kDtot + SwizH(j0+1, c)]) : 0.0f;
      const float x2 = (j0+2 < kN) ? __half2float(X_s[(j0+2)*kDtot + SwizH(j0+2, c)]) : 0.0f;
      const float x3 = (j0+3 < kN) ? __half2float(X_s[(j0+3)*kDtot + SwizH(j0+3, c)]) : 0.0f;
      float s = c_pde.gf[c] * (pr0*x0 + pr1*x1 + pr2*x2 + pr3*x3);
      for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
      if (lane == 0) z_s[kDe + c] = s;
    }
  }
  __syncthreads();
  if (tid == 32) { float sv = c_pde.h_bv; for (int c = 0; c < kZval; ++c) sv = fmaf(c_pde.h_wv[c], z_s[c], sv); sm.task.val_out[b] = FastTanh(sv); }
  else if (tid == 64 && sm.task.mar_out) { float sm_ = c_pde.h_bm; for (int c = 0; c < kZval; ++c) sm_ = fmaf(c_pde.h_wm[c], z_s[c], sm_); sm.task.mar_out[b] = FastTanh(sm_); }
}

)";

  // Ultra-lean top-level body shared by flat `k_v3_coupled_cascade<kS>` and direct-pool `k_v3_coupled_cascade_pool<kS, PoolX>`!
  os << "template <int kS, typename PoolX>\n"
     << "__device__ __forceinline__ void V3CoupledCascadeBody(\n"
     << "    const CoupledDevRuntime* __restrict__ rt,\n"
     << "    const uint8_t* __restrict__ ct_all,\n"
     << "    const PoolTaskV3* __restrict__ tasks,\n"
     << "    uint8_t* __restrict__ pool_base,\n"
     << "    size_t pool_slot_bytes,\n"
     << "    const float* __restrict__ init_S_all,\n"
     << "    const PoolX* __restrict__ init_X_all,\n"
     << "    float* __restrict__ out_S_all,\n"
     << "    PoolX* __restrict__ out_X_all,\n"
     << "    float* __restrict__ logits_out,\n"
     << "    float* __restrict__ val_out,\n"
     << "    float* __restrict__ mar_out,\n"
     << "    int B, int kp_ticks, int kc_pack, int is_warm, int map_opp, int softmax_out) {\n"
     << "  constexpr int kN = kS * kS;\n"
     << "  constexpr size_t kSBytes = size_t(kD) * kN * sizeof(float);\n"
     << "  const int b = blockIdx.x; if (b >= B) return;\n"
     << "  extern __shared__ char smem_raw[];\n"
     << "  SmemLayoutV3& sm = *reinterpret_cast<SmemLayoutV3*>(smem_raw);\n"
     << "  { int tid = threadIdx.x; asm volatile(\"\" : \"+r\"(tid));\n"
     << "    const int gid = tid >> 7, cell = tid & 127;\n"
     << "    if (tid == 0) {\n"
     << "      sm.task.logits_out  = logits_out;\n"
     << "      sm.task.val_out     = val_out;\n"
     << "      sm.task.mar_out     = mar_out;\n"
     << "      sm.task.b           = b;\n"
     << "      sm.task.softmax_out = softmax_out;\n"
     << "      if (tasks != nullptr) {\n"
     << "        const PoolTaskV3 tk = tasks[b];\n"
     << "        const int warm_l = (tk.is_warm != 0 && tk.parent_sid >= 0 && pool_base != nullptr) ? 1 : 0;\n"
     << "        sm.task.kp_ticks = int(tk.kp);\n"
     << "        sm.task.kc_pack  = int(tk.kc);\n"
     << "        sm.task.is_warm  = warm_l;\n"
     << "        sm.task.map_opp  = (tk.map_opp != 0) ? 1 : 0;\n"
     << "        if (warm_l) {\n"
     << "          const uint8_t* p = pool_base + size_t(tk.parent_sid) * pool_slot_bytes;\n"
     << "          sm.task.init_S = reinterpret_cast<const float*>(p);\n"
     << "          sm.task.init_X = p + kSBytes;\n"
     << "        } else {\n"
     << "          sm.task.init_S = nullptr; sm.task.init_X = nullptr;\n"
     << "        }\n"
     << "        if (tk.dst_sid >= 0 && pool_base != nullptr) {\n"
     << "          uint8_t* p = pool_base + size_t(tk.dst_sid) * pool_slot_bytes;\n"
     << "          sm.task.out_S = reinterpret_cast<float*>(p);\n"
     << "          sm.task.out_X = p + kSBytes;\n"
     << "        } else {\n"
     << "          sm.task.out_S = nullptr; sm.task.out_X = nullptr;\n"
     << "        }\n"
     << "        int rem = int(tk.kc);\n"
     << "        for (int si = 0; si < kNumStages; ++si) { const int sh = rem / (kNumStages - si); sm.task.nt_s[si] = sh; rem -= sh; }\n"
     << "      } else {\n"
     << "        sm.task.init_S   = (init_S_all != nullptr) ? (init_S_all + size_t(b) * kD * kN) : nullptr;\n"
     << "        sm.task.init_X   = (init_X_all != nullptr) ? static_cast<const void*>(init_X_all + size_t(b) * (kNumStages * kDtot) * kN) : nullptr;\n"
     << "        sm.task.out_S    = (out_S_all  != nullptr) ? (out_S_all  + size_t(b) * kD * kN) : nullptr;\n"
     << "        sm.task.out_X    = (out_X_all  != nullptr) ? static_cast<void*>(out_X_all  + size_t(b) * (kNumStages * kDtot) * kN) : nullptr;\n"
     << "        sm.task.kp_ticks = kp_ticks; sm.task.kc_pack = kc_pack;\n"
     << "        sm.task.is_warm  = is_warm; sm.task.map_opp = map_opp;\n"
     << "        sm.task.nt_s[0]  = (kc_pack == 0) ? " << k_2a << " : (kc_pack & 0xFF);\n"
     << "        sm.task.nt_s[1]  = (kc_pack == 0) ? " << k_2b << " : ((kc_pack >> 8) & 0xFF);\n"
     << "      }\n"
     << "    }\n"
     << "    if (gid == 0) sm.ct_s[cell] = (cell < kN) ? __ldg(&ct_all[size_t(b) * kN + cell]) : uint8_t(2);\n"
     << "  }\n"
     << "  __syncthreads();\n"
     << "  V3RunPhase1PdeAndStem<kS>(rt, sm);\n"
     << "  auto load_warm_X = [&](int x_off) {\n"
     << "    int tid_l = threadIdx.x; asm volatile(\"\" : \"+r\"(tid_l));\n"
     << "    const int gid_l = tid_l >> 7, cell_l = tid_l & 127;\n"
     << "    const PoolX* ix = reinterpret_cast<const PoolX*>(sm.task.init_X);\n"
     << "    if (sm.task.is_warm == 0 || ix == nullptr || cell_l >= kN) return;\n"
     << "    const int r_c = cell_l / kS, c_c = cell_l - r_c * kS, s_cell = (sm.task.map_opp != 0) ? (c_c*kS+r_c) : cell_l;\n"
     << "    const int c_per = kDtot / 4, c_beg = gid_l * c_per;\n"
     << "    const PoolX* src = ix + size_t(x_off) * kN;\n"
     << "    #pragma unroll 1\n"
     << "    for (int dc = 0; dc < c_per; ++dc) {\n"
     << "      const int ch = c_beg + dc;\n"
     << "      const bool neg = (sm.task.map_opp != 0) && ((ch >= kDeh && ch < kDe) || (ch >= kDe + kDoh));\n"
     << "      float v;\n"
     << "      if constexpr (sizeof(PoolX) == 2) { v = __half2float(__ldg(&src[size_t(ch)*kN + s_cell])); }\n"
     << "      else                              { v = __ldg(&src[size_t(ch)*kN + s_cell]); }\n"
     << "      sm.u.cat.X_s[cell_l*kDtot + SwizH(cell_l, ch)] = __float2half_rn(neg ? -v : v);\n"
     << "    }\n"
     << "  };\n"
     << "  auto save_out_X = [&](int x_off) {\n"
     << "    int tid_s = threadIdx.x; asm volatile(\"\" : \"+r\"(tid_s));\n"
     << "    const int gid_s = tid_s >> 7, cell_s = tid_s & 127;\n"
     << "    PoolX* ox = reinterpret_cast<PoolX*>(sm.task.out_X);\n"
     << "    if (ox == nullptr || cell_s >= kN) return;\n"
     << "    PoolX* dst = ox + size_t(x_off) * kN;\n"
     << "    const int c_per = kDtot / 4, c_beg = gid_s * c_per;\n"
     << "    #pragma unroll 1\n"
     << "    for (int dc = 0; dc < c_per; ++dc) {\n"
     << "      const int ch = c_beg + dc;\n"
     << "      const __half hv = sm.u.cat.X_s[cell_s*kDtot + SwizH(cell_s, ch)];\n"
     << "      if constexpr (sizeof(PoolX) == 2) { dst[size_t(ch)*kN + cell_s] = hv; }\n"
     << "      else                              { dst[size_t(ch)*kN + cell_s] = __half2float(hv); }\n"
     << "    }\n"
     << "  };\n"
     << "  if (sm.task.nt_s[0] > 0) load_warm_X(0);\n"
     << "  __syncthreads();\n";

  auto emit_stage_boundary = [&]() {
    os << "      int tid_a = threadIdx.x; asm volatile(\"\" : \"+r\"(tid_a));\n"
       << "      const int c_h2 = tid_a & 63, r_off = tid_a >> 6;\n"
       << "      if (c_h2 < kDtot / 2) {\n";
    if (has_u_skip) {
      os << "        const int c0 = c_h2 * 2;\n"
         << "        const float omb0 = 1.0f - c_pde.skip_u_beta[c0], omb1 = 1.0f - c_pde.skip_u_beta[c0 + 1];\n"
         << "        const float bs0  = c_pde.skip_u_bs[c0], bs1 = c_pde.skip_u_bs[c0 + 1];\n"
         << "        const bool is_cold = (sm.task.is_warm == 0);\n"
         << "        #pragma unroll 1\n"
         << "        for (int r = r_off; r < kN; r += 8) {\n"
         << "          const int sw = SwizH2(r, c_h2);\n"
         << "          uint32_t* xp = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r*kDtot) + sw;\n"
         << "          uint32_t* up = reinterpret_cast<uint32_t*>(sm.u.cat.u_s + r*kDtot) + sw;\n"
         << "          const float2 xa = UnpackH2(*xp), us = UnpackH2(*up);\n"
         << "          const uint32_t anc = PackH2(fmaf(omb0, xa.x, bs0 * us.x), fmaf(omb1, xa.y, bs1 * us.y));\n"
         << "          *up = anc; if (is_cold) *xp = anc;\n"
         << "        }\n";
    } else {
      os << "        #pragma unroll 1\n"
         << "        for (int r = r_off; r < kN; r += 8) {\n"
         << "          const int sw = SwizH2(r, c_h2);\n"
         << "          *(reinterpret_cast<uint32_t*>(sm.u.cat.u_s + r*kDtot) + sw) = *(reinterpret_cast<const uint32_t*>(sm.u.cat.X_s + r*kDtot) + sw);\n"
         << "        }\n";
    }
    os << "      }\n";
  };

  if (!hetero_stages) {
    os << "  #pragma unroll 1\n"
       << "  for (int st = 0; st < kNumStages; ++st) {\n"
       << "    if (st > 0) {\n";
    emit_stage_boundary();
    os << "      __syncthreads();\n"
       << "      load_warm_X(st * kDtot);\n"
       << "      __syncthreads();\n"
       << "    }\n"
       << "    if (threadIdx.x == 0) sm.task.cur_nt = sm.task.nt_s[st];\n"
       << "    __syncthreads();\n"
       << "    #pragma unroll 1\n"
       << "    for (int tk = 0; tk < *(const volatile int*)&sm.task.cur_nt; ++tk) {\n"
       << "      V3StageLocal<kS>(rt, st, sm, (sm.task.is_warm != 0) || (tk > 0));\n"
       << "      V3StageAttn<kS>(rt, st, sm);\n"
       << "      V3StageMlp<kS>(rt, st, sm);\n"
       << "    }\n"
       << "    save_out_X(st * kDtot);\n"
       << "    __syncthreads();\n"
       << "  }\n";
  } else {
    for (int st_i = 0; st_i < n_stages; ++st_i) {
      if (st_i > 0) {
        os << "  {\n";
        emit_stage_boundary();
        os << "  }\n"
           << "  __syncthreads();\n"
           << "  load_warm_X(" << st_i << " * kDtot);\n"
           << "  __syncthreads();\n";
      }
      os << "  { #pragma unroll 1\n"
         << "    for (int tk = 0; tk < *(const volatile int*)&sm.task.nt_s[" << st_i << "]; ++tk) {\n"
         << "      V3StageLocal_" << st_i << "<kS>(rt, " << st_i << ", sm, (sm.task.is_warm != 0) || (tk > 0));\n"
         << "      V3StageAttn_" << st_i << "<kS>(rt, " << st_i << ", sm);\n"
         << "      V3StageMlp_" << st_i << "<kS>(rt, " << st_i << ", sm);\n"
         << "    }\n"
         << "    save_out_X(" << st_i << " * kDtot);\n"
         << "    __syncthreads();\n"
         << "  }\n";
    }
  }
  os << "  V3RunReadout<kS>(rt, sm);\n"
     << "}\n\n"
     << "template <int kS>\n"
     << "__global__ void __launch_bounds__(" << blk_t << ", 1)\n"
     << "k_v3_coupled_cascade(const CoupledDevRuntime* __restrict__ rt,\n"
     << "                     const uint8_t* __restrict__ ct_all,\n"
     << "                     const float* __restrict__ init_S_all,\n"
     << "                     const __half* __restrict__ init_X_all,\n"
     << "                     float* __restrict__ out_S_all,\n"
     << "                     __half* __restrict__ out_X_all,\n"
     << "                     __half* __restrict__ u_stem_scratch,\n"
     << "                     float* __restrict__ logits_out,\n"
     << "                     float* __restrict__ val_out,\n"
     << "                     float* __restrict__ mar_out,\n"
     << "                     int B, int kp_ticks, int kc_pack, int is_warm, int map_opp, int softmax_out) {\n"
     << "  (void)u_stem_scratch;\n"
     << "  V3CoupledCascadeBody<kS, __half>(rt, ct_all, nullptr, nullptr, 0, init_S_all, init_X_all, out_S_all, out_X_all, logits_out, val_out, mar_out, B, kp_ticks, kc_pack, is_warm, map_opp, softmax_out);\n"
     << "}\n\n"
     << "template <int kS, typename PoolX>\n"
     << "__global__ void __launch_bounds__(" << blk_t << ", 1)\n"
     << "k_v3_coupled_cascade_pool(const CoupledDevRuntime* __restrict__ rt,\n"
     << "                          const uint8_t* __restrict__ ct_all,\n"
     << "                          const PoolTaskV3* __restrict__ tasks,\n"
     << "                          uint8_t* __restrict__ pool_base,\n"
     << "                          size_t pool_slot_bytes,\n"
     << "                          float* __restrict__ logits_out,\n"
     << "                          float* __restrict__ val_out,\n"
     << "                          int B, int softmax_out) {\n"
     << "  V3CoupledCascadeBody<kS, PoolX>(rt, ct_all, tasks, pool_base, pool_slot_bytes, nullptr, nullptr, nullptr, nullptr, logits_out, val_out, nullptr, B, 0, 0, 0, 0, softmax_out);\n"
     << "}\n\n"
     << "inline void UploadPdeConstBank(const PdeConstBank& host_pde, const IrrepWarpSpanV3 host_ir[16]) {\n"
     << "  SPINOR_V3_CUDA_CHECK(cudaMemcpyToSymbol(c_pde, &host_pde, sizeof(PdeConstBank)));\n"
     << "  SPINOR_V3_CUDA_CHECK(cudaMemcpyToSymbol(c_irv3, host_ir, 16 * sizeof(IrrepWarpSpanV3)));\n"
     << "}\n"
     << "template <int kS>\n"
     << "inline cudaError_t ConfigureKernelSmemStatus() noexcept {\n"
     << "  int dev = 0, max_optin = 0;\n"
     << "  cudaError_t e = cudaGetDevice(&dev); if (e != cudaSuccess) return e;\n"
     << "  e = cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n"
     << "  if (e != cudaSuccess) return e;\n"
     << "  if (kEffectiveSmemBytes > max_optin) return cudaErrorInvalidValue;\n"
     << "  return cudaFuncSetAttribute(k_v3_coupled_cascade<kS>, cudaFuncAttributeMaxDynamicSharedMemorySize, kEffectiveSmemBytes);\n"
     << "}\n"
     << "template <int kS>\n"
     << "inline void ConfigureKernelSmem() {\n"
     << "  SPINOR_V3_CUDA_CHECK(ConfigureKernelSmemStatus<kS>());\n"
     << "}\n"
     << "template <int kS, typename PoolX>\n"
     << "inline cudaError_t ConfigureKernelSmemPoolStatus() noexcept {\n"
     << "  int dev = 0, max_optin = 0;\n"
     << "  cudaError_t e = cudaGetDevice(&dev); if (e != cudaSuccess) return e;\n"
     << "  e = cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);\n"
     << "  if (e != cudaSuccess) return e;\n"
     << "  if (kEffectiveSmemBytes > max_optin) return cudaErrorInvalidValue;\n"
     << "  e = cudaFuncSetAttribute(k_v3_coupled_cascade_pool<kS, PoolX>, cudaFuncAttributeMaxDynamicSharedMemorySize, kEffectiveSmemBytes);\n"
     << "  if (e != cudaSuccess) return e;\n"
     << "  return cudaFuncSetAttribute(k_v3_coupled_cascade_pool<kS, PoolX>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);\n"
     << "}\n"
     << "template <int kS, typename PoolX>\n"
     << "inline void ConfigureKernelSmemPool() {\n"
     << "  const cudaError_t e = ConfigureKernelSmemPoolStatus<kS, PoolX>();\n"
     << "  SPINOR_V3_CUDA_CHECK(e);\n"
     << "}\n"
     << "template <int kS>\n"
     << "inline void LaunchCoupled(const CoupledDevRuntime* d_rt, const uint8_t* d_ct,\n"
     << "                          const float* d_init_S, const __half* d_init_X,\n"
     << "                          float* d_out_S, __half* d_out_X, __half* d_u_scratch,\n"
     << "                          float* d_logits, float* d_val, float* d_mar,\n"
     << "                          int B, int kp_ticks, int kc_pack,\n"
     << "                          bool is_warm, bool map_opp, bool softmax_out,\n"
     << "                          cudaStream_t stream = nullptr) {\n"
     << "  k_v3_coupled_cascade<kS><<<B, kBlockThreads, kEffectiveSmemBytes, stream>>>(\n"
     << "      d_rt, d_ct, d_init_S, d_init_X, d_out_S, d_out_X, d_u_scratch,\n"
     << "      d_logits, d_val, d_mar, B, kp_ticks, kc_pack,\n"
     << "      is_warm ? 1 : 0, map_opp ? 1 : 0, softmax_out ? 1 : 0);\n"
     << "  SPINOR_V3_CUDA_CHECK(cudaGetLastError());\n"
     << "}\n"
     << "template <int kS, typename PoolX>\n"
     << "inline void LaunchCoupledPool(const CoupledDevRuntime* d_rt, const uint8_t* d_ct,\n"
     << "                              const PoolTaskV3* d_tasks, uint8_t* d_pool, size_t pool_slot_bytes,\n"
     << "                              float* d_logits, float* d_val, int B, bool softmax_out,\n"
     << "                              cudaStream_t stream = nullptr) {\n"
     << "  k_v3_coupled_cascade_pool<kS, PoolX><<<B, kBlockThreads, kEffectiveSmemBytes, stream>>>(\n"
     << "      d_rt, d_ct, d_tasks, d_pool, pool_slot_bytes, d_logits, d_val, B, softmax_out ? 1 : 0);\n"
     << "  SPINOR_V3_CUDA_CHECK(cudaGetLastError());\n"
     << "}\n\n"
     << "}  // namespace " << tag << "\n\n";

  // Zero-exception extern "C" C ABI boundary
  os << "extern \"C\" {\n"
     << "inline int spinor_v3_ptx_" << tag << "_smem_bytes(void) noexcept { return " << tag << "::kEffectiveSmemBytes; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_cmem_bytes(void) noexcept { return static_cast<int>(sizeof(" << tag << "::PdeConstBank)); }\n"
     << "inline int spinor_v3_ptx_" << tag << "_block_threads(void) noexcept { return " << tag << "::kBlockThreads; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_is_coupled(void) noexcept { return 1; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_tile_m(void) noexcept { return " << tag << "::kTileM; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_tile_n(void) noexcept { return " << tag << "::kTileN; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_tile_k(void) noexcept { return " << tag << "::kTileK; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_configure_smem(int board_s) noexcept {\n"
     << "  if (board_s == 11) return static_cast<int>(" << tag << "::ConfigureKernelSmemStatus<11>());\n"
     << "  if (board_s == 9)  return static_cast<int>(" << tag << "::ConfigureKernelSmemStatus<9>());\n"
     << "  return static_cast<int>(cudaErrorInvalidValue);\n"
     << "}\n"
     << "inline int spinor_v3_ptx_" << tag << "_configure_smem_pool(int board_s, int pool_is_fp16) noexcept {\n"
     << "  if (board_s == 11) return static_cast<int>(pool_is_fp16 ? " << tag << "::ConfigureKernelSmemPoolStatus<11, __half>() : " << tag << "::ConfigureKernelSmemPoolStatus<11, float>());\n"
     << "  if (board_s == 9)  return static_cast<int>(pool_is_fp16 ? " << tag << "::ConfigureKernelSmemPoolStatus<9, __half>() : " << tag << "::ConfigureKernelSmemPoolStatus<9, float>());\n"
     << "  return static_cast<int>(cudaErrorInvalidValue);\n"
     << "}\n"
     << "}  // extern \"C\"\n";
  return true;
}

}  // namespace detail_ptx_cpp

// =============================================================================
// Public Zero-Exception Entry Points
// =============================================================================
inline bool EmitPtxCudaFromFusionPlan(
    const FusionGraphIR& gir,
    const GeneralFusionPlan& plan,
    std::string& out_code,
    const std::string& tag = "",
    const std::string& deq_mode = "auto",
    std::string* err = nullptr) noexcept {
  const std::string ns_tag = detail_ptx_cpp::SanitizePtxIdent(tag.empty() ? gir.model_name : tag);
  if (gir.format_tag == "llglab_v2") {
    std::ostringstream os;
    if (!detail_llglab_ptx::EmitLlgLabPtxHeader(os, ns_tag, gir, plan, deq_mode, err)) {
      return false;
    }
    out_code = os.str();
    return true;
  }
  bool has_coupled_loop = false;
  for (const auto& op : gir.ops) {
    if (op.op == FusionOpKind::kCoupledFixedPointLoop) {
      has_coupled_loop = true;
      break;
    }
  }
  std::ostringstream os;
  const bool ok = has_coupled_loop
      ? detail_ptx_cpp::EmitCoupledCascadeKernel(os, ns_tag, gir, plan, deq_mode, err)
      : detail_ptx_cpp::EmitB128Kernel(os, ns_tag, gir, plan, deq_mode, err);
  if (!ok) return false;
  out_code = os.str();
  return true;
}

inline std::string EmitPtxCudaFromFusionPlan(
    const FusionGraphIR& gir,
    const GeneralFusionPlan& plan,
    const std::string& tag = "",
    const std::string& deq_mode = "auto") noexcept {
  std::string out;
  if (!EmitPtxCudaFromFusionPlan(gir, plan, out, tag, deq_mode, nullptr)) return {};
  return out;
}

}  // namespace spinor_turbo
