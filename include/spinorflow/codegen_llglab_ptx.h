#pragma once
// =============================================================================
// SpinorFlow v3 :: Blackwell sm_120a L2-Resident LLG-LLM (`LLGLAB01` v2)
//                  CUDA / Inline-PTX Emitter (`codegen_llglab_ptx.h`)
//
//   Emits a self-contained, zero-spill CUDA/PTX inference header for ALL 7
//   LLG-LLM architectures (E0..E6 + E6 naive GQA, 10M & 40M scales,
//   Lie-Trotter & Macaron-Strang splitting, adjustable Floquet loop depth R):
//     - Exact FP32 golden mode (`--ptx-deq-mode fp32`) for bit-exact parity
//     - L2-resident FP16 Tensor-Core mode (`--ptx-deq-mode fp16|l2_fp16`)
//     - Blackwell sm_120a L2-resident NVFP4_G16 (`--ptx-deq-mode nvfp4|auto`):
//         * 10M ~ 6.1 MiB, 40M ~ 23.8 MiB (100% L2-resident in RTX 5090 96 MiB L2)
//         * Warp-specialized B=1..8 decode GEMV (coalesced uint2 nibble loads,
//           branchless in-register E2M1 + UE4M3 decode, 0 B register spills)
//         * Tiled W4A16 Tensor-Core prefill (`PtxMmaM16N8K16`) + native sm_120a
//           block-scaled NVFP4 MMA (`PtxMmaM16N8K64_NVFP4`)
//     - Full geometric forward operator suite:
//         * Stride-4 UV Byte Front-End (`E_in` + Causal Conv1D + Pack4 + `W_in`)
//         * Causal 1D `d_head=64` RoPE / SO(63) Damped / 32-plane Gilbert-damped
//           eps-Loxo-Rel + Chiral SU(2) POVM 2x2 Born-Lowdin matrix softmax +
//           2:1 Chiral-Pair & Naive GQA (both prefill and streaming KV-cache decode!)
//         * S^{D-1} / (S^{63})^H half-Larmor + commuting Gyro(F) + Mobius boost
//         * True LLB (B^{64}_c)^H hyperbolic geodesic anchor + radial relaxation + log_0^c
//         * Strict FP32 isometric SO(64)^H Procrustes cycle bridge
//         * Stride-4 Causal UV Scribe (`s_bos` + `W_unpatch` + 6-pair `W_intra` + `W_lm`)
//     - Hot-reloadable WeightBank upload + `-fno-exceptions -fno-rtti` C ABI.
// =============================================================================

#include "spinorflow/fusion_ir.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>

namespace spinor_turbo {
namespace detail_llglab_ptx {

inline std::string FmtF32(double v) noexcept {
  if (!std::isfinite(v) || v == 0.0) return "0.0f";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.9g", v);
  std::string s(buf);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
      s.find('E') == std::string::npos) {
    s += ".0";
  }
  s += "f";
  return s;
}

inline int ResolveWeightMode(const std::string& deq_mode) noexcept {
  if (deq_mode == "fp32") return 0;
  if (deq_mode == "fp16" || deq_mode == "l2_fp16") return 1;
  if (deq_mode == "int8" || deq_mode == "row_i8") return 3;
  return 2;  // "nvfp4", "in_reg", "auto" -> Blackwell L2-resident NVFP4_G16
}

inline const char* WeightModeName(int wm) noexcept {
  if (wm == 0) return "FP32";
  if (wm == 1) return "FP16";
  if (wm == 3) return "ROW_I8";
  return "NVFP4_G16";
}

inline double ComputeManifoldKappa(const LlgLabCkptConfig& c) noexcept {
  switch (c.manifold) {
    case LlgManifoldKind::kEuclideanRmsNorm:
      return 1.0;
    case LlgManifoldKind::kSingleSphere:
      return std::sqrt(double(c.d_model));
    case LlgManifoldKind::kHeadSpheres:
      return std::sqrt(double(c.d_head));
    case LlgManifoldKind::kPoincareBall: {
      const double c_init = 0.5 * (double(c.poincare_c_min) + double(c.poincare_c_max));
      const double r = double(c.poincare_stem_scale);
      const double u = std::min(0.999, std::sqrt(std::max(c_init, 1e-12)) * r);
      const double phi = (u < 1e-5) ? 1.0 : (0.5 * std::log((1.0 + u) / (1.0 - u)) / u);
      return std::sqrt(double(c.d_head)) / std::max(phi * r, 1e-6);
    }
  }
  return 1.0;
}

inline bool EmitLlgLabPtxHeader(
    std::ostringstream& os,
    const std::string& tag,
    const FusionGraphIR& gir,
    const GeneralFusionPlan& plan,
    const std::string& deq_mode,
    std::string* err = nullptr) noexcept {
  if (!gir.has_llglab_cfg) {
    if (err) *err = "EmitLlgLabPtxHeader: missing llglab_cfg on FusionGraphIR";
    return false;
  }
  const auto& c = gir.llglab_cfg;
  const int wm = ResolveWeightMode(deq_mode);
  const std::string arch = plan.gpu_arch.empty() ? std::string("sm_120a") : plan.gpu_arch;
  const double kappa = ComputeManifoldKappa(c);
  const double w2_alpha = (c.local_field == LlgLocalFieldKind::kPureBilinear) ? (0.5 / kappa) : (1.0 / kappa);
  const double ao_scale = (c.manifold == LlgManifoldKind::kSingleSphere)
                              ? (1.0 / std::sqrt(double(c.n_heads)))
                              : 1.0;

  os << "#pragma once\n"
     << "// =============================================================================\n"
     << "// SpinorFlow v3 :: Blackwell " << arch << " L2-Resident LLG-LLM Inference Header\n"
     << "//   Namespace   : " << tag << "\n"
     << "//   Model       : " << gir.model_name << " (format=llglab_v2, arm=" << int(c.arm) << ")\n"
     << "//   Geometry    : D=" << c.d_model << " H=" << c.n_heads << " H_kv=" << c.NKvHeads()
     << " d_h=" << c.d_head << " d_ff=" << c.d_ff << " d_byte=" << c.d_byte
     << " stride=" << c.stride << " loops=" << c.n_loops << "\n"
     << "//   WeightMode  : " << WeightModeName(wm) << " (planned payload="
     << plan.deployed_payload_bytes << " B)\n"
     << "// =============================================================================\n"
     << "#include <cuda_fp16.h>\n"
     << "#include <cuda_runtime.h>\n"
     << "#include <algorithm>\n"
     << "#include <cmath>\n"
     << "#include <cstdint>\n"
     << "#include <cstdio>\n"
     << "#include <cstdlib>\n"
     << "#include <cstring>\n"
     << "#include <string>\n"
     << "#include <unordered_map>\n"
     << "#include <vector>\n\n"
     << "namespace " << tag << " {\n\n"
     << "static constexpr int kArmId               = " << int(c.arm) << ";\n"
     << "static constexpr int kManifoldKind        = " << int(c.manifold) << ";\n"
     << "static constexpr int kAttnKind            = " << int(c.attn) << ";\n"
     << "static constexpr int kLocalFieldKind      = " << int(c.local_field) << ";\n"
     << "static constexpr int kSplittingKind       = " << int(c.splitting) << ";\n"
     << "static constexpr int kVocab               = " << c.vocab_size << ";\n"
     << "static constexpr int kStride              = " << c.stride << ";\n"
     << "static constexpr int kDbyte               = " << c.d_byte << ";\n"
     << "static constexpr int kConvK               = " << c.conv_k << ";\n"
     << "static constexpr int kPdim                = " << (c.stride * c.d_byte) << ";\n"
     << "static constexpr int kD                   = " << c.d_model << ";\n"
     << "static constexpr int kH                   = " << c.n_heads << ";\n"
     << "static constexpr int kHkv                 = " << c.NKvHeads() << ";\n"
     << "static constexpr int kDh                  = " << c.d_head << ";\n"
     << "static constexpr int kDkv                 = " << c.DKv() << ";\n"
     << "static constexpr int kDff                 = " << c.d_ff << ";\n"
     << "static constexpr int kNPre                = " << c.n_pre << ";\n"
     << "static constexpr int kNCore               = " << c.n_core << ";\n"
     << "static constexpr int kNLoops              = " << c.n_loops << ";\n"
     << "static constexpr int kNCoda               = " << c.n_coda << ";\n"
     << "static constexpr int kNUnique             = " << c.NUniqueBlocks() << ";\n"
     << "static constexpr int kNSlots              = " << c.NCycleSlots() << ";\n"
     << "static constexpr int kNVGroups            = " << c.NVGroups() << ";\n"
     << "static constexpr int kNNopeHeads          = " << c.n_nope_heads << ";\n"
     << "static constexpr bool kUseProcrustes      = " << (c.use_procrustes_bridge ? "true" : "false") << ";\n"
     << "static constexpr bool kUseUnitNormAo      = " << (c.use_unit_norm_ao ? "true" : "false") << ";\n"
     << "static constexpr int kWeightMode          = " << wm << "; // 0=FP32, 1=FP16, 2=NVFP4_G16, 3=ROW_I8\n"
     << "static constexpr float kRopeTheta         = " << FmtF32(c.rope_theta) << ";\n"
     << "static constexpr float kPoincareCMin      = " << FmtF32(c.poincare_c_min) << ";\n"
     << "static constexpr float kPoincareCMax      = " << FmtF32(c.poincare_c_max) << ";\n"
     << "static constexpr float kPoincareStemScale = " << FmtF32(c.poincare_stem_scale) << ";\n"
     << "static constexpr float kPoincareMeSqMin   = " << FmtF32(c.poincare_me_sq_min) << ";\n"
     << "static constexpr float kPoincareMeSqMax   = " << FmtF32(c.poincare_me_sq_max) << ";\n"
     << "static constexpr float kMobiusVmax        = " << FmtF32(c.mobius_vmax) << ";\n"
     << "static constexpr float kLoxoEpsSq         = " << FmtF32(c.loxo_eps_sq) << ";\n"
     << "static constexpr float kKappa             = " << FmtF32(kappa) << ";\n"
     << "static constexpr float kFfnW2Alpha        = " << FmtF32(w2_alpha) << ";\n"
     << "static constexpr float kAoScale           = " << FmtF32(ao_scale) << ";\n\n";

  // Chunk 1: Config POD + Host NVFP4/FP16 Packers + Device Inline PTX Primitives
  os << R"(#define SPINOR_LLG_CUDA_CHECK(expr) do { \
  cudaError_t e__ = (expr); \
  if (e__ != cudaSuccess) { \
    std::fprintf(stderr, "[spinor_llg_ptx] CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e__)); \
    std::abort(); \
  } \
} while (0)

struct LlgConfigPod {
  int32_t arm, manifold, attn, local_field, splitting;
  int32_t vocab_size, stride, d_byte, conv_k, d_model, n_heads, d_head, d_ff;
  int32_t n_pre, n_core, n_loops, n_coda, n_nope_heads;
  float rope_theta, poincare_c_min, poincare_c_max, poincare_stem_scale;
  float poincare_me_sq_min, poincare_me_sq_max, mobius_vmax, loxo_eps_sq;
  bool use_pure_bilinear_in_e5, use_su2_povm, use_procrustes_bridge;
  bool use_unit_norm_ao, use_tf32, force_adamw;
};
static_assert(sizeof(LlgConfigPod) == 112u, "LlgConfigPod size mismatch");

static inline int Pad16(int x) noexcept { return ((x + 15) / 16) * 16; }

static inline float HostDecodeUe4m3(uint8_t c) noexcept {
  const int e = (c >> 3) & 0xF;
  const int m = c & 0x7;
  if (e == 0) return float(m) * 0.001953125f;
  return std::ldexp(1.0f + float(m) * 0.125f, e - 7);
}

static inline uint8_t HostEncodeUe4m3(float v) noexcept {
  if (!(v > 0.0f) || !std::isfinite(v)) return 0u;
  if (v >= 448.0f) return 0x7Eu;
  static float kTbl[127];
  static bool kInit = false;
  if (!kInit) {
    for (int c = 0; c < 127; ++c) kTbl[c] = HostDecodeUe4m3(static_cast<uint8_t>(c));
    kInit = true;
  }
  int lo = 0, hi = 126;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (kTbl[mid] < v) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && std::fabs(kTbl[lo - 1] - v) < std::fabs(kTbl[lo] - v)) --lo;
  return static_cast<uint8_t>(lo);
}

static inline uint8_t HostQuantE2m1Nibble(float x) noexcept {
  const uint8_t sign = (x < 0.0f) ? 8u : 0u;
  const float ax = std::fabs(x);
  uint8_t q = 7u;
  if (ax < 0.25f)      q = 0u;
  else if (ax < 0.75f) q = 1u;
  else if (ax < 1.25f) q = 2u;
  else if (ax < 1.75f) q = 3u;
  else if (ax < 2.50f) q = 4u;
  else if (ax < 3.50f) q = 5u;
  else if (ax < 5.00f) q = 6u;
  return static_cast<uint8_t>(sign | q);
}

struct HostLinearMatrix {
  int N = 0;       // out_features
  int K = 0;       // in_features
  int K_pad = 0;   // multiple of 16
  std::vector<float> fp32;
  std::vector<uint16_t> fp16;
  std::vector<int8_t> i8_w;
  std::vector<float> i8_sc;
  std::vector<uint8_t> nvfp4_nib;
  std::vector<uint8_t> nvfp4_sc;
  float nvfp4_tscale = 1.0f;

  // Input W is row-major [K, N]; stored transposed as [N, K_pad].
  void PackFromKN(const float* src_kn, int K_in, int N_out) noexcept {
    N = N_out;
    K = K_in;
    K_pad = Pad16(K_in);
    std::vector<float> wt(size_t(N) * size_t(K_pad), 0.0f);
    for (int k = 0; k < K; ++k) {
      for (int n = 0; n < N; ++n) {
        wt[size_t(n) * size_t(K_pad) + size_t(k)] = src_kn[size_t(k) * size_t(N) + size_t(n)];
      }
    }
    if constexpr (kWeightMode == 0) {
      fp32 = std::move(wt);
    } else if constexpr (kWeightMode == 1) {
      fp16.resize(size_t(N) * size_t(K_pad));
      for (size_t i = 0; i < wt.size(); ++i) {
        const __half h = __float2half_rn(wt[i]);
        uint16_t bits = 0u;
        std::memcpy(&bits, &h, 2u);
        fp16[i] = bits;
      }
    } else if constexpr (kWeightMode == 3) {
      i8_w.assign(size_t(N) * size_t(K_pad), 0);
      i8_sc.assign(size_t(N), 0.0f);
      for (int n = 0; n < N; ++n) {
        const float* row = wt.data() + size_t(n) * size_t(K_pad);
        int8_t* qrow = i8_w.data() + size_t(n) * size_t(K_pad);
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(row[k]));
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        i8_sc[size_t(n)] = sc;
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        for (int k = 0; k < K; ++k) {
          int q = int(std::nearbyint(row[k] * inv));
          if (q < -127) q = -127;
          if (q > 127) q = 127;
          qrow[k] = static_cast<int8_t>(q);
        }
      }
    } else {
      const int n_grp = K_pad / 16;
      nvfp4_nib.assign(size_t(N) * size_t(K_pad / 2), 0u);
      nvfp4_sc.assign(size_t(N) * size_t(n_grp), 0u);
      float max_abs = 0.0f;
      for (float v : wt) max_abs = std::max(max_abs, std::fabs(v));
      nvfp4_tscale = (max_abs > 1e-12f) ? (max_abs / (6.0f * 448.0f)) : 1.0f;
      const float inv_ts = 1.0f / nvfp4_tscale;
      for (int n = 0; n < N; ++n) {
        const float* row = wt.data() + size_t(n) * size_t(K_pad);
        uint8_t* nib_row = nvfp4_nib.data() + size_t(n) * size_t(K_pad / 2);
        uint8_t* sc_row = nvfp4_sc.data() + size_t(n) * size_t(n_grp);
        for (int g = 0; g < n_grp; ++g) {
          float gmax = 0.0f;
          for (int j = 0; j < 16; ++j) gmax = std::max(gmax, std::fabs(row[g * 16 + j]));
          const float want_sc = (gmax > 1e-12f) ? ((gmax / 6.0f) * inv_ts) : 0.0f;
          const uint8_t s8 = HostEncodeUe4m3(want_sc);
          sc_row[g] = s8;
          const float eff_sc = HostDecodeUe4m3(s8) * nvfp4_tscale;
          const float inv_eff = (eff_sc > 1e-20f) ? (1.0f / eff_sc) : 0.0f;
          for (int j = 0; j < 16; j += 2) {
            const uint8_t q0 = HostQuantE2m1Nibble(row[g * 16 + j] * inv_eff);
            const uint8_t q1 = HostQuantE2m1Nibble(row[g * 16 + j + 1] * inv_eff);
            nib_row[g * 8 + (j >> 1)] = static_cast<uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
          }
        }
      }
    }
  }

  size_t DeviceBytes() const noexcept {
    if constexpr (kWeightMode == 0) return fp32.size() * sizeof(float);
    if constexpr (kWeightMode == 1) return fp16.size() * sizeof(uint16_t);
    if constexpr (kWeightMode == 3) return i8_w.size() + i8_sc.size() * sizeof(float);
    return nvfp4_nib.size() + nvfp4_sc.size();
  }
};

struct DevLinearView {
  int N = 0;
  int K = 0;
  int K_pad = 0;
  const float* fp32 = nullptr;
  const __half* fp16 = nullptr;
  const int8_t* i8_w = nullptr;
  const float* i8_sc = nullptr;
  const uint8_t* nvfp4_nib = nullptr;
  const uint8_t* nvfp4_sc = nullptr;
  float nvfp4_tscale = 1.0f;
};
)";

  // Chunk 2: Device Math & PTX MMA Helpers
  os << R"(
__device__ __forceinline__ float SafeSoftplus(float x) {
  return (x > 20.0f) ? x : log1pf(expf(x));
}
__device__ __forceinline__ float SafeSoftplusAttn(float x) {
  return (x > 0.0f) ? (x + log1pf(expf(-x))) : log1pf(expf(x));
}
__device__ __forceinline__ float SafeSigmoid(float x) {
  if (x >= 0.0f) { const float z = expf(-x); return 1.0f / (1.0f + z); }
  const float z = expf(x); return z / (1.0f + z);
}
__device__ __forceinline__ float WarpSum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}
__device__ __forceinline__ float WarpMax(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
__device__ __forceinline__ float WarpMin(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
__device__ __forceinline__ float BlockSum(float v, float* smem) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nw = (blockDim.x + 31) >> 5;
  v = WarpSum(v);
  if (lane == 0) smem[wid] = v;
  __syncthreads();
  float tot = (lane < nw) ? smem[lane] : 0.0f;
  if (wid == 0) tot = WarpSum(tot);
  if (threadIdx.x == 0) smem[0] = tot;
  __syncthreads();
  return smem[0];
}
__device__ __forceinline__ uint32_t PackH2(float a, float b) {
  __half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float DecodeE2M1(uint32_t q) {
  const uint32_t mag = q & 7u;
  uint32_t f = (mag == 0u) ? 0u : ((mag == 1u) ? 0x3F000000u : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22)));
  f |= (q & 8u) << 28;
  return __uint_as_float(f);
}
__device__ __forceinline__ float DecodeUe4m3(uint32_t c) {
  const uint32_t e = (c >> 3) & 0xFu;
  const uint32_t m = c & 0x7u;
  if (e == 0u) return float(m) * 0.001953125f;
  const uint32_t bits = ((e + 120u) << 23) | (m << 20);
  return __uint_as_float(bits);
}
__device__ __forceinline__ void PtxMmaM16N8K16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)c0; (void)c1; (void)c2; (void)c3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}
__device__ __forceinline__ void PtxMmaM16N8K64_NVFP4(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_FEAT_SM120_ALL) && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
  (void)c0; (void)c1; (void)c2; (void)c3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}
)";

  // Chunk 3: L2-Resident Linear GEMV & Tiled Tensor-Core GEMM Kernels (FP32 / FP16 / NVFP4_G16)
  os << R"(
// --- Mode 0: Exact FP32 Decode GEMV & Tiled Prefill GEMM ---
__global__ __launch_bounds__(128) void k_gemv_fp32(
    const float* __restrict__ X, const float* __restrict__ W_t, float* __restrict__ Y,
    int M, int N, int K, int K_pad, float alpha, float beta) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + wid;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;
  const float* xrow = X + size_t(m) * size_t(K);
  const float* wrow = W_t + size_t(n) * size_t(K_pad);
  float acc = 0.0f;
  if ((K & 3) == 0) {
    const int k4 = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xrow);
    const float4* w4 = reinterpret_cast<const float4*>(wrow);
    for (int i = lane; i < k4; i += 32) {
      const float4 xv = x4[i];
      const float4 wv = w4[i];
      acc = fmaf(xv.x, wv.x, acc);
      acc = fmaf(xv.y, wv.y, acc);
      acc = fmaf(xv.z, wv.z, acc);
      acc = fmaf(xv.w, wv.w, acc);
    }
  } else {
    for (int k = lane; k < K; k += 32) {
      acc = fmaf(xrow[k], wrow[k], acc);
    }
  }
  acc = WarpSum(acc);
  if (lane == 0) {
    float* dst = Y + size_t(m) * size_t(N) + n;
    *dst = (beta == 0.0f) ? (alpha * acc) : fmaf(beta, *dst, alpha * acc);
  }
}

__global__ __launch_bounds__(256) void k_gemm_fp32_tiled(
    const float* __restrict__ X, const float* __restrict__ W_t, float* __restrict__ Y,
    int M, int N, int K, int K_pad, float alpha, float beta) {
  __shared__ float sA[32][17];
  __shared__ float sB[32][17];
  const int tx = threadIdx.x & 15;   // 0..15
  const int ty = threadIdx.x >> 4;   // 0..15
  const int m0 = blockIdx.y * 32;
  const int n0 = blockIdx.x * 32;
  float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
  for (int kb = 0; kb < K; kb += 16) {
    const int k_idx = kb + tx;
    const int r0 = m0 + ty;
    const int r1 = m0 + ty + 16;
    const int c0 = n0 + ty;
    const int c1 = n0 + ty + 16;
    sA[ty][tx]      = (r0 < M && k_idx < K) ? X[size_t(r0) * K + k_idx] : 0.0f;
    sA[ty + 16][tx] = (r1 < M && k_idx < K) ? X[size_t(r1) * K + k_idx] : 0.0f;
    sB[ty][tx]      = (c0 < N && k_idx < K) ? W_t[size_t(c0) * K_pad + k_idx] : 0.0f;
    sB[ty + 16][tx] = (c1 < N && k_idx < K) ? W_t[size_t(c1) * K_pad + k_idx] : 0.0f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const float a0 = sA[ty][k], a1 = sA[ty + 16][k];
      const float b0 = sB[tx][k], b1 = sB[tx + 16][k];
      c00 = fmaf(a0, b0, c00); c01 = fmaf(a0, b1, c01);
      c10 = fmaf(a1, b0, c10); c11 = fmaf(a1, b1, c11);
    }
    __syncthreads();
  }
  auto store = [&](int r, int c, float val) {
    if (r < M && c < N) {
      float* p = Y + size_t(r) * N + c;
      *p = (beta == 0.0f) ? (alpha * val) : fmaf(beta, *p, alpha * val);
    }
  };
  store(m0 + ty,      n0 + tx,      c00);
  store(m0 + ty,      n0 + tx + 16, c01);
  store(m0 + ty + 16, n0 + tx,      c10);
  store(m0 + ty + 16, n0 + tx + 16, c11);
}

// --- Mode 1: L2-Resident FP16 Decode GEMV & m16n8k16 Tensor-Core GEMM ---
__global__ __launch_bounds__(128) void k_gemv_fp16(
    const float* __restrict__ X, const __half* __restrict__ W_t, float* __restrict__ Y,
    int M, int N, int K, int K_pad, float alpha, float beta) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + wid;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;
  const float* xrow = X + size_t(m) * size_t(K);
  const __half* wrow = W_t + size_t(n) * size_t(K_pad);
  float acc = 0.0f;
  if ((K & 3) == 0) {
    const int k4 = K >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(xrow);
    const uint2* w4 = reinterpret_cast<const uint2*>(wrow);
    for (int i = lane; i < k4; i += 32) {
      const float4 xv = x4[i];
      const uint2 wb = w4[i];
      const __half2 h0 = *reinterpret_cast<const __half2*>(&wb.x);
      const __half2 h1 = *reinterpret_cast<const __half2*>(&wb.y);
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      acc = fmaf(xv.x, f0.x, acc); acc = fmaf(xv.y, f0.y, acc);
      acc = fmaf(xv.z, f1.x, acc); acc = fmaf(xv.w, f1.y, acc);
    }
  } else {
    for (int k = lane; k < K; k += 32) {
      acc = fmaf(xrow[k], __half2float(wrow[k]), acc);
    }
  }
  acc = WarpSum(acc);
  if (lane == 0) {
    float* dst = Y + size_t(m) * size_t(N) + n;
    *dst = (beta == 0.0f) ? (alpha * acc) : fmaf(beta, *dst, alpha * acc);
  }
}

__global__ __launch_bounds__(128) void k_gemm_fp16_tc(
    const float* __restrict__ X, const __half* __restrict__ W_t, float* __restrict__ Y,
    int M, int N, int K, int K_pad, float alpha, float beta) {
  __shared__ __half sA[32][24];
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int m0 = blockIdx.y * 32;
  const int n0 = blockIdx.x * 32;
  const int wm = (wid >> 1) * 16;  // 0 or 16
  const int wn = (wid & 1) * 16;   // 0 or 16
  float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
  float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
  for (int kb = 0; kb < K; kb += 16) {
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      const int r = idx >> 4;
      const int k = idx & 15;
      const int gr = m0 + r;
      const int gk = kb + k;
      sA[r][k] = (gr < M && gk < K) ? __float2half_rn(X[size_t(gr) * K + gk]) : __float2half_rn(0.0f);
    }
    __syncthreads();
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[wm + g][2 * t4]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[wm + g + 8][2 * t4]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[wm + g][8 + 2 * t4]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[wm + g + 8][8 + 2 * t4]);
    const int col0 = n0 + wn + g;
    const int col1 = col0 + 8;
    uint32_t b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
    if (col0 < N) {
      const __half* wp = W_t + size_t(col0) * K_pad + kb;
      b00 = *reinterpret_cast<const uint32_t*>(wp + 2 * t4);
      b01 = *reinterpret_cast<const uint32_t*>(wp + 8 + 2 * t4);
    }
    if (col1 < N) {
      const __half* wp = W_t + size_t(col1) * K_pad + kb;
      b10 = *reinterpret_cast<const uint32_t*>(wp + 2 * t4);
      b11 = *reinterpret_cast<const uint32_t*>(wp + 8 + 2 * t4);
    }
    PtxMmaM16N8K16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
    PtxMmaM16N8K16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
    __syncthreads();
  }
  auto store = [&](int r, int c, float val) {
    if (r < M && c < N) {
      float* p = Y + size_t(r) * N + c;
      *p = (beta == 0.0f) ? (alpha * val) : fmaf(beta, *p, alpha * val);
    }
  };
  store(m0 + wm + g,     n0 + wn + 2 * t4,     c00);
  store(m0 + wm + g,     n0 + wn + 2 * t4 + 1, c01);
  store(m0 + wm + g + 8, n0 + wn + 2 * t4,     c02);
  store(m0 + wm + g + 8, n0 + wn + 2 * t4 + 1, c03);
  store(m0 + wm + g,     n0 + wn + 8 + 2 * t4,     c10);
  store(m0 + wm + g,     n0 + wn + 8 + 2 * t4 + 1, c11);
  store(m0 + wm + g + 8, n0 + wn + 8 + 2 * t4,     c12);
  store(m0 + wm + g + 8, n0 + wn + 8 + 2 * t4 + 1, c13);
}
)";

  // Chunk 4: Mode 2 Blackwell sm_120a L2-Resident NVFP4_G16 Decode GEMV + W4A16 TC Prefill GEMM
  os << R"(
// --- Mode 2: Blackwell sm_120a L2-Resident NVFP4_G16 GEMV (B=1..8 Decode) & W4A16 TC GEMM ---
__global__ __launch_bounds__(128) void k_gemv_nvfp4_g16(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_nib,
    const uint8_t* __restrict__ W_sc,
    float tscale,
    float* __restrict__ Y,
    int M, int N, int K, int K_pad, float alpha, float beta) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + wid;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;
  const int n_grp = K_pad >> 4;
  const float* xrow = X + size_t(m) * size_t(K);
  const uint2* nib_grp = reinterpret_cast<const uint2*>(W_nib + size_t(n) * size_t(K_pad >> 1));
  const uint8_t* sc_row = W_sc + size_t(n) * size_t(n_grp);
  float acc = 0.0f;
  for (int gr = lane; gr < n_grp; gr += 32) {
    const float sc = DecodeUe4m3(sc_row[gr]) * tscale;
    const uint2 pk = nib_grp[gr];
    const int kb = gr << 4;
    float gsum = 0.0f;
    if (((K & 3) == 0) && (kb + 16 <= K)) {
      const float4 x0 = *reinterpret_cast<const float4*>(xrow + kb);
      const float4 x1 = *reinterpret_cast<const float4*>(xrow + kb + 4);
      const float4 x2 = *reinterpret_cast<const float4*>(xrow + kb + 8);
      const float4 x3 = *reinterpret_cast<const float4*>(xrow + kb + 12);
      const uint32_t w0 = pk.x;
      const uint32_t w1 = pk.y;
      gsum = fmaf(x0.x, DecodeE2M1(w0 & 15u), gsum);
      gsum = fmaf(x0.y, DecodeE2M1((w0 >> 4) & 15u), gsum);
      gsum = fmaf(x0.z, DecodeE2M1((w0 >> 8) & 15u), gsum);
      gsum = fmaf(x0.w, DecodeE2M1((w0 >> 12) & 15u), gsum);
      gsum = fmaf(x1.x, DecodeE2M1((w0 >> 16) & 15u), gsum);
      gsum = fmaf(x1.y, DecodeE2M1((w0 >> 20) & 15u), gsum);
      gsum = fmaf(x1.z, DecodeE2M1((w0 >> 24) & 15u), gsum);
      gsum = fmaf(x1.w, DecodeE2M1((w0 >> 28) & 15u), gsum);
      gsum = fmaf(x2.x, DecodeE2M1(w1 & 15u), gsum);
      gsum = fmaf(x2.y, DecodeE2M1((w1 >> 4) & 15u), gsum);
      gsum = fmaf(x2.z, DecodeE2M1((w1 >> 8) & 15u), gsum);
      gsum = fmaf(x2.w, DecodeE2M1((w1 >> 12) & 15u), gsum);
      gsum = fmaf(x3.x, DecodeE2M1((w1 >> 16) & 15u), gsum);
      gsum = fmaf(x3.y, DecodeE2M1((w1 >> 20) & 15u), gsum);
      gsum = fmaf(x3.z, DecodeE2M1((w1 >> 24) & 15u), gsum);
      gsum = fmaf(x3.w, DecodeE2M1((w1 >> 28) & 15u), gsum);
    } else {
      const uint32_t w0 = pk.x;
      const uint32_t w1 = pk.y;
      for (int j = 0; j < 8 && kb + j < K; ++j)
        gsum = fmaf(xrow[kb + j], DecodeE2M1((w0 >> (j * 4)) & 15u), gsum);
      for (int j = 0; j < 8 && kb + 8 + j < K; ++j)
        gsum = fmaf(xrow[kb + 8 + j], DecodeE2M1((w1 >> (j * 4)) & 15u), gsum);
    }
    acc = fmaf(sc, gsum, acc);
  }
  acc = WarpSum(acc);
  if (lane == 0) {
    float* dst = Y + size_t(m) * size_t(N) + n;
    *dst = (beta == 0.0f) ? (alpha * acc) : fmaf(beta, *dst, alpha * acc);
  }
}

__device__ __forceinline__ void LoadNvfp4B16(
    const uint8_t* __restrict__ W_nib, const uint8_t* __restrict__ W_sc,
    float tscale, int col, int kb, int K_pad, int t4, uint32_t& b0, uint32_t& b1) {
  const int gr = kb >> 4;
  const int n_grp = K_pad >> 4;
  const float sc = DecodeUe4m3(W_sc[size_t(col) * size_t(n_grp) + gr]) * tscale;
  const uint8_t* p = W_nib + size_t(col) * size_t(K_pad >> 1) + (kb >> 1);
  const uint8_t by0 = p[t4];
  const uint8_t by1 = p[4 + t4];
  b0 = PackH2(DecodeE2M1(by0 & 15u) * sc, DecodeE2M1(by0 >> 4) * sc);
  b1 = PackH2(DecodeE2M1(by1 & 15u) * sc, DecodeE2M1(by1 >> 4) * sc);
}

__global__ __launch_bounds__(128) void k_gemm_nvfp4_w4a16_tc(
    const float* __restrict__ X,
    const uint8_t* __restrict__ W_nib,
    const uint8_t* __restrict__ W_sc,
    float tscale,
    float* __restrict__ Y,
    int M, int N, int K, int K_pad, float alpha, float beta) {
  __shared__ __half sA[32][24];
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int m0 = blockIdx.y * 32;
  const int n0 = blockIdx.x * 32;
  const int wm = (wid >> 1) * 16;
  const int wn = (wid & 1) * 16;
  float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
  float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
  for (int kb = 0; kb < K; kb += 16) {
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      const int r = idx >> 4;
      const int k = idx & 15;
      const int gr = m0 + r;
      const int gk = kb + k;
      sA[r][k] = (gr < M && gk < K) ? __float2half_rn(X[size_t(gr) * K + gk]) : __float2half_rn(0.0f);
    }
    __syncthreads();
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[wm + g][2 * t4]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[wm + g + 8][2 * t4]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[wm + g][8 + 2 * t4]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[wm + g + 8][8 + 2 * t4]);
    const int col0 = n0 + wn + g;
    const int col1 = col0 + 8;
    uint32_t b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
    if (col0 < N) LoadNvfp4B16(W_nib, W_sc, tscale, col0, kb, K_pad, t4, b00, b01);
    if (col1 < N) LoadNvfp4B16(W_nib, W_sc, tscale, col1, kb, K_pad, t4, b10, b11);
    PtxMmaM16N8K16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
    PtxMmaM16N8K16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
    __syncthreads();
  }
  auto store = [&](int r, int c, float val) {
    if (r < M && c < N) {
      float* p = Y + size_t(r) * N + c;
      *p = (beta == 0.0f) ? (alpha * val) : fmaf(beta, *p, alpha * val);
    }
  };
  store(m0 + wm + g,     n0 + wn + 2 * t4,     c00);
  store(m0 + wm + g,     n0 + wn + 2 * t4 + 1, c01);
  store(m0 + wm + g + 8, n0 + wn + 2 * t4,     c02);
  store(m0 + wm + g + 8, n0 + wn + 2 * t4 + 1, c03);
  store(m0 + wm + g,     n0 + wn + 8 + 2 * t4,     c10);
  store(m0 + wm + g,     n0 + wn + 8 + 2 * t4 + 1, c11);
  store(m0 + wm + g + 8, n0 + wn + 8 + 2 * t4,     c12);
  store(m0 + wm + g + 8, n0 + wn + 8 + 2 * t4 + 1, c13);
}

)";
  os << R"(
// --- Mode 3: L2-Resident ROW_I8 (Per-Row Symmetric INT8) Decode GEMV & W8A16 TC GEMM ---
__global__ __launch_bounds__(128) void k_gemv_row_i8(
    const float* __restrict__ X, const int8_t* __restrict__ W_i8,
    const float* __restrict__ W_sc, float* __restrict__ Y,
    int M, int N, int K, int K_pad, float alpha, float beta) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n = blockIdx.x * 4 + wid;
  const int m = blockIdx.y;
  if (n >= N || m >= M) return;
  const float* xrow = X + size_t(m) * size_t(K);
  const int8_t* wrow = W_i8 + size_t(n) * size_t(K_pad);
  float acc = 0.0f;
  if ((K & 7) == 0) {
    const int k8 = K >> 3;
    const float4* x4 = reinterpret_cast<const float4*>(xrow);
    const uint2* w8 = reinterpret_cast<const uint2*>(wrow);
    for (int i = lane; i < k8; i += 32) {
      const float4 xa = x4[2 * i];
      const float4 xb = x4[2 * i + 1];
      const uint2 pk = w8[i];
      const int32_t a = static_cast<int32_t>(pk.x);
      const int32_t b = static_cast<int32_t>(pk.y);
      acc = fmaf(xa.x, float(static_cast<int8_t>(a & 0xFF)), acc);
      acc = fmaf(xa.y, float(static_cast<int8_t>((a >> 8) & 0xFF)), acc);
      acc = fmaf(xa.z, float(static_cast<int8_t>((a >> 16) & 0xFF)), acc);
      acc = fmaf(xa.w, float(static_cast<int8_t>((a >> 24) & 0xFF)), acc);
      acc = fmaf(xb.x, float(static_cast<int8_t>(b & 0xFF)), acc);
      acc = fmaf(xb.y, float(static_cast<int8_t>((b >> 8) & 0xFF)), acc);
      acc = fmaf(xb.z, float(static_cast<int8_t>((b >> 16) & 0xFF)), acc);
      acc = fmaf(xb.w, float(static_cast<int8_t>((b >> 24) & 0xFF)), acc);
    }
  } else {
    for (int k = lane; k < K; k += 32) acc = fmaf(xrow[k], float(wrow[k]), acc);
  }
  acc = WarpSum(acc) * W_sc[n];
  if (lane == 0) {
    float* dst = Y + size_t(m) * size_t(N) + n;
    *dst = (beta == 0.0f) ? (alpha * acc) : fmaf(beta, *dst, alpha * acc);
  }
}

__device__ __forceinline__ void LoadRowI8B16(
    const int8_t* __restrict__ W_i8, const float* __restrict__ W_sc,
    int col, int kb, int K_pad, int t4, uint32_t& b0, uint32_t& b1) {
  const float sc = W_sc[col];
  const int8_t* p = W_i8 + size_t(col) * size_t(K_pad) + kb;
  b0 = PackH2(float(p[2 * t4]) * sc, float(p[2 * t4 + 1]) * sc);
  b1 = PackH2(float(p[8 + 2 * t4]) * sc, float(p[9 + 2 * t4]) * sc);
}

__global__ __launch_bounds__(128) void k_gemm_row_i8_w8a16_tc(
    const float* __restrict__ X, const int8_t* __restrict__ W_i8,
    const float* __restrict__ W_sc, float* __restrict__ Y,
    int M, int N, int K, int K_pad, float alpha, float beta) {
  __shared__ __half sA[32][24];
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int m0 = blockIdx.y * 32;
  const int n0 = blockIdx.x * 32;
  const int wm = (wid >> 1) * 16;
  const int wn = (wid & 1) * 16;
  float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
  float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
  for (int kb = 0; kb < K; kb += 16) {
    for (int idx = tid; idx < 32 * 16; idx += 128) {
      const int r = idx >> 4;
      const int k = idx & 15;
      const int gr = m0 + r;
      const int gk = kb + k;
      sA[r][k] = (gr < M && gk < K) ? __float2half_rn(X[size_t(gr) * K + gk]) : __float2half_rn(0.0f);
    }
    __syncthreads();
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sA[wm + g][2 * t4]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sA[wm + g + 8][2 * t4]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sA[wm + g][8 + 2 * t4]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sA[wm + g + 8][8 + 2 * t4]);
    const int col0 = n0 + wn + g;
    const int col1 = col0 + 8;
    uint32_t b00 = 0u, b01 = 0u, b10 = 0u, b11 = 0u;
    if (col0 < N) LoadRowI8B16(W_i8, W_sc, col0, kb, K_pad, t4, b00, b01);
    if (col1 < N) LoadRowI8B16(W_i8, W_sc, col1, kb, K_pad, t4, b10, b11);
    PtxMmaM16N8K16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
    PtxMmaM16N8K16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
    __syncthreads();
  }
  auto store = [&](int r, int c, float val) {
    if (r < M && c < N) {
      float* p = Y + size_t(r) * N + c;
      *p = (beta == 0.0f) ? (alpha * val) : fmaf(beta, *p, alpha * val);
    }
  };
  store(m0 + wm + g,     n0 + wn + 2 * t4,     c00);
  store(m0 + wm + g,     n0 + wn + 2 * t4 + 1, c01);
  store(m0 + wm + g + 8, n0 + wn + 2 * t4,     c02);
  store(m0 + wm + g + 8, n0 + wn + 2 * t4 + 1, c03);
  store(m0 + wm + g,     n0 + wn + 8 + 2 * t4,     c10);
  store(m0 + wm + g,     n0 + wn + 8 + 2 * t4 + 1, c11);
  store(m0 + wm + g + 8, n0 + wn + 8 + 2 * t4,     c12);
  store(m0 + wm + g + 8, n0 + wn + 8 + 2 * t4 + 1, c13);
}

static inline void LaunchLinear(
    cudaStream_t stream, const float* d_X, const DevLinearView& W, float* d_Y,
    int M, float alpha = 1.0f, float beta = 0.0f) {
  if (M <= 0 || W.N <= 0 || W.K <= 0) return;
  if constexpr (kWeightMode == 0) {
    if (M <= 8) {
      dim3 grid((W.N + 3) / 4, M, 1);
      k_gemv_fp32<<<grid, 128, 0, stream>>>(d_X, W.fp32, d_Y, M, W.N, W.K, W.K_pad, alpha, beta);
    } else {
      dim3 grid((W.N + 31) / 32, (M + 31) / 32, 1);
      k_gemm_fp32_tiled<<<grid, 256, 0, stream>>>(d_X, W.fp32, d_Y, M, W.N, W.K, W.K_pad, alpha, beta);
    }
  } else if constexpr (kWeightMode == 1) {
    if (M <= 8) {
      dim3 grid((W.N + 3) / 4, M, 1);
      k_gemv_fp16<<<grid, 128, 0, stream>>>(d_X, W.fp16, d_Y, M, W.N, W.K, W.K_pad, alpha, beta);
    } else {
      dim3 grid((W.N + 31) / 32, (M + 31) / 32, 1);
      k_gemm_fp16_tc<<<grid, 128, 0, stream>>>(d_X, W.fp16, d_Y, M, W.N, W.K, W.K_pad, alpha, beta);
    }
  } else if constexpr (kWeightMode == 3) {
    if (M <= 8) {
      dim3 grid((W.N + 3) / 4, M, 1);
      k_gemv_row_i8<<<grid, 128, 0, stream>>>(d_X, W.i8_w, W.i8_sc, d_Y, M, W.N, W.K, W.K_pad, alpha, beta);
    } else {
      dim3 grid((W.N + 31) / 32, (M + 31) / 32, 1);
      k_gemm_row_i8_w8a16_tc<<<grid, 128, 0, stream>>>(d_X, W.i8_w, W.i8_sc, d_Y, M, W.N, W.K, W.K_pad, alpha, beta);
    }
  } else {
    if (M <= 8) {
      dim3 grid((W.N + 3) / 4, M, 1);
      k_gemv_nvfp4_g16<<<grid, 128, 0, stream>>>(
          d_X, W.nvfp4_nib, W.nvfp4_sc, W.nvfp4_tscale, d_Y, M, W.N, W.K, W.K_pad, alpha, beta);
    } else {
      dim3 grid((W.N + 31) / 32, (M + 31) / 32, 1);
      k_gemm_nvfp4_w4a16_tc<<<grid, 128, 0, stream>>>(
          d_X, W.nvfp4_nib, W.nvfp4_sc, W.nvfp4_tscale, d_Y, M, W.N, W.K, W.K_pad, alpha, beta);
    }
  }
}
)";

  // Chunk 5: UV Front-End, Scribe, UnitNorm, RMSNorm, Residual, LocalAct, CycleBridge
  os << R"(
// --- UV Front-End & Scribe Kernels ---
__global__ void k_uv_embed_conv_pack_prefill(
    const uint8_t* __restrict__ tok, const float* __restrict__ E_in,
    const float* __restrict__ conv_w, const float* __restrict__ conv_b,
    float* __restrict__ packed_out, int B, int T, int M) {
  const int c = blockIdx.y * blockDim.x + threadIdx.x;
  if (c >= kDbyte) return;
  const int T_eff = M * kStride;
  const float bc = conv_b[c];
  const float* wc = conv_w + size_t(c) * kConvK;
  const int64_t total_bt = int64_t(B) * T_eff;
  for (int64_t idx = blockIdx.x; idx < total_bt; idx += gridDim.x) {
    const int64_t b = idx / T_eff;
    const int t = int(idx - b * T_eff);
    const int64_t bt = b * T + t;
    float acc = bc;
    for (int tap = 0; tap < kConvK; ++tap) {
      if (t >= tap) {
        acc = fmaf(wc[tap], E_in[size_t(tok[bt - tap]) * kDbyte + c], acc);
      }
    }
    const int m = t / kStride;
    const int s = t - m * kStride;
    packed_out[((size_t(b) * M + m) * kStride + s) * kDbyte + c] = acc;
  }
}

__global__ void k_uv_embed_conv_pack_cell(
    const uint8_t* __restrict__ hist_tok, // [B, kConvK - 1 + kStride]
    const float* __restrict__ E_in,
    const float* __restrict__ conv_w, const float* __restrict__ conv_b,
    float* __restrict__ packed_out, int B, int valid_prefix, const int* __restrict__ d_pos_ptr) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (c >= kDbyte || b >= B) return;
  const int vp = d_pos_ptr ? min(kConvK - 1, (*d_pos_ptr) * kStride) : valid_prefix;
  const int H_len = kConvK - 1 + kStride;
  const uint8_t* hrow = hist_tok + size_t(b) * H_len;
  const float bc = conv_b[c];
  const float* wc = conv_w + size_t(c) * kConvK;
  for (int s = 0; s < kStride; ++s) {
    const int pos = (kConvK - 1) + s;
    const int avail = vp + s;
    float acc = bc;
    for (int tap = 0; tap < kConvK; ++tap) {
      if (tap <= avail) {
        acc = fmaf(wc[tap], E_in[size_t(hrow[pos - tap]) * kDbyte + c], acc);
      }
    }
    packed_out[(size_t(b) * kStride + s) * kDbyte + c] = acc;
  }
}

__global__ void k_inc_dec_pos(int* d_pos) {
  if (threadIdx.x == 0 && blockIdx.x == 0) *d_pos += 1;
}

__global__ void k_shift_right_bos(
    const float* __restrict__ s_top, const float* __restrict__ s_bos,
    float* __restrict__ s_prev, int B, int M) {
  const int64_t tot = int64_t(B) * M * kD;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < tot; idx += int64_t(gridDim.x) * blockDim.x) {
    const int d = int(idx % kD);
    const int64_t bm = idx / kD;
    const int m = int(bm % M);
    const int64_t b = bm / M;
    s_prev[idx] = (m == 0) ? s_bos[d] : s_top[(b * M + (m - 1)) * kD + d];
  }
}

__global__ void k_uv_intra_cell_causal(
    const float* __restrict__ base_slot, const uint8_t* __restrict__ tok,
    const float* __restrict__ E_in, const float* __restrict__ W_intra,
    float* __restrict__ slot_feat, int64_t BM) {
  __shared__ float e0[kDbyte], e1[kDbyte], e2[kDbyte];
  const size_t ms = size_t(kDbyte) * kDbyte;
  const float* W0 = W_intra + 0 * ms;
  const float* W1 = W_intra + 1 * ms;
  const float* W2 = W_intra + 2 * ms;
  const float* W3 = W_intra + 3 * ms;
  const float* W4 = W_intra + 4 * ms;
  const float* W5 = W_intra + 5 * ms;
  for (int64_t bm = blockIdx.x; bm < BM; bm += gridDim.x) {
    const size_t tb = size_t(bm) * 4;
    const uint8_t t0 = tok[tb + 0], t1 = tok[tb + 1], t2 = tok[tb + 2];
    for (int i = threadIdx.x; i < kDbyte; i += blockDim.x) {
      e0[i] = E_in[size_t(t0) * kDbyte + i];
      e1[i] = E_in[size_t(t1) * kDbyte + i];
      e2[i] = E_in[size_t(t2) * kDbyte + i];
    }
    __syncthreads();
    const size_t co = size_t(bm) * 4 * kDbyte;
    for (int o = threadIdx.x; o < kDbyte; o += blockDim.x) {
      slot_feat[co + 0 * kDbyte + o] = base_slot[co + 0 * kDbyte + o];
      float a1 = base_slot[co + 1 * kDbyte + o];
      float a2 = base_slot[co + 2 * kDbyte + o];
      float a3 = base_slot[co + 3 * kDbyte + o];
      for (int i = 0; i < kDbyte; ++i) {
        const size_t ro = size_t(i) * kDbyte + o;
        const float v0 = e0[i], v1 = e1[i], v2 = e2[i];
        a1 = fmaf(v0, W0[ro], a1);
        a2 = fmaf(v0, W1[ro], a2);
        a2 = fmaf(v1, W2[ro], a2);
        a3 = fmaf(v0, W3[ro], a3);
        a3 = fmaf(v1, W4[ro], a3);
        a3 = fmaf(v2, W5[ro], a3);
      }
      slot_feat[co + 1 * kDbyte + o] = a1;
      slot_feat[co + 2 * kDbyte + o] = a2;
      slot_feat[co + 3 * kDbyte + o] = a3;
    }
    __syncthreads();
  }
}

__global__ void k_uv_intra_cell_slot(
    const float* __restrict__ base_slot, // [B, 4, kDbyte]
    const uint8_t* __restrict__ cell_tok, // [B, 4]
    const float* __restrict__ E_in, const float* __restrict__ W_intra,
    float* __restrict__ slot_feat_1, int B, int slot) {
  __shared__ float e0[kDbyte], e1[kDbyte], e2[kDbyte];
  const int b = blockIdx.x;
  if (b >= B) return;
  const uint8_t* bt = cell_tok + size_t(b) * 4;
  for (int i = threadIdx.x; i < kDbyte; i += blockDim.x) {
    if (slot >= 1) e0[i] = E_in[size_t(bt[0]) * kDbyte + i];
    if (slot >= 2) e1[i] = E_in[size_t(bt[1]) * kDbyte + i];
    if (slot >= 3) e2[i] = E_in[size_t(bt[2]) * kDbyte + i];
  }
  __syncthreads();
  const size_t ms = size_t(kDbyte) * kDbyte;
  const float* bptr = base_slot + (size_t(b) * 4 + slot) * kDbyte;
  float* out = slot_feat_1 + size_t(b) * kDbyte;
  for (int o = threadIdx.x; o < kDbyte; o += blockDim.x) {
    float acc = bptr[o];
    if (slot == 1) {
      const float* W0 = W_intra + 0 * ms;
      for (int i = 0; i < kDbyte; ++i) acc = fmaf(e0[i], W0[size_t(i) * kDbyte + o], acc);
    } else if (slot == 2) {
      const float* W1 = W_intra + 1 * ms;
      const float* W2 = W_intra + 2 * ms;
      for (int i = 0; i < kDbyte; ++i) {
        const size_t ro = size_t(i) * kDbyte + o;
        acc = fmaf(e0[i], W1[ro], acc);
        acc = fmaf(e1[i], W2[ro], acc);
      }
    } else if (slot == 3) {
      const float* W3 = W_intra + 3 * ms;
      const float* W4 = W_intra + 4 * ms;
      const float* W5 = W_intra + 5 * ms;
      for (int i = 0; i < kDbyte; ++i) {
        const size_t ro = size_t(i) * kDbyte + o;
        acc = fmaf(e0[i], W3[ro], acc);
        acc = fmaf(e1[i], W4[ro], acc);
        acc = fmaf(e2[i], W5[ro], acc);
      }
    }
    out[o] = acc;
  }
}

__global__ void k_unit_norm_groups(
    const float* __restrict__ x, float* __restrict__ y,
    int N_site, int n_groups, int group_dim, float scale) {
  __shared__ float smem[32];
  const int64_t total_rows = int64_t(N_site) * n_groups;
  for (int64_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
    const int64_t base = row * group_dim;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < group_dim; i += blockDim.x) {
      const float v = x[base + i];
      sq = fmaf(v, v, sq);
    }
    sq = BlockSum(sq, smem);
    const float fac = scale * rsqrtf(sq + 1e-6f);
    for (int i = threadIdx.x; i < group_dim; i += blockDim.x) {
      y[base + i] = x[base + i] * fac;
    }
  }
}

__global__ void k_rms_norm(
    const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
    int64_t total_rows, int dim) {
  __shared__ float smem[32];
  for (int64_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
    const int64_t base = row * dim;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
      const float v = x[base + i];
      sq = fmaf(v, v, sq);
    }
    sq = BlockSum(sq, smem);
    const float inv = rsqrtf(sq / float(dim) + 1e-6f);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
      y[base + i] = (w ? w[i] : 1.0f) * inv * x[base + i];
    }
  }
}

__global__ void k_control_residual(
    const float* __restrict__ x, const float* __restrict__ sub,
    const float* __restrict__ x0, const float* __restrict__ ls,
    const float* __restrict__ alpha_skip, float* __restrict__ y,
    int N_site, bool add_skip) {
  const int64_t tot = int64_t(N_site) * kD;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < tot; idx += int64_t(gridDim.x) * blockDim.x) {
    const int d = int(idx % kD);
    float out = x[idx] + ls[d] * sub[idx];
    if (add_skip && x0 && alpha_skip) out += alpha_skip[d] * x0[idx];
    y[idx] = out;
  }
}

__global__ void k_local_act(
    const float* __restrict__ g, const float* __restrict__ h,
    const float* __restrict__ raw_beta_ch, float* __restrict__ y,
    int N_site, int kind) {
  const int64_t tot = int64_t(N_site) * kDff;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < tot; idx += int64_t(gridDim.x) * blockDim.x) {
    const float gv = g[idx];
    const float hv = h[idx];
    if (kind == 0) {
      y[idx] = (gv * SafeSigmoid(gv)) * hv;
    } else if (kind == 1) {
      const int f = int(idx % kDff);
      const float beta = SafeSoftplus(raw_beta_ch[f]);
      y[idx] = SafeSigmoid(beta * gv) * hv;
    } else {
      y[idx] = gv * hv;
    }
  }
}

// Strict FP32 isometric SO(64)^H Procrustes cycle bridge: y[h] = x[h] @ U_h
__global__ void k_cyc_bridge_so64(
    const float* __restrict__ s_in, const float* __restrict__ U_all, // [H, 64, 64] transposed [h, out, in]
    float* __restrict__ s_out, int N_site) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int h = blockIdx.y;
  const int site = blockIdx.x;
  if (site >= N_site || h >= kH) return;
  __shared__ float sx[64];
  const float* xh = s_in + size_t(site) * kD + h * 64;
  if (threadIdx.x < 64) sx[threadIdx.x] = xh[threadIdx.x];
  __syncthreads();
  const float* Uh = U_all + size_t(h) * 4096;
  for (int o = wid; o < 64; o += 4) {
    const float* urow = Uh + size_t(o) * 64;
    float acc = urow[lane] * sx[lane] + urow[lane + 32] * sx[lane + 32];
    acc = WarpSum(acc);
    if (lane == 0) s_out[size_t(site) * kD + h * 64 + o] = acc;
  }
}
)";

  // Chunk 6: Vertical Manifold Transport Kernels (Larmor+Gyro+Mobius & True LLB Poincare Ball + Log0)
  os << R"(
struct GyroState {
  float f2, alpha, beta, b1, b2;
};

__device__ __forceinline__ GyroState MakeGyro(
    float f2, float alpha, float beta, float omega_g, float dt_scale) {
  GyroState st;
  st.f2 = f2; st.alpha = alpha; st.beta = beta;
  const float sigma_f = sqrtf(f2 + 1.0e-6f);
  const float a_g = (0.5f * omega_g * dt_scale) / sigma_f;
  const float r_w = a_g * f2;
  const float c_g = 2.0f / (1.0f + r_w * r_w);
  st.b1 = c_g * a_g;
  st.b2 = st.b1 * r_w;
  return st;
}

__device__ __forceinline__ void ApplyGyroPair(
    const GyroState& st, float s0, float s1, float f0, float f1,
    float& out0, float& out1) {
  const float jf0 = -f1, jf1 = f0;
  const float js0 = -s1, js1 = s0;
  const float u1_0 = st.f2 * js0 + st.beta * f0 - st.alpha * jf0;
  const float u1_1 = st.f2 * js1 + st.beta * f1 - st.alpha * jf1;
  const float u2_0 = -st.f2 * s0 + st.alpha * f0 + st.beta * jf0;
  const float u2_1 = -st.f2 * s1 + st.alpha * f1 + st.beta * jf1;
  out0 = s0 + st.b1 * u1_0 + st.b2 * u2_0;
  out1 = s1 + st.b1 * u1_1 + st.b2 * u2_1;
}

__global__ void k_larmor_mobius_fwd(
    const float* __restrict__ s_in, const float* __restrict__ drive,
    const float* __restrict__ s0_anc, const float* __restrict__ omega_planes,
    const float* __restrict__ omega_gyro, const float* __restrict__ raw_gamma,
    const float* __restrict__ raw_lam_anc, float* __restrict__ s_out,
    int N_site, int n_groups, int group_dim, float dt_scale, bool add_anchor) {
  __shared__ float smem[3][32];
  const int g = blockIdx.y;
  const int half_dim = group_dim >> 1;
  const int p = threadIdx.x;
  const bool active = (p < half_dim);
  const bool use_anc = add_anchor && (s0_anc != nullptr) && (raw_lam_anc != nullptr);
  const float lam = use_anc ? SafeSoftplus(raw_lam_anc[g]) : 0.0f;
  const float gamma = SafeSoftplus(raw_gamma[g]) * dt_scale;
  const float omega_g = omega_gyro ? omega_gyro[g] : 0.0f;
  float c_rot = 1.0f, sn_rot = 0.0f;
  if (active) {
    sincosf(0.5f * dt_scale * omega_planes[size_t(g) * half_dim + p], &sn_rot, &c_rot);
  }
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  const int nw = (blockDim.x + 31) >> 5;
  for (int tok = blockIdx.x; tok < N_site; tok += gridDim.x) {
    const int64_t rb = (int64_t(tok) * n_groups + g) * group_dim;
    float s1_0 = 0.0f, s1_1 = 0.0f, f0 = 0.0f, f1 = 0.0f;
    if (active) {
      const int64_t i0 = rb + int64_t(p) * 2;
      const float x0 = s_in[i0], x1 = s_in[i0 + 1];
      s1_0 = c_rot * x0 - sn_rot * x1;
      s1_1 = sn_rot * x0 + c_rot * x1;
      f0 = drive[i0]     + (use_anc ? lam * s0_anc[i0]     : 0.0f);
      f1 = drive[i0 + 1] + (use_anc ? lam * s0_anc[i0 + 1] : 0.0f);
    }
    float v0 = WarpSum(f0 * f0 + f1 * f1);
    float v1 = WarpSum(f0 * s1_0 + f1 * s1_1);
    float v2 = WarpSum(-f1 * s1_0 + f0 * s1_1);
    if (nw > 1) {
      if (lane == 0) { smem[0][wid] = v0; smem[1][wid] = v1; smem[2][wid] = v2; }
      __syncthreads();
      float t0 = (lane < nw) ? smem[0][lane] : 0.0f;
      float t1 = (lane < nw) ? smem[1][lane] : 0.0f;
      float t2 = (lane < nw) ? smem[2][lane] : 0.0f;
      if (wid == 0) {
        t0 = WarpSum(t0); t1 = WarpSum(t1); t2 = WarpSum(t2);
        if (lane == 0) { smem[0][0] = t0; smem[1][0] = t1; smem[2][0] = t2; }
      }
      __syncthreads();
      v0 = smem[0][0]; v1 = smem[1][0]; v2 = smem[2][0];
    }
    const GyroState gst = MakeGyro(v0, v1, v2, omega_g, dt_scale);
    float sg0 = 0.0f, sg1 = 0.0f;
    ApplyGyroPair(gst, s1_0, s1_1, f0, f1, sg0, sg1);
    const float f_norm = sqrtf(v0 + 1e-12f);
    const float p_scale = (kMobiusVmax * tanhf((0.5f * gamma * f_norm) / kMobiusVmax)) / f_norm;
    const float p2 = (p_scale * v0) * p_scale;
    const float ps = p_scale * v1;
    const float inv_den = 1.0f / (1.0f + 2.0f * ps + p2);
    const float a_coef = (1.0f - p2) * inv_den;
    const float c_p_coef = 2.0f * (1.0f + ps) * inv_den;
    if (active) {
      const float s2_0 = a_coef * sg0 + c_p_coef * (p_scale * f0);
      const float s2_1 = a_coef * sg1 + c_p_coef * (p_scale * f1);
      const int64_t i0 = rb + int64_t(p) * 2;
      s_out[i0]     = c_rot * s2_0 - sn_rot * s2_1;
      s_out[i0 + 1] = sn_rot * s2_0 + c_rot * s2_1;
    }
  }
}

__global__ void k_poincare_ball_fwd_d64(
    const float* __restrict__ x_in, const float* __restrict__ drive,
    const float* __restrict__ x0_anc, const float* __restrict__ omega_planes,
    const float* __restrict__ omega_gyro, const float* __restrict__ raw_gamma,
    const float* __restrict__ raw_curv, const float* __restrict__ raw_lam_anc,
    const float* __restrict__ raw_me_sq, const float* __restrict__ raw_lam_par,
    float* __restrict__ x_out, int N_site, float dt_scale, bool add_anchor) {
  const int p = threadIdx.x;   // 0..31
  const int wid = threadIdx.y; // 0..3
  const int h = blockIdx.y;
  const bool use_anc = add_anchor && (x0_anc != nullptr) && (raw_lam_anc != nullptr);
  const float c = kPoincareCMin + (kPoincareCMax - kPoincareCMin) * SafeSigmoid(raw_curv[h]);
  const float sqrt_c = sqrtf(c);
  const float gamma = SafeSoftplus(raw_gamma[h]) * dt_scale;
  const float lam = use_anc ? SafeSoftplus(raw_lam_anc[h]) : 0.0f;
  const float omega_g = omega_gyro ? omega_gyro[h] : 0.0f;
  const float me_sq = kPoincareMeSqMin + (kPoincareMeSqMax - kPoincareMeSqMin) *
                      (raw_me_sq ? SafeSigmoid(raw_me_sq[h]) : 0.5f);
  const float lam_par = raw_lam_par ? SafeSoftplus(raw_lam_par[h]) : 0.0f;
  float sn_rot = 0.0f, c_rot = 1.0f;
  sincosf(0.5f * dt_scale * omega_planes[size_t(h) * 32 + p], &sn_rot, &c_rot);
  for (int tok = blockIdx.x * 4 + wid; tok < N_site; tok += gridDim.x * 4) {
    const int64_t i0 = (int64_t(tok) * kH + h) * 64 + p * 2;
    const float xin0 = x_in[i0], xin1 = x_in[i0 + 1];
    const float x1_0 = c_rot * xin0 - sn_rot * xin1;
    const float x1_1 = sn_rot * xin0 + c_rot * xin1;
    const float df0 = drive[i0], df1 = drive[i0 + 1];
    const float x1_2 = WarpSum(x1_0 * x1_0 + x1_1 * x1_1);
    float f0 = df0, f1 = df1;
    if (use_anc) {
      const float x0_0 = x0_anc[i0], x0_1 = x0_anc[i0 + 1];
      const float x0_2 = WarpSum(x0_0 * x0_0 + x0_1 * x0_1);
      const float tau = WarpSum(x1_0 * x0_0 + x1_1 * x0_1);
      const float A_anc = 1.0f - 2.0f * c * tau + c * x0_2;
      const float B_anc = 1.0f - c * x1_2;
      const float inv_D_anc = 1.0f / (1.0f - 2.0f * c * tau + (c * c) * x1_2 * x0_2);
      f0 = df0 + lam * ((-A_anc * x1_0 + B_anc * x0_0) * inv_D_anc);
      f1 = df1 + lam * ((-A_anc * x1_1 + B_anc * x0_1) * inv_D_anc);
    }
    const float f2 = WarpSum(f0 * f0 + f1 * f1);
    const float alpha = WarpSum(f0 * x1_0 + f1 * x1_1);
    const float beta = WarpSum(-f1 * x1_0 + f0 * x1_1);
    const GyroState gst = MakeGyro(f2, alpha, beta, omega_g, dt_scale);
    float xg0 = 0.0f, xg1 = 0.0f;
    ApplyGyroPair(gst, x1_0, x1_1, f0, f1, xg0, xg1);
    const float f_norm = sqrtf(f2 + 1e-12f);
    const float v_scale = ((kMobiusVmax / sqrt_c) * tanhf((0.5f * sqrt_c * gamma * f_norm) / kMobiusVmax)) / f_norm;
    const float v2 = (v_scale * f2) * v_scale;
    const float vx = v_scale * alpha;
    const float inv_D = 1.0f / (1.0f + 2.0f * c * vx + (c * c) * v2 * x1_2);
    const float a_v = (1.0f + 2.0f * c * vx + c * x1_2) * inv_D;
    const float b_x = (1.0f - c * v2) * inv_D;
    const float x2_mob_0 = a_v * (v_scale * f0) + b_x * xg0;
    const float x2_mob_1 = a_v * (v_scale * f1) + b_x * xg1;
    const float r2_mob = WarpSum(x2_mob_0 * x2_mob_0 + x2_mob_1 * x2_mob_1);
    const float s_llb = expf(4.0f * tanhf((-0.5f * dt_scale * lam_par * (c * r2_mob - me_sq)) / 4.0f));
    const float r2_llb = (s_llb * s_llb) * r2_mob;
    const float z_trap = (c * r2_llb) / 0.90f;
    const float z2 = z_trap * z_trap;
    const float z4 = z2 * z2;
    const float s_total = sqrtf(sqrtf(sqrtf(rsqrtf(1.0f + z4 * z4)))) * s_llb;
    const float x2_0 = s_total * x2_mob_0;
    const float x2_1 = s_total * x2_mob_1;
    x_out[i0]     = c_rot * x2_0 - sn_rot * x2_1;
    x_out[i0 + 1] = sn_rot * x2_0 + c_rot * x2_1;
  }
}

__global__ void k_poincare_log0_fwd_d64(
    const float* __restrict__ x_in, const float* __restrict__ raw_curv,
    float* __restrict__ y_out, int N_site) {
  const int p = threadIdx.x;
  const int wid = threadIdx.y;
  const int h = blockIdx.y;
  const float c = kPoincareCMin + (kPoincareCMax - kPoincareCMin) * SafeSigmoid(raw_curv[h]);
  for (int tok = blockIdx.x * 4 + wid; tok < N_site; tok += gridDim.x * 4) {
    const int64_t i0 = (int64_t(tok) * kH + h) * 64 + p * 2;
    const float x0 = x_in[i0], x1 = x_in[i0 + 1];
    const float r2 = WarpSum(x0 * x0 + x1 * x1);
    const float u2 = c * r2;
    const float u = sqrtf(u2);
    float phi = 1.0f;
    if (u < 0.05f) {
      phi = 1.0f + u2 * ((1.0f / 3.0f) + u2 * ((1.0f / 5.0f) + u2 * (1.0f / 7.0f)));
    } else {
      const double ud = double(fminf(u, 0.995f));
      phi = float(0.5 * log((1.0 + ud) / (1.0 - ud)) / ud);
    }
    y_out[i0] = phi * x0;
    y_out[i0 + 1] = phi * x1;
  }
}
)";

  // Chunk 7: Causal 1D Attention + KV-Cache Append + Exact SU(2) POVM Born-Lowdin Kernels (Zero Spill!)
  os << R"(
struct Cpx2 { float r, i; };
struct Herm2 { float a, b, cr, ci; };
__device__ __forceinline__ Cpx2 CpxMul(Cpx2 x, Cpx2 y) { return {x.r * y.r - x.i * y.i, x.r * y.i + x.i * y.r}; }
__device__ __forceinline__ Cpx2 CpxMulConjA(Cpx2 x, Cpx2 y) { return {x.r * y.r + x.i * y.i, x.r * y.i - x.i * y.r}; }

__device__ __forceinline__ void RotPair(float& x0, float& x1, int pos, float freq) {
  float s, c;
  sincosf(float(pos) * freq, &s, &c);
  const float r0 = c * x0 - s * x1;
  const float r1 = s * x0 + c * x1;
  x0 = r0; x1 = r1;
}

__device__ __forceinline__ Herm2 InvSqrtHerm2(const Herm2& Z) {
  const double za = double(Z.a), zb = double(Z.b), zcr = double(Z.cr), zci = double(Z.ci);
  const double d = sqrt(fmax(za * zb - (zcr * zcr + zci * zci), 1e-24));
  const double s = sqrt(fmax(za + zb + 2.0 * d, 1e-24));
  const double inv_ds = 1.0 / (d * s);
  return {float((zb + d) * inv_ds), float((za + d) * inv_ds), float(-zcr * inv_ds), float(-zci * inv_ds)};
}

struct Su2State {
  float log_K1, log_K2, h0, hz, rn, h_perp, ux, uy, shr_0;
  float log_W11, log_W22, m_tight;
};

__device__ __forceinline__ Su2State EvalSu2State(
    float dt, float Kt1, float Kt2, float u11, float u22, float u12, float u21,
    float lam_min1, float lam_min2, float beta1, float beta2, float g_xy,
    float kappa_x, float kappa_y) {
  Su2State st;
  const float sKt1 = fmaxf(Kt1, 1e-30f), sKt2 = fmaxf(Kt2, 1e-30f);
  const float ik1 = rsqrtf(sKt1), ik2 = rsqrtf(sKt2);
  const float s11 = u11 * ik1, s22 = u22 * ik2, c12 = u12 * ik2, c21 = u21 * ik1;
  st.log_K1 = -lam_min1 * dt + logf(sKt1);
  st.log_K2 = -lam_min2 * dt + logf(sKt2);
  const float l11 = beta1 * s11, l22 = beta2 * s22;
  float hx = g_xy * kappa_x * (c12 + c21);
  float hy = g_xy * kappa_y * (c12 - c21);
  st.h0 = 0.5f * (l11 + l22);
  st.hz = 0.5f * (l11 - l22);
  const float mhp = fmaxf(fabsf(hx), fabsf(hy));
  if (mhp > 1e-30f) {
    const float nx = hx / mhp, ny = hy / mhp;
    const float nn = sqrtf(nx * nx + ny * ny);
    st.h_perp = mhp * nn;
    const float inn = 1.0f / nn;
    st.ux = nx * inn; st.uy = ny * inn;
  } else {
    st.h_perp = 0.0f; st.ux = 0.0f; st.uy = 0.0f;
  }
  const float ahz0 = fabsf(st.hz);
  const float mh = fmaxf(ahz0, st.h_perp);
  st.rn = (mh > 0.0f) ? (mh * sqrtf((ahz0 / mh) * (ahz0 / mh) + (st.h_perp / mh) * (st.h_perp / mh))) : 0.0f;
  if (st.rn > 3.0f) {
    const float r_cap = 3.0f + tanhf(st.rn - 3.0f);
    const float alpha = r_cap / st.rn;
    st.hz *= alpha; st.h_perp *= alpha; st.rn = r_cap;
  }
  const float ahz = fabsf(st.hz);
  const float em2r = expf(-2.0f * st.rn);
  const float ch0 = 0.5f * (1.0f + em2r);
  if (st.rn < 0.05f) {
    const float r2 = st.rn * st.rn;
    st.shr_0 = expf(-st.rn) * (1.0f + r2 * ((1.0f / 6.0f) + r2 * (1.0f / 120.0f)));
  } else {
    st.shr_0 = 0.5f * (1.0f - em2r) / st.rn;
  }
  float lE11, lE22;
  if (st.rn < 1e-5f) {
    lE11 = logf(fmaxf(ch0 + st.hz * st.shr_0, 1e-30f));
    lE22 = logf(fmaxf(ch0 - st.hz * st.shr_0, 1e-30f));
  } else {
    const float rpa = st.rn + ahz;
    const float cp = 0.5f * (rpa / st.rn);
    const float cm = 0.5f * (st.h_perp / st.rn) * (st.h_perp / rpa);
    const float lbig = logf(cp + cm * em2r);
    const float lt2 = logf(cp) - 2.0f * st.rn;
    float lsm = lt2;
    if (cm > 0.0f) {
      const float lt1 = logf(cm);
      const float lm = fmaxf(lt1, lt2);
      lsm = lm + log1pf(expf(-fabsf(lt1 - lt2)));
    }
    lE11 = (st.hz >= 0.0f) ? lbig : lsm;
    lE22 = (st.hz >= 0.0f) ? lsm : lbig;
  }
  const float base = st.h0 + st.rn;
  st.log_W11 = st.log_K1 + base + lE11;
  st.log_W22 = st.log_K2 + base + lE22;
  st.m_tight = fmaxf(st.log_W11, st.log_W22);
  return st;
}

__device__ __forceinline__ Herm2 EvalSu2W(const Su2State& st, float m_i) {
  Herm2 W;
  W.a = expf(st.log_W11 - m_i);
  W.b = expf(st.log_W22 - m_i);
  if (st.h_perp > 0.0f) {
    const float lm = 0.5f * (st.log_K1 + st.log_K2) + st.h0 + st.rn - m_i +
                     logf(fmaxf(st.shr_0, 1e-30f)) + logf(st.h_perp);
    const float mag = expf(lm);
    W.cr = mag * st.ux;
    W.ci = -mag * st.uy;
  } else {
    W.cr = 0.0f; W.ci = 0.0f;
  }
  return W;
}

// Append M_new sites of K_norm (rotated at pos0 + m) and V into KV cache [B, max_M, H_kv, 64]
__global__ void k_kv_append_rotate(
    const float* __restrict__ k_norm, const float* __restrict__ v_in,
    const float* __restrict__ freqs_h32,
    float* __restrict__ k_cache, float* __restrict__ v_cache,
    int B, int M_new, int pos0, int max_M, const int* __restrict__ d_pos_ptr) {
  const int lane = threadIdx.x & 31;
  const int hkv = blockIdx.y;
  const int bm = blockIdx.x;
  const int b = bm / M_new;
  const int m_loc = bm - b * M_new;
  const int pos = (d_pos_ptr ? *d_pos_ptr : pos0) + m_loc;
  if (b >= B || hkv >= kHkv || pos >= max_M) return;
  const int freq_h = (kHkv == kH) ? hkv : (2 * hkv);
  const float freq = freqs_h32[freq_h * 32 + lane];
  const size_t src_off = ((size_t(b) * M_new + m_loc) * kHkv + hkv) * 64 + lane * 2;
  const size_t dst_off = ((size_t(b) * max_M + pos) * kHkv + hkv) * 64 + lane * 2;
  float k0 = k_norm[src_off], k1 = k_norm[src_off + 1];
  if (freq != 0.0f) RotPair(k0, k1, pos, freq);
  k_cache[dst_off]     = k0;
  k_cache[dst_off + 1] = k1;
  v_cache[dst_off]     = v_in[src_off];
  v_cache[dst_off + 1] = v_in[src_off + 1];
}

// Mode 0 (RoPE) & Mode 1 (SO(63) Damped) Causal Attention over KV Cache (1 warp/query-head)
__global__ __launch_bounds__(128, 4) void k_attn_rope_so63_kv(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_cache, const float* __restrict__ v_cache,
    const float* __restrict__ raw_beta, const float* __restrict__ raw_gamma_0,
    const float* __restrict__ freqs_h32, float* __restrict__ out,
    int B, int M_q, int pos0, int max_M, const int* __restrict__ d_pos_ptr) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int q_idx = blockIdx.x * 4 + wid;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  if (q_idx >= M_q || h >= kH || b >= B) return;
  const int pos = (d_pos_ptr ? *d_pos_ptr : pos0) + q_idx;
  const float freq = freqs_h32[h * 32 + lane];
  const size_t qoff = ((size_t(b) * M_q + q_idx) * kH + h) * 64 + lane * 2;
  float q0 = q_norm[qoff], q1 = q_norm[qoff + 1];
  if (freq != 0.0f) RotPair(q0, q1, pos, freq);
  const float scale = 1.0f / 8.0f;  // rsqrt(64)
  const float beta_h = raw_beta ? (8.0f * SafeSoftplusAttn(raw_beta[h])) : 8.0f;
  const float gam0_h = raw_gamma_0 ? SafeSoftplusAttn(raw_gamma_0[h]) : 0.0f;
  float m_cur = -1e30f, l_cur = 0.0f, o0 = 0.0f, o1 = 0.0f;
  for (int j = 0; j <= pos; ++j) {
    const size_t kv_off = ((size_t(b) * max_M + j) * kHkv + h) * 64 + lane * 2;
    const float k0 = k_cache[kv_off], k1 = k_cache[kv_off + 1];
    const float dot = WarpSum(q0 * k0 + q1 * k1);
    float logit = (kAttnKind == 0) ? (scale * dot) : (-gam0_h * float(pos - j) + beta_h * dot);
    const float m_new = fmaxf(m_cur, logit);
    const float alpha = (j == 0) ? 0.0f : expf(m_cur - m_new);
    const float w = expf(logit - m_new);
    l_cur = l_cur * alpha + w;
    o0 = fmaf(w, v_cache[kv_off],     o0 * alpha);
    o1 = fmaf(w, v_cache[kv_off + 1], o1 * alpha);
    m_cur = m_new;
  }
  const float inv_l = 1.0f / l_cur;
  out[qoff]     = o0 * inv_l;
  out[qoff + 1] = o1 * inv_l;
}

// Mode 2 (Loxo-Rel + SU(2) POVM), Mode 3 (Chiral GQA), Mode 4 (Naive GQA) over KV Cache
__global__ __launch_bounds__(128, 4) void k_attn_loxo_su2_kv(
    const float* __restrict__ q_norm,
    const float* __restrict__ k_cache, const float* __restrict__ v_cache,
    const float* __restrict__ raw_beta, const float* __restrict__ raw_gamma_0,
    const float* __restrict__ raw_alpha_g, const float* __restrict__ raw_plane_decay,
    const float* __restrict__ su2_kappa_xy, const float* __restrict__ freqs_h32,
    float* __restrict__ out, int B, int M_q, int pos0, int max_M,
    const int* __restrict__ d_pos_ptr) {
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int q_idx = blockIdx.x * 4 + wid;
  const int d = blockIdx.y;
  const int b = blockIdx.z;
  const int n_doublets = kH >> 1;
  if (q_idx >= M_q || d >= n_doublets || b >= B) return;
  const int pos = (d_pos_ptr ? *d_pos_ptr : pos0) + q_idx;
  const int h1 = 2 * d, h2 = 2 * d + 1;
  constexpr bool is_gqa = (kAttnKind == 3 || kAttnKind == 4);
  constexpr bool is_chiral = (kAttnKind == 3);
  const float om1 = freqs_h32[h1 * 32 + lane];
  const float om2 = is_gqa ? om1 : freqs_h32[h2 * 32 + lane];
  const float beta1 = raw_beta ? (8.0f * SafeSoftplusAttn(raw_beta[h1])) : 8.0f;
  const float beta2 = raw_beta ? (8.0f * SafeSoftplusAttn(raw_beta[h2])) : 8.0f;
  const float g_xy = 0.5f * sqrtf(fmaxf(beta1 * beta2, 0.0f));
  const float kx = su2_kappa_xy ? su2_kappa_xy[h1] : 0.0f;
  const float ky = su2_kappa_xy ? su2_kappa_xy[h2] : 0.0f;
  const int kv1 = is_gqa ? d : h1;
  const int kv2 = is_gqa ? d : h2;
  const float g0_1 = raw_gamma_0 ? SafeSoftplusAttn(raw_gamma_0[kv1]) : 0.0f;
  const float g0_2 = is_gqa ? g0_1 : (raw_gamma_0 ? SafeSoftplusAttn(raw_gamma_0[kv2]) : 0.0f);
  const float ag_1 = raw_alpha_g ? SafeSoftplusAttn(raw_alpha_g[kv1]) : 0.0f;
  const float ag_2 = is_gqa ? ag_1 : (raw_alpha_g ? SafeSoftplusAttn(raw_alpha_g[kv2]) : 0.0f);
  const float dl_1 = raw_plane_decay ? SafeSoftplusAttn(raw_plane_decay[kv1 * 32 + lane]) : 0.0f;
  const float dl_2 = is_gqa ? dl_1 : (raw_plane_decay ? SafeSoftplusAttn(raw_plane_decay[kv2 * 32 + lane]) : 0.0f);
  const float lam1 = g0_1 + 2.0f * ag_1 * om1 + dl_1;
  const float lam2 = g0_2 + 2.0f * ag_2 * om2 + dl_2;
  const float lam_min1 = WarpMin(lam1);
  const float lam_min2 = is_gqa ? lam_min1 : WarpMin(lam2);
  const float dlam1 = lam1 - lam_min1;
  const float dlam2 = is_gqa ? dlam1 : (lam2 - lam_min2);
  const float eps_plane = kLoxoEpsSq / 32.0f;

  const size_t qoff1 = ((size_t(b) * M_q + q_idx) * kH + h1) * 64 + lane * 2;
  const size_t qoff2 = ((size_t(b) * M_q + q_idx) * kH + h2) * 64 + lane * 2;
  float q1_0 = q_norm[qoff1], q1_1 = q_norm[qoff1 + 1];
  float q2_0 = q_norm[qoff2], q2_1 = q_norm[qoff2 + 1];
  if (om1 != 0.0f) RotPair(q1_0, q1_1, pos, om1);
  if (om2 != 0.0f) RotPair(q2_0, q2_1, pos, om2);

  float m_cur = -1e30f;
  Herm2 Z{0.0f, 0.0f, 0.0f, 0.0f};
  Cpx2 P11_v1{0,0}, P11_v2{0,0}, P22_v1{0,0}, P22_v2{0,0};
  Cpx2 Pr_v1{0,0},  Pr_v2{0,0},  Pi_v1{0,0},  Pi_v2{0,0};

  for (int j = 0; j <= pos; ++j) {
    const size_t koff1 = ((size_t(b) * max_M + j) * kHkv + kv1) * 64 + lane * 2;
    const float k1_0 = k_cache[koff1], k1_1 = k_cache[koff1 + 1];
    const float v1_0 = v_cache[koff1], v1_1 = v_cache[koff1 + 1];
    float k2_0, k2_1, v2_0, v2_1;
    if constexpr (is_gqa) {
      k2_0 = is_chiral ? -k1_1 : k1_0;
      k2_1 = is_chiral ?  k1_0 : k1_1;
      v2_0 = is_chiral ? -v1_1 : v1_0;
      v2_1 = is_chiral ?  v1_0 : v1_1;
    } else {
      const size_t koff2 = ((size_t(b) * max_M + j) * kHkv + kv2) * 64 + lane * 2;
      k2_0 = k_cache[koff2]; k2_1 = k_cache[koff2 + 1];
      v2_0 = v_cache[koff2]; v2_1 = v_cache[koff2 + 1];
    }
    const float k1_sq = WarpSum(k1_0 * k1_0 + k1_1 * k1_1);
    const float k2_sq = is_gqa ? k1_sq : WarpSum(k2_0 * k2_0 + k2_1 * k2_1);
    const float inv_dk1 = 1.0f / fmaxf(k1_sq + kLoxoEpsSq, 1e-30f);
    const float inv_dk2 = is_gqa ? inv_dk1 : (1.0f / fmaxf(k2_sq + kLoxoEpsSq, 1e-30f));
    const float dt = float(pos - j);
    const float att1 = expf(-0.5f * dlam1 * dt);
    const float att2 = is_gqa ? att1 : expf(-0.5f * dlam2 * dt);
    const float p1 = (k1_0 * k1_0 + k1_1 * k1_1 + eps_plane) * inv_dk1;
    const float p2 = is_gqa ? p1 : ((k2_0 * k2_0 + k2_1 * k2_1 + eps_plane) * inv_dk2);
    const float Kt1 = WarpSum(p1 * (att1 * att1));
    const float Kt2 = is_gqa ? Kt1 : WarpSum(p2 * (att2 * att2));
    const float u11 = WarpSum(att1 * (q1_0 * k1_0 + q1_1 * k1_1));
    const float u22 = WarpSum(att2 * (q2_0 * k2_0 + q2_1 * k2_1));
    const float u12 = WarpSum(att2 * (q1_0 * k2_0 + q1_1 * k2_1));
    const float u21 = WarpSum(att1 * (q2_0 * k1_0 + q2_1 * k1_1));

    const Su2State st = EvalSu2State(dt, Kt1, Kt2, u11, u22, u12, u21,
                                     lam_min1, lam_min2, beta1, beta2, g_xy, kx, ky);
    if (j == 0) {
      m_cur = st.m_tight;
    } else if (st.m_tight > m_cur) {
      const float sc = expf(m_cur - st.m_tight);
      Z.a *= sc; Z.b *= sc; Z.cr *= sc; Z.ci *= sc;
      P11_v1.r *= sc; P11_v1.i *= sc; P11_v2.r *= sc; P11_v2.i *= sc;
      P22_v1.r *= sc; P22_v1.i *= sc; P22_v2.r *= sc; P22_v2.i *= sc;
      Pr_v1.r  *= sc; Pr_v1.i  *= sc; Pr_v2.r  *= sc; Pr_v2.i  *= sc;
      Pi_v1.r  *= sc; Pi_v1.i  *= sc; Pi_v2.r  *= sc; Pi_v2.i  *= sc;
      m_cur = st.m_tight;
    }
    const Herm2 W = EvalSu2W(st, m_cur);
    Z.a += W.a; Z.b += W.b; Z.cr += W.cr; Z.ci += W.ci;
    P11_v1.r = fmaf(W.a,  v1_0, P11_v1.r); P11_v1.i = fmaf(W.a,  v1_1, P11_v1.i);
    P11_v2.r = fmaf(W.a,  v2_0, P11_v2.r); P11_v2.i = fmaf(W.a,  v2_1, P11_v2.i);
    P22_v1.r = fmaf(W.b,  v1_0, P22_v1.r); P22_v1.i = fmaf(W.b,  v1_1, P22_v1.i);
    P22_v2.r = fmaf(W.b,  v2_0, P22_v2.r); P22_v2.i = fmaf(W.b,  v2_1, P22_v2.i);
    Pr_v1.r  = fmaf(W.cr, v1_0, Pr_v1.r);  Pr_v1.i  = fmaf(W.cr, v1_1, Pr_v1.i);
    Pr_v2.r  = fmaf(W.cr, v2_0, Pr_v2.r);  Pr_v2.i  = fmaf(W.cr, v2_1, Pr_v2.i);
    Pi_v1.r  = fmaf(W.ci, v1_0, Pi_v1.r);  Pi_v1.i  = fmaf(W.ci, v1_1, Pi_v1.i);
    Pi_v2.r  = fmaf(W.ci, v2_0, Pi_v2.r);  Pi_v2.i  = fmaf(W.ci, v2_1, Pi_v2.i);
  }

  const Herm2 S = InvSqrtHerm2(Z);
  const Cpx2 s12{S.cr, S.ci};
  const Cpx2 U12_v1{Pr_v1.r - Pi_v1.i, Pr_v1.i + Pi_v1.r};
  const Cpx2 U21_v1{Pr_v1.r + Pi_v1.i, Pr_v1.i - Pi_v1.r};
  const Cpx2 U12_v2{Pr_v2.r - Pi_v2.i, Pr_v2.i + Pi_v2.r};
  const Cpx2 U21_v2{Pr_v2.r + Pi_v2.i, Pr_v2.i - Pi_v2.r};
  const Cpx2 t1a = CpxMul(s12, P11_v2), t1b = CpxMulConjA(s12, U12_v1);
  const Cpx2 Y1{S.a * P11_v1.r + t1a.r + t1b.r + S.b * U12_v2.r,
                S.a * P11_v1.i + t1a.i + t1b.i + S.b * U12_v2.i};
  const Cpx2 t2a = CpxMul(s12, U21_v2), t2b = CpxMulConjA(s12, P22_v1);
  const Cpx2 Y2{S.a * U21_v1.r + t2a.r + t2b.r + S.b * P22_v2.r,
                S.a * U21_v1.i + t2a.i + t2b.i + S.b * P22_v2.i};
  const Cpx2 s12_Y2 = CpxMul(s12, Y2), s21_Y1 = CpxMulConjA(s12, Y1);
  out[qoff1]     = S.a * Y1.r + s12_Y2.r;
  out[qoff1 + 1] = S.a * Y1.i + s12_Y2.i;
  out[qoff2]     = s21_Y1.r + S.b * Y2.r;
  out[qoff2 + 1] = s21_Y1.i + S.b * Y2.i;
}
)";

  // Chunk 8: Host WeightBank Loader (`LLGLAB01` v2)
  os << R"(
struct HostBlockWeights {
  HostLinearMatrix W_q, W_k, W_v, W_o, W_g, W_1, W_2, W_lin;
  std::vector<float> q_norm_w, k_norm_w;
  std::vector<float> raw_beta, raw_gamma_0, raw_alpha_g, raw_plane_decay, su2_kappa_xy;
  std::vector<float> raw_beta_ch;
  std::vector<float> pre_att_rms, post_att_rms, pre_ffn_rms, post_ffn_rms;
  std::vector<float> omega_att, omega_ffn, omega_gyro_att, omega_gyro_ffn;
};

struct HostSlotWeights {
  std::vector<float> ls_att, ls_ffn, alpha_skip;
  std::vector<float> raw_gamma_att, raw_gamma_ffn, raw_lambda_anc;
};

struct WeightBank {
  LlgConfigPod cfg{};
  std::vector<float> E_in, conv_w, conv_b, s_bos, W_intra, final_rms;
  std::vector<float> poincare_curv, poincare_me_sq, poincare_lam_par;
  std::vector<float> cyc_U_all;  // [H, 64, 64] transposed per-head
  std::vector<float> freqs_h32;  // [H, 32]
  HostLinearMatrix W_in, W_unpatch, W_lm;
  std::vector<HostBlockWeights> blocks;
  std::vector<HostSlotWeights> slots;
  size_t device_weight_bytes = 0u;
  bool loaded = false;

  bool LoadLlgLab(const char* path, char* err_buf = nullptr, size_t err_cap = 0u) noexcept {
    auto fail = [&](const char* msg) noexcept -> bool {
      if (err_buf && err_cap > 0u) {
        std::snprintf(err_buf, err_cap, "%s", msg);
      }
      return false;
    };
    if (!path || !*path) return fail("empty checkpoint path");
    FILE* f = std::fopen(path, "rb");
    if (!f) return fail("cannot open LLGLAB01 checkpoint");
    char magic[8] = {};
    uint32_t ver = 0u, cfg_sz = 0u;
    if (std::fread(magic, 1u, 8u, f) != 8u || std::memcmp(magic, "LLGLAB01", 8u) != 0) {
      std::fclose(f); return fail("invalid LLGLAB01 magic");
    }
    if (std::fread(&ver, 4u, 1u, f) != 1u || ver != 2u ||
        std::fread(&cfg_sz, 4u, 1u, f) != 1u || cfg_sz != sizeof(LlgConfigPod)) {
      std::fclose(f); return fail("LLGLAB01 version or config size mismatch");
    }
    if (std::fread(&cfg, sizeof(cfg), 1u, f) != 1u) {
      std::fclose(f); return fail("truncated config");
    }
    if (cfg.d_model != kD || cfg.n_heads != kH || cfg.d_head != kDh || cfg.d_ff != kDff ||
        cfg.d_byte != kDbyte || cfg.stride != kStride || cfg.conv_k != kConvK ||
        cfg.manifold != kManifoldKind || cfg.attn != kAttnKind ||
        cfg.local_field != kLocalFieldKind || cfg.splitting != kSplittingKind ||
        cfg.n_pre != kNPre || cfg.n_core != kNCore || cfg.n_loops != kNLoops || cfg.n_coda != kNCoda) {
      std::fclose(f); return fail("checkpoint geometry does not match compiled PTX header");
    }
    uint64_t n_params = 0u, tot_numel = 0u;
    if (std::fread(&n_params, 8u, 1u, f) != 1u || std::fread(&tot_numel, 8u, 1u, f) != 1u) {
      std::fclose(f); return fail("truncated param count");
    }
    std::unordered_map<std::string, std::vector<float>> raw;
    raw.reserve(size_t(n_params) * 2u);
    for (uint64_t i = 0; i < n_params; ++i) {
      uint32_t nlen = 0u;
      if (std::fread(&nlen, 4u, 1u, f) != 1u || nlen == 0u || nlen > 256u) {
        std::fclose(f); return fail("corrupt tensor name length");
      }
      std::string nm(nlen, '\0');
      if (std::fread(&nm[0], 1u, nlen, f) != nlen) { std::fclose(f); return fail("truncated name"); }
      int32_t r = 0, c = 0;
      uint64_t ne = 0u;
      if (std::fread(&r, 4u, 1u, f) != 1u || std::fread(&c, 4u, 1u, f) != 1u ||
          std::fread(&ne, 8u, 1u, f) != 1u) {
        std::fclose(f); return fail("truncated tensor shape");
      }
      std::vector<float> buf(static_cast<size_t>(ne));
      if (ne > 0u && std::fread(buf.data(), sizeof(float), size_t(ne), f) != size_t(ne)) {
        std::fclose(f); return fail("truncated tensor payload");
      }
      raw[std::move(nm)] = std::move(buf);
    }
    std::fclose(f);

    auto get = [&](const std::string& nm) -> const std::vector<float>* {
      auto it = raw.find(nm);
      return (it == raw.end()) ? nullptr : &it->second;
    };
    auto need = [&](const std::string& nm, std::vector<float>& dst) -> bool {
      const auto* p = get(nm);
      if (!p) return false;
      dst = *p;
      return true;
    };
    auto pack = [&](const std::string& nm, HostLinearMatrix& dst, int K_in, int N_out) -> bool {
      const auto* p = get(nm);
      if (!p || p->size() != size_t(K_in) * size_t(N_out)) return false;
      dst.PackFromKN(p->data(), K_in, N_out);
      return true;
    };

    if (!need("uv.E_in", E_in) || !need("uv.conv_w", conv_w) || !need("uv.conv_b", conv_b) ||
        !pack("uv.W_in", W_in, kPdim, kD) || !need("uv.s_bos", s_bos) ||
        !pack("uv.W_unpatch", W_unpatch, kD, kPdim) || !need("uv.W_intra", W_intra) ||
        !pack("uv.W_lm", W_lm, kDbyte, kVocab)) {
      return fail("missing UV tensor in LLGLAB01");
    }
    if constexpr (kManifoldKind == 0) {
      if (!need("final_rms", final_rms)) return fail("missing final_rms");
    }
    if constexpr (kManifoldKind == 3) {
      if (!need("poincare.raw_curv", poincare_curv) ||
          !need("poincare.raw_me_sq", poincare_me_sq) ||
          !need("poincare.raw_lam_par", poincare_lam_par)) return fail("missing poincare params");
    }
    if constexpr (kManifoldKind != 0 && kUseProcrustes) {
      cyc_U_all.assign(size_t(kH) * 4096u, 0.0f);
      for (int h = 0; h < kH; ++h) {
        const auto* u = get("cyc.U_h" + std::to_string(h));
        if (!u || u->size() != 4096u) return fail("missing cyc.U_h");
        for (int i = 0; i < 64; ++i)
          for (int o = 0; o < 64; ++o)
            cyc_U_all[size_t(h) * 4096u + size_t(o) * 64u + size_t(i)] = (*u)[size_t(i) * 64u + size_t(o)];
      }
    }
    blocks.resize(kNUnique);
    for (int b = 0; b < kNUnique; ++b) {
      const std::string p = "blk" + std::to_string(b) + ".";
      auto& bk = blocks[b];
      if (!pack(p + "W_q", bk.W_q, kD, kD) || !pack(p + "W_k", bk.W_k, kD, kDkv) ||
          !pack(p + "W_v", bk.W_v, kD, kDkv) || !pack(p + "W_o", bk.W_o, kD, kD) ||
          !pack(p + "W_g", bk.W_g, kD, kDff) || !pack(p + "W_1", bk.W_1, kD, kDff) ||
          !pack(p + "W_2", bk.W_2, kDff, kD)) return fail("missing block linear weight");
      if constexpr (kLocalFieldKind == 2) {
        if (!pack(p + "W_lin", bk.W_lin, kD, kD)) return fail("missing W_lin");
      }
      if constexpr (kLocalFieldKind == 1) {
        if (!need(p + "raw_beta_ch", bk.raw_beta_ch)) return fail("missing raw_beta_ch");
      }
      if constexpr (kAttnKind == 0) {
        if (!need(p + "q_norm_w", bk.q_norm_w) || !need(p + "k_norm_w", bk.k_norm_w)) return fail("missing qk norm");
      } else {
        if (!need(p + "raw_beta", bk.raw_beta) || !need(p + "raw_gamma_0", bk.raw_gamma_0)) return fail("missing beta/gamma0");
        if constexpr (kAttnKind >= 2) {
          if (!need(p + "raw_alpha_g", bk.raw_alpha_g) || !need(p + "raw_plane_decay", bk.raw_plane_decay) ||
              !need(p + "su2_kappa_xy", bk.su2_kappa_xy)) return fail("missing su2 loxo params");
        }
      }
      if constexpr (kManifoldKind == 0) {
        if (!need(p + "pre_att_rms", bk.pre_att_rms) || !need(p + "post_att_rms", bk.post_att_rms) ||
            !need(p + "pre_ffn_rms", bk.pre_ffn_rms) || !need(p + "post_ffn_rms", bk.post_ffn_rms))
          return fail("missing rms norm");
      } else {
        if (!need(p + "omega_att", bk.omega_att) || !need(p + "omega_ffn", bk.omega_ffn) ||
            !need(p + "omega_gyro_att", bk.omega_gyro_att) || !need(p + "omega_gyro_ffn", bk.omega_gyro_ffn))
          return fail("missing omega/gyro params");
      }
    }
    slots.resize(kNSlots);
    for (int st = 0; st < kNSlots; ++st) {
      const std::string p = "stg" + std::to_string(st) + ".";
      auto& sl = slots[st];
      const bool is_core = (st >= kNPre && st < kNPre + kNCore * kNLoops);
      if constexpr (kManifoldKind == 0) {
        if (!need(p + "ls_att", sl.ls_att) || !need(p + "ls_ffn", sl.ls_ffn) ||
            !need(p + "alpha_skip", sl.alpha_skip)) return fail("missing E0 stage scalars");
      } else {
        if (!need(p + "raw_gamma_att", sl.raw_gamma_att) || !need(p + "raw_gamma_ffn", sl.raw_gamma_ffn))
          return fail("missing gamma scalars");
        if (is_core && !need(p + "raw_lambda_anc", sl.raw_lambda_anc)) return fail("missing raw_lambda_anc");
      }
    }
    // Build exact constant freqs_h32[H, 32]
    freqs_h32.assign(size_t(kH) * 32u, 0.0f);
    if constexpr (kAttnKind == 0) {
      for (int h = 0; h < kH; ++h)
        for (int r = 0; r < 32; ++r)
          freqs_h32[size_t(h) * 32u + r] = std::pow(kRopeTheta, -2.0f * float(r) / float(kDh));
    } else {
      const int n_rot = std::max(0, kH - kNNopeHeads);
      for (int h = 0; h < n_rot; ++h) {
        const float bsc = std::pow(0.25f, float(h / 2));
        for (int r = 0; r < 32; ++r)
          freqs_h32[size_t(h) * 32u + r] = bsc * std::pow(kRopeTheta, -2.0f * float(r) / float(kDh));
      }
    }
    // Tally total device bytes
    device_weight_bytes = (E_in.size() + conv_w.size() + conv_b.size() + s_bos.size() + W_intra.size() +
                           final_rms.size() + poincare_curv.size() + poincare_me_sq.size() +
                           poincare_lam_par.size() + cyc_U_all.size() + freqs_h32.size()) * 4u +
                          W_in.DeviceBytes() + W_unpatch.DeviceBytes() + W_lm.DeviceBytes();
    for (const auto& bk : blocks) {
      device_weight_bytes += bk.W_q.DeviceBytes() + bk.W_k.DeviceBytes() + bk.W_v.DeviceBytes() +
                             bk.W_o.DeviceBytes() + bk.W_g.DeviceBytes() + bk.W_1.DeviceBytes() +
                             bk.W_2.DeviceBytes() + bk.W_lin.DeviceBytes() +
                             (bk.q_norm_w.size() + bk.k_norm_w.size() + bk.raw_beta.size() +
                              bk.raw_gamma_0.size() + bk.raw_alpha_g.size() + bk.raw_plane_decay.size() +
                              bk.su2_kappa_xy.size() + bk.raw_beta_ch.size() + bk.pre_att_rms.size() +
                              bk.post_att_rms.size() + bk.pre_ffn_rms.size() + bk.post_ffn_rms.size() +
                              bk.omega_att.size() + bk.omega_ffn.size() + bk.omega_gyro_att.size() +
                              bk.omega_gyro_ffn.size()) * 4u;
    }
    for (const auto& sl : slots) {
      device_weight_bytes += (sl.ls_att.size() + sl.ls_ffn.size() + sl.alpha_skip.size() +
                              sl.raw_gamma_att.size() + sl.raw_gamma_ffn.size() + sl.raw_lambda_anc.size()) * 4u;
    }
    loaded = true;
    return true;
  }
};
)";

  // Chunk 9: Device Runtime (`LlgRuntime`) with Hot-Reload, Prefill & Streaming KV-Cache Decode
  os << R"(
struct DevBlockPtrs {
  DevLinearView W_q, W_k, W_v, W_o, W_g, W_1, W_2, W_lin;
  const float *q_norm_w = nullptr, *k_norm_w = nullptr;
  const float *raw_beta = nullptr, *raw_gamma_0 = nullptr, *raw_alpha_g = nullptr;
  const float *raw_plane_decay = nullptr, *su2_kappa_xy = nullptr, *raw_beta_ch = nullptr;
  const float *pre_att_rms = nullptr, *post_att_rms = nullptr, *pre_ffn_rms = nullptr, *post_ffn_rms = nullptr;
  const float *omega_att = nullptr, *omega_ffn = nullptr, *omega_gyro_att = nullptr, *omega_gyro_ffn = nullptr;
};

struct DevSlotPtrs {
  const float *ls_att = nullptr, *ls_ffn = nullptr, *alpha_skip = nullptr;
  const float *raw_gamma_att = nullptr, *raw_gamma_ffn = nullptr, *raw_lambda_anc = nullptr;
};

class LlgRuntime {
 public:
  ~LlgRuntime() { Free(); }

  void InvalidateGraph() noexcept {
    if (dec_graph_exec_) { cudaGraphExecDestroy(dec_graph_exec_); dec_graph_exec_ = nullptr; }
    graph_B_ = 0; graph_R_ = 0; graph_anc_pre_ = false;
  }

  void Free() noexcept {
    InvalidateGraph();
    if (own_stream_)    { cudaStreamDestroy(own_stream_); own_stream_ = nullptr; }
    if (d_dec_pos_)     { cudaFree(d_dec_pos_);           d_dec_pos_ = nullptr; }
    if (d_weight_slab_) { cudaFree(d_weight_slab_);       d_weight_slab_ = nullptr; }
    if (d_act_slab_)    { cudaFree(d_act_slab_);          d_act_slab_ = nullptr; }
    if (d_kv_slab_)     { cudaFree(d_kv_slab_);           d_kv_slab_ = nullptr; }
    if (d_tok_buf_)     { cudaFree(d_tok_buf_);           d_tok_buf_ = nullptr; }
    weight_slab_bytes_ = 0u; act_slab_floats_ = 0u; kv_slab_floats_ = 0u; tok_cap_ = 0u;
    ready_ = false;
  }

  void SetAnchorAfterPrelude(bool enable) noexcept {
    if (anchor_after_prelude_ != enable) { anchor_after_prelude_ = enable; InvalidateGraph(); }
  }
  void SetUseCudaGraph(bool enable) noexcept { use_cuda_graph_ = enable; }
  size_t DeviceWeightBytes() const noexcept { return weight_slab_bytes_; }
  int CurCellM() const noexcept { return dec_cell_m_; }
  int CurSlot() const noexcept { return dec_slot_; }

  void Init(const WeightBank& wb, int max_batch, int max_seq_bytes,
            int max_loops = -1, cudaStream_t stream = nullptr) {
    Free();
    max_B_ = std::max(1, max_batch);
    max_M_ = std::max(1, (max_seq_bytes + kStride - 1) / kStride);
    max_loops_ = (max_loops > 0) ? std::max(max_loops, kNLoops) : kNLoops;
    max_n_eff_ = kNPre + kNCore * max_loops_ + kNCoda;

    // 1. Pack all weights into ONE contiguous 256-byte-aligned device slab (L2-hot!)
    BuildWeightLayoutAndUpload(wb, /*alloc=*/true, stream);

    // 2. Allocate KV cache: [max_n_eff, 2 (K/V), max_B, max_M, kHkv, 64]
    kv_stage_floats_ = size_t(max_B_) * size_t(max_M_) * size_t(kDkv);
    kv_slab_floats_ = size_t(max_n_eff_) * 2u * kv_stage_floats_;
    SPINOR_LLG_CUDA_CHECK(cudaMalloc(&d_kv_slab_, kv_slab_floats_ * sizeof(float)));

    // 3. Allocate activation workspace for up to max_B * max_M sites
    const size_t n_site = size_t(max_B_) * size_t(max_M_);
    const size_t n_tok = n_site * size_t(kStride);
    auto a64 = [](size_t x) { return (x + 63u) & ~size_t(63u); };
    size_t off = 0u;
    auto take = [&](size_t n) { size_t r = off; off += a64(n); return r; };
    o_packed_     = take(n_site * kPdim);
    o_s0_         = take(n_site * kD);
    o_ping_       = take(n_site * kD);
    o_pong_       = take(n_site * kD);
    o_anchor_     = take(n_site * kD);
    o_bridged_    = take(n_site * kD);
    o_mid1_       = take(n_site * kD);
    o_mid2_       = take(n_site * kD);
    o_tmp1_       = take(n_site * kD);
    o_tmp2_       = take(n_site * kD);
    o_q_raw_      = take(n_site * kD);
    o_k_raw_      = take(n_site * kDkv);
    o_v_          = take(n_site * kDkv);
    o_q_norm_     = take(n_site * kD);
    o_k_norm_     = take(n_site * kDkv);
    o_attn_out_   = take(n_site * kD);
    o_ff_g_       = take(n_site * kDff);
    o_ff_h_       = take(n_site * kDff);
    o_ff_y_       = take(n_site * kDff);
    o_s_prev_     = take(n_site * kD);
    o_base_slot_  = take(n_site * kPdim);
    o_slot_feat_  = take(n_tok * kDbyte);
    o_logits_     = take(n_tok * kVocab);
    act_slab_floats_ = off;
    SPINOR_LLG_CUDA_CHECK(cudaMalloc(&d_act_slab_, act_slab_floats_ * sizeof(float)));

    tok_cap_ = std::max<size_t>(n_tok, size_t(max_B_) * size_t(kConvK + kStride + 4));
    SPINOR_LLG_CUDA_CHECK(cudaMalloc(&d_tok_buf_, tok_cap_));
    SPINOR_LLG_CUDA_CHECK(cudaMalloc(&d_dec_pos_, sizeof(int)));
    SPINOR_LLG_CUDA_CHECK(cudaStreamCreateWithFlags(&own_stream_, cudaStreamNonBlocking));
    ready_ = true;
    ResetKvCache(1, kNLoops, stream);
  }

  void HotReloadWeights(const WeightBank& wb, cudaStream_t stream = nullptr) {
    if (!ready_) return;
    BuildWeightLayoutAndUpload(wb, /*alloc=*/false, stream);
  }

  void EvalPrefill(const uint8_t* h_tokens, int B, int T, float* h_logits_out,
                   int loops_override = -1, cudaStream_t stream = nullptr) {
    cudaStream_t strm = stream ? stream : own_stream_;
    const int M = T / kStride;
    const int N_site = B * M;
    const int N_tok = B * T;
    const int R_eff = (loops_override > 0) ? loops_override : kNLoops;
    const int n_eff = kNPre + kNCore * R_eff + kNCoda;

    SPINOR_LLG_CUDA_CHECK(cudaMemcpyAsync(d_tok_buf_, h_tokens, size_t(N_tok), cudaMemcpyHostToDevice, strm));

    // 1. UV Front-End
    {
      dim3 blk(std::min(256, kDbyte));
      dim3 grd(std::min(65535, N_tok), (kDbyte + blk.x - 1) / blk.x);
      k_uv_embed_conv_pack_prefill<<<grd, blk, 0, strm>>>(
          d_tok_buf_, d_E_in_, d_conv_w_, d_conv_b_, Act(o_packed_), B, T, M);
    }
    LaunchLinear(strm, Act(o_packed_), d_W_in_, Act(o_tmp1_), N_site, 1.0f, 0.0f);
    ApplyStem(Act(o_tmp1_), Act(o_s0_), N_site, strm);

    // 2. Stages (writes KV cache 0..M-1)
    float* s_top_raw = RunSpine(Act(o_s0_), B, M, /*pos0=*/0, /*d_pos_ptr=*/nullptr, R_eff, n_eff, strm);

    // 3. Final Norm (E0) + ShiftRight + Unpatch + IntraCell + W_lm
    float* s_top = s_top_raw;
    if constexpr (kManifoldKind == 0) {
      k_rms_norm<<<std::min(65535, N_site), 256, 0, strm>>>(s_top_raw, d_final_rms_, Act(o_tmp2_), N_site, kD);
      s_top = Act(o_tmp2_);
    }
    k_shift_right_bos<<<std::min(65535, (N_site * kD + 255) / 256), 256, 0, strm>>>(
        s_top, d_s_bos_, Act(o_s_prev_), B, M);
    const float* unp_in = Act(o_s_prev_);
    if constexpr (kManifoldKind == 3) {
      dim3 blk(32, 4), grd((N_site + 3) / 4, kH);
      k_poincare_log0_fwd_d64<<<grd, blk, 0, strm>>>(Act(o_s_prev_), d_poinc_curv_, Act(o_tmp1_), N_site);
      unp_in = Act(o_tmp1_);
    }
    LaunchLinear(strm, unp_in, d_W_unpatch_, Act(o_base_slot_), N_site, kKappa, 0.0f);
    k_uv_intra_cell_causal<<<std::min(65535, N_site), std::min(256, kDbyte), 0, strm>>>(
        Act(o_base_slot_), d_tok_buf_, d_E_in_, d_W_intra_, Act(o_slot_feat_), N_site);
    LaunchLinear(strm, Act(o_slot_feat_), d_W_lm_, Act(o_logits_), N_tok, 1.0f, 0.0f);

    if (h_logits_out) {
      SPINOR_LLG_CUDA_CHECK(cudaMemcpyAsync(
          h_logits_out, Act(o_logits_), size_t(N_tok) * kVocab * sizeof(float), cudaMemcpyDeviceToHost, strm));
    }
    SPINOR_LLG_CUDA_CHECK(cudaStreamSynchronize(strm));
  }

  // --- Streaming Autoregressive KV-Cache Decode (Exact Bit-for-Bit Parity vs Prefill!) ---
  void ResetKvCache(int B = 1, int loops_override = -1, cudaStream_t stream = nullptr) {
    cudaStream_t strm = stream ? stream : own_stream_;
    dec_B_ = std::max(1, std::min(B, max_B_));
    dec_R_ = (loops_override > 0) ? loops_override : kNLoops;
    dec_neff_ = kNPre + kNCore * dec_R_ + kNCoda;
    dec_cell_m_ = 0;
    dec_slot_ = 0;
    dec_total_committed_ = 0;
    dec_hist_.assign(size_t(dec_B_) * size_t(kConvK - 1 + kStride), 0u);
    dec_cell_toks_.assign(size_t(dec_B_) * size_t(kStride), 0u);
    SPINOR_LLG_CUDA_CHECK(cudaMemsetAsync(d_dec_pos_, 0, sizeof(int), strm));
    // Compute initial base_slot[0] from s_bos
    for (int b = 0; b < dec_B_; ++b) {
      SPINOR_LLG_CUDA_CHECK(cudaMemcpyAsync(
          Act(o_s_prev_) + size_t(b) * kD, d_s_bos_, kD * sizeof(float), cudaMemcpyDeviceToDevice, strm));
    }
    ComputeBaseSlotFromSPrev(dec_B_, strm);
  }

  // Returns exact logits[B, 256] for the NEXT byte at position (dec_cell_m * 4 + dec_slot).
  void EvalCurrentByteLogits(float* h_logits_out, cudaStream_t stream = nullptr) {
    cudaStream_t strm = stream ? stream : own_stream_;
    SPINOR_LLG_CUDA_CHECK(cudaMemcpyAsync(
        d_tok_buf_, dec_cell_toks_.data(), size_t(dec_B_) * kStride, cudaMemcpyHostToDevice, strm));
    k_uv_intra_cell_slot<<<dec_B_, std::min(256, kDbyte), 0, strm>>>(
        Act(o_base_slot_), d_tok_buf_, d_E_in_, d_W_intra_, Act(o_slot_feat_), dec_B_, dec_slot_);
    LaunchLinear(strm, Act(o_slot_feat_), d_W_lm_, Act(o_logits_), dec_B_, 1.0f, 0.0f);
    if (h_logits_out) {
      SPINOR_LLG_CUDA_CHECK(cudaMemcpyAsync(
          h_logits_out, Act(o_logits_), size_t(dec_B_) * kVocab * sizeof(float), cudaMemcpyDeviceToHost, strm));
    }
    SPINOR_LLG_CUDA_CHECK(cudaStreamSynchronize(strm));
  }

  void Sync(cudaStream_t stream = nullptr) {
    SPINOR_LLG_CUDA_CHECK(cudaStreamSynchronize(stream ? stream : own_stream_));
  }

  // Commits byte[0..B-1] at current slot; when a 4-byte cell finishes, advances KV cache by 1 site!
  void CommitByte(const uint8_t* h_bytes_B, cudaStream_t stream = nullptr) {
    const int H_len = kConvK - 1 + kStride;
    for (int b = 0; b < dec_B_; ++b) {
      dec_cell_toks_[size_t(b) * kStride + dec_slot_] = h_bytes_B[b];
      dec_hist_[size_t(b) * H_len + (kConvK - 1) + dec_slot_] = h_bytes_B[b];
    }
    ++dec_slot_;
    ++dec_total_committed_;
    if (dec_slot_ == kStride) {
      AdvanceOneCell(stream);
      // Shift last (kConvK - 1) bytes into history prefix
      for (int b = 0; b < dec_B_; ++b) {
        uint8_t* hr = dec_hist_.data() + size_t(b) * H_len;
        for (int i = 0; i < kConvK - 1; ++i) hr[i] = hr[i + kStride];
      }
      ++dec_cell_m_;
      dec_slot_ = 0;
    }
  }

  // Fast batched 4-byte cell commit (runs 1 single-site spine step + updates base_slot on GPU)
  void AdvanceCellDeviceOnly(const uint8_t* h_cell4_B, cudaStream_t stream = nullptr) {
    const int H_len = kConvK - 1 + kStride;
    for (int b = 0; b < dec_B_; ++b) {
      for (int s = 0; s < kStride; ++s) {
        dec_cell_toks_[size_t(b) * kStride + s] = h_cell4_B[size_t(b) * kStride + s];
        dec_hist_[size_t(b) * H_len + (kConvK - 1) + s] = h_cell4_B[size_t(b) * kStride + s];
      }
    }
    dec_total_committed_ += kStride;
    AdvanceOneCell(stream);
    for (int b = 0; b < dec_B_; ++b) {
      uint8_t* hr = dec_hist_.data() + size_t(b) * H_len;
      for (int i = 0; i < kConvK - 1; ++i) hr[i] = hr[i + kStride];
    }
    ++dec_cell_m_;
    dec_slot_ = 0;
  }

 private:
  float* Act(size_t off) noexcept { return d_act_slab_ + off; }
  float* KvK(int st) noexcept { return d_kv_slab_ + size_t(st) * 2u * kv_stage_floats_; }
  float* KvV(int st) noexcept { return d_kv_slab_ + (size_t(st) * 2u + 1u) * kv_stage_floats_; }

  void MapStage(int st, int R_eff, int& blk_out, int& slot_out) const noexcept {
    if (st < kNPre) { blk_out = st; slot_out = st; return; }
    const int core_tot = kNCore * R_eff;
    if (st < kNPre + core_tot) {
      const int cp = st - kNPre;
      const int cyc = std::min(cp / kNCore, kNLoops - 1);
      const int sub = cp % kNCore;
      blk_out = kNPre + sub;
      slot_out = kNPre + cyc * kNCore + sub;
      return;
    }
    const int coda = st - (kNPre + core_tot);
    blk_out = kNPre + kNCore + coda;
    slot_out = kNPre + kNCore * kNLoops + coda;
  }

  void ApplyStem(const float* d_u0, float* d_s0, int N_site, cudaStream_t stream) {
    if constexpr (kManifoldKind == 0) {
      SPINOR_LLG_CUDA_CHECK(cudaMemcpyAsync(d_s0, d_u0, size_t(N_site) * kD * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    } else if constexpr (kManifoldKind == 1) {
      k_unit_norm_groups<<<std::min(65535, N_site), 256, 0, stream>>>(d_u0, d_s0, N_site, 1, kD, 1.0f);
    } else if constexpr (kManifoldKind == 2) {
      k_unit_norm_groups<<<std::min(65535, N_site * kH), 64, 0, stream>>>(d_u0, d_s0, N_site, kH, kDh, 1.0f);
    } else {
      k_unit_norm_groups<<<std::min(65535, N_site * kH), 64, 0, stream>>>(d_u0, d_s0, N_site, kH, kDh, kPoincareStemScale);
    }
  }

  void ComputeBaseSlotFromSPrev(int B, cudaStream_t stream) {
    const float* unp_in = Act(o_s_prev_);
    if constexpr (kManifoldKind == 3) {
      dim3 blk(32, 4), grd((B + 3) / 4, kH);
      k_poincare_log0_fwd_d64<<<grd, blk, 0, stream>>>(Act(o_s_prev_), d_poinc_curv_, Act(o_tmp1_), B);
      unp_in = Act(o_tmp1_);
    }
    LaunchLinear(stream, unp_in, d_W_unpatch_, Act(o_base_slot_), B, kKappa, 0.0f);
  }

  void AdvanceOneCellBody(cudaStream_t strm) {
    dim3 blk(std::min(256, kDbyte));
    dim3 grd((kDbyte + blk.x - 1) / blk.x, dec_B_);
    k_uv_embed_conv_pack_cell<<<grd, blk, 0, strm>>>(
        d_tok_buf_, d_E_in_, d_conv_w_, d_conv_b_, Act(o_packed_), dec_B_, 0, d_dec_pos_);
    LaunchLinear(strm, Act(o_packed_), d_W_in_, Act(o_tmp1_), dec_B_, 1.0f, 0.0f);
    ApplyStem(Act(o_tmp1_), Act(o_s0_), dec_B_, strm);
    float* s_top_raw = RunSpine(Act(o_s0_), dec_B_, /*M=*/1, /*pos0=*/0, d_dec_pos_, dec_R_, dec_neff_, strm);
    if constexpr (kManifoldKind == 0) {
      k_rms_norm<<<dec_B_, 256, 0, strm>>>(s_top_raw, d_final_rms_, Act(o_s_prev_), dec_B_, kD);
    } else {
      SPINOR_LLG_CUDA_CHECK(cudaMemcpyAsync(
          Act(o_s_prev_), s_top_raw, size_t(dec_B_) * kD * sizeof(float), cudaMemcpyDeviceToDevice, strm));
    }
    ComputeBaseSlotFromSPrev(dec_B_, strm);
    k_inc_dec_pos<<<1, 1, 0, strm>>>(d_dec_pos_);
  }

  void AdvanceOneCell(cudaStream_t stream) {
    cudaStream_t strm = stream ? stream : own_stream_;
    const int H_len = kConvK - 1 + kStride;
    SPINOR_LLG_CUDA_CHECK(cudaMemcpyAsync(
        d_tok_buf_, dec_hist_.data(), size_t(dec_B_) * H_len, cudaMemcpyHostToDevice, strm));
    if (use_cuda_graph_) {
      if (!dec_graph_exec_ || graph_B_ != dec_B_ || graph_R_ != dec_R_ || graph_anc_pre_ != anchor_after_prelude_) {
        InvalidateGraph();
        cudaGraph_t gr = nullptr;
        SPINOR_LLG_CUDA_CHECK(cudaStreamBeginCapture(strm, cudaStreamCaptureModeThreadLocal));
        AdvanceOneCellBody(strm);
        SPINOR_LLG_CUDA_CHECK(cudaStreamEndCapture(strm, &gr));
        SPINOR_LLG_CUDA_CHECK(cudaGraphInstantiate(&dec_graph_exec_, gr, nullptr, nullptr, 0));
        SPINOR_LLG_CUDA_CHECK(cudaGraphDestroy(gr));
        graph_B_ = dec_B_; graph_R_ = dec_R_; graph_anc_pre_ = anchor_after_prelude_;
      }
      SPINOR_LLG_CUDA_CHECK(cudaGraphLaunch(dec_graph_exec_, strm));
    } else {
      AdvanceOneCellBody(strm);
    }
  }
)";
  os << R"(
  void RunAttnSubstep(const float* x_in, float* x_out, int st, int blk, int slot,
                      int B, int M, int pos0, const int* d_pos_ptr, float dt_scale, cudaStream_t stream) {
    const int N_site = B * M;
    const auto& bp = d_blocks_[blk];
    const auto& sp = d_slots_[slot];
    const float* x_qkv = x_in;
    if constexpr (kManifoldKind == 0) {
      k_rms_norm<<<std::min(65535, N_site), 256, 0, stream>>>(x_in, bp.pre_att_rms, Act(o_tmp1_), N_site, kD);
      x_qkv = Act(o_tmp1_);
    } else if constexpr (kManifoldKind == 3) {
      dim3 tb(32, 4), tg((N_site + 3) / 4, kH);
      k_poincare_log0_fwd_d64<<<tg, tb, 0, stream>>>(x_in, d_poinc_curv_, Act(o_tmp1_), N_site);
      x_qkv = Act(o_tmp1_);
    }
    LaunchLinear(stream, x_qkv, bp.W_q, Act(o_q_raw_), N_site, 1.0f, 0.0f);
    LaunchLinear(stream, x_qkv, bp.W_k, Act(o_k_raw_), N_site, 1.0f, 0.0f);
    LaunchLinear(stream, x_qkv, bp.W_v, Act(o_v_),     N_site, 1.0f, 0.0f);

    if constexpr (kAttnKind == 0) {
      k_rms_norm<<<std::min(65535, N_site * kH),   64, 0, stream>>>(Act(o_q_raw_), bp.q_norm_w, Act(o_q_norm_), int64_t(N_site) * kH,   kDh);
      k_rms_norm<<<std::min(65535, N_site * kHkv), 64, 0, stream>>>(Act(o_k_raw_), bp.k_norm_w, Act(o_k_norm_), int64_t(N_site) * kHkv, kDh);
    } else {
      k_unit_norm_groups<<<std::min(65535, N_site * kH),   64, 0, stream>>>(Act(o_q_raw_), Act(o_q_norm_), N_site, kH,   kDh, 1.0f);
      k_unit_norm_groups<<<std::min(65535, N_site * kHkv), 64, 0, stream>>>(Act(o_k_raw_), Act(o_k_norm_), N_site, kHkv, kDh, 1.0f);
    }
    // Append rotated K and V into KV cache
    {
      dim3 grd(N_site, kHkv);
      k_kv_append_rotate<<<grd, 32, 0, stream>>>(
          Act(o_k_norm_), Act(o_v_), d_freqs_h32_, KvK(st), KvV(st), B, M, pos0, max_M_, d_pos_ptr);
    }
    if constexpr (kAttnKind <= 1) {
      dim3 grd((M + 3) / 4, kH, B);
      k_attn_rope_so63_kv<<<grd, 128, 0, stream>>>(
          Act(o_q_norm_), KvK(st), KvV(st), bp.raw_beta, bp.raw_gamma_0, d_freqs_h32_,
          Act(o_attn_out_), B, M, pos0, max_M_, d_pos_ptr);
    } else {
      dim3 grd((M + 3) / 4, kH >> 1, B);
      k_attn_loxo_su2_kv<<<grd, 128, 0, stream>>>(
          Act(o_q_norm_), KvK(st), KvV(st), bp.raw_beta, bp.raw_gamma_0, bp.raw_alpha_g,
          bp.raw_plane_decay, bp.su2_kappa_xy, d_freqs_h32_, Act(o_attn_out_), B, M, pos0, max_M_, d_pos_ptr);
    }
    const float* o_in = Act(o_attn_out_);
    if constexpr (kManifoldKind != 0 && kUseUnitNormAo) {
      k_unit_norm_groups<<<std::min(65535, N_site * kH), 64, 0, stream>>>(
          Act(o_attn_out_), Act(o_tmp1_), N_site, kH, kDh, kAoScale);
      o_in = Act(o_tmp1_);
    }
    LaunchLinear(stream, o_in, bp.W_o, Act(o_tmp2_), N_site, 1.0f, 0.0f);
    ApplyVerticalStep(x_in, Act(o_tmp2_), nullptr, x_out, bp.post_att_rms, sp.ls_att, nullptr,
                      bp.omega_att, bp.omega_gyro_att, sp.raw_gamma_att, nullptr, N_site, dt_scale, false, stream);
  }
)";
  os << R"(
  void RunFfnSubstep(const float* x_in, const float* s_anc, float* x_out, int blk, int slot,
                     int N_site, float dt_scale, bool add_anc, cudaStream_t stream) {
    const auto& bp = d_blocks_[blk];
    const auto& sp = d_slots_[slot];
    const float* x_ff = x_in;
    if constexpr (kManifoldKind == 0) {
      k_rms_norm<<<std::min(65535, N_site), 256, 0, stream>>>(x_in, bp.pre_ffn_rms, Act(o_tmp1_), N_site, kD);
      x_ff = Act(o_tmp1_);
    } else if constexpr (kManifoldKind == 3) {
      dim3 tb(32, 4), tg((N_site + 3) / 4, kH);
      k_poincare_log0_fwd_d64<<<tg, tb, 0, stream>>>(x_in, d_poinc_curv_, Act(o_tmp1_), N_site);
      x_ff = Act(o_tmp1_);
    }
    LaunchLinear(stream, x_ff, bp.W_g, Act(o_ff_g_), N_site, kKappa, 0.0f);
    LaunchLinear(stream, x_ff, bp.W_1, Act(o_ff_h_), N_site, kKappa, 0.0f);
    k_local_act<<<std::min(65535, (N_site * kDff + 255) / 256), 256, 0, stream>>>(
        Act(o_ff_g_), Act(o_ff_h_), bp.raw_beta_ch, Act(o_ff_y_), N_site, kLocalFieldKind);
    LaunchLinear(stream, Act(o_ff_y_), bp.W_2, Act(o_tmp2_), N_site, kFfnW2Alpha, 0.0f);
    if constexpr (kLocalFieldKind == 2) {
      LaunchLinear(stream, x_ff, bp.W_lin, Act(o_tmp2_), N_site, 1.0f, 1.0f);
    }
    const bool e0_skip = (kManifoldKind == 0);
    const bool use_anc = (kManifoldKind == 0) ? true : (add_anc && sp.raw_lambda_anc != nullptr);
    ApplyVerticalStep(x_in, Act(o_tmp2_), use_anc ? s_anc : nullptr, x_out,
                      bp.post_ffn_rms, sp.ls_ffn, e0_skip ? sp.alpha_skip : nullptr,
                      bp.omega_ffn, bp.omega_gyro_ffn, sp.raw_gamma_ffn,
                      use_anc ? sp.raw_lambda_anc : nullptr, N_site, dt_scale, use_anc, stream);
  }

  void ApplyVerticalStep(const float* x_in, const float* drive, const float* s_anc, float* x_out,
                         const float* post_rms, const float* ls, const float* alpha_skip,
                         const float* omega, const float* omega_gyro,
                         const float* raw_gamma, const float* raw_lam,
                         int N_site, float dt_scale, bool add_anc, cudaStream_t stream) {
    if constexpr (kManifoldKind == 0) {
      k_rms_norm<<<std::min(65535, N_site), 256, 0, stream>>>(drive, post_rms, Act(o_tmp1_), N_site, kD);
      k_control_residual<<<std::min(65535, (N_site * kD + 255) / 256), 256, 0, stream>>>(
          x_in, Act(o_tmp1_), s_anc, ls, alpha_skip, x_out, N_site, add_anc);
    } else if constexpr (kManifoldKind == 1) {
      const int thr = ((kD / 2 + 31) / 32) * 32;
      k_larmor_mobius_fwd<<<dim3(std::min(65535, N_site), 1), thr, 0, stream>>>(
          x_in, drive, s_anc, omega, omega_gyro, raw_gamma, raw_lam, x_out, N_site, 1, kD, dt_scale, add_anc);
    } else if constexpr (kManifoldKind == 2) {
      k_larmor_mobius_fwd<<<dim3(std::min(65535, N_site), kH), 32, 0, stream>>>(
          x_in, drive, s_anc, omega, omega_gyro, raw_gamma, raw_lam, x_out, N_site, kH, kDh, dt_scale, add_anc);
    } else {
      dim3 tb(32, 4), tg((N_site + 3) / 4, kH);
      k_poincare_ball_fwd_d64<<<tg, tb, 0, stream>>>(
          x_in, drive, s_anc, omega, omega_gyro, raw_gamma, d_poinc_curv_, raw_lam,
          d_poinc_mesq_, d_poinc_lampar_, x_out, N_site, dt_scale, add_anc);
    }
  }

  float* RunSpine(float* s0, int B, int M, int pos0, const int* d_pos_ptr, int R_eff, int n_eff, cudaStream_t stream) {
    const int N_site = B * M;
    const bool use_pre_anc = anchor_after_prelude_ && (kNPre > 0);
    float* s_anc = s0;
    float* s_top = s0;
    for (int st = 0; st < n_eff; ++st) {
      int blk = 0, slot = 0;
      MapStage(st, R_eff, blk, slot);
      const bool is_core = (st >= kNPre && st < kNPre + kNCore * R_eff);
      const bool is_cyc_entry = (kManifoldKind != 0) && kUseProcrustes && is_core &&
                                (kNCore > 0) && (((st - kNPre) % kNCore) == 0) && (st > kNPre);
      float* s_in = (st == 0) ? s0 : (((st & 1) == 1) ? Act(o_ping_) : Act(o_pong_));
      float* s_out = ((st & 1) == 0) ? Act(o_ping_) : Act(o_pong_);
      float* st_in = s_in;
      if (is_cyc_entry) {
        dim3 grd(N_site, kH);
        k_cyc_bridge_so64<<<grd, 128, 0, stream>>>(s_in, d_cyc_U_, Act(o_bridged_), N_site);
        st_in = Act(o_bridged_);
      }
      if constexpr (kSplittingKind == 1) {
        RunFfnSubstep(st_in, s_anc, Act(o_mid1_), blk, slot, N_site, 0.5f, is_core, stream);
        RunAttnSubstep(Act(o_mid1_), Act(o_mid2_), st, blk, slot, B, M, pos0, d_pos_ptr, 1.0f, stream);
        RunFfnSubstep(Act(o_mid2_), s_anc, s_out, blk, slot, N_site, 0.5f, is_core, stream);
      } else {
        RunAttnSubstep(st_in, Act(o_mid1_), st, blk, slot, B, M, pos0, d_pos_ptr, 1.0f, stream);
        RunFfnSubstep(Act(o_mid1_), s_anc, s_out, blk, slot, N_site, 1.0f, is_core, stream);
      }
      s_top = s_out;
      if (st == kNPre - 1 && use_pre_anc) {
        SPINOR_LLG_CUDA_CHECK(cudaMemcpyAsync(
            Act(o_anchor_), s_out, size_t(N_site) * kD * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        s_anc = Act(o_anchor_);
      }
    }
    return s_top;
  }

  void BuildWeightLayoutAndUpload(const WeightBank& wb, bool alloc, cudaStream_t stream) {
    auto a256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
    std::vector<uint8_t> staging;
    if (!alloc) staging.resize(weight_slab_bytes_, 0u);
    size_t cur = 0u;
    auto push_bytes = [&](const void* src, size_t nbytes, size_t& out_off) {
      out_off = cur;
      if (nbytes > 0u) {
        if (!alloc && src) std::memcpy(staging.data() + cur, src, nbytes);
        cur += a256(nbytes);
      }
    };
    auto layout_pass = [&](bool copy_now) {
      cur = 0u;
      auto pf = [&](const std::vector<float>& v, const float*& dst) {
        size_t o = 0u;
        if (copy_now) push_bytes(v.data(), v.size() * 4u, o);
        else cur += v.empty() ? 0u : a256(v.size() * 4u);
        dst = (copy_now && !v.empty()) ? reinterpret_cast<const float*>(d_weight_slab_ + o) : nullptr;
      };
      auto pl = [&](const HostLinearMatrix& m, DevLinearView& dst) {
        dst.N = m.N; dst.K = m.K; dst.K_pad = m.K_pad; dst.nvfp4_tscale = m.nvfp4_tscale;
        if constexpr (kWeightMode == 0) {
          size_t o = 0u;
          if (copy_now) push_bytes(m.fp32.data(), m.fp32.size() * 4u, o);
          else cur += m.fp32.empty() ? 0u : a256(m.fp32.size() * 4u);
          dst.fp32 = (copy_now && !m.fp32.empty()) ? reinterpret_cast<const float*>(d_weight_slab_ + o) : nullptr;
        } else if constexpr (kWeightMode == 1) {
          size_t o = 0u;
          if (copy_now) push_bytes(m.fp16.data(), m.fp16.size() * 2u, o);
          else cur += m.fp16.empty() ? 0u : a256(m.fp16.size() * 2u);
          dst.fp16 = (copy_now && !m.fp16.empty()) ? reinterpret_cast<const __half*>(d_weight_slab_ + o) : nullptr;
        } else if constexpr (kWeightMode == 3) {
          size_t o1 = 0u, o2 = 0u;
          if (copy_now) {
            push_bytes(m.i8_w.data(),  m.i8_w.size(),       o1);
            push_bytes(m.i8_sc.data(), m.i8_sc.size() * 4u, o2);
          } else {
            cur += m.i8_w.empty()  ? 0u : a256(m.i8_w.size());
            cur += m.i8_sc.empty() ? 0u : a256(m.i8_sc.size() * 4u);
          }
          dst.i8_w  = (copy_now && !m.i8_w.empty())  ? reinterpret_cast<const int8_t*>(d_weight_slab_ + o1) : nullptr;
          dst.i8_sc = (copy_now && !m.i8_sc.empty()) ? reinterpret_cast<const float*>(d_weight_slab_ + o2)  : nullptr;
        } else {
          size_t o1 = 0u, o2 = 0u;
          if (copy_now) {
            push_bytes(m.nvfp4_nib.data(), m.nvfp4_nib.size(), o1);
            push_bytes(m.nvfp4_sc.data(),  m.nvfp4_sc.size(),  o2);
          } else {
            cur += m.nvfp4_nib.empty() ? 0u : a256(m.nvfp4_nib.size());
            cur += m.nvfp4_sc.empty()  ? 0u : a256(m.nvfp4_sc.size());
          }
          dst.nvfp4_nib = (copy_now && !m.nvfp4_nib.empty()) ? (d_weight_slab_ + o1) : nullptr;
          dst.nvfp4_sc  = (copy_now && !m.nvfp4_sc.empty())  ? (d_weight_slab_ + o2) : nullptr;
        }
      };
      pf(wb.E_in, d_E_in_); pf(wb.conv_w, d_conv_w_); pf(wb.conv_b, d_conv_b_);
      pl(wb.W_in, d_W_in_); pf(wb.s_bos, d_s_bos_); pl(wb.W_unpatch, d_W_unpatch_);
      pf(wb.W_intra, d_W_intra_); pl(wb.W_lm, d_W_lm_);
      pf(wb.final_rms, d_final_rms_); pf(wb.poincare_curv, d_poinc_curv_);
      pf(wb.poincare_me_sq, d_poinc_mesq_); pf(wb.poincare_lam_par, d_poinc_lampar_);
      pf(wb.cyc_U_all, d_cyc_U_); pf(wb.freqs_h32, d_freqs_h32_);
      d_blocks_.resize(kNUnique);
      for (int b = 0; b < kNUnique; ++b) {
        const auto& s = wb.blocks[b]; auto& d = d_blocks_[b];
        pl(s.W_q, d.W_q); pl(s.W_k, d.W_k); pl(s.W_v, d.W_v); pl(s.W_o, d.W_o);
        pl(s.W_g, d.W_g); pl(s.W_1, d.W_1); pl(s.W_2, d.W_2); pl(s.W_lin, d.W_lin);
        pf(s.q_norm_w, d.q_norm_w); pf(s.k_norm_w, d.k_norm_w);
        pf(s.raw_beta, d.raw_beta); pf(s.raw_gamma_0, d.raw_gamma_0);
        pf(s.raw_alpha_g, d.raw_alpha_g); pf(s.raw_plane_decay, d.raw_plane_decay);
        pf(s.su2_kappa_xy, d.su2_kappa_xy); pf(s.raw_beta_ch, d.raw_beta_ch);
        pf(s.pre_att_rms, d.pre_att_rms); pf(s.post_att_rms, d.post_att_rms);
        pf(s.pre_ffn_rms, d.pre_ffn_rms); pf(s.post_ffn_rms, d.post_ffn_rms);
        pf(s.omega_att, d.omega_att); pf(s.omega_ffn, d.omega_ffn);
        pf(s.omega_gyro_att, d.omega_gyro_att); pf(s.omega_gyro_ffn, d.omega_gyro_ffn);
      }
      d_slots_.resize(kNSlots);
      for (int st = 0; st < kNSlots; ++st) {
        const auto& s = wb.slots[st]; auto& d = d_slots_[st];
        pf(s.ls_att, d.ls_att); pf(s.ls_ffn, d.ls_ffn); pf(s.alpha_skip, d.alpha_skip);
        pf(s.raw_gamma_att, d.raw_gamma_att); pf(s.raw_gamma_ffn, d.raw_gamma_ffn);
        pf(s.raw_lambda_anc, d.raw_lambda_anc);
      }
    };
    if (alloc) {
      layout_pass(false);
      weight_slab_bytes_ = std::max<size_t>(256u, cur);
      SPINOR_LLG_CUDA_CHECK(cudaMalloc(&d_weight_slab_, weight_slab_bytes_));
      staging.assign(weight_slab_bytes_, 0u);
    }
    alloc = false;
    layout_pass(true);
    SPINOR_LLG_CUDA_CHECK(cudaMemcpyAsync(
        d_weight_slab_, staging.data(), weight_slab_bytes_, cudaMemcpyHostToDevice, stream));
    SPINOR_LLG_CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  uint8_t* d_weight_slab_ = nullptr;
  float* d_act_slab_ = nullptr;
  float* d_kv_slab_ = nullptr;
  uint8_t* d_tok_buf_ = nullptr;
  int* d_dec_pos_ = nullptr;
  cudaStream_t own_stream_ = nullptr;
  cudaGraphExec_t dec_graph_exec_ = nullptr;
  bool use_cuda_graph_ = true;
  int graph_B_ = 0, graph_R_ = 0;
  bool graph_anc_pre_ = false;
  size_t weight_slab_bytes_ = 0u, act_slab_floats_ = 0u, kv_slab_floats_ = 0u, kv_stage_floats_ = 0u, tok_cap_ = 0u;
  int max_B_ = 1, max_M_ = 1, max_loops_ = kNLoops, max_n_eff_ = 1;
  bool anchor_after_prelude_ = false, ready_ = false;

  int dec_B_ = 1, dec_R_ = kNLoops, dec_neff_ = 1, dec_cell_m_ = 0, dec_slot_ = 0, dec_total_committed_ = 0;
  std::vector<uint8_t> dec_hist_, dec_cell_toks_;

  const float *d_E_in_ = nullptr, *d_conv_w_ = nullptr, *d_conv_b_ = nullptr;
  const float *d_s_bos_ = nullptr, *d_W_intra_ = nullptr, *d_final_rms_ = nullptr;
  const float *d_poinc_curv_ = nullptr, *d_poinc_mesq_ = nullptr, *d_poinc_lampar_ = nullptr;
  const float *d_cyc_U_ = nullptr, *d_freqs_h32_ = nullptr;
  DevLinearView d_W_in_, d_W_unpatch_, d_W_lm_;
  std::vector<DevBlockPtrs> d_blocks_;
  std::vector<DevSlotPtrs> d_slots_;

  size_t o_packed_ = 0, o_s0_ = 0, o_ping_ = 0, o_pong_ = 0, o_anchor_ = 0, o_bridged_ = 0;
  size_t o_mid1_ = 0, o_mid2_ = 0, o_tmp1_ = 0, o_tmp2_ = 0;
  size_t o_q_raw_ = 0, o_k_raw_ = 0, o_v_ = 0, o_q_norm_ = 0, o_k_norm_ = 0, o_attn_out_ = 0;
  size_t o_ff_g_ = 0, o_ff_h_ = 0, o_ff_y_ = 0, o_s_prev_ = 0, o_base_slot_ = 0, o_slot_feat_ = 0, o_logits_ = 0;
};

}  // namespace )";

  os << tag << "\n\n"
     << "extern \"C\" {\n"
     << "inline int spinor_v3_ptx_" << tag << "_is_llglab(void) noexcept { return 1; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_arm_id(void) noexcept { return " << tag << "::kArmId; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_d_model(void) noexcept { return " << tag << "::kD; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_n_heads(void) noexcept { return " << tag << "::kH; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_n_kv_heads(void) noexcept { return " << tag << "::kHkv; }\n"
     << "inline int spinor_v3_ptx_" << tag << "_weight_mode(void) noexcept { return " << tag << "::kWeightMode; }\n"
     << "}  // extern \"C\"\n";
  return true;
}

}  // namespace detail_llglab_ptx
}  // namespace spinor_turbo
