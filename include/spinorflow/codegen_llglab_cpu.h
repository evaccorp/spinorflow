#pragma once
// =============================================================================
// SpinorFlow v3 :: Standalone Zero-Exception C++20 CPU AVX2 / AVX-512 / Scalar
//                  LLG-LLM (`LLGLAB01` v2) Emitter (`codegen_llglab_cpu.h`)
//
//   Emits a standalone, `-Wall -Wextra -Wpedantic -Werror` and
//   `-fno-exceptions -fno-rtti`-clean C++20 CPU inference header for ALL 7
//   LLG-LLM architectures (`E0`..`E6` + `gqa_naive`, 10M & 40M, Lie-Trotter &
//   Macaron-Strang, adjustable Floquet loop depth `R`), with BOTH prefill and
//   streaming KV-cache autoregressive decode + `extern "C"` C ABI.
// =============================================================================

#include "spinorflow/fusion_ir.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>

namespace spinor_turbo {
namespace detail_llglab_cpu {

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

inline double ComputeManifoldKappa(const LlgLabCkptConfig& c) noexcept {
  switch (c.manifold) {
    case LlgManifoldKind::kEuclideanRmsNorm: return 1.0;
    case LlgManifoldKind::kSingleSphere:     return std::sqrt(double(c.d_model));
    case LlgManifoldKind::kHeadSpheres:      return std::sqrt(double(c.d_head));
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

inline std::string EmitLlgLabCpuHeader(
    const FusionGraphIR& gir,
    const GeneralFusionPlan& plan,
    const std::string& tag,
    const std::string& ns) noexcept {
  if (!gir.has_llglab_cfg) return {};
  const auto& c = gir.llglab_cfg;
  const double kappa = ComputeManifoldKappa(c);
  const double w2_alpha = (c.local_field == LlgLocalFieldKind::kPureBilinear) ? (0.5 / kappa) : (1.0 / kappa);
  const double ao_scale = (c.manifold == LlgManifoldKind::kSingleSphere)
                              ? (1.0 / std::sqrt(double(c.n_heads)))
                              : 1.0;

  std::ostringstream os;
  os << "#pragma once\n"
     << "// =============================================================================\n"
     << "// SpinorFlow v3 :: Standalone Zero-Exception C++20 CPU LLG-LLM Inference Header\n"
     << "//   Model       : " << gir.model_name << " (format=llglab_v2, arm=" << int(c.arm) << ")\n"
     << "//   CPU ISA     : " << plan.cpu_isa << " (AVX-512 / AVX2+FMA / Portable Scalar)\n"
     << "//   Geometry    : D=" << c.d_model << " H=" << c.n_heads << " H_kv=" << c.NKvHeads()
     << " d_h=" << c.d_head << " d_ff=" << c.d_ff << " d_byte=" << c.d_byte
     << " stride=" << c.stride << " loops=" << c.n_loops << "\n"
     << "// =============================================================================\n"
     << "#include <algorithm>\n"
     << "#include <cmath>\n"
     << "#include <cstddef>\n"
     << "#include <cstdint>\n"
     << "#include <cstdio>\n"
     << "#include <cstdlib>\n"
     << "#include <cstring>\n"
     << "#include <new>\n"
     << "#include <string>\n"
     << "#include <unordered_map>\n"
     << "#include <vector>\n"
     << "#if defined(__AVX512F__) || defined(__AVX2__)\n"
     << "#include <immintrin.h>\n"
     << "#endif\n\n"
     << "namespace spinor_turbo {\n"
     << "namespace " << ns << " {\n\n"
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

  // Chunk 1: Config POD, SIMD Dot & Linear GEMM, Math Primitives
  os << R"(struct LlgConfigPod {
  int32_t arm, manifold, attn, local_field, splitting;
  int32_t vocab_size, stride, d_byte, conv_k, d_model, n_heads, d_head, d_ff;
  int32_t n_pre, n_core, n_loops, n_coda, n_nope_heads;
  float rope_theta, poincare_c_min, poincare_c_max, poincare_stem_scale;
  float poincare_me_sq_min, poincare_me_sq_max, mobius_vmax, loxo_eps_sq;
  bool use_pure_bilinear_in_e5, use_su2_povm, use_procrustes_bridge;
  bool use_unit_norm_ao, use_tf32, force_adamw;
};
static_assert(sizeof(LlgConfigPod) == 112u, "LlgConfigPod size mismatch");

static inline float DotF32(const float* a, const float* b, int K) noexcept {
  int k = 0;
  float acc = 0.0f;
#if defined(__AVX512F__)
  __m512 v0 = _mm512_setzero_ps();
  for (; k + 16 <= K; k += 16) {
    v0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + k), _mm512_loadu_ps(b + k), v0);
  }
  acc = _mm512_reduce_add_ps(v0);
#elif defined(__AVX2__)
  __m256 v0 = _mm256_setzero_ps();
  for (; k + 8 <= K; k += 8) {
#if defined(__FMA__) || defined(_MSC_VER)
    v0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), v0);
#else
    v0 = _mm256_add_ps(v0, _mm256_mul_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k)));
#endif
  }
  alignas(32) float tmp[8];
  _mm256_store_ps(tmp, v0);
  acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
#endif
  for (; k < K; ++k) acc += a[k] * b[k];
  return acc;
}

// W_t is stored transposed as [N, K]; computes Y[M, N] = alpha * X[M, K] @ W + beta * Y
static inline void LinearF32(const float* X, const float* W_t, float* Y,
                             int M, int N, int K, float alpha = 1.0f, float beta = 0.0f) noexcept {
  for (int m = 0; m < M; ++m) {
    const float* xrow = X + size_t(m) * size_t(K);
    float* yrow = Y + size_t(m) * size_t(N);
    for (int n = 0; n < N; ++n) {
      const float d = DotF32(xrow, W_t + size_t(n) * size_t(K), K);
      yrow[n] = (beta == 0.0f) ? (alpha * d) : (beta * yrow[n] + alpha * d);
    }
  }
}

static inline float SafeSoftplus(float x) noexcept {
  return (x > 20.0f) ? x : std::log1p(std::exp(x));
}
static inline float SafeSoftplusAttn(float x) noexcept {
  return (x > 0.0f) ? (x + std::log1p(std::exp(-x))) : std::log1p(std::exp(x));
}
static inline float SafeSigmoid(float x) noexcept {
  if (x >= 0.0f) { const float z = std::exp(-x); return 1.0f / (1.0f + z); }
  const float z = std::exp(x); return z / (1.0f + z);
}
static inline void RotPair(float& x0, float& x1, int pos, float freq) noexcept {
  const float ang = float(pos) * freq;
  const float s = std::sin(ang), c = std::cos(ang);
  const float r0 = c * x0 - s * x1;
  const float r1 = s * x0 + c * x1;
  x0 = r0; x1 = r1;
}

struct Cpx2 { float r, i; };
struct Herm2 { float a, b, cr, ci; };
static inline Cpx2 CpxMul(Cpx2 x, Cpx2 y) noexcept { return {x.r * y.r - x.i * y.i, x.r * y.i + x.i * y.r}; }
static inline Cpx2 CpxMulConjA(Cpx2 x, Cpx2 y) noexcept { return {x.r * y.r + x.i * y.i, x.r * y.i - x.i * y.r}; }

static inline Herm2 InvSqrtHerm2(const Herm2& Z) noexcept {
  const double za = double(Z.a), zb = double(Z.b), zcr = double(Z.cr), zci = double(Z.ci);
  const double d = std::sqrt(std::max(za * zb - (zcr * zcr + zci * zci), 1e-24));
  const double s = std::sqrt(std::max(za + zb + 2.0 * d, 1e-24));
  const double inv_ds = 1.0 / (d * s);
  return {float((zb + d) * inv_ds), float((za + d) * inv_ds), float(-zcr * inv_ds), float(-zci * inv_ds)};
}

struct Su2State {
  float log_K1, log_K2, h0, hz, rn, h_perp, ux, uy, shr_0;
  float log_W11, log_W22, m_tight;
};

static inline Su2State EvalSu2State(
    float dt, float Kt1, float Kt2, float u11, float u22, float u12, float u21,
    float lam_min1, float lam_min2, float beta1, float beta2, float g_xy,
    float kappa_x, float kappa_y) noexcept {
  Su2State st{};
  const float sKt1 = std::max(Kt1, 1e-30f), sKt2 = std::max(Kt2, 1e-30f);
  const float ik1 = 1.0f / std::sqrt(sKt1), ik2 = 1.0f / std::sqrt(sKt2);
  const float s11 = u11 * ik1, s22 = u22 * ik2, c12 = u12 * ik2, c21 = u21 * ik1;
  st.log_K1 = -lam_min1 * dt + std::log(sKt1);
  st.log_K2 = -lam_min2 * dt + std::log(sKt2);
  const float l11 = beta1 * s11, l22 = beta2 * s22;
  const float hx = g_xy * kappa_x * (c12 + c21);
  const float hy = g_xy * kappa_y * (c12 - c21);
  st.h0 = 0.5f * (l11 + l22);
  st.hz = 0.5f * (l11 - l22);
  const float mhp = std::max(std::fabs(hx), std::fabs(hy));
  if (mhp > 1e-30f) {
    const float nx = hx / mhp, ny = hy / mhp;
    const float nn = std::sqrt(nx * nx + ny * ny);
    st.h_perp = mhp * nn;
    st.ux = nx / nn; st.uy = ny / nn;
  }
  const float ahz0 = std::fabs(st.hz);
  const float mh = std::max(ahz0, st.h_perp);
  st.rn = (mh > 0.0f) ? (mh * std::sqrt((ahz0 / mh) * (ahz0 / mh) + (st.h_perp / mh) * (st.h_perp / mh))) : 0.0f;
  if (st.rn > 3.0f) {
    const float r_cap = 3.0f + std::tanh(st.rn - 3.0f);
    const float alpha = r_cap / st.rn;
    st.hz *= alpha; st.h_perp *= alpha; st.rn = r_cap;
  }
  const float ahz = std::fabs(st.hz);
  const float em2r = std::exp(-2.0f * st.rn);
  const float ch0 = 0.5f * (1.0f + em2r);
  if (st.rn < 0.05f) {
    const float r2 = st.rn * st.rn;
    st.shr_0 = std::exp(-st.rn) * (1.0f + r2 * ((1.0f / 6.0f) + r2 * (1.0f / 120.0f)));
  } else {
    st.shr_0 = 0.5f * (1.0f - em2r) / st.rn;
  }
  float lE11 = 0.0f, lE22 = 0.0f;
  if (st.rn < 1e-5f) {
    lE11 = std::log(std::max(ch0 + st.hz * st.shr_0, 1e-30f));
    lE22 = std::log(std::max(ch0 - st.hz * st.shr_0, 1e-30f));
  } else {
    const float rpa = st.rn + ahz;
    const float cp = 0.5f * (rpa / st.rn);
    const float cm = 0.5f * (st.h_perp / st.rn) * (st.h_perp / rpa);
    const float lbig = std::log(cp + cm * em2r);
    const float lt2 = std::log(cp) - 2.0f * st.rn;
    float lsm = lt2;
    if (cm > 0.0f) {
      const float lt1 = std::log(cm);
      const float lm = std::max(lt1, lt2);
      lsm = lm + std::log1p(std::exp(-std::fabs(lt1 - lt2)));
    }
    lE11 = (st.hz >= 0.0f) ? lbig : lsm;
    lE22 = (st.hz >= 0.0f) ? lsm : lbig;
  }
  const float base = st.h0 + st.rn;
  st.log_W11 = st.log_K1 + base + lE11;
  st.log_W22 = st.log_K2 + base + lE22;
  st.m_tight = std::max(st.log_W11, st.log_W22);
  return st;
}

static inline Herm2 EvalSu2W(const Su2State& st, float m_i) noexcept {
  Herm2 W{};
  W.a = std::exp(st.log_W11 - m_i);
  W.b = std::exp(st.log_W22 - m_i);
  if (st.h_perp > 0.0f) {
    const float lm = 0.5f * (st.log_K1 + st.log_K2) + st.h0 + st.rn - m_i +
                     std::log(std::max(st.shr_0, 1e-30f)) + std::log(st.h_perp);
    const float mag = std::exp(lm);
    W.cr = mag * st.ux;
    W.ci = -mag * st.uy;
  }
  return W;
}
)";

  // Chunk 2: WeightBank Loader (`LLGLAB01` v2)
  os << R"(
struct BlockWeights {
  std::vector<float> W_q_t, W_k_t, W_v_t, W_o_t, W_g_t, W_1_t, W_2_t, W_lin_t;
  std::vector<float> q_norm_w, k_norm_w;
  std::vector<float> raw_beta, raw_gamma_0, raw_alpha_g, raw_plane_decay, su2_kappa_xy;
  std::vector<float> raw_beta_ch;
  std::vector<float> pre_att_rms, post_att_rms, pre_ffn_rms, post_ffn_rms;
  std::vector<float> omega_att, omega_ffn, omega_gyro_att, omega_gyro_ffn;
};

struct SlotWeights {
  std::vector<float> ls_att, ls_ffn, alpha_skip;
  std::vector<float> raw_gamma_att, raw_gamma_ffn, raw_lambda_anc;
};

struct WeightBank {
  LlgConfigPod cfg{};
  std::vector<float> E_in, conv_w, conv_b, s_bos, W_intra, final_rms;
  std::vector<float> W_in_t, W_unpatch_t, W_lm_t;
  std::vector<float> poincare_curv, poincare_me_sq, poincare_lam_par;
  std::vector<float> cyc_U_all, freqs_h32;
  std::vector<BlockWeights> blocks;
  std::vector<SlotWeights> slots;
  int n_payload_bytes = 0;
  int n_disk_bytes = 0;
  bool loaded = false;

  static void TransposeKN(const std::vector<float>& src, int K, int N, std::vector<float>& dst) noexcept {
    dst.assign(size_t(N) * size_t(K), 0.0f);
    for (int k = 0; k < K; ++k)
      for (int n = 0; n < N; ++n)
        dst[size_t(n) * size_t(K) + size_t(k)] = src[size_t(k) * size_t(N) + size_t(n)];
  }

  bool LoadLlgLab(const char* path, char* err_buf = nullptr, size_t err_cap = 0u) noexcept {
    auto fail = [&](const char* msg) noexcept -> bool {
      if (err_buf && err_cap > 0u) std::snprintf(err_buf, err_cap, "%s", msg);
      return false;
    };
    if (!path || !*path) return fail("empty LLGLAB01 path");
    FILE* f = std::fopen(path, "rb");
    if (!f) return fail("cannot open LLGLAB01 file");
    char magic[8] = {};
    uint32_t ver = 0u, cfg_sz = 0u;
    if (std::fread(magic, 1u, 8u, f) != 8u || std::memcmp(magic, "LLGLAB01", 8u) != 0) {
      std::fclose(f); return fail("invalid LLGLAB01 magic");
    }
    if (std::fread(&ver, 4u, 1u, f) != 1u || ver != 2u ||
        std::fread(&cfg_sz, 4u, 1u, f) != 1u || cfg_sz != sizeof(LlgConfigPod) ||
        std::fread(&cfg, sizeof(cfg), 1u, f) != 1u) {
      std::fclose(f); return fail("LLGLAB01 header/config mismatch");
    }
    if (cfg.d_model != kD || cfg.n_heads != kH || cfg.d_head != kDh || cfg.d_ff != kDff ||
        cfg.d_byte != kDbyte || cfg.stride != kStride || cfg.conv_k != kConvK ||
        cfg.manifold != kManifoldKind || cfg.attn != kAttnKind ||
        cfg.local_field != kLocalFieldKind || cfg.splitting != kSplittingKind ||
        cfg.n_pre != kNPre || cfg.n_core != kNCore || cfg.n_loops != kNLoops || cfg.n_coda != kNCoda) {
      std::fclose(f); return fail("LLGLAB01 geometry mismatch");
    }
    uint64_t n_params = 0u, tot_numel = 0u;
    if (std::fread(&n_params, 8u, 1u, f) != 1u || std::fread(&tot_numel, 8u, 1u, f) != 1u) {
      std::fclose(f); return fail("truncated header");
    }
    std::unordered_map<std::string, std::vector<float>> raw;
    raw.reserve(size_t(n_params) * 2u);
    for (uint64_t i = 0; i < n_params; ++i) {
      uint32_t nlen = 0u;
      if (std::fread(&nlen, 4u, 1u, f) != 1u || nlen == 0u || nlen > 256u) { std::fclose(f); return fail("bad name len"); }
      std::string nm(nlen, '\0');
      if (std::fread(&nm[0], 1u, nlen, f) != nlen) { std::fclose(f); return fail("truncated name"); }
      int32_t r = 0, c = 0; uint64_t ne = 0u;
      if (std::fread(&r, 4u, 1u, f) != 1u || std::fread(&c, 4u, 1u, f) != 1u || std::fread(&ne, 8u, 1u, f) != 1u) {
        std::fclose(f); return fail("truncated shape");
      }
      std::vector<float> buf(static_cast<size_t>(ne));
      if (ne > 0u && std::fread(buf.data(), sizeof(float), size_t(ne), f) != size_t(ne)) {
        std::fclose(f); return fail("truncated data");
      }
      raw[std::move(nm)] = std::move(buf);
    }
    const long fsz = std::ftell(f);
    std::fclose(f);
    n_disk_bytes = (fsz > 0) ? int(fsz) : 0;
    n_payload_bytes = int(tot_numel * 4u);

    auto need = [&](const std::string& nm, std::vector<float>& dst) -> bool {
      auto it = raw.find(nm); if (it == raw.end()) return false; dst = it->second; return true;
    };
    auto tr = [&](const std::string& nm, std::vector<float>& dst, int K, int N) -> bool {
      auto it = raw.find(nm); if (it == raw.end() || it->second.size() != size_t(K) * size_t(N)) return false;
      TransposeKN(it->second, K, N, dst); return true;
    };
    if (!need("uv.E_in", E_in) || !need("uv.conv_w", conv_w) || !need("uv.conv_b", conv_b) ||
        !tr("uv.W_in", W_in_t, kPdim, kD) || !need("uv.s_bos", s_bos) ||
        !tr("uv.W_unpatch", W_unpatch_t, kD, kPdim) || !need("uv.W_intra", W_intra) ||
        !tr("uv.W_lm", W_lm_t, kDbyte, kVocab)) return fail("missing UV tensor");
    if constexpr (kManifoldKind == 0) { if (!need("final_rms", final_rms)) return fail("missing final_rms"); }
    if constexpr (kManifoldKind == 3) {
      if (!need("poincare.raw_curv", poincare_curv) || !need("poincare.raw_me_sq", poincare_me_sq) ||
          !need("poincare.raw_lam_par", poincare_lam_par)) return fail("missing poincare params");
    }
    if constexpr (kManifoldKind != 0 && kUseProcrustes) {
      cyc_U_all.assign(size_t(kH) * 4096u, 0.0f);
      for (int h = 0; h < kH; ++h) {
        std::vector<float> u;
        if (!need("cyc.U_h" + std::to_string(h), u) || u.size() != 4096u) return fail("missing cyc.U_h");
        for (int i = 0; i < 64; ++i)
          for (int o = 0; o < 64; ++o)
            cyc_U_all[size_t(h) * 4096u + size_t(o) * 64u + size_t(i)] = u[size_t(i) * 64u + size_t(o)];
      }
    }
    blocks.resize(kNUnique);
    for (int b = 0; b < kNUnique; ++b) {
      const std::string p = "blk" + std::to_string(b) + ".";
      auto& bk = blocks[b];
      if (!tr(p + "W_q", bk.W_q_t, kD, kD) || !tr(p + "W_k", bk.W_k_t, kD, kDkv) ||
          !tr(p + "W_v", bk.W_v_t, kD, kDkv) || !tr(p + "W_o", bk.W_o_t, kD, kD) ||
          !tr(p + "W_g", bk.W_g_t, kD, kDff) || !tr(p + "W_1", bk.W_1_t, kD, kDff) ||
          !tr(p + "W_2", bk.W_2_t, kDff, kD)) return fail("missing blk linear");
      if constexpr (kLocalFieldKind == 2) { if (!tr(p + "W_lin", bk.W_lin_t, kD, kD)) return fail("missing W_lin"); }
      if constexpr (kLocalFieldKind == 1) { if (!need(p + "raw_beta_ch", bk.raw_beta_ch)) return fail("missing raw_beta_ch"); }
      if constexpr (kAttnKind == 0) {
        if (!need(p + "q_norm_w", bk.q_norm_w) || !need(p + "k_norm_w", bk.k_norm_w)) return fail("missing qk norm");
      } else {
        if (!need(p + "raw_beta", bk.raw_beta) || !need(p + "raw_gamma_0", bk.raw_gamma_0)) return fail("missing attn scalars");
        if constexpr (kAttnKind >= 2) {
          if (!need(p + "raw_alpha_g", bk.raw_alpha_g) || !need(p + "raw_plane_decay", bk.raw_plane_decay) ||
              !need(p + "su2_kappa_xy", bk.su2_kappa_xy)) return fail("missing su2 params");
        }
      }
      if constexpr (kManifoldKind == 0) {
        if (!need(p + "pre_att_rms", bk.pre_att_rms) || !need(p + "post_att_rms", bk.post_att_rms) ||
            !need(p + "pre_ffn_rms", bk.pre_ffn_rms) || !need(p + "post_ffn_rms", bk.post_ffn_rms))
          return fail("missing rms norm");
      } else {
        if (!need(p + "omega_att", bk.omega_att) || !need(p + "omega_ffn", bk.omega_ffn) ||
            !need(p + "omega_gyro_att", bk.omega_gyro_att) || !need(p + "omega_gyro_ffn", bk.omega_gyro_ffn))
          return fail("missing omega/gyro");
      }
    }
    slots.resize(kNSlots);
    for (int st = 0; st < kNSlots; ++st) {
      const std::string p = "stg" + std::to_string(st) + ".";
      auto& sl = slots[st];
      const bool is_core = (st >= kNPre && st < kNPre + kNCore * kNLoops);
      if constexpr (kManifoldKind == 0) {
        if (!need(p + "ls_att", sl.ls_att) || !need(p + "ls_ffn", sl.ls_ffn) || !need(p + "alpha_skip", sl.alpha_skip))
          return fail("missing E0 slot");
      } else {
        if (!need(p + "raw_gamma_att", sl.raw_gamma_att) || !need(p + "raw_gamma_ffn", sl.raw_gamma_ffn))
          return fail("missing gamma slot");
        if (is_core && !need(p + "raw_lambda_anc", sl.raw_lambda_anc)) return fail("missing lambda_anc");
      }
    }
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
    loaded = true;
    return true;
  }
};
)";

  // Chunk 3: CompiledEvaluator (Prefill + Streaming KV-Cache Decode)
  os << R"(
class CompiledEvaluator {
 public:
  explicit CompiledEvaluator(const WeightBank& wb, int max_seq_bytes = 256, int max_loops = -1) noexcept
      : wb_(&wb), max_M_(std::max(1, (max_seq_bytes + kStride - 1) / kStride)),
        max_loops_((max_loops > 0) ? std::max(max_loops, kNLoops) : kNLoops) {
    valid_ = wb.loaded;
    if (valid_) ResetKvCache(kNLoops);
  }
  bool IsValid() const noexcept { return valid_; }
  void SetAnchorAfterPrelude(bool en) noexcept { anchor_after_prelude_ = en; }

  void EvalPrefill(const uint8_t* tokens, int B, int T, float* logits_out, int loops_override = -1) noexcept {
    if (!valid_ || !tokens || !logits_out || B <= 0 || T <= 0 || (T % kStride) != 0) return;
    const int M = T / kStride;
    const int N_site = B * M;
    const int R_eff = (loops_override > 0) ? loops_override : kNLoops;
    const int n_eff = kNPre + kNCore * R_eff + kNCoda;

    EnsureKv(B, M, n_eff);
    std::vector<float> packed(size_t(N_site) * kPdim, 0.0f);
    for (int b = 0; b < B; ++b) {
      for (int t = 0; t < T; ++t) {
        const int m = t / kStride, s = t - m * kStride;
        float* dst = packed.data() + ((size_t(b) * M + m) * kStride + s) * kDbyte;
        for (int c = 0; c < kDbyte; ++c) {
          float acc = wb_->conv_b[c];
          const float* wc = wb_->conv_w.data() + size_t(c) * kConvK;
          for (int tap = 0; tap < kConvK; ++tap) {
            if (t >= tap) acc += wc[tap] * wb_->E_in[size_t(tokens[size_t(b) * T + (t - tap)]) * kDbyte + c];
          }
          dst[c] = acc;
        }
      }
    }
    std::vector<float> u0(size_t(N_site) * kD), s0(size_t(N_site) * kD);
    LinearF32(packed.data(), wb_->W_in_t.data(), u0.data(), N_site, kD, kPdim);
    ApplyStem(u0.data(), s0.data(), N_site);

    std::vector<float> s_top(size_t(N_site) * kD);
    RunSpine(s0.data(), s_top.data(), B, M, /*pos0=*/0, R_eff, n_eff);

    if constexpr (kManifoldKind == 0) {
      std::vector<float> tmp(size_t(N_site) * kD);
      RmsNorm(s_top.data(), wb_->final_rms.data(), tmp.data(), N_site, kD);
      s_top.swap(tmp);
    }
    std::vector<float> s_prev(size_t(N_site) * kD);
    for (int b = 0; b < B; ++b) {
      for (int m = 0; m < M; ++m) {
        const float* src = (m == 0) ? wb_->s_bos.data() : (s_top.data() + (size_t(b) * M + (m - 1)) * kD);
        std::memcpy(s_prev.data() + (size_t(b) * M + m) * kD, src, kD * sizeof(float));
      }
    }
    std::vector<float> unp_in = s_prev;
    if constexpr (kManifoldKind == 3) PoincareLog0(s_prev.data(), unp_in.data(), N_site);
    std::vector<float> base_slot(size_t(N_site) * kPdim);
    LinearF32(unp_in.data(), wb_->W_unpatch_t.data(), base_slot.data(), N_site, kPdim, kD, kKappa, 0.0f);

    std::vector<float> slot_feat(size_t(B) * T * kDbyte);
    const size_t ms = size_t(kDbyte) * kDbyte;
    for (int bm = 0; bm < N_site; ++bm) {
      const uint8_t* tb = tokens + size_t(bm) * 4;
      const float* e0 = wb_->E_in.data() + size_t(tb[0]) * kDbyte;
      const float* e1 = wb_->E_in.data() + size_t(tb[1]) * kDbyte;
      const float* e2 = wb_->E_in.data() + size_t(tb[2]) * kDbyte;
      const float* bs = base_slot.data() + size_t(bm) * 4 * kDbyte;
      float* sf = slot_feat.data() + size_t(bm) * 4 * kDbyte;
      std::memcpy(sf, bs, kDbyte * sizeof(float));
      for (int o = 0; o < kDbyte; ++o) {
        float a1 = bs[1 * kDbyte + o], a2 = bs[2 * kDbyte + o], a3 = bs[3 * kDbyte + o];
        for (int i = 0; i < kDbyte; ++i) {
          const size_t ro = size_t(i) * kDbyte + o;
          a1 += e0[i] * wb_->W_intra[0 * ms + ro];
          a2 += e0[i] * wb_->W_intra[1 * ms + ro] + e1[i] * wb_->W_intra[2 * ms + ro];
          a3 += e0[i] * wb_->W_intra[3 * ms + ro] + e1[i] * wb_->W_intra[4 * ms + ro] + e2[i] * wb_->W_intra[5 * ms + ro];
        }
        sf[1 * kDbyte + o] = a1; sf[2 * kDbyte + o] = a2; sf[3 * kDbyte + o] = a3;
      }
    }
    LinearF32(slot_feat.data(), wb_->W_lm_t.data(), logits_out, B * T, kVocab, kDbyte);
  }

  void ResetKvCache(int loops_override = -1) noexcept {
    dec_R_ = (loops_override > 0) ? loops_override : kNLoops;
    dec_neff_ = kNPre + kNCore * dec_R_ + kNCoda;
    EnsureKv(1, std::max(max_M_, 64), dec_neff_);
    dec_cell_m_ = 0; dec_slot_ = 0;
    dec_hist_.assign(size_t(kConvK - 1 + kStride), 0u);
    dec_cell_toks_.assign(size_t(kStride), 0u);
    dec_base_slot_.assign(size_t(kPdim), 0.0f);
    ComputeBaseSlot1(wb_->s_bos.data());
  }

  void EvalCurrentByteLogits(float* logits_256_out) noexcept {
    if (!valid_ || !logits_256_out) return;
    std::vector<float> feat(static_cast<size_t>(kDbyte));
    const float* bs = dec_base_slot_.data() + size_t(dec_slot_) * kDbyte;
    const size_t ms = size_t(kDbyte) * kDbyte;
    for (int o = 0; o < kDbyte; ++o) {
      float acc = bs[o];
      if (dec_slot_ == 1) {
        const float* e0 = wb_->E_in.data() + size_t(dec_cell_toks_[0]) * kDbyte;
        for (int i = 0; i < kDbyte; ++i) acc += e0[i] * wb_->W_intra[0 * ms + size_t(i) * kDbyte + o];
      } else if (dec_slot_ == 2) {
        const float* e0 = wb_->E_in.data() + size_t(dec_cell_toks_[0]) * kDbyte;
        const float* e1 = wb_->E_in.data() + size_t(dec_cell_toks_[1]) * kDbyte;
        for (int i = 0; i < kDbyte; ++i) {
          const size_t ro = size_t(i) * kDbyte + o;
          acc += e0[i] * wb_->W_intra[1 * ms + ro] + e1[i] * wb_->W_intra[2 * ms + ro];
        }
      } else if (dec_slot_ == 3) {
        const float* e0 = wb_->E_in.data() + size_t(dec_cell_toks_[0]) * kDbyte;
        const float* e1 = wb_->E_in.data() + size_t(dec_cell_toks_[1]) * kDbyte;
        const float* e2 = wb_->E_in.data() + size_t(dec_cell_toks_[2]) * kDbyte;
        for (int i = 0; i < kDbyte; ++i) {
          const size_t ro = size_t(i) * kDbyte + o;
          acc += e0[i] * wb_->W_intra[3 * ms + ro] + e1[i] * wb_->W_intra[4 * ms + ro] + e2[i] * wb_->W_intra[5 * ms + ro];
        }
      }
      feat[o] = acc;
    }
    LinearF32(feat.data(), wb_->W_lm_t.data(), logits_256_out, 1, kVocab, kDbyte);
  }

  void CommitByte(uint8_t tok) noexcept {
    dec_cell_toks_[dec_slot_] = tok;
    dec_hist_[size_t(kConvK - 1) + dec_slot_] = tok;
    ++dec_slot_;
    if (dec_slot_ == kStride) {
      if (dec_cell_m_ >= kv_M_) EnsureKv(1, std::max(kv_M_ * 2, dec_cell_m_ + 16), dec_neff_);
      std::vector<float> packed(size_t(kPdim), 0.0f);
      const int valid_pref = std::min(kConvK - 1, dec_cell_m_ * kStride);
      for (int s = 0; s < kStride; ++s) {
        const int pos = (kConvK - 1) + s, avail = valid_pref + s;
        for (int c = 0; c < kDbyte; ++c) {
          float acc = wb_->conv_b[c];
          const float* wc = wb_->conv_w.data() + size_t(c) * kConvK;
          for (int tap = 0; tap < kConvK; ++tap) {
            if (tap <= avail) acc += wc[tap] * wb_->E_in[size_t(dec_hist_[pos - tap]) * kDbyte + c];
          }
          packed[size_t(s) * kDbyte + c] = acc;
        }
      }
      std::vector<float> u0(kD), s0(kD), s_top(kD);
      LinearF32(packed.data(), wb_->W_in_t.data(), u0.data(), 1, kD, kPdim);
      ApplyStem(u0.data(), s0.data(), 1);
      RunSpine(s0.data(), s_top.data(), 1, 1, dec_cell_m_, dec_R_, dec_neff_);
      if constexpr (kManifoldKind == 0) {
        std::vector<float> tmp(kD);
        RmsNorm(s_top.data(), wb_->final_rms.data(), tmp.data(), 1, kD);
        s_top.swap(tmp);
      }
      ComputeBaseSlot1(s_top.data());
      for (int i = 0; i < kConvK - 1; ++i) dec_hist_[i] = dec_hist_[i + kStride];
      ++dec_cell_m_;
      dec_slot_ = 0;
    }
  }
)";
  os << R"(
 private:
  void EnsureKv(int B, int M, int n_eff) noexcept {
    if (B <= kv_B_ && M <= kv_M_ && n_eff <= kv_neff_) return;
    kv_B_ = std::max(kv_B_, B); kv_M_ = std::max(kv_M_, M); kv_neff_ = std::max(kv_neff_, n_eff);
    kv_stage_sz_ = size_t(kv_B_) * size_t(kv_M_) * size_t(kDkv);
    kv_k_.assign(size_t(kv_neff_) * kv_stage_sz_, 0.0f);
    kv_v_.assign(size_t(kv_neff_) * kv_stage_sz_, 0.0f);
  }
  void ComputeBaseSlot1(const float* s_prev_1) noexcept {
    std::vector<float> unp(s_prev_1, s_prev_1 + kD);
    if constexpr (kManifoldKind == 3) PoincareLog0(s_prev_1, unp.data(), 1);
    LinearF32(unp.data(), wb_->W_unpatch_t.data(), dec_base_slot_.data(), 1, kPdim, kD, kKappa, 0.0f);
  }
  static void UnitNormGroups(const float* x, float* y, int N, int ng, int gd, float scale) noexcept {
    for (int r = 0; r < N * ng; ++r) {
      const float* xr = x + size_t(r) * gd; float* yr = y + size_t(r) * gd;
      float sq = 0.0f; for (int i = 0; i < gd; ++i) sq += xr[i] * xr[i];
      const float f = scale / std::sqrt(sq + 1e-6f);
      for (int i = 0; i < gd; ++i) yr[i] = xr[i] * f;
    }
  }
  static void RmsNorm(const float* x, const float* w, float* y, int N, int D) noexcept {
    for (int r = 0; r < N; ++r) {
      const float* xr = x + size_t(r) * D; float* yr = y + size_t(r) * D;
      float sq = 0.0f; for (int i = 0; i < D; ++i) sq += xr[i] * xr[i];
      const float inv = 1.0f / std::sqrt(sq / float(D) + 1e-6f);
      for (int i = 0; i < D; ++i) yr[i] = (w ? w[i] : 1.0f) * inv * xr[i];
    }
  }
  void ApplyStem(const float* u0, float* s0, int N_site) const noexcept {
    if constexpr (kManifoldKind == 0) std::memcpy(s0, u0, size_t(N_site) * kD * sizeof(float));
    else if constexpr (kManifoldKind == 1) UnitNormGroups(u0, s0, N_site, 1, kD, 1.0f);
    else if constexpr (kManifoldKind == 2) UnitNormGroups(u0, s0, N_site, kH, kDh, 1.0f);
    else UnitNormGroups(u0, s0, N_site, kH, kDh, kPoincareStemScale);
  }
  void PoincareLog0(const float* x, float* y, int N_site) const noexcept {
    for (int tok = 0; tok < N_site; ++tok) {
      for (int h = 0; h < kH; ++h) {
        const float c = kPoincareCMin + (kPoincareCMax - kPoincareCMin) * SafeSigmoid(wb_->poincare_curv[h]);
        const float* xh = x + (size_t(tok) * kH + h) * kDh;
        float* yh = y + (size_t(tok) * kH + h) * kDh;
        float r2 = 0.0f; for (int i = 0; i < kDh; ++i) r2 += xh[i] * xh[i];
        const float u2 = c * r2, u = std::sqrt(u2);
        float phi = 1.0f;
        if (u < 0.05f) phi = 1.0f + u2 * ((1.0f / 3.0f) + u2 * ((1.0f / 5.0f) + u2 * (1.0f / 7.0f)));
        else { const double ud = double(std::min(u, 0.995f)); phi = float(0.5 * std::log((1.0 + ud) / (1.0 - ud)) / ud); }
        for (int i = 0; i < kDh; ++i) yh[i] = phi * xh[i];
      }
    }
  }
  void LarmorMobius(const float* s_in, const float* drive, const float* s_anc,
                    const float* om, const float* om_g, const float* raw_gam, const float* raw_lam,
                    float* s_out, int N_site, int ng, int gd, float dt_scale, bool add_anc) const noexcept {
    const int hd = gd >> 1;
    std::vector<float> s1(gd), fv(gd);
    for (int g = 0; g < ng; ++g) {
      const bool use_a = add_anc && s_anc && raw_lam;
      const float lam = use_a ? SafeSoftplus(raw_lam[g]) : 0.0f;
      const float gam = SafeSoftplus(raw_gam[g]) * dt_scale;
      const float og = om_g ? om_g[g] : 0.0f;
      for (int tok = 0; tok < N_site; ++tok) {
        const size_t rb = (size_t(tok) * ng + g) * gd;
        float f2 = 0.0f, al = 0.0f, be = 0.0f;
        for (int p = 0; p < hd; ++p) {
          const float th = 0.5f * dt_scale * om[size_t(g) * hd + p];
          const float sn = std::sin(th), cs = std::cos(th);
          const float x0 = s_in[rb + 2 * p], x1 = s_in[rb + 2 * p + 1];
          s1[2 * p]     = cs * x0 - sn * x1;
          s1[2 * p + 1] = sn * x0 + cs * x1;
          fv[2 * p]     = drive[rb + 2 * p]     + (use_a ? lam * s_anc[rb + 2 * p]     : 0.0f);
          fv[2 * p + 1] = drive[rb + 2 * p + 1] + (use_a ? lam * s_anc[rb + 2 * p + 1] : 0.0f);
          f2 += fv[2 * p] * fv[2 * p] + fv[2 * p + 1] * fv[2 * p + 1];
          al += fv[2 * p] * s1[2 * p] + fv[2 * p + 1] * s1[2 * p + 1];
          be += -fv[2 * p + 1] * s1[2 * p] + fv[2 * p] * s1[2 * p + 1];
        }
        const float sf = std::sqrt(f2 + 1e-6f);
        const float ag = (0.5f * og * dt_scale) / sf;
        const float rw = ag * f2;
        const float b1 = (2.0f / (1.0f + rw * rw)) * ag, b2 = b1 * rw;
        const float fn = std::sqrt(f2 + 1e-12f);
        const float ps_sc = (kMobiusVmax * std::tanh((0.5f * gam * fn) / kMobiusVmax)) / fn;
        const float p2 = (ps_sc * f2) * ps_sc, ps = ps_sc * al;
        const float iden = 1.0f / (1.0f + 2.0f * ps + p2);
        const float ac = (1.0f - p2) * iden, cp = 2.0f * (1.0f + ps) * iden;
        for (int p = 0; p < hd; ++p) {
          const float s0 = s1[2 * p], s1v = s1[2 * p + 1], f0 = fv[2 * p], f1 = fv[2 * p + 1];
          const float u1_0 = f2 * (-s1v) + be * f0 - al * (-f1);
          const float u1_1 = f2 * ( s0 ) + be * f1 - al * ( f0);
          const float u2_0 = -f2 * s0  + al * f0 + be * (-f1);
          const float u2_1 = -f2 * s1v + al * f1 + be * ( f0);
          const float sg0 = s0 + b1 * u1_0 + b2 * u2_0;
          const float sg1 = s1v + b1 * u1_1 + b2 * u2_1;
          const float s2_0 = ac * sg0 + cp * (ps_sc * f0);
          const float s2_1 = ac * sg1 + cp * (ps_sc * f1);
          const float th = 0.5f * dt_scale * om[size_t(g) * hd + p];
          const float sn = std::sin(th), cs = std::cos(th);
          s_out[rb + 2 * p]     = cs * s2_0 - sn * s2_1;
          s_out[rb + 2 * p + 1] = sn * s2_0 + cs * s2_1;
        }
      }
    }
  }
  void PoincareStep(const float* x_in, const float* drive, const float* x_anc,
                    const float* om, const float* om_g, const float* raw_gam, const float* raw_lam,
                    float* x_out, int N_site, float dt_scale, bool add_anc) const noexcept {
    float x1[64], fv[64], xm[64];
    for (int h = 0; h < kH; ++h) {
      const bool use_a = add_anc && x_anc && raw_lam;
      const float c = kPoincareCMin + (kPoincareCMax - kPoincareCMin) * SafeSigmoid(wb_->poincare_curv[h]);
      const float sc = std::sqrt(c);
      const float gam = SafeSoftplus(raw_gam[h]) * dt_scale;
      const float lam = use_a ? SafeSoftplus(raw_lam[h]) : 0.0f;
      const float og = om_g ? om_g[h] : 0.0f;
      const float me_sq = kPoincareMeSqMin + (kPoincareMeSqMax - kPoincareMeSqMin) * SafeSigmoid(wb_->poincare_me_sq[h]);
      const float lam_par = SafeSoftplus(wb_->poincare_lam_par[h]);
      for (int tok = 0; tok < N_site; ++tok) {
        const size_t rb = (size_t(tok) * kH + h) * 64;
        float x1_2 = 0.0f, x0_2 = 0.0f, tau = 0.0f;
        for (int p = 0; p < 32; ++p) {
          const float th = 0.5f * dt_scale * om[size_t(h) * 32 + p];
          const float sn = std::sin(th), cs = std::cos(th);
          x1[2 * p]     = cs * x_in[rb + 2 * p] - sn * x_in[rb + 2 * p + 1];
          x1[2 * p + 1] = sn * x_in[rb + 2 * p] + cs * x_in[rb + 2 * p + 1];
          x1_2 += x1[2 * p] * x1[2 * p] + x1[2 * p + 1] * x1[2 * p + 1];
          if (use_a) {
            const float a0 = x_anc[rb + 2 * p], a1 = x_anc[rb + 2 * p + 1];
            x0_2 += a0 * a0 + a1 * a1;
            tau  += x1[2 * p] * a0 + x1[2 * p + 1] * a1;
          }
        }
        float f2 = 0.0f, al = 0.0f, be = 0.0f;
        const float A_anc = 1.0f - 2.0f * c * tau + c * x0_2;
        const float B_anc = 1.0f - c * x1_2;
        const float inv_Da = use_a ? (1.0f / (1.0f - 2.0f * c * tau + c * c * x1_2 * x0_2)) : 0.0f;
        for (int p = 0; p < 32; ++p) {
          float f0 = drive[rb + 2 * p], f1 = drive[rb + 2 * p + 1];
          if (use_a) {
            f0 += lam * ((-A_anc * x1[2 * p]     + B_anc * x_anc[rb + 2 * p])     * inv_Da);
            f1 += lam * ((-A_anc * x1[2 * p + 1] + B_anc * x_anc[rb + 2 * p + 1]) * inv_Da);
          }
          fv[2 * p] = f0; fv[2 * p + 1] = f1;
          f2 += f0 * f0 + f1 * f1;
          al += f0 * x1[2 * p] + f1 * x1[2 * p + 1];
          be += -f1 * x1[2 * p] + f0 * x1[2 * p + 1];
        }
        const float sf = std::sqrt(f2 + 1e-6f);
        const float ag = (0.5f * og * dt_scale) / sf, rw = ag * f2;
        const float b1 = (2.0f / (1.0f + rw * rw)) * ag, b2 = b1 * rw;
        const float fn = std::sqrt(f2 + 1e-12f);
        const float vs = ((kMobiusVmax / sc) * std::tanh((0.5f * sc * gam * fn) / kMobiusVmax)) / fn;
        const float v2 = (vs * f2) * vs, vx = vs * al;
        const float inv_D = 1.0f / (1.0f + 2.0f * c * vx + c * c * v2 * x1_2);
        const float av = (1.0f + 2.0f * c * vx + c * x1_2) * inv_D;
        const float bx = (1.0f - c * v2) * inv_D;
        float r2m = 0.0f;
        for (int p = 0; p < 32; ++p) {
          const float s0 = x1[2 * p], s1v = x1[2 * p + 1], f0 = fv[2 * p], f1 = fv[2 * p + 1];
          const float xg0 = s0  + b1 * (f2 * (-s1v) + be * f0 + al * f1) + b2 * (-f2 * s0  + al * f0 - be * f1);
          const float xg1 = s1v + b1 * (f2 * ( s0 ) + be * f1 - al * f0) + b2 * (-f2 * s1v + al * f1 + be * f0);
          xm[2 * p]     = av * (vs * f0) + bx * xg0;
          xm[2 * p + 1] = av * (vs * f1) + bx * xg1;
          r2m += xm[2 * p] * xm[2 * p] + xm[2 * p + 1] * xm[2 * p + 1];
        }
        const float s_llb = std::exp(4.0f * std::tanh((-0.5f * dt_scale * lam_par * (c * r2m - me_sq)) / 4.0f));
        const float zt = (c * s_llb * s_llb * r2m) / 0.90f;
        const float z2 = zt * zt, z4 = z2 * z2;
        const float stot = std::pow(1.0f + z4 * z4, -0.0625f) * s_llb;
        for (int p = 0; p < 32; ++p) {
          const float th = 0.5f * dt_scale * om[size_t(h) * 32 + p];
          const float sn = std::sin(th), cs = std::cos(th);
          const float x20 = stot * xm[2 * p], x21 = stot * xm[2 * p + 1];
          x_out[rb + 2 * p]     = cs * x20 - sn * x21;
          x_out[rb + 2 * p + 1] = sn * x20 + cs * x21;
        }
      }
    }
  }
)";

  // Chunk 4: CPU Attention, Substeps, Spine & C ABI
  os << R"(
  void RunAttnSubstep(const float* x_in, float* x_out, int st, int blk, int slot,
                      int B, int M, int pos0, float dt_scale) noexcept {
    const int N_site = B * M;
    const auto& bp = wb_->blocks[blk];
    const auto& sp = wb_->slots[slot];
    std::vector<float> x_buf;
    const float* x_qkv = x_in;
    if constexpr (kManifoldKind == 0) {
      x_buf.resize(size_t(N_site) * kD);
      RmsNorm(x_in, bp.pre_att_rms.data(), x_buf.data(), N_site, kD);
      x_qkv = x_buf.data();
    } else if constexpr (kManifoldKind == 3) {
      x_buf.resize(size_t(N_site) * kD);
      PoincareLog0(x_in, x_buf.data(), N_site);
      x_qkv = x_buf.data();
    }
    std::vector<float> q_raw(size_t(N_site) * kD), k_raw(size_t(N_site) * kDkv), v_cur(size_t(N_site) * kDkv);
    std::vector<float> q_n(size_t(N_site) * kD), k_n(size_t(N_site) * kDkv);
    LinearF32(x_qkv, bp.W_q_t.data(), q_raw.data(), N_site, kD,   kD);
    LinearF32(x_qkv, bp.W_k_t.data(), k_raw.data(), N_site, kDkv, kD);
    LinearF32(x_qkv, bp.W_v_t.data(), v_cur.data(), N_site, kDkv, kD);
    if constexpr (kAttnKind == 0) {
      RmsNorm(q_raw.data(), bp.q_norm_w.data(), q_n.data(), N_site * kH,   kDh);
      RmsNorm(k_raw.data(), bp.k_norm_w.data(), k_n.data(), N_site * kHkv, kDh);
    } else {
      UnitNormGroups(q_raw.data(), q_n.data(), N_site, kH,   kDh, 1.0f);
      UnitNormGroups(k_raw.data(), k_n.data(), N_site, kHkv, kDh, 1.0f);
    }
    float* kc = kv_k_.data() + size_t(st) * kv_stage_sz_;
    float* vc = kv_v_.data() + size_t(st) * kv_stage_sz_;
    for (int b = 0; b < B; ++b) {
      for (int ml = 0; ml < M; ++ml) {
        const int pos = pos0 + ml;
        for (int hkv = 0; hkv < kHkv; ++hkv) {
          const int fh = (kHkv == kH) ? hkv : (2 * hkv);
          const float* ks = k_n.data()   + ((size_t(b) * M + ml) * kHkv + hkv) * 64;
          const float* vs = v_cur.data() + ((size_t(b) * M + ml) * kHkv + hkv) * 64;
          float* kd = kc + ((size_t(b) * kv_M_ + pos) * kHkv + hkv) * 64;
          float* vd = vc + ((size_t(b) * kv_M_ + pos) * kHkv + hkv) * 64;
          for (int r = 0; r < 32; ++r) {
            float k0 = ks[2 * r], k1 = ks[2 * r + 1];
            const float fr = wb_->freqs_h32[size_t(fh) * 32u + r];
            if (fr != 0.0f) RotPair(k0, k1, pos, fr);
            kd[2 * r] = k0; kd[2 * r + 1] = k1;
            vd[2 * r] = vs[2 * r]; vd[2 * r + 1] = vs[2 * r + 1];
          }
        }
      }
    }

    std::vector<float> ao(size_t(N_site) * kD, 0.0f);
    if constexpr (kAttnKind <= 1) {
      for (int b = 0; b < B; ++b) {
        for (int qi = 0; qi < M; ++qi) {
          const int pos = pos0 + qi;
          for (int h = 0; h < kH; ++h) {
            float qv[64];
            const float* qs = q_n.data() + ((size_t(b) * M + qi) * kH + h) * 64;
            for (int r = 0; r < 32; ++r) {
              qv[2 * r] = qs[2 * r]; qv[2 * r + 1] = qs[2 * r + 1];
              const float fr = wb_->freqs_h32[size_t(h) * 32u + r];
              if (fr != 0.0f) RotPair(qv[2 * r], qv[2 * r + 1], pos, fr);
            }
            const float bh = (kAttnKind == 1) ? (8.0f * SafeSoftplusAttn(bp.raw_beta[h])) : 0.125f;
            const float g0 = (kAttnKind == 1) ? SafeSoftplusAttn(bp.raw_gamma_0[h]) : 0.0f;
            float m_cur = -1e30f, l_cur = 0.0f, ov[64] = {};
            for (int j = 0; j <= pos; ++j) {
              const float* kj = kc + ((size_t(b) * kv_M_ + j) * kHkv + h) * 64;
              const float* vj = vc + ((size_t(b) * kv_M_ + j) * kHkv + h) * 64;
              const float dot = DotF32(qv, kj, 64);
              const float lg = (kAttnKind == 0) ? (0.125f * dot) : (-g0 * float(pos - j) + bh * dot);
              const float mn = std::max(m_cur, lg);
              const float al = (j == 0) ? 0.0f : std::exp(m_cur - mn);
              const float w = std::exp(lg - mn);
              l_cur = l_cur * al + w;
              for (int i = 0; i < 64; ++i) ov[i] = ov[i] * al + w * vj[i];
              m_cur = mn;
            }
            float* od = ao.data() + ((size_t(b) * M + qi) * kH + h) * 64;
            for (int i = 0; i < 64; ++i) od[i] = ov[i] / l_cur;
          }
        }
      }
    } else {
      constexpr bool is_gqa = (kAttnKind == 3 || kAttnKind == 4);
      constexpr bool is_chiral = (kAttnKind == 3);
      const float eps_plane = kLoxoEpsSq / 32.0f;
      for (int b = 0; b < B; ++b) {
        for (int qi = 0; qi < M; ++qi) {
          const int pos = pos0 + qi;
          for (int d = 0; d < (kH >> 1); ++d) {
            const int h1 = 2 * d, h2 = 2 * d + 1;
            const int kv1 = is_gqa ? d : h1, kv2 = is_gqa ? d : h2;
            const float beta1 = 8.0f * SafeSoftplusAttn(bp.raw_beta[h1]);
            const float beta2 = 8.0f * SafeSoftplusAttn(bp.raw_beta[h2]);
            const float g_xy = 0.5f * std::sqrt(std::max(beta1 * beta2, 0.0f));
            const float kx = bp.su2_kappa_xy[h1], ky = bp.su2_kappa_xy[h2];
            const float g0_1 = SafeSoftplusAttn(bp.raw_gamma_0[kv1]);
            const float g0_2 = is_gqa ? g0_1 : SafeSoftplusAttn(bp.raw_gamma_0[kv2]);
            const float ag_1 = SafeSoftplusAttn(bp.raw_alpha_g[kv1]);
            const float ag_2 = is_gqa ? ag_1 : SafeSoftplusAttn(bp.raw_alpha_g[kv2]);
            float dlam1[32], dlam2[32], q1[64], q2[64];
            float lm1 = 1e30f, lm2 = 1e30f;
            for (int r = 0; r < 32; ++r) {
              const float om1 = wb_->freqs_h32[size_t(h1) * 32u + r];
              const float om2 = is_gqa ? om1 : wb_->freqs_h32[size_t(h2) * 32u + r];
              dlam1[r] = g0_1 + 2.0f * ag_1 * om1 + SafeSoftplusAttn(bp.raw_plane_decay[size_t(kv1) * 32u + r]);
              dlam2[r] = is_gqa ? dlam1[r] : (g0_2 + 2.0f * ag_2 * om2 + SafeSoftplusAttn(bp.raw_plane_decay[size_t(kv2) * 32u + r]));
              lm1 = std::min(lm1, dlam1[r]); lm2 = std::min(lm2, dlam2[r]);
            }
            const float* qs1 = q_n.data() + ((size_t(b) * M + qi) * kH + h1) * 64;
            const float* qs2 = q_n.data() + ((size_t(b) * M + qi) * kH + h2) * 64;
            for (int r = 0; r < 32; ++r) {
              dlam1[r] -= lm1; dlam2[r] -= lm2;
              q1[2 * r] = qs1[2 * r]; q1[2 * r + 1] = qs1[2 * r + 1];
              q2[2 * r] = qs2[2 * r]; q2[2 * r + 1] = qs2[2 * r + 1];
              const float om1 = wb_->freqs_h32[size_t(h1) * 32u + r];
              const float om2 = is_gqa ? om1 : wb_->freqs_h32[size_t(h2) * 32u + r];
              if (om1 != 0.0f) RotPair(q1[2 * r], q1[2 * r + 1], pos, om1);
              if (om2 != 0.0f) RotPair(q2[2 * r], q2[2 * r + 1], pos, om2);
            }
            float m_cur = -1e30f;
            Herm2 Z{0, 0, 0, 0};
            Cpx2 P11_v1[32]{}, P11_v2[32]{}, P22_v1[32]{}, P22_v2[32]{};
            Cpx2 Pr_v1[32]{},  Pr_v2[32]{},  Pi_v1[32]{},  Pi_v2[32]{};
            for (int j = 0; j <= pos; ++j) {
              const float* k1p = kc + ((size_t(b) * kv_M_ + j) * kHkv + kv1) * 64;
              const float* v1p = vc + ((size_t(b) * kv_M_ + j) * kHkv + kv1) * 64;
              const float* k2p = is_gqa ? nullptr : (kc + ((size_t(b) * kv_M_ + j) * kHkv + kv2) * 64);
              const float* v2p = is_gqa ? nullptr : (vc + ((size_t(b) * kv_M_ + j) * kHkv + kv2) * 64);
              float k1sq = 0.0f, k2sq = 0.0f;
              for (int i = 0; i < 64; ++i) k1sq += k1p[i] * k1p[i];
              if constexpr (is_gqa) k2sq = k1sq;
              else { for (int i = 0; i < 64; ++i) k2sq += k2p[i] * k2p[i]; }
              const float idk1 = 1.0f / std::max(k1sq + kLoxoEpsSq, 1e-30f);
              const float idk2 = is_gqa ? idk1 : (1.0f / std::max(k2sq + kLoxoEpsSq, 1e-30f));
              const float dt = float(pos - j);
              float Kt1 = 0.0f, Kt2 = 0.0f, u11 = 0.0f, u22 = 0.0f, u12 = 0.0f, u21 = 0.0f;
              for (int r = 0; r < 32; ++r) {
                const float k10 = k1p[2 * r], k11 = k1p[2 * r + 1];
                const float k20 = is_gqa ? (is_chiral ? -k11 : k10) : k2p[2 * r];
                const float k21 = is_gqa ? (is_chiral ?  k10 : k11) : k2p[2 * r + 1];
                const float a1 = std::exp(-0.5f * dlam1[r] * dt);
                const float a2 = is_gqa ? a1 : std::exp(-0.5f * dlam2[r] * dt);
                Kt1 += ((k10 * k10 + k11 * k11 + eps_plane) * idk1) * (a1 * a1);
                Kt2 += is_gqa ? 0.0f : (((k20 * k20 + k21 * k21 + eps_plane) * idk2) * (a2 * a2));
                u11 += a1 * (q1[2 * r] * k10 + q1[2 * r + 1] * k11);
                u22 += a2 * (q2[2 * r] * k20 + q2[2 * r + 1] * k21);
                u12 += a2 * (q1[2 * r] * k20 + q1[2 * r + 1] * k21);
                u21 += a1 * (q2[2 * r] * k10 + q2[2 * r + 1] * k11);
              }
              if constexpr (is_gqa) Kt2 = Kt1;
              const Su2State sst = EvalSu2State(dt, Kt1, Kt2, u11, u22, u12, u21, lm1, lm2, beta1, beta2, g_xy, kx, ky);
              if (j == 0) {
                m_cur = sst.m_tight;
              } else if (sst.m_tight > m_cur) {
                const float sc = std::exp(m_cur - sst.m_tight);
                Z.a *= sc; Z.b *= sc; Z.cr *= sc; Z.ci *= sc;
                for (int r = 0; r < 32; ++r) {
                  P11_v1[r].r *= sc; P11_v1[r].i *= sc; P11_v2[r].r *= sc; P11_v2[r].i *= sc;
                  P22_v1[r].r *= sc; P22_v1[r].i *= sc; P22_v2[r].r *= sc; P22_v2[r].i *= sc;
                  Pr_v1[r].r  *= sc; Pr_v1[r].i  *= sc; Pr_v2[r].r  *= sc; Pr_v2[r].i  *= sc;
                  Pi_v1[r].r  *= sc; Pi_v1[r].i  *= sc; Pi_v2[r].r  *= sc; Pi_v2[r].i  *= sc;
                }
                m_cur = sst.m_tight;
              }
              const Herm2 W = EvalSu2W(sst, m_cur);
              Z.a += W.a; Z.b += W.b; Z.cr += W.cr; Z.ci += W.ci;
              for (int r = 0; r < 32; ++r) {
                const float v10 = v1p[2 * r], v11 = v1p[2 * r + 1];
                const float v20 = is_gqa ? (is_chiral ? -v11 : v10) : v2p[2 * r];
                const float v21 = is_gqa ? (is_chiral ?  v10 : v11) : v2p[2 * r + 1];
                P11_v1[r].r += W.a  * v10; P11_v1[r].i += W.a  * v11;
                P11_v2[r].r += W.a  * v20; P11_v2[r].i += W.a  * v21;
                P22_v1[r].r += W.b  * v10; P22_v1[r].i += W.b  * v11;
                P22_v2[r].r += W.b  * v20; P22_v2[r].i += W.b  * v21;
                Pr_v1[r].r  += W.cr * v10; Pr_v1[r].i  += W.cr * v11;
                Pr_v2[r].r  += W.cr * v20; Pr_v2[r].i  += W.cr * v21;
                Pi_v1[r].r  += W.ci * v10; Pi_v1[r].i  += W.ci * v11;
                Pi_v2[r].r  += W.ci * v20; Pi_v2[r].i  += W.ci * v21;
              }
            }
            const Herm2 S = InvSqrtHerm2(Z);
            const Cpx2 s12{S.cr, S.ci};
            float* od1 = ao.data() + ((size_t(b) * M + qi) * kH + h1) * 64;
            float* od2 = ao.data() + ((size_t(b) * M + qi) * kH + h2) * 64;
            for (int r = 0; r < 32; ++r) {
              const Cpx2 U12_v1{Pr_v1[r].r - Pi_v1[r].i, Pr_v1[r].i + Pi_v1[r].r};
              const Cpx2 U21_v1{Pr_v1[r].r + Pi_v1[r].i, Pr_v1[r].i - Pi_v1[r].r};
              const Cpx2 U12_v2{Pr_v2[r].r - Pi_v2[r].i, Pr_v2[r].i + Pi_v2[r].r};
              const Cpx2 U21_v2{Pr_v2[r].r + Pi_v2[r].i, Pr_v2[r].i - Pi_v2[r].r};
              const Cpx2 t1a = CpxMul(s12, P11_v2[r]), t1b = CpxMulConjA(s12, U12_v1);
              const Cpx2 Y1{S.a * P11_v1[r].r + t1a.r + t1b.r + S.b * U12_v2.r,
                            S.a * P11_v1[r].i + t1a.i + t1b.i + S.b * U12_v2.i};
              const Cpx2 t2a = CpxMul(s12, U21_v2), t2b = CpxMulConjA(s12, P22_v1[r]);
              const Cpx2 Y2{S.a * U21_v1.r + t2a.r + t2b.r + S.b * P22_v2[r].r,
                            S.a * U21_v1.i + t2a.i + t2b.i + S.b * P22_v2[r].i};
              const Cpx2 s12_Y2 = CpxMul(s12, Y2), s21_Y1 = CpxMulConjA(s12, Y1);
              od1[2 * r] = S.a * Y1.r + s12_Y2.r; od1[2 * r + 1] = S.a * Y1.i + s12_Y2.i;
              od2[2 * r] = s21_Y1.r + S.b * Y2.r; od2[2 * r + 1] = s21_Y1.i + S.b * Y2.i;
            }
          }
        }
      }
    }

    std::vector<float> ao_u;
    const float* o_in = ao.data();
    if constexpr (kManifoldKind != 0 && kUseUnitNormAo) {
      ao_u.resize(size_t(N_site) * kD);
      UnitNormGroups(ao.data(), ao_u.data(), N_site, kH, kDh, kAoScale);
      o_in = ao_u.data();
    }
    std::vector<float> o_proj(size_t(N_site) * kD);
    LinearF32(o_in, bp.W_o_t.data(), o_proj.data(), N_site, kD, kD);
    ApplyVertical(x_in, o_proj.data(), nullptr, x_out, bp.post_att_rms.data(), sp.ls_att.data(), nullptr,
                  bp.omega_att.data(), bp.omega_gyro_att.data(), sp.raw_gamma_att.data(), nullptr, N_site, dt_scale, false);
  }
)";
  os << R"(
  void RunFfnSubstep(const float* x_in, const float* s_anc, float* x_out, int blk, int slot,
                     int N_site, float dt_scale, bool add_anc) const noexcept {
    const auto& bp = wb_->blocks[blk];
    const auto& sp = wb_->slots[slot];
    std::vector<float> x_buf;
    const float* x_ff = x_in;
    if constexpr (kManifoldKind == 0) {
      x_buf.resize(size_t(N_site) * kD);
      RmsNorm(x_in, bp.pre_ffn_rms.data(), x_buf.data(), N_site, kD);
      x_ff = x_buf.data();
    } else if constexpr (kManifoldKind == 3) {
      x_buf.resize(size_t(N_site) * kD);
      PoincareLog0(x_in, x_buf.data(), N_site);
      x_ff = x_buf.data();
    }
    std::vector<float> fg(size_t(N_site) * kDff), fh(size_t(N_site) * kDff), fy(size_t(N_site) * kDff);
    LinearF32(x_ff, bp.W_g_t.data(), fg.data(), N_site, kDff, kD, kKappa, 0.0f);
    LinearF32(x_ff, bp.W_1_t.data(), fh.data(), N_site, kDff, kD, kKappa, 0.0f);
    for (int n = 0; n < N_site; ++n) {
      for (int f = 0; f < kDff; ++f) {
        const size_t idx = size_t(n) * kDff + f;
        if constexpr (kLocalFieldKind == 0) fy[idx] = (fg[idx] * SafeSigmoid(fg[idx])) * fh[idx];
        else if constexpr (kLocalFieldKind == 1) fy[idx] = SafeSigmoid(SafeSoftplus(bp.raw_beta_ch[f]) * fg[idx]) * fh[idx];
        else fy[idx] = fg[idx] * fh[idx];
      }
    }
    std::vector<float> fout(size_t(N_site) * kD);
    LinearF32(fy.data(), bp.W_2_t.data(), fout.data(), N_site, kD, kDff, kFfnW2Alpha, 0.0f);
    if constexpr (kLocalFieldKind == 2) LinearF32(x_ff, bp.W_lin_t.data(), fout.data(), N_site, kD, kD, 1.0f, 1.0f);
    const bool use_anc = (kManifoldKind == 0) ? true : (add_anc && !sp.raw_lambda_anc.empty());
    ApplyVertical(x_in, fout.data(), use_anc ? s_anc : nullptr, x_out, bp.post_ffn_rms.data(), sp.ls_ffn.data(),
                  (kManifoldKind == 0) ? sp.alpha_skip.data() : nullptr, bp.omega_ffn.data(), bp.omega_gyro_ffn.data(),
                  sp.raw_gamma_ffn.data(), use_anc ? sp.raw_lambda_anc.data() : nullptr, N_site, dt_scale, use_anc);
  }

  void ApplyVertical(const float* x_in, const float* drive, const float* s_anc, float* x_out,
                     const float* post_rms, const float* ls, const float* alpha_skip,
                     const float* om, const float* om_g, const float* raw_gam, const float* raw_lam,
                     int N_site, float dt_scale, bool add_anc) const noexcept {
    if constexpr (kManifoldKind == 0) {
      std::vector<float> pn(size_t(N_site) * kD);
      RmsNorm(drive, post_rms, pn.data(), N_site, kD);
      for (int n = 0; n < N_site; ++n) {
        for (int d = 0; d < kD; ++d) {
          const size_t i = size_t(n) * kD + d;
          float v = x_in[i] + ls[d] * pn[i];
          if (add_anc && s_anc && alpha_skip) v += alpha_skip[d] * s_anc[i];
          x_out[i] = v;
        }
      }
    } else if constexpr (kManifoldKind == 1) {
      LarmorMobius(x_in, drive, s_anc, om, om_g, raw_gam, raw_lam, x_out, N_site, 1, kD, dt_scale, add_anc);
    } else if constexpr (kManifoldKind == 2) {
      LarmorMobius(x_in, drive, s_anc, om, om_g, raw_gam, raw_lam, x_out, N_site, kH, kDh, dt_scale, add_anc);
    } else {
      PoincareStep(x_in, drive, s_anc, om, om_g, raw_gam, raw_lam, x_out, N_site, dt_scale, add_anc);
    }
  }

  void RunSpine(const float* s0, float* s_top_out, int B, int M, int pos0, int R_eff, int n_eff) noexcept {
    const int N_site = B * M;
    const bool use_pre_anc = anchor_after_prelude_ && (kNPre > 0);
    std::vector<float> ping(size_t(N_site) * kD), pong(size_t(N_site) * kD);
    std::vector<float> anc(s0, s0 + size_t(N_site) * kD), bridged(size_t(N_site) * kD);
    std::vector<float> mid1(size_t(N_site) * kD), mid2(size_t(N_site) * kD);
    const float* last_out = s0;
    for (int st = 0; st < n_eff; ++st) {
      int blk = 0, slot = 0;
      if (st < kNPre) { blk = st; slot = st; }
      else if (st < kNPre + kNCore * R_eff) {
        const int cp = st - kNPre;
        blk = kNPre + (cp % kNCore);
        slot = kNPre + std::min(cp / kNCore, kNLoops - 1) * kNCore + (cp % kNCore);
      } else {
        const int coda = st - (kNPre + kNCore * R_eff);
        blk = kNPre + kNCore + coda;
        slot = kNPre + kNCore * kNLoops + coda;
      }
      const bool is_core = (st >= kNPre && st < kNPre + kNCore * R_eff);
      const bool is_cyc = (kManifoldKind != 0) && kUseProcrustes && is_core &&
                          (kNCore > 0) && (((st - kNPre) % kNCore) == 0) && (st > kNPre);
      const float* s_in = (st == 0) ? s0 : (((st & 1) == 1) ? ping.data() : pong.data());
      float* s_out = ((st & 1) == 0) ? ping.data() : pong.data();
      const float* st_in = s_in;
      if (is_cyc) {
        for (int site = 0; site < N_site; ++site) {
          for (int h = 0; h < kH; ++h) {
            const float* xh = s_in + size_t(site) * kD + h * 64;
            float* yh = bridged.data() + size_t(site) * kD + h * 64;
            const float* Uh = wb_->cyc_U_all.data() + size_t(h) * 4096u;
            for (int o = 0; o < 64; ++o) yh[o] = DotF32(xh, Uh + size_t(o) * 64u, 64);
          }
        }
        st_in = bridged.data();
      }
      if constexpr (kSplittingKind == 1) {
        RunFfnSubstep(st_in, anc.data(), mid1.data(), blk, slot, N_site, 0.5f, is_core);
        RunAttnSubstep(mid1.data(), mid2.data(), st, blk, slot, B, M, pos0, 1.0f);
        RunFfnSubstep(mid2.data(), anc.data(), s_out, blk, slot, N_site, 0.5f, is_core);
      } else {
        RunAttnSubstep(st_in, mid1.data(), st, blk, slot, B, M, pos0, 1.0f);
        RunFfnSubstep(mid1.data(), anc.data(), s_out, blk, slot, N_site, 1.0f, is_core);
      }
      last_out = s_out;
      if (st == kNPre - 1 && use_pre_anc) std::memcpy(anc.data(), s_out, size_t(N_site) * kD * sizeof(float));
    }
    std::memcpy(s_top_out, last_out, size_t(N_site) * kD * sizeof(float));
  }

  const WeightBank* wb_ = nullptr;
  int max_M_ = 64, max_loops_ = kNLoops;
  bool valid_ = false, anchor_after_prelude_ = false;
  int kv_B_ = 0, kv_M_ = 0, kv_neff_ = 0;
  size_t kv_stage_sz_ = 0u;
  std::vector<float> kv_k_, kv_v_;
  int dec_R_ = kNLoops, dec_neff_ = 1, dec_cell_m_ = 0, dec_slot_ = 0;
  std::vector<uint8_t> dec_hist_, dec_cell_toks_;
  std::vector<float> dec_base_slot_;
};

}  // namespace )";

  os << ns << "\n"
     << "}  // namespace spinor_turbo\n\n"
     << "extern \"C\" {\n"
     << "inline void* spinor_v3_" << tag << "_weight_bank_create() noexcept {\n"
     << "  return new (std::nothrow) spinor_turbo::" << ns << "::WeightBank();\n"
     << "}\n"
     << "inline int spinor_v3_" << tag << "_weight_bank_load(void* wb, const char* path, char* err_buf, size_t err_cap) noexcept {\n"
     << "  if (!wb) return -1;\n"
     << "  return static_cast<spinor_turbo::" << ns << "::WeightBank*>(wb)->LoadLlgLab(path, err_buf, err_cap) ? 0 : -2;\n"
     << "}\n"
     << "inline void spinor_v3_" << tag << "_weight_bank_destroy(void* wb) noexcept {\n"
     << "  delete static_cast<spinor_turbo::" << ns << "::WeightBank*>(wb);\n"
     << "}\n"
     << "inline void* spinor_v3_" << tag << "_eval_create(const void* wb, int max_seq_bytes, int max_loops) noexcept {\n"
     << "  if (!wb) return nullptr;\n"
     << "  auto* ev = new (std::nothrow) spinor_turbo::" << ns << "::CompiledEvaluator(*static_cast<const spinor_turbo::" << ns << "::WeightBank*>(wb), max_seq_bytes, max_loops);\n"
     << "  if (ev && !ev->IsValid()) { delete ev; return nullptr; }\n"
     << "  return ev;\n"
     << "}\n"
     << "inline void spinor_v3_" << tag << "_eval_destroy(void* ev) noexcept {\n"
     << "  delete static_cast<spinor_turbo::" << ns << "::CompiledEvaluator*>(ev);\n"
     << "}\n"
     << "inline void spinor_v3_" << tag << "_eval_prefill(void* ev, const uint8_t* tokens, int B, int T, float* logits_out, int loops_override) noexcept {\n"
     << "  if (ev) static_cast<spinor_turbo::" << ns << "::CompiledEvaluator*>(ev)->EvalPrefill(tokens, B, T, logits_out, loops_override);\n"
     << "}\n"
     << "inline void spinor_v3_" << tag << "_kv_reset(void* ev, int loops_override) noexcept {\n"
     << "  if (ev) static_cast<spinor_turbo::" << ns << "::CompiledEvaluator*>(ev)->ResetKvCache(loops_override);\n"
     << "}\n"
     << "inline void spinor_v3_" << tag << "_kv_logits(void* ev, float* logits_256_out) noexcept {\n"
     << "  if (ev) static_cast<spinor_turbo::" << ns << "::CompiledEvaluator*>(ev)->EvalCurrentByteLogits(logits_256_out);\n"
     << "}\n"
     << "inline void spinor_v3_" << tag << "_kv_commit(void* ev, uint8_t tok) noexcept {\n"
     << "  if (ev) static_cast<spinor_turbo::" << ns << "::CompiledEvaluator*>(ev)->CommitByte(tok);\n"
     << "}\n"
     << "}  // extern \"C\"\n";
  return os.str();
}

}  // namespace detail_llglab_cpu
}  // namespace spinor_turbo
