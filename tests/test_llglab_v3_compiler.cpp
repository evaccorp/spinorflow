// =============================================================================
// SpinorFlow v3 :: LLG-LLM (`LLGLAB01` v2) Standalone Compiler, Importer,
//                  Autotuner, CPU Prefill & Streaming KV-Cache Parity Suite
//                  (-fno-exceptions -fno-rtti -Wall -Wextra -Wpedantic -Werror)
// =============================================================================

#include "spinorflow/codegen_avx2_cpp.h"
#include "spinorflow/codegen_ptx_cpp.h"
#include "spinorflow/fusion_ir.h"
#include "spinorflow/platform_compat.h"
#include "spinorflow/schedule_autotuner.h"

#include "v3_llg_10m_e0_avx2.h"
#include "v3_llg_10m_e2_avx2.h"
#include "v3_llg_10m_e5_avx2.h"
#include "v3_llg_10m_e6_avx2.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace spinor_turbo;

static int g_fails = 0;

#define CHECK_TRUE(cond, msg)                                                  \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));   \
      ++g_fails;                                                               \
    }                                                                          \
  } while (0)

// Deterministic PRNG for synthetic LLGLAB01 v2 checkpoints (zero std::random overhead)
struct TinyRng {
  uint64_t s = 0x9E3779B97F4A7C15ULL;
  explicit TinyRng(uint64_t seed) noexcept : s(seed ? seed : 1ULL) {}
  uint64_t NextU64() noexcept {
    uint64_t x = s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    s = x;
    return x * 2685821657736338717ULL;
  }
  float Uniform(float lo, float hi) noexcept {
    const double u = double(NextU64() >> 11) * (1.0 / 9007199254740992.0);
    return lo + float(u) * (hi - lo);
  }
};

static bool WriteSyntheticLlgLabCkpt(const std::string& path,
                                     const LlgLabCkptConfig& cfg,
                                     uint64_t seed) noexcept {
  FusionGraphIR gir = BuildLlgLabFusionIR(cfg, "synth_llg", QuantFormat::kFp32);
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;

  const char magic[8] = {'L', 'L', 'G', 'L', 'A', 'B', '0', '1'};
  const uint32_t ver = 2u;
  const uint32_t cfg_sz = static_cast<uint32_t>(sizeof(LlgLabCkptConfig));
  const uint64_t num_params = static_cast<uint64_t>(gir.weights.size());
  uint64_t total_numel = 0u;
  for (const auto& w : gir.weights) {
    total_numel += uint64_t(w.rows) * uint64_t(w.cols);
  }

  std::fwrite(magic, 1u, 8u, f);
  std::fwrite(&ver, sizeof(ver), 1u, f);
  std::fwrite(&cfg_sz, sizeof(cfg_sz), 1u, f);
  std::fwrite(&cfg, sizeof(cfg), 1u, f);
  std::fwrite(&num_params, sizeof(num_params), 1u, f);
  std::fwrite(&total_numel, sizeof(total_numel), 1u, f);

  TinyRng rng(seed);
  std::vector<float> buf;
  for (const auto& w : gir.weights) {
    const uint32_t nlen = static_cast<uint32_t>(w.name.size());
    const int32_t r = static_cast<int32_t>(w.rows);
    const int32_t c = static_cast<int32_t>(w.cols);
    const uint64_t ne = uint64_t(r) * uint64_t(c);
    std::fwrite(&nlen, sizeof(nlen), 1u, f);
    std::fwrite(w.name.data(), 1u, nlen, f);
    std::fwrite(&r, sizeof(r), 1u, f);
    std::fwrite(&c, sizeof(c), 1u, f);
    std::fwrite(&ne, sizeof(ne), 1u, f);

    buf.assign(size_t(ne), 0.0f);
    if (w.name.rfind("cyc.U_h", 0u) == 0u && r == 64 && c == 64) {
      // Exact orthogonal SO(64) Givens-rotated block diagonal matrix
      for (int i = 0; i < 64; i += 2) {
        const float th = rng.Uniform(-0.3f, 0.3f);
        const float cs = std::cos(th), sn = std::sin(th);
        buf[size_t(i) * 64u + size_t(i)] = cs;
        buf[size_t(i) * 64u + size_t(i + 1)] = -sn;
        buf[size_t(i + 1) * 64u + size_t(i)] = sn;
        buf[size_t(i + 1) * 64u + size_t(i + 1)] = cs;
      }
    } else if (w.name == "uv.s_bos") {
      float sq = 0.0f;
      for (size_t i = 0; i < size_t(ne); ++i) {
        buf[i] = rng.Uniform(-1.0f, 1.0f);
        sq += buf[i] * buf[i];
      }
      const float scale = (cfg.manifold == LlgManifoldKind::kPoincareBall)
                              ? (cfg.poincare_stem_scale * std::sqrt(float(cfg.n_heads)))
                              : 1.0f;
      const float inv = scale / std::sqrt(sq + 1e-12f);
      for (size_t i = 0; i < size_t(ne); ++i) buf[i] *= inv;
    } else if (w.name.find("rms") != std::string::npos ||
               w.name.find("norm_w") != std::string::npos) {
      for (size_t i = 0; i < size_t(ne); ++i) buf[i] = rng.Uniform(0.8f, 1.2f);
    } else if (w.name.find("raw_") != std::string::npos) {
      for (size_t i = 0; i < size_t(ne); ++i) buf[i] = rng.Uniform(-0.4f, 0.4f);
    } else {
      const float sc = 0.05f / std::sqrt(float(std::max(1, r)));
      for (size_t i = 0; i < size_t(ne); ++i) buf[i] = rng.Uniform(-sc, sc);
    }
    if (ne > 0u) std::fwrite(buf.data(), sizeof(float), size_t(ne), f);
  }
  std::fclose(f);
  return true;
}

template <typename WeightBankT, typename EvalT>
static void VerifyArmPrefillVsKvDecode(
    const char* arm_label,
    const LlgLabCkptConfig& cfg,
    const std::string& ckpt_path,
    uint64_t seed) noexcept {
  CHECK_TRUE(WriteSyntheticLlgLabCkpt(ckpt_path, cfg, seed), "write synthetic LLGLAB01 ckpt");

  // 1. Verify binary importer + Blackwell sm_120a fusion planner
  FusionGraphIR imp_gir;
  std::string err;
  CHECK_TRUE(ImportLlgLabBinaryToFusionIR(ckpt_path.c_str(), imp_gir, QuantFormat::kNvfp4G16, &err),
             "ImportLlgLabBinaryToFusionIR");
  if (!err.empty()) {
    std::fprintf(stderr, "  [import err %s]: %s\n", arm_label, err.c_str());
  }
  const GeneralFusionPlan plan = PlanGeneralFusionGraph(imp_gir, "sm_120a", "avx512_vnni", 101376u, 65536u);
  CHECK_TRUE(plan.verdict == "PASS", "PlanGeneralFusionGraph PASS on sm_120a");
  CHECK_TRUE(plan.deployed_payload_bytes < 96u * 1024u * 1024u, "NVFP4 payload fits RTX 5090 96 MiB L2");

  // 2. Load into compiled zero-exception CPU WeightBank
  WeightBankT wb;
  char ebuf[256] = {};
  const bool ok = wb.LoadLlgLab(ckpt_path.c_str(), ebuf, sizeof(ebuf));
  if (!ok) std::fprintf(stderr, "  [load err %s]: %s\n", arm_label, ebuf);
  CHECK_TRUE(ok, "WeightBank::LoadLlgLab");

  // 3. Compare full parallel EvalPrefill(T=12 bytes, M=3 cells) vs streaming byte-by-byte KV decode!
  constexpr int T = 12;
  const uint8_t tokens[T] = {'S', 'p', 'i', 'n', 'o', 'r', 'F', 'l', 'o', 'w', 'v', '3'};
  std::vector<float> prefill_logits(size_t(T) * 256u, 0.0f);
  std::vector<float> kv_logits(size_t(T) * 256u, 0.0f);

  EvalT ev(wb, 64, 4);
  CHECK_TRUE(ev.IsValid(), "CompiledEvaluator::IsValid");
  ev.EvalPrefill(tokens, /*B=*/1, T, prefill_logits.data());

  ev.ResetKvCache();
  for (int t = 0; t < T; ++t) {
    ev.EvalCurrentByteLogits(kv_logits.data() + size_t(t) * 256u);
    ev.CommitByte(tokens[t]);
  }

  float max_diff = 0.0f;
  float max_abs = 0.0f;
  bool all_finite = true;
  for (size_t i = 0; i < prefill_logits.size(); ++i) {
    if (!std::isfinite(prefill_logits[i]) || !std::isfinite(kv_logits[i])) all_finite = false;
    max_abs = std::max(max_abs, std::fabs(prefill_logits[i]));
    max_diff = std::max(max_diff, std::fabs(prefill_logits[i] - kv_logits[i]));
  }
  CHECK_TRUE(all_finite, "all prefill & KV logits finite");
  CHECK_TRUE(max_abs > 1e-4f, "logits non-trivial");
  CHECK_TRUE(max_diff < 1e-4f, "streaming KV decode matches parallel EvalPrefill (< 1e-4)");

  // 4. Verify Floquet loop extrapolation (R = 4 vs default R = 3)
  std::vector<float> prefill_r4(size_t(T) * 256u, 0.0f);
  std::vector<float> kv_r4(size_t(T) * 256u, 0.0f);
  ev.EvalPrefill(tokens, 1, T, prefill_r4.data(), /*loops_override=*/4);
  ev.ResetKvCache(/*loops_override=*/4);
  for (int t = 0; t < T; ++t) {
    ev.EvalCurrentByteLogits(kv_r4.data() + size_t(t) * 256u);
    ev.CommitByte(tokens[t]);
  }
  float max_diff_r4 = 0.0f;
  for (size_t i = 0; i < prefill_r4.size(); ++i) {
    max_diff_r4 = std::max(max_diff_r4, std::fabs(prefill_r4[i] - kv_r4[i]));
  }
  CHECK_TRUE(max_diff_r4 < 1e-4f, "loop extrapolation R=4 prefill vs KV decode matches (< 1e-4)");

  std::printf("[LLG-CPU PASS] %-8s | params=%zu nvfp4=%.2f MiB | prefill_vs_kv=%.2e (R=4: %.2e)\n",
              arm_label, plan.deployed_params,
              double(plan.deployed_payload_bytes) / (1024.0 * 1024.0),
              double(max_diff), double(max_diff_r4));
  std::remove(ckpt_path.c_str());
}

}  // namespace

int main() {
  // 1. Test ALL 10M & 40M presets through Fusion IR, Blackwell sm_120a Planner, Autotuner, and PTX Emitter
  const char* presets[] = {
      "llg_10m_e0", "llg_10m_e1", "llg_10m_e2", "llg_10m_e3",
      "llg_10m_e4", "llg_10m_e5", "llg_10m_e6", "llg_10m_e6_naive",
      "llg_40m_e0", "llg_40m_e2", "llg_40m_e5", "llg_40m_e6",
  };
  for (const char* pname : presets) {
    FusionGraphIR gir;
    CHECK_TRUE(BuildLlgLabPresetFusionIR(pname, gir, QuantFormat::kNvfp4G16), "BuildLlgLabPresetFusionIR");
    GeneralFusionPlan plan = PlanGeneralFusionGraph(gir, "sm_120a", "avx512_vnni", 101376u, 65536u);
    CHECK_TRUE(plan.verdict == "PASS", "LLG preset planner PASS on sm_120a");
    CHECK_TRUE(plan.deployed_payload_bytes < 48u * 1024u * 1024u, "10M/40M NVFP4 payload < 48 MiB (half of RTX 5090 L2)");

    AutotuneConfig acfg;
    acfg.max_candidates = 1024u;
    AutotuneResult ares = AutotuneFusionSchedule(gir, plan, acfg);
    CHECK_TRUE(ares.found_valid, "AutotuneFusionSchedule valid on LLG preset");

    // Emit PTX header for fp32, fp16, nvfp4 modes and check key emitted symbols
    for (const char* dm : {"fp32", "fp16", "nvfp4"}) {
      std::string ptx_code, err;
      CHECK_TRUE(EmitPtxCudaFromFusionPlan(gir, plan, ptx_code, pname, dm, &err), "EmitPtxCudaFromFusionPlan");
      CHECK_TRUE(ptx_code.find("PtxMmaM16N8K64_NVFP4") != std::string::npos, "sm_120a NVFP4 MMA emitted");
      CHECK_TRUE(ptx_code.find("k_gemv_nvfp4_g16") != std::string::npos, "L2 NVFP4 GEMV emitted");
      CHECK_TRUE(ptx_code.find("k_attn_loxo_su2_kv") != std::string::npos, "SU(2) POVM KV attn emitted");
      CHECK_TRUE(ptx_code.find("k_poincare_ball_fwd_d64") != std::string::npos, "Poincare True LLB emitted");
      CHECK_TRUE(ptx_code.find("HotReloadWeights") != std::string::npos, "HotReloadWeights API emitted");
    }
    std::printf("[LLG-PLAN PASS] %-16s | params=%8zu | NVFP4=%.2f MiB (%.1f%% of 96 MiB L2)\n",
                pname, plan.deployed_params,
                double(plan.deployed_payload_bytes) / (1024.0 * 1024.0),
                100.0 * double(plan.deployed_payload_bytes) / (96.0 * 1024.0 * 1024.0));
  }

  // 2. End-to-End Synthetic LLGLAB01 Binary Import -> Compiled Zero-Exception CPU Execution -> Prefill vs KV-Cache Parity
  const std::string tdir = SpinorTempDir();
  VerifyArmPrefillVsKvDecode<avx2_v3_v3_llg_10m_e0::WeightBank, avx2_v3_v3_llg_10m_e0::CompiledEvaluator>(
      "10M_E0", MakeLlgLabPresetConfig(LlgArmId::kE0_ControlRopeSwiGlu),
      SpinorJoinPath(tdir, "sf_v3_synth_e0.bin"), 1001ULL);

  VerifyArmPrefillVsKvDecode<avx2_v3_v3_llg_10m_e2::WeightBank, avx2_v3_v3_llg_10m_e2::CompiledEvaluator>(
      "10M_E2", MakeLlgLabPresetConfig(LlgArmId::kE2_Sphere383PureBilinear),
      SpinorJoinPath(tdir, "sf_v3_synth_e2.bin"), 1002ULL);

  VerifyArmPrefillVsKvDecode<avx2_v3_v3_llg_10m_e5::WeightBank, avx2_v3_v3_llg_10m_e5::CompiledEvaluator>(
      "10M_E5", MakeLlgLabPresetConfig(LlgArmId::kE5_Poincare6x64Macaron),
      SpinorJoinPath(tdir, "sf_v3_synth_e5.bin"), 1005ULL);

  VerifyArmPrefillVsKvDecode<avx2_v3_v3_llg_10m_e6::WeightBank, avx2_v3_v3_llg_10m_e6::CompiledEvaluator>(
      "10M_E6", MakeLlgLabPresetConfig(LlgArmId::kE6_Sphere383ChiralGqa),
      SpinorJoinPath(tdir, "sf_v3_synth_e6.bin"), 1006ULL);

  // 3. Verify extern "C" C ABI boundary on E2
  {
    const std::string p = SpinorJoinPath(tdir, "sf_v3_synth_e2_cabi.bin");
    CHECK_TRUE(WriteSyntheticLlgLabCkpt(p, MakeLlgLabPresetConfig(LlgArmId::kE2_Sphere383PureBilinear), 7777ULL), "write C ABI ckpt");
    void* wb = spinor_v3_v3_llg_10m_e2_weight_bank_create();
    CHECK_TRUE(wb != nullptr, "C ABI weight_bank_create");
    char err[128] = {};
    CHECK_TRUE(spinor_v3_v3_llg_10m_e2_weight_bank_load(wb, p.c_str(), err, sizeof(err)) == 0, "C ABI weight_bank_load");
    void* ev = spinor_v3_v3_llg_10m_e2_eval_create(wb, 32, 3);
    CHECK_TRUE(ev != nullptr, "C ABI eval_create");
    const uint8_t toks[8] = {65, 66, 67, 68, 69, 70, 71, 72};
    float l_pre[8 * 256] = {};
    float l_kv[8 * 256] = {};
    spinor_v3_v3_llg_10m_e2_eval_prefill(ev, toks, 1, 8, l_pre, -1);
    spinor_v3_v3_llg_10m_e2_kv_reset(ev, -1);
    for (int t = 0; t < 8; ++t) {
      spinor_v3_v3_llg_10m_e2_kv_logits(ev, l_kv + t * 256);
      spinor_v3_v3_llg_10m_e2_kv_commit(ev, toks[t]);
    }
    float md = 0.0f;
    for (int i = 0; i < 8 * 256; ++i) md = std::max(md, std::fabs(l_pre[i] - l_kv[i]));
    CHECK_TRUE(md < 1e-4f, "C ABI prefill vs KV decode exact parity");
    spinor_v3_v3_llg_10m_e2_eval_destroy(ev);
    spinor_v3_v3_llg_10m_e2_weight_bank_destroy(wb);
    std::remove(p.c_str());
  }

  if (g_fails != 0) {
    std::fprintf(stderr, "\n[LLGLAB V3 COMPILER SUITE FAILED: %d failure(s)]\n", g_fails);
    return 1;
  }
  std::printf("\n[ALL LLGLAB V3 COMPILER, IMPORTER & CPU KV-DECODE TESTS PASSED!]\n");
  return 0;
}
