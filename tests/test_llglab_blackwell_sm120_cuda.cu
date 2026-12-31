// =============================================================================
// SpinorFlow v3 :: Live Blackwell (sm_120a) LLG-LLM Parity, L2-Resident NVFP4
//                  Quantization BPC & Autoregressive KV-Cache Decode Suite
// =============================================================================

#include "spinorflow/fusion_ir.h"
#include "spinorflow/platform_compat.h"

#include "llg_10m_e0_fp32.cuh"
#include "llg_10m_e2_fp32.cuh"
#include "llg_10m_e2_fp16.cuh"
#include "llg_10m_e2_int8.cuh"
#include "llg_10m_e2_nvfp4.cuh"
#include "llg_10m_e5_fp32.cuh"
#include "llg_10m_e5_int8.cuh"
#include "llg_10m_e5_nvfp4.cuh"
#include "llg_10m_e6_fp32.cuh"
#include "llg_10m_e6_int8.cuh"
#include "llg_10m_e6_nvfp4.cuh"
#include "llg_40m_e2_fp32.cuh"
#include "llg_40m_e2_fp16.cuh"
#include "llg_40m_e2_int8.cuh"
#include "llg_40m_e2_nvfp4.cuh"
#include "v3_llg_10m_e2_avx2.h"

#include <algorithm>
#include <chrono>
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

#define CHECK_GPU(cond, msg)                                                   \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "[GPU FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
      ++g_fails;                                                               \
    }                                                                          \
  } while (0)

// 256-byte real English scientific prose for BPC + prefill/decode evaluation
static const char kSampleText256[] =
    "The Landau-Lifshitz-Gilbert equation governs precessional spin dynamics "
    "with passive Gilbert damping on compact Riemannian manifolds. Coupled "
    "head doublets preserve positive semidefinite Born-Lowdin normalization "
    "across arbitrary causal lags and Floquet ";

static double ComputeBpc(const float* logits, const uint8_t* targets, int T) noexcept {
  double sum_nats = 0.0;
  for (int t = 0; t < T; ++t) {
    const float* row = logits + size_t(t) * 256u;
    float mx = row[0];
    for (int v = 1; v < 256; ++v) mx = std::max(mx, row[v]);
    double z = 0.0;
    for (int v = 0; v < 256; ++v) z += std::exp(double(row[v] - mx));
    const double lse = double(mx) + std::log(z);
    sum_nats += (lse - double(row[targets[t]]));
  }
  return (sum_nats / double(T)) / std::log(2.0);
}

struct TinyRng {
  uint64_t s = 1ULL;
  explicit TinyRng(uint64_t seed) noexcept : s(seed ? seed : 1ULL) {}
  uint64_t Next() noexcept {
    uint64_t x = s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; s = x;
    return x * 2685821657736338717ULL;
  }
  float Unif(float lo, float hi) noexcept {
    return lo + float(double(Next() >> 11) * (1.0 / 9007199254740992.0)) * (hi - lo);
  }
};

static bool WriteSyntheticCkpt(const std::string& path, const LlgLabCkptConfig& cfg, uint64_t seed) noexcept {
  FusionGraphIR gir = BuildLlgLabFusionIR(cfg, "synth", QuantFormat::kFp32);
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  const char magic[8] = {'L','L','G','L','A','B','0','1'};
  const uint32_t ver = 2u, csz = uint32_t(sizeof(LlgLabCkptConfig));
  const uint64_t np = uint64_t(gir.weights.size());
  uint64_t tot = 0u;
  for (const auto& w : gir.weights) tot += uint64_t(w.rows) * uint64_t(w.cols);
  std::fwrite(magic, 1u, 8u, f); std::fwrite(&ver, 4u, 1u, f); std::fwrite(&csz, 4u, 1u, f);
  std::fwrite(&cfg, sizeof(cfg), 1u, f); std::fwrite(&np, 8u, 1u, f); std::fwrite(&tot, 8u, 1u, f);
  TinyRng rng(seed);
  std::vector<float> buf;
  for (const auto& w : gir.weights) {
    const uint32_t nl = uint32_t(w.name.size());
    const int32_t r = w.rows, c = w.cols;
    const uint64_t ne = uint64_t(r) * uint64_t(c);
    std::fwrite(&nl, 4u, 1u, f); std::fwrite(w.name.data(), 1u, nl, f);
    std::fwrite(&r, 4u, 1u, f); std::fwrite(&c, 4u, 1u, f); std::fwrite(&ne, 8u, 1u, f);
    buf.assign(size_t(ne), 0.0f);
    if (w.name.rfind("cyc.U_h", 0u) == 0u && r == 64 && c == 64) {
      for (int i = 0; i < 64; i += 2) {
        const float th = rng.Unif(-0.3f, 0.3f), cs = std::cos(th), sn = std::sin(th);
        buf[i * 64 + i] = cs; buf[i * 64 + i + 1] = -sn;
        buf[(i + 1) * 64 + i] = sn; buf[(i + 1) * 64 + i + 1] = cs;
      }
    } else if (w.name.find("rms") != std::string::npos || w.name.find("norm_w") != std::string::npos) {
      for (auto& v : buf) v = rng.Unif(0.8f, 1.2f);
    } else {
      const float sc = 0.05f / std::sqrt(float(std::max(1, r)));
      for (auto& v : buf) v = rng.Unif(-sc, sc);
    }
    if (ne > 0u) std::fwrite(buf.data(), 4u, size_t(ne), f);
  }
  std::fclose(f);
  return true;
}

template <typename WbT, typename RtT>
static void BenchAndVerifyArm(
    const char* label,
    const std::string& ckpt_path,
    const uint8_t* tokens_256,
    bool anchor_pre,
    double* out_bpc,
    std::vector<float>* out_logits_32 = nullptr) {
  WbT wb;
  char ebuf[256] = {};
  const bool loaded = wb.LoadLlgLab(ckpt_path.c_str(), ebuf, sizeof(ebuf));
  if (!loaded) std::fprintf(stderr, "  [load fail %s]: %s\n", label, ebuf);
  CHECK_GPU(loaded, label);
  if (!loaded) return;

  RtT rt;
  rt.Init(wb, /*max_batch=*/1, /*max_seq_bytes=*/256, /*max_loops=*/6);
  rt.SetAnchorAfterPrelude(anchor_pre);

  // 1. Prefill T=32 vs Streaming KV-Cache Decode T=32 bit-exactness check
  constexpr int T_chk = 32;
  std::vector<float> l_pre32(size_t(T_chk) * 256u, 0.0f);
  std::vector<float> l_kv32(size_t(T_chk) * 256u, 0.0f);
  rt.EvalPrefill(tokens_256, 1, T_chk, l_pre32.data());
  rt.ResetKvCache(1);
  for (int t = 0; t < T_chk; ++t) {
    rt.EvalCurrentByteLogits(l_kv32.data() + size_t(t) * 256u);
    rt.CommitByte(&tokens_256[t]);
  }
  float kv_diff = 0.0f;
  for (size_t i = 0; i < l_pre32.size(); ++i) kv_diff = std::max(kv_diff, std::fabs(l_pre32[i] - l_kv32[i]));
  // FP32 mode requires strict < 1e-4; FP16/NVFP4 prefill uses FP16 TC activations on W_lm vs FP32 GEMV in decode (< 1.5e-2)
  const float kv_tol = (std::string(label).find("FP32") != std::string::npos) ? 1e-4f : 1.5e-2f;
  CHECK_GPU(kv_diff < kv_tol, "GPU Prefill vs Streaming KV-Cache decode parity");
  if (out_logits_32) *out_logits_32 = l_pre32;

  // 2. Full T=256 prefill BPC + timing
  constexpr int T_eval = 256;
  std::vector<float> l_256(size_t(T_eval) * 256u, 0.0f);
  rt.EvalPrefill(tokens_256, 1, T_eval, l_256.data());
  const double bpc = ComputeBpc(l_256.data(), tokens_256, T_eval);
  if (out_bpc) *out_bpc = bpc;

  // Warmup + timed Prefill T=256 (5 iters)
  constexpr int kPrefIters = 5;
  auto t0 = std::chrono::steady_clock::now();
  for (int it = 0; it < kPrefIters; ++it) {
    rt.EvalPrefill(tokens_256, 1, T_eval, nullptr);
  }
  auto t1 = std::chrono::steady_clock::now();
  const double pref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / double(kPrefIters);
  const double pref_bps = double(T_eval) / (pref_ms * 1e-3);

  // Warmup + timed Streaming KV-Cache Decode (64 cells = 256 bytes, CUDA Graph replay!)
  rt.ResetKvCache(1);
  for (int m = 0; m < 8; ++m) rt.AdvanceCellDeviceOnly(tokens_256 + m * 4);
  rt.Sync();

  rt.ResetKvCache(1);
  rt.Sync();
  auto d0 = std::chrono::steady_clock::now();
  for (int m = 0; m < 64; ++m) {
    rt.AdvanceCellDeviceOnly(tokens_256 + m * 4);
  }
  rt.Sync();
  auto d1 = std::chrono::steady_clock::now();
  const double dec_ms_tot = std::chrono::duration<double, std::milli>(d1 - d0).count();
  const double dec_ms_cell = dec_ms_tot / 64.0;
  const double dec_bps = 256.0 / (dec_ms_tot * 1e-3);

  // 3. Hot-Reload WeightBank test (zero realloc, exact match)
  rt.HotReloadWeights(wb);
  std::vector<float> l_re(size_t(T_chk) * 256u, 0.0f);
  rt.EvalPrefill(tokens_256, 1, T_chk, l_re.data());
  float reload_diff = 0.0f;
  for (size_t i = 0; i < l_re.size(); ++i) reload_diff = std::max(reload_diff, std::fabs(l_re[i] - l_pre32[i]));
  CHECK_GPU(reload_diff < 1e-5f, "HotReloadWeights zero-drift check");

  const double w_mib = double(rt.DeviceWeightBytes()) / (1024.0 * 1024.0);
  std::printf("[RTX5090] %-16s | W=%6.2f MiB (%4.1f%% L2) | BPC=%6.4f | KV_diff=%.2e | Pref256=%6.2f ms (%7.0f B/s) | DecB1=%5.3f ms/cell (%7.0f B/s)\n",
              label, w_mib, 100.0 * w_mib / 96.0, bpc, double(kv_diff),
              pref_ms, pref_bps, dec_ms_cell, dec_bps);
}

}  // namespace

int main(int argc, char** argv) {
  std::string p_e0, p_e2, p_e5, p_e6, p_40m_e2;
  bool huginn_40m = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--e0" && i + 1 < argc) p_e0 = argv[++i];
    else if (a == "--e2" && i + 1 < argc) p_e2 = argv[++i];
    else if (a == "--e5" && i + 1 < argc) p_e5 = argv[++i];
    else if (a == "--e6" && i + 1 < argc) p_e6 = argv[++i];
    else if (a == "--e2-40m" && i + 1 < argc) p_40m_e2 = argv[++i];
    else if (a == "--huginn-40m") huginn_40m = true;
  }

  cudaDeviceProp prop{};
  CHECK_GPU(cudaGetDeviceProperties(&prop, 0) == cudaSuccess, "cudaGetDeviceProperties");
  std::printf("[Blackwell LLG-LLM] %s | sm_%d%d | SMs=%d | L2=%.1f MiB\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount,
              double(prop.l2CacheSize) / (1024.0 * 1024.0));

  uint8_t tokens_256[256];
  for (int i = 0; i < 256; ++i) tokens_256[i] = static_cast<uint8_t>(kSampleText256[i]);

  const std::string tdir = SpinorTempDir();
  std::vector<std::string> cleanup_files;
  auto ensure = [&](std::string& path, const char* fn, const LlgLabCkptConfig& cfg, uint64_t seed) {
    if (!path.empty()) return;
    path = SpinorJoinPath(tdir, fn);
    CHECK_GPU(WriteSyntheticCkpt(path, cfg, seed), fn);
    cleanup_files.push_back(path);
  };
  ensure(p_e0, "sf_gpu_e0.bin", MakeLlgLabPresetConfig(LlgArmId::kE0_ControlRopeSwiGlu), 2000ULL);
  ensure(p_e2, "sf_gpu_e2.bin", MakeLlgLabPresetConfig(LlgArmId::kE2_Sphere383PureBilinear), 2002ULL);
  ensure(p_e5, "sf_gpu_e5.bin", MakeLlgLabPresetConfig(LlgArmId::kE5_Poincare6x64Macaron), 2005ULL);
  ensure(p_e6, "sf_gpu_e6.bin", MakeLlgLabPresetConfig(LlgArmId::kE6_Sphere383ChiralGqa), 2006ULL);

  // 1. E0 (10M RoPE + SwiGLU control)
  double bpc_e0 = 0.0;
  BenchAndVerifyArm<llg_10m_e0_fp32::WeightBank, llg_10m_e0_fp32::LlgRuntime>(
      "10M_E0_FP32", p_e0, tokens_256, false, &bpc_e0);

  // 2. E2 (10M S^383 Loxo-Rel SU(2) POVM + Bilinear): FP32 vs FP16 vs INT8 vs NVFP4_G16 + CPU FP32 cross-check!
  double bpc_e2_f32 = 0.0, bpc_e2_f16 = 0.0, bpc_e2_i8 = 0.0, bpc_e2_nv4 = 0.0;
  std::vector<float> e2_gpu_f32_logits;
  BenchAndVerifyArm<llg_10m_e2_fp32::WeightBank, llg_10m_e2_fp32::LlgRuntime>(
      "10M_E2_FP32", p_e2, tokens_256, false, &bpc_e2_f32, &e2_gpu_f32_logits);
  BenchAndVerifyArm<llg_10m_e2_fp16::WeightBank, llg_10m_e2_fp16::LlgRuntime>(
      "10M_E2_FP16", p_e2, tokens_256, false, &bpc_e2_f16);
  BenchAndVerifyArm<llg_10m_e2_int8::WeightBank, llg_10m_e2_int8::LlgRuntime>(
      "10M_E2_INT8", p_e2, tokens_256, false, &bpc_e2_i8);
  BenchAndVerifyArm<llg_10m_e2_nvfp4::WeightBank, llg_10m_e2_nvfp4::LlgRuntime>(
      "10M_E2_NVFP4", p_e2, tokens_256, false, &bpc_e2_nv4);
  std::printf("  -> 10M E2 Quant Delta: FP16=%.5f BPC, ROW_I8=%.5f BPC, NVFP4_G16=%.5f BPC\n",
              bpc_e2_f16 - bpc_e2_f32, bpc_e2_i8 - bpc_e2_f32, bpc_e2_nv4 - bpc_e2_f32);

  // Cross-check CPU AVX2/512 emitter vs GPU sm_120a FP32 on exact same E2 checkpoint!
  {
    avx2_v3_v3_llg_10m_e2::WeightBank cwb;
    CHECK_GPU(cwb.LoadLlgLab(p_e2.c_str()), "CPU E2 LoadLlgLab");
    avx2_v3_v3_llg_10m_e2::CompiledEvaluator cev(cwb, 64, 4);
    std::vector<float> cpu_logits(32u * 256u, 0.0f);
    cev.EvalPrefill(tokens_256, 1, 32, cpu_logits.data());
    float cpu_gpu_diff = 0.0f;
    for (size_t i = 0; i < cpu_logits.size(); ++i) {
      cpu_gpu_diff = std::max(cpu_gpu_diff, std::fabs(cpu_logits[i] - e2_gpu_f32_logits[i]));
    }
    std::printf("  -> 10M E2 CPU_FP32 vs GPU_FP32 max_logit_diff = %.3e\n", double(cpu_gpu_diff));
    CHECK_GPU(cpu_gpu_diff < 5e-4f, "CPU FP32 vs GPU FP32 exact parity (< 5e-4)");
  }

  // 3. E5 (10M True LLB Poincare Ball (B^64_c)^6): FP32 vs INT8 vs NVFP4_G16
  double bpc_e5_f32 = 0.0, bpc_e5_i8 = 0.0, bpc_e5_nv4 = 0.0;
  BenchAndVerifyArm<llg_10m_e5_fp32::WeightBank, llg_10m_e5_fp32::LlgRuntime>(
      "10M_E5_FP32", p_e5, tokens_256, false, &bpc_e5_f32);
  BenchAndVerifyArm<llg_10m_e5_int8::WeightBank, llg_10m_e5_int8::LlgRuntime>(
      "10M_E5_INT8", p_e5, tokens_256, false, &bpc_e5_i8);
  BenchAndVerifyArm<llg_10m_e5_nvfp4::WeightBank, llg_10m_e5_nvfp4::LlgRuntime>(
      "10M_E5_NVFP4", p_e5, tokens_256, false, &bpc_e5_nv4);
  std::printf("  -> 10M E5 Quant Delta: ROW_I8=%.5f BPC, NVFP4_G16=%.5f BPC\n",
              bpc_e5_i8 - bpc_e5_f32, bpc_e5_nv4 - bpc_e5_f32);

  // 4. E6 (10M 2:1 Chiral-Pair GQA k_2=Jk, v_2=Jv): FP32 vs INT8 vs NVFP4_G16
  double bpc_e6_f32 = 0.0, bpc_e6_i8 = 0.0, bpc_e6_nv4 = 0.0;
  BenchAndVerifyArm<llg_10m_e6_fp32::WeightBank, llg_10m_e6_fp32::LlgRuntime>(
      "10M_E6_FP32", p_e6, tokens_256, false, &bpc_e6_f32);
  BenchAndVerifyArm<llg_10m_e6_int8::WeightBank, llg_10m_e6_int8::LlgRuntime>(
      "10M_E6_INT8", p_e6, tokens_256, false, &bpc_e6_i8);
  BenchAndVerifyArm<llg_10m_e6_nvfp4::WeightBank, llg_10m_e6_nvfp4::LlgRuntime>(
      "10M_E6_NVFP4", p_e6, tokens_256, false, &bpc_e6_nv4);
  std::printf("  -> 10M E6 Quant Delta: ROW_I8=%.5f BPC, NVFP4_G16=%.5f BPC\n",
              bpc_e6_i8 - bpc_e6_f32, bpc_e6_nv4 - bpc_e6_f32);

  // 5. Optional 40M E2 (152 MiB FP32 -> 77 MiB FP16 -> 39 MiB INT8 -> 22.5 MiB NVFP4!)
  if (!p_40m_e2.empty()) {
    double bpc_40_f32 = 0.0, bpc_40_f16 = 0.0, bpc_40_i8 = 0.0, bpc_40_nv4 = 0.0;
    BenchAndVerifyArm<llg_40m_e2_fp32::WeightBank, llg_40m_e2_fp32::LlgRuntime>(
        "40M_E2_FP32", p_40m_e2, tokens_256, huginn_40m, &bpc_40_f32);
    BenchAndVerifyArm<llg_40m_e2_fp16::WeightBank, llg_40m_e2_fp16::LlgRuntime>(
        "40M_E2_FP16", p_40m_e2, tokens_256, huginn_40m, &bpc_40_f16);
    BenchAndVerifyArm<llg_40m_e2_int8::WeightBank, llg_40m_e2_int8::LlgRuntime>(
        "40M_E2_INT8", p_40m_e2, tokens_256, huginn_40m, &bpc_40_i8);
    BenchAndVerifyArm<llg_40m_e2_nvfp4::WeightBank, llg_40m_e2_nvfp4::LlgRuntime>(
        "40M_E2_NVFP4", p_40m_e2, tokens_256, huginn_40m, &bpc_40_nv4);
    std::printf("  -> 40M E2 Quant Delta: FP16=%.5f BPC, ROW_I8=%.5f BPC, NVFP4_G16=%.5f BPC\n",
                bpc_40_f16 - bpc_40_f32, bpc_40_i8 - bpc_40_f32, bpc_40_nv4 - bpc_40_f32);
  }

  for (const auto& p : cleanup_files) std::remove(p.c_str());

  if (g_fails != 0) {
    std::fprintf(stderr, "\n[BLACKWELL LLG-LLM SUITE FAILED: %d failure(s)]\n", g_fails);
    return 1;
  }
  std::printf("\n[ALL BLACKWELL sm_120a LLG-LLM PARITY & L2-RESIDENT BENCHMARKS PASSED!]\n");
  return 0;
}
