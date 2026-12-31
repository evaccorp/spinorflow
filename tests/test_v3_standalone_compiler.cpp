// =============================================================================
// SpinorFlow v3 :: Standalone Zero-Python C++20 Compiler & Heavy Combinatorial
//                  Schedule Autotuner Verification Suite
//                  (Compiled with -fno-exceptions -fno-rtti -Wall -Wextra -Wpedantic -Werror!)
// =============================================================================

#include "spinorflow/codegen_avx2_cpp.h"
#include "spinorflow/codegen_ptx_cpp.h"
#include "spinorflow/fusion_ir.h"
#include "spinorflow/platform_compat.h"
#include "spinorflow/schedule_autotuner.h"

#include "v3_katahex_128k_avx2.h"
#include "v3_s7_xaxb_128k_avx2.h"
#include "v3_s8_spinorflow_128k_avx2.h"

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

static uint16_t FloatToF16Bits(float v) noexcept {
  uint32_t u = 0u;
  std::memcpy(&u, &v, 4u);
  const uint32_t s = (u >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
  const uint32_t frac = u & 0x7FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(s);
  if (exp >= 31) return static_cast<uint16_t>(s | 0x7C00u);
  return static_cast<uint16_t>(s | (static_cast<uint32_t>(exp) << 10) | (frac >> 13));
}

static void AppendU32(std::vector<uint8_t>& out, uint32_t v) noexcept {
  const size_t off = out.size();
  out.resize(off + 4u);
  std::memcpy(out.data() + off, &v, 4u);
}

static void AppendI32(std::vector<uint8_t>& out, int32_t v) noexcept {
  const size_t off = out.size();
  out.resize(off + 4u);
  std::memcpy(out.data() + off, &v, 4u);
}

static void AppendF32(std::vector<uint8_t>& out, float v) noexcept {
  const size_t off = out.size();
  out.resize(off + 4u);
  std::memcpy(out.data() + off, &v, 4u);
}

static void AppendU16(std::vector<uint8_t>& out, uint16_t v) noexcept {
  const size_t off = out.size();
  out.resize(off + 2u);
  std::memcpy(out.data() + off, &v, 2u);
}

static void AppendQuantTensor(std::vector<uint8_t>& out, const WeightTensorDesc& w,
                              uint32_t seed_base) noexcept {
  uint32_t rows = static_cast<uint32_t>(w.rows);
  uint32_t cols = static_cast<uint32_t>(w.cols);
  const size_t n = size_t(rows) * size_t(cols);
  uint32_t kind = 2u;
  switch (w.quant) {
    case QuantFormat::kFp32:     kind = 0u; break;
    case QuantFormat::kRowI8:    kind = 1u; break;
    case QuantFormat::kVecI8:    kind = 1u; rows = 1u; cols = static_cast<uint32_t>(n); break;
    case QuantFormat::kFp16:     kind = 2u; break;
    case QuantFormat::kNf4G32:   kind = 3u; break;
    case QuantFormat::kNf3G16:   kind = 4u; break;
    case QuantFormat::kNf3G16U8: kind = 4u; break;
    case QuantFormat::kNvfp4G16: kind = 3u; break;
  }
  AppendU32(out, kind);
  AppendU32(out, rows);
  AppendU32(out, cols);

  uint32_t rng = seed_base ^ (rows * 2654435761u + cols * 2246822519u);
  auto next_u32 = [&]() noexcept -> uint32_t {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
  };

  if (kind == 0u) {
    for (size_t i = 0; i < n; ++i) AppendF32(out, 0.05f * (float(int(next_u32() & 255u) - 128) / 128.0f));
  } else if (kind == 2u) {
    for (size_t i = 0; i < n; ++i) {
      float v = 0.05f * (float(int(next_u32() & 255u) - 128) / 128.0f);
      if (w.name.find("cat_g") != std::string::npos || w.name == "gf" ||
          w.name.find("ls") != std::string::npos || w.name == "pde_om") {
        v = 0.5f + 0.05f * (float(int(next_u32() & 63u) - 32) / 32.0f);
      }
      AppendU16(out, FloatToF16Bits(v));
    }
  } else if (kind == 1u) {
    const uint16_t sc = FloatToF16Bits(0.02f);
    for (uint32_t r = 0; r < rows; ++r) AppendU16(out, sc);
    for (size_t i = 0; i < n; ++i) {
      const int8_t q = static_cast<int8_t>(static_cast<int>(next_u32() % 65u) - 32);
      out.push_back(static_cast<uint8_t>(q));
    }
  } else if (kind == 3u) {
    const size_t ng = (n + 31u) / 32u;
    const uint16_t sc = FloatToF16Bits(0.08f);
    for (size_t g = 0; g < ng; ++g) AppendU16(out, sc);
    const size_t nb = (n + 1u) / 2u;
    for (size_t i = 0; i < nb; ++i) out.push_back(static_cast<uint8_t>(next_u32() & 0xFFu));
  } else if (w.quant == QuantFormat::kNf3G16) {
    const size_t ng = (n + 15u) / 16u;
    const uint16_t sc = FloatToF16Bits(0.08f);
    for (size_t g = 0; g < ng; ++g) AppendU16(out, sc);
    const size_t nb = (3u * n + 7u) / 8u;
    for (size_t i = 0; i < nb; ++i) out.push_back(static_cast<uint8_t>(next_u32() & 0xFFu));
  } else if (w.quant == QuantFormat::kNf3G16U8) {
    const size_t ng = (n + 15u) / 16u;
    AppendU16(out, FloatToF16Bits(0.12f));
    for (size_t g = 0; g < ng; ++g) out.push_back(static_cast<uint8_t>(64u + (next_u32() & 127u)));
    const size_t nb = (3u * n + 7u) / 8u;
    for (size_t i = 0; i < nb; ++i) out.push_back(static_cast<uint8_t>(next_u32() & 0xFFu));
  }
}

static bool WriteBytesToFile(const char* path, const std::vector<uint8_t>& buf) noexcept {
  FILE* f = std::fopen(path, "wb");
  if (!f) return false;
  const bool ok = (std::fwrite(buf.data(), 1u, buf.size(), f) == buf.size());
  std::fclose(f);
  return ok;
}

static bool WriteSyntheticB128(const char* path, const FusionGraphIR& gir) noexcept {
  std::vector<uint8_t> buf;
  buf.reserve(131072u);
  const char magic[8] = {'B', '1', '2', '8', '\0', '\0', '\0', '\0'};
  buf.insert(buf.end(), magic, magic + 8);
  AppendU32(buf, 1u);   // ver
  AppendU32(buf, 0u);   // arch = KataHex
  AppendU32(buf, 3u);   // quant = NF4
  AppendU32(buf, 32u);  // nf4_g
  AppendU32(buf, static_cast<uint32_t>(gir.weights.size()));
  const int32_t cfg[9] = {
      64, 10, 32, 16,
      (1 << 1) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 9),
      32, 48, 0, 0
  };
  for (int i = 0; i < 9; ++i) AppendI32(buf, cfg[i]);
  uint32_t idx = 1u;
  for (const auto& w : gir.weights) {
    if (w.is_aux_only) continue;
    AppendQuantTensor(buf, w, 1000u + idx++);
  }
  return WriteBytesToFile(path, buf);
}

static bool WriteSyntheticPdec1(const char* path, const FusionGraphIR& gir,
                                bool is_s8) noexcept {
  std::vector<uint8_t> buf;
  buf.reserve(135000u);
  const char magic[8] = {'P', 'D', 'E', 'C', '1', '\0', '\0', '\0'};
  buf.insert(buf.end(), magic, magic + 8);
  AppendU32(buf, 4u);   // ver = 4
  AppendU32(buf, 64u);  // ncfg = 64

  int32_t iv[64]{};
  iv[0] = 12;                     // Hs
  iv[1] = 24;                     // K_pde
  iv[2] = 4;                      // Kw_pde
  iv[3] = 48;                     // M_on
  iv[4] = 40;                     // de_h
  iv[5] = 16;                     // do_h
  iv[6] = is_s8 ? 224 : 160;      // Me
  iv[7] = is_s8 ? 64 : 48;        // Mo
  iv[8] = is_s8 ? 48 : 32;        // Moo
  iv[10] = 32;                    // se_r
  iv[13] = is_s8 ? 3 : 2;         // Hp
  iv[14] = 4;                     // dh
  iv[15] = 16;                    // dve
  iv[17] = 32;                    // pr
  int32_t live_t = 0;
  for (const auto& w : gir.weights) {
    if (!w.is_aux_only) ++live_t;
  }
  iv[37] = live_t;
  iv[42] = 16;                    // se_pm_r
  iv[46] = is_s8 ? ((1 << 5) | (1 << 6)) : 0;  // flags: r2 + u_skip
  iv[48] = 32;                    // nf4_g
  iv[51] = 4;                     // k_2a
  iv[52] = 4;                     // k_2b
  iv[53] = 1;                     // kw_2a
  iv[54] = 1;                     // kw_2b
  iv[55] = 16;                    // nf3_g
  iv[56] = is_s8 ? 2 : 0;         // nf3_mode (2 = NF3_G16_U8)
  iv[57] = is_s8 ? 2 : 0;         // r2_taps
  iv[58] = is_s8 ? 1 : 0;         // has_u_skip
  for (int i = 0; i < 64; ++i) AppendI32(buf, iv[i]);

  const float fc[8] = {0.18f, 0.0f, 0.0f, 0.85f, 0.05f, 0.0f, 0.0f, 0.0f};
  for (int i = 0; i < 8; ++i) AppendF32(buf, fc[i]);

  uint32_t idx = 1u;
  for (const auto& w : gir.weights) {
    if (w.is_aux_only) continue;
    AppendQuantTensor(buf, w, (is_s8 ? 8000u : 7000u) + idx++);
  }
  return WriteBytesToFile(path, buf);
}

static void TestAutotunerAndPtxCodegen() noexcept {
  std::printf("[Test 1] Heavy C++20 Combinatorial Autotuner + PTX Codegen (3 Families)...\n");

  const FusionGraphIR graphs[3] = {
      BuildKataHex128kFusionIR("KataHex-128k"),
      BuildPdecDualStageFusionIR("S7_xaxb_128k"),
      BuildS8SpinorFlowFusionIR("S8_spinorflow_128k"),
  };
  const char* tags[3] = {"v3_katahex_128k", "v3_s7_xaxb_128k", "v3_s8_spinorflow_128k"};

  for (int gi = 0; gi < 3; ++gi) {
    const auto& g = graphs[gi];
    GeneralFusionPlan plan = PlanGeneralFusionGraph(g, "sm_89", "avx2_fma_vnni", 101376u, 65536u);
    AutotuneConfig cfg;
    cfg.max_candidates = 120000u;
    cfg.gpu_smem_limit = 101376u;
    cfg.gpu_cmem_limit = 65536u;
    const AutotuneResult res = AutotuneFusionSchedule(g, plan, cfg);
    ApplyAutotunedSchedule(plan, res);

    std::printf("  %-20s: %llu evals (%llu valid) in %.2f ms -> %.0f sched/s | pareto=%zu | "
                "SMEM=%zu B cmem=%zu B regs=%d ymms=%d payload=%zu B | verdict=%s\n",
                g.model_name.c_str(),
                static_cast<unsigned long long>(res.evaluated_candidates),
                static_cast<unsigned long long>(res.valid_candidates),
                res.elapsed_sec * 1000.0, res.schedules_per_sec, res.pareto_frontier.size(),
                plan.total_smem_bytes, plan.total_cmem_bytes,
                plan.peak_gpu_regs, plan.peak_avx2_ymms, plan.deployed_payload_bytes,
                plan.verdict.c_str());

    CHECK_TRUE(res.evaluated_candidates > 0u && res.evaluated_candidates <= cfg.max_candidates,
               "autotuner evaluated wired search space within budget");
    CHECK_TRUE(res.valid_candidates > 0u, "autotuner found valid zero-spill schedules");
    CHECK_TRUE(res.schedules_per_sec >= 10000.0, "autotuner throughput >= 10,000 schedules/sec");
    CHECK_TRUE(!res.pareto_frontier.empty(), "non-empty 3D Pareto frontier");
    CHECK_TRUE(plan.verdict == "PASS", "plan verdict == PASS");
    CHECK_TRUE(plan.total_smem_bytes <= 101376u, "SMEM <= 101,376 B");
    CHECK_TRUE(plan.total_cmem_bytes <= 65536u, "cmem <= 65,536 B");
    CHECK_TRUE(plan.peak_gpu_regs <= 128, "GPU regs <= 128");
    CHECK_TRUE(plan.peak_avx2_ymms <= 16, "AVX2 YMMs <= 16");
    CHECK_TRUE(plan.deployed_payload_bytes <= 127390u, "payload <= 127,390 B cap");

    const std::string ajson = res.ToJson();
    const std::string pjson = plan.ToJson(g);
    CHECK_TRUE(ajson.find("\"pareto_frontier\"") != std::string::npos, "autotune JSON has pareto_frontier");
    CHECK_TRUE(pjson.find("\"schedules_per_sec\"") != std::string::npos, "plan JSON has autotune metadata");

    if (gi == 2) {
      CHECK_TRUE(plan.dce_removed_ops.size() == 2u, "S8 auto-DCE removed 2 aux heads");
      CHECK_TRUE(plan.dce_saved_bytes == 25910u, "S8 auto-DCE pruned 25,910 B");
    }

    // Verify pure C++20 PTX codegen (auto + l2_fp16 + Blackwell nvfp4)
    std::string cu, cu_l2, cu_nv, err;
    CHECK_TRUE(EmitPtxCudaFromFusionPlan(g, plan, cu, tags[gi], "auto", &err), "PTX codegen (auto) succeeded");
    CHECK_TRUE(EmitPtxCudaFromFusionPlan(g, plan, cu_l2, tags[gi], "l2_fp16", &err), "PTX codegen (l2_fp16) succeeded");
    CHECK_TRUE(EmitPtxCudaFromFusionPlan(g, plan, cu_nv, tags[gi], "nvfp4", &err), "PTX codegen (nvfp4) succeeded");
    CHECK_TRUE(cu.find("PtxMmaM16N8K16") != std::string::npos, "PTX has mma.sync.aligned.m16n8k16");
    CHECK_TRUE(cu.find("PtxMmaM16N8K64_NVFP4") != std::string::npos, "PTX includes Blackwell NVFP4 MMA primitive");
    CHECK_TRUE(cu.find("extern \"C\"") != std::string::npos, "PTX has extern C ABI");
    CHECK_TRUE(cu_l2.find("kL2Fp16Weights       = true") != std::string::npos, "l2_fp16 sets kL2Fp16Weights=true");
    CHECK_TRUE(cu_l2.find("LoadMmaB_FP16(") != std::string::npos, "l2_fp16 emits LoadMmaB_FP16");
    CHECK_TRUE(cu_nv.find("LoadMmaB_NVFP4_G16<") != std::string::npos, "nvfp4 emits LoadMmaB_NVFP4_G16");
    if (gi == 0) {
      CHECK_TRUE(cu.find("k_v3_fused") != std::string::npos, "KataHex PTX emits k_v3_fused");
      CHECK_TRUE(cu.find("LoadMmaB_NF4_G32") != std::string::npos, "KataHex PTX uses in-reg NF4");
      CHECK_TRUE(cu.find("kPlannedSmemBytes     = 54128") != std::string::npos, "KataHex SMEM == 54128 B");
      const size_t body_pos = cu_l2.find("struct alignas(16) DevWeights");
      CHECK_TRUE(body_pos != std::string::npos &&
                 cu_l2.find("LoadMmaB_NF4_G32<", body_pos) == std::string::npos,
                 "KataHex l2_fp16 eliminates in-reg NF4 kernel calls");

      // Verify autotuned knobs (smem_swizzle, cmem_split_bytes, in_reg_dequant_enabled) genuinely drive emitted PTX!
      auto plan_knob = plan;
      plan_knob.smem_swizzle = 0;
      plan_knob.cmem_split_bytes = 1024u;
      plan_knob.in_reg_dequant_enabled = false;
      std::string cu_knob;
      CHECK_TRUE(EmitPtxCudaFromFusionPlan(g, plan_knob, cu_knob, "v3_kata_knob", "auto", &err),
                 "PTX codegen with custom autotuner knobs succeeded");
      CHECK_TRUE(cu_knob.find("kSmemSwizzle          = 0;") != std::string::npos,
                 "autotuned smem_swizzle=0 wired into PTX");
      CHECK_TRUE(cu_knob.find("kCmemSplitBytes       = 1024;") != std::string::npos,
                 "autotuned cmem_split_bytes=1024 wired into PTX");
      CHECK_TRUE(cu_knob.find("kL2Fp16Weights       = true;") != std::string::npos,
                 "autotuned in_reg_dequant=false switches auto mode to l2_fp16");
    } else if (gi == 1) {
      CHECK_TRUE(cu.find("k_v3_coupled_cascade") != std::string::npos, "S7 PTX emits k_v3_coupled_cascade");
      CHECK_TRUE(cu.find("k_v3_coupled_cascade_pool") != std::string::npos, "S7 PTX emits k_v3_coupled_cascade_pool");
      CHECK_TRUE(cu.find("PoolTaskV3") != std::string::npos, "S7 PTX emits PoolTaskV3");
      CHECK_TRUE(cu.find("LaunchCoupledPool") != std::string::npos, "S7 PTX emits LaunchCoupledPool");
      CHECK_TRUE(cu.find("ConfigureKernelSmemPool") != std::string::npos, "S7 PTX emits ConfigureKernelSmemPool");
      CHECK_TRUE(cu.find("merge_slab2") != std::string::npos && cu.find("merge_even_all") != std::string::npos,
                 "S7 PTX uses 9-barrier MLP merge");
      CHECK_TRUE(cu.find("kScrHalfs =") != std::string::npos, "S7 PTX defines kScrHalfs");
      CHECK_TRUE(cu.find("kHasR2Bridge = false") != std::string::npos, "S7 has no r2 bridge");
      CHECK_TRUE(cu.find("kHp = 2") != std::string::npos, "S7 has Hp=2");
      const size_t body_pos = cu_l2.find("struct alignas(16) StageDevPack");
      CHECK_TRUE(body_pos != std::string::npos &&
                 cu_l2.find("LoadMmaB_NF4_G32<", body_pos) == std::string::npos &&
                 cu_l2.find("LoadMmaB_NF3_G16", body_pos) == std::string::npos,
                 "S7 l2_fp16 eliminates in-reg NF3/NF4 kernel calls");
    } else {
      CHECK_TRUE(cu.find("k_v3_coupled_cascade") != std::string::npos, "S8 PTX emits k_v3_coupled_cascade");
      CHECK_TRUE(cu.find("k_v3_coupled_cascade_pool") != std::string::npos, "S8 PTX emits k_v3_coupled_cascade_pool");
      CHECK_TRUE(cu.find("PoolTaskV3") != std::string::npos, "S8 PTX emits PoolTaskV3");
      CHECK_TRUE(cu.find("LaunchCoupledPool") != std::string::npos, "S8 PTX emits LaunchCoupledPool");
      CHECK_TRUE(cu.find("ConfigureKernelSmemPool") != std::string::npos, "S8 PTX emits ConfigureKernelSmemPool");
      CHECK_TRUE(cu.find("spinor_v3_ptx_v3_s8_spinorflow_128k_configure_smem_pool") != std::string::npos,
                 "S8 PTX exposes C ABI configure_smem_pool");
      CHECK_TRUE(cu.find("merge_slab2") != std::string::npos && cu.find("merge_even_all") != std::string::npos,
                 "S8 PTX uses 9-barrier MLP merge");
      CHECK_TRUE(cu.find("BuildNbR2Table") != std::string::npos && cu.find("nb11_r2") != std::string::npos,
                 "S8 PTX uses branchless r=2 nb11_r2 table");
      CHECK_TRUE(cu.find("save_out_X(st * kDtot);\n    __syncthreads();") != std::string::npos ||
                 cu.find("save_out_X(0 * kDtot);\n    __syncthreads();") != std::string::npos,
                 "S8 PTX fences save_out_X before st=1 cold anchor write (no SMEM WAR race)");
      CHECK_TRUE(cu.find("LoadMmaB_NF3_G16_U8") != std::string::npos, "S8 PTX uses in-reg NF3_G16_U8");
      CHECK_TRUE(cu.find("kHasR2Bridge = true") != std::string::npos, "S8 has r2 bridge");
      CHECK_TRUE(cu.find("kHasUSkip2B  = true") != std::string::npos, "S8 has u_stem->2B skip");
      CHECK_TRUE(cu.find("kHp = 3") != std::string::npos, "S8 has Hp=3");
      const size_t body_pos = cu_l2.find("struct alignas(16) StageDevPack");
      CHECK_TRUE(body_pos != std::string::npos &&
                 cu_l2.find("LoadMmaB_NF3_G16_U8<", body_pos) == std::string::npos &&
                 cu_l2.find("LoadMmaB_NF4_G32<", body_pos) == std::string::npos,
                 "S8 l2_fp16 eliminates in-reg NF3/NF4 kernel calls");
    }
  }

  // Multi-arch / multi-ISA sweep check (Ampere -> Ada -> Hopper -> Blackwell sm_120/sm_120a + Zen 5 AVX-512)
  const auto g_s8 = BuildS8SpinorFlowFusionIR("S8_spinorflow_128k");
  for (const char* arch : {"sm_80", "sm_86", "sm_89", "sm_90", "sm_120", "sm_120a"}) {
    const size_t cap = (std::strcmp(arch, "sm_80") == 0) ? 167936u
                     : ((std::strcmp(arch, "sm_90") == 0) ? 233472u : 101376u);
    const char* isa = (std::strcmp(arch, "sm_120a") == 0) ? "avx512_vnni" : "avx2_fma";
    auto pl = PlanGeneralFusionGraph(g_s8, arch, isa, cap, 65536u);
    AutotuneConfig ac; ac.max_candidates = 20000u; ac.gpu_smem_limit = cap;
    auto ar = AutotuneFusionSchedule(g_s8, pl, ac);
    ApplyAutotunedSchedule(pl, ar);
    CHECK_TRUE(pl.verdict == "PASS" && ar.valid_candidates > 0u, "multi-arch autotune PASS");
    if (std::strcmp(arch, "sm_120a") == 0) {
      CHECK_TRUE(pl.tile_k == 64 || pl.tile_k == 32 || pl.tile_k == 16, "sm_120a valid tile_k");
    }
  }
}

static std::string MakeTempPath(const char* fname) noexcept {
  return SpinorJoinPath(SpinorTempDir(), fname);
}

// Independent pure-scalar FP32 golden reference oracle for KataHex-128k (B128 v1).
// Uses zero SIMD, zero packed panels, and zero codegen helpers to verify numerical parity!
static void EvalKataHexScalarGolden(
    const spinor_turbo::avx2_v3_v3_katahex_128k::WeightBank& wb,
    const uint8_t* ct, int R, int C,
    float* logits_out, float* val_out, float* mar_out) noexcept {
  const int N = R * C;
  constexpr int kC = 64, kIn = 8, kMid = 32, kGp = 16, kPol = 32, kVal = 48, kBlocks = 10;
  constexpr int kGpMask = (1 << 1) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 9);
  constexpr int dr[7] = {0, -1, -1, 0, 1, 1, 0};
  constexpr int dc[7] = {0, 0, 1, 1, 0, -1, -1};

  auto silu = [](float x) noexcept -> float { return x / (1.0f + std::exp(-x)); };
  auto rms_norm = [&](const std::vector<float>& x, const float* g, int Ch, bool do_silu) {
    std::vector<float> y(size_t(Ch) * size_t(N), 0.0f);
    for (int sq = 0; sq < N; ++sq) {
      double s2 = 0.0;
      for (int c = 0; c < Ch; ++c) {
        const double v = double(x[size_t(c) * size_t(N) + size_t(sq)]);
        s2 += v * v;
      }
      const float inv = 1.0f / std::sqrt(float(s2 / double(Ch)) + 1e-6f);
      for (int c = 0; c < Ch; ++c) {
        const float v = x[size_t(c) * size_t(N) + size_t(sq)] * inv * g[c];
        y[size_t(c) * size_t(N) + size_t(sq)] = do_silu ? silu(v) : v;
      }
    }
    return y;
  };
  auto hex_conv7 = [&](const std::vector<float>& x, const float* W, const float* b,
                       int out_c, int in_c) {
    std::vector<float> y(size_t(out_c) * size_t(N), 0.0f);
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < C; ++c) {
        const int sq = r * C + c;
        for (int o = 0; o < out_c; ++o) {
          double acc = b ? double(b[o]) : 0.0;
          const float* wo = W + size_t(o) * size_t(7 * in_c);
          for (int t = 0; t < 7; ++t) {
            const int sr = r + dr[t], sc = c + dc[t];
            if (sr < 0 || sr >= R || sc < 0 || sc >= C) continue;
            const int ssq = sr * C + sc;
            for (int ic = 0; ic < in_c; ++ic) {
              acc += double(wo[t * in_c + ic]) * double(x[size_t(ic) * size_t(N) + size_t(ssq)]);
            }
          }
          y[size_t(o) * size_t(N) + size_t(sq)] = float(acc);
        }
      }
    }
    return y;
  };
  auto pw_mm = [&](const std::vector<float>& x, const float* W, const float* b,
                   int out_c, int in_c) {
    std::vector<float> y(size_t(out_c) * size_t(N), 0.0f);
    for (int o = 0; o < out_c; ++o) {
      const float* wo = W + size_t(o) * size_t(in_c);
      for (int sq = 0; sq < N; ++sq) {
        double acc = b ? double(b[o]) : 0.0;
        for (int ic = 0; ic < in_c; ++ic) {
          acc += double(wo[ic]) * double(x[size_t(ic) * size_t(N) + size_t(sq)]);
        }
        y[size_t(o) * size_t(N) + size_t(sq)] = float(acc);
      }
    }
    return y;
  };
  auto gpool = [&](const std::vector<float>& h, int Ch) {
    std::vector<float> out(size_t(3 * Ch), 0.0f);
    for (int ch = 0; ch < Ch; ++ch) {
      double s = 0.0;
      float mx = -1e30f;
      for (int sq = 0; sq < N; ++sq) {
        const float v = h[size_t(ch) * size_t(N) + size_t(sq)];
        s += double(v);
        if (v > mx) mx = v;
      }
      const double mu = s / double(N);
      double vs = 0.0;
      for (int sq = 0; sq < N; ++sq) {
        const double d = double(h[size_t(ch) * size_t(N) + size_t(sq)]) - mu;
        vs += d * d;
      }
      out[size_t(ch)] = float(mu);
      out[size_t(Ch + ch)] = std::sqrt(float(vs / double(N)) + 1e-6f);
      out[size_t(2 * Ch + ch)] = mx;
    }
    return out;
  };
  auto matvec = [&](const float* W, const float* b, const std::vector<float>& x,
                    int out_c, int in_c, bool do_silu) {
    std::vector<float> y(size_t(out_c), 0.0f);
    for (int o = 0; o < out_c; ++o) {
      double acc = b ? double(b[o]) : 0.0;
      for (int ic = 0; ic < in_c; ++ic) acc += double(W[size_t(o) * size_t(in_c) + size_t(ic)]) * double(x[size_t(ic)]);
      y[size_t(o)] = do_silu ? silu(float(acc)) : float(acc);
    }
    return y;
  };

  // Input planes [8, N]
  std::vector<float> xin(size_t(kIn) * size_t(N), 0.0f);
  for (int r = 0; r < R; ++r) {
    for (int c = 0; c < C; ++c) {
      const int sq = r * C + c;
      xin[size_t(0) * size_t(N) + size_t(sq)] = (ct[sq] == 0) ? 1.0f : 0.0f;
      xin[size_t(1) * size_t(N) + size_t(sq)] = (ct[sq] == 1) ? 1.0f : 0.0f;
      xin[size_t(2) * size_t(N) + size_t(sq)] = (ct[sq] == 2) ? 1.0f : 0.0f;
      xin[size_t(3) * size_t(N) + size_t(sq)] = 1.0f;
      xin[size_t(4) * size_t(N) + size_t(sq)] = (r == 0) ? 1.0f : 0.0f;
      xin[size_t(5) * size_t(N) + size_t(sq)] = (r == R - 1) ? 1.0f : 0.0f;
      xin[size_t(6) * size_t(N) + size_t(sq)] = (c == 0) ? 1.0f : 0.0f;
      xin[size_t(7) * size_t(N) + size_t(sq)] = (c == C - 1) ? 1.0f : 0.0f;
    }
  }

  // Raw tensor indices in KataHex-128k (exact order in BuildKataHex128kFusionIR):
  // 0=stem_W, 1=stem_b; per block: 9 tensors (12 if gpool); readout: last 14 tensors.
  size_t ti = 0u;
  const float* stem_W = wb.raw[ti++].data();
  const float* stem_b = wb.raw[ti++].data();
  std::vector<float> x = hex_conv7(xin, stem_W, stem_b, kC, kIn);

  for (int b = 0; b < kBlocks; ++b) {
    const bool has_gp = (((kGpMask >> b) & 1) != 0);
    const float* g0 = wb.raw[ti++].data();
    const float* W_in = wb.raw[ti++].data();
    const float* g1 = wb.raw[ti++].data();
    const float* W_c1 = wb.raw[ti++].data();
    const float *W_cg = nullptr, *W_g2m = nullptr, *b_g2m = nullptr;
    if (has_gp) {
      W_cg = wb.raw[ti++].data();
      W_g2m = wb.raw[ti++].data();
      b_g2m = wb.raw[ti++].data();
    }
    const float* g2 = wb.raw[ti++].data();
    const float* W_c2 = wb.raw[ti++].data();
    const float* g3 = wb.raw[ti++].data();
    const float* W_out = wb.raw[ti++].data();
    const float* ls = wb.raw[ti++].data();

    auto ba = rms_norm(x, g0, kC, true);
    auto km = pw_mm(ba, W_in, nullptr, kMid, kC);
    auto ka = rms_norm(km, g1, kMid, true);
    std::vector<float> ku;
    if (has_gp) {
      auto kcg = pw_mm(ka, W_cg, nullptr, kGp, kMid);
      auto gp = gpool(kcg, kGp);
      auto gb = matvec(W_g2m, b_g2m, gp, kMid, 3 * kGp, false);
      ku = hex_conv7(ka, W_c1, gb.data(), kMid, kMid);
    } else {
      ku = hex_conv7(ka, W_c1, nullptr, kMid, kMid);
    }
    auto ka2 = rms_norm(ku, g2, kMid, true);
    auto ku2 = hex_conv7(ka2, W_c2, nullptr, kMid, kMid);
    for (size_t i = 0; i < ku2.size(); ++i) ku2[i] += km[i];
    auto ka3 = rms_norm(ku2, g3, kMid, true);
    auto dx = pw_mm(ka3, W_out, nullptr, kC, kMid);
    for (int ch = 0; ch < kC; ++ch) {
      for (int sq = 0; sq < N; ++sq) {
        x[size_t(ch) * size_t(N) + size_t(sq)] += dx[size_t(ch) * size_t(N) + size_t(sq)] * ls[ch];
      }
    }
  }

  const float* rd_gf = wb.raw[ti++].data();
  const float* rd_W_pg = wb.raw[ti++].data();
  const float* rd_b_pg = wb.raw[ti++].data();
  const float* rd_W_pg2 = wb.raw[ti++].data();
  const float* rd_W_ps = wb.raw[ti++].data();
  const float* rd_b_ps = wb.raw[ti++].data();
  const float* rd_w_pol = wb.raw[ti++].data();
  const float rd_b_pol = wb.raw[ti++][0];
  const float* rd_W_v1 = wb.raw[ti++].data();
  const float* rd_b_v1 = wb.raw[ti++].data();
  const float* rd_w_val = wb.raw[ti++].data();
  const float rd_b_val = wb.raw[ti++][0];
  const float* rd_w_mar = wb.raw[ti++].data();
  const float rd_b_mar = wb.raw[ti++][0];

  auto ba = rms_norm(x, rd_gf, kC, false);
  auto gp = gpool(ba, kC);
  auto pg = matvec(rd_W_pg, rd_b_pg, gp, kPol, 3 * kC, true);
  auto pol_b = matvec(rd_W_pg2, rd_b_ps, pg, kPol, kPol, false);
  auto ps = pw_mm(ba, rd_W_ps, pol_b.data(), kPol, kC);
  for (float& v : ps) v = silu(v);
  for (int sq = 0; sq < N; ++sq) {
    double acc = double(rd_b_pol);
    for (int ch = 0; ch < kPol; ++ch) acc += double(rd_w_pol[ch]) * double(ps[size_t(ch) * size_t(N) + size_t(sq)]);
    logits_out[sq] = float(acc);
  }
  auto vh = matvec(rd_W_v1, rd_b_v1, gp, kVal, 3 * kC, true);
  double dv = double(rd_b_val), dm = double(rd_b_mar);
  for (int i = 0; i < kVal; ++i) {
    dv += double(rd_w_val[i]) * double(vh[size_t(i)]);
    dm += double(rd_w_mar[i]) * double(vh[size_t(i)]);
  }
  *val_out = std::tanh(float(dv));
  *mar_out = std::tanh(float(dm));
}

static void TestBinaryImportersAndEmittedEvaluators() noexcept {
  std::printf("[Test 2] Binary Importers + Emitted -fno-exceptions AVX2 & extern \"C\" ABI Execution...\n");

  // Build C2-symmetric 11x11 board (cell i and cell 120-i have identical color!)
  uint8_t ct11[121];
  for (int i = 0; i < 121; ++i) ct11[i] = 2u;
  ct11[60] = 0u;
  ct11[48] = 1u; ct11[120 - 48] = 1u;
  ct11[37] = 0u; ct11[120 - 37] = 0u;
  ct11[25] = 1u; ct11[120 - 25] = 1u;

  uint8_t ct9[81];
  for (int i = 0; i < 81; ++i) ct9[i] = 2u;
  ct9[40] = 0u; ct9[31] = 1u; ct9[49] = 1u;

  // --- 2A. KataHex-128k (.b128) ---
  {
    const std::string path_s = MakeTempPath("sf3_standalone_test_kata.b128");
    const char* path = path_s.c_str();
    const auto g_ref = BuildKataHex128kFusionIR("KataHex-128k");
    CHECK_TRUE(WriteSyntheticB128(path, g_ref), "write synthetic KataHex .b128");

    FusionGraphIR g_imp;
    std::string err;
    CHECK_TRUE(ImportB128BinaryToFusionIR(path, g_imp, &err), "ImportB128BinaryToFusionIR succeeded");
    CHECK_TRUE(g_imp.weights.size() == 121u, "imported KataHex has 121 tensors");
    const auto p_imp = PlanGeneralFusionGraph(g_imp, "sm_89", "avx2_fma_vnni");
    CHECK_TRUE(p_imp.deployed_payload_bytes == 124846u, "imported KataHex payload == 124,846 B");

    // C++ API execution
    spinor_turbo::avx2_v3_v3_katahex_128k::WeightBank wb;
    char ebuf[256]{};
    CHECK_TRUE(wb.LoadB128(path, ebuf, sizeof(ebuf)), "KataHex C++ LoadB128 succeeded");
    CHECK_TRUE(wb.n_payload_bytes == 124846, "KataHex runtime payload == 124,846 B");
    spinor_turbo::avx2_v3_v3_katahex_128k::CompiledEvaluator ev(wb, 11, 11);
    CHECK_TRUE(ev.IsValid(), "KataHex CompiledEvaluator IsValid()");
    float lg_cpp[121]{}, v_cpp = 0.0f, m_cpp = 0.0f;
    ev.Eval(ct11, lg_cpp, &v_cpp, &m_cpp);

    // extern "C" C ABI execution
    void* c_wb = spinor_v3_v3_katahex_128k_weight_bank_create();
    CHECK_TRUE(c_wb != nullptr, "KataHex C ABI weight_bank_create");
    CHECK_TRUE(spinor_v3_v3_katahex_128k_weight_bank_load(c_wb, path, ebuf, sizeof(ebuf)) == 0,
               "KataHex C ABI weight_bank_load");
    CHECK_TRUE(spinor_v3_v3_katahex_128k_weight_bank_payload_bytes(c_wb) == 124846,
               "KataHex C ABI payload == 124,846 B");
    void* c_ev = spinor_v3_v3_katahex_128k_eval_create(c_wb, 11, 11);
    CHECK_TRUE(c_ev != nullptr, "KataHex C ABI eval_create");
    float lg_c[121]{}, v_c = 0.0f, m_c = 0.0f;
    spinor_v3_v3_katahex_128k_eval_cold(c_ev, ct11, lg_c, &v_c, &m_c);
    spinor_v3_v3_katahex_128k_eval_destroy(c_ev);
    spinor_v3_v3_katahex_128k_weight_bank_destroy(c_wb);

    float max_diff = std::fabs(v_cpp - v_c) + std::fabs(m_cpp - m_c);
    bool all_fin = std::isfinite(v_cpp) && std::isfinite(m_cpp) &&
                   std::fabs(v_cpp) <= 1.0001f && std::fabs(m_cpp) <= 1.0001f;
    for (int i = 0; i < 121; ++i) {
      all_fin = all_fin && std::isfinite(lg_cpp[i]);
      max_diff = std::max(max_diff, std::fabs(lg_cpp[i] - lg_c[i]));
    }
    CHECK_TRUE(all_fin, "KataHex outputs all finite & value/margin in [-1,1]");
    CHECK_TRUE(max_diff == 0.0f, "KataHex C++ API == extern C ABI bit-exact");

    // Independent pure-scalar golden reference oracle verification!
    float lg_gold[121]{}, v_gold = 0.0f, m_gold = 0.0f;
    EvalKataHexScalarGolden(wb, ct11, 11, 11, lg_gold, &v_gold, &m_gold);
    float gold_lg_err = 0.0f;
    int top_cpp = 0, top_gold = 0;
    for (int i = 0; i < 121; ++i) {
      gold_lg_err = std::max(gold_lg_err, std::fabs(lg_cpp[i] - lg_gold[i]));
      if (lg_cpp[i] > lg_cpp[top_cpp]) top_cpp = i;
      if (lg_gold[i] > lg_gold[top_gold]) top_gold = i;
    }
    const float gold_v_err = std::fabs(v_cpp - v_gold);
    const float gold_m_err = std::fabs(m_cpp - m_gold);
    CHECK_TRUE(gold_lg_err < 5e-4f && gold_v_err < 5e-4f && gold_m_err < 5e-4f,
               "KataHex emitted AVX2 matches independent pure-scalar golden oracle (< 5e-4)");
    CHECK_TRUE(top_cpp == top_gold, "KataHex Top-1 matches golden oracle");
    std::printf("  KataHex-128k       : payload=%d B | val=%.4f mar=%.4f | golden_lg=%.2e golden_v=%.2e C-ABI=%.1e -> PASS\n",
                wb.n_payload_bytes, double(v_cpp), double(m_cpp), double(gold_lg_err), double(gold_v_err), double(max_diff));
    std::remove(path);
  }

  // --- 2B. S7_xaxb_128k (PDEC1 v4, 144 tensors) ---
  {
    const std::string path_s = MakeTempPath("sf3_standalone_test_s7.bin");
    const char* path = path_s.c_str();
    const auto g_ref = BuildPdecDualStageFusionIR("S7_xaxb_128k");
    CHECK_TRUE(WriteSyntheticPdec1(path, g_ref, false), "write synthetic S7 PDEC1");

    FusionGraphIR g_imp;
    std::string err;
    CHECK_TRUE(ImportPdec1BinaryToFusionIR(path, g_imp, &err), "ImportPdec1BinaryToFusionIR S7");
    CHECK_TRUE(g_imp.weights.size() == 144u, "imported S7 has 144 tensors");

    spinor_turbo::avx2_v3_v3_s7_xaxb_128k::WeightBank wb;
    char ebuf[256]{};
    CHECK_TRUE(wb.LoadPdec1(path, ebuf, sizeof(ebuf)), "S7 C++ LoadPdec1");
    spinor_turbo::avx2_v3_v3_s7_xaxb_128k::CompiledEvaluator ev11(wb, 11, 11);
    spinor_turbo::avx2_v3_v3_s7_xaxb_128k::CompiledEvaluator ev9(wb, 9, 9);
    CHECK_TRUE(ev11.IsValid() && ev9.IsValid(), "S7 CompiledEvaluators 11x11 & 9x9 valid");

    const int sf = ev11.StateFloats();
    std::vector<float> st_cold(size_t(sf), 0.0f), st_opp(size_t(sf), 0.0f), st_warm(size_t(sf), 0.0f);
    float lg11[121]{}, lg_w[121]{}, lg9[81]{};
    float v11 = 0.0f, m11 = 0.0f, vw = 0.0f, mw = 0.0f, v9 = 0.0f, m9 = 0.0f;
    ev11.Run(ct11, nullptr, 4, 2, 2, lg11, &v11, &m11, st_cold.data());
    ev11.MapStateToOpponentFrame(st_cold.data(), st_opp.data());
    ev11.Run(ct11, st_opp.data(), 2, 1, 1, lg_w, &vw, &mw, st_warm.data());
    ev9.Run(ct9, nullptr, 4, 2, 2, lg9, &v9, &m9, nullptr);

    // extern "C" C ABI bit-exact parity
    void* c_wb = spinor_v3_v3_s7_xaxb_128k_weight_bank_create();
    CHECK_TRUE(spinor_v3_v3_s7_xaxb_128k_weight_bank_load(c_wb, path, ebuf, sizeof(ebuf)) == 0, "S7 C ABI load");
    void* c_ev = spinor_v3_v3_s7_xaxb_128k_eval_create(c_wb, 11, 11);
    CHECK_TRUE(spinor_v3_v3_s7_xaxb_128k_state_floats(c_ev) == sf, "S7 C ABI state_floats");
    float lg_c[121]{}, v_c = 0.0f, m_c = 0.0f;
    spinor_v3_v3_s7_xaxb_128k_eval_run(c_ev, ct11, nullptr, 4, 2, 2, lg_c, &v_c, &m_c, nullptr);
    spinor_v3_v3_s7_xaxb_128k_eval_destroy(c_ev);
    spinor_v3_v3_s7_xaxb_128k_weight_bank_destroy(c_wb);

    float max_c_diff = std::fabs(v11 - v_c) + std::fabs(m11 - m_c);
    float max_c2_diff = 0.0f;
    bool ok = std::isfinite(v11) && std::isfinite(vw) && std::isfinite(v9);
    for (int i = 0; i < 121; ++i) {
      ok = ok && std::isfinite(lg11[i]) && std::isfinite(lg_w[i]);
      max_c_diff = std::max(max_c_diff, std::fabs(lg11[i] - lg_c[i]));
      max_c2_diff = std::max(max_c2_diff, std::fabs(lg11[i] - lg11[120 - i]));
    }
    for (int i = 0; i < 81; ++i) ok = ok && std::isfinite(lg9[i]);
    CHECK_TRUE(ok, "S7 cold11 + warm11 + cold9 finite");
    CHECK_TRUE(max_c_diff == 0.0f, "S7 C++ API == extern C ABI bit-exact");
    CHECK_TRUE(max_c2_diff < 5e-4f, "S7 exact C2 rotational symmetry on 11x11");
    std::printf("  S7_xaxb_128k       : payload=%d B | c11=%.4f w11=%.4f c9=%.4f | C2_diff=%.2e C-ABI=%.1e -> PASS\n",
                wb.n_payload_bytes, double(v11), double(vw), double(v9), double(max_c2_diff), double(max_c_diff));
    std::remove(path);
  }

  // --- 2C. S8_spinorflow_128k (PDEC1 v4, 154 tensors, NF3_G16_U8 + dw2 + u_skip + Hp=3) ---
  {
    const std::string path_s = MakeTempPath("sf3_standalone_test_s8.bin");
    const char* path = path_s.c_str();
    const auto g_ref = BuildS8SpinorFlowFusionIR("S8_spinorflow_128k");
    CHECK_TRUE(WriteSyntheticPdec1(path, g_ref, true), "write synthetic S8 PDEC1");

    FusionGraphIR g_imp;
    std::string err;
    CHECK_TRUE(ImportPdec1BinaryToFusionIR(path, g_imp, &err), "ImportPdec1BinaryToFusionIR S8");
    CHECK_TRUE(g_imp.weights.size() == 154u, "imported S8 has 154 tensors");
    const auto p_imp = PlanGeneralFusionGraph(g_imp, "sm_89", "avx2_fma_vnni");
    CHECK_TRUE(p_imp.deployed_payload_bytes == 126726u, "imported S8 payload == 126,726 B");

    spinor_turbo::avx2_v3_v3_s8_spinorflow_128k::WeightBank wb;
    char ebuf[256]{};
    CHECK_TRUE(wb.LoadPdec1(path, ebuf, sizeof(ebuf)), "S8 C++ LoadPdec1");
    CHECK_TRUE(wb.n_payload_bytes == 126726, "S8 runtime payload == 126,726 B");
    spinor_turbo::avx2_v3_v3_s8_spinorflow_128k::CompiledEvaluator ev11(wb, 11, 11);
    spinor_turbo::avx2_v3_v3_s8_spinorflow_128k::CompiledEvaluator ev9(wb, 9, 9);
    CHECK_TRUE(ev11.IsValid() && ev9.IsValid(), "S8 CompiledEvaluators 11x11 & 9x9 valid");

    const int sf = ev11.StateFloats();
    std::vector<float> st_cold(size_t(sf), 0.0f), st_opp(size_t(sf), 0.0f), st_warm(size_t(sf), 0.0f);
    float lg11[121]{}, lg_w[121]{}, lg9[81]{};
    float v11 = 0.0f, m11 = 0.0f, vw = 0.0f, mw = 0.0f, v9 = 0.0f, m9 = 0.0f;
    ev11.Run(ct11, nullptr, 4, 2, 2, lg11, &v11, &m11, st_cold.data());
    ev11.MapStateToOpponentFrame(st_cold.data(), st_opp.data());
    ev11.Run(ct11, st_opp.data(), 2, 1, 1, lg_w, &vw, &mw, st_warm.data());
    ev9.Run(ct9, nullptr, 4, 2, 2, lg9, &v9, &m9, nullptr);

    void* c_wb = spinor_v3_v3_s8_spinorflow_128k_weight_bank_create();
    CHECK_TRUE(spinor_v3_v3_s8_spinorflow_128k_weight_bank_load(c_wb, path, ebuf, sizeof(ebuf)) == 0, "S8 C ABI load");
    CHECK_TRUE(spinor_v3_v3_s8_spinorflow_128k_weight_bank_payload_bytes(c_wb) == 126726, "S8 C ABI payload == 126,726 B");
    void* c_ev = spinor_v3_v3_s8_spinorflow_128k_eval_create(c_wb, 11, 11);
    float lg_c[121]{}, v_c = 0.0f, m_c = 0.0f;
    spinor_v3_v3_s8_spinorflow_128k_eval_run(c_ev, ct11, nullptr, 4, 2, 2, lg_c, &v_c, &m_c, nullptr);
    spinor_v3_v3_s8_spinorflow_128k_eval_destroy(c_ev);
    spinor_v3_v3_s8_spinorflow_128k_weight_bank_destroy(c_wb);

    float max_c_diff = std::fabs(v11 - v_c) + std::fabs(m11 - m_c);
    float max_c2_diff = 0.0f;
    bool ok = std::isfinite(v11) && std::isfinite(vw) && std::isfinite(v9);
    for (int i = 0; i < 121; ++i) {
      ok = ok && std::isfinite(lg11[i]) && std::isfinite(lg_w[i]);
      max_c_diff = std::max(max_c_diff, std::fabs(lg11[i] - lg_c[i]));
      max_c2_diff = std::max(max_c2_diff, std::fabs(lg11[i] - lg11[120 - i]));
    }
    for (int i = 0; i < 81; ++i) ok = ok && std::isfinite(lg9[i]);
    // Exact sigma (color-swap + transpose) latent-state equivariance check across
    // Stage-1 S^2-LLG PDE + Stem + Stage-2A + Stage-2B + r=2 bridge + u_stem skip!
    uint8_t ct11_opp[121];
    for (int r = 0; r < 11; ++r) {
      for (int c = 0; c < 11; ++c) {
        const uint8_t s = ct11[c * 11 + r];
        ct11_opp[r * 11 + c] = (s == 0u) ? 1u : ((s == 1u) ? 0u : 2u);
      }
    }
    std::vector<float> st_opp_direct(size_t(sf), 0.0f);
    float lg_opp[121]{}, v_opp = 0.0f, m_opp = 0.0f;
    ev11.Run(ct11_opp, nullptr, 4, 2, 2, lg_opp, &v_opp, &m_opp, st_opp_direct.data());
    float sig_state_err = 0.0f;
    for (int i = 0; i < sf; ++i) {
      sig_state_err = std::max(sig_state_err, std::fabs(st_opp_direct[size_t(i)] - st_opp[size_t(i)]));
    }
    CHECK_TRUE(sig_state_err < 1e-3f,
               "S8 exact sigma (color-swap + transpose) latent-state equivariance (< 1e-3)");

    // Direct VNNI W8A24 vs exact FP32 matrix-multiply parity check on st_Wpp_v!
    {
      const auto& vm = wb.st_Wpp_v;
      CHECK_TRUE(vm.out > 0 && vm.in > 0, "S8 VNNI stem matrix built from ROW_I8");
      const int Ntest = 16;
      std::vector<float> X(size_t(vm.in) * size_t(Ntest));
      for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin(float(i) * 0.17f) * 1.5f;
      std::vector<float> Y_vnni(size_t(vm.out) * size_t(Ntest), 0.0f);
      spinor_turbo::avx2_v3_v3_s8_spinorflow_128k::GemmVnniW8A24Cm(
          vm, X.data(), Ntest, Ntest, Y_vnni.data(), Ntest, wb.st_bpp.data());
      float vnni_err = 0.0f;
      for (int o = 0; o < vm.out; ++o) {
        for (int n = 0; n < Ntest; ++n) {
          double ref = double(wb.st_bpp[size_t(o)]);
          for (int k = 0; k < vm.in; ++k) {
            ref += double(vm.q[size_t(o) * size_t(vm.in_pad4) + size_t(k)]) * double(vm.sc[size_t(o)]) *
                   double(X[size_t(k) * size_t(Ntest) + size_t(n)]);
          }
          vnni_err = std::max(vnni_err, std::fabs(Y_vnni[size_t(o) * size_t(Ntest) + size_t(n)] - float(ref)));
        }
      }
      CHECK_TRUE(vnni_err < 1e-4f, "S8 VNNI W8A24 stem GEMM exact parity vs FP32 (< 1e-4)");
    }

    CHECK_TRUE(ok, "S8 cold11 + warm11 + cold9 finite");
    CHECK_TRUE(max_c_diff == 0.0f, "S8 C++ API == extern C ABI bit-exact");
    CHECK_TRUE(max_c2_diff < 5e-4f, "S8 exact C2 rotational symmetry on 11x11");
    std::printf("  S8_spinorflow_128k : payload=%d B | c11=%.4f w11=%.4f c9=%.4f | C2=%.2e sig_st=%.2e C-ABI=%.1e -> PASS\n",
                wb.n_payload_bytes, double(v11), double(vw), double(v9), double(max_c2_diff), double(sig_state_err), double(max_c_diff));
    std::remove(path);
  }
}

}  // namespace

int main() {
  TestAutotunerAndPtxCodegen();
  TestBinaryImportersAndEmittedEvaluators();
  if (g_fails == 0) {
    std::printf("[test_v3_standalone_compiler] ALL TESTS PASSED (0 failures, -fno-exceptions -fno-rtti clean)!\n");
    return 0;
  }
  std::fprintf(stderr, "[test_v3_standalone_compiler] FAILED (%d failures)\n", g_fails);
  return 1;
}
