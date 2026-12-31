// =============================================================================
// SpinorFlow v3 :: General Fusion IR & Automatic Resource Planner Test Suite
//   Proves compiler generality (ZERO model-specific shortcuts) across ALL 3
//   architectural families through the EXACT same generic planner passes:
//     1. `S7_xaxb_128k`              (PDEC1 v4 dual-stage, NF4_G32, 127,390 B exact!)
//     2. `S8_spinorflow_128k`        (Frozen Strip-8 PDEC1 v4: 154 tensors, 223,333 params,
//                                     126,726 B <= 127,390 B, 24 NF3_G16_U8 + 23 NF4_G32,
//                                     Hp=3, r=2 collinear dw2, u->2B skip, 2 aux heads auto-DCE'd!)
//     3. `KataHex-128k`              (B128 b10c64nbt standard ResNet + GPool, 124,846 B!)
//     4. Negative safety gates       (verifies hard FAIL on byte-cap or SMEM overflow!)
// =============================================================================

#include "spinorflow/fusion_ir.h"
#include "spinorflow/ir.h"

#include <cstdio>
#include <string>

namespace {

using namespace spinor_turbo;

int g_pass = 0;
int g_fail = 0;

void Check(bool cond, const char* expr) {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "  [FAIL] %s\n", expr);
  }
}

#define EXPECT_TRUE(cond) Check((cond), #cond)

}  // namespace

int main() {
  // 1. S7_xaxb_128k (exact byte parity with audited S7_xaxb_128k_28ep_nf4.bin!)
  {
    const auto g = BuildPdecDualStageFusionIR("S7_xaxb_128k");
    const auto p = PlanGeneralFusionGraph(g, "sm_89", "avx2_fma_vnni", 101376u, 65536u);
    std::printf("[S7_xaxb_128k] params=%zu bytes=%zu/%zu SMEM=%zu/%zu cmem=%zu/%zu verdict=%s\n",
                p.deployed_params, p.deployed_payload_bytes, g.byte_cap_payload,
                p.total_smem_bytes, p.gpu_smem_limit_bytes, p.total_cmem_bytes, p.gpu_cmem_limit_bytes,
                p.verdict.c_str());
    EXPECT_TRUE(p.deployed_params == 175841u);
    EXPECT_TRUE(p.deployed_payload_bytes == 127390u);
    EXPECT_TRUE(p.within_byte_cap);
    EXPECT_TRUE(p.gpu_fits_single_cta);
    EXPECT_TRUE(p.gpu_zero_spill_verified);
    EXPECT_TRUE(p.cpu_zero_spill_verified);
    EXPECT_TRUE(p.dce_removed_ops.empty());
    EXPECT_TRUE(p.verdict == "PASS");
    EXPECT_TRUE(g.state_channels_total == 260);
    EXPECT_TRUE(p.ToJson(g).find("spinorflow.v3.fused_plan") != std::string::npos);
  }

  // 2. Frozen S8_spinorflow_128k (exact match to peel_log/strip8/s8_spec.h!)
  {
    const auto g = BuildS8SpinorFlowFusionIR("S8_spinorflow_128k");
    const auto p = PlanGeneralFusionGraph(g, "sm_89", "avx2_fma_vnni", 101376u, 65536u);
    std::printf("[S8_spinorflow] params=%zu bytes=%zu/%zu SMEM=%zu/%zu cmem=%zu/%zu DCE=%zu ops (%zu B) verdict=%s\n",
                p.deployed_params, p.deployed_payload_bytes, g.byte_cap_payload,
                p.total_smem_bytes, p.gpu_smem_limit_bytes, p.total_cmem_bytes, p.gpu_cmem_limit_bytes,
                p.dce_removed_ops.size(), p.dce_saved_bytes, p.verdict.c_str());
    EXPECT_TRUE(p.deployed_params == 223333u);
    EXPECT_TRUE(p.deployed_payload_bytes == 126726u);
    EXPECT_TRUE(p.within_byte_cap);
    EXPECT_TRUE(p.total_smem_bytes == 99184u);
    EXPECT_TRUE(p.gpu_fits_single_cta);
    EXPECT_TRUE(p.gpu_zero_spill_verified);
    EXPECT_TRUE(p.cpu_zero_spill_verified);
    EXPECT_TRUE(p.dce_removed_ops.size() == 2u);
    EXPECT_TRUE(p.dce_removed_weights.size() == 9u && p.dce_saved_bytes == 25910u);
    EXPECT_TRUE(g.state_channels_total == 260);
    EXPECT_TRUE(p.verdict == "PASS");
  }

  // 3. KataHex-128k (B128 b10c64nbt standard ResNet + GPool — proves non-spinor generality!)
  {
    const auto g = BuildKataHex128kFusionIR("KataHex-128k");
    const auto p = PlanGeneralFusionGraph(g, "sm_89", "avx2_fma_vnni", 101376u, 65536u);
    std::printf("[KataHex-128k] params=%zu bytes=%zu/%zu SMEM=%zu/%zu cmem=%zu/%zu verdict=%s\n",
                p.deployed_params, p.deployed_payload_bytes, g.byte_cap_payload,
                p.total_smem_bytes, p.gpu_smem_limit_bytes, p.total_cmem_bytes, p.gpu_cmem_limit_bytes,
                p.verdict.c_str());
    EXPECT_TRUE(p.deployed_params == 219347u);
    EXPECT_TRUE(p.deployed_payload_bytes == 124846u);
    EXPECT_TRUE(p.within_byte_cap);
    EXPECT_TRUE(p.gpu_fits_single_cta);
    EXPECT_TRUE(p.gpu_zero_spill_verified);
    EXPECT_TRUE(p.cpu_zero_spill_verified);
    EXPECT_TRUE(p.verdict == "PASS");
  }

  // 4. Hard Negative Safety Gates (byte cap exceeded + SMEM overflow must FAIL!)
  {
    auto g_over = BuildPdecDualStageFusionIR("S8_overcap", 40, 16, 256, 64, 32, false, 0, false, false, 2,
                                             QuantFormat::kNf4G32, QuantFormat::kRowI8, QuantFormat::kRowI8, 127390u);
    const auto p_over = PlanGeneralFusionGraph(g_over, "sm_89", "avx2_fma_vnni", 101376u, 65536u);
    EXPECT_TRUE(!p_over.within_byte_cap);
    EXPECT_TRUE(p_over.verdict.find("BYTE_CAP_EXCEEDED") != std::string::npos);

    auto g_smem = BuildPdecDualStageFusionIR("S7_tight_smem");
    const auto p_smem = PlanGeneralFusionGraph(g_smem, "sm_89", "avx2_fma_vnni", 49152u, 65536u);
    EXPECT_TRUE(!p_smem.gpu_fits_single_cta);
    EXPECT_TRUE(p_smem.verdict.find("GPU_SMEM_OR_CMEM_EXCEEDED") != std::string::npos);
  }

  // 5. QuantPackedBytes exactness for NF3_G16_U8, NF3_G16, NF4_G32, and Blackwell NVFP4_G16
  EXPECT_TRUE(QuantPackedBytes(224, 80, QuantFormat::kNf3G16U8, 16) == 2u + 7u * (224u * 80u / 16u));
  EXPECT_TRUE(QuantPackedBytes(160, 80, QuantFormat::kNf3G16, 16) == 6400u);
  EXPECT_TRUE(QuantPackedBytes(160, 80, QuantFormat::kNf4G32, 32) == 7200u);
  EXPECT_TRUE(QuantPackedBytes(224, 80, QuantFormat::kNvfp4G16, 16) == 4u + 9u * (224u * 80u / 16u));

  // 6. Blackwell sm_120a + Zen 5 AVX-512 planner check & DAG edge liveness
  {
    const auto g = BuildS8SpinorFlowFusionIR("S8_spinorflow_128k");
    bool has_edges = false;
    for (const auto& op : g.ops) {
      if (!op.inputs.empty() && !op.outputs.empty()) { has_edges = true; break; }
    }
    EXPECT_TRUE(has_edges);
    const auto p_bw = PlanGeneralFusionGraph(g, "sm_120a", "avx512_vnni", 101376u, 65536u);
    EXPECT_TRUE(p_bw.verdict == "PASS" && p_bw.gpu_fits_single_cta && p_bw.total_smem_bytes == 99184u);
  }

  std::printf("\n================================================================================\n");
  if (g_fail == 0) {
    std::printf("[ALL %d SPINORFLOW v3 GENERAL FUSION IR & PLANNER ASSERTIONS PASSED!]\n", g_pass);
    std::printf("================================================================================\n");
    return 0;
  }
  std::fprintf(stderr, "[FAILED] %d passed, %d failed\n", g_pass, g_fail);
  return 1;
}
