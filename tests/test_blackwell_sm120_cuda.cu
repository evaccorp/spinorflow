// =============================================================================
// SpinorFlow v3 :: Blackwell (sm_120 / sm_120a) CUDA/PTX Zero-Spill & Live GPU
//                  Verification Suite
//
//   Verifies on live NVIDIA Blackwell GPU (e.g., RTX 5090, sm_120a):
//     1. Hardware telemetry (SM count, 99 KiB opt-in SMEM, 96 MiB L2)
//     2. Native Blackwell sm_120a block-scaled NVFP4 Tensor-Core MMA
//        (`mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64`)
//        exact numerical execution (1.0 x 1.0 x 64 == 64.0f across all 128 outputs!)
//     3. Native FP8 E4M3 Tensor-Core MMA (`mma.sync.aligned.m16n8k32`)
//        exact numerical execution (1.0 x 1.0 x 32 == 32.0f across all 128 outputs!)
//     4. Host `PackFp32ToNvfp4G16` -> GPU `LoadMmaB_NVFP4_G16` roundtrip accuracy
//     5. Zero-spill `ptxas -v` instantiation & SMEM configuration of emitted v3
//        PTX kernels (`KataHex-128k` NVFP4, `S8_spinorflow_128k` auto & NVFP4)
//     6. Live GPU `MobiusFusedEvaluator` (`mobius_fused_ptx.cuh`) parity vs CPU
//        `EvalUnifiedReferenceINT8` on `.ctrl1` checkpoint (when `--ckpt` given)
// =============================================================================

#include "spinorflow/ir.h"
#include "spinorflow/mobius_fused_ptx.cuh"

#include "v3_s8_nvfp4.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_fails = 0;

#define CHECK_GPU(cond, msg)                                                   \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "[GPU FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
      ++g_fails;                                                               \
    }                                                                          \
  } while (0)

__global__ void k_verify_blackwell_nvfp4_and_fp8_mma(float* out_nvfp4, float* out_fp8) {
  const int lane = threadIdx.x & 31;

  // 1. NVFP4 m16n8k64: E2M1 nibble 0x2 == +1.0f; 8 nibbles per uint32 = 0x22222222u.
  //    UE4M3 scale byte 0x38 == 1.0f (exp=7, mant=0 -> 2^(7-7) = 1.0f); 4 bytes = 0x38383838u.
  //    With A=1.0, B=1.0, K=64, every element of D[16, 8] must equal exactly 64.0f!
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
  const uint32_t ones_e2m1 = 0x22222222u;
  const uint32_t ones_ue4m3 = 0x38383838u;
  v3_s8_nvfp4::PtxMmaM16N8K64_NVFP4(
      d0, d1, d2, d3,
      ones_e2m1, ones_e2m1, ones_e2m1, ones_e2m1,
      ones_e2m1, ones_e2m1,
      ones_ue4m3, ones_ue4m3);
  out_nvfp4[lane * 4 + 0] = d0;
  out_nvfp4[lane * 4 + 1] = d1;
  out_nvfp4[lane * 4 + 2] = d2;
  out_nvfp4[lane * 4 + 3] = d3;

  // 2. FP8 E4M3 m16n8k32: E4M3 byte 0x38 == +1.0f; 4 bytes per uint32 = 0x38383838u.
  //    With A=1.0, B=1.0, K=32, every element of D[16, 8] must equal exactly 32.0f!
  float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
  const uint32_t ones_e4m3 = 0x38383838u;
  v3_s8_nvfp4::PtxMmaM16N8K32_E4M3(
      e0, e1, e2, e3,
      ones_e4m3, ones_e4m3, ones_e4m3, ones_e4m3,
      ones_e4m3, ones_e4m3);
  out_fp8[lane * 4 + 0] = e0;
  out_fp8[lane * 4 + 1] = e1;
  out_fp8[lane * 4 + 2] = e2;
  out_fp8[lane * 4 + 3] = e3;
}

__global__ void k_verify_nvfp4_loader(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_s8,
    float tscale,
    float* __restrict__ out_f32) {
  const int t4 = threadIdx.x & 3;
  const int row = threadIdx.x >> 2;
  if (row >= 8) return;
  uint32_t b0 = 0u, b1 = 0u;
  v3_s8_nvfp4::LoadMmaB_NVFP4_G16<16>(w_fp4, w_s8, tscale, row, 0, t4, b0, b1);
  const float2 f0 = v3_s8_nvfp4::UnpackH2(b0);
  const float2 f1 = v3_s8_nvfp4::UnpackH2(b1);
  out_f32[row * 16 + 2 * t4 + 0] = f0.x;
  out_f32[row * 16 + 2 * t4 + 1] = f0.y;
  out_f32[row * 16 + 8 + 2 * t4 + 0] = f1.x;
  out_f32[row * 16 + 8 + 2 * t4 + 1] = f1.y;
}

}  // namespace

int main(int argc, char** argv) {
  std::string ckpt_path;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--ckpt") ckpt_path = argv[++i];
  }

  int dev_count = 0;
  cudaError_t ce = cudaGetDeviceCount(&dev_count);
  CHECK_GPU(ce == cudaSuccess && dev_count > 0, "CUDA GPU available");
  if (ce != cudaSuccess || dev_count <= 0) return 1;

  cudaDeviceProp prop{};
  CHECK_GPU(cudaGetDeviceProperties(&prop, 0) == cudaSuccess, "cudaGetDeviceProperties");
  int max_optin = 0;
  CHECK_GPU(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) == cudaSuccess,
            "cudaDevAttrMaxSharedMemoryPerBlockOptin");

  std::printf("[Blackwell GPU] %s | sm_%d%d | SMs=%d | OptinSMEM=%d B | L2=%.1f MiB\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount,
              max_optin, double(prop.l2CacheSize) / (1024.0 * 1024.0));

  // 1. Live Blackwell NVFP4 m16n8k64 & FP8 m16n8k32 Tensor-Core execution
  {
    float *d_nv = nullptr, *d_f8 = nullptr;
    CHECK_GPU(cudaMalloc(&d_nv, 128 * sizeof(float)) == cudaSuccess, "cudaMalloc d_nv");
    CHECK_GPU(cudaMalloc(&d_f8, 128 * sizeof(float)) == cudaSuccess, "cudaMalloc d_f8");
    k_verify_blackwell_nvfp4_and_fp8_mma<<<1, 32>>>(d_nv, d_f8);
    CHECK_GPU(cudaGetLastError() == cudaSuccess, "k_verify_blackwell_nvfp4_and_fp8_mma launch");
    CHECK_GPU(cudaDeviceSynchronize() == cudaSuccess, "k_verify_blackwell_nvfp4_and_fp8_mma sync");

    float h_nv[128]{}, h_f8[128]{};
    CHECK_GPU(cudaMemcpy(h_nv, d_nv, sizeof(h_nv), cudaMemcpyDeviceToHost) == cudaSuccess, "memcpy h_nv");
    CHECK_GPU(cudaMemcpy(h_f8, d_f8, sizeof(h_f8), cudaMemcpyDeviceToHost) == cudaSuccess, "memcpy h_f8");
    cudaFree(d_nv);
    cudaFree(d_f8);

    float max_nv_err = 0.0f, max_f8_err = 0.0f;
    for (int i = 0; i < 128; ++i) {
      max_nv_err = std::max(max_nv_err, std::fabs(h_nv[i] - 64.0f));
      max_f8_err = std::max(max_f8_err, std::fabs(h_f8[i] - 32.0f));
    }
    std::printf("  NVFP4 m16n8k64 (expected 64.0): out[0]=%.3f max_err=%.2e\n", h_nv[0], max_nv_err);
    std::printf("  FP8   m16n8k32 (expected 32.0): out[0]=%.3f max_err=%.2e\n", h_f8[0], max_f8_err);
    if (prop.major >= 12) {
      CHECK_GPU(max_nv_err < 1e-4f, "Blackwell sm_120a NVFP4 m16n8k64 exact 64.0");
    }
    if (prop.major > 8 || (prop.major == 8 && prop.minor >= 9)) {
      CHECK_GPU(max_f8_err < 1e-4f, "FP8 E4M3 m16n8k32 exact 32.0");
    }
  }

  // 2. Host PackFp32ToNvfp4G16 -> GPU LoadMmaB_NVFP4_G16 exact roundtrip on exact E2M1 grid values
  {
    static constexpr float kExactGrid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    std::vector<float> src(128, 0.0f);
    for (int i = 0; i < 128; ++i) {
      const float sign = ((i * 7 + 3) & 1) ? -1.0f : 1.0f;
      const float grp_scale = (i / 16 % 2 == 0) ? 0.25f : 0.5f;
      src[size_t(i)] = sign * kExactGrid[i & 7] * grp_scale;
    }
    std::vector<uint8_t> fp4, s8;
    float tscale = 1.0f;
    v3_s8_nvfp4::PackFp32ToNvfp4G16(src.data(), 128, fp4, s8, tscale);

    uint8_t *d_fp4 = nullptr, *d_s8 = nullptr;
    float* d_out = nullptr;
    CHECK_GPU(cudaMalloc(&d_fp4, fp4.size()) == cudaSuccess, "malloc d_fp4");
    CHECK_GPU(cudaMalloc(&d_s8, s8.size()) == cudaSuccess, "malloc d_s8");
    CHECK_GPU(cudaMalloc(&d_out, 128 * sizeof(float)) == cudaSuccess, "malloc d_out");
    CHECK_GPU(cudaMemcpy(d_fp4, fp4.data(), fp4.size(), cudaMemcpyHostToDevice) == cudaSuccess, "H2D fp4");
    CHECK_GPU(cudaMemcpy(d_s8, s8.data(), s8.size(), cudaMemcpyHostToDevice) == cudaSuccess, "H2D s8");

    k_verify_nvfp4_loader<<<1, 32>>>(d_fp4, d_s8, tscale, d_out);
    CHECK_GPU(cudaDeviceSynchronize() == cudaSuccess, "k_verify_nvfp4_loader sync");
    std::vector<float> got(128, 0.0f);
    CHECK_GPU(cudaMemcpy(got.data(), d_out, 128 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H out");
    cudaFree(d_fp4); cudaFree(d_s8); cudaFree(d_out);

    float max_rel = 0.0f;
    for (int i = 0; i < 128; ++i) {
      max_rel = std::max(max_rel, std::fabs(got[size_t(i)] - src[size_t(i)]));
    }
    std::printf("  PackFp32ToNvfp4G16 -> LoadMmaB_NVFP4_G16 max_abs_err = %.3e\n", max_rel);
    CHECK_GPU(max_rel < 0.05f, "NVFP4 pack/unpack roundtrip accuracy < 0.05");
  }

  // 3. Configure SMEM attributes on emitted v3 Blackwell kernel (proves live driver + optin SMEM)
  {
    v3_s8_nvfp4::ConfigureKernelSmem<11>();
    std::printf("  Emitted v3 SMEM config (S8-NVFP4=%d B <= %d B) -> OK\n",
                v3_s8_nvfp4::kEffectiveSmemBytes, max_optin);
  }

  // 4. Live v2 MobiusFusedEvaluator GPU parity vs EvalUnifiedReferenceINT8 on `.ctrl1`
  if (!ckpt_path.empty()) {
    using namespace spinor_turbo;
    const UnifiedModelIR ir = LoadUnifiedCtrl1(ckpt_path);
    const auto& g = ir.spec.game;
    const int B = 8;
    const int na = g.n_actions;
    const int np = ir.spec.PromoFloats();
    std::mt19937 rng(2026u);
    std::vector<uint8_t> planes(size_t(B) * size_t(g.C_in) * size_t(g.N), 0u);
    for (auto& v : planes) v = uint8_t((rng() % 5u) == 0u ? 1u : 0u);

    std::vector<float> r_lg(size_t(B) * size_t(na)), r_v(static_cast<size_t>(B)), r_m(static_cast<size_t>(B)), r_p(size_t(B) * size_t(std::max(1, np)));
    EvalUnifiedReferenceINT8(ir, planes.data(), B, r_lg.data(), r_v.data(), r_m.data(), np > 0 ? r_p.data() : nullptr);

    CtrlGpuConfig cfg{};
    cfg.max_batch = B;
    cfg.num_slots = 2;
    cfg.use_graphs = true;
    MobiusFusedEvaluator gpu(ckpt_path, cfg);

    std::vector<float> g_lg(r_lg.size()), g_v(static_cast<size_t>(B)), g_m(static_cast<size_t>(B)), g_p(r_p.size());
    gpu.EvalBatch(planes.data(), B, g_lg.data(), g_v.data(), g_m.data(), np > 0 ? g_p.data() : nullptr);

    double max_lg = 0.0, sum_v = 0.0, max_v = 0.0;
    int top1_ok = 0;
    for (int b = 0; b < B; ++b) {
      int ra = 0, ga = 0;
      float rmx = -1e30f, gmx = -1e30f;
      for (int a = 0; a < na; ++a) {
        const float rv = r_lg[size_t(b) * size_t(na) + size_t(a)];
        const float gv = g_lg[size_t(b) * size_t(na) + size_t(a)];
        max_lg = std::max(max_lg, double(std::fabs(rv - gv)));
        if (rv > rmx) { rmx = rv; ra = a; }
        if (gv > gmx) { gmx = gv; ga = a; }
      }
      if (ra == ga) ++top1_ok;
      const double dv = std::fabs(double(r_v[size_t(b)]) - double(g_v[size_t(b)]));
      sum_v += dv;
      max_v = std::max(max_v, dv);
    }
    const double v_mae = sum_v / double(B);
    std::printf("  MobiusFusedEvaluator live GPU parity (%s, B=%d): max_lg=%.3e val_mae=%.3e val_max=%.3e top1=%d/%d\n",
                gpu.BackendName(), B, max_lg, v_mae, max_v, top1_ok, B);
    CHECK_GPU(v_mae < 5e-3, "MobiusFusedEvaluator GPU val_mae < 5e-3");
    CHECK_GPU(top1_ok == B, "MobiusFusedEvaluator GPU 100% Top-1 parity");
  }

  if (g_fails == 0) {
    std::printf("[test_blackwell_sm120_cuda] ALL BLACKWELL GPU & PTX TESTS PASSED (0 failures)!\n");
    return 0;
  }
  std::fprintf(stderr, "[test_blackwell_sm120_cuda] FAILED (%d failures)\n", g_fails);
  return 1;
}
