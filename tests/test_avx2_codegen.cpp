// =============================================================================
// SpinorFlow :: Self-Contained AVX2 + FMA + AVX-VNNI Codegen Parity Test
//   Tests Bazel-generated AVX2/VNNI headers against `spinor_ir.h` golden oracles
//   across ALL 3 bare-board geometries & head modes (zero external checkpoints!):
//     1. `synth_hex9_f0`  : 9x9 Hex-C2 Per-Site (81) + g=1 Frozen F0 Crystal + V-cycle
//     2. `synth_go9_pass` : 9x9 D4 Per-Site+Pass (82) + V-cycle
//     3. `synth_chess_bil`: 8x8 HFlip Bilinear (4096 + 4 Promo) + V-cycle
//   Verifies:
//     - FP32 AVX2+FMA      vs EvalReferenceFP32          (max_abs_err < 1e-4, 100% Top-1)
//     - INT8 AVX-VNNI W8A24 vs EvalReferenceINT8         (max_abs_err < 1e-3, 100% Top-1)
//     - INT8 FP16-ODE       vs EvalReferenceINT8_FP16ODE (max_abs_err < 1e-3, 100% Top-1)
//     - Multi-threaded EvalBatch determinism (4 threads, bit-exact match vs 1 thread)
// =============================================================================

#include "spinorflow/spinor_ir.h"

#include "synth_chess_bil_avx2.h"
#include "synth_go9_pass_avx2.h"
#include "synth_hex9_f0_avx2.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace spinor_turbo;

int g_pass = 0;
int g_fail = 0;

void Check(bool cond, const char* expr, const char* detail = "") {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "  [FAIL] %s %s\n", expr, detail);
  }
}

#define EXPECT_TRUE(cond) Check((cond), #cond)

struct ParityStats {
  float max_lg = 0.0f;
  float max_v = 0.0f;
  float max_m = 0.0f;
  float max_p = 0.0f;
  int top1_ok = 0;
};

ParityStats Compare(int B, int n_act, int n_pr,
                    const std::vector<float>& r_lg, const std::vector<float>& g_lg,
                    const std::vector<float>& r_v, const std::vector<float>& g_v,
                    const std::vector<float>& r_m, const std::vector<float>& g_m,
                    const std::vector<float>& r_p, const std::vector<float>& g_p) {
  ParityStats s;
  for (int b = 0; b < B; ++b) {
    int ra = 0, ga = 0;
    float rmx = -1e30f, gmx = -1e30f;
    for (int a = 0; a < n_act; ++a) {
      const float rv = r_lg[size_t(b) * n_act + a];
      const float gv = g_lg[size_t(b) * n_act + a];
      s.max_lg = std::max(s.max_lg, std::fabs(rv - gv));
      if (rv > rmx) { rmx = rv; ra = a; }
      if (gv > gmx) { gmx = gv; ga = a; }
    }
    if (ra == ga) ++s.top1_ok;
    s.max_v = std::max(s.max_v, std::fabs(r_v[size_t(b)] - g_v[size_t(b)]));
    s.max_m = std::max(s.max_m, std::fabs(r_m[size_t(b)] - g_m[size_t(b)]));
    for (int p = 0; p < n_pr; ++p) {
      s.max_p = std::max(s.max_p, std::fabs(r_p[size_t(b) * n_pr + p] - g_p[size_t(b) * n_pr + p]));
    }
  }
  return s;
}

template <typename EvalT, typename PrecT>
void VerifySyntheticModel(const char* label, const std::string& ckpt_path, uint32_t seed) {
  std::printf("\n[AVX2/VNNI PARITY] %s (%s)\n", label, ckpt_path.c_str());
  const SpinorModelIR ir = LoadMgV3(ckpt_path);
  const auto& g = ir.game;
  const int B = 16;
  const int pbytes = g.C_in * g.N;
  const int n_act = g.n_actions;
  const int n_pr = g.n_promo;

  // Deterministic binary 0/1 board planes
  std::mt19937 rng(seed);
  std::vector<uint8_t> planes_u8(static_cast<size_t>(B) * static_cast<size_t>(pbytes), 0u);
  for (size_t i = 0; i < planes_u8.size(); ++i) {
    planes_u8[i] = uint8_t((rng() % 5u) == 0u ? 1u : 0u);
  }

  // Reference golden oracles (FP32, legacy INT8, Spec-02 FP16-ODE INT8)
  const size_t sz_b = static_cast<size_t>(B);
  const size_t sz_lg = sz_b * static_cast<size_t>(n_act);
  const size_t sz_pr = sz_b * static_cast<size_t>(std::max(1, n_pr));
  std::vector<float> ref_lg_f(sz_lg), ref_v_f(sz_b), ref_m_f(sz_b), ref_p_f(sz_pr);
  std::vector<float> ref_lg_i(sz_lg), ref_v_i(sz_b), ref_m_i(sz_b), ref_p_i(sz_pr);
  std::vector<float> ref_lg_o(sz_lg), ref_v_o(sz_b), ref_m_o(sz_b), ref_p_o(sz_pr);

  EvalReferenceFP32(ir, planes_u8.data(), B, ref_lg_f.data(), ref_v_f.data(),
                    ref_m_f.data(), n_pr > 0 ? ref_p_f.data() : nullptr);
  EvalReferenceINT8(ir, planes_u8.data(), B, ref_lg_i.data(), ref_v_i.data(),
                    ref_m_i.data(), n_pr > 0 ? ref_p_i.data() : nullptr);
  EvalReferenceINT8_FP16ODE(ir, planes_u8.data(), B, ref_lg_o.data(), ref_v_o.data(),
                            ref_m_o.data(), n_pr > 0 ? ref_p_o.data() : nullptr);

  std::vector<float> got_lg(sz_lg), got_v(sz_b), got_m(sz_b), got_p(sz_pr);

  // 1. FP32 AVX2+FMA
  {
    EvalT ev(PrecT::kFP32, 1, 64);
    EXPECT_TRUE(ev.Spec().n_actions == n_act && ev.Spec().n_promo == n_pr);
    ev.EvalBatch(planes_u8.data(), B, got_lg.data(), got_v.data(),
                 got_m.data(), n_pr > 0 ? got_p.data() : nullptr);
    const auto st = Compare(B, n_act, n_pr, ref_lg_f, got_lg, ref_v_f, got_v, ref_m_f, got_m, ref_p_f, got_p);
    std::printf("  FP32-FMA      : max_lg=%.2e max_v=%.2e max_m=%.2e max_p=%.2e top1=%d/%d\n",
                st.max_lg, st.max_v, st.max_m, st.max_p, st.top1_ok, B);
    EXPECT_TRUE(st.max_lg < 1e-4f && st.max_v < 1e-4f && st.max_m < 1e-4f && st.max_p < 1e-4f);
    EXPECT_TRUE(st.top1_ok == B);
  }

  // 2. INT8 AVX-VNNI W8A24
  {
    EvalT ev(PrecT::kINT8_VNNI, 1, 64);
    ev.EvalBatch(planes_u8.data(), B, got_lg.data(), got_v.data(),
                 got_m.data(), n_pr > 0 ? got_p.data() : nullptr);
    const auto st = Compare(B, n_act, n_pr, ref_lg_i, got_lg, ref_v_i, got_v, ref_m_i, got_m, ref_p_i, got_p);
    std::printf("  INT8-VNNI     : max_lg=%.2e max_v=%.2e max_m=%.2e max_p=%.2e top1=%d/%d\n",
                st.max_lg, st.max_v, st.max_m, st.max_p, st.top1_ok, B);
    EXPECT_TRUE(st.max_lg < 1e-3f && st.max_v < 1e-3f && st.max_m < 1e-3f && st.max_p < 1e-3f);
    EXPECT_TRUE(st.top1_ok == B);
  }

  // 3. INT8 FP16-ODE (Spec 02 §1) + 4-thread parallel parity
  {
    EvalT ev1(PrecT::kINT8_FP16ODE, 1, 64);
    ev1.EvalBatch(planes_u8.data(), B, got_lg.data(), got_v.data(),
                  got_m.data(), n_pr > 0 ? got_p.data() : nullptr);
    const auto st = Compare(B, n_act, n_pr, ref_lg_o, got_lg, ref_v_o, got_v, ref_m_o, got_m, ref_p_o, got_p);
    std::printf("  INT8-FP16ODE  : max_lg=%.2e max_v=%.2e max_m=%.2e max_p=%.2e top1=%d/%d\n",
                st.max_lg, st.max_v, st.max_m, st.max_p, st.top1_ok, B);
    EXPECT_TRUE(st.max_lg < 1e-3f && st.max_v < 1e-3f && st.max_m < 1e-3f && st.max_p < 1e-3f);
    EXPECT_TRUE(st.top1_ok == B);

    // 4-thread determinism check vs 1-thread
    std::vector<float> mt_lg(sz_lg), mt_v(sz_b), mt_m(sz_b), mt_p(sz_pr);
    EvalT ev4(PrecT::kINT8_FP16ODE, 4, 64);
    ev4.EvalBatch(planes_u8.data(), B, mt_lg.data(), mt_v.data(),
                  mt_m.data(), n_pr > 0 ? mt_p.data() : nullptr);
    const auto smt = Compare(B, n_act, n_pr, got_lg, mt_lg, got_v, mt_v, got_m, mt_m, got_p, mt_p);
    EXPECT_TRUE(smt.max_lg == 0.0f && smt.max_v == 0.0f && smt.max_m == 0.0f && smt.max_p == 0.0f);
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string ckpt_hex9 = "tests/synth_hex9_f0.mgv3";
  std::string ckpt_go9 = "tests/synth_go9_pass.mgv3";
  std::string ckpt_chess = "tests/synth_chess_bil.mgv3";
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    if (flag == "--hex9") ckpt_hex9 = argv[i + 1];
    else if (flag == "--go9") ckpt_go9 = argv[i + 1];
    else if (flag == "--chess") ckpt_chess = argv[i + 1];
  }

  VerifySyntheticModel<spinor_turbo::avx2_synth_hex9_f0::Evaluator,
                       spinor_turbo::avx2_synth_hex9_f0::Precision>("synth_hex9_f0", ckpt_hex9, 101u);
  VerifySyntheticModel<spinor_turbo::avx2_synth_go9_pass::Evaluator,
                       spinor_turbo::avx2_synth_go9_pass::Precision>("synth_go9_pass", ckpt_go9, 202u);
  VerifySyntheticModel<spinor_turbo::avx2_synth_chess_bil::Evaluator,
                       spinor_turbo::avx2_synth_chess_bil::Precision>("synth_chess_bil", ckpt_chess, 303u);

  std::printf("\n================================================================================\n");
  if (g_fail == 0) {
    std::printf("[ALL %d SPINORFLOW AVX2/VNNI CODEGEN PARITY ASSERTIONS PASSED! (0 FAILURES)]\n", g_pass);
    std::printf("================================================================================\n");
    return 0;
  }
  std::printf("[FAILED: %d assertions failed (%d passed)]\n", g_fail, g_pass);
  std::printf("================================================================================\n");
  return 1;
}
