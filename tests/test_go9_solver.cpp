// =============================================================================
// SpinorFlow :: Exhaustive CPU Unit Test Suite for Go 9x9 Bitboard & Solver
//   Tests `go9_bitboard.h` + `go9_solver.h` + `TurboMcts<Go9MctsState>`:
//     1. Single-stone & multi-stone capture, simple ko prohibition, suicide legality
//     2. True 1-point eye detection & Chinese/Tromp-Taylor area scoring
//     3. LadderCaptureDFS (capturable ladder vs escaped ladder)
//     4. Exact 8-fold D4 symmetry bijection, plane equivariance & D4CanonHash
//     5. Full TurboMcts<Go9MctsState> integration (8-fold D4 ensemble + D4 TT)
// =============================================================================

#include "spinorflow/eval_interface.h"
#include "spinorflow/go9_bitboard.h"
#include "spinorflow/go9_solver.h"
#include "spinorflow/turbo_mcts.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

using namespace go9_turbo;
using namespace spinor_turbo;

int g_pass = 0;
int g_fail = 0;

void Check(bool cond, const char* expr) {
  if (cond) ++g_pass;
  else {
    ++g_fail;
    std::fprintf(stderr, "  [FAIL] %s\n", expr);
  }
}

#define EXPECT_TRUE(cond) Check((cond), #cond)

class UniformGo9Evaluator final : public IEvaluator {
 public:
  UniformGo9Evaluator() {
    spec_.game_id = kGameGo9;
    spec_.policy_mode = kPolicyPerSitePass;
    spec_.R = 9; spec_.C = 9; spec_.N = 81; spec_.C_in = 4;
    spec_.n_actions = 82; spec_.n_promo = 0; spec_.max_batch = 32;
  }
  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override { return "UniformGo9CPU"; }
  void EvalBatch(const uint8_t*, int B, float* out_logits, float* out_val,
                 float* out_mar = nullptr, float* out_promo = nullptr) override {
    std::memset(out_logits, 0, size_t(B) * 82 * sizeof(float));
    std::memset(out_val, 0, size_t(B) * sizeof(float));
    if (out_mar) std::memset(out_mar, 0, size_t(B) * sizeof(float));
    (void)out_promo;
  }

 private:
  EvalSpec spec_;
};

void Test1_CaptureKoSuicideAndEye() {
  std::printf("[TEST 1] Go 9x9 Capture, Simple Ko, Suicide Legality & True Eye\n");
  // 1A: Corner capture at (0,0): W plays (0,0), B surrounds (0,1) and (1,0) -> W captured!
  Go9State st;
  EXPECT_TRUE(st.Play(0 * 9 + 1));  // B (0,1)
  EXPECT_TRUE(st.Play(0 * 9 + 0));  // W (0,0)
  EXPECT_TRUE(st.Play(1 * 9 + 0));  // B (1,0) -> captures W(0,0)!
  EXPECT_TRUE((st.white & (u128(1) << 0)) == 0);
  // Playing W at (0,0) is now suicide -> MUST be illegal!
  EXPECT_TRUE(!st.IsLegal(0));
  EXPECT_TRUE(!st.Play(0));

  // 1B: Classic simple ko at (1,1) / (1,2)
  //   B: (0,1), (2,1), (1,0)
  //   W: (0,2), (2,2), (1,3), (1,1)
  //   B plays (1,2) -> captures W(1,1) -> ko_point == (1,1) -> immediate W recapture illegal!
  Go9State ko;
  ko.black = (u128(1) << (0 * 9 + 1)) | (u128(1) << (2 * 9 + 1)) | (u128(1) << (1 * 9 + 0));
  ko.white = (u128(1) << (0 * 9 + 2)) | (u128(1) << (2 * 9 + 2)) | (u128(1) << (1 * 9 + 3)) |
             (u128(1) << (1 * 9 + 1));
  ko.to_move = kBlack;
  EXPECT_TRUE(ko.Play(1 * 9 + 2));  // captures W(1,1)
  EXPECT_TRUE(ko.ko_point == 1 * 9 + 1);
  EXPECT_TRUE(!ko.IsLegal(1 * 9 + 1));  // immediate recapture forbidden by simple ko!

  // 1C: True corner eye at (0,0) for Black (B at (0,1),(1,0),(1,1))
  Go9State eye;
  eye.black = (u128(1) << (0 * 9 + 1)) | (u128(1) << (1 * 9 + 0)) | (u128(1) << (1 * 9 + 1));
  EXPECT_TRUE(eye.IsTrueSimpleEye(0, kBlack));
  eye.white = (u128(1) << (1 * 9 + 1));
  eye.black ^= (u128(1) << (1 * 9 + 1));
  EXPECT_TRUE(!eye.IsTrueSimpleEye(0, kBlack));  // enemy diagonal breaks corner eye!
}

void Test2_LadderAndChineseScoring() {
  std::printf("[TEST 2] Go 9x9 LadderCaptureDFS & Double-Pass Chinese Area Score\n");
  // Corner stone W(0,0) in 1-lib atari by B(0,1), B to move -> immediately capturable!
  Go9State lad;
  lad.black = (u128(1) << (0 * 9 + 1));
  lad.white = (u128(1) << (0 * 9 + 0));
  lad.to_move = kBlack;
  int budget = 256;
  EXPECT_TRUE(go9_turbo::detail::LadderCaptureDFS(lad, 0, kWhite, 16, budget));

  // Center stone W(4,4) with 4 liberties -> NOT capturable in a ladder!
  Go9State free_st;
  free_st.white = (u128(1) << (4 * 9 + 4));
  free_st.to_move = kBlack;
  budget = 256;
  EXPECT_TRUE(!go9_turbo::detail::LadderCaptureDFS(free_st, 4 * 9 + 4, kWhite, 16, budget));

  // Empty board double-pass score: B=0, W=0 -> ScoreBlack(7.5) == -7.5
  Go9State emp;
  EXPECT_TRUE(emp.Play(kPassAction));
  EXPECT_TRUE(emp.Play(kPassAction));
  EXPECT_TRUE(emp.IsTerminal());
  EXPECT_TRUE(emp.ScoreBlack(7.5f) < -7.0f && emp.ScoreBlack(7.5f) > -8.0f);
}

void Test3_D4SymmetryAndCanonHash() {
  std::printf("[TEST 3] Go 9x9 Full 8-Fold D4 Symmetry Bijection & D4CanonHash\n");
  EXPECT_TRUE(spinor_turbo::detail::HasSymmetry<Go9MctsState>::value);
  EXPECT_TRUE(spinor_turbo::detail::HasCanonicalSymTt<Go9MctsState>::value);

  Go9MctsState g0;
  for (int s = 0; s < 8; ++s) {
    for (int a = 0; a < kNumActions; ++a) {
      EXPECT_TRUE(g0.UnmapPolicyIndex(s, g0.MapPolicyIndex(s, a)) == a);
      EXPECT_TRUE(g0.MapPolicyIndex(s, g0.UnmapPolicyIndex(s, a)) == a);
    }
    EXPECT_TRUE(g0.MapPolicyIndex(s, kPassAction) == kPassAction);
  }

  // Build asymmetric position and verify ALL 8 D4 images yield identical D4CanonHash & canonical planes!
  Go9State base;
  const int seq[5] = {2 * 9 + 2, 6 * 9 + 6, 2 * 9 + 6, 3 * 9 + 5, 4 * 9 + 2};
  for (int m : seq) EXPECT_TRUE(base.Play(m));

  int base_csym = -1;
  const uint64_t base_ch = base.D4CanonHash(&base_csym);
  uint8_t base_planes[kPlaneBytes];
  base.EncodePlanesSymU8(base_csym, base_planes);

  for (int s = 0; s < 8; ++s) {
    Go9State img;
    for (int m : seq) EXPECT_TRUE(img.Play(D4MapPoint(m, s)));
    int csym = -1;
    const uint64_t ch = img.D4CanonHash(&csym);
    EXPECT_TRUE(ch == base_ch);
    uint8_t pl[kPlaneBytes];
    img.EncodePlanesSymU8(csym, pl);
    EXPECT_TRUE(std::memcmp(pl, base_planes, kPlaneBytes) == 0);
  }
}

void Test4_TurboMctsIntegration() {
  std::printf("[TEST 4] TurboMcts<Go9MctsState> Integration (8-Fold D4 Ensemble + D4 TT)\n");
  UniformGo9Evaluator eval;
  MctsConfig cfg;
  cfg.batch_size = 8;
  cfg.num_threads = 2;
  cfg.tt_entries = 4096;
  cfg.max_nodes = 8192;
  cfg.max_edges = 524288;
  TurboMcts<Go9MctsState> mcts(&eval, cfg);

  Go9MctsState gs;
  SearchLimits lim; lim.movetime_ms = 12.0; lim.reuse_tree = false;
  auto res = mcts.Search(gs, lim);
  EXPECT_TRUE(res.root_sym_evals == 8);
  EXPECT_TRUE(res.new_sims > 20 && res.elapsed_ms <= 25.0);
  EXPECT_TRUE(res.best_move < uint32_t(kNumActions));
  EXPECT_TRUE(mcts.CheckZeroLeakedVloss());
}

}  // namespace

int main() {
  std::printf("================================================================================\n");
  std::printf("SPINORFLOW :: GO 9x9 BITBOARD + SOLVER + MCTS EXHAUSTIVE CPU TEST SUITE\n");
  std::printf("================================================================================\n");
  Test1_CaptureKoSuicideAndEye();
  Test2_LadderAndChineseScoring();
  Test3_D4SymmetryAndCanonHash();
  Test4_TurboMctsIntegration();
  std::printf("================================================================================\n");
  if (g_fail == 0) {
    std::printf("[ALL %d SPINORFLOW GO9 ASSERTIONS PASSED! (0 FAILURES)]\n", g_pass);
    return 0;
  }
  std::printf("[FAILED: %d assertions failed (%d passed)]\n", g_fail, g_pass);
  return 1;
}
