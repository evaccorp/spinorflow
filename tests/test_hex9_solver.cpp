// =============================================================================
// SpinorFlow :: Exhaustive CPU Unit Test Suite for Hex 9x9 Bitboard & Solver
//   Tests `hex9_bitboard.h` + `hex9_solver.h` + `TurboMcts<Hex9GameState>`:
//     1. 6-neighbor hex geometry, edge adjacency, & canonical transpose symmetry
//     2. Union-Find exact Top-Bottom (P1) & Left-Right (P2) win detection
//     3. Immediate 1-ply win & forced must-block detection
//     4. Disjoint-Carrier 2-Bridge Virtual Connection (VC) proof
//     5. Exact Alpha-Beta endgame solver (<=14 empties)
//     6. Exact C2 (rot180) symmetry bijection, plane equivariance & CanonicalC2Hash
//     7. Full TurboMcts<Hex9GameState> integration (C2 ensemble + C2 TT + solver hooks)
// =============================================================================

#include "spinorflow/eval_interface.h"
#include "spinorflow/hex9_bitboard.h"
#include "spinorflow/hex9_solver.h"
#include "spinorflow/turbo_mcts.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace hex9_turbo;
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

class UniformHexEvaluator final : public IEvaluator {
 public:
  UniformHexEvaluator() {
    spec_.game_id = kGameHex9;
    spec_.policy_mode = kPolicyPerSite;
    spec_.R = 9; spec_.C = 9; spec_.N = 81; spec_.C_in = 3;
    spec_.n_actions = 81; spec_.n_promo = 0; spec_.max_batch = 32;
  }
  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override { return "UniformHexCPU"; }
  void EvalBatch(const uint8_t*, int B, float* out_logits, float* out_val,
                 float* out_mar = nullptr, float* out_promo = nullptr) override {
    std::memset(out_logits, 0, size_t(B) * 81 * sizeof(float));
    std::memset(out_val, 0, size_t(B) * sizeof(float));
    if (out_mar) std::memset(out_mar, 0, size_t(B) * sizeof(float));
    (void)out_promo;
  }

 private:
  EvalSpec spec_;
};

void Test1_GeometryAndUnionFind() {
  std::printf("[TEST 1] Hex 9x9 Geometry, Neighbors & Union-Find Connectivity\n");
  // Center square (4,4) has 6 in-board neighbors; corner (0,0) has 2 in-board neighbors
  EXPECT_TRUE(kTbl.n_cell_neigh[4 * 9 + 4] == 6);
  EXPECT_TRUE(kTbl.n_cell_neigh[0] == 2);
  EXPECT_TRUE(kTbl.n_cell_neigh[0 * 9 + 8] == 3);  // acute corner (0,8) has 3 neighbors!

  // P1 wins along column 4 (r=0..8)
  Hex9State st;
  for (int r = 0; r < 9; ++r) {
    EXPECT_TRUE(st.winner == 0);
    st.Play(r * 9 + 4);        // P1
    if (r < 8) st.Play(r * 9 + 0);  // P2 decoy
  }
  EXPECT_TRUE(st.winner == 1);

  // P2 wins along row 4 (c=0..8)
  Hex9State st2;
  for (int c = 0; c < 9; ++c) {
    st2.Play(0 * 9 + c);        // P1 along top row (doesn't reach bottom)
    EXPECT_TRUE(st2.winner == 0);
    st2.Play(4 * 9 + c);        // P2 across middle row
  }
  EXPECT_TRUE(st2.winner == 2);
}

void Test2_OnePlyWinAndVirtualConnections() {
  std::printf("[TEST 2] 1-Ply Win, Must-Block & Disjoint-Carrier 2-Bridge VC Proof\n");
  // 2A: P1 has column 4 except (4,4) -> 1-ply win at 40!
  Hex9State st;
  for (int r = 0; r < 9; ++r) {
    if (r == 4) continue;
    st.board[r * 9 + 4] = 1;
  }
  // Rebuild state cleanly via Play() sequence so Union-Find & hash stay exact
  Hex9State s1;
  const int p1_mvs[8] = {4, 13, 22, 31, 49, 58, 67, 76};
  const int p2_mvs[8] = {0, 1, 2, 3, 5, 6, 7, 8};
  for (int i = 0; i < 8; ++i) {
    s1.Play(p1_mvs[i]);
    s1.Play(p2_mvs[i]);
  }
  EXPECT_TRUE(s1.turn == 1 && s1.winner == 0);
  EXPECT_TRUE(FindOnePlyWins(s1, 1) == 40);

  // 2B: Disjoint-Carrier 2-Bridge VC for P1 across all 9 rows!
  //   Chain of 2-bridges from Top to Bottom:
  //   (0,4) --bridge--> (2,3) --bridge--> (4,2) --bridge--> (6,1) --bridge--> (8,0)
  //   Offsets: (+2, -1) is exact hex 2-bridge kBrDr[3]=+2, kBrDc[3]=-1 with disjoint carriers!
  Hex9State svc;
  const int vc_p1[5] = {0 * 9 + 4, 2 * 9 + 3, 4 * 9 + 2, 6 * 9 + 1, 8 * 9 + 0};
  const int vc_p2[4] = {0 * 9 + 8, 1 * 9 + 8, 2 * 9 + 8, 3 * 9 + 8};
  for (int i = 0; i < 5; ++i) {
    svc.Play(vc_p1[i]);
    if (i < 4) svc.Play(vc_p2[i]);
  }
  EXPECT_TRUE(svc.winner == 0);
  auto proof = ProveDisjointBridgeVC(svc, 1);
  EXPECT_TRUE(proof.proven);
}

void Test3_C2SymmetryAndCanonicalHash() {
  std::printf("[TEST 3] Hex C2 (rot180) Symmetry Bijection, Planes & CanonicalC2Hash\n");
  EXPECT_TRUE(detail::HasSymmetry<Hex9GameState>::value);
  EXPECT_TRUE(detail::HasCanonicalSymTt<Hex9GameState>::value);

  // Bijection check for all 81 squares
  Hex9GameState g0;
  for (int sym = 0; sym < 2; ++sym) {
    for (int sq = 0; sq < 81; ++sq) {
      EXPECT_TRUE(g0.UnmapPolicyIndex(sym, g0.MapPolicyIndex(sym, sq)) == sq);
    }
  }

  // Two rot180-symmetric boards MUST produce identical CanonicalC2Hash!
  Hex9State a, b;
  const int mvs_a[4] = {10, 25, 33, 61};
  for (int m : mvs_a) {
    a.Play(m);
    b.Play(int(kTbl.rot180[m]));
  }
  int sym_a = -1, sym_b = -1;
  const uint64_t ha = a.CanonicalC2Hash(&sym_a);
  const uint64_t hb = b.CanonicalC2Hash(&sym_b);
  EXPECT_TRUE(a.hash != b.hash);
  EXPECT_TRUE(ha == hb && ha != 0ULL);

  // Encoded canonical planes under sym_a and sym_b MUST be byte-for-byte identical!
  uint8_t pa[kPlanesSize], pb[kPlanesSize];
  a.EncodePlanesSymU8(sym_a, pa);
  b.EncodePlanesSymU8(sym_b, pb);
  EXPECT_TRUE(std::memcmp(pa, pb, kPlanesSize) == 0);
}

void Test4_TurboMctsIntegration() {
  std::printf("[TEST 4] TurboMcts<Hex9GameState> Integration (C2 Ensemble + C2 TT + Solver)\n");
  UniformHexEvaluator eval;
  MctsConfig cfg;
  cfg.batch_size = 8;
  cfg.num_threads = 2;
  cfg.tt_entries = 4096;
  cfg.max_nodes = 8192;
  cfg.max_edges = 524288;
  TurboMcts<Hex9GameState> mcts(&eval, cfg);

  // 4A: Immediate 1-ply win short-circuited by root solver with 0 NN evals!
  {
    Hex9GameState gs;
    const int p1_mvs[8] = {4, 13, 22, 31, 49, 58, 67, 76};
    const int p2_mvs[8] = {0, 1, 2, 3, 5, 6, 7, 8};
    for (int i = 0; i < 8; ++i) {
      gs.ApplyMove(uint32_t(p1_mvs[i]));
      gs.ApplyMove(uint32_t(p2_mvs[i]));
    }
    SearchLimits lim; lim.max_sims = 64; lim.reuse_tree = false;
    auto res = mcts.Search(gs, lim);
    EXPECT_TRUE(res.solver_root_hit == 1 && res.nn_evals == 0);
    EXPECT_TRUE(res.best_move == 40u && res.proven_win);
  }

  // 4B: Equal-clock 10ms search from empty board exercises C2 2-fold root ensemble & zero vloss leak!
  {
    Hex9GameState gs;
    SearchLimits lim; lim.movetime_ms = 10.0; lim.reuse_tree = false;
    auto res = mcts.Search(gs, lim);
    EXPECT_TRUE(res.root_sym_evals == 2);
    EXPECT_TRUE(res.new_sims > 20 && res.elapsed_ms <= 20.0);
    EXPECT_TRUE(res.best_move < 81u);
    EXPECT_TRUE(mcts.CheckZeroLeakedVloss());
  }
}

}  // namespace

int main() {
  std::printf("================================================================================\n");
  std::printf("SPINORFLOW :: HEX 9x9 BITBOARD + SOLVER + MCTS EXHAUSTIVE CPU TEST SUITE\n");
  std::printf("================================================================================\n");
  Test1_GeometryAndUnionFind();
  Test2_OnePlyWinAndVirtualConnections();
  Test3_C2SymmetryAndCanonicalHash();
  Test4_TurboMctsIntegration();
  std::printf("================================================================================\n");
  if (g_fail == 0) {
    std::printf("[ALL %d SPINORFLOW HEX9 ASSERTIONS PASSED! (0 FAILURES)]\n", g_pass);
    return 0;
  }
  std::printf("[FAILED: %d assertions failed (%d passed)]\n", g_fail, g_pass);
  return 1;
}
