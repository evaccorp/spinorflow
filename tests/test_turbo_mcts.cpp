// =============================================================================
// Exhaustive CPU Unit Test & Throughput Benchmark Suite for Spinor Turbo MCTS
//   Verifies `eval_interface.h` + `turbo_mcts.h`:
//     1. Exact Minimax optimality on 3x3 Line-Game (0 losses as X & O, uniform eval!)
//     2. Exact Chess 4096+4 promotion prior conservation (no 4x promo mass inflation)
//     3. Optional TryExactSolverRoot & TryExactSolverNode hooks + proven win/loss
//     4. Multi-slot zero-copy async GPU ring-buffer pipelining + HybridEvaluator
//     5. Multi-threaded (8-thread) lock-free parallel CPU search + tiny-arena safety
//     6. Exact tree reuse (AdvanceRoot) + live-subtree compaction (CompactLiveSubtree)
//     7. Equal-clock movetime_ms budget accuracy (5ms/20ms/50ms) + pure MCTS sims/s
//     8. LCB (Lower Confidence Bound) root move selection + visit-share gating
//     9. Sharded non-blocking Zobrist NN-Eval TT (1T & 8T concurrent, ClearTt)
//    10. Symmetry root-ensembling (D4 8-fold) + random leaf symmetry unmapping
// =============================================================================

#include "spinorflow/eval_interface.h"
#include "spinorflow/turbo_mcts.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <condition_variable>
#include <thread>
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
#define EXPECT_NEAR(a, b, tol) \
  do { \
    const double _a = double(a), _b = double(b), _t = double(tol); \
    char _buf[160]; \
    std::snprintf(_buf, sizeof(_buf), "(got=%.9g expected=%.9g tol=%.2e)", _a, _b, _t); \
    Check(std::fabs(_a - _b) <= _t, #a " ~= " #b, _buf); \
  } while (0)

// =============================================================================
// Fast Bitboard 3x3 Line-Game (Grid3x3) GameState (NO solver hooks — tests pure trait!)
// =============================================================================
struct Grid3x3State {
  using Move = uint32_t;
  static constexpr int kMaxLegalMoves = 9;
  static constexpr uint16_t kWinMasks[8] = {
      0b000000111u, 0b000111000u, 0b111000000u,
      0b001001001u, 0b010010010u, 0b100100100u,
      0b100010001u, 0b001010100u,
  };

  uint16_t bb[2] = {0u, 0u};  // bb[0]=X, bb[1]=O
  int stm = 0;

  static bool HasWin(uint16_t m) {
    for (uint16_t w : kWinMasks) if ((m & w) == w) return true;
    return false;
  }

  bool IsTerminal(float& out_val_stm) const {
    if (HasWin(bb[stm]))     { out_val_stm = +1.0f; return true; }
    if (HasWin(bb[stm ^ 1])) { out_val_stm = -1.0f; return true; }
    if ((bb[0] | bb[1]) == 0x1FFu) { out_val_stm = 0.0f; return true; }
    return false;
  }

  int GenerateLegalMoves(Move* out) const {
    const uint16_t occ = static_cast<uint16_t>(bb[0] | bb[1]);
    int n = 0;
    for (uint32_t sq = 0; sq < 9u; ++sq) {
      if (!(occ & (1u << sq))) out[n++] = sq;
    }
    return n;
  }

  void ApplyMove(Move m) {
    bb[stm] = static_cast<uint16_t>(bb[stm] | (1u << m));
    stm ^= 1;
  }

  void EncodePlanes(uint8_t* out_u8) const {
    std::memset(out_u8, 0, 27);
    const uint16_t me = bb[stm], op = bb[stm ^ 1];
    for (int sq = 0; sq < 9; ++sq) {
      if (me & (1u << sq))      out_u8[0 * 9 + sq] = 1u;
      else if (op & (1u << sq)) out_u8[1 * 9 + sq] = 1u;
      else                      out_u8[2 * 9 + sq] = 1u;
    }
  }

  int PolicyIndex(Move m) const { return int(m); }
  int PromoIndex(Move) const { return -1; }

  uint64_t Hash() const {
    uint64_t h = (uint64_t(bb[0]) << 16) | uint64_t(bb[1]) | (uint64_t(stm) << 32);
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27; h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
  }
};

// Exact Minimax Oracle for 3x3 Line-Game verification
int Grid3x3Minimax(const Grid3x3State& st) {
  float tv = 0.0f;
  if (st.IsTerminal(tv)) return (tv > 0.5f) ? +1 : ((tv < -0.5f) ? -1 : 0);
  uint32_t moves[9];
  const int n = st.GenerateLegalMoves(moves);
  int best = -2;
  for (int i = 0; i < n; ++i) {
    Grid3x3State nx = st;
    nx.ApplyMove(moves[i]);
    const int sc = -Grid3x3Minimax(nx);
    if (sc > best) best = sc;
    if (best == +1) break;
  }
  return best;
}

// 3x3 Line-Game variant WITH exact 1-ply root & node solver hooks!
struct Grid3x3SolvedState : Grid3x3State {
  SolverResult TryExactSolverRoot(double /*budget_ms*/) const {
    SolverResult sr;
    Move moves[9];
    const int n = GenerateLegalMoves(moves);
    // Immediate 1-ply forced win check
    for (int i = 0; i < n; ++i) {
      if (HasWin(static_cast<uint16_t>(bb[stm] | (1u << moves[i])))) {
        sr.solved = true;
        sr.has_best_move = true;
        sr.best_move = moves[i];
        sr.value = +1.0f;
        sr.nodes_searched = n;
        return sr;
      }
    }
    return sr;
  }

  SolverResult TryExactSolverNode() const {
    SolverResult sr;
    Move moves[9];
    const int n = GenerateLegalMoves(moves);
    for (int i = 0; i < n; ++i) {
      if (HasWin(static_cast<uint16_t>(bb[stm] | (1u << moves[i])))) {
        sr.solved = true;
        sr.has_best_move = true;
        sr.best_move = moves[i];
        sr.value = +1.0f;
        sr.nodes_searched = n;
        return sr;
      }
    }
    return sr;
  }
};

// Synthetic Chess-Promo State to test exact 4096 + 4 promotion prior conservation!
struct MiniChessPromoState {
  using Move = uint32_t;  // bits 0..5 = from, bits 6..11 = to, bits 12..14 = promo+1 (0=none, 1..4=Q/R/B/N)
  static constexpr int kMaxLegalMoves = 16;
  int ply = 0;

  static Move MakeMove(int fr, int to, int promo = -1) {
    return uint32_t(fr) | (uint32_t(to) << 6) | (uint32_t(promo + 1) << 12);
  }

  bool IsTerminal(float& out_val_stm) const {
    if (ply >= 2) { out_val_stm = 0.0f; return true; }
    return false;
  }

  int GenerateLegalMoves(Move* out) const {
    // 1 non-promo move (8->16) + 4 promo moves sharing (48->56) with promo=0,1,2,3!
    out[0] = MakeMove(8, 16, -1);
    out[1] = MakeMove(48, 56, 0);  // Q
    out[2] = MakeMove(48, 56, 1);  // R
    out[3] = MakeMove(48, 56, 2);  // B
    out[4] = MakeMove(48, 56, 3);  // N
    return 5;
  }

  void ApplyMove(Move) { ++ply; }
  void EncodePlanes(uint8_t* out_u8) const { std::memset(out_u8, 0, 18 * 64); out_u8[ply & 63] = 1u; }
  int PolicyIndex(Move m) const { return int(m & 63u) * 64 + int((m >> 6) & 63u); }
  int PromoIndex(Move m) const { return int((m >> 12) & 7u) - 1; }
  uint64_t Hash() const { return 0xC4E55000ULL + uint64_t(ply); }
};

// Fast thread-safe uniform CPU evaluator (models AVX2 backend)
class UniformCpuEvaluator final : public IEvaluator {
 public:
  explicit UniformCpuEvaluator(const EvalSpec& sp, int spin_iters = 0)
      : spec_(sp), spin_iters_(spin_iters) {}

  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override { return "UniformCPU"; }
  bool IsGpuBackend() const override { return false; }

  void EvalBatch(const uint8_t* /*planes_u8*/, int B,
                 float* out_logits, float* out_val,
                 float* out_mar = nullptr,
                 float* out_promo = nullptr) override {
    call_count.fetch_add(1, std::memory_order_relaxed);
    board_count.fetch_add(B, std::memory_order_relaxed);
    if (spin_iters_ > 0) {
      volatile float acc = 1.0f;
      for (int i = 0; i < spin_iters_ * B; ++i) acc = acc * 1.00001f + 0.00001f;
    }
    std::memset(out_logits, 0, size_t(B) * size_t(spec_.n_actions) * sizeof(float));
    std::memset(out_val, 0, size_t(B) * sizeof(float));
    if (out_mar) std::memset(out_mar, 0, size_t(B) * sizeof(float));
    if (out_promo && spec_.n_promo > 0) {
      std::memset(out_promo, 0, size_t(B) * size_t(spec_.n_promo) * sizeof(float));
    }
  }

  std::atomic<int> call_count{0};
  std::atomic<int> board_count{0};

 private:
  EvalSpec spec_;
  int spin_iters_ = 0;
};

// Chess promo test evaluator with exact known logits & promo logits
class ChessPromoTestEvaluator final : public IEvaluator {
 public:
  ChessPromoTestEvaluator() {
    spec_.game_id = kGameChess; spec_.policy_mode = kPolicyBilinear;
    spec_.R = 8; spec_.C = 8; spec_.N = 64; spec_.C_in = 18;
    spec_.n_actions = 4096; spec_.n_promo = 4; spec_.max_batch = 16;
  }
  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override { return "ChessPromoMock"; }

  void EvalBatch(const uint8_t*, int B, float* out_logits, float* out_val,
                 float* out_mar = nullptr, float* out_promo = nullptr) override {
    std::memset(out_logits, 0, size_t(B) * 4096 * sizeof(float));
    for (int b = 0; b < B; ++b) {
      out_logits[b * 4096 + 8 * 64 + 16]  = 2.0f;  // non-promo move
      out_logits[b * 4096 + 48 * 64 + 56] = 2.0f;  // promo square (equal base logit!)
      out_val[b] = 0.25f;
      if (out_mar) out_mar[b] = 0.0f;
      if (out_promo) {
        out_promo[b * 4 + 0] = 3.0f;  // Queen strongly preferred
        out_promo[b * 4 + 1] = 0.0f;
        out_promo[b * 4 + 2] = 0.0f;
        out_promo[b * 4 + 3] = 0.0f;
      }
    }
  }

 private:
  EvalSpec spec_;
};

// Realistic 2-slot Async GPU Ring-Buffer Mock (background stream thread simulating PTX CUDA Graph!)
class MockAsyncGpuEvaluator final : public IEvaluator {
 public:
  MockAsyncGpuEvaluator(const EvalSpec& sp, int n_slots = 2, int latency_us = 60)
      : spec_(sp), n_slots_(n_slots), latency_us_(latency_us), slots_(static_cast<size_t>(n_slots)) {
    for (int s = 0; s < n_slots_; ++s) {
      auto& sl = slots_[static_cast<size_t>(s)];
      sl.planes.assign(size_t(sp.max_batch) * size_t(sp.PlaneBytes()), 0u);
      sl.logits.assign(size_t(sp.max_batch) * size_t(sp.n_actions), 0.0f);
      sl.val.assign(size_t(sp.max_batch), 0.0f);
      sl.mar.assign(size_t(sp.max_batch), 0.0f);
      if (sp.n_promo > 0) sl.promo.assign(size_t(sp.max_batch) * size_t(sp.n_promo), 0.0f);
    }
    worker_ = std::thread([this]() { WorkerLoop(); });
  }

  ~MockAsyncGpuEvaluator() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override { return "MockAsyncPTX"; }
  bool IsGpuBackend() const override { return true; }
  int NumSlots() const override { return n_slots_; }

  EvalBuffer AcquireSlot(int slot_id) override {
    auto& sl = slots_[static_cast<size_t>(slot_id % n_slots_)];
    EvalBuffer b;
    b.planes_u8 = sl.planes.data();
    b.logits    = sl.logits.data();
    b.val       = sl.val.data();
    b.mar       = sl.mar.data();
    b.promo     = spec_.n_promo > 0 ? sl.promo.data() : nullptr;
    b.max_batch = spec_.max_batch;
    b.slot_id   = slot_id;
    return b;
  }

  void SubmitSlotAsync(int slot_id, int B) override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      auto& sl = slots_[static_cast<size_t>(slot_id % n_slots_)];
      sl.pending_B = B;
      sl.done = false;
      queue_.push_back(slot_id % n_slots_);
      ++inflight_;
      if (inflight_ > max_inflight_seen) max_inflight_seen = inflight_;
    }
    cv_.notify_one();
  }

  void WaitSlot(int slot_id) override {
    std::unique_lock<std::mutex> lk(mu_);
    auto& sl = slots_[static_cast<size_t>(slot_id % n_slots_)];
    cv_done_.wait(lk, [&]() { return sl.done; });
  }

  void EvalBatch(const uint8_t* planes_u8, int B, float* out_logits, float* out_val,
                 float* out_mar = nullptr, float* out_promo = nullptr) override {
    EvalBuffer buf = AcquireSlot(0);
    std::memcpy(buf.planes_u8, planes_u8, size_t(B) * size_t(spec_.PlaneBytes()));
    SubmitSlotAsync(0, B);
    WaitSlot(0);
    std::memcpy(out_logits, buf.logits, size_t(B) * size_t(spec_.n_actions) * sizeof(float));
    std::memcpy(out_val, buf.val, size_t(B) * sizeof(float));
    if (out_mar) std::memcpy(out_mar, buf.mar, size_t(B) * sizeof(float));
    if (out_promo && spec_.n_promo > 0) {
      std::memcpy(out_promo, buf.promo, size_t(B) * size_t(spec_.n_promo) * sizeof(float));
    }
  }

  std::atomic<int> gpu_batches{0};
  std::atomic<int> gpu_boards{0};
  int max_inflight_seen = 0;

 private:
  struct SlotData {
    std::vector<uint8_t> planes;
    std::vector<float> logits, val, mar, promo;
    int pending_B = 0;
    bool done = true;
  };

  void WorkerLoop() {
    while (true) {
      int sid = -1;
      int B = 0;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
        if (stop_ && queue_.empty()) return;
        sid = queue_.front();
        queue_.erase(queue_.begin());
        B = slots_[static_cast<size_t>(sid)].pending_B;
      }
      if (latency_us_ > 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(latency_us_));
      }
      auto& sl = slots_[static_cast<size_t>(sid)];
      std::fill(sl.logits.begin(), sl.logits.begin() + size_t(B) * size_t(spec_.n_actions), 0.0f);
      std::fill(sl.val.begin(), sl.val.begin() + size_t(B), 0.0f);
      gpu_batches.fetch_add(1, std::memory_order_relaxed);
      gpu_boards.fetch_add(B, std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> lk(mu_);
        sl.done = true;
        --inflight_;
      }
      cv_done_.notify_all();
    }
  }

  EvalSpec spec_;
  int n_slots_ = 2;
  int latency_us_ = 60;
  std::vector<SlotData> slots_;
  std::vector<int> queue_;
  std::mutex mu_;
  std::condition_variable cv_, cv_done_;
  bool stop_ = false;
  int inflight_ = 0;
  std::thread worker_;
};

EvalSpec MakeGrid3x3EvalSpec(int max_batch = 64) {
  EvalSpec sp;
  sp.game_id = kGameTTT; sp.policy_mode = kPolicyPerSite;
  sp.R = 3; sp.C = 3; sp.N = 9; sp.C_in = 3;
  sp.n_actions = 9; sp.n_promo = 0; sp.max_batch = max_batch;
  return sp;
}

// =============================================================================
// TEST 1: Exact Minimax Optimality on 3x3 Line-Game (Zero Solver, Uniform Dummy Eval!)
// =============================================================================
void Test1_Grid3x3MinimaxOptimality() {
  std::printf("\n[TEST 1] 3x3 Line-Game Exact Minimax Optimality (Pure PUCT + Uniform Dummy Eval)\n");
  UniformCpuEvaluator eval(MakeGrid3x3EvalSpec(32));
  MctsConfig cfg;
  cfg.batch_size = 8;
  cfg.max_nodes = 16384;
  cfg.max_edges = 131072;
  TurboMcts<Grid3x3State> mcts(&eval, cfg);

  // 1A: Immediate 1-ply win detection (X at 0, 1 -> MUST play 2 and prove win!)
  {
    Grid3x3State st;
    st.ApplyMove(0); st.ApplyMove(3); st.ApplyMove(1); st.ApplyMove(4);
    SearchLimits lim; lim.max_sims = 64; lim.reuse_tree = false;
    auto res = mcts.Search(st, lim);
    EXPECT_TRUE(res.best_move == 2u);
    EXPECT_TRUE(res.proven_win);
    EXPECT_TRUE(res.total_sims == 64 && res.new_sims == 64);
    EXPECT_TRUE(!res.pv.empty() && res.pv[0] == 2u);
  }

  // 1B: Mandatory 1-ply block (O threatens 0,1->2; X must block 2!)
  {
    Grid3x3State st;
    st.ApplyMove(4); st.ApplyMove(0); st.ApplyMove(8); st.ApplyMove(1);
    // Board: X at 4,8; O at 0,1; X to move. X can win at 0? No, 0 is O. Wait: 4,8 diagonal needs 0 (taken by O)!
    // So X MUST block O's 0,1->2 threat!
    SearchLimits lim; lim.max_sims = 256; lim.reuse_tree = false;
    auto res = mcts.Search(st, lim);
    EXPECT_TRUE(res.best_move == 2u);
  }

  // 1C: Play 20 full games (10 as X, 10 as O) against Minimax Oracle -> 0 losses!
  //   With pure zero-value uniform eval + Exact MCTS-Solver propagation, 1600 sims reaches
  //   depth 5-7 forks from ply 0/1 and proves exact minimax lines!
  int losses = 0;
  for (int g = 0; g < 20; ++g) {
    Grid3x3State st;
    const int mcts_side = g & 1;
    mcts.ResetTree();
    int move_no = 0;
    while (true) {
      float tv = 0.0f;
      if (st.IsTerminal(tv)) {
        const float mcts_outcome = (st.stm == mcts_side) ? tv : -tv;
        if (mcts_outcome < -0.5f) ++losses;
        break;
      }
      uint32_t mv = 0u;
      if (st.stm == mcts_side) {
        SearchLimits lim; lim.max_sims = 3200; lim.reuse_tree = true;
        auto res = mcts.Search(st, lim);
        EXPECT_TRUE(mcts.CheckZeroLeakedVloss());
        mv = res.best_move;
      } else {
        uint32_t legal[9];
        const int nl = st.GenerateLegalMoves(legal);
        int best_sc = -2;
        std::vector<uint32_t> opt_moves;
        for (int i = 0; i < nl; ++i) {
          Grid3x3State nx = st; nx.ApplyMove(legal[i]);
          const int sc = -Grid3x3Minimax(nx);
          if (sc > best_sc) { best_sc = sc; opt_moves.clear(); opt_moves.push_back(legal[i]); }
          else if (sc == best_sc) opt_moves.push_back(legal[i]);
        }
        mv = opt_moves[size_t((g * 7 + move_no * 3) % int(opt_moves.size()))];
      }
      st.ApplyMove(mv);
      mcts.AdvanceRoot(mv, st.Hash());
      ++move_no;
    }
  }
  EXPECT_TRUE(losses == 0);
  // 1D: Multi-ply forced fork (exact 3-ply mate proof with NO 1-ply win!):
  //     X={0,5}, O={1,7}, X to move -> X plays 4 (blocks O@1-4-7 AND forks 3 [3-4-5] & 8 [0-4-8])!
  //     All 4 of O's replies lose in 1 ply -> Exact MCTS-Solver MUST prove best_move == 4 && proven_win == true!
  {
    Grid3x3State fork;
    fork.ApplyMove(0); fork.ApplyMove(1); fork.ApplyMove(5); fork.ApplyMove(7);
    SearchLimits lim; lim.max_sims = 400; lim.reuse_tree = false;
    auto rf = mcts.Search(fork, lim);
    EXPECT_TRUE(rf.best_move == 4u && rf.proven_win);
    EXPECT_TRUE(mcts.CheckZeroLeakedVloss());
  }
  std::printf("  [TEST 1 DONE] 20 games vs Minimax Oracle: losses=%d | pass=%d fail=%d\n",
              losses, g_pass, g_fail);
}

// =============================================================================
// TEST 2: Exact Chess 4096+4 Promotion Prior Probability Conservation
// =============================================================================
void Test2_ChessPromoConservation() {
  std::printf("\n[TEST 2] Chess 4096+4 Promotion Prior Conservation\n");
  ChessPromoTestEvaluator eval;
  MctsConfig cfg;
  cfg.batch_size = 4;
  cfg.max_nodes = 1024;
  cfg.max_edges = 8192;
  TurboMcts<MiniChessPromoState> mcts(&eval, cfg);

  MiniChessPromoState st;
  SearchLimits lim; lim.max_sims = 1; lim.reuse_tree = false;
  auto res = mcts.Search(st, lim);
  EXPECT_TRUE(res.nn_evals == 1);

  auto stats = mcts.GetRootStats();
  EXPECT_TRUE(stats.size() == 5u);
  double p_nonpromo = 0.0, p_promo_sum = 0.0, p_queen = 0.0;
  for (const auto& s : stats) {
    const int pr = st.PromoIndex(s.move);
    if (pr < 0) p_nonpromo += s.prior;
    else {
      p_promo_sum += s.prior;
      if (pr == 0) p_queen = s.prior;
    }
  }
  const double expected_q_share = std::exp(3.0) / (std::exp(3.0) + 3.0);
  EXPECT_NEAR(p_nonpromo, 0.5, 1e-6);
  EXPECT_NEAR(p_promo_sum, 0.5, 1e-6);
  EXPECT_NEAR(p_queen, 0.5 * expected_q_share, 1e-6);
  std::printf("  [TEST 2 DONE] p_nonpromo=%.6f p_promo_sum=%.6f p_queen=%.6f | pass=%d fail=%d\n",
              p_nonpromo, p_promo_sum, p_queen, g_pass, g_fail);
}

// =============================================================================
// TEST 3: Exact Solver Hooks (TryExactSolverRoot & TryExactSolverNode)
// =============================================================================
void Test3_ExactSolverHooks() {
  std::printf("\n[TEST 3] Optional TryExactSolverRoot & TryExactSolverNode Short-Circuiting\n");
  EXPECT_TRUE(!detail::HasRootSolver<Grid3x3State>::value);
  EXPECT_TRUE(!detail::HasNodeSolver<Grid3x3State>::value);
  EXPECT_TRUE(detail::HasRootSolver<Grid3x3SolvedState>::value);
  EXPECT_TRUE(detail::HasNodeSolver<Grid3x3SolvedState>::value);

  UniformCpuEvaluator eval(MakeGrid3x3EvalSpec(16));
  MctsConfig cfg;
  cfg.batch_size = 8;
  cfg.max_nodes = 4096;
  cfg.max_edges = 32768;
  TurboMcts<Grid3x3SolvedState> mcts(&eval, cfg);

  // 3A: Root solver immediate 1-ply win -> 0 NN evals!
  {
    Grid3x3SolvedState st;
    st.ApplyMove(0); st.ApplyMove(3); st.ApplyMove(1); st.ApplyMove(4);
    SearchLimits lim; lim.max_sims = 200; lim.reuse_tree = false;
    auto res = mcts.Search(st, lim);
    EXPECT_TRUE(res.solver_root_hit == 1);
    EXPECT_TRUE(res.nn_evals == 0);
    EXPECT_TRUE(res.best_move == 2u && res.proven_win);
  }

  // 3B: Deep node solver hits during search (non-winning root where children have 1-ply wins!)
  {
    Grid3x3SolvedState st;
    st.ApplyMove(4); st.ApplyMove(0); st.ApplyMove(8); st.ApplyMove(1);
    // Root has no immediate win for X; any non-blocking move lets O win immediately in 1 ply ->
    // TryExactSolverNode fires on ALL 4 non-blocking children!
    SearchLimits lim; lim.max_sims = 128; lim.reuse_tree = false;
    auto res = mcts.Search(st, lim);
    EXPECT_TRUE(res.solver_root_hit == 0);
    EXPECT_TRUE(res.solver_node_hits >= 4);
    EXPECT_TRUE(res.best_move == 2u);
    std::printf("  [3B Node Solver] solver_node_hits=%d nn_evals=%d best=%u\n",
                res.solver_node_hits, res.nn_evals, res.best_move);
  }
  std::printf("  [TEST 3 DONE] pass=%d fail=%d\n", g_pass, g_fail);
}

// =============================================================================
// TEST 4: Multi-Slot Async GPU Ring-Buffer Pipeline + HybridEvaluator(AVX2+PTX)
// =============================================================================
void Test4_AsyncGpuRingBufferAndHybrid() {
  std::printf("\n[TEST 4] Multi-Slot Zero-Copy Async GPU Pipeline + HybridEvaluator\n");
  const EvalSpec sp = MakeGrid3x3EvalSpec(32);
  UniformCpuEvaluator cpu_eval(sp);
  MockAsyncGpuEvaluator gpu_eval(sp, /*n_slots=*/2, /*latency_us=*/80);
  HybridEvaluator hybrid(&cpu_eval, &gpu_eval, /*cpu_max_batch=*/2);

  MctsConfig cfg;
  cfg.batch_size = 16;
  cfg.num_threads = 1;
  cfg.tt_entries = 0;  // isolate pure 2-slot async GPU ring-buffer pipeline without TT bypassing GPU!
  cfg.max_nodes = 16384;
  cfg.max_edges = 131072;
  TurboMcts<Grid3x3State> mcts(&hybrid, cfg);

  Grid3x3State st;
  SearchLimits lim; lim.max_sims = 600; lim.reuse_tree = false;
  auto res = mcts.Search(st, lim);

  EXPECT_TRUE(res.new_sims == 600 && res.total_sims == 600);
  EXPECT_TRUE(mcts.CheckZeroLeakedVloss());
  EXPECT_TRUE(cpu_eval.call_count.load() >= 1);          // root B=1 routed to zero-launch CPU!
  EXPECT_TRUE(gpu_eval.gpu_batches.load() >= 5);         // B=16 batches routed to async GPU!
  EXPECT_TRUE(gpu_eval.max_inflight_seen >= 2);          // true 2-slot double-buffered overlap!
  std::printf("  [TEST 4 DONE] sims=%d cpu_calls=%d gpu_batches=%d max_inflight=%d (%.1f ms) | pass=%d fail=%d\n",
              res.new_sims, cpu_eval.call_count.load(), gpu_eval.gpu_batches.load(),
              gpu_eval.max_inflight_seen, res.elapsed_ms, g_pass, g_fail);
}

// =============================================================================
// TEST 5: Multi-Threaded (8-Thread) Lock-Free Parallel CPU + Tiny-Arena Safety
// =============================================================================
void Test5_MultiThreadedParallelCpuAndArenaSafety() {
  std::printf("\n[TEST 5] Multi-Threaded (8-Thread) Lock-Free Parallel CPU + Tiny-Arena Safety\n");
  UniformCpuEvaluator eval(MakeGrid3x3EvalSpec(16), /*spin_iters=*/40);
  MctsConfig cfg;
  cfg.batch_size = 8;
  cfg.num_threads = 8;
  cfg.max_nodes = 32768;
  cfg.max_edges = 262144;
  TurboMcts<Grid3x3State> mcts(&eval, cfg);

  // 5A: 8 concurrent threads on mandatory block position -> exact move, exact sims, 0 crashes!
  {
    Grid3x3State st;
    st.ApplyMove(4); st.ApplyMove(0); st.ApplyMove(8); st.ApplyMove(1);
    SearchLimits lim; lim.max_sims = 2000; lim.reuse_tree = false;
    auto res = mcts.Search(st, lim);
    EXPECT_TRUE(res.best_move == 2u);
    EXPECT_TRUE(res.new_sims >= 2000 && res.total_sims == res.new_sims);
    EXPECT_TRUE(mcts.CheckZeroLeakedVloss());
    std::printf("  [5A 8-Thread CPU] sims=%d nn_evals=%d term=%d (%.2f ms, %.0f sims/s)\n",
                res.new_sims, res.nn_evals, res.terminal_hits, res.elapsed_ms, res.sims_per_sec);
  }

  // 5B: Deliberately tiny arena (max_nodes=64, max_edges=1024) under 8 threads -> graceful, 0 UB!
  {
    MctsConfig tcfg = cfg;
    tcfg.max_nodes = 64;
    tcfg.max_edges = 1024;
    TurboMcts<Grid3x3State> tiny_mcts(&eval, tcfg);
    Grid3x3State st;
    SearchLimits lim; lim.max_sims = 1000; lim.reuse_tree = false;
    auto res = tiny_mcts.Search(st, lim);
    EXPECT_TRUE(res.new_sims >= 1000);
    EXPECT_TRUE(tiny_mcts.NodesUsed() <= 64 && tiny_mcts.EdgesUsed() <= 1024);
    EXPECT_TRUE(tiny_mcts.CheckZeroLeakedVloss());
  }
  std::printf("  [TEST 5 DONE] pass=%d fail=%d\n", g_pass, g_fail);
}

// =============================================================================
// TEST 6: Exact Tree Reuse (AdvanceRoot) + Live Subtree Compaction
// =============================================================================
void Test6_TreeReuseAndCompaction() {
  std::printf("\n[TEST 6] Exact Tree Reuse (AdvanceRoot) + Automatic Live-Subtree Compaction\n");
  UniformCpuEvaluator eval(MakeGrid3x3EvalSpec(16));
  MctsConfig cfg;
  cfg.batch_size = 8;
  cfg.max_nodes = 4096;
  cfg.max_edges = 32768;
  cfg.compact_threshold = 0.05f;  // force live-subtree compaction immediately on AdvanceRoot!
  TurboMcts<Grid3x3State> mcts(&eval, cfg);

  Grid3x3State st;
  SearchLimits lim; lim.max_sims = 600; lim.reuse_tree = true;
  auto r1 = mcts.Search(st, lim);
  const int nodes_before = mcts.NodesUsed();
  EXPECT_TRUE(nodes_before > 100);

  const uint32_t m1 = r1.best_move;
  st.ApplyMove(m1);
  const bool reused = mcts.AdvanceRoot(m1, st.Hash());
  EXPECT_TRUE(reused);
  const int reused_visits = mcts.RootVisits();
  const int nodes_after = mcts.NodesUsed();
  EXPECT_TRUE(reused_visits > 20);
  EXPECT_TRUE(nodes_after < nodes_before);  // live subtree compacted cleanly!

  // Continue searching from compacted root
  auto r2 = mcts.Search(st, lim);
  EXPECT_TRUE(r2.total_sims == reused_visits + r2.new_sims);

  // Hash mismatch -> cleanly resets tree & returns false
  EXPECT_TRUE(!mcts.AdvanceRoot(0u, 0xDEADBEEF12345678ULL));
  EXPECT_TRUE(mcts.RootVisits() == 0 && mcts.NodesUsed() == 0);
  std::printf("  [TEST 6 DONE] nodes: %d -> %d (reused_visits=%d, total2=%d) | pass=%d fail=%d\n",
              nodes_before, nodes_after, reused_visits, r2.total_sims, g_pass, g_fail);
}

// =============================================================================
// TEST 7: Equal-Clock movetime_ms Accuracy (5ms/20ms/50ms) + Pure MCTS Benchmark
// =============================================================================
void Test7_EqualClockAndThroughput() {
  std::printf("\n[TEST 7] Equal-Clock movetime_ms Compliance & Pure MCTS Overhead Benchmark\n");
  UniformCpuEvaluator eval(MakeGrid3x3EvalSpec(32));
  MctsConfig cfg;
  cfg.batch_size = 32;
  cfg.num_threads = 1;
  cfg.max_nodes = 262144;
  cfg.max_edges = 2097152;
  TurboMcts<Grid3x3State> mcts(&eval, cfg);

  for (double budget_ms : {5.0, 20.0, 50.0}) {
    Grid3x3State st;
    SearchLimits lim; lim.movetime_ms = budget_ms; lim.reuse_tree = false;
    auto res = mcts.Search(st, lim);
    EXPECT_TRUE(res.new_sims > 500);
    EXPECT_TRUE(res.elapsed_ms <= budget_ms + 3.0);  // strict wall-clock discipline!
    std::printf("  [Equal-Clock %4.0f ms] elapsed=%5.2f ms | sims=%7d | %.0f sims/s | nodes=%d\n",
                budget_ms, res.elapsed_ms, res.new_sims, res.sims_per_sec, mcts.NodesUsed());
  }
  std::printf("  [TEST 7 DONE] pass=%d fail=%d\n", g_pass, g_fail);
}

// =============================================================================
// TEST 8: LCB (Lower Confidence Bound) Root Move Selection & Visit-Share Gating
// =============================================================================
struct LcbChainState {
  using Move = uint32_t;
  static constexpr int kMaxLegalMoves = 4;
  int branch = -1;  // 0 = high-prior noisy, 1 = medium-prior steady, 2 = tiny-prior high-Q
  int depth  = 0;

  bool IsTerminal(float& out_val_stm) const {
    if (depth >= 200) { out_val_stm = 0.0f; return true; }
    return false;
  }

  int GenerateLegalMoves(Move* out) const {
    if (depth == 0) { out[0] = 0u; out[1] = 1u; out[2] = 2u; return 3; }
    out[0] = 0u;  // forced single continuation so every depth gets exact deterministic backup!
    return 1;
  }

  void ApplyMove(Move m) {
    if (depth == 0) branch = int(m);
    ++depth;
  }

  void EncodePlanes(uint8_t* out_u8) const {
    out_u8[0] = static_cast<uint8_t>(branch < 0 ? 255 : branch);
    out_u8[1] = static_cast<uint8_t>(depth & 255);
    out_u8[2] = static_cast<uint8_t>((depth >> 8) & 255);
  }

  int PolicyIndex(Move m) const { return int(m); }
  int PromoIndex(Move) const { return -1; }

  uint64_t Hash() const {
    uint64_t h = (uint64_t(branch + 2) << 16) | uint64_t(depth + 1);
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
    return h ^ (h >> 31);
  }
};

class LcbMockEvaluator final : public IEvaluator {
 public:
  LcbMockEvaluator() {
    spec_.game_id = kGameTTT; spec_.policy_mode = kPolicyPerSite;
    spec_.R = 1; spec_.C = 3; spec_.N = 3; spec_.C_in = 1;
    spec_.n_actions = 4; spec_.n_promo = 0; spec_.max_batch = 16;
  }
  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override { return "LcbMock"; }

  void EvalBatch(const uint8_t* planes_u8, int B, float* out_logits, float* out_val,
                 float* out_mar = nullptr, float* out_promo = nullptr) override {
    std::memset(out_logits, 0, size_t(B) * 4 * sizeof(float));
    if (out_mar) std::memset(out_mar, 0, size_t(B) * sizeof(float));
    (void)out_promo;
    for (int b = 0; b < B; ++b) {
      const uint8_t br = planes_u8[b * 3 + 0];
      const int dep = int(planes_u8[b * 3 + 1]) | (int(planes_u8[b * 3 + 2]) << 8);
      if (dep == 0) {
        // Root priors: move 0 (~0.774) >> move 1 (~0.200) >> move 2 (~0.026)
        out_logits[b * 4 + 0] = +3.50f;
        out_logits[b * 4 + 1] = +2.15f;
        out_logits[b * 4 + 2] = +0.10f;
        out_val[b] = 0.0f;
      } else {
        // Desired value from ROOT's perspective:
        //   branch 0: oscillates +0.95 / -0.55 (mean = +0.20, huge std = 0.75 -> low LCB!)
        //   branch 1: constant  +0.21          (mean = +0.21, zero std = 0.00 -> high LCB!)
        //   branch 2: constant  +0.35          (higher Q, tiny visits < 0.25*v0 -> gated by lcb_min_visit_frac!)
        float v_root = 0.0f;
        if (br == 0u)      v_root = (dep & 1) ? +0.95f : -0.55f;
        else if (br == 1u) v_root = +0.21f;
        else               v_root = +0.35f;
        // Convert root-perspective value into leaf STM perspective (negated on odd plies)
        out_val[b] = (dep & 1) ? -v_root : v_root;
      }
    }
  }

 private:
  EvalSpec spec_;
};

void Test8_LcbRootSelection() {
  std::printf("\n[TEST 8] LCB (Lower Confidence Bound) Root Selection & Variance Penalty\n");
  LcbMockEvaluator eval;

  // 8A: Raw visit-argmax (`use_lcb = false`) picks Move 0 (highest visits driven by prior 0.80!)
  MctsConfig cfg_no_lcb;
  cfg_no_lcb.batch_size = 1;
  cfg_no_lcb.tt_entries = 0;
  cfg_no_lcb.use_lcb = false;
  cfg_no_lcb.c_puct = 2.5f;
  cfg_no_lcb.max_nodes = 4096;
  cfg_no_lcb.max_edges = 16384;
  TurboMcts<LcbChainState> mcts_no_lcb(&eval, cfg_no_lcb);

  LcbChainState root;
  SearchLimits lim; lim.max_sims = 120; lim.reuse_tree = false;
  auto r_raw = mcts_no_lcb.Search(root, lim);
  auto st_raw = mcts_no_lcb.GetRootStats();
  int v0 = 0, v1 = 0, v2 = 0;
  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
  for (const auto& s : st_raw) {
    if (s.move == 0u) { v0 = s.visits; q0 = s.q_val; }
    if (s.move == 1u) { v1 = s.visits; q1 = s.q_val; }
    if (s.move == 2u) { v2 = s.visits; q2 = s.q_val; }
  }
  EXPECT_TRUE(v0 > v1 && v1 >= int(std::ceil(0.25 * double(v0))));
  EXPECT_TRUE(v2 >= 2 && q2 > 0.30f && v2 < int(std::ceil(0.25 * double(v0))));
  EXPECT_TRUE(r_raw.best_move == 0u);

  // 8B: Exact same tree with `use_lcb = true` -> LCB penalizes Move 0's massive variance and picks
  //     low-variance Move 1, while disqualifying low-visit Move 2 (even though Q_2 = +0.35)!
  MctsConfig cfg_lcb = cfg_no_lcb;
  cfg_lcb.use_lcb = true;
  cfg_lcb.lcb_z = 2.0f;
  cfg_lcb.lcb_min_visit_frac = 0.25f;
  TurboMcts<LcbChainState> mcts_lcb(&eval, cfg_lcb);
  auto r_lcb = mcts_lcb.Search(root, lim);
  EXPECT_TRUE(r_lcb.best_move == 1u);

  // 8C: Lowering `lcb_min_visit_frac` to 0.02 admits Move 2 -> LCB picks Move 2 (Q=+0.35)!
  MctsConfig cfg_loose = cfg_lcb;
  cfg_loose.lcb_min_visit_frac = 0.02f;
  TurboMcts<LcbChainState> mcts_loose(&eval, cfg_loose);
  auto r_loose = mcts_loose.Search(root, lim);
  EXPECT_TRUE(r_loose.best_move == 2u);

  // 8D: Raising `lcb_min_visit_frac` to 0.99 disqualifies Move 1 & 2 -> cleanly falls back to Move 0!
  MctsConfig cfg_strict = cfg_lcb;
  cfg_strict.lcb_min_visit_frac = 0.99f;
  TurboMcts<LcbChainState> mcts_strict(&eval, cfg_strict);
  auto r_strict = mcts_strict.Search(root, lim);
  EXPECT_TRUE(r_strict.best_move == 0u);

  std::printf("  [TEST 8 DONE] visits=(%d,%d,%d) Q=(%.3f,%.3f,%.3f) | raw=%u lcb=%u loose=%u strict=%u | pass=%d fail=%d\n",
              v0, v1, v2, q0, q1, q2, r_raw.best_move, r_lcb.best_move, r_loose.best_move, r_strict.best_move, g_pass, g_fail);
}

// =============================================================================
// TEST 9: Sharded Non-Blocking Zobrist NN-Eval Transposition Table (1T & 8T)
// =============================================================================
void Test9_ShardedZobristTt() {
  std::printf("\n[TEST 9] Sharded Non-Blocking Zobrist NN-Eval TT (1T & 8T Concurrent)\n");
  UniformCpuEvaluator eval_nott(MakeGrid3x3EvalSpec(16));
  UniformCpuEvaluator eval_tt(MakeGrid3x3EvalSpec(16));

  MctsConfig cfg_nott;
  cfg_nott.batch_size = 8;
  cfg_nott.num_threads = 1;
  cfg_nott.tt_entries = 0;
  cfg_nott.max_nodes = 32768;
  cfg_nott.max_edges = 262144;

  MctsConfig cfg_tt = cfg_nott;
  cfg_tt.tt_entries = 16384;

  TurboMcts<Grid3x3State> mcts_nott(&eval_nott, cfg_nott);
  TurboMcts<Grid3x3State> mcts_tt(&eval_tt, cfg_tt);

  Grid3x3State root;
  SearchLimits lim; lim.max_sims = 1500; lim.reuse_tree = false;

  auto r_nott = mcts_nott.Search(root, lim);
  auto r_tt1  = mcts_tt.Search(root, lim);

  EXPECT_TRUE(r_nott.tt_hits == 0);
  EXPECT_TRUE(r_tt1.tt_hits > 100);
  EXPECT_TRUE(r_tt1.nn_evals < r_nott.nn_evals);
  EXPECT_TRUE(mcts_tt.CheckZeroLeakedVloss());

  // 9B: Warm TT on fresh tree (same root, ResetTree via reuse_tree=false) -> massive TT reuse!
  auto r_tt_warm = mcts_tt.Search(root, lim);
  EXPECT_TRUE(r_tt_warm.tt_hits > r_tt1.tt_hits);
  EXPECT_TRUE(r_tt_warm.nn_evals < r_tt1.nn_evals / 2);

  // 9C: ClearTt() resets table cleanly back to cold behavior!
  mcts_tt.ClearTt();
  auto r_tt_cold = mcts_tt.Search(root, lim);
  EXPECT_TRUE(r_tt_cold.nn_evals > r_tt_warm.nn_evals * 2);

  // 9D: 8-thread concurrent parallel CPU search exercising 256-stripe lock-free TT under TSan!
  MctsConfig cfg_mt = cfg_tt;
  cfg_mt.num_threads = 8;
  TurboMcts<Grid3x3State> mcts_mt(&eval_tt, cfg_mt);
  SearchLimits lim_mt; lim_mt.max_sims = 2000; lim_mt.reuse_tree = false;
  auto r_mt = mcts_mt.Search(root, lim_mt);
  EXPECT_TRUE(r_mt.new_sims >= 2000);
  EXPECT_TRUE(r_mt.tt_hits > 50);
  EXPECT_TRUE(mcts_mt.CheckZeroLeakedVloss());

  std::printf("  [TEST 9 DONE] 1T: no_tt_evals=%d vs tt_evals=%d (tt_hits=%d) | warm_evals=%d (hits=%d) | 8T_hits=%d | pass=%d fail=%d\n",
              r_nott.nn_evals, r_tt1.nn_evals, r_tt1.tt_hits, r_tt_warm.nn_evals, r_tt_warm.tt_hits, r_mt.tt_hits, g_pass, g_fail);
}

// =============================================================================
// TEST 10: Symmetry Root-Ensembling (D4 8-Fold) & Random Leaf Symmetry Unmapping
// =============================================================================
struct Grid3x3SymState : Grid3x3State {
  static constexpr int kSymCount = 8;

  // D4 dihedral symmetry on 3x3: sym = mirror(bit 2) | rot90_cw(bits 0..1)
  static int MapSq(int sym, int sq) {
    int r = sq / 3, c = sq % 3;
    if (sym & 4) c = 2 - c;
    const int rot = sym & 3;
    for (int k = 0; k < rot; ++k) {
      const int nr = c;
      const int nc = 2 - r;
      r = nr; c = nc;
    }
    return r * 3 + c;
  }

  static int InvMapSq(int sym, int tsq) {
    int r = tsq / 3, c = tsq % 3;
    const int inv_rot = (4 - (sym & 3)) & 3;
    for (int k = 0; k < inv_rot; ++k) {
      const int nr = c;
      const int nc = 2 - r;
      r = nr; c = nc;
    }
    if (sym & 4) c = 2 - c;
    return r * 3 + c;
  }

  void EncodePlanesSym(int sym, uint8_t* out_u8) const {
    std::memset(out_u8, 0, 27);
    const uint16_t me = bb[stm], op = bb[stm ^ 1];
    for (int sq = 0; sq < 9; ++sq) {
      const int tsq = MapSq(sym, sq);
      if (me & (1u << sq))      out_u8[0 * 9 + tsq] = 1u;
      else if (op & (1u << sq)) out_u8[1 * 9 + tsq] = 1u;
      else                      out_u8[2 * 9 + tsq] = 1u;
    }
  }

  int MapPolicyIndex(int sym, int orig_idx) const {
    return MapSq(sym, orig_idx);
  }

  int UnmapPolicyIndex(int sym, int sym_idx) const {
    return InvMapSq(sym, sym_idx);
  }

  uint64_t CanonicalHash(int* out_canon_sym = nullptr) const {
    const uint16_t my = bb[stm], op = bb[stm ^ 1];
    uint32_t best_key = 0xFFFFFFFFu;
    int best_sym = 0;
    for (int s = 0; s < 8; ++s) {
      uint16_t tm = 0u, to = 0u;
      for (int sq = 0; sq < 9; ++sq) {
        const int tsq = MapSq(s, sq);
        if (my & (1u << sq)) tm |= uint16_t(1u << tsq);
        if (op & (1u << sq)) to |= uint16_t(1u << tsq);
      }
      const uint32_t key = (uint32_t(tm) << 16) | uint32_t(to);
      if (key < best_key) { best_key = key; best_sym = s; }
    }
    if (out_canon_sym) *out_canon_sym = best_sym;
    uint64_t h = uint64_t(best_key) ^ 0x9E3779B97F4A7C15ULL;
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27; h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
  }
};

// Spatially biased evaluator to test exact 8-fold D4 root averaging cancellation!
class BiasedSymEvaluator final : public IEvaluator {
 public:
  BiasedSymEvaluator() : spec_(MakeGrid3x3EvalSpec(16)) {}
  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override { return "BiasedSymMock"; }

  void EvalBatch(const uint8_t* planes_u8, int B, float* out_logits, float* out_val,
                 float* out_mar = nullptr, float* out_promo = nullptr) override {
    if (out_mar) std::memset(out_mar, 0, size_t(B) * sizeof(float));
    (void)out_promo;
    for (int b = 0; b < B; ++b) {
      const uint8_t* pl = planes_u8 + b * 27;
      for (int sq = 0; sq < 9; ++sq) out_logits[b * 9 + sq] = 2.0f * float(sq);
      // Asymmetric value: +0.60 bonus ONLY when STM occupies transformed square 0!
      out_val[b] = 0.10f + (pl[0 * 9 + 0] ? 0.60f : 0.0f);
    }
  }

 private:
  EvalSpec spec_;
};

// Content-equivariant evaluator: puts +6.0 logit on the opposite corner (8 - my_sq) of STM's first stone!
// Any bug in UnmapPolicyIndex(sym, idx) will rotate the +6.0 peak onto the WRONG square!
class EquivariantCornerEvaluator final : public IEvaluator {
 public:
  EquivariantCornerEvaluator() : spec_(MakeGrid3x3EvalSpec(16)) {}
  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override { return "EquivCornerMock"; }

  void EvalBatch(const uint8_t* planes_u8, int B, float* out_logits, float* out_val,
                 float* out_mar = nullptr, float* out_promo = nullptr) override {
    if (out_mar) std::memset(out_mar, 0, size_t(B) * sizeof(float));
    (void)out_promo;
    for (int b = 0; b < B; ++b) {
      const uint8_t* pl = planes_u8 + b * 27;
      for (int sq = 0; sq < 9; ++sq) out_logits[b * 9 + sq] = 0.0f;
      int my_sq = -1;
      for (int sq = 0; sq < 9; ++sq) if (pl[0 * 9 + sq]) { my_sq = sq; break; }
      if (my_sq >= 0) out_logits[b * 9 + (8 - my_sq)] = 6.0f;
      out_val[b] = 0.0f;
    }
  }

 private:
  EvalSpec spec_;
};

void Test10_SymmetryEnsemblingAndLeafRand() {
  std::printf("\n[TEST 10] Symmetry Root-Ensembling (D4 8-Fold) & Random Leaf Symmetry\n");
  EXPECT_TRUE(!detail::HasSymmetry<Grid3x3State>::value);
  EXPECT_TRUE(detail::HasSymmetry<Grid3x3SymState>::value);
  EXPECT_TRUE(!detail::HasCanonicalSymTt<Grid3x3State>::value);
  EXPECT_TRUE(detail::HasCanonicalSymTt<Grid3x3SymState>::value);

  // Verify exact D4 group bijection: InvMapSq(s, MapSq(s, sq)) == sq for all s in 0..7, sq in 0..8
  for (int s = 0; s < 8; ++s) {
    for (int sq = 0; sq < 9; ++sq) {
      EXPECT_TRUE(Grid3x3SymState::InvMapSq(s, Grid3x3SymState::MapSq(s, sq)) == sq);
    }
  }

  // 10A: 8-fold root symmetry averaging cancels massive +16 spatial bias & averages asymmetric value!
  {
    BiasedSymEvaluator eval;
    MctsConfig cfg;
    cfg.batch_size = 8;
    cfg.use_root_sym_ensemble = true;
    cfg.use_leaf_sym_rand = true;
    cfg.tt_entries = 1024;
    cfg.max_nodes = 1024;
    cfg.max_edges = 8192;
    TurboMcts<Grid3x3SymState> mcts(&eval, cfg);

    // X at corner 0, O at center 4, X to move -> corner 0 lands on sq=0 in exactly 2 of 8 D4 symmetries!
    // Exact averaged value = 0.10 + (2/8)*0.60 = 0.25; exact averaged logit on every square = 8.0 -> uniform 1/7!
    Grid3x3SymState st;
    st.ApplyMove(0); st.ApplyMove(4);
    SearchLimits lim; lim.max_sims = 1; lim.reuse_tree = false;
    auto res = mcts.Search(st, lim);
    EXPECT_TRUE(res.root_sym_evals == 8);
    EXPECT_TRUE(res.nn_evals == 8);
    EXPECT_NEAR(res.root_value, 0.25, 1e-5);
    auto stats = mcts.GetRootStats();
    EXPECT_TRUE(stats.size() == 7u);
    for (const auto& s : stats) {
      EXPECT_NEAR(s.prior, 1.0 / 7.0, 1e-5);
    }
  }

  // 10B: Random leaf symmetry unmapping + TT storage + AdvanceRoot verification (both 1T & 4T)!
  {
    EquivariantCornerEvaluator eval;
    for (int nt : {1, 4}) {
      MctsConfig cfg;
      cfg.batch_size = 4;
      cfg.num_threads = nt;
      cfg.use_root_sym_ensemble = true;
      cfg.use_leaf_sym_rand = true;
      cfg.tt_entries = 4096;
      cfg.max_nodes = 4096;
      cfg.max_edges = 32768;
      TurboMcts<Grid3x3SymState> mcts(&eval, cfg);

      // Start with X at corner 0, O at corner 2, X to move:
      // Root X has stone at 0 -> opposite corner is 8 (gets +6.0 logit -> prior ~ 0.985!).
      // After X plays 8, O is to move with sole stone at 2 -> opposite corner is 6 (+6.0 logit -> prior ~ 0.988!).
      Grid3x3SymState st;
      st.ApplyMove(0); st.ApplyMove(2);
      SearchLimits lim; lim.max_sims = 200; lim.reuse_tree = false;
      auto r1 = mcts.Search(st, lim);
      EXPECT_TRUE(r1.best_move == 8u);
      EXPECT_TRUE(mcts.CheckZeroLeakedVloss());

      // Advance into child after X plays 8 (which was expanded at a LEAF under random sym in 0..7!):
      // O's opposite corner of 2 is 6 -> MUST have prior > 0.95 (proving leaf UnmapPolicyIndex is 100% exact!)
      st.ApplyMove(8);
      EXPECT_TRUE(mcts.AdvanceRoot(8u, st.Hash()));
      auto child_stats = mcts.GetRootStats();
      float p_opp6 = 0.0f;
      for (const auto& s : child_stats) if (s.move == 6u) p_opp6 = s.prior;
      EXPECT_TRUE(p_opp6 > 0.95f);
    }
  }

  // 10C: D4 Symmetry-Invariant CanonicalHash NN-TT:
  //      Position A (X@0, O@2, X plays 8 -> child has X@0,8 O@2, O's best=6) populates canonical TT;
  //      Rotated 90-deg CW Position B (X@2, O@8, X plays 6 -> child has X@2,6 O@8, O's best=0)
  //      MUST hit the EXACT SAME canonical TT entry with 0 extra leaf NN evals and map prior > 0.95 onto sq=0!
  {
    EquivariantCornerEvaluator eval;
    MctsConfig cfg;
    cfg.batch_size = 1;
    cfg.num_threads = 1;
    cfg.use_root_sym_ensemble = false;  // single root eval so leaf TT hit count is crystal clear
    cfg.use_leaf_sym_rand = true;
    cfg.tt_entries = 4096;
    cfg.max_nodes = 4096;
    cfg.max_edges = 32768;
    TurboMcts<Grid3x3SymState> mcts(&eval, cfg);

    Grid3x3SymState stA;
    stA.ApplyMove(0); stA.ApplyMove(2);  // X@0, O@2, X to move (strong prior on 8)
    SearchLimits lim; lim.max_sims = 10; lim.reuse_tree = false;
    auto rA = mcts.Search(stA, lim);
    EXPECT_TRUE(rA.best_move == 8u);

    // Now search rotated 90-deg CW board (X@2, O@8, X to move; strong prior on 6 -> child O has sole stone @8 -> opp is 0!)
    Grid3x3SymState stB;
    stB.ApplyMove(2); stB.ApplyMove(8);
    EXPECT_TRUE(stA.Hash() != stB.Hash());
    EXPECT_TRUE(stA.CanonicalHash() == stB.CanonicalHash());

    auto rB = mcts.Search(stB, lim);
    EXPECT_TRUE(rB.best_move == 6u);
    EXPECT_TRUE(rB.tt_hits >= 1);  // rotated children hit Position A's canonical TT entries!
    stB.ApplyMove(6);
    EXPECT_TRUE(mcts.AdvanceRoot(6u, stB.Hash()));
    auto childB = mcts.GetRootStats();
    float p_opp0 = 0.0f;
    for (const auto& s : childB) if (s.move == 0u) p_opp0 = s.prior;
    EXPECT_TRUE(p_opp0 > 0.95f);  // canonical TT remapped prior > 0.95 onto rotated square 0!
  }
  std::printf("  [TEST 10 DONE] D4 8-fold root ensemble + leaf sym + canonical-hash TT exact | pass=%d fail=%d\n",
              g_pass, g_fail);
}

// =============================================================================
// TEST 11: Regression for #146 Equal-Clock Proven-Root & Exact-Hit Loop Termination
//   Reproduces `collected == 1` + continuous `kResolvedExact` hits under `movetime_ms`
//   (max_sims == 0) in BOTH 1T pipelined AND 8T parallel CPU modes (both with
//   `stop_on_proven_root = true` AND `stop_on_proven_root = false`!).
// =============================================================================
void Test11_EqualClockProvenRootAndExactLoopTermination() {
  std::printf("\n[TEST 11] Equal-Clock Proven-Root Early Stop & Exact-Hit Loop Termination (#146)\n");
  UniformCpuEvaluator eval(MakeGrid3x3EvalSpec(32));

  // Position with 1 non-terminal move + 1 immediate winning move -> collects 1 leaf (collected==1),
  // then hits kResolvedExact on every remaining descent in the batch!
  Grid3x3State win1;
  win1.ApplyMove(0); win1.ApplyMove(3); win1.ApplyMove(1); win1.ApplyMove(4);

  for (int nt : {1, 8}) {
    for (bool stop_prov : {true, false}) {
      MctsConfig cfg;
      cfg.batch_size = 16;
      cfg.num_threads = nt;
      cfg.stop_on_proven_root = stop_prov;
      cfg.tt_entries = 16384;
      cfg.max_nodes = 16384;
      cfg.max_edges = 131072;
      TurboMcts<Grid3x3State> mcts(&eval, cfg);

      SearchLimits lim;
      lim.movetime_ms = 5.0;
      lim.max_sims = 0;
      lim.reuse_tree = false;
      auto res = mcts.Search(win1, lim);

      EXPECT_TRUE(res.best_move == 2u && res.proven_win);
      EXPECT_TRUE(res.elapsed_ms <= 12.0);  // NEVER hangs!
      if (stop_prov) EXPECT_TRUE(res.elapsed_ms < 4.5);  // exits early once root is proved!
      EXPECT_TRUE(mcts.CheckZeroLeakedVloss());
    }
  }
  std::printf("  [TEST 11 DONE] 1T & 8T proven-root + exact-hit movetime_ms termination clean | pass=%d fail=%d\n",
              g_pass, g_fail);
}

// =============================================================================
// TEST 12: Fusion #4 Factorized FP16 Chess Bilinear Readout (`buf.factor_f16`)
//   Verifies exact legal-only AVX2/F16C + scalar decoding, 4096+4 promo
//   conservation parity vs dense logits, AND seamless `HybridEvaluator(dense_cpu, factorized_gpu)`!
// =============================================================================
static uint16_t F32ToFp16Simple(float x) {
  uint32_t f = 0;
  std::memcpy(&f, &x, sizeof(f));
  const uint32_t sign = (f >> 16) & 0x8000u;
  const uint32_t exp  = (f >> 23) & 0xFFu;
  const uint32_t mant = f & 0x7FFFFFu;
  if (exp == 0u) return uint16_t(sign);
  const int e16 = int(exp) - 127 + 15;
  if (e16 <= 0) return uint16_t(sign);
  if (e16 >= 31) return uint16_t(sign | 0x7BFFu);
  return uint16_t(sign | (uint32_t(e16) << 10) | ((mant + 0x1000u) >> 13));
}

class ChessFactorizedMockEvaluator final : public IEvaluator {
 public:
  ChessFactorizedMockEvaluator() {
    spec_.game_id = kGameChess; spec_.policy_mode = kPolicyBilinear;
    spec_.R = 8; spec_.C = 8; spec_.N = 64; spec_.C_in = 18;
    spec_.n_actions = 4096; spec_.n_promo = 4; spec_.pol_rank = 16; spec_.max_batch = 16;
    const int stride = spec_.FactorF16Stride();
    planes_.assign(size_t(spec_.max_batch) * size_t(spec_.PlaneBytes()), 0u);
    factor_f16_.assign(size_t(spec_.max_batch) * size_t(stride), 0u);
    val_.assign(size_t(spec_.max_batch), 0.0f);
    promo_.assign(size_t(spec_.max_batch) * 4u, 0.0f);
  }
  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override { return "ChessFactorizedMockPTX"; }
  bool IsGpuBackend() const override { return true; }
  int NumSlots() const override { return 1; }

  EvalBuffer AcquireSlot(int slot_id = 0) override {
    EvalBuffer b;
    b.planes_u8  = planes_.data();
    b.logits     = nullptr;  // proves zero dense 4096 logits buffer needed!
    b.factor_f16 = factor_f16_.data();
    b.val        = val_.data();
    b.promo      = promo_.data();
    b.max_batch  = spec_.max_batch;
    b.slot_id    = slot_id;
    return b;
  }

  void SubmitSlotAsync(int /*slot_id*/, int B) override {
    gpu_calls.fetch_add(1, std::memory_order_relaxed);
    const int N = 64, r = 16, stride = spec_.FactorF16Stride();
    std::fill(factor_f16_.begin(), factor_f16_.begin() + size_t(B) * size_t(stride), uint16_t(0u));
    const uint16_t h_half = F32ToFp16Simple(0.5f);   // 16 * 0.5 * 0.25 = +2.0f exact dot!
    const uint16_t h_qtr  = F32ToFp16Simple(0.25f);
    for (int b = 0; b < B; ++b) {
      uint16_t* dst = factor_f16_.data() + size_t(b) * size_t(stride);
      // Move (8 -> 16): dot(qf[8], kt[16]) = 16 * 0.25 * 0.5 = 2.0f
      // Move (48 -> 56): dot(qf[48], kt[56]) = 16 * 0.25 * 0.5 = 2.0f
      for (int k = 0; k < r; ++k) {
        dst[size_t(8) * r + k]      = h_qtr;
        dst[size_t(N + 16) * r + k] = h_half;
        dst[size_t(48) * r + k]     = h_qtr;
        dst[size_t(N + 56) * r + k] = h_half;
      }
      val_[size_t(b)] = 0.25f;
      promo_[size_t(b) * 4 + 0] = 3.0f;
      promo_[size_t(b) * 4 + 1] = 0.0f;
      promo_[size_t(b) * 4 + 2] = 0.0f;
      promo_[size_t(b) * 4 + 3] = 0.0f;
    }
  }

  void EvalBatch(const uint8_t*, int, float*, float*, float* = nullptr, float* = nullptr) override {}

  std::atomic<int> gpu_calls{0};

 private:
  EvalSpec spec_;
  std::vector<uint8_t> planes_;
  std::vector<uint16_t> factor_f16_;
  std::vector<float> val_, promo_;
};

void Test12_ChessFactorizedFp16AndHybrid() {
  std::printf("\n[TEST 12] Fusion #4 Factorized FP16 Chess Readout & Hybrid(DenseCPU + FactorizedGPU)\n");
  // 12A: Pure factorized backend (`buf.logits == nullptr`, `buf.factor_f16 != nullptr`, 4,352 B/bd)
  ChessFactorizedMockEvaluator fac_gpu;
  EXPECT_TRUE(fac_gpu.Spec().FactorF16Stride() == 2176);
  {
    MctsConfig cfg;
    cfg.batch_size = 4; cfg.tt_entries = 0; cfg.max_nodes = 1024; cfg.max_edges = 8192;
    TurboMcts<MiniChessPromoState> mcts(&fac_gpu, cfg);
    MiniChessPromoState st;
    SearchLimits lim; lim.max_sims = 12; lim.reuse_tree = false;
    auto res = mcts.Search(st, lim);
    EXPECT_TRUE(res.nn_evals >= 1 && fac_gpu.gpu_calls.load() >= 1);
    EXPECT_TRUE(mcts.CheckZeroLeakedVloss());

    auto stats = mcts.GetRootStats();
    double p_nonpromo = 0.0, p_promo_sum = 0.0, p_queen = 0.0;
    for (const auto& s : stats) {
      const int pr = st.PromoIndex(s.move);
      if (pr < 0) p_nonpromo += s.prior;
      else { p_promo_sum += s.prior; if (pr == 0) p_queen = s.prior; }
    }
    const double exp_q = std::exp(3.0) / (std::exp(3.0) + 3.0);
    EXPECT_NEAR(p_nonpromo, 0.5, 1e-5);
    EXPECT_NEAR(p_promo_sum, 0.5, 1e-5);
    EXPECT_NEAR(p_queen, 0.5 * exp_q, 1e-5);
  }

  // 12B: HybridEvaluator(DenseCPU, FactorizedGPU, cpu_max_batch=1):
  //   Root B=1 routes to dense CPU (uses Hybrid fallback `buf.logits`!); leaf B>1 routes to factorized GPU!
  {
    ChessPromoTestEvaluator dense_cpu;
    ChessFactorizedMockEvaluator fac_gpu2;
    HybridEvaluator hybrid(&dense_cpu, &fac_gpu2, /*cpu_max_batch=*/1);
    MctsConfig cfg;
    cfg.batch_size = 4; cfg.tt_entries = 0; cfg.max_nodes = 1024; cfg.max_edges = 8192;
    TurboMcts<MiniChessPromoState> mcts(&hybrid, cfg);
    MiniChessPromoState st;
    SearchLimits lim; lim.max_sims = 16; lim.reuse_tree = false;
    auto res = mcts.Search(st, lim);
    EXPECT_TRUE(res.new_sims == 16 && fac_gpu2.gpu_calls.load() >= 1);
    EXPECT_TRUE(mcts.CheckZeroLeakedVloss());
    auto stats = mcts.GetRootStats();
    double p_nonpromo = 0.0, p_promo_sum = 0.0;
    for (const auto& s : stats) {
      if (st.PromoIndex(s.move) < 0) p_nonpromo += s.prior;
      else p_promo_sum += s.prior;
    }
    EXPECT_NEAR(p_nonpromo, 0.5, 1e-5);
    EXPECT_NEAR(p_promo_sum, 0.5, 1e-5);
  }
  std::printf("  [TEST 12 DONE] Factorized FP16 + Hybrid(DenseCPU+FactorizedGPU) exact | pass=%d fail=%d\n",
              g_pass, g_fail);
}

}  // namespace

int main() {
  std::printf("================================================================================\n");
  std::printf("SPINOR TURBO :: GENERIC C++20 EQUAL-CLOCK MCTS EXHAUSTIVE CPU TEST SUITE\n");
  std::printf("================================================================================\n");

  Test1_Grid3x3MinimaxOptimality();
  Test2_ChessPromoConservation();
  Test3_ExactSolverHooks();
  Test4_AsyncGpuRingBufferAndHybrid();
  Test5_MultiThreadedParallelCpuAndArenaSafety();
  Test6_TreeReuseAndCompaction();
  Test7_EqualClockAndThroughput();
  Test8_LcbRootSelection();
  Test9_ShardedZobristTt();
  Test10_SymmetryEnsemblingAndLeafRand();
  Test11_EqualClockProvenRootAndExactLoopTermination();
  Test12_ChessFactorizedFp16AndHybrid();

  std::printf("\n================================================================================\n");
  if (g_fail == 0) {
    std::printf("[ALL %d SPINOR TURBO MCTS ASSERTIONS PASSED! (0 FAILURES)]\n", g_pass);
    std::printf("================================================================================\n");
    return 0;
  }
  std::printf("[FAILED: %d assertions failed (%d passed)]\n", g_fail, g_pass);
  std::printf("================================================================================\n");
  return 1;
}
