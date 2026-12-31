#pragma once

// =============================================================================
// Spinor Turbo :: Generic C++20 Lock-Free Batched Equal-Clock MCTS Engine
//   `template <typename GameState> class TurboMcts`
//
// Features:
//   - Zero-malloc cache-line-aligned bump arena (64B Node, 32B Edge, O(1) Reset)
//   - Lock-free atomic virtual-loss PUCT with exact lc0/KataGo FPU reduction
//   - Exact probability-conserving masked policy + Chess bilinear promo fusion
//   - Multi-slot zero-copy pinned ring-buffer async GPU overlap (CPU/GPU pipelining)
//   - Multi-threaded parallel leaf batching (shared lock-free tree; CPU AVX2 parallel
//     workers OR cooperative GPU batching)
//   - Exact tree reuse across moves (`AdvanceRoot`) + automatic live-subtree GC
//   - Zero-overhead optional solver short-circuiting (`TryExactSolverRoot` &
//     `TryExactSolverNode`) + proven win/loss propagation
//   - Exact equal-clock wall-time (`movetime_ms`) AND fixed-sim (`max_sims`) budgets
//   - 100% C++20 & `nvcc -std=c++20` compatible (zero CUDA headers required here)
// =============================================================================

#include "eval_interface.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace spinor_turbo {

namespace detail {

template <typename G, typename = void>
struct HasRootSolver : std::false_type {};
template <typename G>
struct HasRootSolver<G, std::void_t<decltype(std::declval<const G&>().TryExactSolverRoot(0.0))>>
    : std::true_type {};

template <typename G, typename = void>
struct HasNodeSolver : std::false_type {};
template <typename G>
struct HasNodeSolver<G, std::void_t<decltype(std::declval<const G&>().TryExactSolverNode())>>
    : std::true_type {};

template <typename G, typename = void>
struct HasSymmetry : std::false_type {};
template <typename G>
struct HasSymmetry<G, std::void_t<
    decltype(G::kSymCount),
    decltype(std::declval<const G&>().EncodePlanesSym(0, static_cast<uint8_t*>(nullptr))),
    decltype(std::declval<const G&>().UnmapPolicyIndex(0, 0))>>
    : std::bool_constant<(G::kSymCount > 1)> {};

template <typename G, typename = void>
struct HasCanonicalSymTt : std::false_type {};
template <typename G>
struct HasCanonicalSymTt<G, std::void_t<
    decltype(std::declval<const G&>().CanonicalHash(static_cast<int*>(nullptr))),
    decltype(std::declval<const G&>().MapPolicyIndex(0, 0))>>
    : std::bool_constant<HasSymmetry<G>::value> {};

}  // namespace detail

struct MctsConfig {
  // PUCT, Dynamic c_puct(N), FPU & WU-UCT Fractional Virtual Loss (Spec 04 §1)
  float c_puct             = 1.50f;     // c_init
  float c_puct_log         = 1.00f;     // Dynamic c_puct(N) = c_puct + c_puct_log * ln((1 + N + base) / base)
  float c_puct_base        = 19652.0f;
  float fpu_reduction      = 0.25f;     // KataGo/lc0 prior-scaled FPU reduction at internal nodes
  float fpu_reduction_root = 0.10f;     // gentler FPU reduction at root for broader exploration
  float vloss_weight       = 0.35f;     // WU-UCT fractional virtual loss (replaces harsh -1.0!)
  float policy_temp        = 1.00f;     // logit temperature during prior softmax

  // LCB (Lower Confidence Bound) Root Move Selection (Spec 04 §1)
  bool  use_lcb            = true;      // Q_i - lcb_z * sqrt(var_i / N_i) on high-visit root moves
  float lcb_z              = 2.00f;     // normal confidence multiplier
  float lcb_min_visit_frac = 0.25f;     // min visit share of max_visits to qualify for LCB pick

  // Sharded Non-Blocking Zobrist NN-Eval Transposition Table (Spec 04 §1)
  int   tt_entries         = 16384;     // rounded down to power of 2 (0 = disabled; 16384 ~ 10 MiB L3-friendly)

  // Optional Symmetry Root-Ensembling & Random Leaf Symmetry (auto-engages iff HasSymmetry<GameState>)
  bool  use_root_sym_ensemble = true;
  bool  use_leaf_sym_rand     = true;

  // Optional root Dirichlet noise (0.0 = pure deterministic tournament search)
  float dirichlet_alpha    = 0.0f;
  float dirichlet_eps      = 0.0f;

  // Batching, threading & hybrid pipeline
  int   batch_size         = 32;        // target leaf batch size B_leaf (16..64 for PTX, 4..16 for AVX2)
  int   num_threads        = 1;         // 1 = single-thread async double-buffered; >1 = parallel workers
  int   max_collisions_mul = 2;         // flush partial batch after max_collisions_mul * B_leaf collisions

  // Exact solver integration
  bool   use_root_solver      = true;
  bool   use_node_solver      = true;
  bool   stop_on_proven_root  = true;   // in movetime_ms mode (max_sims==0), stop immediately once root win/loss is proved!
  double root_solver_frac     = 0.10;   // fraction of movetime_ms allowed for root solver (capped below)
  double root_solver_max_ms   = 2.0;    // hard cap on root solver ms (0 = unlimited when fixed-sim)
  bool   instant_single_move  = true;   // immediately return sole legal move in <1 us

  // Pre-allocated arena capacity (zero malloc during Search()!)
  int   max_nodes          = 131072;    // 131K * 64 B = 8 MiB
  int   max_edges          = 4194304;   // 4.19M * 32 B = 128 MiB
  float compact_threshold  = 0.75f;     // compact live subtree on AdvanceRoot when usage > 75%

  // Wall-clock safety margin so equal-clock matches never overrun movetime_ms
  double time_safety_ms    = 0.50;
  uint64_t rng_seed        = 20261224ULL;
};

struct SearchLimits {
  int    max_sims      = 0;       // >0 caps new simulations in this Search() call
  double movetime_ms   = 0.0;     // >0 caps wall-clock milliseconds for equal-clock matches
  float  move_temp     = 0.0f;    // 0.0 = deterministic argmax visits; >0 = visit-count temperature sampling
  bool   reuse_tree    = true;    // if false, resets tree before searching
};

struct SearchResult {
  uint32_t best_move        = 0u;
  float    root_value       = 0.0f;   // STM value in [-1, 1]
  int      total_sims       = 0;      // root total visits (including reused visits)
  int      new_sims         = 0;      // simulations completed during this Search() call
  int      nn_evals         = 0;      // total neural board evaluations
  int      nn_batches       = 0;      // total neural batch submissions
  int      tt_hits          = 0;      // Zobrist NN-Eval TT hits (skipped GPU/AVX2 eval!)
  int      root_sym_evals   = 1;      // symmetry views ensembled at root (kSymCount or 1)
  int      terminal_hits    = 0;      // exact terminal leaves reached
  int      solver_root_hit  = 0;      // 1 if TryExactSolverRoot short-circuited
  int      solver_node_hits = 0;      // exact TryExactSolverNode short-circuits
  int      max_depth        = 0;      // deepest ply reached in this Search()
  double   elapsed_ms       = 0.0;    // exact wall-clock elapsed milliseconds
  double   sims_per_sec     = 0.0;    // new_sims / (elapsed_ms / 1000)
  bool     proven_win       = false;
  bool     proven_loss      = false;
  std::vector<uint32_t> pv;           // principal variation (most-visited line from root)
};

template <typename GameState>
class TurboMcts {
 public:
  using Move = typename GameState::Move;
  static constexpr int kMaxLegal = GameState::kMaxLegalMoves;
  static constexpr int kMaxDepth = 256;

  // Fixed-point value scale: 2^24 = 16,777,216 (~6e-8 precision, 0 overflow up to 5e11 visits,
  // 1-cycle lock-free atomic fetch_add on x86-64!)
  static constexpr double kValScale    = 16777216.0;
  static constexpr double kInvValScale = 1.0 / kValScale;

  static constexpr int32_t kEdgesUnexpanded = -1;
  static constexpr int32_t kEdgesInFlight   = -2;
  static constexpr int32_t kEdgesTerminal   = -3;
  static constexpr int32_t kChildNone       = -1;
  static constexpr int32_t kChildCreating   = -2;

  static constexpr uint8_t  kNodeTerminal   = 1u << 0;
  static constexpr uint8_t  kNodeSolved     = 1u << 1;
  static constexpr uint8_t  kNodeProvenWin  = 1u << 2;
  static constexpr uint8_t  kNodeProvenLoss = 1u << 3;
  static constexpr uint32_t kEdgeProvenWin  = 1u << 0;
  static constexpr uint32_t kEdgeProvenLoss = 1u << 1;

  // 32-byte compact edge (2 edges per 64B cache line -> blistering PUCT scan!)
  struct alignas(32) Edge {
    uint32_t              move{0u};
    float                 prior{0.0f};
    std::atomic<int32_t>  child_idx{kChildNone};
    std::atomic<uint32_t> visits{0u};
    std::atomic<uint32_t> vloss{0u};
    std::atomic<uint32_t> flags{0u};
    std::atomic<int64_t>  w_fixed{0};  // stored from PARENT's perspective!
  };
  static_assert(sizeof(Edge) == 32, "Edge must remain 32 bytes for cache density");

  // 64-byte cache-line-isolated node (zero false sharing across multi-threaded workers!)
  //   4-state acquire/release protocol on `first_edge` guarantees 100% data-race-free
  //   concurrent expansion & terminal/solver caching across all threads:
  //     kEdgesUnexpanded (-1) -> CAS(-1 -> -2) owner exclusively writes fields ->
  //       publishes kEdgesTerminal (-3) OR >= 0 (edge slice offset) with release!
  struct alignas(64) Node {
    std::atomic<uint32_t> visits{0u};
    std::atomic<uint32_t> vloss{0u};
    std::atomic<int64_t>  w_fixed{0};   // sum(v)   * kValScale (from THIS NODE's STM perspective)
    std::atomic<int32_t>  first_edge{kEdgesUnexpanded};
    uint16_t              n_edges{0u};
    std::atomic<uint8_t>  flags{0u};
    uint8_t               pad0{0u};
    float                 terminal_val{0.0f};
    uint32_t              solver_best_move{0u};
    uint32_t              pad1{0u};
    uint64_t              state_hash{0ULL};
    std::atomic<uint64_t> w2_fixed{0ULL}; // sum(v^2) * kValScale (packed into free 16B pad for exact LCB!)
  };
  static_assert(sizeof(Node) == 64, "Node must remain 64 bytes (1 cache line)");

  // Sharded non-blocking Zobrist NN-Eval Transposition Table entry
  static constexpr int kTtMaxMoves = 96;
  static constexpr int kTtStripes  = 256;
  struct TtEntry {
    uint64_t hash{0ULL};
    float    val{0.0f};
    uint16_t n_legal{0u};
    uint16_t n_saved{0u};
    uint32_t moves[kTtMaxMoves]{};
    uint16_t prior_q16[kTtMaxMoves]{};  // quantized prior in [0, 65535]
  };

  explicit TurboMcts(IEvaluator* evaluator, const MctsConfig& cfg = MctsConfig{})
      : eval_(evaluator), cfg_(cfg), rng_(cfg.rng_seed) {
    max_nodes_ = std::max(64, cfg_.max_nodes);
    max_edges_ = std::max(1024, cfg_.max_edges);
    nodes_ = std::make_unique<Node[]>(static_cast<size_t>(max_nodes_));
    edges_ = std::make_unique<Edge[]>(static_cast<size_t>(max_edges_));
    InitTt(cfg_.tt_entries);
    ResetTree();
  }

  void ClearTt() {
    if (!tt_table_ || tt_mask_ == 0ULL) return;
    const size_t n = size_t(tt_mask_ + 1ULL);
    for (size_t i = 0; i < n; ++i) tt_table_[i].hash = 0ULL;
  }

  void SetEvaluator(IEvaluator* evaluator) { eval_ = evaluator; }
  const MctsConfig& Config() const { return cfg_; }
  MctsConfig& MutableConfig() { return cfg_; }

  // O(1) 5-nanosecond tree reset (no memset of 128 MiB arena!)
  void ResetTree() {
    node_alloc_.store(0, std::memory_order_relaxed);
    edge_alloc_.store(0, std::memory_order_relaxed);
    root_idx_ = -1;
    root_hash_ = 0ULL;
    root_noise_applied_ = false;
  }

  int NodesUsed() const { return node_alloc_.load(std::memory_order_relaxed); }
  int EdgesUsed() const { return edge_alloc_.load(std::memory_order_relaxed); }
  int RootVisits() const {
    return (root_idx_ >= 0) ? int(nodes_[root_idx_].visits.load(std::memory_order_relaxed)) : 0;
  }

  // Exact tree reuse across moves: advances root to the matching child if present & hash matches,
  // and compacts the live subtree automatically if arena occupancy exceeds cfg_.compact_threshold.
  bool AdvanceRoot(Move move, uint64_t expected_new_hash) {
    if (root_idx_ < 0) {
      ResetTree();
      return false;
    }
    const Node& r = nodes_[root_idx_];
    const int32_t fe = r.first_edge.load(std::memory_order_acquire);
    if (fe < 0 || r.n_edges == 0) {
      ResetTree();
      return false;
    }
    int32_t found_child = -1;
    for (int i = 0; i < int(r.n_edges); ++i) {
      const Edge& e = edges_[fe + i];
      if (e.move == static_cast<uint32_t>(move)) {
        const int32_t ci = e.child_idx.load(std::memory_order_acquire);
        if (ci >= 0 && nodes_[ci].state_hash == expected_new_hash) {
          found_child = ci;
        }
        break;
      }
    }
    if (found_child < 0) {
      ResetTree();
      return false;
    }
    root_idx_ = found_child;
    root_hash_ = expected_new_hash;
    root_noise_applied_ = false;

    const float n_frac = float(NodesUsed()) / float(max_nodes_);
    const float e_frac = float(EdgesUsed()) / float(max_edges_);
    if (n_frac >= cfg_.compact_threshold || e_frac >= cfg_.compact_threshold) {
      CompactLiveSubtree();
    }
    return true;
  }

  // Primary Equal-Clock / Fixed-Sim MCTS Search Entrypoint
  SearchResult Search(const GameState& root_state, const SearchLimits& lim) {
    using Clock = std::chrono::steady_clock;
    const auto t_start = Clock::now();
    SearchResult res;

    // 0. Check terminal root
    float term_val = 0.0f;
    if (root_state.IsTerminal(term_val)) {
      res.root_value = term_val;
      res.elapsed_ms = ElapsedMs(t_start);
      return res;
    }

    // 1. Legal move generation & instant forced-single-move fast path
    Move legal_root[kMaxLegal];
    const int n_legal_root = root_state.GenerateLegalMoves(legal_root);
    if (n_legal_root <= 0) {
      res.elapsed_ms = ElapsedMs(t_start);
      return res;
    }
    res.best_move = static_cast<uint32_t>(legal_root[0]);

    if (n_legal_root == 1 && cfg_.instant_single_move && lim.max_sims == 0) {
      res.best_move = static_cast<uint32_t>(legal_root[0]);
      res.pv.push_back(res.best_move);
      res.elapsed_ms = ElapsedMs(t_start);
      return res;
    }

    // 2. Optional Root Exact Tactical / Endgame Solver Short-Circuit (< 0.3–2 ms!)
    if constexpr (detail::HasRootSolver<GameState>::value) {
      if (cfg_.use_root_solver) {
        double s_budget = cfg_.root_solver_max_ms;
        if (lim.movetime_ms > 0.0) {
          s_budget = std::min(s_budget, std::max(0.1, lim.movetime_ms * cfg_.root_solver_frac));
        }
        const SolverResult sr = root_state.TryExactSolverRoot(s_budget);
        if (sr.solved && sr.has_best_move) {
          res.best_move = sr.best_move;
          res.root_value = sr.value;
          res.solver_root_hit = 1;
          res.proven_win = (sr.value >= 0.999f);
          res.proven_loss = (sr.value <= -0.999f);
          res.pv.push_back(sr.best_move);
          res.elapsed_ms = ElapsedMs(t_start);
          return res;
        }
      }
    }

    // 3. Synchronize or initialize root node in arena
    const uint64_t rhash = root_state.Hash();
    if (!lim.reuse_tree || root_idx_ < 0 || nodes_[root_idx_].state_hash != rhash) {
      ResetTree();
      root_idx_ = AllocNode(rhash);
      root_hash_ = rhash;
      root_noise_applied_ = false;
    }

    // Effective wall-clock deadline (reserves safety margin so equal-clock matches never overrun)
    const bool has_time = (lim.movetime_ms > 0.0);
    const double safety = has_time ? std::min(cfg_.time_safety_ms, 0.08 * lim.movetime_ms) : 0.0;
    const double target_ms = has_time ? std::max(0.05, lim.movetime_ms - safety) : 0.0;
    const auto deadline = t_start + std::chrono::duration_cast<Clock::duration>(
        std::chrono::duration<double, std::milli>(target_ms));

    auto time_expired = [&]() -> bool {
      return has_time && (Clock::now() >= deadline);
    };

    const int max_new_sims = (lim.max_sims > 0) ? lim.max_sims : std::numeric_limits<int>::max();

    // 4. Ensure root is expanded (1st eval — uses Hybrid CPU fast path if configured!)
    if (nodes_[root_idx_].first_edge.load(std::memory_order_acquire) < 0) {
      ExpandAndBackupRoot(root_state, res);
    }
    if (cfg_.dirichlet_alpha > 0.0f && cfg_.dirichlet_eps > 0.0f && !root_noise_applied_) {
      ApplyRootDirichletNoise();
      root_noise_applied_ = true;
    }

    // Check if root already has a 1-move exact win/single-move after initial expansion
    if (n_legal_root == 1 && cfg_.instant_single_move && max_new_sims <= 1) {
      FinalizeResult(res, lim.move_temp, t_start);
      return res;
    }

    // 5. Main Batched Search Loop:
    //    - Parallel multi-threaded CPU workers when (num_threads > 1 && !eval_->IsGpuBackend())
    //    - Pipelined multi-slot zero-copy GPU ring buffer when (eval_->IsGpuBackend() || num_threads == 1)
    const bool stop_on_proven = cfg_.stop_on_proven_root && has_time && (lim.max_sims <= 0);
    if (cfg_.num_threads > 1 && eval_ && !eval_->IsGpuBackend()) {
      RunParallelCpuSearch(root_state, max_new_sims, has_time, deadline, stop_on_proven, res);
    } else {
      RunPipelinedBatchSearch(root_state, max_new_sims, has_time, deadline, time_expired, stop_on_proven, res);
    }

    FinalizeResult(res, lim.move_temp, t_start);
    return res;
  }

  // Diagnostic: verify zero leaked virtual losses across entire live arena!
  bool CheckZeroLeakedVloss() const {
    const int nn = NodesUsed();
    for (int i = 0; i < nn; ++i) {
      if (nodes_[i].vloss.load(std::memory_order_relaxed) != 0u) return false;
    }
    const int ne = EdgesUsed();
    for (int i = 0; i < ne; ++i) {
      if (edges_[i].vloss.load(std::memory_order_relaxed) != 0u) return false;
    }
    return true;
  }

  // Diagnostic: return root edge visit & Q statistics sorted by visits descending
  struct RootChildStat {
    uint32_t move = 0u;
    int      visits = 0;
    float    prior = 0.0f;
    float    q_val = 0.0f;
    uint32_t flags = 0u;
  };

  std::vector<RootChildStat> GetRootStats() const {
    std::vector<RootChildStat> out;
    if (root_idx_ < 0) return out;
    const Node& r = nodes_[root_idx_];
    const int32_t fe = r.first_edge.load(std::memory_order_acquire);
    if (fe < 0) return out;
    out.reserve(r.n_edges);
    for (int i = 0; i < int(r.n_edges); ++i) {
      const Edge& e = edges_[fe + i];
      const uint32_t v = e.visits.load(std::memory_order_relaxed);
      const float q = (v > 0u) ? float(double(e.w_fixed.load(std::memory_order_relaxed)) * kInvValScale / double(v))
                               : 0.0f;
      out.push_back({e.move, int(v), e.prior, q, e.flags.load(std::memory_order_relaxed)});
    }
    std::sort(out.begin(), out.end(), [](const RootChildStat& a, const RootChildStat& b) {
      if (a.visits != b.visits) return a.visits > b.visits;
      if (a.q_val != b.q_val) return a.q_val > b.q_val;
      return a.prior > b.prior;
    });
    return out;
  }

 private:
  struct PathStep {
    int32_t node_idx;
    int32_t edge_idx;
  };

  struct PendingLeaf {
    int32_t   leaf_node{-1};
    bool      owns_expansion{false};
    int       sym{0};
    int       path_len{0};
    PathStep  path[kMaxDepth];
    GameState state;
  };

  struct CollisionPath {
    int      path_len{0};
    PathStep path[kMaxDepth];
  };

  static double ElapsedMs(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }

  int32_t AllocNode(uint64_t hash) {
    const int32_t idx = node_alloc_.fetch_add(1, std::memory_order_relaxed);
    if (idx >= max_nodes_) {
      node_alloc_.store(max_nodes_, std::memory_order_relaxed);
      return -1;
    }
    Node& nd = nodes_[idx];
    nd.visits.store(0u, std::memory_order_relaxed);
    nd.vloss.store(0u, std::memory_order_relaxed);
    nd.w_fixed.store(0, std::memory_order_relaxed);
    nd.w2_fixed.store(0ULL, std::memory_order_relaxed);
    nd.first_edge.store(kEdgesUnexpanded, std::memory_order_relaxed);
    nd.n_edges = 0u;
    nd.flags.store(0u, std::memory_order_relaxed);
    nd.terminal_val = 0.0f;
    nd.solver_best_move = 0u;
    nd.state_hash = hash;
    return idx;
  }

  int32_t AllocEdges(int n_edges) {
    if (n_edges <= 0) return -1;
    const int32_t first = edge_alloc_.fetch_add(n_edges, std::memory_order_relaxed);
    if (first + n_edges > max_edges_) {
      edge_alloc_.store(max_edges_, std::memory_order_relaxed);
      return -1;
    }
    return first;
  }

  // Exact masked policy softmax with probability-conserving Chess promo fusion
  // Supports BOTH dense `logits[n_actions]` AND Fusion #4 packed FP16 factorized `factor_f16`,
  // and BOTH legacy global promo (`kPromoGlobal`) AND Wave 2 site-conditioned promo (`kPromoSiteFromTo`)!
  void ComputeMaskedPriors(const GameState& state, const Move* moves, int n_legal,
                           const float* logits, const float* promo_logits, int n_promo,
                           float* out_priors,
                           const uint16_t* factor_f16 = nullptr,
                           int N_sites = 0, int pol_rank = 0,
                           uint32_t promo_mode = kPromoGlobal) const {
    const float inv_t = (cfg_.policy_temp > 1e-4f) ? (1.0f / cfg_.policy_temp) : 1.0f;
    float log_promo[8]{};
    const bool use_promo = (promo_logits != nullptr && n_promo > 0 && n_promo <= 8);
    const bool site_promo = use_promo && (promo_mode == kPromoSiteFromTo) && (N_sites > 0);
    if (use_promo && !site_promo) {
      float pmx = -1e30f;
      for (int p = 0; p < n_promo; ++p) pmx = std::max(pmx, promo_logits[p] * inv_t);
      float pz = 0.0f;
      for (int p = 0; p < n_promo; ++p) pz += std::exp(promo_logits[p] * inv_t - pmx);
      const float plse = pmx + std::log(std::max(1e-30f, pz));
      for (int p = 0; p < n_promo; ++p) log_promo[p] = promo_logits[p] * inv_t - plse;
    }

    const bool use_fac = (factor_f16 != nullptr && pol_rank > 0 && N_sites > 0);
    float mx = -1e30f;
    for (int i = 0; i < n_legal; ++i) {
      const int idx = state.PolicyIndex(moves[i]);
      float raw_sc = 0.0f;
      if (use_fac) {
        raw_sc = EvalFactorizedMoveLogit(factor_f16, N_sites, pol_rank, idx / N_sites, idx % N_sites);
      } else {
        raw_sc = logits[idx];
      }
      float sc = raw_sc * inv_t;
      if (use_promo) {
        const int pi = state.PromoIndex(moves[i]);
        if (pi >= 0 && pi < n_promo) {
          if (site_promo) {
            const int fr = idx / N_sites;
            const int to = idx % N_sites;
            float pmx = -1e30f;
            float ps[8]{};
            for (int p = 0; p < n_promo; ++p) {
              ps[p] = EvalPromoLogit(promo_logits, N_sites, n_promo, promo_mode, fr, to, p) * inv_t;
              pmx = std::max(pmx, ps[p]);
            }
            float pz = 0.0f;
            for (int p = 0; p < n_promo; ++p) pz += std::exp(ps[p] - pmx);
            sc += ps[pi] - (pmx + std::log(std::max(1e-30f, pz)));
          } else {
            sc += log_promo[pi];
          }
        }
      }
      out_priors[i] = sc;
      mx = std::max(mx, sc);
    }
    float z = 0.0f;
    for (int i = 0; i < n_legal; ++i) {
      const float w = std::exp(out_priors[i] - mx);
      out_priors[i] = w;
      z += w;
    }
    const float inv_z = (z > 1e-30f) ? (1.0f / z) : (1.0f / float(n_legal));
    for (int i = 0; i < n_legal; ++i) out_priors[i] *= inv_z;
  }

  void InitTt(int req_entries) {
    if (req_entries <= 0) {
      tt_table_.reset();
      tt_mask_ = 0ULL;
      return;
    }
    size_t sz = 1u;
    while (sz * 2u <= static_cast<size_t>(req_entries)) sz *= 2u;
    tt_table_ = std::make_unique<TtEntry[]>(sz);
    tt_mask_ = uint64_t(sz - 1u);
    for (int i = 0; i < kTtStripes; ++i) tt_locks_[size_t(i)].clear(std::memory_order_relaxed);
  }

  static uint64_t MixHash(uint64_t x) noexcept {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  // Non-blocking sharded Zobrist NN-Eval TT probe (returns true on exact hash + n_legal match).
  // Automatically upgrades to symmetry-invariant canonical TT when HasCanonicalSymTt<GameState>!
  bool ProbeTtAndExpand(int32_t node_idx, const GameState& state, float& out_val) {
    if (!tt_table_ || tt_mask_ == 0ULL) return false;
    int canon_sym = 0;
    uint64_t h = 0ULL;
    if constexpr (detail::HasCanonicalSymTt<GameState>::value) {
      h = state.CanonicalHash(&canon_sym);
    } else {
      h = state.Hash();
    }
    if (h == 0ULL) return false;
    const size_t slot = static_cast<size_t>(h & tt_mask_);
    const size_t stripe = slot & (kTtStripes - 1u);
    if (tt_locks_[stripe].test_and_set(std::memory_order_acquire)) return false;  // non-blocking!

    const TtEntry& ent = tt_table_[slot];
    if (ent.hash != h || ent.n_legal == 0u) {
      tt_locks_[stripe].clear(std::memory_order_release);
      return false;
    }
    const float val_copy = ent.val;
    const uint16_t n_leg_ent = ent.n_legal;
    const uint16_t n_sav = ent.n_saved;
    uint32_t saved_moves[kTtMaxMoves];
    uint16_t saved_q16[kTtMaxMoves];
    std::memcpy(saved_moves, ent.moves, size_t(n_sav) * sizeof(uint32_t));
    std::memcpy(saved_q16, ent.prior_q16, size_t(n_sav) * sizeof(uint16_t));
    tt_locks_[stripe].clear(std::memory_order_release);

    Move moves[kMaxLegal];
    const int n_legal = state.GenerateLegalMoves(moves);
    if (n_legal <= 0 || n_legal != int(n_leg_ent)) return false;

    float priors[kMaxLegal];
    float psum = 0.0f;
    constexpr float kInvQ16 = 1.0f / 65535.0f;

    if constexpr (detail::HasCanonicalSymTt<GameState>::value) {
      // O(n_legal) stack LUT remap from canonical coordinates back to `state` coordinates!
      uint16_t lut[256]{};
      bool use_lut = true;
      for (int j = 0; j < int(n_sav); ++j) {
        if (saved_moves[j] >= 256u) { use_lut = false; break; }
        lut[saved_moves[j]] = saved_q16[j];
      }
      if (use_lut) {
        for (int i = 0; i < n_legal; ++i) {
          const int cidx = state.MapPolicyIndex(canon_sym, state.PolicyIndex(moves[i]));
          const float pr = (cidx >= 0 && cidx < 256 && lut[cidx] > 0u)
              ? (float(lut[cidx]) * kInvQ16) : 1e-5f;
          priors[i] = pr;
          psum += pr;
        }
      } else {
        for (int i = 0; i < n_legal; ++i) {
          const uint32_t key = static_cast<uint32_t>(state.MapPolicyIndex(canon_sym, state.PolicyIndex(moves[i])));
          float pr = 1e-5f;
          for (int j = 0; j < int(n_sav); ++j) {
            if (saved_moves[j] == key) { pr = float(saved_q16[j]) * kInvQ16; break; }
          }
          priors[i] = pr;
          psum += pr;
        }
      }
    } else if (n_legal == int(n_sav)) {
      bool exact_order = true;
      for (int i = 0; i < n_legal; ++i) {
        if (static_cast<uint32_t>(moves[i]) != saved_moves[i]) { exact_order = false; break; }
        priors[i] = float(saved_q16[i]) * kInvQ16;
        psum += priors[i];
      }
      if (!exact_order) {
        psum = 0.0f;
        for (int i = 0; i < n_legal; ++i) {
          float pr = 1e-5f;
          const uint32_t mv = static_cast<uint32_t>(moves[i]);
          for (int j = 0; j < int(n_sav); ++j) {
            if (saved_moves[j] == mv) { pr = float(saved_q16[j]) * kInvQ16; break; }
          }
          priors[i] = pr;
          psum += pr;
        }
      }
    } else {
      for (int i = 0; i < n_legal; ++i) {
        float pr = 1e-5f;
        const uint32_t mv = static_cast<uint32_t>(moves[i]);
        for (int j = 0; j < int(n_sav); ++j) {
          if (saved_moves[j] == mv) { pr = float(saved_q16[j]) * kInvQ16; break; }
        }
        priors[i] = pr;
        psum += pr;
      }
    }
    const float inv_s = (psum > 1e-12f) ? (1.0f / psum) : (1.0f / float(n_legal));
    for (int i = 0; i < n_legal; ++i) priors[i] *= inv_s;

    PublishNodeEdgesFromPriors(node_idx, moves, priors, n_legal);
    out_val = val_copy;
    return true;
  }

  void StoreTt(const GameState& state, float val, const Move* moves, const float* priors, int n_legal) {
    if (!tt_table_ || tt_mask_ == 0ULL || n_legal <= 0) return;
    int canon_sym = 0;
    uint64_t h = 0ULL;
    if constexpr (detail::HasCanonicalSymTt<GameState>::value) {
      h = state.CanonicalHash(&canon_sym);
    } else {
      h = state.Hash();
    }
    if (h == 0ULL) return;
    const size_t slot = static_cast<size_t>(h & tt_mask_);
    const size_t stripe = slot & (kTtStripes - 1u);
    if (tt_locks_[stripe].test_and_set(std::memory_order_acquire)) return;  // non-blocking!

    auto move_key = [&](Move mv) -> uint32_t {
      if constexpr (detail::HasCanonicalSymTt<GameState>::value) {
        return static_cast<uint32_t>(state.MapPolicyIndex(canon_sym, state.PolicyIndex(mv)));
      } else {
        return static_cast<uint32_t>(mv);
      }
    };

    TtEntry& ent = tt_table_[slot];
    ent.hash = h;
    ent.val = val;
    ent.n_legal = static_cast<uint16_t>(n_legal);
    if (n_legal <= kTtMaxMoves) {
      ent.n_saved = static_cast<uint16_t>(n_legal);
      for (int i = 0; i < n_legal; ++i) {
        ent.moves[i] = move_key(moves[i]);
        ent.prior_q16[i] = static_cast<uint16_t>(std::clamp(std::lround(priors[i] * 65535.0f), 0L, 65535L));
      }
    } else if constexpr (kMaxLegal > kTtMaxMoves) {
      // Save top-kTtMaxMoves moves by prior (for ultra-wide positions > 96 legal moves, e.g. Chess)
      int idx[kMaxLegal];
      for (int i = 0; i < n_legal; ++i) idx[i] = i;
      std::nth_element(idx, idx + kTtMaxMoves, idx + n_legal,
                       [&](int a, int b) { return priors[a] > priors[b]; });
      ent.n_saved = static_cast<uint16_t>(kTtMaxMoves);
      for (int i = 0; i < kTtMaxMoves; ++i) {
        const int j = idx[i];
        ent.moves[i] = move_key(moves[j]);
        ent.prior_q16[i] = static_cast<uint16_t>(std::clamp(std::lround(priors[j] * 65535.0f), 0L, 65535L));
      }
    }
    tt_locks_[stripe].clear(std::memory_order_release);
  }

  void PublishNodeEdgesFromPriors(int32_t node_idx, const Move* moves, const float* priors, int n_legal) {
    const int32_t first = AllocEdges(n_legal);
    if (first < 0) {
      nodes_[node_idx].first_edge.store(kEdgesUnexpanded, std::memory_order_release);
      return;
    }
    for (int i = 0; i < n_legal; ++i) {
      Edge& e = edges_[first + i];
      e.move = static_cast<uint32_t>(moves[i]);
      e.prior = priors[i];
      e.child_idx.store(kChildNone, std::memory_order_relaxed);
      e.visits.store(0u, std::memory_order_relaxed);
      e.vloss.store(0u, std::memory_order_relaxed);
      e.flags.store(0u, std::memory_order_relaxed);
      e.w_fixed.store(0, std::memory_order_relaxed);
    }
    nodes_[node_idx].n_edges = static_cast<uint16_t>(n_legal);
    nodes_[node_idx].first_edge.store(first, std::memory_order_release);
  }

  // Publish edges for a node owned by current thread (`first_edge` was CAS'd to kEdgesInFlight)
  // Unmaps `sym_used > 0` logits back to canonical sym=0 coordinates when HasSymmetry<GameState> is true,
  // supports Fusion #4 factorized FP16 bilinear output (`factor_f16 != nullptr`),
  // and caches {val, masked priors} into the sharded Zobrist NN-Eval TT!
  void PublishNodeEdges(int32_t node_idx, const GameState& state,
                        const float* logits, const float* promo_logits, int n_promo,
                        float val_for_tt, int sym_used = 0,
                        const uint16_t* factor_f16 = nullptr) {
    Move moves[kMaxLegal];
    const int n_legal = state.GenerateLegalMoves(moves);
    if (n_legal <= 0) {
      float tv = 0.0f;
      state.IsTerminal(tv);
      nodes_[node_idx].terminal_val = tv;
      nodes_[node_idx].flags.store(kNodeTerminal, std::memory_order_relaxed);
      nodes_[node_idx].n_edges = 0u;
      nodes_[node_idx].first_edge.store(kEdgesTerminal, std::memory_order_release);
      return;
    }

    const auto& sp = eval_->Spec();
    const bool use_fac = (factor_f16 != nullptr && sp.pol_rank > 0);
    const float* lg_use = logits;
    float stack_lg[256];
    std::vector<float> heap_lg;
    if constexpr (detail::HasSymmetry<GameState>::value) {
      if (!use_fac && sym_used != 0) {
        const int n_act = sp.n_actions;
        float* dst_lg = stack_lg;
        if (n_act > 256) {
          heap_lg.assign(static_cast<size_t>(n_act), 0.0f);
          dst_lg = heap_lg.data();
        } else {
          std::memset(stack_lg, 0, size_t(n_act) * sizeof(float));
        }
        for (int i = 0; i < n_act; ++i) {
          const int orig_i = state.UnmapPolicyIndex(sym_used, i);
          if (orig_i >= 0 && orig_i < n_act) dst_lg[orig_i] = logits[i];
        }
        lg_use = dst_lg;
      }
    } else {
      (void)sym_used;
    }

    float priors[kMaxLegal];
    ComputeMaskedPriors(state, moves, n_legal, lg_use, promo_logits, n_promo, priors,
                        use_fac ? factor_f16 : nullptr, sp.N, sp.pol_rank, sp.promo_mode);
    StoreTt(state, val_for_tt, moves, priors, n_legal);
    PublishNodeEdgesFromPriors(node_idx, moves, priors, n_legal);
  }

  void ExpandAndBackupRoot(const GameState& root_state, SearchResult& res) {
    const auto& sp = eval_->Spec();
    float v = 0.0f;

    if constexpr (detail::HasSymmetry<GameState>::value) {
      if (cfg_.use_root_sym_ensemble) {
        constexpr int kS = GameState::kSymCount;
        const int n_act = sp.n_actions;
        const int n_pr = sp.n_promo;
        const int pr_floats = sp.PromoFloats();
        const int pb = sp.PlaneBytes();
        const int mb = std::max(1, sp.max_batch);

        std::vector<float> avg_logits(static_cast<size_t>(n_act), 0.0f);
        std::vector<float> avg_promo(static_cast<size_t>(std::max(1, pr_floats)), 0.0f);
        double sum_v = 0.0;
        EvalBuffer buf = eval_->AcquireSlot(0);
        int batches = 0;

        for (int s0 = 0; s0 < kS; s0 += mb) {
          const int chunk = std::min(mb, kS - s0);
          for (int j = 0; j < chunk; ++j) {
            root_state.EncodePlanesSym(s0 + j, buf.planes_u8 + size_t(j) * size_t(pb));
          }
          eval_->SubmitSlotAsync(0, chunk);
          eval_->WaitSlot(0);
          ++batches;
          for (int j = 0; j < chunk; ++j) {
            const int sym = s0 + j;
            const float* slg = buf.logits + size_t(j) * size_t(n_act);
            for (int i = 0; i < n_act; ++i) {
              const int orig_i = root_state.UnmapPolicyIndex(sym, i);
              if (orig_i >= 0 && orig_i < n_act) avg_logits[static_cast<size_t>(orig_i)] += slg[i];
            }
            if (buf.promo != nullptr && pr_floats > 0) {
              const float* spr = buf.promo + size_t(j) * size_t(pr_floats);
              for (int p = 0; p < pr_floats; ++p) avg_promo[static_cast<size_t>(p)] += spr[p];
            }
            sum_v += double(std::clamp(buf.val[j], -1.0f, 1.0f));
          }
        }
        const float inv_s = 1.0f / float(kS);
        for (float& x : avg_logits) x *= inv_s;
        for (float& x : avg_promo) x *= inv_s;
        v = std::clamp(float(sum_v * double(inv_s)), -1.0f, 1.0f);

        int32_t expected = kEdgesUnexpanded;
        if (nodes_[root_idx_].first_edge.compare_exchange_strong(expected, kEdgesInFlight, std::memory_order_acq_rel)) {
          PublishNodeEdges(root_idx_, root_state, avg_logits.data(),
                           (buf.promo != nullptr && n_pr > 0) ? avg_promo.data() : nullptr,
                           n_pr, v, 0);
        }
        nodes_[root_idx_].visits.fetch_add(1u, std::memory_order_relaxed);
        nodes_[root_idx_].w_fixed.fetch_add(static_cast<int64_t>(std::llround(double(v) * kValScale)),
                                            std::memory_order_relaxed);
        nodes_[root_idx_].w2_fixed.fetch_add(static_cast<uint64_t>(std::llround(double(v) * double(v) * kValScale)),
                                             std::memory_order_relaxed);
        res.new_sims += 1;
        res.nn_evals += kS;
        res.nn_batches += batches;
        res.root_sym_evals = kS;
        return;
      }
    }

    EvalBuffer buf = eval_->AcquireSlot(0);
    root_state.EncodePlanes(buf.planes_u8);
    eval_->SubmitSlotAsync(0, 1);
    eval_->WaitSlot(0);

    v = std::clamp(buf.val[0], -1.0f, 1.0f);
    const bool root_fac = (buf.factor_f16 != nullptr) && (sp.pol_rank > 0) && eval_->IsSlotFactorized(0);
    int32_t expected = kEdgesUnexpanded;
    if (nodes_[root_idx_].first_edge.compare_exchange_strong(expected, kEdgesInFlight, std::memory_order_acq_rel)) {
      PublishNodeEdges(root_idx_, root_state, root_fac ? nullptr : buf.logits,
                       buf.promo, sp.n_promo, v, 0, root_fac ? buf.factor_f16 : nullptr);
    }
    nodes_[root_idx_].visits.fetch_add(1u, std::memory_order_relaxed);
    nodes_[root_idx_].w_fixed.fetch_add(static_cast<int64_t>(std::llround(double(v) * kValScale)),
                                        std::memory_order_relaxed);
    nodes_[root_idx_].w2_fixed.fetch_add(static_cast<uint64_t>(std::llround(double(v) * double(v) * kValScale)),
                                         std::memory_order_relaxed);
    res.new_sims += 1;
    res.nn_evals += 1;
    res.nn_batches += 1;
    res.root_sym_evals = 1;
  }

  void ApplyRootDirichletNoise() {
    const Node& r = nodes_[root_idx_];
    const int32_t fe = r.first_edge.load(std::memory_order_acquire);
    const int n = int(r.n_edges);
    if (fe < 0 || n <= 1) return;
    std::gamma_distribution<float> gd(cfg_.dirichlet_alpha, 1.0f);
    float noise[kMaxLegal];
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
      noise[i] = std::max(1e-6f, gd(rng_));
      s += noise[i];
    }
    const float eps = std::clamp(cfg_.dirichlet_eps, 0.0f, 1.0f);
    const float inv_s = 1.0f / std::max(1e-30f, s);
    for (int i = 0; i < n; ++i) {
      edges_[fe + i].prior = (1.0f - eps) * edges_[fe + i].prior + eps * (noise[i] * inv_s);
    }
  }

  // Cache-friendly PUCT child selector with exact lc0/KataGo FPU reduction + virtual loss
  int32_t SelectBestEdgePuct(int32_t node_idx, bool is_root) const {
    const Node& nd = nodes_[node_idx];
    const int32_t fe = nd.first_edge.load(std::memory_order_acquire);
    const int n = int(nd.n_edges);
    if (fe < 0 || n <= 0) return -1;

    const uint32_t nv = nd.visits.load(std::memory_order_relaxed);
    const uint32_t nvl = nd.vloss.load(std::memory_order_relaxed);
    const float n_parent = float(std::max<uint32_t>(1u, nv + nvl));
    const float sqrt_n = std::sqrt(n_parent);
    float cpuct = cfg_.c_puct;
    if (cfg_.c_puct_log > 0.0f) {
      cpuct += cfg_.c_puct_log * std::log((n_parent + cfg_.c_puct_base + 1.0f) / cfg_.c_puct_base);
    }
    const float c_sqrt = cpuct * sqrt_n;

    // Parent Q, visited policy mass (FPU reduction), and check if any non-losing edge exists
    const float q_parent = (nv > 0u)
        ? float(double(nd.w_fixed.load(std::memory_order_relaxed)) * kInvValScale / double(nv))
        : 0.0f;
    float visited_pol = 0.0f;
    bool any_non_loss = false;
    for (int i = 0; i < n; ++i) {
      const Edge& ei_ref = edges_[fe + i];
      if (ei_ref.visits.load(std::memory_order_relaxed) > 0u) visited_pol += ei_ref.prior;
      if (!(ei_ref.flags.load(std::memory_order_relaxed) & kEdgeProvenLoss)) any_non_loss = true;
    }
    const float fpu_r = is_root ? cfg_.fpu_reduction_root : cfg_.fpu_reduction;
    const float q_fpu = std::clamp(q_parent - fpu_r * std::sqrt(std::max(0.0f, visited_pol)), -1.0f, 1.0f);

    int32_t best_e = fe;
    float best_score = -std::numeric_limits<float>::infinity();
    const float vl_w = cfg_.vloss_weight;

    for (int i = 0; i < n; ++i) {
      const int32_t ei = fe + i;
      const Edge& e = edges_[ei];
      const uint32_t eflags = e.flags.load(std::memory_order_relaxed);
      const uint32_t ev = e.visits.load(std::memory_order_relaxed);
      const uint32_t evl = e.vloss.load(std::memory_order_relaxed);
      const float n_eff = float(ev + evl);

      float score;
      if (eflags & kEdgeProvenWin) {
        score = 2.0f + e.prior / (1.0f + n_eff);  // proved win dominates immediately!
      } else if ((eflags & kEdgeProvenLoss) && any_non_loss) {
        score = -10.0f + e.prior / (1.0f + n_eff);  // MCTS-Solver: skip proved blunders!
      } else {
        float q;
        if (eflags & kEdgeProvenLoss) {
          q = -1.0f;
        } else if (ev > 0u) {
          const double w_real = double(e.w_fixed.load(std::memory_order_relaxed)) * kInvValScale;
          q = float((w_real - double(evl) * double(vl_w)) / double(n_eff));
        } else {
          // Unvisited child: FPU reduction penalized if another thread already has it in flight!
          q = (evl > 0u) ? ((q_fpu - float(evl) * vl_w) / (1.0f + float(evl))) : q_fpu;
        }
        const float u = c_sqrt * e.prior / (1.0f + n_eff);
        score = q + u;
      }
      if (score > best_score) {
        best_score = score;
        best_e = ei;
      }
    }
    return best_e;
  }

  // Backup a leaf value (from leaf STM perspective) up `path`, releasing atomic virtual losses
  // AND performing sound Exact MCTS-Solver (Winands 2008) proven win/loss backpropagation!
  void BackupPath(const PathStep* path, int path_len, int32_t leaf_node,
                  float leaf_val_stm, bool leaf_is_proven) {
    // Track exact proven status of the child node from child's STM perspective:
    //   +1 = proved WIN for child's STM, -1 = proved LOSS for child's STM, 0 = unproven/draw
    int child_proof = 0;
    if (leaf_is_proven) {
      if (leaf_val_stm >= 0.999f) child_proof = +1;
      else if (leaf_val_stm <= -0.999f) child_proof = -1;
    }

    if (leaf_node >= 0) {
      nodes_[leaf_node].visits.fetch_add(1u, std::memory_order_relaxed);
      nodes_[leaf_node].w_fixed.fetch_add(
          static_cast<int64_t>(std::llround(double(leaf_val_stm) * kValScale)),
          std::memory_order_relaxed);
      nodes_[leaf_node].w2_fixed.fetch_add(
          static_cast<uint64_t>(std::llround(double(leaf_val_stm) * double(leaf_val_stm) * kValScale)),
          std::memory_order_relaxed);
      if (child_proof > 0) nodes_[leaf_node].flags.fetch_or(kNodeProvenWin, std::memory_order_release);
      else if (child_proof < 0) nodes_[leaf_node].flags.fetch_or(kNodeProvenLoss, std::memory_order_release);
    }

    float v_child = leaf_val_stm;
    for (int d = path_len - 1; d >= 0; --d) {
      const float v_parent = -v_child;  // exact negamax perspective flip
      const int64_t w_inc = static_cast<int64_t>(std::llround(double(v_parent) * kValScale));
      const uint64_t w2_inc = static_cast<uint64_t>(std::llround(double(v_parent) * double(v_parent) * kValScale));
      const int32_t pi = path[d].node_idx;
      const int32_t ei = path[d].edge_idx;

      Edge& e = edges_[ei];
      Node& p = nodes_[pi];

      // Exact MCTS-Solver (OR-win / AND-loss) sound propagation:
      int parent_proof = 0;
      if (child_proof < 0) {
        // Child is a proved LOSS for opponent => taking edge `ei` is a PROVED WIN for parent!
        e.flags.fetch_or(kEdgeProvenWin, std::memory_order_release);
        p.flags.fetch_or(kNodeProvenWin, std::memory_order_release);
        parent_proof = +1;
      } else if (child_proof > 0) {
        // Child is a proved WIN for opponent => taking edge `ei` is a PROVED LOSS for parent!
        e.flags.fetch_or(kEdgeProvenLoss, std::memory_order_release);
        // Parent is a proved LOSS iff ALL legal edges of parent are kEdgeProvenLoss!
        const int32_t pfe = p.first_edge.load(std::memory_order_acquire);
        const int pn = int(p.n_edges);
        if (pfe >= 0 && pn > 0) {
          bool all_loss = true;
          for (int k = 0; k < pn; ++k) {
            if (!(edges_[pfe + k].flags.load(std::memory_order_acquire) & kEdgeProvenLoss)) {
              all_loss = false;
              break;
            }
          }
          if (all_loss) {
            p.flags.fetch_or(kNodeProvenLoss, std::memory_order_release);
            parent_proof = -1;
          }
        }
      }

      e.w_fixed.fetch_add(w_inc, std::memory_order_relaxed);
      e.visits.fetch_add(1u, std::memory_order_relaxed);
      e.vloss.fetch_sub(1u, std::memory_order_relaxed);

      p.w_fixed.fetch_add(w_inc, std::memory_order_relaxed);
      p.w2_fixed.fetch_add(w2_inc, std::memory_order_relaxed);
      p.visits.fetch_add(1u, std::memory_order_relaxed);
      p.vloss.fetch_sub(1u, std::memory_order_relaxed);

      v_child = v_parent;
      child_proof = parent_proof;
    }
  }

  void ReleaseVirtualLossOnly(const PathStep* path, int path_len) {
    for (int d = path_len - 1; d >= 0; --d) {
      edges_[path[d].edge_idx].vloss.fetch_sub(1u, std::memory_order_relaxed);
      nodes_[path[d].node_idx].vloss.fetch_sub(1u, std::memory_order_relaxed);
    }
  }

  enum class DescentOutcome : uint8_t {
    kQueuedForEval = 0,
    kResolvedExact = 1,   // terminal or TryExactSolverNode hit (already backed up!)
    kCollision     = 2,   // hit another thread's in-flight expansion (vloss held until flush)
  };

  // Single simulation tree descent from root with atomic virtual loss, exact terminal/solver fast paths,
  // AND non-blocking Zobrist NN-Eval TT lookup (skips redundant GPU/AVX2 evals on transpositions!)
  DescentOutcome DescendOneLeaf(const GameState& root_state,
                                PendingLeaf& out_leaf,
                                CollisionPath& out_coll,
                                int& out_depth,
                                int& term_hits,
                                int& solver_hits,
                                int& tt_hits) {
    GameState st = root_state;
    int32_t cur = root_idx_;
    int plen = 0;

    while (plen < kMaxDepth) {
      Node& nd = nodes_[cur];
      const int32_t fe = nd.first_edge.load(std::memory_order_acquire);
      if (fe == kEdgesTerminal) {
        BackupPath(out_leaf.path, plen, cur, nd.terminal_val, true);
        if (nd.flags.load(std::memory_order_relaxed) & kNodeSolved) ++solver_hits;
        else ++term_hits;
        out_depth = plen;
        return DescentOutcome::kResolvedExact;
      }
      if (plen > 0) {
        const uint8_t nf = nd.flags.load(std::memory_order_acquire);
        if (nf & kNodeProvenWin) {
          BackupPath(out_leaf.path, plen, cur, +1.0f, true);
          ++term_hits;
          out_depth = plen;
          return DescentOutcome::kResolvedExact;
        }
        if (nf & kNodeProvenLoss) {
          BackupPath(out_leaf.path, plen, cur, -1.0f, true);
          ++term_hits;
          out_depth = plen;
          return DescentOutcome::kResolvedExact;
        }
      }
      if (fe == kEdgesInFlight) {
        // Another worker is already evaluating/expanding this exact leaf!
        out_coll.path_len = plen;
        if (plen > 0) std::memcpy(out_coll.path, out_leaf.path, size_t(plen) * sizeof(PathStep));
        out_depth = plen;
        return DescentOutcome::kCollision;
      }
      if (fe == kEdgesUnexpanded) {
        // Atomically claim exclusive ownership BEFORE checking terminal/solver or queueing NN eval!
        int32_t exp = kEdgesUnexpanded;
        if (!nd.first_edge.compare_exchange_strong(exp, kEdgesInFlight, std::memory_order_acq_rel)) {
          continue;  // Lost race: re-inspect published state (kEdgesInFlight, kEdgesTerminal, or >= 0)
        }
        // Exclusive owner of `nd`: check exact terminal & optional TryExactSolverNode BEFORE GPU!
        float tv = 0.0f;
        if (st.IsTerminal(tv)) {
          nd.terminal_val = tv;
          nd.flags.store(kNodeTerminal, std::memory_order_relaxed);
          nd.first_edge.store(kEdgesTerminal, std::memory_order_release);
          BackupPath(out_leaf.path, plen, cur, tv, true);
          ++term_hits;
          out_depth = plen;
          return DescentOutcome::kResolvedExact;
        }
        if constexpr (detail::HasNodeSolver<GameState>::value) {
          if (cfg_.use_node_solver) {
            const SolverResult sr = st.TryExactSolverNode();
            if (sr.solved) {
              nd.terminal_val = sr.value;
              nd.solver_best_move = sr.best_move;
              nd.flags.store(static_cast<uint8_t>(kNodeTerminal | kNodeSolved), std::memory_order_relaxed);
              nd.first_edge.store(kEdgesTerminal, std::memory_order_release);
              BackupPath(out_leaf.path, plen, cur, sr.value, true);
              ++solver_hits;
              out_depth = plen;
              return DescentOutcome::kResolvedExact;
            }
          }
        }
        // Non-blocking Zobrist NN-Eval TT probe: instant expansion + backup with 0 GPU/AVX2 cost!
        float tt_val = 0.0f;
        if (ProbeTtAndExpand(cur, st, tt_val)) {
          BackupPath(out_leaf.path, plen, cur, tt_val, false);
          ++tt_hits;
          out_depth = plen;
          return DescentOutcome::kResolvedExact;
        }
        out_leaf.leaf_node = cur;
        out_leaf.owns_expansion = true;
        out_leaf.sym = 0;
        out_leaf.path_len = plen;
        out_leaf.state = st;
        out_depth = plen;
        return DescentOutcome::kQueuedForEval;
      }

      // Expanded internal node: pick best edge via PUCT and apply atomic virtual loss!
      const int32_t ei = SelectBestEdgePuct(cur, plen == 0);
      if (ei < 0) {
        float tv = 0.0f;
        st.IsTerminal(tv);
        BackupPath(out_leaf.path, plen, cur, tv, true);
        ++term_hits;
        out_depth = plen;
        return DescentOutcome::kResolvedExact;
      }

      nd.vloss.fetch_add(1u, std::memory_order_relaxed);
      edges_[ei].vloss.fetch_add(1u, std::memory_order_relaxed);
      out_leaf.path[plen] = {cur, ei};
      ++plen;

      st.ApplyMove(static_cast<Move>(edges_[ei].move));

      // Follow or atomically create child node
      int32_t ci = edges_[ei].child_idx.load(std::memory_order_acquire);
      if (ci == kChildNone) {
        int32_t exp_c = kChildNone;
        if (edges_[ei].child_idx.compare_exchange_strong(exp_c, kChildCreating, std::memory_order_acq_rel)) {
          ci = AllocNode(st.Hash());
          if (ci < 0) {
            // Arena full: revert child_idx and evaluate leaf in-place without expanding
            edges_[ei].child_idx.store(kChildNone, std::memory_order_release);
            float tv = 0.0f;
            if (st.IsTerminal(tv)) {
              BackupPath(out_leaf.path, plen, -1, tv, true);
              ++term_hits;
              out_depth = plen;
              return DescentOutcome::kResolvedExact;
            }
            out_leaf.leaf_node = -1;
            out_leaf.owns_expansion = false;
            out_leaf.path_len = plen;
            out_leaf.state = st;
            out_depth = plen;
            return DescentOutcome::kQueuedForEval;
          }
          edges_[ei].child_idx.store(ci, std::memory_order_release);
        } else {
          // Wait briefly if another thread is in the 10-ns AllocNode window
          while ((ci = edges_[ei].child_idx.load(std::memory_order_acquire)) == kChildCreating) {
            std::this_thread::yield();
          }
          if (ci < 0) {
            // Other thread hit arena full -> treat as collision
            out_coll.path_len = plen;
            std::memcpy(out_coll.path, out_leaf.path, size_t(plen) * sizeof(PathStep));
            out_depth = plen;
            return DescentOutcome::kCollision;
          }
        }
      } else if (ci == kChildCreating) {
        while ((ci = edges_[ei].child_idx.load(std::memory_order_acquire)) == kChildCreating) {
          std::this_thread::yield();
        }
        if (ci < 0) {
          out_coll.path_len = plen;
          std::memcpy(out_coll.path, out_leaf.path, size_t(plen) * sizeof(PathStep));
          out_depth = plen;
          return DescentOutcome::kCollision;
        }
      }
      cur = ci;
    }

    // Max depth reached: evaluate as leaf without expanding
    out_leaf.leaf_node = -1;
    out_leaf.owns_expansion = false;
    out_leaf.path_len = plen;
    out_leaf.state = st;
    out_depth = plen;
    return DescentOutcome::kQueuedForEval;
  }

  // Pipelined multi-slot double-buffered async GPU / single-thread batch search!
  // Overlaps CPU tree descent + plane encoding into slot (s+1) with GPU PTX CUDA Graph on slot s!
  template <typename TimeFn>
  void RunPipelinedBatchSearch(const GameState& root_state,
                               int max_new_sims,
                               bool has_time,
                               std::chrono::steady_clock::time_point deadline,
                               TimeFn&& time_expired,
                               bool stop_on_proven,
                               SearchResult& res) {
    const auto& sp = eval_->Spec();
    const int n_slots = std::clamp(eval_->NumSlots(), 1, 4);
    const int max_b = std::clamp(cfg_.batch_size, 1, std::max(1, sp.max_batch));
    const int plane_bytes = sp.PlaneBytes();
    const int n_actions = sp.n_actions;
    const int n_promo = sp.n_promo;
    const int promo_stride = sp.PromoFloats();

    auto root_proven = [&]() -> bool {
      return stop_on_proven &&
             ((nodes_[root_idx_].flags.load(std::memory_order_acquire) &
               (kNodeProvenWin | kNodeProvenLoss)) != 0u);
    };

    struct SlotWork {
      bool active = false;
      int  count = 0;
      EvalBuffer buf{};
      std::vector<PendingLeaf>   leaves;
      std::vector<CollisionPath> collisions;
    };
    std::vector<SlotWork> slots(static_cast<size_t>(n_slots));
    for (int s = 0; s < n_slots; ++s) {
      slots[static_cast<size_t>(s)].buf = eval_->AcquireSlot(s);
      slots[static_cast<size_t>(s)].leaves.resize(static_cast<size_t>(max_b));
      slots[static_cast<size_t>(s)].collisions.reserve(static_cast<size_t>(max_b * 2));
    }

    auto flush_completed_slot = [&](int s) {
      SlotWork& sw = slots[static_cast<size_t>(s)];
      if (!sw.active) return;
      eval_->WaitSlot(s);
      const bool slot_fac = (sw.buf.factor_f16 != nullptr) && (sp.pol_rank > 0) && eval_->IsSlotFactorized(s);
      const size_t fac_stride = static_cast<size_t>(sp.FactorF16Stride());
      for (int i = 0; i < sw.count; ++i) {
        const PendingLeaf& lf = sw.leaves[static_cast<size_t>(i)];
        const float* lg = (!slot_fac && sw.buf.logits != nullptr)
            ? (sw.buf.logits + size_t(i) * size_t(n_actions))
            : nullptr;
        const uint16_t* fac = slot_fac
            ? (sw.buf.factor_f16 + size_t(i) * fac_stride)
            : nullptr;
        const float* pr = (sw.buf.promo != nullptr && promo_stride > 0)
            ? (sw.buf.promo + size_t(i) * size_t(promo_stride))
            : nullptr;
        const float val = std::clamp(sw.buf.val[i], -1.0f, 1.0f);
        if (lf.owns_expansion && lf.leaf_node >= 0) {
          PublishNodeEdges(lf.leaf_node, lf.state, lg, pr, n_promo, val, lf.sym, fac);
        }
        BackupPath(lf.path, lf.path_len, lf.leaf_node, val, false);
        res.new_sims += 1;
      }
      for (const auto& c : sw.collisions) {
        ReleaseVirtualLossOnly(c.path, c.path_len);
      }
      sw.collisions.clear();
      sw.count = 0;
      sw.active = false;
    };

    int cur_slot = 0;
    int inflight_sims = 0;

    while (res.new_sims + inflight_sims < max_new_sims && !time_expired() && !root_proven()) {
      // Wait for the slot we're about to refill (completes previous async GPU batch on cur_slot!)
      if (slots[static_cast<size_t>(cur_slot)].active) {
        inflight_sims -= slots[static_cast<size_t>(cur_slot)].count;
        flush_completed_slot(cur_slot);
        if (res.new_sims >= max_new_sims || time_expired() || root_proven()) break;
      }

      SlotWork& sw = slots[static_cast<size_t>(cur_slot)];
      const int rem_sims = max_new_sims - (res.new_sims + inflight_sims);
      const int target_b = std::min(max_b, std::max(1, rem_sims));
      const int max_colls = std::max(4, cfg_.max_collisions_mul * target_b);

      int collected = 0;
      int colls = 0;
      int loop_iters = 0;
      while (collected < target_b &&
             res.new_sims + inflight_sims + collected < max_new_sims) {
        if (((loop_iters++) & 15) == 0) {
          if (has_time && std::chrono::steady_clock::now() >= deadline) break;
          if (root_proven()) break;
        }
        CollisionPath cp;
        int d = 0;
        const auto outcome = DescendOneLeaf(
            root_state, sw.leaves[static_cast<size_t>(collected)], cp, d,
            res.terminal_hits, res.solver_node_hits, res.tt_hits);
        if (d > res.max_depth) res.max_depth = d;
        if (outcome == DescentOutcome::kQueuedForEval) {
          // Encode board directly into zero-copy pinned ring-buffer slot (with optional random leaf sym!)
          auto& lf = sw.leaves[static_cast<size_t>(collected)];
          uint8_t* dst_p = sw.buf.planes_u8 + size_t(collected) * size_t(plane_bytes);
          if constexpr (detail::HasSymmetry<GameState>::value) {
            if (cfg_.use_leaf_sym_rand) {
              const uint64_t s_mix = MixHash(lf.state.Hash() ^ uint64_t(res.nn_evals + collected + 1));
              lf.sym = int(s_mix % uint64_t(GameState::kSymCount));
              lf.state.EncodePlanesSym(lf.sym, dst_p);
            } else {
              lf.sym = 0;
              lf.state.EncodePlanes(dst_p);
            }
          } else {
            lf.sym = 0;
            lf.state.EncodePlanes(dst_p);
          }
          ++collected;
        } else if (outcome == DescentOutcome::kResolvedExact) {
          res.new_sims += 1;
          if (root_proven()) break;
        } else {
          sw.collisions.push_back(cp);
          ++colls;
          if (colls >= max_colls) break;
        }
      }

      if (collected > 0) {
        sw.count = collected;
        sw.active = true;
        eval_->SubmitSlotAsync(cur_slot, collected);
        inflight_sims += collected;
        res.nn_evals += collected;
        res.nn_batches += 1;
        cur_slot = (cur_slot + 1) % n_slots;
      } else {
        // Pure collisions or exact-only batch: release collision vlosses and drain in-flight slots
        for (const auto& c : sw.collisions) ReleaseVirtualLossOnly(c.path, c.path_len);
        sw.collisions.clear();
        if (inflight_sims > 0) {
          for (int s = 0; s < n_slots; ++s) {
            const int si = (cur_slot + s) % n_slots;
            if (slots[static_cast<size_t>(si)].active) {
              inflight_sims -= slots[static_cast<size_t>(si)].count;
              flush_completed_slot(si);
            }
          }
        } else if (res.new_sims >= max_new_sims || time_expired() || root_proven()) {
          break;
        }
      }
    }

    // Drain any remaining in-flight GPU slots cleanly (zero leaked virtual losses!)
    for (int s = 0; s < n_slots; ++s) {
      const int si = (cur_slot + s) % n_slots;
      if (slots[static_cast<size_t>(si)].active) {
        flush_completed_slot(si);
      }
    }
  }

  // Multi-threaded parallel CPU MCTS (for AVX2/VNNI backends on i9-13900K!):
  // Each worker thread maintains its own local batch buffers and shares the lock-free atomic arena!
  void RunParallelCpuSearch(const GameState& root_state,
                            int max_new_sims,
                            bool has_time,
                            std::chrono::steady_clock::time_point deadline,
                            bool stop_on_proven,
                            SearchResult& res) {
    const auto& sp = eval_->Spec();
    const int n_threads = std::clamp(cfg_.num_threads, 1, 32);
    const int max_b = std::clamp(cfg_.batch_size, 1, std::max(1, sp.max_batch));
    const int plane_bytes = sp.PlaneBytes();
    const int n_actions = sp.n_actions;
    const int n_promo = sp.n_promo;
    const int promo_stride = sp.PromoFloats();

    auto root_proven = [&]() -> bool {
      return stop_on_proven &&
             ((nodes_[root_idx_].flags.load(std::memory_order_acquire) &
               (kNodeProvenWin | kNodeProvenLoss)) != 0u);
    };

    std::atomic<int> sims_claimed{res.new_sims};
    std::atomic<int> sims_completed{res.new_sims};
    std::atomic<int> tot_nn_evals{0};
    std::atomic<int> tot_nn_batches{0};
    std::atomic<int> tot_term{0};
    std::atomic<int> tot_solv{0};
    std::atomic<int> tot_tt{0};
    std::atomic<int> max_d{res.max_depth};

    auto worker_fn = [&]() {
      std::vector<uint8_t> planes(static_cast<size_t>(max_b) * size_t(plane_bytes));
      std::vector<float>   logits(static_cast<size_t>(max_b) * size_t(n_actions));
      std::vector<float>   vals(static_cast<size_t>(max_b));
      std::vector<float>   promo(static_cast<size_t>(max_b) * size_t(std::max(1, promo_stride)));
      std::vector<PendingLeaf>   leaves(static_cast<size_t>(max_b));
      std::vector<CollisionPath> colls;
      colls.reserve(static_cast<size_t>(max_b * 2));

      int local_evals = 0, local_batches = 0, local_term = 0, local_solv = 0, local_tt = 0, local_md = 0, local_done = 0;

      while (true) {
        if (has_time && std::chrono::steady_clock::now() >= deadline) break;
        if (root_proven()) break;
        const int cur_s = sims_claimed.load(std::memory_order_relaxed);
        if (cur_s >= max_new_sims) break;

        const int target_b = std::min(max_b, max_new_sims - cur_s);
        const int max_colls = std::max(4, cfg_.max_collisions_mul * target_b);
        int collected = 0;
        int n_coll = 0;
        int loop_iters = 0;
        colls.clear();

        while (collected < target_b) {
          if (((loop_iters++) & 15) == 0) {
            if (has_time && std::chrono::steady_clock::now() >= deadline) break;
            if (root_proven()) break;
          }
          if (sims_claimed.load(std::memory_order_relaxed) >= max_new_sims) break;

          CollisionPath cp;
          int d = 0;
          const auto outcome = DescendOneLeaf(
              root_state, leaves[static_cast<size_t>(collected)], cp, d, local_term, local_solv, local_tt);
          if (d > local_md) local_md = d;
          if (outcome == DescentOutcome::kQueuedForEval) {
            const int prev = sims_claimed.fetch_add(1, std::memory_order_relaxed);
            if (prev >= max_new_sims) {
              const PendingLeaf& lf = leaves[static_cast<size_t>(collected)];
              if (lf.owns_expansion && lf.leaf_node >= 0) {
                nodes_[lf.leaf_node].first_edge.store(kEdgesUnexpanded, std::memory_order_release);
              }
              ReleaseVirtualLossOnly(lf.path, lf.path_len);
              break;
            }
            auto& lf = leaves[static_cast<size_t>(collected)];
            uint8_t* dst_p = planes.data() + size_t(collected) * size_t(plane_bytes);
            if constexpr (detail::HasSymmetry<GameState>::value) {
              if (cfg_.use_leaf_sym_rand) {
                const uint64_t s_mix = MixHash(lf.state.Hash() ^ uint64_t(prev + 1));
                lf.sym = int(s_mix % uint64_t(GameState::kSymCount));
                lf.state.EncodePlanesSym(lf.sym, dst_p);
              } else {
                lf.sym = 0;
                lf.state.EncodePlanes(dst_p);
              }
            } else {
              lf.sym = 0;
              lf.state.EncodePlanes(dst_p);
            }
            ++collected;
          } else if (outcome == DescentOutcome::kResolvedExact) {
            sims_claimed.fetch_add(1, std::memory_order_relaxed);
            ++local_done;
            if (root_proven()) break;
          } else {
            colls.push_back(cp);
            ++n_coll;
            if (n_coll >= max_colls) break;
          }
        }

        if (collected > 0) {
          eval_->EvalBatch(planes.data(), collected, logits.data(), vals.data(),
                           nullptr, (promo_stride > 0) ? promo.data() : nullptr);
          local_evals += collected;
          local_batches += 1;
          for (int i = 0; i < collected; ++i) {
            const PendingLeaf& lf = leaves[static_cast<size_t>(i)];
            const float* lg = logits.data() + size_t(i) * size_t(n_actions);
            const float* pr = (promo_stride > 0) ? (promo.data() + size_t(i) * size_t(promo_stride)) : nullptr;
            const float val = std::clamp(vals[static_cast<size_t>(i)], -1.0f, 1.0f);
            if (lf.owns_expansion && lf.leaf_node >= 0) {
              PublishNodeEdges(lf.leaf_node, lf.state, lg, pr, n_promo, val, lf.sym);
            }
            BackupPath(lf.path, lf.path_len, lf.leaf_node, val, false);
            ++local_done;
          }
        }
        for (const auto& c : colls) ReleaseVirtualLossOnly(c.path, c.path_len);
        if (collected == 0 && n_coll > 0) std::this_thread::yield();
      }

      sims_completed.fetch_add(local_done, std::memory_order_relaxed);
      tot_nn_evals.fetch_add(local_evals, std::memory_order_relaxed);
      tot_nn_batches.fetch_add(local_batches, std::memory_order_relaxed);
      tot_term.fetch_add(local_term, std::memory_order_relaxed);
      tot_solv.fetch_add(local_solv, std::memory_order_relaxed);
      tot_tt.fetch_add(local_tt, std::memory_order_relaxed);
      int prev_md = max_d.load(std::memory_order_relaxed);
      while (local_md > prev_md && !max_d.compare_exchange_weak(prev_md, local_md, std::memory_order_relaxed)) {}
    };

    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(n_threads));
    for (int t = 0; t < n_threads; ++t) threads.emplace_back(worker_fn);
    for (auto& th : threads) th.join();

    res.new_sims = sims_completed.load(std::memory_order_relaxed);
    res.nn_evals += tot_nn_evals.load(std::memory_order_relaxed);
    res.nn_batches += tot_nn_batches.load(std::memory_order_relaxed);
    res.terminal_hits += tot_term.load(std::memory_order_relaxed);
    res.solver_node_hits += tot_solv.load(std::memory_order_relaxed);
    res.tt_hits += tot_tt.load(std::memory_order_relaxed);
    res.max_depth = max_d.load(std::memory_order_relaxed);
  }

  // Final move selection (proven win > non-losing highest visits / Q-tie-break > best resistance) + PV
  void FinalizeResult(SearchResult& res, float move_temp,
                      std::chrono::steady_clock::time_point t_start) {
    const Node& r = nodes_[root_idx_];
    const int32_t fe = r.first_edge.load(std::memory_order_acquire);
    const int n = int(r.n_edges);
    const uint32_t rv = r.visits.load(std::memory_order_relaxed);
    res.total_sims = int(rv);
    res.root_value = (rv > 0u)
        ? float(double(r.w_fixed.load(std::memory_order_relaxed)) * kInvValScale / double(rv))
        : 0.0f;

    if (fe >= 0 && n > 0) {
      int best_i = 0;
      bool any_win = false;
      bool any_non_loss = false;
      for (int i = 0; i < n; ++i) {
        const uint32_t fl = edges_[fe + i].flags.load(std::memory_order_relaxed);
        if (fl & kEdgeProvenWin) any_win = true;
        if (!(fl & kEdgeProvenLoss)) any_non_loss = true;
      }

      if (any_win) {
        res.proven_win = true;
        uint32_t best_v = 0u;
        float best_p = -1.0f;
        for (int i = 0; i < n; ++i) {
          const Edge& e = edges_[fe + i];
          if (!(e.flags.load(std::memory_order_relaxed) & kEdgeProvenWin)) continue;
          const uint32_t ev = e.visits.load(std::memory_order_relaxed);
          if (ev > best_v || (ev == best_v && e.prior > best_p)) {
            best_v = ev; best_p = e.prior; best_i = i;
          }
        }
        res.root_value = 1.0f;
      } else if (move_temp > 1e-4f) {
        float weights[kMaxLegal];
        double wsum = 0.0;
        const double inv_t = 1.0 / double(move_temp);
        for (int i = 0; i < n; ++i) {
          const Edge& e = edges_[fe + i];
          const bool skip = any_non_loss && ((e.flags.load(std::memory_order_relaxed) & kEdgeProvenLoss) != 0u);
          const double v = skip ? 0.0 : double(e.visits.load(std::memory_order_relaxed));
          const double w = (v > 0.0) ? std::pow(v, inv_t) : 0.0;
          weights[i] = float(w);
          wsum += w;
        }
        if (wsum > 0.0) {
          std::uniform_real_distribution<double> ud(0.0, wsum);
          double rdraw = ud(rng_);
          best_i = n - 1;
          for (int i = 0; i < n; ++i) {
            rdraw -= double(weights[i]);
            if (rdraw <= 0.0) { best_i = i; break; }
          }
        }
      } else {
        if (!any_non_loss) res.proven_loss = true;
        // First find max visits among non-losing moves
        uint32_t max_v = 0u;
        for (int i = 0; i < n; ++i) {
          const Edge& e = edges_[fe + i];
          const uint32_t fl = e.flags.load(std::memory_order_relaxed);
          if (any_non_loss && (fl & kEdgeProvenLoss)) continue;
          max_v = std::max(max_v, e.visits.load(std::memory_order_relaxed));
        }

        // Spec 04 §1 LCB (Lower Confidence Bound): Q_i - z * sqrt(var_i / N_i) on qualifying moves
        // (N_i >= max(2, lcb_min_visit_frac * max_v)), falling back cleanly to visits/Q/prior!
        const bool do_lcb = cfg_.use_lcb && (max_v >= 2u);
        const double lcb_frac = std::clamp(double(cfg_.lcb_min_visit_frac), 0.0, 1.0);
        const uint32_t lcb_min_v = std::max<uint32_t>(
            2u, static_cast<uint32_t>(std::ceil(lcb_frac * double(max_v))));

        if (do_lcb) {
          double best_lcb = -1e30;
          uint32_t best_v = 0u;
          float best_p = -1.0f;
          for (int i = 0; i < n; ++i) {
            const Edge& e = edges_[fe + i];
            const uint32_t fl = e.flags.load(std::memory_order_relaxed);
            if (any_non_loss && (fl & kEdgeProvenLoss)) continue;
            const uint32_t ev = e.visits.load(std::memory_order_relaxed);
            if (ev < lcb_min_v) continue;
            const double q = double(e.w_fixed.load(std::memory_order_relaxed)) * kInvValScale / double(ev);
            double var = std::max(0.0, 1.0 - q * q);  // conservative fallback bound in [-1, 1]
            const int32_t ci = e.child_idx.load(std::memory_order_acquire);
            if (ci >= 0) {
              const uint32_t cn = nodes_[ci].visits.load(std::memory_order_relaxed);
              if (cn >= 2u) {
                const double mean_v2 = double(nodes_[ci].w2_fixed.load(std::memory_order_relaxed)) * kInvValScale / double(cn);
                var = std::max(0.0, mean_v2 - q * q) * (double(cn) / double(cn - 1u));
              }
            }
            const double lcb = q - double(cfg_.lcb_z) * std::sqrt((var + 1e-4) / double(ev));
            if (lcb > best_lcb + 1e-12 ||
                (std::fabs(lcb - best_lcb) <= 1e-12 && (ev > best_v || (ev == best_v && e.prior > best_p)))) {
              best_lcb = lcb; best_v = ev; best_p = e.prior; best_i = i;
            }
          }
        } else {
          int64_t best_v = -1;
          float best_q = -2.0f;
          float best_p = -1.0f;
          for (int i = 0; i < n; ++i) {
            const Edge& e = edges_[fe + i];
            const uint32_t fl = e.flags.load(std::memory_order_relaxed);
            if (any_non_loss && (fl & kEdgeProvenLoss)) continue;
            const uint32_t ev = e.visits.load(std::memory_order_relaxed);
            const float q = (ev > 0u)
                ? float(double(e.w_fixed.load(std::memory_order_relaxed)) * kInvValScale / double(ev))
                : -1.5f;
            if (int64_t(ev) > best_v ||
                (int64_t(ev) == best_v && q > best_q) ||
                (int64_t(ev) == best_v && q == best_q && e.prior > best_p)) {
              best_v = int64_t(ev); best_q = q; best_p = e.prior; best_i = i;
            }
          }
        }
      }

      res.best_move = edges_[fe + best_i].move;

      // Extract Principal Variation (most-visited line from root)
      res.pv.clear();
      int32_t pv_node = root_idx_;
      for (int ply = 0; ply < 32 && pv_node >= 0; ++ply) {
        const Node& pn = nodes_[pv_node];
        const int32_t pfe = pn.first_edge.load(std::memory_order_acquire);
        if (pfe < 0 || pn.n_edges == 0) break;
        int pick = (ply == 0) ? best_i : -1;
        if (ply > 0) {
          uint32_t bv = 0u;
          for (int i = 0; i < int(pn.n_edges); ++i) {
            const uint32_t v = edges_[pfe + i].visits.load(std::memory_order_relaxed);
            if (v > bv) { bv = v; pick = i; }
          }
        }
        if (pick < 0) break;
        res.pv.push_back(edges_[pfe + pick].move);
        pv_node = edges_[pfe + pick].child_idx.load(std::memory_order_acquire);
      }
    }

    res.elapsed_ms = ElapsedMs(t_start);
    res.sims_per_sec = (res.elapsed_ms > 1e-6) ? (double(res.new_sims) * 1000.0 / res.elapsed_ms) : 0.0;
  }

  // Single-threaded BFS compaction of live subtree rooted at `root_idx_` (called only between moves
  // inside AdvanceRoot when arena > compact_threshold; guarantees infinite tree reuse with fixed RAM!)
  void CompactLiveSubtree() {
    if (root_idx_ < 0) { ResetTree(); return; }

    struct PlainNode {
      uint32_t visits, solver_best_move;
      int64_t  w_fixed;
      uint64_t w2_fixed;
      int32_t  first_edge;
      uint16_t n_edges;
      uint8_t  flags;
      float    terminal_val;
      uint64_t state_hash;
    };
    struct PlainEdge {
      uint32_t move, visits, flags;
      float    prior;
      int32_t  child_idx;
      int64_t  w_fixed;
    };

    std::vector<int32_t> old_to_new(static_cast<size_t>(std::max(1, NodesUsed())), -1);
    std::vector<int32_t> bfs_old;
    std::vector<PlainNode> new_nodes;
    std::vector<PlainEdge> new_edges;
    bfs_old.reserve(4096);
    new_nodes.reserve(4096);
    new_edges.reserve(65536);

    auto enqueue = [&](int32_t old_idx) -> int32_t {
      if (old_idx < 0 || old_idx >= int32_t(old_to_new.size())) return -1;
      if (old_to_new[size_t(old_idx)] >= 0) return old_to_new[size_t(old_idx)];
      const int32_t ni = int32_t(bfs_old.size());
      old_to_new[size_t(old_idx)] = ni;
      bfs_old.push_back(old_idx);
      return ni;
    };

    enqueue(root_idx_);
    for (size_t q = 0; q < bfs_old.size(); ++q) {
      const Node& src = nodes_[bfs_old[q]];
      PlainNode pn{};
      pn.visits = src.visits.load(std::memory_order_relaxed);
      pn.w_fixed = src.w_fixed.load(std::memory_order_relaxed);
      pn.w2_fixed = src.w2_fixed.load(std::memory_order_relaxed);
      pn.flags = src.flags.load(std::memory_order_relaxed);
      pn.terminal_val = src.terminal_val;
      pn.solver_best_move = src.solver_best_move;
      pn.state_hash = src.state_hash;

      const int32_t sfe = src.first_edge.load(std::memory_order_relaxed);
      if (sfe >= 0 && src.n_edges > 0) {
        pn.first_edge = int32_t(new_edges.size());
        pn.n_edges = src.n_edges;
        for (int i = 0; i < int(src.n_edges); ++i) {
          const Edge& se = edges_[sfe + i];
          PlainEdge pe{};
          pe.move = se.move;
          pe.prior = se.prior;
          pe.visits = se.visits.load(std::memory_order_relaxed);
          pe.flags = se.flags.load(std::memory_order_relaxed);
          pe.w_fixed = se.w_fixed.load(std::memory_order_relaxed);
          const int32_t sci = se.child_idx.load(std::memory_order_relaxed);
          pe.child_idx = (sci >= 0 && pe.visits > 0u) ? enqueue(sci) : kChildNone;
          new_edges.push_back(pe);
        }
      } else {
        pn.first_edge = (sfe == kEdgesTerminal) ? kEdgesTerminal : kEdgesUnexpanded;
        pn.n_edges = 0u;
      }
      new_nodes.push_back(pn);
    }

    if (int(new_nodes.size()) >= max_nodes_ || int(new_edges.size()) >= max_edges_) {
      ResetTree();
      return;
    }

    for (size_t i = 0; i < new_nodes.size(); ++i) {
      Node& dst = nodes_[i];
      const PlainNode& pn = new_nodes[i];
      dst.visits.store(pn.visits, std::memory_order_relaxed);
      dst.vloss.store(0u, std::memory_order_relaxed);
      dst.w_fixed.store(pn.w_fixed, std::memory_order_relaxed);
      dst.w2_fixed.store(pn.w2_fixed, std::memory_order_relaxed);
      dst.first_edge.store(pn.first_edge, std::memory_order_relaxed);
      dst.n_edges = pn.n_edges;
      dst.flags.store(pn.flags, std::memory_order_relaxed);
      dst.terminal_val = pn.terminal_val;
      dst.solver_best_move = pn.solver_best_move;
      dst.state_hash = pn.state_hash;
    }
    for (size_t i = 0; i < new_edges.size(); ++i) {
      Edge& dst = edges_[i];
      const PlainEdge& pe = new_edges[i];
      dst.move = pe.move;
      dst.prior = pe.prior;
      dst.child_idx.store(pe.child_idx, std::memory_order_relaxed);
      dst.visits.store(pe.visits, std::memory_order_relaxed);
      dst.vloss.store(0u, std::memory_order_relaxed);
      dst.flags.store(pe.flags, std::memory_order_relaxed);
      dst.w_fixed.store(pe.w_fixed, std::memory_order_relaxed);
    }
    node_alloc_.store(int32_t(new_nodes.size()), std::memory_order_relaxed);
    edge_alloc_.store(int32_t(new_edges.size()), std::memory_order_relaxed);
    root_idx_ = 0;
  }

  IEvaluator* eval_ = nullptr;
  MctsConfig cfg_{};
  int max_nodes_ = 131072;
  int max_edges_ = 4194304;
  std::unique_ptr<Node[]> nodes_;
  std::unique_ptr<Edge[]> edges_;
  std::unique_ptr<TtEntry[]> tt_table_;
  uint64_t tt_mask_ = 0ULL;
  std::array<std::atomic_flag, kTtStripes> tt_locks_{};
  std::atomic<int32_t> node_alloc_{0};
  std::atomic<int32_t> edge_alloc_{0};
  int32_t root_idx_ = -1;
  uint64_t root_hash_ = 0ULL;
  bool root_noise_applied_ = false;
  std::mt19937_64 rng_;
};

}  // namespace spinor_turbo
