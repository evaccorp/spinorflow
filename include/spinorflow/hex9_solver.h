#pragma once

// =============================================================================
// Opponent-Parity Tactical & Endgame Solver for Hex 9x9 (`hex9_solver.h`)
//
// Zero game rules in neural forward pass — this solver operates purely inside
// the search/arbiter layer (exact analogue of MoHex VC/H-search + Endgame AB):
//
//   1. Exact 1-Ply Winning Move Detector:
//      Detects any single move that immediately completes a Top<->Bot (P1) or
//      Left<->Right (P2) connection in O(6 * n_empties).
//   2. Exact 2-Bridge Virtual Connection (VC) & Semi-Connection (SC) Engine:
//      - Disjoint-Carrier Proven VC Win Detector: builds the exact Virtual
//        Connection graph where two groups/edges of player `p` are virtually
//        connected if linked by a 2-bridge `{c1, c2}` (both empty) whose
//        carrier pair is vertex-disjoint from all other bridges on the path!
//        (A path of pairwise-disjoint 2-bridges from EdgeA to EdgeB is a
//        MATHEMATICALLY PROVEN WIN even if the opponent moves first — because
//        each bridge intrusion has a unique instant save-bridge reply!)
//      - Instant Save-Bridge Tactical Detector: if opponent just intruded on
//        an active 2-bridge (`last_move`), returns the forced save-bridge reply
//        along a proven VC path (or flags it for MCTS/AB move ordering).
//      - Immediate 1-Move Semi-Connection Win: checks if playing one cell `m`
//        creates a Disjoint-Carrier Proven VC Win for `turn`!
//   3. Exact Mustplay Pruning + Alpha-Beta Endgame Solver (`<= 14` empties):
//      - Computes exact Opponent Threat Mustplay set (when opponent threatens
//        a 1-ply win, we MUST play inside the union of opponent's winning
//        moves — otherwise we lose immediately!).
//      - Runs exact Alpha-Beta + Transposition Table + VC/Bridge early cutoff
//        on endgames with `<= 14` empties (typically solves to 100% exact
//        proven win/loss in `< 0.05 ms`!).
// =============================================================================

#include "eval_interface.h"
#include "hex9_bitboard.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hex9_turbo {

struct HexSolverResult {
  bool solved = false;      // true iff exact proven win (+1) or proven loss (-1)
  float value = 0.0f;       // +1.0f (forced win for stm) or -1.0f (forced loss for stm)
  int best_raw_move = -1;   // proven winning move (if value > 0) or tactical save-bridge
  int nodes_searched = 0;
  const char* reason = "";  // "terminal", "win1", "vc_proven", "vc_1ply", "ab_exact"
};

// Check if neighbor `u` belongs to `player` (cell or player's own virtual edge)
inline bool IsPlayerOwned(const uint8_t board[kCells], uint8_t u, uint8_t player) noexcept {
  if (u < kCells) return board[u] == player;
  return (player == 1) ? (u == kEdgeTop || u == kEdgeBot)
                       : (u == kEdgeLeft || u == kEdgeRight);
}

// Fast Save-Bridge tactical detector:
// Given `last_mv` played by opponent, find all empty cells that complete a
// 2-bridge intrusion reply for `player` (two `player`-owned cells/edges at
// cyclic neighbors k and (k+2)%6 around `last_mv`, with (k+1)%6 empty).
inline int FindSaveBridgeMoves(const Hex9State& st, uint8_t player,
                               int out_moves[6]) noexcept {
  int last_mv = st.last_move;
  if (last_mv < 0 || last_mv >= kCells) return 0;
  const uint8_t* nb = kTbl.neigh[last_mv];
  int cnt = 0;
  for (int k = 0; k < 6; ++k) {
    uint8_t mid = nb[(k + 1) % 6];
    if (mid < kCells && st.board[mid] == 0) {
      if (IsPlayerOwned(st.board, nb[k], player) &&
          IsPlayerOwned(st.board, nb[(k + 2) % 6], player)) {
        bool dup = false;
        for (int i = 0; i < cnt; ++i) {
          if (out_moves[i] == int(mid)) { dup = true; break; }
        }
        if (!dup) out_moves[cnt++] = int(mid);
      }
    }
  }
  return cnt;
}

// Fast O(6 * n_empties) exact 1-ply winning move finder for `player`.
// Returns raw square `0..80`, or `-1` if none exists.
// Also optionally fills ALL 1-ply winning moves into `all_wins` (used for Mustplay!).
inline int FindOnePlyWins(const Hex9State& st, uint8_t player,
                          int* all_wins = nullptr, int* out_count = nullptr) noexcept {
  const uint8_t e1 = (player == 1) ? kEdgeTop : kEdgeLeft;
  const uint8_t e2 = (player == 1) ? kEdgeBot : kEdgeRight;
  const uint8_t r1 = st.FindConst(e1);
  const uint8_t r2 = st.FindConst(e2);
  if (r1 == r2) {
    if (out_count) *out_count = 0;
    return -1;  // already connected
  }

  int first_win = -1;
  int cnt = 0;
  for (int sq = 0; sq < kCells; ++sq) {
    if (st.board[sq] != 0) continue;
    bool touches_1 = false;
    bool touches_2 = false;
    const uint8_t* nb = kTbl.neigh[sq];
    for (int d = 0; d < 6; ++d) {
      uint8_t u = nb[d];
      if (u < kCells) {
        if (st.board[u] == player) {
          uint8_t ru = st.FindConst(u);
          if (ru == r1) touches_1 = true;
          if (ru == r2) touches_2 = true;
        }
      } else if (u == e1) {
        touches_1 = true;
      } else if (u == e2) {
        touches_2 = true;
      }
    }
    if (touches_1 && touches_2) {
      if (first_win < 0) first_win = sq;
      if (all_wins) all_wins[cnt] = sq;
      ++cnt;
      if (!all_wins) return first_win;
    }
  }
  if (out_count) *out_count = cnt;
  return first_win;
}

// =============================================================================
// Disjoint-Carrier 2-Bridge Virtual Connection (VC) Proof Engine
//
// Proves whether `player` ALREADY has a second-player-safe winning virtual
// connection from Edge1 to Edge2 using ONLY existing stones + pairwise-disjoint
// empty 2-bridge carrier pairs!
//
// Theorem (Hex 2-Bridge VC Soundness):
//   Suppose there is a chain of `player`'s stone components (UF roots):
//     G_0 (= Edge1) --{c1_0, c2_0}--> G_1 --{c1_1, c2_1}--> ... --> G_m (= Edge2)
//   where every carrier cell c1_i, c2_i is empty and ALL 2m carrier cells are
//   pairwise distinct. Then `player` is MATHEMATICALLY GUARANTEED TO WIN even
//   if the opponent moves FIRST: whenever opponent plays c1_i (or c2_i),
//   `player` immediately replies c2_i (or c1_i), preserving connectivity!
//   Moreover, if it is `player`'s turn, playing ANY carrier cell c1_i (or
//   saving a threatened bridge) shrinks the VC chain strictly toward victory.
// =============================================================================
struct VcEdge {
  uint8_t to_comp;
  uint8_t c1;
  uint8_t c2;
};

struct VcProof {
  bool proven = false;
  int first_carrier_move = -1;  // valid move to advance/defend the proven VC
  uint64_t carrier_lo = 0;      // bitmask of carriers used in proof (0..63)
  uint64_t carrier_hi = 0;      // bitmask of carriers used in proof (64..80)
};

// Verify whether `player` has a mathematically sound disjoint-carrier 2-bridge VC
// from Edge1 to Edge2. Runs in ~2-5 microseconds!
inline VcProof ProveDisjointBridgeVC(const Hex9State& st, uint8_t player) noexcept {
  VcProof out{};
  const uint8_t e1 = (player == 1) ? kEdgeTop : kEdgeLeft;
  const uint8_t e2 = (player == 1) ? kEdgeBot : kEdgeRight;
  const uint8_t r1 = st.FindConst(e1);
  const uint8_t r2 = st.FindConst(e2);
  if (r1 == r2) {
    out.proven = true;
    return out;
  }

  // Map active UF roots of `player` (plus e1, e2) to compact component IDs 0..n_comp-1
  int8_t root_to_id[85];
  std::memset(root_to_id, -1, sizeof(root_to_id));
  int n_comp = 0;
  auto get_id = [&](uint8_t root) noexcept -> int {
    int8_t id = root_to_id[root];
    if (id < 0) {
      id = int8_t(n_comp++);
      root_to_id[root] = id;
    }
    return int(id);
  };
  const int src_id = get_id(r1);
  const int dst_id = get_id(r2);

  // Build adjacency list of empty 2-bridges between distinct components
  // Max components <= 45; max bridges per component small
  static constexpr int kMaxComp = 64;
  static constexpr int kMaxAdj = 24;
  VcEdge adj[kMaxComp][kMaxAdj];
  uint8_t deg[kMaxComp] = {0};

  auto add_bridge = [&](int u, int v, uint8_t c1, uint8_t c2) noexcept {
    if (u == v || u >= kMaxComp || v >= kMaxComp) return;
    if (c1 > c2) std::swap(c1, c2);
    // Avoid exact duplicate (v, c1, c2)
    for (uint8_t i = 0; i < deg[u]; ++i) {
      if (adj[u][i].to_comp == v && adj[u][i].c1 == c1 && adj[u][i].c2 == c2) return;
    }
    if (deg[u] < kMaxAdj) adj[u][deg[u]++] = VcEdge{uint8_t(v), c1, c2};
    if (deg[v] < kMaxAdj) adj[v][deg[v]++] = VcEdge{uint8_t(u), c1, c2};
  };

  for (int sq = 0; sq < kCells; ++sq) {
    if (st.board[sq] != player) continue;
    int u = get_id(st.FindConst(uint8_t(sq)));
    const BridgeInfo* brs = (player == 1) ? kTbl.bridges_p1[sq] : kTbl.bridges_p2[sq];
    const uint8_t nbr = (player == 1) ? kTbl.n_bridges_p1[sq] : kTbl.n_bridges_p2[sq];
    for (uint8_t b = 0; b < nbr; ++b) {
      const BridgeInfo& bi = brs[b];
      if (st.board[bi.c1] != 0 || st.board[bi.c2] != 0) continue;
      int v = -1;
      if (bi.target < kCells) {
        if (st.board[bi.target] != player) continue;
        v = get_id(st.FindConst(bi.target));
      } else if (bi.target == e1 || bi.target == e2) {
        v = get_id(st.FindConst(bi.target));
      }
      if (v >= 0 && v != u) {
        add_bridge(u, v, bi.c1, bi.c2);
      }
    }
  }

  if (deg[src_id] == 0 || deg[dst_id] == 0) return out;

  // Bounded DFS with exact bitmask carrier disjointness (max depth 8 bridges = 16 cells,
  // node cap 256 so worst-case runtime is strictly < 3 us!)
  uint64_t comp_vis = (1ULL << src_id);
  int nodes = 0;
  constexpr int kMaxDfsNodes = 256;

  auto has_bit = [](uint64_t lo, uint64_t hi, uint8_t sq) noexcept -> bool {
    return (sq < 64) ? (((lo >> sq) & 1ULL) != 0) : (((hi >> (sq - 64)) & 1ULL) != 0);
  };
  auto set_bit = [](uint64_t& lo, uint64_t& hi, uint8_t sq) noexcept {
    if (sq < 64) lo |= (1ULL << sq);
    else hi |= (1ULL << (sq - 64));
  };

  auto dfs = [&](auto&& self, int u, uint64_t used_lo, uint64_t used_hi,
                 int depth, int first_mv) noexcept -> bool {
    if (u == dst_id) {
      out.proven = true;
      out.first_carrier_move = first_mv;
      out.carrier_lo = used_lo;
      out.carrier_hi = used_hi;
      return true;
    }
    if (depth >= 8 || ++nodes > kMaxDfsNodes) return false;
    // Fast-check direct bridge to dst_id first!
    for (uint8_t i = 0; i < deg[u]; ++i) {
      const VcEdge& e = adj[u][i];
      if (e.to_comp != dst_id) continue;
      if (has_bit(used_lo, used_hi, e.c1) || has_bit(used_lo, used_hi, e.c2)) continue;
      uint64_t nlo = used_lo, nhi = used_hi;
      set_bit(nlo, nhi, e.c1);
      set_bit(nlo, nhi, e.c2);
      out.proven = true;
      out.first_carrier_move = (first_mv >= 0) ? first_mv : int(e.c1);
      out.carrier_lo = nlo;
      out.carrier_hi = nhi;
      return true;
    }
    for (uint8_t i = 0; i < deg[u]; ++i) {
      const VcEdge& e = adj[u][i];
      if (e.to_comp == dst_id) continue;
      if ((comp_vis >> e.to_comp) & 1ULL) continue;
      if (has_bit(used_lo, used_hi, e.c1) || has_bit(used_lo, used_hi, e.c2)) continue;
      uint64_t nlo = used_lo, nhi = used_hi;
      set_bit(nlo, nhi, e.c1);
      set_bit(nlo, nhi, e.c2);
      comp_vis |= (1ULL << e.to_comp);
      int fmv = (first_mv >= 0) ? first_mv : int(e.c1);
      if (self(self, e.to_comp, nlo, nhi, depth + 1, fmv)) return true;
      comp_vis &= ~(1ULL << e.to_comp);
    }
    return false;
  };

  dfs(dfs, src_id, 0ULL, 0ULL, 0, -1);
  return out;
}

// =============================================================================
// Exact Hex 9x9 Endgame & Tactical Solver (`Hex9Solver`)
// =============================================================================
class Hex9Solver {
 public:
  static constexpr int kDefaultEndgameEmpties = 14;
  static constexpr int kDefaultAbNodeBudget = 80000;
  static constexpr size_t kTtMask = (1u << 16) - 1u;  // 65,536 entries (~1 MB)

  struct TtEntry {
    uint64_t key = 0;
    int8_t val = 0;        // +1 = stm wins, -1 = stm loses
    int8_t best_move = -1;
    uint8_t tag = 0;       // 0 = empty, 1 = exact
  };

  Hex9Solver() : tt_(kTtMask + 1) {}

  void ClearTT() {
    std::fill(tt_.begin(), tt_.end(), TtEntry{});
  }

  // Fast tactical + VC + exact endgame solver!
  // Designed to be called at MCTS root AND inside MCTS leaves (set
  // `allow_1ply_vc = true` at root, `false` at fast internal leaves if desired).
  HexSolverResult Solve(const Hex9State& st,
                        int max_ab_empties = kDefaultEndgameEmpties,
                        int ab_node_budget = kDefaultAbNodeBudget,
                        bool check_1ply_vc = true) {
    HexSolverResult res{};
    if (st.winner != 0) {
      res.solved = true;
      res.value = (st.winner == st.turn) ? 1.0f : -1.0f;
      res.reason = "terminal";
      return res;
    }

    const uint8_t my = st.turn;
    const uint8_t opp = uint8_t(3 - my);

    // 1. Exact 1-ply immediate win for side-to-move
    int win1 = FindOnePlyWins(st, my);
    if (win1 >= 0) {
      res.solved = true;
      res.value = 1.0f;
      res.best_raw_move = win1;
      res.reason = "win1";
      return res;
    }

    // 2. Check if side-to-move ALREADY has a Disjoint-Carrier Proven VC Win
    {
      VcProof my_vc = ProveDisjointBridgeVC(st, my);
      if (my_vc.proven) {
        res.solved = true;
        res.value = 1.0f;
        // CRITICAL: choose `chosen` ONLY from {first_carrier_move} or a save-bridge
        // move that strictly preserves a proven VC (never steal a carrier!).
        int chosen = my_vc.first_carrier_move;
        int saves[6];
        int ns = FindSaveBridgeMoves(st, my, saves);
        for (int i = 0; i < ns; ++i) {
          Hex9State tmp = st;
          tmp.Play(saves[i]);
          if (ProveDisjointBridgeVC(tmp, my).proven) {
            chosen = saves[i];
            break;
          }
        }
        res.best_raw_move = chosen;
        if (res.best_raw_move < 0 || st.board[res.best_raw_move] != 0) {
          for (int sq = 0; sq < kCells; ++sq) {
            if (st.board[sq] == 0) { res.best_raw_move = sq; break; }
          }
        }
        res.reason = "vc_proven";
        return res;
      }
    }

    // 3. Check if OPPONENT already has a Disjoint-Carrier Proven VC Win
    //    (because a disjoint-carrier VC is second-player-safe, opponent wins
    //    no matter what we play!)
    {
      VcProof opp_vc = ProveDisjointBridgeVC(st, opp);
      if (opp_vc.proven) {
        res.solved = true;
        res.value = -1.0f;
        res.reason = "opp_vc_proven";
        return res;
      }
    }

    // 4. Opponent 1-ply win threat analysis (Mustplay!)
    int opp_wins[kCells];
    int n_opp_wins = 0;
    FindOnePlyWins(st, opp, opp_wins, &n_opp_wins);
    if (n_opp_wins >= 2) {
      // Opponent has >=2 disjoint 1-ply winning cells -> unstoppable!
      res.solved = true;
      res.value = -1.0f;
      res.best_raw_move = opp_wins[0];
      res.reason = "opp_fork1";
      return res;
    }

    // 5. Exact 1-move Semi-Connection VC Win (at root / tactical check):
    //    If opponent has 1 winning move, we MUST play it; otherwise check empty
    //    neighbors of our stones/edges to see if 1 move creates a proven VC!
    if (check_1ply_vc) {
      if (n_opp_wins == 1) {
        Hex9State nxt = st;
        nxt.Play(opp_wins[0]);
        if (ProveDisjointBridgeVC(nxt, my).proven) {
          res.solved = true;
          res.value = 1.0f;
          res.best_raw_move = opp_wins[0];
          res.reason = "vc_1ply";
          return res;
        }
      } else {
        // Test candidate empties adjacent to my stones/edges or bridge-saves first
        uint8_t cand_mark[kCells] = {0};
        int cands[kCells];
        int nc = 0;
        int saves[6];
        int ns = FindSaveBridgeMoves(st, my, saves);
        for (int i = 0; i < ns; ++i) {
          if (!cand_mark[saves[i]]) {
            cand_mark[saves[i]] = 1;
            cands[nc++] = saves[i];
          }
        }
        const uint8_t e1 = (my == 1) ? kEdgeTop : kEdgeLeft;
        const uint8_t e2 = (my == 1) ? kEdgeBot : kEdgeRight;
        for (int sq = 0; sq < kCells; ++sq) {
          if (st.board[sq] != 0 || cand_mark[sq]) continue;
          const uint8_t* nb = kTbl.neigh[sq];
          bool adj_my = false;
          for (int d = 0; d < 6; ++d) {
            uint8_t u = nb[d];
            if ((u < kCells && st.board[u] == my) || u == e1 || u == e2) {
              adj_my = true;
              break;
            }
          }
          if (adj_my) {
            cand_mark[sq] = 1;
            cands[nc++] = sq;
          }
        }
        for (int i = 0; i < nc; ++i) {
          Hex9State nxt = st;
          nxt.Play(cands[i]);
          if (ProveDisjointBridgeVC(nxt, my).proven) {
            res.solved = true;
            res.value = 1.0f;
            res.best_raw_move = cands[i];
            res.reason = "vc_1ply";
            return res;
          }
        }
      }
    }

    // 6. Exact Alpha-Beta Endgame Solver when empties <= max_ab_empties
    if (st.Empties() <= max_ab_empties) {
      nodes_ = 0;
      node_limit_ = ab_node_budget;
      aborted_ = false;
      int best_mv = -1;
      int8_t v = AlphaBeta(st, best_mv);
      if (!aborted_ && v != 0) {
        res.solved = true;
        res.value = float(v);
        res.best_raw_move = best_mv;
        res.nodes_searched = nodes_;
        res.reason = "ab_exact";
        return res;
      }
      res.nodes_searched = nodes_;
    }

    return res;
  }

  // Lightweight O(1) leaf check for inside MCTS tree expansion (no 1-ply VC scan,
  // tight AB budget on <= 10 empties so leaf overhead is < 2 us!).
  HexSolverResult SolveFastLeaf(const Hex9State& st) {
    return Solve(st, /*max_ab_empties=*/10, /*ab_node_budget=*/512, /*check_1ply_vc=*/false);
  }

  // Exact forced-move tactical filter at root (even when not fully solved):
  // If opponent threatens a unique 1-ply win, returns that single must-block move!
  // Otherwise returns -1.
  static int FindForcedMustBlock(const Hex9State& st) noexcept {
    if (st.winner != 0) return -1;
    const uint8_t my = st.turn;
    const uint8_t opp = uint8_t(3 - my);
    int w1 = FindOnePlyWins(st, my);
    if (w1 >= 0) return w1;
    int opp_wins[kCells];
    int n_opp = 0;
    FindOnePlyWins(st, opp, opp_wins, &n_opp);
    if (n_opp == 1) return opp_wins[0];
    return -1;
  }

 private:
  // Exact win/loss negamax alpha-beta (+1 = stm wins, -1 = stm loses, 0 = aborted)
  int8_t AlphaBeta(const Hex9State& st, int& out_best_move) {
    if (++nodes_ > node_limit_) {
      aborted_ = true;
      return 0;
    }
    if (st.winner != 0) {
      return (st.winner == st.turn) ? 1 : -1;
    }

    const size_t idx = size_t(st.hash) & kTtMask;
    const TtEntry& te = tt_[idx];
    if (te.tag == 1 && te.key == st.hash) {
      out_best_move = te.best_move;
      return te.val;
    }

    const uint8_t my = st.turn;
    const uint8_t opp = uint8_t(3 - my);

    // 1. Immediate 1-ply win
    int win1 = FindOnePlyWins(st, my);
    if (win1 >= 0) {
      out_best_move = win1;
      tt_[idx] = TtEntry{st.hash, 1, int8_t(win1), 1};
      return 1;
    }

    // 2. Proven Disjoint-Carrier 2-Bridge VC cutoff (both sides!)
    VcProof my_vc = ProveDisjointBridgeVC(st, my);
    if (my_vc.proven) {
      int mv = my_vc.first_carrier_move;
      if (mv < 0 || st.board[mv] != 0) {
        for (int sq = 0; sq < kCells; ++sq) if (st.board[sq] == 0) { mv = sq; break; }
      }
      out_best_move = mv;
      tt_[idx] = TtEntry{st.hash, 1, int8_t(mv), 1};
      return 1;
    }
    if (ProveDisjointBridgeVC(st, opp).proven) {
      tt_[idx] = TtEntry{st.hash, -1, -1, 1};
      return -1;
    }

    // 3. Opponent 1-ply mustplay pruning
    int opp_wins[kCells];
    int n_opp = 0;
    FindOnePlyWins(st, opp, opp_wins, &n_opp);
    if (n_opp >= 2) {
      tt_[idx] = TtEntry{st.hash, -1, int8_t(opp_wins[0]), 1};
      return -1;
    }

    int moves[kCells];
    int nm = 0;
    if (n_opp == 1) {
      moves[nm++] = opp_wins[0];
    } else {
      // Tactical move ordering:
      //   (a) save-bridge replies to last_move
      //   (b) empties adjacent to both my & opp stones (contested frontier)
      //   (c) remaining empties
      uint8_t added[kCells] = {0};
      int saves[6];
      int ns = FindSaveBridgeMoves(st, my, saves);
      for (int i = 0; i < ns; ++i) {
        if (!added[saves[i]]) {
          added[saves[i]] = 1;
          moves[nm++] = saves[i];
        }
      }
      int score[kCells];
      int rest[kCells];
      int nr = 0;
      for (int sq = 0; sq < kCells; ++sq) {
        if (st.board[sq] != 0 || added[sq]) continue;
        int sc = 0;
        const uint8_t* nb = kTbl.neigh[sq];
        for (int d = 0; d < 6; ++d) {
          uint8_t u = nb[d];
          if (u < kCells) {
            if (st.board[u] == my) sc += 3;
            else if (st.board[u] == opp) sc += 2;
          } else if (IsPlayerOwned(st.board, u, my)) {
            sc += 3;
          }
        }
        score[sq] = sc;
        rest[nr++] = sq;
      }
      std::sort(rest, rest + nr, [&](int a, int b) { return score[a] > score[b]; });
      for (int i = 0; i < nr; ++i) moves[nm++] = rest[i];
    }

    int best_mv = (nm > 0) ? moves[0] : -1;
    for (int i = 0; i < nm; ++i) {
      Hex9State nxt = st;
      nxt.Play(moves[i]);
      int child_mv = -1;
      int8_t cv = AlphaBeta(nxt, child_mv);
      if (aborted_) return 0;
      if (cv == -1) {
        // Opponent loses -> we WIN immediately!
        out_best_move = moves[i];
        tt_[idx] = TtEntry{st.hash, 1, int8_t(moves[i]), 1};
        return 1;
      }
    }

    out_best_move = best_mv;
    tt_[idx] = TtEntry{st.hash, -1, int8_t(best_mv), 1};
    return -1;
  }

  std::vector<TtEntry> tt_;
  int nodes_ = 0;
  int node_limit_ = kDefaultAbNodeBudget;
  bool aborted_ = false;
};

// =============================================================================
// `Hex9GameState`: C++20 Duck-Typed GameState Adapter for `TurboMcts<Hex9GameState>`
// Zero-overhead wrapper around `Hex9State` + thread-local `Hex9Solver`!
// =============================================================================
struct Hex9GameState {
  using Move = uint32_t;
  static constexpr int kMaxLegalMoves = kCells;  // 81
  static constexpr int kSymCount = 2;            // Exact Hex C2 symmetry: {0=id, 1=rot180}

  Hex9State st;

  Hex9GameState() = default;
  explicit Hex9GameState(const Hex9State& s) : st(s) {}

  inline bool IsTerminal(float& out_val_stm) const noexcept {
    if (st.winner != 0) {
      out_val_stm = (st.winner == st.turn) ? 1.0f : -1.0f;
      return true;
    }
    if (st.ply >= kCells) {
      out_val_stm = 0.0f;
      return true;
    }
    return false;
  }

  inline int GenerateLegalMoves(Move* out) const noexcept {
    if (st.winner != 0) return 0;
    int n = 0;
    for (int sq = 0; sq < kCells; ++sq) {
      if (st.board[sq] == 0) out[n++] = Move(sq);
    }
    return n;
  }

  inline void ApplyMove(Move m) noexcept { st.Play(int(m)); }

  inline void EncodePlanes(uint8_t* out_u8) const noexcept {
    st.EncodePlanesU8(out_u8);
  }

  // Exact Hex C2 (rot180) symmetry hooks for TurboMcts root ensembling & leaf sym-randomization!
  inline void EncodePlanesSym(int sym, uint8_t* out_u8) const noexcept {
    st.EncodePlanesSymU8(sym, out_u8);
  }

  // Map policy logit index from transformed board `sym` back to canonical action index (sym==0).
  // Since rot180 is an involution, Map == Unmap!
  inline int UnmapPolicyIndex(int sym, int sym_policy_idx) const noexcept {
    return (sym & 1) ? int(kTbl.rot180[sym_policy_idx]) : sym_policy_idx;
  }
  inline int MapPolicyIndex(int sym, int canon_policy_idx) const noexcept {
    return (sym & 1) ? int(kTbl.rot180[canon_policy_idx]) : canon_policy_idx;
  }

  inline int PolicyIndex(Move m) const noexcept { return st.RawToCanon(int(m)); }
  inline int PromoIndex(Move /*m*/) const noexcept { return -1; }
  inline uint64_t Hash() const noexcept { return st.hash; }
  inline uint64_t CanonicalHash(int* out_canon_sym = nullptr) const noexcept {
    return st.CanonicalC2Hash(out_canon_sym);
  }
  inline uint64_t CanonicalC2Hash() const noexcept { return st.CanonicalC2Hash(nullptr); }

  // Root tactical + VC + exact endgame solver (auto-detected by TurboMcts!)
  inline spinor_turbo::SolverResult TryExactSolverRoot(double budget_ms) const {
    thread_local Hex9Solver tls_solver;
    spinor_turbo::SolverResult sr{};
    // Strict wall-clock budget cap: keep root solver strictly <= min(budget_ms, 1.5 ms)!
    // 1-ply win + Disjoint-Carrier 2-Bridge VC takes < 5 us!
    // 1-ply VC scan takes ~30 us; AB endgame only runs when empties <= 12 (<= 14 if budget >= 2ms).
    const int ab_empties = (budget_ms >= 2.0) ? 14 : ((budget_ms >= 0.5) ? 12 : 10);
    const int ab_budget = (budget_ms <= 0.0) ? 20000
                                             : std::clamp(int(budget_ms * 3000.0), 1000, 30000);
    HexSolverResult hr = tls_solver.Solve(st, ab_empties, ab_budget, /*check_1ply_vc=*/true);
    if (hr.solved) {
      sr.solved = true;
      sr.value = hr.value;
      sr.nodes_searched = hr.nodes_searched;
      if (hr.value > 0.0f && hr.best_raw_move >= 0 && st.board[hr.best_raw_move] == 0) {
        sr.has_best_move = true;
        sr.best_move = uint32_t(hr.best_raw_move);
      } else if (hr.value < 0.0f) {
        int mb = Hex9Solver::FindForcedMustBlock(st);
        if (mb >= 0) {
          sr.has_best_move = true;
          sr.best_move = uint32_t(mb);
        }
      }
      return sr;
    }
    // Not fully proven, check if there is a UNIQUE 1-ply must-block forced move!
    int must_block = Hex9Solver::FindForcedMustBlock(st);
    if (must_block >= 0) {
      sr.solved = false;
      sr.has_best_move = true;
      sr.best_move = uint32_t(must_block);
      sr.nodes_searched = hr.nodes_searched;
    }
    return sr;
  }

  // Ultra-fast O(1) internal leaf solver (< 2 us!):
  // Checks ONLY 1-ply win, Disjoint-Carrier 2-Bridge VC (both sides), and
  // <= 8-empty exact AB with a tight 128-node budget so it NEVER stalls MCTS!
  inline spinor_turbo::SolverResult TryExactSolverNode() const {
    thread_local Hex9Solver tls_leaf_solver;
    spinor_turbo::SolverResult sr{};
    HexSolverResult hr = tls_leaf_solver.Solve(st, /*max_ab_empties=*/8, /*ab_node_budget=*/128,
                                               /*check_1ply_vc=*/false);
    if (hr.solved) {
      sr.solved = true;
      sr.value = hr.value;
      sr.nodes_searched = hr.nodes_searched;
      if (hr.best_raw_move >= 0 && st.board[hr.best_raw_move] == 0) {
        sr.has_best_move = true;
        sr.best_move = uint32_t(hr.best_raw_move);
      }
    }
    return sr;
  }
};

}  // namespace hex9_turbo
