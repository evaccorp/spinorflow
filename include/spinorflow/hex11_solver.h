#pragma once

// =============================================================================
// Opponent-Parity Tactical & Endgame Solver for Hex 11x11 (`hex11_solver.h`)
//
// Zero game rules in neural forward pass — this solver operates purely inside
// the search/arbiter layer (exact analogue of MoHex VC/H-search + Endgame AB):
//
//   1. Exact 1-Ply Winning Move Detector:
//      Iterates ONLY empty cells via `Bitboard121::PopLsb()` to detect any
//      single move that immediately completes a Top<->Bot (P1) or
//      Left<->Right (P2) connection.
//   2. Exact 2-Bridge Virtual Connection (VC) & Semi-Connection (SC) Engine:
//      - Disjoint-Carrier Proven VC Win Detector: builds the exact Virtual
//        Connection graph over `player`'s UF components (provably <= 43 <= 64
//        components on 11x11 via 3-coloring of the triangular lattice!) and
//        searches for a pairwise-carrier-disjoint path of empty 2-bridges from
//        Edge1 to Edge2 using `Bitboard121` (`uint64_t[2]`) carrier masks!
//      - Instant Save-Bridge Tactical Detector: returns forced save-bridge
//        replies around `last_move`, verified to preserve proven VCs so a
//        carrier of the winning proof is never stolen.
//      - Immediate 1-Move Semi-Connection Win: checks if playing one cell `m`
//        creates a Disjoint-Carrier Proven VC Win for `turn`.
//   3. Exact Mustplay Pruning + Alpha-Beta Endgame Solver (`<= 14` empties):
//      - Computes exact Opponent Threat Mustplay set (2+ opponent 1-ply wins
//        = instant proven loss; 1 threat = forced single block!).
//      - Runs exact Alpha-Beta + 64K-entry Transposition Table + VC/Bridge
//        early cutoff on endgames with `<= 14` empties.
//   4. `Hex11GameState`: Drop-in C++20 Duck-Typed adapter for
//      `spinor_turbo::TurboMcts<Hex11GameState>` with C2 symmetry ensembling,
//      C2 CanonicalHash NN-TT, and root/node exact solver hooks.
// =============================================================================

#include "eval_interface.h"
#include "hex11_bitboard.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace hex11_turbo {

struct Hex11SolverResult {
  bool solved = false;      // true iff exact proven win (+1) or proven loss (-1)
  float value = 0.0f;       // +1.0f (forced win for stm) or -1.0f (forced loss for stm)
  int best_raw_move = -1;   // proven winning move (if value > 0) or tactical save-bridge
  int nodes_searched = 0;
  const char* reason = "";  // "terminal", "win1", "vc_proven", "opp_vc_proven", "opp_fork1", "vc_1ply", "ab_exact"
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
inline int FindSaveBridgeMoves(const Hex11State& st, uint8_t player,
                               int out_moves[6]) noexcept {
  const int last_mv = int(st.last_move);
  if (last_mv < 0 || last_mv >= kCells) return 0;
  const uint8_t* nb = kTbl.neigh[last_mv];
  int cnt = 0;
  for (int k = 0; k < 6; ++k) {
    const uint8_t mid = nb[(k + 1) % 6];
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
// Returns raw square `0..120`, or `-1` if none exists.
// Optionally fills ALL 1-ply winning moves into `all_wins` (used for Mustplay).
inline int FindOnePlyWins(const Hex11State& st, uint8_t player,
                          int* all_wins = nullptr, int* out_count = nullptr) noexcept {
  const uint8_t e1 = (player == 1) ? kEdgeTop : kEdgeLeft;
  const uint8_t e2 = (player == 1) ? kEdgeBot : kEdgeRight;
  const uint8_t r1 = st.FindConst(e1);
  const uint8_t r2 = st.FindConst(e2);
  if (r1 == r2) {
    if (out_count) *out_count = 0;
    return -1;
  }

  Bitboard121 emp = st.EmptyBitboard();
  int first_win = -1;
  int cnt = 0;
  while (emp.Any()) {
    const int sq = emp.PopLsb();
    bool touches_1 = false;
    bool touches_2 = false;
    const uint8_t* nb = kTbl.neigh[sq];
    for (int d = 0; d < 6; ++d) {
      const uint8_t u = nb[d];
      if (u < kCells) {
        if (st.board[u] == player) {
          const uint8_t ru = st.FindConst(u);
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
// Disjoint-Carrier 2-Bridge Virtual Connection (VC) Proof Engine (11x11)
//
// Soundness Theorem:
//   If `player`'s stone/edge components admit a path
//     Edge1 = G_0 --{c1_0, c2_0}--> G_1 --...--{c1_{m-1}, c2_{m-1}}--> G_m = Edge2
//   whose 2m carrier cells are all empty and pairwise disjoint, then `player`
//   is MATHEMATICALLY GUARANTEED TO WIN even moving SECOND (every opponent
//   intrusion on c1_i has the unique instant save-bridge reply c2_i).
//   On 11x11 Hex, the triangular lattice is 3-colorable -> max independent set
//   is 41 stones, so total components <= 41 + 2 = 43 < 64 (`uint64_t comp_vis`).
// =============================================================================
struct VcEdge {
  uint8_t to_comp;
  uint8_t c1;
  uint8_t c2;
};

struct VcProof {
  bool proven = false;
  int first_carrier_move = -1;  // valid move to advance/defend the proven VC
  Bitboard121 carrier_bb{};     // exact 121-bit mask of carriers used in proof
};

inline VcProof ProveDisjointBridgeVC(const Hex11State& st, uint8_t player) noexcept {
  VcProof out{};
  const uint8_t e1 = (player == 1) ? kEdgeTop : kEdgeLeft;
  const uint8_t e2 = (player == 1) ? kEdgeBot : kEdgeRight;
  const uint8_t r1 = st.FindConst(e1);
  const uint8_t r2 = st.FindConst(e2);
  if (r1 == r2) {
    out.proven = true;
    return out;
  }

  int8_t root_to_id[125];
  std::memset(root_to_id, -1, sizeof(root_to_id));
  int n_comp = 0;
  static constexpr int kMaxComp = 64;  // Tight mathematically: max 43 components on 11x11!
  auto get_id = [&](uint8_t root) noexcept -> int {
    int8_t id = root_to_id[root];
    if (id < 0) {
      if (n_comp >= kMaxComp) return -1;
      id = int8_t(n_comp++);
      root_to_id[root] = id;
    }
    return int(id);
  };
  const int src_id = get_id(r1);
  const int dst_id = get_id(r2);

  static constexpr int kMaxAdj = 28;
  VcEdge adj[kMaxComp][kMaxAdj];
  uint8_t deg[kMaxComp] = {0};

  auto add_bridge = [&](int u, int v, uint8_t c1, uint8_t c2) noexcept {
    if (u < 0 || v < 0 || u == v || u >= kMaxComp || v >= kMaxComp) return;
    if (c1 > c2) std::swap(c1, c2);
    for (uint8_t i = 0; i < deg[u]; ++i) {
      if (adj[u][i].to_comp == v && adj[u][i].c1 == c1 && adj[u][i].c2 == c2) return;
    }
    if (deg[u] < kMaxAdj) adj[u][deg[u]++] = VcEdge{uint8_t(v), c1, c2};
    if (deg[v] < kMaxAdj) adj[v][deg[v]++] = VcEdge{uint8_t(u), c1, c2};
  };

  Bitboard121 stones = st.PlayerBitboard(player);
  while (stones.Any()) {
    const int sq = stones.PopLsb();
    const int u = get_id(st.FindConst(uint8_t(sq)));
    if (u < 0) continue;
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

  // Bounded DFS with exact 121-bit carrier disjointness:
  // max depth 10 bridges (= 20 carrier cells, covers full zigzag 11x11 bridge chains!),
  // node cap 384 so worst-case runtime stays < 4 us.
  uint64_t comp_vis = (1ULL << src_id);
  int nodes = 0;
  constexpr int kMaxVcDepth = 10;
  constexpr int kMaxDfsNodes = 384;

  auto dfs = [&](auto&& self, int u, Bitboard121 used, int depth, int first_mv) noexcept -> bool {
    if (u == dst_id) {
      out.proven = true;
      out.first_carrier_move = first_mv;
      out.carrier_bb = used;
      return true;
    }
    if (depth >= kMaxVcDepth || ++nodes > kMaxDfsNodes) return false;
    // Fast-check direct bridge to dst_id first!
    for (uint8_t i = 0; i < deg[u]; ++i) {
      const VcEdge& e = adj[u][i];
      if (e.to_comp != dst_id) continue;
      if (used.Test(int(e.c1)) || used.Test(int(e.c2))) continue;
      Bitboard121 nxt_used = used;
      nxt_used.Set(int(e.c1));
      nxt_used.Set(int(e.c2));
      out.proven = true;
      out.first_carrier_move = (first_mv >= 0) ? first_mv : int(e.c1);
      out.carrier_bb = nxt_used;
      return true;
    }
    for (uint8_t i = 0; i < deg[u]; ++i) {
      const VcEdge& e = adj[u][i];
      if (e.to_comp == dst_id) continue;
      if ((comp_vis >> e.to_comp) & 1ULL) continue;
      if (used.Test(int(e.c1)) || used.Test(int(e.c2))) continue;
      Bitboard121 nxt_used = used;
      nxt_used.Set(int(e.c1));
      nxt_used.Set(int(e.c2));
      comp_vis |= (1ULL << e.to_comp);
      const int fmv = (first_mv >= 0) ? first_mv : int(e.c1);
      if (self(self, e.to_comp, nxt_used, depth + 1, fmv)) return true;
      comp_vis &= ~(1ULL << e.to_comp);
    }
    return false;
  };

  dfs(dfs, src_id, Bitboard121{}, 0, -1);
  return out;
}

// =============================================================================
// Exact Hex 11x11 Endgame & Tactical Solver (`Hex11Solver`)
// =============================================================================
class Hex11Solver {
 public:
  static constexpr int kDefaultEndgameEmpties = 14;
  static constexpr int kDefaultAbNodeBudget = 80000;
  static constexpr size_t kTtMask = (1u << 16) - 1u;  // 65,536 entries (~1 MB)

  struct TtEntry {
    uint64_t key = 0;
    int8_t val = 0;        // +1 = stm wins, -1 = stm loses
    int8_t best_move = -1; // fits 0..120 safely in signed int8_t (<= 127)
    uint8_t tag = 0;       // 0 = empty, 1 = exact
  };

  Hex11Solver() : tt_(kTtMask + 1) {}

  void ClearTT() {
    std::fill(tt_.begin(), tt_.end(), TtEntry{});
  }

  Hex11SolverResult Solve(const Hex11State& st,
                          int max_ab_empties = kDefaultEndgameEmpties,
                          int ab_node_budget = kDefaultAbNodeBudget,
                          bool check_1ply_vc = true) {
    Hex11SolverResult res{};
    if (st.winner != 0) {
      res.solved = true;
      res.value = (st.winner == st.turn) ? 1.0f : -1.0f;
      res.reason = "terminal";
      return res;
    }

    const uint8_t my = st.turn;
    const uint8_t opp = uint8_t(3 - my);

    // 1. Exact 1-ply immediate win for side-to-move
    const int win1 = FindOnePlyWins(st, my);
    if (win1 >= 0) {
      res.solved = true;
      res.value = 1.0f;
      res.best_raw_move = win1;
      res.reason = "win1";
      return res;
    }

    // 2. Side-to-move ALREADY has a Disjoint-Carrier Proven VC Win
    {
      VcProof my_vc = ProveDisjointBridgeVC(st, my);
      if (my_vc.proven) {
        res.solved = true;
        res.value = 1.0f;
        // CRITICAL: pick `chosen` ONLY from {first_carrier_move} or a save-bridge
        // reply that strictly preserves a proven VC (never steal a carrier!).
        int chosen = my_vc.first_carrier_move;
        int saves[6];
        const int ns = FindSaveBridgeMoves(st, my, saves);
        for (int i = 0; i < ns; ++i) {
          Hex11State tmp = st;
          tmp.Play(saves[i]);
          if (ProveDisjointBridgeVC(tmp, my).proven) {
            chosen = saves[i];
            break;
          }
        }
        res.best_raw_move = chosen;
        if (res.best_raw_move < 0 || st.board[res.best_raw_move] != 0) {
          Bitboard121 emp = st.EmptyBitboard();
          res.best_raw_move = emp.PopLsb();
        }
        res.reason = "vc_proven";
        return res;
      }
    }

    // 3. Opponent already has a second-player-safe Disjoint-Carrier Proven VC Win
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
      res.solved = true;
      res.value = -1.0f;
      res.best_raw_move = opp_wins[0];
      res.reason = "opp_fork1";
      return res;
    }

    // 5. Exact 1-move Semi-Connection VC Win (at root / tactical check)
    if (check_1ply_vc) {
      if (n_opp_wins == 1) {
        Hex11State nxt = st;
        nxt.Play(opp_wins[0]);
        if (ProveDisjointBridgeVC(nxt, my).proven) {
          res.solved = true;
          res.value = 1.0f;
          res.best_raw_move = opp_wins[0];
          res.reason = "vc_1ply";
          return res;
        }
      } else {
        Bitboard121 cand_bb{};
        int cands[kCells];
        int nc = 0;
        int saves[6];
        const int ns = FindSaveBridgeMoves(st, my, saves);
        for (int i = 0; i < ns; ++i) {
          if (!cand_bb.Test(saves[i])) {
            cand_bb.Set(saves[i]);
            cands[nc++] = saves[i];
          }
        }
        // Bitboard expansion: empty cells 1-hop adjacent OR at an empty-carrier
        // 2-bridge jump from `my` stones / target edges (catches bridge-gap SC wins!).
        Bitboard121 adj_mask = (my == 1) ? (kTbl.edge_top_bb | kTbl.edge_bot_bb)
                                         : (kTbl.edge_left_bb | kTbl.edge_right_bb);
        Bitboard121 my_stones = st.PlayerBitboard(my);
        while (my_stones.Any()) {
          const int s = my_stones.PopLsb();
          adj_mask = adj_mask | kTbl.neigh_bb[s];
          const BridgeInfo* brs = (my == 1) ? kTbl.bridges_p1[s] : kTbl.bridges_p2[s];
          const uint8_t nbr = (my == 1) ? kTbl.n_bridges_p1[s] : kTbl.n_bridges_p2[s];
          for (uint8_t b = 0; b < nbr; ++b) {
            const BridgeInfo& bi = brs[b];
            if (bi.target < kCells && st.board[bi.target] == 0 &&
                st.board[bi.c1] == 0 && st.board[bi.c2] == 0) {
              adj_mask.Set(int(bi.target));
            }
          }
        }
        Bitboard121 rem = (adj_mask & st.EmptyBitboard()).AndNot(cand_bb);
        while (rem.Any()) {
          cands[nc++] = rem.PopLsb();
        }
        for (int i = 0; i < nc; ++i) {
          Hex11State nxt = st;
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
      const int8_t v = AlphaBeta(st, best_mv);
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

  Hex11SolverResult SolveFastLeaf(const Hex11State& st) {
    return Solve(st, /*max_ab_empties=*/10, /*ab_node_budget=*/512, /*check_1ply_vc=*/false);
  }

  // Exact forced-move tactical filter at root (returns single must-block or immediate win, else -1).
  static int FindForcedMustBlock(const Hex11State& st) noexcept {
    if (st.winner != 0) return -1;
    const uint8_t my = st.turn;
    const uint8_t opp = uint8_t(3 - my);
    const int w1 = FindOnePlyWins(st, my);
    if (w1 >= 0) return w1;
    int opp_wins[kCells];
    int n_opp = 0;
    FindOnePlyWins(st, opp, opp_wins, &n_opp);
    if (n_opp == 1) return opp_wins[0];
    return -1;
  }

 private:
  int8_t AlphaBeta(const Hex11State& st, int& out_best_move) {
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
      out_best_move = int(te.best_move);
      return te.val;
    }

    const uint8_t my = st.turn;
    const uint8_t opp = uint8_t(3 - my);

    // 1. Immediate 1-ply win
    const int win1 = FindOnePlyWins(st, my);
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
        Bitboard121 emp = st.EmptyBitboard();
        mv = emp.PopLsb();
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
      Bitboard121 added{};
      int saves[6];
      const int ns = FindSaveBridgeMoves(st, my, saves);
      for (int i = 0; i < ns; ++i) {
        if (!added.Test(saves[i])) {
          added.Set(saves[i]);
          moves[nm++] = saves[i];
        }
      }
      int score[kCells];
      int rest[kCells];
      int nr = 0;
      Bitboard121 rem = st.EmptyBitboard().AndNot(added);
      while (rem.Any()) {
        const int sq = rem.PopLsb();
        int sc = 0;
        const uint8_t* nb = kTbl.neigh[sq];
        for (int d = 0; d < 6; ++d) {
          const uint8_t u = nb[d];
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

    const int best_mv = (nm > 0) ? moves[0] : -1;
    for (int i = 0; i < nm; ++i) {
      Hex11State nxt = st;
      nxt.Play(moves[i]);
      int child_mv = -1;
      const int8_t cv = AlphaBeta(nxt, child_mv);
      if (aborted_) return 0;
      if (cv == -1) {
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
// `Hex11GameState`: C++20 Duck-Typed GameState Adapter for `TurboMcts<Hex11GameState>`
// =============================================================================
struct Hex11GameState {
  using Move = uint32_t;
  static constexpr int kMaxLegalMoves = kCells;  // 121
  static constexpr int kSymCount = 2;            // Exact Hex C2 symmetry: {0=id, 1=rot180}

  Hex11State st;

  Hex11GameState() = default;
  explicit Hex11GameState(const Hex11State& s) : st(s) {}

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
    Bitboard121 emp = st.EmptyBitboard();
    int n = 0;
    while (emp.Any()) {
      out[n++] = Move(emp.PopLsb());
    }
    return n;
  }

  inline void ApplyMove(Move m) noexcept { st.Play(int(m)); }

  inline void EncodePlanes(uint8_t* out_u8) const noexcept {
    st.EncodePlanesU8(out_u8);
  }

  inline void EncodePlanesSym(int sym, uint8_t* out_u8) const noexcept {
    st.EncodePlanesSymU8(sym, out_u8);
  }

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

  inline spinor_turbo::SolverResult TryExactSolverRoot(double budget_ms) const {
    thread_local Hex11Solver tls_solver;
    spinor_turbo::SolverResult sr{};
    const int ab_empties = (budget_ms >= 2.0) ? 14 : ((budget_ms >= 0.5) ? 12 : 10);
    const int ab_budget = (budget_ms <= 0.0) ? 20000
                                             : std::clamp(int(budget_ms * 3000.0), 1000, 30000);
    Hex11SolverResult hr = tls_solver.Solve(st, ab_empties, ab_budget, /*check_1ply_vc=*/true);
    if (hr.solved) {
      sr.solved = true;
      sr.value = hr.value;
      sr.nodes_searched = hr.nodes_searched;
      if (hr.value > 0.0f && hr.best_raw_move >= 0 && st.board[hr.best_raw_move] == 0) {
        sr.has_best_move = true;
        sr.best_move = uint32_t(hr.best_raw_move);
      } else if (hr.value < 0.0f) {
        const int mb = Hex11Solver::FindForcedMustBlock(st);
        if (mb >= 0) {
          sr.has_best_move = true;
          sr.best_move = uint32_t(mb);
        }
      }
      return sr;
    }
    const int must_block = Hex11Solver::FindForcedMustBlock(st);
    if (must_block >= 0) {
      sr.solved = false;
      sr.has_best_move = true;
      sr.best_move = uint32_t(must_block);
      sr.nodes_searched = hr.nodes_searched;
    }
    return sr;
  }

  inline spinor_turbo::SolverResult TryExactSolverNode() const {
    thread_local Hex11Solver tls_leaf_solver;
    spinor_turbo::SolverResult sr{};
    Hex11SolverResult hr = tls_leaf_solver.Solve(st, /*max_ab_empties=*/8, /*ab_node_budget=*/128,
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

}  // namespace hex11_turbo
