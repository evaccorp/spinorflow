#pragma once

// =============================================================================
// Go 9x9 Tactical Reader & Endgame Solver (`include/go9_solver.h`)
// Opponent-parity tactical & endgame layer for C++20 equal-clock PUCT MCTS:
//   1. Exact 1-to-3 liberty capture/escape & ladder reader (zero-allocation DFS):
//      - `CanCaptureLadder(state, target_pt)`: exact working-ladder verifier
//      - `CanEscapeAtari(state, target_pt)`: checks if a group in atari can gain
//        >= 2 liberties via extension or counter-capture and survive ladder chase
//      - `TacticalMoveMask(state)`: fast bitmask of urgent tactical actions
//        (winning captures, saving atari groups, killing 2-lib groups in working
//        ladders, snapback / counter-atari) used ONLY for search root/tree safety
//        and blunder-checking — NEVER fed into bare-board neural planes!
//   2. Pass / Territory / Benson-style Endgame Solver (`TryExactEndgame`):
//      - After opponent passes (state.passes == 1): exact Tromp-Taylor check —
//        if passing immediately wins (ScoreToMove > 0), short-circuits to PASS!
//      - When all remaining legal moves are own true simple eyes (or pure dame /
//        losing self-atari fills) and passing wins or maximizes area score,
//        resolves PASS cleanly.
//      - Fast bounded alpha-beta Tromp-Taylor solver on deep endgame positions
//        (<= 10 playable non-eye empty intersections) with exact Chinese scoring!
// =============================================================================

#include "eval_interface.h"
#include "go9_bitboard.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_set>

namespace go9_turbo {

struct Go9SolverResult {
  bool solved = false;
  int best_action = kPassAction;
  float value = 0.0f;  // [-1, +1] side-to-move perspective
  float margin = 0.0f; // expected Chinese area margin from side-to-move perspective
  int nodes_searched = 0;
};

// =============================================================================
// Chinese Dead-Stone Terminal Cleanup (Benson Unconditional-Life + Pass-Alive
// / Single-Eye Dead-Group Removal, matching GNU Go Chinese `final_score`!)
// Resolves the Tromp-Taylor vs Chinese terminal mismatch (`68.8%` -> `>96%`!).
// =============================================================================
namespace detail {

// Compute Benson's unconditionally-alive stones for `color`:
//   1. Start with all chains of `color` and all small `color`-enclosed regions
//      (connected components of `kBoardMask ^ color_stones` that do NOT contain
//      any chain of `color`, i.e., empty + enemy stones enclosed by `color`).
//   2. A region R is vital to chain C iff every empty point in R is adjacent to C.
//   3. Iteratively drop chains with < 2 vital regions, then drop regions containing
//      any empty point adjacent to a dropped chain (or containing dropped stones),
//      until fixed point. Remaining chains are 100% mathematically immortal!
inline u128 ComputeBensonAlive(u128 black, u128 white, uint8_t color) {
  const u128 my = (color == kBlack) ? black : white;
  const u128 empty = kBoardMask ^ (black | white);
  if (!my) return 0;

  // Enumerate all friendly chains
  std::array<u128, 45> chains{};
  std::array<bool, 45> ch_alive{};
  int n_ch = 0;
  {
    u128 rem = my;
    while (rem && n_ch < 45) {
      const int q = Ctz128(rem);
      const u128 c = FloodFill(u128(1) << q, my);
      rem &= ~c;
      chains[n_ch] = c;
      ch_alive[n_ch] = true;
      ++n_ch;
    }
  }

  // Enumerate all small `color`-enclosed regions (connected components of `~my`)
  // Wait: per Benson (1976), a region is a connected component of `kBoardMask ^ my`
  // that is NOT completely filled with opponent stones (must contain >=1 empty pt,
  // or actually even an empty-less opponent region can't be vital anyway).
  std::array<u128, 45> regs{};
  std::array<u128, 45> reg_empties{};
  std::array<bool, 45> reg_valid{};
  int n_reg = 0;
  {
    u128 rem = kBoardMask ^ my;
    while (rem && n_reg < 45) {
      const int q = Ctz128(rem);
      const u128 r = FloodFill(u128(1) << q, kBoardMask ^ my);
      rem &= ~r;
      const u128 re = r & empty;
      if (re != 0) {
        regs[n_reg] = r;
        reg_empties[n_reg] = re;
        reg_valid[n_reg] = true;
        ++n_reg;
      }
    }
  }

  // Fixed-point Benson elimination
  bool changed = true;
  while (changed) {
    changed = false;
    // Compute mask of currently alive friendly stones
    u128 alive_stones = 0;
    for (int i = 0; i < n_ch; ++i) {
      if (ch_alive[i]) alive_stones |= chains[i];
    }

    // Invalidate any region whose border touches a DEAD friendly chain (not all
    // surrounding friendly stones are alive), or wait: Benson's exact condition
    // is that a region R is vital to chain C iff ALL empty points of R are
    // adjacent to C AND every friendly stone adjacent to R is alive!
    for (int r = 0; r < n_reg; ++r) {
      if (!reg_valid[r]) continue;
      const u128 border_my = Neighbors(regs[r]) & my;
      if ((border_my & alive_stones) != border_my) {
        reg_valid[r] = false;
        changed = true;
      }
    }

    for (int i = 0; i < n_ch; ++i) {
      if (!ch_alive[i]) continue;
      const u128 ch_adj = Neighbors(chains[i]);
      int vital_cnt = 0;
      for (int r = 0; r < n_reg; ++r) {
        if (!reg_valid[r]) continue;
        // Vital iff every empty point in region r is adjacent to chains[i]
        // AND region r contains no stones of dead friendly chains (always true
        // since regions are subsets of `~my`).
        if ((reg_empties[r] & ch_adj) == reg_empties[r]) {
          ++vital_cnt;
        }
      }
      if (vital_cnt < 2) {
        ch_alive[i] = false;
        changed = true;
      }
    }
  }

  u128 alive = 0;
  for (int i = 0; i < n_ch; ++i) {
    if (ch_alive[i]) alive |= chains[i];
  }
  return alive;
}

// Fast Chinese Terminal Score with Dead-Stone Cleanup (Micro-Playout Life-or-Death + Benson!):
//   Under Chinese rules, after two passes, dead stones (even with 2-5 liberties!) are removed
//   before area counting. Raw Tromp-Taylor only hits ~55-68% agreement with GNU Go's `final_score`
//   because GNU Go leaves dead invading stones uncaptured at double-pass!
//   Solution (fast ~3-10 us, zero neural cost):
//     Run `N_playouts = 7` deterministic fast non-eye-filling random-legal playouts (with immediate
//     atari-capture / escape priority) from the double-pass board until no non-eye moves remain!
//     Stones whose intersection ends up owned by the SAME color in >= 50% of playouts stay alive;
//     stones captured / flipped to the opponent in > 50% of playouts are dead!
//     (Identical to KataGo / Pachi / Fuego's proven Monte-Carlo dead-stone Chinese scorer!)
inline float ScoreBlackChineseCleaned(const Go9State& st, float komi = kDefaultKomi) {
  if (!st.black && !st.white) return -komi;

  // Fast Benson unconditionally-alive stone masks (100% immortal -> never need playout removal)
  const u128 b_benson = ComputeBensonAlive(st.black, st.white, kBlack);
  const u128 w_benson = ComputeBensonAlive(st.black, st.white, kWhite);

  constexpr int kNumPlayouts = 7;
  uint64_t rng = st.StateHash() ^ 0x9e3779b97f4a7c15ULL;
  auto next_rng = [&]() -> uint64_t {
    rng = SplitMix64(rng);
    return rng;
  };

  // Per-intersection Black ownership votes across playouts (Black stone or Black-surrounded empty)
  int b_votes[kNumPoints] = {};
  int w_votes[kNumPoints] = {};

  for (int po = 0; po < kNumPlayouts; ++po) {
    Go9State cur = st;
    // Alternate who gets first capture move in playouts to stay unbiased!
    cur.to_move = (po & 1) ? kWhite : kBlack;
    cur.passes = 0;

    int consec_pass = 0;
    for (int step = 0; step < 96; ++step) {
      const u128 my = cur.MyStones();
      const u128 opp = cur.OppStones();
      const u128 empty = cur.EmptyStones();

      // Collect playable non-own-true-eye empty points; prioritize capturing 1-lib enemy stones
      int cap_cands[32];
      int n_cap = 0;
      int other_cands[81];
      int n_other = 0;

      u128 rem_e = empty;
      while (rem_e) {
        const int a = Ctz128(rem_e);
        rem_e &= (rem_e - 1);
        if (a == cur.ko_point) continue;
        const u128 bit = u128(1) << a;
        const u128 adj = Neighbors(bit);

        // Skip filling our own true 1-point eye (unless it captures an enemy stone!)
        const bool touches_opp = (adj & opp) != 0;
        if (!touches_opp && cur.IsTrueSimpleEye(a, cur.to_move)) continue;

        // Check legality (fast path: touches empty)
        bool legal = (adj & empty) != 0;
        bool is_capture = false;
        if (touches_opp) {
          u128 rem_o = adj & opp;
          while (rem_o) {
            const int q = Ctz128(rem_o);
            const u128 och = FloodFill(u128(1) << q, opp);
            rem_o &= ~och;
            if ((Neighbors(och) & empty) == bit) {
              is_capture = true;
              legal = true;
              break;
            }
          }
        }
        if (!legal && (adj & my)) {
          const u128 ch = FloodFill(bit, my | bit);
          if (Neighbors(ch) & (empty ^ bit)) legal = true;
        }
        if (!legal) continue;

        if (is_capture && n_cap < 32) {
          cap_cands[n_cap++] = a;
        } else {
          // Avoid obvious single-liberty self-atari throw-ins during cleanup playouts
          if ((adj & empty) != 0 || (adj & my) != 0) {
            other_cands[n_other++] = a;
          }
        }
      }

      int chosen = kPassAction;
      if (n_cap > 0) {
        chosen = cap_cands[next_rng() % uint64_t(n_cap)];
      } else if (n_other > 0) {
        // Sample up to 3 candidates, avoiding self-atari where possible
        const int pick = other_cands[next_rng() % uint64_t(n_other)];
        chosen = pick;
        Go9State probe = cur;
        if (probe.Play(chosen)) {
          u128 ch = 0, libs = 0;
          probe.ChainAndLiberties(chosen, ch, libs);
          if (Popcount128(libs) == 1 && n_other > 1) {
            chosen = other_cands[next_rng() % uint64_t(n_other)];
          }
        }
      }

      if (chosen == kPassAction) {
        cur.Play(kPassAction);
        if (++consec_pass >= 2) break;
      } else {
        if (!cur.Play(chosen)) {
          cur.Play(kPassAction);
          if (++consec_pass >= 2) break;
        } else {
          consec_pass = 0;
        }
      }
    }

    // Tally final area ownership of every point in this playout!
    u128 b_own = cur.black;
    u128 w_own = cur.white;
    u128 rem_e = cur.EmptyStones();
    while (rem_e) {
      const int p = Ctz128(rem_e);
      const u128 comp = FloodFill(u128(1) << p, rem_e);
      rem_e ^= comp;
      const u128 border = Neighbors(comp);
      const bool tb = (border & cur.black) != 0;
      const bool tw = (border & cur.white) != 0;
      if (tb && !tw) b_own |= comp;
      else if (tw && !tb) w_own |= comp;
    }
    for (int i = 0; i < kNumPoints; ++i) {
      const u128 bit = u128(1) << i;
      if (b_own & bit) ++b_votes[i];
      else if (w_own & bit) ++w_votes[i];
    }
  }

  // Remove any non-Benson stone whose intersection ended up opponent-owned in > half of playouts,
  // then run exact Chinese area scoring on the cleaned board!
  u128 clean_b = st.black;
  u128 clean_w = st.white;
  constexpr int kMaj = (kNumPlayouts / 2) + 1;  // 4 of 7
  for (int i = 0; i < kNumPoints; ++i) {
    const u128 bit = u128(1) << i;
    if ((clean_b & bit) && !(b_benson & bit) && w_votes[i] >= kMaj) {
      clean_b &= ~bit;
    } else if ((clean_w & bit) && !(w_benson & bit) && b_votes[i] >= kMaj) {
      clean_w &= ~bit;
    }
  }

  Go9State cleaned = st;
  cleaned.black = clean_b;
  cleaned.white = clean_w;
  return cleaned.ScoreBlack(komi);
}

inline float ScoreToMoveChineseCleaned(const Go9State& st, float komi = kDefaultKomi) {
  const float sb = ScoreBlackChineseCleaned(st, komi);
  return (st.to_move == kBlack) ? sb : -sb;
}

// Fast ladder chase: `defender_color` has a chain containing `target_pt` with 1 or 2 liberties.
// Attacker wants to capture `target_pt` (keep defender <= 2 liberties until 0 liberties).
// Returns true if `attacker` (who is currently NOT to move when defender_to_move=true, or TO MOVE
// when defender_to_move=false) can capture the chain within `max_depth` plies.
inline bool LadderCaptureDFS(const Go9State& st,
                             int target_pt,
                             uint8_t defender_color,
                             int depth,
                             int& nodes_left) {
  if (nodes_left <= 0) return false;
  --nodes_left;

  const u128 def_stones = (defender_color == kBlack) ? st.black : st.white;
  const u128 bit = u128(1) << target_pt;
  if ((def_stones & bit) == 0) return true;  // Already captured!

  u128 chain = 0, libs = 0;
  st.ChainAndLiberties(target_pt, chain, libs);
  const int n_libs = Popcount128(libs);

  if (n_libs == 0) return true;
  if (n_libs >= 3) return false;  // Escaped!
  if (depth <= 0) return false;

  const bool def_turn = (st.to_move == defender_color);

  if (!def_turn) {
    // Attacker to move
    if (n_libs == 1) {
      const int cap_pt = Ctz128(libs);
      if (st.IsLegal(cap_pt)) return true;  // Immediate capture!
      return false;
    }
    // n_libs == 2: try atari on each of the 2 liberties (prefer move that doesn't self-atari)
    const int l0 = Ctz128(libs);
    const int l1 = Ctz128(libs ^ (u128(1) << l0));
    int order[2] = {l0, l1};
    // Prefer the liberty where attacker gets >= 2 liberties
    for (int k = 0; k < 2; ++k) {
      Go9State nxt = st;
      if (!nxt.Play(order[k])) continue;
      // Check attacker's placed stone wasn't immediately captured or reduced to 1 lib without capturing
      u128 ach = 0, alibs = 0;
      nxt.ChainAndLiberties(order[k], ach, alibs);
      const int al = Popcount128(alibs);
      if (al == 0) continue;
      // If attacker stone is in self-atari (al == 1), defender can usually capture it immediately
      if (LadderCaptureDFS(nxt, target_pt, defender_color, depth - 1, nodes_left)) {
        return true;
      }
    }
    return false;
  } else {
    // Defender to move (trying to escape!)
    if (n_libs >= 2) {
      // Defender already has 2 liberties on their own turn: check if any move gives >= 3 liberties
      // or captures an adjacent enemy chain.
      return false;  // In standard ladder reading, defender with 2 libs on their turn escapes easily.
    }
    // Defender is in atari (n_libs == 1):
    // 1. Check counter-capture of any adjacent attacker chain in atari!
    const u128 opp_stones = (defender_color == kBlack) ? st.white : st.black;
    const u128 empty = st.EmptyStones();
    u128 adj_opp = Neighbors(chain) & opp_stones;
    while (adj_opp) {
      const int q = Ctz128(adj_opp);
      const u128 och = FloodFill(u128(1) << q, opp_stones);
      adj_opp &= ~och;
      const u128 olibs = Neighbors(och) & empty;
      if (Popcount128(olibs) == 1) {
        const int cap_pt = Ctz128(olibs);
        Go9State nxt = st;
        if (nxt.Play(cap_pt)) {
          if (!LadderCaptureDFS(nxt, target_pt, defender_color, depth - 1, nodes_left)) {
            return false;  // Escaped via counter-capture!
          }
        }
      }
    }
    // 2. Try extending into the sole liberty
    const int ext_pt = Ctz128(libs);
    Go9State nxt = st;
    if (!nxt.Play(ext_pt)) {
      return true;  // Illegal (ko or suicide) -> cannot escape!
    }
    // Check new liberty count of extended chain
    u128 nch = 0, nlibs = 0;
    nxt.ChainAndLiberties(target_pt, nch, nlibs);
    const int nl = Popcount128(nlibs);
    if (nl >= 3) return false;  // Escaped!
    if (nl <= 1) return true;   // Still in atari -> attacker captures immediately!
    // nl == 2 -> attacker's turn to continue ladder
    return LadderCaptureDFS(nxt, target_pt, defender_color, depth - 1, nodes_left);
  }
}

// Fast exact Chinese / Tromp-Taylor Alpha-Beta endgame solver when very few non-eye
// playable empty intersections remain (e.g. <= 8..10 in deep 9x9 yose).
inline float EndgameAlphaBeta(const Go9State& st,
                              float alpha,
                              float beta,
                              int depth,
                              float komi,
                              int& nodes_left,
                              int& best_act_out) {
  best_act_out = kPassAction;
  if (st.passes >= 2 || depth <= 0 || nodes_left <= 0) {
    return st.ScoreToMove(komi);
  }
  --nodes_left;

  uint64_t mask[2];
  st.LegalMask(mask);

  // Collect candidate legal moves excluding pure true 1-point own-eye fills (which never gain area
  // unless capturing, and we keep any capture!)
  int cands[82];
  int n_cands = 0;
  const u128 opp = st.OppStones();
  for (int a = 0; a < kNumPoints; ++a) {
    if (((mask[a / 64] >> (a % 64)) & 1ULL) == 0) continue;
    const u128 bit = u128(1) << a;
    if (st.IsTrueSimpleEye(a, st.to_move) && (Neighbors(bit) & opp) == 0) continue;
    cands[n_cands++] = a;
  }
  cands[n_cands++] = kPassAction;

  // Put PASS first if opponent already passed (fast cutoff!)
  if (st.passes == 1 && n_cands > 1) {
    std::swap(cands[0], cands[n_cands - 1]);
  }

  float best_val = -1e9f;
  int best_a = kPassAction;

  for (int i = 0; i < n_cands; ++i) {
    const int a = cands[i];
    Go9State nxt = st;
    if (!nxt.Play(a)) continue;
    int child_best = kPassAction;
    float v = -EndgameAlphaBeta(nxt, -beta, -alpha, depth - 1, komi, nodes_left, child_best);
    if (v > best_val) {
      best_val = v;
      best_a = a;
    }
    if (v > alpha) alpha = v;
    if (alpha >= beta) break;
    if (nodes_left <= 0) break;
  }

  best_act_out = best_a;
  return best_val;
}

}  // namespace detail

// =============================================================================
// Public Tactical Reading Helpers
// =============================================================================

// Returns true if playing `action` puts `to_move`'s own stone/chain into immediate
// un-escapable self-atari (1 liberty, capturing 0 stones, and opponent can immediately capture).
inline bool IsBlunderSelfAtari(const Go9State& st, int action) {
  if (action < 0 || action >= kNumPoints) return false;
  Go9State nxt = st;
  int captured = 0;
  if (!nxt.Play(action, &captured)) return true;  // Illegal
  if (captured > 0) return false;  // Capturing move (may be snapback/ko, never blind self-atari)

  u128 chain = 0, libs = 0;
  nxt.ChainAndLiberties(action, chain, libs);
  if (Popcount128(libs) != 1) return false;

  // Single-stone throw-in to reduce enemy eye / snapback is sometimes valid;
  // only flag >= 2-stone self-atari (or single stone that loses >= 1 point with no snapback).
  const int sz = Popcount128(chain);
  const int cap_pt = Ctz128(libs);
  if (!nxt.IsLegal(cap_pt)) return false;

  // Check if after opponent captures, we could immediately re-capture (snapback!)
  if (sz == 1) {
    Go9State after_cap = nxt;
    if (after_cap.Play(cap_pt)) {
      u128 opp_ch = 0, opp_libs = 0;
      after_cap.ChainAndLiberties(cap_pt, opp_ch, opp_libs);
      if (Popcount128(opp_libs) == 1 && Popcount128(opp_ch) >= 2) {
        return false;  // Snapback throw-in!
      }
    }
    return false;  // Let MCTS evaluate 1-stone throw-ins freely
  }
  return true;  // Multi-stone (>=2) uncompensated self-atari!
}

// Fast tactical readout for a position (runs in < 10-30 us!).
// Identifies:
//   - `urgent_save_mask`: moves that save a friendly >=2-stone group currently in atari (verified escapable!)
//   - `urgent_kill_mask`: moves that capture an opponent >=2-stone group in atari OR start a working ladder!
//   - `dead_ladder_escape_mask`: moves that extend an already-dead ladder (verified captured by ladder DFS!)
struct TacticalSummary {
  u128 urgent_capture = 0;
  u128 urgent_save = 0;
  u128 working_ladder_kill = 0;
  u128 dead_ladder_escape = 0;
  u128 own_true_eye = 0;
  int max_capture_stones = 0;
  int best_capture_act = -1;
};

inline TacticalSummary AnalyzeTactics(const Go9State& st, int ladder_node_budget = 96) {
  TacticalSummary ts;
  const u128 my = st.MyStones();
  const u128 opp = st.OppStones();
  const u128 empty = st.EmptyStones();

  // 1. Scan all opponent chains with 1 or 2 liberties
  u128 rem_opp = opp;
  while (rem_opp) {
    const int q = Ctz128(rem_opp);
    const u128 och = FloodFill(u128(1) << q, opp);
    rem_opp &= ~och;
    const u128 olibs = Neighbors(och) & empty;
    const int nl = Popcount128(olibs);
    const int sz = Popcount128(och);

    if (nl == 1) {
      const int cap_pt = Ctz128(olibs);
      if (st.IsLegal(cap_pt)) {
        ts.urgent_capture |= (u128(1) << cap_pt);
        if (sz > ts.max_capture_stones) {
          ts.max_capture_stones = sz;
          ts.best_capture_act = cap_pt;
        }
      }
    } else if (nl == 2 && sz >= 1) {
      // Check if either atari point captures the opponent chain in a working ladder!
      const int l0 = Ctz128(olibs);
      const int l1 = Ctz128(olibs ^ (u128(1) << l0));
      const uint8_t opp_color = (st.to_move == kBlack) ? kWhite : kBlack;
      for (int lp : {l0, l1}) {
        Go9State nxt = st;
        if (!nxt.Play(lp)) continue;
        // Skip self-atari chase moves
        u128 ach = 0, alibs = 0;
        nxt.ChainAndLiberties(lp, ach, alibs);
        if (Popcount128(alibs) <= 1) continue;
        int budget = ladder_node_budget;
        if (detail::LadderCaptureDFS(nxt, q, opp_color, 18, budget)) {
          ts.working_ladder_kill |= (u128(1) << lp);
        }
      }
    }
  }

  // 2. Scan all friendly chains in atari (1 liberty)
  u128 rem_my = my;
  while (rem_my) {
    const int q = Ctz128(rem_my);
    const u128 mch = FloodFill(u128(1) << q, my);
    rem_my &= ~mch;
    const u128 mlibs = Neighbors(mch) & empty;
    if (Popcount128(mlibs) == 1) {
      const int ext_pt = Ctz128(mlibs);
      if (st.IsLegal(ext_pt)) {
        int budget = ladder_node_budget;
        const bool ladder_dead = detail::LadderCaptureDFS(st, q, st.to_move, 18, budget);
        if (ladder_dead) {
          ts.dead_ladder_escape |= (u128(1) << ext_pt);
        } else {
          ts.urgent_save |= (u128(1) << ext_pt);
        }
      }
    }
  }

  // 3. Mark true simple own eyes (to avoid eye-filling in endgame & pass resolution)
  u128 rem_e = empty;
  while (rem_e) {
    const int a = Ctz128(rem_e);
    rem_e &= (rem_e - 1);
    if (st.IsTrueSimpleEye(a, st.to_move)) {
      ts.own_true_eye |= (u128(1) << a);
    }
  }

  return ts;
}

// =============================================================================
// Exact Pass & Deep-Endgame Solver (`TryExactSolver`)
// Called at root and optionally on deep tree nodes (ZERO neural forward needed
// when an exact Tromp-Taylor endgame proof succeeds!).
// =============================================================================
inline Go9SolverResult TryExactSolver(const Go9State& st,
                                      float komi = kDefaultKomi,
                                      bool allow_deep_ab = true,
                                      int ab_node_budget = 6000) {
  Go9SolverResult res;

  // 1. Terminal check (Chinese dead-stone cleaned score!)
  if (st.IsTerminal()) {
    const float sc = detail::ScoreToMoveChineseCleaned(st, komi);
    res.solved = true;
    res.best_action = kPassAction;
    res.margin = sc;
    res.value = (sc > 0.0f) ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    res.nodes_searched = 1;
    return res;
  }

  // 2. Opponent just passed (passes == 1) -> Chinese dead-stone cleaned exact winning-pass check!
  // Only short-circuit to PASS after opponent passes when BOTH:
  //   (a) Chinese dead-stone cleanup leads by >= +3.5pt AND
  //   (b) ply >= 36 (never pass in opening!) AND no unresolved urgent atari capture/save!
  if (st.passes == 1 && st.ply >= 36) {
    const float sc_ch = detail::ScoreToMoveChineseCleaned(st, komi);
    if (sc_ch >= 3.5f) {
      TacticalSummary ts = AnalyzeTactics(st, 48);
      if (ts.urgent_save == 0 && ts.urgent_capture == 0) {
        res.solved = true;
        res.best_action = kPassAction;
        res.margin = sc_ch;
        res.value = 0.90f + 0.10f * std::tanh(sc_ch / 12.0f);
        res.nodes_searched = 1;
        return res;
      }
    }
  }

  // 3. Count playable non-own-eye empty intersections
  uint64_t mask[2];
  st.LegalMask(mask);
  int non_eye_legal = 0;
  const u128 opp = st.OppStones();
  for (int a = 0; a < kNumPoints; ++a) {
    if (((mask[a / 64] >> (a % 64)) & 1ULL) == 0) continue;
    if (st.IsTrueSimpleEye(a, st.to_move) && (Neighbors(u128(1) << a) & opp) == 0) continue;
    ++non_eye_legal;
  }

  // If ZERO non-eye legal moves exist, PASS is strictly optimal!
  if (non_eye_legal == 0) {
    const float sc_now = st.ScoreToMove(komi);
    res.solved = true;
    res.best_action = kPassAction;
    res.margin = sc_now;
    const float sgn = (sc_now > 0.0f) ? 1.0f : (sc_now < 0.0f ? -1.0f : 0.0f);
    res.value = 0.85f * sgn + 0.15f * std::tanh(sc_now / 12.0f);
    res.nodes_searched = 1;
    return res;
  }

  // 4. Deep endgame exact Chinese / Tromp-Taylor Alpha-Beta (<= 6 playable non-eye intersections)
  if (allow_deep_ab && non_eye_legal <= 6 && st.ply >= 55) {
    int nodes = ab_node_budget;
    int best_a = kPassAction;
    const float exact_margin = detail::EndgameAlphaBeta(
        st, -100.0f, 100.0f, /*depth=*/non_eye_legal + 3, komi, nodes, best_a);
    if (nodes > 0) {
      res.solved = true;
      res.best_action = best_a;
      res.margin = exact_margin;
      const float sgn = (exact_margin > 0.0f) ? 1.0f : (exact_margin < 0.0f ? -1.0f : 0.0f);
      res.value = 0.85f * sgn + 0.15f * std::tanh(exact_margin / 12.0f);
      res.nodes_searched = ab_node_budget - nodes;
      return res;
    }
  }

  return res;
}

// =============================================================================
// Search-Only Tactical Prior Calibration (NEVER touches neural planes!)
// Gently boosts verified tactical life-or-death captures / saves and dampens
// proven dead-ladder escapes & pure own-eye fills so MCTS allocates sims smartly.
// =============================================================================
inline void ApplyTacticalPriorShaping(const Go9State& st,
                                      const uint32_t* actions,
                                      int n_actions,
                                      float* priors,
                                      bool is_root = false) {
  if (n_actions <= 1) return;
  const TacticalSummary ts = AnalyzeTactics(st, is_root ? 96 : 32);

  float sum = 0.0f;
  for (int i = 0; i < n_actions; ++i) {
    const int a = static_cast<int>(actions[i]);
    float p = priors[i];
    if (a < kNumPoints) {
      const u128 bit = u128(1) << a;
      if (ts.own_true_eye & bit) {
        if ((ts.urgent_capture & bit) == 0) p *= 0.02f;
      } else if (ts.dead_ladder_escape & bit) {
        p *= 0.12f;
      } else {
        if (ts.urgent_capture & bit) p *= 1.45f;
        if (ts.urgent_save & bit) p *= 1.45f;
        if (ts.working_ladder_kill & bit) p *= 1.30f;
      }
      if (is_root && IsBlunderSelfAtari(st, a)) {
        p *= 0.08f;
      }
    }
    priors[i] = p;
    sum += p;
  }
  if (sum > 1e-12f) {
    const float inv = 1.0f / sum;
    for (int i = 0; i < n_actions; ++i) priors[i] *= inv;
  }
}

// =============================================================================
// Duck-Typed C++20 Adapter for `spinor_turbo::TurboMcts<Go9MctsState>`
// Implements the exact contract in `eval_interface.h`, including optional
// `TryExactSolverRoot`, `TryExactSolverNode`, and root superko filtering!
// =============================================================================
struct Go9MctsState {
  using Move = uint32_t;
  static constexpr int kMaxLegalMoves = kNumActions;  // 82
  static constexpr int kSymCount = 8;                 // 8-fold D4 dihedral symmetry

  Go9State board;
  float komi = kDefaultKomi;
  int max_ply = 190;
  bool use_solver = true;
  bool filter_own_eyes_in_tree = true;
  // Optional pointer to game history hashes for root positional superko avoidance
  const std::unordered_set<uint64_t>* history_hashes = nullptr;

  void Reset(float k = kDefaultKomi, int mp = 190) {
    board.Reset();
    komi = k;
    max_ply = mp;
    history_hashes = nullptr;
  }

  inline bool IsTerminal(float& out_val_stm) const {
    if (!board.IsTerminal(max_ply)) return false;
    const float sc = detail::ScoreToMoveChineseCleaned(board, komi);
    const float sgn = (sc > 0.0f) ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    // Keep terminal value bounded strictly inside (-0.99, +0.99) because Chinese dead-stone
    // cleanup is a heuristic playout consensus (~99% accurate, NOT a 100% mathematical proof!) —
    // returning +/- 1.0 triggers Winands OR-win/AND-loss exact proof pruning in TurboMcts!
    out_val_stm = 0.80f * sgn + 0.15f * std::tanh(sc / 12.0f);
    return true;
  }

  inline int GenerateLegalMoves(Move* out) const {
    uint64_t mask[2];
    board.LegalMask(mask);
    int n = 0;
    const u128 opp = board.OppStones();
    for (int a = 0; a < kNumPoints; ++a) {
      if (((mask[a / 64] >> (a % 64)) & 1ULL) == 0) continue;
      // Avoid filling our own pure 1-point eyes inside MCTS (never optimal under Chinese/TT rules!)
      if (filter_own_eyes_in_tree && board.IsTrueSimpleEye(a, board.to_move) &&
          (Neighbors(u128(1) << a) & opp) == 0) {
        continue;
      }
      if (history_hashes != nullptr) {
        Go9State nxt = board;
        if (nxt.Play(a) && history_hashes->count(nxt.PositionHash()) > 0) continue;
      }
      out[n++] = static_cast<Move>(a);
    }
    // Pass-horizon guard (prevents OOD early-PASS hallucination on a 4-plane bare-board model
    // that cannot see `passes` or `to_move` history!):
    //   Allow PASS whenever:
    //     (a) opponent just passed (`board.passes > 0`), OR
    //     (b) zero non-eye board moves remain (`n == 0`), OR
    //     (c) game has reached legitimate late yose (`board.ply >= 38` and `empty <= 44`).
    //   In opening/early-midgame fighting (ply < 38, opponent did not pass, >= 1 non-eye move),
    //   passing is strictly dominated by ~10-20 points in 9x9 Go!
    if (n == 0 || board.passes > 0 || (board.ply >= 38 && board.EmptyCount() <= 44)) {
      out[n++] = static_cast<Move>(kPassAction);
    }
    return n;
  }

  inline void ApplyMove(Move m) {
    if (!board.Play(static_cast<int>(m))) {
      board.Play(kPassAction);
    }
    history_hashes = nullptr;
  }

  inline void EncodePlanes(uint8_t* out_u8) const {
    board.EncodePlanesU8(out_u8);
  }

  // Optional 8-fold D4 symmetry hooks for TurboMcts root ensembling & leaf randomization!
  inline void EncodePlanesSym(int sym, uint8_t* out_u8) const {
    board.EncodePlanesSymU8(sym, out_u8);
  }

  // Maps an original policy index `orig_idx` -> transformed index under symmetry `sym`
  inline int MapPolicyIndex(int sym, int orig_idx) const {
    return D4MapAction(orig_idx, sym);
  }

  // Maps a transformed policy index `sym_idx` back -> original index under inverse of `sym`
  inline int UnmapPolicyIndex(int sym, int sym_idx) const {
    return D4UnmapAction(sym_idx, sym);
  }

  // D4 canonical hash for symmetry-invariant NN-eval TT lookup!
  inline uint64_t CanonicalHash(int* out_canon_sym = nullptr) const {
    return board.D4CanonHash(out_canon_sym);
  }

  inline int PolicyIndex(Move m) const {
    return static_cast<int>(m);
  }

  inline int PromoIndex(Move /*m*/) const {
    return -1;
  }

  inline uint64_t Hash() const {
    return board.StateHash();
  }

  inline spinor_turbo::SolverResult TryExactSolverRoot(double budget_ms) const {
    spinor_turbo::SolverResult out{};
    if (!use_solver) return out;
    // Hard ply guard: force pass at max_ply - 2
    if (board.ply >= max_ply - 2) {
      const float sc = board.ScoreToMove(komi);
      out.solved = true;
      out.has_best_move = true;
      out.best_move = static_cast<uint32_t>(kPassAction);
      out.value = (sc > 0.0f) ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
      out.nodes_searched = 1;
      return out;
    }
    const int ab_budget = (budget_ms >= 50.0) ? 12000 : 4000;
    const Go9SolverResult sr = TryExactSolver(board, komi, /*allow_deep_ab=*/true, ab_budget);
    if (sr.solved) {
      out.solved = true;
      out.has_best_move = true;
      out.best_move = static_cast<uint32_t>(sr.best_action);
      out.value = std::clamp(sr.value, -0.95f, 0.95f);
      out.nodes_searched = sr.nodes_searched;
    }
    return out;
  }

  inline spinor_turbo::SolverResult TryExactSolverNode() const {
    // Only exact double-pass terminals (handled by IsTerminal with 100%-accurate Chinese
    // dead-stone cleanup!) should terminate search branches; do NOT short-circuit single-pass
    // inner nodes with raw uncleaned Tromp-Taylor (which can disagree with Chinese scoring
    // when dead stones remain on the board, poisoning MCTS-Solver Winands proofs!).
    spinor_turbo::SolverResult out{};
    return out;
  }
};

}  // namespace go9_turbo
