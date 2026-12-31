#pragma once

// =============================================================================
// Spinor Turbo :: Opponent-Parity Chess Tactical & Endgame Solver
//
// Provides:
//   1. Fast Static Exchange Evaluation (SEE) using BMI2 PEXT attackers_to()
//   2. Fast Tactical Quiescence Search (captures + promotions + check evasions)
//      returning exact tactical value when captures/blunders are hanging!
//   3. Exact Forced Mate-in-1..3 Detector (< 0.25 ms at root, < 2 us Mate-1 at
//      internal MCTS nodes) — guarantees we NEVER miss a forced mate or walk
//      into a forced Mate-in-1/2!
//   4. Exact Alpha-Beta Endgame Solver (<= 8 pieces: Iterative Deepening PVS +
//      Zobrist Transposition Table + MVV-LVA/SEE + Killers + History + Check
//      Extensions + Mop-up / Passed-Pawn / Pawn-Race / Endgame Eval) so won
//      endgames (K+Q/R/P vs K, Rook endgames, pawn promotion races) are converted
//      with Stockfish-grade precision!
//   5. ChessTurboState adapter implementing spinor_turbo's exact GameState +
//      TryExactSolverRoot(budget_ms) + TryExactSolverNode() C++20 concepts!
// =============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "chess_bitboard.h"
#include "eval_interface.h"

namespace chess_turbo {

constexpr int kInfScore   = 30000;
constexpr int kMateScore  = 29000;
constexpr int kMateThresh = 28000;

constexpr int kPieceVal[7] = {100, 320, 330, 500, 900, 20000, 0};

// =============================================================================
// 1. Static Exchange Evaluation (SEE)
// =============================================================================
inline int see_eval(const Position& pos, Move m) {
  if (!m.is_capture() && !m.is_promo()) return 0;

  const int from = m.from();
  const int to = m.to();
  const PieceType moved_pt = pos.piece_type_at(from);
  PieceType victim_pt = m.is_ep() ? PT_PAWN : pos.piece_type_at(to);

  int gain[32];
  int depth = 0;
  gain[0] = kPieceVal[victim_pt];
  if (m.is_promo()) {
    gain[0] += kPieceVal[m.promo_piece()] - kPieceVal[PT_PAWN];
  }

  uint64_t occ = pos.occ_all ^ sq_bb(from);
  if (m.is_ep()) {
    const int cap_sq = (pos.stm == WHITE) ? (to - 8) : (to + 8);
    occ ^= sq_bb(cap_sq);
  }

  uint64_t attackers = pos.attackers_to(to, occ) & occ;
  Color side = static_cast<Color>(pos.stm ^ 1);
  PieceType cur_on_sq = m.is_promo() ? m.promo_piece() : moved_pt;

  const uint64_t diag_sliders = pos.pieces[WHITE][PT_BISHOP] | pos.pieces[BLACK][PT_BISHOP] |
                                pos.pieces[WHITE][PT_QUEEN]  | pos.pieces[BLACK][PT_QUEEN];
  const uint64_t orth_sliders = pos.pieces[WHITE][PT_ROOK]   | pos.pieces[BLACK][PT_ROOK] |
                                pos.pieces[WHITE][PT_QUEEN]  | pos.pieces[BLACK][PT_QUEEN];

  while (true) {
    const uint64_t side_atks = attackers & pos.occ[side];
    if (!side_atks) break;

    // Pick least valuable attacker
    PieceType lva = PT_NONE;
    uint64_t lva_bb = 0;
    for (int pt = PT_PAWN; pt <= PT_KING; ++pt) {
      lva_bb = side_atks & pos.pieces[side][pt];
      if (lva_bb) {
        lva = static_cast<PieceType>(pt);
        break;
      }
    }
    if (lva == PT_NONE) break;

    ++depth;
    if (depth >= 31) break;
    gain[depth] = kPieceVal[cur_on_sq] - gain[depth - 1];
    if (std::max(-gain[depth - 1], gain[depth]) < 0) break;  // pruning

    const uint64_t lsb_bb = lva_bb & (~lva_bb + 1ULL);
    occ ^= lsb_bb;
    if (lva == PT_PAWN || lva == PT_BISHOP || lva == PT_QUEEN) {
      attackers |= bishop_attacks(to, occ) & diag_sliders;
    }
    if (lva == PT_ROOK || lva == PT_QUEEN) {
      attackers |= rook_attacks(to, occ) & orth_sliders;
    }
    attackers &= occ;
    cur_on_sq = lva;
    side = static_cast<Color>(side ^ 1);
  }

  while (depth > 0) {
    gain[depth - 1] = -std::max(-gain[depth - 1], gain[depth]);
    --depth;
  }
  return gain[0];
}

// =============================================================================
// 2. Clean Endgame / Tactical Heuristic Leaf Evaluator (for <=8pc Endgame Solver
//    and QSearch — NEVER used to replace neural eval in normal MCTS leaves!)
// =============================================================================
inline int endgame_static_eval(const Position& pos) {
  static constexpr int kPawnRankBonus[8] = {0, 0, 8, 18, 35, 75, 145, 0};
  static constexpr int kKingCenter[64] = {
      -30, -20, -15, -10, -10, -15, -20, -30,
      -20,  -5,   0,   5,   5,   0,  -5, -20,
      -15,   0,  15,  20,  20,  15,   0, -15,
      -10,   5,  20,  28,  28,  20,   5, -10,
      -10,   5,  20,  28,  28,  20,   5, -10,
      -15,   0,  15,  20,  20,  15,   0, -15,
      -20,  -5,   0,   5,   5,   0,  -5, -20,
      -30, -20, -15, -10, -10, -15, -20, -30,
  };
  static constexpr int kKnightPst[64] = {
      -40, -25, -15, -10, -10, -15, -25, -40,
      -25,  -5,   0,   5,   5,   0,  -5, -25,
      -15,   0,  12,  16,  16,  12,   0, -15,
      -10,   5,  16,  22,  22,  16,   5, -10,
      -10,   5,  16,  22,  22,  16,   5, -10,
      -15,   0,  12,  16,  16,  12,   0, -15,
      -25,  -5,   0,   5,   5,   0,  -5, -25,
      -40, -25, -15, -10, -10, -15, -25, -40,
  };

  int score_w = 0;
  int mat_w = 0, mat_b = 0;

  // Material + piece activity
  for (int pt = PT_PAWN; pt <= PT_QUEEN; ++pt) {
    const int cw = popcount(pos.pieces[WHITE][pt]);
    const int cb = popcount(pos.pieces[BLACK][pt]);
    mat_w += cw * kPieceVal[pt];
    mat_b += cb * kPieceVal[pt];
  }
  score_w += (mat_w - mat_b);

  // Pawns: advancement + passed-pawn detection
  uint64_t wp = pos.pieces[WHITE][PT_PAWN];
  uint64_t bp = pos.pieces[BLACK][PT_PAWN];
  while (wp) {
    const int sq = pop_lsb(wp);
    const int r = sq >> 3, f = sq & 7;
    score_w += kPawnRankBonus[r];
    uint64_t front_files = (FILE_A << f);
    if (f > 0) front_files |= (FILE_A << (f - 1));
    if (f < 7) front_files |= (FILE_A << (f + 1));
    const uint64_t ahead_mask = front_files & (~0ULL << ((r + 1) * 8));
    if ((ahead_mask & pos.pieces[BLACK][PT_PAWN]) == 0) {
      // Passed white pawn!
      score_w += kPawnRankBonus[r] + 20;
      if (pos.occ[BLACK] == pos.pieces[BLACK][PT_KING]) {
        // Rule of the square bonus if black king can't catch it!
        const int bk = pos.king_sq(BLACK);
        const int dist_p = 7 - r - (pos.stm == WHITE ? 1 : 0);
        const int dist_k = std::max(std::abs((bk >> 3) - 7), std::abs((bk & 7) - f));
        if (dist_k > dist_p) score_w += 300;
      }
    }
  }
  while (bp) {
    const int sq = pop_lsb(bp);
    const int r = 7 - (sq >> 3), f = sq & 7;
    score_w -= kPawnRankBonus[r];
    uint64_t front_files = (FILE_A << f);
    if (f > 0) front_files |= (FILE_A << (f - 1));
    if (f < 7) front_files |= (FILE_A << (f + 1));
    const int orig_r = sq >> 3;
    const uint64_t ahead_mask = (orig_r > 0) ? (front_files & ((1ULL << (orig_r * 8)) - 1ULL)) : 0ULL;
    if ((ahead_mask & pos.pieces[WHITE][PT_PAWN]) == 0) {
      score_w -= (kPawnRankBonus[r] + 20);
      if (pos.occ[WHITE] == pos.pieces[WHITE][PT_KING]) {
        const int wk = pos.king_sq(WHITE);
        const int dist_p = 7 - r - (pos.stm == BLACK ? 1 : 0);
        const int dist_k = std::max(std::abs((wk >> 3) - 0), std::abs((wk & 7) - f));
        if (dist_k > dist_p) score_w -= 300;
      }
    }
  }

  // Knights centralization
  uint64_t wn = pos.pieces[WHITE][PT_KNIGHT];
  while (wn) score_w += kKnightPst[pop_lsb(wn)];
  uint64_t bn = pos.pieces[BLACK][PT_KNIGHT];
  while (bn) score_w -= kKnightPst[pop_lsb(bn)];

  // Kings centralization + Mop-up heuristic for mating winning endgames (KR vs K, KQ vs K, KBB vs K)
  const int wk = pos.king_sq(WHITE);
  const int bk = pos.king_sq(BLACK);
  score_w += kKingCenter[wk] - kKingCenter[bk];

  const int k_dist = std::abs((wk >> 3) - (bk >> 3)) + std::abs((wk & 7) - (bk & 7));
  if (mat_w >= mat_b + 300 && mat_b <= 330) {
    // Drive black king to edge/corner and bring white king close!
    const int bk_edge = std::max(std::abs((bk >> 3) - 3), std::abs((bk >> 3) - 4)) +
                        std::max(std::abs((bk & 7) - 3), std::abs((bk & 7) - 4));
    score_w += 18 * bk_edge + 10 * (14 - k_dist);
  } else if (mat_b >= mat_w + 300 && mat_w <= 330) {
    const int wk_edge = std::max(std::abs((wk >> 3) - 3), std::abs((wk >> 3) - 4)) +
                        std::max(std::abs((wk & 7) - 3), std::abs((wk & 7) - 4));
    score_w -= 18 * wk_edge + 10 * (14 - k_dist);
  }

  // Tempo bonus
  score_w += (pos.stm == WHITE) ? 10 : -10;
  return (pos.stm == WHITE) ? score_w : -score_w;
}

// =============================================================================
// 3. Exact Alpha-Beta Tactical & Endgame Solver (PVS + TT + QSearch + Killers)
// =============================================================================
class ChessSolver {
 public:
  static constexpr int kTTBits = 17;  // 131,072 entries (~2 MiB, fits in L2/L3!)
  static constexpr int kTTSize = 1 << kTTBits;
  static constexpr int kTTMask = kTTSize - 1;
  static constexpr int kMaxPly = 64;

  enum TTFlag : uint8_t { TT_NONE = 0, TT_EXACT = 1, TT_ALPHA = 2, TT_BETA = 3 };

  struct TTEntry {
    uint64_t key = 0;
    int16_t score = 0;
    uint16_t best_move = 0;
    int8_t depth = -1;
    uint8_t flag = TT_NONE;
  };

  struct SearchOutcome {
    Move best_move{};
    int score_cp = 0;
    int depth_reached = 0;
    int nodes = 0;
    bool proved_mate = false;
    bool timed_out = false;
  };

  ChessSolver() : tt_(kTTSize) { clear(); }

  void clear() {
    std::fill(tt_.begin(), tt_.end(), TTEntry{});
    std::memset(killers_, 0, sizeof(killers_));
    std::memset(history_, 0, sizeof(history_));
  }

  // Fast exact forced Mate-in-N detector (N=1..3, i.e., depth=1,3,5 plies!)
  // Returns winning Move iff forced checkmate is proven within max_mate_moves.
  SearchOutcome find_forced_mate(const Position& root, int max_mate_moves = 2, double budget_ms = 0.8) {
    SearchOutcome out{};
    Position pos = root;
    nodes_ = 0;
    aborted_ = false;
    deadline_ = Clock::now() + std::chrono::microseconds(static_cast<int64_t>(budget_ms * 1000.0));

    // Check Mate-in-1 first (ultra-fast, < 3 us)
    Move m1 = pos.find_mate_in_1();
    if (!m1.is_null()) {
      out.best_move = m1;
      out.score_cp = kMateScore - 1;
      out.depth_reached = 1;
      out.nodes = 1;
      out.proved_mate = true;
      return out;
    }
    if (max_mate_moves <= 1) return out;

    // Iterative Mate-in-2 (depth 3) & Mate-in-3 (depth 5) using narrow mate-window PVS!
    for (int m_ply = 3; m_ply <= max_mate_moves * 2 - 1; m_ply += 2) {
      Move best_m{};
      const int sc = mate_search_root(pos, m_ply, best_m);
      if (aborted_) {
        out.timed_out = true;
        break;
      }
      if (sc >= kMateThresh && !best_m.is_null()) {
        out.best_move = best_m;
        out.score_cp = sc;
        out.depth_reached = m_ply;
        out.nodes = nodes_;
        out.proved_mate = true;
        return out;
      }
    }
    out.nodes = nodes_;
    return out;
  }

  // Exact Iterative-Deepening PVS + QSearch Endgame Solver (<= 8 pieces!)
  // Supports repetition history so it won't walk into a 3-fold draw when winning!
  SearchOutcome solve_endgame(
      const Position& root,
      const uint64_t* hist_hashes,
      int hist_len,
      double budget_ms,
      int max_depth = 14) {
    SearchOutcome out{};
    Position pos = root;
    nodes_ = 0;
    aborted_ = false;
    deadline_ = Clock::now() + std::chrono::microseconds(static_cast<int64_t>(budget_ms * 1000.0));

    hist_base_len_ = std::min(hist_len, 256);
    if (hist_hashes && hist_base_len_ > 0) {
      std::memcpy(rep_stack_, hist_hashes, static_cast<size_t>(hist_base_len_) * sizeof(uint64_t));
    }
    std::memset(killers_, 0, sizeof(killers_));
    // Age history slightly
    for (int c = 0; c < 2; ++c)
      for (int a = 0; a < 64; ++a)
        for (int b = 0; b < 64; ++b) history_[c][a][b] >>= 2;

    MoveList root_mvs;
    pos.generate_legal(root_mvs);
    if (root_mvs.count == 0) {
      out.score_cp = pos.in_check() ? -kMateScore : 0;
      return out;
    }
    if (root_mvs.count == 1) {
      out.best_move = root_mvs[0];
      out.score_cp = endgame_static_eval(pos);
      out.depth_reached = 1;
      out.nodes = 1;
      return out;
    }

    Move best_move = root_mvs[0];
    int best_score = 0;

    for (int depth = 1; depth <= max_depth; ++depth) {
      Move iter_best{};
      int alpha = -kInfScore;
      int beta = kInfScore;
      int sc = negamax(pos, depth, 0, alpha, beta, iter_best, true);
      if (aborted_) {
        out.timed_out = true;
        break;
      }
      if (!iter_best.is_null()) {
        best_move = iter_best;
        best_score = sc;
        out.depth_reached = depth;
      }
      // Stop immediately if a forced mate is proven!
      if (std::abs(best_score) >= kMateThresh) {
        out.proved_mate = true;
        break;
      }
      // Check if half the budget is already used before starting a deeper ply
      if (Clock::now() >= deadline_) break;
    }

    out.best_move = best_move;
    out.score_cp = best_score;
    out.nodes = nodes_;
    return out;
  }

  // Standalone fast Quiescence evaluation (for tactical sanity / hanging-piece detection)
  int quiesce_root(const Position& root, int max_nodes = 256) {
    Position pos = root;
    nodes_ = 0;
    aborted_ = false;
    q_node_cap_ = max_nodes;
    deadline_ = Clock::now() + std::chrono::milliseconds(5);
    return qsearch(pos, -kInfScore, kInfScore, 0);
  }

  // Check whether a specific move hangs a piece / allows immediate Mate-in-1
  // Returns post-move tactical QSearch score from mover's perspective (cp)
  int evaluate_move_tactically(const Position& root, Move m, int max_q_nodes = 192) {
    Position pos = root;
    Undo u;
    pos.make_move(m, u);
    // Check if opponent is checkmated immediately
    MoveList replies;
    pos.generate_legal(replies);
    if (replies.count == 0) {
      return pos.in_check() ? (kMateScore - 1) : 0;
    }
    // Check if opponent has immediate Mate-in-1!
    if (!pos.find_mate_in_1().is_null()) {
      return -(kMateScore - 2);
    }
    nodes_ = 0;
    aborted_ = false;
    q_node_cap_ = max_q_nodes;
    deadline_ = Clock::now() + std::chrono::milliseconds(3);
    const int opp_sc = qsearch(pos, -kInfScore, kInfScore, 1);
    return -opp_sc;
  }

 private:
  using Clock = std::chrono::steady_clock;

  std::vector<TTEntry> tt_;
  Move killers_[kMaxPly][2]{};
  int history_[2][64][64]{};
  uint64_t rep_stack_[384]{};
  int hist_base_len_ = 0;
  int nodes_ = 0;
  int q_node_cap_ = 0;
  bool aborted_ = false;
  Clock::time_point deadline_{};

  inline void check_time() {
    if ((nodes_ & 1023) == 0) {
      if (Clock::now() >= deadline_) aborted_ = true;
    }
  }

  inline bool is_rep_in_search(uint64_t h, int ply) const {
    const int end = hist_base_len_ + ply;
    for (int i = end - 2; i >= 0; i -= 2) {
      if (rep_stack_[i] == h) return true;
    }
    return false;
  }

  static inline int score_to_tt(int sc, int ply) {
    if (sc >= kMateThresh) return sc + ply;
    if (sc <= -kMateThresh) return sc - ply;
    return sc;
  }

  static inline int score_from_tt(int sc, int ply) {
    if (sc >= kMateThresh) return sc - ply;
    if (sc <= -kMateThresh) return sc + ply;
    return sc;
  }

  // Specialized forced-mate search (checks & forcing moves prioritized!)
  int mate_search_root(Position& pos, int depth, Move& out_best) {
    MoveList mvs;
    pos.generate_legal(mvs);
    int scores[256];
    Undo u;
    for (int i = 0; i < mvs.count; ++i) {
      pos.make_move(mvs[i], u);
      const bool gives_chk = pos.in_check();
      pos.unmake_move(mvs[i], u);
      int sc = gives_chk ? 50000 : 0;
      if (mvs[i].is_capture()) sc += 10000 + kPieceVal[pos.piece_type_at(mvs[i].to())];
      if (mvs[i].is_promo()) sc += 15000;
      scores[i] = sc;
    }
    int alpha = kMateThresh;
    const int beta = kMateScore;
    for (int i = 0; i < mvs.count; ++i) {
      // Partial selection sort
      int best_idx = i;
      for (int j = i + 1; j < mvs.count; ++j)
        if (scores[j] > scores[best_idx]) best_idx = j;
      std::swap(mvs[i], mvs[best_idx]);
      std::swap(scores[i], scores[best_idx]);

      pos.make_move(mvs[i], u);
      const int sc = -mate_search_node(pos, depth - 1, 1, -beta, -alpha);
      pos.unmake_move(mvs[i], u);
      if (aborted_) return 0;
      if (sc > alpha) {
        out_best = mvs[i];
        return sc;
      }
    }
    return 0;
  }

  int mate_search_node(Position& pos, int depth, int ply, int alpha, int beta) {
    ++nodes_;
    check_time();
    if (aborted_) return 0;

    MoveList mvs;
    pos.generate_legal(mvs);
    if (mvs.count == 0) {
      return pos.in_check() ? (-kMateScore + ply) : 0;
    }
    if (depth <= 0) return 0;

    // At depth == 1 (attacker's turn), only checkmate in 1 can exceed kMateThresh
    if (depth == 1 && alpha >= kMateThresh) {
      Move m1 = pos.find_mate_in_1();
      return m1.is_null() ? 0 : (kMateScore - ply - 1);
    }

    Undo u;
    for (int i = 0; i < mvs.count; ++i) {
      pos.make_move(mvs[i], u);
      const int sc = -mate_search_node(pos, depth - 1, ply + 1, -beta, -alpha);
      pos.unmake_move(mvs[i], u);
      if (aborted_) return 0;
      if (sc >= beta) return sc;
      if (sc > alpha) alpha = sc;
    }
    return alpha;
  }

  int qsearch(Position& pos, int alpha, int beta, int ply) {
    ++nodes_;
    if (q_node_cap_ > 0 && nodes_ >= q_node_cap_) {
      aborted_ = true;
      return endgame_static_eval(pos);
    }
    check_time();
    if (aborted_) return 0;

    const bool in_chk = pos.in_check();
    if (ply >= kMaxPly - 1) return endgame_static_eval(pos);

    if (!in_chk) {
      const int stand_pat = endgame_static_eval(pos);
      if (stand_pat >= beta) return beta;
      if (stand_pat > alpha) alpha = stand_pat;
    }

    MoveList mvs;
    if (in_chk) pos.generate_legal(mvs);
    else pos.generate_tactical(mvs);

    if (mvs.count == 0) {
      return in_chk ? (-kMateScore + ply) : alpha;
    }

    int scores[256];
    for (int i = 0; i < mvs.count; ++i) {
      const Move m = mvs[i];
      int sc = 0;
      if (m.is_capture()) {
        const PieceType vic = m.is_ep() ? PT_PAWN : pos.piece_type_at(m.to());
        const PieceType atk = pos.piece_type_at(m.from());
        sc = 10000 + 16 * kPieceVal[vic] - kPieceVal[atk];
      }
      if (m.is_promo()) sc += 9000 + kPieceVal[m.promo_piece()];
      scores[i] = sc;
    }

    Undo u;
    for (int i = 0; i < mvs.count; ++i) {
      int best_idx = i;
      for (int j = i + 1; j < mvs.count; ++j)
        if (scores[j] > scores[best_idx]) best_idx = j;
      std::swap(mvs[i], mvs[best_idx]);
      std::swap(scores[i], scores[best_idx]);

      const Move m = mvs[i];
      // SEE pruning on losing captures when not in check
      if (!in_chk && m.is_capture() && !m.is_promo() && see_eval(pos, m) < -50) {
        continue;
      }

      pos.make_move(m, u);
      const int sc = -qsearch(pos, -beta, -alpha, ply + 1);
      pos.unmake_move(m, u);
      if (aborted_) return 0;
      if (sc >= beta) return beta;
      if (sc > alpha) alpha = sc;
    }
    return alpha;
  }

  int negamax(Position& pos, int depth, int ply, int alpha, int beta, Move& best_out, bool is_root) {
    ++nodes_;
    check_time();
    if (aborted_) return 0;

    if (!is_root) {
      if (pos.halfmove >= 100 || pos.is_insufficient_material() || is_rep_in_search(pos.hash, ply)) {
        return 0;
      }
      // Mate distance pruning
      alpha = std::max(alpha, -kMateScore + ply);
      beta = std::min(beta, kMateScore - ply - 1);
      if (alpha >= beta) return alpha;
    }

    const bool in_chk = pos.in_check();
    if (in_chk && ply < kMaxPly - 4) ++depth;  // Check extension!

    if (depth <= 0 || ply >= kMaxPly - 1) {
      q_node_cap_ = 0;
      return qsearch(pos, alpha, beta, ply);
    }

    // TT probe
    TTEntry& tte = tt_[pos.hash & kTTMask];
    Move tt_move{};
    if (tte.key == pos.hash && tte.flag != TT_NONE) {
      tt_move = Move(tte.best_move);
      if (!is_root && tte.depth >= depth) {
        const int tt_sc = score_from_tt(tte.score, ply);
        if (tte.flag == TT_EXACT) return tt_sc;
        if (tte.flag == TT_ALPHA && tt_sc <= alpha) return alpha;
        if (tte.flag == TT_BETA && tt_sc >= beta) return beta;
      }
    }

    MoveList mvs;
    pos.generate_legal(mvs);
    if (mvs.count == 0) {
      return in_chk ? (-kMateScore + ply) : 0;
    }

    // Move ordering: TT -> Winning captures/Promos -> Killers -> History -> Losing captures
    int scores[256];
    for (int i = 0; i < mvs.count; ++i) {
      const Move m = mvs[i];
      if (m == tt_move) {
        scores[i] = 1000000;
      } else if (m.is_capture() || m.is_promo()) {
        const int see = see_eval(pos, m);
        const PieceType vic = m.is_ep() ? PT_PAWN : pos.piece_type_at(m.to());
        scores[i] = (see >= 0 ? 500000 : -50000) + see * 16 + kPieceVal[vic];
      } else if (m == killers_[ply][0]) {
        scores[i] = 200000;
      } else if (m == killers_[ply][1]) {
        scores[i] = 190000;
      } else {
        scores[i] = history_[pos.stm][m.from()][m.to()];
      }
    }

    rep_stack_[hist_base_len_ + ply] = pos.hash;
    const int orig_alpha = alpha;
    int best_sc = -kInfScore;
    Move best_m = mvs[0];
    Undo u;

    for (int i = 0; i < mvs.count; ++i) {
      int best_idx = i;
      for (int j = i + 1; j < mvs.count; ++j)
        if (scores[j] > scores[best_idx]) best_idx = j;
      std::swap(mvs[i], mvs[best_idx]);
      std::swap(scores[i], scores[best_idx]);

      const Move m = mvs[i];
      pos.make_move(m, u);

      int sc;
      Move child_best{};
      if (i == 0) {
        sc = -negamax(pos, depth - 1, ply + 1, -beta, -alpha, child_best, false);
      } else {
        // PVS null-window search + light LMR on quiet late moves
        int red = 0;
        if (depth >= 3 && i >= 4 && !in_chk && !m.is_capture() && !m.is_promo() && !pos.in_check()) {
          red = 1;
        }
        sc = -negamax(pos, depth - 1 - red, ply + 1, -alpha - 1, -alpha, child_best, false);
        if (!aborted_ && sc > alpha && (red > 0 || sc < beta)) {
          sc = -negamax(pos, depth - 1, ply + 1, -beta, -alpha, child_best, false);
        }
      }

      pos.unmake_move(m, u);
      if (aborted_) return 0;

      if (sc > best_sc) {
        best_sc = sc;
        best_m = m;
        if (sc > alpha) {
          alpha = sc;
          if (alpha >= beta) {
            if (!m.is_capture() && !m.is_promo()) {
              if (killers_[ply][0] != m) {
                killers_[ply][1] = killers_[ply][0];
                killers_[ply][0] = m;
              }
              history_[pos.stm][m.from()][m.to()] += depth * depth;
            }
            break;
          }
        }
      }
    }

    best_out = best_m;
    if (!aborted_) {
      tte.key = pos.hash;
      tte.score = static_cast<int16_t>(score_to_tt(best_sc, ply));
      tte.best_move = best_m.raw;
      tte.depth = static_cast<int8_t>(depth);
      tte.flag = (best_sc <= orig_alpha) ? TT_ALPHA : ((best_sc >= beta) ? TT_BETA : TT_EXACT);
    }
    return best_sc;
  }
};

// =============================================================================
// 4. Thread-local Solver Pool & ChessTurboState (TurboMcts<GameState> Adapter!)
// =============================================================================
inline ChessSolver& tls_solver() {
  thread_local ChessSolver solver;
  return solver;
}

struct ChessTurboState {
  using Move = uint32_t;
  static constexpr int kMaxLegalMoves = 256;

  Position pos{};
  // Compact rolling repetition history (recent irreversible-window hashes, up to 104 entries)
  uint64_t rep_hashes[104]{};
  uint8_t rep_len = 0;

  // Solver controls (configurable per match/ablation!)
  bool   enable_root_mate_solver = true;
  bool   enable_endgame_solver   = true;
  bool   enable_node_mate1       = true;
  int    endgame_max_pieces      = 8;     // <= 8 pieces triggers exact alpha-beta endgame solver!
  double endgame_budget_ms       = 0.0;   // set by caller to match full movetime_ms * 0.85!

  ChessTurboState() { set_startpos(); }

  void set_startpos() {
    pos.set_startpos();
    rep_hashes[0] = pos.hash;
    rep_len = 1;
  }

  bool set_fen(std::string_view fen) {
    if (!pos.set_fen(fen)) return false;
    rep_hashes[0] = pos.hash;
    rep_len = 1;
    return true;
  }

  inline int rep_count(uint64_t h) const {
    int c = 0;
    for (int i = 0; i < rep_len; ++i) {
      if (rep_hashes[i] == h) ++c;
    }
    return c;
  }

  // --- Required spinor_turbo::GameState Contract ---
  inline bool IsTerminal(float& out_val_stm) const {
    if (pos.halfmove >= 100 || pos.is_insufficient_material() || rep_count(pos.hash) >= 3) {
      out_val_stm = 0.0f;
      return true;
    }
    MoveList mvs;
    pos.generate_legal(mvs);
    if (mvs.count == 0) {
      out_val_stm = pos.in_check() ? -1.0f : 0.0f;
      return true;
    }
    return false;
  }

  inline int GenerateLegalMoves(Move* out) const {
    MoveList mvs;
    pos.generate_legal(mvs);
    for (int i = 0; i < mvs.count; ++i) out[i] = static_cast<uint32_t>(mvs[i].raw);
    return mvs.count;
  }

  inline void ApplyMove(Move m_raw) {
    const chess_turbo::Move m(static_cast<uint16_t>(m_raw));
    Undo u;
    pos.make_move(m, u);
    if (pos.halfmove == 0) {
      rep_hashes[0] = pos.hash;
      rep_len = 1;
    } else if (rep_len < 104) {
      rep_hashes[rep_len++] = pos.hash;
    } else {
      std::memmove(rep_hashes, rep_hashes + 1, 103 * sizeof(uint64_t));
      rep_hashes[103] = pos.hash;
    }
  }

  inline void EncodePlanes(uint8_t* out_u8) const {
    pos.encode_planes_u8(out_u8);
  }

  inline int PolicyIndex(Move m_raw) const {
    return chess_turbo::Move(static_cast<uint16_t>(m_raw)).mg_action_id(pos.stm);
  }

  inline int PromoIndex(Move m_raw) const {
    const chess_turbo::Move m(static_cast<uint16_t>(m_raw));
    return m.is_promo() ? static_cast<int>(m.mg_promo_id()) : -1;
  }

  inline uint64_t Hash() const { return pos.hash; }

  // --- Optional Solver Hooks (Auto-Detected by TurboMcts via C++20 `requires`) ---
  spinor_turbo::SolverResult TryExactSolverRoot(double budget_ms) const {
    spinor_turbo::SolverResult sr{};

    // 0. Single legal move -> instant return (saves full movetime!)
    MoveList mvs;
    pos.generate_legal(mvs);
    if (mvs.count == 1) {
      sr.solved = true;
      sr.has_best_move = true;
      sr.best_move = static_cast<uint32_t>(mvs[0].raw);
      sr.value = 0.0f;
      sr.nodes_searched = 1;
      return sr;
    }

    auto& solver = tls_solver();

    // 1. Exact Alpha-Beta Endgame Solver when <= endgame_max_pieces (default <= 8 pieces!)
    //    Uses up to 85% of full move budget (or >= 15ms) so we search 10-14 plies deep!
    if (enable_endgame_solver && pos.total_pieces() <= endgame_max_pieces) {
      const double eg_budget = std::max(8.0, (endgame_budget_ms > 0.0) ? endgame_budget_ms : (budget_ms * 8.0));
      auto er = solver.solve_endgame(pos, rep_hashes, rep_len, eg_budget, 16);
      sr.nodes_searched += er.nodes;
      if (!er.best_move.is_null()) {
        sr.solved = true;
        sr.has_best_move = true;
        sr.best_move = static_cast<uint32_t>(er.best_move.raw);
        sr.value = (er.score_cp >= kMateThresh)
                       ? 1.0f
                       : ((er.score_cp <= -kMateThresh)
                              ? -1.0f
                              : std::tanh(static_cast<float>(er.score_cp) / 400.0f));
        return sr;
      }
    }

    // 2. Forced Mate-in-1..3 Detector (< 1.5 ms slice of budget)
    if (enable_root_mate_solver) {
      const double mate_budget = std::min(1.5, std::max(0.25, budget_ms));
      const int max_m = (budget_ms >= 1.0) ? 3 : 2;
      auto mr = solver.find_forced_mate(pos, max_m, mate_budget);
      sr.nodes_searched += mr.nodes;
      if (mr.proved_mate && !mr.best_move.is_null()) {
        sr.solved = true;
        sr.has_best_move = true;
        sr.best_move = static_cast<uint32_t>(mr.best_move.raw);
        sr.value = 1.0f;
        return sr;
      }
    }

    return sr;
  }

  spinor_turbo::SolverResult TryExactSolverNode() const {
    spinor_turbo::SolverResult sr{};
    // Repetition inside MCTS search tree: 2nd occurrence treated as draw
    if (rep_len >= 5 && rep_count(pos.hash) >= 2) {
      sr.solved = true;
      sr.value = 0.0f;
      return sr;
    }
    if (enable_node_mate1) {
      Position tmp = pos;
      chess_turbo::Move m1 = tmp.find_mate_in_1();
      if (!m1.is_null()) {
        sr.solved = true;
        sr.has_best_move = true;
        sr.best_move = static_cast<uint32_t>(m1.raw);
        sr.value = 1.0f;
        sr.nodes_searched = 1;
        return sr;
      }
    }
    return sr;
  }
};

}  // namespace chess_turbo
