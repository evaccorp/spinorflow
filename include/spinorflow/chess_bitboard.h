#pragma once

// =============================================================================
// High-Performance C++20 BMI2 (_pext_u64) Bitboard Chess Engine
// - Zero heap allocations in movegen / make / unmake / encoding!
// - Exact FIDE rules (castling, en-passant pin check, promotions, 50-move,
//   insufficient material, 64-bit Zobrist hash for 3-fold repetition & TT).
// - Exact 18x8x8 canonical 8x8 CHW board encoder (0 rules in planes!).
// - Action encoding matching MGD1/MGP1:
//     action_id = canon_from * 64 + canon_to  (0..4095)
//     promo_id  = 0=none/Q, 1=R, 2=B, 3=N
// =============================================================================

#include "platform_compat.h"

#if SPINOR_HAS_BMI2
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace chess_turbo {

// Piece types: 0..5 = P, N, B, R, Q, K; 6 = NONE
enum PieceType : uint8_t {
  PT_PAWN   = 0,
  PT_KNIGHT = 1,
  PT_BISHOP = 2,
  PT_ROOK   = 3,
  PT_QUEEN  = 4,
  PT_KING   = 5,
  PT_NONE   = 6,
};

enum Color : uint8_t {
  WHITE = 0,
  BLACK = 1,
};

// Castling rights bitmask
constexpr uint8_t CR_WK = 1u << 0;
constexpr uint8_t CR_WQ = 1u << 1;
constexpr uint8_t CR_BK = 1u << 2;
constexpr uint8_t CR_BQ = 1u << 3;

// Compact 16-bit move encoding:
//   bits  0.. 5: from_sq (0..63, a1=0..h8=63)
//   bits  6..11: to_sq   (0..63)
//   bits 12..15: flags
//     0 = quiet
//     1 = double pawn push
//     2 = king castle (OO)
//     3 = queen castle (OOO)
//     4 = capture
//     5 = en-passant capture
//     8..11  = quiet promo (N, B, R, Q)
//     12..15 = capture promo (N, B, R, Q)
enum MoveFlags : uint16_t {
  MF_QUIET        = 0,
  MF_DOUBLE_PUSH  = 1,
  MF_OO           = 2,
  MF_OOO          = 3,
  MF_CAPTURE      = 4,
  MF_EP_CAPTURE   = 5,
  MF_PROMO_N      = 8,
  MF_PROMO_B      = 9,
  MF_PROMO_R      = 10,
  MF_PROMO_Q      = 11,
  MF_CAP_PROMO_N  = 12,
  MF_CAP_PROMO_B  = 13,
  MF_CAP_PROMO_R  = 14,
  MF_CAP_PROMO_Q  = 15,
};

struct Move {
  uint16_t raw = 0;

  constexpr Move() = default;
  constexpr explicit Move(uint16_t r) : raw(r) {}
  constexpr Move(int from, int to, uint16_t flags = MF_QUIET)
      : raw(static_cast<uint16_t>((from & 63) | ((to & 63) << 6) | ((flags & 15) << 12))) {}

  constexpr int from() const { return raw & 63; }
  constexpr int to() const { return (raw >> 6) & 63; }
  constexpr uint16_t flags() const { return (raw >> 12) & 15; }
  constexpr bool is_null() const { return raw == 0; }
  constexpr bool is_capture() const { return (flags() & 4u) != 0; }
  constexpr bool is_promo() const { return (flags() & 8u) != 0; }
  constexpr bool is_ep() const { return flags() == MF_EP_CAPTURE; }
  constexpr bool is_castle() const { return flags() == MF_OO || flags() == MF_OOO; }

  // Promoted PieceType (PT_KNIGHT..PT_QUEEN) if is_promo(), else PT_NONE
  constexpr PieceType promo_piece() const {
    if (!is_promo()) return PT_NONE;
    switch (flags() & 3u) {
      case 0: return PT_KNIGHT;
      case 1: return PT_BISHOP;
      case 2: return PT_ROOK;
      default: return PT_QUEEN;
    }
  }

  // Matches MGD1/MGP1 promo order: 0=none/Q, 1=R, 2=B, 3=N
  constexpr uint8_t mg_promo_id() const {
    if (!is_promo()) return 0;
    switch (flags() & 3u) {
      case 3: return 0;  // Q
      case 2: return 1;  // R
      case 1: return 2;  // B
      default: return 3; // N
    }
  }

  // Canonical MGD1/MGP1 action index in [0, 4095]
  constexpr int mg_action_id(Color stm) const {
    const int f = (stm == WHITE) ? from() : (from() ^ 56);
    const int t = (stm == WHITE) ? to() : (to() ^ 56);
    return (f << 6) | t;
  }

  constexpr bool operator==(const Move& o) const { return raw == o.raw; }
  constexpr bool operator!=(const Move& o) const { return raw != o.raw; }

  std::string to_uci() const {
    if (is_null()) return "0000";
    std::string s;
    s.reserve(5);
    s.push_back(static_cast<char>('a' + (from() & 7)));
    s.push_back(static_cast<char>('1' + (from() >> 3)));
    s.push_back(static_cast<char>('a' + (to() & 7)));
    s.push_back(static_cast<char>('1' + (to() >> 3)));
    if (is_promo()) {
      static constexpr char kPromoChars[4] = {'n', 'b', 'r', 'q'};
      s.push_back(kPromoChars[flags() & 3u]);
    }
    return s;
  }
};

struct MoveList {
  Move moves[256];
  int count = 0;

  inline void push(Move m) { moves[count++] = m; }
  inline Move& operator[](int i) { return moves[i]; }
  inline const Move& operator[](int i) const { return moves[i]; }
  inline Move* begin() { return moves; }
  inline Move* end() { return moves + count; }
  inline const Move* begin() const { return moves; }
  inline const Move* end() const { return moves + count; }
};

// Bitboard helpers
inline int lsb(uint64_t bb) { return std::countr_zero(bb); }
inline int pop_lsb(uint64_t& bb) {
  const int sq = std::countr_zero(bb);
  bb &= bb - 1;
  return sq;
}
inline int popcount(uint64_t bb) { return std::popcount(bb); }
constexpr uint64_t sq_bb(int sq) { return 1ULL << sq; }

constexpr uint64_t FILE_A = 0x0101010101010101ULL;
constexpr uint64_t FILE_B = FILE_A << 1;
constexpr uint64_t FILE_G = FILE_A << 6;
constexpr uint64_t FILE_H = FILE_A << 7;
constexpr uint64_t RANK_1 = 0x00000000000000FFULL;
constexpr uint64_t RANK_2 = RANK_1 << 8;
constexpr uint64_t RANK_4 = RANK_1 << 24;
constexpr uint64_t RANK_5 = RANK_1 << 32;
constexpr uint64_t RANK_7 = RANK_1 << 48;
constexpr uint64_t RANK_8 = RANK_1 << 56;

// =============================================================================
// Static Precomputed Attack Tables + BMI2 PEXT Slider Tables + Zobrist Keys
// =============================================================================
struct Tables {
  uint64_t knight_atk[64]{};
  uint64_t king_atk[64]{};
  uint64_t pawn_atk[2][64]{};

  // BMI2 PEXT slider lookup tables (102,400 + 5,248 = 107,648 u64 = 841 KiB, fits in L2!)
  uint64_t rook_mask[64]{};
  uint64_t bishop_mask[64]{};
  uint32_t rook_off[64]{};
  uint32_t bishop_off[64]{};
  std::array<uint64_t, 102400> rook_tbl{};
  std::array<uint64_t, 5248> bishop_tbl{};

  // Castling right mask per square (ANDed on from/to)
  uint8_t castle_mask[64]{};

  // Line & between bitboards (for fast pin / check-evasion / check-detection)
  uint64_t between_bb[64][64]{};
  uint64_t line_bb[64][64]{};

  // Deterministic Zobrist keys (SplitMix64)
  uint64_t z_piece[2][6][64]{};
  uint64_t z_castle[16]{};
  uint64_t z_ep[8]{};
  uint64_t z_side = 0;

  static uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }

  static uint64_t rook_attacks_slow(int sq, uint64_t occ) {
    uint64_t atk = 0;
    const int r0 = sq >> 3, f0 = sq & 7;
    for (int r = r0 + 1; r < 8; ++r) {
      atk |= sq_bb((r << 3) | f0);
      if (occ & sq_bb((r << 3) | f0)) break;
    }
    for (int r = r0 - 1; r >= 0; --r) {
      atk |= sq_bb((r << 3) | f0);
      if (occ & sq_bb((r << 3) | f0)) break;
    }
    for (int f = f0 + 1; f < 8; ++f) {
      atk |= sq_bb((r0 << 3) | f);
      if (occ & sq_bb((r0 << 3) | f)) break;
    }
    for (int f = f0 - 1; f >= 0; --f) {
      atk |= sq_bb((r0 << 3) | f);
      if (occ & sq_bb((r0 << 3) | f)) break;
    }
    return atk;
  }

  static uint64_t bishop_attacks_slow(int sq, uint64_t occ) {
    uint64_t atk = 0;
    const int r0 = sq >> 3, f0 = sq & 7;
    for (int r = r0 + 1, f = f0 + 1; r < 8 && f < 8; ++r, ++f) {
      atk |= sq_bb((r << 3) | f);
      if (occ & sq_bb((r << 3) | f)) break;
    }
    for (int r = r0 + 1, f = f0 - 1; r < 8 && f >= 0; ++r, --f) {
      atk |= sq_bb((r << 3) | f);
      if (occ & sq_bb((r << 3) | f)) break;
    }
    for (int r = r0 - 1, f = f0 + 1; r >= 0 && f < 8; --r, ++f) {
      atk |= sq_bb((r << 3) | f);
      if (occ & sq_bb((r << 3) | f)) break;
    }
    for (int r = r0 - 1, f = f0 - 1; r >= 0 && f >= 0; --r, --f) {
      atk |= sq_bb((r << 3) | f);
      if (occ & sq_bb((r << 3) | f)) break;
    }
    return atk;
  }

  Tables() {
    // 1. Leaper & Pawn attacks
    static constexpr int kNDr[8] = {-2, -2, -1, -1, 1, 1, 2, 2};
    static constexpr int kNDf[8] = {-1, 1, -2, 2, -2, 2, -1, 1};
    for (int sq = 0; sq < 64; ++sq) {
      const int r = sq >> 3, f = sq & 7;
      uint64_t na = 0, ka = 0;
      for (int i = 0; i < 8; ++i) {
        const int nr = r + kNDr[i], nf = f + kNDf[i];
        if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) na |= sq_bb((nr << 3) | nf);
      }
      for (int dr = -1; dr <= 1; ++dr) {
        for (int df = -1; df <= 1; ++df) {
          if (dr == 0 && df == 0) continue;
          const int nr = r + dr, nf = f + df;
          if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) ka |= sq_bb((nr << 3) | nf);
        }
      }
      knight_atk[sq] = na;
      king_atk[sq] = ka;

      uint64_t wp = 0, bp = 0;
      if (r < 7) {
        if (f > 0) wp |= sq_bb(((r + 1) << 3) | (f - 1));
        if (f < 7) wp |= sq_bb(((r + 1) << 3) | (f + 1));
      }
      if (r > 0) {
        if (f > 0) bp |= sq_bb(((r - 1) << 3) | (f - 1));
        if (f < 7) bp |= sq_bb(((r - 1) << 3) | (f + 1));
      }
      pawn_atk[WHITE][sq] = wp;
      pawn_atk[BLACK][sq] = bp;

      castle_mask[sq] = 15;
    }
    castle_mask[0] &= ~CR_WQ;   // a1
    castle_mask[4] &= ~(CR_WK | CR_WQ);  // e1
    castle_mask[7] &= ~CR_WK;   // h1
    castle_mask[56] &= ~CR_BQ;  // a8
    castle_mask[60] &= ~(CR_BK | CR_BQ); // e8
    castle_mask[63] &= ~CR_BK;  // h8

    // 2. BMI2 PEXT slider tables
    uint32_t r_cur = 0, b_cur = 0;
    for (int sq = 0; sq < 64; ++sq) {
      const int r0 = sq >> 3, f0 = sq & 7;
      uint64_t rm = 0;
      for (int r = r0 + 1; r <= 6; ++r) rm |= sq_bb((r << 3) | f0);
      for (int r = r0 - 1; r >= 1; --r) rm |= sq_bb((r << 3) | f0);
      for (int f = f0 + 1; f <= 6; ++f) rm |= sq_bb((r0 << 3) | f);
      for (int f = f0 - 1; f >= 1; --f) rm |= sq_bb((r0 << 3) | f);
      rook_mask[sq] = rm;
      rook_off[sq] = r_cur;
      const uint32_t r_cnt = 1u << popcount(rm);
      for (uint32_t idx = 0; idx < r_cnt; ++idx) {
        const uint64_t occ = _pdep_u64(idx, rm);
        rook_tbl[r_cur + idx] = rook_attacks_slow(sq, occ);
      }
      r_cur += r_cnt;

      uint64_t bm = 0;
      for (int r = r0 + 1, f = f0 + 1; r <= 6 && f <= 6; ++r, ++f) bm |= sq_bb((r << 3) | f);
      for (int r = r0 + 1, f = f0 - 1; r <= 6 && f >= 1; ++r, --f) bm |= sq_bb((r << 3) | f);
      for (int r = r0 - 1, f = f0 + 1; r >= 1 && f <= 6; --r, ++f) bm |= sq_bb((r << 3) | f);
      for (int r = r0 - 1, f = f0 - 1; r >= 1 && f >= 1; --r, --f) bm |= sq_bb((r << 3) | f);
      bishop_mask[sq] = bm;
      bishop_off[sq] = b_cur;
      const uint32_t b_cnt = 1u << popcount(bm);
      for (uint32_t idx = 0; idx < b_cnt; ++idx) {
        const uint64_t occ = _pdep_u64(idx, bm);
        bishop_tbl[b_cur + idx] = bishop_attacks_slow(sq, occ);
      }
      b_cur += b_cnt;
    }

    // 3. Line & between bitboards
    for (int a = 0; a < 64; ++a) {
      for (int b = 0; b < 64; ++b) {
        if (a == b) continue;
        const uint64_t ra = rook_attacks_slow(a, 0);
        const uint64_t ba = bishop_attacks_slow(a, 0);
        if (ra & sq_bb(b)) {
          line_bb[a][b] = (ra & rook_attacks_slow(b, 0)) | sq_bb(a) | sq_bb(b);
          between_bb[a][b] = rook_attacks_slow(a, sq_bb(b)) & rook_attacks_slow(b, sq_bb(a));
        } else if (ba & sq_bb(b)) {
          line_bb[a][b] = (ba & bishop_attacks_slow(b, 0)) | sq_bb(a) | sq_bb(b);
          between_bb[a][b] = bishop_attacks_slow(a, sq_bb(b)) & bishop_attacks_slow(b, sq_bb(a));
        }
      }
    }

    // 4. Zobrist keys
    uint64_t seed = 0x20261224C4E55ULL;
    for (int c = 0; c < 2; ++c)
      for (int p = 0; p < 6; ++p)
        for (int sq = 0; sq < 64; ++sq) z_piece[c][p][sq] = splitmix64(seed);
    for (int i = 0; i < 16; ++i) z_castle[i] = splitmix64(seed);
    for (int i = 0; i < 8; ++i) z_ep[i] = splitmix64(seed);
    z_side = splitmix64(seed);
  }
};

inline const Tables& tbl() {
  static const Tables kTables{};
  return kTables;
}

inline uint64_t pext_u64_compat(uint64_t val, uint64_t mask) noexcept {
#if SPINOR_HAS_BMI2
  return _pext_u64(val, mask);
#else
  uint64_t res = 0ULL;
  uint64_t bb = 1ULL;
  while (mask) {
    const uint64_t lsb = mask & (~mask + 1ULL);
    if (val & lsb) res |= bb;
    mask ^= lsb;
    bb <<= 1;
  }
  return res;
#endif
}

inline uint64_t rook_attacks(int sq, uint64_t occ) {
  const auto& t = tbl();
  return t.rook_tbl[t.rook_off[sq] + pext_u64_compat(occ, t.rook_mask[sq])];
}

inline uint64_t bishop_attacks(int sq, uint64_t occ) {
  const auto& t = tbl();
  return t.bishop_tbl[t.bishop_off[sq] + pext_u64_compat(occ, t.bishop_mask[sq])];
}

inline uint64_t queen_attacks(int sq, uint64_t occ) {
  return rook_attacks(sq, occ) | bishop_attacks(sq, occ);
}

// Undo record for ultra-fast make/unmake in alpha-beta / Perft / QSearch
struct Undo {
  uint64_t hash = 0;
  uint8_t castling = 0;
  int8_t ep_sq = -1;
  uint8_t halfmove = 0;
  PieceType captured = PT_NONE;
};

// =============================================================================
// Position: Compact, trivially copyable (192 bytes) for both MCTS & Alpha-Beta
// =============================================================================
struct Position {
  uint64_t pieces[2][6]{};  // [color][piece_type]
  uint64_t occ[2]{};        // [color]
  uint64_t occ_all = 0;
  uint8_t mailbox[64]{};    // PT_NONE or (piece_type | (color << 3))
  uint64_t hash = 0;
  Color stm = WHITE;
  uint8_t castling = 0;
  int8_t ep_sq = -1;        // target square (e.g. e3=20 or e6=44) or -1
  uint8_t halfmove = 0;
  uint16_t ply = 0;

  static inline uint8_t pack_pc(Color c, PieceType pt) {
    return static_cast<uint8_t>(static_cast<uint8_t>(pt) | (static_cast<uint8_t>(c) << 3));
  }
  static inline PieceType unpack_pt(uint8_t mb) { return static_cast<PieceType>(mb & 7u); }
  static inline Color unpack_col(uint8_t mb) { return static_cast<Color>((mb >> 3) & 1u); }

  void clear() {
    std::memset(pieces, 0, sizeof(pieces));
    occ[0] = occ[1] = occ_all = 0;
    std::memset(mailbox, PT_NONE, sizeof(mailbox));
    hash = 0;
    stm = WHITE;
    castling = 0;
    ep_sq = -1;
    halfmove = 0;
    ply = 0;
  }

  inline void put_piece(Color c, PieceType pt, int sq) {
    const uint64_t b = sq_bb(sq);
    pieces[c][pt] |= b;
    occ[c] |= b;
    occ_all |= b;
    mailbox[sq] = pack_pc(c, pt);
    hash ^= tbl().z_piece[c][pt][sq];
  }

  inline void remove_piece(Color c, PieceType pt, int sq) {
    const uint64_t b = sq_bb(sq);
    pieces[c][pt] ^= b;
    occ[c] ^= b;
    occ_all ^= b;
    mailbox[sq] = PT_NONE;
    hash ^= tbl().z_piece[c][pt][sq];
  }

  inline void move_piece(Color c, PieceType pt, int from, int to) {
    const uint64_t fb = sq_bb(from) | sq_bb(to);
    pieces[c][pt] ^= fb;
    occ[c] ^= fb;
    occ_all ^= fb;
    mailbox[from] = PT_NONE;
    mailbox[to] = pack_pc(c, pt);
    const auto& z = tbl().z_piece[c][pt];
    hash ^= z[from] ^ z[to];
  }

  inline int king_sq(Color c) const { return lsb(pieces[c][PT_KING]); }
  inline PieceType piece_type_at(int sq) const {
    const uint8_t m = mailbox[sq];
    return (m == PT_NONE) ? PT_NONE : unpack_pt(m);
  }
  inline int total_pieces() const { return popcount(occ_all); }

  // Attack query: does `by` attack `sq` under occupancy `occ_mask`?
  inline bool is_attacked_by(int sq, Color by, uint64_t occ_mask) const {
    const auto& t = tbl();
    if (t.pawn_atk[by ^ 1][sq] & pieces[by][PT_PAWN]) return true;
    if (t.knight_atk[sq] & pieces[by][PT_KNIGHT]) return true;
    if (t.king_atk[sq] & pieces[by][PT_KING]) return true;
    const uint64_t rq = pieces[by][PT_ROOK] | pieces[by][PT_QUEEN];
    if (rq && (rook_attacks(sq, occ_mask) & rq)) return true;
    const uint64_t bq = pieces[by][PT_BISHOP] | pieces[by][PT_QUEEN];
    if (bq && (bishop_attacks(sq, occ_mask) & bq)) return true;
    return false;
  }

  inline bool is_attacked_by(int sq, Color by) const { return is_attacked_by(sq, by, occ_all); }
  inline bool in_check(Color c) const { return is_attacked_by(king_sq(c), static_cast<Color>(c ^ 1)); }
  inline bool in_check() const { return in_check(stm); }

  // All attackers (both colors) to `sq` under `occ_mask` (for SEE!)
  inline uint64_t attackers_to(int sq, uint64_t occ_mask) const {
    const auto& t = tbl();
    const uint64_t rq = pieces[WHITE][PT_ROOK] | pieces[BLACK][PT_ROOK] |
                        pieces[WHITE][PT_QUEEN] | pieces[BLACK][PT_QUEEN];
    const uint64_t bq = pieces[WHITE][PT_BISHOP] | pieces[BLACK][PT_BISHOP] |
                        pieces[WHITE][PT_QUEEN] | pieces[BLACK][PT_QUEEN];
    return (t.pawn_atk[BLACK][sq] & pieces[WHITE][PT_PAWN]) |
           (t.pawn_atk[WHITE][sq] & pieces[BLACK][PT_PAWN]) |
           (t.knight_atk[sq] & (pieces[WHITE][PT_KNIGHT] | pieces[BLACK][PT_KNIGHT])) |
           (t.king_atk[sq] & (pieces[WHITE][PT_KING] | pieces[BLACK][PT_KING])) |
           (rook_attacks(sq, occ_mask) & rq) |
           (bishop_attacks(sq, occ_mask) & bq);
  }

  // Exact legal en-passant check (matches python-chess board.has_legal_en_passant())
  inline bool has_legal_ep() const {
    if (ep_sq < 0) return false;
    const Color us = stm;
    const Color them = static_cast<Color>(us ^ 1);
    const auto& t = tbl();
    uint64_t ep_pawns = t.pawn_atk[them][ep_sq] & pieces[us][PT_PAWN];
    if (!ep_pawns) return false;
    const int ksq = king_sq(us);
    const int cap_sq = (us == WHITE) ? (ep_sq - 8) : (ep_sq + 8);
    while (ep_pawns) {
      const int from = pop_lsb(ep_pawns);
      const uint64_t occ_after = (occ_all ^ sq_bb(from) ^ sq_bb(cap_sq)) | sq_bb(ep_sq);
      // After EP, only sliders can newly reveal check to our king (or existing non-slider check must be gone)
      if (!is_attacked_by(ksq, them, occ_after)) {
        // Wait: if cap_sq was checking us (e.g. pawn check), removing cap_sq stops it;
        // is_attacked_by uses pieces[them][PT_PAWN] which still includes cap_sq bit, so exclude cap_sq!
        const uint64_t pawn_chk = t.pawn_atk[us][ksq] & (pieces[them][PT_PAWN] ^ sq_bb(cap_sq));
        if (pawn_chk) continue;
        if (t.knight_atk[ksq] & pieces[them][PT_KNIGHT]) continue;
        if (t.king_atk[ksq] & pieces[them][PT_KING]) continue;
        const uint64_t rq = pieces[them][PT_ROOK] | pieces[them][PT_QUEEN];
        if (rq && (rook_attacks(ksq, occ_after) & rq)) continue;
        const uint64_t bq = pieces[them][PT_BISHOP] | pieces[them][PT_QUEEN];
        if (bq && (bishop_attacks(ksq, occ_after) & bq)) continue;
        return true;
      } else {
        // Re-check explicitly excluding cap_sq pawn (in case the double-pushed pawn itself gave check!)
        const uint64_t pawn_chk = t.pawn_atk[us][ksq] & (pieces[them][PT_PAWN] ^ sq_bb(cap_sq));
        if (pawn_chk) continue;
        if (t.knight_atk[ksq] & pieces[them][PT_KNIGHT]) continue;
        if (t.king_atk[ksq] & pieces[them][PT_KING]) continue;
        const uint64_t rq = pieces[them][PT_ROOK] | pieces[them][PT_QUEEN];
        if (rq && (rook_attacks(ksq, occ_after) & rq)) continue;
        const uint64_t bq = pieces[them][PT_BISHOP] | pieces[them][PT_QUEEN];
        if (bq && (bishop_attacks(ksq, occ_after) & bq)) continue;
        return true;
      }
    }
    return false;
  }

  // Exact insufficient material (K vs K, K+N vs K, K+B vs K, K+B vs K+B same color)
  inline bool is_insufficient_material() const {
    if (pieces[WHITE][PT_PAWN] | pieces[BLACK][PT_PAWN] |
        pieces[WHITE][PT_ROOK] | pieces[BLACK][PT_ROOK] |
        pieces[WHITE][PT_QUEEN] | pieces[BLACK][PT_QUEEN]) {
      return false;
    }
    const int n_all = popcount(occ_all);
    if (n_all <= 3) return true;  // K vs K, KN vs K, KB vs K
    if (n_all == 4 && pieces[WHITE][PT_BISHOP] && pieces[BLACK][PT_BISHOP]) {
      constexpr uint64_t DARK_SQ = 0xAA55AA55AA55AA55ULL;
      const bool wb_dark = (pieces[WHITE][PT_BISHOP] & DARK_SQ) != 0;
      const bool bb_dark = (pieces[BLACK][PT_BISHOP] & DARK_SQ) != 0;
      return wb_dark == bb_dark;
    }
    return false;
  }

  // ===========================================================================
  // Exact Legal Move Generation (Checkers + Pinned Bitboards -> 0 make/unmake!)
  // ===========================================================================
  void generate_legal(MoveList& list) const {
    list.count = 0;
    const Color us = stm;
    const Color them = static_cast<Color>(us ^ 1);
    const auto& t = tbl();
    const int ksq = king_sq(us);
    const uint64_t us_occ = occ[us];
    const uint64_t them_occ = occ[them];
    const uint64_t all = occ_all;

    // 1. Checkers & Pinned pieces
    const uint64_t opp_rq = pieces[them][PT_ROOK] | pieces[them][PT_QUEEN];
    const uint64_t opp_bq = pieces[them][PT_BISHOP] | pieces[them][PT_QUEEN];

    uint64_t checkers = (t.pawn_atk[us][ksq] & pieces[them][PT_PAWN]) |
                        (t.knight_atk[ksq] & pieces[them][PT_KNIGHT]) |
                        (rook_attacks(ksq, all) & opp_rq) |
                        (bishop_attacks(ksq, all) & opp_bq);

    // Pinned pieces: friendly pieces on ray between our king and an enemy sniper
    uint64_t pinned = 0;
    uint64_t snipers = (rook_attacks(ksq, them_occ) & opp_rq) |
                       (bishop_attacks(ksq, them_occ) & opp_bq);
    while (snipers) {
      const int ssq = pop_lsb(snipers);
      const uint64_t btw = t.between_bb[ksq][ssq] & us_occ;
      if (btw && !(btw & (btw - 1))) {  // popcount(btw) == 1
        pinned |= btw;
      }
    }

    // 2. King moves (always legal iff target square is not attacked with king removed)
    const uint64_t occ_no_king = all ^ sq_bb(ksq);
    uint64_t k_moves = t.king_atk[ksq] & ~us_occ;
    while (k_moves) {
      const int to = pop_lsb(k_moves);
      if (!is_attacked_by(to, them, occ_no_king)) {
        list.push(Move(ksq, to, (them_occ & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
      }
    }

    // Double check: ONLY king moves are legal!
    const int n_checkers = popcount(checkers);
    if (n_checkers >= 2) return;

    // Target mask for non-king moves: if in single check, must capture checker or block ray
    uint64_t target_mask = ~0ULL;
    if (n_checkers == 1) {
      const int csq = lsb(checkers) & 63;
      target_mask = checkers | t.between_bb[ksq & 63][csq];
    }

    // 3. Castling (only when not in check)
    if (n_checkers == 0) {
      if (us == WHITE) {
        if ((castling & CR_WK) && !(all & ((1ULL << 5) | (1ULL << 6)))) {
          if (!is_attacked_by(5, BLACK) && !is_attacked_by(6, BLACK)) {
            list.push(Move(4, 6, MF_OO));
          }
        }
        if ((castling & CR_WQ) && !(all & ((1ULL << 1) | (1ULL << 2) | (1ULL << 3)))) {
          if (!is_attacked_by(3, BLACK) && !is_attacked_by(2, BLACK)) {
            list.push(Move(4, 2, MF_OOO));
          }
        }
      } else {
        if ((castling & CR_BK) && !(all & ((1ULL << 61) | (1ULL << 62)))) {
          if (!is_attacked_by(61, WHITE) && !is_attacked_by(62, WHITE)) {
            list.push(Move(60, 62, MF_OO));
          }
        }
        if ((castling & CR_BQ) && !(all & ((1ULL << 57) | (1ULL << 58) | (1ULL << 59)))) {
          if (!is_attacked_by(59, WHITE) && !is_attacked_by(58, WHITE)) {
            list.push(Move(60, 58, MF_OOO));
          }
        }
      }
    }

    // Helper for adding 4 promotions
    auto add_promos = [&](int from, int to, bool cap) {
      if (cap) {
        list.push(Move(from, to, MF_CAP_PROMO_Q));
        list.push(Move(from, to, MF_CAP_PROMO_R));
        list.push(Move(from, to, MF_CAP_PROMO_B));
        list.push(Move(from, to, MF_CAP_PROMO_N));
      } else {
        list.push(Move(from, to, MF_PROMO_Q));
        list.push(Move(from, to, MF_PROMO_R));
        list.push(Move(from, to, MF_PROMO_B));
        list.push(Move(from, to, MF_PROMO_N));
      }
    };

    // 4. Pawns
    uint64_t pawns = pieces[us][PT_PAWN];
    const uint64_t empty = ~all;
    const uint64_t promo_rank = (us == WHITE) ? RANK_7 : RANK_2;
    const uint64_t start_rank = (us == WHITE) ? RANK_2 : RANK_7;
    const int push_dir = (us == WHITE) ? 8 : -8;

    while (pawns) {
      const int from = pop_lsb(pawns);
      const bool is_pinned = (pinned & sq_bb(from)) != 0;
      const uint64_t pin_mask = is_pinned ? t.line_bb[ksq][from] : ~0ULL;
      const bool on_promo = (sq_bb(from) & promo_rank) != 0;

      // Single & double push
      const int to1 = from + push_dir;
      if (empty & sq_bb(to1)) {
        if ((target_mask & pin_mask) & sq_bb(to1)) {
          if (on_promo) add_promos(from, to1, false);
          else list.push(Move(from, to1, MF_QUIET));
        }
        if (sq_bb(from) & start_rank) {
          const int to2 = to1 + push_dir;
          if ((empty & sq_bb(to2)) && ((target_mask & pin_mask) & sq_bb(to2))) {
            list.push(Move(from, to2, MF_DOUBLE_PUSH));
          }
        }
      }

      // Captures
      uint64_t caps = t.pawn_atk[us][from] & them_occ & target_mask & pin_mask;
      while (caps) {
        const int to = pop_lsb(caps);
        if (on_promo) add_promos(from, to, true);
        else list.push(Move(from, to, MF_CAPTURE));
      }

      // En-passant capture (explicit horizontal-pin / check verification!)
      if (ep_sq >= 0 && (t.pawn_atk[us][from] & sq_bb(ep_sq))) {
        const int cap_sq = ep_sq - push_dir;
        const uint64_t occ_after = (all ^ sq_bb(from) ^ sq_bb(cap_sq)) | sq_bb(ep_sq);
        const uint64_t p_chk = t.pawn_atk[us][ksq] & (pieces[them][PT_PAWN] ^ sq_bb(cap_sq));
        const bool ok = !p_chk &&
                        !(t.knight_atk[ksq] & pieces[them][PT_KNIGHT]) &&
                        !(t.king_atk[ksq] & pieces[them][PT_KING]) &&
                        !(rook_attacks(ksq, occ_after) & opp_rq) &&
                        !(bishop_attacks(ksq, occ_after) & opp_bq);
        if (ok) list.push(Move(from, ep_sq, MF_EP_CAPTURE));
      }
    }

    // 5. Knights (pinned knight can NEVER move!)
    uint64_t knights = pieces[us][PT_KNIGHT] & ~pinned;
    while (knights) {
      const int from = pop_lsb(knights);
      uint64_t atk = t.knight_atk[from] & ~us_occ & target_mask;
      while (atk) {
        const int to = pop_lsb(atk);
        list.push(Move(from, to, (them_occ & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
      }
    }

    // 6. Bishops
    uint64_t bishops = pieces[us][PT_BISHOP];
    while (bishops) {
      const int from = pop_lsb(bishops);
      const uint64_t pin_mask = (pinned & sq_bb(from)) ? t.line_bb[ksq][from] : ~0ULL;
      uint64_t atk = bishop_attacks(from, all) & ~us_occ & target_mask & pin_mask;
      while (atk) {
        const int to = pop_lsb(atk);
        list.push(Move(from, to, (them_occ & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
      }
    }

    // 7. Rooks
    uint64_t rooks = pieces[us][PT_ROOK];
    while (rooks) {
      const int from = pop_lsb(rooks);
      const uint64_t pin_mask = (pinned & sq_bb(from)) ? t.line_bb[ksq][from] : ~0ULL;
      uint64_t atk = rook_attacks(from, all) & ~us_occ & target_mask & pin_mask;
      while (atk) {
        const int to = pop_lsb(atk);
        list.push(Move(from, to, (them_occ & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
      }
    }

    // 8. Queens
    uint64_t queens = pieces[us][PT_QUEEN];
    while (queens) {
      const int from = pop_lsb(queens);
      const uint64_t pin_mask = (pinned & sq_bb(from)) ? t.line_bb[ksq][from] : ~0ULL;
      uint64_t atk = queen_attacks(from, all) & ~us_occ & target_mask & pin_mask;
      while (atk) {
        const int to = pop_lsb(atk);
        list.push(Move(from, to, (them_occ & sq_bb(to)) ? MF_CAPTURE : MF_QUIET));
      }
    }
  }

  // Generate only tactical moves (captures + queen promotions; all evasions if in check)
  void generate_tactical(MoveList& list) const {
    if (in_check()) {
      generate_legal(list);
      return;
    }
    MoveList all_mvs;
    generate_legal(all_mvs);
    list.count = 0;
    for (int i = 0; i < all_mvs.count; ++i) {
      const Move m = all_mvs[i];
      if (m.is_capture() || (m.is_promo() && m.promo_piece() == PT_QUEEN)) {
        list.push(m);
      }
    }
  }

  inline bool has_any_legal_move() const {
    MoveList tmp;
    generate_legal(tmp);
    return tmp.count > 0;
  }

  // ===========================================================================
  // Ultra-Fast Make / Unmake Move
  // ===========================================================================
  inline void make_move(Move m, Undo& u) {
    const auto& t = tbl();
    u.hash = hash;
    u.castling = castling;
    u.ep_sq = ep_sq;
    u.halfmove = halfmove;
    u.captured = PT_NONE;

    const Color us = stm;
    const Color them = static_cast<Color>(us ^ 1);
    const int from = m.from();
    const int to = m.to();
    const uint16_t fl = m.flags();
    const PieceType pt = unpack_pt(mailbox[from]);

    if (ep_sq >= 0) {
      hash ^= t.z_ep[ep_sq & 7];
      ep_sq = -1;
    }

    hash ^= t.z_castle[castling];
    castling &= t.castle_mask[from] & t.castle_mask[to];
    hash ^= t.z_castle[castling];

    ++halfmove;
    if (pt == PT_PAWN) halfmove = 0;

    if (fl == MF_EP_CAPTURE) {
      const int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
      u.captured = PT_PAWN;
      remove_piece(them, PT_PAWN, cap_sq);
      move_piece(us, PT_PAWN, from, to);
      halfmove = 0;
    } else if (fl == MF_OO) {
      move_piece(us, PT_KING, from, to);
      if (us == WHITE) move_piece(WHITE, PT_ROOK, 7, 5);
      else move_piece(BLACK, PT_ROOK, 63, 61);
    } else if (fl == MF_OOO) {
      move_piece(us, PT_KING, from, to);
      if (us == WHITE) move_piece(WHITE, PT_ROOK, 0, 3);
      else move_piece(BLACK, PT_ROOK, 56, 59);
    } else {
      if (m.is_capture()) {
        u.captured = unpack_pt(mailbox[to]);
        remove_piece(them, u.captured, to);
        halfmove = 0;
      }
      if (m.is_promo()) {
        remove_piece(us, PT_PAWN, from);
        put_piece(us, m.promo_piece(), to);
      } else {
        move_piece(us, pt, from, to);
        if (fl == MF_DOUBLE_PUSH) {
          ep_sq = static_cast<int8_t>((from + to) >> 1);
          hash ^= t.z_ep[ep_sq & 7];
        }
      }
    }

    stm = them;
    hash ^= t.z_side;
    ++ply;
  }

  inline void unmake_move(Move m, const Undo& u) {
    --ply;
    stm = static_cast<Color>(stm ^ 1);
    const Color us = stm;
    const Color them = static_cast<Color>(us ^ 1);
    const int from = m.from();
    const int to = m.to();
    const uint16_t fl = m.flags();

    if (fl == MF_EP_CAPTURE) {
      const int cap_sq = (us == WHITE) ? (to - 8) : (to + 8);
      move_piece(us, PT_PAWN, to, from);
      put_piece(them, PT_PAWN, cap_sq);
    } else if (fl == MF_OO) {
      move_piece(us, PT_KING, to, from);
      if (us == WHITE) move_piece(WHITE, PT_ROOK, 5, 7);
      else move_piece(BLACK, PT_ROOK, 61, 63);
    } else if (fl == MF_OOO) {
      move_piece(us, PT_KING, to, from);
      if (us == WHITE) move_piece(WHITE, PT_ROOK, 3, 0);
      else move_piece(BLACK, PT_ROOK, 59, 56);
    } else {
      if (m.is_promo()) {
        remove_piece(us, m.promo_piece(), to);
        put_piece(us, PT_PAWN, from);
      } else {
        const PieceType pt = unpack_pt(mailbox[to]);
        move_piece(us, pt, to, from);
      }
      if (u.captured != PT_NONE) {
        put_piece(them, u.captured, to);
      }
    }

    castling = u.castling;
    ep_sq = u.ep_sq;
    halfmove = u.halfmove;
    hash = u.hash;
  }

  inline void make_null_move(Undo& u) {
    u.hash = hash;
    u.castling = castling;
    u.ep_sq = ep_sq;
    u.halfmove = halfmove;
    u.captured = PT_NONE;
    if (ep_sq >= 0) {
      hash ^= tbl().z_ep[ep_sq & 7];
      ep_sq = -1;
    }
    stm = static_cast<Color>(stm ^ 1);
    hash ^= tbl().z_side;
    ++ply;
  }

  inline void unmake_null_move(const Undo& u) {
    --ply;
    stm = static_cast<Color>(stm ^ 1);
    ep_sq = u.ep_sq;
    castling = u.castling;
    halfmove = u.halfmove;
    hash = u.hash;
  }

  // Exact fast 1-ply checkmate detector (tests only checking moves, returns null Move if none)
  Move find_mate_in_1() {
    MoveList mvs;
    generate_legal(mvs);
    const Color them = static_cast<Color>(stm ^ 1);
    Undo u;
    for (int i = 0; i < mvs.count; ++i) {
      make_move(mvs[i], u);
      const bool chk = in_check(them);
      bool is_mate = false;
      if (chk) {
        MoveList replies;
        generate_legal(replies);
        is_mate = (replies.count == 0);
      }
      unmake_move(mvs[i], u);
      if (is_mate) return mvs[i];
    }
    return Move{};
  }

  // ===========================================================================
  // Exact 18x8x8 CHW Canonical Board Encoder (uint8_t or float)
  // Canonical 8x8 CHW board encoder layout (zero rules in planes):
  //   0..5   : my  [P, N, B, R, Q, K]
  //   6..11  : opp [P, N, B, R, Q, K]
  //   12     : empty squares
  //   13..16 : broadcast 1 across all 64 squares for [my_OO, my_OOO, opp_OO, opp_OOO]
  //   17     : single 1 at canonical ep_square iff legal en-passant exists, else 0
  // ===========================================================================
  void encode_planes_u8(uint8_t* dst) const {
    std::memset(dst, 0, 1152);
    const Color my = stm;
    const uint64_t empty = ~occ_all;

    if (my == WHITE) {
      for (int pt = 0; pt < 6; ++pt) {
        uint64_t bb = pieces[WHITE][pt];
        uint8_t* p = dst + pt * 64;
        while (bb) p[pop_lsb(bb)] = 1;
        bb = pieces[BLACK][pt];
        p = dst + (pt + 6) * 64;
        while (bb) p[pop_lsb(bb)] = 1;
      }
      uint64_t eb = empty;
      uint8_t* pe = dst + 12 * 64;
      while (eb) pe[pop_lsb(eb)] = 1;

      if (castling & CR_WK) std::memset(dst + 13 * 64, 1, 64);
      if (castling & CR_WQ) std::memset(dst + 14 * 64, 1, 64);
      if (castling & CR_BK) std::memset(dst + 15 * 64, 1, 64);
      if (castling & CR_BQ) std::memset(dst + 16 * 64, 1, 64);
    } else {
      for (int pt = 0; pt < 6; ++pt) {
        uint64_t bb = pieces[BLACK][pt];
        uint8_t* p = dst + pt * 64;
        while (bb) p[pop_lsb(bb) ^ 56] = 1;
        bb = pieces[WHITE][pt];
        p = dst + (pt + 6) * 64;
        while (bb) p[pop_lsb(bb) ^ 56] = 1;
      }
      uint64_t eb = empty;
      uint8_t* pe = dst + 12 * 64;
      while (eb) pe[pop_lsb(eb) ^ 56] = 1;

      if (castling & CR_BK) std::memset(dst + 13 * 64, 1, 64);
      if (castling & CR_BQ) std::memset(dst + 14 * 64, 1, 64);
      if (castling & CR_WK) std::memset(dst + 15 * 64, 1, 64);
      if (castling & CR_WQ) std::memset(dst + 16 * 64, 1, 64);
    }

    if (ep_sq >= 0 && has_legal_ep()) {
      const int canon_ep = (my == WHITE) ? ep_sq : (ep_sq ^ 56);
      dst[17 * 64 + canon_ep] = 1;
    }
  }

  void encode_planes_f32(float* dst) const {
    uint8_t tmp[1152];
    encode_planes_u8(tmp);
    for (int i = 0; i < 1152; ++i) dst[i] = static_cast<float>(tmp[i]);
  }

  // ===========================================================================
  // FEN & UCI Parsing / Serialization
  // ===========================================================================
  bool set_fen(std::string_view fen) {
    clear();
    size_t i = 0;
    const size_t n = fen.size();
    int r = 7, f = 0;
    while (i < n && fen[i] != ' ') {
      const char ch = fen[i++];
      if (ch == '/') {
        --r;
        f = 0;
      } else if (ch >= '1' && ch <= '8') {
        f += (ch - '0');
      } else {
        Color c = (ch >= 'a' && ch <= 'z') ? BLACK : WHITE;
        const char lo = (c == BLACK) ? ch : static_cast<char>(ch + ('a' - 'A'));
        PieceType pt = PT_NONE;
        switch (lo) {
          case 'p': pt = PT_PAWN; break;
          case 'n': pt = PT_KNIGHT; break;
          case 'b': pt = PT_BISHOP; break;
          case 'r': pt = PT_ROOK; break;
          case 'q': pt = PT_QUEEN; break;
          case 'k': pt = PT_KING; break;
          default: return false;
        }
        if (r < 0 || r > 7 || f < 0 || f > 7) return false;
        put_piece(c, pt, (r << 3) | f);
        ++f;
      }
    }
    while (i < n && fen[i] == ' ') ++i;
    if (i < n) {
      stm = (fen[i] == 'b') ? BLACK : WHITE;
      ++i;
    }
    while (i < n && fen[i] == ' ') ++i;
    castling = 0;
    while (i < n && fen[i] != ' ') {
      switch (fen[i++]) {
        case 'K': castling |= CR_WK; break;
        case 'Q': castling |= CR_WQ; break;
        case 'k': castling |= CR_BK; break;
        case 'q': castling |= CR_BQ; break;
        default: break;
      }
    }
    while (i < n && fen[i] == ' ') ++i;
    ep_sq = -1;
    if (i < n && fen[i] != '-') {
      if (i + 1 < n && fen[i] >= 'a' && fen[i] <= 'h' && fen[i + 1] >= '1' && fen[i + 1] <= '8') {
        ep_sq = static_cast<int8_t>(((fen[i + 1] - '1') << 3) | (fen[i] - 'a'));
        i += 2;
      }
    } else if (i < n) {
      ++i;
    }
    while (i < n && fen[i] == ' ') ++i;
    halfmove = 0;
    while (i < n && fen[i] >= '0' && fen[i] <= '9') {
      halfmove = static_cast<uint8_t>(halfmove * 10 + (fen[i++] - '0'));
    }
    while (i < n && fen[i] == ' ') ++i;
    int fullmove = 1;
    if (i < n && fen[i] >= '0' && fen[i] <= '9') {
      fullmove = 0;
      while (i < n && fen[i] >= '0' && fen[i] <= '9') {
        fullmove = fullmove * 10 + (fen[i++] - '0');
      }
    }
    ply = static_cast<uint16_t>(std::max(0, (fullmove - 1) * 2 + (stm == BLACK ? 1 : 0)));

    // Finalize Zobrist hash with castling, ep, side
    const auto& t = tbl();
    hash ^= t.z_castle[castling];
    if (ep_sq >= 0) hash ^= t.z_ep[ep_sq & 7];
    if (stm == BLACK) hash ^= t.z_side;
    return true;
  }

  void set_startpos() {
    set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
  }

  std::string to_fen() const {
    static constexpr char kPc[2][6] = {
        {'P', 'N', 'B', 'R', 'Q', 'K'},
        {'p', 'n', 'b', 'r', 'q', 'k'},
    };
    std::string out;
    out.reserve(96);
    for (int r = 7; r >= 0; --r) {
      int empty_run = 0;
      for (int f = 0; f < 8; ++f) {
        const uint8_t m = mailbox[(r << 3) | f];
        if (m == PT_NONE) {
          ++empty_run;
        } else {
          if (empty_run) {
            out.push_back(static_cast<char>('0' + empty_run));
            empty_run = 0;
          }
          out.push_back(kPc[unpack_col(m)][unpack_pt(m)]);
        }
      }
      if (empty_run) out.push_back(static_cast<char>('0' + empty_run));
      if (r > 0) out.push_back('/');
    }
    out.push_back(' ');
    out.push_back(stm == WHITE ? 'w' : 'b');
    out.push_back(' ');
    if (castling == 0) {
      out.push_back('-');
    } else {
      if (castling & CR_WK) out.push_back('K');
      if (castling & CR_WQ) out.push_back('Q');
      if (castling & CR_BK) out.push_back('k');
      if (castling & CR_BQ) out.push_back('q');
    }
    out.push_back(' ');
    if (ep_sq < 0) {
      out.push_back('-');
    } else {
      out.push_back(static_cast<char>('a' + (ep_sq & 7)));
      out.push_back(static_cast<char>('1' + (ep_sq >> 3)));
    }
    out.push_back(' ');
    out += std::to_string(halfmove);
    out.push_back(' ');
    out += std::to_string((ply / 2) + 1);
    return out;
  }

  // Parse UCI move against current legal moves
  Move parse_uci(std::string_view uci) const {
    if (uci.size() < 4) return Move{};
    const int f = (uci[0] - 'a') + ((uci[1] - '1') << 3);
    const int t = (uci[2] - 'a') + ((uci[3] - '1') << 3);
    PieceType pr = PT_NONE;
    if (uci.size() >= 5) {
      switch (uci[4]) {
        case 'q': case 'Q': pr = PT_QUEEN; break;
        case 'r': case 'R': pr = PT_ROOK; break;
        case 'b': case 'B': pr = PT_BISHOP; break;
        case 'n': case 'N': pr = PT_KNIGHT; break;
        default: break;
      }
    }
    MoveList mvs;
    generate_legal(mvs);
    for (int i = 0; i < mvs.count; ++i) {
      if (mvs[i].from() == f && mvs[i].to() == t && mvs[i].promo_piece() == pr) {
        return mvs[i];
      }
    }
    return Move{};
  }
};

// Recursive Perft for exact movegen verification
inline uint64_t perft(Position& pos, int depth) {
  MoveList mvs;
  pos.generate_legal(mvs);
  if (depth == 1) return static_cast<uint64_t>(mvs.count);
  if (depth == 0) return 1ULL;
  uint64_t nodes = 0;
  Undo u;
  for (int i = 0; i < mvs.count; ++i) {
    pos.make_move(mvs[i], u);
    nodes += perft(pos, depth - 1);
    pos.unmake_move(mvs[i], u);
  }
  return nodes;
}

}  // namespace chess_turbo
