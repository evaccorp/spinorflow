#pragma once

// =============================================================================
// Go 9x9 Bitboard Engine (Chinese / Tromp-Taylor, Simple-Ko, Forbid-Suicide)
// Canonical zero-rule 4-plane CHW encoding (C_in=4, R=9, C=9, n_actions=82):
//   c=0: my stones
//   c=1: opp stones
//   c=2: empty squares
//   c=3: simple-ko banned square (1 on single ko point if any, else 0)
// Action mapping: 0..80 = r*9 + c (r=9-gtp_row, c=ABCDEFGHJ), 81 = PASS.
// Built for zero-allocation C++20 MCTS & tactical reading in spinor_turbo.
// =============================================================================

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <string>

namespace go9_turbo {

#if defined(__SIZEOF_INT128__)
using u128 = unsigned __int128;
#else
struct u128 {
  uint64_t lo = 0ULL;
  uint64_t hi = 0ULL;

  constexpr u128() noexcept = default;
  constexpr u128(uint64_t v) noexcept : lo(v), hi(0ULL) {}
  constexpr u128(uint64_t l, uint64_t h) noexcept : lo(l), hi(h) {}

  constexpr explicit operator bool() const noexcept { return (lo | hi) != 0ULL; }
  constexpr explicit operator uint64_t() const noexcept { return lo; }

  friend constexpr bool operator==(u128 a, u128 b) noexcept { return a.lo == b.lo && a.hi == b.hi; }
  friend constexpr bool operator!=(u128 a, u128 b) noexcept { return !(a == b); }
  friend constexpr bool operator<(u128 a, u128 b) noexcept {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
  }
  friend constexpr bool operator>(u128 a, u128 b) noexcept { return b < a; }
  friend constexpr bool operator<=(u128 a, u128 b) noexcept { return !(b < a); }
  friend constexpr bool operator>=(u128 a, u128 b) noexcept { return !(a < b); }

  constexpr u128 operator~() const noexcept { return u128{~lo, ~hi}; }
  friend constexpr u128 operator|(u128 a, u128 b) noexcept { return u128{a.lo | b.lo, a.hi | b.hi}; }
  friend constexpr u128 operator&(u128 a, u128 b) noexcept { return u128{a.lo & b.lo, a.hi & b.hi}; }
  friend constexpr u128 operator^(u128 a, u128 b) noexcept { return u128{a.lo ^ b.lo, a.hi ^ b.hi}; }
  constexpr u128& operator|=(u128 b) noexcept { lo |= b.lo; hi |= b.hi; return *this; }
  constexpr u128& operator&=(u128 b) noexcept { lo &= b.lo; hi &= b.hi; return *this; }
  constexpr u128& operator^=(u128 b) noexcept { lo ^= b.lo; hi ^= b.hi; return *this; }

  friend constexpr u128 operator-(u128 a, u128 b) noexcept {
    const uint64_t rlo = a.lo - b.lo;
    const uint64_t borrow = (a.lo < b.lo) ? 1ULL : 0ULL;
    return u128{rlo, a.hi - b.hi - borrow};
  }

  friend constexpr u128 operator<<(u128 a, int sh) noexcept {
    if (sh <= 0) return a;
    if (sh >= 128) return u128{0ULL, 0ULL};
    if (sh >= 64) return u128{0ULL, a.lo << (sh - 64)};
    return u128{a.lo << sh, (a.hi << sh) | (a.lo >> (64 - sh))};
  }

  friend constexpr u128 operator>>(u128 a, int sh) noexcept {
    if (sh <= 0) return a;
    if (sh >= 128) return u128{0ULL, 0ULL};
    if (sh >= 64) return u128{a.hi >> (sh - 64), 0ULL};
    return u128{(a.lo >> sh) | (a.hi << (64 - sh)), a.hi >> sh};
  }
};
#endif

constexpr int kBoardSize = 9;
constexpr int kNumPoints = 81;
constexpr int kPassAction = 81;
constexpr int kNumActions = 82;
constexpr int kPlaneChannels = 4;
constexpr int kPlaneBytes = kPlaneChannels * kNumPoints;  // 324
constexpr float kDefaultKomi = 7.5f;

constexpr uint8_t kEmpty = 0;
constexpr uint8_t kBlack = 1;
constexpr uint8_t kWhite = 2;

static inline constexpr u128 MakeBoardMask() {
  return (u128(1) << kNumPoints) - 1;
}

static inline constexpr u128 MakeNotColMask(int excluded_col) {
  u128 m = 0;
  for (int r = 0; r < 9; ++r) {
    for (int c = 0; c < 9; ++c) {
      if (c != excluded_col) {
        m |= (u128(1) << (r * 9 + c));
      }
    }
  }
  return m;
}

constexpr u128 kBoardMask = MakeBoardMask();
constexpr u128 kNotCol0 = MakeNotColMask(0);
constexpr u128 kNotCol8 = MakeNotColMask(8);

static inline int Popcount128(u128 x) {
  return std::popcount(static_cast<uint64_t>(x)) +
         std::popcount(static_cast<uint64_t>(x >> 64));
}

static inline int Ctz128(u128 x) {
  const uint64_t lo = static_cast<uint64_t>(x);
  if (lo) return std::countr_zero(lo);
  return 64 + std::countr_zero(static_cast<uint64_t>(x >> 64));
}

static inline u128 Neighbors(u128 m) {
  const u128 north = m >> 9;
  const u128 south = (m << 9) & kBoardMask;
  const u128 west = (m & kNotCol0) >> 1;
  const u128 east = (m & kNotCol8) << 1;
  return north | south | west | east;
}

static inline u128 FloodFill(u128 seed, u128 allowed) {
  u128 g = seed & allowed;
  while (true) {
    const u128 nxt = g | (Neighbors(g) & allowed);
    if (nxt == g) break;
    g = nxt;
  }
  return g;
}

static inline uint64_t SplitMix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// =============================================================================
// Exact 8-Fold D4 Dihedral Symmetry Tables (on 9x9 points 0..80 + PASS 81)
// sym in [0..7]:
//   0: (r, c)       1: (r, 8-c)     2: (8-r, c)     3: (8-r, 8-c)
//   4: (c, r)       5: (c, 8-r)     6: (8-c, r)     7: (8-c, 8-r)
// Note: inv(5) = 6 and inv(6) = 5; all other sym are involutions!
// =============================================================================
constexpr int kD4InvSym[8] = {0, 1, 2, 3, 4, 6, 5, 7};

static inline constexpr int D4MapPoint(int idx, int sym) noexcept {
  if (idx < 0 || idx >= kNumPoints) return idx;
  const int r = idx / 9;
  const int c = idx % 9;
  int rr = r, cc = c;
  switch (sym) {
    case 0: rr = r;     cc = c;     break;
    case 1: rr = r;     cc = 8 - c; break;
    case 2: rr = 8 - r; cc = c;     break;
    case 3: rr = 8 - r; cc = 8 - c; break;
    case 4: rr = c;     cc = r;     break;
    case 5: rr = c;     cc = 8 - r; break;
    case 6: rr = 8 - c; cc = r;     break;
    case 7: rr = 8 - c; cc = 8 - r; break;
    default: break;
  }
  return rr * 9 + cc;
}

static inline constexpr int D4UnmapPoint(int sym_idx, int sym) noexcept {
  return D4MapPoint(sym_idx, kD4InvSym[sym & 7]);
}

static inline constexpr int D4MapAction(int act, int sym) noexcept {
  return (act == kPassAction) ? kPassAction : D4MapPoint(act, sym);
}

static inline constexpr int D4UnmapAction(int sym_act, int sym) noexcept {
  return (sym_act == kPassAction) ? kPassAction : D4UnmapPoint(sym_act, sym);
}

struct Go9State {
  u128 black = 0;
  u128 white = 0;
  int8_t ko_point = -1;
  uint8_t to_move = kBlack;
  uint8_t passes = 0;
  uint8_t _pad = 0;
  uint16_t ply = 0;
  uint16_t _pad2 = 0;

  void Reset() {
    black = 0;
    white = 0;
    ko_point = -1;
    to_move = kBlack;
    passes = 0;
    ply = 0;
  }

  inline bool IsTerminal(int max_ply = 200) const {
    return passes >= 2 || ply >= max_ply;
  }

  inline u128 MyStones() const { return (to_move == kBlack) ? black : white; }
  inline u128 OppStones() const { return (to_move == kBlack) ? white : black; }
  inline u128 EmptyStones() const { return kBoardMask ^ (black | white); }
  inline int EmptyCount() const { return Popcount128(EmptyStones()); }

  inline bool IsLegal(int action) const {
    if (action == kPassAction) return true;
    if (action < 0 || action >= kNumPoints) return false;
    if (action == ko_point) return false;
    const u128 bit = u128(1) << action;
    if ((black | white) & bit) return false;

    const u128 empty = kBoardMask ^ (black | white);
    const u128 adj = Neighbors(bit);
    if (adj & empty) return true;

    const u128 my = (to_move == kBlack) ? black : white;
    const u128 opp = (to_move == kBlack) ? white : black;

    if (adj & my) {
      const u128 chain = FloodFill(bit, my | bit);
      if (Neighbors(chain) & (empty ^ bit)) return true;
    }

    u128 rem_opp = adj & opp;
    while (rem_opp) {
      const int q = Ctz128(rem_opp);
      const u128 och = FloodFill(u128(1) << q, opp);
      rem_opp &= ~och;
      if ((Neighbors(och) & empty) == bit) return true;
    }
    return false;
  }

  inline bool Play(int action, int* out_captured = nullptr) {
    if (out_captured) *out_captured = 0;
    if (action == kPassAction) {
      ko_point = -1;
      passes = (passes < 255) ? uint8_t(passes + 1) : 255;
      to_move = (to_move == kBlack) ? kWhite : kBlack;
      ++ply;
      return true;
    }
    if (action < 0 || action >= kNumPoints) return false;
    if (action == ko_point) return false;
    const u128 bit = u128(1) << action;
    if ((black | white) & bit) return false;

    const u128 my = (to_move == kBlack) ? black : white;
    const u128 opp = (to_move == kBlack) ? white : black;
    const u128 my_new = my | bit;
    const u128 empty_after_place = kBoardMask ^ (my_new | opp);

    u128 captured = 0;
    u128 rem_opp = Neighbors(bit) & opp;
    while (rem_opp) {
      const int q = Ctz128(rem_opp);
      const u128 och = FloodFill(u128(1) << q, opp);
      rem_opp &= ~och;
      if ((Neighbors(och) & empty_after_place) == 0) {
        captured |= och;
      }
    }

    const u128 opp_new = opp ^ captured;
    const u128 empty_final = kBoardMask ^ (my_new | opp_new);
    const u128 my_chain = FloodFill(bit, my_new);
    const u128 my_libs = Neighbors(my_chain) & empty_final;
    if (my_libs == 0) return false;

    if (out_captured && captured) *out_captured = Popcount128(captured);

    if (to_move == kBlack) {
      black = my_new;
      white = opp_new;
    } else {
      white = my_new;
      black = opp_new;
    }

    if (captured != 0 && (captured & (captured - 1)) == 0 &&
        my_chain == bit && (my_libs & (my_libs - 1)) == 0) {
      ko_point = static_cast<int8_t>(Ctz128(captured));
    } else {
      ko_point = -1;
    }

    passes = 0;
    to_move = (to_move == kBlack) ? kWhite : kBlack;
    ++ply;
    return true;
  }

  inline void LegalMask(uint64_t mask[2]) const {
    uint64_t m1 = (1ULL << (kPassAction - 64));
    const u128 empty = kBoardMask ^ (black | white);
    const u128 my = (to_move == kBlack) ? black : white;
    const u128 opp = (to_move == kBlack) ? white : black;

    u128 fast_legal = empty & Neighbors(empty);
    if (ko_point >= 0) fast_legal &= ~(u128(1) << ko_point);

    u128 check = empty ^ fast_legal;
    if (ko_point >= 0) check &= ~(u128(1) << ko_point);

    u128 legal = fast_legal;
    while (check) {
      const int a = Ctz128(check);
      check &= (check - 1);
      const u128 bit = u128(1) << a;
      const u128 adj = Neighbors(bit);
      bool ok = false;
      if (adj & my) {
        const u128 chain = FloodFill(bit, my | bit);
        if (Neighbors(chain) & (empty ^ bit)) ok = true;
      }
      if (!ok) {
        u128 rem_opp = adj & opp;
        while (rem_opp) {
          const int q = Ctz128(rem_opp);
          const u128 och = FloodFill(u128(1) << q, opp);
          rem_opp &= ~och;
          if ((Neighbors(och) & empty) == bit) {
            ok = true;
            break;
          }
        }
      }
      if (ok) legal |= bit;
    }

    mask[0] = static_cast<uint64_t>(legal);
    mask[1] = m1 | static_cast<uint64_t>(legal >> 64);
  }

  // Zero-allocation legal move list (returns count in [1..82])
  inline int LegalMoves(uint16_t* out_actions) const {
    uint64_t mask[2];
    LegalMask(mask);
    int n = 0;
    uint64_t m0 = mask[0];
    while (m0) {
      out_actions[n++] = static_cast<uint16_t>(std::countr_zero(m0));
      m0 &= (m0 - 1);
    }
    uint64_t m1 = mask[1];
    while (m1) {
      out_actions[n++] = static_cast<uint16_t>(64 + std::countr_zero(m1));
      m1 &= (m1 - 1);
    }
    return n;
  }

  // Canonical 4-plane CHW encoding (uint8 {0, 1}) — exact match to MGD1 & MGP1!
  inline void EncodePlanesU8(uint8_t* out_324) const {
    std::memset(out_324, 0, kPlaneBytes);
    const u128 my = (to_move == kBlack) ? black : white;
    const u128 opp = (to_move == kBlack) ? white : black;
    const u128 emp = kBoardMask ^ (black | white);

    u128 m = my;
    while (m) {
      const int i = Ctz128(m);
      m &= (m - 1);
      out_324[i] = 1;
    }
    u128 o = opp;
    while (o) {
      const int i = Ctz128(o);
      o &= (o - 1);
      out_324[kNumPoints + i] = 1;
    }
    u128 e = emp;
    while (e) {
      const int i = Ctz128(e);
      e &= (e - 1);
      out_324[2 * kNumPoints + i] = 1;
    }
    if (ko_point >= 0 && ko_point < kNumPoints) {
      out_324[3 * kNumPoints + ko_point] = 1;
    }
  }

  // Canonical 4-plane CHW encoding (float {0.0f, 1.0f})
  inline void EncodePlanesF32(float* out_324) const {
    std::memset(out_324, 0, kPlaneBytes * sizeof(float));
    const u128 my = (to_move == kBlack) ? black : white;
    const u128 opp = (to_move == kBlack) ? white : black;
    const u128 emp = kBoardMask ^ (black | white);

    u128 m = my;
    while (m) {
      const int i = Ctz128(m);
      m &= (m - 1);
      out_324[i] = 1.0f;
    }
    u128 o = opp;
    while (o) {
      const int i = Ctz128(o);
      o &= (o - 1);
      out_324[kNumPoints + i] = 1.0f;
    }
    u128 e = emp;
    while (e) {
      const int i = Ctz128(e);
      e &= (e - 1);
      out_324[2 * kNumPoints + i] = 1.0f;
    }
    if (ko_point >= 0 && ko_point < kNumPoints) {
      out_324[3 * kNumPoints + ko_point] = 1.0f;
    }
  }

  // Canonical 4-plane CHW encoding under D4 symmetry `sym in [0..7]`
  // Point `i` in original coordinates is placed at `D4MapPoint(i, sym)` in output!
  inline void EncodePlanesSymU8(int sym, uint8_t* out_324) const {
    if ((sym & 7) == 0) {
      EncodePlanesU8(out_324);
      return;
    }
    std::memset(out_324, 0, kPlaneBytes);
    const int s = sym & 7;
    const u128 my = (to_move == kBlack) ? black : white;
    const u128 opp = (to_move == kBlack) ? white : black;
    const u128 emp = kBoardMask ^ (black | white);

    u128 m = my;
    while (m) {
      const int i = Ctz128(m);
      m &= (m - 1);
      out_324[D4MapPoint(i, s)] = 1;
    }
    u128 o = opp;
    while (o) {
      const int i = Ctz128(o);
      o &= (o - 1);
      out_324[kNumPoints + D4MapPoint(i, s)] = 1;
    }
    u128 e = emp;
    while (e) {
      const int i = Ctz128(e);
      e &= (e - 1);
      out_324[2 * kNumPoints + D4MapPoint(i, s)] = 1;
    }
    if (ko_point >= 0 && ko_point < kNumPoints) {
      out_324[3 * kNumPoints + D4MapPoint(ko_point, s)] = 1;
    }
  }

  // Exact 64-bit D4 canonical hash of canonical (my, opp, ko_point) — invariant across
  // all 8 D4 reflections/rotations AND color-canonical (side-to-move normalized)!
  // Also returns `out_canon_sym` (symmetry that maps original state -> canonical form).
  inline uint64_t D4CanonHash(int* out_canon_sym = nullptr) const {
    const u128 my = (to_move == kBlack) ? black : white;
    const u128 opp = (to_move == kBlack) ? white : black;

    u128 best_my = 0, best_opp = 0;
    int best_ko = 0;
    int best_sym = 0;
    bool has_best = false;

    for (int sym = 0; sym < 8; ++sym) {
      u128 tm = 0, to = 0;
      u128 m = my;
      while (m) {
        const int i = Ctz128(m);
        m &= (m - 1);
        tm |= (u128(1) << D4MapPoint(i, sym));
      }
      u128 o = opp;
      while (o) {
        const int i = Ctz128(o);
        o &= (o - 1);
        to |= (u128(1) << D4MapPoint(i, sym));
      }
      const int tk = (ko_point >= 0) ? D4MapPoint(ko_point, sym) : -1;

      bool better = !has_best;
      if (!better) {
        if (tm != best_my) better = (tm < best_my);
        else if (to != best_opp) better = (to < best_opp);
        else better = (tk < best_ko);
      }
      if (better) {
        has_best = true;
        best_my = tm;
        best_opp = to;
        best_ko = tk;
        best_sym = sym;
      }
    }

    if (out_canon_sym) *out_canon_sym = best_sym;

    uint64_t h = SplitMix64(static_cast<uint64_t>(best_my) ^ 0x123456789abcdef0ULL);
    h = SplitMix64(h ^ static_cast<uint64_t>(best_my >> 64));
    h = SplitMix64(h ^ static_cast<uint64_t>(best_opp));
    h = SplitMix64(h ^ static_cast<uint64_t>(best_opp >> 64));
    h = SplitMix64(h ^ static_cast<uint64_t>(best_ko + 2));
    return h;
  }

  // Chinese / Tromp-Taylor area score from Black's perspective
  inline float ScoreBlack(float komi = kDefaultKomi) const {
    int b_area = Popcount128(black);
    int w_area = Popcount128(white);
    u128 rem_empty = kBoardMask ^ (black | white);
    while (rem_empty) {
      const int p = Ctz128(rem_empty);
      const u128 comp = FloodFill(u128(1) << p, rem_empty);
      rem_empty ^= comp;
      const u128 border = Neighbors(comp);
      const bool tb = (border & black) != 0;
      const bool tw = (border & white) != 0;
      if (tb && !tw) b_area += Popcount128(comp);
      else if (tw && !tb) w_area += Popcount128(comp);
    }
    return static_cast<float>(b_area - w_area) - komi;
  }

  inline float ScoreToMove(float komi = kDefaultKomi) const {
    const float sb = ScoreBlack(komi);
    return (to_move == kBlack) ? sb : -sb;
  }

  inline uint64_t PositionHash() const {
    uint64_t h = SplitMix64(static_cast<uint64_t>(black) ^ 0x55aa55aa55aa55aaULL);
    h = SplitMix64(h ^ static_cast<uint64_t>(black >> 64));
    h = SplitMix64(h ^ static_cast<uint64_t>(white));
    h = SplitMix64(h ^ static_cast<uint64_t>(white >> 64));
    return h;
  }

  inline uint64_t StateHash() const {
    uint64_t h = PositionHash();
    h = SplitMix64(h ^ (uint64_t(to_move) << 16) ^ (uint64_t(ko_point + 2) << 8) ^ uint64_t(passes));
    return h;
  }

  // Is empty point `a` a true simple 1-point eye for `color`?
  inline bool IsTrueSimpleEye(int a, uint8_t color) const {
    if (a < 0 || a >= kNumPoints) return false;
    const u128 bit = u128(1) << a;
    if ((black | white) & bit) return false;
    const u128 my = (color == kBlack) ? black : white;
    const u128 opp = (color == kBlack) ? white : black;
    const u128 adj = Neighbors(bit);
    if ((adj & my) != adj) return false;
    const int r = a / 9, c = a % 9;
    int opp_diag = 0, off_board = 0;
    constexpr int dr[4] = {-1, -1, 1, 1};
    constexpr int dc[4] = {-1, 1, -1, 1};
    for (int k = 0; k < 4; ++k) {
      const int rr = r + dr[k], cc = c + dc[k];
      if (rr < 0 || rr >= 9 || cc < 0 || cc >= 9) {
        ++off_board;
      } else if (opp & (u128(1) << (rr * 9 + cc))) {
        ++opp_diag;
      }
    }
    if (off_board > 0) return opp_diag == 0;
    return opp_diag <= 1;
  }

  // Chain extraction & liberty bitmask helper
  inline void ChainAndLiberties(int pt, u128& chain_out, u128& libs_out) const {
    const u128 bit = u128(1) << pt;
    const u128 color_stones = (black & bit) ? black : ((white & bit) ? white : u128(0));
    if (!color_stones) {
      chain_out = 0;
      libs_out = 0;
      return;
    }
    chain_out = FloodFill(bit, color_stones);
    libs_out = Neighbors(chain_out) & EmptyStones();
  }
};

static inline int GtpToAction(const std::string& tok) {
  if (tok.empty()) return -1;
  if (tok == "PASS" || tok == "pass" || tok == "Pass") return kPassAction;
  char ch = tok[0];
  if (ch >= 'a' && ch <= 'z') ch = char(ch - 'a' + 'A');
  int c = -1;
  if (ch >= 'A' && ch <= 'H') c = ch - 'A';
  else if (ch == 'J') c = 8;
  else return -1;
  if (tok.size() < 2) return -1;
  int row = tok[1] - '0';
  if (tok.size() > 2 && tok[2] >= '0' && tok[2] <= '9') row = row * 10 + (tok[2] - '0');
  if (row < 1 || row > 9) return -1;
  return (9 - row) * 9 + c;
}

static inline std::string ActionToGtp(int action) {
  if (action == kPassAction) return "PASS";
  if (action < 0 || action >= kNumPoints) return "INVALID";
  static constexpr char kCols[10] = "ABCDEFGHJ";
  std::string s(2, ' ');
  s[0] = kCols[action % 9];
  s[1] = static_cast<char>('0' + (9 - action / 9));
  return s;
}

}  // namespace go9_turbo
