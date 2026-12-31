#pragma once

// =============================================================================
// High-Performance Hex 11x11 Bitboard State & Geometry (C++20, Zero Heap Alloc)
//
// 100% Bit-Exact Coordinate & Rule Parity with KataHex 11x11 & SpinorFlow:
//   - Board: 11x11 (121 cells), sq = r*11 + c, with r = y in [0..10], c = x in [0..10].
//   - GTP Coordinates (exact match to KataHex `Location::toString` / `toAlphabetNumber`):
//       col c in 0..10 -> 'a'..'k' (NOTE: Hex does NOT skip 'i'!), row r in 0..10 -> 1..11.
//       e.g., (r=0,c=0)="a1", (r=0,c=10)="k1", (r=5,c=5)="f6", (r=10,c=10)="k11".
//   - Raw P1 / Black (color 1) connects Top (r=0, row 1) <-> Bottom (r=10, row 11).
//   - Raw P2 / White (color 2) connects Left (c=0, col a) <-> Right (c=10, col k).
//   - Canonical CHW planes (3 * 121 = 363 values):
//       c=0: my stones, c=1: opp stones, c=2: empty.
//     My player ALWAYS connects Top <-> Bottom; Opp ALWAYS connects Left <-> Right.
//     When raw P2 is to move: transpose (r,c) -> (c,r) and swap my/opp!
//   - 6-neighbor hex lattice of (r,c): (-1,0), (-1,+1), (0,+1), (+1,0), (+1,-1), (0,-1).
//
// Performance features:
//   - Exact 121-bit `uint64_t[2]` bitboards (`Bitboard121`: w[0]=0..63, w[1]=64..120)
//     for O(popcount) legal-move iteration, carrier disjointness, and mask ops.
//   - Row-packed 11x uint16_t bitboards (`p1_rows[11]`, `p2_rows[11]`, 11 bits/row)
//     for instant O(1) bitwise flood-fill connectivity verification.
//   - Incremental Union-Find (`parent[125]`) + Zobrist 64-bit hash (`hash`) for
//     O(1) Play(), win detection, and solver transposition table lookup.
// =============================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace hex11_turbo {

constexpr int kN = 11;
constexpr int kCells = 121;
constexpr int kPlanesSize = 3 * kCells;  // 363
constexpr uint16_t kRowMask = 0x07FFu;   // 11 bits per row (cols 0..10)
constexpr uint64_t kHiBoardMask = (1ULL << (kCells - 64)) - 1ULL;  // bits 0..56 (57 cells)

constexpr uint8_t kEdgeTop   = 121;
constexpr uint8_t kEdgeBot   = 122;
constexpr uint8_t kEdgeLeft  = 123;
constexpr uint8_t kEdgeRight = 124;
constexpr uint8_t kEdgeNone  = 125;

// Cyclic clockwise ring of 6 hex neighbors around (r, c):
// 0:(-1,0), 1:(-1,+1), 2:(0,+1), 3:(+1,0), 4:(+1,-1), 5:(0,-1)
// Bit-exact match to KataHex `gamelogic.cpp` (dx,dy) and `hex9_bitboard.h`.
constexpr int kDr[6] = {-1, -1, 0, +1, +1, 0};
constexpr int kDc[6] = {0, +1, +1, 0, -1, -1};

// 6 two-bridge offsets (diagonal-across-two-common-neighbors) corresponding to
// carrier pairs (d, (d+1)%6):
//   d=0: (-1,0)+(-1,+1) -> (-2,+1)
//   d=1: (-1,+1)+(0,+1) -> (-1,+2)
//   d=2: (0,+1)+(+1,0)  -> (+1,+1)
//   d=3: (+1,0)+(+1,-1) -> (+2,-1)
//   d=4: (+1,-1)+(0,-1) -> (+1,-2)
//   d=5: (0,-1)+(-1,0)  -> (-1,-1)
constexpr int kBrDr[6] = {-2, -1, +1, +2, +1, -1};
constexpr int kBrDc[6] = {+1, +2, +1, -1, -2, -1};

// =============================================================================
// Exact 121-Bit `uint64_t[2]` Bitboard Container (`Bitboard121`)
//   w[0]: squares 0..63, w[1]: squares 64..120 (bits 57..63 always 0).
// =============================================================================
struct Bitboard121 {
  uint64_t w[2] = {0ULL, 0ULL};

  constexpr Bitboard121() noexcept = default;
  constexpr Bitboard121(uint64_t lo, uint64_t hi) noexcept : w{lo, hi & kHiBoardMask} {}

  static constexpr Bitboard121 FullMask() noexcept {
    return Bitboard121{~0ULL, kHiBoardMask};
  }

  static constexpr Bitboard121 Single(int sq) noexcept {
    return (sq < 64) ? Bitboard121{1ULL << sq, 0ULL}
                     : Bitboard121{0ULL, 1ULL << (sq - 64)};
  }

  static constexpr Bitboard121 EmptyOf(Bitboard121 p1, Bitboard121 p2) noexcept {
    return Bitboard121{~(p1.w[0] | p2.w[0]), (~(p1.w[1] | p2.w[1])) & kHiBoardMask};
  }

  constexpr void ClearAll() noexcept { w[0] = 0ULL; w[1] = 0ULL; }

  constexpr void Set(int sq) noexcept {
    if (sq < 64) w[0] |= (1ULL << sq);
    else w[1] |= (1ULL << (sq - 64));
  }

  constexpr void Clear(int sq) noexcept {
    if (sq < 64) w[0] &= ~(1ULL << sq);
    else w[1] &= ~(1ULL << (sq - 64));
  }

  constexpr bool Test(int sq) const noexcept {
    return (sq < 64) ? (((w[0] >> sq) & 1ULL) != 0ULL)
                     : (((w[1] >> (sq - 64)) & 1ULL) != 0ULL);
  }

  constexpr bool Any() const noexcept { return (w[0] | w[1]) != 0ULL; }
  constexpr bool None() const noexcept { return (w[0] | w[1]) == 0ULL; }

  inline int PopCount() const noexcept {
    return std::popcount(w[0]) + std::popcount(w[1]);
  }

  // Pops and returns the lowest set square index in [0..120], or -1 if empty.
  inline int PopLsb() noexcept {
    if (w[0] != 0ULL) {
      int idx = std::countr_zero(w[0]);
      w[0] &= (w[0] - 1ULL);
      return idx;
    }
    if (w[1] != 0ULL) {
      int idx = std::countr_zero(w[1]);
      w[1] &= (w[1] - 1ULL);
      return 64 + idx;
    }
    return -1;
  }

  constexpr Bitboard121 operator|(Bitboard121 o) const noexcept {
    return Bitboard121{w[0] | o.w[0], w[1] | o.w[1]};
  }
  constexpr Bitboard121 operator&(Bitboard121 o) const noexcept {
    return Bitboard121{w[0] & o.w[0], w[1] & o.w[1]};
  }
  constexpr Bitboard121 operator^(Bitboard121 o) const noexcept {
    return Bitboard121{w[0] ^ o.w[0], w[1] ^ o.w[1]};
  }
  constexpr Bitboard121 operator~() const noexcept {
    return Bitboard121{~w[0], (~w[1]) & kHiBoardMask};
  }
  constexpr Bitboard121 AndNot(Bitboard121 o) const noexcept {
    return Bitboard121{w[0] & ~o.w[0], w[1] & ~o.w[1]};
  }
  constexpr bool Intersects(Bitboard121 o) const noexcept {
    return ((w[0] & o.w[0]) | (w[1] & o.w[1])) != 0ULL;
  }
  constexpr bool operator==(Bitboard121 o) const noexcept {
    return w[0] == o.w[0] && w[1] == o.w[1];
  }
  constexpr bool operator!=(Bitboard121 o) const noexcept { return !(*this == o); }
};

// =============================================================================
// KataHex 11x11 Bit-Exact GTP Coordinate Conversions
//   x = c in 0..10 -> 'a'..'k' (NO 'i' skip!), y = r in 0..10 -> "1".."11".
// =============================================================================
inline int SqToGtp(int raw_sq, char out[5]) noexcept {
  if (raw_sq < 0 || raw_sq >= kCells) {
    out[0] = '\0';
    return 0;
  }
  const int r = raw_sq / kN;
  const int c = raw_sq % kN;
  out[0] = static_cast<char>('a' + c);
  const int row1 = r + 1;
  if (row1 < 10) {
    out[1] = static_cast<char>('0' + row1);
    out[2] = '\0';
    return 2;
  }
  out[1] = static_cast<char>('0' + (row1 / 10));
  out[2] = static_cast<char>('0' + (row1 % 10));
  out[3] = '\0';
  return 3;
}

inline std::string SqToGtpString(int raw_sq) {
  char buf[5];
  int len = SqToGtp(raw_sq, buf);
  return (len > 0) ? std::string(buf, static_cast<size_t>(len)) : std::string("null");
}

// Parses KataHex GTP coordinate ("a1".."k11", case-insensitive) OR machine coord "(x,y)".
// Returns raw_sq in [0..120], or -1 on invalid input.
inline int GtpToSq(std::string_view sv) noexcept {
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
  if (sv.size() < 2) return -1;

  if (sv.front() == '(' && sv.back() == ')') {
    sv.remove_prefix(1);
    sv.remove_suffix(1);
    size_t comma = sv.find(',');
    if (comma == std::string_view::npos) return -1;
    auto parse_pos_int = [](std::string_view s) noexcept -> int {
      while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
      while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
      if (s.empty()) return -1;
      int v = 0;
      for (char ch : s) {
        if (ch < '0' || ch > '9') return -1;
        v = v * 10 + (ch - '0');
        if (v > 100) return -1;
      }
      return v;
    };
    int x1 = parse_pos_int(sv.substr(0, comma));
    int y1 = parse_pos_int(sv.substr(comma + 1));
    if (x1 < 1 || x1 > kN || y1 < 1 || y1 > kN) return -1;
    return (y1 - 1) * kN + (x1 - 1);
  }

  unsigned char ch0 = static_cast<unsigned char>(sv[0]);
  int col = -1;
  if (ch0 >= 'a' && ch0 <= 'z') col = int(ch0 - 'a');
  else if (ch0 >= 'A' && ch0 <= 'Z') col = int(ch0 - 'A');
  if (col < 0 || col >= kN) return -1;

  int row1 = 0;
  for (size_t i = 1; i < sv.size(); ++i) {
    char d = sv[i];
    if (d < '0' || d > '9') return -1;
    row1 = row1 * 10 + (d - '0');
    if (row1 > 100) return -1;
  }
  if (row1 < 1 || row1 > kN) return -1;
  return (row1 - 1) * kN + col;
}

struct BridgeInfo {
  uint8_t target;    // 0..120 cell, 121..124 edge, 125 none
  uint8_t c1;        // first carrier cell (0..120)
  uint8_t c2;        // second carrier cell (0..120)
};

struct Hex11Tables {
  uint8_t neigh[kCells][6];         // 0..120 cell, 121..124 edge, 125 neutral
  uint8_t cell_neigh[kCells][6];    // in-board neighbors only
  uint8_t n_cell_neigh[kCells];
  uint8_t transpose[kCells];        // (r,c) -> (c,r)
  uint8_t rot180[kCells];           // (r,c) -> (10-r, 10-c)
  Bitboard121 neigh_bb[kCells];     // 121-bit neighbor bitmask (`uint64_t[2]`)
  Bitboard121 edge_top_bb;          // row 0 mask
  Bitboard121 edge_bot_bb;          // row 10 mask
  Bitboard121 edge_left_bb;         // col 0 mask
  Bitboard121 edge_right_bb;        // col 10 mask
  uint8_t n_bridges_p1[kCells];     // valid bridges for P1 (incl. Top/Bot edge bridges)
  uint8_t n_bridges_p2[kCells];     // valid bridges for P2 (incl. Left/Right edge bridges)
  BridgeInfo bridges_p1[kCells][8];
  BridgeInfo bridges_p2[kCells][8];
  uint64_t zob[3][kCells];          // Zobrist hash per (color, sq)
  uint64_t zob_turn;                // XORed when turn == 2

  Hex11Tables() {
    std::memset(neigh, 0, sizeof(neigh));
    std::memset(cell_neigh, 0, sizeof(cell_neigh));
    std::memset(n_cell_neigh, 0, sizeof(n_cell_neigh));
    std::memset(n_bridges_p1, 0, sizeof(n_bridges_p1));
    std::memset(n_bridges_p2, 0, sizeof(n_bridges_p2));
    edge_top_bb.ClearAll();
    edge_bot_bb.ClearAll();
    edge_left_bb.ClearAll();
    edge_right_bb.ClearAll();

    for (int r = 0; r < kN; ++r) {
      for (int c = 0; c < kN; ++c) {
        const int sq = r * kN + c;
        transpose[sq] = uint8_t(c * kN + r);
        rot180[sq] = uint8_t((kN - 1 - r) * kN + (kN - 1 - c));
        neigh_bb[sq].ClearAll();
        if (r == 0) edge_top_bb.Set(sq);
        if (r == kN - 1) edge_bot_bb.Set(sq);
        if (c == 0) edge_left_bb.Set(sq);
        if (c == kN - 1) edge_right_bb.Set(sq);

        uint8_t cnt = 0;
        for (int d = 0; d < 6; ++d) {
          const int nr = r + kDr[d];
          const int nc = c + kDc[d];
          if (nr >= 0 && nr < kN && nc >= 0 && nc < kN) {
            const uint8_t nsq = uint8_t(nr * kN + nc);
            neigh[sq][d] = nsq;
            cell_neigh[sq][cnt++] = nsq;
            neigh_bb[sq].Set(int(nsq));
          } else if (nr < 0 && nc >= 0 && nc < kN) {
            neigh[sq][d] = kEdgeTop;
          } else if (nr >= kN && nc >= 0 && nc < kN) {
            neigh[sq][d] = kEdgeBot;
          } else if (nc < 0 && nr >= 0 && nr < kN) {
            neigh[sq][d] = kEdgeLeft;
          } else if (nc >= kN && nr >= 0 && nr < kN) {
            neigh[sq][d] = kEdgeRight;
          } else {
            neigh[sq][d] = kEdgeNone;
          }
        }
        n_cell_neigh[sq] = cnt;

        // Precompute exact 2-bridge patterns (cell-to-cell AND cell-to-edge!)
        for (int d = 0; d < 6; ++d) {
          const int d2 = (d + 1) % 6;
          const uint8_t c1 = neigh[sq][d];
          const uint8_t c2 = neigh[sq][d2];
          if (c1 >= kCells || c2 >= kCells) continue;
          const int tr = r + kBrDr[d];
          const int tc = c + kBrDc[d];
          if (tr >= 0 && tr < kN && tc >= 0 && tc < kN) {
            const uint8_t tsq = uint8_t(tr * kN + tc);
            bridges_p1[sq][n_bridges_p1[sq]++] = BridgeInfo{tsq, c1, c2};
            bridges_p2[sq][n_bridges_p2[sq]++] = BridgeInfo{tsq, c1, c2};
          }
        }
        // P1 edge bridges (exact match to KataHex `gamelogic.cpp:105-126`):
        //   row r==1 has Top-edge bridge via (0, c) and (0, c+1) if c < kN-1
        if (r == 1 && c + 1 < kN) {
          bridges_p1[sq][n_bridges_p1[sq]++] = BridgeInfo{
              kEdgeTop, uint8_t(0 * kN + c), uint8_t(0 * kN + c + 1)};
        }
        //   row r==kN-2 has Bot-edge bridge via (10, c-1) and (10, c) if c > 0
        if (r == kN - 2 && c > 0) {
          bridges_p1[sq][n_bridges_p1[sq]++] = BridgeInfo{
              kEdgeBot, uint8_t((kN - 1) * kN + c - 1), uint8_t((kN - 1) * kN + c)};
        }
        // P2 edge bridges (exact transpose of P1):
        //   col c==1 has Left-edge bridge via (r, 0) and (r+1, 0) if r + 1 < kN
        if (c == 1 && r + 1 < kN) {
          bridges_p2[sq][n_bridges_p2[sq]++] = BridgeInfo{
              kEdgeLeft, uint8_t(r * kN + 0), uint8_t((r + 1) * kN + 0)};
        }
        //   col c==kN-2 has Right-edge bridge via (r-1, 10) and (r, 10) if r > 0
        if (c == kN - 2 && r > 0) {
          bridges_p2[sq][n_bridges_p2[sq]++] = BridgeInfo{
              kEdgeRight, uint8_t((r - 1) * kN + (kN - 1)), uint8_t(r * kN + (kN - 1))};
        }
      }
    }

    // Domain-separated SplitMix64 Zobrist keys for 11x11 Hex
    uint64_t s = 0xD1B54A32D192ED03ULL;
    auto next64 = [&]() {
      s += 0x9E3779B97F4A7C15ULL;
      uint64_t z = s;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
      return z ^ (z >> 31);
    };
    for (int p = 0; p < 3; ++p) {
      for (int sq = 0; sq < kCells; ++sq) {
        zob[p][sq] = next64();
      }
    }
    zob_turn = next64();
  }
};

inline const Hex11Tables kTbl{};

// Fast bitboard Top-to-Bottom connectivity check for P1 on arbitrary 11x11 board.
inline bool P1ConnectsBitboard(const uint16_t p1[kN]) noexcept {
  uint16_t reach[kN] = {0};
  reach[0] = uint16_t(p1[0] & kRowMask);
  if (reach[0] == 0 || (p1[kN - 1] & kRowMask) == 0) return false;

  auto hspread = [](uint16_t r_cur, uint16_t mask) noexcept -> uint16_t {
    while (true) {
      uint16_t nxt = uint16_t((r_cur | (r_cur << 1) | (r_cur >> 1)) & mask);
      if (nxt == r_cur) return r_cur;
      r_cur = nxt;
    }
  };

  bool changed = true;
  while (changed) {
    changed = false;
    for (int r = 1; r < kN; ++r) {
      const uint16_t m = uint16_t(p1[r] & kRowMask);
      const uint16_t from_up = uint16_t((reach[r - 1] | (reach[r - 1] >> 1)) & m);
      const uint16_t nxt = hspread(uint16_t(reach[r] | from_up), m);
      if (nxt != reach[r]) {
        reach[r] = nxt;
        changed = true;
      }
    }
    if (reach[kN - 1] != 0) return true;
    for (int r = kN - 2; r >= 1; --r) {
      const uint16_t m = uint16_t(p1[r] & kRowMask);
      const uint16_t from_dn = uint16_t((reach[r + 1] | (reach[r + 1] << 1)) & m);
      const uint16_t nxt = hspread(uint16_t(reach[r] | from_dn), m);
      if (nxt != reach[r]) {
        reach[r] = nxt;
        changed = true;
      }
    }
  }
  return reach[kN - 1] != 0;
}

inline bool P1ConnectsBB121(Bitboard121 bb) noexcept {
  uint16_t rows[kN] = {0};
  while (bb.Any()) {
    int sq = bb.PopLsb();
    rows[sq / kN] |= uint16_t(1u << (sq % kN));
  }
  return P1ConnectsBitboard(rows);
}

inline bool P1ConnectsBytes(const uint8_t board[kCells]) noexcept {
  uint16_t p1[kN];
  for (int r = 0; r < kN; ++r) {
    uint16_t row = 0;
    const uint8_t* b = &board[r * kN];
    for (int c = 0; c < kN; ++c) {
      if (b[c] == 1) row |= uint16_t(1u << c);
    }
    p1[r] = row;
  }
  return P1ConnectsBitboard(p1);
}

// Fast bitboard Left-to-Right connectivity check for P2 on arbitrary 11x11 board.
inline bool P2ConnectsBitboard(const uint16_t p2[kN]) noexcept {
  uint16_t p2_t[kN] = {0};
  for (int r = 0; r < kN; ++r) {
    uint16_t row = uint16_t(p2[r] & kRowMask);
    while (row) {
      int c = std::countr_zero(static_cast<unsigned int>(row));
      row &= uint16_t(row - 1);
      p2_t[c] |= uint16_t(1u << r);
    }
  }
  return P1ConnectsBitboard(p2_t);
}

inline bool P2ConnectsBB121(Bitboard121 bb) noexcept {
  uint16_t p2_t[kN] = {0};
  while (bb.Any()) {
    int sq = bb.PopLsb();
    p2_t[sq % kN] |= uint16_t(1u << (sq / kN));
  }
  return P1ConnectsBitboard(p2_t);
}

// =============================================================================
// Compact, Trivially-Copyable Hex 11x11 State
//   Combines `Bitboard121` (`uint64_t[2]`), row bitmasks, Union-Find, & Zobrist.
// =============================================================================
struct Hex11State {
  uint8_t board[kCells];    // 0=empty, 1=P1/Black (Top-Bot), 2=P2/White (Left-Right)
  uint8_t parent[125];      // Incremental UF over 0..120 + 121..124 virtual edges
  Bitboard121 p1_bb;        // Exact 121-bit uint64_t[2] bitboard for P1
  Bitboard121 p2_bb;        // Exact 121-bit uint64_t[2] bitboard for P2
  uint16_t p1_rows[kN];     // Row bitmasks for P1 (11 bits/row)
  uint16_t p2_rows[kN];     // Row bitmasks for P2 (11 bits/row)
  uint64_t hash;            // Incremental Zobrist hash (board + turn)
  uint8_t turn;             // 1 (Black) or 2 (White)
  uint8_t ply;              // 0..121
  uint8_t winner;           // 0=ongoing, 1=P1, 2=P2
  int16_t last_move;        // -1 if ply==0, else 0..120

  Hex11State() noexcept { Reset(); }

  void Reset() noexcept {
    std::memset(board, 0, sizeof(board));
    for (uint8_t i = 0; i < 125; ++i) parent[i] = i;
    p1_bb.ClearAll();
    p2_bb.ClearAll();
    std::memset(p1_rows, 0, sizeof(p1_rows));
    std::memset(p2_rows, 0, sizeof(p2_rows));
    hash = 0ULL;
    turn = 1;
    ply = 0;
    winner = 0;
    last_move = -1;
  }

  inline uint8_t Find(uint8_t x) noexcept {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }

  inline uint8_t FindConst(uint8_t x) const noexcept {
    while (parent[x] != x) x = parent[x];
    return x;
  }

  inline void Unite(uint8_t a, uint8_t b) noexcept {
    a = Find(a);
    b = Find(b);
    if (a != b) parent[a] = b;
  }

  inline bool IsTerminal() const noexcept { return winner != 0 || ply >= kCells; }
  inline int Empties() const noexcept { return kCells - int(ply); }
  inline Bitboard121 EmptyBitboard() const noexcept {
    return Bitboard121::EmptyOf(p1_bb, p2_bb);
  }
  inline Bitboard121 PlayerBitboard(uint8_t p) const noexcept {
    return (p == 1) ? p1_bb : p2_bb;
  }

  // Terminal value from CURRENT side-to-move perspective (-1.0 or +1.0)
  inline float TerminalValueStm() const noexcept {
    if (winner == 0) return 0.0f;
    return (winner == turn) ? 1.0f : -1.0f;
  }

  inline void Play(int raw_sq) noexcept {
    const uint8_t p = turn;
    board[raw_sq] = p;
    const int r = raw_sq / kN;
    const int c = raw_sq % kN;
    const uint16_t bit = uint16_t(1u << c);
    if (p == 1) {
      p1_bb.Set(raw_sq);
      p1_rows[r] |= bit;
      const uint8_t* nb = kTbl.neigh[raw_sq];
      for (int d = 0; d < 6; ++d) {
        uint8_t u = nb[d];
        if (u < kCells) {
          if (board[u] == 1) Unite(uint8_t(raw_sq), u);
        } else if (u == kEdgeTop || u == kEdgeBot) {
          Unite(uint8_t(raw_sq), u);
        }
      }
      if (Find(kEdgeTop) == Find(kEdgeBot)) winner = 1;
    } else {
      p2_bb.Set(raw_sq);
      p2_rows[r] |= bit;
      const uint8_t* nb = kTbl.neigh[raw_sq];
      for (int d = 0; d < 6; ++d) {
        uint8_t u = nb[d];
        if (u < kCells) {
          if (board[u] == 2) Unite(uint8_t(raw_sq), u);
        } else if (u == kEdgeLeft || u == kEdgeRight) {
          Unite(uint8_t(raw_sq), u);
        }
      }
      if (Find(kEdgeLeft) == Find(kEdgeRight)) winner = 2;
    }
    hash ^= kTbl.zob[p][raw_sq] ^ kTbl.zob_turn;
    turn = uint8_t(3 - p);
    ++ply;
    last_move = int16_t(raw_sq);
  }

  // Raw square <-> Canonical action (0..120) mapping
  inline int RawToCanon(int raw_sq) const noexcept {
    return (turn == 1) ? raw_sq : int(kTbl.transpose[raw_sq]);
  }
  inline int CanonToRaw(int canon_sq) const noexcept {
    return (turn == 1) ? canon_sq : int(kTbl.transpose[canon_sq]);
  }

  // Enumerate all legal moves (raw squares 0..120) via 121-bit bitboard PopLsb!
  inline int LegalRawMoves(int out_moves[kCells]) const noexcept {
    if (winner != 0) return 0;
    Bitboard121 emp = EmptyBitboard();
    int n = 0;
    while (emp.Any()) {
      out_moves[n++] = emp.PopLsb();
    }
    return n;
  }

  // Encode CHW uint8_t planes[363] (0/1) — exact canonical MGD1 / MGV3 / MGV4 layout
  inline void EncodePlanesU8(uint8_t out[kPlanesSize]) const noexcept {
    EncodePlanesSymU8(0, out);
  }

  // Encode CHW uint8_t planes[363] under Hex C2 symmetry `sym in {0=id, 1=rot180}`
  inline void EncodePlanesSymU8(int sym, uint8_t out[kPlanesSize]) const noexcept {
    std::memset(out, 0, kPlanesSize);
    const bool rot = (sym & 1) != 0;
    if (turn == 1) {
      for (int sq = 0; sq < kCells; ++sq) {
        const int dst = rot ? int(kTbl.rot180[sq]) : sq;
        const uint8_t v = board[sq];
        if (v == 1) out[dst] = 1;
        else if (v == 2) out[kCells + dst] = 1;
        else out[2 * kCells + dst] = 1;
      }
    } else {
      for (int raw = 0; raw < kCells; ++raw) {
        const int csq = int(kTbl.transpose[raw]);
        const int dst = rot ? int(kTbl.rot180[csq]) : csq;
        const uint8_t v = board[raw];
        if (v == 2) out[dst] = 1;
        else if (v == 1) out[kCells + dst] = 1;
        else out[2 * kCells + dst] = 1;
      }
    }
  }

  // Canonical C2-invariant 64-bit hash (invariant under rot180 of canonical board,
  // and automatically distinguishes P1/P2 turns through canonical transpose + swap!).
  // If `out_canon_sym != nullptr`, sets *out_canon_sym to the symmetry in {0, 1}
  // that maps the current canonical board to the canonical TT orientation.
  inline uint64_t CanonicalC2Hash(int* out_canon_sym = nullptr) const noexcept {
    uint64_t h0 = 0ULL, h1 = 0ULL;
    if (turn == 1) {
      Bitboard121 b1 = p1_bb;
      while (b1.Any()) {
        int sq = b1.PopLsb();
        h0 ^= kTbl.zob[1][sq];
        h1 ^= kTbl.zob[1][kTbl.rot180[sq]];
      }
      Bitboard121 b2 = p2_bb;
      while (b2.Any()) {
        int sq = b2.PopLsb();
        h0 ^= kTbl.zob[2][sq];
        h1 ^= kTbl.zob[2][kTbl.rot180[sq]];
      }
    } else {
      Bitboard121 b2 = p2_bb;
      while (b2.Any()) {
        int raw = b2.PopLsb();
        int csq = int(kTbl.transpose[raw]);
        h0 ^= kTbl.zob[1][csq];
        h1 ^= kTbl.zob[1][kTbl.rot180[csq]];
      }
      Bitboard121 b1 = p1_bb;
      while (b1.Any()) {
        int raw = b1.PopLsb();
        int csq = int(kTbl.transpose[raw]);
        h0 ^= kTbl.zob[2][csq];
        h1 ^= kTbl.zob[2][kTbl.rot180[csq]];
      }
    }
    if (h1 < h0) {
      if (out_canon_sym) *out_canon_sym = 1;
      return h1;
    }
    if (out_canon_sym) *out_canon_sym = 0;
    return h0;
  }

  // Encode CHW float planes[363] (0.0f / 1.0f) — direct input to PTX/AVX2 IEvaluator
  inline void EncodePlanesF32(float out[kPlanesSize]) const noexcept {
    std::memset(out, 0, kPlanesSize * sizeof(float));
    if (turn == 1) {
      for (int sq = 0; sq < kCells; ++sq) {
        const uint8_t v = board[sq];
        if (v == 1) out[sq] = 1.0f;
        else if (v == 2) out[kCells + sq] = 1.0f;
        else out[2 * kCells + sq] = 1.0f;
      }
    } else {
      for (int raw = 0; raw < kCells; ++raw) {
        const int csq = int(kTbl.transpose[raw]);
        const uint8_t v = board[raw];
        if (v == 2) out[csq] = 1.0f;
        else if (v == 1) out[kCells + csq] = 1.0f;
        else out[2 * kCells + csq] = 1.0f;
      }
    }
  }
};

// Templated board traits hook (`HexBoard<11>`) for generic multi-size Hex tooling
template <int BoardN>
struct HexBoard;

template <>
struct HexBoard<11> {
  static constexpr int kSize = kN;
  static constexpr int kNumCells = kCells;
  static constexpr int kNumPlanes = kPlanesSize;
  using Bitboard = Bitboard121;
  using Tables = Hex11Tables;
  using State = Hex11State;
};

}  // namespace hex11_turbo
