#pragma once

// =============================================================================
// High-Performance Hex 9x9 Bitboard State & Geometry (C++20, Zero Heap Alloc)
//
// Canonicalization (canonical 9x9 Hex bitboard encoder):
//   - Board: 9x9 (81 cells), sq = r*9 + c.
//   - Raw P1 (color 1) connects Top (r=0) <-> Bottom (r=8).
//   - Raw P2 (color 2) connects Left (c=0) <-> Right (c=8).
//   - Canonical CHW planes (3 * 81 = 243 values):
//       c=0: my stones, c=1: opp stones, c=2: empty.
//     My player ALWAYS connects Top <-> Bottom; Opp ALWAYS connects Left <-> Right.
//     When raw P2 is to move: transpose (r,c) -> (c,r) and swap my/opp!
//   - 6-neighbor hex lattice of (r,c): (-1,0), (-1,+1), (0,+1), (+1,0), (+1,-1), (0,-1).
//
// Performance features:
//   - Row-packed 9x uint16_t bitboards (`p1_rows[9]`, `p2_rows[9]`) for instant
//     O(1) bitwise flood-fill connectivity, H-search VC/bridge detection, and
//     fast dead-cell / captured-cell checks!
//   - Incremental Union-Find (`parent[85]`) + Zobrist 64-bit hash (`hash`) for
//     O(1) Move(), win detection, and solver transposition table lookup.
// =============================================================================

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace hex9_turbo {

constexpr int kN = 9;
constexpr int kCells = 81;
constexpr int kPlanesSize = 3 * kCells;  // 243
constexpr uint8_t kEdgeTop = 81;
constexpr uint8_t kEdgeBot = 82;
constexpr uint8_t kEdgeLeft = 83;
constexpr uint8_t kEdgeRight = 84;
constexpr uint8_t kEdgeNone = 85;

// Cyclic clockwise ring of 6 hex neighbors around (r, c):
// 0:(-1,0), 1:(-1,+1), 2:(0,+1), 3:(+1,0), 4:(+1,-1), 5:(0,-1)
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

struct BridgeInfo {
  uint8_t target;    // 0..80 cell, 81..84 edge, 85 none
  uint8_t c1;        // first carrier cell (0..80)
  uint8_t c2;        // second carrier cell (0..80)
};

struct HexTables {
  uint8_t neigh[kCells][6];         // 0..80 cell, 81..84 edge, 85 neutral
  uint8_t cell_neigh[kCells][6];    // in-board neighbors only
  uint8_t n_cell_neigh[kCells];
  uint8_t transpose[kCells];        // (r,c) -> (c,r)
  uint8_t rot180[kCells];           // (r,c) -> (8-r,8-c)
  uint64_t neigh_lo[kCells];        // 81-bit neighbor bitmask (bits 0..63)
  uint64_t neigh_hi[kCells];        // 81-bit neighbor bitmask (bits 64..80)
  BridgeInfo bridges[kCells][8];    // up to 6 cell-to-cell + edge-bridges
  uint8_t n_bridges_p1[kCells];     // valid bridges for P1 (incl. Top/Bot edge bridges)
  uint8_t n_bridges_p2[kCells];     // valid bridges for P2 (incl. Left/Right edge bridges)
  BridgeInfo bridges_p1[kCells][8];
  BridgeInfo bridges_p2[kCells][8];
  uint64_t zob[3][kCells];          // Zobrist hash per (color, sq)
  uint64_t zob_turn;                // XORed when turn == 2
  float sqrt_log[8192];
  float inv_sqrt_n1[8192];

  HexTables() {
    std::memset(neigh, 0, sizeof(neigh));
    std::memset(cell_neigh, 0, sizeof(cell_neigh));
    std::memset(n_cell_neigh, 0, sizeof(n_cell_neigh));
    std::memset(neigh_lo, 0, sizeof(neigh_lo));
    std::memset(neigh_hi, 0, sizeof(neigh_hi));
    std::memset(n_bridges_p1, 0, sizeof(n_bridges_p1));
    std::memset(n_bridges_p2, 0, sizeof(n_bridges_p2));

    for (int i = 0; i < 8192; ++i) {
      sqrt_log[i] = std::sqrt(std::log(float(i + 1)));
      inv_sqrt_n1[i] = 1.0f / std::sqrt(float(i + 1));
    }

    for (int r = 0; r < kN; ++r) {
      for (int c = 0; c < kN; ++c) {
        int sq = r * kN + c;
        transpose[sq] = uint8_t(c * kN + r);
        rot180[sq] = uint8_t((kN - 1 - r) * kN + (kN - 1 - c));
        uint8_t cnt = 0;
        for (int d = 0; d < 6; ++d) {
          int nr = r + kDr[d];
          int nc = c + kDc[d];
          if (nr >= 0 && nr < kN && nc >= 0 && nc < kN) {
            uint8_t nsq = uint8_t(nr * kN + nc);
            neigh[sq][d] = nsq;
            cell_neigh[sq][cnt++] = nsq;
            if (nsq < 64) neigh_lo[sq] |= (1ULL << nsq);
            else neigh_hi[sq] |= (1ULL << (nsq - 64));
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
          int d2 = (d + 1) % 6;
          uint8_t c1 = neigh[sq][d];
          uint8_t c2 = neigh[sq][d2];
          if (c1 >= kCells || c2 >= kCells) continue;
          int tr = r + kBrDr[d];
          int tc = c + kBrDc[d];
          if (tr >= 0 && tr < kN && tc >= 0 && tc < kN) {
            uint8_t tsq = uint8_t(tr * kN + tc);
            bridges_p1[sq][n_bridges_p1[sq]++] = BridgeInfo{tsq, c1, c2};
            bridges_p2[sq][n_bridges_p2[sq]++] = BridgeInfo{tsq, c1, c2};
          }
        }
        // P1 edge bridges:
        //   row r==1 has Top-edge bridge via (0, c) and (0, c+1) if c < kN-1
        if (r == 1 && c + 1 < kN) {
          bridges_p1[sq][n_bridges_p1[sq]++] = BridgeInfo{
              kEdgeTop, uint8_t(0 * kN + c), uint8_t(0 * kN + c + 1)};
        }
        //   row r==kN-2 has Bot-edge bridge via (8, c-1) and (8, c) if c > 0
        if (r == kN - 2 && c > 0) {
          bridges_p1[sq][n_bridges_p1[sq]++] = BridgeInfo{
              kEdgeBot, uint8_t((kN - 1) * kN + c - 1), uint8_t((kN - 1) * kN + c)};
        }
        // P2 edge bridges:
        //   col c==1 has Left-edge bridge via (r, 0) and (r+1, 0) if r + 1 < kN
        if (c == 1 && r + 1 < kN) {
          bridges_p2[sq][n_bridges_p2[sq]++] = BridgeInfo{
              kEdgeLeft, uint8_t(r * kN + 0), uint8_t((r + 1) * kN + 0)};
        }
        //   col c==kN-2 has Right-edge bridge via (r-1, 8) and (r, 8) if r > 0
        if (c == kN - 2 && r > 0) {
          bridges_p2[sq][n_bridges_p2[sq]++] = BridgeInfo{
              kEdgeRight, uint8_t((r - 1) * kN + (kN - 1)), uint8_t(r * kN + (kN - 1))};
        }
      }
    }

    uint64_t s = 0x9E3779B97F4A7C15ULL;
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

inline const HexTables kTbl{};

// Fast bitboard Top-to-Bottom connectivity check for P1 on arbitrary board
// (works on BOTH partial AND full 9x9 boards!).
inline bool P1ConnectsBitboard(const uint16_t p1[kN]) noexcept {
  uint16_t reach[kN] = {0};
  reach[0] = p1[0];
  if (reach[0] == 0 || p1[kN - 1] == 0) return false;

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
      uint16_t from_up = uint16_t((reach[r - 1] | (reach[r - 1] >> 1)) & p1[r]);
      uint16_t nxt = hspread(uint16_t(reach[r] | from_up), p1[r]);
      if (nxt != reach[r]) {
        reach[r] = nxt;
        changed = true;
      }
    }
    if (reach[kN - 1] != 0) return true;
    for (int r = kN - 2; r >= 1; --r) {
      uint16_t from_dn = uint16_t((reach[r + 1] | (reach[r + 1] << 1)) & p1[r]);
      uint16_t nxt = hspread(uint16_t(reach[r] | from_dn), p1[r]);
      if (nxt != reach[r]) {
        reach[r] = nxt;
        changed = true;
      }
    }
  }
  return reach[kN - 1] != 0;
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

// Fast bitboard Left-to-Right connectivity check for P2 on arbitrary board
inline bool P2ConnectsBitboard(const uint16_t p2[kN]) noexcept {
  // Transpose 9x9 bitboard into p2_t and run P1ConnectsBitboard!
  uint16_t p2_t[kN] = {0};
  for (int r = 0; r < kN; ++r) {
    uint16_t row = p2[r];
    while (row) {
      int c = std::countr_zero(static_cast<unsigned int>(row));
      row &= uint16_t(row - 1);
      p2_t[c] |= uint16_t(1u << r);
    }
  }
  return P1ConnectsBitboard(p2_t);
}

// Compact, trivially-copyable Hex 9x9 State with bitboards + Union-Find + Zobrist
struct Hex9State {
  uint8_t board[kCells];    // 0=empty, 1=P1 (Top-Bot), 2=P2 (Left-Right)
  uint8_t parent[85];       // Incremental UF over 0..80 + 81..84 edges
  uint16_t p1_rows[kN];     // Row bitmasks for P1
  uint16_t p2_rows[kN];     // Row bitmasks for P2
  uint64_t hash;            // Incremental Zobrist hash (board + turn)
  uint8_t turn;             // 1 or 2
  uint8_t ply;              // 0..81
  uint8_t winner;           // 0=ongoing, 1=P1, 2=P2
  int8_t last_move;         // -1 if ply==0, else 0..80

  Hex9State() { Reset(); }

  void Reset() noexcept {
    std::memset(board, 0, sizeof(board));
    for (uint8_t i = 0; i < 85; ++i) parent[i] = i;
    std::memset(p1_rows, 0, sizeof(p1_rows));
    std::memset(p2_rows, 0, sizeof(p2_rows));
    hash = 0;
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
    last_move = int8_t(raw_sq);
  }

  // Raw square <-> Canonical action (0..80) mapping
  inline int RawToCanon(int raw_sq) const noexcept {
    return (turn == 1) ? raw_sq : int(kTbl.transpose[raw_sq]);
  }
  inline int CanonToRaw(int canon_sq) const noexcept {
    return (turn == 1) ? canon_sq : int(kTbl.transpose[canon_sq]);
  }

  // Enumerate all legal moves (raw squares 0..80); returns count
  inline int LegalRawMoves(int out_moves[kCells]) const noexcept {
    if (winner != 0) return 0;
    int n = 0;
    for (int sq = 0; sq < kCells; ++sq) {
      if (board[sq] == 0) out_moves[n++] = sq;
    }
    return n;
  }

  // Encode CHW uint8_t planes[243] (0/1) — exact MGD1 / MGP1 layout
  inline void EncodePlanesU8(uint8_t out[kPlanesSize]) const noexcept {
    EncodePlanesSymU8(0, out);
  }

  // Encode CHW uint8_t planes[243] under Hex C2 symmetry `sym in {0=id, 1=rot180}`
  inline void EncodePlanesSymU8(int sym, uint8_t out[kPlanesSize]) const noexcept {
    std::memset(out, 0, kPlanesSize);
    const bool rot = (sym & 1) != 0;
    if (turn == 1) {
      for (int sq = 0; sq < kCells; ++sq) {
        int dst = rot ? int(kTbl.rot180[sq]) : sq;
        uint8_t v = board[sq];
        if (v == 1) out[dst] = 1;
        else if (v == 2) out[kCells + dst] = 1;
        else out[2 * kCells + dst] = 1;
      }
    } else {
      for (int raw = 0; raw < kCells; ++raw) {
        int csq = int(kTbl.transpose[raw]);
        int dst = rot ? int(kTbl.rot180[csq]) : csq;
        uint8_t v = board[raw];
        if (v == 2) out[dst] = 1;
        else if (v == 1) out[kCells + dst] = 1;
        else out[2 * kCells + dst] = 1;
      }
    }
  }

  // Canonical C2-invariant 64-bit hash (invariant under rot180 of canonical board,
  // and automatically distinguishes P1/P2 turns through canonical transpose + swap!).
  // If `out_canon_sym != nullptr`, sets *out_canon_sym to the symmetry in {0, 1}
  // that maps the current canonical board to the canonical TT orientation!
  inline uint64_t CanonicalC2Hash(int* out_canon_sym = nullptr) const noexcept {
    uint64_t h0 = 0, h1 = 0;
    if (turn == 1) {
      for (int sq = 0; sq < kCells; ++sq) {
        uint8_t v = board[sq];
        if (v) {
          h0 ^= kTbl.zob[v][sq];
          h1 ^= kTbl.zob[v][kTbl.rot180[sq]];
        }
      }
    } else {
      for (int raw = 0; raw < kCells; ++raw) {
        uint8_t v = board[raw];
        if (v) {
          uint8_t cv = (v == 2) ? 1 : 2;
          int csq = int(kTbl.transpose[raw]);
          h0 ^= kTbl.zob[cv][csq];
          h1 ^= kTbl.zob[cv][kTbl.rot180[csq]];
        }
      }
    }
    if (h1 < h0) {
      if (out_canon_sym) *out_canon_sym = 1;
      return h1;
    }
    if (out_canon_sym) *out_canon_sym = 0;
    return h0;
  }

  // Encode CHW float planes[243] (0.0f / 1.0f) — direct input to PTX/AVX2 IEvaluator
  inline void EncodePlanesF32(float out[kPlanesSize]) const noexcept {
    std::memset(out, 0, kPlanesSize * sizeof(float));
    if (turn == 1) {
      for (int sq = 0; sq < kCells; ++sq) {
        uint8_t v = board[sq];
        if (v == 1) out[sq] = 1.0f;
        else if (v == 2) out[kCells + sq] = 1.0f;
        else out[2 * kCells + sq] = 1.0f;
      }
    } else {
      for (int raw = 0; raw < kCells; ++raw) {
        int csq = kTbl.transpose[raw];
        uint8_t v = board[raw];
        if (v == 2) out[csq] = 1.0f;
        else if (v == 1) out[kCells + csq] = 1.0f;
        else out[2 * kCells + csq] = 1.0f;
      }
    }
  }
};

}  // namespace hex9_turbo
