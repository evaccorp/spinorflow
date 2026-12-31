// =============================================================================
// SpinorFlow :: Exhaustive Verification Suite for chess_bitboard.h & chess_solver.h
//   1. Standard Perft depths 1..5 on Startpos, Kiwipete, Pos 3 (EP pin!),
//      Pos 4 (promotions/castling), Pos 5 (promotions+checks), Pos 6
//   2. Canonical 18x8x8 CHW plane encoding, Zobrist make/unmake roundtrip,
//      and optional external Val-4K MGD1 parity via `--data-dir <dir>`
//   3. SEE, Forced Mate-in-1/2/3, and <=8-piece Alpha-Beta Endgame Solver
//   4. Full TurboMcts<ChessTurboState> integration (mate-1 solver + search)
//   5. Microbenchmarks (Perft NPS, legal movegen ns, encode_planes ns).
// =============================================================================

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "spinorflow/chess_bitboard.h"
#include "spinorflow/chess_solver.h"
#include "spinorflow/turbo_mcts.h"

using namespace chess_turbo;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                               \
  do {                                                                 \
    if (cond) {                                                        \
      ++g_pass;                                                        \
    } else {                                                           \
      ++g_fail;                                                        \
      std::cerr << "[FAIL] " << msg << " (line " << __LINE__ << ")\n"; \
    }                                                                  \
  } while (0)

struct PerftCase {
  const char* name;
  const char* fen;
  int depth;
  uint64_t expected;
};

static void test_perft() {
  std::cout << "=== 1. BMI2 PEXT Perft Suite ===\n";
  static const PerftCase kCases[] = {
      {"Startpos d1", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 1, 20ULL},
      {"Startpos d2", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 2, 400ULL},
      {"Startpos d3", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 3, 8902ULL},
      {"Startpos d4", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4, 197281ULL},
      {"Startpos d5", "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4865609ULL},
      {"Kiwipete d1", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 1, 48ULL},
      {"Kiwipete d2", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2, 2039ULL},
      {"Kiwipete d3", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862ULL},
      {"Kiwipete d4", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603ULL},
      {"Pos3(EP-Pin) d4", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238ULL},
      {"Pos3(EP-Pin) d5", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624ULL},
      {"Pos4(Promo) d4", "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333ULL},
      {"Pos4-Mirror d4", "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", 4, 422333ULL},
      {"Pos5(Edge) d4", "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487ULL},
      {"Pos6(Mid) d4", "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594ULL},
  };

  uint64_t total_nodes = 0;
  auto t0 = std::chrono::steady_clock::now();
  for (const auto& tc : kCases) {
    Position p;
    CHECK(p.set_fen(tc.fen), std::string("set_fen failed: ") + tc.name);
    const uint64_t orig_hash = p.hash;
    const uint64_t got = perft(p, tc.depth);
    total_nodes += got;
    const bool ok = (got == tc.expected && p.hash == orig_hash);
    if (!ok) {
      std::cerr << "  MISMATCH " << tc.name << ": got=" << got << " expected=" << tc.expected
                << " hash_ok=" << (p.hash == orig_hash) << "\n";
    }
    CHECK(ok, std::string("Perft ") + tc.name);
  }
  double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("  Perft total=%llu nodes in %.3fs -> %.2f Mnps\n",
              static_cast<unsigned long long>(total_nodes), dt, (total_nodes / 1e6) / std::max(dt, 1e-9));
}

static void test_canonical_planes_and_optional_val4k(const std::string& data_dir) {
  std::cout << "=== 2. Canonical 18x8x8 Planes & Zobrist Roundtrip ===\n";
  // Self-contained STM-perspective symmetry check: mirrored White/Black start positions produce IDENTICAL planes!
  Position pw, pb;
  CHECK(pw.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"), "Startpos W");
  CHECK(pb.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"), "Startpos B");
  uint8_t pl_w[1152], pl_b[1152];
  pw.encode_planes_u8(pl_w);
  pb.encode_planes_u8(pl_b);
  CHECK(std::memcmp(pl_w, pl_b, 1152) == 0, "STM-canonical startpos planes identical for W and B");

  // Every legal move from Kiwipete roundtrips Zobrist hash identically
  Position kp;
  CHECK(kp.set_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"), "Kiwipete");
  MoveList mvs;
  kp.generate_legal(mvs);
  CHECK(mvs.count == 48, "Kiwipete 48 legal moves");
  int rt_ok = 0;
  for (int i = 0; i < mvs.count; ++i) {
    const uint64_t h0 = kp.hash;
    Undo u;
    kp.make_move(mvs[i], u);
    kp.unmake_move(mvs[i], u);
    if (kp.hash == h0) ++rt_ok;
  }
  CHECK(rt_ok == 48, "Kiwipete 48/48 make/unmake Zobrist roundtrip");

  if (data_dir.empty()) {
    std::cout << "  (Pass --data-dir <dir> with chess_val.mgd & chess_val_fens.txt for full Val-4K parity.)\n";
    return;
  }

  std::ifstream f_mgd(data_dir + "/chess_val.mgd", std::ios::binary);
  std::ifstream f_fen(data_dir + "/chess_val_fens.txt");
  CHECK(f_mgd.good() && f_fen.good(), "Open Val-4K mgd & fens");
  if (!f_mgd || !f_fen) return;

  uint32_t hdr[8];
  f_mgd.read(reinterpret_cast<char*>(hdr), 32);
  const uint32_t n_samples = hdr[6];
  const uint32_t rec_bytes = hdr[7];
  CHECK(hdr[0] == 0x3144474Du && hdr[1] == 3u && n_samples > 0u && rec_bytes == 1296u, "MGD1 Val header");

  std::vector<uint8_t> rec(rec_bytes);
  uint8_t our_planes[1152];
  uint32_t plane_matches = 0;
  uint32_t top1_legal_matches = 0;
  for (uint32_t i = 0; i < n_samples; ++i) {
    f_mgd.read(reinterpret_cast<char*>(rec.data()), rec_bytes);
    std::string fen;
    std::getline(f_fen, fen);
    Position p;
    p.set_fen(fen);
    p.encode_planes_u8(our_planes);
    if (std::memcmp(our_planes, rec.data() + 144, 1152) == 0) ++plane_matches;

    uint16_t top_act0 = 0;
    std::memcpy(&top_act0, rec.data() + 96, 2);
    uint8_t top_pr0 = rec[128];
    MoveList lm;
    p.generate_legal(lm);
    for (int k = 0; k < lm.count; ++k) {
      if (lm[k].mg_action_id(p.stm) == static_cast<int>(top_act0) &&
          (!lm[k].is_promo() || lm[k].mg_promo_id() == top_pr0)) {
        ++top1_legal_matches;
        break;
      }
    }
  }
  CHECK(plane_matches == n_samples, "Val-4K byte-exact 18x8x8 canonical planes");
  CHECK(top1_legal_matches == n_samples, "Val-4K legal top1 action+promo match");
}

class UniformChessEvaluator final : public spinor_turbo::IEvaluator {
 public:
  UniformChessEvaluator() {
    spec_.game_id = spinor_turbo::kGameChess;
    spec_.policy_mode = spinor_turbo::kPolicyBilinear;
    spec_.R = 8; spec_.C = 8; spec_.N = 64; spec_.C_in = 18;
    spec_.n_actions = 4096; spec_.n_promo = 4; spec_.max_batch = 32;
  }
  const spinor_turbo::EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override { return "UniformChessCPU"; }
  void EvalBatch(const uint8_t*, int B, float* out_logits, float* out_val,
                 float* out_mar = nullptr, float* out_promo = nullptr) override {
    std::memset(out_logits, 0, size_t(B) * 4096 * sizeof(float));
    std::memset(out_val, 0, size_t(B) * sizeof(float));
    if (out_mar) std::memset(out_mar, 0, size_t(B) * sizeof(float));
    if (out_promo) std::memset(out_promo, 0, size_t(B) * 4 * sizeof(float));
  }

 private:
  spinor_turbo::EvalSpec spec_;
};

static void test_solver() {
  std::cout << "=== 3. Tactical SEE, Forced Mate-in-1/2/3 & <=8pc Endgame Solver ===\n";
  ChessSolver solver;

  // 3a. SEE test
  {
    Position p;
    p.set_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1");
    Move exd5 = p.parse_uci("e4d5");
    CHECK(see_eval(p, exd5) == 100, "SEE free pawn == +100");

    p.set_fen("4k3/8/2p5/3p4/8/8/3Q4/4K3 w - - 0 1");
    Move Qxd5 = p.parse_uci("d2d5");
    CHECK(see_eval(p, Qxd5) == -800, "SEE Qxdefended_p == -800");
  }

  // 3b. Mate-in-1 (back-rank mate)
  {
    Position p;
    p.set_fen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1");
    auto r = solver.find_forced_mate(p, 2, 1.0);
    CHECK(r.proved_mate && r.best_move.to_uci() == "d1d8", "Mate-in-1 Rd8#");
  }

  // 3c. Mate-in-1 & Mate-in-2 (Legall's mate)
  {
    Position p;
    p.set_fen("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4");
    auto r = solver.find_forced_mate(p, 2, 1.0);
    CHECK(r.proved_mate && r.best_move.to_uci() == "h5f7", "Scholar's Mate-in-1 Qxf7#");

    p.set_fen("r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1");
    auto r2 = solver.find_forced_mate(p, 2, 2.0);
    CHECK(r2.proved_mate && r2.best_move.to_uci() == "d5f6", "Mate-in-2 Legall Nf6+ -> Bxf7#");
  }

  // 3d. Mate-in-3 (Anastasia's mate)
  {
    Position p;
    p.set_fen("5rk1/pp3ppp/8/3N4/8/4R2Q/5PPP/6K1 w - - 0 1");
    auto r3 = solver.find_forced_mate(p, 3, 5.0);
    CHECK(r3.proved_mate && r3.best_move.to_uci() == "d5e7", "Mate-in-3 Anastasia Ne7+ -> Qxh7+ -> Rh3#");
  }

  // 3e. <=8pc Endgame Solver
  {
    Position p;
    p.set_fen("7k/8/5K2/8/8/8/8/6R1 w - - 0 1");
    uint64_t hist[1] = {p.hash};
    auto er = solver.solve_endgame(p, hist, 1, 15.0, 12);
    CHECK(er.proved_mate && er.score_cp >= kMateThresh && !er.best_move.is_null(),
          "Endgame KR vs K proved forced mate");

    p.set_fen("8/P7/8/8/8/8/6kp/4K3 w - - 0 1");
    hist[0] = p.hash;
    auto er2 = solver.solve_endgame(p, hist, 1, 15.0, 12);
    CHECK(er2.best_move.to_uci() == "a7a8q" && er2.score_cp > 400, "Endgame promotion a7a8q");
  }

  // 3f. ChessTurboState GameState + TurboMcts<ChessTurboState> integration
  {
    UniformChessEvaluator eval;
    spinor_turbo::MctsConfig cfg;
    cfg.batch_size = 8;
    cfg.num_threads = 2;
    cfg.max_nodes = 4096;
    cfg.max_edges = 131072;
    spinor_turbo::TurboMcts<ChessTurboState> mcts(&eval, cfg);

    ChessTurboState st;
    st.set_fen("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1");
    spinor_turbo::SearchLimits lim;
    lim.max_sims = 64;
    lim.reuse_tree = false;
    auto res = mcts.Search(st, lim);
    CHECK(res.solver_root_hit == 1 && res.nn_evals == 0 &&
              Move(static_cast<uint16_t>(res.best_move)).to_uci() == "d1d8",
          "TurboMcts<ChessTurboState> root solver Mate-1");

    ChessTurboState st0;
    st0.set_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    spinor_turbo::SearchLimits lim0;
    lim0.movetime_ms = 10.0;
    lim0.reuse_tree = false;
    auto res0 = mcts.Search(st0, lim0);
    CHECK(res0.new_sims > 20 && res0.elapsed_ms <= 20.0 && mcts.CheckZeroLeakedVloss(),
          "TurboMcts<ChessTurboState> startpos 10ms equal-clock");
  }
}

static void bench_hot_paths() {
  std::cout << "=== 4. Microbenchmarks ===\n";
  Position p;
  p.set_fen("r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQ1RK1 b - - 2 8");
  MoveList mvs;
  uint8_t planes[1152];
  constexpr int N = 100000;

  auto t0 = std::chrono::steady_clock::now();
  uint64_t sink = 0;
  for (int i = 0; i < N; ++i) {
    p.generate_legal(mvs);
    sink += mvs.count;
  }
  double dt_mg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < N; ++i) {
    p.encode_planes_u8(planes);
    sink += planes[i & 1023];
  }
  double dt_enc = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  std::printf("  generate_legal: %.1f ns/call (%.2f M/s) | encode_planes_u8: %.1f ns/call (%.2f M/s) [sink=%llu]\n",
              1e9 * dt_mg / N, (N / 1e6) / dt_mg, 1e9 * dt_enc / N, (N / 1e6) / dt_enc,
              static_cast<unsigned long long>(sink));
}

int main(int argc, char** argv) {
  std::string data_dir;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (std::string(argv[i]) == "--data-dir") data_dir = argv[i + 1];
  }
  test_perft();
  test_canonical_planes_and_optional_val4k(data_dir);
  test_solver();
  bench_hot_paths();
  std::cout << "\nSUMMARY: " << g_pass << " PASS, " << g_fail << " FAIL\n";
  return g_fail == 0 ? 0 : 1;
}
