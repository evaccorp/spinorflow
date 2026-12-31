#pragma once

// =============================================================================
// Spinor Turbo :: Unified Zero-Overhead Evaluator & GameState Contract
//   Shared across:
//     - AVX2 + FMA + AVX-VNNI C++20 codegen (`spinor_ir_compiler`)
//     - Persistent-SMEM CUDA/PTX + CUDA Graph runtime (`mobius_fused_ptx.cuh`)
//     - Generic C++20 Equal-Clock Multi-Threaded MCTS (`turbo_mcts.h`)
//     - Chess / Go 9x9 / Hex 9x9 Bitboard + Solver Engines
//   Host C++20 & nvcc-safe (zero CUDA header dependency required here).
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#if defined(__AVX2__) && defined(__F16C__) && !defined(__CUDA_ARCH__)
#include <immintrin.h>
#endif

namespace spinor_turbo {

// Canonical game IDs (exact match to canonical MGD1 / MGV3 / MGV4 binary formats)
constexpr uint32_t kGameTTT   = 0u;
constexpr uint32_t kGameHex9  = 1u;
constexpr uint32_t kGameGo9   = 2u;
constexpr uint32_t kGameChess = 3u;
constexpr uint32_t kGameHex11 = 4u;

// Canonical policy head modes (exact match to MGV3 / MGV4)
constexpr uint32_t kPolicyPerSite     = 0u;
constexpr uint32_t kPolicyPerSitePass = 1u;
constexpr uint32_t kPolicyBilinear    = 2u;

// Canonical promotion head modes (exact match to MGV4)
constexpr uint32_t kPromoGlobal     = 0u;  // [n_promo] global promo logits/board
constexpr uint32_t kPromoSiteFromTo = 1u;  // [p_from(N, n_promo), p_to_glob(N, n_promo)] = 2*N*n_promo floats/board

// Static geometry & I/O contract exported by every evaluator backend
struct EvalSpec {
  uint32_t game_id     = kGameTTT;
  uint32_t policy_mode = kPolicyPerSite;
  int R                = 3;
  int C                = 3;
  int N                = 9;     // R * C board squares
  int C_in             = 3;     // bare-board input planes (TTT:3, Hex9:3, Go9:4, Chess:18)
  int n_actions        = 9;     // TTT:9, Hex9:81, Go9:82, Chess:4096, Hex11:121
  int n_promo          = 0;     // TTT/Hex/Go9:0, Chess:4 (Q, R, B, N)
  uint32_t promo_mode  = kPromoGlobal;  // 0=global [n_promo], 1=site-conditioned [2*N*n_promo]
  int pol_rank         = 0;     // >0 for factorized bilinear readout (e.g. Chess pol_rank=16)
  int max_batch        = 64;    // max B supported per ring-buffer slot

  constexpr int PlaneBytes() const noexcept { return C_in * N; }
  // Per-board float count for promotion payload (`EvalBuffer::promo`)
  constexpr int PromoFloats() const noexcept {
    return (n_promo <= 0) ? 0
                          : ((promo_mode == kPromoSiteFromTo) ? (2 * N * n_promo) : n_promo);
  }
  // Per-board uint16_t count for factorized bilinear FP16 payload:
  //   [qf(N, pol_rank), kt(N, pol_rank), bf(N), bt(N)]  (Chess N=64, r=16 -> 2,176 u16 = 4,352 B/bd)
  constexpr int FactorF16Stride() const noexcept {
    return (policy_mode == kPolicyBilinear && pol_rank > 0) ? (N * (2 * pol_rank + 2)) : 0;
  }
  constexpr size_t FactorF16Elems() const noexcept {
    return static_cast<size_t>(FactorF16Stride());
  }
};

// Standalone IEEE-754 Binary16 -> FP32 scalar unpack (nvcc-safe, zero external deps)
inline float Fp16BitsToF32(uint16_t h) noexcept {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t exp  = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  uint32_t f = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      f = sign;
    } else {
      // Subnormal: normalize mantissa
      uint32_t m = mant;
      int e = -14;
      while ((m & 0x400u) == 0u) { m <<= 1; --e; }
      m &= 0x3FFu;
      f = sign | (uint32_t(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f, sizeof(out));
  return out;
}

// Evaluate ONE legal move logit from Fusion #4 packed FP16 factorized bilinear output:
//   factor_f16 layout per board: [qf(N, r) pre-scaled by 1/sqrt(r), kt(N, r), bf(N), bt(N)]
//   Uses AVX2 + F16C `_mm256_cvtph_ps` + `_mm256_fmadd_ps` when available (< 5 ns/move!).
inline float EvalFactorizedMoveLogit(const uint16_t* factor_f16, int N, int pol_rank,
                                     int from_sq, int to_sq) noexcept {
  const uint16_t* qf = factor_f16 + size_t(from_sq) * size_t(pol_rank);
  const uint16_t* kt = factor_f16 + size_t(N + to_sq) * size_t(pol_rank);
  const size_t bias_off = size_t(2 * N) * size_t(pol_rank);
  float dot = 0.0f;
  int k = 0;
#if defined(__AVX2__) && defined(__F16C__) && !defined(__CUDA_ARCH__)
  if (pol_rank >= 8) {
    __m256 acc = _mm256_setzero_ps();
    for (; k + 8 <= pol_rank; k += 8) {
      const __m128i qh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qf + k));
      const __m128i kh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kt + k));
      acc = _mm256_fmadd_ps(_mm256_cvtph_ps(qh), _mm256_cvtph_ps(kh), acc);
    }
    const __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    dot = _mm_cvtss_f32(s);
  }
#endif
  for (; k < pol_rank; ++k) {
    dot += Fp16BitsToF32(qf[k]) * Fp16BitsToF32(kt[k]);
  }
  return dot + Fp16BitsToF32(factor_f16[bias_off + size_t(from_sq)]) +
         Fp16BitsToF32(factor_f16[bias_off + size_t(N + to_sq)]);
}

// Evaluate raw promotion logit for `(from_sq, to_sq, promo_idx)` under either:
//   - `kPromoGlobal` (0):     `promo_buf[promo_idx]`
//   - `kPromoSiteFromTo` (1): `p_from[from_sq, promo_idx] + p_to_glob[to_sq, promo_idx]`
//     where `promo_buf` stores `[p_from(N, n_promo), p_to_glob(N, n_promo)]`.
inline float EvalPromoLogit(const float* promo_buf, int N, int n_promo,
                            uint32_t promo_mode, int from_sq, int to_sq,
                            int promo_idx) noexcept {
  if (!promo_buf || promo_idx < 0 || promo_idx >= n_promo) return 0.0f;
  if (promo_mode == kPromoSiteFromTo) {
    const size_t n = static_cast<size_t>(N);
    const size_t np = static_cast<size_t>(n_promo);
    return promo_buf[size_t(from_sq) * np + size_t(promo_idx)] +
           promo_buf[(n + size_t(to_sq)) * np + size_t(promo_idx)];
  }
  return promo_buf[promo_idx];
}

// Zero-copy 64B-aligned / CUDA-pinned host batch I/O slot owned by an IEvaluator
struct EvalBuffer {
  uint8_t*  planes_u8  = nullptr; // [max_batch * C_in * N], CHW binary 0/1 (canonical STM)
  float*    logits     = nullptr; // [max_batch * n_actions], raw unmasked policy logits (may be nullptr if factor_f16)
  float*    val        = nullptr; // [max_batch], scalar value in [-1, 1] from STM perspective
  float*    mar        = nullptr; // [max_batch], optional margin output (may be nullptr)
  float*    promo      = nullptr; // [max_batch * n_promo], optional Chess promo logits (nullptr if n_promo==0)
  uint16_t* factor_f16 = nullptr; // [max_batch * FactorF16Stride()], optional Fusion #4 factorized bilinear FP16
  int       max_batch  = 0;
  int       slot_id    = 0;
};

// Unified evaluator interface for AVX2/VNNI CPU, Persistent-SMEM PTX GPU, & Hybrid backends.
// Minimum override set for any backend: Spec(), BackendName(), EvalBatch(...).
// Async GPU backends additionally override NumSlots(), AcquireSlot(), SubmitSlotAsync(), WaitSlot(), IsGpuBackend().
class IEvaluator {
 public:
  virtual ~IEvaluator() = default;

  virtual const EvalSpec& Spec() const = 0;
  virtual const char* BackendName() const = 0;
  virtual bool IsGpuBackend() const { return false; }

  // Primary synchronous batched evaluation on canonical CHW binary uint8 planes [B, C_in, N].
  // `out_mar` and `out_promo` may be nullptr when caller does not need them.
  virtual void EvalBatch(const uint8_t* planes_u8, int B,
                         float* out_logits, float* out_val,
                         float* out_mar = nullptr,
                         float* out_promo = nullptr) = 0;

  // Convenience float-plane overload (default converts >=0.5f -> 1u and calls EvalBatch; thread-safe).
  // CPU FP32 backends may override directly to avoid the u8 roundtrip.
  virtual void EvalBatchFloat(const float* planes_f32, int B,
                              float* out_logits, float* out_val,
                              float* out_mar = nullptr,
                              float* out_promo = nullptr) {
    const int n_el = B * Spec().PlaneBytes();
    thread_local std::vector<uint8_t> tmp_u8;
    if (int(tmp_u8.size()) < n_el) tmp_u8.resize(static_cast<size_t>(n_el));
    for (int i = 0; i < n_el; ++i) tmp_u8[static_cast<size_t>(i)] = (planes_f32[i] >= 0.5f) ? 1u : 0u;
    EvalBatch(tmp_u8.data(), B, out_logits, out_val, out_mar, out_promo);
  }

  // Zero-copy ring-buffer API for multi-threaded MCTS leaf batching & CPU/GPU overlap:
  //   1. AcquireSlot(s) returns direct pointers into pinned / 64B-aligned I/O buffers.
  //   2. MCTS workers encode boards directly into buf.planes_u8[k * PlaneBytes()].
  //   3. SubmitSlotAsync(s, B) enqueues GPU CUDA Graph (or runs AVX2 synchronously).
  //   4. WaitSlot(s) waits for completion; MCTS reads buf.logits / buf.val / buf.promo in-place!
  virtual int NumSlots() const { return 1; }

  virtual EvalBuffer AcquireSlot(int slot_id = 0) {
    EnsureDefaultSlot();
    EvalBuffer b = default_buf_;
    b.slot_id = slot_id;
    return b;
  }

  virtual void SubmitSlotAsync(int /*slot_id*/, int B) {
    EnsureDefaultSlot();
    EvalBatch(default_buf_.planes_u8, B,
              default_buf_.logits, default_buf_.val,
              default_buf_.mar, default_buf_.promo);
  }

  virtual void WaitSlot(int /*slot_id*/) {}

  // Returns true iff the most recent evaluation on `slot_id` populated `buf.factor_f16`
  // (when `buf.factor_f16 != nullptr && Spec().pol_rank > 0`). HybridEvaluator overrides this
  // so dense CPU slots and factorized GPU slots interoperate seamlessly on the same ring buffer!
  virtual bool IsSlotFactorized(int /*slot_id*/) const { return true; }

 protected:
  void EnsureDefaultSlot() {
    const auto& sp = Spec();
    const int mb = std::max(1, sp.max_batch);
    if (default_buf_.max_batch == mb && default_buf_.planes_u8 != nullptr) return;
    def_planes_.assign(static_cast<size_t>(mb) * static_cast<size_t>(sp.PlaneBytes()), 0u);
    def_logits_.assign(static_cast<size_t>(mb) * static_cast<size_t>(sp.n_actions), 0.0f);
    def_val_.assign(static_cast<size_t>(mb), 0.0f);
    def_mar_.assign(static_cast<size_t>(mb), 0.0f);
    if (sp.PromoFloats() > 0) {
      def_promo_.assign(static_cast<size_t>(mb) * static_cast<size_t>(sp.PromoFloats()), 0.0f);
    } else {
      def_promo_.clear();
    }
    default_buf_.planes_u8 = def_planes_.data();
    default_buf_.logits    = def_logits_.data();
    default_buf_.val       = def_val_.data();
    default_buf_.mar       = def_mar_.data();
    default_buf_.promo     = (sp.PromoFloats() > 0) ? def_promo_.data() : nullptr;
    default_buf_.max_batch = mb;
    default_buf_.slot_id   = 0;
  }

 private:
  std::vector<uint8_t> def_planes_;
  std::vector<float>   def_logits_;
  std::vector<float>   def_val_;
  std::vector<float>   def_mar_;
  std::vector<float>   def_promo_;
  EvalBuffer           default_buf_{};
};

// Hybrid AVX2+PTX Evaluator: routes tiny/root batches (B <= cpu_max_batch) to zero-launch-latency
// AVX2/VNNI CPU, and larger leaf batches (B > cpu_max_batch) to Persistent-SMEM PTX GPU!
class HybridEvaluator final : public IEvaluator {
 public:
  HybridEvaluator(IEvaluator* cpu_eval, IEvaluator* gpu_eval, int cpu_max_batch = 2)
      : cpu_(cpu_eval), gpu_(gpu_eval), cpu_max_batch_(std::max(0, cpu_max_batch)) {
    spec_ = gpu_ ? gpu_->Spec() : cpu_->Spec();
    if (cpu_ && gpu_) {
      spec_.max_batch = std::min(cpu_->Spec().max_batch, gpu_->Spec().max_batch);
      if (spec_.pol_rank == 0) spec_.pol_rank = cpu_->Spec().pol_rank;
    }
    cpu_is_factorized_ = (cpu_ != nullptr) && (cpu_->AcquireSlot(0).factor_f16 != nullptr);
    if (cpu_ && gpu_ && !cpu_is_factorized_ && gpu_->AcquireSlot(0).logits == nullptr) {
      // GPU slot omitted dense logits (factorized-only): back small CPU fallback buffer for B<=cpu_max_batch!
      const int n_slots = std::clamp(gpu_->NumSlots(), 1, 8);
      cpu_logits_stride_ = std::max(1, cpu_max_batch_) * std::max(1, spec_.n_actions);
      cpu_fallback_logits_.assign(size_t(n_slots) * size_t(cpu_logits_stride_), 0.0f);
    }
  }

  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override { return "Hybrid(AVX2+PTX)"; }
  bool IsGpuBackend() const override { return gpu_ != nullptr; }

  void EvalBatch(const uint8_t* planes_u8, int B,
                 float* out_logits, float* out_val,
                 float* out_mar = nullptr,
                 float* out_promo = nullptr) override {
    if (cpu_ && (B <= cpu_max_batch_ || !gpu_)) {
      cpu_->EvalBatch(planes_u8, B, out_logits, out_val, out_mar, out_promo);
    } else {
      gpu_->EvalBatch(planes_u8, B, out_logits, out_val, out_mar, out_promo);
    }
  }

  int NumSlots() const override { return gpu_ ? gpu_->NumSlots() : (cpu_ ? cpu_->NumSlots() : 1); }

  EvalBuffer AcquireSlot(int slot_id = 0) override {
    EvalBuffer buf = gpu_ ? gpu_->AcquireSlot(slot_id) : cpu_->AcquireSlot(slot_id);
    if (buf.logits == nullptr && !cpu_fallback_logits_.empty()) {
      const int s = slot_id % std::clamp(NumSlots(), 1, 8);
      buf.logits = cpu_fallback_logits_.data() + size_t(s) * size_t(cpu_logits_stride_);
    }
    return buf;
  }

  void SubmitSlotAsync(int slot_id, int B) override {
    if (cpu_ && (B <= cpu_max_batch_ || !gpu_)) {
      EvalBuffer buf = AcquireSlot(slot_id);
      cpu_->EvalBatch(buf.planes_u8, B, buf.logits, buf.val, buf.mar, buf.promo);
      slot_used_gpu_[slot_id & 7] = false;
    } else {
      gpu_->SubmitSlotAsync(slot_id, B);
      slot_used_gpu_[slot_id & 7] = true;
    }
  }

  void WaitSlot(int slot_id) override {
    if (gpu_ && slot_used_gpu_[slot_id & 7]) gpu_->WaitSlot(slot_id);
  }

  bool IsSlotFactorized(int slot_id) const override {
    return slot_used_gpu_[slot_id & 7]
        ? (gpu_ != nullptr && gpu_->IsSlotFactorized(slot_id))
        : (cpu_is_factorized_ && cpu_ != nullptr && cpu_->IsSlotFactorized(slot_id));
  }

 private:
  IEvaluator* cpu_ = nullptr;
  IEvaluator* gpu_ = nullptr;
  int cpu_max_batch_ = 2;
  bool cpu_is_factorized_ = false;
  int cpu_logits_stride_ = 0;
  std::vector<float> cpu_fallback_logits_;
  EvalSpec spec_{};
  bool slot_used_gpu_[8]{};
};

// =============================================================================
// Exact Tactical / Endgame Solver Result & GameState Duck-Typed C++20 Contract
//   Required GameState API for TurboMcts<GameState>:
//     using Move = uint32_t;                    // compact legal move encoding
//     static constexpr int kMaxLegalMoves = ...;// 9 (TTT), 81 (Hex9), 82 (Go9), 256 (Chess)
//     bool IsTerminal(float& out_val_stm) const;// true if terminal, value in [-1, 1] for STM
//     int  GenerateLegalMoves(Move* out) const; // fills out[0..n-1], returns n_legal
//     void ApplyMove(Move m);                   // advances state in-place, flipping STM
//     void EncodePlanes(uint8_t* out_u8) const; // writes CHW [C_in * N] binary 0/1 planes
//     int  PolicyIndex(Move m) const;           // maps m -> logit index in [0, n_actions)
//     int  PromoIndex(Move m) const;            // Chess promo -> 0..3 (Q/R/B/N), else -1
//     uint64_t Hash() const;                    // 64-bit Zobrist hash (for tree reuse)
//   Optional Solver Hooks (auto-detected via C++20 SFINAE, zero virtual overhead!):
//     SolverResult TryExactSolverRoot(double budget_ms) const;
//     SolverResult TryExactSolverNode() const;
//   Optional Symmetry Ensembling Hooks (auto-detected, zero overhead if absent!):
//     static constexpr int kSymCount = 8; // >1 enables root ensemble + random leaf sym (Go9=8, Hex9=2)
//     void EncodePlanesSym(int sym, uint8_t* out_u8) const;
//     int  UnmapPolicyIndex(int sym, int sym_policy_idx) const; // maps transformed NN idx -> original idx
//   Optional Symmetry-Invariant NN-TT Hooks (enables up to kSymCount-x more TT hits!):
//     int      MapPolicyIndex(int sym, int orig_policy_idx) const; // maps original idx -> transformed idx
//     uint64_t CanonicalHash(int* out_canon_sym) const;            // canonical hash + sym(orig -> canon)
// =============================================================================
struct SolverResult {
  bool     solved         = false;  // true iff exact terminal/tactical value or forced move proved
  bool     has_best_move  = false;  // true iff best_move should immediately win / override search
  uint32_t best_move      = 0u;     // forced winning / exact optimal move
  float    value          = 0.0f;   // proved value in [-1, 1] from side-to-move perspective
  int      nodes_searched = 0;      // solver telemetry
};

}  // namespace spinor_turbo
