#pragma once

// =============================================================================
// Spinor Turbo :: Ultra-Low-Latency Persistent-SMEM GPU Runtime (`spinor_gpu_runtime.cuh`)
//
// Implements `spinor_turbo::IEvaluator` over ANY codegen'd `spinor_turbo::ptx::<tag>::Model`:
//   - Zero-copy CUDA pinned host ring buffer (`num_slots` = 1..8, default 4)
//   - Dedicated non-blocking CUDA streams + timing-disabled events per slot
//   - CUDA Graph capture & O(1) lookup cache for fixed `B` batches (pre-captures
//     B in {1, 4, 8, 16, 32, 64} up to max_batch, lazily captures any other B <= max_batch)
//     for < 5 us launch overhead!
//   - Supports BOTH FP16 Tensor-Core and Per-Row INT8 + FP16-scale kernels!
//   - Automatic chunking for EvalBatch(B > max_batch) via double-buffered slots!
//   - Optional low-jitter spin-wait on WaitSlot() for tight equal-clock MCTS!
// =============================================================================

#include "eval_interface.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace spinor_turbo {

#ifndef SPINOR_GPU_CHECK
#define SPINOR_GPU_CHECK(call)                                                               \
  do {                                                                                       \
    cudaError_t err__ = (call);                                                              \
    if (err__ != cudaSuccess) {                                                              \
      std::fprintf(stderr, "SPINOR GPU CUDA error %s:%d: %s\n", __FILE__, __LINE__,          \
                   cudaGetErrorString(err__));                                               \
      std::abort();                                                                          \
    }                                                                                        \
  } while (0)
#endif

enum class GpuPrecision : int {
  kFP16     = 0,
  kINT8     = 1,
  kFP8_E4M3 = 2,
  kFP8_TC   = 3,
};

namespace gpu_detail {
template <typename M>
concept HasFP16 = requires { typename M::WeightsFP16; M::UploadFP16(); };
template <typename M>
concept HasINT8 = requires { typename M::WeightsINT8; M::UploadINT8(); };
template <typename M>
concept HasFP8 = requires { typename M::WeightsFP8; M::UploadFP8(); };
template <typename M>
concept HasFP8TC = requires { typename M::WeightsFP8TC; M::UploadFP8TC(); };

struct EmptyWeights {};
template <typename M> struct FP16WeightsOf  { using type = EmptyWeights; };
template <HasFP16 M>  struct FP16WeightsOf<M>  { using type = typename M::WeightsFP16;  };
template <typename M> struct INT8WeightsOf  { using type = EmptyWeights; };
template <HasINT8 M>  struct INT8WeightsOf<M>  { using type = typename M::WeightsINT8;  };
template <typename M> struct FP8WeightsOf   { using type = EmptyWeights; };
template <HasFP8 M>   struct FP8WeightsOf<M>   { using type = typename M::WeightsFP8;   };
template <typename M> struct FP8TCWeightsOf { using type = EmptyWeights; };
template <HasFP8TC M> struct FP8TCWeightsOf<M> { using type = typename M::WeightsFP8TC; };

template <typename M>
inline constexpr bool IsChessFactorized() noexcept {
  if constexpr (requires { M::kChessFactorized; }) {
    return M::kChessFactorized;
  } else {
    return false;
  }
}

template <typename M>
inline constexpr size_t CoopBytesPerBoard() noexcept {
  if constexpr (requires { M::kCoopBytesPerBoard; }) {
    return M::kCoopBytesPerBoard;
  } else {
    return 0u;
  }
}

template <typename M>
inline size_t Ups0FloatsFor(GpuPrecision p) {
  if (p == GpuPrecision::kFP8_TC) {
    if constexpr (requires { M::Ups0FloatsPerBoardFP8TC(); }) {
      return M::Ups0FloatsPerBoardFP8TC();
    } else {
      return M::Ups0FloatsPerBoard(true);
    }
  }
  if (p == GpuPrecision::kFP8_E4M3) {
    if constexpr (requires { M::Ups0FloatsPerBoardFP8(); }) {
      return M::Ups0FloatsPerBoardFP8();
    } else {
      return M::Ups0FloatsPerBoard(true);
    }
  }
  return M::Ups0FloatsPerBoard(p == GpuPrecision::kINT8);
}

inline void ExpandFactorizedF16ToDense(const uint16_t* fac, int B, int N, int pol_rank, float* dst_logits) noexcept {
  const size_t fstride = static_cast<size_t>(N) * static_cast<size_t>(2 * pol_rank + 2);
  const size_t astride = static_cast<size_t>(N) * static_cast<size_t>(N);
  for (int b = 0; b < B; ++b) {
    const uint16_t* fb = fac + static_cast<size_t>(b) * fstride;
    float* out = dst_logits + static_cast<size_t>(b) * astride;
    for (int fr = 0; fr < N; ++fr) {
      for (int to = 0; to < N; ++to) {
        out[fr * N + to] = EvalFactorizedMoveLogit(fb, N, pol_rank, fr, to);
      }
    }
  }
}
}  // namespace gpu_detail

struct GpuRuntimeConfig {
  GpuPrecision precision    = GpuPrecision::kFP16;
  int          max_batch    = 64;
  int          num_slots    = 4;     // 1..8 pinned ring-buffer slots
  bool         use_graphs   = true;  // capture CUDA Graphs for < 5 us launch overhead
  bool         precapture   = true;  // pre-capture B in {1, 4, 8, 16, 32, 64} at init
  bool         spin_wait    = false; // true = busy-poll cudaEventQuery (< 2 us wakeup jitter)
};

template <typename ModelTag>
class SpinorGpuEvaluator final : public IEvaluator {
 public:
  static constexpr int kMaxSlots = 8;

  explicit SpinorGpuEvaluator(const GpuRuntimeConfig& cfg = GpuRuntimeConfig{})
      : cfg_(cfg),
        prec_(cfg.precision),
        num_slots_(std::clamp(cfg.num_slots, 1, kMaxSlots)),
        spec_(ModelTag::MakeEvalSpec(std::max(1, cfg.max_batch))) {
    const char* pfx = "PTX-FP16(";
    if (prec_ == GpuPrecision::kFP8_TC) pfx = "PTX-FP8TC(";
    else if (prec_ == GpuPrecision::kFP8_E4M3) pfx = "PTX-FP8(";
    else if (prec_ == GpuPrecision::kINT8) pfx = "PTX-INT8(";
    backend_name_ = std::string(pfx) + ModelTag::Tag() + ")";

    if (prec_ == GpuPrecision::kFP8_TC) {
      if constexpr (gpu_detail::HasFP8TC<ModelTag>) {
        w_f8tc_ = ModelTag::UploadFP8TC();
      } else {
        std::fprintf(stderr, "SpinorGpuEvaluator: Model %s was compiled without FP8_TC support\n",
                     ModelTag::Tag());
        std::abort();
      }
    } else if (prec_ == GpuPrecision::kFP8_E4M3) {
      if constexpr (gpu_detail::HasFP8<ModelTag>) {
        w_f8_ = ModelTag::UploadFP8();
      } else {
        std::fprintf(stderr, "SpinorGpuEvaluator: Model %s was compiled without FP8_E4M3 support\n",
                     ModelTag::Tag());
        std::abort();
      }
    } else if (prec_ == GpuPrecision::kINT8) {
      if constexpr (gpu_detail::HasINT8<ModelTag>) {
        w_i8_ = ModelTag::UploadINT8();
      } else {
        std::fprintf(stderr, "SpinorGpuEvaluator: Model %s was compiled without INT8 support\n",
                     ModelTag::Tag());
        std::abort();
      }
    } else {
      if constexpr (gpu_detail::HasFP16<ModelTag>) {
        w_f16_ = ModelTag::UploadFP16();
      } else {
        std::fprintf(stderr, "SpinorGpuEvaluator: Model %s was compiled without FP16 support\n",
                     ModelTag::Tag());
        std::abort();
      }
    }

    const size_t mb = static_cast<size_t>(spec_.max_batch);
    const size_t plane_bytes = mb * static_cast<size_t>(spec_.PlaneBytes());
    const size_t logit_bytes = mb * static_cast<size_t>(spec_.n_actions) * sizeof(float);
    const size_t factor_elems = static_cast<size_t>(spec_.FactorF16Stride());
    const size_t factor_bytes = kIsFactorized ? (mb * factor_elems * sizeof(uint16_t)) : 0u;
    const size_t val_bytes   = mb * sizeof(float);
    const size_t mar_bytes   = mb * sizeof(float);
    const size_t promo_bytes = (spec_.n_promo > 0)
                                   ? (mb * static_cast<size_t>(spec_.n_promo) * sizeof(float))
                                   : 0u;
    const size_t ups0_floats = gpu_detail::Ups0FloatsFor<ModelTag>(prec_);
    const size_t ups0_bytes  = mb * ups0_floats * sizeof(float);
    const size_t coop_bytes  = mb * gpu_detail::CoopBytesPerBoard<ModelTag>();

    for (int s = 0; s < num_slots_; ++s) {
      auto& sl = slots_[static_cast<size_t>(s)];
      SPINOR_GPU_CHECK(cudaStreamCreateWithFlags(&sl.stream, cudaStreamNonBlocking));
      SPINOR_GPU_CHECK(cudaEventCreateWithFlags(&sl.done_ev, cudaEventDisableTiming));

      SPINOR_GPU_CHECK(cudaMallocHost(&sl.h_planes, plane_bytes));
      if (kIsFactorized) {
        SPINOR_GPU_CHECK(cudaMallocHost(&sl.h_factor_f16, factor_bytes));
      } else {
        SPINOR_GPU_CHECK(cudaMallocHost(&sl.h_logits, logit_bytes));
      }
      SPINOR_GPU_CHECK(cudaMallocHost(&sl.h_val, val_bytes));
      SPINOR_GPU_CHECK(cudaMallocHost(&sl.h_mar, mar_bytes));
      if (promo_bytes > 0) SPINOR_GPU_CHECK(cudaMallocHost(&sl.h_promo, promo_bytes));

      SPINOR_GPU_CHECK(cudaMalloc(&sl.d_planes, plane_bytes));
      if (kIsFactorized) {
        SPINOR_GPU_CHECK(cudaMalloc(&sl.d_factor_f16, factor_bytes));
      } else {
        SPINOR_GPU_CHECK(cudaMalloc(&sl.d_logits, logit_bytes));
      }
      SPINOR_GPU_CHECK(cudaMalloc(&sl.d_val, val_bytes));
      SPINOR_GPU_CHECK(cudaMalloc(&sl.d_mar, mar_bytes));
      if (promo_bytes > 0) SPINOR_GPU_CHECK(cudaMalloc(&sl.d_promo, promo_bytes));
      if (ups0_bytes > 0) SPINOR_GPU_CHECK(cudaMalloc(&sl.d_ups0, ups0_bytes));
      if (coop_bytes > 0) {
        SPINOR_GPU_CHECK(cudaMalloc(&sl.d_coop, coop_bytes));
        SPINOR_GPU_CHECK(cudaMemset(sl.d_coop, 0, coop_bytes));
      }

      std::memset(sl.h_planes, 0, plane_bytes);
      SPINOR_GPU_CHECK(cudaMemset(sl.d_planes, 0, plane_bytes));
      sl.graphs.assign(mb + 1u, nullptr);
      sl.execs.assign(mb + 1u, nullptr);
    }

    // Warm up kernel attributes + optionally pre-capture fixed MCTS batch graphs!
    if (cfg_.use_graphs && cfg_.precapture) {
      static constexpr int kFixedBs[] = {1, 4, 8, 16, 32, 64};
      for (int s = 0; s < num_slots_; ++s) {
        for (int b : kFixedBs) {
          if (b <= spec_.max_batch) {
            EnsureGraphCaptured(slots_[static_cast<size_t>(s)], b);
          }
        }
      }
      // Run one silent warmup launch on slot 0, B=1 to prime instruction cache & CUDA context!
      SubmitSlotAsync(0, 1);
      WaitSlot(0);
    }
  }

  ~SpinorGpuEvaluator() override {
    for (int s = 0; s < num_slots_; ++s) {
      auto& sl = slots_[static_cast<size_t>(s)];
      if (sl.stream) cudaStreamSynchronize(sl.stream);
      for (auto& ex : sl.execs) {
        if (ex) cudaGraphExecDestroy(ex);
      }
      for (auto& gr : sl.graphs) {
        if (gr) cudaGraphDestroy(gr);
      }
      if (sl.done_ev) cudaEventDestroy(sl.done_ev);
      if (sl.stream) cudaStreamDestroy(sl.stream);
      if (sl.h_planes) cudaFreeHost(sl.h_planes);
      if (sl.h_logits) cudaFreeHost(sl.h_logits);
      if (sl.h_factor_f16) cudaFreeHost(sl.h_factor_f16);
      if (sl.h_val) cudaFreeHost(sl.h_val);
      if (sl.h_mar) cudaFreeHost(sl.h_mar);
      if (sl.h_promo) cudaFreeHost(sl.h_promo);
      if (sl.d_planes) cudaFree(sl.d_planes);
      if (sl.d_logits) cudaFree(sl.d_logits);
      if (sl.d_factor_f16) cudaFree(sl.d_factor_f16);
      if (sl.d_val) cudaFree(sl.d_val);
      if (sl.d_mar) cudaFree(sl.d_mar);
      if (sl.d_promo) cudaFree(sl.d_promo);
      if (sl.d_ups0) cudaFree(sl.d_ups0);
      if (sl.d_coop) cudaFree(sl.d_coop);
    }
    if (prec_ == GpuPrecision::kFP8_TC) {
      if constexpr (gpu_detail::HasFP8TC<ModelTag>) ModelTag::FreeFP8TC(w_f8tc_);
    } else if (prec_ == GpuPrecision::kFP8_E4M3) {
      if constexpr (gpu_detail::HasFP8<ModelTag>) ModelTag::FreeFP8(w_f8_);
    } else if (prec_ == GpuPrecision::kINT8) {
      if constexpr (gpu_detail::HasINT8<ModelTag>) ModelTag::FreeINT8(w_i8_);
    } else {
      if constexpr (gpu_detail::HasFP16<ModelTag>) ModelTag::FreeFP16(w_f16_);
    }
  }

  SpinorGpuEvaluator(const SpinorGpuEvaluator&) = delete;
  SpinorGpuEvaluator& operator=(const SpinorGpuEvaluator&) = delete;

  const EvalSpec& Spec() const override { return spec_; }
  const char* BackendName() const override { return backend_name_.c_str(); }
  bool IsGpuBackend() const override { return true; }
  int NumSlots() const override { return num_slots_; }
  bool IsSlotFactorized(int /*slot_id*/) const override { return kIsFactorized; }

  EvalBuffer AcquireSlot(int slot_id = 0) override {
    const int s = ((slot_id % num_slots_) + num_slots_) % num_slots_;
    auto& sl = slots_[static_cast<size_t>(s)];
    EvalBuffer buf{};
    buf.planes_u8  = sl.h_planes;
    buf.logits     = sl.h_logits;
    buf.val        = sl.h_val;
    buf.mar        = sl.h_mar;
    buf.promo      = sl.h_promo;
    buf.factor_f16 = sl.h_factor_f16;
    buf.max_batch  = spec_.max_batch;
    buf.slot_id    = s;
    return buf;
  }

  void SubmitSlotAsync(int slot_id, int B) override {
    if (B <= 0) return;
    const int s = ((slot_id % num_slots_) + num_slots_) % num_slots_;
    auto& sl = slots_[static_cast<size_t>(s)];
    if (B > spec_.max_batch) {
      std::fprintf(stderr, "SpinorGpuEvaluator::SubmitSlotAsync: B=%d > max_batch=%d\n",
                   B, spec_.max_batch);
      std::abort();
    }
    if (cfg_.use_graphs) {
      EnsureGraphCaptured(sl, B);
      SPINOR_GPU_CHECK(cudaGraphLaunch(sl.execs[static_cast<size_t>(B)], sl.stream));
    } else {
      EnqueueSlotWork(sl, B);
    }
    SPINOR_GPU_CHECK(cudaEventRecord(sl.done_ev, sl.stream));
    sl.in_flight = true;
  }

  void WaitSlot(int slot_id) override {
    const int s = ((slot_id % num_slots_) + num_slots_) % num_slots_;
    auto& sl = slots_[static_cast<size_t>(s)];
    if (!sl.in_flight) return;
    if (cfg_.spin_wait) {
      cudaError_t q = cudaErrorNotReady;
      while ((q = cudaEventQuery(sl.done_ev)) == cudaErrorNotReady) {
        // Low-jitter spin-wait
      }
      SPINOR_GPU_CHECK(q);
    } else {
      SPINOR_GPU_CHECK(cudaEventSynchronize(sl.done_ev));
    }
    sl.in_flight = false;
  }

  void EvalBatch(const uint8_t* planes_u8, int B,
                 float* out_logits, float* out_val,
                 float* out_mar = nullptr,
                 float* out_promo = nullptr) override {
    if (B <= 0) return;
    const size_t pb = static_cast<size_t>(spec_.PlaneBytes());
    const size_t na = static_cast<size_t>(spec_.n_actions);
    const size_t np = static_cast<size_t>(spec_.n_promo);

    if (B <= spec_.max_batch) {
      EvalBuffer buf = AcquireSlot(0);
      std::memcpy(buf.planes_u8, planes_u8, static_cast<size_t>(B) * pb);
      SubmitSlotAsync(0, B);
      WaitSlot(0);
      if (out_logits) {
        if (kIsFactorized && buf.factor_f16) {
          gpu_detail::ExpandFactorizedF16ToDense(buf.factor_f16, B, spec_.N, spec_.pol_rank, out_logits);
        } else if (buf.logits) {
          std::memcpy(out_logits, buf.logits, static_cast<size_t>(B) * na * sizeof(float));
        }
      }
      if (out_val)    std::memcpy(out_val,    buf.val,    static_cast<size_t>(B) * sizeof(float));
      if (out_mar)    std::memcpy(out_mar,    buf.mar,    static_cast<size_t>(B) * sizeof(float));
      if (out_promo && np > 0) {
        std::memcpy(out_promo, buf.promo, static_cast<size_t>(B) * np * sizeof(float));
      }
      return;
    }

    // Automatic double-buffered chunking for B > max_batch!
    const int pipe_slots = std::min(2, num_slots_);
    int off = 0;
    int pending_slot = -1;
    int pending_off = 0;
    int pending_cnt = 0;
    int cur_slot = 0;

    auto drain_pending = [&]() {
      if (pending_slot < 0) return;
      WaitSlot(pending_slot);
      EvalBuffer b = AcquireSlot(pending_slot);
      if (out_logits) {
        if (kIsFactorized && b.factor_f16) {
          gpu_detail::ExpandFactorizedF16ToDense(
              b.factor_f16, pending_cnt, spec_.N, spec_.pol_rank,
              out_logits + static_cast<size_t>(pending_off) * na);
        } else if (b.logits) {
          std::memcpy(out_logits + static_cast<size_t>(pending_off) * na,
                      b.logits, static_cast<size_t>(pending_cnt) * na * sizeof(float));
        }
      }
      if (out_val) {
        std::memcpy(out_val + static_cast<size_t>(pending_off),
                    b.val, static_cast<size_t>(pending_cnt) * sizeof(float));
      }
      if (out_mar) {
        std::memcpy(out_mar + static_cast<size_t>(pending_off),
                    b.mar, static_cast<size_t>(pending_cnt) * sizeof(float));
      }
      if (out_promo && np > 0) {
        std::memcpy(out_promo + static_cast<size_t>(pending_off) * np,
                    b.promo, static_cast<size_t>(pending_cnt) * np * sizeof(float));
      }
      pending_slot = -1;
    };

    while (off < B) {
      const int cnt = std::min(spec_.max_batch, B - off);
      if (pipe_slots == 1) drain_pending();
      EvalBuffer b = AcquireSlot(cur_slot);
      std::memcpy(b.planes_u8, planes_u8 + static_cast<size_t>(off) * pb, static_cast<size_t>(cnt) * pb);
      SubmitSlotAsync(cur_slot, cnt);
      drain_pending();
      pending_slot = cur_slot;
      pending_off = off;
      pending_cnt = cnt;
      off += cnt;
      cur_slot = (cur_slot + 1) % pipe_slots;
    }
    drain_pending();
  }

  // Device-resident kernel-only launch (for micro-benchmarking or 100% GPU-resident pipelines)
  void LaunchKernelOnlyOnSlot(int slot_id, int B) {
    const int s = ((slot_id % num_slots_) + num_slots_) % num_slots_;
    auto& sl = slots_[static_cast<size_t>(s)];
    LaunchModelKernel(sl, B);
  }

  void SyncSlotStream(int slot_id) {
    const int s = ((slot_id % num_slots_) + num_slots_) % num_slots_;
    SPINOR_GPU_CHECK(cudaStreamSynchronize(slots_[static_cast<size_t>(s)].stream));
  }

  cudaStream_t SlotStream(int slot_id = 0) const {
    const int s = ((slot_id % num_slots_) + num_slots_) % num_slots_;
    return slots_[static_cast<size_t>(s)].stream;
  }

  void CopyHostPlanesToSlotDevice(int slot_id, const uint8_t* planes_u8, int B) {
    const int s = ((slot_id % num_slots_) + num_slots_) % num_slots_;
    auto& sl = slots_[static_cast<size_t>(s)];
    const size_t bytes = static_cast<size_t>(B) * static_cast<size_t>(spec_.PlaneBytes());
    std::memcpy(sl.h_planes, planes_u8, bytes);
    SPINOR_GPU_CHECK(cudaMemcpyAsync(sl.d_planes, sl.h_planes, bytes, cudaMemcpyHostToDevice, sl.stream));
    SPINOR_GPU_CHECK(cudaStreamSynchronize(sl.stream));
  }

 private:
  struct Slot {
    cudaStream_t stream       = nullptr;
    cudaEvent_t  done_ev      = nullptr;
    uint8_t*     h_planes     = nullptr;
    float*       h_logits     = nullptr;
    uint16_t*    h_factor_f16 = nullptr;
    float*       h_val        = nullptr;
    float*       h_mar        = nullptr;
    float*       h_promo      = nullptr;
    uint8_t*     d_planes     = nullptr;
    float*       d_logits     = nullptr;
    uint16_t*    d_factor_f16 = nullptr;
    float*       d_val        = nullptr;
    float*       d_mar        = nullptr;
    float*       d_promo      = nullptr;
    float*       d_ups0       = nullptr;
    void*        d_coop       = nullptr;
    bool         in_flight    = false;
    std::vector<cudaGraph_t>     graphs;
    std::vector<cudaGraphExec_t> execs;
  };

  void LaunchModelKernel(Slot& sl, int B) {
    float* d_pol_out = kIsFactorized ? reinterpret_cast<float*>(sl.d_factor_f16) : sl.d_logits;
    if (prec_ == GpuPrecision::kFP8_TC) {
      if constexpr (gpu_detail::HasFP8TC<ModelTag>) {
        ModelTag::LaunchFP8TC(sl.d_planes, B, w_f8tc_, sl.d_ups0,
                              d_pol_out, sl.d_val, sl.d_mar, sl.d_promo, sl.stream, sl.d_coop);
      }
    } else if (prec_ == GpuPrecision::kFP8_E4M3) {
      if constexpr (gpu_detail::HasFP8<ModelTag>) {
        if constexpr (requires { ModelTag::LaunchFP8(sl.d_planes, B, w_f8_, sl.d_ups0, d_pol_out, sl.d_val, sl.d_mar, sl.d_promo, sl.stream, sl.d_coop); }) {
          ModelTag::LaunchFP8(sl.d_planes, B, w_f8_, sl.d_ups0,
                              d_pol_out, sl.d_val, sl.d_mar, sl.d_promo, sl.stream, sl.d_coop);
        } else {
          ModelTag::LaunchFP8(sl.d_planes, B, w_f8_, sl.d_ups0,
                              d_pol_out, sl.d_val, sl.d_mar, sl.d_promo, sl.stream);
        }
      }
    } else if (prec_ == GpuPrecision::kINT8) {
      if constexpr (gpu_detail::HasINT8<ModelTag>) {
        if constexpr (requires { ModelTag::LaunchINT8(sl.d_planes, B, w_i8_, sl.d_ups0, d_pol_out, sl.d_val, sl.d_mar, sl.d_promo, sl.stream, sl.d_coop); }) {
          ModelTag::LaunchINT8(sl.d_planes, B, w_i8_, sl.d_ups0,
                               d_pol_out, sl.d_val, sl.d_mar, sl.d_promo, sl.stream, sl.d_coop);
        } else {
          ModelTag::LaunchINT8(sl.d_planes, B, w_i8_, sl.d_ups0,
                               d_pol_out, sl.d_val, sl.d_mar, sl.d_promo, sl.stream);
        }
      }
    } else {
      if constexpr (gpu_detail::HasFP16<ModelTag>) {
        if constexpr (requires { ModelTag::LaunchFP16(sl.d_planes, B, w_f16_, sl.d_ups0, d_pol_out, sl.d_val, sl.d_mar, sl.d_promo, sl.stream, sl.d_coop); }) {
          ModelTag::LaunchFP16(sl.d_planes, B, w_f16_, sl.d_ups0,
                               d_pol_out, sl.d_val, sl.d_mar, sl.d_promo, sl.stream, sl.d_coop);
        } else {
          ModelTag::LaunchFP16(sl.d_planes, B, w_f16_, sl.d_ups0,
                               d_pol_out, sl.d_val, sl.d_mar, sl.d_promo, sl.stream);
        }
      }
    }
  }

  void EnqueueSlotWork(Slot& sl, int B) {
    const size_t pb = static_cast<size_t>(B) * static_cast<size_t>(spec_.PlaneBytes());
    const size_t vb = static_cast<size_t>(B) * sizeof(float);
    SPINOR_GPU_CHECK(cudaMemcpyAsync(sl.d_planes, sl.h_planes, pb, cudaMemcpyHostToDevice, sl.stream));
    LaunchModelKernel(sl, B);
    if (kIsFactorized) {
      const size_t fb = static_cast<size_t>(B) * static_cast<size_t>(spec_.FactorF16Stride()) * sizeof(uint16_t);
      SPINOR_GPU_CHECK(cudaMemcpyAsync(sl.h_factor_f16, sl.d_factor_f16, fb, cudaMemcpyDeviceToHost, sl.stream));
    } else {
      const size_t lb = static_cast<size_t>(B) * static_cast<size_t>(spec_.n_actions) * sizeof(float);
      SPINOR_GPU_CHECK(cudaMemcpyAsync(sl.h_logits, sl.d_logits, lb, cudaMemcpyDeviceToHost, sl.stream));
    }
    SPINOR_GPU_CHECK(cudaMemcpyAsync(sl.h_val,    sl.d_val,    vb, cudaMemcpyDeviceToHost, sl.stream));
    SPINOR_GPU_CHECK(cudaMemcpyAsync(sl.h_mar,    sl.d_mar,    vb, cudaMemcpyDeviceToHost, sl.stream));
    if (spec_.n_promo > 0 && sl.h_promo && sl.d_promo) {
      const size_t prb = static_cast<size_t>(B) * static_cast<size_t>(spec_.n_promo) * sizeof(float);
      SPINOR_GPU_CHECK(cudaMemcpyAsync(sl.h_promo, sl.d_promo, prb, cudaMemcpyDeviceToHost, sl.stream));
    }
  }

  void EnsureGraphCaptured(Slot& sl, int B) {
    const size_t idx = static_cast<size_t>(B);
    if (sl.execs[idx] != nullptr) return;
    // Configure kernel attributes BEFORE entering stream capture!
    if (!attrs_primed_) {
      LaunchModelKernel(sl, 1);
      SPINOR_GPU_CHECK(cudaStreamSynchronize(sl.stream));
      attrs_primed_ = true;
    }

    SPINOR_GPU_CHECK(cudaStreamBeginCapture(sl.stream, cudaStreamCaptureModeRelaxed));
    EnqueueSlotWork(sl, B);
    SPINOR_GPU_CHECK(cudaStreamEndCapture(sl.stream, &sl.graphs[idx]));
    SPINOR_GPU_CHECK(cudaGraphInstantiate(&sl.execs[idx], sl.graphs[idx], nullptr, nullptr, 0));
  }

  static constexpr bool kIsFactorized = gpu_detail::IsChessFactorized<ModelTag>();

  GpuRuntimeConfig cfg_{};
  GpuPrecision prec_ = GpuPrecision::kFP16;
  int num_slots_ = 4;
  bool attrs_primed_ = false;
  EvalSpec spec_{};
  std::string backend_name_;
  typename gpu_detail::FP16WeightsOf<ModelTag>::type  w_f16_{};
  typename gpu_detail::INT8WeightsOf<ModelTag>::type  w_i8_{};
  typename gpu_detail::FP8WeightsOf<ModelTag>::type   w_f8_{};
  typename gpu_detail::FP8TCWeightsOf<ModelTag>::type w_f8tc_{};
  std::array<Slot, kMaxSlots> slots_{};
};

}  // namespace spinor_turbo
