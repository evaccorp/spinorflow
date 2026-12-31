#pragma once

// =============================================================================
// SpinorFlow v3 :: Pure C++20 Multi-Objective Combinatorial Schedule Autotuner
//                  (`schedule_autotuner.h`)
//
//   Zero-Python, -fno-exceptions / -fno-rtti compatible schedule optimizer
//   sweeping codegen-backed (tile_m, tile_n, tile_k, smem_swizzle,
//   cmem_split, in_reg_dequant, l1_k_blk, vnni_mask, block_threads) schedules
//   against analytical GPU (sm_80/86/89/90/120/120a) and CPU (AVX2+FMA+VNNI /
//   AVX-512+VNNI / portable scalar) roofline + bank-conflict + L1/L2 cache +
//   register cost models, strictly enforcing:
//     - SMEM <= smem_limit (101,376 B on sm_89/sm_120)
//     - cmem <= 65,536 B
//     - GPU regs <= 128 (0 local/stack spills)
//     - AVX2 YMMs <= 16 (0 register spills)
//
//   Every selected schedule knob is wired directly into `codegen_ptx_cpp.h`
//   and `codegen_avx2_cpp.h`.
// =============================================================================

#include "fusion_ir.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace spinor_turbo {

struct AutotuneCandidateSchedule {
  int tile_m = 16;
  int tile_n = 16;
  int tile_k = 16;
  int smem_swizzle = 2;              // 0=linear, 1=xor2, 2=SwizH2(xor4), 3=xor8
  size_t cmem_split_bytes = 65536u;  // constant-bank budget split (<= 65,536 B)
  bool in_reg_dequant = true;        // in-register NF3/NF4 dequant vs SMEM staging
  int l1_k_blk = 64;                 // CPU L1d K-blocking factor
  uint64_t vnni_mask = ~uint64_t(0); // bitmask over vnni_eligible_ops
  int block_threads = 512;           // CTA threads (128..512)
  int cpu_tile_c = 32;               // 3x4 FMA 32-col tile (16 YMMs, 0 spills)
};

struct AutotuneEvalPoint {
  AutotuneCandidateSchedule sched;
  double est_gpu_us = 0.0;
  double est_cpu_us = 0.0;
  double composite_score = 0.0;
  size_t peak_smem_bytes = 0u;
  size_t total_cmem_bytes = 0u;
  int peak_gpu_regs = 0;
  int peak_avx2_ymms = 0;
};

struct AutotuneConfig {
  size_t gpu_smem_limit = 101376u;
  size_t gpu_cmem_limit = 65536u;
  int gpu_reg_limit = 128;
  int avx2_ymm_limit = 16;
  double gpu_weight = 0.55;
  double cpu_weight = 0.45;
  // Maximum combinatorial schedules to evaluate (0 = exhaustive full Cartesian sweep).
  uint64_t max_candidates = 120000u;
  bool prefer_exact_fp32_cpu = false;
  size_t max_pareto_points = 24u;
};

struct AutotuneResult {
  std::string model_name;
  std::string gpu_arch;
  std::string cpu_isa;
  bool found_valid = false;
  AutotuneEvalPoint best;
  std::vector<AutotuneEvalPoint> pareto_frontier;
  uint64_t evaluated_candidates = 0u;
  uint64_t valid_candidates = 0u;
  uint64_t rejected_smem = 0u;
  uint64_t rejected_cmem = 0u;
  uint64_t rejected_regs = 0u;
  uint64_t rejected_ymms = 0u;
  double elapsed_sec = 0.0;
  double schedules_per_sec = 0.0;

  std::string ToJson() const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\n"
       << "  \"schema_version\": \"spinorflow.v3.autotune_result\",\n"
       << "  \"model_name\": \"" << model_name << "\",\n"
       << "  \"gpu_arch\": \"" << gpu_arch << "\",\n"
       << "  \"cpu_isa\": \"" << cpu_isa << "\",\n"
       << "  \"found_valid\": " << (found_valid ? "true" : "false") << ",\n"
       << "  \"evaluated_candidates\": " << evaluated_candidates << ",\n"
       << "  \"valid_candidates\": " << valid_candidates << ",\n"
       << "  \"rejected\": {\"smem\": " << rejected_smem
       << ", \"cmem\": " << rejected_cmem
       << ", \"regs\": " << rejected_regs
       << ", \"ymms\": " << rejected_ymms << "},\n"
       << "  \"elapsed_ms\": " << (elapsed_sec * 1000.0) << ",\n"
       << "  \"schedules_per_sec\": " << std::setprecision(1) << schedules_per_sec << ",\n"
       << std::setprecision(3)
       << "  \"best_schedule\": {\n"
       << "    \"tile_m\": " << best.sched.tile_m
       << ", \"tile_n\": " << best.sched.tile_n
       << ", \"tile_k\": " << best.sched.tile_k
       << ", \"smem_swizzle\": " << best.sched.smem_swizzle
       << ", \"cmem_split_bytes\": " << best.sched.cmem_split_bytes
       << ", \"in_reg_dequant\": " << (best.sched.in_reg_dequant ? "true" : "false")
       << ", \"l1_k_blk\": " << best.sched.l1_k_blk
       << ", \"vnni_mask\": " << best.sched.vnni_mask
       << ", \"block_threads\": " << best.sched.block_threads
       << ", \"cpu_tile_c\": " << best.sched.cpu_tile_c << ",\n"
       << "    \"peak_smem_bytes\": " << best.peak_smem_bytes
       << ", \"total_cmem_bytes\": " << best.total_cmem_bytes
       << ", \"peak_gpu_regs\": " << best.peak_gpu_regs
       << ", \"peak_avx2_ymms\": " << best.peak_avx2_ymms
       << ", \"est_gpu_us\": " << best.est_gpu_us
       << ", \"est_cpu_us\": " << best.est_cpu_us << "\n"
       << "  },\n"
       << "  \"pareto_frontier_size\": " << pareto_frontier.size() << ",\n"
       << "  \"pareto_frontier\": [\n";
    for (size_t i = 0; i < pareto_frontier.size(); ++i) {
      const auto& p = pareto_frontier[i];
      os << "    {\"tile_m\": " << p.sched.tile_m
         << ", \"tile_n\": " << p.sched.tile_n
         << ", \"tile_k\": " << p.sched.tile_k
         << ", \"swizzle\": " << p.sched.smem_swizzle
         << ", \"cmem_split\": " << p.sched.cmem_split_bytes
         << ", \"in_reg_dq\": " << (p.sched.in_reg_dequant ? "true" : "false")
         << ", \"l1_k_blk\": " << p.sched.l1_k_blk
         << ", \"vnni_mask\": " << p.sched.vnni_mask
         << ", \"threads\": " << p.sched.block_threads
         << ", \"smem_b\": " << p.peak_smem_bytes
         << ", \"cmem_b\": " << p.total_cmem_bytes
         << ", \"regs\": " << p.peak_gpu_regs
         << ", \"ymms\": " << p.peak_avx2_ymms
         << ", \"gpu_us\": " << p.est_gpu_us
         << ", \"cpu_us\": " << p.est_cpu_us << "}"
         << (i + 1u < pareto_frontier.size() ? "," : "") << "\n";
    }
    os << "  ]\n}";
    return os.str();
  }
};

namespace detail_autotune {

struct GpuArchModel {
  double sm_tc_tflops = 0.645;   // per-SM FP16 MMA peak TFLOPS (sm_89: 82.6 / 128 SMs)
  double l2_bw_gbps   = 2800.0;  // aggregate L2 effective bandwidth
  double smem_bw_gbps = 19000.0; // aggregate SMEM bandwidth
  size_t smem_cap     = 101376u;
  int max_regs        = 128;
  bool has_nvfp4      = false;
  bool has_fp8_tc     = false;
};

inline GpuArchModel GetGpuArchModel(const std::string& arch) noexcept {
  GpuArchModel m;
  if (arch == "sm_80") {
    m.sm_tc_tflops = 1.44; m.l2_bw_gbps = 3600.0; m.smem_cap = 167936u;
  } else if (arch == "sm_86") {
    m.sm_tc_tflops = 0.56; m.l2_bw_gbps = 1900.0; m.smem_cap = 101376u;
  } else if (arch == "sm_90") {
    m.sm_tc_tflops = 2.23; m.l2_bw_gbps = 5200.0; m.smem_cap = 232448u;
    m.has_fp8_tc = true;
  } else if (arch == "sm_120" || arch == "sm_120a") {
    // Blackwell consumer GB202 (RTX 5090): 170 SMs, 99 KiB opt-in SMEM, 96 MiB L2,
    // native FP16 m16n8k16, FP8 m16n8k32, and block-scaled NVFP4 m16n8k64.
    m.sm_tc_tflops = 1.23; m.l2_bw_gbps = 4800.0; m.smem_bw_gbps = 28000.0;
    m.smem_cap = 101376u;
    m.has_fp8_tc = true;
    m.has_nvfp4 = (arch == "sm_120a" || arch == "sm_120");
  } else {
    // sm_89 (Ada Lovelace, RTX 4090: 128 SMs, 101,376 B opt-in SMEM, 72 MiB L2)
    m.sm_tc_tflops = 0.645; m.l2_bw_gbps = 2800.0; m.smem_cap = 101376u;
    m.has_fp8_tc = true;
  }
  return m;
}

struct CpuIsaModel {
  double fma_gflops  = 115.0;  // single-core AVX2+FMA sustained GFLOPS
  double vnni_gflops = 195.0;  // single-core AVX-VNNI INT8 sustained GOPS
  bool has_vnni      = true;
  bool has_avx2      = true;
  bool has_avx512    = false;
  size_t l1d_bytes   = 49152u; // 48 KiB L1d per core
  size_t l2_bytes    = 2097152u;
};

inline CpuIsaModel GetCpuIsaModel(const std::string& isa) noexcept {
  CpuIsaModel m;
  if (isa == "portable_scalar") {
    m.fma_gflops = 14.0; m.vnni_gflops = 14.0; m.has_vnni = false; m.has_avx2 = false;
  } else if (isa == "avx2_fma") {
    m.fma_gflops = 115.0; m.vnni_gflops = 115.0; m.has_vnni = false; m.has_avx2 = true;
  } else if (isa == "avx512_vnni" || isa == "zen5_avx512") {
    m.fma_gflops = 240.0; m.vnni_gflops = 440.0; m.has_vnni = true; m.has_avx2 = true; m.has_avx512 = true;
    m.l2_bytes = 1048576u;
  } else {
    m.fma_gflops = 115.0; m.vnni_gflops = 195.0; m.has_vnni = true; m.has_avx2 = true;
  }
  return m;
}

// Flat stack-resident summary extracted once before entering the combinatorial sweep.
// Zero heap allocations and zero string lookups inside the hot evaluation loop!
struct FlatGraphCostSummary {
  double total_flops = 1e6;
  double non_vnni_flops = 1e6;
  size_t deployed_payload_bytes = 0u;
  size_t lowbit_quant_bytes = 0u;  // NF3 + NF4 bytes benefiting from in-reg dequant
  size_t base_smem_bytes = 0u;
  int base_peak_gpu_regs = 96;
  int base_peak_avx2_ymms = 14;
  int board_n = 121;
  int n_vnni_ops = 0;
  std::array<double, 16> vnni_op_flops{};
  size_t total_prefer_cmem_bytes = 0u;
  int n_cmem_prefix = 0;
  std::array<size_t, 256> cmem_prefix_bytes{};
};

inline size_t Align16(size_t b) noexcept { return (b + 15u) & ~size_t(15u); }

inline FlatGraphCostSummary BuildFlatCostSummary(const FusionGraphIR& gir,
                                                 const GeneralFusionPlan& base_plan) noexcept {
  FlatGraphCostSummary s;
  s.board_n = std::max(1, gir.board_n);
  s.base_smem_bytes = base_plan.total_smem_bytes;
  s.base_peak_gpu_regs = std::max(32, base_plan.peak_gpu_regs);
  s.base_peak_avx2_ymms = std::max(8, base_plan.peak_avx2_ymms);
  s.deployed_payload_bytes = base_plan.deployed_payload_bytes;

  // Gather live weight sizes and prefer_cmem prefix sums
  std::vector<size_t> cmem_sz;
  cmem_sz.reserve(gir.weights.size());
  for (const auto& w_raw : gir.weights) {
    if (w_raw.is_aux_only) continue;
    WeightTensorDesc w = w_raw;
    w.FinalizeBytes();
    if (w.quant == QuantFormat::kNf4G32 || w.quant == QuantFormat::kNf3G16 ||
        w.quant == QuantFormat::kNf3G16U8 || w.quant == QuantFormat::kNvfp4G16) {
      s.lowbit_quant_bytes += w.packed_bytes;
    }
    if (w.prefer_cmem) {
      cmem_sz.push_back(Align16(w.expanded_fp32_bytes));
    }
  }
  std::sort(cmem_sz.begin(), cmem_sz.end());
  size_t acc_cmem = 0u;
  for (size_t sz : cmem_sz) {
    acc_cmem += sz;
    if (s.n_cmem_prefix < 256) {
      s.cmem_prefix_bytes[size_t(s.n_cmem_prefix++)] = acc_cmem;
    }
  }
  s.total_prefer_cmem_bytes = acc_cmem;

  // Gather FLOPs & top VNNI-eligible ops
  double tot = 0.0;
  double vnni_tot = 0.0;
  std::vector<double> vflops;
  for (const auto& op : gir.ops) {
    if (op.op == FusionOpKind::kAuxDiscardHead) continue;
    const double fl = (op.flops_per_board > 0.0) ? op.flops_per_board : 1.0e5;
    tot += fl;
    if (op.vnni_eligible) {
      vflops.push_back(fl);
      vnni_tot += fl;
    }
  }
  std::sort(vflops.begin(), vflops.end(), std::greater<double>());
  s.n_vnni_ops = static_cast<int>(std::min<size_t>(vflops.size(), 16u));
  double tracked_vnni = 0.0;
  for (int i = 0; i < s.n_vnni_ops; ++i) {
    s.vnni_op_flops[size_t(i)] = vflops[size_t(i)];
    tracked_vnni += vflops[size_t(i)];
  }
  // Fold any remaining >16th VNNI op FLOPs into bit 15 so total accounting stays exact
  if (vflops.size() > 16u) {
    s.vnni_op_flops[15] += (vnni_tot - tracked_vnni);
  }
  s.total_flops = std::max(tot, 1.0e5);
  s.non_vnni_flops = std::max(0.0, s.total_flops - vnni_tot);
  return s;
}

inline size_t LookupCmemUsed(const FlatGraphCostSummary& s, size_t budget) noexcept {
  size_t used = 0u;
  for (int i = 0; i < s.n_cmem_prefix; ++i) {
    const size_t pf = s.cmem_prefix_bytes[size_t(i)];
    if (pf <= budget) used = pf;
    else break;
  }
  return used;
}

inline bool Dominates(const AutotuneEvalPoint& a, const AutotuneEvalPoint& b) noexcept {
  const bool le_all = (a.est_gpu_us <= b.est_gpu_us) &&
                      (a.est_cpu_us <= b.est_cpu_us) &&
                      (a.peak_smem_bytes <= b.peak_smem_bytes);
  const bool lt_any = (a.est_gpu_us < b.est_gpu_us) ||
                      (a.est_cpu_us < b.est_cpu_us) ||
                      (a.peak_smem_bytes < b.peak_smem_bytes);
  return le_all && lt_any;
}

inline void InsertPareto(std::vector<AutotuneEvalPoint>& frontier,
                         const AutotuneEvalPoint& cand,
                         size_t max_pts) noexcept {
  for (const auto& f : frontier) {
    if (Dominates(f, cand)) return;
  }
  size_t w = 0u;
  for (size_t i = 0u; i < frontier.size(); ++i) {
    if (!Dominates(cand, frontier[i])) {
      if (w != i) frontier[w] = frontier[i];
      ++w;
    }
  }
  frontier.resize(w);
  if (frontier.size() < max_pts) {
    frontier.push_back(cand);
  } else {
    // Replace worst composite point if candidate improves composite score
    size_t worst_idx = 0u;
    for (size_t i = 1u; i < frontier.size(); ++i) {
      if (frontier[i].composite_score > frontier[worst_idx].composite_score) worst_idx = i;
    }
    if (cand.composite_score < frontier[worst_idx].composite_score) {
      frontier[worst_idx] = cand;
    }
  }
}

}  // namespace detail_autotune

// =============================================================================
// Run Heavy C++20 Multi-Objective Combinatorial Schedule Autotuner
// =============================================================================
inline AutotuneResult AutotuneFusionSchedule(
    const FusionGraphIR& gir,
    const GeneralFusionPlan& base_plan,
    const AutotuneConfig& cfg = AutotuneConfig{}) noexcept {
  const auto t0 = std::chrono::steady_clock::now();

  AutotuneResult res;
  res.model_name = gir.model_name;
  res.gpu_arch   = base_plan.gpu_arch;
  res.cpu_isa    = base_plan.cpu_isa;

  const auto gpu_hw = detail_autotune::GetGpuArchModel(base_plan.gpu_arch);
  const auto cpu_hw = detail_autotune::GetCpuIsaModel(base_plan.cpu_isa);
  const auto cost   = detail_autotune::BuildFlatCostSummary(gir, base_plan);

  const size_t smem_limit = std::min(cfg.gpu_smem_limit,
                                     base_plan.gpu_smem_limit_bytes ? base_plan.gpu_smem_limit_bytes : gpu_hw.smem_cap);
  const size_t cmem_limit = std::min(cfg.gpu_cmem_limit,
                                     base_plan.gpu_cmem_limit_bytes ? base_plan.gpu_cmem_limit_bytes : 65536u);
  const int reg_limit = cfg.gpu_reg_limit;
  const int ymm_limit = cfg.avx2_ymm_limit;

  // Detect emitted kernel architecture so the search space ONLY evaluates
  // genuinely codegen-backed CTA thread counts, MMA shapes, swizzle modes,
  // cmem splits, in-register dequant choices, CPU L1 K-blocks, and VNNI masks!
  bool has_coupled_loop = false;
  for (const auto& op : gir.ops) {
    if (op.op == FusionOpKind::kCoupledFixedPointLoop) { has_coupled_loop = true; break; }
  }
  const int native_threads = has_coupled_loop ? 512 : 256;
  const int native_tm = 16;
  const int native_tn = 8;

  // Codegen-backed combinatorial search dimensions
  std::array<int, 3> tile_k_cands = {16, 0, 0};
  int n_tile_k = 1;
  if (gpu_hw.has_fp8_tc) tile_k_cands[size_t(n_tile_k++)] = 32;
  if (gpu_hw.has_nvfp4)  tile_k_cands[size_t(n_tile_k++)] = 64;

  static constexpr std::array<int, 2>    kSwizzle = {2, 0};  // 2=SwizH2(xor4), 0=linear
  static constexpr std::array<size_t, 9> kCmemSp  = {65536u, 57344u, 49152u, 40960u, 32768u, 24576u, 16384u, 8192u, 0u};
  static constexpr std::array<bool, 2>   kInReg   = {true, false};
  static constexpr std::array<int, 7>    kL1K     = {16, 24, 32, 48, 64, 96, 128};

  // Precompute VNNI bitmasks tailored to this graph's n_vnni_ops (up to 64 distinct masks)
  std::array<uint64_t, 64> vnni_masks{};
  int n_masks = 0;
  const uint64_t all_vnni = (cost.n_vnni_ops >= 64) ? ~uint64_t(0)
                           : ((cost.n_vnni_ops > 0) ? ((uint64_t(1) << cost.n_vnni_ops) - 1u) : 0u);
  auto push_mask = [&](uint64_t mk) noexcept {
    if (n_masks >= 64) return;
    for (int i = 0; i < n_masks; ++i) if (vnni_masks[size_t(i)] == mk) return;
    vnni_masks[size_t(n_masks++)] = mk;
  };
  push_mask(0u);
  if (all_vnni != 0u) {
    push_mask(all_vnni);
    for (int k = 1; k < cost.n_vnni_ops; ++k) push_mask((uint64_t(1) << k) - 1u);
    for (int k = 0; k < cost.n_vnni_ops; ++k) push_mask(all_vnni ^ (uint64_t(1) << k));
    for (int a = 0; a < cost.n_vnni_ops && n_masks < 64; ++a) {
      for (int b = a + 1; b < cost.n_vnni_ops && n_masks < 64; ++b) {
        push_mask(all_vnni ^ (uint64_t(1) << a) ^ (uint64_t(1) << b));
      }
    }
  }

  // Precompute cmem usage for each split budget
  std::array<size_t, 9> cmem_used_tbl{};
  for (size_t ci = 0u; ci < kCmemSp.size(); ++ci) {
    cmem_used_tbl[ci] = detail_autotune::LookupCmemUsed(cost, std::min(kCmemSp[ci], cmem_limit));
  }

  // Precompute CPU VNNI+FMA base time for every (vnni_mask, l1_k_blk) pair -> O(1) lookup inside sweep!
  std::array<std::array<double, 7>, 64> cpu_us_tbl{};
  for (int mi = 0; mi < n_masks; ++mi) {
    const uint64_t mask = vnni_masks[size_t(mi)];
    double vnni_enabled_fl = 0.0;
    double vnni_disabled_fl = 0.0;
    int active_ops = 0;
    for (int oi = 0; oi < cost.n_vnni_ops; ++oi) {
      if ((mask >> oi) & 1u) {
        vnni_enabled_fl += cost.vnni_op_flops[size_t(oi)];
        ++active_ops;
      } else {
        vnni_disabled_fl += cost.vnni_op_flops[size_t(oi)];
      }
    }
    const double fma_fl = cost.non_vnni_flops + vnni_disabled_fl;
    const double eff_vnni_gflops = (cpu_hw.has_vnni && !cfg.prefer_exact_fp32_cpu)
                                       ? cpu_hw.vnni_gflops
                                       : cpu_hw.fma_gflops;
    const double base_comp_us =
        (fma_fl / (cpu_hw.fma_gflops * 1e3)) +
        (vnni_enabled_fl / (eff_vnni_gflops * 1e3)) +
        ((cpu_hw.has_vnni && !cfg.prefer_exact_fp32_cpu) ? (0.12 * double(active_ops)) : 0.0);

    for (size_t ki = 0u; ki < kL1K.size(); ++ki) {
      const int kb = kL1K[ki];
      // 3x4 FMA core working set: (3*kb + 32*kb + 32*32) * 4 B vs L1d
      const size_t ws_b = size_t(35 * kb + 1024) * 4u;
      const double l1_pen = (ws_b <= 32768u) ? 1.00
                          : ((ws_b <= cpu_hw.l1d_bytes) ? 1.035
                          : (1.08 + 0.000012 * double(ws_b - cpu_hw.l1d_bytes)));
      // K-loop amortization favors larger kb up to 64
      const double loop_ovh = 1.0 + (2.4 / double(kb));
      // Weight L2 cache streaming overhead
      const double mem_us = double(cost.deployed_payload_bytes) / (85.0 * 1e3);
      cpu_us_tbl[size_t(mi)][ki] = base_comp_us * l1_pen * loop_ovh + mem_us;
    }
  }

  static constexpr std::array<double, 4> kSwizPen = {1.22, 1.08, 1.00, 1.03};

  // Baseline normalization anchors for balanced multi-objective scoring
  const double ref_gpu_us = std::max(1.0, (cost.total_flops / (gpu_hw.sm_tc_tflops * 1e6)) * 1.6);
  const double ref_cpu_us = std::max(1.0, cpu_us_tbl[0][4]);

  double best_score = std::numeric_limits<double>::infinity();
  const uint64_t budget = cfg.max_candidates;
  bool stop = false;

  const int threads = native_threads;
  const int tm = native_tm;
  const int tn = native_tn;
  const double warp_eff = 0.68 + 0.32 * (double(threads) / 512.0);

  for (int ki = 0; ki < n_tile_k && !stop; ++ki) {
    const int tk = tile_k_cands[size_t(ki)];
    const double mma_speedup = (tk == 64) ? 2.40 : ((tk == 32) ? 1.65 : 1.00);
    const double tile_eff = std::min(1.0, 0.72 * warp_eff) * mma_speedup;

    for (bool in_reg : kInReg) {
      if (stop) break;
      // On coupled PDEC1, StageDevPack lives in L2 global memory so in-reg vs l2_fp16
      // uses identical SMEM (0 extra SMEM), while l2_fp16 trades L2 BW for fewer ALU ops.
      const size_t peak_smem = detail_autotune::Align16(cost.base_smem_bytes);
      const double lowbit_frac = double(cost.lowbit_quant_bytes) /
                                 double(std::max<size_t>(1u, cost.deployed_payload_bytes));
      const double dq_pen = in_reg ? 1.00 : (1.06 + 0.08 * lowbit_frac);
      const int dq_reg_delta = in_reg ? 0 : -4;

      for (int sw : kSwizzle) {
        if (stop) break;
        const int peak_regs = std::max(32, cost.base_peak_gpu_regs + dq_reg_delta);
        const double sw_pen = kSwizPen[size_t(sw)];

        for (size_t ci = 0u; ci < kCmemSp.size() && !stop; ++ci) {
          const size_t cmem_split = kCmemSp[ci];
          const size_t cmem_used = cmem_used_tbl[ci];
          const size_t cmem_overflow = (cost.total_prefer_cmem_bytes > cmem_used)
                                           ? (cost.total_prefer_cmem_bytes - cmem_used)
                                           : 0u;

          const double gpu_comp_us =
              (cost.total_flops / (gpu_hw.sm_tc_tflops * 1e6 * tile_eff)) * sw_pen * dq_pen;
          const double eff_payload = in_reg ? double(cost.deployed_payload_bytes)
                                            : double(cost.deployed_payload_bytes) * 2.2;
          const double gpu_mem_us =
              (eff_payload / (gpu_hw.l2_bw_gbps * 1e3)) +
              (double(cmem_overflow) * 0.00018);
          const double est_gpu_us = gpu_comp_us + gpu_mem_us;

          for (size_t lki = 0u; lki < kL1K.size() && !stop; ++lki) {
            const int l1k = kL1K[lki];
            const int peak_ymms = cost.base_peak_avx2_ymms;

            for (int vmi = 0; vmi < n_masks; ++vmi) {
              if (budget > 0u && res.evaluated_candidates >= budget) {
                stop = true;
                break;
              }
              ++res.evaluated_candidates;

              // Strict hardware safety gates (zero spills!)
              if (peak_smem > smem_limit) { ++res.rejected_smem; continue; }
              if (cmem_split > cmem_limit || cmem_used > cmem_limit) { ++res.rejected_cmem; continue; }
              if (peak_regs > reg_limit)  { ++res.rejected_regs; continue; }
              if (peak_ymms > ymm_limit)  { ++res.rejected_ymms; continue; }

              ++res.valid_candidates;
              const double est_cpu_us = cpu_us_tbl[size_t(vmi)][lki];
              const double score = cfg.gpu_weight * (est_gpu_us / ref_gpu_us) +
                                   cfg.cpu_weight * (est_cpu_us / ref_cpu_us) +
                                   0.005 * (double(peak_smem) / double(smem_limit));

              const bool is_better = (!res.found_valid) || (score < best_score - 1e-12);
              if (is_better || res.pareto_frontier.size() < cfg.max_pareto_points ||
                  score < best_score * 1.06) {
                AutotuneEvalPoint pt;
                pt.sched.tile_m = tm;
                pt.sched.tile_n = tn;
                pt.sched.tile_k = tk;
                pt.sched.smem_swizzle = sw;
                pt.sched.cmem_split_bytes = cmem_split;
                pt.sched.in_reg_dequant = in_reg;
                pt.sched.l1_k_blk = l1k;
                pt.sched.vnni_mask = vnni_masks[size_t(vmi)];
                pt.sched.block_threads = threads;
                pt.sched.cpu_tile_c = 32;
                pt.est_gpu_us = est_gpu_us;
                pt.est_cpu_us = est_cpu_us;
                pt.composite_score = score;
                pt.peak_smem_bytes = peak_smem;
                pt.total_cmem_bytes = cmem_used;
                pt.peak_gpu_regs = peak_regs;
                pt.peak_avx2_ymms = peak_ymms;

                if (is_better) {
                  res.found_valid = true;
                  best_score = score;
                  res.best = pt;
                }
                detail_autotune::InsertPareto(res.pareto_frontier, pt, cfg.max_pareto_points);
              }
            }
          }
        }
      }
    }
  }

  std::sort(res.pareto_frontier.begin(), res.pareto_frontier.end(),
            [](const AutotuneEvalPoint& a, const AutotuneEvalPoint& b) {
              if (a.est_gpu_us != b.est_gpu_us) return a.est_gpu_us < b.est_gpu_us;
              return a.est_cpu_us < b.est_cpu_us;
            });

  const auto t1 = std::chrono::steady_clock::now();
  res.elapsed_sec = std::max(1e-9, std::chrono::duration<double>(t1 - t0).count());
  res.schedules_per_sec = double(res.evaluated_candidates) / res.elapsed_sec;
  return res;
}

// =============================================================================
// Stamp Pareto-Optimal Schedule onto GeneralFusionPlan & Re-Verify All Gates
// =============================================================================
inline bool ApplyAutotunedSchedule(GeneralFusionPlan& plan, const AutotuneResult& at) noexcept {
  if (!at.found_valid) return false;
  const auto& b = at.best;
  plan.tile_m = b.sched.tile_m;
  plan.tile_n = b.sched.tile_n;
  plan.tile_k = b.sched.tile_k;
  plan.smem_swizzle = b.sched.smem_swizzle;
  plan.cmem_split_bytes = b.sched.cmem_split_bytes;
  plan.in_reg_dequant_enabled = b.sched.in_reg_dequant;
  plan.gpu_block_threads = b.sched.block_threads;
  plan.cpu_tile_c = b.sched.cpu_tile_c;
  plan.cpu_l1_k_blk = b.sched.l1_k_blk;
  plan.vnni_mask = b.sched.vnni_mask;

  plan.total_smem_bytes = b.peak_smem_bytes;
  plan.total_cmem_bytes = b.total_cmem_bytes;
  plan.peak_gpu_regs    = b.peak_gpu_regs;
  plan.peak_avx2_ymms   = b.peak_avx2_ymms;

  plan.autotune_evaluated         = at.evaluated_candidates;
  plan.autotune_valid             = at.valid_candidates;
  plan.autotune_schedules_per_sec = at.schedules_per_sec;
  plan.autotune_est_gpu_us        = b.est_gpu_us;
  plan.autotune_est_cpu_us        = b.est_cpu_us;

  plan.gpu_fits_single_cta     = (plan.total_smem_bytes <= plan.gpu_smem_limit_bytes) &&
                                 (plan.total_cmem_bytes <= plan.gpu_cmem_limit_bytes);
  plan.gpu_zero_spill_verified = (plan.peak_gpu_regs <= plan.gpu_reg_limit);
  plan.cpu_zero_spill_verified = (plan.peak_avx2_ymms <= plan.avx2_ymm_limit);
  if (plan.within_byte_cap && plan.gpu_fits_single_cta &&
      plan.gpu_zero_spill_verified && plan.cpu_zero_spill_verified) {
    plan.verdict = "PASS";
    return true;
  }
  plan.verdict = "FAIL(AUTOTUNE_GATE)";
  return false;
}

}  // namespace spinor_turbo
