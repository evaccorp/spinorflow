#!/usr/bin/env python3
"""
SpinorFlow :: CPU AVX2 + FMA + AVX-VNNI Autotune & Agentic Candidate Eval Backend

Zero-PII, 100% relocatable CPU backend for `spinor_autotune.py` (and standalone CLI).
Supports:
  - Mode 1 (`autotune`): Sweeps `(precision, threads, batch_size)` across
      `fp32_fma`, `vnni_w8a24_fp16ode`, `vnni_w8a24`, `vnni_w8a8`
    using a single compiled C++20 verification + benchmark harness, enforcing strict
    numerical parity gates vs the canonical `spinor_ir.h` golden oracles, auditing
    x86-64 AVX2/FMA/AVX-VNNI instruction counts & stack spills via `objdump`, computing
    analytical `.mgv3` FLOPs + CPU roofline `%`, and writing `best_config.json`.
  - Mode 2 (`eval-candidate --json`): Single deterministic JSON-in / JSON-out call for
    interactive agentic kernel optimization (accepts either a candidate config JSON or a
    directly hand-edited `*_avx2.h` header path!).

Strictly CPU-only (zero GPU usage).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Import `.mgv3` loader from sibling `spinor_codegen_avx2.py` cleanly
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import spinor_codegen_avx2 as _codegen  # noqa: E402

CPU_PRECISIONS: Tuple[str, ...] = (
    "fp32_fma",
    "vnni_w8a24_fp16ode",
    "vnni_w8a24",
    "vnni_w8a8",
)

# Canonical default hard-rejection parity gates per precision
DEFAULT_CPU_GATES: Dict[str, Dict[str, float]] = {
    "fp32_fma": {
        "max_logit_err": 1e-4,
        "max_val_err": 1e-4,
        "max_mar_err": 1e-4,
        "max_promo_err": 1e-4,
        "min_top1_pct": 99.5,
        "max_s1_diff": 1e-6,
    },
    "vnni_w8a24_fp16ode": {
        "max_logit_err": 1e-2,
        "max_val_err": 1e-2,
        "max_mar_err": 1e-2,
        "max_promo_err": 1e-2,
        "min_top1_pct": 99.5,
        "max_s1_diff": 1e-6,
    },
    "vnni_w8a24": {
        "max_logit_err": 1e-2,
        "max_val_err": 1e-2,
        "max_mar_err": 1e-2,
        "max_promo_err": 1e-2,
        "min_top1_pct": 99.5,
        "max_s1_diff": 1e-6,
    },
    "vnni_w8a8": {
        # W8A8 trades activation accuracy for throughput; strict gate rejects runaway drift
        "max_logit_err": 1e-2,
        "max_val_err": 1e-2,
        "max_mar_err": 1e-2,
        "max_promo_err": 1e-2,
        "min_top1_pct": 95.0,
        "max_s1_diff": 1e-6,
    },
}


# -----------------------------------------------------------------------------
# CPU Hardware Introspection & Analytical `.mgv3` FLOP / Roofline Model
# -----------------------------------------------------------------------------
def detect_cpu_info() -> Dict[str, Any]:
    """Inspect local CPU ISA capabilities, core counts, and theoretical roofline peaks."""
    logical_cpus = os.cpu_count() or 1
    flags_set = set()
    model_name = platform.processor() or "unknown-x86_64"
    core_ids = set()

    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.is_file():
        phys_id = "0"
        core_id = "0"
        try:
            for line in cpuinfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if ":" not in line:
                    continue
                k, v = [p.strip() for p in line.split(":", 1)]
                if k == "model name" and model_name in ("", "unknown-x86_64", "x86_64"):
                    model_name = v
                elif k == "flags":
                    flags_set.update(v.split())
                elif k == "physical id":
                    phys_id = v
                elif k == "core id":
                    core_id = v
                    core_ids.add((phys_id, core_id))
        except OSError:
            pass

    physical_cores = len(core_ids) if core_ids else max(1, logical_cpus // 2)

    # Read max boost frequency (kHz -> GHz) from cpu0 cpufreq if available
    max_ghz = 0.0
    for freq_file in (
        "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq",
        "/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq",
    ):
        p = Path(freq_file)
        if p.is_file():
            try:
                khz = float(p.read_text(encoding="utf-8").strip())
                if khz > 0:
                    max_ghz = khz / 1e6
                    break
            except (OSError, ValueError):
                pass
    if max_ghz <= 0.0:
        max_ghz = 4.0  # conservative fallback if sysfs freq is unavailable

    # Detect P-core logical thread list on hybrid Intel CPUs (cores sharing max freq)
    pcore_cpus: List[int] = []
    cpu_freqs: Dict[int, float] = {}
    for cid in range(logical_cpus):
        p = Path(f"/sys/devices/system/cpu/cpu{cid}/cpufreq/cpuinfo_max_freq")
        if p.is_file():
            try:
                cpu_freqs[cid] = float(p.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                pass
    if cpu_freqs:
        top_khz = max(cpu_freqs.values())
        # On hybrid Intel CPUs (e.g. i9-13900K: Turbo Max 5.8 GHz, P-cores 5.5 GHz, E-cores 4.3 GHz),
        # 0.85 * top_khz cleanly separates all P-core threads from E-core threads.
        pcore_cpus = sorted(cid for cid, f in cpu_freqs.items() if f >= 0.85 * top_khz)
        max_ghz = top_khz / 1e6
    else:
        pcore_cpus = list(range(logical_cpus))

    has_avx2 = "avx2" in flags_set
    has_fma = "fma" in flags_set
    has_vnni = "avx_vnni" in flags_set or "avx512_vnni" in flags_set
    has_f16c = "f16c" in flags_set
    has_bmi2 = "bmi2" in flags_set
    has_avx512 = "avx512f" in flags_set

    if os.name == "nt" and not flags_set:
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            # PF_AVX2_INSTRUCTIONS_AVAILABLE=40, PF_AVX512F_INSTRUCTIONS_AVAILABLE=41
            has_avx2 = bool(k32.IsProcessorFeaturePresent(40))
            has_avx512 = bool(k32.IsProcessorFeaturePresent(41))
            has_fma = has_avx2
            has_f16c = has_avx2
            has_bmi2 = has_avx2
            has_vnni = has_avx512
        except Exception:
            has_avx2 = True
            has_fma = True

    # Analytical 1-core peaks on x86-64 AVX2+FMA (2x 256b FMA units = 32 FP32 FLOPs/cycle)
    # and AVX-VNNI (2x 256b dpbusd units = 64 INT8 MACs = 128 INT8 Ops/cycle; 1x on E-core)
    fp32_peak_gflops_1t = (64.0 if has_avx512 else (32.0 if (has_avx2 and has_fma) else 16.0)) * max_ghz
    vnni_peak_gops_1t = (128.0 if has_vnni else fp32_peak_gflops_1t) * max_ghz if has_vnni else fp32_peak_gflops_1t

    return {
        "arch": platform.machine(),
        "model_name": model_name,
        "logical_cpus": logical_cpus,
        "physical_cores": physical_cores,
        "pcore_logical_cpus": pcore_cpus,
        "pcore_max_ghz": round(max_ghz, 3),
        "isa_flags": {
            "avx2": has_avx2,
            "avx512f": has_avx512,
            "fma": has_fma,
            "avx_vnni": has_vnni,
            "f16c": has_f16c,
            "bmi2": has_bmi2,
        },
        "fp32_peak_gflops_1t": round(fp32_peak_gflops_1t, 2),
        "vnni_peak_gops_1t": round(vnni_peak_gops_1t, 2),
    }


def estimate_model_flops(ckpt_path: str) -> Dict[str, Any]:
    """Compute exact analytical FLOPs/board & byte footprints directly from a `.mgv3`/`.mgv4` checkpoint."""
    m = _codegen.load_mgv3(ckpt_path)
    g = m["game"]
    R, C, N = g["R"], g["C"], g["N"]
    Rm, Cm, Nm = g["Rm"], g["Cm"], g["Nm"]
    C_in = g["C_in"]
    H, D, d_hid, K, Km = m["H"], m["D"], m["d_hid"], m["K"], m["Km"]
    use_vcycle = m["has_macro"] and m["vcycle"] and (Km >= 2) and (K >= 2)
    pol_mode = g["policy_mode"]
    pol_rank = g["pol_rank"]
    n_promo = g["n_promo"]
    G_mlp = m["mlp_groups"]
    D_g = D // G_mlp
    d_g = d_hid // G_mlp
    tether_mode = m["tether_mode"]
    tether_rank = m["tether_rank"]
    r_c = m["mlp_cross_rank"]
    erel_rank = m["erel_rank"]
    val_head_mode = m["val_head_mode"]
    val_hid = m["val_hid"]
    promo_mode = m["promo_mode"]

    # 1. Input projection W_in + S^2 normalization
    flops_in = 2 * N * D * C_in + N * H * 12

    # 2. Frozen dyadic / Wave-2 conv layers F0..F_{g-1} + optional cand + sockets
    def synth_layer_flops(sl: _codegen.SynthLayer) -> int:
        cc = sl.c_conv
        fl_ops = 2 * N * sl.c_mid * sl.c_in  # W_mix
        if sl.f0_type == 1:
            fl_ops += N * sl.c_mid * (2 * 25 + 4) + N * sl.c_mid * (2 * 9 + 4)  # 5x5 + 3x3 DW + FiLM
        else:
            fl_ops += N * cc * (2 * 9 + 4)  # 3x3 dyadic DW + FiLM
        fl_ops += 2 * (2 * N * sl.c_out * cc)  # W_va + W_vg
        fl_ops += N * sl.c_out * 6  # SiLU GLU
        if sl.has_worth and sl.W_orth is not None:
            fl_ops += 2 * N * sl.c_out * sl.c_out  # W_orth
        fl_ops += 2 * N * D * sl.c_out  # W_sock
        return fl_ops

    flops_synth = sum(synth_layer_flops(fl) for fl in m["frozen"])
    if m["cand"] is not None:
        flops_synth += synth_layer_flops(m["cand"])

    # 3. Fine S^2 Attention + Reaction MLP (Legacy or Wave-2 Factored/Grouped + r_c Cross-Mixer) + Mix-LLG
    llg_cost = 60 + 12 * m["k_halves"]
    flops_fine_attn = K * (N * H * 36 + N * N * H * 16 + N * H * llg_cost)
    flops_mlp = (
        (1 + K) * (2 * N * G_mlp * d_g * D_g)
        + K * (N * d_hid * 6 + 2 * N * G_mlp * D_g * d_g)
    )
    if tether_mode == 1:
        flops_mlp += N * H * 18  # T_0 = A_teth @ S_0
        if tether_rank > 0:
            flops_mlp += 2 * N * tether_rank * D + 2 * N * d_hid * tether_rank
    if r_c > 0:
        flops_mlp += (1 + K) * (2 * N * r_c * D) + K * (N * r_c * 6 + 2 * N * D * r_c)
    flops_mix_llg = K * (N * H * llg_cost)

    # 4. Macro Kadanoff V-cycle (or post-loop Km macro ticks)
    n_mac_pulses = 2 if use_vcycle else (1 if (m["has_macro"] and Km > 0) else 0)
    n_mac_attns = 2 if use_vcycle else (Km if m["has_macro"] else 0)
    flops_macro = (
        n_mac_pulses * (N * D + Nm * H * 10 + N * H * 60)
        + n_mac_attns * (Nm * H * 36 + Nm * Nm * H * 16 + Nm * H * 60)
    )

    # 5. Readout (mean/std + policy + value/margin or WDL + promo)
    flops_readout = N * D * 4
    if pol_mode == 2:
        flops_readout += 2 * (2 * N * pol_rank * D) + 2 * N * D * 2 + N * N * (2 * pol_rank + 2)
    else:
        flops_readout += pol_rank * (2 * (D + C_in) + 2 * D) + 2 * N * D
        if pol_mode == 1:
            flops_readout += 2 * (D + C_in)
    fd = 2 * D + C_in
    if val_head_mode == 1:
        flops_readout += 3 * 2 * fd
    elif val_head_mode == 2:
        flops_readout += val_hid * 2 * fd + 3 * 2 * val_hid
    else:
        flops_readout += 2 * 2 * fd
    flops_readout += n_promo * 2 * fd
    if n_promo > 0 and promo_mode == 1:
        flops_readout += 2 * (2 * N * n_promo * D)

    total_flops = flops_in + flops_synth + flops_fine_attn + flops_mlp + flops_mix_llg + flops_macro + flops_readout

    # Exact parameter count & INT8 / FP16-ODE weight footprint
    total_params = 0
    total_int8_bytes = 0
    total_scales = 0

    def acc_tensor(t: _codegen.PackedTensor, as_fp16: bool = False) -> None:
        nonlocal total_params, total_int8_bytes, total_scales
        n = len(t.fp32)
        total_params += n
        if as_fp16:
            total_int8_bytes += 2 * n
        else:
            nsc = len(t.scales_f32)
            total_scales += nsc
            total_int8_bytes += n + 2 * nsc

    for fl in m["frozen"]:
        for t in (fl.W_mix, fl.b_mix, fl.W_dw, fl.W_dw5, fl.W_dw3, fl.W_film_in,
                  fl.W_fg, fl.W_fb, fl.W_va, fl.b_va, fl.W_vg, fl.b_vg, fl.W_orth):
            if t is not None:
                acc_tensor(t)
    if m["cand"] is not None:
        cl = m["cand"]
        for t in (cl.W_mix, cl.b_mix, cl.W_dw, cl.W_dw5, cl.W_dw3, cl.W_film_in,
                  cl.W_fg, cl.W_fb, cl.W_va, cl.b_va, cl.W_vg, cl.b_vg, cl.W_orth):
            if t is not None:
                acc_tensor(t)

    fp16_keys = {
        "mqk_abw", "mqk_ang", "v_scale", "r_V", "beta", "omega", "gamma",
        "om_mix", "gam_mix", "A_teth",
        "mac_mqk_abw", "mac_mqk_ang", "mac_v_scale", "mac_r_V",
        "mac_beta", "mac_omega", "mac_gamma", "mac_om_prol", "mac_gam_prol",
    }
    is_v4 = m["format_version"] == 4
    w = m["warm"]
    for key, val in w.items():
        if key == "E_rel" and erel_rank > 0:
            continue  # materialized from U_erel @ V_erel; don't double-count
        if isinstance(val, _codegen.PackedTensor):
            acc_tensor(val, as_fp16=(is_v4 and key in fp16_keys))
        elif isinstance(val, list) and val and isinstance(val[0], _codegen.PackedTensor):
            for t in val:
                acc_tensor(t)

    if is_v4:
        fp16ode_bytes = total_int8_bytes
    else:
        ode_scalar_count = (32 * H) if m["has_macro"] else (16 * H)
        fp16ode_bytes = total_int8_bytes + ode_scalar_count

    return {
        "ckpt_name": os.path.basename(ckpt_path),
        "format_version": m["format_version"],
        "game_id": g["game_id"],
        "R": R,
        "C": C,
        "N": N,
        "Rm": Rm,
        "Cm": Cm,
        "Nm": Nm,
        "C_in": C_in,
        "H": H,
        "D": D,
        "d_hid": d_hid,
        "K": K,
        "Km": Km,
        "k_halves": m["k_halves"],
        "vcycle": use_vcycle,
        "g_frozen": len(m["frozen"]),
        "tether_mode": tether_mode,
        "mlp_groups": G_mlp,
        "mlp_cross_rank": r_c,
        "erel_rank": erel_rank,
        "val_head_mode": val_head_mode,
        "promo_mode": promo_mode,
        "policy_mode": pol_mode,
        "pol_rank": pol_rank,
        "n_actions": g["n_actions"],
        "n_promo": n_promo,
        "total_params": total_params,
        "fp32_weight_bytes": total_params * 4,
        "int8_weight_bytes": total_int8_bytes,
        "fp16ode_weight_bytes": fp16ode_bytes,
        "flops_per_board": int(total_flops),
        "flops_breakdown": {
            "input": int(flops_in),
            "synth_f0": int(flops_synth),
            "fine_attn": int(flops_fine_attn),
            "mlp": int(flops_mlp),
            "mix_llg": int(flops_mix_llg),
            "macro": int(flops_macro),
            "readout": int(flops_readout),
        },
        "mlp_flop_fraction": round(flops_mlp / max(1, total_flops), 4),
    }


# -----------------------------------------------------------------------------
# Include Directory / Namespace Resolution & Harness Generation
# -----------------------------------------------------------------------------
def _resolve_include_dirs(explicit_include_dir: Optional[str]) -> List[Path]:
    """Locate include dirs containing `spinor_ir.h` and `eval_interface.h` (relocatable!)."""
    candidates: List[Path] = []
    if explicit_include_dir:
        p = Path(explicit_include_dir).resolve()
        candidates.append(p)
        if (p / "spinorflow").is_dir():
            candidates.append(p / "spinorflow")

    repo_root = _TOOLS_DIR.parent
    for rel in ("include", "include/spinorflow"):
        p = (repo_root / rel).resolve()
        if p.is_dir() and p not in candidates:
            candidates.append(p)

    # Keep only dirs that exist; verify spinor_ir.h is reachable
    existing = [d for d in candidates if d.is_dir()]
    if not any((d / "spinor_ir.h").is_file() for d in existing):
        raise FileNotFoundError(
            f"Cannot find spinor_ir.h in {[str(d) for d in existing]}; pass --include-dir"
        )
    return existing


def _detect_header_namespace(header_path: Path) -> str:
    """Extract `avx2_<tag>` namespace directly from a generated or hand-edited header."""
    text = header_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"\bnamespace\s+(avx2_[A-Za-z0-9_]+)\s*\{", text)
    if not m:
        raise ValueError(f"Could not find `namespace avx2_<tag>` in {header_path}")
    return m.group(1)


def _sanitize_tag(name: str) -> str:
    tag = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_").lower()
    return tag or "model"


def _emit_micro_harness_cpp(header_name: str, ns_name: str) -> str:
    """Generate a compact C++20 verification + multi-(precision, T, B) benchmark harness."""
    return f"""// Auto-generated CPU autotune micro-harness (zero-PII, relocatable)
#include "spinor_ir.h"
#include "{header_name}"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {{
using namespace spinor_turbo;
namespace M = spinor_turbo::{ns_name};

struct SamplePack {{
  int n_loaded = 0;
  std::string source;
  std::vector<uint8_t> planes_u8;
  std::vector<float> planes_f32;
}};

static SamplePack LoadSamples(const std::string& val_path, int n_boards, uint32_t seed) {{
  constexpr int kPlaneBytes = M::kCIn * M::kN;
  SamplePack out;
  if (!val_path.empty()) {{
    std::ifstream f(val_path, std::ios::binary);
    if (f) {{
      uint32_t hdr[8]{{}};
      f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
      if (f && hdr[0] == 0x3144474Du) {{
        const uint32_t pbytes = hdr[2] * hdr[3] * hdr[4];
        const uint32_t rec_bytes = hdr[7];
        const uint32_t pstride = (pbytes + 7u) & ~7u;
        constexpr uint32_t kMeta = 144u;
        if (int(pbytes) == kPlaneBytes && rec_bytes == kMeta + pstride && hdr[6] > 0) {{
          const int take = std::min<int>(int(hdr[6]), std::max(1, n_boards));
          out.n_loaded = take;
          out.source = "mgd1";
          out.planes_u8.resize(size_t(take) * kPlaneBytes);
          out.planes_f32.resize(size_t(take) * kPlaneBytes);
          std::vector<uint8_t> rec(rec_bytes);
          for (int i = 0; i < take; ++i) {{
            f.read(reinterpret_cast<char*>(rec.data()), std::streamsize(rec_bytes));
            std::memcpy(out.planes_u8.data() + size_t(i) * kPlaneBytes, rec.data() + kMeta, kPlaneBytes);
            for (int j = 0; j < kPlaneBytes; ++j) {{
              out.planes_f32[size_t(i) * kPlaneBytes + j] = float(rec[kMeta + j]);
            }}
          }}
          return out;
        }}
      }}
    }}
  }}
  // Deterministic synthetic binary planes fallback (when no .mgd file is supplied)
  const int take = std::max(1, n_boards);
  out.n_loaded = take;
  out.source = "synthetic";
  out.planes_u8.resize(size_t(take) * kPlaneBytes);
  out.planes_f32.resize(size_t(take) * kPlaneBytes);
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> dist(0, 3);
  for (int i = 0; i < take * kPlaneBytes; ++i) {{
    const uint8_t v = (dist(rng) == 0) ? 1u : 0u;
    out.planes_u8[size_t(i)] = v;
    out.planes_f32[size_t(i)] = float(v);
  }}
  return out;
}}

struct ParityOut {{
  float max_logit_err = 0.0f;
  float mean_logit_err = 0.0f;
  float max_val_err = 0.0f;
  float val_mae = 0.0f;
  float max_mar_err = 0.0f;
  float max_promo_err = 0.0f;
  float max_prob_err = 0.0f;
  int top1_match = 0;
  int n_boards = 0;
}};

static ParityOut Compare(int B, const float* r_lg, const float* g_lg,
                         const float* r_v, const float* g_v,
                         const float* r_m, const float* g_m,
                         const float* r_p, const float* g_p) {{
  constexpr int kAct = M::kNActions;
  constexpr int kPr = []() constexpr {{
    if constexpr (requires {{ M::kPromoFloats; }}) return M::kPromoFloats;
    else return M::kNPromo;
  }}();
  ParityOut s;
  s.n_boards = B;
  double sum_le = 0.0, sum_ve = 0.0;
  std::vector<double> rp(static_cast<size_t>(kAct)), gp(static_cast<size_t>(kAct));
  for (int b = 0; b < B; ++b) {{
    int ra = 0, ga = 0;
    float rmx = -1e30f, gmx = -1e30f;
    for (int a = 0; a < kAct; ++a) {{
      const float rv = r_lg[size_t(b) * kAct + a];
      const float gv = g_lg[size_t(b) * kAct + a];
      const float d = std::fabs(rv - gv);
      if (d > s.max_logit_err) s.max_logit_err = d;
      sum_le += double(d);
      if (rv > rmx) {{ rmx = rv; ra = a; }}
      if (gv > gmx) {{ gmx = gv; ga = a; }}
    }}
    double rz = 0.0, gz = 0.0;
    for (int a = 0; a < kAct; ++a) {{
      rp[size_t(a)] = std::exp(double(r_lg[size_t(b) * kAct + a] - rmx));
      gp[size_t(a)] = std::exp(double(g_lg[size_t(b) * kAct + a] - gmx));
      rz += rp[size_t(a)];
      gz += gp[size_t(a)];
    }}
    for (int a = 0; a < kAct; ++a) {{
      const float dp = float(std::fabs(rp[size_t(a)] / rz - gp[size_t(a)] / gz));
      if (dp > s.max_prob_err) s.max_prob_err = dp;
    }}
    if (ra == ga) ++s.top1_match;
    const float dv = std::fabs(r_v[b] - g_v[b]);
    if (dv > s.max_val_err) s.max_val_err = dv;
    sum_ve += double(dv);
    if (r_m && g_m) s.max_mar_err = std::max(s.max_mar_err, std::fabs(r_m[b] - g_m[b]));
    if (kPr > 0 && r_p && g_p) {{
      for (int p = 0; p < kPr; ++p) {{
        s.max_promo_err = std::max(
            s.max_promo_err,
            std::fabs(r_p[size_t(b) * kPr + p] - g_p[size_t(b) * kPr + p]));
      }}
    }}
  }}
  s.mean_logit_err = float(sum_le / double(std::max(1, B * kAct)));
  s.val_mae = float(sum_ve / double(std::max(1, B)));
  return s;
}}

static M::Precision ParsePrec(const std::string& p) {{
  if (p == "fp32_fma" || p == "fp32") return M::Precision::kFP32;
  if (p == "vnni_w8a24_fp16ode" || p == "int8_fp16ode") return M::Precision::kINT8_FP16ODE;
  if (p == "vnni_w8a24" || p == "int8" || p == "vnni_w8a16") return M::Precision::kINT8_VNNI;
  if (p == "vnni_w8a8" || p == "int8_fast") return M::Precision::kINT8_VNNI_FAST;
  throw std::runtime_error("Unknown CPU precision: " + p);
}}

static void RunEval(M::Precision prec, const uint8_t* x, int B,
                    float* lg, float* v, float* m, float* p) {{
  M::EvalBatchGeneric<uint8_t>(x, B, lg, v, m, p, prec, 1);
}}

static double Bench1T(M::Precision prec, const uint8_t* x, int B, double run_sec) {{
  constexpr int kAct = M::kNActions;
  constexpr int kPr = []() constexpr {{
    if constexpr (requires {{ M::kPromoFloats; }}) return M::kPromoFloats;
    else return M::kNPromo;
  }}();
  std::vector<float> lg(static_cast<size_t>(B) * kAct);
  std::vector<float> v(static_cast<size_t>(B));
  std::vector<float> m(static_cast<size_t>(B));
  std::vector<float> pr(static_cast<size_t>(B) * std::max(1, kPr));
  RunEval(prec, x, B, lg.data(), v.data(), m.data(), kPr ? pr.data() : nullptr);
  const auto t0 = std::chrono::steady_clock::now();
  int iters = 0;
  double elapsed = 0.0;
  do {{
    RunEval(prec, x, B, lg.data(), v.data(), m.data(), kPr ? pr.data() : nullptr);
    ++iters;
    elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }} while (iters < 3 || elapsed < run_sec);
  return double(iters) * double(B) / elapsed;
}}

static double BenchMT(M::Precision prec, const uint8_t* x, int n_threads, int B, double run_sec) {{
  if (n_threads <= 1) return Bench1T(prec, x, B, run_sec);
  constexpr int kAct = M::kNActions;
  constexpr int kPr = []() constexpr {{
    if constexpr (requires {{ M::kPromoFloats; }}) return M::kPromoFloats;
    else return M::kNPromo;
  }}();
  std::atomic<bool> start_flag{{false}};
  std::atomic<bool> stop_flag{{false}};
  std::atomic<int> ready_cnt{{0}};
  std::vector<uint64_t> counts(static_cast<size_t>(n_threads), 0u);
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(n_threads));
  for (int t = 0; t < n_threads; ++t) {{
    threads.emplace_back([&, t]() {{
      std::vector<float> lg(static_cast<size_t>(B) * kAct);
      std::vector<float> v(static_cast<size_t>(B));
      std::vector<float> m(static_cast<size_t>(B));
      std::vector<float> pr(static_cast<size_t>(B) * std::max(1, kPr));
      RunEval(prec, x, B, lg.data(), v.data(), m.data(), kPr ? pr.data() : nullptr);
      ready_cnt.fetch_add(1, std::memory_order_release);
      while (!start_flag.load(std::memory_order_acquire)) {{}}
      uint64_t done = 0;
      while (!stop_flag.load(std::memory_order_relaxed)) {{
        RunEval(prec, x, B, lg.data(), v.data(), m.data(), kPr ? pr.data() : nullptr);
        done += uint64_t(B);
      }}
      counts[size_t(t)] = done;
    }});
  }}
  while (ready_cnt.load(std::memory_order_acquire) < n_threads) std::this_thread::yield();
  const auto t0 = std::chrono::steady_clock::now();
  start_flag.store(true, std::memory_order_release);
  std::this_thread::sleep_for(std::chrono::duration<double>(run_sec));
  stop_flag.store(true, std::memory_order_release);
  for (auto& th : threads) th.join();
  const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  uint64_t tot = 0;
  for (uint64_t c : counts) tot += c;
  return double(tot) / elapsed;
}}

static std::vector<std::string> SplitCsv(const std::string& s) {{
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {{
    if (!item.empty()) out.push_back(item);
  }}
  return out;
}}

static std::vector<int> SplitCsvInt(const std::string& s) {{
  std::vector<int> out;
  for (const auto& tok : SplitCsv(s)) out.push_back(std::stoi(tok));
  return out;
}}

}}  // namespace

int main(int argc, char** argv) {{
  std::string ckpt_path, val_path;
  std::string precs_csv = "fp32_fma,vnni_w8a24_fp16ode,vnni_w8a24,vnni_w8a8";
  std::string threads_csv = "1,4,8,16";
  std::string batches_csv = "1,4,8,16,32";
  int n_verify = 32;
  double bench_sec = 0.15;
  bool skip_bench = false;

  for (int i = 1; i < argc; ++i) {{
    std::string a = argv[i];
    if (a == "--ckpt" && i + 1 < argc) ckpt_path = argv[++i];
    else if (a == "--val-data" && i + 1 < argc) val_path = argv[++i];
    else if (a == "--precisions" && i + 1 < argc) precs_csv = argv[++i];
    else if (a == "--threads" && i + 1 < argc) threads_csv = argv[++i];
    else if (a == "--batches" && i + 1 < argc) batches_csv = argv[++i];
    else if (a == "--n-verify" && i + 1 < argc) n_verify = std::stoi(argv[++i]);
    else if (a == "--bench-sec" && i + 1 < argc) bench_sec = std::stod(argv[++i]);
    else if (a == "--no-bench") skip_bench = true;
  }}

  SpinorModelIR ir = LoadMgV3(ckpt_path);
  const auto precs = SplitCsv(precs_csv);
  const auto threads = SplitCsvInt(threads_csv);
  const auto batches = SplitCsvInt(batches_csv);
  int max_b = 1;
  for (int b : batches) max_b = std::max(max_b, b);

  SamplePack ds = LoadSamples(val_path, std::max(n_verify, max_b), 42u);
  const int B_par = std::min<int>(n_verify, ds.n_loaded);
  constexpr int kAct = M::kNActions;
  constexpr int kPr = []() constexpr {{
    if constexpr (requires {{ M::kPromoFloats; }}) return M::kPromoFloats;
    else return M::kNPromo;
  }}();
  constexpr int kPlaneBytes = M::kCIn * M::kN;

  // Ensure input pool has >= max_b boards by wrapping cleanly
  std::vector<uint8_t> bench_u8(size_t(max_b) * kPlaneBytes);
  for (int b = 0; b < max_b; ++b) {{
    const int src = b % ds.n_loaded;
    std::memcpy(bench_u8.data() + size_t(b) * kPlaneBytes,
                ds.planes_u8.data() + size_t(src) * kPlaneBytes, kPlaneBytes);
  }}

  // Compute canonical golden references once
  std::vector<float> rf_lg(static_cast<size_t>(B_par) * kAct);
  std::vector<float> rf_v(static_cast<size_t>(B_par));
  std::vector<float> rf_m(static_cast<size_t>(B_par));
  std::vector<float> rf_p(static_cast<size_t>(B_par) * std::max(1, kPr));
  std::vector<float> ri_lg(static_cast<size_t>(B_par) * kAct);
  std::vector<float> ri_v(static_cast<size_t>(B_par));
  std::vector<float> ri_m(static_cast<size_t>(B_par));
  std::vector<float> ri_p(static_cast<size_t>(B_par) * std::max(1, kPr));
  std::vector<float> ro_lg(static_cast<size_t>(B_par) * kAct);
  std::vector<float> ro_v(static_cast<size_t>(B_par));
  std::vector<float> ro_m(static_cast<size_t>(B_par));
  std::vector<float> ro_p(static_cast<size_t>(B_par) * std::max(1, kPr));
  EvalReferenceFP32(ir, ds.planes_u8.data(), B_par, rf_lg.data(), rf_v.data(), rf_m.data(), kPr ? rf_p.data() : nullptr);
  EvalReferenceINT8(ir, ds.planes_u8.data(), B_par, ri_lg.data(), ri_v.data(), ri_m.data(), kPr ? ri_p.data() : nullptr);
  EvalReferenceINT8_FP16ODE(ir, ds.planes_u8.data(), B_par, ro_lg.data(), ro_v.data(), ro_m.data(), kPr ? ro_p.data() : nullptr);

  std::printf("{{\\n  \\"sample_source\\": \\"%s\\",\\n  \\"n_verify\\": %d,\\n  \\"precisions\\": {{\\n",
              ds.source.c_str(), B_par);

  for (size_t pi = 0; pi < precs.size(); ++pi) {{
    const std::string& pname = precs[pi];
    const M::Precision prec = ParsePrec(pname);
    std::vector<float> glg(static_cast<size_t>(B_par) * kAct);
    std::vector<float> gv(static_cast<size_t>(B_par));
    std::vector<float> gm(static_cast<size_t>(B_par));
    std::vector<float> gp(static_cast<size_t>(B_par) * std::max(1, kPr));
    RunEval(prec, ds.planes_u8.data(), B_par, glg.data(), gv.data(), gm.data(), kPr ? gp.data() : nullptr);

    // Check float-vs-u8 single-board exactness on board 0
    std::vector<float> s1_lg(static_cast<size_t>(kAct));
    std::vector<float> s1_p(static_cast<size_t>(std::max(1, kPr)));
    float s1_v = 0.0f, s1_m = 0.0f;
    M::EvalBatchGeneric<float>(ds.planes_f32.data(), 1, s1_lg.data(), &s1_v, &s1_m, kPr ? s1_p.data() : nullptr, prec, 1);
    float s1_diff = std::fabs(s1_v - gv[0]);
    for (int a = 0; a < kAct; ++a) s1_diff = std::max(s1_diff, std::fabs(s1_lg[size_t(a)] - glg[size_t(a)]));

    const float* ref_lg = rf_lg.data();
    const float* ref_v  = rf_v.data();
    const float* ref_m  = rf_m.data();
    const float* ref_p  = kPr ? rf_p.data() : nullptr;
    if (prec == M::Precision::kINT8_VNNI) {{
      ref_lg = ri_lg.data(); ref_v = ri_v.data(); ref_m = ri_m.data(); ref_p = kPr ? ri_p.data() : nullptr;
    }} else if (prec == M::Precision::kINT8_FP16ODE || prec == M::Precision::kINT8_VNNI_FAST) {{
      ref_lg = ro_lg.data(); ref_v = ro_v.data(); ref_m = ro_m.data(); ref_p = kPr ? ro_p.data() : nullptr;
    }}

    const ParityOut st_ref = Compare(B_par, ref_lg, glg.data(), ref_v, gv.data(), ref_m, gm.data(), ref_p, kPr ? gp.data() : nullptr);
    const ParityOut st_f32 = Compare(B_par, rf_lg.data(), glg.data(), rf_v.data(), gv.data(), rf_m.data(), gm.data(), kPr ? rf_p.data() : nullptr, kPr ? gp.data() : nullptr);

    std::printf("    \\"%s\\": {{\\n", pname.c_str());
    std::printf("      \\"parity_vs_ref\\": {{\\n");
    std::printf("        \\"max_logit_err\\": %.6e, \\"mean_logit_err\\": %.6e, \\"max_val_err\\": %.6e, \\"val_mae\\": %.6e,\\n",
                st_ref.max_logit_err, st_ref.mean_logit_err, st_ref.max_val_err, st_ref.val_mae);
    std::printf("        \\"max_mar_err\\": %.6e, \\"max_promo_err\\": %.6e, \\"max_prob_err\\": %.6e,\\n",
                st_ref.max_mar_err, st_ref.max_promo_err, st_ref.max_prob_err);
    std::printf("        \\"top1_match\\": %d, \\"n_boards\\": %d, \\"top1_pct\\": %.4f, \\"s1_diff\\": %.6e\\n",
                st_ref.top1_match, B_par, 100.0 * double(st_ref.top1_match) / double(std::max(1, B_par)), s1_diff);
    std::printf("      }},\\n");
    std::printf("      \\"drift_vs_fp32\\": {{\\n");
    std::printf("        \\"max_logit_err\\": %.6e, \\"max_val_err\\": %.6e, \\"val_mae\\": %.6e, \\"max_prob_err\\": %.6e, \\"top1_pct\\": %.4f\\n",
                st_f32.max_logit_err, st_f32.max_val_err, st_f32.val_mae, st_f32.max_prob_err,
                100.0 * double(st_f32.top1_match) / double(std::max(1, B_par)));
    std::printf("      }},\\n");
    std::printf("      \\"benchmarks\\": [\\n");

    bool first_bm = true;
    if (!skip_bench) {{
      for (int nt : threads) {{
        for (int B : batches) {{
          const double bps = BenchMT(prec, bench_u8.data(), nt, B, bench_sec);
          const double us_per_board = (bps > 0.0) ? (1e6 / bps) : 0.0;
          const double us_per_batch = us_per_board * double(B) * double(nt);
          if (!first_bm) std::printf(",\\n");
          first_bm = false;
          std::printf("        {{\\"threads\\": %d, \\"batch\\": %d, \\"boards_per_sec\\": %.2f, \\"us_per_board\\": %.3f, \\"us_per_batch_per_thread\\": %.3f}}",
                      nt, B, bps, us_per_board, us_per_batch);
        }}
      }}
    }}
    std::printf("\\n      ]\\n    }}%s\\n", (pi + 1 < precs.size()) ? "," : "");
  }}
  std::printf("  }}\\n}}\\n");
  return 0;
}}
"""


def _inspect_binary_isa(bin_path: Path) -> Dict[str, int]:
    """Audit compiled x86-64 binary for AVX2 FMA, AVX-VNNI dpbusd, and stack-spill density."""
    stats = {
        "binary_size_bytes": bin_path.stat().st_size if bin_path.is_file() else 0,
        "vfmadd_insns": 0,
        "vpdpbusd_insns": 0,
        "ymm_stack_stores": 0,
        "ymm_stack_loads": 0,
    }
    objdump = shutil.which("objdump")
    if not objdump or not bin_path.is_file():
        return stats
    try:
        proc = subprocess.run(
            [objdump, "-d", str(bin_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if proc.returncode != 0:
            return stats
        text = proc.stdout
        stats["vfmadd_insns"] = len(re.findall(r"\bvfn?m(?:add|sub)\d+p[sd]\b", text))
        stats["vpdpbusd_insns"] = len(re.findall(r"\bvpdpbusd\b", text))
        stats["ymm_stack_stores"] = len(re.findall(r"\bvmov[au]p[sd]\s+%ymm\d+,.*%r[bs]p", text))
        stats["ymm_stack_loads"] = len(re.findall(r"\bvmov[au]p[sd]\s+.*%r[bs]p.*,%ymm\d+", text))
    except (OSError, subprocess.SubprocessError):
        pass
    return stats


def _find_windows_vcvars64() -> Optional[Path]:
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = Path(pf86) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.is_file():
        proc = subprocess.run(
            [str(vswhere), "-latest", "-products", "*",
             "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
             "-property", "installationPath"],
            capture_output=True, text=True, check=False,
        )
        inst = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
        if inst:
            vc = Path(inst) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if vc.is_file():
                return vc
    for year in ("2022", "2019"):
        for ed in ("BuildTools", "Community", "Professional", "Enterprise"):
            for base in (pf86, os.environ.get("ProgramFiles", r"C:\Program Files")):
                vc = Path(base) / "Microsoft Visual Studio" / year / ed / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if vc.is_file():
                    return vc
    return None


def _compile_harness(
    header_path: Path,
    include_dirs: Sequence[Path],
    build_dir: Path,
    extra_cxxflags: Optional[Sequence[str]] = None,
    cpu_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compile the CPU verification & benchmark harness against `header_path` (with build cache)."""
    ns_name = _detect_header_namespace(header_path)
    info = cpu_info or detect_cpu_info()
    isa = info["isa_flags"]

    is_win = (os.name == "nt")
    cxx = shutil.which("g++") or shutil.which("clang++")
    use_msvc = (cxx is None and is_win)
    vcvars: Optional[Path] = None

    if use_msvc:
        cl = shutil.which("cl")
        if not cl:
            vcvars = _find_windows_vcvars64()
            if not vcvars:
                return {"compile_ok": False, "error": "No C++20 compiler (g++/clang++/MSVC cl.exe) found"}
        flags = [
            "/nologo",
            "/std:c++20",
            "/O2",
            "/arch:AVX512" if isa.get("avx512f") else "/arch:AVX2",
            "/EHsc",
            "/DNOMINMAX",
            "/D_CRT_SECURE_NO_WARNINGS",
            "/bigobj",
            "/utf-8",
        ]
        compiler_name = "cl.exe"
    else:
        if not cxx:
            return {"compile_ok": False, "error": "No C++20 compiler (g++/clang++) found in PATH"}
        flags = [
            "-O3",
            "-std=c++20",
            "-march=native",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Werror",
        ]
        if isa.get("avx2"):
            flags.append("-mavx2")
        if isa.get("fma"):
            flags.append("-mfma")
        if isa.get("avx_vnni"):
            flags.append("-mavxvnni")
        if isa.get("f16c"):
            flags.append("-mf16c")
        flags.append("-flto=auto")
        compiler_name = os.path.basename(cxx)

    if extra_cxxflags:
        flags.extend(list(extra_cxxflags))

    # Content hash for fast cache reuse when evaluating multiple configs on same header
    h = hashlib.sha256()
    h.update(header_path.read_bytes())
    h.update(("|".join(flags)).encode("utf-8"))
    for d in include_dirs:
        ir_file = d / "spinor_ir.h"
        if ir_file.is_file():
            h.update(ir_file.read_bytes())
            break
    cache_key = h.hexdigest()[:16]

    build_dir.mkdir(parents=True, exist_ok=True)
    src_path = build_dir / f"harness_{ns_name}_{cache_key}.cpp"
    bin_path = build_dir / f"harness_{ns_name}_{cache_key}{'.exe' if is_win else ''}"

    if bin_path.is_file():
        isa_stats = _inspect_binary_isa(bin_path)
        return {
            "compile_ok": True,
            "cached": True,
            "compile_ms": 0.0,
            "namespace": ns_name,
            "bin_path": str(bin_path),
            "compiler": compiler_name,
            "flags": flags,
            "warnings": 0,
            "isa_audit": isa_stats,
        }

    src_path.write_text(_emit_micro_harness_cpp(header_path.name, ns_name), encoding="utf-8")

    t0 = time.perf_counter()
    if use_msvc:
        obj_path = build_dir / f"harness_{ns_name}_{cache_key}.obj"
        cl_args = list(flags) + [f"/I{header_path.parent}"]
        for d in include_dirs:
            cl_args.append(f"/I{d}")
        cl_args.extend([str(src_path), f"/Fe:{bin_path}", f"/Fo:{obj_path}"])
        if vcvars is not None:
            bat_path = build_dir / f"compile_{ns_name}_{cache_key}.bat"
            quoted = " ".join(f'"{a}"' for a in cl_args)
            bat_path.write_text(f'@echo off\ncall "{vcvars}" >NUL\ncl {quoted}\n', encoding="utf-8")
            proc = subprocess.run(["cmd", "/c", str(bat_path)], capture_output=True, text=True, check=False)
        else:
            proc = subprocess.run(["cl"] + cl_args, capture_output=True, text=True, check=False)
    else:
        cmd = [cxx] + flags
        cmd.append(f"-I{header_path.parent}")
        for d in include_dirs:
            cmd.append(f"-I{d}")
        cmd.extend([str(src_path), "-o", str(bin_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    compile_ms = (time.perf_counter() - t0) * 1e3

    combined = proc.stderr + ("\n" + proc.stdout if (use_msvc and proc.returncode != 0) else "")
    stderr_lines = [ln for ln in combined.splitlines() if ln.strip()]
    warn_cnt = sum(1 for ln in stderr_lines if "warning:" in ln)
    if proc.returncode != 0:
        return {
            "compile_ok": False,
            "cached": False,
            "compile_ms": round(compile_ms, 2),
            "namespace": ns_name,
            "compiler": compiler_name,
            "flags": flags,
            "warnings": warn_cnt,
            "stderr": "\n".join(stderr_lines[-40:]),
        }

    isa_stats = _inspect_binary_isa(bin_path)
    return {
        "compile_ok": True,
        "cached": False,
        "compile_ms": round(compile_ms, 2),
        "namespace": ns_name,
        "bin_path": str(bin_path),
        "compiler": compiler_name,
        "flags": flags,
        "warnings": warn_cnt,
        "isa_audit": isa_stats,
    }


def _check_parity_gate(precision: str, parity_vs_ref: Dict[str, Any], gates: Optional[Dict[str, float]] = None) -> Tuple[bool, List[str]]:
    """Enforce strict numerical parity gate for a given precision mode."""
    g = dict(DEFAULT_CPU_GATES.get(precision, DEFAULT_CPU_GATES["vnni_w8a24"]))
    if gates:
        g.update(gates)

    reasons: List[str] = []
    for metric in ("max_logit_err", "max_val_err", "max_mar_err", "max_promo_err"):
        val = float(parity_vs_ref.get(metric, 0.0))
        lim = float(g.get(metric, 1e-2))
        if not math.isfinite(val) or val >= lim:
            reasons.append(f"{metric}={val:.3e} >= {lim:.1e}")
    top1 = float(parity_vs_ref.get("top1_pct", 0.0))
    min_top1 = float(g.get("min_top1_pct", 99.5))
    if top1 < min_top1:
        reasons.append(f"top1_pct={top1:.2f}% < {min_top1:.2f}%")
    s1 = float(parity_vs_ref.get("s1_diff", 0.0))
    max_s1 = float(g.get("max_s1_diff", 1e-6))
    if not math.isfinite(s1) or s1 >= max_s1:
        reasons.append(f"s1_diff={s1:.3e} >= {max_s1:.1e}")
    return (len(reasons) == 0), reasons


def _annotate_roofline(
    bm_list: List[Dict[str, Any]],
    precision: str,
    model_meta: Dict[str, Any],
    cpu_info: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Attach effective GFLOP/s and CPU compute roofline % to each benchmark entry."""
    flops = float(model_meta["flops_per_board"])
    is_vnni = precision != "fp32_fma"
    w_bytes = (
        float(model_meta["fp32_weight_bytes"])
        if precision == "fp32_fma"
        else float(model_meta["fp16ode_weight_bytes"] if precision == "vnni_w8a24_fp16ode" else model_meta["int8_weight_bytes"])
    )
    peak_1t = float(cpu_info["fp32_peak_gflops_1t"])
    phys_cores = max(1, int(cpu_info["physical_cores"]))

    enriched: List[Dict[str, Any]] = []
    for row in bm_list:
        nt = int(row["threads"])
        bps = float(row["boards_per_sec"])
        gflops_s = flops * bps / 1e9
        eff_cores = min(nt, phys_cores) + 0.25 * max(0, nt - phys_cores)
        # Note: even in VNNI mode, S^2 attention + LLG remain FP32 FMA; measure against FP32 core peak
        # for consistent apples-to-apples GFLOP/s comparison across backends!
        peak_nt = peak_1t * eff_cores
        roof_pct = (100.0 * gflops_s / peak_nt) if peak_nt > 0.0 else 0.0
        item = dict(row)
        item["gflops_per_sec"] = round(gflops_s, 2)
        item["roofline_compute_pct"] = round(roof_pct, 2)
        item["weight_bytes"] = int(w_bytes)
        item["l1_resident_weights"] = w_bytes <= 49152.0
        item["l2_resident_weights"] = w_bytes <= 2097152.0
        item["uses_avx_vnni"] = is_vnni
        enriched.append(item)
    return enriched


def _build_unified_parity(parity_ref: Dict[str, Any], drift_f32: Dict[str, Any]) -> Dict[str, Any]:
    """Unified GPU/CPU parity schema matching `spinor_autotune.py` contract."""
    return {
        "val_max": float(parity_ref["max_val_err"]),
        "val_mae": float(parity_ref["val_mae"]),
        "prob_max": float(parity_ref["max_prob_err"]),
        "top1_pct": float(parity_ref["top1_pct"]),
        "max_logit_err": float(parity_ref["max_logit_err"]),
        "mean_logit_err": float(parity_ref["mean_logit_err"]),
        "max_mar_err": float(parity_ref["max_mar_err"]),
        "max_promo_err": float(parity_ref["max_promo_err"]),
        "s1_diff": float(parity_ref["s1_diff"]),
        "vs_fp32_val_mae": float(drift_f32["val_mae"]),
        "vs_fp32_val_max": float(drift_f32["max_val_err"]),
        "vs_fp32_prob_max": float(drift_f32["max_prob_err"]),
        "vs_fp32_top1_pct": float(drift_f32["top1_pct"]),
    }


def _build_by_batch(bms: List[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Build `by_batch` (best throughput per B) and `by_batch_1t` (1T latency per B)."""
    best_by_b: Dict[int, Dict[str, Any]] = {}
    t1_by_b: Dict[int, Dict[str, Any]] = {}
    for r in bms:
        b = int(r["batch"])
        nt = int(r["threads"])
        entry = {
            "us": round(float(r["us_per_board"]) * b, 3),
            "us_per_board": round(float(r["us_per_board"]), 3),
            "bps": round(float(r["boards_per_sec"]), 2),
            "threads": nt,
            "gflops": round(float(r["gflops_per_sec"]), 2),
            "roofline_pct": round(float(r["roofline_compute_pct"]), 2),
        }
        if b not in best_by_b or entry["bps"] > best_by_b[b]["bps"]:
            best_by_b[b] = entry
        if nt == 1:
            t1_by_b[b] = entry
    return (
        {str(b): best_by_b[b] for b in sorted(best_by_b)},
        {str(b): t1_by_b[b] for b in sorted(t1_by_b)},
    )


def recommend_hybrid_cutoff(
    cpu_us_by_b: Dict[Any, Any],
    gpu_us_by_b: Optional[Dict[Any, Any]] = None,
    nominal_gpu_launch_us: float = 220.0,
) -> int:
    """
    Recommend `HybridEvaluator::cpu_cutoff_b`: largest batch size B where CPU batch latency beats GPU.
    Accepts either `{1: 900.0, ...}` OR `{"1": {"us": 900.0, "bps": ...}, ...}` for both dicts.
    """
    def _extract_us(d: Dict[Any, Any]) -> Dict[int, float]:
        out: Dict[int, float] = {}
        for k, v in d.items():
            b = int(k)
            if isinstance(v, dict):
                if "us" in v:
                    out[b] = float(v["us"])
                elif "us_per_board" in v:
                    out[b] = float(v["us_per_board"]) * b
            else:
                out[b] = float(v)
        return out

    cpu_map = _extract_us(cpu_us_by_b or {})
    gpu_map = _extract_us(gpu_us_by_b) if gpu_us_by_b else {}
    cutoff = 0
    for b in sorted(cpu_map.keys()):
        cpu_lat = cpu_map[b]
        gpu_lat = gpu_map[b] if b in gpu_map else nominal_gpu_launch_us
        if cpu_lat <= gpu_lat:
            cutoff = int(b)
    return cutoff


def _run_harness_subprocess(
    bin_path: Path,
    ckpt_path: str,
    val_data: Optional[str],
    precisions: Sequence[str],
    threads: Sequence[int],
    batches: Sequence[int],
    n_verify: int,
    bench_sec: float,
    skip_bench: bool,
    pin_pcores: bool,
    cpu_info: Dict[str, Any],
) -> Dict[str, Any]:
    cmd: List[str] = []
    if pin_pcores and shutil.which("taskset") and cpu_info.get("pcore_logical_cpus"):
        pcores = cpu_info["pcore_logical_cpus"]
        cmd.extend(["taskset", "-c", ",".join(str(c) for c in pcores)])

    cmd.extend([
        str(bin_path),
        "--ckpt", str(ckpt_path),
        "--precisions", ",".join(precisions),
        "--threads", ",".join(str(t) for t in threads),
        "--batches", ",".join(str(b) for b in batches),
        "--n-verify", str(int(n_verify)),
        "--bench-sec", f"{float(bench_sec):.4f}",
    ])
    if val_data:
        cmd.extend(["--val-data", str(val_data)])
    if skip_bench:
        cmd.append("--no-bench")

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"CPU harness exited with code {proc.returncode}: {proc.stderr.strip()}"
        )
    return json.loads(proc.stdout)


def _prepare_header(
    ckpt_path: str,
    header_path: Optional[str],
    build_dir: Path,
) -> Tuple[Path, bool]:
    """Use caller-provided header (Mode 2 hand-edited) or codegen a fresh specialized header."""
    if header_path:
        hp = Path(header_path).resolve()
        if not hp.is_file():
            raise FileNotFoundError(f"Candidate header not found: {hp}")
        return hp, False

    stem = _sanitize_tag(Path(ckpt_path).stem.replace("_final", ""))
    out_hdr = build_dir / f"{stem}_avx2.h"
    if not out_hdr.is_file():
        model = _codegen.load_mgv3(ckpt_path)
        hdr_src = _codegen.generate_header(model, stem)
        build_dir.mkdir(parents=True, exist_ok=True)
        out_hdr.write_text(hdr_src, encoding="utf-8")
    return out_hdr, True


# -----------------------------------------------------------------------------
# Public API :: Mode 2 (`eval_cpu_candidate`) & Mode 1 (`run_cpu_autotune`)
# -----------------------------------------------------------------------------
def eval_cpu_candidate(
    ckpt: str,
    candidate: Optional[Dict[str, Any]] = None,
    *,
    val_data: Optional[str] = None,
    header_path: Optional[str] = None,
    include_dir: Optional[str] = None,
    work_dir: Optional[str] = None,
    n_verify: int = 32,
    bench_sec: float = 0.15,
    pin_pcores: bool = False,
    skip_bench: bool = False,
    gates: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Mode 2: Deterministic single-candidate CPU AVX2+FMA+AVX-VNNI evaluation.

    `candidate` dict keys (all optional with clean defaults):
      - `precision`: one of CPU_PRECISIONS (default `"fp32_fma"`)
      - `threads`: int or list[int] (default `[1, min(16, nproc)]`)
      - `batches`: int or list[int] (default `[1, 4, 8, 16, 32]`)
      - `header`: optional path to custom/hand-edited `*_avx2.h`
      - `cxxflags`: optional list of extra g++ flags
      - `gates`: optional per-metric parity gate overrides
    """
    cand = dict(candidate or {})
    precision = str(cand.get("precision", "fp32_fma"))
    if precision not in CPU_PRECISIONS:
        return {
            "backend": "cpu_avx2",
            "pass": False,
            "reject_reasons": [f"unsupported precision '{precision}'; expected one of {CPU_PRECISIONS}"],
        }

    cpu_info = detect_cpu_info()
    max_cpus = int(cpu_info["logical_cpus"])
    raw_t = cand.get("threads", [1, min(16, max_cpus)])
    threads = [int(raw_t)] if isinstance(raw_t, int) else [max(1, min(max_cpus, int(x))) for x in raw_t]
    threads = sorted(set(threads))

    raw_b = cand.get("batches", [1, 4, 8, 16, 32])
    batches = [int(raw_b)] if isinstance(raw_b, int) else [max(1, int(x)) for x in raw_b]
    batches = sorted(set(batches))

    eff_header = header_path or cand.get("header")
    eff_gates = dict(cand.get("gates") or {})
    if gates:
        eff_gates.update(gates)
    extra_cxxflags = cand.get("cxxflags")

    model_meta = estimate_model_flops(ckpt)
    include_dirs = _resolve_include_dirs(include_dir)

    tmp_ctx = tempfile.TemporaryDirectory(prefix="spinor_cpu_eval_") if not work_dir else None
    build_dir = Path(work_dir).resolve() if work_dir else Path(tmp_ctx.name)  # type: ignore[union-attr]
    try:
        hdr_path, generated = _prepare_header(ckpt, eff_header, build_dir)
        comp = _compile_harness(
            hdr_path,
            include_dirs,
            build_dir,
            extra_cxxflags=extra_cxxflags,
            cpu_info=cpu_info,
        )
        if not comp.get("compile_ok"):
            return {
                "mode": "eval-candidate",
                "backend": "cpu",
                "id": f"cpu_{precision}_{hdr_path.stem}",
                "precision": precision,
                "config": {"precision": precision, "threads": threads, "batches": batches, "header": hdr_path.name},
                "header": str(hdr_path.name),
                "header_generated": generated,
                "cpu_info": cpu_info,
                "hw": cpu_info,
                "model": model_meta,
                "compile": comp,
                "build": comp,
                "pass": False,
                "passed": False,
                "reject_reasons": ["compile_failed"],
            }

        raw = _run_harness_subprocess(
            Path(comp["bin_path"]),
            ckpt,
            val_data,
            [precision],
            threads,
            batches,
            n_verify,
            bench_sec,
            skip_bench,
            pin_pcores,
            cpu_info,
        )
        pdata = raw["precisions"][precision]
        parity_ref = pdata["parity_vs_ref"]
        drift_f32 = pdata["drift_vs_fp32"]
        passed, reasons = _check_parity_gate(precision, parity_ref, eff_gates)

        # Reject any unexpected compiler warnings
        if int(comp.get("warnings", 0)) > 0:
            passed = False
            reasons.append(f"compiler_warnings={comp['warnings']}")

        bms = _annotate_roofline(pdata["benchmarks"], precision, model_meta, cpu_info)
        best_tp = max(bms, key=lambda r: r["boards_per_sec"], default=None)
        b1_1t = next((r for r in bms if r["threads"] == 1 and r["batch"] == 1), None)
        by_batch, by_batch_1t = _build_by_batch(bms)
        # Strip machine-specific absolute paths from returned compile metadata
        comp_clean = {k: v for k, v in comp.items() if k != "bin_path"}
        unified_parity = _build_unified_parity(parity_ref, drift_f32)
        unified_bench = {
            "by_batch": by_batch,
            "by_batch_1t": by_batch_1t,
            "peak_bps": round(float(best_tp["boards_per_sec"]), 2) if best_tp else 0.0,
            "b1_1t_us": round(float(b1_1t["us_per_board"]), 3) if b1_1t else 0.0,
            "b16_us": by_batch["16"]["us"] if "16" in by_batch else 0.0,
            "b32_us": by_batch["32"]["us"] if "32" in by_batch else 0.0,
        }
        unified_roofline = {
            "flops_per_board": model_meta["flops_per_board"],
            "achieved_gflops": round(float(best_tp["gflops_per_sec"]), 2) if best_tp else 0.0,
            "peak_pct": round(float(best_tp["roofline_compute_pct"]), 2) if best_tp else 0.0,
        }

        return {
            "mode": "eval-candidate",
            "backend": "cpu",
            "id": f"cpu_{precision}_{hdr_path.stem}",
            "precision": precision,
            "config": {
                "precision": precision,
                "threads": threads,
                "batches": batches,
                "header": hdr_path.name,
                "pin_pcores": pin_pcores,
            },
            "header": hdr_path.name,
            "header_generated": generated,
            "sample_source": raw["sample_source"],
            "n_verify": raw["n_verify"],
            "cpu_info": cpu_info,
            "hw": cpu_info,
            "model": model_meta,
            "compile": comp_clean,
            "build": comp_clean,
            "parity": unified_parity,
            "parity_vs_ref": parity_ref,
            "drift_vs_fp32": drift_f32,
            "by_batch": by_batch,
            "bench": unified_bench,
            "roofline": unified_roofline,
            "benchmarks": bms,
            "peak_throughput": best_tp,
            "b1_1t": b1_1t,
            "hybrid_cpu_cutoff_hint": recommend_hybrid_cutoff(by_batch_1t or by_batch),
            "pass": passed,
            "passed": passed,
            "reject_reasons": reasons,
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def run_cpu_autotune(
    ckpt: str,
    *,
    val_data: Optional[str] = None,
    precisions: Optional[Sequence[str]] = None,
    threads: Optional[Sequence[int]] = None,
    batches: Optional[Sequence[int]] = None,
    header_path: Optional[str] = None,
    include_dir: Optional[str] = None,
    work_dir: Optional[str] = None,
    n_verify: int = 32,
    bench_sec: float = 0.15,
    pin_pcores: bool = False,
    skip_bench: bool = False,
    objective: str = "throughput",
    out_path: Optional[str] = None,
    gates: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """
    Mode 1: Guided CPU AVX2+FMA+AVX-VNNI autotuner across `(precision, threads, batches)`.
    Compiles the specialized model header ONCE, verifies every precision against its exact
    golden oracle, hard-rejects failing candidates, ranks passing configs by `objective`
    (`throughput` | `latency_b1` | `int8_throughput`), and optionally saves `best_config.json`.
    """
    cpu_info = detect_cpu_info()
    max_cpus = int(cpu_info["logical_cpus"])

    prec_list = list(precisions) if precisions else list(CPU_PRECISIONS)
    for p in prec_list:
        if p not in CPU_PRECISIONS:
            raise ValueError(f"Unknown CPU precision '{p}'; expected subset of {CPU_PRECISIONS}")

    if threads is None:
        default_t = [1, 4, 8, 16]
        thread_list = sorted(set(min(max_cpus, t) for t in default_t if t <= max_cpus or t == 1))
    else:
        thread_list = sorted(set(max(1, min(max_cpus, int(t))) for t in threads))

    batch_list = sorted(set(max(1, int(b)) for b in (batches or [1, 4, 8, 16, 32])))

    model_meta = estimate_model_flops(ckpt)
    include_dirs = _resolve_include_dirs(include_dir)

    tmp_ctx = tempfile.TemporaryDirectory(prefix="spinor_cpu_tune_") if not work_dir else None
    build_dir = Path(work_dir).resolve() if work_dir else Path(tmp_ctx.name)  # type: ignore[union-attr]
    try:
        hdr_path, generated = _prepare_header(ckpt, header_path, build_dir)
        comp = _compile_harness(hdr_path, include_dirs, build_dir, cpu_info=cpu_info)
        if not comp.get("compile_ok"):
            result = {
                "mode": "autotune",
                "backend": "cpu",
                "pass": False,
                "passed": False,
                "reject_reasons": ["compile_failed"],
                "best": None,
                "best_config": None,
                "candidates": [],
                "rejected": [],
                "compile": comp,
                "build": comp,
                "cpu_info": cpu_info,
                "hw": cpu_info,
                "model": model_meta,
            }
            if out_path:
                Path(out_path).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            return result

        raw = _run_harness_subprocess(
            Path(comp["bin_path"]),
            ckpt,
            val_data,
            prec_list,
            thread_list,
            batch_list,
            n_verify,
            bench_sec,
            skip_bench,
            pin_pcores,
            cpu_info,
        )

        precision_summaries: Dict[str, Any] = {}
        passing_records: List[Dict[str, Any]] = []
        rejected_precisions: List[Dict[str, Any]] = []
        unified_candidates: List[Dict[str, Any]] = []
        unified_rejected: List[Dict[str, Any]] = []
        comp_clean = {k: v for k, v in comp.items() if k != "bin_path"}

        for pname in prec_list:
            pdata = raw["precisions"][pname]
            pgate = gates.get(pname) if gates else None
            passed, reasons = _check_parity_gate(pname, pdata["parity_vs_ref"], pgate)
            bms = _annotate_roofline(pdata["benchmarks"], pname, model_meta, cpu_info)
            peak_tp = max(bms, key=lambda r: r["boards_per_sec"], default=None)
            b1_1t = next((r for r in bms if r["threads"] == 1 and r["batch"] == 1), None)
            by_batch, by_batch_1t = _build_by_batch(bms)
            unified_parity = _build_unified_parity(pdata["parity_vs_ref"], pdata["drift_vs_fp32"])
            unified_bench = {
                "by_batch": by_batch,
                "by_batch_1t": by_batch_1t,
                "peak_bps": round(float(peak_tp["boards_per_sec"]), 2) if peak_tp else 0.0,
                "b1_1t_us": round(float(b1_1t["us_per_board"]), 3) if b1_1t else 0.0,
                "b16_us": by_batch["16"]["us"] if "16" in by_batch else 0.0,
                "b32_us": by_batch["32"]["us"] if "32" in by_batch else 0.0,
            }
            unified_roofline = {
                "flops_per_board": model_meta["flops_per_board"],
                "achieved_gflops": round(float(peak_tp["gflops_per_sec"]), 2) if peak_tp else 0.0,
                "peak_pct": round(float(peak_tp["roofline_compute_pct"]), 2) if peak_tp else 0.0,
            }
            cand_entry = {
                "backend": "cpu",
                "id": f"cpu_{pname}_{hdr_path.stem}",
                "precision": pname,
                "config": {
                    "precision": pname,
                    "threads": peak_tp["threads"] if peak_tp else thread_list[-1],
                    "batch": peak_tp["batch"] if peak_tp else batch_list[-1],
                    "header": hdr_path.name,
                    "pin_pcores": pin_pcores,
                },
                "pass": passed,
                "passed": passed,
                "reject_reasons": reasons,
                "build": comp_clean,
                "parity": unified_parity,
                "by_batch": by_batch,
                "bench": unified_bench,
                "roofline": unified_roofline,
            }
            unified_candidates.append(cand_entry)

            precision_summaries[pname] = {
                "pass": passed,
                "passed": passed,
                "reject_reasons": reasons,
                "parity": unified_parity,
                "parity_vs_ref": pdata["parity_vs_ref"],
                "drift_vs_fp32": pdata["drift_vs_fp32"],
                "by_batch": by_batch,
                "bench": unified_bench,
                "roofline": unified_roofline,
                "peak_throughput": peak_tp,
                "b1_1t": b1_1t,
                "benchmarks": bms,
            }
            if passed:
                for row in bms:
                    rec = dict(row)
                    rec["precision"] = pname
                    rec["max_logit_err"] = pdata["parity_vs_ref"]["max_logit_err"]
                    rec["max_val_err"] = pdata["parity_vs_ref"]["max_val_err"]
                    rec["top1_pct"] = pdata["parity_vs_ref"]["top1_pct"]
                    passing_records.append(rec)
            else:
                rejected_precisions.append({"precision": pname, "reasons": reasons})
                unified_rejected.append(cand_entry)

        best_cfg: Optional[Dict[str, Any]] = None
        best_lat_b1: Optional[Dict[str, Any]] = None
        best_int8_cfg: Optional[Dict[str, Any]] = None

        if passing_records:
            b1_cands = [r for r in passing_records if r["batch"] == 1 and r["threads"] == 1]
            if b1_cands:
                best_lat_b1 = min(b1_cands, key=lambda r: r["us_per_board"])
            int8_cands = [r for r in passing_records if r["precision"] != "fp32_fma"]
            if int8_cands:
                best_int8_cfg = max(int8_cands, key=lambda r: r["boards_per_sec"])

            if objective == "latency_b1" and best_lat_b1 is not None:
                best_cfg = best_lat_b1
            elif objective == "int8_throughput" and best_int8_cfg is not None:
                best_cfg = best_int8_cfg
            else:
                best_cfg = max(passing_records, key=lambda r: r["boards_per_sec"])

        passing_unified = [c for c in unified_candidates if c["passed"]]
        best_unified: Optional[Dict[str, Any]] = None
        if passing_unified:
            if best_cfg is not None:
                best_unified = next((c for c in passing_unified if c["precision"] == best_cfg["precision"]), passing_unified[0])
            else:
                best_unified = max(passing_unified, key=lambda c: c["bench"]["peak_bps"])

        # Recommend hybrid CPU cutoff using the fastest passing precision at 1T
        cutoff_prec = best_cfg["precision"] if best_cfg else (prec_list[0] if prec_list else "fp32_fma")
        cutoff_by_b = precision_summaries[cutoff_prec]["bench"]["by_batch_1t"] or precision_summaries[cutoff_prec]["by_batch"]
        overall_pass = best_cfg is not None or (skip_bench and any(v["pass"] for v in precision_summaries.values()))

        result = {
            "mode": "autotune",
            "backend": "cpu",
            "objective": objective,
            "header": hdr_path.name,
            "header_generated": generated,
            "sample_source": raw["sample_source"],
            "n_verify": raw["n_verify"],
            "cpu_info": cpu_info,
            "hw": cpu_info,
            "model": model_meta,
            "compile": comp_clean,
            "build": comp_clean,
            "pass": overall_pass,
            "passed": overall_pass,
            "best": best_unified,
            "best_config": best_cfg,
            "best_latency_b1": best_lat_b1,
            "best_int8_config": best_int8_cfg,
            "hybrid_cpu_cutoff_hint": recommend_hybrid_cutoff(cutoff_by_b),
            "candidates": unified_candidates,
            "rejected": unified_rejected,
            "rejected_precisions": rejected_precisions,
            "precisions": precision_summaries,
        }
        if out_path:
            out_p = Path(out_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return result
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


# -----------------------------------------------------------------------------
# Standalone CLI (invocable directly or delegated from `spinor_autotune.py`)
# -----------------------------------------------------------------------------
def _parse_int_csv(val: str) -> List[int]:
    return [int(x.strip()) for x in val.split(",") if x.strip()]


def _parse_str_csv(val: str) -> List[str]:
    return [x.strip() for x in val.split(",") if x.strip()]


def _load_candidate_arg(arg: Optional[str]) -> Dict[str, Any]:
    if not arg:
        return {}
    p = Path(arg)
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    return json.loads(arg)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="SpinorFlow CPU AVX2+FMA+AVX-VNNI Autotuner (Mode 1 Guided + Mode 2 Agentic JSON CLI)"
    )
    ap.add_argument("--mode", choices=("autotune", "eval-candidate"), default="autotune")
    ap.add_argument("--ckpt", required=True, help="Path to `.mgv3` checkpoint")
    ap.add_argument("--val-data", default=None, help="Optional `.mgd` validation dataset for parity")
    ap.add_argument("--header", default=None, help="Optional pre-generated or hand-edited `*_avx2.h` header")
    ap.add_argument("--include-dir", default=None, help="Directory containing `spinor_ir.h`")
    ap.add_argument("--work-dir", default=None, help="Optional persistent build/cache directory")
    ap.add_argument("--precisions", default="fp32_fma,vnni_w8a24_fp16ode,vnni_w8a24,vnni_w8a8")
    ap.add_argument("--threads", default="1,4,8,16")
    ap.add_argument("--batches", default="1,4,8,16,32")
    ap.add_argument("--n-verify", type=int, default=32)
    ap.add_argument("--bench-sec", type=float, default=0.15)
    ap.add_argument("--pin-pcores", action="store_true", help="Pin benchmark threads to P-cores via taskset")
    ap.add_argument("--no-bench", action="store_true", help="Run compile + parity gates only")
    ap.add_argument("--objective", choices=("throughput", "latency_b1", "int8_throughput"), default="throughput")
    ap.add_argument("--candidate", default=None, help="Mode 2 JSON string or JSON file path")
    ap.add_argument("--out", default=None, help="Optional output JSON path (e.g. best_config.json)")
    ap.add_argument("--json", action="store_true", help="Emit strict JSON on stdout")
    args = ap.parse_args(argv)

    if args.mode == "eval-candidate":
        cand = _load_candidate_arg(args.candidate)
        if "threads" not in cand and args.threads:
            cand["threads"] = _parse_int_csv(args.threads)
        if "batches" not in cand and args.batches:
            cand["batches"] = _parse_int_csv(args.batches)
        res = eval_cpu_candidate(
            args.ckpt,
            cand,
            val_data=args.val_data,
            header_path=args.header,
            include_dir=args.include_dir,
            work_dir=args.work_dir,
            n_verify=args.n_verify,
            bench_sec=args.bench_sec,
            pin_pcores=args.pin_pcores,
            skip_bench=args.no_bench,
        )
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    else:
        res = run_cpu_autotune(
            args.ckpt,
            val_data=args.val_data,
            precisions=_parse_str_csv(args.precisions),
            threads=_parse_int_csv(args.threads),
            batches=_parse_int_csv(args.batches),
            header_path=args.header,
            include_dir=args.include_dir,
            work_dir=args.work_dir,
            n_verify=args.n_verify,
            bench_sec=args.bench_sec,
            pin_pcores=args.pin_pcores,
            skip_bench=args.no_bench,
            objective=args.objective,
            out_path=args.out,
        )

    if args.json or args.mode == "eval-candidate":
        print(json.dumps(res, indent=2))
    else:
        m = res.get("model", {})
        bc = res.get("best_config") or {}
        print(
            f"[autotune_cpu] {m.get('ckpt_name')} ({m.get('R')}x{m.get('C')} H={m.get('H')} d={m.get('d_hid')} "
            f"K={m.get('K')} | {m.get('flops_per_board', 0)/1e6:.2f} MFLOPs/board) -> pass={res.get('pass')}"
        )
        if bc:
            print(
                f"  best_config : prec={bc['precision']} T={bc['threads']} B={bc['batch']} "
                f"-> {bc['boards_per_sec']:.1f} b/s ({bc['us_per_board']:.1f} us/b, "
                f"{bc['gflops_per_sec']:.1f} GFLOP/s, {bc['roofline_compute_pct']:.1f}% roofline)"
            )
        if res.get("rejected_precisions"):
            print(f"  rejected    : {res['rejected_precisions']}")
        if args.out:
            print(f"  wrote       : {args.out}")
    return 0 if res.get("pass") else 1


if __name__ == "__main__":
    raise SystemExit(main())
