#!/usr/bin/env python3
"""
SpinorFlow :: Guided Autotuner & Agentic Kernel Evaluation CLI (`spinor_autotune.py`)

Two deterministic operating modes:
  1. Mode 1 (`--mode autotune`):
     Guided search over GPU PTX codegen + runtime knobs (precision in
     {fp16, w8a16, fp8_e4m3}, smem_tier, warps_n, hoist_a, erel_smem, ex2_mode,
     launch_bounds, CUDA graphs, ring slots, b_leaf, hybrid_cpu_cutoff) and/or
     CPU AVX2+VNNI backend (`autotune_cpu_backend.py`).
     - Compiles each unique kernel with `nvcc --ptxas-options=-v` and parses
       exact register usage, stack frame, spill stores/loads, barriers, SMEM,
       and theoretical occupancy.
     - Hard-rejects ANY candidate with register spills, SMEM overflow, parity
       drift (val_mae / Top-1%), or async ring-buffer mismatch.
     - Measures CUDA-Event kernel & Graph latency/throughput across B=1..256
       plus HBM / L2 / Tensor-Core roofline percentages.
     - Writes `best_config.json`.

  2. Mode 2 (`--mode eval-candidate --candidate <cfg_or_header> --json`):
     Single deterministic JSON-in / JSON-out CLI invocation for interactive
     agentic / expert hand-optimization of PTX `.cuh` or AVX2 `.h` kernels (or
     JSON knob configs). Emits strict machine-readable JSON on stdout with
     `ptxas` regs/spills/smem/SASS stats, parity, latency, roofline, and
     pass/fail gate verdicts.

100% relocatable & zero-PII: resolves all includes and sibling tools strictly
relative to this script's location.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import spinor_codegen_ptx as ptx_cg  # noqa: E402

try:
    import autotune_cpu_backend as cpu_be  # type: ignore  # noqa: E402
except ImportError:
    cpu_be = None

try:
    import spinor_v2_planner as v2_plan  # type: ignore  # noqa: E402
except ImportError:
    v2_plan = None


SCHEMA_VERSION = "spinor_autotune.v1"

# Reference GPU hardware profiles (Ada Lovelace sm_89 + Blackwell RTX 5090 sm_120/sm_120a + Hopper/Ampere)
GPU_HW_PROFILES: Dict[str, Dict[str, Any]] = {
    "sm_80": {
        "arch": "sm_80", "name": "A100 (reference profile)",
        "sms": 108, "smem_optin_bytes": 166912, "smem_per_sm_bytes": 167936,
        "regs_per_sm": 65536, "max_warps_per_sm": 64,
        "tc_fp16_f32_tflops": 312.0, "hbm_gbs": 2039.0, "l2_bytes": 41943040, "l2_gbs": 4800.0,
    },
    "sm_86": {
        "arch": "sm_86", "name": "RTX 3090 (reference profile)",
        "sms": 82, "smem_optin_bytes": 101376, "smem_per_sm_bytes": 102400,
        "regs_per_sm": 65536, "max_warps_per_sm": 48,
        "tc_fp16_f32_tflops": 71.0, "hbm_gbs": 936.0, "l2_bytes": 6291456, "l2_gbs": 2400.0,
    },
    "sm_89": {
        "arch": "sm_89", "name": "RTX 4090 (reference profile)",
        "sms": 128, "smem_optin_bytes": 101376, "smem_per_sm_bytes": 102400,
        "regs_per_sm": 65536, "max_warps_per_sm": 48,
        "tc_fp16_f32_tflops": 165.2, "hbm_gbs": 1008.0, "l2_bytes": 75497472, "l2_gbs": 3800.0,
    },
    "sm_90": {
        "arch": "sm_90", "name": "H100 (reference profile)",
        "sms": 132, "smem_optin_bytes": 232448, "smem_per_sm_bytes": 233472,
        "regs_per_sm": 65536, "max_warps_per_sm": 64,
        "tc_fp16_f32_tflops": 989.0, "hbm_gbs": 3350.0, "l2_bytes": 52428800, "l2_gbs": 6000.0,
    },
    "sm_120": {
        "arch": "sm_120", "name": "RTX 5090 Blackwell (reference profile)",
        "sms": 170, "smem_optin_bytes": 101376, "smem_per_sm_bytes": 131072,
        "regs_per_sm": 65536, "max_warps_per_sm": 48,
        "tc_fp16_f32_tflops": 209.5, "hbm_gbs": 1792.0, "l2_bytes": 100663296, "l2_gbs": 6500.0,
    },
    "sm_120a": {
        "arch": "sm_120a", "name": "RTX 5090 Blackwell sm_120a (reference profile)",
        "sms": 170, "smem_optin_bytes": 101376, "smem_per_sm_bytes": 131072,
        "regs_per_sm": 65536, "max_warps_per_sm": 48,
        "tc_fp16_f32_tflops": 209.5, "hbm_gbs": 1792.0, "l2_bytes": 100663296, "l2_gbs": 6500.0,
    },
}

DEFAULT_GPU_HW: Dict[str, Any] = dict(GPU_HW_PROFILES["sm_89"])


def resolve_gpu_hw_profile(arch: str, tc_tflops: Optional[float], hbm_gbs: Optional[float]) -> Dict[str, Any]:
    hw = dict(GPU_HW_PROFILES.get(arch, DEFAULT_GPU_HW))
    hw["arch"] = arch
    if tc_tflops is not None and tc_tflops > 0.0:
        hw["tc_fp16_f32_tflops"] = tc_tflops
    if hbm_gbs is not None and hbm_gbs > 0.0:
        hw["hbm_gbs"] = hbm_gbs
    return hw


def _log(msg: str, json_mode: bool) -> None:
    stream = sys.stderr if json_mode else sys.stdout
    print(msg, file=stream, flush=True)


def discover_include_dirs(extra_include: Optional[str] = None) -> List[Path]:
    """Locate SpinorFlow / spinor_turbo headers purely via relative layout."""
    repo_root = SCRIPT_DIR.parent
    cands = [
        repo_root / "include",
        repo_root / "include" / "spinorflow",
        repo_root / "generated",
    ]
    if extra_include:
        cands.insert(0, Path(extra_include).resolve())
    out: List[Path] = []
    for p in cands:
        if p.is_dir() and p not in out:
            out.append(p)
    return out


def normalize_gpu_precision(raw: str) -> str:
    tok = raw.strip().lower()
    mapping = {
        "fp16": "fp16",
        "w8a16": "w8a16",
        "int8": "w8a16",
        "fp8": "fp8_e4m3",
        "fp8_e4m3": "fp8_e4m3",
        "e4m3": "fp8_e4m3",
        "fp8_tc": "fp8_tc",
        "fp8tc": "fp8_tc",
        "qmma": "fp8_tc",
    }
    if tok not in mapping:
        raise ValueError(f"Unsupported GPU precision {raw!r}; expected fp16 | w8a16 | fp8_e4m3 | fp8_tc")
    return mapping[tok]


def codegen_precision_token(norm_prec: str) -> str:
    return {"fp16": "fp16", "w8a16": "int8", "fp8_e4m3": "fp8", "fp8_tc": "fp8_tc"}[norm_prec]


def parse_ptxas_output(stderr_text: str) -> List[Dict[str, Any]]:
    """Parse `nvcc -Xptxas -v` stderr into structured per-kernel resource reports."""
    kernels: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None

    re_entry = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
    re_stack = re.compile(
        r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads"
    )
    re_regs = re.compile(
        r"Used\s+(\d+)\s+registers(?:,\s+used\s+(\d+)\s+barriers)?(?:,\s+(\d+)\s+bytes cmem\[0\])?"
    )
    re_time = re.compile(r"Compile time\s*=\s*([0-9.]+)\s*ms")
    re_smem = re.compile(r"(\d+)\s+bytes smem")

    for line in stderr_text.splitlines():
        m = re_entry.search(line)
        if m:
            if cur is not None:
                kernels.append(cur)
            sym = m.group(1)
            short = sym
            for tag_k in (
                "k_spinor_fwd_FP8TC_split4", "k_spinor_fwd_FP8TC_split2", "k_spinor_fwd_FP8TC",
                "k_spinor_fwd_FP16_split4",  "k_spinor_fwd_FP16_split2",  "k_spinor_fwd_FP16",
                "k_spinor_fwd_INT8_split4",  "k_spinor_fwd_INT8_split2",  "k_spinor_fwd_INT8",
                "k_spinor_fwd_FP8_split4",   "k_spinor_fwd_FP8_split2",   "k_spinor_fwd_FP8",
            ):
                if tag_k in sym:
                    short = tag_k
                    break
            cur = {
                "symbol": sym,
                "kernel": short,
                "arch": m.group(2),
                "registers": 0,
                "barriers": 0,
                "cmem0_bytes": 0,
                "static_smem_bytes": 0,
                "stack_frame_bytes": 0,
                "spill_stores_bytes": 0,
                "spill_loads_bytes": 0,
                "compile_time_ms": 0.0,
            }
            continue
        if cur is None:
            continue
        ms = re_stack.search(line)
        if ms:
            cur["stack_frame_bytes"] = int(ms.group(1))
            cur["spill_stores_bytes"] = int(ms.group(2))
            cur["spill_loads_bytes"] = int(ms.group(3))
            continue
        mr = re_regs.search(line)
        if mr:
            cur["registers"] = int(mr.group(1))
            if mr.group(2):
                cur["barriers"] = int(mr.group(2))
            if mr.group(3):
                cur["cmem0_bytes"] = int(mr.group(3))
            msm = re_smem.search(line)
            if msm:
                cur["static_smem_bytes"] = int(msm.group(1))
            continue
        mt = re_time.search(line)
        if mt:
            cur["compile_time_ms"] = float(mt.group(1))
    if cur is not None:
        kernels.append(cur)
    return kernels


def audit_sass_binary(bin_path: Path) -> Dict[str, int]:
    """Run `cuobjdump --dump-sass` on a compiled binary (CPU-only!) to count key instructions."""
    if not shutil.which("cuobjdump") or not bin_path.is_file():
        return {}
    proc = subprocess.run(
        ["cuobjdump", "--dump-sass", str(bin_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {}
    sass = proc.stdout
    return {
        "total_insns": len(re.findall(r"/\*[0-9a-fA-F]{4,}\*/", sass)),
        "hmma_16816": sass.count("HMMA.16816"),
        "qmma_16832": sass.count("QMMA.16832"),
        "f2fp_e4m3": sass.count("F2FP.F16.E4M3"),
        "f2fp_e4m3_pack": sass.count("F2FP.SATFINITE.E4M3"),
        "ldgsts_async": sass.count("LDGSTS"),
        "shfl_idx": sass.count("SHFL.IDX"),
        "mufu_ex2": sass.count("MUFU.EX2"),
        "prmt": sass.count("PRMT"),
    }


def compute_theoretical_occupancy(
    registers: int,
    block_threads: int,
    dyn_smem_bytes: int,
    hw: Dict[str, Any],
) -> Dict[str, Any]:
    """Exact Ada Lovelace (sm_89) register + SMEM occupancy model."""
    num_warps = max(1, (block_threads + 31) // 32)
    regs_per_sm = int(hw.get("regs_per_sm", 65536))
    smem_per_sm = int(hw.get("smem_per_sm_bytes", 102400))
    smem_optin = int(hw.get("smem_optin_bytes", 101376))
    max_warps_sm = int(hw.get("max_warps_per_sm", 48))

    if dyn_smem_bytes > smem_optin or registers > 255:
        return {
            "blocks_per_sm": 0,
            "blocks_by_regs": 0,
            "blocks_by_smem": 0,
            "active_warps_per_sm": 0,
            "occupancy_pct": 0.0,
            "limiter": "smem_overflow" if dyn_smem_bytes > smem_optin else "register_overflow",
        }

    # sm_89 register allocation granularity: 256 regs per warp
    regs_per_warp = ((max(1, registers) * 32 + 255) // 256) * 256
    warps_by_regs = min(max_warps_sm, regs_per_sm // regs_per_warp)
    blocks_by_regs = warps_by_regs // num_warps

    # sm_89 dynamic SMEM allocation granularity: 128 B
    smem_alloc = ((max(1, dyn_smem_bytes) + 127) // 128) * 128
    blocks_by_smem = smem_per_sm // smem_alloc if smem_alloc > 0 else 24

    blocks_by_warps = max_warps_sm // num_warps
    blocks_per_sm = min(blocks_by_regs, blocks_by_smem, blocks_by_warps, 24)
    active_warps = blocks_per_sm * num_warps
    occ_pct = round(100.0 * active_warps / float(max_warps_sm), 2)

    limiter = "warps"
    if blocks_by_smem <= blocks_by_regs and blocks_by_smem <= blocks_by_warps:
        limiter = "smem"
    elif blocks_by_regs < blocks_by_smem and blocks_by_regs <= blocks_by_warps:
        limiter = "registers"

    return {
        "blocks_per_sm": int(blocks_per_sm),
        "blocks_by_regs": int(blocks_by_regs),
        "blocks_by_smem": int(blocks_by_smem),
        "active_warps_per_sm": int(active_warps),
        "occupancy_pct": occ_pct,
        "limiter": limiter,
    }


def detect_header_metadata(header_path: Path) -> Dict[str, Any]:
    """Extract namespace tag, block_threads, smem bytes, and emitted precisions from a `.cuh` header."""
    text = header_path.read_text(encoding="utf-8", errors="replace")
    m_ns = re.search(r"namespace\s+ptx\s*\{\s*namespace\s+([A-Za-z_][A-Za-z0-9_]*)\s*\{", text)
    tag = m_ns.group(1) if m_ns else header_path.stem.replace("_ptx", "")

    def grab_int(pat: str, default: int = 0) -> int:
        m = re.search(pat, text)
        return int(m.group(1)) if m else default

    has_fp16 = "k_spinor_fwd_FP16" in text
    has_int8 = "k_spinor_fwd_INT8" in text
    has_fp8 = "k_spinor_fwd_FP8(" in text or "k_spinor_fwd_FP8\n" in text
    has_fp8tc = "k_spinor_fwd_FP8TC" in text
    return {
        "tag": tag,
        "block_threads": grab_int(r"kBlockThreads\s*=\s*(\d+)", 256),
        "num_warps": grab_int(r"kNumWarps\s*=\s*(\d+)", 8),
        "smem_fp16": grab_int(r"kSmemFP16\s*=\s*(\d+)u?", 0),
        "smem_int8": grab_int(r"kSmemINT8\s*=\s*(\d+)u?", 0),
        "smem_fp8": grab_int(r"kSmemFP8\s*=\s*(\d+)u?", grab_int(r"kSmemINT8\s*=\s*(\d+)u?", 0)),
        "smem_fp8tc": grab_int(r"kSmemFP8TC\s*=\s*(\d+)u?", 0),
        "tier_fp16": grab_int(r"kTierFP16\s*=\s*(\d+)", 0),
        "tier_int8": grab_int(r"kTierINT8\s*=\s*(\d+)", 0),
        "tier_fp8": grab_int(r"kTierFP8\s*=\s*(\d+)", grab_int(r"kTierINT8\s*=\s*(\d+)", 0)),
        "tier_fp8tc": grab_int(r"kTierFP8TC\s*=\s*(\d+)", 0),
        "has_fp16": has_fp16,
        "has_int8": has_int8,
        "has_fp8": has_fp8,
        "has_fp8tc": has_fp8tc,
    }


def generate_runner_cu(header_filename: str, tag: str, norm_prec: str) -> str:
    """Emit a compact, self-contained CUDA C++20 parity + benchmark JSON runner."""
    prec_enum = {
        "fp16": "spinor_turbo::GpuPrecision::kFP16",
        "w8a16": "spinor_turbo::GpuPrecision::kINT8",
        "fp8_e4m3": "spinor_turbo::GpuPrecision::kFP8_E4M3",
        "fp8_tc": "spinor_turbo::GpuPrecision::kFP8_TC",
    }[norm_prec]

    tpl = r"""// Auto-generated by spinor_autotune.py (ephemeral candidate evaluation harness)
#include "eval_interface.h"
#include "spinor_gpu_runtime.cuh"
#include "spinor_ir.h"
#include "__HEADER__"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
using namespace spinor_turbo;

// Exact OCP FP8 E4M3FN CPU reference quantization (matches spinor_codegen_ptx.py bit-for-bit!)
static float E4M3BitsToFloat(uint8_t c) {
  const float sign = (c & 0x80u) ? -1.0f : 1.0f;
  const int exp = (c >> 3) & 0x0F;
  const int mant = c & 0x07;
  if (exp == 0) {
    if (mant == 0) return (c & 0x80u) ? -0.0f : 0.0f;
    return sign * std::ldexp(static_cast<float>(mant), -9);
  }
  if (exp == 15 && mant == 7) return 0.0f;
  return sign * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, exp - 7);
}

static uint8_t FloatToE4M3Bits(float x) {
  static float kPos[127];
  static bool init = false;
  if (!init) {
    for (int i = 0; i < 127; ++i) kPos[i] = E4M3BitsToFloat(static_cast<uint8_t>(i));
    init = true;
  }
  if (std::isnan(x)) return 0u;
  const uint8_t sbit = std::signbit(x) ? 0x80u : 0x00u;
  const float ax = std::fabs(x);
  if (ax == 0.0f) return sbit;
  if (ax >= 448.0f) return static_cast<uint8_t>(sbit | 0x7Eu);
  const float* it = std::lower_bound(kPos, kPos + 127, ax);
  int idx = static_cast<int>(it - kPos);
  if (idx <= 0) return sbit;
  if (idx >= 127) return static_cast<uint8_t>(sbit | 0x7Eu);
  const float d_lo = ax - kPos[idx - 1];
  const float d_hi = kPos[idx] - ax;
  int code = (d_hi < d_lo) ? idx : ((d_lo < d_hi) ? (idx - 1) : (((idx & 1) == 0) ? idx : (idx - 1)));
  return static_cast<uint8_t>(sbit | static_cast<uint8_t>(code));
}

static void QuantSpanE4M3(const float* src, int n, float* dst_dq) {
  float amax = 0.0f;
  for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(src[i]));
  if (amax <= 1e-12f) {
    for (int i = 0; i < n; ++i) dst_dq[i] = 0.0f;
    return;
  }
  float s32 = RoundToFp16(amax / 448.0f);
  if (s32 <= 0.0f) s32 = std::ldexp(1.0f, -24);
  const float inv_s = 1.0f / s32;
  for (int i = 0; i < n; ++i) {
    const uint8_t code = FloatToE4M3Bits(src[i] * inv_s);
    dst_dq[i] = E4M3BitsToFloat(code) * s32;
  }
}

static void QuantTensorE4M3InPlace(PackedTensor& t) {
  if (t.per_row) {
    for (int r = 0; r < t.rows; ++r) {
      QuantSpanE4M3(t.fp32.data() + static_cast<size_t>(r) * t.cols, t.cols,
                    t.fp32.data() + static_cast<size_t>(r) * t.cols);
    }
  } else {
    QuantSpanE4M3(t.fp32.data(), static_cast<int>(t.fp32.size()), t.fp32.data());
  }
}

static void QuantTensorFp16InPlace(PackedTensor& t) {
  for (float& v : t.fp32) v = RoundToFp16(v);
}

static SpinorModelIR BuildRefW8A16(const SpinorModelIR& ir) {
  SpinorModelIR out = ir;
  auto fp16_vec = [](const std::vector<float>& src) {
    std::vector<float> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = RoundToFp16(src[i]);
    return dst;
  };
  auto& w = out.warm;
  const int H = w.spec.H;
  const auto f_abw = fp16_vec(w.mqk_abw.fp32), f_ang = fp16_vec(w.mqk_ang.fp32);
  const auto f_vsc = fp16_vec(w.v_scale.fp32), f_rv  = fp16_vec(w.r_V.fp32);
  const auto f_bt  = fp16_vec(w.beta.fp32),    f_om  = fp16_vec(w.omega.fp32), f_gm = fp16_vec(w.gamma.fp32);
  const auto f_omm = fp16_vec(w.om_mix.fp32),  f_gmm = fp16_vec(w.gam_mix.fp32);
  w.fine_int8 = ir_detail::BuildHeadPrecomp(
      H, f_abw.data(), f_ang.data(), f_vsc.data(), f_rv.data(),
      f_bt.data(), f_om.data(), f_gm.data(), f_omm.data(), f_gmm.data());
  if (w.spec.has_macro) {
    const auto m_abw = fp16_vec(w.mac_mqk_abw.fp32), m_ang = fp16_vec(w.mac_mqk_ang.fp32);
    const auto m_vsc = fp16_vec(w.mac_v_scale.fp32), m_rv  = fp16_vec(w.mac_r_V.fp32);
    const auto m_bt  = fp16_vec(w.mac_beta.fp32),    m_om  = fp16_vec(w.mac_omega.fp32), m_gm = fp16_vec(w.mac_gamma.fp32);
    const auto m_omp = fp16_vec(w.mac_om_prol.fp32), m_gmp = fp16_vec(w.mac_gam_prol.fp32);
    w.macro_int8 = ir_detail::BuildHeadPrecomp(
        H, m_abw.data(), m_ang.data(), m_vsc.data(), m_rv.data(),
        m_bt.data(), m_om.data(), m_gm.data(), m_omp.data(), m_gmp.data());
  }
  return out;
}

static SpinorModelIR BuildRefFP8E4M3(const SpinorModelIR& ir) {
  SpinorModelIR out = ir;
  auto q_synth = [](SpinorSynthLayerIR& ly) {
    QuantTensorE4M3InPlace(ly.W_mix); QuantTensorE4M3InPlace(ly.b_mix);
    QuantTensorE4M3InPlace(ly.W_dw);  QuantTensorE4M3InPlace(ly.W_fg);  QuantTensorE4M3InPlace(ly.W_fb);
    QuantTensorE4M3InPlace(ly.W_va);  QuantTensorE4M3InPlace(ly.b_va);
    QuantTensorE4M3InPlace(ly.W_vg);  QuantTensorE4M3InPlace(ly.b_vg);
    if (ly.spec.is_frozen) QuantTensorE4M3InPlace(ly.W_orth);
  };
  for (auto& fl : out.frozen) q_synth(fl);
  if (out.has_cand) q_synth(out.cand);
  auto& w = out.warm;
  QuantTensorE4M3InPlace(w.W_in); QuantTensorE4M3InPlace(w.b_in);
  for (auto& ws : w.W_sock) QuantTensorE4M3InPlace(ws);
  QuantTensorE4M3InPlace(w.E_rel);
  QuantTensorE4M3InPlace(w.W_up); QuantTensorE4M3InPlace(w.b_up);
  QuantTensorE4M3InPlace(w.W_dn); QuantTensorE4M3InPlace(w.b_dn);
  // Keep 32*H ODE scalars in IEEE FP16 (Spec 02 §1)
  QuantTensorFp16InPlace(w.mqk_abw); QuantTensorFp16InPlace(w.mqk_ang);
  QuantTensorFp16InPlace(w.v_scale); QuantTensorFp16InPlace(w.r_V);
  QuantTensorFp16InPlace(w.beta);    QuantTensorFp16InPlace(w.omega); QuantTensorFp16InPlace(w.gamma);
  QuantTensorFp16InPlace(w.om_mix);  QuantTensorFp16InPlace(w.gam_mix);
  w.fine_fp32 = ir_detail::BuildHeadPrecomp(
      w.spec.H, w.mqk_abw.fp32.data(), w.mqk_ang.fp32.data(), w.v_scale.fp32.data(),
      w.r_V.fp32.data(), w.beta.fp32.data(), w.omega.fp32.data(), w.gamma.fp32.data(),
      w.om_mix.fp32.data(), w.gam_mix.fp32.data());
  if (w.spec.has_macro) {
    QuantTensorE4M3InPlace(w.mac_E_rel);
    QuantTensorFp16InPlace(w.mac_mqk_abw); QuantTensorFp16InPlace(w.mac_mqk_ang);
    QuantTensorFp16InPlace(w.mac_v_scale); QuantTensorFp16InPlace(w.mac_r_V);
    QuantTensorFp16InPlace(w.mac_beta);    QuantTensorFp16InPlace(w.mac_omega); QuantTensorFp16InPlace(w.mac_gamma);
    QuantTensorFp16InPlace(w.mac_om_prol); QuantTensorFp16InPlace(w.mac_gam_prol);
    w.macro_fp32 = ir_detail::BuildHeadPrecomp(
        w.spec.H, w.mac_mqk_abw.fp32.data(), w.mac_mqk_ang.fp32.data(), w.mac_v_scale.fp32.data(),
        w.mac_r_V.fp32.data(), w.mac_beta.fp32.data(), w.mac_omega.fp32.data(), w.mac_gamma.fp32.data(),
        w.mac_om_prol.fp32.data(), w.mac_gam_prol.fp32.data());
  }
  if (out.game.policy_mode == 2) {
    QuantTensorE4M3InPlace(w.W_from); QuantTensorE4M3InPlace(w.W_to);
    QuantTensorE4M3InPlace(w.W_bf);   QuantTensorE4M3InPlace(w.W_bt);
  } else {
    QuantTensorE4M3InPlace(w.W_pol); QuantTensorE4M3InPlace(w.U_pol);
    QuantTensorE4M3InPlace(w.V_pol); QuantTensorE4M3InPlace(w.V_gap);
    QuantTensorE4M3InPlace(w.b_pol);
    if (out.game.policy_mode == 1) {
      QuantTensorE4M3InPlace(w.W_pass); QuantTensorE4M3InPlace(w.W_pass_gap); QuantTensorE4M3InPlace(w.b_pass);
    }
  }
  QuantTensorE4M3InPlace(w.W_val_mean); QuantTensorE4M3InPlace(w.W_val_std);
  QuantTensorE4M3InPlace(w.W_val_gap);  QuantTensorE4M3InPlace(w.b_val);
  QuantTensorE4M3InPlace(w.W_mar_mean); QuantTensorE4M3InPlace(w.W_mar_std);
  QuantTensorE4M3InPlace(w.W_mar_gap);  QuantTensorE4M3InPlace(w.b_mar);
  if (out.game.n_promo > 0) {
    QuantTensorE4M3InPlace(w.W_promo); QuantTensorE4M3InPlace(w.b_promo);
  }
  return out;
}

static bool LoadMgdOrSynthetic(const std::string& val_path, const SpinorGameSpec& g,
                               int need_n, std::vector<uint8_t>& out_planes,
                               bool& used_synthetic) {
  const size_t pb = static_cast<size_t>(g.C_in) * g.N;
  if (!val_path.empty()) {
    std::ifstream f(val_path, std::ios::binary);
    if (f) {
      uint32_t hdr[8]{};
      f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
      if (f && hdr[0] == 0x3144474Du) {
        const uint32_t nsamp = hdr[6];
        const int n = std::min<int>(need_n, static_cast<int>(nsamp));
        const uint32_t pbytes = hdr[2] * hdr[3] * hdr[4];
        const uint32_t pstride = (pbytes + 7u) & ~7u;
        if (pbytes == pb && n > 0) {
          out_planes.resize(static_cast<size_t>(need_n) * pb);
          std::vector<uint8_t> meta(144), pbuf(pstride);
          for (int i = 0; i < n; ++i) {
            f.read(reinterpret_cast<char*>(meta.data()), 144);
            f.read(reinterpret_cast<char*>(pbuf.data()), pstride);
            if (!f) break;
            std::memcpy(out_planes.data() + static_cast<size_t>(i) * pb, pbuf.data(), pb);
          }
          for (int i = n; i < need_n; ++i) {
            std::memcpy(out_planes.data() + static_cast<size_t>(i) * pb,
                        out_planes.data() + static_cast<size_t>(i % n) * pb, pb);
          }
          used_synthetic = false;
          return true;
        }
      }
    }
  }
  used_synthetic = true;
  out_planes.assign(static_cast<size_t>(need_n) * pb, 0u);
  uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(g.N) << 16) ^ static_cast<uint64_t>(g.C_in);
  auto next_u64 = [&]() -> uint64_t {
    rng += 0x9E3779B97F4A7C15ULL;
    uint64_t z = rng;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  };
  for (int b = 0; b < need_n; ++b) {
    uint8_t* dst = out_planes.data() + static_cast<size_t>(b) * pb;
    for (int sq = 0; sq < g.N; ++sq) {
      const uint64_t r = next_u64();
      const int c = static_cast<int>(r % static_cast<uint64_t>(g.C_in + 2));
      if (c < g.C_in) dst[static_cast<size_t>(c) * g.N + sq] = 1u;
    }
  }
  return true;
}

struct ParityOut {
  double val_max = 0.0, val_mae = 0.0, mar_max = 0.0, promo_max = 0.0;
  double prob_max = 0.0, logit_mae = 0.0, logit_max = 0.0, top1_pct = 0.0;
};

static ParityOut DiffOutputs(const float* gl, const float* gv, const float* gm, const float* gp,
                             const float* rl, const float* rv, const float* rm, const float* rp,
                             int B, int na, int np) {
  ParityOut p{};
  double vs = 0.0, ls = 0.0;
  int t1 = 0;
  std::vector<double> pg(na), pr(na);
  for (int b = 0; b < B; ++b) {
    const double dv = std::fabs(double(gv[b]) - double(rv[b]));
    p.val_max = std::max(p.val_max, dv); vs += dv;
    p.mar_max = std::max(p.mar_max, std::fabs(double(gm[b]) - double(rm[b])));
    for (int k = 0; k < np; ++k) {
      p.promo_max = std::max(p.promo_max, std::fabs(double(gp[b * np + k]) - double(rp[b * np + k])));
    }
    const float* a = gl + size_t(b) * na;
    const float* r = rl + size_t(b) * na;
    int ia = 0, ir = 0; float ma = a[0], mr = r[0];
    for (int i = 0; i < na; ++i) {
      const double dl = std::fabs(double(a[i]) - double(r[i]));
      p.logit_max = std::max(p.logit_max, dl); ls += dl;
      if (a[i] > ma) { ma = a[i]; ia = i; }
      if (r[i] > mr) { mr = r[i]; ir = i; }
    }
    if (ia == ir) ++t1;
    double za = 0.0, zr = 0.0;
    for (int i = 0; i < na; ++i) {
      pg[i] = std::exp(double(a[i]) - double(ma)); za += pg[i];
      pr[i] = std::exp(double(r[i]) - double(mr)); zr += pr[i];
    }
    for (int i = 0; i < na; ++i) {
      p.prob_max = std::max(p.prob_max, std::fabs(pg[i] / za - pr[i] / zr));
    }
  }
  p.val_mae = vs / std::max(1, B);
  p.logit_mae = ls / (std::max(1, B) * std::max(1, na));
  p.top1_pct = 100.0 * double(t1) / std::max(1, B);
  return p;
}

static std::vector<int> ParseIntCsv(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty()) out.push_back(std::stoi(tok));
  }
  return out;
}
}  // namespace

int main(int argc, char** argv) {
  std::string ckpt, val_path, batches_csv = "1,8,16,32,64,256", rt_csv = "1:4";
  int n_verify = 64, bench_iters = 150;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--ckpt" && i + 1 < argc) ckpt = argv[++i];
    else if (a == "--val" && i + 1 < argc) val_path = argv[++i];
    else if (a == "--batches" && i + 1 < argc) batches_csv = argv[++i];
    else if (a == "--rt" && i + 1 < argc) rt_csv = argv[++i];
    else if (a == "--n-verify" && i + 1 < argc) n_verify = std::stoi(argv[++i]);
    else if (a == "--bench-iters" && i + 1 < argc) bench_iters = std::stoi(argv[++i]);
  }

  cudaDeviceProp prop{};
  SPINOR_GPU_CHECK(cudaGetDeviceProperties(&prop, 0));

  SpinorModelIR ir = LoadMgV3(ckpt);
  const auto batches = ParseIntCsv(batches_csv);
  int max_b = n_verify;
  for (int b : batches) max_b = std::max(max_b, b);

  std::vector<uint8_t> planes;
  bool used_synth = false;
  LoadMgdOrSynthetic(val_path, ir.game, max_b, planes, used_synth);

  const int na = ir.game.n_actions, np = ir.game.n_promo;
  std::vector<float> ref_f32_l(size_t(n_verify) * na), ref_f32_v(n_verify), ref_f32_m(n_verify);
  std::vector<float> ref_f32_p(size_t(n_verify) * std::max(1, np));
  EvalReferenceFP32(ir, planes.data(), n_verify, ref_f32_l.data(), ref_f32_v.data(),
                    ref_f32_m.data(), np > 0 ? ref_f32_p.data() : nullptr);

  std::vector<float> ref_g_l = ref_f32_l, ref_g_v = ref_f32_v, ref_g_m = ref_f32_m, ref_g_p = ref_f32_p;
  const std::string prec_str = "__PREC_STR__";
  if (prec_str == "w8a16") {
    SpinorModelIR ir_q = BuildRefW8A16(ir);
    EvalReferenceINT8(ir_q, planes.data(), n_verify, ref_g_l.data(), ref_g_v.data(),
                      ref_g_m.data(), np > 0 ? ref_g_p.data() : nullptr);
  } else if (prec_str == "fp8_e4m3" || prec_str == "fp8_tc") {
    SpinorModelIR ir_q = BuildRefFP8E4M3(ir);
    EvalReferenceFP32(ir_q, planes.data(), n_verify, ref_g_l.data(), ref_g_v.data(),
                      ref_g_m.data(), np > 0 ? ref_g_p.data() : nullptr);
  }

  std::vector<std::pair<bool, int>> rts;
  {
    std::stringstream ss(rt_csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      if (tok.empty()) continue;
      auto pos = tok.find(':');
      bool ug = (std::stoi(tok.substr(0, pos)) != 0);
      int ns = (pos != std::string::npos) ? std::stoi(tok.substr(pos + 1)) : 4;
      rts.emplace_back(ug, ns);
    }
  }
  if (rts.empty()) rts.emplace_back(true, 4);

  ParityOut par_golden{}, par_fp32{};
  double ring_diff = 0.0;
  bool parity_done = false;

  std::printf("{\"hw\":{\"name\":\"%s\",\"sm\":\"sm_%d%d\",\"sms\":%d,\"smem_optin_bytes\":%zu,\"l2_bytes\":%d},\"used_synthetic_val\":%s,",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount,
              prop.sharedMemPerBlockOptin, prop.l2CacheSize, used_synth ? "true" : "false");

  std::printf("\"runs\":[");
  for (size_t ri = 0; ri < rts.size(); ++ri) {
    const bool use_graphs = rts[ri].first;
    const int num_slots = rts[ri].second;
    GpuRuntimeConfig cfg{};
    cfg.precision = __PREC_ENUM__;
    cfg.max_batch = max_b;
    cfg.num_slots = num_slots;
    cfg.use_graphs = use_graphs;
    cfg.precapture = use_graphs;
    cfg.spin_wait = true;

    SpinorGpuEvaluator<spinor_turbo::ptx::__TAG__::Model> gpu(cfg);

    if (!parity_done) {
      std::vector<float> gl(size_t(n_verify) * na), gv(n_verify), gm(n_verify);
      std::vector<float> gp(size_t(n_verify) * std::max(1, np));
      gpu.EvalBatch(planes.data(), n_verify, gl.data(), gv.data(), gm.data(), np > 0 ? gp.data() : nullptr);
      par_golden = DiffOutputs(gl.data(), gv.data(), gm.data(), gp.data(),
                               ref_g_l.data(), ref_g_v.data(), ref_g_m.data(), ref_g_p.data(),
                               n_verify, na, np);
      par_fp32 = DiffOutputs(gl.data(), gv.data(), gm.data(), gp.data(),
                             ref_f32_l.data(), ref_f32_v.data(), ref_f32_m.data(), ref_f32_p.data(),
                             n_verify, na, np);
      // Also verify low-batch path (exercises Split-CTA when kSplitCta > 1!) AND 4-slot async bit-exactness!
      const int ns_chk = std::min(num_slots, 4);
      const int bs = std::max(1, std::min(16, n_verify / std::max(1, ns_chk)));
      const int n_lo = ns_chk * bs;
      std::vector<float> gl_lo(size_t(n_lo) * na), gv_lo(n_lo), gm_lo(n_lo);
      std::vector<float> gp_lo(size_t(n_lo) * std::max(1, np));
      const size_t pb = size_t(ir.game.C_in) * ir.game.N;
      for (int s = 0; s < ns_chk; ++s) {
        gpu.EvalBatch(planes.data() + size_t(s * bs) * pb, bs,
                      gl_lo.data() + size_t(s * bs) * na, gv_lo.data() + s * bs,
                      gm_lo.data() + s * bs, np > 0 ? (gp_lo.data() + size_t(s * bs) * np) : nullptr);
      }
      ParityOut par_lo = DiffOutputs(gl_lo.data(), gv_lo.data(), gm_lo.data(), gp_lo.data(),
                                     ref_g_l.data(), ref_g_v.data(), ref_g_m.data(), ref_g_p.data(),
                                     n_lo, na, np);
      par_golden.val_max = std::max(par_golden.val_max, par_lo.val_max);
      par_golden.val_mae = std::max(par_golden.val_mae, par_lo.val_mae);
      par_golden.prob_max = std::max(par_golden.prob_max, par_lo.prob_max);
      par_golden.top1_pct = std::min(par_golden.top1_pct, par_lo.top1_pct);
      for (int s = 0; s < ns_chk; ++s) {
        EvalBuffer buf = gpu.AcquireSlot(s);
        std::memcpy(buf.planes_u8, planes.data() + size_t(s * bs) * pb, size_t(bs) * pb);
        gpu.SubmitSlotAsync(s, bs);
      }
      for (int s = 0; s < ns_chk; ++s) {
        gpu.WaitSlot(s);
        EvalBuffer buf = gpu.AcquireSlot(s);
        for (int i = 0; i < bs; ++i) {
          const int idx = s * bs + i;
          ring_diff = std::max(ring_diff, std::fabs(double(buf.val[i]) - double(gv_lo[idx])));
          if (gpu.IsSlotFactorized(s) && buf.factor_f16 != nullptr) {
            const int fstride = gpu.Spec().FactorF16Stride();
            const uint16_t* fb = buf.factor_f16 + size_t(i) * fstride;
            for (int a = 0; a < na; ++a) {
              const float lg = EvalFactorizedMoveLogit(fb, ir.game.N, gpu.Spec().pol_rank, a / ir.game.N, a % ir.game.N);
              ring_diff = std::max(ring_diff, std::fabs(double(lg) - double(gl_lo[size_t(idx) * na + a])));
            }
          } else if (buf.logits != nullptr) {
            for (int a = 0; a < na; ++a) {
              ring_diff = std::max(ring_diff, std::fabs(double(buf.logits[i * na + a]) - double(gl_lo[size_t(idx) * na + a])));
            }
          }
        }
      }
      parity_done = true;
    }

    if (ri > 0) std::printf(",");
    std::printf("{\"use_graphs\":%s,\"num_slots\":%d,\"by_batch\":{",
                use_graphs ? "true" : "false", num_slots);
    const size_t pb = size_t(ir.game.C_in) * ir.game.N;
    for (size_t bi = 0; bi < batches.size(); ++bi) {
      const int B = batches[bi];
      for (int s = 0; s < num_slots; ++s) {
        EvalBuffer buf = gpu.AcquireSlot(s);
        std::memcpy(buf.planes_u8, planes.data(), size_t(B) * pb);
      }
      for (int i = 0; i < 12; ++i) { gpu.SubmitSlotAsync(0, B); gpu.WaitSlot(0); }
      const int iters = (B <= 32) ? bench_iters : std::max(40, bench_iters / 2);

      const auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; ++i) { gpu.SubmitSlotAsync(0, B); gpu.WaitSlot(0); }
      const auto t1 = std::chrono::steady_clock::now();
      const double graph_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

      gpu.CopyHostPlanesToSlotDevice(0, planes.data(), B);
      cudaEvent_t ev0{}, ev1{};
      SPINOR_GPU_CHECK(cudaEventCreate(&ev0));
      SPINOR_GPU_CHECK(cudaEventCreate(&ev1));
      for (int i = 0; i < 8; ++i) gpu.LaunchKernelOnlyOnSlot(0, B);
      gpu.SyncSlotStream(0);
      SPINOR_GPU_CHECK(cudaEventRecord(ev0, gpu.SlotStream(0)));
      for (int i = 0; i < iters; ++i) gpu.LaunchKernelOnlyOnSlot(0, B);
      SPINOR_GPU_CHECK(cudaEventRecord(ev1, gpu.SlotStream(0)));
      SPINOR_GPU_CHECK(cudaEventSynchronize(ev1));
      float kern_ms = 0.0f;
      SPINOR_GPU_CHECK(cudaEventElapsedTime(&kern_ms, ev0, ev1));
      SPINOR_GPU_CHECK(cudaEventDestroy(ev0));
      SPINOR_GPU_CHECK(cudaEventDestroy(ev1));
      const double kern_us = (double(kern_ms) * 1000.0) / iters;

      const int pipe_iters = std::max(32, iters);
      for (int s = 0; s < num_slots; ++s) gpu.SubmitSlotAsync(s, B);
      for (int s = 0; s < num_slots; ++s) gpu.WaitSlot(s);
      const auto p0 = std::chrono::steady_clock::now();
      for (int i = 0; i < pipe_iters; ++i) {
        const int s = i % num_slots;
        if (i >= num_slots) gpu.WaitSlot(s);
        gpu.SubmitSlotAsync(s, B);
      }
      for (int s = 0; s < num_slots; ++s) gpu.WaitSlot(s);
      const auto p1 = std::chrono::steady_clock::now();
      const double pipe_us = std::chrono::duration<double, std::micro>(p1 - p0).count() / pipe_iters;

      if (bi > 0) std::printf(",");
      std::printf("\"%d\":{\"us\":%.3f,\"bps\":%.1f,\"kern_us\":%.3f,\"kern_bps\":%.1f,\"pipe_us\":%.3f,\"pipe_bps\":%.1f}",
                  B, graph_us, (double(B) * 1e6) / graph_us,
                  kern_us, (double(B) * 1e6) / kern_us,
                  pipe_us, (double(B) * 1e6) / pipe_us);
    }
    std::printf("}}");
  }
  std::printf("],\"parity\":{\"val_max\":%.6f,\"val_mae\":%.6f,\"mar_max\":%.6f,\"promo_max\":%.6f,\"prob_max\":%.6f,\"logit_mae\":%.6f,\"logit_max\":%.6f,\"top1_pct\":%.3f,\"ring_diff\":%.3e,\"vs_fp32_val_mae\":%.6f,\"vs_fp32_val_max\":%.6f,\"vs_fp32_top1_pct\":%.3f}}\n",
              par_golden.val_max, par_golden.val_mae, par_golden.mar_max, par_golden.promo_max,
              par_golden.prob_max, par_golden.logit_mae, par_golden.logit_max, par_golden.top1_pct,
              ring_diff, par_fp32.val_mae, par_fp32.val_max, par_fp32.top1_pct);
  return 0;
}
"""
    return (
        tpl.replace("__HEADER__", header_filename)
        .replace("__TAG__", tag)
        .replace("__PREC_STR__", norm_prec)
        .replace("__PREC_ENUM__", prec_enum)
    )


def compute_gpu_roofline(
    roof_model: Dict[str, Any],
    norm_prec: str,
    tier: int,
    peak_bps: float,
    hw: Dict[str, Any],
    io_bytes_override: Optional[int] = None,
) -> Dict[str, Any]:
    flops = float(roof_model["flops_per_board"])
    io_bytes = float(io_bytes_override if io_bytes_override is not None else roof_model["io_bytes_per_board"])
    l2_bytes = float(
        roof_model["tier3_l2_bytes_fp16"] if norm_prec == "fp16" else roof_model["tier3_l2_bytes_8bit"]
    )
    if tier == 1:
        eff_mem_bytes = io_bytes
    elif tier == 2:
        eff_mem_bytes = io_bytes + float(roof_model["mlp_params"]) * 0.25  # up_s0 L2 scratch
    else:
        eff_mem_bytes = io_bytes + l2_bytes

    achieved_tflops = (peak_bps * flops) / 1e12
    achieved_hbm_gbs = (peak_bps * io_bytes) / 1e9
    achieved_l2_gbs = (peak_bps * eff_mem_bytes) / 1e9
    tc_peak = float(hw.get("tc_fp16_f32_tflops", 165.2))
    hbm_peak = float(hw.get("hbm_gbs", 1008.0))
    l2_peak = float(hw.get("l2_gbs", 3800.0))
    ai = flops / max(1.0, eff_mem_bytes)
    tc_pct = round(100.0 * achieved_tflops / max(1e-9, tc_peak), 3)
    hbm_pct = round(100.0 * achieved_hbm_gbs / max(1e-9, hbm_peak), 3)
    l2_pct = round(100.0 * achieved_l2_gbs / max(1e-9, l2_peak), 3)
    regime = "compute_tc" if tc_pct >= max(hbm_pct, l2_pct) else ("l2_bw" if l2_pct >= hbm_pct else "hbm_io")
    return {
        "flops_per_board": int(flops),
        "io_bytes_per_board": int(io_bytes),
        "effective_bytes_per_board": int(eff_mem_bytes),
        "arithmetic_intensity": round(ai, 2),
        "achieved_gflops": round(achieved_tflops * 1e3, 2),
        "achieved_tflops": round(achieved_tflops, 4),
        "tc_peak_pct": tc_pct,
        "achieved_hbm_gbs": round(achieved_hbm_gbs, 2),
        "hbm_peak_pct": hbm_pct,
        "achieved_l2_gbs": round(achieved_l2_gbs, 2),
        "l2_peak_pct": l2_pct,
        "peak_pct": max(tc_pct, hbm_pct),
        "bottleneck_regime": regime,
    }


def compute_hybrid_cutoff(
    cpu_us_by_b: Dict[int, float],
    gpu_us_by_b: Dict[int, float],
) -> int:
    """Return largest batch B where CPU latency is strictly lower than GPU Graph latency (0 if GPU always wins)."""
    if cpu_be is not None and hasattr(cpu_be, "recommend_hybrid_cutoff"):
        try:
            return int(cpu_be.recommend_hybrid_cutoff(cpu_us_by_b, gpu_us_by_b))
        except Exception:
            pass
    cutoff = 0
    for b in sorted(set(cpu_us_by_b.keys()) & set(gpu_us_by_b.keys())):
        if cpu_us_by_b[b] < gpu_us_by_b[b]:
            cutoff = max(cutoff, int(b))
    return cutoff


def compile_and_eval_gpu_candidate(
    ckpt_path: str,
    val_path: Optional[str],
    cand_cfg: Dict[str, Any],
    work_dir: Path,
    include_dirs: Sequence[Path],
    *,
    header_path: Optional[Path] = None,
    header_tag: Optional[str] = None,
    runtime_sweep: Sequence[Tuple[bool, int]] = ((True, 4),),
    batches: Sequence[int] = (1, 8, 16, 32, 64, 256),
    n_verify: int = 64,
    bench_iters: int = 150,
    max_val_mae: Optional[float] = None,
    min_top1: float = 98.0,
    allow_spills: bool = False,
    dry_run: bool = False,
    hw: Dict[str, Any] = DEFAULT_GPU_HW,
    ir_cache: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Codegen (or use hand-edited header) -> `nvcc -Xptxas -v` -> spill/SMEM gate ->
    optional GPU parity & multi-runtime benchmark. Returns one result record per runtime tuple.
    """
    ir = ir_cache if ir_cache is not None else ptx_cg.load_mgv3(ckpt_path)
    roof_model = ptx_cg.compute_model_roofline_stats(ir)

    norm_prec = normalize_gpu_precision(str(cand_cfg.get("precision", "fp16")))
    cg_prec = codegen_precision_token(norm_prec)
    val_mae_gate = (
        float(max_val_mae)
        if max_val_mae is not None
        else (5e-3 if norm_prec == "fp16" else 1e-2)
    )

    sig_src = json.dumps(
        {k: v for k, v in sorted(cand_cfg.items()) if k not in ("use_graphs", "num_slots", "b_leaf", "hybrid_cpu_cutoff")},
        sort_keys=True,
    )
    if header_path is not None:
        sig_src += "|" + str(header_path.resolve())
    cand_hash = hashlib.sha1(sig_src.encode("utf-8")).hexdigest()[:10]
    cand_dir = work_dir / f"cand_{cand_hash}"
    cand_dir.mkdir(parents=True, exist_ok=True)

    # 1. Codegen or hand-edited header inspection
    reject_reasons: List[str] = []
    if header_path is not None:
        hpath = header_path.resolve()
        hmeta = detect_header_metadata(hpath)
        tag = header_tag or hmeta["tag"]
        block_threads = hmeta["block_threads"]
        smem_bytes = {
            "fp16": hmeta["smem_fp16"], "w8a16": hmeta["smem_int8"],
            "fp8_e4m3": hmeta["smem_fp8"], "fp8_tc": hmeta["smem_fp8tc"],
        }[norm_prec]
        smem_bytes_split = smem_bytes
        tier = {
            "fp16": hmeta["tier_fp16"], "w8a16": hmeta["tier_int8"],
            "fp8_e4m3": hmeta["tier_fp8"], "fp8_tc": hmeta["tier_fp8tc"],
        }[norm_prec]
        extra_inc = [hpath.parent]
        header_include_name = hpath.name
    else:
        tag = f"at_{cand_hash}"
        hpath = cand_dir / f"{tag}_ptx.cuh"
        knobs = {
            "smem_tier": str(cand_cfg.get("smem_tier", "auto")),
            "warps_n": str(cand_cfg.get("warps_n", "auto")),
            "num_warps": str(cand_cfg.get("num_warps", "auto")),
            "hoist_a": str(cand_cfg.get("hoist_a", "auto")),
            "erel_smem": str(cand_cfg.get("erel_smem", "auto")),
            "ex2_mode": str(cand_cfg.get("ex2_mode", "pair")),
            "launch_bounds_min_blocks": str(cand_cfg.get("launch_bounds_min_blocks", "auto")),
            "split_cta": int(cand_cfg.get("split_cta", 1)),
            "fuse_epilogue": int(cand_cfg.get("fuse_epilogue", 0)),
            "chess_factorized": int(cand_cfg.get("chess_factorized", 0)),
        }
        try:
            meta = ptx_cg.generate_header(
                ckpt_path,
                tag,
                str(hpath),
                precisions=[cg_prec],
                knobs=knobs,
                meta_json=str(cand_dir / "meta.json"),
                quiet=True,
            )
        except Exception as exc:
            reason = "SMEM_OVERFLOW" if "SMEM_OVERFLOW" in str(exc) else f"CODEGEN_ERROR:{exc}"
            return [_make_rejected_gpu_record(cand_hash, cand_cfg, runtime_sweep[0], [reason], roof_model, hw, str(exc))]
        block_threads = int(meta["layout"]["block_threads"])
        smem_bytes = int(meta["layout"][cg_prec]["smem_bytes"])
        smem_bytes_split = int(meta["layout"][cg_prec].get("smem_bytes_split", smem_bytes))
        tier = int(meta["layout"][cg_prec]["tier"])
        extra_inc = [cand_dir]
        header_include_name = hpath.name

    # 2. Emit & compile runner via nvcc -Xptxas -v (100% CPU-only!)
    runner_cu = cand_dir / "autotune_runner.cu"
    runner_bin = cand_dir / "autotune_runner"
    runner_cu.write_text(generate_runner_cu(header_include_name, tag, norm_prec), encoding="utf-8")

    nvcc_bin = shutil.which("nvcc")
    if not nvcc_bin:
        return [_make_rejected_gpu_record(cand_hash, cand_cfg, runtime_sweep[0], ["NVCC_NOT_FOUND"], roof_model, hw, "nvcc not found in PATH")]

    arch = str(hw.get("arch", "sm_89"))
    cmd = [
        nvcc_bin,
        "-O3",
        "-std=c++20",
        f"-arch={arch}",
        "--use_fast_math",
        "-Xptxas",
        "-v",
        "-Xcompiler",
        "-Wall,-Wextra",
    ]
    for inc in list(extra_inc) + list(include_dirs):
        cmd.extend(["-I", str(inc)])
    cmd.extend([str(runner_cu), "-o", str(runner_bin)])

    t_c0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    compile_wall_ms = round((time.perf_counter() - t_c0) * 1000.0, 1)

    ptxas_list = parse_ptxas_output(proc.stderr + "\n" + proc.stdout)
    target_kern_name = {
        "fp16": "k_spinor_fwd_FP16",
        "w8a16": "k_spinor_fwd_INT8",
        "fp8_e4m3": "k_spinor_fwd_FP8",
        "fp8_tc": "k_spinor_fwd_FP8TC",
    }[norm_prec]
    kinfo = next((k for k in ptxas_list if k["kernel"] == target_kern_name), ptxas_list[0] if ptxas_list else None)
    kinfo_sp = next((k for k in ptxas_list if k["kernel"].startswith(target_kern_name + "_split")), None)

    if proc.returncode != 0:
        err_tail = "\n".join((proc.stderr or proc.stdout).splitlines()[:20])
        return [_make_rejected_gpu_record(cand_hash, cand_cfg, runtime_sweep[0], ["COMPILE_ERROR"], roof_model, hw, err_tail)]

    # Check resource usage across BOTH single-CTA and split-CTA kernels (zero spills allowed in either!)
    all_k = [k for k in (kinfo, kinfo_sp) if k is not None]
    regs = max((int(k["registers"]) for k in all_k), default=0)
    regs_split = int(kinfo_sp["registers"]) if kinfo_sp else 0
    stack_b = max((int(k["stack_frame_bytes"]) for k in all_k), default=0)
    spill_st = max((int(k["spill_stores_bytes"]) for k in all_k), default=0)
    spill_ld = max((int(k["spill_loads_bytes"]) for k in all_k), default=0)
    barriers = max((int(k["barriers"]) for k in all_k), default=0)
    cmem0 = max((int(k["cmem0_bytes"]) for k in all_k), default=0)
    ptxas_ms = sum(float(k["compile_time_ms"]) for k in all_k)

    max_smem = max(smem_bytes, smem_bytes_split)
    occ = compute_theoretical_occupancy(regs, block_threads, max_smem, hw)
    sass = audit_sass_binary(runner_bin)

    if max_smem > int(hw.get("smem_optin_bytes", 101376)):
        reject_reasons.append(f"SMEM_OVERFLOW({max_smem}B)")
    if not allow_spills and (stack_b > 0 or spill_st > 0 or spill_ld > 0):
        reject_reasons.append(f"REGISTER_SPILL(stack={stack_b}B,st={spill_st}B,ld={spill_ld}B)")

    build_info = {
        "compile_ok": True,
        "compile_wall_ms": compile_wall_ms,
        "ptxas_compile_ms": round(ptxas_ms, 2),
        "arch": arch,
        "header": str(hpath.name),
        "tag": tag,
        "block_threads": block_threads,
        "tier": tier,
        "smem_bytes": smem_bytes,
        "smem_bytes_split": smem_bytes_split,
        "registers": regs,
        "registers_split": regs_split,
        "barriers": barriers,
        "cmem0_bytes": cmem0,
        "stack_frame_bytes": stack_b,
        "spill_stores_bytes": spill_st,
        "spill_loads_bytes": spill_ld,
        "occupancy": occ,
        "sass": sass,
    }

    is_fact = bool(int(cand_cfg.get("chess_factorized", 0))) and (ir["game"]["policy_mode"] == 2)
    io_bytes_eff = (
        ir["game"]["C_in"] * ir["game"]["N"]
        + ir["game"]["N"] * (2 * ir["game"]["pol_rank"] + 2) * 2
        + (2 + ir["game"]["n_promo"]) * 4
        if is_fact
        else int(roof_model["io_bytes_per_board"])
    )
    if dry_run or reject_reasons:
        out_records: List[Dict[str, Any]] = []
        for ug, ns in runtime_sweep:
            rcfg = dict(cand_cfg)
            rcfg.update({
                "precision": norm_prec,
                "smem_tier_resolved": tier,
                "use_graphs": ug,
                "num_slots": ns,
            })
            passed = len(reject_reasons) == 0
            out_records.append({
                "backend": "gpu",
                "id": f"gpu_{norm_prec}_t{tier}_{cand_hash}_g{int(ug)}_s{ns}",
                "config": rcfg,
                "passed": passed,
                "dry_run": dry_run,
                "reject_reasons": list(reject_reasons),
                "build": build_info,
                "parity": None,
                "bench": None,
                "roofline": compute_gpu_roofline(roof_model, norm_prec, tier, 0.0, hw, io_bytes_eff),
            })
        return out_records

    # 4. Execute GPU parity + benchmark sweep across runtime tuples (ONLY when not dry_run!)
    rt_arg = ",".join(f"{1 if ug else 0}:{ns}" for ug, ns in runtime_sweep)
    b_arg = ",".join(str(b) for b in batches)
    run_cmd = [
        str(runner_bin),
        "--ckpt", str(ckpt_path),
        "--batches", b_arg,
        "--rt", rt_arg,
        "--n-verify", str(n_verify),
        "--bench-iters", str(bench_iters),
    ]
    if val_path:
        run_cmd.extend(["--val", str(val_path)])
    rproc = subprocess.run(run_cmd, capture_output=True, text=True, check=False)
    if rproc.returncode != 0:
        err = (rproc.stderr or rproc.stdout).strip()
        return [_make_rejected_gpu_record(cand_hash, cand_cfg, runtime_sweep[0], ["GPU_RUNTIME_ERROR"], roof_model, hw, err, build_info)]

    payload = json.loads(rproc.stdout.strip().splitlines()[-1])
    par = payload["parity"]
    hw_live = dict(hw)
    hw_live.update(payload.get("hw", {}))

    par_rejects = list(reject_reasons)
    if float(par["val_mae"]) > val_mae_gate:
        par_rejects.append(f"PARITY_VAL_MAE({par['val_mae']:.5f}>{val_mae_gate:.5f})")
    if float(par["top1_pct"]) < min_top1:
        par_rejects.append(f"PARITY_TOP1({par['top1_pct']:.2f}%<{min_top1:.2f}%)")
    if float(par["ring_diff"]) > 1e-6:
        par_rejects.append(f"RING_BUFFER_MISMATCH({par['ring_diff']:.3e})")

    out_records = []
    for run in payload["runs"]:
        ug = bool(run["use_graphs"])
        ns = int(run["num_slots"])
        by_b = run["by_batch"]
        peak_pipe_bps = max(float(v["pipe_bps"]) for v in by_b.values()) if by_b else 0.0
        peak_kern_bps = max(float(v["kern_bps"]) for v in by_b.values()) if by_b else 0.0
        b1_us = float(by_b["1"]["us"]) if "1" in by_b else 0.0
        b16_us = float(by_b["16"]["us"]) if "16" in by_b else 0.0
        b32_us = float(by_b["32"]["us"]) if "32" in by_b else 0.0
        # Optimal MCTS b_leaf heuristic: largest B <= 64 whose graph latency is within 1.15x of B=1 latency!
        best_b_leaf = 16
        for bc in (64, 32, 16, 8):
            if str(bc) in by_b and b1_us > 0.0 and float(by_b[str(bc)]["us"]) <= 1.20 * b1_us:
                best_b_leaf = bc
                break

        rcfg = dict(cand_cfg)
        rcfg.update({
            "precision": norm_prec,
            "smem_tier_resolved": tier,
            "use_graphs": ug,
            "num_slots": ns,
            "recommended_b_leaf": best_b_leaf,
        })
        out_records.append({
            "backend": "gpu",
            "id": f"gpu_{norm_prec}_t{tier}_{cand_hash}_g{int(ug)}_s{ns}",
            "config": rcfg,
            "passed": len(par_rejects) == 0,
            "dry_run": False,
            "reject_reasons": list(par_rejects),
            "build": build_info,
            "parity": par,
            "bench": {
                "used_synthetic_val": bool(payload.get("used_synthetic_val", False)),
                "by_batch": by_b,
                "peak_bps": round(peak_pipe_bps, 1),
                "peak_kern_bps": round(peak_kern_bps, 1),
                "b1_us": round(b1_us, 3),
                "b16_us": round(b16_us, 3),
                "b32_us": round(b32_us, 3),
                "recommended_b_leaf": best_b_leaf,
            },
            "roofline": compute_gpu_roofline(roof_model, norm_prec, tier, peak_pipe_bps, hw_live, io_bytes_eff),
        })
    return out_records


def _make_rejected_gpu_record(
    cand_hash: str,
    cand_cfg: Dict[str, Any],
    rt: Tuple[bool, int],
    reasons: List[str],
    roof_model: Dict[str, Any],
    hw: Dict[str, Any],
    detail: str = "",
    build_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "backend": "gpu",
        "id": f"gpu_rej_{cand_hash}",
        "config": dict(cand_cfg),
        "passed": False,
        "dry_run": False,
        "reject_reasons": reasons,
        "error_detail": detail,
        "build": build_info or {"compile_ok": False},
        "parity": None,
        "bench": None,
        "roofline": compute_gpu_roofline(roof_model, "fp16", 3, 0.0, hw),
    }


def score_gpu_candidate(rec: Dict[str, Any], objective: str) -> float:
    """Higher score is better."""
    if not rec.get("passed"):
        return -1e18
    if rec.get("dry_run") or not rec.get("bench"):
        # Rank compile-verified dry-run candidates by occupancy -> lower tier -> lower regs!
        b = rec["build"]
        occ = float(b["occupancy"]["occupancy_pct"])
        tier_bonus = (4 - int(b.get("tier", 3))) * 100.0
        reg_bonus = max(0.0, 256.0 - float(b.get("registers", 256))) * 0.25
        prec_bonus = {"fp8_e4m3": 15.0, "w8a16": 10.0, "fp16": 5.0}.get(rec["config"].get("precision", "fp16"), 0.0)
        return occ * 10.0 + tier_bonus + reg_bonus + prec_bonus
    bn = rec["bench"]
    peak = float(bn.get("peak_bps", 0.0))
    b16 = max(1.0, float(bn.get("b16_us", 1e6)))
    b32 = max(1.0, float(bn.get("b32_us", 1e6)))
    if objective == "throughput":
        return peak
    if objective == "b16_latency":
        return 1e9 / b16
    if objective == "b32_latency":
        return 1e9 / b32
    # Balanced MCTS score: favors both peak throughput and low B=16..32 latency
    return peak * 0.65 + (32e6 / b32) * 0.35


def build_gpu_search_grid(
    ir: Dict[str, Any],
    precisions: Sequence[str],
    smem_tiers: Sequence[str],
    warps_n_list: Sequence[str],
    hoist_a_list: Sequence[str],
    erel_smem_list: Sequence[str],
    ex2_modes: Sequence[str],
    split_cta_list: Sequence[int] = (1, 2, 4),
    fuse_epilogue_list: Sequence[int] = (0, 1),
    chess_factorized_list: Sequence[int] = (0, 1),
    exhaustive: bool = False,
) -> List[Dict[str, Any]]:
    """Build deduplicated GPU codegen candidate configurations including all 4 post-compile fusions."""
    grid: List[Dict[str, Any]] = []
    seen = set()
    is_chess = (ir["game"]["policy_mode"] == 2)
    cf_eff = list(chess_factorized_list) if is_chess else [0]
    default_cf = 1 if (is_chess and 1 in cf_eff) else 0
    default_fe = 1 if (1 in fuse_epilogue_list) else 0

    def try_add(cfg: Dict[str, Any]) -> None:
        key = json.dumps(cfg, sort_keys=True)
        if key in seen:
            return
        seen.add(key)
        grid.append(cfg)

    if exhaustive:
        for p, t, wn, ha, es, ex2, sc, fe, cf in itertools.product(
            precisions, smem_tiers, warps_n_list, hoist_a_list, erel_smem_list,
            ex2_modes, split_cta_list, fuse_epilogue_list, cf_eff
        ):
            try_add({
                "precision": normalize_gpu_precision(p),
                "smem_tier": t,
                "warps_n": wn,
                "hoist_a": ha,
                "erel_smem": es,
                "ex2_mode": ex2,
                "launch_bounds_min_blocks": "auto",
                "split_cta": int(sc),
                "fuse_epilogue": int(fe),
                "chess_factorized": int(cf),
            })
        return grid

    # Guided high-signal default grid covering all 4 post-compile fusions
    for p in precisions:
        np = normalize_gpu_precision(p)
        base = {
            "precision": np, "smem_tier": "auto", "warps_n": "auto",
            "hoist_a": "1", "erel_smem": "auto", "ex2_mode": "pair",
            "launch_bounds_min_blocks": "auto",
            "split_cta": 1, "fuse_epilogue": default_fe, "chess_factorized": default_cf,
        }
        try_add(base)
        # Ablate fuse_epilogue=0 vs 1 & chess_factorized=0 vs 1
        for fe in fuse_epilogue_list:
            c = dict(base); c["fuse_epilogue"] = int(fe); try_add(c)
        for cf in cf_eff:
            c = dict(base); c["chess_factorized"] = int(cf); try_add(c)
        # Fusion #2 Split-CTA sweep (S=2, 4) with epilogue fusion & factorized chess
        for sc in split_cta_list:
            if int(sc) != 1:
                c = dict(base); c["split_cta"] = int(sc); try_add(c)
        # Explicit SMEM tier overrides
        for t in smem_tiers:
            if t != "auto":
                c = dict(base); c["smem_tier"] = t; try_add(c)
        # Register-pressure probe (hoist_a=0) for wide-D models (D >= 72)
        if ir["warm"]["D"] >= 72 and "0" in hoist_a_list:
            c = dict(base); c["hoist_a"] = "0"; try_add(c)
        # Split-D warp mapping probe
        for wn in warps_n_list:
            if wn != "auto":
                c = dict(base); c["warps_n"] = wn; try_add(c)
        if "scalar" in ex2_modes:
            c = dict(base); c["ex2_mode"] = "scalar"; try_add(c)
    return grid


def run_mode_autotune(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    ckpt = str(Path(args.ckpt).resolve())
    val_path = str(Path(args.val).resolve()) if args.val else None
    include_dirs = discover_include_dirs(args.include_dir)
    backend = "cpu" if args.cpu_only else args.backend
    batches = [int(x) for x in args.batches.split(",") if x.strip()]

    ir = ptx_cg.load_mgv3(ckpt)
    roof_model = ptx_cg.compute_model_roofline_stats(ir)

    hw_gpu = resolve_gpu_hw_profile(args.gpu_arch, args.gpu_tc_tflops, args.gpu_hbm_gbs)

    work_dir_obj = None
    if args.work_dir:
        work_dir = Path(args.work_dir).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        work_dir_obj = tempfile.TemporaryDirectory(prefix="spinor_autotune_")
        work_dir = Path(work_dir_obj.name)

    gpu_passed: List[Dict[str, Any]] = []
    gpu_rejected: List[Dict[str, Any]] = []
    cpu_result: Optional[Dict[str, Any]] = None

    try:
        # 1. GPU Autotune Sweep
        if backend in ("gpu", "both"):
            precs = [x.strip() for x in args.precisions.split(",") if x.strip()]
            tiers = [x.strip() for x in args.smem_tiers.split(",") if x.strip()]
            wns = [x.strip() for x in args.warps_n_list.split(",") if x.strip()]
            has = [x.strip() for x in args.hoist_a_list.split(",") if x.strip()]
            esl = [x.strip() for x in args.erel_smem_list.split(",") if x.strip()]
            ex2s = [x.strip() for x in args.ex2_modes.split(",") if x.strip()]
            scs = [int(x.strip()) for x in args.split_cta_list.split(",") if x.strip()]
            fes = [int(x.strip()) for x in args.fuse_epilogue_list.split(",") if x.strip()]
            cfs = [int(x.strip()) for x in args.chess_factorized_list.split(",") if x.strip()]

            ugs = [x.strip().lower() in ("1", "true", "yes") for x in args.use_graphs_list.split(",") if x.strip()]
            nss = [int(x.strip()) for x in args.num_slots_list.split(",") if x.strip()]
            rt_sweep = list(itertools.product(ugs, nss))
            if args.dry_run:
                rt_sweep = rt_sweep[:1]

            grid = build_gpu_search_grid(
                ir, precs, tiers, wns, has, esl, ex2s,
                split_cta_list=scs, fuse_epilogue_list=fes, chess_factorized_list=cfs,
                exhaustive=args.exhaustive,
            )
            if args.max_candidates > 0:
                grid = grid[: args.max_candidates]

            _log(
                f"[spinor_autotune] Mode 1 GPU sweep: {len(grid)} codegen configs x {len(rt_sweep)} runtime tuples "
                f"(dry_run={args.dry_run}, arch={hw_gpu['arch']})",
                args.json,
            )

            for idx, cfg in enumerate(grid):
                recs = compile_and_eval_gpu_candidate(
                    ckpt,
                    val_path,
                    cfg,
                    work_dir,
                    include_dirs,
                    runtime_sweep=rt_sweep,
                    batches=batches,
                    n_verify=args.n_verify,
                    bench_iters=args.bench_iters,
                    max_val_mae=args.max_val_mae,
                    min_top1=args.min_top1,
                    allow_spills=args.allow_spills,
                    dry_run=args.dry_run,
                    hw=hw_gpu,
                    ir_cache=ir,
                )
                for r in recs:
                    if r["passed"]:
                        gpu_passed.append(r)
                    else:
                        gpu_rejected.append(r)
                st = "PASS" if any(r["passed"] for r in recs) else f"REJECT({','.join(recs[0]['reject_reasons'])})"
                b0 = recs[0]["build"]
                _log(
                    f"  [{idx+1:2d}/{len(grid)}] {cfg['precision']:8s} t={cfg['smem_tier']:4s} wn={cfg['warps_n']:4s} "
                    f"sp={cfg.get('split_cta',1)} ep={cfg.get('fuse_epilogue',0)} cf={cfg.get('chess_factorized',0)} "
                    f"-> regs={b0.get('registers','-')} smem={b0.get('smem_bytes','-')}B "
                    f"occ={b0.get('occupancy',{}).get('occupancy_pct','-')}% | {st}",
                    args.json,
                )

            gpu_passed.sort(key=lambda r: score_gpu_candidate(r, args.objective), reverse=True)

        # 2. CPU AVX2 + VNNI Autotune Sweep (via sibling autotune_cpu_backend.py)
        if backend in ("cpu", "both"):
            if cpu_be is None:
                _log("[spinor_autotune] WARNING: autotune_cpu_backend.py not found; skipping CPU sweep.", args.json)
            else:
                cpu_precs = [x.strip() for x in args.cpu_precisions.split(",") if x.strip()] if args.cpu_precisions else None
                cpu_threads = [int(x.strip()) for x in args.cpu_threads.split(",") if x.strip()] if args.cpu_threads else None
                cpu_batches = [int(x.strip()) for x in args.cpu_batches.split(",") if x.strip()] if args.cpu_batches else None
                _log("[spinor_autotune] Mode 1 CPU AVX2+VNNI sweep...", args.json)
                cpu_result = cpu_be.run_cpu_autotune(
                    ckpt,
                    val_data=val_path,
                    precisions=cpu_precs,
                    threads=cpu_threads,
                    batches=cpu_batches,
                    include_dir=str(include_dirs[0]) if include_dirs else None,
                    work_dir=str(work_dir / "cpu_work"),
                    n_verify=min(args.n_verify, 32),
                    bench_sec=args.cpu_bench_sec,
                    objective=args.objective if args.objective in ("throughput", "latency") else "throughput",
                    gates={
                        "max_val_mae": args.max_val_mae if args.max_val_mae is not None else 1e-2,
                        "min_top1_pct": args.min_top1,
                    },
                )

        best_gpu = gpu_passed[0] if gpu_passed else None
        best_cpu = None
        if isinstance(cpu_result, dict):
            best_cpu = cpu_result.get("best_config") or cpu_result.get("best")

        # Compute hybrid CPU/GPU batch cutoff when both sides have measured latencies
        hybrid_cutoff = 0
        if best_gpu and best_gpu.get("bench") and isinstance(cpu_result, dict):
            gpu_us_map = {int(k): float(v["us"]) for k, v in best_gpu["bench"]["by_batch"].items()}
            cpu_us_map: Dict[int, float] = {}
            if best_cpu and isinstance(best_cpu.get("by_batch"), dict):
                cpu_us_map = {int(k): float(v["us"]) for k, v in best_cpu["by_batch"].items()}
            elif isinstance(cpu_result.get("best_latency_b1"), dict):
                b1c = cpu_result["best_latency_b1"]
                if "us_per_batch" in b1c:
                    cpu_us_map[1] = float(b1c["us_per_batch"])
            if cpu_us_map and gpu_us_map:
                hybrid_cutoff = compute_hybrid_cutoff(cpu_us_map, gpu_us_map)
        elif isinstance(cpu_result, dict) and "hybrid_cpu_cutoff_hint" in cpu_result:
            hybrid_cutoff = int(cpu_result["hybrid_cpu_cutoff_hint"] or 0)

        report: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "mode": "autotune",
            "backend": backend,
            "dry_run": bool(args.dry_run),
            "objective": args.objective,
            "ckpt_basename": os.path.basename(ckpt),
            "geometry": ir["game"],
            "topology": {
                "H": ir["warm"]["H"], "D": ir["warm"]["D"], "d_hid": ir["warm"]["d_hid"],
                "K": ir["warm"]["K"], "Km": ir["warm"]["Km"], "k_halves": ir["warm"]["k_halves"],
                "use_vcycle": bool(ir["warm"]["use_vcycle"]), "n_frozen": len(ir["frozen"]),
            },
            "roofline_model": roof_model,
            "hardware": {
                "gpu": hw_gpu,
                "cpu": cpu_be.detect_cpu_info() if (cpu_be is not None and hasattr(cpu_be, "detect_cpu_info")) else None,
            },
            "best_gpu": best_gpu,
            "best_cpu": best_cpu,
            "hybrid_cpu_cutoff": hybrid_cutoff,
            "gpu_candidates": gpu_passed,
            "gpu_rejected": gpu_rejected,
            "cpu_autotune": cpu_result,
        }

        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            _log(f"[spinor_autotune] Wrote best config report -> {out_p}", args.json)

        has_winner = (best_gpu is not None) or (best_cpu is not None)
        return report, (0 if has_winner else 2)
    finally:
        if work_dir_obj is not None:
            work_dir_obj.cleanup()


def run_mode_eval_candidate(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    """Mode 2: Single deterministic JSON-in/JSON-out candidate verification for agentic tuning."""
    if not args.candidate:
        raise ValueError("--candidate is required in --mode eval-candidate")
    ckpt = str(Path(args.ckpt).resolve())
    val_path = str(Path(args.val).resolve()) if args.val else None
    include_dirs = discover_include_dirs(args.include_dir)
    batches = [int(x) for x in args.batches.split(",") if x.strip()]

    cand_raw = args.candidate.strip()
    cand_path = Path(cand_raw)
    is_header_cuh = cand_path.suffix == ".cuh" and cand_path.is_file()
    is_header_h = cand_path.suffix in (".h", ".hpp") and cand_path.is_file()

    cand_cfg: Dict[str, Any] = {}
    if is_header_cuh:
        hmeta = detect_header_metadata(cand_path)
        default_prec = (
            "fp16" if hmeta["has_fp16"] else (
                "w8a16" if hmeta["has_int8"] else (
                    "fp8_tc" if hmeta["has_fp8tc"] else "fp8_e4m3"
                )
            )
        )
        cand_cfg = {
            "backend": "gpu",
            "precision": args.precision or default_prec,
            "use_graphs": True,
            "num_slots": 4,
            "header": cand_path.name,
        }
    elif is_header_h:
        cand_cfg = {
            "backend": "cpu",
            "precision": args.precision or "fp32_fma",
            "header": cand_path.name,
        }
    elif cand_raw.startswith("{"):
        cand_cfg = json.loads(cand_raw)
    elif cand_path.is_file():
        cand_cfg = json.loads(cand_path.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError(f"Candidate file not found and not inline JSON: {cand_raw}")

    if args.precision:
        cand_cfg["precision"] = args.precision
    backend = "cpu" if (args.cpu_only or cand_cfg.get("backend") == "cpu" or is_header_h) else "gpu"

    work_dir_obj = None
    if args.work_dir:
        work_dir = Path(args.work_dir).resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
    else:
        work_dir_obj = tempfile.TemporaryDirectory(prefix="spinor_eval_cand_")
        work_dir = Path(work_dir_obj.name)

    try:
        if backend == "cpu":
            if cpu_be is None:
                raise RuntimeError("autotune_cpu_backend.py not found in tools/")
            res = cpu_be.eval_cpu_candidate(
                ckpt,
                cand_cfg,
                val_data=val_path,
                header_path=str(cand_path.resolve()) if is_header_h else cand_cfg.get("header_path"),
                include_dir=str(include_dirs[0]) if include_dirs else None,
                work_dir=str(work_dir),
                n_verify=min(args.n_verify, 32),
                bench_sec=args.cpu_bench_sec,
                gates={
                    "max_val_mae": args.max_val_mae if args.max_val_mae is not None else 1e-2,
                    "min_top1_pct": args.min_top1,
                },
            )
            passed = bool(res.get("passed", res.get("pass", False)))
            out = {
                "schema_version": SCHEMA_VERSION,
                "mode": "eval-candidate",
                "backend": "cpu",
                "ckpt_basename": os.path.basename(ckpt),
                "passed": passed,
                "result": res,
            }
            return out, (0 if passed else 2)

        hw_gpu = dict(DEFAULT_GPU_HW)
        hw_gpu["arch"] = args.gpu_arch
        hw_gpu["tc_fp16_f32_tflops"] = args.gpu_tc_tflops
        hw_gpu["hbm_gbs"] = args.gpu_hbm_gbs

        ug = bool(cand_cfg.get("use_graphs", True))
        ns = int(cand_cfg.get("num_slots", 4))
        recs = compile_and_eval_gpu_candidate(
            ckpt,
            val_path,
            cand_cfg,
            work_dir,
            include_dirs,
            header_path=cand_path if is_header_cuh else None,
            header_tag=args.tag or None,
            runtime_sweep=[(ug, ns)],
            batches=batches,
            n_verify=args.n_verify,
            bench_iters=args.bench_iters,
            max_val_mae=args.max_val_mae,
            min_top1=args.min_top1,
            allow_spills=args.allow_spills,
            dry_run=args.dry_run,
            hw=hw_gpu,
        )
        rec = recs[0]
        out = {
            "schema_version": SCHEMA_VERSION,
            "mode": "eval-candidate",
            "backend": "gpu",
            "dry_run": bool(args.dry_run),
            "ckpt_basename": os.path.basename(ckpt),
            "passed": bool(rec["passed"]),
            "result": rec,
        }
        return out, (0 if rec["passed"] else 2)
    finally:
        if work_dir_obj is not None:
            work_dir_obj.cleanup()


def run_mode_agentic_v2(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    """Unified v1 (.mgv3/.mgv4) + v2 (.ctrl1) 6-step agentic optimizer CLI:
       inspect -> plan -> propose -> verify -> bench -> commit."""
    if v2_plan is None:
        raise RuntimeError("spinor_v2_planner.py not found in tools/")
    ckpt = str(Path(args.ckpt).resolve())
    include_dirs = discover_include_dirs(args.include_dir)
    inc_root = include_dirs[0] if include_dirs else (SCRIPT_DIR.parent / "include")
    if inc_root.name == "spinorflow":
        inc_root = inc_root.parent

    if args.mode == "inspect":
        info = v2_plan.inspect_checkpoint(ckpt)
        return {"schema_version": v2_plan.SCHEMA_V2, "mode": "inspect", "model": info}, 0

    if args.mode == "plan":
        info = v2_plan.inspect_checkpoint(ckpt)
        plan = v2_plan.plan_execution_regime(info, gpu_arch=args.gpu_arch)
        return {"schema_version": v2_plan.SCHEMA_V2, "mode": "plan", "model": info, "plan": plan}, 0

    if args.mode == "propose":
        info = v2_plan.inspect_checkpoint(ckpt)
        plan = v2_plan.plan_execution_regime(info, gpu_arch=args.gpu_arch)
        be = "cpu" if args.cpu_only else args.backend
        cands = v2_plan.propose_candidates(
            info, plan, backend=be,
            max_candidates=(args.max_candidates if args.max_candidates > 0 else 4),
        )
        out = {
            "schema_version": v2_plan.SCHEMA_V2,
            "mode": "propose",
            "model": info,
            "plan": plan,
            "candidates": cands,
        }
        if args.out:
            op = Path(args.out)
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        return out, 0

    if args.mode in ("verify", "bench"):
        work_dir_obj = None
        if args.work_dir:
            work_dir = Path(args.work_dir).resolve()
            work_dir.mkdir(parents=True, exist_ok=True)
        else:
            work_dir_obj = tempfile.TemporaryDirectory(prefix=f"spinor_{args.mode}_")
            work_dir = Path(work_dir_obj.name)
        try:
            batches = [int(x) for x in args.batches.split(",") if x.strip()]
            iters = max(1, int(args.bench_iters)) if args.mode == "bench" else 2
            res, rc = v2_plan.verify_candidate(
                ckpt_path=ckpt,
                candidate_raw=args.candidate,
                include_dir=inc_root,
                work_dir=work_dir,
                gpu_arch=args.gpu_arch,
                n_verify=args.n_verify,
                max_val_mae=(args.max_val_mae if args.max_val_mae is not None else 1e-3),
                min_top1=args.min_top1,
                bench_batches=batches[:4] if batches else [1, 4],
                bench_iters=iters,
                cpu_only=bool(args.cpu_only or args.backend == "cpu"),
            )
            res["mode"] = args.mode
            if args.out:
                op = Path(args.out)
                op.parent.mkdir(parents=True, exist_ok=True)
                op.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
            return res, rc
        finally:
            if work_dir_obj is not None:
                work_dir_obj.cleanup()

    if args.mode == "commit":
        res, rc = v2_plan.commit_schedule(
            ckpt_path=ckpt,
            verify_report_path=args.verify_report or None,
            candidate_raw=args.candidate,
            out_path=args.out,
            gpu_arch=args.gpu_arch,
        )
        return res, rc

    raise ValueError(f"Unknown agentic mode: {args.mode}")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="SpinorFlow v2 Unified Autotuner & 6-Step Agentic Kernel Optimizer CLI"
    )
    ap.add_argument(
        "--mode",
        required=True,
        choices=["autotune", "eval-candidate", "inspect", "plan", "propose", "verify", "bench", "commit"],
    )
    ap.add_argument("--ckpt", required=True, help="Path to .ctrl1 (v2) or .mgv3/.mgv4 (v1) checkpoint")
    ap.add_argument("--verify-report", default="", help="Verified JSON report path for `--mode commit`")
    ap.add_argument("--val", default="", help="Optional .mgd validation file (synthetic planes used if omitted)")
    ap.add_argument("--out", default="", help="Output path for best_config.json (Mode 1)")
    ap.add_argument("--candidate", default="", help="JSON config path, inline JSON, or hand-edited .cuh/.h path (Mode 2)")
    ap.add_argument("--tag", default="", help="Optional C++ namespace tag for hand-edited .cuh (Mode 2)")
    ap.add_argument("--precision", default="", help="Precision override for Mode 2 (fp16|w8a16|fp8_e4m3|fp32_fma|vnni_w8a24|vnni_w8a8)")
    ap.add_argument("--backend", default="gpu", choices=["gpu", "cpu", "both"], help="Target backend(s) for Mode 1")
    ap.add_argument("--cpu-only", action="store_true", help="Restrict strictly to CPU AVX2+VNNI backend (0 GPU usage)")
    ap.add_argument("--dry-run", action="store_true", help="Compile + ptxas spill/SMEM/occupancy audit only (0 GPU execution)")
    ap.add_argument("--include-dir", default="", help="Optional extra C++/CUDA include directory")
    ap.add_argument("--work-dir", default="", help="Optional persistent scratch work directory")
    ap.add_argument("--json", action="store_true", help="Emit strict machine-readable JSON to stdout")

    # Mode 1 GPU search grid knobs (including all 4 post-compile fusions!)
    ap.add_argument("--precisions", default="fp16,w8a16,fp8_e4m3,fp8_tc", help="Comma list of GPU precisions")
    ap.add_argument("--smem-tiers", default="auto,2,3", help="Comma list of SMEM tiers (auto,1,2,3)")
    ap.add_argument("--warps-n-list", default="auto,1,2", help="Comma list of split-D warp factors")
    ap.add_argument("--hoist-a-list", default="1,0", help="Comma list of hoist_a settings")
    ap.add_argument("--erel-smem-list", default="auto", help="Comma list of erel_smem settings")
    ap.add_argument("--ex2-modes", default="pair", help="Comma list of ex2 modes (pair,scalar)")
    ap.add_argument("--split-cta-list", default="1,2,4", help="Fusion #2: Comma list of Split-CTA factors (1,2,4)")
    ap.add_argument("--fuse-epilogue-list", default="0,1", help="Fusion #3: Comma list of fuse_epilogue flags (0,1)")
    ap.add_argument("--chess-factorized-list", default="0,1", help="Fusion #4: Comma list of chess_factorized flags (0,1)")
    ap.add_argument("--use-graphs-list", default="true,false", help="Comma list of CUDA Graph booleans")
    ap.add_argument("--num-slots-list", default="2,4", help="Comma list of pinned ring-buffer slot counts")
    ap.add_argument("--batches", default="1,8,16,32,64,256", help="Comma list of benchmark batch sizes")
    ap.add_argument("--objective", default="balanced", choices=["balanced", "throughput", "b16_latency", "b32_latency"])
    ap.add_argument("--exhaustive", action="store_true", help="Sweep full Cartesian product instead of guided grid")
    ap.add_argument("--max-candidates", type=int, default=0, help="Optional max GPU codegen candidates (0=unlimited)")

    # CPU sweep knobs (forwarded to autotune_cpu_backend.py)
    ap.add_argument("--cpu-precisions", default="", help="Optional comma list of CPU precisions")
    ap.add_argument("--cpu-threads", default="", help="Optional comma list of CPU thread counts")
    ap.add_argument("--cpu-batches", default="", help="Optional comma list of CPU batch sizes")
    ap.add_argument("--cpu-bench-sec", type=float, default=0.12, help="Per-config CPU benchmark duration (seconds)")

    # Parity, spill & hardware roofline gates
    ap.add_argument("--n-verify", type=int, default=64, help="Number of validation boards for parity gating")
    ap.add_argument("--bench-iters", type=int, default=150, help="Benchmark iterations per batch size")
    ap.add_argument("--max-val-mae", type=float, default=None, help="Hard value MAE gate vs golden reference")
    ap.add_argument("--min-top1", type=float, default=98.0, help="Hard Top-1% match gate vs golden reference")
    ap.add_argument("--allow-spills", action="store_true", help="Allow non-zero register spills (default: hard reject)")
    ap.add_argument("--gpu-arch", default="sm_89", help="NVCC target architecture (e.g. sm_89, sm_120, sm_120a)")
    ap.add_argument("--gpu-tc-tflops", type=float, default=None, help="Override GPU FP16->FP32 Tensor-Core TFLOPS peak")
    ap.add_argument("--gpu-hbm-gbs", type=float, default=None, help="Override GPU HBM/GDDR bandwidth peak (GB/s)")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    if args.mode == "autotune":
        report, rc = run_mode_autotune(args)
    elif args.mode == "eval-candidate":
        report, rc = run_mode_eval_candidate(args)
    else:
        report, rc = run_mode_agentic_v2(args)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        if args.mode == "autotune":
            bg = report.get("best_gpu")
            bc = report.get("best_cpu")
            print("\n=== SpinorFlow Autotune Summary ===")
            print(f"Checkpoint : {report['ckpt_basename']} | FLOPs/board={report['roofline_model']['flops_per_board']:,}")
            if bg:
                b = bg["build"]
                print(
                    f"Best GPU   : {bg['id']} | regs={b['registers']} spills={b['spill_stores_bytes']}/{b['spill_loads_bytes']}B "
                    f"smem={b['smem_bytes']}B (T{b['tier']}) occ={b['occupancy']['occupancy_pct']}% dry_run={bg['dry_run']}"
                )
                if bg.get("bench"):
                    bn = bg["bench"]
                    rf = bg["roofline"]
                    print(
                        f"  Perf     : B16={bn['b16_us']:.1f}us B32={bn['b32_us']:.1f}us Peak={bn['peak_bps']:.0f} b/s "
                        f"| Roofline TC={rf['tc_peak_pct']}% HBM={rf['hbm_peak_pct']}% L2={rf['l2_peak_pct']}%"
                    )
            if bc:
                print(f"Best CPU   : {json.dumps(bc)}")
            print(f"Rejected   : {len(report.get('gpu_rejected', []))} GPU candidates")
        else:
            print(json.dumps(report, indent=2))
    sys.exit(rc)


if __name__ == "__main__":
    main()
