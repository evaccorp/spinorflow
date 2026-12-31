#!/usr/bin/env python3
"""
SpinorFlow v2 :: Unified v1 (.mgv3/.mgv4) + v2 (.ctrl1) Scale-Regime Planner
                 & 6-Step Agentic Interactive Optimizer (`inspect -> plan ->
                 propose -> verify -> bench -> commit`)

100% relocatable, CPU-safe (zero GPU calls when `--cpu-only` or `--dry-run`),
and zero-PII. Exact byte-for-byte parity with `include/spinorflow/ir.h`
(`PlanExecutionRegime`) and `include/spinorflow/cpu_tiled_engine.h`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    import spinor_v3_fusion as v3_fus  # type: ignore  # noqa: E402
except ImportError:
    v3_fus = None

SCHEMA_V2 = "spinorflow.agentic.v2"

CTRL_ARCH_NAMES: Dict[int, str] = {
    7: "hybrid_conv_vit",
    12: "mobius_s2",
    13: "poincare_h3",
    14: "poincare_wcycle",
    15: "poincare_wcycle_l2",
}

GAME_NAMES: Dict[int, str] = {
    1: "hex9",
    2: "go9",
    3: "chess",
    4: "hex11",
}

GPU_PROFILES: Dict[str, Dict[str, Any]] = {
    "sm_80":   {"arch": "sm_80",   "cc": 800,  "smem_optin_bytes": 166912, "smem_total_bytes": 167936, "has_fp8_tc": False, "has_nvfp4_tc": False, "l2_bytes": 41943040},
    "sm_86":   {"arch": "sm_86",   "cc": 860,  "smem_optin_bytes": 101376, "smem_total_bytes": 102400, "has_fp8_tc": False, "has_nvfp4_tc": False, "l2_bytes": 6291456},
    "sm_89":   {"arch": "sm_89",   "cc": 890,  "smem_optin_bytes": 101376, "smem_total_bytes": 131072, "has_fp8_tc": True,  "has_nvfp4_tc": False, "l2_bytes": 75497472},
    "sm_90":   {"arch": "sm_90",   "cc": 900,  "smem_optin_bytes": 232448, "smem_total_bytes": 233472, "has_fp8_tc": True,  "has_nvfp4_tc": False, "l2_bytes": 52428800},
    "sm_120":  {"arch": "sm_120",  "cc": 1200, "smem_optin_bytes": 101376, "smem_total_bytes": 131072, "has_fp8_tc": True,  "has_nvfp4_tc": False, "l2_bytes": 100663296},
    "sm_120a": {"arch": "sm_120a", "cc": 1200, "smem_optin_bytes": 101376, "smem_total_bytes": 131072, "has_fp8_tc": True,  "has_nvfp4_tc": True,  "l2_bytes": 100663296},
}


def _align16(x: int) -> int:
    return (x + 15) & ~15


def _macro_grid_dims(R: int, C: int, sym_mode: int) -> Tuple[int, int, bool]:
    """Exact parity with `BuildGenericMacroGrid` in `include/spinorflow/ir.h`."""
    if R == 1:
        G_r = 1
        G_c = 1 if C <= 4 else min(16, max(4, (C + 31) // 32))
    else:
        if R == 8 and C == 8:
            G_r, G_c = 4, 4
        elif R in (9, 11) and C == R:
            G_r, G_c = 3, 3
        else:
            G_r = max(1, min(4, (R + 2) // 3))
            G_c = max(1, min(4, (C + 2) // 3))
    M = G_r * G_c
    if G_r == 3 and G_c == 3 and sym_mode == 1:
        return M, 15, False
    if G_r == 3 and G_c == 3 and sym_mode == 2:
        return M, 41, False
    bins = M * M
    return M, bins, (bins >= 64)


def _dw5_stencil_k(game_id: int) -> int:
    if game_id in (1, 4):
        return 10
    if game_id == 3:
        return 11
    return 9


def detect_checkpoint_format(path: str) -> str:
    with open(path, "rb") as f:
        mag = f.read(8)
    if mag == b"CTRL1\x00\x00\x00":
        return "ctrl1"
    if mag == b"MGV3\x00\x00\x00\x00":
        return "mgv3"
    if mag == b"MGV4\x00\x00\x00\x00":
        return "mgv4"
    if mag == b"PDEC1\x00\x00\x00":
        return "pdec1"
    if mag == b"B128\x00\x00\x00\x00":
        return "b128"
    if path.endswith(".json"):
        return "fusion_graph_json"
    raise ValueError(f"Unrecognized SpinorFlow checkpoint magic {mag!r} in {path}")


def inspect_ctrl1(path: str) -> Dict[str, Any]:
    """Fast header-only + analytical FLOPs/byte inspector for `.ctrl1` v2 checkpoints."""
    with open(path, "rb") as f:
        mag = f.read(8)
        if mag != b"CTRL1\x00\x00\x00":
            raise ValueError(f"Bad CTRL1 magic in {path}: {mag!r}")
        (ver,) = struct.unpack("<I", f.read(4))
        if ver != 1:
            raise ValueError(f"Unsupported CTRL1 version {ver}")
        ghdr = struct.unpack("<14I", f.read(56))
        (mscale,) = struct.unpack("<f", f.read(4))
        chdr = struct.unpack("<12I", f.read(48))

    game_id, R, C, Rm, Cm, C_in, sym_mode, macro_sym, rel_bins, macro_rel_bins, policy_mode, pol_rank, n_actions, n_promo = ghdr
    N = R * C
    ctrl_type, D, H, d_ff, L, K, se_r, val_head_mode, val_hid, promo_mode, flags, file_params = chdr
    dh = (flags >> 8) & 0xFF
    if dh <= 0:
        dh = D // max(1, H)
    use_loxo = (flags & (1 << 3)) != 0
    stem_3x3 = (flags & 1) != 0
    prequant = (flags & 2) != 0
    arch_name = CTRL_ARCH_NAMES.get(ctrl_type, f"ctrl_type_{ctrl_type}")

    has_wcycle = ctrl_type in (14, 15)
    has_shared_mac = ctrl_type == 15
    has_stencil = ctrl_type == 15
    uses_poincare = ctrl_type in (13, 14, 15)
    uses_rmsnorm = ctrl_type == 7

    M, mac_bins, mac_i8 = _macro_grid_dims(R, C, sym_mode) if has_wcycle else (0, 0, False)
    K_m = 4 if has_wcycle else 0
    dw5_k = _dw5_stencil_k(game_id) if has_stencil else 0

    Da = H * dh
    hs = D // 3
    # Analytical INT8+FP16 byte estimate (mirrors LoadUnifiedCtrl1)
    n_i8 = D * C_in
    n_f16 = D
    for _ in range(L):
        n_f16 += D
        n_i8 += (D * dw5_k if has_stencil else D * 25) + D * D + 3 * Da * D + D * Da
        if use_loxo:
            n_f16 += 2 * H
        else:
            n_i8 += H * rel_bins
        if se_r > 0:
            n_i8 += se_r * 2 * D + 2 * D * se_r
            n_f16 += se_r + 2 * D
        n_f16 += D
        n_i8 += 2 * d_ff * D + D * d_ff
        if ctrl_type == 12:
            n_f16 += 2 * D
    n_f16 += 2 * K * D + D
    if uses_poincare:
        n_f16 += hs + 2 * K
    if has_wcycle:
        if has_shared_mac:
            n_f16 += 3 * Da
        else:
            n_i8 += 3 * Da * D + D * Da
        if mac_i8:
            n_i8 += H * mac_bins
        else:
            n_f16 += H * mac_bins
        n_f16 += D + K_m + K_m * D + hs + 4 * D
    # Readout
    if policy_mode == 2:
        n_i8 += 2 * pol_rank * D + 2 * D
    else:
        n_i8 += D + 2 * pol_rank * D + pol_rank * C_in + 1
        if policy_mode == 1:
            n_i8 += D + C_in + 1
    feat_dim = 2 * D + C_in
    if val_head_mode == 1:
        n_i8 += 3 * feat_dim + 3
    elif val_head_mode == 2:
        n_i8 += val_hid * feat_dim + val_hid + 3 * val_hid + 3
    else:
        n_i8 += 2 * (feat_dim + 1)
    if n_promo > 0:
        n_i8 += n_promo * (feat_dim + 1)
        if promo_mode == 1:
            n_i8 += 2 * n_promo * D

    est_bytes_i8 = n_i8 + n_f16 * 2 + L * (2 * D + 3 * Da + 2 * d_ff) * 2
    # FLOPs/sample (mirrors UnifiedModelIR::EstimateFwdFlopsPerBoard)
    fl = 2.0 * N * D * C_in
    blk_fl = (
        2.0 * N * 3.0 * D * d_ff
        + 2.0 * N * 25.0 * D
        + 2.0 * N * D * D
        + 2.0 * N * 3.0 * Da * D
        + 4.0 * N * N * Da
        + 2.0 * N * D * Da
        + 2.0 * 4.0 * D * se_r
    )
    if not uses_rmsnorm:
        blk_fl += 2.0 * N * hs * (24.0 if uses_poincare else 28.0)
    if use_loxo:
        blk_fl += 15.0 * N * N * H
    fl += K * blk_fl + 2.0 * N * D
    if has_wcycle:
        mac_t = 2.0 * M * 3.0 * Da * D + 4.0 * M * M * Da + 2.0 * M * D * Da + M * hs * 24.0
        fl += 2.0 * N * D + K_m * mac_t + N * hs * 24.0
    fl += 2.0 * N * D * (1.0 + pol_rank)
    if policy_mode == 2:
        fl += 2.0 * N * N * pol_rank

    topo = "wcycle" if has_wcycle else ("seq1d" if R == 1 else ("hex2d" if sym_mode == 2 else "grid2d"))

    return {
        "format": "ctrl1",
        "ckpt_basename": os.path.basename(path),
        "file_bytes": os.path.getsize(path),
        "ctrl_type": ctrl_type,
        "arch_name": arch_name,
        "topology": topo,
        "geometry": {
            "game_id": game_id,
            "game_name": GAME_NAMES.get(game_id, "custom"),
            "R": R, "C": C, "N": N,
            "Rm": Rm, "Cm": Cm, "Nm": Rm * Cm,
            "C_in": C_in,
            "sym_mode": sym_mode,
            "rel_bins": rel_bins,
            "policy_mode": policy_mode,
            "pol_rank": pol_rank,
            "n_actions": n_actions,
            "n_promo": n_promo,
            "promo_mode": promo_mode,
            "margin_scale": mscale,
        },
        "shape": {
            "D": D, "H": H, "dh": dh, "d_ff": d_ff,
            "L": L, "K": K, "K_m": K_m, "se_r": se_r,
            "M": M, "macro_bins": mac_bins, "dw5_st_k": dw5_k,
            "val_head_mode": val_head_mode, "val_hid": val_hid,
            "use_loxo_rel": use_loxo, "stem_3x3": stem_3x3, "prequantized": prequant,
        },
        "params": int(file_params),
        "weight_bytes_int8": int(est_bytes_i8),
        "flops_per_sample": int(round(fl)),
    }


def inspect_checkpoint(path: str) -> Dict[str, Any]:
    fmt = detect_checkpoint_format(path)
    if fmt == "ctrl1":
        return inspect_ctrl1(path)
    if fmt in ("pdec1", "b128", "fusion_graph_json"):
        if v3_fus is None:
            raise RuntimeError("spinor_v3_fusion.py not found in tools/")
        if fmt == "pdec1":
            gir = v3_fus.import_pdec1_binary_to_graph_ir(path)
        elif fmt == "b128":
            gir = v3_fus.import_b128_binary_to_graph_ir(path)
        else:
            gir = json.loads(Path(path).read_text(encoding="utf-8"))
        plan = v3_fus.plan_general_fusion_graph(gir)
        fp = plan["footprint"]
        bd = gir["board"]
        return {
            "format": fmt,
            "ckpt_basename": os.path.basename(path),
            "file_bytes": os.path.getsize(path),
            "ctrl_type": 99,
            "arch_name": gir["model_name"],
            "topology": "hex2d",
            "geometry": {"R": bd["R"], "C": bd["C"], "N": bd["N"], "C_in": bd["C_in"]},
            "shape": {"D": 0, "H": 0, "dh": 0, "d_ff": 0, "L": 1, "K": 1, "se_r": 0},
            "params": int(fp["deployed_params"]),
            "weight_bytes_int8": int(fp["deployed_payload_bytes"]),
            "flops_per_sample": int(fp["flops_per_board"]),
            "fusion_graph_ir": gir,
            "v3_fused_plan": plan,
        }
    import spinor_codegen_ptx as ptx_cg  # local sibling
    ir = ptx_cg.load_mgv3(path)
    roof = ptx_cg.compute_model_roofline_stats(ir)
    g = ir["game"]
    w = ir["warm"]
    return {
        "format": fmt,
        "ckpt_basename": os.path.basename(path),
        "file_bytes": os.path.getsize(path),
        "ctrl_type": 0,
        "arch_name": "llg_spinor_v1",
        "topology": "vcycle" if w["use_vcycle"] else ("hex2d" if g["sym_mode"] == 2 else "grid2d"),
        "geometry": g,
        "shape": {
            "D": w["D"], "H": w["H"], "dh": 3, "d_ff": w["d_hid"],
            "L": 1, "K": w["K"], "K_m": w["Km"], "se_r": 0,
            "M": g["Nm"], "macro_bins": g["macro_rel_bins"], "dw5_st_k": 0,
            "val_head_mode": w.get("val_head_mode", 0), "val_hid": w.get("val_hid", 0),
            "use_loxo_rel": False, "n_frozen": len(ir["frozen"]), "has_cand": ir["cand"] is not None,
        },
        "params": int(roof["total_params"]),
        "weight_bytes_int8": int(roof["weight_bytes_8bit"]),
        "flops_per_sample": int(roof["flops_per_board"]),
        "roofline_v1": roof,
    }


def plan_execution_regime(
    info: Dict[str, Any],
    gpu_arch: str = "sm_89",
    cpu_l1d_bytes: int = 49152,
    cpu_l2_bytes: int = 2097152,
    cpu_has_avx2: bool = True,
    cpu_has_vnni: bool = False,
) -> Dict[str, Any]:
    """Exact mirror of `spinor_turbo::PlanExecutionRegime` in `include/spinorflow/ir.h`."""
    if gpu_arch not in GPU_PROFILES:
        raise ValueError(f"Unsupported gpu_arch={gpu_arch!r}; valid: {sorted(GPU_PROFILES)}")
    gpu = GPU_PROFILES[gpu_arch]
    g = info["geometry"]
    sh = info["shape"]
    fmt = info["format"]

    R, C, N, C_in = int(g["R"]), int(g["C"]), int(g["N"]), int(g["C_in"])
    D, H, dh, d_ff = int(sh["D"]), int(sh["H"]), int(sh["dh"]), int(sh["d_ff"])
    L, K, se_r = int(sh["L"]), int(sh["K"]), int(sh["se_r"])
    ctrl_type = int(info["ctrl_type"])
    val_hid = int(sh.get("val_hid", 0))
    pol_rank = int(g.get("pol_rank", 8))
    n_promo = int(g.get("n_promo", 0))
    use_loxo = bool(sh.get("use_loxo_rel", False))
    w_bytes_i8 = int(info["weight_bytes_int8"])

    if fmt in ("pdec1", "b128", "fusion_graph_json"):
        if v3_fus is None:
            raise RuntimeError("spinor_v3_fusion.py not found in tools/")
        cpu_isa = "avx2_fma_vnni" if (cpu_has_avx2 and cpu_has_vnni) else ("avx2_fma" if cpu_has_avx2 else "portable_scalar")
        v3p = v3_fus.plan_general_fusion_graph(info["fusion_graph_ir"], gpu_arch=gpu_arch, cpu_isa=cpu_isa)
        sm = v3p["smem_coloring"]
        gs = v3p["gpu_schedule"]
        cs = v3p["cpu_schedule"]
        return {
            "schema_version": v3_fus.SCHEMA_V3_PLAN,
            "format": fmt,
            "gpu_arch": gpu_arch,
            "gpu_regime": "RegimeA_SingleCtaPersistentSmem" if gs["fits_single_cta"] else "RegimeB_MultiCtaTiledFlash",
            "cpu_regime": "Regime1_L1L2EmbeddedCodegen",
            "single_cta_smem_bytes": int(sm["total_smem_bytes"]),
            "gpu_smem_optin_bytes": int(sm["smem_limit_bytes"]),
            "total_cmem_bytes": int(v3p["cmem_layout"]["total_cmem_bytes"]),
            "weight_bytes_int8": int(v3p["footprint"]["deployed_payload_bytes"]),
            "has_compiled_sm89_kernel": True,
            "cpu_tile_mc": int(cs["tile_c"]),
            "cpu_tile_nc": 64,
            "cpu_tile_kc": int(cs["l1_k_blk"]),
            "cpu_isa_hint": cpu_isa,
            "v3_fused_plan": v3p,
            "rationale": f"SpinorFlow v3 general fusion plan: {v3p['resource_verdict']['verdict']}",
        }

    if fmt in ("mgv3", "mgv4"):
        # For v1 `.mgv3`, check single-CTA persistent-SMEM layout directly!
        D_pad = ((D + 15) // 16) * 16
        d_stride = D_pad + (0 if (D_pad % 16 == 8) else 8)
        est_smem = _align16(2 * N * d_stride * 4 + H * 32 * 4 + C_in * 4 + 4096)
        fits_a = est_smem <= gpu["smem_optin_bytes"]
        gpu_reg = "RegimeA_SingleCtaPersistentSmem" if fits_a else "RegimeB_MultiCtaTiledFlash"
        cpu_reg = "Regime1_L1L2EmbeddedCodegen" if (w_bytes_i8 <= 524288 and N <= 169) else "Regime2_L2CacheBlockedRuntime"
        return {
            "schema_version": SCHEMA_V2,
            "format": fmt,
            "gpu_arch": gpu_arch,
            "gpu_regime": gpu_reg,
            "cpu_regime": cpu_reg,
            "single_cta_smem_bytes": est_smem,
            "gpu_smem_optin_bytes": gpu["smem_optin_bytes"],
            "weight_bytes_int8": w_bytes_i8,
            "t0_in_smem": True,
            "mcur_in_smem": True,
            "has_compiled_sm89_kernel": True,
            "use_streaming_attention": N > 128,
            "estimated_ctas_per_sm": min(2, gpu["smem_total_bytes"] // max(1, est_smem)) if fits_a else 1,
            "cpu_tile_mc": min(max(16, N), 64),
            "cpu_tile_nc": 64,
            "cpu_tile_kc": 64,
            "rationale": (
                f"v1 LLG model ({w_bytes_i8/1024:.1f} KiB INT8): routed to {gpu_reg} "
                f"(spinor_codegen_ptx.py) & {cpu_reg} (spinor_codegen_avx2.py)."
            ),
        }

    # Exact `FusedSmemLayout` byte equation for v2 `.ctrl1`
    D_pad = ((D + 15) // 16) * 16
    H_chunk = 4 if (H >= 8 and H % 4 == 0) else max(1, H)
    H_groups = max(1, H // max(1, H_chunk))
    Da = H * dh
    Da_chk = H_chunk * dh
    Da_pad = ((Da_chk + 15) // 16) * 16
    u_stride = D_pad + 8
    o_stride = Da_pad + 8
    d_ff_pad = ((d_ff + 15) // 16) * 16
    h_stride = d_ff_pad + 8
    M = int(sh.get("M", 0)) or (16 if (R == 8 and C == 8) else 9)

    is_mob = (ctrl_type == 12)
    is_wc = (ctrl_type in (14, 15))
    t0_in_smem = is_mob and not (D >= 144 or (N >= 81 and D >= 96))
    mcur_in_smem = is_wc and (D < 144)

    cur = _align16(N * D * 4)
    if t0_in_smem:
        cur = _align16(cur + N * D * 2)
    if mcur_in_smem:
        cur = _align16(cur + M * D * 4)
    cur = _align16(cur + N * u_stride * 2)
    cur = _align16(cur + max(1, C_in) * 4)

    ysp_b = _align16(N * D_pad * 2)
    dw_b = _align16(N * u_stride * 2)
    qkv_b = _align16(3 * Da_chk * N * 2)
    nju_b = _align16(H_chunk * N * 8) if use_loxo else 0
    ochk_b = _align16(N * o_stride * 2) if H_groups > 1 else 0
    mha_b = qkv_b + nju_b + ochk_b
    se_b = _align16((4 * D + max(0, se_r)) * 4)
    sub_a = ysp_b + max(dw_b, mha_b, se_b)
    sub_b = _align16(N * h_stride * 2)
    stem_b = _align16(N * max(1, C_in))
    aux_len = max(1, val_hid, pol_rank, n_promo)
    mcur_p = _align16(M * D * 4) if (is_wc and not mcur_in_smem) else 0
    ro_b = mcur_p + _align16((3 * D + aux_len) * 4)
    mac_b = 0
    if is_wc:
        mac_b = (
            mcur_p
            + _align16(M * D_pad * 2)
            + _align16(3 * Da_chk * M * 2)
            + _align16(M * o_stride * 2)
        )
    scratch_b = max(sub_a, sub_b, stem_b, ro_b, mac_b)
    total_smem = _align16(cur + scratch_b)

    n_pad = ((N + 7) // 8) * 8
    cpu_workspace_bytes = 4 * (4 * D * n_pad + (3 * Da + Da) * n_pad + 2 * d_ff * n_pad)
    attn_table_bytes = H * N * n_pad * 4 * (3 if use_loxo else 1)
    use_stream = (attn_table_bytes > 524288) or (N >= 160)

    compiled_shapes = {
        (9, 9, 30, 3, 12): (7, 12, 13),
        (9, 9, 48, 4, 16): (7, 12, 13, 15),
        (9, 9, 96, 8, 24): (7, 12, 13),
        (11, 11, 30, 3, 12): (7, 12, 13),
        (11, 11, 48, 4, 16): (7, 12, 13, 15),
        (8, 8, 48, 4, 16): (7, 12, 13),
        (8, 8, 60, 6, 16): (7, 12, 13, 15),
        (8, 8, 96, 8, 24): (7, 12, 13, 15),
        (8, 8, 144, 12, 32): (7, 12, 13, 15),
    }
    has_compiled = (
        L == 1
        and dh == 8
        and (R, C, D, H, se_r) in compiled_shapes
        and ctrl_type in compiled_shapes[(R, C, D, H, se_r)]
    )

    if w_bytes_i8 > gpu["l2_bytes"] * 4:
        gpu_reg = "RegimeC_HbmStreamingSplitK"
        ctas_per_sm = 1
        gpu_note = f"Large-scale model ({w_bytes_i8/(1024*1024):.1f} MiB > 4x L2); route to Regime C HBM-streaming Split-K."
    elif L > 1 or total_smem > gpu["smem_optin_bytes"]:
        gpu_reg = "RegimeB_MultiCtaTiledFlash"
        ctas_per_sm = 1
        reason = f"L={L} > 1" if L > 1 else f"SMEM {total_smem} B > {gpu['smem_optin_bytes']} B ({gpu_arch} opt-in wall)"
        gpu_note = f"Exceeds Regime A ({reason}); route to Regime B multi-CTA tiled GEMM + streaming FlashAttention (CtrlGpuEvaluator)."
    else:
        gpu_reg = "RegimeA_SingleCtaPersistentSmem"
        ctas_per_sm = 2 if (total_smem * 2 <= gpu["smem_optin_bytes"] and D <= 48) else 1
        if has_compiled:
            gpu_note = f"Fits Regime A single-CTA persistent SMEM ({total_smem} B <= {gpu['smem_optin_bytes']} B) with compiled sm_89 HMMA kernel."
        else:
            gpu_note = (
                f"Fits Regime A SMEM budget ({total_smem} B <= {gpu['smem_optin_bytes']} B), "
                f"but shape (R={R},C={C},D={D},H={H},dh={dh},se_r={se_r}) is not in the static 9-shape table; "
                f"either add a template instantiation or route to CtrlGpuEvaluator (Regime B)."
            )

    cpu_reg1 = (L == 1 and w_bytes_i8 <= 524288 and cpu_workspace_bytes <= 262144 and ctrl_type in (7, 12, 13, 14, 15))
    cpu_reg = "Regime1_L1L2EmbeddedCodegen" if cpu_reg1 else "Regime2_L2CacheBlockedRuntime"
    if cpu_reg1:
        mc, nc, kc = 48, min(N, 64), 64
    else:
        l1_half = max(16384, cpu_l1d_bytes // 2)
        kc = 64 if D >= 128 else max(16, D)
        mc = max(24, min(96, ((l1_half // (kc * 4)) // 6) * 6))
        nc = 64 if N >= 64 else N

    return {
        "schema_version": SCHEMA_V2,
        "format": fmt,
        "gpu_arch": gpu_arch,
        "gpu_regime": gpu_reg,
        "cpu_regime": cpu_reg,
        "single_cta_smem_bytes": int(total_smem),
        "gpu_smem_optin_bytes": int(gpu["smem_optin_bytes"]),
        "weight_bytes_int8": int(w_bytes_i8),
        "t0_in_smem": bool(t0_in_smem),
        "mcur_in_smem": bool(mcur_in_smem),
        "has_compiled_sm89_kernel": bool(has_compiled),
        "use_streaming_attention": bool(use_stream),
        "estimated_ctas_per_sm": int(ctas_per_sm),
        "cpu_tile_mc": int(mc),
        "cpu_tile_nc": int(nc),
        "cpu_tile_kc": int(kc),
        "cpu_isa_hint": "avx2_vnni" if (cpu_has_avx2 and cpu_has_vnni) else ("avx2_fma" if cpu_has_avx2 else "portable_scalar"),
        "rationale": gpu_note,
    }


def propose_candidates(
    info: Dict[str, Any],
    plan: Dict[str, Any],
    backend: str = "cpu",
    max_candidates: int = 4,
) -> List[Dict[str, Any]]:
    """Generate ranked candidate schedules adapted to the detected format and scale regime."""
    fmt = info["format"]
    out: List[Dict[str, Any]] = []

    if fmt in ("pdec1", "b128", "fusion_graph_json"):
        v3p = plan.get("v3_fused_plan") or {}
        if backend in ("cpu", "both"):
            out.append({
                "id": "cpu_v3_fused_avx2",
                "backend": "cpu",
                "format": fmt,
                "engine": "spinor_codegen_avx2",
                "isa": plan.get("cpu_isa_hint", "avx2_fma_vnni"),
                "tile_c": plan.get("cpu_tile_mc", 32),
                "l1_k_blk": plan.get("cpu_tile_kc", 64),
                "verdict": v3p.get("resource_verdict", {}).get("verdict", "PASS"),
            })
        if backend in ("gpu", "both"):
            out.append({
                "id": "gpu_v3_fused_ptx",
                "backend": "gpu",
                "format": fmt,
                "engine": "spinor_codegen_ptx",
                "arch": plan["gpu_arch"],
                "smem_bytes": plan["single_cta_smem_bytes"],
                "cmem_bytes": plan.get("total_cmem_bytes", 0),
                "verdict": v3p.get("resource_verdict", {}).get("verdict", "PASS"),
            })
        return out[: max(1, max_candidates)]

    if backend in ("cpu", "both"):
        if fmt in ("mgv3", "mgv4"):
            out.extend([
                {"id": "cpu_vnni_w8a24_t4", "backend": "cpu", "format": fmt, "engine": "spinor_codegen_avx2",
                 "precision": "vnni_w8a24_fp16ode", "threads": 4, "batch": 8},
                {"id": "cpu_fp32_fma_t4", "backend": "cpu", "format": fmt, "engine": "spinor_codegen_avx2",
                 "precision": "fp32_fma", "threads": 4, "batch": 8},
            ])
        else:
            mc, nc, kc = plan["cpu_tile_mc"], plan["cpu_tile_nc"], plan["cpu_tile_kc"]
            if plan["cpu_regime"] == "Regime1_L1L2EmbeddedCodegen":
                out.append({
                    "id": "cpu_v2_embedded_vnni", "backend": "cpu", "format": "ctrl1",
                    "engine": "spinor_ir_compiler", "precision": "int8_vnni",
                    "threads": 4, "batch": 8,
                    "note": "Regime 1: emit compiled AOT AVX2/VNNI header via spinor_ir_compiler (editable for hand-tuning).",
                })
            out.extend([
                {
                    "id": f"cpu_v2_tiled_i8_mc{mc}_nc{nc}_kc{kc}", "backend": "cpu", "format": "ctrl1",
                    "engine": "CpuTiledEngine", "precision": "int8_exact",
                    "tile_mc": mc, "tile_nc": nc, "tile_kc": kc, "threads": 2, "batch": 4,
                },
                {
                    "id": f"cpu_v2_tiled_fp32_mc{mc}_nc{nc}_kc{kc}", "backend": "cpu", "format": "ctrl1",
                    "engine": "CpuTiledEngine", "precision": "fp32",
                    "tile_mc": mc, "tile_nc": nc, "tile_kc": kc, "threads": 2, "batch": 4,
                },
                {
                    "id": "cpu_v2_tiled_i8_l1tight", "backend": "cpu", "format": "ctrl1",
                    "engine": "CpuTiledEngine", "precision": "int8_exact",
                    "tile_mc": min(mc, 48), "tile_nc": 32, "tile_kc": 32, "threads": 2, "batch": 4,
                },
            ])

    if backend in ("gpu", "both"):
        if fmt in ("mgv3", "mgv4"):
            out.extend([
                {"id": "gpu_v1_w8a16_auto", "backend": "gpu", "format": fmt, "engine": "spinor_codegen_ptx",
                 "precision": "w8a16", "smem_tier": "auto", "warps_n": "auto", "hoist_a": "1",
                 "use_graphs": True, "num_slots": 4, "arch": plan["gpu_arch"]},
                {"id": "gpu_v1_fp16_auto", "backend": "gpu", "format": fmt, "engine": "spinor_codegen_ptx",
                 "precision": "fp16", "smem_tier": "auto", "warps_n": "auto", "hoist_a": "1",
                 "use_graphs": True, "num_slots": 4, "arch": plan["gpu_arch"]},
            ])
        else:
            if plan["gpu_regime"] == "RegimeA_SingleCtaPersistentSmem" and plan["has_compiled_sm89_kernel"]:
                out.append({
                    "id": "gpu_v2_regimeA_ptx", "backend": "gpu", "format": "ctrl1",
                    "engine": "MobiusFusedEvaluator", "precision": "w8a16_hmma",
                    "use_graphs": True, "num_slots": 4, "arch": plan["gpu_arch"],
                    "smem_bytes": plan["single_cta_smem_bytes"],
                })
            else:
                out.append({
                    "id": "gpu_v2_regimeB_tiled", "backend": "gpu", "format": "ctrl1",
                    "engine": "CtrlGpuEvaluator", "precision": "fp16_cublas_flash",
                    "use_graphs": True, "num_slots": 4, "arch": plan["gpu_arch"],
                    "rationale": plan["rationale"],
                })

    return out[: max(1, max_candidates)]


def _find_windows_vcvars64() -> Optional[Path]:
    """Locate Visual Studio 2022/2019 vcvars64.bat on Windows without hardcoded user paths."""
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


def _build_and_run_v2_cpu_harness(
    ckpt_path: str,
    include_dir: Path,
    work_dir: Path,
    precision: str,
    threads: int,
    n_verify: int,
    bench_batches: Sequence[int],
    bench_iters: int,
    hand_edited_header: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compile and execute a zero-GPU C++20 verification + microbench harness for `.ctrl1`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    src_path = work_dir / "v2_cpu_verify_bench.cpp"
    is_win = (os.name == "nt")
    bin_path = work_dir / ("v2_cpu_verify_bench.exe" if is_win else "v2_cpu_verify_bench")

    extra_inc = f'#include "{hand_edited_header.resolve()}"\n' if hand_edited_header else ""
    prec_enum = "TiledCpuPrecision::kFP32" if precision.lower() == "fp32" else "TiledCpuPrecision::kINT8_EXACT"

    cpp = f"""
#include "spinorflow/cpu_tiled_engine.h"
#include "spinorflow/ir.h"
{extra_inc}
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char** argv) {{
  using namespace spinor_turbo;
  std::string ckpt = argv[1];
  const int n_ver = std::stoi(argv[2]);
  const int threads = std::stoi(argv[3]);
  const int iters = std::stoi(argv[4]);
  std::string bcsv = (argc > 5) ? argv[5] : "1,4";

  std::vector<int> batches;
  {{
    std::stringstream ss(bcsv);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) batches.push_back(std::stoi(tok));
  }}
  int max_b = n_ver;
  for (int b : batches) max_b = std::max(max_b, b);

  const UnifiedModelIR ir = LoadUnifiedCtrl1(ckpt);
  const auto& g = ir.spec.game;
  const int na = g.n_actions;
  const int np = ir.spec.PromoFloats();
  const size_t pb = size_t(g.C_in) * size_t(g.N);

  std::mt19937 rng(4242u);
  std::vector<uint8_t> planes(size_t(max_b) * pb, 0u);
  for (size_t i = 0; i < planes.size(); ++i) planes[i] = uint8_t((rng() % 5u) == 0u ? 1u : 0u);

  std::vector<float> r_lg(size_t(n_ver) * size_t(na)), r_v(static_cast<size_t>(n_ver)), r_m(static_cast<size_t>(n_ver));
  std::vector<float> r_p(size_t(n_ver) * size_t(std::max(1, np)));
  if ({'true' if precision.lower() == 'fp32' else 'false'}) {{
    EvalUnifiedReferenceFP32(ir, planes.data(), n_ver, r_lg.data(), r_v.data(), r_m.data(), np > 0 ? r_p.data() : nullptr);
  }} else {{
    EvalUnifiedReferenceINT8(ir, planes.data(), n_ver, r_lg.data(), r_v.data(), r_m.data(), np > 0 ? r_p.data() : nullptr);
  }}

  CpuTiledEngine eng(ir, {prec_enum}, threads, max_b);
  std::vector<float> g_lg(size_t(max_b) * size_t(na)), g_v(static_cast<size_t>(max_b)), g_m(static_cast<size_t>(max_b));
  std::vector<float> g_p(size_t(max_b) * size_t(std::max(1, np)));
  eng.EvalBatch(planes.data(), n_ver, g_lg.data(), g_v.data(), g_m.data(), np > 0 ? g_p.data() : nullptr);

  double max_lg = 0.0, max_v = 0.0, sum_v = 0.0, max_m = 0.0;
  int top1_ok = 0;
  for (int b = 0; b < n_ver; ++b) {{
    int ra = 0, ga = 0;
    float rmx = -1e30f, gmx = -1e30f;
    for (int a = 0; a < na; ++a) {{
      const float rv = r_lg[size_t(b) * size_t(na) + size_t(a)];
      const float gv = g_lg[size_t(b) * size_t(na) + size_t(a)];
      max_lg = std::max(max_lg, double(std::fabs(rv - gv)));
      if (rv > rmx) {{ rmx = rv; ra = a; }}
      if (gv > gmx) {{ gmx = gv; ga = a; }}
    }}
    if (ra == ga) ++top1_ok;
    const double dv = std::fabs(double(r_v[size_t(b)]) - double(g_v[size_t(b)]));
    max_v = std::max(max_v, dv);
    sum_v += dv;
    max_m = std::max(max_m, std::fabs(double(r_m[size_t(b)]) - double(g_m[size_t(b)])));
  }}
  const double val_mae = sum_v / double(std::max(1, n_ver));
  const double top1_pct = 100.0 * double(top1_ok) / double(std::max(1, n_ver));

  std::printf("{{\\"backend_name\\":\\"%s\\",\\"parity\\":{{\\"logit_max\\":%.6e,\\"val_max\\":%.6e,\\"val_mae\\":%.6e,\\"mar_max\\":%.6e,\\"top1_pct\\":%.3f}},\\"bench\\":{{",
              eng.BackendName(), max_lg, max_v, val_mae, max_m, top1_pct);
  const double flops = ir.EstimateFwdFlopsPerBoard();
  for (size_t bi = 0; bi < batches.size(); ++bi) {{
    const int B = batches[bi];
    eng.EvalBatch(planes.data(), B, g_lg.data(), g_v.data(), g_m.data(), np > 0 ? g_p.data() : nullptr);
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {{
      eng.EvalBatch(planes.data(), B, g_lg.data(), g_v.data(), g_m.data(), np > 0 ? g_p.data() : nullptr);
    }}
    const auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / double(std::max(1, iters));
    const double sps = (double(B) * 1e6) / std::max(1e-6, us);
    const double gflops = (sps * flops) / 1e9;
    if (bi > 0) std::printf(",");
    std::printf("\\"%d\\":{{\\"us_per_batch\\":%.3f,\\"samples_per_sec\\":%.2f,\\"gflops_per_sec\\":%.3f}}",
                B, us, sps, gflops);
  }}
  std::printf("}}}}\\n");
  return 0;
}}
"""
    src_path.write_text(cpp, encoding="utf-8")
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx:
        cmd = [
            cxx, "-std=c++20", "-O3", "-march=native", "-pthread",
            f"-I{include_dir}", str(src_path), "-o", str(bin_path),
        ]
        cproc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elif is_win:
        cl = shutil.which("cl")
        obj_path = work_dir / "v2_cpu_verify_bench.obj"
        cl_flags = [
            "/nologo", "/std:c++20", "/O2", "/arch:AVX2", "/EHsc",
            "/DNOMINMAX", "/D_CRT_SECURE_NO_WARNINGS", "/bigobj", "/utf-8",
            f"/I{include_dir}", f"/I{include_dir / 'spinorflow'}",
            str(src_path), f"/Fe:{bin_path}", f"/Fo:{obj_path}",
        ]
        if cl:
            cproc = subprocess.run([cl] + cl_flags, capture_output=True, text=True, check=False)
        else:
            vcvars = _find_windows_vcvars64()
            if not vcvars:
                return {"compiled": False, "compile_error": "No C++20 compiler (g++/clang++/MSVC cl.exe) found"}
            bat_path = work_dir / "compile_v2_harness.bat"
            quoted = " ".join(f'"{a}"' for a in cl_flags)
            bat_path.write_text(f'@echo off\ncall "{vcvars}" >NUL\ncl {quoted}\n', encoding="utf-8")
            cproc = subprocess.run(["cmd", "/c", str(bat_path)], capture_output=True, text=True, check=False)
    else:
        return {"compiled": False, "compile_error": "No C++20 compiler (g++/clang++) found in PATH"}
    if cproc.returncode != 0:
        err_txt = (cproc.stderr + "\n" + cproc.stdout).strip()
        return {"compiled": False, "compile_error": err_txt[-1500:]}

    bcsv = ",".join(str(b) for b in bench_batches)
    rproc = subprocess.run(
        [str(bin_path), ckpt_path, str(n_verify), str(threads), str(bench_iters), bcsv],
        capture_output=True, text=True, check=False,
    )
    if rproc.returncode != 0:
        return {"compiled": True, "run_error": rproc.stderr[-1500:]}
    data = json.loads(rproc.stdout)
    data["compiled"] = True
    return data


def audit_cuda_header_static(header_path: Path, plan: Dict[str, Any]) -> Dict[str, Any]:
    """Zero-GPU static audit of a hand-edited `.cuh` kernel header."""
    txt = header_path.read_text(encoding="utf-8", errors="replace")
    has_arch_guard = "__CUDA_ARCH__" in txt
    has_portable_fb = "SPINOR_PTX_PORTABLE_FALLBACK" in txt
    has_optin_query = "cudaDevAttrMaxSharedMemoryPerBlockOptin" in txt or "kMaxSmem" in txt
    asm_count = len(re.findall(r"\basm\b", txt))
    sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]
    warnings: List[str] = []
    if asm_count > 0 and not has_arch_guard:
        warnings.append("Inline PTX `asm` detected without `#if defined(__CUDA_ARCH__)` guard.")
    return {
        "header": header_path.name,
        "sha256_16": sha,
        "bytes": len(txt),
        "asm_blocks": asm_count,
        "has_cuda_arch_guard": has_arch_guard,
        "has_portable_fallback": has_portable_fb,
        "has_optin_smem_check": has_optin_query,
        "planned_gpu_regime": plan["gpu_regime"],
        "planned_smem_bytes": plan["single_cta_smem_bytes"],
        "warnings": warnings,
        "passed": len(warnings) == 0,
    }


def verify_candidate(
    ckpt_path: str,
    candidate_raw: str,
    include_dir: Path,
    work_dir: Path,
    gpu_arch: str = "sm_89",
    n_verify: int = 8,
    max_val_mae: float = 1e-3,
    min_top1: float = 98.0,
    bench_batches: Sequence[int] = (1, 4),
    bench_iters: int = 5,
    cpu_only: bool = True,
) -> Tuple[Dict[str, Any], int]:
    info = inspect_checkpoint(ckpt_path)
    plan = plan_execution_regime(info, gpu_arch=gpu_arch)

    cand_str = candidate_raw.strip()
    cand_path = Path(cand_str) if (cand_str and not cand_str.startswith("{")) else None
    is_cuh = cand_path is not None and cand_path.suffix == ".cuh" and cand_path.is_file()
    is_h = cand_path is not None and cand_path.suffix in (".h", ".hpp") and cand_path.is_file()

    if is_cuh:
        audit = audit_cuda_header_static(cand_path, plan)
        out = {
            "schema_version": SCHEMA_V2,
            "mode": "verify",
            "format": info["format"],
            "backend": "gpu_static_audit",
            "ckpt_basename": info["ckpt_basename"],
            "plan": plan,
            "static_audit": audit,
            "passed": bool(audit["passed"]),
        }
        return out, (0 if out["passed"] else 2)

    cand_cfg: Dict[str, Any] = {}
    if is_h:
        cand_cfg = {"backend": "cpu", "precision": "int8_exact", "threads": 2, "header": cand_path.name}
    elif cand_str.startswith("{"):
        cand_cfg = json.loads(cand_str)
    elif cand_path is not None and cand_path.is_file():
        cand_cfg = json.loads(cand_path.read_text(encoding="utf-8"))
    else:
        cand_cfg = propose_candidates(info, plan, backend="cpu", max_candidates=1)[0]

    if info["format"] == "ctrl1":
        prec = str(cand_cfg.get("precision", "int8_exact"))
        threads = int(cand_cfg.get("threads", 2))
        res = _build_and_run_v2_cpu_harness(
            ckpt_path, include_dir, work_dir, prec, threads,
            n_verify=n_verify, bench_batches=bench_batches, bench_iters=bench_iters,
            hand_edited_header=cand_path if is_h else None,
        )
        reasons: List[str] = []
        if not res.get("compiled"):
            reasons.append("compile_failed")
        elif "run_error" in res:
            reasons.append("runtime_failed")
        else:
            par = res["parity"]
            if float(par["val_mae"]) > max_val_mae:
                reasons.append(f"val_mae={par['val_mae']:.2e}>{max_val_mae:.2e}")
            if float(par["top1_pct"]) < min_top1:
                reasons.append(f"top1={par['top1_pct']:.2f}%<{min_top1:.2f}%")
        passed = len(reasons) == 0
        out = {
            "schema_version": SCHEMA_V2,
            "mode": "verify",
            "format": "ctrl1",
            "backend": "cpu",
            "ckpt_basename": info["ckpt_basename"],
            "candidate": cand_cfg,
            "plan": plan,
            "result": res,
            "reject_reasons": reasons,
            "passed": passed,
        }
        return out, (0 if passed else 2)

    # v1 `.mgv3` CPU verification via sibling autotune_cpu_backend
    import autotune_cpu_backend as cpu_be  # noqa: E402
    res = cpu_be.eval_cpu_candidate(
        ckpt_path,
        cand_cfg,
        header_path=str(cand_path.resolve()) if is_h else None,
        include_dir=str(include_dir),
        work_dir=str(work_dir),
        n_verify=min(n_verify, 32),
        bench_sec=0.05,
        gates={"max_val_mae": max_val_mae, "min_top1_pct": min_top1},
    )
    passed = bool(res.get("passed", res.get("pass", False)))
    out = {
        "schema_version": SCHEMA_V2,
        "mode": "verify",
        "format": info["format"],
        "backend": "cpu" if cpu_only else cand_cfg.get("backend", "cpu"),
        "ckpt_basename": info["ckpt_basename"],
        "candidate": cand_cfg,
        "plan": plan,
        "result": res,
        "passed": passed,
    }
    return out, (0 if passed else 2)


def commit_schedule(
    ckpt_path: str,
    verify_report_path: Optional[str],
    candidate_raw: str,
    out_path: str,
    gpu_arch: str = "sm_89",
) -> Tuple[Dict[str, Any], int]:
    """Lock a verified schedule + optional artifact SHA-256 into a reproducible JSON manifest."""
    info = inspect_checkpoint(ckpt_path)
    plan = plan_execution_regime(info, gpu_arch=gpu_arch)

    ver_data: Optional[Dict[str, Any]] = None
    if verify_report_path and Path(verify_report_path).is_file():
        ver_data = json.loads(Path(verify_report_path).read_text(encoding="utf-8"))
        if not ver_data.get("passed", False):
            raise ValueError(f"Refusing to commit unverified/failed report: {verify_report_path}")

    cand_obj: Any = None
    artifact_sha = ""
    if candidate_raw:
        cs = candidate_raw.strip()
        cp = Path(cs)
        if cs.startswith("{"):
            cand_obj = json.loads(cs)
        elif cp.is_file():
            raw_bytes = cp.read_bytes()
            artifact_sha = hashlib.sha256(raw_bytes).hexdigest()
            cand_obj = {"artifact_basename": cp.name, "sha256": artifact_sha, "bytes": len(raw_bytes)}
            if cp.suffix == ".json":
                cand_obj["config"] = json.loads(raw_bytes.decode("utf-8"))

    ckpt_sha = hashlib.sha256(Path(ckpt_path).read_bytes()).hexdigest()[:16]
    lock = {
        "schema_version": SCHEMA_V2,
        "mode": "commit",
        "committed": True,
        "ckpt_basename": info["ckpt_basename"],
        "ckpt_sha256_16": ckpt_sha,
        "format": info["format"],
        "arch_name": info["arch_name"],
        "plan": plan,
        "candidate": cand_obj if cand_obj is not None else (ver_data.get("candidate") if ver_data else None),
        "verified_parity": (ver_data.get("result", {}).get("parity") if isinstance(ver_data, dict) else None),
        "verified_bench": (ver_data.get("result", {}).get("bench") if isinstance(ver_data, dict) else None),
    }
    if out_path:
        op = Path(out_path)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return lock, 0
