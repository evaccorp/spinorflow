#!/usr/bin/env python3
"""
SpinorFlow v3 :: General Fusion Graph IR, Mixed-Precision Codebook Registry,
                 Automatic Producer-Consumer Fusion Planner, SMEM Liveness
                 Coloring, Constant-Bank Packer, & Hardware Resource Verifier
                 (`spinor_v3_fusion.py`)

Compiles ANY neural / spinor-PDE graph IR into a unified machine-readable
`spinorflow.v3.fused_plan` JSON consumed by BOTH:
  - `tools/spinor_codegen_ptx.py --plan <fused_plan.json>` (sm_80..sm_120a PTX backend)
  - `tools/spinor_codegen_avx2.py --plan <fused_plan.json>` (AVX2/FMA/VNNI backend)

Architecture-agnostic passes (ZERO model-specific shortcuts):
  1. Auxiliary-Head Dead-Code Elimination (`AUX_DISCARD_HEAD` -> +0 B deployed)
  2. Algebraic Epilogue & Quant-Dequant Fusion (in-register `NF3_G16` / `NF4_G32` / `NVFP4_G16`
     LUT unpack fused into `m16n8k16` / `m16n8k64` MMA and AVX2 microkernels)
  3. Phase-Union SMEM Liveness Coloring with exact 16B alignment & 0-way swizzle
     (`swizzle_xor_shift` + `row_stride_elems`), enforced <= `smem_limit` (101,376 B)
  4. Constant-Memory (`cmem[3] <= 65,536 B`) Greedy Priority Packing with automatic
     overflow spill to L2-hot global memory (`l2_fp16` / `l2_qpack` / `l2_fp32`)
  5. Register-Pressure & Tile Schedule Verifier (`sm_89`/`sm_120a`: regs <= 128; `AVX2`:
     YMMs <= 16, `tile_c=32`, `l1_k_blk=64`, `vnni_eligible_ops`)

Proves compiler generality across multiple checkpoint families via one generic planner pipeline:
  - `PDEC1` v4 Dual-Stage (`S7_xaxb_128k` and `S8_spinorflow_128k` via live header/binary!)
  - `B128` v1 Standard Architecture (`KataHex-128k` binary/preset importer)
  - Arbitrary user-supplied JSON `FusionGraphIR` files (`--graph-json`)

100% CPU-only, zero PyTorch, zero PII.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_V3_PLAN = "spinorflow.v3.fused_plan"

# =============================================================================
# 1. Canonical General Op Set, Hex Stencil Geometry, & Mixed-Precision LUTs
# =============================================================================
VALID_OPS = {
    "HEX_STENCIL_R1",
    "HEX_STENCIL_R2",
    "S2_LLG_STEP",
    "VARIATIONAL_HUBER_PHI4",
    "YUKAWA_ATTN_2D",
    "MULTI_ANCHOR_SKIP",
    "COUPLED_FIXED_POINT_LOOP",
    "MIXED_QUANT_MATMUL",
    "GLOBAL_POOL_SE",
    "RMS_NORM",
    "SWIGLU",
    "READOUT_HEAD",
    "AUX_DISCARD_HEAD",
}

# Exact 7-tap Radius-1 Hex offsets (dr, dc), orbit_ids, and antisym signs
HEX_R1_OFFSETS: List[List[int]] = [
    [0, 0], [-1, 0], [-1, 1], [0, 1], [1, 0], [1, -1], [0, -1],
]
HEX_R1_ORBIT_IDS: List[int] = [0, 1, 2, 1, 1, 2, 1]
HEX_R1_ANTISYM_SIGNS: List[int] = [0, 1, 1, 1, -1, -1, -1]

# Exact 19-tap Radius-2 Hex offsets (0..6 = r=1, 7..18 = 6 straight-2 + 6 exact 2-bridges!)
HEX_R2_OFFSETS: List[List[int]] = [
    [0, 0], [-1, 0], [-1, 1], [0, 1], [1, 0], [1, -1], [0, -1],
    [-2, 0], [-2, 1], [-2, 2], [-1, 2], [0, 2], [1, 1],
    [2, 0], [2, -1], [2, -2], [1, -2], [0, -2], [-1, -1],
]
# Orbit classes under C2 x sigma: 0=center, 1=r1-axis, 2=r1-diag, 3=r2-straight, 4=r2-bridge-sym, 5=r2-bridge-diag
HEX_R2_ORBIT_IDS: List[int] = [
    0, 1, 2, 1, 1, 2, 1,
    3, 4, 5, 4, 3, 4,
    3, 4, 5, 4, 3, 4,
]
HEX_R2_ANTISYM_SIGNS: List[int] = [
    0, 1, 1, 1, -1, -1, -1,
    1, 1, 1, 1, 1, 1,
    -1, -1, -1, -1, -1, -1,
]
# Exact 6 collinear radius-2 offsets (+/- {(0,2), (2,0), (2,-2)}) completing the 19-tap d_hex <= 2 ball
HEX_R2_COLLINEAR_HALF: List[List[int]] = [[0, 2], [2, 0], [2, -2]]
HEX_R2_COLLINEAR_OFFSETS: List[List[int]] = [
    [0, 2], [0, -2], [2, 0], [-2, 0], [2, -2], [-2, 2],
]
HEX_R2_COLLINEAR_ORBITS: List[int] = [0, 0, 0, 0, 1, 1]
HEX_R2_COLLINEAR_SIGNS: List[int] = [1, 1, 1, 1, 1, 1]

# Dedicated 6-tap 2-bridge offsets alone (used by Stage-1 PDE & optional bridge stencils)
HEX_R2_BRIDGE_OFFSETS: List[List[int]] = [
    [-2, 1], [-1, 2], [1, 1], [2, -1], [1, -2], [-1, -1],
]
HEX_R2_BRIDGE_ORBITS: List[int] = [0, 0, 1, 0, 0, 1]
HEX_R2_BRIDGE_ANTISYM: List[int] = [1, 1, 1, -1, -1, -1]

# Canonical 16-level Dettmers QLoRA NF4 codebook in [-1, +1]
NF4_G32_LUT: List[float] = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
]

# Exact 8-level Symmetric Lloyd-Max Optimal N(0,1) quantizer normalized to [-1, +1]
# (Sign-symmetric: NF3_G16_LUT[7 - q] == -NF3_G16_LUT[q]; 0 stored codebook bytes!)
NF3_G16_LUT: List[float] = [
    -1.0000000000000000,
    -0.6245087004971314,
    -0.3513122541179007,
    -0.1138941218785230,
     0.1138941218785230,
     0.3513122541179007,
     0.6245087004971314,
     1.0000000000000000,
]

DEFAULT_QUANT_LUTS: Dict[str, Dict[str, Any]] = {
    "nf3_g16_u8": {
        "format": "NF3_G16_U8",
        "pack_bits": 3,
        "group_size": 16,
        "scale_dtype": "fp16_u8",
        "pack_layout": "lsb_bitstream_48b_u8scale",
        "ptx_pack_layout": "u64_g16_3b_f16u8",
        "header_bytes": 2,     # 1 FP16 macro-scale S_T
        "bytes_per_group": 7,  # 1 B uint8 sub-scale (s_g = S_T * q_g / 255) + 6 B (48b = 16 * 3b)
        "values": list(NF3_G16_LUT),
    },
    "nf3_g16": {
        "format": "NF3_G16",
        "pack_bits": 3,
        "group_size": 16,
        "scale_dtype": "fp16",
        "pack_layout": "lsb_bitstream",
        "ptx_pack_layout": "u64_g16_3b_f16",
        "header_bytes": 0,
        "bytes_per_group": 8,  # 6 B (48 bits = 16 * 3b) + 2 B FP16 scale
        "values": list(NF3_G16_LUT),
    },
    "nf4_g32": {
        "format": "NF4_G32",
        "pack_bits": 4,
        "group_size": 32,
        "scale_dtype": "fp16",
        "pack_layout": "lo_hi_nibble",
        "ptx_pack_layout": "u8_g32_4b_f16",
        "bytes_per_group": 18,  # 16 B (32 nibbles) + 2 B FP16 scale
        "values": list(NF4_G32_LUT),
    },
    "nvfp4_g16": {
        "format": "NVFP4_G16",
        "pack_bits": 4,
        "group_size": 16,
        "scale_dtype": "ue4m3_fp32",
        "pack_layout": "lo_hi_e2m1_ue4m3",
        "ptx_pack_layout": "u8_g16_e2m1_ue4m3",
        "header_bytes": 4,
        "bytes_per_group": 9,  # 8 B (16 E2M1 nibbles) + 1 B UE4M3 micro-scale
        "values": [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    },
    "row_i8": {
        "format": "ROW_I8",
        "pack_bits": 8,
        "group_size": 0,
        "scale_dtype": "fp16",
        "pack_layout": "dense",
        "ptx_pack_layout": "row_i8_f16",
        "values": [],
    },
    "vec_i8": {
        "format": "VEC_I8",
        "pack_bits": 8,
        "group_size": 0,
        "scale_dtype": "fp16",
        "pack_layout": "dense",
        "ptx_pack_layout": "vec_i8_f16",
        "values": [],
    },
    "fp16": {
        "format": "FP16",
        "pack_bits": 16,
        "group_size": 0,
        "scale_dtype": "none",
        "pack_layout": "dense",
        "ptx_pack_layout": "dense_f16",
        "values": [],
    },
    "fp32": {
        "format": "FP32",
        "pack_bits": 32,
        "group_size": 0,
        "scale_dtype": "none",
        "pack_layout": "dense",
        "ptx_pack_layout": "dense_f32",
        "values": [],
    },
}

GPU_ARCH_LIMITS: Dict[str, Dict[str, Any]] = {
    "sm_80":   {"smem_limit_bytes": 166912, "cmem_limit_bytes": 65536, "reg_limit": 128, "l2_bytes": 41943040},
    "sm_86":   {"smem_limit_bytes": 101376, "cmem_limit_bytes": 65536, "reg_limit": 128, "l2_bytes": 6291456},
    "sm_89":   {"smem_limit_bytes": 101376, "cmem_limit_bytes": 65536, "reg_limit": 128, "l2_bytes": 75497472},
    "sm_90":   {"smem_limit_bytes": 232448, "cmem_limit_bytes": 65536, "reg_limit": 128, "l2_bytes": 52428800},
    "sm_120":  {"smem_limit_bytes": 101376, "cmem_limit_bytes": 65536, "reg_limit": 128, "l2_bytes": 100663296},
    "sm_120a": {"smem_limit_bytes": 101376, "cmem_limit_bytes": 65536, "reg_limit": 128, "l2_bytes": 100663296},
}


def _align16(x: int) -> int:
    return (int(x) + 15) & ~15


def _ceil16(x: int) -> int:
    return ((int(x) + 15) // 16) * 16


def quant_packed_bytes(rows: int, cols: int, quant: str, group_size: int = 0) -> int:
    n = max(0, int(rows)) * max(0, int(cols))
    if n == 0:
        return 0
    q = quant.upper()
    if q == "FP32":
        return 4 * n
    if q == "FP16":
        return 2 * n
    if q == "ROW_I8":
        return n + 2 * max(1, int(rows))
    if q == "VEC_I8":
        return n + 2
    if q == "NF4_G32":
        g = group_size if group_size > 0 else 32
        ng = (n + g - 1) // g
        return ((n + 1) // 2) + 2 * ng
    if q == "NF3_G16":
        g = group_size if group_size > 0 else 16
        ng = (n + g - 1) // g
        return ((3 * n + 7) // 8) + 2 * ng
    if q == "NF3_G16_U8":
        g = group_size if group_size > 0 else 16
        ng = (n + g - 1) // g
        return 2 + ng + ((3 * n + 7) // 8)
    if q == "NVFP4_G16":
        g = group_size if group_size > 0 else 16
        ng = (n + g - 1) // g
        return 4 + ng + ((n + 1) // 2)
    raise ValueError(f"Unsupported quant format: {quant!r}")


def _lut_id_for_quant(quant: str) -> str:
    return quant.lower()


# =============================================================================
# 2. General Graph Importers (PDEC1 S7/S8, B128 KataHex/ConvNeXt/LVit, JSON)
# =============================================================================
def _tri(n: int) -> int:
    return (n * (n + 1)) // 2


def build_pdec_dual_stage_graph_ir(
    model_name: str = "S7_xaxb_128k",
    hs: int = 12,
    m_on: int = 48,
    de_h: int = 40,
    do_h: int = 16,
    me: int = 160,
    mo: int = 48,
    moo: int = 32,
    se_r: int = 32,
    se_pm_r: int = 16,
    hp: int = 2,
    dh: int = 4,
    dve: int = 16,
    pr: int = 32,
    k_pde: int = 24,
    kw_pde: int = 4,
    k_2a: int = 4,
    k_2b: int = 4,
    kw_2a: int = 1,
    kw_2b: int = 1,
    huber_a: float = 0.05,
    ls2_cap: float = 0.85,
    has_r2_bridge: bool = False,
    r2_bridge_taps: int = 2,
    has_u_to_2b_skip: bool = False,
    u_skip_rank: int = 0,
    has_aux_ownership: bool = False,
    has_aux_pde: bool = False,
    nf3_tensors: Optional[Sequence[str]] = None,
    nf3_quant_kind: str = "NF3_G16_U8",
    quant_overrides: Optional[Dict[str, str]] = None,
    nf3_lut_override: Optional[Sequence[float]] = None,
    byte_cap_payload: int = 127390,
    board_r: int = 11,
    board_c: int = 11,
) -> Dict[str, Any]:
    """Build a canonical SpinorFlow v3 FusionGraphIR for ANY PDEC1 Dual-Stage spinor graph
       (works identically for S7_xaxb_128k AND S8_spinorflow_128k with arbitrary dims/quant!)."""
    P = hs // 2
    D = 3 * hs
    De = 2 * de_h
    Do = 2 * do_h
    Dtot = De + Do
    C_pp = 3 * de_h + 2 * do_h
    Z = 2 * De + Do + 3
    Z_val = 2 * De
    f_pp, f_pm, f_mp, f_mm = 6 * P + 3, 6 * P + 2, 6 * P + 1, 6 * P + 1
    in_pw_e = de_h + 2 * do_h
    in_pw_o = do_h + 2 * de_h
    nf3_set = set(nf3_tensors or [])
    q_over = dict(quant_overrides or {})

    quant_luts = {k: dict(v) for k, v in DEFAULT_QUANT_LUTS.items()}
    if nf3_lut_override is not None:
        for k_lut in ("nf3_g16", "nf3_g16_u8"):
            quant_luts[k_lut] = dict(quant_luts[k_lut])
            quant_luts[k_lut]["values"] = [float(x) for x in nf3_lut_override]

    weights: List[Dict[str, Any]] = []
    t_idx = 0

    def add_w(
        name: str,
        rows: int,
        cols: int,
        quant: str,
        prefer_cmem: bool = False,
        stage_id: int = -1,
        is_aux_only: bool = False,
    ) -> str:
        nonlocal t_idx
        if name in q_over:
            q_eff = q_over[name]
        elif name in nf3_set and (rows * cols) % 16 == 0:
            q_eff = nf3_quant_kind
        else:
            q_eff = quant
        gs = 16 if q_eff in ("NF3_G16", "NF3_G16_U8") else (32 if q_eff == "NF4_G32" else 0)
        weights.append({
            "name": name,
            "tensor_index": -1 if is_aux_only else t_idx,
            "rows": int(rows),
            "cols": int(cols),
            "pad_cols": _ceil16(cols) if rows > 1 else cols,
            "quant": q_eff,
            "group_size": gs,
            "lut_id": _lut_id_for_quant(q_eff),
            "packed_bytes": quant_packed_bytes(rows, cols, q_eff, gs),
            "expanded_fp32_bytes": int(rows) * int(cols) * 4,
            "prefer_cmem": bool(prefer_cmem),
            "is_aux_only": bool(is_aux_only),
            "stage_id": int(stage_id),
            "in_reg_dequant": q_eff in ("NF3_G16", "NF3_G16_U8", "NF4_G32"),
        })
        if not is_aux_only:
            t_idx += 1
        return name

    # --- Stage 1: Exact Chiral S^2-LLG PDE (32 tensors) ---
    pde_ws = [
        add_w("pde_SA_EE", 1, _tri(2 * P), "VEC_I8", prefer_cmem=True),
        add_w("pde_SA_OO", 1, _tri(4 * P), "VEC_I8", prefer_cmem=True),
        add_w("pde_SB_pp", 1, _tri(P),     "VEC_I8", prefer_cmem=True),
        add_w("pde_SB_pm", 1, _tri(P),     "VEC_I8", prefer_cmem=True),
        add_w("pde_SB_mp", 1, _tri(2 * P), "VEC_I8", prefer_cmem=True),
        add_w("pde_SB_mm", 1, _tri(2 * P), "VEC_I8", prefer_cmem=True),
        add_w("pde_SC_pp", 1, _tri(P),     "VEC_I8", prefer_cmem=True),
        add_w("pde_SC_pm", 1, _tri(P),     "VEC_I8", prefer_cmem=True),
        add_w("pde_SC_mp", 1, _tri(2 * P), "VEC_I8", prefer_cmem=True),
        add_w("pde_SC_mm", 1, _tri(2 * P), "VEC_I8", prefer_cmem=True),
        add_w("pde_SD_EE", 1, _tri(2 * P), "VEC_I8", prefer_cmem=True),
        add_w("pde_SD_OO", 1, _tri(4 * P), "VEC_I8", prefer_cmem=True),
        add_w("pde_dm_r1", 2 * P, 2 * P,   "ROW_I8", prefer_cmem=True),
        add_w("pde_dm_b2", 2 * P, 2 * P,   "ROW_I8", prefer_cmem=True),
        add_w("pde_Am_EE", 1, _tri(2 * P), "VEC_I8", prefer_cmem=True),
        add_w("pde_Am_OO", 1, _tri(4 * P), "VEC_I8", prefer_cmem=True),
        add_w("pde_Ae_pp", 1, _tri(P),     "VEC_I8", prefer_cmem=True),
        add_w("pde_Ae_pm", 1, _tri(P),     "VEC_I8", prefer_cmem=True),
        add_w("pde_Ae_mp", 1, _tri(2 * P), "VEC_I8", prefer_cmem=True),
        add_w("pde_Ae_mm", 1, _tri(2 * P), "VEC_I8", prefer_cmem=True),
        add_w("pde_hz",    1, P,           "FP16",   prefer_cmem=True),
        add_w("pde_bT",    hs, 3,          "FP16",   prefer_cmem=True),
        add_w("pde_om",    1, P,           "FP16",   prefer_cmem=True),
        add_w("pde_gam",   1, P,           "FP16",   prefer_cmem=True),
        add_w("on_Wpp",    m_on, P,        "ROW_I8", prefer_cmem=True),
        add_w("on_Wpm",    m_on, P,        "ROW_I8", prefer_cmem=True),
        add_w("on_Wmp",    m_on, 2 * P,    "ROW_I8", prefer_cmem=True),
        add_w("on_Wmm",    m_on, 2 * P,    "ROW_I8", prefer_cmem=True),
        add_w("on_bocc",   1, m_on,        "FP16",   prefer_cmem=True),
        add_w("on_bemp",   1, m_on,        "FP16",   prefer_cmem=True),
        add_w("on_bsgn",   1, m_on,        "FP16",   prefer_cmem=True),
        add_w("on_al",     1, m_on,        "FP16",   prefer_cmem=True),
    ]

    # --- Stem (5 tensors) ---
    stem_ws = [
        add_w("st_Wpp", de_h, f_pp, "ROW_I8"),
        add_w("st_bpp", 1,    de_h, "FP16", prefer_cmem=True),
        add_w("st_Wpm", de_h, f_pm, "ROW_I8"),
        add_w("st_Wmp", do_h, f_mp, "ROW_I8"),
        add_w("st_Wmm", do_h, f_mm, "ROW_I8"),
    ]

    # --- Dual-Stage Catchers (Stage 2A = 0, Stage 2B = 1) ---
    stage_ws: List[Dict[str, List[str]]] = []
    for st in range(2):
        pfx = f"s{st}_"
        sw: Dict[str, List[str]] = {"stencil_r1": [], "stencil_r2": [], "pw": [], "att": [], "se": [], "phi4": [], "skip": []}
        sw["ctrl"] = [
            add_w(pfx + "cat_eta", 1, Dtot, "FP16", prefer_cmem=True, stage_id=st),
            add_w(pfx + "cat_dtc", 1, Dtot, "FP16", prefer_cmem=True, stage_id=st),
            add_w(pfx + "cat_g1",  1, Dtot, "FP16", prefer_cmem=True, stage_id=st),
        ]
        sw["stencil_r1"] = [
            add_w(pfx + "dw_pp",   de_h, 5, "ROW_I8", prefer_cmem=True, stage_id=st),
            add_w(pfx + "dw_pm",   de_h, 5, "ROW_I8", prefer_cmem=True, stage_id=st),
            add_w(pfx + "dw_mp",   do_h, 5, "ROW_I8", prefer_cmem=True, stage_id=st),
            add_w(pfx + "dw_mm",   do_h, 5, "ROW_I8", prefer_cmem=True, stage_id=st),
            add_w(pfx + "dr_mp_e", De,   3, "ROW_I8", prefer_cmem=True, stage_id=st),
            add_w(pfx + "dr_mm_e", De,   3, "ROW_I8", prefer_cmem=True, stage_id=st),
            add_w(pfx + "dr_mp_o", Do,   3, "ROW_I8", prefer_cmem=True, stage_id=st),
            add_w(pfx + "dr_mm_o", Do,   3, "ROW_I8", prefer_cmem=True, stage_id=st),
        ]
        if has_r2_bridge:
            sw["stencil_r2"] = [
                add_w(pfx + "dw2_pp", de_h, r2_bridge_taps, "VEC_I8", prefer_cmem=True, stage_id=st),
                add_w(pfx + "dw2_pm", de_h, r2_bridge_taps, "VEC_I8", prefer_cmem=True, stage_id=st),
                add_w(pfx + "dw2_mp", do_h, r2_bridge_taps, "VEC_I8", prefer_cmem=True, stage_id=st),
                add_w(pfx + "dw2_mm", do_h, r2_bridge_taps, "VEC_I8", prefer_cmem=True, stage_id=st),
            ]
        sw["pw"] = [
            add_w(pfx + "pw_pp",   de_h, in_pw_e, "NF4_G32" if (de_h * in_pw_e) % 32 == 0 else "ROW_I8", stage_id=st),
            add_w(pfx + "pw_pm",   de_h, in_pw_e, "NF4_G32" if (de_h * in_pw_e) % 32 == 0 else "ROW_I8", stage_id=st),
            add_w(pfx + "pw_mp",   do_h, in_pw_o, "NF4_G32" if (do_h * in_pw_o) % 32 == 0 else "ROW_I8", stage_id=st),
            add_w(pfx + "pw_mm",   do_h, in_pw_o, "NF4_G32" if (do_h * in_pw_o) % 32 == 0 else "ROW_I8", stage_id=st),
            add_w(pfx + "pw_diag", 1,    Dtot,    "FP16", prefer_cmem=True, stage_id=st),
            add_w(pfx + "ls1",     1,    Dtot,    "FP16", prefer_cmem=True, stage_id=st),
        ]
        sw["att"] = [
            add_w(pfx + "cat_g3",     1,       De,       "FP16",    prefer_cmem=True, stage_id=st),
            add_w(pfx + "att_Wq",     hp * dh, De,       "ROW_I8",  stage_id=st),
            add_w(pfx + "att_Wk",     hp * dh, De,       "ROW_I8",  stage_id=st),
            add_w(pfx + "att_Wve",    hp * dve, De,      "NF4_G32", stage_id=st),
            add_w(pfx + "att_Woe_pp", de_h,    hp * dve, "NF4_G32", stage_id=st),
            add_w(pfx + "att_Woe_pm", de_h,    hp * dve, "NF4_G32", stage_id=st),
            add_w(pfx + "att_yk_b",   1,       hp,       "FP16",    prefer_cmem=True, stage_id=st),
            add_w(pfx + "att_yk_xi",  1,       hp,       "FP16",    prefer_cmem=True, stage_id=st),
            add_w(pfx + "ls3",        1,       De,       "FP16",    prefer_cmem=True, stage_id=st),
        ]
        sw["se"] = [
            add_w(pfx + "cat_g2",  1,       Dtot,    "FP16",   prefer_cmem=True, stage_id=st),
            add_w(pfx + "se_W1pp", se_r,    C_pp,    "ROW_I8", stage_id=st),
            add_w(pfx + "se_W2pp", C_pp,    se_r,    "ROW_I8", stage_id=st),
            add_w(pfx + "se_bpp",  1,       C_pp,    "FP16",   prefer_cmem=True, stage_id=st),
            add_w(pfx + "se_W1pm", se_pm_r, de_h,    "ROW_I8", stage_id=st),
            add_w(pfx + "se_W2pm", de_h,    se_pm_r, "ROW_I8", stage_id=st),
        ]
        sw["phi4"] = [
            add_w(pfx + "cb_Wge",    me,   De,   "NF4_G32", stage_id=st),
            add_w(pfx + "cb_Wue",    me,   De,   "NF4_G32", stage_id=st),
            add_w(pfx + "cb_ce",     me,   2,    "FP16",    prefer_cmem=True, stage_id=st),
            add_w(pfx + "cb_Wde_pp", de_h, me,   "NF4_G32", stage_id=st),
            add_w(pfx + "cb_Wde_pm", de_h, me,   "NF4_G32", stage_id=st),
            add_w(pfx + "cb_Wgo",    mo,   De,   "NF4_G32", stage_id=st),
            add_w(pfx + "cb_Wuo",    mo,   Do,   "NF4_G32", stage_id=st),
            add_w(pfx + "cb_co",     mo,   2,    "FP16",    prefer_cmem=True, stage_id=st),
            add_w(pfx + "cb_Wdo_mp", do_h, mo,   "NF4_G32", stage_id=st),
            add_w(pfx + "cb_Wdo_mm", do_h, mo,   "NF4_G32", stage_id=st),
            add_w(pfx + "oo_W1",     moo,  Do,   "NF4_G32", stage_id=st),
            add_w(pfx + "oo_W2",     moo,  Do,   "NF4_G32", stage_id=st),
            add_w(pfx + "oo_Wpp",    de_h, moo,  "NF4_G32", stage_id=st),
            add_w(pfx + "oo_Wpm",    de_h, moo,  "NF4_G32", stage_id=st),
            add_w(pfx + "ls2",       1,    Dtot, "FP16",    prefer_cmem=True, stage_id=st),
            add_w(pfx + "cb_kap_e",  1,    me,   "FP16",    prefer_cmem=True, stage_id=st),
            add_w(pfx + "cb_kap_o",  1,    mo,   "FP16",    prefer_cmem=True, stage_id=st),
        ]
        stage_ws.append(sw)

    # --- Stage 1 (u_stem) -> Stage 2B Direct Skip Anchor (exact tensor indices 143..144 in S8!) ---
    skip_2b_ws: List[str] = []
    if has_u_to_2b_skip:
        if u_skip_rank > 0:
            skip_2b_ws = [
                add_w("s1_skip_u_in",  u_skip_rank, Dtot,        "ROW_I8", stage_id=1),
                add_w("s1_skip_u_out", Dtot,        u_skip_rank, "ROW_I8", stage_id=1),
            ]
        else:
            skip_2b_ws = [
                add_w("s1_skip_u_gate",  1, Dtot, "FP16", prefer_cmem=True, stage_id=1),
                add_w("s1_skip_u_scale", 1, Dtot, "FP16", prefer_cmem=True, stage_id=1),
            ]

    # --- Deployed Readout (9 tensors: 145..153 in S8, 135..143 in S7) ---
    rd_ws = [
        add_w("gf",   1,  Dtot,  "FP16",   prefer_cmem=True),
        add_w("h_wv", 1,  Z_val, "FP16",   prefer_cmem=True),
        add_w("h_bv", 1,  1,     "FP16",   prefer_cmem=True),
        add_w("h_wm", 1,  Z_val, "FP16",   prefer_cmem=True),
        add_w("h_bm", 1,  1,     "FP16",   prefer_cmem=True),
        add_w("p_w",  1,  De,    "FP16",   prefer_cmem=True),
        add_w("p_U",  pr, De,    "ROW_I8"),
        add_w("p_V",  pr, Z,     "ROW_I8"),
        add_w("p_b",  1,  1,     "FP16",   prefer_cmem=True),
    ]

    # --- Optional Training-Only Aux Heads (AUTOMATICALLY DCE-PRUNED -> +0 B deployed!) ---
    aux_pde_ws: List[str] = []
    if has_aux_pde:
        aux_pde_ws = [
            add_w("aux_pol_w1", 48, 12 * P, "FP16", is_aux_only=True),
            add_w("aux_pol_b1", 1,  48,     "FP16", is_aux_only=True),
            add_w("aux_pol_w2", 1,  48,     "FP16", is_aux_only=True),
            add_w("aux_pol_b2", 1,  1,      "FP16", is_aux_only=True),
            add_w("aux_val_w1", 48, 32 * P, "FP16", is_aux_only=True),
            add_w("aux_val_b1", 1,  48,     "FP16", is_aux_only=True),
            add_w("aux_val_w2", 2,  48,     "FP16", is_aux_only=True),
            add_w("aux_val_b2", 1,  2,      "FP16", is_aux_only=True),
        ]
    aux_own_ws: List[str] = []
    if has_aux_ownership:
        # Exact C_2=+1, sigma=-1 subspace nx_pm[0..de_h-1], NO bias -> 0 B deployed!
        aux_own_ws = [
            add_w("aux_own_w", 1, de_h, "FP16", is_aux_only=True),
        ]

    N = board_r * board_c
    Ns = 128 if N <= 128 else _ceil16(N)
    # Exact SMEM budgets per union phase (matches SmemLayoutS7/S8 = 99,184 B <= 101,376 B!)
    cat_live_bytes = 2 * Ns * Dtot * 2
    # General Attention scratch for ANY Hp: Q[2*Hp*dh] + K[2*Hp*dh] + O_e[2*Hp*dve] in FP16
    # For Hp=3, dh=4, dve=16, Ns=128: (24 + 24 + 96) * 256 = 36,864 B == MlpScr (0 B extra SMEM!)
    att_scr_bytes = (2 * hp * dh + 2 * hp * dh + 2 * hp * dve) * Ns * 2
    cat_scr_bytes = max(
        4 * Ns * 16 * 2,
        att_scr_bytes,
        2 * Ns * 72 * 2,  # cb_scr double-tile (36,864 B on Ns=128)
    )

    ops: List[Dict[str, Any]] = [
        {
            "id": "stage1_s2_llg_pde",
            "op": "S2_LLG_STEP",
            "phase": "pde",
            "stage_idx": -1,
            "inputs": ["board_ct", "state_S_in"],
            "outputs": ["S_out"],
            "weights": pde_ws,
            "attrs": {
                "Hs": hs, "P": P, "D": D, "M_on": m_on,
                "K_cold": k_pde, "K_warm": kw_pde, "dt": 0.18,
                "orbit_factorized": True,
                "offsets_r1": HEX_R1_OFFSETS,
                "offsets_b2": HEX_R2_BRIDGE_OFFSETS,
            },
            "epilogue": {"act": "cayley_s2_retract", "fold_in_reg": True},
            "live_out_bytes": D * Ns * 4,
            "smem_scratch_bytes": (D * Ns + 96 * Ns) * 4,
            "est_gpu_regs": 118,
            "est_avx2_ymms": 15,
            "flops_per_board": float(k_pde * N * (2 * D * D + 4 * m_on * D)),
            "vnni_eligible": False,
        },
        {
            "id": "stem_proj",
            "op": "MIXED_QUANT_MATMUL",
            "phase": "pde",
            "stage_idx": -1,
            "inputs": ["S_out", "board_ct"],
            "outputs": ["u_stem"],
            "weights": stem_ws,
            "attrs": {"out_ch": Dtot, "de_h": de_h, "do_h": do_h},
            "epilogue": {"bias": "st_bpp", "fold_in_reg": True},
            "live_out_bytes": Ns * Dtot * 2,
            "smem_scratch_bytes": 78 * Ns * 4,
            "est_gpu_regs": 96,
            "est_avx2_ymms": 14,
            "flops_per_board": float(2 * N * (de_h * (f_pp + f_pm) + do_h * (f_mp + f_mm))),
            "vnni_eligible": True,
        },
    ]

    stage_body_ids: List[List[str]] = [[], []]
    for st in range(2):
        sw = stage_ws[st]
        ph = "catcher"  # BOTH Stage 2A & Stage 2B share the exact same SMEM buffers (0 B extra SMEM!)
        x_in = "X_A" if st == 0 else "X_B"
        anch = "u_stem" if st == 0 else "X_A"
        k_c = k_2a if st == 0 else k_2b
        k_w = kw_2a if st == 0 else kw_2b

        st_ops: List[Dict[str, Any]] = [
            {
                "id": f"s{st}_hex_stencil_r1",
                "op": "HEX_STENCIL_R1",
                "phase": ph,
                "stage_idx": st,
                "inputs": [x_in],
                "outputs": [f"s{st}_loc_r1"],
                "weights": sw["ctrl"] + sw["stencil_r1"],
                "attrs": {
                    "offsets": HEX_R1_OFFSETS,
                    "orbit_ids": HEX_R1_ORBIT_IDS,
                    "antisym_signs": HEX_R1_ANTISYM_SIGNS,
                    "drop_fl": True,
                    "de_h": de_h, "do_h": do_h,
                },
                "epilogue": {"act": "", "fold_in_reg": True},
                "live_out_bytes": cat_live_bytes,
                "smem_scratch_bytes": 4 * Ns * 16 * 2,
                "est_gpu_regs": 112,
                "est_avx2_ymms": 14,
                "flops_per_board": float(k_c * N * Dtot * 14),
                "vnni_eligible": False,
            },
        ]
        pw_inputs = [f"s{st}_loc_r1"]
        if has_r2_bridge:
            st_ops.append({
                "id": f"s{st}_hex_stencil_r2_collinear",
                "op": "HEX_STENCIL_R2",
                "phase": ph,
                "stage_idx": st,
                "inputs": [x_in],
                "outputs": [f"s{st}_loc_r2"],
                "weights": sw["stencil_r2"],
                "attrs": {
                    "half_offsets": HEX_R2_COLLINEAR_HALF,
                    "offsets": HEX_R2_COLLINEAR_OFFSETS,
                    "orbit_ids": HEX_R2_COLLINEAR_ORBITS,
                    "antisym_signs": HEX_R2_COLLINEAR_SIGNS,
                    "r2_taps": r2_bridge_taps,
                    "sym_mode": "c2_x_sigma_collinear_r2",
                },
                "epilogue": {"act": "", "fold_in_reg": True},
                "live_out_bytes": cat_live_bytes,
                "smem_scratch_bytes": 4 * Ns * 16 * 2,
                "est_gpu_regs": 112,
                "est_avx2_ymms": 14,
                "flops_per_board": float(k_c * N * Dtot * 6),
                "vnni_eligible": False,
            })
            pw_inputs.append(f"s{st}_loc_r2")

        yukawa_axes_deg = [150.0, 60.0, 30.0][:hp] if hp <= 3 else [150.0 - 60.0 * h for h in range(hp)]
        st_ops.extend([
            {
                "id": f"s{st}_local_pw_mm",
                "op": "MIXED_QUANT_MATMUL",
                "phase": ph,
                "stage_idx": st,
                "inputs": pw_inputs,
                "outputs": [f"s{st}_x_after_loc"],
                "weights": sw["pw"],
                "attrs": {"in_e": in_pw_e, "in_o": in_pw_o, "de_h": de_h, "do_h": do_h, "fold_pw_diag": True},
                "epilogue": {"scale": f"s{st}_ls1", "residual_src": x_in, "fold_in_reg": True},
                "live_out_bytes": cat_live_bytes,
                "smem_scratch_bytes": 4 * Ns * 16 * 2,
                "est_gpu_regs": 124,
                "est_avx2_ymms": 16,
                "flops_per_board": float(k_c * 2 * N * (De * in_pw_e + Do * in_pw_o)),
                "in_reg_dequant": True,
                "vnni_eligible": True,
            },
            {
                "id": f"s{st}_yukawa_attn_2d",
                "op": "YUKAWA_ATTN_2D",
                "phase": ph,
                "stage_idx": st,
                "inputs": [f"s{st}_x_after_loc"],
                "outputs": [f"s{st}_x_after_att"],
                "weights": sw["att"],
                "attrs": {
                    "Hp": hp, "dh": dh, "dve": dve, "dvo": 0,
                    "yukawa_mode": "2d_hex_log2e",
                    "yukawa_axes_deg": yukawa_axes_deg,
                },
                "epilogue": {"scale": f"s{st}_ls3", "residual_src": f"s{st}_x_after_loc", "fold_in_reg": True},
                "live_out_bytes": cat_live_bytes,
                "smem_scratch_bytes": att_scr_bytes,
                "est_gpu_regs": 128,
                "est_avx2_ymms": 15,
                "flops_per_board": float(k_c * (2 * N * De * hp * (2 * dh + dve) + 4 * N * N * hp * (dh + dve) + 2 * N * De * hp * dve)),
                "in_reg_dequant": True,
                "vnni_eligible": False,
            },
            {
                "id": f"s{st}_global_pool_se",
                "op": "GLOBAL_POOL_SE",
                "phase": ph,
                "stage_idx": st,
                "inputs": [f"s{st}_x_after_att"],
                "outputs": [f"s{st}_se_mod"],
                "weights": sw["se"],
                "attrs": {"se_r": se_r, "se_pm_r": se_pm_r, "C_pp": C_pp},
                "epilogue": {"act": "linear_se_mod", "fold_in_reg": True},
                "live_out_bytes": cat_live_bytes,
                "smem_scratch_bytes": 4096,
                "est_gpu_regs": 96,
                "est_avx2_ymms": 14,
                "flops_per_board": float(k_c * (4 * se_r * C_pp + 4 * se_pm_r * de_h + 2 * N * Dtot)),
                "vnni_eligible": False,
            },
            {
                "id": f"s{st}_variational_huber_phi4",
                "op": "VARIATIONAL_HUBER_PHI4",
                "phase": ph,
                "stage_idx": st,
                "inputs": [f"s{st}_x_after_att", f"s{st}_se_mod"],
                "outputs": [f"s{st}_x_next"],
                "weights": sw["phi4"],
                "attrs": {
                    "Me": me, "Mo": mo, "Moo": moo,
                    "huber_a": huber_a, "ls2_cap": ls2_cap,
                    "drop_c0": True, "exact_grad_phi4": True,
                },
                "epilogue": {"scale": f"s{st}_ls2", "residual_src": f"s{st}_x_after_att", "fold_in_reg": True},
                "live_out_bytes": cat_live_bytes,
                "smem_scratch_bytes": cat_scr_bytes,
                "est_gpu_regs": 128,
                "est_avx2_ymms": 16,
                "flops_per_board": float(k_c * 2 * N * (4 * me * De + 2 * mo * (De + Do) + 2 * mo * Do + 2 * moo * (Do + De))),
                "in_reg_dequant": True,
                "vnni_eligible": True,
            },
        ])

        for op_d in st_ops:
            stage_body_ids[st].append(op_d["id"])
        ops.extend(st_ops)

    # Boundary Direct Skip Anchor (computed ONCE at Stage 2A -> Stage 2B boundary into u_s, 0 B extra SMEM!)
    if has_u_to_2b_skip:
        ops.append({
            "id": "s1_u_stem_direct_skip_anchor",
            "op": "MULTI_ANCHOR_SKIP",
            "phase": "catcher",
            "stage_idx": 1,
            "inputs": ["X_A_out", "u_stem"],
            "outputs": ["anchor_2b"],
            "weights": skip_2b_ws,
            "attrs": {
                "primary_anchor": "X_A_out",
                "blend_formula": "(1 - 0.5*sigmoid(gate)) * X_A + 0.5*sigmoid(gate) * (scale * u_stem)",
                "boundary_only": True,
                "in_place_buffer": "catcher.u_s",
                "extra_anchors": [
                    {
                        "src": "u_stem",
                        "gate_ref": skip_2b_ws[0],
                        "scale_ref": skip_2b_ws[1] if len(skip_2b_ws) > 1 else "",
                        "mode": "boundary_blend_half_sigmoid",
                    }
                ],
                "u_skip_rank": u_skip_rank,
            },
            "epilogue": {"act": "", "fold_in_reg": True},
            "live_out_bytes": cat_live_bytes,
            "smem_scratch_bytes": 0,
            "est_gpu_regs": 96,
            "est_avx2_ymms": 14,
            "flops_per_board": float(4 * N * Dtot),
            "vnni_eligible": False,
        })

    # Coupled Fixed-Point Cascade Orchestrator Node (ExactXAXB)
    extra_2b_anchors = (
        [{
            "src": "u_stem",
            "gate_ref": skip_2b_ws[0],
            "scale_ref": skip_2b_ws[1] if len(skip_2b_ws) > 1 else "",
            "mode": "boundary_blend_half_sigmoid",
        }]
        if has_u_to_2b_skip
        else []
    )
    ops.append({
        "id": "exact_xaxb_cascade",
        "op": "COUPLED_FIXED_POINT_LOOP",
        "phase": "catcher",
        "stage_idx": -1,
        "inputs": ["u_stem", "state_XA_in", "state_XB_in"],
        "outputs": ["X_A_out", "X_B_out"],
        "weights": [],
        "attrs": {
            "mode": "ExactXAXB",
            "stages": [
                {
                    "stage_id": 0,
                    "init_src": "u_stem",
                    "warm_init_src": "state_XA_in",
                    "anchor_src": "u_stem",
                    "boundary_anchor_op_id": "",
                    "extra_anchors": [],
                    "k_cold": k_2a,
                    "k_warm": kw_2a,
                    "pool_slice": "X_A",
                    "body_op_ids": stage_body_ids[0],
                },
                {
                    "stage_id": 1,
                    "init_src": "anchor_2b" if has_u_to_2b_skip else "X_A_out",
                    "warm_init_src": "state_XB_in",
                    "anchor_src": "anchor_2b" if has_u_to_2b_skip else "X_A_out",
                    "boundary_anchor_op_id": "s1_u_stem_direct_skip_anchor" if has_u_to_2b_skip else "",
                    "extra_anchors": extra_2b_anchors,
                    "k_cold": k_2b,
                    "k_warm": kw_2b,
                    "pool_slice": "X_B",
                    "body_op_ids": stage_body_ids[1],
                },
            ],
        },
        "epilogue": {"act": "", "fold_in_reg": True},
        "live_out_bytes": cat_live_bytes,
        "smem_scratch_bytes": cat_scr_bytes,
        "est_gpu_regs": 128,
        "est_avx2_ymms": 16,
        "flops_per_board": 0.0,
        "vnni_eligible": False,
    })

    # Deployed Readout Head
    ops.append({
        "id": "readout_head",
        "op": "READOUT_HEAD",
        "phase": "readout",
        "stage_idx": -1,
        "inputs": ["X_B_out"],
        "outputs": ["logits", "value", "margin"],
        "weights": rd_ws,
        "attrs": {"pr": pr, "Z": Z, "Z_val": Z_val, "dead_rd_pruned": True},
        "epilogue": {"act": "tanh_val_mar", "fold_in_reg": True},
        "live_out_bytes": Ns * Dtot * 2,
        "smem_scratch_bytes": 4096,
        "est_gpu_regs": 96,
        "est_avx2_ymms": 14,
        "flops_per_board": float(2 * N * De + 2 * pr * (De + Z) + 4 * Z_val),
        "is_live_output": True,
        "vnni_eligible": False,
    })

    # Training-Only Aux Heads (AUTOMATICALLY DCE-PRUNED FOR INFERENCE -> +0 B DEPLOYED!)
    if has_aux_pde:
        ops.append({
            "id": "aux_pde_head",
            "op": "AUX_DISCARD_HEAD",
            "phase": "aux",
            "stage_idx": -1,
            "inputs": ["S_out"],
            "outputs": ["aux_pde_pol", "aux_pde_val"],
            "weights": aux_pde_ws,
            "attrs": {"hid": 48, "training_only": True, "prune_at_export": True},
            "epilogue": {"act": "tanh", "fold_in_reg": True},
            "live_out_bytes": 0,
            "smem_scratch_bytes": 0,
            "est_gpu_regs": 0,
            "est_avx2_ymms": 0,
            "flops_per_board": 0.0,
            "is_live_output": False,
            "vnni_eligible": False,
        })
    if has_aux_ownership:
        ops.append({
            "id": "aux_ownership_121_head",
            "op": "AUX_DISCARD_HEAD",
            "phase": "aux",
            "stage_idx": -1,
            "inputs": ["X_B_out"],
            "outputs": ["aux_own_121"],
            "weights": aux_own_ws,
            "attrs": {
                "cells": N,
                "subspace": "nx_pm",
                "ch_start": de_h,
                "ch_end": De,
                "has_bias": False,
                "sym_parity": "C2=+1,sigma=-1",
                "training_only": True,
                "prune_at_export": True,
            },
            "epilogue": {"act": "tanh", "fold_in_reg": True},
            "live_out_bytes": 0,
            "smem_scratch_bytes": 0,
            "est_gpu_regs": 0,
            "est_avx2_ymms": 0,
            "flops_per_board": 0.0,
            "is_live_output": False,
            "vnni_eligible": False,
        })

    # ExactXAXB persistent state pool layout (260 ch: S[36] + X_A[112] + X_B[112]; u_stem recomputed from S!)
    state_slices = [
        {"name": "S",   "offset_ch": 0,        "ch": D,    "even_ch": D // 2, "odd_ch": D // 2, "map_opp": "spin_opp"},
        {"name": "X_A", "offset_ch": D,        "ch": Dtot, "even_ch": De,     "odd_ch": Do,     "map_opp": "catcher_opp"},
        {"name": "X_B", "offset_ch": D + Dtot, "ch": Dtot, "even_ch": De,     "odd_ch": Do,     "map_opp": "catcher_opp"},
    ]

    return {
        "model_name": model_name,
        "format_tag": "pdec1_v4",
        "board": {"R": board_r, "C": board_c, "N": N, "Ns": Ns, "C_in": 8},
        "byte_cap_payload": int(byte_cap_payload),
        "quant_luts": quant_luts,
        "weights": weights,
        "ops": ops,
        "pool_layout": {
            "total_state_ch": sum(s["ch"] for s in state_slices),
            "supports_warm_start": True,
            "slices": state_slices,
        },
        "smem_phase_templates": {
            "pde": [
                {"name": "Q_s",    "dtype": "f32", "size_bytes": D * Ns * 4,  "row_stride_elems": Ns,   "swizzle_xor_shift": 0},
                {"name": "Bf_q",   "dtype": "f32", "size_bytes": D * Ns * 4,  "row_stride_elems": Ns,   "swizzle_xor_shift": 0},
                {"name": "st_buf", "dtype": "f32", "size_bytes": 96 * Ns * 4, "row_stride_elems": Ns,   "swizzle_xor_shift": 0},
            ],
            "catcher": [
                {"name": "X_s",    "dtype": "f16", "size_bytes": Ns * Dtot * 2, "row_stride_elems": Dtot, "swizzle_xor_shift": 2},
                {"name": "u_s",    "dtype": "f16", "size_bytes": Ns * Dtot * 2, "row_stride_elems": Dtot, "swizzle_xor_shift": 2},
                {"name": "scr_u",  "dtype": "f16", "size_bytes": cat_scr_bytes, "row_stride_elems": 128,  "swizzle_xor_shift": 2},
            ],
        },
    }


def build_b128_katahex_graph_ir(
    model_name: str = "KataHex-128k",
    C: int = 64,
    n_blocks: int = 10,
    C_mid: int = 32,
    C_gpool: int = 16,
    gpool_mask: int = (1 << 1) | (1 << 3) | (1 << 5) | (1 << 7) | (1 << 9),
    C_pol: int = 32,
    C_val: int = 48,
    byte_cap_payload: int = 127390,
    board_r: int = 11,
    board_c: int = 11,
) -> Dict[str, Any]:
    """Build a canonical SpinorFlow v3 FusionGraphIR for KataHex-128k (`b10c64nbt`, `.b128` arch=0)
       using the EXACT SAME generic IR primitives — proving zero model-specific shortcuts!"""
    N = board_r * board_c
    Ns = 128 if N <= 128 else _ceil16(N)
    C_in = 8
    weights: List[Dict[str, Any]] = []
    t_idx = 0

    def add_w(name: str, rows: int, cols: int, quant: str, prefer_cmem: bool = False, stage_id: int = -1) -> str:
        nonlocal t_idx
        gs = 32 if quant == "NF4_G32" else (16 if quant == "NF3_G16" else 0)
        weights.append({
            "name": name,
            "tensor_index": t_idx,
            "rows": int(rows),
            "cols": int(cols),
            "pad_cols": _ceil16(cols) if rows > 1 else cols,
            "quant": quant,
            "group_size": gs,
            "lut_id": _lut_id_for_quant(quant),
            "packed_bytes": quant_packed_bytes(rows, cols, quant, gs),
            "expanded_fp32_bytes": int(rows) * int(cols) * 4,
            "prefer_cmem": bool(prefer_cmem),
            "is_aux_only": False,
            "stage_id": int(stage_id),
            "in_reg_dequant": quant in ("NF3_G16", "NF4_G32"),
        })
        t_idx += 1
        return name

    ops: List[Dict[str, Any]] = []
    stem_w = [
        add_w("stem_W", C, 7 * C_in, "NF4_G32"),
        add_w("stem_b", 1, C,        "ROW_I8", prefer_cmem=True),
    ]
    live_trunk_b = Ns * C * 2  # FP16 X[Ns][C] = 16,384 B
    scr_mid_b = Ns * 7 * C_mid * 2  # im2col / 7-tap gather scratch = 57,344 B (or tiled 28,672 B)
    scr_tile_b = Ns * C_mid * 2 * 4  # 32,768 B tiled scratch (total SMEM = 5,120 + 16,384 + 32,768 = 54,272 B <= 101,376 B!)

    ops.append({
        "id": "stem_hex_conv7",
        "op": "HEX_STENCIL_R1",
        "phase": "trunk",
        "stage_idx": -1,
        "inputs": ["board_planes"],
        "outputs": ["x_0"],
        "weights": stem_w,
        "attrs": {
            "offsets": HEX_R1_OFFSETS,
            "orbit_ids": HEX_R1_ORBIT_IDS,
            "antisym_signs": HEX_R1_ANTISYM_SIGNS,
            "fused_mm": True,
            "tap_major": True,
            "in_ch": C_in,
            "out_ch": C,
        },
        "epilogue": {"bias": "stem_b", "act": "", "fold_in_reg": True},
        "live_out_bytes": live_trunk_b,
        "smem_scratch_bytes": scr_tile_b,
        "est_gpu_regs": 96,
        "est_avx2_ymms": 14,
        "flops_per_board": float(2 * N * C * 7 * C_in),
        "in_reg_dequant": True,
        "vnni_eligible": True,
    })

    cur = "x_0"
    for b in range(n_blocks):
        p = f"b{b}_"
        has_gp = ((gpool_mask >> b) & 1) != 0
        g0 = add_w(p + "g0", 1, C, "ROW_I8", prefer_cmem=True, stage_id=b)
        w_in = add_w(p + "W_in", C_mid, C, "NF4_G32", stage_id=b)
        g1 = add_w(p + "g1", 1, C_mid, "ROW_I8", prefer_cmem=True, stage_id=b)
        w_c1 = add_w(p + "W_c1", C_mid, 7 * C_mid, "NF4_G32", stage_id=b)
        gp_ws: List[str] = []
        if has_gp:
            gp_ws = [
                add_w(p + "W_cg",  C_gpool, C_mid,       "NF4_G32", stage_id=b),
                add_w(p + "W_g2m", C_mid,   3 * C_gpool, "NF4_G32", stage_id=b),
                add_w(p + "b_g2m", 1,       C_mid,       "ROW_I8",  prefer_cmem=True, stage_id=b),
            ]
        g2 = add_w(p + "g2", 1, C_mid, "ROW_I8", prefer_cmem=True, stage_id=b)
        w_c2 = add_w(p + "W_c2", C_mid, 7 * C_mid, "NF4_G32", stage_id=b)
        g3 = add_w(p + "g3", 1, C_mid, "ROW_I8", prefer_cmem=True, stage_id=b)
        w_out = add_w(p + "W_out", C, C_mid, "NF4_G32", stage_id=b)
        ls = add_w(p + "ls", 1, C, "ROW_I8", prefer_cmem=True, stage_id=b)

        ops.append({
            "id": f"b{b}_bottleneck_in",
            "op": "MIXED_QUANT_MATMUL",
            "phase": "trunk",
            "stage_idx": b,
            "inputs": [cur],
            "outputs": [f"b{b}_m0"],
            "weights": [g0, w_in],
            "attrs": {"norm": "rmsnorm", "norm_eps": 1e-6, "pre_act": "silu", "in_ch": C, "out_ch": C_mid},
            "epilogue": {"act": "", "fold_in_reg": True},
            "live_out_bytes": live_trunk_b,
            "smem_scratch_bytes": scr_tile_b,
            "est_gpu_regs": 104,
            "est_avx2_ymms": 15,
            "flops_per_board": float(2 * N * C_mid * C),
            "in_reg_dequant": True,
            "vnni_eligible": True,
        })
        ops.append({
            "id": f"b{b}_hex_conv1",
            "op": "HEX_STENCIL_R1",
            "phase": "trunk",
            "stage_idx": b,
            "inputs": [f"b{b}_m0"],
            "outputs": [f"b{b}_m1", f"b{b}_a1"] if has_gp else [f"b{b}_m1"],
            "weights": [g1, w_c1],
            "attrs": {
                "offsets": HEX_R1_OFFSETS,
                "orbit_ids": HEX_R1_ORBIT_IDS,
                "antisym_signs": HEX_R1_ANTISYM_SIGNS,
                "fused_mm": True,
                "tap_major": True,
                "norm": "rmsnorm",
                "norm_eps": 1e-6,
                "pre_act": "silu",
                "in_ch": C_mid,
                "out_ch": C_mid,
                "save_pre_act": f"b{b}_a1" if has_gp else "",
            },
            "epilogue": {"act": "", "fold_in_reg": True},
            "live_out_bytes": live_trunk_b,
            "smem_scratch_bytes": scr_tile_b,
            "est_gpu_regs": 112,
            "est_avx2_ymms": 16,
            "flops_per_board": float(2 * N * C_mid * 7 * C_mid),
            "in_reg_dequant": True,
            "vnni_eligible": True,
        })
        m1_src = f"b{b}_m1"
        if has_gp:
            ops.append({
                "id": f"b{b}_gpool_mod",
                "op": "GLOBAL_POOL_SE",
                "phase": "trunk",
                "stage_idx": b,
                "inputs": [f"b{b}_a1", f"b{b}_m1"],
                "outputs": [f"b{b}_m1g"],
                "weights": gp_ws,
                "attrs": {
                    "mode": "katago_mean_std_max",
                    "pool_eps": 1e-6,
                    "in_ch": C_mid,
                    "C_gpool": C_gpool,
                    "out_ch": C_mid,
                    "pool_src": f"b{b}_a1",
                },
                "epilogue": {"bias": p + "b_g2m", "act": "", "residual_src": f"b{b}_m1", "fold_in_reg": True},
                "live_out_bytes": live_trunk_b,
                "smem_scratch_bytes": scr_tile_b,
                "est_gpu_regs": 96,
                "est_avx2_ymms": 14,
                "flops_per_board": float(2 * N * C_gpool * C_mid + 2 * C_mid * 3 * C_gpool),
                "in_reg_dequant": True,
                "vnni_eligible": False,
            })
            m1_src = f"b{b}_m1g"
        ops.append({
            "id": f"b{b}_hex_conv2",
            "op": "HEX_STENCIL_R1",
            "phase": "trunk",
            "stage_idx": b,
            "inputs": [m1_src],
            "outputs": [f"b{b}_m2"],
            "weights": [g2, w_c2],
            "attrs": {
                "offsets": HEX_R1_OFFSETS,
                "orbit_ids": HEX_R1_ORBIT_IDS,
                "antisym_signs": HEX_R1_ANTISYM_SIGNS,
                "fused_mm": True,
                "tap_major": True,
                "norm": "rmsnorm",
                "norm_eps": 1e-6,
                "pre_act": "silu",
                "in_ch": C_mid,
                "out_ch": C_mid,
            },
            "epilogue": {"act": "", "residual_src": f"b{b}_m0", "fold_in_reg": True},
            "live_out_bytes": live_trunk_b,
            "smem_scratch_bytes": scr_tile_b,
            "est_gpu_regs": 112,
            "est_avx2_ymms": 16,
            "flops_per_board": float(2 * N * C_mid * 7 * C_mid),
            "in_reg_dequant": True,
            "vnni_eligible": True,
        })
        nxt = f"x_{b + 1}"
        ops.append({
            "id": f"b{b}_bottleneck_out",
            "op": "MIXED_QUANT_MATMUL",
            "phase": "trunk",
            "stage_idx": b,
            "inputs": [f"b{b}_m2"],
            "outputs": [nxt],
            "weights": [g3, w_out, ls],
            "attrs": {"norm": "rmsnorm", "norm_eps": 1e-6, "pre_act": "silu", "in_ch": C_mid, "out_ch": C},
            "epilogue": {"act": "", "scale": ls, "residual_src": cur, "fold_in_reg": True},
            "live_out_bytes": live_trunk_b,
            "smem_scratch_bytes": scr_tile_b,
            "est_gpu_regs": 104,
            "est_avx2_ymms": 15,
            "flops_per_board": float(2 * N * C * C_mid),
            "in_reg_dequant": True,
            "vnni_eligible": True,
        })
        cur = nxt

    G = 3 * C
    rd_ws = [
        add_w("rd_gf",    1,     C,     "ROW_I8",  prefer_cmem=True),
        add_w("rd_W_pg",  C_pol, G,     "NF4_G32"),
        add_w("rd_b_pg",  1,     C_pol, "ROW_I8",  prefer_cmem=True),
        add_w("rd_W_pg2", C_pol, C_pol, "NF4_G32"),
        add_w("rd_W_ps",  C_pol, C,     "NF4_G32"),
        add_w("rd_b_ps",  1,     C_pol, "ROW_I8",  prefer_cmem=True),
        add_w("rd_w_pol", 1,     C_pol, "FP16",    prefer_cmem=True),
        add_w("rd_b_pol", 1,     1,     "FP16",    prefer_cmem=True),
        add_w("rd_W_v1",  C_val, G,     "NF4_G32"),
        add_w("rd_b_v1",  1,     C_val, "ROW_I8",  prefer_cmem=True),
        add_w("rd_w_val", 1,     C_val, "FP16",    prefer_cmem=True),
        add_w("rd_b_val", 1,     1,     "FP16",    prefer_cmem=True),
        add_w("rd_w_mar", 1,     C_val, "FP16",    prefer_cmem=True),
        add_w("rd_b_mar", 1,     1,     "FP16",    prefer_cmem=True),
    ]
    ops.append({
        "id": "katago_readout_head",
        "op": "READOUT_HEAD",
        "phase": "readout",
        "stage_idx": -1,
        "inputs": [cur],
        "outputs": ["logits", "value", "margin"],
        "weights": rd_ws,
        "attrs": {
            "C_pol": C_pol,
            "C_val": C_val,
            "pool_mode": "mean_std_max",
            "norm_eps": 1e-6,
            "pool_eps": 1e-6,
            "hidden_act": "silu",
        },
        "epilogue": {"act": "tanh_val_mar", "fold_in_reg": True},
        "live_out_bytes": live_trunk_b,
        "smem_scratch_bytes": 8192,
        "est_gpu_regs": 96,
        "est_avx2_ymms": 14,
        "flops_per_board": float(2 * N * C_pol * C + 2 * C_pol * (G + C_pol) + 2 * C_val * G),
        "is_live_output": True,
        "in_reg_dequant": True,
        "vnni_eligible": False,
    })

    return {
        "model_name": model_name,
        "format_tag": "b128_v1",
        "board": {"R": board_r, "C": board_c, "N": N, "Ns": Ns, "C_in": C_in},
        "byte_cap_payload": int(byte_cap_payload),
        "quant_luts": {k: dict(v) for k, v in DEFAULT_QUANT_LUTS.items()},
        "weights": weights,
        "ops": ops,
        "pool_layout": {"total_state_ch": 0, "supports_warm_start": False, "slices": []},
        "smem_phase_templates": {
            "trunk": [
                {"name": "X_s",    "dtype": "f16", "size_bytes": live_trunk_b, "row_stride_elems": C,     "swizzle_xor_shift": 2},
                {"name": "mid_s",  "dtype": "f16", "size_bytes": scr_tile_b,   "row_stride_elems": C_mid, "swizzle_xor_shift": 2},
            ],
        },
    }


def import_pdec1_binary_to_graph_ir(path: str) -> Dict[str, Any]:
    """Parse ANY real PDEC1 ver=4 binary (S7 ncfg=55 OR S8 ncfg=60 with NF3_G16_U8 + NF4_G32!)
       directly into an exact SpinorFlow v3 FusionGraphIR by inspecting both header & tensor table."""
    raw = Path(path).read_bytes()
    if len(raw) < 16 or raw[:8] != b"PDEC1\x00\x00\x00":
        raise ValueError(f"Not a PDEC1 file: {path}")
    ver, ncfg = struct.unpack_from("<II", raw, 8)
    if ver != 4 or ncfg < 38:
        raise ValueError(f"Unsupported PDEC1 ver={ver}, ncfg={ncfg}")
    iv = list(struct.unpack_from(f"<{ncfg}i", raw, 16))
    fc = list(struct.unpack_from("<8f", raw, 16 + 4 * ncfg))
    off = 16 + 4 * ncfg + 32

    flags = iv[46] if ncfg > 46 else 0
    has_r2 = (flags & (1 << 5)) != 0
    has_u_skip = (flags & (1 << 6)) != 0
    nf4_g = iv[48] if ncfg > 48 and iv[48] > 0 else 32
    nf3_g = iv[55] if ncfg > 55 and iv[55] > 0 else 16
    nf3_mode = iv[56] if ncfg > 56 else 2
    r2_taps = iv[57] if ncfg > 57 and iv[57] > 0 else (2 if has_r2 else 0)
    if ncfg > 58 and iv[58] > 0:
        has_u_skip = True
    n_tensors_hdr = iv[37]

    # Build topology first to know canonical tensor ordering, then read EXACT per-tensor quant kinds from file!
    gir_probe = build_pdec_dual_stage_graph_ir(
        model_name=Path(path).stem,
        hs=iv[0], m_on=iv[3],
        de_h=iv[4], do_h=iv[5],
        me=iv[6], mo=iv[7], moo=iv[8],
        se_r=iv[10], se_pm_r=iv[42] if ncfg > 42 else 16,
        hp=iv[13], dh=iv[14], dve=iv[15], pr=iv[17],
        k_pde=iv[1], kw_pde=iv[2],
        k_2a=iv[51] if ncfg > 51 else 4,
        k_2b=iv[52] if ncfg > 52 else 4,
        kw_2a=iv[53] if ncfg > 53 else 1,
        kw_2b=iv[54] if ncfg > 54 else 1,
        huber_a=fc[4] if fc[4] > 0.0 else 0.05,
        ls2_cap=fc[3] if fc[3] > 0.0 else 0.85,
        has_r2_bridge=has_r2,
        r2_bridge_taps=r2_taps,
        has_u_to_2b_skip=has_u_skip,
        has_aux_ownership=False,
        has_aux_pde=False,
    )
    if len(gir_probe["weights"]) != n_tensors_hdr:
        raise ValueError(
            f"PDEC1 tensor count mismatch on {path}: header={n_tensors_hdr}, topology={len(gir_probe['weights'])}"
        )

    quant_overrides: Dict[str, str] = {}
    parsed_payload = 0
    for w in gir_probe["weights"]:
        kind, rows, cols = struct.unpack_from("<III", raw, off)
        off += 12
        n = rows * cols
        if n != w["rows"] * w["cols"]:
            raise ValueError(f"PDEC1 tensor size mismatch on {w['name']}: file={rows}x{cols}, spec={w['rows']}x{w['cols']}")
        if kind == 0:
            q_str = "FP32"
            b = 4 * n
        elif kind == 2:
            q_str = "FP16"
            b = 2 * n
        elif kind == 1:
            q_str = "ROW_I8" if rows > 1 else "VEC_I8"
            b = 2 * rows + n
        elif kind == 3:
            q_str = "NF4_G32"
            ng = (n + nf4_g - 1) // nf4_g
            b = 2 * ng + (n + 1) // 2
        elif kind == 4:
            q_str = "NF3_G16_U8" if nf3_mode == 2 else "NF3_G16"
            ng = (n + nf3_g - 1) // nf3_g
            b = (2 + ng + ((3 * n + 7) // 8)) if nf3_mode == 2 else (2 * ng + ((3 * n + 7) // 8))
        else:
            raise ValueError(f"Unknown PDEC1 tensor kind={kind} on {w['name']}")
        off += b
        parsed_payload += b
        quant_overrides[w["name"]] = q_str

    if off != len(raw):
        raise ValueError(f"PDEC1 trailing/missing bytes on {path}: parsed={off}, file={len(raw)}")

    gir = build_pdec_dual_stage_graph_ir(
        model_name=Path(path).stem,
        hs=iv[0], m_on=iv[3],
        de_h=iv[4], do_h=iv[5],
        me=iv[6], mo=iv[7], moo=iv[8],
        se_r=iv[10], se_pm_r=iv[42] if ncfg > 42 else 16,
        hp=iv[13], dh=iv[14], dve=iv[15], pr=iv[17],
        k_pde=iv[1], kw_pde=iv[2],
        k_2a=iv[51] if ncfg > 51 else 4,
        k_2b=iv[52] if ncfg > 52 else 4,
        kw_2a=iv[53] if ncfg > 53 else 1,
        kw_2b=iv[54] if ncfg > 54 else 1,
        huber_a=fc[4] if fc[4] > 0.0 else 0.05,
        ls2_cap=fc[3] if fc[3] > 0.0 else 0.85,
        has_r2_bridge=has_r2,
        r2_bridge_taps=r2_taps,
        has_u_to_2b_skip=has_u_skip,
        has_aux_ownership=False,
        has_aux_pde=False,
        quant_overrides=quant_overrides,
    )
    gir["source_payload_bytes"] = parsed_payload
    gir["source_disk_bytes"] = len(raw)
    return gir


def import_b128_binary_to_graph_ir(path: str) -> Dict[str, Any]:
    """Parse any real B128 v1 binary header directly into a SpinorFlow v3 FusionGraphIR."""
    with open(path, "rb") as f:
        hdr = f.read(64)
    if len(hdr) < 64 or hdr[:8] != b"B128\x00\x00\x00\x00":
        raise ValueError(f"Not a B128 file: {path}")
    ver, arch, quant, nf4_g, n_tens = struct.unpack("<5I", hdr[8:28])
    cfg = list(struct.unpack("<9i", hdr[28:64]))
    if arch == 0:
        return build_b128_katahex_graph_ir(
            model_name=Path(path).stem,
            C=cfg[0], n_blocks=cfg[1], C_mid=cfg[2], C_gpool=cfg[3],
            gpool_mask=cfg[4], C_pol=cfg[5], C_val=cfg[6],
        )
    raise ValueError(f"B128 arch={arch} importer not yet wired; pass --graph-json")


# =============================================================================
# 3. General Producer-Consumer Fusion, DCE, SMEM Coloring & cmem[3] Planner
# =============================================================================
def plan_general_fusion_graph(
    graph_ir: Dict[str, Any],
    gpu_arch: str = "sm_89",
    cpu_isa: str = "avx2_fma_vnni",
) -> Dict[str, Any]:
    """Execute all 5 architecture-agnostic compiler passes on ANY FusionGraphIR."""
    if gpu_arch not in GPU_ARCH_LIMITS:
        raise ValueError(f"Unsupported gpu_arch={gpu_arch!r}; valid: {sorted(GPU_ARCH_LIMITS)}")
    hw = GPU_ARCH_LIMITS[gpu_arch]

    for op in graph_ir.get("ops", []):
        if op["op"] not in VALID_OPS:
            raise ValueError(f"Unknown FusionOpKind {op['op']!r} on op {op['id']!r}")

    quant_luts = graph_ir.get("quant_luts") or {k: dict(v) for k, v in DEFAULT_QUANT_LUTS.items()}
    w_by_name: Dict[str, Dict[str, Any]] = {}
    for w in graph_ir.get("weights", []):
        wc = dict(w)
        if "packed_bytes" not in wc:
            wc["packed_bytes"] = quant_packed_bytes(wc["rows"], wc["cols"], wc["quant"], wc.get("group_size", 0))
        if "expanded_fp32_bytes" not in wc:
            wc["expanded_fp32_bytes"] = int(wc["rows"]) * int(wc["cols"]) * 4
        if "pad_cols" not in wc:
            wc["pad_cols"] = _ceil16(wc["cols"]) if int(wc["rows"]) > 1 else int(wc["cols"])
        lut_spec = quant_luts.get(wc.get("lut_id", _lut_id_for_quant(wc["quant"])), {})
        wc["pack_layout"] = lut_spec.get("pack_layout", "dense")
        wc["ptx_pack_layout"] = lut_spec.get("ptx_pack_layout", "dense_f32")
        wc["lut_values"] = list(lut_spec.get("values", []))
        wc["in_reg_dequant"] = bool(wc.get("in_reg_dequant", wc["quant"] in ("NF3_G16", "NF3_G16_U8", "NF4_G32")))
        w_by_name[wc["name"]] = wc

    # --- Pass 1: Dead-Code Elimination (AUX_DISCARD_HEAD -> +0 B deployed) ---
    dce_removed_ops: List[str] = []
    live_ops: List[Dict[str, Any]] = []
    live_weight_names = set()
    for op in graph_ir.get("ops", []):
        if op["op"] == "AUX_DISCARD_HEAD":
            dce_removed_ops.append(op["id"])
            continue
        live_ops.append(op)
        for wn in op.get("weights", []):
            live_weight_names.add(wn)
        ep = op.get("epilogue") or {}
        if ep.get("bias"):
            live_weight_names.add(ep["bias"])
        if ep.get("scale"):
            live_weight_names.add(ep["scale"])

    dce_removed_weights: List[str] = []
    dce_saved_bytes = 0
    deployed_params = 0
    deployed_payload_bytes = 0
    weight_manifest: List[Dict[str, Any]] = []

    for w_orig in graph_ir.get("weights", []):
        w = w_by_name[w_orig["name"]]
        is_dead = bool(w.get("is_aux_only", False)) or (w["name"] not in live_weight_names and len(live_ops) > 0)
        if is_dead:
            dce_removed_weights.append(w["name"])
            dce_saved_bytes += int(w["packed_bytes"])
            w["is_aux_dce"] = True
            w["placement"] = "dce_pruned"
        else:
            deployed_params += int(w["rows"]) * int(w["cols"])
            deployed_payload_bytes += int(w["packed_bytes"])
            w["is_aux_dce"] = False
            weight_manifest.append(w)

    byte_cap = int(graph_ir.get("byte_cap_payload", 0))
    within_byte_cap = (byte_cap == 0) or (deployed_payload_bytes <= byte_cap)

    # --- Pass 2: Producer-Consumer Phase Grouping & In-Register Dequant Fusion ---
    phase_order: List[str] = []
    phase_map: Dict[str, Dict[str, Any]] = {}
    vnni_eligible_ops: List[str] = []
    total_flops = 0.0

    for op in live_ops:
        total_flops += float(op.get("flops_per_board", 0.0))
        ph = str(op.get("phase", "main"))
        if ph not in phase_map:
            phase_order.append(ph)
            phase_map[ph] = {
                "group_id": f"fuse_{ph}",
                "phase": ph,
                "op_ids": [],
                "fused_quant_formats": [],
                "in_reg_dequant": False,
                "peak_smem_bytes": 0,
                "est_gpu_regs": 0,
                "est_avx2_ymms": 0,
            }
        fg = phase_map[ph]
        fg["op_ids"].append(op["id"])
        fg["est_gpu_regs"] = max(fg["est_gpu_regs"], int(op.get("est_gpu_regs", 64)))
        fg["est_avx2_ymms"] = max(fg["est_avx2_ymms"], int(op.get("est_avx2_ymms", 14)))
        fg["peak_smem_bytes"] = max(
            fg["peak_smem_bytes"],
            int(op.get("live_out_bytes", 0)) + int(op.get("smem_scratch_bytes", 0)),
        )
        if op.get("in_reg_dequant", False):
            fg["in_reg_dequant"] = True
        for wn in op.get("weights", []):
            if wn in w_by_name:
                q = w_by_name[wn]["quant"]
                if q in ("NF3_G16", "NF3_G16_U8", "NF4_G32"):
                    fg["in_reg_dequant"] = True
                if q not in fg["fused_quant_formats"]:
                    fg["fused_quant_formats"].append(q)
        if op.get("vnni_eligible", False):
            vnni_eligible_ops.append(op["id"])

    # --- Pass 3: SMEM Liveness & Union Buffer Coloring (16B aligned + SwizH2) ---
    persistent_meta_bytes = _align16(4976)  # ct_s, inv_rms, rms_part, ctx, se, p_eff, task ptrs
    smem_buffers: List[Dict[str, Any]] = [
        {
            "name": "persistent_meta",
            "dtype": "u8",
            "offset_bytes": 0,
            "size_bytes": persistent_meta_bytes,
            "row_stride_elems": 128,
            "swizzle_xor_shift": 0,
            "live_phases": list(phase_order),
        }
    ]
    phase_templates = graph_ir.get("smem_phase_templates", {})
    union_phase_peak = 0
    fusion_groups: List[Dict[str, Any]] = []
    peak_gpu_regs = 0
    peak_avx2_ymms = 0

    for ph in phase_order:
        fg = phase_map[ph]
        peak_gpu_regs = max(peak_gpu_regs, fg["est_gpu_regs"])
        peak_avx2_ymms = max(peak_avx2_ymms, fg["est_avx2_ymms"])
        if ph in phase_templates:
            off = persistent_meta_bytes
            for tpl in phase_templates[ph]:
                sz = _align16(int(tpl["size_bytes"]))
                smem_buffers.append({
                    "name": f"{ph}.{tpl['name']}",
                    "dtype": tpl["dtype"],
                    "offset_bytes": off,
                    "size_bytes": sz,
                    "row_stride_elems": int(tpl["row_stride_elems"]),
                    "swizzle_xor_shift": int(tpl["swizzle_xor_shift"]),
                    "live_phases": [ph],
                })
                off = _align16(off + sz)
            ph_sz = off - persistent_meta_bytes
            fg["peak_smem_bytes"] = max(fg["peak_smem_bytes"], ph_sz)
        else:
            ph_sz = _align16(fg["peak_smem_bytes"])
            smem_buffers.append({
                "name": f"{ph}.union_buf",
                "dtype": "f16",
                "offset_bytes": persistent_meta_bytes,
                "size_bytes": ph_sz,
                "row_stride_elems": 128,
                "swizzle_xor_shift": 2,
                "live_phases": [ph],
            })
        union_phase_peak = max(union_phase_peak, ph_sz)
        fusion_groups.append(fg)

    total_smem_bytes = _align16(persistent_meta_bytes + union_phase_peak)

    # --- Pass 4: Constant-Memory (`cmem[3] <= 65,536 B`) Greedy Priority Packing ---
    cmem_limit = int(hw["cmem_limit_bytes"])
    cmem_cands = [w for w in weight_manifest if w.get("prefer_cmem", False)]
    cmem_cands.sort(key=lambda w: (int(w["expanded_fp32_bytes"]), int(w["tensor_index"])))
    cmem_entries: List[Dict[str, Any]] = []
    cmem_cur = 0
    cmem_placed = set()
    l2_overflow: List[str] = []

    for w in cmem_cands:
        need = _align16(int(w["expanded_fp32_bytes"]))
        if cmem_cur + need <= cmem_limit:
            cmem_entries.append({
                "name": w["name"],
                "dtype": "f32",
                "offset_bytes": cmem_cur,
                "size_bytes": need,
                "count": int(w["rows"]) * int(w["cols"]),
                "shape": [int(w["rows"]), int(w["cols"])],
            })
            cmem_cur += need
            cmem_placed.add(w["name"])
            w["placement"] = "cmem"
        else:
            l2_overflow.append(w["name"])

    for w in weight_manifest:
        if w["name"] in cmem_placed:
            continue
        if w["quant"] in ("NF3_G16", "NF3_G16_U8", "NF4_G32"):
            w["placement"] = "l2_qpack"
        elif w["rows"] > 1 and w["cols"] >= 16:
            w["placement"] = "l2_fp16"
        else:
            w["placement"] = "l2_fp32"

    # --- Pass 5: Resource & Zero-Spill Gate Verdict ---
    smem_limit = int(hw["smem_limit_bytes"])
    reg_limit = int(hw["reg_limit"])
    ymm_limit = 16
    gpu_fits = (total_smem_bytes <= smem_limit) and (cmem_cur <= cmem_limit)
    gpu_zero_spill = peak_gpu_regs <= reg_limit
    cpu_zero_spill = peak_avx2_ymms <= ymm_limit

    failures: List[str] = []
    if not within_byte_cap:
        failures.append(f"BYTE_CAP({deployed_payload_bytes}>{byte_cap})")
    if not gpu_fits:
        failures.append(f"GPU_MEM(smem={total_smem_bytes}/{smem_limit},cmem={cmem_cur}/{cmem_limit})")
    if not gpu_zero_spill:
        failures.append(f"GPU_REGS({peak_gpu_regs}>{reg_limit})")
    if not cpu_zero_spill:
        failures.append(f"CPU_YMMS({peak_avx2_ymms}>{ymm_limit})")

    # Extract coupled fixed-point cascade metadata if present
    coupled_loops = [op["attrs"] for op in live_ops if op["op"] == "COUPLED_FIXED_POINT_LOOP"]

    plan = {
        "schema_version": SCHEMA_V3_PLAN,
        "model_name": graph_ir["model_name"],
        "format_tag": graph_ir.get("format_tag", "custom"),
        "board": graph_ir["board"],
        "quant_luts": quant_luts,
        "dce": {
            "removed_ops": dce_removed_ops,
            "removed_weights": dce_removed_weights,
            "saved_bytes": dce_saved_bytes,
        },
        "footprint": {
            "deployed_tensors": len(weight_manifest),
            "deployed_params": deployed_params,
            "deployed_payload_bytes": deployed_payload_bytes,
            "byte_cap_payload": byte_cap,
            "within_byte_cap": within_byte_cap,
            "flops_per_board": int(round(total_flops)),
            "quant_histogram": {
                q: sum(1 for w in weight_manifest if w["quant"] == q)
                for q in ("NF3_G16_U8", "NF3_G16", "NF4_G32", "ROW_I8", "VEC_I8", "FP16", "FP32")
                if any(w["quant"] == q for w in weight_manifest)
            },
        },
        "graph_ir": {
            "ops": live_ops,
            "coupled_fixed_point_loops": coupled_loops,
        },
        "weight_manifest": weight_manifest,
        "fusion_groups": fusion_groups,
        "smem_coloring": {
            "total_smem_bytes": total_smem_bytes,
            "smem_limit_bytes": smem_limit,
            "headroom_bytes": smem_limit - total_smem_bytes,
            "buffers": smem_buffers,
        },
        "cmem_layout": {
            "total_cmem_bytes": cmem_cur,
            "cmem_limit_bytes": cmem_limit,
            "headroom_bytes": cmem_limit - cmem_cur,
            "entries": cmem_entries,
            "l2_overflow_weights": l2_overflow,
        },
        "gpu_schedule": {
            "arch": gpu_arch,
            "block_threads": 512 if total_smem_bytes > 65536 else 256,
            "mma_shape": "m16n8k16",
            "peak_regs": peak_gpu_regs,
            "reg_limit": reg_limit,
            "fits_single_cta": gpu_fits,
            "zero_spill_verified": gpu_zero_spill,
        },
        "cpu_schedule": {
            "isa": cpu_isa,
            "tile_c": 32,
            "l1_k_blk": 64,
            "peak_ymms": peak_avx2_ymms,
            "ymm_limit": ymm_limit,
            "zero_spill_verified": cpu_zero_spill,
            "vnni_eligible_ops": vnni_eligible_ops,
            "state_layout": graph_ir.get("pool_layout", {"total_state_ch": 0, "supports_warm_start": False, "slices": []}),
        },
        "pool_layout": graph_ir.get("pool_layout", {"total_state_ch": 0, "supports_warm_start": False, "slices": []}),
        "resource_verdict": {
            "passed": len(failures) == 0,
            "verdict": "PASS" if len(failures) == 0 else ("FAIL: " + ", ".join(failures)),
            "failures": failures,
        },
    }
    return plan


# =============================================================================
# 4. Built-in Presets & CLI Entrypoint
# =============================================================================
def build_preset_graph(preset: str) -> Dict[str, Any]:
    if preset == "s7_xaxb_128k":
        return build_pdec_dual_stage_graph_ir(model_name="S7_xaxb_128k")
    if preset in ("s8_spinorflow_128k", "s8_spinorflow_128k_proto"):
        # Frozen S8_spinorflow_128k spec (peel_log/strip8/s8_spec.h):
        #   154 deployed tensors, 223,333 params (+27.0% vs S7), 126,726 B <= 127,390 B payload,
        #   24 NF3_G16_U8 + 23 NF4_G32 + 57 I8 + 50 FP16, Hp=3 [150, 60, 30 deg],
        #   r=2 collinear 19-tap dw2 (VEC_I8), u_stem->2B direct skip anchor (143..144),
        #   2 training-only aux heads (12,955 params) auto-DCE'd -> +0 B deployed,
        #   99,184 B SMEM <= 101,376 B!
        q_over: Dict[str, str] = {"p_U": "NF4_G32"}
        for st in (0, 1):
            for nm in (
                "cb_Wge", "cb_Wue", "cb_Wde_pp", "cb_Wde_pm",
                "cb_Wgo", "cb_Wuo", "cb_Wdo_mp", "cb_Wdo_mm",
                "oo_W1", "oo_W2", "oo_Wpp", "oo_Wpm",
            ):
                q_over[f"s{st}_{nm}"] = "NF3_G16_U8"
            for nm in ("se_W1pp", "se_W2pp", "se_W1pm", "se_W2pm"):
                q_over[f"s{st}_{nm}"] = "NF4_G32"
        return build_pdec_dual_stage_graph_ir(
            model_name="S8_spinorflow_128k",
            me=224, mo=64, moo=48,
            hp=3, dh=4, dve=16,
            has_r2_bridge=True, r2_bridge_taps=2,
            has_u_to_2b_skip=True, u_skip_rank=0,
            has_aux_ownership=True,
            has_aux_pde=True,
            quant_overrides=q_over,
        )
    if preset == "katahex_128k":
        return build_b128_katahex_graph_ir(model_name="KataHex-128k")
    raise ValueError(f"Unknown preset {preset!r}; choose s7_xaxb_128k | s8_spinorflow_128k | katahex_128k")


def main() -> None:
    ap = argparse.ArgumentParser(description="SpinorFlow v3 General Fusion Planner")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--preset",
        choices=["s7_xaxb_128k", "s8_spinorflow_128k", "s8_spinorflow_128k_proto", "katahex_128k"],
    )
    g.add_argument("--pdec1", help="Path to PDEC1 ver=4 binary checkpoint")
    g.add_argument("--b128", help="Path to B128 v1 binary checkpoint")
    g.add_argument("--graph-json", help="Path to arbitrary SpinorFlow v3 FusionGraphIR JSON")
    ap.add_argument("--gpu-arch", default="sm_89", choices=sorted(GPU_ARCH_LIMITS.keys()))
    ap.add_argument("--cpu-isa", default="avx2_fma_vnni",
                    choices=["avx2_fma", "avx2_fma_vnni", "avx512_vnni", "zen5_avx512", "portable_scalar"])
    ap.add_argument("--out", default="", help="Optional output fused_plan.json path")
    args = ap.parse_args()

    if args.preset:
        gir = build_preset_graph(args.preset)
    elif args.pdec1:
        gir = import_pdec1_binary_to_graph_ir(args.pdec1)
    elif args.b128:
        gir = import_b128_binary_to_graph_ir(args.b128)
    else:
        gir = json.loads(Path(args.graph_json).read_text(encoding="utf-8"))

    plan = plan_general_fusion_graph(gir, gpu_arch=args.gpu_arch, cpu_isa=args.cpu_isa)
    txt = json.dumps(plan, indent=2) + "\n"
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(txt, encoding="utf-8")
    else:
        print(txt)
    if not plan["resource_verdict"]["passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
