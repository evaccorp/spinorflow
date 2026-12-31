#!/usr/bin/env python3
"""Generate deterministic synthetic `.ctrl1` v2 checkpoints across ALL architectures & scales.

Supports `types 7 (hybrid_conv_vit), 12 (mobius_s2), 13 (poincare_h3),
14 (poincare_wcycle), 15 (poincare_wcycle_l2)` AND arbitrary multi-layer `L >= 1`
from `16 KiB` board models up to `4 MB+` multi-layer models!

Zero external binary files or machine paths required.
"""

from __future__ import annotations

import argparse
import math
import random
import struct
from typing import Dict, List, Tuple


def rel_bins_count(sym_mode: int, R: int, C: int) -> int:
    if sym_mode == 0:  # D4
        return R * (R + 1) // 2
    if sym_mode == 1:  # HexC2
        return ((2 * R - 1) * (2 * C - 1) + 1) // 2
    return (2 * R - 1) * C  # SignedRowAbsCol


def macro_grid_meta(R: int, C: int, sym_mode: int) -> Tuple[int, int, bool]:
    """Return (M, mac_bins, e_mac_is_int8) matching `ir.h::BuildGenericMacroGrid`."""
    if R == 8 and C == 8:
        return 16, 256, True
    if (R == 9 and C == 9) or (R == 11 and C == 11):
        return (9, 15, False) if sym_mode == 0 else (9, 41, False)
    gr = 1 if R == 1 else (R if R <= 4 else (3 if R <= 12 else 4))
    gc = 1 if C == 1 else (C if C <= 4 else (3 if C <= 12 else 4))
    M = gr * gc
    return M, M * M, (M * M >= 64)


def dw5_stencil_k(game_id: int) -> int:
    if game_id in (1, 4):  # Hex9 / Hex11
        return 10
    if game_id == 3:       # Chess
        return 11
    return 9               # Go9 / generic D4


PRESETS: Dict[str, Dict] = {
    "go9_hybrid_32k": dict(
        ctrl_type=7, game_id=2, R=9, C=9, Rm=3, Cm=3, C_in=4, sym_mode=0,
        policy_mode=1, pol_rank=8, n_actions=82, n_promo=0, promo_mode=0,
        val_head_mode=1, val_hid=0, D=48, H=4, dh=8, d_ff=96, se_r=16, L=1, K=4, use_loxo_rel=False,
    ),
    "hex9_mobius_32k": dict(
        ctrl_type=12, game_id=1, R=9, C=9, Rm=3, Cm=3, C_in=3, sym_mode=1,
        policy_mode=0, pol_rank=8, n_actions=81, n_promo=0, promo_mode=0,
        val_head_mode=0, val_hid=0, D=48, H=4, dh=8, d_ff=96, se_r=16, L=1, K=4, use_loxo_rel=True,
    ),
    "go9_poincare_16k": dict(
        ctrl_type=13, game_id=2, R=9, C=9, Rm=3, Cm=3, C_in=4, sym_mode=0,
        policy_mode=1, pol_rank=8, n_actions=82, n_promo=0, promo_mode=0,
        val_head_mode=1, val_hid=0, D=30, H=3, dh=8, d_ff=44, se_r=12, L=1, K=4, use_loxo_rel=True,
    ),
    "chess_poincare_60k": dict(
        ctrl_type=13, game_id=3, R=8, C=8, Rm=4, Cm=4, C_in=18, sym_mode=2,
        policy_mode=2, pol_rank=16, n_actions=4096, n_promo=4, promo_mode=1,
        val_head_mode=2, val_hid=16, D=60, H=6, dh=8, d_ff=144, se_r=16, L=1, K=4, use_loxo_rel=False,
    ),
    "go9_wcycle_l1": dict(
        ctrl_type=14, game_id=2, R=9, C=9, Rm=3, Cm=3, C_in=4, sym_mode=0,
        policy_mode=1, pol_rank=8, n_actions=82, n_promo=0, promo_mode=0,
        val_head_mode=1, val_hid=0, D=48, H=4, dh=8, d_ff=54, se_r=16, L=1, K=4, use_loxo_rel=True,
    ),
    "go9_wcycle_l2": dict(
        ctrl_type=15, game_id=2, R=9, C=9, Rm=3, Cm=3, C_in=4, sym_mode=0,
        policy_mode=1, pol_rank=8, n_actions=82, n_promo=0, promo_mode=0,
        val_head_mode=1, val_hid=0, D=48, H=4, dh=8, d_ff=100, se_r=16, L=1, K=4, use_loxo_rel=True,
    ),
    "hex9_wcycle_l2": dict(
        ctrl_type=15, game_id=1, R=9, C=9, Rm=3, Cm=3, C_in=3, sym_mode=1,
        policy_mode=0, pol_rank=8, n_actions=81, n_promo=0, promo_mode=0,
        val_head_mode=0, val_hid=0, D=48, H=4, dh=8, d_ff=100, se_r=16, L=1, K=4, use_loxo_rel=True,
    ),
    "chess_wcycle_l2_60k": dict(
        ctrl_type=15, game_id=3, R=8, C=8, Rm=4, Cm=4, C_in=18, sym_mode=2,
        policy_mode=2, pol_rank=16, n_actions=4096, n_promo=4, promo_mode=1,
        val_head_mode=2, val_hid=16, D=60, H=6, dh=8, d_ff=150, se_r=16, L=1, K=4, use_loxo_rel=False,
    ),
    "chess_wcycle_l2_256k": dict(
        ctrl_type=15, game_id=3, R=8, C=8, Rm=4, Cm=4, C_in=18, sym_mode=2,
        policy_mode=2, pol_rank=16, n_actions=4096, n_promo=4, promo_mode=1,
        val_head_mode=2, val_hid=16, D=144, H=12, dh=8, d_ff=306, se_r=32, L=1, K=8, use_loxo_rel=False,
    ),
    # Multi-scale Regime B / Regime 2 untied L > 1 models (exceeds 99 KiB SMEM & 512 KiB CPU embedded cap!)
    "multiscale_1mb_l4": dict(
        ctrl_type=13, game_id=2, R=12, C=12, Rm=3, Cm=3, C_in=4, sym_mode=0,
        policy_mode=1, pol_rank=8, n_actions=145, n_promo=0, promo_mode=0,
        val_head_mode=1, val_hid=0, D=192, H=6, dh=32, d_ff=384, se_r=24, L=4, K=4, use_loxo_rel=True,
    ),
    "multiscale_4mb_l6": dict(
        ctrl_type=13, game_id=2, R=16, C=16, Rm=4, Cm=4, C_in=4, sym_mode=0,
        policy_mode=1, pol_rank=8, n_actions=257, n_promo=0, promo_mode=0,
        val_head_mode=1, val_hid=0, D=252, H=6, dh=32, d_ff=768, se_r=32, L=6, K=6, use_loxo_rel=True,
    ),
}


def write_synthetic_ctrl1(cfg: Dict, out_path: str, seed: int = 2026) -> int:
    rng = random.Random(seed)
    ct = int(cfg["ctrl_type"])
    gid = int(cfg["game_id"])
    R, C = int(cfg["R"]), int(cfg["C"])
    N = R * C
    Rm, Cm = int(cfg["Rm"]), int(cfg["Cm"])
    C_in = int(cfg["C_in"])
    sym_mode = int(cfg["sym_mode"])
    pol_mode = int(cfg["policy_mode"])
    pol_rank = int(cfg["pol_rank"])
    n_actions = int(cfg["n_actions"])
    n_promo = int(cfg["n_promo"])
    promo_mode = int(cfg["promo_mode"])
    val_head_mode = int(cfg["val_head_mode"])
    val_hid = int(cfg["val_hid"])
    D = int(cfg["D"])
    H = int(cfg["H"])
    dh = int(cfg["dh"])
    Da = H * dh
    d_ff = int(cfg["d_ff"])
    se_r = int(cfg["se_r"])
    L = int(cfg["L"])
    K = int(cfg["K"])
    use_loxo = bool(cfg["use_loxo_rel"])
    rb = rel_bins_count(sym_mode, R, C)
    hs = D // 3

    def rand_vec(n: int, sc: float) -> List[float]:
        return [rng.uniform(-sc, sc) for _ in range(n)]

    params: List[float] = []
    # 1. Stem
    params.extend(rand_vec(D * C_in, 0.25 / math.sqrt(max(1, C_in))))
    params.extend(rand_vec(D, 0.15))

    # 2. L unique blocks
    is_wcycle_l2 = ct == 15
    is_wcycle = ct in (14, 15)
    has_tether = ct == 12
    uses_poincare = ct in (13, 14, 15)
    k_st = dw5_stencil_k(gid) if is_wcycle_l2 else 0

    for _ in range(L):
        params.extend([1.15] * D)  # g_a
        if is_wcycle_l2:
            params.extend(rand_vec(D * k_st, 0.25))  # W_st
        else:
            params.extend(rand_vec(D * 25, 0.15))    # W_dw5
        params.extend(rand_vec(D * D, 0.35 / math.sqrt(D)))       # W_pw
        params.extend(rand_vec(3 * Da * D, 0.35 / math.sqrt(D)))  # W_qkv
        if use_loxo:
            params.extend([-2.5] * H)  # loxo_a
            params.extend([-2.5] * H)  # loxo_b
        else:
            params.extend(rand_vec(H * rb, 0.08))  # E_rel
        params.extend(rand_vec(D * Da, 0.35 / math.sqrt(Da)))  # W_o
        if se_r > 0:
            params.extend(rand_vec(se_r * 2 * D, 0.25 / math.sqrt(2 * D)))
            params.extend([0.0] * se_r)
            params.extend(rand_vec(2 * D * se_r, 0.05 / math.sqrt(se_r)))
            params.extend([0.0] * (2 * D))
        params.extend([1.15] * D)  # g_m
        params.extend(rand_vec(2 * d_ff * D, 0.35 / math.sqrt(D)))    # W_gu
        params.extend(rand_vec(D * d_ff, 0.35 / math.sqrt(d_ff)))     # W_dn
        if has_tether:
            params.extend([0.15] * D)  # a_teth
            params.extend(rand_vec(D, 0.05))  # b_mix

    # 3. Schedules & W-Cycle
    params.extend([0.25] * (K * D))  # flq_a / alpha_a
    params.extend([0.22] * (K * D))  # flq_m / alpha_m
    params.extend([1.10] * D)        # g_fin
    if uses_poincare:
        params.extend(rand_vec(hs, 0.3))  # kap
        params.extend([1.1 - 0.05 * k for k in range(K)])  # s_a
        params.extend([1.1 - 0.05 * k for k in range(K)])  # s_m
    if is_wcycle:
        _, mac_bins, _ = macro_grid_meta(R, C, sym_mode)
        K_m = 4
        if is_wcycle_l2:
            params.extend([1.0 + rng.uniform(-0.2, 0.2) for _ in range(3 * Da)])  # g_mqkv
            params.extend(rand_vec(H * mac_bins, 0.08))                           # E_mac
        else:
            params.extend(rand_vec(3 * Da * D, 0.35 / math.sqrt(D)))              # W_mqkv
            params.extend(rand_vec(H * mac_bins, 0.08))                           # E_mac
            params.extend(rand_vec(D * Da, 0.35 / math.sqrt(Da)))                 # W_mo
        params.extend([1.20] * D)          # g_mac
        params.extend([1.15, 1.05, 0.95, 0.85])  # s_mac
        params.extend([0.25] * (K_m * D))  # flq_mac
        params.extend(rand_vec(hs, 0.3))   # kap_mac
        params.extend([0.20] * D)          # flq_fb
        params.extend([0.35] * D)          # flq_r2
        params.extend([1.00] * D)          # g_fin_mac
        params.extend([0.25] * D)          # g_pm

    # 4. Readout Heads
    if pol_mode == 2:
        params.extend(rand_vec(pol_rank * D, 0.25 / math.sqrt(D)))
        params.extend(rand_vec(pol_rank * D, 0.25 / math.sqrt(D)))
        params.extend(rand_vec(D, 0.20 / math.sqrt(D)))
        params.extend(rand_vec(D, 0.20 / math.sqrt(D)))
    else:
        params.extend(rand_vec(D, 0.25 / math.sqrt(D)))
        params.extend(rand_vec(pol_rank * D, 0.15 / math.sqrt(D)))
        params.extend(rand_vec(pol_rank * D, 0.15 / math.sqrt(D)))
        params.extend(rand_vec(pol_rank * C_in, 0.12))
        params.extend([0.0])
        if pol_mode == 1:
            params.extend(rand_vec(D, 0.20 / math.sqrt(D)))
            params.extend(rand_vec(C_in, 0.10))
            params.extend([0.0])

    feat_dim = 2 * D + C_in
    if val_head_mode == 1:
        params.extend(rand_vec(3 * feat_dim, 0.25 / math.sqrt(feat_dim)))
        params.extend([0.0] * 3)
    elif val_head_mode == 2:
        params.extend(rand_vec(val_hid * feat_dim, 0.30 / math.sqrt(feat_dim)))
        params.extend([0.0] * val_hid)
        params.extend(rand_vec(3 * val_hid, 0.25 / math.sqrt(val_hid)))
        params.extend([0.0] * 3)
    else:
        params.extend(rand_vec(feat_dim, 0.25 / math.sqrt(feat_dim)))
        params.extend([0.0])
        params.extend(rand_vec(feat_dim, 0.25 / math.sqrt(feat_dim)))
        params.extend([0.0])

    if n_promo > 0:
        params.extend(rand_vec(n_promo * feat_dim, 0.20 / math.sqrt(feat_dim)))
        params.extend([0.0] * n_promo)
        if promo_mode == 1:
            params.extend(rand_vec(n_promo * D, 0.15 / math.sqrt(D)))
            params.extend(rand_vec(n_promo * D, 0.15 / math.sqrt(D)))

    flags = (4) | (8 if use_loxo else 0) | ((dh & 0xFF) << 8)
    with open(out_path, "wb") as f:
        f.write(b"CTRL1\x00\x00\x00")
        f.write(struct.pack("<I", 1))
        f.write(
            struct.pack(
                "<14If",
                gid, R, C, Rm, Cm, C_in, sym_mode, sym_mode, rb, 0,
                pol_mode, pol_rank, n_actions, n_promo, 1.0,
            )
        )
        f.write(
            struct.pack(
                "<12I",
                ct, D, H, d_ff, L, K, se_r, val_head_mode, val_hid,
                promo_mode, flags, len(params),
            )
        )
        f.write(struct.pack(f"<{len(params)}f", *params))
    return len(params)


def main() -> None:
    ap = argparse.ArgumentParser(description="Emit deterministic synthetic .ctrl1 v2 checkpoints.")
    ap.add_argument("--preset", required=True, choices=sorted(PRESETS.keys()))
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    n_p = write_synthetic_ctrl1(PRESETS[args.preset], args.out, args.seed)
    print(f"[make_synthetic_ctrl1] wrote {args.out} ({args.preset}, {n_p} params)")


if __name__ == "__main__":
    main()
