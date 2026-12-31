#!/usr/bin/env python3
"""Generate deterministic synthetic .mgv3 ExecutionGraphIR checkpoints for CI & codegen tests.

Emits bit-exact MGV3 binary checkpoints matching `include/spinorflow/spinor_ir.h`:
  - `hex9_f0`   : 9x9 Hex-C2 Per-Site (81 actions), C_in=3, g=1 frozen F0 crystal, H=4, d_hid=16, K=4, Km=2, V-cycle
  - `go9_pass`  : 9x9 D4 Per-Site+Pass (82 actions), C_in=4, g=0, H=4, d_hid=16, K=4, Km=2, V-cycle
  - `chess_bil` : 8x8 HFlip Bilinear (4096 actions + 4 promo), C_in=18, g=0, H=4, d_hid=16, K=4, Km=2, pol_rank=8, V-cycle

Zero external binary files or machine paths required.
"""

import argparse
import math
import random
import struct


def rel_bins_count(sym_mode: int, R: int, C: int) -> int:
    if sym_mode == 0:  # kSymD4
        return R * (R + 1) // 2
    if sym_mode == 1:  # kSymHexC2
        return ((2 * R - 1) * (2 * C - 1) + 1) // 2
    return (2 * R - 1) * C  # kSymSignedRowAbsCol


def synth_layer_param_count(c_in: int, c_mid: int, c_out: int, c_gap: int, is_frozen: bool) -> int:
    c3 = 3 * c_mid
    n = (
        c_mid * c_in
        + c_mid
        + c3 * 9
        + c3 * c_gap
        + c3 * c_gap
        + c_out * c3
        + c_out
        + c_out * c3
        + c_out
    )
    if is_frozen:
        n += c_out * c_out
    return n


def warm_param_count(
    C_in: int,
    rel_bins: int,
    macro_rel_bins: int,
    policy_mode: int,
    pol_rank: int,
    n_promo: int,
    H: int,
    d_hid: int,
    has_macro: bool,
    sock_dims: list[int],
) -> int:
    D = 3 * H
    n = D * C_in + D + sum(D * cd for cd in sock_dims)
    n += H * 5 + H * 2 + H + H * 3 + H * rel_bins + 3 * H
    n += d_hid * 2 * D + d_hid + D * d_hid + D + 2 * H
    if has_macro and macro_rel_bins > 0:
        n += H * 5 + H * 2 + H + H * 3 + H * macro_rel_bins + 5 * H
    if policy_mode == 2:  # Bilinear
        n += 2 * pol_rank * D + 2 * D
    else:
        n += D + 2 * pol_rank * D + pol_rank * C_in + 1
        if policy_mode == 1:  # PerSitePass
            n += D + C_in + 1
    feat_dim = 2 * D + C_in
    n += 2 * (feat_dim + 1)  # val + mar
    if n_promo > 0:
        n += n_promo * feat_dim + n_promo
    return n


def gen_params(rng: random.Random, count: int, scale: float = 0.22) -> list[float]:
    return [rng.uniform(-scale, scale) for _ in range(count)]


def write_synthetic_mgv3(preset: str, out_path: str, seed: int = 2026) -> None:
    rng = random.Random(seed)

    if preset == "hex9_f0":
        game_id, R, C, Rm, Cm, C_in = 1, 9, 9, 3, 3, 3
        sym_mode, macro_sym_mode = 1, 1
        policy_mode, pol_rank, n_actions, n_promo = 0, 8, 81, 0
        margin_scale = 1.0
        H, d_hid, K, Km, has_macro, vcycle, k_halves = 4, 16, 4, 2, True, True, 1
        frozen_specs = [(C_in, 8, 8, C_in)]
    elif preset == "go9_pass":
        game_id, R, C, Rm, Cm, C_in = 2, 9, 9, 3, 3, 4
        sym_mode, macro_sym_mode = 0, 0
        policy_mode, pol_rank, n_actions, n_promo = 1, 8, 82, 0
        margin_scale = 12.0
        H, d_hid, K, Km, has_macro, vcycle, k_halves = 4, 16, 4, 2, True, True, 1
        frozen_specs = []
    elif preset == "chess_bil":
        game_id, R, C, Rm, Cm, C_in = 3, 8, 8, 4, 4, 18
        sym_mode, macro_sym_mode = 2, 2
        policy_mode, pol_rank, n_actions, n_promo = 2, 8, 4096, 4
        margin_scale = 14.4
        H, d_hid, K, Km, has_macro, vcycle, k_halves = 4, 16, 4, 2, True, True, 1
        frozen_specs = []
    else:
        raise ValueError(f"Unknown preset: {preset}")

    rb = rel_bins_count(sym_mode, R, C)
    mrb = rel_bins_count(macro_sym_mode, Rm, Cm) if has_macro else 0
    sock_dims = [fs[2] for fs in frozen_specs]
    flags = (1 if vcycle else 0) | ((k_halves & 0xF) << 4)

    with open(out_path, "wb") as f:
        f.write(b"MGV3\x00\x00\x00\x00")
        f.write(
            struct.pack(
                "<14If",
                game_id,
                R,
                C,
                Rm,
                Cm,
                C_in,
                sym_mode,
                macro_sym_mode,
                rb,
                mrb,
                policy_mode,
                pol_rank,
                n_actions,
                n_promo,
                margin_scale,
            )
        )
        f.write(struct.pack("<4I", len(frozen_specs), 0, 1 if has_macro else 0, flags))

        for c_in_f, c_mid_f, c_out_f, c_gap_f in frozen_specs:
            f.write(struct.pack("<4i", c_in_f, c_mid_f, c_out_f, c_gap_f))
            n_fp = synth_layer_param_count(c_in_f, c_mid_f, c_out_f, c_gap_f, True)
            vals = gen_params(rng, n_fp, scale=0.20)
            f.write(struct.pack(f"<{n_fp}f", *vals))

        f.write(struct.pack("<5i", H, d_hid, K, Km, len(sock_dims)))
        for sd in sock_dims:
            f.write(struct.pack("<i", sd))

        n_wp = warm_param_count(
            C_in, rb, mrb, policy_mode, pol_rank, n_promo, H, d_hid, has_macro, sock_dims
        )
        wvals = gen_params(rng, n_wp, scale=0.20)
        f.write(struct.pack(f"<{n_wp}f", *wvals))


def main() -> None:
    ap = argparse.ArgumentParser(description="Emit deterministic synthetic .mgv3 checkpoints.")
    ap.add_argument("--preset", required=True, choices=["hex9_f0", "go9_pass", "chess_bil"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    write_synthetic_mgv3(args.preset, args.out, args.seed)


if __name__ == "__main__":
    main()
