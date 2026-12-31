#!/usr/bin/env python3
"""
Spinor Turbo :: Generic ExecutionGraphIR (.mgv3) -> Persistent-SMEM Tensor-Core (sm_89)
                CUDA / Inline-PTX Code Generator (`spinor_codegen_ptx.py`)

Reads ANY `.mgv3` checkpoint (TTT, Hex9, Go9, Chess 64K / 256K, arbitrary g frozen
F0..F_{g-1} dyadic conv+FiLM+GLU+W_orth layers, optional candidate layer, arbitrary
H/D/d_hid/K/Km/k_halves/vcycle/policy_mode) and emits a self-contained, compile-time-
specialized Ada Lovelace (sm_89) CUDA/PTX header `generated/<tag>_ptx.cuh`:

  - Dual Precision Modes (BOTH emitted per model):
      1. `kQuantFP16`: FP16 Tensor-Core packed weights + full FP32 spinor states & attention
      2. `kQuantINT8`: Bit-exact Per-Row INT8 + FP16-scale weights (`MgQuantizeModelPerMatrixInt8`)
                       packed in pre-permuted uint32 words with 4-instruction `prmt + sub.f16x2`
                       exact integer->FP16 register dequant straight into `mma.sync.aligned.m16n8k16`!
  - Three Automatic SMEM Placement Tiers (always <= 96 KiB dynamic SMEM on RTX 4090):
      - Tier 1 (`kFullSmem`)    : ALL MLP weights + up_s0 + S0/S1 + E_rel resident in SMEM (0 global traffic in K-loop!)
      - Tier 2 (`kWeightsSmem`) : ALL MLP weights + S0/S1 + E_rel resident in SMEM, FP32 up_s0 in L2 scratch
      - Tier 3 (`kStreamedL2`)  : S0/S1 + E_rel resident in SMEM, chunked W_up/W_dn streamed from 72 MiB L2
                                  via `cp.async.cg.shared.global` double-buffering (handles 256 KiB+ models!)
  - Inline PTX `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` Tensor Cores with
    exact zero-bank-conflict SMEM strides, 0-SMEM warp-shuffle Mix-LLG, pre-folded
    log2(e)*beta*M_qk^T & v_scale*R(r_V), exact 12-FLOP algebraic dyadic halving S^2 LLG,
    Kadanoff V-cycle, and Tensor-Core Bilinear Chess / combined Per-Site policy heads!
"""

import argparse
import bisect
import json
import math
import os
import struct
import sys
from typing import Dict, List, Optional, Sequence, Tuple


# =============================================================================
# 1. Exact IEEE-754 Binary16 RNE + Bit-Exact C++ std::round Per-Row INT8 Quant
#    (100% bit-identical to spinor_ir.h & gen10_v3_peel_quant.h!)
# =============================================================================
def float_to_u32(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def u32_to_float(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def float_to_fp16_bits(x: float) -> int:
    f = float_to_u32(x)
    sign = (f >> 16) & 0x8000
    exp = (f >> 23) & 0xFF
    mant = f & 0x7FFFFF
    if exp == 0xFF:
        return (sign | 0x7BFF) if mant == 0 else (sign | 0x7E00)
    exp16 = exp - 127 + 15
    if exp16 >= 31:
        return sign | 0x7BFF
    if exp16 <= 0:
        if exp16 < -10:
            return sign
        sig = mant | 0x800000
        shift = 14 - exp16
        h_mant = sig >> shift
        rem_mask = (1 << shift) - 1
        rem = sig & rem_mask
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (h_mant & 1)):
            h_mant += 1
        return sign | h_mant
    h_mant = mant >> 13
    rem = mant & 0x1FFF
    if rem > 0x1000 or (rem == 0x1000 and (h_mant & 1)):
        h_mant += 1
        if h_mant == 0x400:
            h_mant = 0
            exp16 += 1
            if exp16 >= 31:
                return sign | 0x7BFF
    return sign | (exp16 << 10) | h_mant


def fp16_bits_to_float(h: int) -> float:
    h &= 0xFFFF
    sign = (h & 0x8000) << 16
    exp = (h >> 10) & 0x1F
    mant = h & 0x3FF
    if exp == 0:
        if mant == 0:
            return u32_to_float(sign)
        v = math.ldexp(float(mant), -24)
        return -v if sign != 0 else v
    elif exp == 31:
        return u32_to_float(sign | 0x7F800000 | (mant << 13))
    else:
        return u32_to_float(sign | ((exp + 127 - 15) << 23) | (mant << 13))


def cpp_round(x: float) -> int:
    if x >= 0.0:
        return int(math.floor(x + 0.5))
    return int(math.ceil(x - 0.5))


def quant_span_int8(vals: List[float]) -> Tuple[List[int], float, List[float]]:
    n = len(vals)
    if n == 0:
        return [], 0.0, []
    amax = 0.0
    for v in vals:
        av = abs(v)
        if av > amax:
            amax = av
    if amax <= 1e-12:
        return [0] * n, 0.0, [0.0] * n
    s16 = float_to_fp16_bits(amax / 127.0)
    s32 = fp16_bits_to_float(s16)
    if s32 <= 0.0:
        s16 = 0x0001
        s32 = fp16_bits_to_float(s16)
    inv_s = 1.0 / s32
    qs: List[int] = []
    dqs: List[float] = []
    for v in vals:
        clamped = max(-127.0, min(127.0, v * inv_s))
        q = cpp_round(clamped)
        qs.append(q)
        dqs.append(float(q) * s32)
    return qs, s32, dqs


def e4m3_bits_to_float(code: int) -> float:
    """Exact OCP / NVIDIA sm_89 FP8 E4M3FN decode (max normal = 448.0, 0x7F/0xFF = NaN)."""
    code &= 0xFF
    sign = -1.0 if (code & 0x80) else 1.0
    exp = (code >> 3) & 0x0F
    mant = code & 0x07
    if exp == 0:
        if mant == 0:
            return -0.0 if (code & 0x80) else 0.0
        return sign * math.ldexp(float(mant), -9)
    if exp == 15 and mant == 7:
        return float("nan")
    return sign * math.ldexp(1.0 + float(mant) / 8.0, exp - 7)


_E4M3_POS_VALS: List[float] = [e4m3_bits_to_float(c) for c in range(0x7F)]


def float_to_e4m3_bits(x: float) -> int:
    """Exact IEEE round-to-nearest-even (RNE) clamp into finite OCP FP8 E4M3FN [-448, +448]."""
    if math.isnan(x):
        return 0x00
    sign_bit = 0x80 if math.copysign(1.0, x) < 0.0 else 0x00
    ax = abs(float(x))
    if ax == 0.0:
        return sign_bit
    if ax >= 448.0:
        return sign_bit | 0x7E
    idx = bisect.bisect_left(_E4M3_POS_VALS, ax)
    if idx == 0:
        return sign_bit
    if idx >= 0x7F:
        return sign_bit | 0x7E
    lo = _E4M3_POS_VALS[idx - 1]
    hi = _E4M3_POS_VALS[idx]
    d_lo = ax - lo
    d_hi = hi - ax
    if d_hi < d_lo:
        code = idx
    elif d_lo < d_hi:
        code = idx - 1
    else:
        # Exact tie: round to even LSB
        code = idx if ((idx & 1) == 0) else (idx - 1)
    return sign_bit | code


def quant_span_e4m3(vals: List[float]) -> Tuple[List[int], float, List[float]]:
    """Per-span symmetric FP8 E4M3 quantization with IEEE-FP16 scale (amax / 448.0)."""
    n = len(vals)
    if n == 0:
        return [], 0.0, []
    amax = 0.0
    for v in vals:
        av = abs(v)
        if av > amax:
            amax = av
    if amax <= 1e-12:
        return [0] * n, 0.0, [0.0] * n
    s16 = float_to_fp16_bits(amax / 448.0)
    s32 = fp16_bits_to_float(s16)
    if s32 <= 0.0:
        s16 = 0x0001
        s32 = fp16_bits_to_float(s16)
    inv_s = 1.0 / s32
    codes: List[int] = []
    dqs: List[float] = []
    for v in vals:
        c = float_to_e4m3_bits(v * inv_s)
        codes.append(c)
        dqs.append(e4m3_bits_to_float(c) * s32)
    return codes, s32, dqs


def pack_tensor(vals: List[float], rows: int, cols: int, is_2d_mat: bool) -> Dict:
    per_row = is_2d_mat and (rows > 1) and (cols >= 4)
    q_all: List[int] = []
    dq_all: List[float] = []
    scales: List[float] = []
    f8_all: List[int] = []
    f8_dq_all: List[float] = []
    f8_scales: List[float] = []
    if per_row:
        for r in range(rows):
            row_vals = vals[r * cols : (r + 1) * cols]
            qs, s32, dqs = quant_span_int8(row_vals)
            q_all.extend(qs)
            dq_all.extend(dqs)
            scales.append(s32)
            f8c, f8s, f8dq = quant_span_e4m3(row_vals)
            f8_all.extend(f8c)
            f8_dq_all.extend(f8dq)
            f8_scales.append(f8s)
    else:
        qs, s32, dqs = quant_span_int8(vals)
        q_all = qs
        dq_all = dqs
        scales = [s32]
        f8c, f8s, f8dq = quant_span_e4m3(vals)
        f8_all = f8c
        f8_dq_all = f8dq
        f8_scales = [f8s]
    return {
        "rows": rows,
        "cols": cols,
        "per_row": per_row,
        "fp32": list(vals),
        "int8": q_all,
        "scales": scales,
        "dequant": dq_all,
        "e4m3": f8_all,
        "e4m3_scales": f8_scales,
        "e4m3_dequant": f8_dq_all,
    }


# =============================================================================
# 2. Exact .mgv3 / .mgv4 Binary Parser (Read-Only, Bit-Exact with spinor_ir.h)
# =============================================================================
def _matmul_list(A: List[float], B: List[float], M: int, N: int, K: int) -> List[float]:
    out = [0.0] * (M * N)
    for m in range(M):
        am = m * K
        om = m * N
        for n in range(N):
            s = 0.0
            for k in range(K):
                s += A[am + k] * B[k * N + n]
            out[om + n] = s
    return out


def load_mgv3(path: str) -> Dict:
    with open(path, "rb") as f:
        mag = f.read(8)
        is_v3 = (mag == b"MGV3\x00\x00\x00\x00")
        is_v4 = (mag == b"MGV4\x00\x00\x00\x00")
        if not is_v3 and not is_v4:
            raise ValueError(f"Bad MGV3/MGV4 magic in {path}: {mag!r}")
        v4_ver = 0
        if is_v4:
            (v4_ver,) = struct.unpack("<I", f.read(4))
            if v4_ver != 1:
                raise ValueError(f"Unsupported MGV4 version {v4_ver} in {path}")

        ghdr = struct.unpack("<14I", f.read(56))
        (mscale,) = struct.unpack("<f", f.read(4))

        if is_v4:
            w2hdr = struct.unpack("<12I", f.read(48))
            nf, hc, hm, flags = w2hdr[0], w2hdr[1], w2hdr[2], w2hdr[3]
            tether_mode = int(w2hdr[4])
            tether_rank = int(w2hdr[5])
            mlp_groups = max(1, int(w2hdr[6]))
            mlp_cross_rank = int(w2hdr[7])
            erel_rank = int(w2hdr[8])
            val_head_mode = int(w2hdr[9])
            val_hid = int(w2hdr[10])
            promo_mode = int(w2hdr[11])
        else:
            nf, hc, hm, flags = struct.unpack("<4I", f.read(16))
            tether_mode = 0
            tether_rank = 0
            mlp_groups = 1
            mlp_cross_rank = 0
            erel_rank = 0
            val_head_mode = 0
            val_hid = 0
            promo_mode = 0

        game = {
            "game_id": ghdr[0],
            "R": ghdr[1],
            "C": ghdr[2],
            "N": ghdr[1] * ghdr[2],
            "Rm": ghdr[3],
            "Cm": ghdr[4],
            "Nm": ghdr[3] * ghdr[4],
            "C_in": ghdr[5],
            "sym_mode": ghdr[6],
            "macro_sym_mode": ghdr[7],
            "rel_bins": ghdr[8],
            "macro_rel_bins": ghdr[9],
            "policy_mode": ghdr[10],
            "pol_rank": ghdr[11],
            "n_actions": ghdr[12],
            "n_promo": ghdr[13],
            "promo_mode": promo_mode,
            "margin_scale": mscale,
        }

        def read_synth(is_frozen: bool) -> Dict:
            if is_v4:
                c_in, c_mid, c_out, c_gap, f0_type, d_far, r_gap, lflags = struct.unpack(
                    "<8i", f.read(32)
                )
                d_far = d_far if d_far > 0 else 3
                has_worth = (lflags & 1) != 0
                equiv_fold = max(1, (lflags >> 4) & 0xF)
            else:
                c_in, c_mid, c_out, c_gap = struct.unpack("<4i", f.read(16))
                f0_type = 0
                d_far = 3
                r_gap = 0
                has_worth = is_frozen
                equiv_fold = 1

            c_conv = (2 * c_mid) if (f0_type == 1) else (3 * c_mid)
            eff_gap = r_gap if (r_gap > 0) else c_gap
            dw_cnt = (c_mid * 25 + c_mid * 9) if (f0_type == 1) else (c_conv * 9)
            film_in_cnt = (r_gap * c_gap) if (r_gap > 0) else 0
            tot = (
                c_mid * c_in
                + c_mid
                + dw_cnt
                + film_in_cnt
                + c_conv * eff_gap
                + c_conv * eff_gap
                + c_out * c_conv
                + c_out
                + c_out * c_conv
                + c_out
                + (c_out * c_out if has_worth else 0)
            )
            raw = list(struct.unpack(f"<{tot}f", f.read(tot * 4)))
            cur = 0

            def take(n: int) -> List[float]:
                nonlocal cur
                out = raw[cur : cur + n]
                cur += n
                return out

            d = {
                "c_in": c_in,
                "c_mid": c_mid,
                "c_out": c_out,
                "c_gap": c_gap,
                "f0_type": f0_type,
                "d_far": d_far,
                "r_gap": r_gap,
                "c_conv": c_conv,
                "eff_gap": eff_gap,
                "is_frozen": is_frozen,
                "has_worth": has_worth,
                "equiv_fold": equiv_fold,
                "W_mix": pack_tensor(take(c_mid * c_in), c_mid, c_in, True),
                "b_mix": pack_tensor(take(c_mid), 1, c_mid, False),
                "W_dw": pack_tensor(take(c_conv * 9), c_conv, 9, True) if f0_type == 0 else None,
                "W_dw5": pack_tensor(take(c_mid * 25), c_mid, 25, True) if f0_type == 1 else None,
                "W_dw3": pack_tensor(take(c_mid * 9), c_mid, 9, True) if f0_type == 1 else None,
                "W_film_in": pack_tensor(take(r_gap * c_gap), r_gap, c_gap, True) if r_gap > 0 else None,
                "W_fg": pack_tensor(take(c_conv * eff_gap), c_conv, eff_gap, True),
                "W_fb": pack_tensor(take(c_conv * eff_gap), c_conv, eff_gap, True),
                "W_va": pack_tensor(take(c_out * c_conv), c_out, c_conv, True),
                "b_va": pack_tensor(take(c_out), 1, c_out, False),
                "W_vg": pack_tensor(take(c_out * c_conv), c_out, c_conv, True),
                "b_vg": pack_tensor(take(c_out), 1, c_out, False),
                "W_orth": (
                    pack_tensor(take(c_out * c_out), c_out, c_out, True)
                    if has_worth
                    else None
                ),
            }
            assert cur == tot
            return d

        frozen = [read_synth(True) for _ in range(nf)]
        cand = None
        if hc:
            cand = read_synth(False)
            (aux_sz,) = struct.unpack("<I", f.read(4))
            if aux_sz > 0:
                f.read(aux_sz * 4)

        H, d_hid, K, Km, nsock = struct.unpack("<5i", f.read(20))
        sock_dims = list(struct.unpack(f"<{nsock}i", f.read(4 * nsock))) if nsock else []
        D = 3 * H
        G = mlp_groups
        if H % G != 0 or d_hid % G != 0:
            raise ValueError(f"mlp_groups={G} must divide H={H} and d_hid={d_hid}")
        D_g = D // G
        d_g = d_hid // G
        has_macro = (hm != 0) and (game["macro_rel_bins"] > 0)
        if not has_macro:
            Km = 0
        vcycle = (flags & 1) != 0
        is_swa = (flags & 2) != 0
        k_halves = (flags >> 4) & 0xF
        pool_centered_sym = (
            ((flags & (1 << 8)) != 0)
            or (has_macro and game["Rm"] > 0 and (game["R"] % game["Rm"] != 0))
            or (has_macro and game["Cm"] > 0 and (game["C"] % game["Cm"] != 0))
        )

        # Compute exact warm param count
        tot_w = D * game["C_in"] + D + sum(D * cd for cd in sock_dims)
        tot_w += H * (5 + 2 + 1 + 3 + 3)
        tot_w += (H * erel_rank + erel_rank * game["rel_bins"]) if erel_rank > 0 else (H * game["rel_bins"])
        if tether_mode == 0 and G == 1:
            tot_w += d_hid * 2 * D
        else:
            tot_w += G * d_g * D_g
            if tether_mode == 1:
                tot_w += H * 9
                if tether_rank > 0:
                    tot_w += d_hid * tether_rank + tether_rank * D
            else:
                tot_w += G * d_g * D_g
        tot_w += d_hid + G * D_g * d_g + D + 2 * H
        if mlp_cross_rank > 0:
            tot_w += mlp_cross_rank * D + mlp_cross_rank + D * mlp_cross_rank
        if has_macro:
            tot_w += H * (5 + 2 + 1 + 3 + game["macro_rel_bins"] + 5)
        if game["policy_mode"] == 2:
            tot_w += game["pol_rank"] * D * 2 + D * 2
        else:
            tot_w += D + game["pol_rank"] * D * 2 + game["pol_rank"] * game["C_in"] + 1
            if game["policy_mode"] == 1:
                tot_w += D + game["C_in"] + 1
        feat_dim = 2 * D + game["C_in"]
        if val_head_mode == 1:
            tot_w += 3 * feat_dim + 3
        elif val_head_mode == 2:
            tot_w += val_hid * feat_dim + val_hid + 3 * val_hid + 3
        else:
            tot_w += 2 * (feat_dim + 1)
        if game["n_promo"] > 0:
            tot_w += game["n_promo"] * (feat_dim + 1)
            if promo_mode == 1:
                tot_w += 2 * game["n_promo"] * D

        raw_w = list(struct.unpack(f"<{tot_w}f", f.read(tot_w * 4)))
        cur = 0

        def take_w(n: int) -> List[float]:
            nonlocal cur
            out = raw_w[cur : cur + n]
            cur += n
            return out

        warm: Dict = {
            "format_version": 4 if is_v4 else 3,
            "H": H,
            "D": D,
            "d_hid": d_hid,
            "K": K,
            "Km": Km,
            "k_halves": k_halves,
            "has_macro": has_macro,
            "vcycle": vcycle,
            "is_swa": is_swa,
            "pool_centered_sym": pool_centered_sym,
            "use_vcycle": has_macro and vcycle and Km >= 2 and K >= 2,
            "tether_mode": tether_mode,
            "tether_rank": tether_rank,
            "mlp_groups": G,
            "mlp_cross_rank": mlp_cross_rank,
            "erel_rank": erel_rank,
            "val_head_mode": val_head_mode,
            "val_hid": val_hid,
            "promo_mode": promo_mode,
            "sock_dims": sock_dims,
            "W_in": pack_tensor(take_w(D * game["C_in"]), D, game["C_in"], True),
            "b_in": pack_tensor(take_w(D), 1, D, False),
            "W_sock": [pack_tensor(take_w(D * cd), D, cd, True) for cd in sock_dims],
            "mqk_abw": pack_tensor(take_w(H * 5), H, 5, True),
            "mqk_ang": pack_tensor(take_w(H * 2), 1, H * 2, False),
            "v_scale": pack_tensor(take_w(H), 1, H, False),
            "r_V": pack_tensor(take_w(H * 3), H, 3, True),
        }
        if erel_rank > 0:
            u_er = pack_tensor(take_w(H * erel_rank), H, erel_rank, True)
            v_er = pack_tensor(take_w(erel_rank * game["rel_bins"]), erel_rank, game["rel_bins"], True)
            warm["U_erel"] = u_er
            warm["V_erel"] = v_er
            # Materialize E_rel = U_erel @ V_erel ONCE at codegen time (0% eval latency!)
            warm["E_rel"] = {
                "rows": H,
                "cols": game["rel_bins"],
                "per_row": True,
                "fp32": _matmul_list(u_er["fp32"], v_er["fp32"], H, game["rel_bins"], erel_rank),
                "dequant": _matmul_list(u_er["dequant"], v_er["dequant"], H, game["rel_bins"], erel_rank),
                "e4m3_dequant": _matmul_list(u_er["e4m3_dequant"], v_er["e4m3_dequant"], H, game["rel_bins"], erel_rank),
            }
        else:
            warm["E_rel"] = pack_tensor(take_w(H * game["rel_bins"]), H, game["rel_bins"], True)

        warm["beta"] = pack_tensor(take_w(H), 1, H, False)
        warm["omega"] = pack_tensor(take_w(H), 1, H, False)
        warm["gamma"] = pack_tensor(take_w(H), 1, H, False)

        if tether_mode == 0 and G == 1:
            warm["W_up"] = pack_tensor(take_w(d_hid * 2 * D), d_hid, 2 * D, True)
        else:
            warm["W_up_cur"] = pack_tensor(take_w(d_hid * D_g), d_hid, D_g, True)
            if tether_mode == 1:
                warm["A_teth"] = pack_tensor(take_w(H * 9), H, 9, True)
                if tether_rank > 0:
                    warm["U_s0"] = pack_tensor(take_w(d_hid * tether_rank), d_hid, tether_rank, True)
                    warm["V_s0"] = pack_tensor(take_w(tether_rank * D), tether_rank, D, True)
            else:
                warm["W_up_s0"] = pack_tensor(take_w(d_hid * D_g), d_hid, D_g, True)

        warm["b_up"] = pack_tensor(take_w(d_hid), 1, d_hid, False)
        warm["W_dn"] = pack_tensor(take_w(D * d_g), D, d_g, True)
        warm["b_dn"] = pack_tensor(take_w(D), 1, D, False)
        if mlp_cross_rank > 0:
            warm["V_c"] = pack_tensor(take_w(mlp_cross_rank * D), mlp_cross_rank, D, True)
            warm["b_c"] = pack_tensor(take_w(mlp_cross_rank), 1, mlp_cross_rank, False)
            warm["U_c"] = pack_tensor(take_w(D * mlp_cross_rank), D, mlp_cross_rank, True)
        warm["om_mix"] = pack_tensor(take_w(H), 1, H, False)
        warm["gam_mix"] = pack_tensor(take_w(H), 1, H, False)

        if has_macro:
            warm["mac_mqk_abw"] = pack_tensor(take_w(H * 5), H, 5, True)
            warm["mac_mqk_ang"] = pack_tensor(take_w(H * 2), 1, H * 2, False)
            warm["mac_v_scale"] = pack_tensor(take_w(H), 1, H, False)
            warm["mac_r_V"] = pack_tensor(take_w(H * 3), H, 3, True)
            warm["mac_E_rel"] = pack_tensor(
                take_w(H * game["macro_rel_bins"]), H, game["macro_rel_bins"], True
            )
            warm["mac_beta"] = pack_tensor(take_w(H), 1, H, False)
            warm["mac_omega"] = pack_tensor(take_w(H), 1, H, False)
            warm["mac_gamma"] = pack_tensor(take_w(H), 1, H, False)
            warm["mac_om_prol"] = pack_tensor(take_w(H), 1, H, False)
            warm["mac_gam_prol"] = pack_tensor(take_w(H), 1, H, False)
        if game["policy_mode"] == 2:
            warm["W_from"] = pack_tensor(
                take_w(game["pol_rank"] * D), game["pol_rank"], D, True
            )
            warm["W_to"] = pack_tensor(
                take_w(game["pol_rank"] * D), game["pol_rank"], D, True
            )
            warm["W_bf"] = pack_tensor(take_w(D), 1, D, False)
            warm["W_bt"] = pack_tensor(take_w(D), 1, D, False)
        else:
            warm["W_pol"] = pack_tensor(take_w(D), 1, D, False)
            warm["U_pol"] = pack_tensor(
                take_w(game["pol_rank"] * D), game["pol_rank"], D, True
            )
            warm["V_pol"] = pack_tensor(
                take_w(game["pol_rank"] * D), game["pol_rank"], D, True
            )
            warm["V_gap"] = pack_tensor(
                take_w(game["pol_rank"] * game["C_in"]),
                1,
                game["pol_rank"] * game["C_in"],
                False,
            )
            warm["b_pol"] = pack_tensor(take_w(1), 1, 1, False)
            if game["policy_mode"] == 1:
                warm["W_pass"] = pack_tensor(take_w(D), 1, D, False)
                warm["W_pass_gap"] = pack_tensor(take_w(game["C_in"]), 1, game["C_in"], False)
                warm["b_pass"] = pack_tensor(take_w(1), 1, 1, False)

        if val_head_mode == 1:
            warm["W_wdl"] = pack_tensor(take_w(3 * feat_dim), 3, feat_dim, True)
            warm["b_wdl"] = pack_tensor(take_w(3), 1, 3, False)
        elif val_head_mode == 2:
            warm["W_vh"] = pack_tensor(take_w(val_hid * feat_dim), val_hid, feat_dim, True)
            warm["b_vh"] = pack_tensor(take_w(val_hid), 1, val_hid, False)
            warm["W_wdl"] = pack_tensor(take_w(3 * val_hid), 3, val_hid, True)
            warm["b_wdl"] = pack_tensor(take_w(3), 1, 3, False)
        else:
            warm["W_val_mean"] = pack_tensor(take_w(D), 1, D, False)
            warm["W_val_std"] = pack_tensor(take_w(D), 1, D, False)
            warm["W_val_gap"] = pack_tensor(take_w(game["C_in"]), 1, game["C_in"], False)
            warm["b_val"] = pack_tensor(take_w(1), 1, 1, False)
            warm["W_mar_mean"] = pack_tensor(take_w(D), 1, D, False)
            warm["W_mar_std"] = pack_tensor(take_w(D), 1, D, False)
            warm["W_mar_gap"] = pack_tensor(take_w(game["C_in"]), 1, game["C_in"], False)
            warm["b_mar"] = pack_tensor(take_w(1), 1, 1, False)

        if game["n_promo"] > 0:
            warm["W_promo"] = pack_tensor(
                take_w(game["n_promo"] * feat_dim), game["n_promo"], feat_dim, True
            )
            warm["b_promo"] = pack_tensor(take_w(game["n_promo"]), 1, game["n_promo"], False)
            if promo_mode == 1:
                warm["W_promo_from"] = pack_tensor(take_w(game["n_promo"] * D), game["n_promo"], D, True)
                warm["W_promo_to"] = pack_tensor(take_w(game["n_promo"] * D), game["n_promo"], D, True)
        assert cur == tot_w

        return {"game": game, "frozen": frozen, "cand": cand, "warm": warm}


def load_mgv4(path: str) -> Dict:
    return load_mgv3(path)


# =============================================================================
# 3. Pre-Folding & Tensor-Core Weight Packing Helpers
# =============================================================================
LOG2E = 1.44269504088896340736


def spf(x: float) -> float:
    return x if x > 20.0 else math.log1p(math.exp(x))


def sigf(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def build_head_ops(
    H: int,
    abw: List[float],
    ang: List[float],
    vsc: List[float],
    rv: List[float],
    beta_r: List[float],
    om_r: List[float],
    gam_r: List[float],
    om2_r: List[float],
    gam2_r: List[float],
) -> Dict[str, List[float]]:
    Q_log2: List[float] = []
    V_mat: List[float] = []
    c_om: List[float] = []
    gam: List[float] = []
    c_om2: List[float] = []
    gam2: List[float] = []
    for h in range(H):
        a, b, wx, wy, wz = abw[h * 5 : h * 5 + 5]
        th, ph = ang[h * 2 : h * 2 + 2]
        sth, cth = math.sin(th), math.cos(th)
        sph, cph = math.sin(ph), math.cos(ph)
        u0, u1, u2 = sth * cph, sth * sph, cth
        M = [
            a + b * u0 * u0, b * u0 * u1 - wz, b * u0 * u2 + wy,
            b * u1 * u0 + wz, a + b * u1 * u1, b * u1 * u2 - wx,
            b * u2 * u0 - wy, b * u2 * u1 + wx, a + b * u2 * u2,
        ]
        bt_l2 = spf(beta_r[h]) * LOG2E
        # Q_mat = bt * M^T (so q = Q_mat * s)
        for r in range(3):
            for c in range(3):
                Q_log2.append(bt_l2 * M[c * 3 + r])
        vx, vy, vz = rv[h * 3 : h * 3 + 3]
        d2 = 2.0 / (1.0 + vx * vx + vy * vy + vz * vz)
        vs = vsc[h]
        V_mat.extend([
            vs * (1.0 - d2 * (vy * vy + vz * vz)), vs * (d2 * (vx * vy - vz)), vs * (d2 * (vx * vz + vy)),
            vs * (d2 * (vx * vy + vz)), vs * (1.0 - d2 * (vx * vx + vz * vz)), vs * (d2 * (vy * vz - vx)),
            vs * (d2 * (vx * vz - vy)), vs * (d2 * (vy * vz + vx)), vs * (1.0 - d2 * (vx * vx + vy * vy)),
        ])
        c_om.append(spf(om_r[h]))
        gam.append(0.8 * sigf(gam_r[h]))
        c_om2.append(spf(om2_r[h]))
        gam2.append(0.8 * sigf(gam2_r[h]))
    return {
        "Q_log2": Q_log2,
        "V_mat": V_mat,
        "c_om": c_om,
        "gam": gam,
        "c_om2": c_om2,
        "gam2": gam2,
    }


def ceil_mult(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m


def align16(x: int) -> int:
    return (x + 15) & ~15


def pack_mat_fp16_u32(
    vals: List[float],
    rows: int,
    cols: int,
    rows_pad: int,
    k_pad: int,
    row_stride_half: int,
    col_offset: int = 0,
    src_stride: int = -1,
) -> List[int]:
    """Pack row-major float matrix [rows, cols] into padded FP16 pairs (uint32_t)."""
    if src_stride <= 0:
        src_stride = cols
    assert row_stride_half % 2 == 0 and row_stride_half >= k_pad
    out_u32: List[int] = []
    for r in range(rows_pad):
        row_h = [0] * row_stride_half
        if r < rows:
            base = r * src_stride + col_offset
            for c in range(cols):
                row_h[c] = float_to_fp16_bits(vals[base + c])
        for p in range(0, row_stride_half, 2):
            out_u32.append((row_h[p + 1] << 16) | row_h[p])
    return out_u32


def pack_mat_int8_perm_u32(
    q_vals: List[int],
    rows: int,
    cols: int,
    rows_pad: int,
    k_pad: int,
    row_stride_u32: int,
    col_offset: int = 0,
    src_stride: int = -1,
) -> List[int]:
    """
    Pack int8 matrix [rows, cols] into pre-permuted biased uint8 (q+128) uint32 words
    for exact 4-instruction prmt+sub.f16x2 -> m16n8k16 B operand loading!
    For each 16-col K-block and tg in 0..3:
      word[tg] = { u[tg*2+0], u[tg*2+1], u[tg*2+8], u[tg*2+9] }
    Zero padding uses biased value 128 (0x80 => q=0).
    """
    if src_stride <= 0:
        src_stride = cols
    assert k_pad % 16 == 0 and row_stride_u32 >= (k_pad // 4)
    out: List[int] = []
    for r in range(rows_pad):
        row_u = [128] * k_pad
        if r < rows:
            base = r * src_stride + col_offset
            for c in range(cols):
                row_u[c] = (q_vals[base + c] + 128) & 0xFF
        words = [0x80808080] * row_stride_u32
        widx = 0
        for k0 in range(0, k_pad, 16):
            for tg in range(4):
                b0 = row_u[k0 + tg * 2 + 0]
                b1 = row_u[k0 + tg * 2 + 1]
                b2 = row_u[k0 + tg * 2 + 8]
                b3 = row_u[k0 + tg * 2 + 9]
                words[widx] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                widx += 1
        out.extend(words)
    return out


def pack_mlp_chunks_fp16(
    wup_vals: List[float],
    wdn_vals: List[float],
    D: int,
    d_hid: int,
    D_pad: int,
    DH_pad: int,
    D_h_stride: int,
    wdn_h_stride: int,
    wup_src_stride: int = -1,
) -> List[int]:
    """Pack [N_CHUNKS] contiguous chunks of (W_up_mid[16, D_h_stride], W_dn[D_pad, wdn_h_stride])."""
    if wup_src_stride <= 0:
        wup_src_stride = 2 * D
    n_chunks = DH_pad // 16
    out: List[int] = []
    for c in range(n_chunks):
        j0 = c * 16
        # W_up_mid rows [j0 .. j0+15], cols [0 .. D-1]
        for r in range(16):
            row_h = [0] * D_h_stride
            j = j0 + r
            if j < d_hid:
                base = j * wup_src_stride
                for d in range(D):
                    row_h[d] = float_to_fp16_bits(wup_vals[base + d])
            for p in range(0, D_h_stride, 2):
                out.append((row_h[p + 1] << 16) | row_h[p])
        # W_dn rows [0 .. D_pad-1], cols [j0 .. j0+15]
        for d in range(D_pad):
            row_h = [0] * wdn_h_stride
            if d < D:
                base = d * d_hid
                for r in range(16):
                    j = j0 + r
                    if j < d_hid:
                        row_h[r] = float_to_fp16_bits(wdn_vals[base + j])
            for p in range(0, wdn_h_stride, 2):
                out.append((row_h[p + 1] << 16) | row_h[p])
    return out


def pack_mlp_chunks_int8(
    wup_q: List[int],
    wdn_q: List[int],
    D: int,
    d_hid: int,
    D_pad: int,
    DH_pad: int,
    D_i8_stride_u32: int,
    wup_src_stride: int = -1,
) -> List[int]:
    """Pack [N_CHUNKS] contiguous pre-permuted INT8 chunks of (W_up_mid[16, D_i8_stride_u32], W_dn[D_pad, 4])."""
    if wup_src_stride <= 0:
        wup_src_stride = 2 * D
    n_chunks = DH_pad // 16
    out: List[int] = []
    for c in range(n_chunks):
        j0 = c * 16
        # W_up_mid slice [16, D]
        for r in range(16):
            row_u = [128] * D_pad
            j = j0 + r
            if j < d_hid:
                base = j * wup_src_stride
                for d in range(D):
                    row_u[d] = (wup_q[base + d] + 128) & 0xFF
            words = [0x80808080] * D_i8_stride_u32
            widx = 0
            for k0 in range(0, D_pad, 16):
                for tg in range(4):
                    words[widx] = (
                        row_u[k0 + tg * 2 + 0]
                        | (row_u[k0 + tg * 2 + 1] << 8)
                        | (row_u[k0 + tg * 2 + 8] << 16)
                        | (row_u[k0 + tg * 2 + 9] << 24)
                    )
                    widx += 1
            out.extend(words)
        # W_dn slice [D_pad, 16] -> 4 uint32 per row (16 bytes = 1 uint4 -> 0 bank conflicts!)
        for d in range(D_pad):
            row_u = [128] * 16
            if d < D:
                base = d * d_hid
                for r in range(16):
                    j = j0 + r
                    if j < d_hid:
                        row_u[r] = (wdn_q[base + j] + 128) & 0xFF
            for tg in range(4):
                out.append(
                    row_u[tg * 2 + 0]
                    | (row_u[tg * 2 + 1] << 8)
                    | (row_u[tg * 2 + 8] << 16)
                    | (row_u[tg * 2 + 9] << 24)
                )
    return out


def pack_mat_e4m3_perm_u32(
    f8_codes: List[int],
    rows: int,
    cols: int,
    rows_pad: int,
    k_pad: int,
    row_stride_u32: int,
    col_offset: int = 0,
    src_stride: int = -1,
) -> List[int]:
    """
    Pack FP8 E4M3 codes [rows, cols] into pre-permuted uint32 words for 2-instruction
    sm_89 `cvt.rn.f16x2.e4m3x2` -> m16n8k16 B operand loading (zero padding = 0x00).
    """
    if src_stride <= 0:
        src_stride = cols
    assert k_pad % 16 == 0 and row_stride_u32 >= (k_pad // 4)
    out: List[int] = []
    for r in range(rows_pad):
        row_u = [0] * k_pad
        if r < rows:
            base = r * src_stride + col_offset
            for c in range(cols):
                row_u[c] = f8_codes[base + c] & 0xFF
        words = [0] * row_stride_u32
        widx = 0
        for k0 in range(0, k_pad, 16):
            for tg in range(4):
                b0 = row_u[k0 + tg * 2 + 0]
                b1 = row_u[k0 + tg * 2 + 1]
                b2 = row_u[k0 + tg * 2 + 8]
                b3 = row_u[k0 + tg * 2 + 9]
                words[widx] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                widx += 1
        out.extend(words)
    return out


def pack_mlp_chunks_e4m3(
    wup_f8: List[int],
    wdn_f8: List[int],
    D: int,
    d_hid: int,
    D_pad: int,
    DH_pad: int,
    D_i8_stride_u32: int,
    wup_src_stride: int = -1,
) -> List[int]:
    """Pack [N_CHUNKS] contiguous pre-permuted FP8 E4M3 chunks of (W_up_mid[16, D_i8_stride_u32], W_dn[D_pad, 4])."""
    if wup_src_stride <= 0:
        wup_src_stride = 2 * D
    n_chunks = DH_pad // 16
    out: List[int] = []
    for c in range(n_chunks):
        j0 = c * 16
        for r in range(16):
            row_u = [0] * D_pad
            j = j0 + r
            if j < d_hid:
                base = j * wup_src_stride
                for d in range(D):
                    row_u[d] = wup_f8[base + d] & 0xFF
            words = [0] * D_i8_stride_u32
            widx = 0
            for k0 in range(0, D_pad, 16):
                for tg in range(4):
                    words[widx] = (
                        row_u[k0 + tg * 2 + 0]
                        | (row_u[k0 + tg * 2 + 1] << 8)
                        | (row_u[k0 + tg * 2 + 8] << 16)
                        | (row_u[k0 + tg * 2 + 9] << 24)
                    )
                    widx += 1
            out.extend(words)
        for d in range(D_pad):
            row_u = [0] * 16
            if d < D:
                base = d * d_hid
                for r in range(16):
                    j = j0 + r
                    if j < d_hid:
                        row_u[r] = wdn_f8[base + j] & 0xFF
            for tg in range(4):
                out.append(
                    row_u[tg * 2 + 0]
                    | (row_u[tg * 2 + 1] << 8)
                    | (row_u[tg * 2 + 8] << 16)
                    | (row_u[tg * 2 + 9] << 24)
                )
    return out


def pack_mat_e4m3_k32_u32(
    f8_codes: List[int],
    rows: int,
    cols: int,
    rows_pad: int,
    k_pad: int,
    row_stride_u32: int,
    col_offset: int = 0,
    src_stride: int = -1,
) -> List[int]:
    """
    Pack contiguous row-major FP8 E4M3 codes [rows, cols] into uint32 words (4 bytes/u32)
    for direct sm_89 `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32` B-operand loading
    (zero permutation, zero dequant instructions, zero padding = 0x00).
    """
    if src_stride <= 0:
        src_stride = cols
    assert k_pad % 32 == 0 and row_stride_u32 >= (k_pad // 4)
    out: List[int] = []
    for r in range(rows_pad):
        row_u = [0] * k_pad
        if r < rows:
            base = r * src_stride + col_offset
            for c in range(cols):
                row_u[c] = f8_codes[base + c] & 0xFF
        words = [0] * row_stride_u32
        for widx in range(k_pad // 4):
            c0 = widx * 4
            words[widx] = (
                row_u[c0 + 0]
                | (row_u[c0 + 1] << 8)
                | (row_u[c0 + 2] << 16)
                | (row_u[c0 + 3] << 24)
            )
        out.extend(words)
    return out


def pack_mlp_chunks_e4m3_k32(
    wup_f8: List[int],
    wdn_f8: List[int],
    D: int,
    d_hid: int,
    D_pad: int,
    D_pad_k32: int,
    DH_pad_k32: int,
    D_fp8tc_stride_u32: int,
    Wdn_fp8tc_stride_u32: int,
    wup_src_stride: int = -1,
) -> List[int]:
    """
    Pack [DH_pad_k32 // 32] contiguous 32-hidden-channel chunks of
    (W_up_mid[32, D_fp8tc_stride_u32], W_dn[D_pad, Wdn_fp8tc_stride_u32])
    for direct sm_89 FP8xFP8 `m16n8k32` Tensor-Core MMA (2x fewer chunks & barriers!).
    """
    if wup_src_stride <= 0:
        wup_src_stride = 2 * D
    n_chunks = DH_pad_k32 // 32
    out: List[int] = []
    for c in range(n_chunks):
        j0 = c * 32
        # W_up_mid slice [32, D]
        for r in range(32):
            row_u = [0] * D_pad_k32
            j = j0 + r
            if j < d_hid:
                base = j * wup_src_stride
                for d in range(D):
                    row_u[d] = wup_f8[base + d] & 0xFF
            words = [0] * D_fp8tc_stride_u32
            for widx in range(D_pad_k32 // 4):
                c0 = widx * 4
                words[widx] = (
                    row_u[c0 + 0]
                    | (row_u[c0 + 1] << 8)
                    | (row_u[c0 + 2] << 16)
                    | (row_u[c0 + 3] << 24)
                )
            out.extend(words)
        # W_dn slice [D_pad, 32] -> 8 active u32s padded to Wdn_fp8tc_stride_u32 (12 u32 = 3 uint4 -> 0 BC!)
        for d in range(D_pad):
            row_u = [0] * 32
            if d < D:
                base = d * d_hid
                for r in range(32):
                    j = j0 + r
                    if j < d_hid:
                        row_u[r] = wdn_f8[base + j] & 0xFF
            words = [0] * Wdn_fp8tc_stride_u32
            for widx in range(8):
                c0 = widx * 4
                words[widx] = (
                    row_u[c0 + 0]
                    | (row_u[c0 + 1] << 8)
                    | (row_u[c0 + 2] << 16)
                    | (row_u[c0 + 3] << 24)
                )
            out.extend(words)
    return out


def pad_mat_cols_grouped(
    vals: List, rows: int, D: int, G: int, D_g_pad: int, zero_val=0
) -> List:
    """Expand [rows, D] -> [rows, G * D_g_pad] by inserting zero_val in each group's padding gap."""
    if G == 1:
        D_st = D_g_pad
        if D_st == D:
            return list(vals)
        out = [zero_val] * (rows * D_st)
        for r in range(rows):
            out[r * D_st : r * D_st + D] = vals[r * D : (r + 1) * D]
        return out
    D_g = D // G
    D_st = G * D_g_pad
    out = [zero_val] * (rows * D_st)
    for r in range(rows):
        for g in range(G):
            src0 = r * D + g * D_g
            dst0 = r * D_st + g * D_g_pad
            out[dst0 : dst0 + D_g] = vals[src0 : src0 + D_g]
    return out


def pad_mat_rows_grouped(
    vals: List, D: int, cols: int, G: int, D_g_pad: int, zero_val=0
) -> List:
    """Expand [D, cols] -> [G * D_g_pad, cols] by inserting zero rows in each group's padding gap."""
    D_g = D // G
    D_st = G * D_g_pad
    out = [zero_val] * (D_st * cols)
    for g in range(G):
        for dg in range(D_g):
            src_r = g * D_g + dg
            dst_r = g * D_g_pad + dg
            out[dst_r * cols : (dst_r + 1) * cols] = vals[src_r * cols : (src_r + 1) * cols]
    return out


def pad_vec_grouped(vals: List, D: int, G: int, D_g_pad: int, zero_val=0.0) -> List:
    """Expand [D] -> [G * D_g_pad] with zero_val in each group's padding gap."""
    D_g = D // G
    D_st = G * D_g_pad
    out = [zero_val] * D_st
    for g in range(G):
        out[g * D_g_pad : g * D_g_pad + D_g] = vals[g * D_g : (g + 1) * D_g]
    return out


def compute_model_roofline_stats(ir: Dict) -> Dict:
    """Compute exact analytical FLOPs/board and byte footprints for roofline analysis."""
    g = ir["game"]
    w = ir["warm"]
    N, Nm, C_in = g["N"], g["Nm"], g["C_in"]
    H, D, dh, K, Km = w["H"], w["D"], w["d_hid"], w["K"], w["Km"]
    G = max(1, w.get("mlp_groups", 1))
    D_g = D // G
    d_g = dh // G
    r0 = w.get("tether_rank", 0)
    r_c = w.get("mlp_cross_rank", 0)
    r_rel = w.get("erel_rank", 0)
    teth = w.get("tether_mode", 0)
    vhm = w.get("val_head_mode", 0)
    vh = w.get("val_hid", 0)
    pm = w.get("promo_mode", 0)

    # Phase 0: W_in + synth layers
    fl_p0 = 2 * N * D * C_in
    synth_params = 0
    for idx, ly in enumerate(list(ir["frozen"]) + ([ir["cand"]] if ir["cand"] is not None else [])):
        c_in, c_mid, c_out, c_gap = ly["c_in"], ly["c_mid"], ly["c_out"], ly["c_gap"]
        f0_t = ly.get("f0_type", 0)
        c_conv = ly.get("c_conv", 3 * c_mid)
        r_gap = ly.get("r_gap", 0)
        eff_gap = ly.get("eff_gap", c_gap)
        has_worth = ly.get("has_worth", ly["is_frozen"])
        fl_p0 += 2 * N * c_mid * c_in
        fl_p0 += 2 * N * (c_mid * 34 if f0_t == 1 else c_conv * 9)
        fl_p0 += 4 * N * c_out * c_conv
        fold_orth = has_worth and ly["is_frozen"] and (idx == len(ir["frozen"]) - 1) and (ir["cand"] is None)
        if has_worth and not fold_orth:
            fl_p0 += 2 * N * c_out * c_out
        fl_p0 += 2 * N * D * c_out
        dw_p = (c_mid * 34) if f0_t == 1 else (c_conv * 9)
        synth_params += (
            c_mid * c_in + c_mid + dw_p + (r_gap * c_gap if r_gap > 0 else 0)
            + 2 * c_conv * eff_gap + 2 * (c_out * c_conv + c_out)
            + (c_out * c_out if has_worth else 0)
        )

    fl_p1 = 2 * N * dh * D_g + (2 * N * H * 9 if teth == 1 else 0) + (2 * N * r0 * (D + dh) if (teth == 1 and r0 > 0) else 0) + (2 * N * r_c * D if r_c > 0 else 0)
    fl_fine_attn = K * (16 * N * N * H + N * H * 96)
    fl_fine_mlp = K * (4 * N * dh * D_g + 4 * N * dh + (4 * N * r_c * D + 4 * N * r_c if r_c > 0 else 0) + N * H * 60)
    fl_macro = 0
    if w["has_macro"] and Km > 0:
        n_prol = 2 if w["use_vcycle"] else 1
        fl_macro = Km * (16 * Nm * Nm * H + Nm * H * 96) + n_prol * (N * H * 60)
    feat_dim = 2 * D + C_in
    fl_val = (2 * 3 * feat_dim) if vhm == 1 else ((2 * vh * feat_dim + 2 * 3 * vh) if vhm == 2 else (4 * feat_dim))
    fl_promo = 2 * g["n_promo"] * feat_dim + (4 * N * g["n_promo"] * D if (pm == 1 and g["n_promo"] > 0) else 0)
    fl_readout = fl_val + fl_promo
    if g["policy_mode"] == 2:
        fl_readout += 2 * N * (2 * g["pol_rank"] * D + 2 * D) + 2 * N * N * g["pol_rank"]
    else:
        fl_readout += 2 * N * D + 2 * g["pol_rank"] * (D + C_in)

    total_flops = fl_p0 + fl_p1 + fl_fine_attn + fl_fine_mlp + fl_macro + fl_readout

    # Exact warm param count
    warm_params = D * C_in + D + sum(D * cd for cd in w["sock_dims"])
    warm_params += H * (5 + 2 + 1 + 3 + 3) + ((H * r_rel + r_rel * g["rel_bins"]) if r_rel > 0 else (H * g["rel_bins"]))
    if teth == 0 and G == 1:
        warm_params += dh * 2 * D
        mlp_params = dh * 2 * D + D * dh
    else:
        mlp_wup = dh * D_g + (H * 9 + (dh * r0 + r0 * D if r0 > 0 else 0) if teth == 1 else dh * D_g)
        mlp_cross = (r_c * D + r_c + D * r_c) if r_c > 0 else 0
        warm_params += mlp_wup + mlp_cross
        mlp_params = mlp_wup + D * d_g + mlp_cross
    warm_params += dh + D * d_g + D + 2 * H
    if w["has_macro"]:
        warm_params += H * (5 + 2 + 1 + 3 + g["macro_rel_bins"] + 5)
    if g["policy_mode"] == 2:
        warm_params += g["pol_rank"] * D * 2 + D * 2
    else:
        warm_params += D + g["pol_rank"] * D * 2 + g["pol_rank"] * C_in + 1
        if g["policy_mode"] == 1:
            warm_params += D + C_in + 1
    if vhm == 1:
        warm_params += 3 * feat_dim + 3
    elif vhm == 2:
        warm_params += vh * feat_dim + vh + 3 * vh + 3
    else:
        warm_params += 2 * (feat_dim + 1)
    if g["n_promo"] > 0:
        warm_params += g["n_promo"] * (feat_dim + 1) + (2 * g["n_promo"] * D if pm == 1 else 0)

    total_params = synth_params + warm_params
    promo_floats = (2 * N * g["n_promo"]) if (pm == 1 and g["n_promo"] > 0) else g["n_promo"]
    io_bytes = C_in * N + (g["n_actions"] + 2 + promo_floats) * 4
    w_tick_elems = dh * D_g + D * d_g + (2 * r_c * D if r_c > 0 else 0)
    return {
        "total_params": int(total_params),
        "mlp_params": int(mlp_params),
        "flops_per_board": int(total_flops),
        "flops_breakdown": {
            "phase0_synth": int(fl_p0),
            "phase1_ups0": int(fl_p1),
            "fine_attn": int(fl_fine_attn),
            "fine_mlp": int(fl_fine_mlp),
            "macro_vcycle": int(fl_macro),
            "readout": int(fl_readout),
        },
        "weight_bytes_fp16": int(total_params * 2),
        "weight_bytes_8bit": int(total_params + 32 * H + (H * 9 if teth == 1 else 0)),
        "io_bytes_per_board": int(io_bytes),
        "tier3_l2_bytes_fp16": int(K * w_tick_elems * 2 + K * N * (dh + r_c) * 4),
        "tier3_l2_bytes_8bit": int(K * w_tick_elems * 1 + K * N * (dh + r_c) * 4),
    }


def matmul_f64(A: List[float], B: List[float], M: int, N: int, K: int) -> List[float]:
    """C[M, N] = A[M, K] @ B[K, N] in FP64."""
    C = [0.0] * (M * N)
    for m in range(M):
        for n in range(N):
            s = 0.0
            for k in range(K):
                s += float(A[m * K + k]) * float(B[k * N + n])
            C[m * N + n] = s
    return C


def fmt_u32_array(name: str, arr: List[int], per_line: int = 12) -> str:
    lines = [f"alignas(16) static constexpr uint32_t {name}[{max(1, len(arr))}] = {{"]
    if not arr:
        lines.append("  0u")
    else:
        for i in range(0, len(arr), per_line):
            chunk = ", ".join(f"0x{v & 0xFFFFFFFF:08x}u" for v in arr[i : i + per_line])
            lines.append("  " + chunk + ("," if i + per_line < len(arr) else ""))
    lines.append("};")
    return "\n".join(lines)


def fmt_f32_array(name: str, arr: List[float], per_line: int = 8) -> str:
    """Emit exact bit-preserving float literals via hex float / %.9g."""
    lines = [f"alignas(16) static constexpr float {name}[{max(1, len(arr))}] = {{"]
    if not arr:
        lines.append("  0.0f")
    else:
        for i in range(0, len(arr), per_line):
            items = []
            for v in arr[i : i + per_line]:
                fv = u32_to_float(float_to_u32(v))
                if fv == 0.0:
                    items.append("0.0f")
                else:
                    s = f"{fv:.9g}"
                    if "." not in s and "e" not in s and "E" not in s:
                        s += ".0"
                    items.append(s + "f")
            lines.append("  " + ", ".join(items) + ("," if i + per_line < len(arr) else ""))
    lines.append("};")
    return "\n".join(lines)


ARCH_SMEM_PROFILES: Dict[str, Dict] = {
    "sm_80":   {"cc": 800,  "optin_bytes": 166912, "safe_bytes": 163840, "has_fp8_tc": False, "has_nvfp4_tc": False},
    "sm_86":   {"cc": 860,  "optin_bytes": 101376, "safe_bytes": 99840,  "has_fp8_tc": False, "has_nvfp4_tc": False},
    "sm_89":   {"cc": 890,  "optin_bytes": 101376, "safe_bytes": 99840,  "has_fp8_tc": True,  "has_nvfp4_tc": False},
    "sm_90":   {"cc": 900,  "optin_bytes": 232448, "safe_bytes": 229376, "has_fp8_tc": True,  "has_nvfp4_tc": False},
    "sm_120":  {"cc": 1200, "optin_bytes": 101376, "safe_bytes": 99840,  "has_fp8_tc": True,  "has_nvfp4_tc": False},
    "sm_120a": {"cc": 1200, "optin_bytes": 101376, "safe_bytes": 99840,  "has_fp8_tc": True,  "has_nvfp4_tc": True},
}


# =============================================================================
# 4. Layout Planner & Complete CUDA/PTX Header Emitter
# =============================================================================
def plan_model_layout(
    ir: Dict,
    knobs: Optional[Dict] = None,
    precisions: Sequence[str] = ("fp16", "int8"),
) -> Dict:
    knobs = knobs or {}
    arch = str(knobs.get("arch", "sm_89")).lower()
    if arch not in ARCH_SMEM_PROFILES:
        raise ValueError(f"Unsupported --arch={arch!r}; valid: {', '.join(sorted(ARCH_SMEM_PROFILES))}")
    arch_prof = ARCH_SMEM_PROFILES[arch]
    prec_set = set(precisions)
    g = ir["game"]
    w = ir["warm"]
    N, R, C = g["N"], g["R"], g["C"]
    Rm, Cm, Nm = g["Rm"], g["Cm"], g["Nm"]
    C_in = g["C_in"]
    H, D, dh = w["H"], w["D"], w["d_hid"]

    G = max(1, w.get("mlp_groups", 1))
    H_g = H // G
    D_g = D // G
    d_g = dh // G
    tether_mode = w.get("tether_mode", 0)
    tether_rank = w.get("tether_rank", 0)
    r_c = w.get("mlp_cross_rank", 0)
    val_head_mode = w.get("val_head_mode", 0)
    val_hid = w.get("val_hid", 0)
    promo_mode = w.get("promo_mode", 0)

    M_tiles = (N + 15) // 16
    D_g_pad = ceil_mult(D_g, 32) if (G > 1 and "fp8_tc" in prec_set) else ceil_mult(D_g, 16)
    D_g_pad_k32 = ceil_mult(D_g, 32)
    D_g_pad_eff = max(D_g_pad, D_g_pad_k32) if ("fp8_tc" in prec_set) else D_g_pad
    D_pad = G * D_g_pad
    D_pad_k32 = G * D_g_pad_k32 if G > 1 else ceil_mult(D, 32)
    D_pad_eff = G * D_g_pad_eff
    D_state_pad_k32 = ceil_mult(D_pad_eff, 32)

    DH_g_pad = ceil_mult(d_g, 16)
    DH_g_pad_k32 = ceil_mult(d_g, 32)
    DH_pad = G * DH_g_pad
    DH_pad_k32 = G * DH_g_pad_k32
    RC_pad = ceil_mult(r_c, 16) if r_c > 0 else 0
    RC_pad_k32 = ceil_mult(r_c, 32) if r_c > 0 else 0

    D_g_n_tiles = D_g_pad // 8
    D_n_tiles = D_pad // 8

    split_cta = int(knobs.get("split_cta", 1))
    if split_cta not in (1, 2, 4):
        raise ValueError(f"Unsupported split_cta={split_cta}; valid: 1, 2, 4")
    if split_cta > 1 and H < split_cta:
        split_cta = 1
    if G == 2 and split_cta > 1 and (H_g < (split_cta // 2)):
        split_cta = 1
    fuse_epilogue = str(knobs.get("fuse_epilogue", "0")).lower() in ("1", "true", "yes")
    chess_factorized = (
        str(knobs.get("chess_factorized", "0")).lower() in ("1", "true", "yes")
        and (g["policy_mode"] == 2)
    )

    # Optimal warp grid per board geometry (with optional autotune overrides):
    req_warps_n = str(knobs.get("warps_n", "auto")).lower()
    req_num_warps = str(knobs.get("num_warps", "auto")).lower()

    if G == 2:
        can_2w = (M_tiles <= 6) and (D_g_n_tiles >= 4)
        if req_warps_n == "2" and M_tiles <= 8 and D_g_n_tiles >= 4:
            warps_m, warps_n = M_tiles, 2
            num_warps = warps_m * 2
        elif req_warps_n == "1":
            warps_m, warps_n = min(M_tiles, 8), 1
            num_warps = max(warps_m, 4) if req_num_warps == "auto" else max(warps_m, int(req_num_warps))
            if req_num_warps == "auto" and M_tiles >= 4:
                num_warps = 8
        elif can_2w:
            warps_m, warps_n = M_tiles, 2
            num_warps = warps_m * 2
        else:
            warps_m, warps_n = min(M_tiles, 8), 1
            num_warps = 8 if req_num_warps == "auto" else max(warps_m, int(req_num_warps))
        if warps_n == 2:
            nt_h0, nt_h1 = D_g_n_tiles, D_g_n_tiles
            nt_g0 = max(3, ((D_g_n_tiles // 2 + 2) // 3) * 3)
            if nt_g0 >= D_g_n_tiles:
                nt_g0 = max(3, ((D_g_n_tiles - 1) // 3) * 3)
            nt_g1 = D_g_n_tiles - nt_g0
        else:
            nt_h0, nt_h1 = D_n_tiles, 0
            nt_g0, nt_g1 = D_g_n_tiles, 0
    elif req_warps_n == "2" and M_tiles <= 8 and D_n_tiles >= 6:
        warps_m, warps_n = M_tiles, 2
        num_warps = warps_m * 2
        nt_h0 = max(3, ((D_n_tiles // 2 + 2) // 3) * 3)
        if nt_h0 >= D_n_tiles:
            nt_h0 = ((D_n_tiles - 1) // 3) * 3
        nt_h1 = D_n_tiles - nt_h0
        nt_g0, nt_g1 = nt_h0, nt_h1
    elif req_warps_n == "1":
        warps_m, warps_n = min(M_tiles, 8), 1
        num_warps = max(warps_m, 4) if req_num_warps == "auto" else max(warps_m, int(req_num_warps))
        if req_num_warps == "auto" and M_tiles >= 4:
            num_warps = 8
        nt_h0, nt_h1 = D_n_tiles, 0
        nt_g0, nt_g1 = D_g_n_tiles, 0
    elif M_tiles == 4 and D_n_tiles >= 6:
        warps_m, warps_n = 4, 2
        num_warps = 8
        nt_h0 = max(3, ((D_n_tiles // 2 + 2) // 3) * 3)
        if nt_h0 >= D_n_tiles:
            nt_h0 = ((D_n_tiles - 1) // 3) * 3
        nt_h1 = D_n_tiles - nt_h0
        nt_g0, nt_g1 = nt_h0, nt_h1
    elif M_tiles <= 2:
        warps_m, warps_n = M_tiles, 1
        num_warps = 4 if req_num_warps == "auto" else max(warps_m, int(req_num_warps))
        nt_h0, nt_h1 = D_n_tiles, 0
        nt_g0, nt_g1 = D_g_n_tiles, 0
    else:
        warps_m, warps_n = min(M_tiles, 8), 1
        num_warps = 8 if req_num_warps == "auto" else max(warps_m, int(req_num_warps))
        nt_h0, nt_h1 = D_n_tiles, 0
        nt_g0, nt_g1 = D_g_n_tiles, 0

    block_threads = num_warps * 32
    max_nt_warp = max(nt_h0, nt_h1) if warps_n == 2 else D_n_tiles
    max_nt_warp_sp = max(nt_g0, nt_g1) if (G == 2 and warps_n == 2) else max_nt_warp

    req_hoist_a = str(knobs.get("hoist_a", "auto")).lower()
    hoist_a = True if req_hoist_a in ("auto", "1", "true") else False
    ex2_mode = str(knobs.get("ex2_mode", "pair")).lower()
    if ex2_mode not in ("pair", "scalar"):
        raise ValueError(f"Unsupported ex2_mode={ex2_mode!r}")
    req_min_blocks = str(knobs.get("launch_bounds_min_blocks", "auto")).lower()
    req_smem_tier = str(knobs.get("smem_tier", "auto")).lower()
    req_erel_smem = str(knobs.get("erel_smem", "auto")).lower()

    # Zero-bank-conflict SMEM strides (drop +4/+8 bank pad on large prime boards like Hex 11x11 to preserve Tier 2!):
    D_f32_stride = D_pad_eff if (D_pad_eff % 16 == 8) else (D_pad_eff + 8)
    if 2 * N * D_f32_stride * 4 > 64000 and (D_pad_eff % 16 == 0):
        D_f32_stride = D_pad_eff + 4
    if 2 * N * D_f32_stride * 4 > 76000:
        D_f32_stride = D_pad_eff
    D_h_stride = D_g_pad + 8
    D_h_stride_u32 = D_h_stride // 2
    Wdn_h_stride = 24
    Wdn_h_stride_u32 = 12
    D_i8_stride_u32 = ((D_g_pad // 16) | 1) * 4
    Wdn_i8_stride_u32 = 4
    D_fp8tc_stride_u32 = ((((D_g_pad_k32 // 4) + 3) // 4) | 1) * 4
    Wdn_fp8tc_stride_u32 = 8 if (D_g_pad >= 112 or (G == 2 and D_g_pad >= 64)) else 12

    DC_h_stride = D_pad + 8
    DC_h_stride_u32 = DC_h_stride // 2
    DC_i8_stride_u32 = ((D_pad // 16) | 1) * 4
    DC_fp8tc_stride_u32 = ((((D_state_pad_k32 // 4) + 3) // 4) | 1) * 4
    WdnC_fp8tc_stride_u32 = 8 if D_pad >= 112 else 12

    n_chunks_g = DH_g_pad // 16
    n_chunks = G * n_chunks_g
    n_chunks_g_k32 = DH_g_pad_k32 // 32
    n_chunks_k32 = G * n_chunks_g_k32
    n_cross_chunks = RC_pad // 16
    n_cross_chunks_k32 = RC_pad_k32 // 32

    chunk_f16_u32 = 16 * D_h_stride_u32 + D_g_pad * Wdn_h_stride_u32
    chunk_i8_u32 = 16 * D_i8_stride_u32 + D_g_pad * Wdn_i8_stride_u32
    chunk_fp8tc_u32 = 32 * D_fp8tc_stride_u32 + D_g_pad * Wdn_fp8tc_stride_u32
    chunk_f16_bytes = chunk_f16_u32 * 4
    chunk_i8_bytes = chunk_i8_u32 * 4
    chunk_fp8tc_bytes = chunk_fp8tc_u32 * 4

    cross_chunk_f16_u32 = (16 * DC_h_stride_u32 + D_pad * Wdn_h_stride_u32) if r_c > 0 else 0
    cross_chunk_i8_u32 = (16 * DC_i8_stride_u32 + D_pad * Wdn_i8_stride_u32) if r_c > 0 else 0
    cross_chunk_fp8tc_u32 = (32 * DC_fp8tc_stride_u32 + D_pad * WdnC_fp8tc_stride_u32) if r_c > 0 else 0
    cross_chunk_f16_bytes = cross_chunk_f16_u32 * 4
    cross_chunk_i8_bytes = cross_chunk_i8_u32 * 4
    cross_chunk_fp8tc_bytes = cross_chunk_fp8tc_u32 * 4

    def compute_phase2_smem(mode_kind: str, enforce_knobs: bool, split_div: int = 1) -> Dict:
        is_8bit = mode_kind in ("8bit", "fp8_tc")
        is_fp8tc = mode_kind == "fp8_tc"
        chunk_bytes = chunk_fp8tc_bytes if is_fp8tc else (chunk_i8_bytes if is_8bit else chunk_f16_bytes)
        cross_bytes = cross_chunk_fp8tc_bytes if is_fp8tc else (cross_chunk_i8_bytes if is_8bit else cross_chunk_f16_bytes)
        n_ch_g_m = n_chunks_g_k32 if is_fp8tc else n_chunks_g
        n_ch_tot = G * n_ch_g_m
        n_cross_m = n_cross_chunks_k32 if is_fp8tc else n_cross_chunks
        ch_dh = 32 if is_fp8tc else 16
        dh_pad_m = DH_pad_k32 if is_fp8tc else DH_pad
        rc_pad_m = RC_pad_k32 if is_fp8tc else RC_pad
        if G == 2 and split_div >= 2:
            sub_s = split_div // 2
            max_ch_local = (n_ch_g_m + sub_s - 1) // sub_s
        else:
            max_ch_local = (n_ch_tot + split_div - 1) // split_div
        wup_ch_b = (32 * D_fp8tc_stride_u32 * 4) if is_fp8tc else ((16 * D_i8_stride_u32 * 4) if is_8bit else (16 * D_h_stride * 2))
        cross_v_b = ((32 * DC_fp8tc_stride_u32 * 4) if is_fp8tc else ((16 * DC_i8_stride_u32 * 4) if is_8bit else (16 * DC_h_stride * 2))) if r_c > 0 else 0
        r0_b = align16(N * tether_rank * 4) if (tether_mode == 1 and tether_rank > 0) else 0
        all_w_bytes = max_ch_local * chunk_bytes + n_cross_m * cross_bytes
        w_region_bytes = max(all_w_bytes, align16(wup_ch_b) + r0_b, align16(cross_v_b))
        ups0_bytes = align16(max_ch_local * N * ch_dh * 4 + (N * rc_pad_m * 4 if r_c > 0 else 0))
        t3_pair = G if (G == 2 and split_div == 1 and warps_n == 2) else 1
        dbuf_bytes = max(2 * t3_pair * chunk_bytes, cross_bytes, align16(wup_ch_b) + r0_b, align16(cross_v_b))
        mac_m1_bytes = align16(Nm * D * 4) if w["has_macro"] else 0
        kMaxSmem = int(arch_prof["safe_bytes"])  # Arch-specific safe ceiling (sm_89=99840, sm_80=163840, sm_90=229376)
        kOptinSmem = int(arch_prof["optin_bytes"])

        need_hact = (warps_n == 2) and (G == 1 or split_div > 1 or r_c > 0)

        def build_offsets(erel_smem: bool, forced_tier: Optional[int], use_hact_dbuf: bool = True) -> Dict:
            off = 0
            off_s0 = off; off = align16(off + N * D_f32_stride * 4)
            off_s1 = off; off = align16(off + N * D_f32_stride * 4)
            off_erel = off
            if erel_smem:
                off = align16(off + H * g["rel_bins"] * 4)
            off_qmat = off; off = align16(off + H * 9 * 4)
            off_vmat = off; off = align16(off + H * 9 * 4)
            off_com_a = off; off = align16(off + H * 4)
            off_gam_a = off; off = align16(off + H * 4)
            off_com_m = off; off = align16(off + H * 4)
            off_gam_m = off; off = align16(off + H * 4)
            off_bdn = off; off = align16(off + D_pad * 4)
            off_gap = off; off = align16(off + C_in * 4)
            off_sup = off
            off_sdn = off
            off_svc = off
            off_suc = off
            if is_8bit:
                off_sup = off; off = align16(off + dh_pad_m * 4)
                off_sdn = off; off = align16(off + D_pad * 4)
                if r_c > 0:
                    off_svc = off; off = align16(off + rc_pad_m * 4)
                    off_suc = off; off = align16(off + D_pad * 4)
            off_hact = off
            off_hact_max = off
            hact_dbuf = 2 if (use_hact_dbuf and fuse_epilogue and need_hact and not (G == 2 and split_div == 1)) else 1
            if need_hact:
                if is_fp8tc:
                    off_hact = off; off = align16(off + hact_dbuf * warps_m * 16 * 40 * 2)
                    off_hact_max = off; off = align16(off + hact_dbuf * warps_m * 16 * 2 * 4)
                else:
                    off_hact = off; off = align16(off + hact_dbuf * warps_m * 16 * 24 * 2)
            base_no_mac = off
            base_with_mac = align16(base_no_mac + mac_m1_bytes)

            if forced_tier == 1 or (forced_tier is None and base_with_mac + w_region_bytes + ups0_bytes <= kMaxSmem):
                tier = 1
                off_mac_m1 = base_no_mac
                off_w = base_with_mac
                off_tmp_r0 = align16(off_w + wup_ch_b)
                off_wcross = align16(off_w + max_ch_local * chunk_bytes)
                off_ups0 = align16(off_w + w_region_bytes)
                off_cross_s0 = align16(off_ups0 + max_ch_local * N * ch_dh * 4)
                total_p2 = align16(off_ups0 + ups0_bytes)
            elif forced_tier == 2 or (forced_tier is None and base_with_mac + w_region_bytes <= kMaxSmem):
                tier = 2
                off_mac_m1 = base_no_mac
                off_w = base_with_mac
                off_tmp_r0 = align16(off_w + wup_ch_b)
                off_wcross = align16(off_w + max_ch_local * chunk_bytes)
                off_ups0 = 0
                off_cross_s0 = 0
                total_p2 = align16(off_w + w_region_bytes)
            else:
                if use_hact_dbuf and hact_dbuf == 2:
                    return build_offsets(erel_smem, 3, use_hact_dbuf=False)
                tier = 3
                off_mac_m1 = base_no_mac
                off_w = base_no_mac
                off_tmp_r0 = align16(off_w + wup_ch_b)
                off_wcross = base_no_mac
                off_ups0 = 0
                off_cross_s0 = 0
                total_p2 = align16(base_no_mac + max(dbuf_bytes, mac_m1_bytes))
            return {
                "tier": tier,
                "erel_in_smem": erel_smem,
                "hact_dbuf": hact_dbuf if (tier in (1, 2) and fuse_epilogue and need_hact and not (G == 2 and split_div == 1)) else 1,
                "need_hact": need_hact,
                "off_s0": off_s0,
                "off_s1": off_s1,
                "off_erel": off_erel,
                "off_qmat": off_qmat,
                "off_vmat": off_vmat,
                "off_com_a": off_com_a,
                "off_gam_a": off_gam_a,
                "off_com_m": off_com_m,
                "off_gam_m": off_gam_m,
                "off_bdn": off_bdn,
                "off_gap": off_gap,
                "off_sup": off_sup,
                "off_sdn": off_sdn,
                "off_svc": off_svc,
                "off_suc": off_suc,
                "off_hact": off_hact,
                "off_hact_max": off_hact_max,
                "off_mac_m1": off_mac_m1,
                "off_w": off_w,
                "off_tmp_r0": off_tmp_r0,
                "off_wcross": off_wcross,
                "off_ups0": off_ups0,
                "off_cross_s0": off_cross_s0,
                "total": total_p2,
                "need_l2_ups0": (tier != 1),
            }

        forced_tier = None if (not enforce_knobs or req_smem_tier == "auto") else int(req_smem_tier)
        if enforce_knobs and req_erel_smem in ("0", "false"):
            res = build_offsets(False, forced_tier)
        elif enforce_knobs and req_erel_smem in ("1", "true"):
            res = build_offsets(True, forced_tier)
        else:
            res = build_offsets(True, forced_tier)
            if res["total"] > kMaxSmem or res["tier"] > 1:
                res_no = build_offsets(False, forced_tier)
                if res["total"] > kMaxSmem or (res_no["total"] <= kMaxSmem and res_no["tier"] < res["tier"]):
                    res = res_no
        if enforce_knobs and res["total"] > kOptinSmem:
            raise ValueError(
                f"SMEM_OVERFLOW [RegimeB_Required]: arch={arch} mode={mode_kind} split={split_div} tier={res['tier']} "
                f"requires {res['total']} B > {kOptinSmem} B opt-in hardware limit; "
                f"exceeds single-CTA Regime A persistence — use multi-CTA tiled/FlashAttention Regime B."
            )
        return res

    p2_f16 = compute_phase2_smem("fp16", enforce_knobs=("fp16" in prec_set), split_div=1)
    p2_i8 = compute_phase2_smem("8bit", enforce_knobs=(("int8" in prec_set) or ("fp8" in prec_set)), split_div=1)
    p2_fp8tc = compute_phase2_smem("fp8_tc", enforce_knobs=("fp8_tc" in prec_set), split_div=1)

    p2_f16_sp = compute_phase2_smem("fp16", enforce_knobs=("fp16" in prec_set), split_div=split_cta) if split_cta > 1 else p2_f16
    p2_i8_sp = compute_phase2_smem("8bit", enforce_knobs=(("int8" in prec_set) or ("fp8" in prec_set)), split_div=split_cta) if split_cta > 1 else p2_i8
    p2_fp8tc_sp = compute_phase2_smem("fp8_tc", enforce_knobs=("fp8_tc" in prec_set), split_div=split_cta) if split_cta > 1 else p2_fp8tc

    # Phase 0 SMEM (Overlay s_F onto dead s_U + shrink s_Z when g==1 -> fits Hex 11x11 N=121 < 80 KiB!)
    synth_layers = list(ir["frozen"]) + ([ir["cand"]] if ir["cand"] is not None else [])
    need_z_writeback = (len(ir["frozen"]) > 1) or (len(ir["frozen"]) >= 1 and ir["cand"] is not None)
    c_z_tot = (C_in + sum(fl["c_out"] for fl in ir["frozen"])) if need_z_writeback else C_in
    max_cmid = max((ly["c_mid"] for ly in synth_layers), default=0)
    max_cconv = max((ly.get("c_conv", 3 * ly["c_mid"]) for ly in synth_layers), default=0)
    max_cout = max((ly["c_out"] for ly in synth_layers), default=0)
    max_rgap = max((ly.get("r_gap", 0) for ly in synth_layers), default=0)
    p0_off = align16(N * D_f32_stride * 4)
    p0_off_gap = p0_off; p0_off = align16(p0_off + C_in * 4)
    p0_off_zgap = p0_off
    if max_rgap > 0:
        p0_off = align16(p0_off + max_rgap * 4)
    p0_off_Z = p0_off
    p0_off_U = p0_off
    p0_off_H = p0_off
    p0_off_F = p0_off
    p0_off_F2 = p0_off
    p0_off_gain = p0_off
    p0_off_fb = p0_off
    p0_off_wva = p0_off
    p0_off_wvg = p0_off
    need_f2 = any(
        ly.get("has_worth", ly["is_frozen"]) and not (i == len(ir["frozen"]) - 1 and ir["cand"] is None)
        for i, ly in enumerate(synth_layers)
    )
    if synth_layers:
        max_cconv_pad = ceil_mult(max_cconv, 16)
        max_cconv_h_stride = max_cconv_pad + 8
        max_cout_pad = ceil_mult(max_cout, 8)
        p0_off_Z = p0_off; p0_off = align16(p0_off + N * c_z_tot * 4)
        p0_off_U = p0_off
        p0_off_F = p0_off
        p0_off = align16(p0_off + N * max(max_cmid, max_cout) * 4)
        p0_off_H = p0_off; p0_off = align16(p0_off + N * max_cconv_h_stride * 2)
        p0_off_F2 = p0_off
        if need_f2:
            p0_off = align16(p0_off + N * max_cout * 4)
        p0_off_gain = p0_off; p0_off = align16(p0_off + max_cconv * 4)
        p0_off_fb = p0_off; p0_off = align16(p0_off + max_cconv * 4)
        p0_off_wva = p0_off; p0_off = align16(p0_off + max_cout_pad * max_cconv_h_stride * 2)
        p0_off_wvg = p0_off; p0_off = align16(p0_off + max_cout_pad * max_cconv_h_stride * 2)
    p0_total = p0_off
    kOptinGlobal = int(arch_prof["optin_bytes"])
    if p0_total > kOptinGlobal:
        raise ValueError(
            f"SMEM_OVERFLOW [RegimeB_Required]: Phase 0 SMEM ({p0_total} B) exceeds {arch} "
            f"opt-in limit ({kOptinGlobal} B); route this geometry to multi-CTA Regime B."
        )

    def compute_phase3_smem(p2: Dict) -> Dict:
        off = align16(p2["off_gap"] + C_in * 4)
        off_gmean = off; off = align16(off + D * 4)
        off_gstd = off; off = align16(off + D * 4)
        off_vh = off
        if val_head_mode == 2 and val_hid > 0:
            off = align16(off + val_hid * 4)
        off_pg = off
        if g["n_promo"] > 0 and promo_mode == 1:
            off = align16(off + g["n_promo"] * 4)
        off_aux1 = off
        off_aux2 = off
        off_aux3 = off
        off_aux4 = off
        if g["policy_mode"] == 2:
            if not chess_factorized:
                pr_pad = ceil_mult(g["pol_rank"], 16)
                pr_h_stride = pr_pad + 8
                off_aux1 = off; off = align16(off + N * pr_h_stride * 2)
                off_aux2 = off; off = align16(off + N * pr_h_stride * 2)
                off_aux3 = off; off = align16(off + N * 4)
                off_aux4 = off; off = align16(off + N * 4)
        else:
            off_aux1 = off; off = align16(off + g["pol_rank"] * 4)
            off_aux2 = off; off = align16(off + D * 4)
        return {
            "off_gmean": off_gmean,
            "off_gstd": off_gstd,
            "off_vh": off_vh,
            "off_pg": off_pg,
            "off_aux1": off_aux1,
            "off_aux2": off_aux2,
            "off_aux3": off_aux3,
            "off_aux4": off_aux4,
            "total": off,
        }

    p3_f16 = compute_phase3_smem(p2_f16)
    p3_i8 = compute_phase3_smem(p2_i8)
    p3_fp8tc = compute_phase3_smem(p2_fp8tc)

    def p1_min_bytes(p2: Dict, wup_ch_b: int, cross_v_b: int) -> int:
        r0_b = align16(N * tether_rank * 4) if (tether_mode == 1 and tether_rank > 0) else 0
        req_w = max(align16(wup_ch_b) + r0_b, align16(cross_v_b))
        return max(align16(p2["off_s1"] + wup_ch_b), align16(p2["off_w"] + req_w))

    p1_f16_wup_b = 16 * D_h_stride * 2
    p1_i8_wup_b = 16 * D_i8_stride_u32 * 4
    p1_fp8tc_wup_b = 32 * D_fp8tc_stride_u32 * 4
    p1_f16_cv_b = (16 * DC_h_stride * 2) if r_c > 0 else 0
    p1_i8_cv_b = (16 * DC_i8_stride_u32 * 4) if r_c > 0 else 0
    p1_fp8tc_cv_b = (32 * DC_fp8tc_stride_u32 * 4) if r_c > 0 else 0

    smem_f16 = max(p0_total, p2_f16["total"], p3_f16["total"], p1_min_bytes(p2_f16, p1_f16_wup_b, p1_f16_cv_b))
    smem_i8 = max(p0_total, p2_i8["total"], p3_i8["total"], p1_min_bytes(p2_i8, p1_i8_wup_b, p1_i8_cv_b))
    smem_fp8tc = max(p0_total, p2_fp8tc["total"], p3_fp8tc["total"], p1_min_bytes(p2_fp8tc, p1_fp8tc_wup_b, p1_fp8tc_cv_b))

    p3_f16_sp = compute_phase3_smem(p2_f16_sp)
    p3_i8_sp = compute_phase3_smem(p2_i8_sp)
    p3_fp8tc_sp = compute_phase3_smem(p2_fp8tc_sp)
    smem_f16_sp = max(p0_total, p2_f16_sp["total"], p3_f16_sp["total"], p1_min_bytes(p2_f16_sp, p1_f16_wup_b, p1_f16_cv_b))
    smem_i8_sp = max(p0_total, p2_i8_sp["total"], p3_i8_sp["total"], p1_min_bytes(p2_i8_sp, p1_i8_wup_b, p1_i8_cv_b))
    smem_fp8tc_sp = max(p0_total, p2_fp8tc_sp["total"], p3_fp8tc_sp["total"], p1_min_bytes(p2_fp8tc_sp, p1_fp8tc_wup_b, p1_fp8tc_cv_b))

    if split_cta > 1:
        coop_off_S = 0
        coop_off_bm = align16(coop_off_S + N * D_f32_stride * 4)
        coop_off_arr = align16(coop_off_bm + split_cta * N * D_f32_stride * 4)
        coop_bytes = align16(coop_off_arr + 128)
    else:
        coop_off_S = coop_off_bm = coop_off_arr = coop_bytes = 0

    return {
        "arch": arch,
        "arch_optin_bytes": kOptinGlobal,
        "arch_safe_bytes": int(arch_prof["safe_bytes"]),
        "arch_has_fp8_tc": bool(arch_prof["has_fp8_tc"]),
        "G": G,
        "H_g": H_g,
        "D_g": D_g,
        "d_g": d_g,
        "M_tiles": M_tiles,
        "D_g_pad": D_g_pad,
        "D_g_pad_k32": D_g_pad_k32,
        "D_g_pad_eff": D_g_pad_eff,
        "D_pad": D_pad,
        "D_pad_k32": D_pad_k32,
        "D_pad_eff": D_pad_eff,
        "D_state_pad_k32": D_state_pad_k32,
        "DH_g_pad": DH_g_pad,
        "DH_g_pad_k32": DH_g_pad_k32,
        "DH_pad": DH_pad,
        "DH_pad_k32": DH_pad_k32,
        "RC_pad": RC_pad,
        "RC_pad_k32": RC_pad_k32,
        "D_g_n_tiles": D_g_n_tiles,
        "D_n_tiles": D_n_tiles,
        "warps_m": warps_m,
        "warps_n": warps_n,
        "num_warps": num_warps,
        "block_threads": block_threads,
        "nt_h0": nt_h0,
        "nt_h1": nt_h1,
        "nt_g0": nt_g0,
        "nt_g1": nt_g1,
        "max_nt_warp": max_nt_warp,
        "max_nt_warp_sp": max_nt_warp_sp,
        "D_f32_stride": D_f32_stride,
        "D_h_stride": D_h_stride,
        "D_h_stride_u32": D_h_stride_u32,
        "Wdn_h_stride": Wdn_h_stride,
        "Wdn_h_stride_u32": Wdn_h_stride_u32,
        "D_i8_stride_u32": D_i8_stride_u32,
        "Wdn_i8_stride_u32": Wdn_i8_stride_u32,
        "D_fp8tc_stride_u32": D_fp8tc_stride_u32,
        "Wdn_fp8tc_stride_u32": Wdn_fp8tc_stride_u32,
        "DC_h_stride": DC_h_stride,
        "DC_h_stride_u32": DC_h_stride_u32,
        "DC_i8_stride_u32": DC_i8_stride_u32,
        "DC_fp8tc_stride_u32": DC_fp8tc_stride_u32,
        "WdnC_fp8tc_stride_u32": WdnC_fp8tc_stride_u32,
        "n_chunks_g": n_chunks_g,
        "n_chunks": n_chunks,
        "n_chunks_g_k32": n_chunks_g_k32,
        "n_chunks_k32": n_chunks_k32,
        "n_cross_chunks": n_cross_chunks,
        "n_cross_chunks_k32": n_cross_chunks_k32,
        "chunk_f16_u32": chunk_f16_u32,
        "chunk_i8_u32": chunk_i8_u32,
        "chunk_fp8tc_u32": chunk_fp8tc_u32,
        "cross_chunk_f16_u32": cross_chunk_f16_u32,
        "cross_chunk_i8_u32": cross_chunk_i8_u32,
        "cross_chunk_fp8tc_u32": cross_chunk_fp8tc_u32,
        "p0": {
            "off_gap": p0_off_gap,
            "off_zgap": p0_off_zgap,
            "off_Z": p0_off_Z,
            "off_U": p0_off_U,
            "off_H": p0_off_H,
            "off_F": p0_off_F,
            "off_F2": p0_off_F2,
            "off_gain": p0_off_gain,
            "off_fb": p0_off_fb,
            "off_wva": p0_off_wva,
            "off_wvg": p0_off_wvg,
            "need_f2": need_f2,
            "need_z_writeback": need_z_writeback,
            "c_z_tot": c_z_tot,
            "total": p0_total,
        },
        "p2_f16": p2_f16,
        "p2_i8": p2_i8,
        "p2_fp8tc": p2_fp8tc,
        "p2_f16_sp": p2_f16_sp,
        "p2_i8_sp": p2_i8_sp,
        "p2_fp8tc_sp": p2_fp8tc_sp,
        "p3_f16": p3_f16,
        "p3_i8": p3_i8,
        "p3_fp8tc": p3_fp8tc,
        "p3_f16_sp": p3_f16_sp,
        "p3_i8_sp": p3_i8_sp,
        "p3_fp8tc_sp": p3_fp8tc_sp,
        "smem_f16": smem_f16,
        "smem_i8": smem_i8,
        "smem_fp8tc": smem_fp8tc,
        "smem_f16_sp": smem_f16_sp,
        "smem_i8_sp": smem_i8_sp,
        "smem_fp8tc_sp": smem_fp8tc_sp,
        "hoist_a": hoist_a,
        "ex2_mode": ex2_mode,
        "req_min_blocks": req_min_blocks,
        "split_cta": split_cta,
        "split_max_b": (128 // split_cta) if split_cta > 1 else 0,
        "coop_off_S": coop_off_S,
        "coop_off_bm": coop_off_bm,
        "coop_off_arr": coop_off_arr,
        "coop_bytes": coop_bytes,
        "fuse_epilogue": fuse_epilogue,
        "chess_factorized": chess_factorized,
    }


def emit_weight_pack_code(ir: Dict, lay: Dict, mode: str) -> Tuple[str, str]:
    """Emit static host arrays + DeviceWeights struct & Upload/Free helpers for fp16, int8, fp8, or fp8_tc."""
    g = ir["game"]
    w = ir["warm"]
    H, D, dh = w["H"], w["D"], w["d_hid"]
    C_in = g["C_in"]
    G = lay["G"]
    D_g, d_g = lay["D_g"], lay["d_g"]
    D_g_pad = lay["D_g_pad"]
    D_pad = lay["D_pad"]
    DH_g_pad = lay["DH_g_pad_k32"] if mode == "fp8_tc" else lay["DH_g_pad"]
    DH_pad = lay["DH_pad_k32"] if mode == "fp8_tc" else lay["DH_pad"]
    RC_pad = lay["RC_pad_k32"] if mode == "fp8_tc" else lay["RC_pad"]
    tether_mode = w.get("tether_mode", 0)
    tether_rank = w.get("tether_rank", 0)
    r_c = w.get("mlp_cross_rank", 0)
    val_head_mode = w.get("val_head_mode", 0)
    val_hid = w.get("val_hid", 0)
    promo_mode = w.get("promo_mode", 0)
    is_legacy_wup = (tether_mode == 0 and G == 1)

    sfx = {"fp16": "FP16", "int8": "INT8", "fp8": "FP8", "fp8_tc": "FP8TC"}[mode]
    key = {"fp16": "fp32", "int8": "dequant", "fp8": "e4m3_dequant", "fp8_tc": "e4m3_dequant"}[mode]
    is_8bit = mode in ("int8", "fp8", "fp8_tc")

    def tdata(t: Dict) -> List[float]:
        return t[key]

    def ode_data(t: Dict) -> List[float]:
        if is_8bit:
            return [fp16_bits_to_float(float_to_fp16_bits(v)) for v in t["fp32"]]
        return t["fp32"]

    fine_ops = build_head_ops(
        H,
        ode_data(w["mqk_abw"]),
        ode_data(w["mqk_ang"]),
        ode_data(w["v_scale"]),
        ode_data(w["r_V"]),
        ode_data(w["beta"]),
        ode_data(w["omega"]),
        ode_data(w["gamma"]),
        ode_data(w["om_mix"]),
        ode_data(w["gam_mix"]),
    )
    erel_log2 = [v * LOG2E for v in tdata(w["E_rel"])]

    mac_ops = None
    mac_erel_log2: List[float] = []
    if w["has_macro"]:
        mac_ops = build_head_ops(
            H,
            ode_data(w["mac_mqk_abw"]),
            ode_data(w["mac_mqk_ang"]),
            ode_data(w["mac_v_scale"]),
            ode_data(w["mac_r_V"]),
            ode_data(w["mac_beta"]),
            ode_data(w["mac_omega"]),
            ode_data(w["mac_gamma"]),
            ode_data(w["mac_om_prol"]),
            ode_data(w["mac_gam_prol"]),
        )
        mac_erel_log2 = [v * LOG2E for v in tdata(w["mac_E_rel"])]

    h_decls: List[str] = []
    dev_fields: List[str] = []
    uploads: List[str] = []
    frees: List[str] = []

    def add_f32(fname: str, arr: List[float]):
        h_decls.append(fmt_f32_array(f"h_{sfx}_{fname}", arr))
        dev_fields.append(f"  float* {fname} = nullptr;")
        uploads.append(f"    w.{fname} = UploadArr(h_{sfx}_{fname}, {max(1, len(arr))});")
        frees.append(f"    if (w.{fname}) cudaFree(w.{fname});")

    def add_u32(fname: str, arr: List[int]):
        h_decls.append(fmt_u32_array(f"h_{sfx}_{fname}", arr))
        dev_fields.append(f"  uint32_t* {fname} = nullptr;")
        uploads.append(f"    w.{fname} = UploadArr(h_{sfx}_{fname}, {max(1, len(arr))});")
        frees.append(f"    if (w.{fname}) cudaFree(w.{fname});")

    add_f32("W_in", tdata(w["W_in"]))
    add_f32("b_in", tdata(w["b_in"]))

    nf = len(ir["frozen"])
    has_cand = ir["cand"] is not None
    all_synth = [(i, ir["frozen"][i], True) for i in range(nf)]
    if has_cand:
        all_synth.append((nf, ir["cand"], False))

    for idx, ly, is_frz in all_synth:
        c_in, c_mid, c_out = ly["c_in"], ly["c_mid"], ly["c_out"]
        f0_type = ly.get("f0_type", 0)
        r_gap = ly.get("r_gap", 0)
        c_conv = ly.get("c_conv", 3 * c_mid)
        has_worth = ly.get("has_worth", is_frz)
        cconv_pad = ceil_mult(c_conv, 16)
        cconv_h_stride = cconv_pad + 8
        cout_pad = ceil_mult(c_out, 8)
        add_f32(f"S{idx}_W_mix", tdata(ly["W_mix"]))
        add_f32(f"S{idx}_b_mix", tdata(ly["b_mix"]))
        if f0_type == 1:
            add_f32(f"S{idx}_W_dw5", tdata(ly["W_dw5"]))
            add_f32(f"S{idx}_W_dw3", tdata(ly["W_dw3"]))
        else:
            add_f32(f"S{idx}_W_dw", tdata(ly["W_dw"]))
        if r_gap > 0:
            add_f32(f"S{idx}_W_film_in", tdata(ly["W_film_in"]))
        add_f32(f"S{idx}_W_fg", tdata(ly["W_fg"]))
        add_f32(f"S{idx}_W_fb", tdata(ly["W_fb"]))
        add_u32(
            f"S{idx}_W_va_h",
            pack_mat_fp16_u32(tdata(ly["W_va"]), c_out, c_conv, cout_pad, cconv_pad, cconv_h_stride),
        )
        add_f32(f"S{idx}_b_va", tdata(ly["b_va"]))
        add_u32(
            f"S{idx}_W_vg_h",
            pack_mat_fp16_u32(tdata(ly["W_vg"]), c_out, c_conv, cout_pad, cconv_pad, cconv_h_stride),
        )
        add_f32(f"S{idx}_b_vg", tdata(ly["b_vg"]))
        fold_orth = has_worth and is_frz and (idx == nf - 1) and (not has_cand)
        if fold_orth:
            ws_eff = matmul_f64(tdata(w["W_sock"][idx]), tdata(ly["W_orth"]), D, c_out, c_out)
            add_f32(f"S{idx}_W_sock", ws_eff)
        else:
            if has_worth:
                add_f32(f"S{idx}_W_orth", tdata(ly["W_orth"]))
            add_f32(f"S{idx}_W_sock", tdata(w["W_sock"][idx]))

    add_f32("Q_log2", fine_ops["Q_log2"])
    add_f32("V_mat", fine_ops["V_mat"])
    add_f32("E_rel_log2", erel_log2)
    add_f32("c_om_a", fine_ops["c_om"])
    add_f32("gam_a", fine_ops["gam"])
    add_f32("c_om_m", fine_ops["c_om2"])
    add_f32("gam_m", fine_ops["gam2"])

    b_up_raw = tdata(w["b_up"])
    b_up_pad: List[float] = []
    for grp in range(G):
        b_up_pad.extend(b_up_raw[grp * d_g : (grp + 1) * d_g] + [0.0] * (DH_g_pad - d_g))
    b_dn_pad = pad_vec_grouped(tdata(w["b_dn"]), D, G, D_g_pad, 0.0)
    add_f32("b_up", b_up_pad)
    add_f32("b_dn", b_dn_pad)

    if tether_mode == 1:
        add_f32("A_teth", ode_data(w["A_teth"]))
        if tether_rank > 0:
            add_f32("V_s0", tdata(w["V_s0"]))
            add_f32("U_s0", tdata(w["U_s0"]))

    wup_t = w["W_up"] if is_legacy_wup else w["W_up_cur"]
    wdn_t = w["W_dn"]
    wup_src_stride = (2 * D) if is_legacy_wup else D_g

    def pack_group_chunks_for_mode() -> Tuple[List[int], Optional[List[int]], List[float], List[float]]:
        chunks_all: List[int] = []
        wup_s0_all: Optional[List[int]] = None if tether_mode == 1 else []
        s_up_all: List[float] = []
        s_dn_all: List[float] = []
        sc_key = "scales" if mode == "int8" else "e4m3_scales"
        q_key = "int8" if mode == "int8" else "e4m3"
        for grp in range(G):
            j_off = grp * d_g
            d_off = grp * D_g
            if mode == "fp16":
                wup_slice = tdata(wup_t)[j_off * wup_src_stride : (j_off + d_g) * wup_src_stride]
                wdn_slice = tdata(wdn_t)[d_off * d_g : (d_off + D_g) * d_g]
                chunks_all.extend(
                    pack_mlp_chunks_fp16(
                        wup_slice, wdn_slice, D_g, d_g, D_g_pad, DH_g_pad,
                        lay["D_h_stride"], lay["Wdn_h_stride"], wup_src_stride=wup_src_stride
                    )
                )
                if tether_mode == 0:
                    assert wup_s0_all is not None
                    if is_legacy_wup:
                        wup_s0_all.extend(
                            pack_mat_fp16_u32(
                                tdata(wup_t), dh, D, DH_g_pad, D_g_pad, lay["D_h_stride"],
                                col_offset=D, src_stride=2 * D
                            )
                        )
                    else:
                        s0_slice = tdata(w["W_up_s0"])[j_off * D_g : (j_off + d_g) * D_g]
                        wup_s0_all.extend(
                            pack_mat_fp16_u32(
                                s0_slice, d_g, D_g, DH_g_pad, D_g_pad, lay["D_h_stride"]
                            )
                        )
            elif mode in ("int8", "fp8"):
                wup_q_slice = wup_t[q_key][j_off * wup_src_stride : (j_off + d_g) * wup_src_stride]
                wdn_q_slice = wdn_t[q_key][d_off * d_g : (d_off + D_g) * d_g]
                if mode == "int8":
                    chunks_all.extend(
                        pack_mlp_chunks_int8(
                            wup_q_slice, wdn_q_slice, D_g, d_g, D_g_pad, DH_g_pad,
                            lay["D_i8_stride_u32"], wup_src_stride=wup_src_stride
                        )
                    )
                else:
                    chunks_all.extend(
                        pack_mlp_chunks_e4m3(
                            wup_q_slice, wdn_q_slice, D_g, d_g, D_g_pad, DH_g_pad,
                            lay["D_i8_stride_u32"], wup_src_stride=wup_src_stride
                        )
                    )
                s_up_all.extend(wup_t[sc_key][j_off : j_off + d_g] + [0.0] * (DH_g_pad - d_g))
                s_dn_all.extend(wdn_t[sc_key][d_off : d_off + D_g] + [0.0] * (D_g_pad - D_g))
                if tether_mode == 0:
                    assert wup_s0_all is not None
                    packer = pack_mat_int8_perm_u32 if mode == "int8" else pack_mat_e4m3_perm_u32
                    if is_legacy_wup:
                        wup_s0_all.extend(
                            packer(
                                wup_t[q_key], dh, D, DH_g_pad, D_g_pad, lay["D_i8_stride_u32"],
                                col_offset=D, src_stride=2 * D
                            )
                        )
                    else:
                        s0_q_slice = w["W_up_s0"][q_key][j_off * D_g : (j_off + d_g) * D_g]
                        wup_s0_all.extend(
                            packer(s0_q_slice, d_g, D_g, DH_g_pad, D_g_pad, lay["D_i8_stride_u32"])
                        )
            else:  # fp8_tc
                D_g_pad_k32 = lay["D_g_pad_k32"]
                DH_g_pad_k32 = lay["DH_g_pad_k32"]
                wup_q_slice = wup_t["e4m3"][j_off * wup_src_stride : (j_off + d_g) * wup_src_stride]
                wdn_q_slice = wdn_t["e4m3"][d_off * d_g : (d_off + D_g) * d_g]
                chunks_all.extend(
                    pack_mlp_chunks_e4m3_k32(
                        wup_q_slice, wdn_q_slice, D_g, d_g, D_g_pad, D_g_pad_k32, DH_g_pad_k32,
                        lay["D_fp8tc_stride_u32"], lay["Wdn_fp8tc_stride_u32"], wup_src_stride=wup_src_stride
                    )
                )
                s_up_all.extend([sc * (1.0 / 128.0) for sc in wup_t["e4m3_scales"][j_off : j_off + d_g]] + [0.0] * (DH_g_pad_k32 - d_g))
                s_dn_all.extend(wdn_t["e4m3_scales"][d_off : d_off + D_g] + [0.0] * (D_g_pad - D_g))
                if tether_mode == 0:
                    assert wup_s0_all is not None
                    if is_legacy_wup:
                        wup_s0_all.extend(
                            pack_mat_e4m3_k32_u32(
                                wup_t["e4m3"], dh, D, DH_g_pad_k32, D_g_pad_k32, lay["D_fp8tc_stride_u32"],
                                col_offset=D, src_stride=2 * D
                            )
                        )
                    else:
                        s0_q_slice = w["W_up_s0"]["e4m3"][j_off * D_g : (j_off + d_g) * D_g]
                        wup_s0_all.extend(
                            pack_mat_e4m3_k32_u32(
                                s0_q_slice, d_g, D_g, DH_g_pad_k32, D_g_pad_k32, lay["D_fp8tc_stride_u32"]
                            )
                        )
        return chunks_all, wup_s0_all, s_up_all, s_dn_all

    mlp_chunks, wup_s0_packed, s_up_pad, s_dn_pad = pack_group_chunks_for_mode()
    if wup_s0_packed is not None:
        add_u32("W_up_s0", wup_s0_packed)
    add_u32("W_mlp_chunks", mlp_chunks)
    if is_8bit:
        add_f32("s_up", s_up_pad)
        add_f32("s_dn", s_dn_pad)
        if tether_mode == 0 and G > 1:
            sc_key = "scales" if mode == "int8" else "e4m3_scales"
            s_up_s0_all: List[float] = []
            mult = (1.0 / 128.0) if mode == "fp8_tc" else 1.0
            for grp in range(G):
                j_off = grp * d_g
                s_up_s0_all.extend([sc * mult for sc in w["W_up_s0"][sc_key][j_off : j_off + d_g]] + [0.0] * (DH_g_pad - d_g))
            add_f32("s_up_s0", s_up_s0_all)

    if r_c > 0:
        b_c_pad = list(tdata(w["b_c"])) + [0.0] * (RC_pad - r_c)
        add_f32("b_c", b_c_pad)
        vc_t, uc_t = w["V_c"], w["U_c"]
        if mode == "fp16":
            vc_exp = pad_mat_cols_grouped(tdata(vc_t), r_c, D, G, D_g_pad, 0.0)
            uc_exp = pad_mat_rows_grouped(tdata(uc_t), D, r_c, G, D_g_pad, 0.0)
            cross_chunks = pack_mlp_chunks_fp16(
                vc_exp, uc_exp, D_pad, r_c, D_pad, RC_pad,
                lay["DC_h_stride"], lay["Wdn_h_stride"], wup_src_stride=D_pad
            )
            add_u32("W_cross_chunks", cross_chunks)
        elif mode in ("int8", "fp8"):
            q_key = "int8" if mode == "int8" else "e4m3"
            sc_key = "scales" if mode == "int8" else "e4m3_scales"
            vc_exp = pad_mat_cols_grouped(vc_t[q_key], r_c, D, G, D_g_pad, 0)
            uc_exp = pad_mat_rows_grouped(uc_t[q_key], D, r_c, G, D_g_pad, 0)
            if mode == "int8":
                cross_chunks = pack_mlp_chunks_int8(
                    vc_exp, uc_exp, D_pad, r_c, D_pad, RC_pad,
                    lay["DC_i8_stride_u32"], wup_src_stride=D_pad
                )
            else:
                cross_chunks = pack_mlp_chunks_e4m3(
                    vc_exp, uc_exp, D_pad, r_c, D_pad, RC_pad,
                    lay["DC_i8_stride_u32"], wup_src_stride=D_pad
                )
            s_vc_pad = list(vc_t[sc_key]) + [0.0] * (RC_pad - r_c)
            s_uc_pad = pad_vec_grouped(uc_t[sc_key], D, G, D_g_pad, 0.0)
            add_u32("W_cross_chunks", cross_chunks)
            add_f32("s_vc", s_vc_pad)
            add_f32("s_uc", s_uc_pad)
        else:  # fp8_tc
            D_st_k32 = lay["D_state_pad_k32"]
            vc_exp = pad_mat_cols_grouped(vc_t["e4m3"], r_c, D, G, lay["D_g_pad_eff"], 0)
            uc_exp = pad_mat_rows_grouped(uc_t["e4m3"], D, r_c, G, D_g_pad, 0)
            cross_chunks = pack_mlp_chunks_e4m3_k32(
                vc_exp, uc_exp, lay["D_pad_eff"], r_c, D_pad, D_st_k32, RC_pad,
                lay["DC_fp8tc_stride_u32"], lay["WdnC_fp8tc_stride_u32"], wup_src_stride=lay["D_pad_eff"]
            )
            s_vc_pad = [sc * (1.0 / 128.0) for sc in vc_t["e4m3_scales"]] + [0.0] * (RC_pad - r_c)
            s_uc_pad = pad_vec_grouped(uc_t["e4m3_scales"], D, G, D_g_pad, 0.0)
            add_u32("W_cross_chunks", cross_chunks)
            add_f32("s_vc", s_vc_pad)
            add_f32("s_uc", s_uc_pad)

    if w["has_macro"]:
        assert mac_ops is not None
        add_f32("mac_Q_log2", mac_ops["Q_log2"])
        add_f32("mac_V_mat", mac_ops["V_mat"])
        add_f32("mac_E_rel_log2", mac_erel_log2)
        add_f32("mac_c_om", mac_ops["c_om"])
        add_f32("mac_gam", mac_ops["gam"])
        add_f32("mac_c_om_prol", mac_ops["c_om2"])
        add_f32("mac_gam_prol", mac_ops["gam2"])

    if val_head_mode == 1:
        add_f32("W_wdl", tdata(w["W_wdl"]))
        add_f32("b_wdl", tdata(w["b_wdl"]))
    elif val_head_mode == 2:
        add_f32("W_vh", tdata(w["W_vh"]))
        add_f32("b_vh", tdata(w["b_vh"]))
        add_f32("W_wdl", tdata(w["W_wdl"]))
        add_f32("b_wdl", tdata(w["b_wdl"]))
    else:
        wval_all = tdata(w["W_val_mean"]) + tdata(w["W_val_std"]) + tdata(w["W_val_gap"])
        wmar_all = tdata(w["W_mar_mean"]) + tdata(w["W_mar_std"]) + tdata(w["W_mar_gap"])
        add_f32("W_val", wval_all)
        add_f32("b_val", tdata(w["b_val"]))
        add_f32("W_mar", wmar_all)
        add_f32("b_mar", tdata(w["b_mar"]))

    if g["n_promo"] > 0:
        add_f32("W_promo", tdata(w["W_promo"]))
        add_f32("b_promo", tdata(w["b_promo"]))
        if promo_mode == 1:
            add_f32("W_promo_from", tdata(w["W_promo_from"]))
            add_f32("W_promo_to", tdata(w["W_promo_to"]))

    if g["policy_mode"] == 2:
        inv_sr = 1.0 / math.sqrt(float(g["pol_rank"]))
        wfrom_sc = [v * inv_sr for v in tdata(w["W_from"])]
        add_f32("W_from_sc", wfrom_sc)
        add_f32("W_to", tdata(w["W_to"]))
        add_f32("W_bf", tdata(w["W_bf"]))
        add_f32("W_bt", tdata(w["W_bt"]))
    else:
        add_f32("W_pol", tdata(w["W_pol"]))
        add_f32("U_pol", tdata(w["U_pol"]))
        add_f32("V_pol", tdata(w["V_pol"]))
        add_f32("V_gap", tdata(w["V_gap"]))
        add_f32("b_pol", tdata(w["b_pol"]))
        if g["policy_mode"] == 1:
            add_f32("W_pass", tdata(w["W_pass"]))
            add_f32("W_pass_gap", tdata(w["W_pass_gap"]))
            add_f32("b_pass", tdata(w["b_pass"]))

    struct_code = f"""
struct DeviceWeights{sfx} {{
{chr(10).join(dev_fields)}
}};

inline DeviceWeights{sfx} UploadWeights{sfx}() {{
  DeviceWeights{sfx} w{{}};
{chr(10).join(uploads)}
  return w;
}}

inline void FreeWeights{sfx}(DeviceWeights{sfx}& w) {{
{chr(10).join(frees)}
  w = DeviceWeights{sfx}{{}};
}}
"""
    return "\n".join(h_decls), struct_code


def emit_rel_bin_expr(sym_mode: int, R: int, C: int, dr_var: str, ci_var: str, cj_var: str) -> str:
    """Emit branchless / minimal-op compile-time-specialized relative bin expression."""
    if sym_mode == 0:  # D4
        return (
            f"([&]() -> int {{ "
            f"const int adr = ({dr_var} < 0) ? -{dr_var} : {dr_var}; "
            f"const int adc = ({ci_var} < {cj_var}) ? ({cj_var} - {ci_var}) : ({ci_var} - {cj_var}); "
            f"const int a = (adr < adc) ? adr : adc; "
            f"const int b = (adr < adc) ? adc : adr; "
            f"return ((a * ({2 * R - 1} - a)) >> 1) + b; }}())"
        )
    elif sym_mode == 1:  # Hex C2
        return (
            f"([&]() -> int {{ "
            f"int sdr = {dr_var}, sdc = {ci_var} - {cj_var}; "
            f"if (sdr < 0 || (sdr == 0 && sdc < 0)) {{ sdr = -sdr; sdc = -sdc; }} "
            f"return (sdr == 0) ? sdc : ({C} + (sdr - 1) * {2 * C - 1} + (sdc + {C - 1})); }}())"
        )
    else:  # Chess H-flip: (dr + R - 1) * C + |ci - cj|
        return (
            f"(({dr_var} + {R - 1}) * {C} + "
            f"(({ci_var} < {cj_var}) ? ({cj_var} - {ci_var}) : ({ci_var} - {cj_var})))"
        )


def emit_synth_tower_code(ir: Dict, lay: Dict) -> str:
    """Emit Phase 0 frozen F0..F_{g-1} + optional cand layer code (supports legacy 3x3 AND Wave 2 5x5+3x3 + LR-FiLM + folded W_orth!)."""
    g = ir["game"]
    nf = len(ir["frozen"])
    has_cand = ir["cand"] is not None
    if nf == 0 and not has_cand:
        return "  // No frozen/candidate synth layers (g = 0).\n"

    N, R, C, C_in = g["N"], g["R"], g["C"], g["C_in"]
    D = ir["warm"]["D"]
    c_z_tot = lay["p0"]["c_z_tot"]
    need_z_wb = lay["p0"]["need_z_writeback"]
    lines: List[str] = []
    lines.append(f"  // Phase 0B: Frozen / Candidate Synth Tower (nf={nf}, has_cand={int(has_cand)})")
    lines.append(f"  float* s_Z    = reinterpret_cast<float*>(smem_raw + {lay['p0']['off_Z']});")
    lines.append(f"  float* s_U    = reinterpret_cast<float*>(smem_raw + {lay['p0']['off_U']});")
    lines.append(f"  __half* s_Hh  = reinterpret_cast<__half*>(smem_raw + {lay['p0']['off_H']});")
    lines.append(f"  float* s_F    = reinterpret_cast<float*>(smem_raw + {lay['p0']['off_F']});")
    if lay["p0"]["need_f2"]:
        lines.append(f"  float* s_F2   = reinterpret_cast<float*>(smem_raw + {lay['p0']['off_F2']});")
    lines.append(f"  float* s_gain = reinterpret_cast<float*>(smem_raw + {lay['p0']['off_gain']});")
    lines.append(f"  float* s_fb   = reinterpret_cast<float*>(smem_raw + {lay['p0']['off_fb']});")
    lines.append(f"  uint32_t* s_Wva = reinterpret_cast<uint32_t*>(smem_raw + {lay['p0']['off_wva']});")
    lines.append(f"  uint32_t* s_Wvg = reinterpret_cast<uint32_t*>(smem_raw + {lay['p0']['off_wvg']});")
    lines.append("  // Initialize Z[:, 0..C_in-1] = X0")
    lines.append(f"  for (int idx = tid; idx < {N * C_in}; idx += kBlockThreads) {{")
    lines.append(f"    const int sq = idx / {C_in}, c = idx % {C_in};")
    lines.append(f"    s_Z[sq * {c_z_tot} + c] = float(pl_b[c * {N} + sq]);")
    lines.append("  }")
    lines.append("  __syncthreads();")

    all_synth = [(i, ir["frozen"][i], True) for i in range(nf)]
    if has_cand:
        all_synth.append((nf, ir["cand"], False))

    col_off = C_in
    for idx, ly, is_frz in all_synth:
        c_in, c_mid, c_out, c_gap = ly["c_in"], ly["c_mid"], ly["c_out"], ly["c_gap"]
        f0_type = ly.get("f0_type", 0)
        d_far = ly.get("d_far", 3)
        r_gap = ly.get("r_gap", 0)
        c_conv = ly.get("c_conv", 3 * c_mid)
        eff_gap = ly.get("eff_gap", c_gap)
        has_worth = ly.get("has_worth", is_frz)
        cconv_pad = ceil_mult(c_conv, 16)
        cconv_h_stride = cconv_pad + 8
        cconv_h_stride_u32 = cconv_h_stride // 2
        cout_pad = ceil_mult(c_out, 8)
        fold_orth = has_worth and is_frz and (idx == nf - 1) and (not has_cand)
        wva_u32 = cout_pad * cconv_h_stride_u32

        lines.append(
            f"  {{ // Synth Layer S{idx} (f0_type={f0_type}, d_far={d_far}, r_gap={r_gap}, "
            f"c_in={c_in}, c_mid={c_mid}, c_conv={c_conv}, c_out={c_out}, has_worth={int(has_worth)}, fold_orth={int(fold_orth)})"
        )
        lines.append(f"    for (int idx = tid; idx < {N * c_mid}; idx += kBlockThreads) {{")
        lines.append(f"      const int sq = idx / {c_mid}, m = idx % {c_mid};")
        lines.append(f"      float acc = W.S{idx}_b_mix[m];")
        lines.append(f"      const float* zrow = s_Z + sq * {c_z_tot};")
        lines.append(f"      const float* wm = W.S{idx}_W_mix + m * {c_in};")
        lines.append("      #pragma unroll")
        lines.append(f"      for (int c = 0; c < {c_in}; ++c) acc = fmaf(zrow[c], wm[c], acc);")
        lines.append(f"      s_U[idx] = acc;")
        lines.append("    }")
        if r_gap > 0:
            lines.append(f"    float* s_zgap = reinterpret_cast<float*>(smem_raw + {lay['p0']['off_zgap']});")
            lines.append(f"    if (tid < {r_gap}) {{")
            lines.append("      float acc = 0.0f;")
            lines.append(f"      const float* wf = W.S{idx}_W_film_in + tid * {c_gap};")
            lines.append("      #pragma unroll")
            lines.append(f"      for (int g = 0; g < {c_gap}; ++g) acc = fmaf(wf[g], s_gap0[g], acc);")
            lines.append("      s_zgap[tid] = acc;")
            lines.append("    }")
            lines.append("    __syncthreads();")
            gap_src = "s_zgap"
        else:
            gap_src = "s_gap0"

        lines.append(f"    for (int oc = tid; oc < {c_conv}; oc += kBlockThreads) {{")
        lines.append("      float fg = 0.0f, fb = 0.0f;")
        lines.append(f"      const float* fgw = W.S{idx}_W_fg + oc * {eff_gap};")
        lines.append(f"      const float* fbw = W.S{idx}_W_fb + oc * {eff_gap};")
        lines.append("      #pragma unroll")
        lines.append(f"      for (int g = 0; g < {eff_gap}; ++g) {{ fg = fmaf(fgw[g], {gap_src}[g], fg); fb = fmaf(fbw[g], {gap_src}[g], fb); }}")
        lines.append("      s_gain[oc] = 1.0f + tanhf(fg);")
        lines.append("      s_fb[oc]   = fb;")
        lines.append("    }")
        lines.append(f"    for (int i = tid; i < {wva_u32}; i += kBlockThreads) {{")
        lines.append(f"      s_Wva[i] = W.S{idx}_W_va_h[i];")
        lines.append(f"      s_Wvg[i] = W.S{idx}_W_vg_h[i];")
        lines.append("    }")
        lines.append("    __syncthreads();")

        lines.append(f"    for (int idx = tid; idx < {N * cconv_pad}; idx += kBlockThreads) {{")
        lines.append(f"      const int sq = idx / {cconv_pad}, oc = idx % {cconv_pad};")
        lines.append(f"      if (oc >= {c_conv}) {{ s_Hh[sq * {cconv_h_stride} + oc] = __float2half(0.0f); continue; }}")
        lines.append(f"      const int r0 = sq / {C}, c0 = sq % {C};")
        lines.append("      float cv = 0.0f;")
        if f0_type == 1:
            lines.append(f"      if (oc < {c_mid}) {{")
            lines.append("        const int ch = oc;")
            lines.append(f"        const float* wdw5 = W.S{idx}_W_dw5 + ch * 25;")
            lines.append("        #pragma unroll")
            lines.append("        for (int dr = -2; dr <= 2; ++dr) {")
            lines.append(f"          const int rr = r0 + dr; if (rr < 0 || rr >= {R}) continue;")
            lines.append("          #pragma unroll")
            lines.append("          for (int dc = -2; dc <= 2; ++dc) {")
            lines.append(f"            const int cc = c0 + dc; if (cc < 0 || cc >= {C}) continue;")
            lines.append(f"            cv = fmaf(wdw5[(dr + 2) * 5 + (dc + 2)], s_U[(rr * {C} + cc) * {c_mid} + ch], cv);")
            lines.append("          }")
            lines.append("        }")
            lines.append("      } else {")
            lines.append(f"        const int ch = oc - {c_mid};")
            lines.append(f"        const float* wdw3 = W.S{idx}_W_dw3 + ch * 9;")
            lines.append("        #pragma unroll")
            lines.append("        for (int dr = -1; dr <= 1; ++dr) {")
            lines.append(f"          const int rr = r0 + dr * {d_far}; if (rr < 0 || rr >= {R}) continue;")
            lines.append("          #pragma unroll")
            lines.append("          for (int dc = -1; dc <= 1; ++dc) {")
            lines.append(f"            const int cc = c0 + dc * {d_far}; if (cc < 0 || cc >= {C}) continue;")
            lines.append(f"            cv = fmaf(wdw3[(dr + 1) * 3 + (dc + 1)], s_U[(rr * {C} + cc) * {c_mid} + ch], cv);")
            lines.append("          }")
            lines.append("        }")
            lines.append("      }")
        else:
            lines.append(f"      const int sc = oc / {c_mid}, ch = oc % {c_mid};")
            lines.append("      const int dil = 1 << sc;")
            lines.append(f"      const float* wdw = W.S{idx}_W_dw + oc * 9;")
            lines.append("      #pragma unroll")
            lines.append("      for (int dr = -1; dr <= 1; ++dr) {")
            lines.append(f"        const int rr = r0 + dr * dil; if (rr < 0 || rr >= {R}) continue;")
            lines.append("        #pragma unroll")
            lines.append("        for (int dc = -1; dc <= 1; ++dc) {")
            lines.append(f"          const int cc = c0 + dc * dil; if (cc < 0 || cc >= {C}) continue;")
            lines.append(f"          cv = fmaf(wdw[(dr + 1) * 3 + (dc + 1)], s_U[(rr * {C} + cc) * {c_mid} + ch], cv);")
            lines.append("        }")
            lines.append("      }")
        lines.append(f"      s_Hh[sq * {cconv_h_stride} + oc] = __float2half(fmaf(s_gain[oc], cv, s_fb[oc]));")
        lines.append("    }")
        lines.append("    __syncthreads();")

        lines.append("    const uint32_t* s_Hh_u32 = reinterpret_cast<const uint32_t*>(s_Hh);")
        lines.append(f"    for (int mt = wid; mt < {lay['M_tiles']}; mt += kNumWarps) {{")
        lines.append("      const int m0 = mt * 16;")
        lines.append("      const int r0 = m0 + gid, r1 = m0 + gid + 8;")
        lines.append(f"      for (int nt = 0; nt < {cout_pad // 8}; ++nt) {{")
        lines.append("        const int o0 = nt * 8;")
        lines.append("        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;")
        lines.append("        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;")
        lines.append("        #pragma unroll")
        lines.append(f"        for (int k0 = 0; k0 < {cconv_pad}; k0 += 16) {{")
        lines.append(f"          const uint32_t xa0 = (r0 < {N}) ? s_Hh_u32[r0 * {cconv_h_stride_u32} + (k0 >> 1) + tg] : 0u;")
        lines.append(f"          const uint32_t xa1 = (r1 < {N}) ? s_Hh_u32[r1 * {cconv_h_stride_u32} + (k0 >> 1) + tg] : 0u;")
        lines.append(f"          const uint32_t xa2 = (r0 < {N}) ? s_Hh_u32[r0 * {cconv_h_stride_u32} + (k0 >> 1) + tg + 4] : 0u;")
        lines.append(f"          const uint32_t xa3 = (r1 < {N}) ? s_Hh_u32[r1 * {cconv_h_stride_u32} + (k0 >> 1) + tg + 4] : 0u;")
        lines.append(f"          const uint32_t wa0 = s_Wva[(o0 + gid) * {cconv_h_stride_u32} + (k0 >> 1) + tg];")
        lines.append(f"          const uint32_t wa1 = s_Wva[(o0 + gid) * {cconv_h_stride_u32} + (k0 >> 1) + tg + 4];")
        lines.append("          ptx_mma_m16n8k16(a0, a1, a2, a3, xa0, xa1, xa2, xa3, wa0, wa1, a0, a1, a2, a3);")
        lines.append(f"          const uint32_t wg0 = s_Wvg[(o0 + gid) * {cconv_h_stride_u32} + (k0 >> 1) + tg];")
        lines.append(f"          const uint32_t wg1 = s_Wvg[(o0 + gid) * {cconv_h_stride_u32} + (k0 >> 1) + tg + 4];")
        lines.append("          ptx_mma_m16n8k16(g0, g1, g2, g3, xa0, xa1, xa2, xa3, wg0, wg1, g0, g1, g2, g3);")
        lines.append("        }")
        lines.append("        const int c0 = o0 + tg * 2, c1 = c0 + 1;")
        lines.append(f"        if (c0 < {c_out}) {{")
        lines.append(f"          const float bva0 = W.S{idx}_b_va[c0], bvg0 = W.S{idx}_b_vg[c0];")
        lines.append(f"          if (r0 < {N}) s_F[r0 * {c_out} + c0] = (a0 + bva0) * ptx_silu(g0 + bvg0);")
        lines.append(f"          if (r1 < {N}) s_F[r1 * {c_out} + c0] = (a2 + bva0) * ptx_silu(g2 + bvg0);")
        lines.append("        }")
        lines.append(f"        if (c1 < {c_out}) {{")
        lines.append(f"          const float bva1 = W.S{idx}_b_va[c1], bvg1 = W.S{idx}_b_vg[c1];")
        lines.append(f"          if (r0 < {N}) s_F[r0 * {c_out} + c1] = (a1 + bva1) * ptx_silu(g1 + bvg1);")
        lines.append(f"          if (r1 < {N}) s_F[r1 * {c_out} + c1] = (a3 + bva1) * ptx_silu(g3 + bvg1);")
        lines.append("        }")
        lines.append("      }")
        lines.append("    }")
        lines.append("    __syncthreads();")

        if has_worth and not fold_orth:
            lines.append(f"    for (int idx = tid; idx < {N * c_out}; idx += kBlockThreads) {{")
            lines.append(f"      const int sq = idx / {c_out}, o = idx % {c_out};")
            lines.append("      float acc = 0.0f;")
            lines.append(f"      const float* frow = s_F + sq * {c_out};")
            lines.append(f"      const float* wo = W.S{idx}_W_orth + o * {c_out};")
            lines.append(f"      for (int p = 0; p < {c_out}; ++p) acc = fmaf(frow[p], wo[p], acc);")
            lines.append("      s_F2[idx] = acc;")
            if need_z_wb and is_frz:
                lines.append(f"      s_Z[sq * {c_z_tot} + {col_off} + o] = acc;")
            lines.append("    }")
            lines.append("    __syncthreads();")
            f_src = "s_F2"
        else:
            if need_z_wb and is_frz and not (idx == nf - 1 and not has_cand):
                lines.append(f"    for (int idx = tid; idx < {N * c_out}; idx += kBlockThreads) {{")
                lines.append(f"      const int sq = idx / {c_out}, o = idx % {c_out};")
                lines.append(f"      s_Z[sq * {c_z_tot} + {col_off} + o] = s_F[idx];")
                lines.append("    }")
                lines.append("    __syncthreads();")
            f_src = "s_F"

        lines.append(f"    for (int idx = tid; idx < {N * D}; idx += kBlockThreads) {{")
        lines.append(f"      const int sq = idx / {D}, d = idx % {D};")
        lines.append("      const int d_st = d_to_state(d);")
        lines.append("      float acc = s_S0[sq * kDF32Stride + d_st];")
        lines.append(f"      const float* frow = {f_src} + sq * {c_out};")
        lines.append(f"      const float* ws = W.S{idx}_W_sock + d * {c_out};")
        lines.append(f"      for (int o = 0; o < {c_out}; ++o) acc = fmaf(frow[o], ws[o], acc);")
        lines.append("      s_S0[sq * kDF32Stride + d_st] = acc;")
        lines.append("    }")
        lines.append("    __syncthreads();")
        lines.append("  }")
        if is_frz:
            col_off += c_out

    return "\n".join(lines)


def emit_single_kernel_impl(ir: Dict, lay: Dict, mode: str, split_cta: int) -> str:
    g = ir["game"]
    w = ir["warm"]
    is_split = split_cta > 1
    sfx = {"fp16": "FP16", "int8": "INT8", "fp8": "FP8", "fp8_tc": "FP8TC"}[mode]
    kname = f"k_spinor_fwd_{sfx}_split{split_cta}" if is_split else f"k_spinor_fwd_{sfx}"
    is_fp8tc = mode == "fp8_tc"
    is_8bit = mode in ("int8", "fp8", "fp8_tc")

    pk = "fp8tc" if is_fp8tc else ("i8" if is_8bit else "f16")
    p2 = lay[f"p2_{pk}_sp"] if is_split else lay[f"p2_{pk}"]
    p3 = lay[f"p3_{pk}_sp"] if is_split else lay[f"p3_{pk}"]
    smem_total = lay[f"smem_{pk}_sp"] if is_split else lay[f"smem_{pk}"]
    tier = p2["tier"]
    hact_dbuf = p2["hact_dbuf"]

    R, C, N = g["R"], g["C"], g["N"]
    Rm, Cm, Nm = g["Rm"], g["Cm"], g["Nm"]
    C_in = g["C_in"]
    H, D, dh, K, Km = w["H"], w["D"], w["d_hid"], w["K"], w["Km"]
    kh = w["k_halves"]
    G = lay["G"]
    H_g, D_g, d_g = lay["H_g"], lay["D_g"], lay["d_g"]
    tether_mode = w.get("tether_mode", 0)
    tether_rank = w.get("tether_rank", 0)
    r_c = w.get("mlp_cross_rank", 0)
    val_head_mode = w.get("val_head_mode", 0)
    val_hid = w.get("val_hid", 0)
    promo_mode = w.get("promo_mode", 0)
    pool_centered = bool(w.get("pool_centered_sym", False)) or (w["has_macro"] and ((R % Rm != 0) or (C % Cm != 0)))

    D_g_pad = lay["D_g_pad"]
    D_g_pad_m = lay["D_g_pad_k32"] if is_fp8tc else lay["D_g_pad"]
    D_g_pad_eff = lay["D_g_pad_eff"]
    D_pad = lay["D_pad"]
    D_pad_m = lay["D_pad_k32"] if is_fp8tc else lay["D_pad"]
    D_pad_eff = lay["D_pad_eff"]
    D_cross_k = lay["D_state_pad_k32"] if is_fp8tc else lay["D_pad"]
    DH_g_pad_m = lay["DH_g_pad_k32"] if is_fp8tc else lay["DH_g_pad"]
    DH_pad_m = lay["DH_pad_k32"] if is_fp8tc else lay["DH_pad"]
    RC_pad_m = lay["RC_pad_k32"] if is_fp8tc else lay["RC_pad"]
    ch_dh = 32 if is_fp8tc else 16
    k_step = 32 if is_fp8tc else 16
    D_f32_stride = lay["D_f32_stride"]
    warps_m, warps_n = lay["warps_m"], lay["warps_n"]
    num_warps = lay["num_warps"]
    nt_h0, nt_h1 = lay["nt_h0"], lay["nt_h1"]
    nt_g0, nt_g1 = lay["nt_g0"], lay["nt_g1"]
    max_nt_warp = lay["max_nt_warp_sp"] if is_split else lay["max_nt_warp"]
    D_g_n_tiles = lay["D_g_n_tiles"]
    D_n_tiles = lay["D_n_tiles"]
    n_chunks_g = lay["n_chunks_g_k32"] if is_fp8tc else lay["n_chunks_g"]
    n_chunks = lay["n_chunks_k32"] if is_fp8tc else lay["n_chunks"]
    n_cross_chunks = lay["n_cross_chunks_k32"] if is_fp8tc else lay["n_cross_chunks"]
    hoist_a = lay["hoist_a"]
    ex2_mode = lay["ex2_mode"]
    fuse_q = lay["fuse_epilogue"]
    chess_fact = lay["chess_factorized"]

    is_g2_s1 = (G == 2 and not is_split)
    is_g2_s2 = (G == 2 and split_cta == 2)
    is_g2_s4 = (G == 2 and split_cta == 4)
    # In G==2, S==2 with r_c==0, groups never cross until final Readout!
    attn_needs_coop = is_split and not (is_g2_s2 and r_c == 0)
    mlp_uses_coop_bm = is_split and (not is_g2_s2)

    if is_fp8tc:
        wup_stride_u32 = lay["D_fp8tc_stride_u32"]
        wdn_stride_u32 = lay["Wdn_fp8tc_stride_u32"]
        chunk_u32 = lay["chunk_fp8tc_u32"]
        cross_v_stride_u32 = lay["DC_fp8tc_stride_u32"]
        cross_u_stride_u32 = lay["WdnC_fp8tc_stride_u32"]
        cross_chunk_u32 = lay["cross_chunk_fp8tc_u32"]
    elif is_8bit:
        wup_stride_u32 = lay["D_i8_stride_u32"]
        wdn_stride_u32 = lay["Wdn_i8_stride_u32"]
        chunk_u32 = lay["chunk_i8_u32"]
        cross_v_stride_u32 = lay["DC_i8_stride_u32"]
        cross_u_stride_u32 = lay["Wdn_i8_stride_u32"]
        cross_chunk_u32 = lay["cross_chunk_i8_u32"]
    else:
        wup_stride_u32 = lay["D_h_stride_u32"]
        wdn_stride_u32 = lay["Wdn_h_stride_u32"]
        chunk_u32 = lay["chunk_f16_u32"]
        cross_v_stride_u32 = lay["DC_h_stride_u32"]
        cross_u_stride_u32 = lay["Wdn_h_stride_u32"]
        cross_chunk_u32 = lay["cross_chunk_f16_u32"]
    wup_chunk_u32 = ch_dh * wup_stride_u32
    d_g_k_steps = D_g_pad_m // k_step
    d_cross_k_steps = D_cross_k // k_step
    chunk_u4 = chunk_u32 // 4
    cross_v_u32 = ch_dh * cross_v_stride_u32
    cross_chunk_u4 = cross_chunk_u32 // 4

    mac_rel_expr = (
        emit_rel_bin_expr(g["macro_sym_mode"], Rm, Cm, "dr", "ci", "cj")
        if w["has_macro"]
        else "0"
    )

    # Operand load snippets (generic stride versions for both grouped MLP and r_c cross-mixer)
    def mk_load_b_up(ptr: str, stride: int) -> str:
        if is_fp8tc:
            return (
                f"const uint32_t b0 = {ptr}[(n_row + gid) * {stride} + (k0 >> 2) + tg]; "
                f"const uint32_t b1 = {ptr}[(n_row + gid) * {stride} + (k0 >> 2) + 4 + tg];"
            )
        elif is_8bit:
            deq_fn = "ptx_dequant_e4m3x4_to_f16x2x2" if mode == "fp8" else "ptx_dequant_u8x4_to_f16x2x2"
            return (
                f"uint32_t b0, b1; "
                f"{deq_fn}({ptr}[(n_row + gid) * {stride} + (k0 >> 2) + tg], b0, b1);"
            )
        else:
            return (
                f"const uint32_t b0 = {ptr}[(n_row + gid) * {stride} + (k0 >> 1) + tg]; "
                f"const uint32_t b1 = {ptr}[(n_row + gid) * {stride} + (k0 >> 1) + tg + 4];"
            )

    def mk_load_b_dn(ptr: str, stride: int, tile_var: str = "d_tile") -> str:
        if is_fp8tc:
            return (
                f"const uint32_t bd0 = {ptr}[({tile_var} * 8 + gid) * {stride} + tg]; "
                f"const uint32_t bd1 = {ptr}[({tile_var} * 8 + gid) * {stride} + 4 + tg];"
            )
        elif is_8bit:
            deq_fn = "ptx_dequant_e4m3x4_to_f16x2x2" if mode == "fp8" else "ptx_dequant_u8x4_to_f16x2x2"
            return (
                f"uint32_t bd0, bd1; "
                f"{deq_fn}({ptr}[({tile_var} * 8 + gid) * {stride} + tg], bd0, bd1);"
            )
        else:
            return (
                f"const uint32_t bd0 = {ptr}[({tile_var} * 8 + gid) * {stride} + tg]; "
                f"const uint32_t bd1 = {ptr}[({tile_var} * 8 + gid) * {stride} + tg + 4];"
            )

    load_b_wup = mk_load_b_up("wup_ptr", wup_stride_u32)
    load_b_wdn = mk_load_b_dn("wdn_ptr", wdn_stride_u32, "d_tile")
    load_b_vc = mk_load_b_up("vc_ptr", cross_v_stride_u32)
    load_b_uc = mk_load_b_dn("uc_ptr", cross_u_stride_u32, "d_tile_gl")

    if is_8bit:
        scale_h0 = (
            "const float su0 = s_sup[j_lo + tg * 2 + 0], su1 = s_sup[j_lo + tg * 2 + 1]; "
            "h0 *= su0; h1 *= su1; h2 *= su0; h3 *= su1;"
        )
        scale_h1 = (
            "const float su10 = s_sup[j_hi + tg * 2 + 0], su11 = s_sup[j_hi + tg * 2 + 1]; "
            "h10 *= su10; h11 *= su11; h12 *= su10; h13 *= su11;"
        )
        scale_hc0 = (
            "const float su0 = s_svc[j_lo + tg * 2 + 0], su1 = s_svc[j_lo + tg * 2 + 1]; "
            "h0 *= su0; h1 *= su1; h2 *= su0; h3 *= su1;"
        )
        scale_hc1 = (
            "const float su10 = s_svc[j_hi + tg * 2 + 0], su11 = s_svc[j_hi + tg * 2 + 1]; "
            "h10 *= su10; h11 *= su11; h12 *= su10; h13 *= su11;"
        )
        scale_bm_tile = (
            "const float sd0 = s_sdn[d0 + tg * 2 + 0], sd1 = s_sdn[d0 + tg * 2 + 1]; "
            "const float bd0 = s_bdn[d0 + tg * 2 + 0], bd1 = s_bdn[d0 + tg * 2 + 1]; "
            "bm[ti][0] = fmaf(bm[ti][0], sd0, bd0); bm[ti][1] = fmaf(bm[ti][1], sd1, bd1); "
            "bm[ti][2] = fmaf(bm[ti][2], sd0, bd0); bm[ti][3] = fmaf(bm[ti][3], sd1, bd1);"
        )
        scale_bm_tile_nobias = (
            "const float sd0 = s_sdn[d0 + tg * 2 + 0], sd1 = s_sdn[d0 + tg * 2 + 1]; "
            "bm[ti][0] *= sd0; bm[ti][1] *= sd1; bm[ti][2] *= sd0; bm[ti][3] *= sd1;"
        )
    else:
        scale_h0 = ""
        scale_h1 = ""
        scale_hc0 = ""
        scale_hc1 = ""
        scale_bm_tile = (
            "const float bd0 = s_bdn[d0 + tg * 2 + 0], bd1 = s_bdn[d0 + tg * 2 + 1]; "
            "bm[ti][0] += bd0; bm[ti][1] += bd1; bm[ti][2] += bd0; bm[ti][3] += bd1;"
        )
        scale_bm_tile_nobias = ""

    # up_s0 & cross_s0 buffer declarations
    if tier == 1:
        ups0_decl = f"float* up_s0_buf = reinterpret_cast<float*>(smem_raw + {p2['off_ups0']});"
        ups0_ch_expr = f"up_s0_buf + size_t(ch - ch_start) * {N * ch_dh}" if is_split else f"up_s0_buf + size_t(ch) * {N * ch_dh}"
        cross_s0_decl = (
            f"float* cross_s0_buf = reinterpret_cast<float*>(smem_raw + {p2['off_cross_s0']});"
            if r_c > 0
            else ""
        )
    else:
        ups0_stride_tot = N * (DH_pad_m + RC_pad_m)
        ups0_decl = f"float* up_s0_buf = d_ups0_scratch + size_t(b) * {ups0_stride_tot};"
        ups0_ch_expr = f"up_s0_buf + size_t(ch) * {N * ch_dh}"
        cross_s0_decl = (
            f"float* cross_s0_buf = up_s0_buf + size_t({N}) * {DH_pad_m};"
            if r_c > 0
            else ""
        )

    # Fine attention code (supports G=1/G=2 head_off, Fusion #2 Split-H & Fusion #3 precomputed Q!)
    n_site_chunks = (N + 31) // 32
    erel_base_ptr = "s_erel" if p2["erel_in_smem"] else "W.E_rel_log2"
    if g["sym_mode"] == 2:
        rb_hoist = f"const int rb_row = (dr + {R - 1}) * {C};"
        rb_inner = "rb_row + ((ci < cj) ? (cj - ci) : (ci - cj))"
    elif g["sym_mode"] == 1:
        rb_hoist = (
            f"const int rb_base = (dr > 0) ? ({C} + (dr - 1) * {2 * C - 1} + ci + {C - 1}) : "
            f"((dr < 0) ? ({C} + (-dr - 1) * {2 * C - 1} - ci + {C - 1}) : 0); "
            f"const int rb_step = (dr > 0) ? -1 : 1;"
        )
        rb_inner = "(dr == 0) ? ((ci < cj) ? (cj - ci) : (ci - cj)) : (rb_base + rb_step * cj)"
    else:
        rb_hoist = "const int adr = (dr < 0) ? -dr : dr;"
        rb_inner = (
            f"([&]() -> int {{ "
            f"const int adc = (ci < cj) ? (cj - ci) : (ci - cj); "
            f"const int a = (adr < adc) ? adr : adc; "
            f"const int b = (adr < adc) ? adc : adr; "
            f"return ((a * ({2 * R - 1} - a)) >> 1) + b; }}())"
        )

    c_pairs = C // 2
    c_tail = C & 1
    if ex2_mode == "pair":
        tail_exp_code = ""
        if c_tail:
            cj_last = C - 1
            tail_exp_code = f"""
        {{
          const float* sj = s_in + (rj * {C} + {cj_last}) * kDF32Stride + h3;
          const float wv = ptx_ex2(sc[{cj_last}] - mx);
          z += wv; u0 = fmaf(wv, sj[0], u0); u1 = fmaf(wv, sj[1], u1); u2 = fmaf(wv, sj[2], u2);
        }}"""
        exp_accum_code = f"""        #pragma unroll
        for (int p = 0; p < {c_pairs}; ++p) {{
          const int cj0 = p * 2;
          const float2 w2 = ptx_ex2_pair(sc[cj0] - mx, sc[cj0 + 1] - mx);
          const float* sja = s_in + (rj * {C} + cj0)     * kDF32Stride + h3;
          const float* sjb = s_in + (rj * {C} + cj0 + 1) * kDF32Stride + h3;
          z  += w2.x + w2.y;
          u0 = fmaf(w2.x, sja[0], fmaf(w2.y, sjb[0], u0));
          u1 = fmaf(w2.x, sja[1], fmaf(w2.y, sjb[1], u1));
          u2 = fmaf(w2.x, sja[2], fmaf(w2.y, sjb[2], u2));
        }}
        {tail_exp_code}"""
    else:
        exp_accum_code = f"""        #pragma unroll
        for (int cj = 0; cj < {C}; ++cj) {{
          const float* sj = s_in + (rj * {C} + cj) * kDF32Stride + h3;
          const float wv = ptx_ex2(sc[cj] - mx);
          z += wv;
          u0 = fmaf(wv, sj[0], u0);
          u1 = fmaf(wv, sj[1], u1);
          u2 = fmaf(wv, sj[2], u2);
        }}"""

    if fuse_q:
        q_compute_code = """        if (use_precomp_q) {
          const float* qp = s_out + sq * kDF32Stride + h3;
          q0 = qp[0]; q1 = qp[1]; q2 = qp[2];
        } else {
          q0 = fmaf(qm[0], si0, fmaf(qm[1], si1, qm[2] * si2));
          q1 = fmaf(qm[3], si0, fmaf(qm[4], si1, qm[5] * si2));
          q2 = fmaf(qm[6], si0, fmaf(qm[7], si1, qm[8] * si2));
        }"""
    else:
        q_compute_code = """        (void)use_precomp_q;
        q0 = fmaf(qm[0], si0, fmaf(qm[1], si1, qm[2] * si2));
        q1 = fmaf(qm[3], si0, fmaf(qm[4], si1, qm[5] * si2));
        q2 = fmaf(qm[6], si0, fmaf(qm[7], si1, qm[8] * si2));"""

    if is_split:
        attn_loop_hdr = f"    const int fine_tasks = n_h_s * {n_site_chunks};\n    #pragma unroll 1\n    for (int task = wid; task < fine_tasks; task += kNumWarps) {{\n      const int h = h_start + (task / {n_site_chunks});"
    else:
        fine_attn_tasks = H * n_site_chunks
        attn_loop_hdr = f"    #pragma unroll 1\n    for (int task = wid; task < {fine_attn_tasks}; task += kNumWarps) {{\n      const int h = task / {n_site_chunks};"

    if attn_needs_coop:
        attn_store_out = """        float* op = coop_S + sq * kDF32Stride + h3;
        op[0] = o0; op[1] = o1; op[2] = o2;"""
        attn_post_sync = f"""    coop_barrier();
    {{
      float4* dst4 = reinterpret_cast<float4*>(s_out);
      const float4* src4 = reinterpret_cast<const float4*>(coop_S);
      constexpr int kVec4 = ({N} * kDF32Stride) / 4;
      for (int i = tid; i < kVec4; i += kBlockThreads) dst4[i] = src4[i];
    }}
    __syncthreads();"""
    else:
        attn_store_out = """        float* op = s_out + sq * kDF32Stride + h3;
        op[0] = o0; op[1] = o1; op[2] = o2;"""
        attn_post_sync = "    __syncthreads();"

    attn_code = f"""
  auto run_fine_attn = [&](const float* s_in, float* s_out, bool use_precomp_q) {{
{attn_loop_hdr}
      const int sq = (task % {n_site_chunks}) * 32 + lane;
      const bool active = (sq < {N});
      const int h3 = head_off(h);
      const float* qm = s_qmat + h * 9;
      const float* vm = s_vmat + h * 9;
      const float* er = {erel_base_ptr} + h * {g['rel_bins']};

      float si0 = 0.0f, si1 = 0.0f, si2 = 0.0f;
      float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
      int ri = 0, ci = 0;
      if (active) {{
        const float* sp = s_in + sq * kDF32Stride + h3;
        si0 = sp[0]; si1 = sp[1]; si2 = sp[2];
{q_compute_code}
        ri = sq / {C};
        ci = sq % {C};
      }}

      float mx = -1e30f;
      float z = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
      #pragma unroll 1
      for (int rj = 0; rj < {R}; ++rj) {{
        const int dr = ri - rj;
        {rb_hoist}
        float sc[{C}];
        float tmx = -1e30f;
        #pragma unroll
        for (int cj = 0; cj < {C}; ++cj) {{
          const float* sj = s_in + (rj * {C} + cj) * kDF32Stride + h3;
          const int rb = {rb_inner};
          const float s = fmaf(q0, sj[0], fmaf(q1, sj[1], fmaf(q2, sj[2], er[rb])));
          sc[cj] = s;
          tmx = fmaxf(tmx, s);
        }}
        const float nmx = fmaxf(mx, tmx);
        if (rj > 0) {{
          const float corr = ptx_ex2(mx - nmx);
          z *= corr; u0 *= corr; u1 *= corr; u2 *= corr;
        }}
        mx = nmx;
{exp_accum_code}
      }}

      if (active) {{
        const float inv_z = ptx_rcp(z);
        const float ux = u0 * inv_z, uy = u1 * inv_z, uz = u2 * inv_z;
        const float bx = fmaf(vm[0], ux, fmaf(vm[1], uy, vm[2] * uz));
        const float by = fmaf(vm[3], ux, fmaf(vm[4], uy, vm[5] * uz));
        const float bz = fmaf(vm[6], ux, fmaf(vm[7], uy, vm[8] * uz));
        float o0, o1, o2;
        d_s2_llg_exact<{kh}>(si0, si1, si2, bx, by, bz, s_com_a[h], s_gam_a[h], o0, o1, o2);
{attn_store_out}
      }}
    }}
{attn_post_sync}
  }};
"""

    # Helper to emit r_c Cross-Mixer block (works uniformly across G=1/2, S=1/2/4, warps_n=1/2, Tier=1/2/3!)
    a_loader = "load_s_a_tile_fp8tc" if is_fp8tc else "load_s_a_tile"

    def emit_cross_mixer(
        *,
        is_2w: bool,
        tile_base_0: str,
        n_tiles_0: int,
        tile_base_1: str = "0",
        n_tiles_1: int = 0,
        cta_guard: str = "",
        need_pre_sync: bool = False,
    ) -> str:
        if r_c <= 0:
            return ""
        pre_s = "    __syncthreads();\n" if need_pre_sync else ""
        if tier in (1, 2):
            stage_code = f"      const uint32_t* cross_base = s_wcross + cc * {cross_chunk_u32};"
            end_stage_sync = "      __syncthreads();" if (is_2w and n_cross_chunks > 1) else ""
        else:
            stage_code = f"""      for (int i = tid; i < {cross_chunk_u32}; i += kBlockThreads) s_wmlp[i] = W.W_cross_chunks[cc * {cross_chunk_u32} + i];
      __syncthreads();
      const uint32_t* cross_base = s_wmlp;"""
            end_stage_sync = "      __syncthreads();"

        def uc_accum_loop(tile_base: str, n_tiles: int, bm_idx_expr: str = "ti") -> str:
            if is_fp8tc:
                scale_p = (
                    "const float su0 = s_suc[d_tile_gl * 8 + tg * 2 + 0], su1 = s_suc[d_tile_gl * 8 + tg * 2 + 1]; "
                    f"bm[{bm_idx_expr}][0] = fmaf(p0 * sc0, su0, bm[{bm_idx_expr}][0]); "
                    f"bm[{bm_idx_expr}][1] = fmaf(p1 * sc0, su1, bm[{bm_idx_expr}][1]); "
                    f"bm[{bm_idx_expr}][2] = fmaf(p2 * sc1, su0, bm[{bm_idx_expr}][2]); "
                    f"bm[{bm_idx_expr}][3] = fmaf(p3 * sc1, su1, bm[{bm_idx_expr}][3]);"
                )
                return f"""        #pragma unroll
        for (int ti = 0; ti < {n_tiles}; ++ti) {{
          const int d_tile_gl = ({tile_base}) + ti;
          {load_b_uc}
          float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
          ptx_mma_m16n8k32_e4m3(p0, p1, p2, p3, ha0, ha1, ha2, ha3, bd0, bd1, 0.0f, 0.0f, 0.0f, 0.0f);
          {scale_p}
        }}"""
            elif is_8bit:
                return f"""        #pragma unroll
        for (int ti = 0; ti < {n_tiles}; ++ti) {{
          const int d_tile_gl = ({tile_base}) + ti;
          {load_b_uc}
          float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
          ptx_mma_m16n8k16(p0, p1, p2, p3, ha0, ha1, ha2, ha3, bd0, bd1, 0.0f, 0.0f, 0.0f, 0.0f);
          const float su0 = s_suc[d_tile_gl * 8 + tg * 2 + 0], su1 = s_suc[d_tile_gl * 8 + tg * 2 + 1];
          bm[{bm_idx_expr}][0] = fmaf(p0, su0, bm[{bm_idx_expr}][0]);
          bm[{bm_idx_expr}][1] = fmaf(p1, su1, bm[{bm_idx_expr}][1]);
          bm[{bm_idx_expr}][2] = fmaf(p2, su0, bm[{bm_idx_expr}][2]);
          bm[{bm_idx_expr}][3] = fmaf(p3, su1, bm[{bm_idx_expr}][3]);
        }}"""
            else:
                return f"""        #pragma unroll
        for (int ti = 0; ti < {n_tiles}; ++ti) {{
          const int d_tile_gl = ({tile_base}) + ti;
          {load_b_uc}
          ptx_mma_m16n8k16(bm[{bm_idx_expr}][0], bm[{bm_idx_expr}][1], bm[{bm_idx_expr}][2], bm[{bm_idx_expr}][3],
                           ha0, ha1, ha2, ha3, bd0, bd1,
                           bm[{bm_idx_expr}][0], bm[{bm_idx_expr}][1], bm[{bm_idx_expr}][2], bm[{bm_idx_expr}][3]);
        }}"""

        if not is_2w:
            if is_fp8tc:
                inner_c = f"""      if (wid < {lay['M_tiles']}) {{
        const uint32_t* vc_ptr = cross_base;
        const uint32_t* uc_ptr = cross_base + {cross_v_u32};
        const float* cs0_ch = cross_s0_buf + size_t(cc) * {N * 32};
        const int r0 = m0 + gid, r1 = m0 + gid + 8;
        float v0[4][2], v1[4][2];
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {{
          const int n_row = sub * 8;
          const int j_lo = cc * 32 + n_row;
          float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
          #pragma unroll
          for (int ks = 0; ks < {d_cross_k_steps}; ++ks) {{
            const int k0 = ks * 32;
            uint32_t a0, a1, a2, a3;
            load_s_a_tile_fp8tc(s_mid, m0, gid, tg, k0, a0, a1, a2, a3);
            {load_b_vc}
            ptx_mma_m16n8k32_e4m3(h0, h1, h2, h3, a0, a1, a2, a3, b0, b1, h0, h1, h2, h3);
          }}
          {scale_hc0}
          if (r0 < {N}) {{
            const float2 u0 = *reinterpret_cast<const float2*>(cs0_ch + r0 * 32 + n_row + tg * 2);
            h0 += u0.x; h1 += u0.y;
          }}
          if (r1 < {N}) {{
            const float2 u1 = *reinterpret_cast<const float2*>(cs0_ch + r1 * 32 + n_row + tg * 2);
            h2 += u1.x; h3 += u1.y;
          }}
          const int c0_lo = j_lo + tg * 2;
          const float m0_f = (c0_lo + 0 < {r_c}) ? 1.0f : 0.0f;
          const float m1_f = (c0_lo + 1 < {r_c}) ? 1.0f : 0.0f;
          v0[sub][0] = ptx_silu(h0) * m0_f; v0[sub][1] = ptx_silu(h1) * m1_f;
          v1[sub][0] = ptx_silu(h2) * m0_f; v1[sub][1] = ptx_silu(h3) * m1_f;
          am0 = fmaxf(am0, fmaxf(fabsf(v0[sub][0]), fabsf(v0[sub][1])));
          am1 = fmaxf(am1, fmaxf(fabsf(v1[sub][0]), fabsf(v1[sub][1])));
        }}
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        const float sc0 = fmaxf(am0 * (1.0f / 448.0f), 1e-7f);
        const float sc1 = fmaxf(am1 * (1.0f / 448.0f), 1e-7f);
        const float inv0 = ptx_rcp(sc0), inv1 = ptx_rcp(sc1);
        uint32_t q0[4], q1[4];
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {{
          q0[sub] = uint32_t(ptx_cvt_f32x2_e4m3x2(v0[sub][0] * inv0, v0[sub][1] * inv0));
          q1[sub] = uint32_t(ptx_cvt_f32x2_e4m3x2(v1[sub][0] * inv1, v1[sub][1] * inv1));
        }}
        const int l_lo = gid * 4 + ((tg & 1) << 1);
        const int l_hi = l_lo + 1;
        const uint32_t q00_l = __shfl_sync(0xffffffffu, q0[0], l_lo), q00_h = __shfl_sync(0xffffffffu, q0[0], l_hi);
        const uint32_t q01_l = __shfl_sync(0xffffffffu, q0[1], l_lo), q01_h = __shfl_sync(0xffffffffu, q0[1], l_hi);
        const uint32_t q02_l = __shfl_sync(0xffffffffu, q0[2], l_lo), q02_h = __shfl_sync(0xffffffffu, q0[2], l_hi);
        const uint32_t q03_l = __shfl_sync(0xffffffffu, q0[3], l_lo), q03_h = __shfl_sync(0xffffffffu, q0[3], l_hi);
        const uint32_t q10_l = __shfl_sync(0xffffffffu, q1[0], l_lo), q10_h = __shfl_sync(0xffffffffu, q1[0], l_hi);
        const uint32_t q11_l = __shfl_sync(0xffffffffu, q1[1], l_lo), q11_h = __shfl_sync(0xffffffffu, q1[1], l_hi);
        const uint32_t q12_l = __shfl_sync(0xffffffffu, q1[2], l_lo), q12_h = __shfl_sync(0xffffffffu, q1[2], l_hi);
        const uint32_t q13_l = __shfl_sync(0xffffffffu, q1[3], l_lo), q13_h = __shfl_sync(0xffffffffu, q1[3], l_hi);
        const uint32_t ha0 = (((tg < 2) ? q00_h : q01_h) << 16) | (((tg < 2) ? q00_l : q01_l) & 0xFFFFu);
        const uint32_t ha2 = (((tg < 2) ? q02_h : q03_h) << 16) | (((tg < 2) ? q02_l : q03_l) & 0xFFFFu);
        const uint32_t ha1 = (((tg < 2) ? q10_h : q11_h) << 16) | (((tg < 2) ? q10_l : q11_l) & 0xFFFFu);
        const uint32_t ha3 = (((tg < 2) ? q12_h : q13_h) << 16) | (((tg < 2) ? q12_l : q13_l) & 0xFFFFu);
{uc_accum_loop(tile_base_0, n_tiles_0)}
      }}"""
            else:
                inner_c = f"""      if (wid < {lay['M_tiles']}) {{
        const uint32_t* vc_ptr = cross_base;
        const uint32_t* uc_ptr = cross_base + {cross_v_u32};
        const int j_lo = cc * 16;
        const int j_hi = j_lo + 8;
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
        float h10 = 0.0f, h11 = 0.0f, h12 = 0.0f, h13 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < {d_cross_k_steps}; ++ks) {{
          const int k0 = ks * 16;
          uint32_t a0, a1, a2, a3;
          load_s_a_tile(s_mid, m0, gid, tg, k0, a0, a1, a2, a3);
          {{
            const int n_row = 0;
            {load_b_vc}
            ptx_mma_m16n8k16(h0, h1, h2, h3, a0, a1, a2, a3, b0, b1, h0, h1, h2, h3);
          }}
          {{
            const int n_row = 8;
            {load_b_vc}
            ptx_mma_m16n8k16(h10, h11, h12, h13, a0, a1, a2, a3, b0, b1, h10, h11, h12, h13);
          }}
        }}
        {scale_hc0}
        {scale_hc1}
        const int r0 = m0 + gid, r1 = m0 + gid + 8;
        const int c0_lo = j_lo + tg * 2, c0_hi = j_hi + tg * 2;
        const float* cs0_ch = cross_s0_buf + size_t(cc) * {N * 16};
        if (r0 < {N}) {{
          const float2 u0 = *reinterpret_cast<const float2*>(cs0_ch + r0 * 16 + tg * 2);
          const float2 u1 = *reinterpret_cast<const float2*>(cs0_ch + r0 * 16 + 8 + tg * 2);
          h0 += u0.x; h1 += u0.y; h10 += u1.x; h11 += u1.y;
        }}
        if (r1 < {N}) {{
          const float2 u0 = *reinterpret_cast<const float2*>(cs0_ch + r1 * 16 + tg * 2);
          const float2 u1 = *reinterpret_cast<const float2*>(cs0_ch + r1 * 16 + 8 + tg * 2);
          h2 += u0.x; h3 += u0.y; h12 += u1.x; h13 += u1.y;
        }}
        const float m_lo0 = (c0_lo + 0 < {r_c}) ? 1.0f : 0.0f;
        const float m_lo1 = (c0_lo + 1 < {r_c}) ? 1.0f : 0.0f;
        const float m_hi0 = (c0_hi + 0 < {r_c}) ? 1.0f : 0.0f;
        const float m_hi1 = (c0_hi + 1 < {r_c}) ? 1.0f : 0.0f;
        const uint32_t ha0 = ptx_pack_f16x2(ptx_silu(h0) * m_lo0, ptx_silu(h1) * m_lo1);
        const uint32_t ha1 = ptx_pack_f16x2(ptx_silu(h2) * m_lo0, ptx_silu(h3) * m_lo1);
        const uint32_t ha2 = ptx_pack_f16x2(ptx_silu(h10) * m_hi0, ptx_silu(h11) * m_hi1);
        const uint32_t ha3 = ptx_pack_f16x2(ptx_silu(h12) * m_hi0, ptx_silu(h13) * m_hi1);
{uc_accum_loop(tile_base_0, n_tiles_0)}
      }}"""
        else:
            # 2 warps per mt (d_half = wid & 1), collaborate via s_hact slot 0!
            if is_fp8tc:
                inner_c = f"""      const uint32_t* vc_ptr = cross_base;
      const uint32_t* uc_ptr = cross_base + {cross_v_u32};
      const float* cs0_ch = cross_s0_buf + size_t(cc) * {N * 32};
      const int r0 = m0 + gid, r1 = m0 + gid + 8;
      uint32_t* ha_sm = s_hact_u32 + mt * (16 * 20);
      float* hm_sm = s_hact_max + mt * (16 * 2);
      float am0 = 0.0f, am1 = 0.0f;
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {{
        const int n_row = d_half * 16 + sub * 8;
        const int j_lo = cc * 32 + n_row;
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < {d_cross_k_steps}; ++ks) {{
          const int k0 = ks * 32;
          uint32_t a0, a1, a2, a3;
          load_s_a_tile_fp8tc(s_mid, m0, gid, tg, k0, a0, a1, a2, a3);
          {load_b_vc}
          ptx_mma_m16n8k32_e4m3(h0, h1, h2, h3, a0, a1, a2, a3, b0, b1, h0, h1, h2, h3);
        }}
        {scale_hc0}
        if (r0 < {N}) {{
          const float2 u0 = *reinterpret_cast<const float2*>(cs0_ch + r0 * 32 + n_row + tg * 2);
          h0 += u0.x; h1 += u0.y;
        }}
        if (r1 < {N}) {{
          const float2 u1 = *reinterpret_cast<const float2*>(cs0_ch + r1 * 32 + n_row + tg * 2);
          h2 += u1.x; h3 += u1.y;
        }}
        const int c0_lo = j_lo + tg * 2;
        const float m0_f = (c0_lo + 0 < {r_c}) ? 1.0f : 0.0f;
        const float m1_f = (c0_lo + 1 < {r_c}) ? 1.0f : 0.0f;
        const float s00 = ptx_silu(h0) * m0_f, s01 = ptx_silu(h1) * m1_f;
        const float s10 = ptx_silu(h2) * m0_f, s11 = ptx_silu(h3) * m1_f;
        am0 = fmaxf(am0, fmaxf(fabsf(s00), fabsf(s01)));
        am1 = fmaxf(am1, fmaxf(fabsf(s10), fabsf(s11)));
        ha_sm[gid * 20 + (d_half * 2 + sub) * 4 + tg]       = ptx_pack_f16x2(s00, s01);
        ha_sm[(gid + 8) * 20 + (d_half * 2 + sub) * 4 + tg] = ptx_pack_f16x2(s10, s11);
      }}
      am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
      am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
      am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
      am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
      if (tg == 0) {{
        hm_sm[gid * 2 + d_half] = am0;
        hm_sm[(gid + 8) * 2 + d_half] = am1;
      }}
      __syncthreads();
      const float sc0 = fmaxf(fmaxf(hm_sm[gid * 2 + 0], hm_sm[gid * 2 + 1]) * (1.0f / 448.0f), 1e-7f);
      const float sc1 = fmaxf(fmaxf(hm_sm[(gid + 8) * 2 + 0], hm_sm[(gid + 8) * 2 + 1]) * (1.0f / 448.0f), 1e-7f);
      const float inv0 = ptx_rcp(sc0), inv1 = ptx_rcp(sc1);
      const uint2 w0_lo = *reinterpret_cast<const uint2*>(ha_sm + gid * 20 + tg * 2);
      const uint2 w0_hi = *reinterpret_cast<const uint2*>(ha_sm + gid * 20 + 8 + tg * 2);
      const uint2 w1_lo = *reinterpret_cast<const uint2*>(ha_sm + (gid + 8) * 20 + tg * 2);
      const uint2 w1_hi = *reinterpret_cast<const uint2*>(ha_sm + (gid + 8) * 20 + 8 + tg * 2);
      const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&w0_lo.x));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&w0_lo.y));
      const float2 f02 = __half22float2(*reinterpret_cast<const __half2*>(&w0_hi.x));
      const float2 f03 = __half22float2(*reinterpret_cast<const __half2*>(&w0_hi.y));
      const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&w1_lo.x));
      const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&w1_lo.y));
      const float2 f12 = __half22float2(*reinterpret_cast<const __half2*>(&w1_hi.x));
      const float2 f13 = __half22float2(*reinterpret_cast<const __half2*>(&w1_hi.y));
      const uint32_t ha0 = ptx_pack_e4m3x4(f00.x * inv0, f00.y * inv0, f01.x * inv0, f01.y * inv0);
      const uint32_t ha2 = ptx_pack_e4m3x4(f02.x * inv0, f02.y * inv0, f03.x * inv0, f03.y * inv0);
      const uint32_t ha1 = ptx_pack_e4m3x4(f10.x * inv1, f10.y * inv1, f11.x * inv1, f11.y * inv1);
      const uint32_t ha3 = ptx_pack_e4m3x4(f12.x * inv1, f12.y * inv1, f13.x * inv1, f13.y * inv1);
      if (d_half == 0) {{
{uc_accum_loop(tile_base_0, n_tiles_0)}
      }} else {{
{uc_accum_loop(tile_base_1, n_tiles_1)}
      }}"""
            else:
                inner_c = f"""      const uint32_t* vc_ptr = cross_base;
      const uint32_t* uc_ptr = cross_base + {cross_v_u32};
      const int j_lo = cc * 16 + d_half * 8;
      const int n_row = d_half * 8;
      float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
      #pragma unroll
      for (int ks = 0; ks < {d_cross_k_steps}; ++ks) {{
        const int k0 = ks * 16;
        uint32_t a0, a1, a2, a3;
        load_s_a_tile(s_mid, m0, gid, tg, k0, a0, a1, a2, a3);
        {load_b_vc}
        ptx_mma_m16n8k16(h0, h1, h2, h3, a0, a1, a2, a3, b0, b1, h0, h1, h2, h3);
      }}
      {scale_hc0}
      const int r0 = m0 + gid, r1 = m0 + gid + 8;
      const int c0_lo = j_lo + tg * 2;
      const float* cs0_ch = cross_s0_buf + size_t(cc) * {N * 16};
      if (r0 < {N}) {{
        const float2 u0 = *reinterpret_cast<const float2*>(cs0_ch + r0 * 16 + d_half * 8 + tg * 2);
        h0 += u0.x; h1 += u0.y;
      }}
      if (r1 < {N}) {{
        const float2 u0 = *reinterpret_cast<const float2*>(cs0_ch + r1 * 16 + d_half * 8 + tg * 2);
        h2 += u0.x; h3 += u0.y;
      }}
      const float m0_f = (c0_lo + 0 < {r_c}) ? 1.0f : 0.0f;
      const float m1_f = (c0_lo + 1 < {r_c}) ? 1.0f : 0.0f;
      uint32_t* ha_sm = s_hact_u32 + mt * (16 * 12);
      ha_sm[gid * 12 + d_half * 4 + tg]       = ptx_pack_f16x2(ptx_silu(h0) * m0_f, ptx_silu(h1) * m1_f);
      ha_sm[(gid + 8) * 12 + d_half * 4 + tg] = ptx_pack_f16x2(ptx_silu(h2) * m0_f, ptx_silu(h3) * m1_f);
      __syncthreads();
      const uint32_t ha0 = ha_sm[gid * 12 + tg];
      const uint32_t ha1 = ha_sm[(gid + 8) * 12 + tg];
      const uint32_t ha2 = ha_sm[gid * 12 + 4 + tg];
      const uint32_t ha3 = ha_sm[(gid + 8) * 12 + 4 + tg];
      if (d_half == 0) {{
{uc_accum_loop(tile_base_0, n_tiles_0)}
      }} else {{
{uc_accum_loop(tile_base_1, n_tiles_1)}
      }}"""

        body = f"""{pre_s}    #pragma unroll 1
    for (int cc = 0; cc < {n_cross_chunks}; ++cc) {{
{stage_code}
{inner_c}
{end_stage_sync}
    }}"""
        if cta_guard:
            return f"    if ({cta_guard}) {{\n{body}\n    }}"
        return body

    # Helper to emit a single-warp-full-chunk MMA body (used by warps_n==1 AND G==2 S==1 warps_n==2!)
    def emit_full_chunk_body(
        *,
        n_tiles_out: int,
        bm_off_expr: str,
        col_base_expr: str,
        use_hoisted_a: bool,
        ch_expr: str = "ch",
        local_j_base_expr: str = "ch * 16",
        ups0_ptr_expr: str = "",
    ) -> str:
        ups0_e = ups0_ptr_expr or ups0_ch_expr
        if use_hoisted_a:
            la_ks = ""
            a0e, a1e, a2e, a3e = "a_reg[ks][0]", "a_reg[ks][1]", "a_reg[ks][2]", "a_reg[ks][3]"
        else:
            la_ks = f"uint32_t a0, a1, a2, a3; {a_loader}(s_mid, m0, gid, tg, ({col_base_expr}) + k0, a0, a1, a2, a3);"
            a0e, a1e, a2e, a3e = "a0", "a1", "a2", "a3"

        if is_fp8tc:
            return f"""
        const uint32_t* wup_ptr = chunk_base;
        const uint32_t* wdn_ptr = chunk_base + {wup_chunk_u32};
        const float* ups0_ch = {ups0_e};
        const int r0 = m0 + gid, r1 = m0 + gid + 8;
        float v0[4][2], v1[4][2];
        float am0 = 0.0f, am1 = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {{
          const int n_row = sub * 8;
          const int j_lo = ({ch_expr}) * 32 + n_row;
          const int loc_lo = ({local_j_base_expr}) + n_row;
          float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
          #pragma unroll
          for (int ks = 0; ks < {d_g_k_steps}; ++ks) {{
            const int k0 = ks * 32;
            {la_ks}
            {load_b_wup}
            ptx_mma_m16n8k32_e4m3(h0, h1, h2, h3, {a0e}, {a1e}, {a2e}, {a3e}, b0, b1, h0, h1, h2, h3);
          }}
          {scale_h0}
          if (r0 < {N}) {{
            const float2 u0 = *reinterpret_cast<const float2*>(ups0_ch + r0 * 32 + n_row + tg * 2);
            h0 += u0.x; h1 += u0.y;
          }}
          if (r1 < {N}) {{
            const float2 u1 = *reinterpret_cast<const float2*>(ups0_ch + r1 * 32 + n_row + tg * 2);
            h2 += u1.x; h3 += u1.y;
          }}
          const int c0_lo = loc_lo + tg * 2;
          const float m0_f = (c0_lo + 0 < {d_g}) ? 1.0f : 0.0f;
          const float m1_f = (c0_lo + 1 < {d_g}) ? 1.0f : 0.0f;
          v0[sub][0] = ptx_silu(h0) * m0_f; v0[sub][1] = ptx_silu(h1) * m1_f;
          v1[sub][0] = ptx_silu(h2) * m0_f; v1[sub][1] = ptx_silu(h3) * m1_f;
          am0 = fmaxf(am0, fmaxf(fabsf(v0[sub][0]), fabsf(v0[sub][1])));
          am1 = fmaxf(am1, fmaxf(fabsf(v1[sub][0]), fabsf(v1[sub][1])));
        }}
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
        const float sc0 = fmaxf(am0 * (1.0f / 448.0f), 1e-7f);
        const float sc1 = fmaxf(am1 * (1.0f / 448.0f), 1e-7f);
        const float inv0 = ptx_rcp(sc0), inv1 = ptx_rcp(sc1);
        uint32_t q0[4], q1[4];
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {{
          q0[sub] = uint32_t(ptx_cvt_f32x2_e4m3x2(v0[sub][0] * inv0, v0[sub][1] * inv0));
          q1[sub] = uint32_t(ptx_cvt_f32x2_e4m3x2(v1[sub][0] * inv1, v1[sub][1] * inv1));
        }}
        const int l_lo = gid * 4 + ((tg & 1) << 1);
        const int l_hi = l_lo + 1;
        const uint32_t q00_l = __shfl_sync(0xffffffffu, q0[0], l_lo), q00_h = __shfl_sync(0xffffffffu, q0[0], l_hi);
        const uint32_t q01_l = __shfl_sync(0xffffffffu, q0[1], l_lo), q01_h = __shfl_sync(0xffffffffu, q0[1], l_hi);
        const uint32_t q02_l = __shfl_sync(0xffffffffu, q0[2], l_lo), q02_h = __shfl_sync(0xffffffffu, q0[2], l_hi);
        const uint32_t q03_l = __shfl_sync(0xffffffffu, q0[3], l_lo), q03_h = __shfl_sync(0xffffffffu, q0[3], l_hi);
        const uint32_t q10_l = __shfl_sync(0xffffffffu, q1[0], l_lo), q10_h = __shfl_sync(0xffffffffu, q1[0], l_hi);
        const uint32_t q11_l = __shfl_sync(0xffffffffu, q1[1], l_lo), q11_h = __shfl_sync(0xffffffffu, q1[1], l_hi);
        const uint32_t q12_l = __shfl_sync(0xffffffffu, q1[2], l_lo), q12_h = __shfl_sync(0xffffffffu, q1[2], l_hi);
        const uint32_t q13_l = __shfl_sync(0xffffffffu, q1[3], l_lo), q13_h = __shfl_sync(0xffffffffu, q1[3], l_hi);
        const uint32_t ha0 = (((tg < 2) ? q00_h : q01_h) << 16) | (((tg < 2) ? q00_l : q01_l) & 0xFFFFu);
        const uint32_t ha2 = (((tg < 2) ? q02_h : q03_h) << 16) | (((tg < 2) ? q02_l : q03_l) & 0xFFFFu);
        const uint32_t ha1 = (((tg < 2) ? q10_h : q11_h) << 16) | (((tg < 2) ? q10_l : q11_l) & 0xFFFFu);
        const uint32_t ha3 = (((tg < 2) ? q12_h : q13_h) << 16) | (((tg < 2) ? q12_l : q13_l) & 0xFFFFu);
        #pragma unroll
        for (int d_tile = 0; d_tile < {n_tiles_out}; ++d_tile) {{
          {load_b_wdn}
          float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
          ptx_mma_m16n8k32_e4m3(p0, p1, p2, p3, ha0, ha1, ha2, ha3, bd0, bd1, 0.0f, 0.0f, 0.0f, 0.0f);
          bm[{bm_off_expr} + d_tile][0] = fmaf(p0, sc0, bm[{bm_off_expr} + d_tile][0]);
          bm[{bm_off_expr} + d_tile][1] = fmaf(p1, sc0, bm[{bm_off_expr} + d_tile][1]);
          bm[{bm_off_expr} + d_tile][2] = fmaf(p2, sc1, bm[{bm_off_expr} + d_tile][2]);
          bm[{bm_off_expr} + d_tile][3] = fmaf(p3, sc1, bm[{bm_off_expr} + d_tile][3]);
        }}"""
        else:
            j_decl_1w = f"const int j_lo = ({ch_expr}) * 16;\n        const int j_hi = j_lo + 8;" if is_8bit else ""
            return f"""
        const uint32_t* wup_ptr = chunk_base;
        const uint32_t* wdn_ptr = chunk_base + {wup_chunk_u32};
        {j_decl_1w}
        const int loc_lo = ({local_j_base_expr});
        const int loc_hi = loc_lo + 8;

        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
        float h10 = 0.0f, h11 = 0.0f, h12 = 0.0f, h13 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < {d_g_k_steps}; ++ks) {{
          const int k0 = ks * 16;
          {la_ks}
          {{
            const int n_row = 0;
            {load_b_wup}
            ptx_mma_m16n8k16(h0, h1, h2, h3, {a0e}, {a1e}, {a2e}, {a3e}, b0, b1, h0, h1, h2, h3);
          }}
          {{
            const int n_row = 8;
            {load_b_wup}
            ptx_mma_m16n8k16(h10, h11, h12, h13, {a0e}, {a1e}, {a2e}, {a3e}, b0, b1, h10, h11, h12, h13);
          }}
        }}
        {scale_h0}
        {scale_h1}
        const int r0 = m0 + gid, r1 = m0 + gid + 8;
        const int c0_lo = loc_lo + tg * 2, c0_hi = loc_hi + tg * 2;
        const float* ups0_ch = {ups0_e};
        if (r0 < {N}) {{
          const float2 u0 = *reinterpret_cast<const float2*>(ups0_ch + r0 * 16 + tg * 2);
          const float2 u1 = *reinterpret_cast<const float2*>(ups0_ch + r0 * 16 + 8 + tg * 2);
          h0 += u0.x; h1 += u0.y; h10 += u1.x; h11 += u1.y;
        }}
        if (r1 < {N}) {{
          const float2 u0 = *reinterpret_cast<const float2*>(ups0_ch + r1 * 16 + tg * 2);
          const float2 u1 = *reinterpret_cast<const float2*>(ups0_ch + r1 * 16 + 8 + tg * 2);
          h2 += u0.x; h3 += u0.y; h12 += u1.x; h13 += u1.y;
        }}
        const float m_lo0 = (c0_lo + 0 < {d_g}) ? 1.0f : 0.0f;
        const float m_lo1 = (c0_lo + 1 < {d_g}) ? 1.0f : 0.0f;
        const float m_hi0 = (c0_hi + 0 < {d_g}) ? 1.0f : 0.0f;
        const float m_hi1 = (c0_hi + 1 < {d_g}) ? 1.0f : 0.0f;
        const uint32_t ha0 = ptx_pack_f16x2(ptx_silu(h0) * m_lo0, ptx_silu(h1) * m_lo1);
        const uint32_t ha1 = ptx_pack_f16x2(ptx_silu(h2) * m_lo0, ptx_silu(h3) * m_lo1);
        const uint32_t ha2 = ptx_pack_f16x2(ptx_silu(h10) * m_hi0, ptx_silu(h11) * m_hi1);
        const uint32_t ha3 = ptx_pack_f16x2(ptx_silu(h12) * m_hi0, ptx_silu(h13) * m_hi1);
        #pragma unroll
        for (int d_tile = 0; d_tile < {n_tiles_out}; ++d_tile) {{
          {load_b_wdn}
          ptx_mma_m16n8k16(bm[{bm_off_expr} + d_tile][0], bm[{bm_off_expr} + d_tile][1], bm[{bm_off_expr} + d_tile][2], bm[{bm_off_expr} + d_tile][3],
                           ha0, ha1, ha2, ha3, bd0, bd1,
                           bm[{bm_off_expr} + d_tile][0], bm[{bm_off_expr} + d_tile][1], bm[{bm_off_expr} + d_tile][2], bm[{bm_off_expr} + d_tile][3]);
        }}"""

    # Build MLP loop across all regimes!
    fuse_q_flag = "true" if fuse_q else "false"
    ch_lo_var = "ch_start" if is_split else "0"
    ch_hi_var = "ch_end" if is_split else str(n_chunks)
    ch_local_idx = "(ch - ch_start)" if is_split else "ch"
    hact_buf_idx = f"(({ch_local_idx}) & 1)" if hact_dbuf == 2 else "0"
    trail_sync_2w = "" if (hact_dbuf == 2 and tier in (1, 2)) else "      __syncthreads();"

    if mlp_uses_coop_bm:
        # Split-CTA reduce tail (G==1 S=2/4 OR G==2 S=4)
        if r_c > 0:
            # bm was ALREADY pre-scaled by s_sdn (+ s_bdn + bm_c*s_suc on primary CTA)!
            split_scale_reduce = ""
        else:
            split_scale_reduce = (
                "b0 = fmaf(b0, s_sdn[h3 + 0], s_bdn[h3 + 0]); "
                "b1 = fmaf(b1, s_sdn[h3 + 1], s_bdn[h3 + 1]); "
                "b2 = fmaf(b2, s_sdn[h3 + 2], s_bdn[h3 + 2]);"
                if is_8bit
                else "b0 += s_bdn[h3 + 0]; b1 += s_bdn[h3 + 1]; b2 += s_bdn[h3 + 2];"
            )
        split_fuse_q_write = (
            """
        if (write_q) {
          const float* qm = s_qmat + h * 9;
          float* qo = s_mid + sq * kDF32Stride + h3;
          qo[0] = fmaf(qm[0], o0, fmaf(qm[1], o1, qm[2] * o2));
          qo[1] = fmaf(qm[3], o0, fmaf(qm[4], o1, qm[5] * o2));
          qo[2] = fmaf(qm[6], o0, fmaf(qm[7], o1, qm[8] * o2));
        }"""
            if fuse_q
            else "        (void)write_q;"
        )
        if is_g2_s4:
            sum_o_loop = """      #pragma unroll
      for (int o = 0; o < 2; ++o) {
        const float* pb = coop_bm + size_t(my_grp * 2 + o) * (kN * kDF32Stride) + sq * kDF32Stride + h3;
        b0 += pb[0]; b1 += pb[1]; b2 += pb[2];
      }"""
        else:
            sum_o_loop = f"""      #pragma unroll
      for (int o = 0; o < {split_cta}; ++o) {{
        const float* pb = coop_bm + size_t(o) * ({N} * kDF32Stride) + sq * kDF32Stride + h3;
        b0 += pb[0]; b1 += pb[1]; b2 += pb[2];
      }}"""
        split_reduce_tail = f"""
    coop_barrier();
    for (int idx = tid; idx < {N} * n_h_s; idx += kBlockThreads) {{
      const int sq = idx / n_h_s;
      const int h  = h_start + (idx % n_h_s);
      const int h3 = head_off(h);
      float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
{sum_o_loop}
      {split_scale_reduce}
      const float* sm = s_mid + sq * kDF32Stride + h3;
      const float sm0 = sm[0], sm1 = sm[1], sm2 = sm[2];
      float o0, o1, o2;
      d_s2_llg_exact<{kh}>(sm0, sm1, sm2, b0, b1, b2, s_com_m[h], s_gam_m[h], o0, o1, o2);
      float* so = s_out + sq * kDF32Stride + h3;
      so[0] = o0; so[1] = o1; so[2] = o2;
{split_fuse_q_write}
    }}
    __syncthreads();"""
    else:
        split_reduce_tail = "    __syncthreads();"

    if is_g2_s1 and warps_n == 2:
        # =====================================================================
        # Regime G2-A: G==2, S==1, warps_n==2 (d_half == grp -> 0 barriers inside grouped MLP!)
        # =====================================================================
        hoist_g2a = (
            f"""    uint32_t a_reg[{d_g_k_steps}][4];
    #pragma unroll
    for (int ks = 0; ks < {d_g_k_steps}; ++ks) {{
      {a_loader}(s_mid, m0, gid, tg, col_base + ks * {k_step}, a_reg[ks][0], a_reg[ks][1], a_reg[ks][2], a_reg[ks][3]);
    }}"""
            if hoist_a
            else ""
        )
        body_g2a = emit_full_chunk_body(
            n_tiles_out=D_g_n_tiles,
            bm_off_expr="0",
            col_base_expr="col_base",
            use_hoisted_a=hoist_a,
            ch_expr="ch",
            local_j_base_expr=f"cg * {ch_dh}",
            ups0_ptr_expr=f"up_s0_buf + size_t(ch) * {N * ch_dh}",
        )
        if tier in (1, 2):
            g2a_loop = f"""    #pragma unroll 1
    for (int cg = 0; cg < {n_chunks_g}; ++cg) {{
      const int ch = grp * {n_chunks_g} + cg;
      const uint32_t* chunk_base = s_wmlp + ch * {chunk_u32};
{body_g2a}
    }}"""
        else:
            g2a_loop = f"""    if (0 < {n_chunks_g}) {{
      uint4* dst4_0 = reinterpret_cast<uint4*>(s_wmlp);
      const uint4* src4_0 = reinterpret_cast<const uint4*>(W.W_mlp_chunks);
      for (int i = tid; i < {chunk_u4}; i += kBlockThreads) ptx_cp_async_16(dst4_0 + i, src4_0 + i);
      uint4* dst4_1 = reinterpret_cast<uint4*>(s_wmlp + {chunk_u32});
      const uint4* src4_1 = reinterpret_cast<const uint4*>(W.W_mlp_chunks + {n_chunks_g * chunk_u32});
      for (int i = tid; i < {chunk_u4}; i += kBlockThreads) ptx_cp_async_16(dst4_1 + i, src4_1 + i);
      ptx_cp_async_commit();
    }}
    #pragma unroll 1
    for (int cg = 0; cg < {n_chunks_g}; ++cg) {{
      if (cg + 1 < {n_chunks_g}) {{
        uint4* dst4_0 = reinterpret_cast<uint4*>(s_wmlp + (((cg + 1) & 1) * 2 + 0) * {chunk_u32});
        const uint4* src4_0 = reinterpret_cast<const uint4*>(W.W_mlp_chunks + (cg + 1) * {chunk_u32});
        for (int i = tid; i < {chunk_u4}; i += kBlockThreads) ptx_cp_async_16(dst4_0 + i, src4_0 + i);
        uint4* dst4_1 = reinterpret_cast<uint4*>(s_wmlp + (((cg + 1) & 1) * 2 + 1) * {chunk_u32});
        const uint4* src4_1 = reinterpret_cast<const uint4*>(W.W_mlp_chunks + ({n_chunks_g} + cg + 1) * {chunk_u32});
        for (int i = tid; i < {chunk_u4}; i += kBlockThreads) ptx_cp_async_16(dst4_1 + i, src4_1 + i);
        ptx_cp_async_commit();
        ptx_cp_async_wait<1>();
      }} else {{
        ptx_cp_async_wait<0>();
      }}
      __syncthreads();
      const int ch = grp * {n_chunks_g} + cg;
      const uint32_t* chunk_base = s_wmlp + ((cg & 1) * 2 + grp) * {chunk_u32};
{body_g2a}
      __syncthreads();
    }}"""
        cross_g2a = emit_cross_mixer(
            is_2w=True,
            tile_base_0="0",
            n_tiles_0=D_g_n_tiles,
            tile_base_1=str(D_g_n_tiles),
            n_tiles_1=D_g_n_tiles,
        )
        pre_mix_g2a = "    __syncthreads();\n" if (fuse_q or r_c > 0) else ""
        mlp_loop = f"""
    const int mt = wid >> 1;
    const int d_half = wid & 1;
    const int grp = d_half;
    const int m0 = mt * 16;
    const int col_base = grp * {D_g_pad_eff};
{hoist_g2a}
    float bm[{D_g_n_tiles}][4];
    #pragma unroll
    for (int t = 0; t < {D_g_n_tiles}; ++t) bm[t][0] = bm[t][1] = bm[t][2] = bm[t][3] = 0.0f;
{g2a_loop}
    #pragma unroll
    for (int ti = 0; ti < {D_g_n_tiles}; ++ti) {{
      const int d0 = col_base + ti * 8;
      {scale_bm_tile}
    }}
{cross_g2a}
{pre_mix_g2a}    apply_mix_llg_shfl<{D_g_n_tiles}, 0, {fuse_q_flag}, 0>(bm, s_mid, s_out, s_com_m, s_gam_m, m0, gid, tg, s_qmat, s_mid, write_q, grp);
    __syncthreads();
"""
    elif is_g2_s1 and warps_n == 1:
        # =====================================================================
        # Regime G2-B: G==2, S==1, warps_n==1 (compile-time grp=0 then grp=1 -> 0 stack frame, 0 s_hact!)
        # =====================================================================
        body_g2b_0 = emit_full_chunk_body(
            n_tiles_out=D_g_n_tiles,
            bm_off_expr="0",
            col_base_expr="0",
            use_hoisted_a=False,
            ch_expr="cg",
            local_j_base_expr=f"cg * {ch_dh}",
            ups0_ptr_expr=f"up_s0_buf + size_t(cg) * {N * ch_dh}",
        )
        body_g2b_1 = emit_full_chunk_body(
            n_tiles_out=D_g_n_tiles,
            bm_off_expr=str(D_g_n_tiles),
            col_base_expr=str(D_g_pad_eff),
            use_hoisted_a=False,
            ch_expr=f"({n_chunks_g} + cg)",
            local_j_base_expr=f"cg * {ch_dh}",
            ups0_ptr_expr=f"up_s0_buf + size_t({n_chunks_g} + cg) * {N * ch_dh}",
        )
        if tier in (1, 2):
            g2b_loop = f"""    if (wid < {lay['M_tiles']}) {{
      #pragma unroll 1
      for (int cg = 0; cg < {n_chunks_g}; ++cg) {{
        const uint32_t* chunk_base = s_wmlp + cg * {chunk_u32};
{body_g2b_0}
      }}
      #pragma unroll 1
      for (int cg = 0; cg < {n_chunks_g}; ++cg) {{
        const uint32_t* chunk_base = s_wmlp + ({n_chunks_g} + cg) * {chunk_u32};
{body_g2b_1}
      }}
    }}"""
        else:
            def g2b_t3_pass(g_idx: int, body_g: str) -> str:
                base_ch = g_idx * n_chunks_g
                return f"""    if (0 < {n_chunks_g}) {{
      uint4* dst4 = reinterpret_cast<uint4*>(s_wmlp);
      const uint4* src4 = reinterpret_cast<const uint4*>(W.W_mlp_chunks + {base_ch * chunk_u32});
      for (int i = tid; i < {chunk_u4}; i += kBlockThreads) ptx_cp_async_16(dst4 + i, src4 + i);
      ptx_cp_async_commit();
    }}
    #pragma unroll 1
    for (int cg = 0; cg < {n_chunks_g}; ++cg) {{
      if (cg + 1 < {n_chunks_g}) {{
        uint4* dst4 = reinterpret_cast<uint4*>(s_wmlp + ((cg + 1) & 1) * {chunk_u32});
        const uint4* src4 = reinterpret_cast<const uint4*>(W.W_mlp_chunks + ({base_ch} + cg + 1) * {chunk_u32});
        for (int i = tid; i < {chunk_u4}; i += kBlockThreads) ptx_cp_async_16(dst4 + i, src4 + i);
        ptx_cp_async_commit();
        ptx_cp_async_wait<1>();
      }} else {{
        ptx_cp_async_wait<0>();
      }}
      __syncthreads();
      if (wid < {lay['M_tiles']}) {{
        const uint32_t* chunk_base = s_wmlp + (cg & 1) * {chunk_u32};
{body_g}
      }}
      __syncthreads();
    }}"""
            g2b_loop = g2b_t3_pass(0, body_g2b_0) + "\n" + g2b_t3_pass(1, body_g2b_1)
        cross_g2b = emit_cross_mixer(
            is_2w=False,
            tile_base_0="0",
            n_tiles_0=D_n_tiles,
        )
        mlp_loop = f"""
    const int m0 = wid * 16;
    float bm[{D_n_tiles}][4];
    #pragma unroll
    for (int t = 0; t < {D_n_tiles}; ++t) bm[t][0] = bm[t][1] = bm[t][2] = bm[t][3] = 0.0f;
{g2b_loop}
    if (wid < {lay['M_tiles']}) {{
      #pragma unroll
      for (int ti = 0; ti < {D_n_tiles}; ++ti) {{
        const int d0 = ti * 8;
        {scale_bm_tile}
      }}
    }}
{cross_g2b}
    if (wid < {lay['M_tiles']}) {{
      apply_mix_llg_shfl<{D_g_n_tiles}, 0, {fuse_q_flag}, 0>(bm, s_mid, s_out, s_com_m, s_gam_m, m0, gid, tg, s_qmat, s_mid, write_q, 0);
      apply_mix_llg_shfl<{D_g_n_tiles}, 0, {fuse_q_flag}, {D_g_n_tiles}>(bm, s_mid, s_out, s_com_m, s_gam_m, m0, gid, tg, s_qmat, s_mid, write_q, 1);
    }}
    __syncthreads();
"""
    else:
        # =====================================================================
        # Regimes: G==1 (S=1/2/4, warps_n=1/2) AND G==2 Split-CTA (S=2/4, warps_n=1/2)
        # In G==2 Split-CTA, each CTA owns ONLY its single group my_grp (col_base = my_grp * D_g_pad_eff)!
        # =====================================================================
        col_base_var = f"(my_grp * {D_g_pad_eff})" if (G == 2 and is_split) else "0"
        tile_grp_off = f"(my_grp * {D_g_n_tiles})" if (G == 2 and is_split) else "0"
        out_tiles_1w = D_g_n_tiles if (G == 2 and is_split) else D_n_tiles
        nt0_2w = nt_g0 if (G == 2 and is_split) else nt_h0
        nt1_2w = nt_g1 if (G == 2 and is_split) else nt_h1
        local_j_expr = f"(ch % {n_chunks_g}) * {ch_dh}" if (G == 2) else f"ch * {ch_dh}"
        primary_cta_guard = "sub_s == 0" if is_g2_s4 else ("s == 0" if (is_split and not is_g2_s2) else "")

        if hoist_a:
            hoist_a_regs = f"""
      uint32_t a_reg[{d_g_k_steps}][4];
      #pragma unroll
      for (int ks = 0; ks < {d_g_k_steps}; ++ks) {{
        {a_loader}(s_mid, m0, gid, tg, {col_base_var} + ks * {k_step}, a_reg[ks][0], a_reg[ks][1], a_reg[ks][2], a_reg[ks][3]);
      }}"""
            hoist_a_regs_1w = f"""
    uint32_t a_reg[{d_g_k_steps}][4];
    if (wid < {lay['M_tiles']}) {{
      #pragma unroll
      for (int ks = 0; ks < {d_g_k_steps}; ++ks) {{
        {a_loader}(s_mid, m0, gid, tg, {col_base_var} + ks * {k_step}, a_reg[ks][0], a_reg[ks][1], a_reg[ks][2], a_reg[ks][3]);
      }}
    }}"""
            load_a_in_ks = ""
            a0_expr, a1_expr, a2_expr, a3_expr = "a_reg[ks][0]", "a_reg[ks][1]", "a_reg[ks][2]", "a_reg[ks][3]"
        else:
            hoist_a_regs = ""
            hoist_a_regs_1w = ""
            load_a_in_ks = f"uint32_t a0, a1, a2, a3; {a_loader}(s_mid, m0, gid, tg, {col_base_var} + k0, a0, a1, a2, a3);"
            a0_expr, a1_expr, a2_expr, a3_expr = "a0", "a1", "a2", "a3"

        if warps_n == 1:
            mlp_body_1w = emit_full_chunk_body(
                n_tiles_out=out_tiles_1w,
                bm_off_expr="0",
                col_base_expr=col_base_var,
                use_hoisted_a=hoist_a,
                ch_expr="ch",
                local_j_base_expr=local_j_expr,
            )
            if tier in (1, 2):
                loop_1w = f"""    if (wid < {lay['M_tiles']}) {{
      #pragma unroll 1
      for (int ch = {ch_lo_var}; ch < {ch_hi_var}; ++ch) {{
        const uint32_t* chunk_base = s_wmlp + ({ch_local_idx}) * {chunk_u32};
{mlp_body_1w}
      }}
    }}"""
            else:
                loop_1w = f"""    if ({ch_lo_var} < {ch_hi_var}) {{
      uint4* dst4 = reinterpret_cast<uint4*>(s_wmlp);
      const uint4* src4 = reinterpret_cast<const uint4*>(W.W_mlp_chunks + ({ch_lo_var}) * {chunk_u32});
      for (int i = tid; i < {chunk_u4}; i += kBlockThreads) ptx_cp_async_16(dst4 + i, src4 + i);
      ptx_cp_async_commit();
    }}
    #pragma unroll 1
    for (int ch = {ch_lo_var}; ch < {ch_hi_var}; ++ch) {{
      if (ch + 1 < {ch_hi_var}) {{
        uint4* dst4 = reinterpret_cast<uint4*>(s_wmlp + ((({ch_local_idx}) + 1) & 1) * {chunk_u32});
        const uint4* src4 = reinterpret_cast<const uint4*>(W.W_mlp_chunks + (ch + 1) * {chunk_u32});
        for (int i = tid; i < {chunk_u4}; i += kBlockThreads) ptx_cp_async_16(dst4 + i, src4 + i);
        ptx_cp_async_commit();
        ptx_cp_async_wait<1>();
      }} else {{
        ptx_cp_async_wait<0>();
      }}
      __syncthreads();
      if (wid < {lay['M_tiles']}) {{
        const uint32_t* chunk_base = s_wmlp + (({ch_local_idx}) & 1) * {chunk_u32};
{mlp_body_1w}
      }}
      __syncthreads();
    }}"""

            if mlp_uses_coop_bm:
                if r_c > 0:
                    nobias_else_1w = (
                        f""" else {{
        #pragma unroll
        for (int ti = 0; ti < {out_tiles_1w}; ++ti) {{
          const int d0 = {col_base_var} + ti * 8;
          {scale_bm_tile_nobias}
        }}
      }}"""
                        if is_8bit
                        else ""
                    )
                    pre_scale_1w = f"""    if (wid < {lay['M_tiles']}) {{
      if ({primary_cta_guard}) {{
        #pragma unroll
        for (int ti = 0; ti < {out_tiles_1w}; ++ti) {{
          const int d0 = {col_base_var} + ti * 8;
          {scale_bm_tile}
        }}
      }}{nobias_else_1w}
    }}"""
                    cross_1w = emit_cross_mixer(
                        is_2w=False,
                        tile_base_0=tile_grp_off,
                        n_tiles_0=out_tiles_1w,
                        cta_guard=primary_cta_guard,
                    )
                else:
                    pre_scale_1w = ""
                    cross_1w = ""
                epil_1w = f"""{pre_scale_1w}
{cross_1w}
    if (wid < {lay['M_tiles']}) {{
      float* c_bm = coop_bm + size_t(s) * ({N} * kDF32Stride);
      const int r0 = m0 + gid, r1 = m0 + gid + 8;
      #pragma unroll
      for (int ti = 0; ti < {out_tiles_1w}; ++ti) {{
        const int d0 = {col_base_var} + ti * 8 + tg * 2;
        if (r0 < {N}) *reinterpret_cast<float2*>(c_bm + r0 * kDF32Stride + d0) = make_float2(bm[ti][0], bm[ti][1]);
        if (r1 < {N}) *reinterpret_cast<float2*>(c_bm + r1 * kDF32Stride + d0) = make_float2(bm[ti][2], bm[ti][3]);
      }}
    }}"""
            else:
                grp_arg_1w = "my_grp" if is_g2_s2 else "0"
                cross_1w = emit_cross_mixer(
                    is_2w=False,
                    tile_base_0=tile_grp_off,
                    n_tiles_0=out_tiles_1w,
                )
                epil_1w = f"""    if (wid < {lay['M_tiles']}) {{
      #pragma unroll
      for (int ti = 0; ti < {out_tiles_1w}; ++ti) {{
        const int d0 = {col_base_var} + ti * 8;
        {scale_bm_tile}
      }}
    }}
{cross_1w}
    if (wid < {lay['M_tiles']}) {{
      apply_mix_llg_shfl<{out_tiles_1w}, 0, {fuse_q_flag}, 0>(bm, s_mid, s_out, s_com_m, s_gam_m, m0, gid, tg, s_qmat, s_mid, write_q, {grp_arg_1w});
    }}"""
            mlp_loop = f"""
    const int m0 = wid * 16;
{hoist_a_regs_1w}
    float bm[{out_tiles_1w}][4];
    #pragma unroll
    for (int t = 0; t < {out_tiles_1w}; ++t) bm[t][0] = bm[t][1] = bm[t][2] = bm[t][3] = 0.0f;
{loop_1w}
{epil_1w}
{split_reduce_tail}
"""
        else:
            # warps_n == 2 (Split-D across 2 warps per M-tile!)
            if is_fp8tc:
                mlp_body_inner_2w = f"""
      const uint32_t* wup_ptr = chunk_base;
      const uint32_t* wdn_ptr = chunk_base + {wup_chunk_u32};
      const float* ups0_ch = {ups0_ch_expr};
      const int r0 = m0 + gid, r1 = m0 + gid + 8;
      const int bidx = {hact_buf_idx};
      uint32_t* ha_sm = s_hact_u32 + (bidx * {warps_m} + mt) * (16 * 20);
      float* hm_sm = s_hact_max + (bidx * {warps_m} + mt) * (16 * 2);
      float am0 = 0.0f, am1 = 0.0f;
      #pragma unroll
      for (int sub = 0; sub < 2; ++sub) {{
        const int n_row = d_half * 16 + sub * 8;
        const int j_lo = ch * 32 + n_row;
        const int loc_lo = ({local_j_expr}) + n_row;
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < {d_g_k_steps}; ++ks) {{
          const int k0 = ks * 32;
          {load_a_in_ks}
          {load_b_wup}
          ptx_mma_m16n8k32_e4m3(h0, h1, h2, h3, {a0_expr}, {a1_expr}, {a2_expr}, {a3_expr}, b0, b1, h0, h1, h2, h3);
        }}
        {scale_h0}
        if (r0 < {N}) {{
          const float2 u0 = *reinterpret_cast<const float2*>(ups0_ch + r0 * 32 + n_row + tg * 2);
          h0 += u0.x; h1 += u0.y;
        }}
        if (r1 < {N}) {{
          const float2 u1 = *reinterpret_cast<const float2*>(ups0_ch + r1 * 32 + n_row + tg * 2);
          h2 += u1.x; h3 += u1.y;
        }}
        const int c0_lo = loc_lo + tg * 2;
        const float m0_f = (c0_lo + 0 < {d_g}) ? 1.0f : 0.0f;
        const float m1_f = (c0_lo + 1 < {d_g}) ? 1.0f : 0.0f;
        const float s00 = ptx_silu(h0) * m0_f, s01 = ptx_silu(h1) * m1_f;
        const float s10 = ptx_silu(h2) * m0_f, s11 = ptx_silu(h3) * m1_f;
        am0 = fmaxf(am0, fmaxf(fabsf(s00), fabsf(s01)));
        am1 = fmaxf(am1, fmaxf(fabsf(s10), fabsf(s11)));
        ha_sm[gid * 20 + (d_half * 2 + sub) * 4 + tg]       = ptx_pack_f16x2(s00, s01);
        ha_sm[(gid + 8) * 20 + (d_half * 2 + sub) * 4 + tg] = ptx_pack_f16x2(s10, s11);
      }}
      am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 1));
      am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, 2));
      am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 1));
      am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, 2));
      if (tg == 0) {{
        hm_sm[gid * 2 + d_half] = am0;
        hm_sm[(gid + 8) * 2 + d_half] = am1;
      }}
      __syncthreads();
      const float sc0 = fmaxf(fmaxf(hm_sm[gid * 2 + 0], hm_sm[gid * 2 + 1]) * (1.0f / 448.0f), 1e-7f);
      const float sc1 = fmaxf(fmaxf(hm_sm[(gid + 8) * 2 + 0], hm_sm[(gid + 8) * 2 + 1]) * (1.0f / 448.0f), 1e-7f);
      const float inv0 = ptx_rcp(sc0), inv1 = ptx_rcp(sc1);
      const uint2 w0_lo = *reinterpret_cast<const uint2*>(ha_sm + gid * 20 + tg * 2);
      const uint2 w0_hi = *reinterpret_cast<const uint2*>(ha_sm + gid * 20 + 8 + tg * 2);
      const uint2 w1_lo = *reinterpret_cast<const uint2*>(ha_sm + (gid + 8) * 20 + tg * 2);
      const uint2 w1_hi = *reinterpret_cast<const uint2*>(ha_sm + (gid + 8) * 20 + 8 + tg * 2);
      const float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&w0_lo.x));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&w0_lo.y));
      const float2 f02 = __half22float2(*reinterpret_cast<const __half2*>(&w0_hi.x));
      const float2 f03 = __half22float2(*reinterpret_cast<const __half2*>(&w0_hi.y));
      const float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&w1_lo.x));
      const float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&w1_lo.y));
      const float2 f12 = __half22float2(*reinterpret_cast<const __half2*>(&w1_hi.x));
      const float2 f13 = __half22float2(*reinterpret_cast<const __half2*>(&w1_hi.y));
      const uint32_t ha0 = ptx_pack_e4m3x4(f00.x * inv0, f00.y * inv0, f01.x * inv0, f01.y * inv0);
      const uint32_t ha2 = ptx_pack_e4m3x4(f02.x * inv0, f02.y * inv0, f03.x * inv0, f03.y * inv0);
      const uint32_t ha1 = ptx_pack_e4m3x4(f10.x * inv1, f10.y * inv1, f11.x * inv1, f11.y * inv1);
      const uint32_t ha3 = ptx_pack_e4m3x4(f12.x * inv1, f12.y * inv1, f13.x * inv1, f13.y * inv1);
      if (d_half == 0) {{
        #pragma unroll
        for (int ti = 0; ti < {nt0_2w}; ++ti) {{
          const int d_tile = ti;
          {load_b_wdn}
          float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
          ptx_mma_m16n8k32_e4m3(p0, p1, p2, p3, ha0, ha1, ha2, ha3, bd0, bd1, 0.0f, 0.0f, 0.0f, 0.0f);
          bm[ti][0] = fmaf(p0, sc0, bm[ti][0]); bm[ti][1] = fmaf(p1, sc0, bm[ti][1]);
          bm[ti][2] = fmaf(p2, sc1, bm[ti][2]); bm[ti][3] = fmaf(p3, sc1, bm[ti][3]);
        }}
      }} else {{
        #pragma unroll
        for (int ti = 0; ti < {nt1_2w}; ++ti) {{
          const int d_tile = {nt0_2w} + ti;
          {load_b_wdn}
          float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
          ptx_mma_m16n8k32_e4m3(p0, p1, p2, p3, ha0, ha1, ha2, ha3, bd0, bd1, 0.0f, 0.0f, 0.0f, 0.0f);
          bm[ti][0] = fmaf(p0, sc0, bm[ti][0]); bm[ti][1] = fmaf(p1, sc0, bm[ti][1]);
          bm[ti][2] = fmaf(p2, sc1, bm[ti][2]); bm[ti][3] = fmaf(p3, sc1, bm[ti][3]);
        }}
      }}
{trail_sync_2w}
"""
            else:
                mlp_body_inner_2w = f"""
      const uint32_t* wup_ptr = chunk_base;
      const uint32_t* wdn_ptr = chunk_base + {wup_chunk_u32};
      {"const int j_lo = ch * 16 + d_half * 8;" if is_8bit else ""}
      const int loc_lo = ({local_j_expr}) + d_half * 8;
      const int n_row = d_half * 8;

      float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
      #pragma unroll
      for (int ks = 0; ks < {d_g_k_steps}; ++ks) {{
        const int k0 = ks * 16;
        {load_a_in_ks}
        {load_b_wup}
        ptx_mma_m16n8k16(h0, h1, h2, h3, {a0_expr}, {a1_expr}, {a2_expr}, {a3_expr}, b0, b1, h0, h1, h2, h3);
      }}
      {scale_h0}
      const int r0 = m0 + gid, r1 = m0 + gid + 8;
      const int c0_lo = loc_lo + tg * 2;
      const float* ups0_ch = {ups0_ch_expr};
      if (r0 < {N}) {{
        const float2 u0 = *reinterpret_cast<const float2*>(ups0_ch + r0 * 16 + d_half * 8 + tg * 2);
        h0 += u0.x; h1 += u0.y;
      }}
      if (r1 < {N}) {{
        const float2 u0 = *reinterpret_cast<const float2*>(ups0_ch + r1 * 16 + d_half * 8 + tg * 2);
        h2 += u0.x; h3 += u0.y;
      }}
      const float m0_f = (c0_lo + 0 < {d_g}) ? 1.0f : 0.0f;
      const float m1_f = (c0_lo + 1 < {d_g}) ? 1.0f : 0.0f;
      uint32_t* ha_sm = s_hact_u32 + ({hact_buf_idx} * {warps_m} + mt) * (16 * 12);
      ha_sm[gid * 12 + d_half * 4 + tg]       = ptx_pack_f16x2(ptx_silu(h0) * m0_f, ptx_silu(h1) * m1_f);
      ha_sm[(gid + 8) * 12 + d_half * 4 + tg] = ptx_pack_f16x2(ptx_silu(h2) * m0_f, ptx_silu(h3) * m1_f);
      __syncthreads();
      const uint32_t ha0 = ha_sm[gid * 12 + tg];
      const uint32_t ha1 = ha_sm[(gid + 8) * 12 + tg];
      const uint32_t ha2 = ha_sm[gid * 12 + 4 + tg];
      const uint32_t ha3 = ha_sm[(gid + 8) * 12 + 4 + tg];
      if (d_half == 0) {{
        #pragma unroll
        for (int ti = 0; ti < {nt0_2w}; ++ti) {{
          const int d_tile = ti;
          {load_b_wdn}
          ptx_mma_m16n8k16(bm[ti][0], bm[ti][1], bm[ti][2], bm[ti][3],
                           ha0, ha1, ha2, ha3, bd0, bd1,
                           bm[ti][0], bm[ti][1], bm[ti][2], bm[ti][3]);
        }}
      }} else {{
        #pragma unroll
        for (int ti = 0; ti < {nt1_2w}; ++ti) {{
          const int d_tile = {nt0_2w} + ti;
          {load_b_wdn}
          ptx_mma_m16n8k16(bm[ti][0], bm[ti][1], bm[ti][2], bm[ti][3],
                           ha0, ha1, ha2, ha3, bd0, bd1,
                           bm[ti][0], bm[ti][1], bm[ti][2], bm[ti][3]);
        }}
      }}
{trail_sync_2w}
"""
            if tier in (1, 2):
                loop_2w = f"""    #pragma unroll 1
    for (int ch = {ch_lo_var}; ch < {ch_hi_var}; ++ch) {{
      const uint32_t* chunk_base = s_wmlp + ({ch_local_idx}) * {chunk_u32};
      {mlp_body_inner_2w}
    }}"""
            else:
                loop_2w = f"""    if ({ch_lo_var} < {ch_hi_var}) {{
      uint4* dst4 = reinterpret_cast<uint4*>(s_wmlp);
      const uint4* src4 = reinterpret_cast<const uint4*>(W.W_mlp_chunks + ({ch_lo_var}) * {chunk_u32});
      for (int i = tid; i < {chunk_u4}; i += kBlockThreads) ptx_cp_async_16(dst4 + i, src4 + i);
      ptx_cp_async_commit();
    }}
    #pragma unroll 1
    for (int ch = {ch_lo_var}; ch < {ch_hi_var}; ++ch) {{
      if (ch + 1 < {ch_hi_var}) {{
        uint4* dst4 = reinterpret_cast<uint4*>(s_wmlp + ((({ch_local_idx}) + 1) & 1) * {chunk_u32});
        const uint4* src4 = reinterpret_cast<const uint4*>(W.W_mlp_chunks + (ch + 1) * {chunk_u32});
        for (int i = tid; i < {chunk_u4}; i += kBlockThreads) ptx_cp_async_16(dst4 + i, src4 + i);
        ptx_cp_async_commit();
        ptx_cp_async_wait<1>();
      }} else {{
        ptx_cp_async_wait<0>();
      }}
      __syncthreads();
      const uint32_t* chunk_base = s_wmlp + (({ch_local_idx}) & 1) * {chunk_u32};
      {mlp_body_inner_2w}
    }}"""

            if mlp_uses_coop_bm:
                if r_c > 0:
                    nobias_else_2w = (
                        f""" else {{
      if (d_half == 0) {{
        #pragma unroll
        for (int ti = 0; ti < {nt0_2w}; ++ti) {{ const int d0 = {col_base_var} + ti * 8; {scale_bm_tile_nobias} }}
      }} else {{
        #pragma unroll
        for (int ti = 0; ti < {nt1_2w}; ++ti) {{ const int d0 = {col_base_var} + ({nt0_2w} + ti) * 8; {scale_bm_tile_nobias} }}
      }}
    }}"""
                        if is_8bit
                        else ""
                    )
                    pre_scale_2w = f"""    if ({primary_cta_guard}) {{
      if (d_half == 0) {{
        #pragma unroll
        for (int ti = 0; ti < {nt0_2w}; ++ti) {{ const int d0 = {col_base_var} + ti * 8; {scale_bm_tile} }}
      }} else {{
        #pragma unroll
        for (int ti = 0; ti < {nt1_2w}; ++ti) {{ const int d0 = {col_base_var} + ({nt0_2w} + ti) * 8; {scale_bm_tile} }}
      }}
    }}{nobias_else_2w}"""
                    cross_2w = emit_cross_mixer(
                        is_2w=True,
                        tile_base_0=tile_grp_off,
                        n_tiles_0=nt0_2w,
                        tile_base_1=f"({tile_grp_off} + {nt0_2w})",
                        n_tiles_1=nt1_2w,
                        cta_guard=primary_cta_guard,
                        need_pre_sync=(hact_dbuf == 2),
                    )
                else:
                    pre_scale_2w = ""
                    cross_2w = ""
                epil_2w = f"""{pre_scale_2w}
{cross_2w}
    float* c_bm = coop_bm + size_t(s) * ({N} * kDF32Stride);
    const int r0 = m0 + gid, r1 = m0 + gid + 8;
    if (d_half == 0) {{
      #pragma unroll
      for (int ti = 0; ti < {nt0_2w}; ++ti) {{
        const int d0 = {col_base_var} + ti * 8 + tg * 2;
        if (r0 < {N}) *reinterpret_cast<float2*>(c_bm + r0 * kDF32Stride + d0) = make_float2(bm[ti][0], bm[ti][1]);
        if (r1 < {N}) *reinterpret_cast<float2*>(c_bm + r1 * kDF32Stride + d0) = make_float2(bm[ti][2], bm[ti][3]);
      }}
    }} else {{
      #pragma unroll
      for (int ti = 0; ti < {nt1_2w}; ++ti) {{
        const int d0 = {col_base_var} + ({nt0_2w} + ti) * 8 + tg * 2;
        if (r0 < {N}) *reinterpret_cast<float2*>(c_bm + r0 * kDF32Stride + d0) = make_float2(bm[ti][0], bm[ti][1]);
        if (r1 < {N}) *reinterpret_cast<float2*>(c_bm + r1 * kDF32Stride + d0) = make_float2(bm[ti][2], bm[ti][3]);
      }}
    }}"""
            else:
                grp_arg_2w = "my_grp" if is_g2_s2 else "0"
                cross_2w = emit_cross_mixer(
                    is_2w=True,
                    tile_base_0=tile_grp_off,
                    n_tiles_0=nt0_2w,
                    tile_base_1=f"({tile_grp_off} + {nt0_2w})",
                    n_tiles_1=nt1_2w,
                    need_pre_sync=(hact_dbuf == 2),
                )
                pre_mix_sync_2w = "    __syncthreads();\n" if (fuse_q or r_c > 0) else ""
                epil_2w = f"""    if (d_half == 0) {{
      #pragma unroll
      for (int ti = 0; ti < {nt0_2w}; ++ti) {{
        const int d0 = {col_base_var} + ti * 8;
        {scale_bm_tile}
      }}
    }} else {{
      #pragma unroll
      for (int ti = 0; ti < {nt1_2w}; ++ti) {{
        const int d0 = {col_base_var} + ({nt0_2w} + ti) * 8;
        {scale_bm_tile}
      }}
    }}
{cross_2w}
{pre_mix_sync_2w}    if (d_half == 0) {{
      apply_mix_llg_shfl<{nt0_2w}, 0, {fuse_q_flag}, 0>(bm, s_mid, s_out, s_com_m, s_gam_m, m0, gid, tg, s_qmat, s_mid, write_q, {grp_arg_2w});
    }} else {{
      apply_mix_llg_shfl<{nt1_2w}, {nt0_2w}, {fuse_q_flag}, 0>(bm, s_mid, s_out, s_com_m, s_gam_m, m0, gid, tg, s_qmat, s_mid, write_q, {grp_arg_2w});
    }}"""

            mlp_loop = f"""
    const int mt = wid >> 1;
    const int d_half = wid & 1;
    const int m0 = mt * 16;
    {hoist_a_regs}
    float bm[{max_nt_warp}][4];
    #pragma unroll
    for (int t = 0; t < {max_nt_warp}; ++t) bm[t][0] = bm[t][1] = bm[t][2] = bm[t][3] = 0.0f;
{loop_2w}
{epil_2w}
{split_reduce_tail}
"""

    # Macro V-Cycle lambda (100% head-independent + exact centered palindromic pooling for prime boards like Hex 11x11!)
    if w["has_macro"]:
        if is_split:
            mac_pool_hdr = f"    for (int idx = tid; idx < {Nm} * n_h_s; idx += kBlockThreads) {{\n      const int m = idx / n_h_s, h = h_start + (idx % n_h_s);"
            mac_attn_hdr = f"      for (int idx = tid; idx < {Nm} * n_h_s; idx += kBlockThreads) {{\n        const int i = idx / n_h_s, h = h_start + (idx % n_h_s);"
            mac_prol_hdr = f"    for (int idx = tid; idx < {N} * n_h_s; idx += kBlockThreads) {{\n      const int sq = idx / n_h_s, h = h_start + (idx % n_h_s);"
        else:
            mac_pool_hdr = f"    for (int idx = tid; idx < {Nm * H}; idx += kBlockThreads) {{\n      const int m = idx / {H}, h = idx % {H};"
            mac_attn_hdr = f"      for (int idx = tid; idx < {Nm * H}; idx += kBlockThreads) {{\n        const int i = idx / {H}, h = idx % {H};"
            mac_prol_hdr = f"    for (int idx = tid; idx < {N * H}; idx += kBlockThreads) {{\n      const int sq = idx / {H}, h = idx % {H};"

        if pool_centered:
            mac_pool_body = f"""      const int mr = m / {Cm}, mc = m % {Cm};
      const int r_lo = (2 * mr * {R} + {Rm - 1}) / {2 * Rm};
      const int r_hi = (2 * (mr + 1) * {R} + {Rm - 1}) / {2 * Rm};
      const int c_lo = (2 * mc * {C} + {Cm - 1}) / {2 * Cm};
      const int c_hi = (2 * (mc + 1) * {C} + {Cm - 1}) / {2 * Cm};
      const int h3 = head_off(h);
      float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
      for (int rr = r_lo; rr < r_hi; ++rr) {{
        for (int cc = c_lo; cc < c_hi; ++cc) {{
          const float* sp = s_in + (rr * {C} + cc) * kDF32Stride + h3;
          u0 += sp[0]; u1 += sp[1]; u2 += sp[2];
        }}
      }}"""
            mac_prol_m = f"const int m = (((2 * (sq / {C}) + 1) * {Rm}) / {2 * R}) * {Cm} + (((2 * (sq % {C}) + 1) * {Cm}) / {2 * C});"
        else:
            pr_p, pc_p = R // Rm, C // Cm
            mac_pool_body = f"""      const int mr = m / {Cm}, mc = m % {Cm};
      const int h3 = head_off(h);
      float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
      #pragma unroll
      for (int dr = 0; dr < {pr_p}; ++dr) {{
        #pragma unroll
        for (int dc = 0; dc < {pc_p}; ++dc) {{
          const float* sp = s_in + ((mr * {pr_p} + dr) * {C} + (mc * {pc_p} + dc)) * kDF32Stride + h3;
          u0 += sp[0]; u1 += sp[1]; u2 += sp[2];
        }}
      }}"""
            mac_prol_m = f"const int m = ((sq / {C}) / {pr_p}) * {Cm} + ((sq % {C}) / {pc_p});"

        macro_code = f"""
  auto run_macro_pulse = [&](const float* s_in, float* s_out, int n_mac_steps) {{
    float* m0_buf = s_out;
    float* m1_buf = reinterpret_cast<float*>(smem_raw + {p2['off_mac_m1']});
{mac_pool_hdr}
{mac_pool_body}
      const float inv = rsqrtf(u0 * u0 + u1 * u1 + u2 * u2 + 1e-8f);
      float* dst = m0_buf + m * {D} + h * 3;
      dst[0] = u0 * inv; dst[1] = u1 * inv; dst[2] = u2 * inv;
    }}
    __syncthreads();
    const float* m_cur = m0_buf;
    float* m_nxt = m1_buf;
    for (int ms = 0; ms < n_mac_steps; ++ms) {{
{mac_attn_hdr}
        const int ri = i / {Cm}, ci = i % {Cm};
        const float* si = m_cur + i * {D} + h * 3;
        const float si0 = si[0], si1 = si[1], si2 = si[2];
        const float* qm = W.mac_Q_log2 + h * 9;
        const float* vm = W.mac_V_mat + h * 9;
        const float* er = W.mac_E_rel_log2 + h * {g['macro_rel_bins']};
        const float q0 = fmaf(qm[0], si0, fmaf(qm[1], si1, qm[2] * si2));
        const float q1 = fmaf(qm[3], si0, fmaf(qm[4], si1, qm[5] * si2));
        const float q2 = fmaf(qm[6], si0, fmaf(qm[7], si1, qm[8] * si2));
        float sc[{Nm}];
        float mx = -1e30f;
        #pragma unroll
        for (int j = 0; j < {Nm}; ++j) {{
          const int rj = j / {Cm}, cj = j % {Cm};
          const int dr = ri - rj;
          const float* sj = m_cur + j * {D} + h * 3;
          const int rb = {mac_rel_expr};
          const float s = fmaf(q0, sj[0], fmaf(q1, sj[1], fmaf(q2, sj[2], er[rb])));
          sc[j] = s;
          mx = fmaxf(mx, s);
        }}
        float z = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < {Nm}; ++j) {{
          const float* sj = m_cur + j * {D} + h * 3;
          const float wv = ptx_ex2(sc[j] - mx);
          z += wv;
          u0 = fmaf(wv, sj[0], u0);
          u1 = fmaf(wv, sj[1], u1);
          u2 = fmaf(wv, sj[2], u2);
        }}
        const float inv_z = ptx_rcp(z);
        const float ux = u0 * inv_z, uy = u1 * inv_z, uz = u2 * inv_z;
        const float bx = fmaf(vm[0], ux, fmaf(vm[1], uy, vm[2] * uz));
        const float by = fmaf(vm[3], ux, fmaf(vm[4], uy, vm[5] * uz));
        const float bz = fmaf(vm[6], ux, fmaf(vm[7], uy, vm[8] * uz));
        float o0, o1, o2;
        d_s2_llg_exact<0>(si0, si1, si2, bx, by, bz, W.mac_c_om[h], W.mac_gam[h], o0, o1, o2);
        float* op = m_nxt + i * {D} + h * 3;
        op[0] = o0; op[1] = o1; op[2] = o2;
      }}
      __syncthreads();
      if (ms + 1 < n_mac_steps) {{
        const float* tmp = m_cur;
        m_cur = m_nxt;
        m_nxt = const_cast<float*>(tmp);
      }}
    }}
    const float* m_fin = m_nxt;
    if (m_fin != m1_buf) {{
      for (int idx = tid; idx < {Nm * D}; idx += kBlockThreads) m1_buf[idx] = m_fin[idx];
      __syncthreads();
    }}
{mac_prol_hdr}
      {mac_prol_m}
      const int h3 = head_off(h);
      const float* si = s_in + sq * kDF32Stride + h3;
      const float* bm = m1_buf + m * {D} + h * 3;
      float o0, o1, o2;
      d_s2_llg_exact<0>(si[0], si[1], si[2], bm[0], bm[1], bm[2],
                        W.mac_c_om_prol[h], W.mac_gam_prol[h], o0, o1, o2);
      float* op = s_out + sq * kDF32Stride + h3;
      op[0] = o0; op[1] = o1; op[2] = o2;
    }}
    zero_state_gaps(s_out, tid);
    __syncthreads();
  }};
"""
    else:
        macro_code = ""

    # Schedule (single-copy compact loop + Fusion #3 precomp-Q threading!)
    if w["use_vcycle"]:
        k_mid = K // 2
        schedule_code = f"""
  float* cur_s = s_S0;
  float* tmp_s = s_S1;
  #pragma unroll 1
  for (int stage = 0; stage < 2; ++stage) {{
    const int k_iters = (stage == 0) ? {k_mid} : {K - k_mid};
    #pragma unroll 1
    for (int k = 0; k < k_iters; ++k) {{
      run_fine_attn(cur_s, tmp_s, (k > 0));
      run_fine_mlp(tmp_s, cur_s, (k + 1 < k_iters));
    }}
    run_macro_pulse(cur_s, tmp_s, 1);
    float* sw = cur_s; cur_s = tmp_s; tmp_s = sw;
  }}
  const float* s_Sfin = cur_s;
"""
    else:
        if w["has_macro"] and Km > 0:
            schedule_code = f"""
  #pragma unroll 1
  for (int k = 0; k < {K}; ++k) {{
    run_fine_attn(s_S0, s_S1, (k > 0));
    run_fine_mlp(s_S1, s_S0, (k + 1 < {K}));
  }}
  run_macro_pulse(s_S0, s_S1, {Km});
  const float* s_Sfin = s_S1;
"""
        else:
            schedule_code = f"""
  #pragma unroll 1
  for (int k = 0; k < {K}; ++k) {{
    run_fine_attn(s_S0, s_S1, (k > 0));
    run_fine_mlp(s_S1, s_S0, (k + 1 < {K}));
  }}
  const float* s_Sfin = s_S0;
"""

    if is_split:
        schedule_code += f"""
  // Gather final split-H spinors into coop_S -> 1 final barrier -> CTA s==0 runs Readout!
  for (int idx = tid; idx < {N} * n_h_s; idx += kBlockThreads) {{
    const int sq = idx / n_h_s;
    const int h  = h_start + (idx % n_h_s);
    const int h3 = head_off(h);
    const float* sp = s_Sfin + sq * kDF32Stride + h3;
    float* dp = coop_S + sq * kDF32Stride + h3;
    dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
  }}
  coop_barrier();
  if (s != 0) return;
  {{
    float4* dst4 = reinterpret_cast<float4*>(s_S0);
    const float4* src4 = reinterpret_cast<const float4*>(coop_S);
    constexpr int kVec4 = ({N} * kDF32Stride) / 4;
    for (int i = tid; i < kVec4; i += kBlockThreads) dst4[i] = src4[i];
  }}
  __syncthreads();
  s_Sfin = s_S0;
"""

    # Readout code (Fusion #4 Factorized FP16 Chess vs Dense Bilinear vs PerSite; uses d_to_state(d)!)
    if g["policy_mode"] == 2 and chess_fact:
        pr = g["pol_rank"]
        policy_code = f"""
  // Fusion #4: Factorized FP16 Bilinear Readout [qf(N, r) pre-scaled, kt(N, r), bf(N), bt(N)] (4,352 B/bd!)
  if (out_logits) {{
    constexpr int kFStride = {N * (2 * pr + 2)};
    __half* fac_b  = reinterpret_cast<__half*>(out_logits) + size_t(b) * kFStride;
    __half* qf_out = fac_b;
    __half* kt_out = fac_b + {N * pr};
    __half* bf_out = fac_b + {2 * N * pr};
    __half* bt_out = fac_b + {2 * N * pr + N};
    for (int idx = tid; idx < {N * pr}; idx += kBlockThreads) {{
      const int sq = idx / {pr}, r = idx % {pr};
      const float* sp = s_Sfin + sq * kDF32Stride;
      const float* wf = W.W_from_sc + r * {D};
      const float* wt = W.W_to + r * {D};
      float qv = 0.0f, kv = 0.0f;
      for (int d = 0; d < {D}; ++d) {{
        const float sv = sp[d_to_state(d)];
        qv = fmaf(sv, wf[d], qv);
        kv = fmaf(sv, wt[d], kv);
      }}
      qf_out[idx] = __float2half(qv);
      kt_out[idx] = __float2half(kv);
    }}
    for (int sq = tid; sq < {N}; sq += kBlockThreads) {{
      const float* sp = s_Sfin + sq * kDF32Stride;
      float bf_v = 0.0f, bt_v = 0.0f;
      for (int d = 0; d < {D}; ++d) {{
        const float sv = sp[d_to_state(d)];
        bf_v = fmaf(sv, W.W_bf[d], bf_v);
        bt_v = fmaf(sv, W.W_bt[d], bt_v);
      }}
      bf_out[sq] = __float2half(bf_v);
      bt_out[sq] = __float2half(bt_v);
    }}
  }}
"""
    elif g["policy_mode"] == 2:
        pr = g["pol_rank"]
        pr_pad = ceil_mult(pr, 16)
        pr_h_stride = pr_pad + 8
        pr_h_stride_u32 = pr_h_stride // 2
        policy_code = f"""
  // Dense Bilinear Chess Policy Readout (4096 logits via Tensor-Core m16n8k16!)
  if (out_logits) {{
    __half* s_qf_h = reinterpret_cast<__half*>(smem_raw + {p3['off_aux1']});
    __half* s_kt_h = reinterpret_cast<__half*>(smem_raw + {p3['off_aux2']});
    float*  s_bf   = reinterpret_cast<float*>(smem_raw + {p3['off_aux3']});
    float*  s_bt   = reinterpret_cast<float*>(smem_raw + {p3['off_aux4']});
    for (int idx = tid; idx < {N * pr_pad}; idx += kBlockThreads) {{
      const int sq = idx / {pr_pad}, r = idx % {pr_pad};
      if (r >= {pr}) {{
        s_qf_h[sq * {pr_h_stride} + r] = __float2half(0.0f);
        s_kt_h[sq * {pr_h_stride} + r] = __float2half(0.0f);
      }} else {{
        const float* sp = s_Sfin + sq * kDF32Stride;
        const float* wf = W.W_from_sc + r * {D};
        const float* wt = W.W_to + r * {D};
        float qv = 0.0f, kv = 0.0f;
        for (int d = 0; d < {D}; ++d) {{
          const float sv = sp[d_to_state(d)];
          qv = fmaf(sv, wf[d], qv);
          kv = fmaf(sv, wt[d], kv);
        }}
        s_qf_h[sq * {pr_h_stride} + r] = __float2half(qv);
        s_kt_h[sq * {pr_h_stride} + r] = __float2half(kv);
      }}
    }}
    for (int sq = tid; sq < {N}; sq += kBlockThreads) {{
      const float* sp = s_Sfin + sq * kDF32Stride;
      float bf_v = 0.0f, bt_v = 0.0f;
      for (int d = 0; d < {D}; ++d) {{
        const float sv = sp[d_to_state(d)];
        bf_v = fmaf(sv, W.W_bf[d], bf_v);
        bt_v = fmaf(sv, W.W_bt[d], bt_v);
      }}
      s_bf[sq] = bf_v;
      s_bt[sq] = bt_v;
    }}
    __syncthreads();
    const uint32_t* qf_u32 = reinterpret_cast<const uint32_t*>(s_qf_h);
    const uint32_t* kt_u32 = reinterpret_cast<const uint32_t*>(s_kt_h);
    float* lg_b = out_logits + size_t(b) * {N * N};
    constexpr int kMFr = {(N + 15) // 16};
    constexpr int kNTo = {(N + 7) // 8};
    for (int tile = wid; tile < kMFr * kNTo; tile += kNumWarps) {{
      const int fr0 = (tile / kNTo) * 16;
      const int to0 = (tile % kNTo) * 8;
      float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
      #pragma unroll
      for (int k0 = 0; k0 < {pr_pad}; k0 += 16) {{
        const uint32_t a0 = qf_u32[(fr0 + gid)     * {pr_h_stride_u32} + (k0 >> 1) + tg];
        const uint32_t a1 = qf_u32[(fr0 + gid + 8) * {pr_h_stride_u32} + (k0 >> 1) + tg];
        const uint32_t a2 = qf_u32[(fr0 + gid)     * {pr_h_stride_u32} + (k0 >> 1) + tg + 4];
        const uint32_t a3 = qf_u32[(fr0 + gid + 8) * {pr_h_stride_u32} + (k0 >> 1) + tg + 4];
        const uint32_t b0 = kt_u32[(to0 + gid)     * {pr_h_stride_u32} + (k0 >> 1) + tg];
        const uint32_t b1 = kt_u32[(to0 + gid)     * {pr_h_stride_u32} + (k0 >> 1) + tg + 4];
        ptx_mma_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
      }}
      const float bf0 = s_bf[fr0 + gid], bf1 = s_bf[fr0 + gid + 8];
      const float bt0 = s_bt[to0 + tg * 2 + 0], bt1 = s_bt[to0 + tg * 2 + 1];
      *reinterpret_cast<float2*>(lg_b + (fr0 + gid)     * {N} + to0 + tg * 2) = make_float2(c0 + bf0 + bt0, c1 + bf0 + bt1);
      *reinterpret_cast<float2*>(lg_b + (fr0 + gid + 8) * {N} + to0 + tg * 2) = make_float2(c2 + bf1 + bt0, c3 + bf1 + bt1);
    }}
  }}
"""
    else:
        pr = g["pol_rank"]
        has_pass = 1 if g["policy_mode"] == 1 else 0
        pass_block = ""
        if has_pass:
            pass_block = f"""
    if (tid == 0) {{
      float lp = W.b_pass[0];
      for (int c = 0; c < {C_in}; ++c) lp = fmaf(W.W_pass_gap[c], s_gap[c], lp);
      for (int d = 0; d < {D}; ++d) lp = fmaf(W.W_pass[d], s_gmean[d], lp);
      lg_b[{N}] = lp;
    }}
"""
        policy_code = f"""
  if (out_logits) {{
    float* s_ctx  = reinterpret_cast<float*>(smem_raw + {p3['off_aux1']});
    float* s_weff = reinterpret_cast<float*>(smem_raw + {p3['off_aux2']});
    if (tid < {pr}) {{
      float cv = 0.0f;
      const float* vg = W.V_gap + tid * {C_in};
      const float* vp = W.V_pol + tid * {D};
      for (int c = 0; c < {C_in}; ++c) cv = fmaf(vg[c], s_gap[c], cv);
      for (int d = 0; d < {D}; ++d) cv = fmaf(vp[d], s_gmean[d], cv);
      s_ctx[tid] = cv;
    }}
    __syncthreads();
    for (int d = tid; d < {D}; d += kBlockThreads) {{
      float we = W.W_pol[d];
      #pragma unroll
      for (int r = 0; r < {pr}; ++r) we = fmaf(s_ctx[r], W.U_pol[r * {D} + d], we);
      s_weff[d] = we;
    }}
    __syncthreads();
    float* lg_b = out_logits + size_t(b) * {g['n_actions']};
    for (int sq = tid; sq < {N}; sq += kBlockThreads) {{
      const float* sp = s_Sfin + sq * kDF32Stride;
      float lv = W.b_pol[0];
      for (int d = 0; d < {D}; ++d) lv = fmaf(s_weff[d], sp[d_to_state(d)], lv);
      lg_b[sq] = lv;
    }}
    {pass_block}
  }}
"""

    # Value / Margin (or Wave 2 Categorical WDL Opt 3A / Opt 3B)
    feat_dim = 2 * D + C_in
    if val_head_mode == 1:
        val_code = f"""
  if (tid == 0 && (out_val || out_mar)) {{
    float z[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {{
      const float* wk = W.W_wdl + k * {feat_dim};
      float acc = W.b_wdl[k];
      for (int d = 0; d < {D}; ++d) acc = fmaf(wk[d], s_gmean[d], fmaf(wk[{D} + d], s_gstd[d], acc));
      for (int c = 0; c < {C_in}; ++c) acc = fmaf(wk[{2 * D} + c], s_gap[c], acc);
      z[k] = acc;
    }}
    const float mx = fmaxf(z[0], fmaxf(z[1], z[2]));
    const float e0 = expf(z[0] - mx), e1 = expf(z[1] - mx), e2 = expf(z[2] - mx);
    const float inv = 1.0f / (e0 + e1 + e2);
    if (out_val) out_val[b] = (e0 - e2) * inv;
    if (out_mar) out_mar[b] = e1 * inv;
  }}
"""
    elif val_head_mode == 2:
        val_code = f"""
  if (out_val || out_mar) {{
    float* s_vh = reinterpret_cast<float*>(smem_raw + {p3['off_vh']});
    for (int j = tid; j < {val_hid}; j += kBlockThreads) {{
      const float* wj = W.W_vh + j * {feat_dim};
      float acc = W.b_vh[j];
      for (int d = 0; d < {D}; ++d) acc = fmaf(wj[d], s_gmean[d], fmaf(wj[{D} + d], s_gstd[d], acc));
      for (int c = 0; c < {C_in}; ++c) acc = fmaf(wj[{2 * D} + c], s_gap[c], acc);
      s_vh[j] = acc / (1.0f + expf(-acc));
    }}
    __syncthreads();
    if (tid == 0) {{
      float z[3];
      #pragma unroll
      for (int k = 0; k < 3; ++k) {{
        const float* wk = W.W_wdl + k * {val_hid};
        float acc = W.b_wdl[k];
        #pragma unroll
        for (int j = 0; j < {val_hid}; ++j) acc = fmaf(wk[j], s_vh[j], acc);
        z[k] = acc;
      }}
      const float mx = fmaxf(z[0], fmaxf(z[1], z[2]));
      const float e0 = expf(z[0] - mx), e1 = expf(z[1] - mx), e2 = expf(z[2] - mx);
      const float inv = 1.0f / (e0 + e1 + e2);
      if (out_val) out_val[b] = (e0 - e2) * inv;
      if (out_mar) out_mar[b] = e1 * inv;
    }}
  }}
"""
    else:
        val_code = f"""
  if (tid == 0) {{
    if (out_val) {{
      float vr = W.b_val[0];
      for (int d = 0; d < {D}; ++d) vr = fmaf(W.W_val[d], s_gmean[d], fmaf(W.W_val[{D} + d], s_gstd[d], vr));
      for (int c = 0; c < {C_in}; ++c) vr = fmaf(W.W_val[{2 * D} + c], s_gap[c], vr);
      out_val[b] = tanhf(vr);
    }}
    if (out_mar) {{
      float mr = W.b_mar[0];
      for (int d = 0; d < {D}; ++d) mr = fmaf(W.W_mar[d], s_gmean[d], fmaf(W.W_mar[{D} + d], s_gstd[d], mr));
      for (int c = 0; c < {C_in}; ++c) mr = fmaf(W.W_mar[{2 * D} + c], s_gap[c], mr);
      out_mar[b] = tanhf(mr);
    }}
  }}
"""

    # Promo Head (Global mode=0 OR Site-Conditioned From+To mode=1!)
    if g["n_promo"] > 0 and promo_mode == 1:
        n_pr = g["n_promo"]
        promo_code = f"""
  if (out_promo) {{
    float* s_pg = reinterpret_cast<float*>(smem_raw + {p3['off_pg']});
    if (tid < {n_pr}) {{
      const float* wp = W.W_promo + tid * {feat_dim};
      float pr = W.b_promo[tid];
      for (int d = 0; d < {D}; ++d) pr = fmaf(wp[d], s_gmean[d], fmaf(wp[{D} + d], s_gstd[d], pr));
      for (int c = 0; c < {C_in}; ++c) pr = fmaf(wp[{2 * D} + c], s_gap[c], pr);
      s_pg[tid] = pr;
    }}
    __syncthreads();
    float* pb = out_promo + size_t(b) * {2 * N * n_pr};
    for (int idx = tid; idx < {N * n_pr}; idx += kBlockThreads) {{
      const int sq = idx / {n_pr}, p = idx % {n_pr};
      const float* sp = s_Sfin + sq * kDF32Stride;
      const float* wf = W.W_promo_from + p * {D};
      const float* wt = W.W_promo_to   + p * {D};
      float pf = 0.0f, pt = s_pg[p];
      for (int d = 0; d < {D}; ++d) {{
        const float sv = sp[d_to_state(d)];
        pf = fmaf(wf[d], sv, pf);
        pt = fmaf(wt[d], sv, pt);
      }}
      pb[idx] = pf;
      pb[{N * n_pr} + idx] = pt;
    }}
  }}
"""
    elif g["n_promo"] > 0:
        promo_code = f"""
  if (out_promo && tid < {g['n_promo']}) {{
    const float* wp = W.W_promo + tid * {feat_dim};
    float pr = W.b_promo[tid];
    for (int d = 0; d < {D}; ++d) pr = fmaf(wp[d], s_gmean[d], fmaf(wp[{D} + d], s_gstd[d], pr));
    for (int c = 0; c < {C_in}; ++c) pr = fmaf(wp[{2 * D} + c], s_gap[c], pr);
    out_promo[size_t(b) * {g['n_promo']} + tid] = pr;
  }}
"""
    else:
        promo_code = "  (void)out_promo;\n"

    # =========================================================================
    # Phase 1: Precompute up_s0 (tether_mode=0 or 1 + optional r0) AND cross_s0 (r_c > 0)!
    # Always stages Phase 1 weights cleanly into s_wmlp (free until after Phase 1)!
    # =========================================================================
    p1_src_buf = "s_S1" if tether_mode == 1 else "s_S0"
    p1_fp8tc_scale_mult = " * 4.0f" if (is_fp8tc and tether_mode == 1) else ""
    p1_a_loader = (
        "load_s_a_tile_fp8tc_s32"
        if (is_fp8tc and tether_mode == 1)
        else ("load_s_a_tile_fp8tc" if is_fp8tc else "load_s_a_tile")
    )
    if is_8bit:
        p1_scale_arr = "W.s_up_s0" if (tether_mode == 0 and G > 1) else "s_sup"
        p1_scale = (
            f"const float su0 = {p1_scale_arr}[j0 + tg * 2 + 0]{p1_fp8tc_scale_mult}, "
            f"su1 = {p1_scale_arr}[j0 + tg * 2 + 1]{p1_fp8tc_scale_mult}; "
            f"c0 *= su0; c1 *= su1; c2 *= su0; c3 *= su1;"
        )
        p1_c_scale = (
            f"const float su0 = s_svc[j0 + tg * 2 + 0]{p1_fp8tc_scale_mult}, "
            f"su1 = s_svc[j0 + tg * 2 + 1]{p1_fp8tc_scale_mult}; "
            f"c0 *= su0; c1 *= su1; c2 *= su0; c3 *= su1;"
        )
    else:
        p1_scale = ""
        p1_c_scale = ""

    t0_precomp = ""
    if tether_mode == 1:
        t0_precomp = f"""
    // Factored Reality Tether: T_0[sq, h] = A_teth[h] * S_0[sq, h] -> s_S1
    for (int idx = tid; idx < {N * H}; idx += kBlockThreads) {{
      const int sq = idx / {H}, h = idx % {H};
      const int h3 = head_off(h);
      const float* ah = W.A_teth + h * 9;
      const float* sh = s_S0 + sq * kDF32Stride + h3;
      float* th = s_S1 + sq * kDF32Stride + h3;
      const float s0v = sh[0], s1v = sh[1], s2v = sh[2];
      th[0] = fmaf(ah[0], s0v, fmaf(ah[1], s1v, ah[2] * s2v));
      th[1] = fmaf(ah[3], s0v, fmaf(ah[4], s1v, ah[5] * s2v));
      th[2] = fmaf(ah[6], s0v, fmaf(ah[7], s1v, ah[8] * s2v));
    }}
    zero_state_gaps(s_S1, tid);"""
        if tether_rank > 0:
            t0_precomp += f"""
    float* s_tmp_r0 = reinterpret_cast<float*>(smem_raw + {p2['off_tmp_r0']});
    for (int idx = tid; idx < {N * tether_rank}; idx += kBlockThreads) {{
      const int sq = idx / {tether_rank}, r = idx % {tether_rank};
      const float* sp = s_S0 + sq * kDF32Stride;
      const float* vr = W.V_s0 + r * {D};
      float acc = 0.0f;
      for (int d = 0; d < {D}; ++d) acc = fmaf(sp[d_to_state(d)], vr[d], acc);
      s_tmp_r0[idx] = acc;
    }}"""
        t0_precomp += "\n    __syncthreads();"

    r0_add_code = ""
    if tether_mode == 1 and tether_rank > 0:
        r0_add_code = f"""
            const int loc_j = (ch % {n_chunks_g}) * {ch_dh} + n_row + tg * 2;
            const int j_act = grp * {d_g} + loc_j;
            if (loc_j + 0 < {d_g}) {{
              const float* u0 = W.U_s0 + (j_act + 0) * {tether_rank};
              for (int r = 0; r < {tether_rank}; ++r) {{
                if (r0 < {N}) c0 = fmaf(s_tmp_r0[r0 * {tether_rank} + r], u0[r], c0);
                if (r1 < {N}) c2 = fmaf(s_tmp_r0[r1 * {tether_rank} + r], u0[r], c2);
              }}
            }}
            if (loc_j + 1 < {d_g}) {{
              const float* u1 = W.U_s0 + (j_act + 1) * {tether_rank};
              for (int r = 0; r < {tether_rank}; ++r) {{
                if (r0 < {N}) c1 = fmaf(s_tmp_r0[r0 * {tether_rank} + r], u1[r], c1);
                if (r1 < {N}) c3 = fmaf(s_tmp_r0[r1 * {tether_rank} + r], u1[r], c3);
              }}
            }}"""

    p1_src_w_expr = (
        f"W.W_mlp_chunks + ch * {chunk_u32}"
        if tether_mode == 1
        else f"W.W_up_s0 + ch * {wup_chunk_u32}"
    )
    p1_n_sub = 4 if is_fp8tc else 2
    p1_mma_call = (
        "ptx_mma_m16n8k32_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);"
        if is_fp8tc
        else "ptx_mma_m16n8k16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);"
    )
    p1_grp_decl = (
        f"const int grp = ch / {n_chunks_g};"
        if G == 2
        else ("constexpr int grp = 0;" if (tether_mode == 1 and tether_rank > 0) else "")
    )
    p1_col_base = f"grp * {D_g_pad_eff}" if G == 2 else "0"

    p1_cross_code = ""
    if r_c > 0:
        cross_p1_guard = "if (s == 0) " if (is_split and tier != 1) else ""
        cross_p1_sync = "\n  coop_barrier();" if (is_split and tier != 1) else ""
        p1_cross_code = f"""
    // Phase 1B: Precompute cross_s0[n_cross_chunks, N, {ch_dh}] = {p1_src_buf} @ V_c^T + b_c!
    {cross_p1_guard}{{
      #pragma unroll 1
      for (int cc = 0; cc < {n_cross_chunks}; ++cc) {{
        const uint32_t* src_vc = W.W_cross_chunks + cc * {cross_chunk_u32};
        for (int i = tid; i < {cross_v_u32}; i += kBlockThreads) s_wmlp[i] = src_vc[i];
        __syncthreads();
        const uint32_t* vc_ptr = s_wmlp;
        float* cs0_ch = cross_s0_buf + size_t(cc) * {N * ch_dh};
        for (int mt = wid; mt < {lay['M_tiles']}; mt += kNumWarps) {{
          const int m0 = mt * 16;
          const int r0 = m0 + gid, r1 = m0 + gid + 8;
          #pragma unroll
          for (int sub = 0; sub < {p1_n_sub}; ++sub) {{
            const int n_row = sub * 8;
            const int j0 = cc * {ch_dh} + n_row;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < {D_cross_k}; k0 += {k_step}) {{
              uint32_t a0, a1, a2, a3;
              {p1_a_loader}({p1_src_buf}, m0, gid, tg, k0, a0, a1, a2, a3);
              {load_b_vc}
              {p1_mma_call}
            }}
            {p1_c_scale}
            const float b0_v = W.b_c[j0 + tg * 2 + 0], b1_v = W.b_c[j0 + tg * 2 + 1];
            c0 += b0_v; c1 += b1_v; c2 += b0_v; c3 += b1_v;
            if (r0 < {N}) *reinterpret_cast<float2*>(cs0_ch + r0 * {ch_dh} + n_row + tg * 2) = make_float2(c0, c1);
            if (r1 < {N}) *reinterpret_cast<float2*>(cs0_ch + r1 * {ch_dh} + n_row + tg * 2) = make_float2(c2, c3);
          }}
        }}
        __syncthreads();
      }}
    }}{cross_p1_sync}"""

    phase1_code = f"""
  // Phase 1: Precompute chunk-major up_s0 (tether_mode={tether_mode}, G={G}, r0={tether_rank}, r_c={r_c})!
  {{{t0_precomp}
    #pragma unroll 1
    for (int ch = {ch_lo_var}; ch < {ch_hi_var}; ++ch) {{
      {p1_grp_decl}
      const int col_base = {p1_col_base};
      const uint32_t* src_w = {p1_src_w_expr};
      for (int i = tid; i < {wup_chunk_u32}; i += kBlockThreads) s_wmlp[i] = src_w[i];
      __syncthreads();
      const uint32_t* wup_ptr = s_wmlp;
      float* ups0_ch = {ups0_ch_expr};
      for (int mt = wid; mt < {lay['M_tiles']}; mt += kNumWarps) {{
        const int m0 = mt * 16;
        const int r0 = m0 + gid, r1 = m0 + gid + 8;
        #pragma unroll
        for (int sub = 0; sub < {p1_n_sub}; ++sub) {{
          const int n_row = sub * 8;
          const int j0 = ch * {ch_dh} + n_row;
          float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
          #pragma unroll
          for (int k0 = 0; k0 < {D_g_pad_m}; k0 += {k_step}) {{
            uint32_t a0, a1, a2, a3;
            {p1_a_loader}({p1_src_buf}, m0, gid, tg, col_base + k0, a0, a1, a2, a3);
            {load_b_wup}
            {p1_mma_call}
          }}
          {p1_scale}
          const float b0_v = W.b_up[j0 + tg * 2 + 0], b1_v = W.b_up[j0 + tg * 2 + 1];
          c0 += b0_v; c1 += b1_v; c2 += b0_v; c3 += b1_v;{r0_add_code}
          if (r0 < {N}) *reinterpret_cast<float2*>(ups0_ch + r0 * {ch_dh} + n_row + tg * 2) = make_float2(c0, c1);
          if (r1 < {N}) *reinterpret_cast<float2*>(ups0_ch + r1 * {ch_dh} + n_row + tg * 2) = make_float2(c2, c3);
        }}
      }}
      __syncthreads();
    }}{p1_cross_code}
  }}
  zero_state_gaps(s_S1, tid);
"""

    if tier in (1, 2):
        if is_split:
            load_persistent_w = f"""
  // Split-CTA Tier {tier}: Load ONLY this CTA's owned slice of W_mlp_chunks into SMEM!
  {{
    const int local_u4 = (ch_end - ch_start) * {chunk_u4};
    uint4* dst4 = reinterpret_cast<uint4*>(s_wmlp);
    const uint4* src4 = reinterpret_cast<const uint4*>(W.W_mlp_chunks + ch_start * {chunk_u32});
    for (int i = tid; i < local_u4; i += kBlockThreads) dst4[i] = src4[i];
  }}
"""
        else:
            total_w_u4 = (n_chunks * chunk_u32) // 4
            load_persistent_w = f"""
  // Tier {tier}: Load ALL W_up_cur + W_dn chunks ONCE per block into SMEM (0 global reads in K-loop!)
  {{
    uint4* dst4 = reinterpret_cast<uint4*>(s_wmlp);
    const uint4* src4 = reinterpret_cast<const uint4*>(W.W_mlp_chunks);
    for (int i = tid; i < {total_w_u4}; i += kBlockThreads) dst4[i] = src4[i];
  }}
"""
        if r_c > 0:
            total_wc_u4 = (n_cross_chunks * cross_chunk_u32) // 4
            load_persistent_w += f"""  {{
    uint4* dst4 = reinterpret_cast<uint4*>(s_wcross);
    const uint4* src4 = reinterpret_cast<const uint4*>(W.W_cross_chunks);
    for (int i = tid; i < {total_wc_u4}; i += kBlockThreads) dst4[i] = src4[i];
  }}
"""
    else:
        load_persistent_w = "  // Tier 3: W_mlp_chunks streamed via cp.async double-buffering from 72 MiB L2.\n"

    wcross_setup = (
        f"  uint32_t* s_wcross = reinterpret_cast<uint32_t*>(smem_raw + {p2['off_wcross']});"
        if (r_c > 0 and tier in (1, 2))
        else ""
    )

    int8_scale_setup = ""
    if is_8bit:
        int8_scale_setup = f"""
  float* s_sup = reinterpret_cast<float*>(smem_raw + {p2['off_sup']});
  float* s_sdn = reinterpret_cast<float*>(smem_raw + {p2['off_sdn']});
  for (int i = tid; i < {DH_pad_m}; i += kBlockThreads) s_sup[i] = W.s_up[i];
  for (int i = tid; i < {D_pad};    i += kBlockThreads) s_sdn[i] = W.s_dn[i];"""
        if r_c > 0:
            int8_scale_setup += f"""
  float* s_svc = reinterpret_cast<float*>(smem_raw + {p2['off_svc']});
  float* s_suc = reinterpret_cast<float*>(smem_raw + {p2['off_suc']});
  for (int i = tid; i < {RC_pad_m}; i += kBlockThreads) s_svc[i] = W.s_vc[i];
  for (int i = tid; i < {D_pad};    i += kBlockThreads) s_suc[i] = W.s_uc[i];"""

    hact_setup = ""
    if p2["need_hact"]:
        hact_setup = f"  uint32_t* s_hact_u32 = reinterpret_cast<uint32_t*>(smem_raw + {p2['off_hact']});"
        if is_fp8tc:
            hact_setup += f"\n  float* s_hact_max = reinterpret_cast<float*>(smem_raw + {p2['off_hact_max']});"

    synth_code = emit_synth_tower_code(ir, lay)
    if lay["req_min_blocks"] in ("1", "2"):
        min_blocks_sm = int(lay["req_min_blocks"])
    else:
        min_blocks_sm = 1 if smem_total > 49152 else 2

    if is_split:
        coop_param = "\n    uint8_t* __restrict__ d_coop_buf,"
        if is_g2_s2:
            split_ranges = f"""  const int my_grp   = s;
  const int h_start  = my_grp * {H_g};
  const int n_h_s    = {H_g};
  const int ch_start = my_grp * {n_chunks_g};
  const int ch_end   = ch_start + {n_chunks_g};"""
        elif is_g2_s4:
            split_ranges = f"""  const int my_grp   = s >> 1;
  const int sub_s    = s & 1;
  const int h_start  = my_grp * {H_g} + ({H_g} * sub_s) / 2;
  const int h_end    = my_grp * {H_g} + ({H_g} * (sub_s + 1)) / 2;
  const int n_h_s    = h_end - h_start;
  const int ch_start = my_grp * {n_chunks_g} + ({n_chunks_g} * sub_s) / 2;
  const int ch_end   = my_grp * {n_chunks_g} + ({n_chunks_g} * (sub_s + 1)) / 2;"""
        else:
            split_ranges = f"""  const int h_start  = ({H} * s) / {split_cta};
  const int h_end    = ({H} * (s + 1)) / {split_cta};
  const int n_h_s    = h_end - h_start;
  const int ch_start = ({n_chunks} * s) / {split_cta};
  const int ch_end   = ({n_chunks} * (s + 1)) / {split_cta};"""
        coop_bm_decl = (
            f"\n  float*   coop_bm   = reinterpret_cast<float*>(coop_b + {lay['coop_off_bm']});"
            if mlp_uses_coop_bm
            else ""
        )
        split_prologue = f"""
  const int s = blockIdx.y;
{split_ranges}
  uint8_t* coop_b    = d_coop_buf + size_t(b) * kCoopBytesPerBoard;
  float*   coop_S    = reinterpret_cast<float*>(coop_b + {lay['coop_off_S']});{coop_bm_decl}
  uint32_t* arr_ptr  = reinterpret_cast<uint32_t*>(coop_b + {lay['coop_off_arr']});
  uint32_t my_gen    = arr_ptr[s];
  auto coop_barrier = [&]() {{
    __syncthreads();
    if (tid == 0) {{
      __threadfence();
      my_gen += 1u;
      asm volatile("st.global.release.gpu.u32 [%0], %1;" :: "l"(arr_ptr + s), "r"(my_gen) : "memory");
      #pragma unroll
      for (int o = 0; o < {split_cta}; ++o) {{
        if (o == s) continue;
        uint32_t v = 0u;
        do {{
          asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(arr_ptr + o) : "memory");
        }} while (static_cast<int32_t>(v - my_gen) < 0);
      }}
    }}
    __syncthreads();
  }};"""
        coop_zero_tail = "\n  if (s == 0) zero_state_gaps(coop_S, tid);"
    else:
        coop_param = ""
        split_prologue = ""
        coop_zero_tail = ""

    return f"""
__global__ __launch_bounds__({lay['block_threads']}, {min_blocks_sm})
void {kname}(
    const uint8_t* __restrict__ planes_u8,
    int B,
    DeviceWeights{sfx} W,
    float* __restrict__ d_ups0_scratch,{coop_param}
    float* __restrict__ out_logits,
    float* __restrict__ out_val,
    float* __restrict__ out_mar,
    float* __restrict__ out_promo) {{
  const int b = blockIdx.x;
  if (b >= B) return;
  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int gid  = lane >> 2;
  const int tg   = lane & 3;
  (void)d_ups0_scratch;
{split_prologue}

  extern __shared__ __align__(16) uint8_t smem_raw[];
  float* s_S0   = reinterpret_cast<float*>(smem_raw + {p2['off_s0']});
  float* s_S1   = reinterpret_cast<float*>(smem_raw + {p2['off_s1']});
  float* s_gap0 = reinterpret_cast<float*>(smem_raw + {lay['p0']['off_gap']});

  const uint8_t* pl_b = planes_u8 + size_t(b) * {C_in * N};

  // Phase 0A: Compute GAP[C_in] + base X_pre = X0 @ W_in^T directly into s_S0 (group-padded!)
  for (int c = tid; c < {C_in}; c += kBlockThreads) {{
    int sum = 0;
    const uint8_t* pc = pl_b + c * {N};
    for (int sq = 0; sq < {N}; ++sq) sum += int(pc[sq]);
    s_gap0[c] = float(sum) * {1.0 / float(N):.9g}f;
  }}
  for (int idx = tid; idx < {N * D}; idx += kBlockThreads) {{
    const int sq = idx / {D}, d = idx % {D};
    const float* wi = W.W_in + d * {C_in};
    float acc = 0.0f;
    #pragma unroll
    for (int c = 0; c < {C_in}; ++c) {{
      const uint8_t v = pl_b[c * {N} + sq];
      if (v) acc += wi[c] * float(v);
    }}
    s_S0[sq * kDF32Stride + d_to_state(d)] = acc;
  }}
  __syncthreads();

{synth_code}

  // Phase 0C: Add b_in + S^2 Unit Normalization -> S_0 in s_S0; zero group/tail padding gaps!
  for (int idx = tid; idx < {N * H}; idx += kBlockThreads) {{
    const int sq = idx / {H}, h = idx % {H};
    float* sp = s_S0 + sq * kDF32Stride + head_off(h);
    const float x0 = sp[0] + W.b_in[h * 3 + 0];
    const float x1 = sp[1] + W.b_in[h * 3 + 1];
    const float x2 = sp[2] + W.b_in[h * 3 + 2];
    const float inv = rsqrtf(x0 * x0 + x1 * x1 + x2 * x2 + 1e-8f);
    sp[0] = x0 * inv; sp[1] = x1 * inv; sp[2] = x2 * inv;
  }}
  zero_state_gaps(s_S0, tid);{coop_zero_tail}
  float my_gap_val = (tid < {C_in}) ? s_gap0[tid] : 0.0f;
  __syncthreads();

  {"float* s_erel  = reinterpret_cast<float*>(smem_raw + " + str(p2['off_erel']) + ");" if p2["erel_in_smem"] else "// E_rel_log2 read from L1/L2"}
  float* s_qmat  = reinterpret_cast<float*>(smem_raw + {p2['off_qmat']});
  float* s_vmat  = reinterpret_cast<float*>(smem_raw + {p2['off_vmat']});
  float* s_com_a = reinterpret_cast<float*>(smem_raw + {p2['off_com_a']});
  float* s_gam_a = reinterpret_cast<float*>(smem_raw + {p2['off_gam_a']});
  float* s_com_m = reinterpret_cast<float*>(smem_raw + {p2['off_com_m']});
  float* s_gam_m = reinterpret_cast<float*>(smem_raw + {p2['off_gam_m']});
  float* s_bdn   = reinterpret_cast<float*>(smem_raw + {p2['off_bdn']});
  float* s_gap   = reinterpret_cast<float*>(smem_raw + {p2['off_gap']});
  uint32_t* s_wmlp = reinterpret_cast<uint32_t*>(smem_raw + {p2['off_w']});
{wcross_setup}
  {hact_setup}
  {ups0_decl}
  {cross_s0_decl}

  if (tid < {C_in}) s_gap[tid] = my_gap_val;
  {int8_scale_setup}
  __syncthreads();

{phase1_code}

  {"for (int i = tid; i < " + str(H * g['rel_bins']) + "; i += kBlockThreads) s_erel[i] = W.E_rel_log2[i];" if p2["erel_in_smem"] else ""}
  for (int i = tid; i < {H * 9}; i += kBlockThreads) {{ s_qmat[i] = W.Q_log2[i]; s_vmat[i] = W.V_mat[i]; }}
  for (int i = tid; i < {H}; i += kBlockThreads) {{
    s_com_a[i] = W.c_om_a[i]; s_gam_a[i] = W.gam_a[i];
    s_com_m[i] = W.c_om_m[i]; s_gam_m[i] = W.gam_m[i];
  }}
  for (int i = tid; i < {D_pad}; i += kBlockThreads) s_bdn[i] = W.b_dn[i];
{load_persistent_w}
  __syncthreads();

{attn_code}

  auto run_fine_mlp = [&](float* s_mid, float* s_out, bool write_q) {{
    (void)write_q;
{mlp_loop}
  }};

{macro_code}

{schedule_code}

  // Phase 3: Global Mean & Std + Shared Value / Margin (or 3-WDL) / Promo + Policy Readout
  float* s_gmean = reinterpret_cast<float*>(smem_raw + {p3['off_gmean']});
  float* s_gstd  = reinterpret_cast<float*>(smem_raw + {p3['off_gstd']});
  for (int d = tid; d < {D}; d += kBlockThreads) {{
    const int d_st = d_to_state(d);
    float mu = 0.0f;
    for (int sq = 0; sq < {N}; ++sq) mu += s_Sfin[sq * kDF32Stride + d_st];
    mu *= {1.0 / float(N):.9g}f;
    float vr = 0.0f;
    for (int sq = 0; sq < {N}; ++sq) {{
      const float df = s_Sfin[sq * kDF32Stride + d_st] - mu;
      vr = fmaf(df, df, vr);
    }}
    s_gmean[d] = mu;
    s_gstd[d]  = sqrtf(vr * {1.0 / float(N):.9g}f + 1e-6f);
  }}
  __syncthreads();
{val_code}
{promo_code}
{policy_code}
}}
"""


def emit_kernel_body(ir: Dict, lay: Dict, mode: str) -> str:
    sfx = {"fp16": "FP16", "int8": "INT8", "fp8": "FP8", "fp8_tc": "FP8TC"}[mode]
    pk = "fp8tc" if mode == "fp8_tc" else ("i8" if mode in ("int8", "fp8") else "f16")
    smem_s1 = lay[f"smem_{pk}"]
    S = lay["split_cta"]

    code = emit_single_kernel_impl(ir, lay, mode, 1)
    if S > 1:
        smem_sp = lay[f"smem_{pk}_sp"]
        code += emit_single_kernel_impl(ir, lay, mode, S)
        code += f"""
inline void ConfigureKernel{sfx}() {{
  static bool configured = false;
  if (!configured) {{
    if ({smem_s1} > 49152) {{
      cudaFuncSetAttribute(k_spinor_fwd_{sfx}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_s1});
    }}
    cudaFuncSetAttribute(k_spinor_fwd_{sfx}, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    if ({smem_sp} > 49152) {{
      cudaFuncSetAttribute(k_spinor_fwd_{sfx}_split{S}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_sp});
    }}
    cudaFuncSetAttribute(k_spinor_fwd_{sfx}_split{S}, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    configured = true;
  }}
}}

inline void LaunchKernel{sfx}(
    const uint8_t* d_planes_u8, int B, const DeviceWeights{sfx}& W,
    float* d_ups0_scratch, float* d_logits, float* d_val,
    float* d_mar, float* d_promo, cudaStream_t stream, void* d_coop = nullptr) {{
  if (B <= 0) return;
  ConfigureKernel{sfx}();
  if (B <= kSplitMaxB && d_coop != nullptr) {{
    k_spinor_fwd_{sfx}_split{S}<<<dim3(static_cast<unsigned>(B), {S}u, 1u), kBlockThreads, {smem_sp}, stream>>>(
        d_planes_u8, B, W, d_ups0_scratch, reinterpret_cast<uint8_t*>(d_coop),
        d_logits, d_val, d_mar, d_promo);
  }} else {{
    k_spinor_fwd_{sfx}<<<B, kBlockThreads, {smem_s1}, stream>>>(
        d_planes_u8, B, W, d_ups0_scratch, d_logits, d_val, d_mar, d_promo);
  }}
}}
"""
    else:
        code += f"""
inline void ConfigureKernel{sfx}() {{
  static bool configured = false;
  if (!configured) {{
    if ({smem_s1} > 49152) {{
      cudaFuncSetAttribute(k_spinor_fwd_{sfx}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem_s1});
    }}
    cudaFuncSetAttribute(k_spinor_fwd_{sfx}, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    configured = true;
  }}
}}

inline void LaunchKernel{sfx}(
    const uint8_t* d_planes_u8, int B, const DeviceWeights{sfx}& W,
    float* d_ups0_scratch, float* d_logits, float* d_val,
    float* d_mar, float* d_promo, cudaStream_t stream, void* d_coop = nullptr) {{
  (void)d_coop;
  if (B <= 0) return;
  ConfigureKernel{sfx}();
  k_spinor_fwd_{sfx}<<<B, kBlockThreads, {smem_s1}, stream>>>(
      d_planes_u8, B, W, d_ups0_scratch, d_logits, d_val, d_mar, d_promo);
}}
"""
    return code


def parse_precision_list(spec: str) -> List[str]:
    """Parse --precision CLI spec into normalized subset of ['fp16', 'int8', 'fp8', 'fp8_tc']."""
    raw = spec.strip().lower()
    if raw == "all":
        return ["fp16", "int8", "fp8", "fp8_tc"]
    alias = {
        "fp16": "fp16",
        "w8a16": "int8",
        "int8": "int8",
        "fp8": "fp8",
        "fp8_e4m3": "fp8",
        "e4m3": "fp8",
        "fp8_tc": "fp8_tc",
        "fp8tc": "fp8_tc",
        "qmma": "fp8_tc",
    }
    out: List[str] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok not in alias:
            raise ValueError(f"Unknown precision token {tok!r} (valid: fp16, w8a16, fp8_e4m3, fp8_tc, all)")
        norm = alias[tok]
        if norm not in out:
            out.append(norm)
    if not out:
        raise ValueError("Empty --precision specification")
    return out


def generate_header(
    ckpt_path: str,
    tag: str,
    out_path: str,
    *,
    precisions: Sequence[str] = ("fp16", "int8"),
    knobs: Optional[Dict] = None,
    meta_json: Optional[str] = None,
    quiet: bool = False,
) -> Dict:
    ir = load_mgv3(ckpt_path)
    prec_list = list(precisions)
    lay = plan_model_layout(ir, knobs=knobs, precisions=prec_list)
    roof = compute_model_roofline_stats(ir)
    g = ir["game"]
    w = ir["warm"]

    weight_blocks: List[str] = []
    kernel_blocks: List[str] = []
    model_lines: List[str] = []

    for mode_key, sfx in (("fp16", "FP16"), ("int8", "INT8"), ("fp8", "FP8"), ("fp8_tc", "FP8TC")):
        if mode_key not in prec_list:
            continue
        h_arr, st_code = emit_weight_pack_code(ir, lay, mode_key)
        k_code = emit_kernel_body(ir, lay, mode_key)
        weight_blocks.append(h_arr + "\n" + st_code)
        kernel_blocks.append(k_code)
        model_lines.extend([
            f"  using Weights{sfx} = DeviceWeights{sfx};",
            f"  static Weights{sfx} Upload{sfx}() {{ return UploadWeights{sfx}(); }}",
            f"  static void Free{sfx}(Weights{sfx}& w) {{ FreeWeights{sfx}(w); }}",
            f"  static void Launch{sfx}(const uint8_t* d_planes, int B, const Weights{sfx}& w,",
            f"                         float* d_ups0, float* d_logits, float* d_val,",
            f"                         float* d_mar, float* d_promo, cudaStream_t stream, void* d_coop = nullptr) {{",
            f"    LaunchKernel{sfx}(d_planes, B, w, d_ups0, d_logits, d_val, d_mar, d_promo, stream, d_coop);",
            f"  }}",
        ])

    N = g["N"]
    H, D, dh = w["H"], w["D"], w["d_hid"]
    G = lay["G"]
    H_g, D_g = lay["H_g"], lay["D_g"]
    D_g_pad = lay["D_g_pad"]
    D_g_pad_eff = lay["D_g_pad_eff"]
    D_f32_stride = lay["D_f32_stride"]
    DH_pad = lay["DH_pad"]
    DH_pad_k32 = lay["DH_pad_k32"]
    RC_pad = lay["RC_pad"]
    RC_pad_k32 = lay["RC_pad_k32"]
    tether_mode = w.get("tether_mode", 0)
    tether_rank = w.get("tether_rank", 0)
    r_c = w.get("mlp_cross_rank", 0)
    val_head_mode = w.get("val_head_mode", 0)
    val_hid = w.get("val_hid", 0)
    promo_mode = w.get("promo_mode", 0)
    kh = w["k_halves"]
    S = lay["split_cta"]

    ups0_f16 = N * (DH_pad + RC_pad) if (lay["p2_f16"]["need_l2_ups0"] or lay["p2_f16_sp"]["need_l2_ups0"]) else 0
    ups0_i8 = N * (DH_pad + RC_pad) if (lay["p2_i8"]["need_l2_ups0"] or lay["p2_i8_sp"]["need_l2_ups0"]) else 0
    ups0_fp8tc = N * (DH_pad_k32 + RC_pad_k32) if (lay["p2_fp8tc"]["need_l2_ups0"] or lay["p2_fp8tc_sp"]["need_l2_ups0"]) else 0

    weights_str = "\n\n".join(weight_blocks)
    kernels_str = "\n\n".join(kernel_blocks)
    model_methods_str = "\n".join(model_lines)

    header = f"""#pragma once

// =============================================================================
// AUTO-GENERATED by spinor_codegen_ptx.py — DO NOT EDIT MANUALLY!
//   Source Checkpoint : {os.path.basename(ckpt_path)} (format={ir.get('format', 'mgv3')})
//   Tag               : {tag}
//   Precisions        : {",".join(prec_list)}
//   Geometry          : R={g['R']} C={g['C']} (N={N}), Rm={g['Rm']} Cm={g['Cm']} (Nm={g['Nm']}), C_in={g['C_in']}, policy_mode={g['policy_mode']} (act={g['n_actions']}, promo={g['n_promo']} mode={promo_mode}, pol_rank={g['pol_rank']})
//   Spinor Topology   : H={H} D={D} d_hid={dh} K={w['K']} Km={w['Km']} k_halves={kh} vcycle={int(w['use_vcycle'])} frozen={len(ir['frozen'])}
//   Wave 2 Features   : G={G} r_c={r_c} tether={tether_mode}(r0={tether_rank}) val_mode={val_head_mode}(vh={val_hid}) erel_r={w.get('erel_rank', 0)} pool_sym={int(bool(w.get('pool_centered_sym', False)))}
//   Fusions           : split_cta={S}, fuse_epilogue={int(lay['fuse_epilogue'])}, chess_factorized={int(lay['chess_factorized'])}
//   Kernel Grid/Block : {lay['block_threads']} threads ({lay['num_warps']} warps: {lay['warps_m']}x{lay['warps_n']}), hoist_a={int(lay['hoist_a'])}, ex2={lay['ex2_mode']}
//   SMEM Budget       : FP16={lay['smem_f16']} B (T{lay['p2_f16']['tier']}), 8-bit={lay['smem_i8']} B (T{lay['p2_i8']['tier']}), FP8_TC={lay['smem_fp8tc']} B (T{lay['p2_fp8tc']['tier']})
// =============================================================================

#include "eval_interface.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace spinor_turbo {{
namespace ptx {{
namespace {tag} {{

// Compile-time Model Constants
static constexpr const char* kTag              = "{tag}";
static constexpr uint32_t    kGameId           = {g['game_id']}u;
static constexpr uint32_t    kPolicyMode       = {g['policy_mode']}u;
static constexpr uint32_t    kPromoMode        = {promo_mode}u;
static constexpr int         kValHeadMode      = {val_head_mode};
static constexpr int         kTetherMode       = {tether_mode};
static constexpr int         kMlpGroups        = {G};
static constexpr int         kMlpCrossRank     = {r_c};
static constexpr int         kR                = {g['R']};
static constexpr int         kC                = {g['C']};
static constexpr int         kN                = {N};
static constexpr int         kRm               = {g['Rm']};
static constexpr int         kCm               = {g['Cm']};
static constexpr int         kNm               = {g['Nm']};
static constexpr int         kCIn              = {g['C_in']};
static constexpr int         kNActions         = {g['n_actions']};
static constexpr int         kNPromo           = {g['n_promo']};
static constexpr int         kPolRank          = {g['pol_rank']};
static constexpr float       kMarginScale      = {float(g['margin_scale']):#.9g}f;
static constexpr bool        kChessFactorized  = {'true' if lay['chess_factorized'] else 'false'};
static constexpr bool        kFuseEpilogue     = {'true' if lay['fuse_epilogue'] else 'false'};
static constexpr int         kSplitCta         = {S};
static constexpr int         kSplitMaxB        = {lay['split_max_b']};
static constexpr size_t      kCoopBytesPerBoard = {lay['coop_bytes']}u;
static constexpr int         kH                = {H};
static constexpr int         kD                = {D};
static constexpr int         kG                = {G};
static constexpr int         kHG               = {H_g};
static constexpr int         kDG               = {D_g};
static constexpr int         kDGPad            = {D_g_pad};
static constexpr int         kDGPadEff         = {D_g_pad_eff};
static constexpr int         kDHid             = {dh};
static constexpr int         kK                = {w['K']};
static constexpr int         kKm               = {w['Km']};
static constexpr int         kKHalves          = {kh};
static constexpr int         kNumFrozen        = {len(ir['frozen'])};
static constexpr int         kDPad             = {lay['D_pad']};
static constexpr int         kDPadEff          = {lay['D_pad_eff']};
static constexpr int         kDHPad            = {DH_pad};
static constexpr int         kDHPadK32         = {DH_pad_k32};
static constexpr int         kDF32Stride       = {D_f32_stride};
static constexpr int         kNumWarps         = {lay['num_warps']};
static constexpr int         kBlockThreads     = {lay['block_threads']};
static constexpr int         kTierFP16         = {lay['p2_f16']['tier']};
static constexpr int         kTierINT8         = {lay['p2_i8']['tier']};
static constexpr int         kTierFP8          = {lay['p2_i8']['tier']};
static constexpr int         kTierFP8TC        = {lay['p2_fp8tc']['tier']};
static constexpr size_t      kSmemFP16         = {lay['smem_f16']}u;
static constexpr size_t      kSmemINT8         = {lay['smem_i8']}u;
static constexpr size_t      kSmemFP8          = {lay['smem_i8']}u;
static constexpr size_t      kSmemFP8TC        = {lay['smem_fp8tc']}u;
static constexpr size_t      kSmemFP16Split    = {lay['smem_f16_sp']}u;
static constexpr size_t      kSmemINT8Split    = {lay['smem_i8_sp']}u;
static constexpr size_t      kSmemFP8TCSplit   = {lay['smem_fp8tc_sp']}u;
static constexpr size_t      kUps0FloatsPerBoardFP16  = {ups0_f16}u;
static constexpr size_t      kUps0FloatsPerBoardINT8  = {ups0_i8}u;
static constexpr size_t      kUps0FloatsPerBoardFP8   = {ups0_i8}u;
static constexpr size_t      kUps0FloatsPerBoardFP8TC = {ups0_fp8tc}u;

// Group-Padded Spinor State Mapping Helpers (Compile-Time Zero-Cost when kG == 1!)
__device__ __forceinline__ int head_off(int h) {{
  if constexpr (kG == 2) {{
    return (h < kHG) ? (h * 3) : (kDGPadEff + (h - kHG) * 3);
  }} else {{
    return h * 3;
  }}
}}

__device__ __forceinline__ int d_to_state(int d) {{
  if constexpr (kG == 2) {{
    return (d < kDG) ? d : (kDGPadEff + (d - kDG));
  }} else {{
    return d;
  }}
}}

__device__ __forceinline__ void zero_state_gaps(float* s_buf, int tid) {{
  if constexpr (kG == 2) {{
    constexpr int kGap = kDGPadEff - kDG;
    if constexpr (kGap > 0) {{
      for (int idx = tid; idx < kN * 2 * kGap; idx += kBlockThreads) {{
        const int sq = idx / (2 * kGap);
        const int r  = idx % (2 * kGap);
        const int col = (r < kGap) ? (kDG + r) : (kDGPadEff + kDG + (r - kGap));
        s_buf[sq * kDF32Stride + col] = 0.0f;
      }}
    }} else {{
      (void)s_buf; (void)tid;
    }}
  }} else {{
    if constexpr (kDPadEff > kD) {{
      constexpr int kTail = kDPadEff - kD;
      for (int idx = tid; idx < kN * kTail; idx += kBlockThreads) {{
        const int sq = idx / kTail;
        const int dc = kD + (idx % kTail);
        s_buf[sq * kDF32Stride + dc] = 0.0f;
      }}
    }} else {{
      (void)s_buf; (void)tid;
    }}
  }}
}}

// -----------------------------------------------------------------------------
// Inline PTX Primitives (sm_89 SFU, HMMA m16n8k16, QMMA m16n8k32 FP8, INT8/FP8 Dequant, cp.async)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float ptx_ex2(float x) {{
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}}

__device__ __forceinline__ float ptx_rcp(float x) {{
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}}

__device__ __forceinline__ float ptx_silu(float x) {{
  return x * ptx_rcp(1.0f + ptx_ex2(-x * 1.44269504088896341f));
}}

__device__ __forceinline__ uint32_t ptx_pack_f16x2(float lo, float hi) {{
  uint32_t out;
  asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
  return out;
}}

__device__ __forceinline__ float2 ptx_ex2_pair(float a, float b) {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  const uint32_t h_in = ptx_pack_f16x2(a, b);
  uint32_t h_out;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(h_out) : "r"(h_in));
  return __half22float2(*reinterpret_cast<const __half2*>(&h_out));
#else
  return make_float2(exp2f(a), exp2f(b));
#endif
}}

// 4-instruction exact biased-uint8 (q+128) -> 2x FP16x2 dequant for m16n8k16 B operand!
__device__ __forceinline__ void ptx_dequant_u8x4_to_f16x2x2(
    uint32_t w4, uint32_t& b0, uint32_t& b1) {{
  const uint32_t kExp  = 0x64646464u;
  const uint32_t kSel0 = 0x5140u;
  const uint32_t kSel1 = 0x5342u;
  const uint32_t kBias = 0x64806480u;
  uint32_t lo, hi;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(lo) : "r"(w4), "r"(kExp), "r"(kSel0));
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(hi) : "r"(w4), "r"(kExp), "r"(kSel1));
  asm("sub.f16x2 %0, %1, %2;"    : "=r"(b0) : "r"(lo), "r"(kBias));
  asm("sub.f16x2 %0, %1, %2;"    : "=r"(b1) : "r"(hi), "r"(kBias));
}}

// 2-instruction Ada Lovelace (sm_89) native hardware FP8 E4M3 -> 2x FP16x2 dequant (F2FP.F16.E4M3)!
__device__ __forceinline__ void ptx_dequant_e4m3x4_to_f16x2x2(
    uint32_t w4, uint32_t& b0, uint32_t& b1) {{
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 890)
  const uint16_t lo16 = static_cast<uint16_t>(w4 & 0xFFFFu);
  const uint16_t hi16 = static_cast<uint16_t>(w4 >> 16);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(b0) : "h"(lo16));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(b1) : "h"(hi16));
#else
  auto dec = [](uint8_t c) -> float {{
    const float s = (c & 0x80u) ? -1.0f : 1.0f;
    const int e = (c >> 3) & 0xF, m = c & 7;
    if (e == 0) return s * ldexpf(float(m), -9);
    return s * ldexpf(1.0f + float(m) * 0.125f, e - 7);
  }};
  b0 = ptx_pack_f16x2(dec(uint8_t(w4 & 0xFFu)), dec(uint8_t((w4 >> 8) & 0xFFu)));
  b1 = ptx_pack_f16x2(dec(uint8_t((w4 >> 16) & 0xFFu)), dec(uint8_t((w4 >> 24) & 0xFFu)));
#endif
}}

// Fusion #1: Ada Lovelace (sm_89) FP32 -> OCP FP8 E4M3FN conversion + QMMA m16n8k32 (330 TF Peak!)
__device__ __forceinline__ uint16_t ptx_cvt_f32x2_e4m3x2(float lo, float hi) {{
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 890)
  uint16_t out;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(lo), "f"(hi));
  return out;
#else
  (void)lo; (void)hi; return 0u;
#endif
}}

__device__ __forceinline__ uint32_t ptx_pack_e4m3x4(float a, float b, float c, float d) {{
  const uint16_t lo = ptx_cvt_f32x2_e4m3x2(a, b);
  const uint16_t hi = ptx_cvt_f32x2_e4m3x2(c, d);
  return (static_cast<uint32_t>(hi) << 16) | static_cast<uint32_t>(lo);
}}

__device__ __forceinline__ void ptx_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {{
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 890)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%10, %11, %12, %13}};\\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
  d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}}

__device__ __forceinline__ void ptx_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{{%0, %1, %2, %3}}, {{%4, %5, %6, %7}}, {{%8, %9}}, {{%10, %11, %12, %13}};\\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
        "r"(b0), "r"(b1),
        "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#else
  // Portable warp-shuffle HMMA fallback for non-Ampere/non-Ada targets
  const int lane = threadIdx.x & 31;
  const int gid  = lane >> 2;
  const int tg   = lane & 3;
  float r0 = c0, r1 = c1, r2 = c2, r3 = c3;
  const float2 fa0 = __half22float2(*reinterpret_cast<const __half2*>(&a0));
  const float2 fa1 = __half22float2(*reinterpret_cast<const __half2*>(&a1));
  const float2 fa2 = __half22float2(*reinterpret_cast<const __half2*>(&a2));
  const float2 fa3 = __half22float2(*reinterpret_cast<const __half2*>(&a3));
  const float2 fb0 = __half22float2(*reinterpret_cast<const __half2*>(&b0));
  const float2 fb1 = __half22float2(*reinterpret_cast<const __half2*>(&b1));
  #pragma unroll
  for (int t = 0; t < 4; ++t) {{
    const int src_a = gid * 4 + t;
    const float a_r0_0 = __shfl_sync(0xffffffffu, fa0.x, src_a);
    const float a_r0_1 = __shfl_sync(0xffffffffu, fa0.y, src_a);
    const float a_r0_8 = __shfl_sync(0xffffffffu, fa2.x, src_a);
    const float a_r0_9 = __shfl_sync(0xffffffffu, fa2.y, src_a);
    const float a_r8_0 = __shfl_sync(0xffffffffu, fa1.x, src_a);
    const float a_r8_1 = __shfl_sync(0xffffffffu, fa1.y, src_a);
    const float a_r8_8 = __shfl_sync(0xffffffffu, fa3.x, src_a);
    const float a_r8_9 = __shfl_sync(0xffffffffu, fa3.y, src_a);
    const int src_b0 = (tg * 2 + 0) * 4 + t;
    const int src_b1 = (tg * 2 + 1) * 4 + t;
    const float b0_0 = __shfl_sync(0xffffffffu, fb0.x, src_b0);
    const float b0_1 = __shfl_sync(0xffffffffu, fb0.y, src_b0);
    const float b0_8 = __shfl_sync(0xffffffffu, fb1.x, src_b0);
    const float b0_9 = __shfl_sync(0xffffffffu, fb1.y, src_b0);
    const float b1_0 = __shfl_sync(0xffffffffu, fb0.x, src_b1);
    const float b1_1 = __shfl_sync(0xffffffffu, fb0.y, src_b1);
    const float b1_8 = __shfl_sync(0xffffffffu, fb1.x, src_b1);
    const float b1_9 = __shfl_sync(0xffffffffu, fb1.y, src_b1);
    r0 = fmaf(a_r0_0, b0_0, fmaf(a_r0_1, b0_1, fmaf(a_r0_8, b0_8, fmaf(a_r0_9, b0_9, r0))));
    r1 = fmaf(a_r0_0, b1_0, fmaf(a_r0_1, b1_1, fmaf(a_r0_8, b1_8, fmaf(a_r0_9, b1_9, r1))));
    r2 = fmaf(a_r8_0, b0_0, fmaf(a_r8_1, b0_1, fmaf(a_r8_8, b0_8, fmaf(a_r8_9, b0_9, r2))));
    r3 = fmaf(a_r8_0, b1_0, fmaf(a_r8_1, b1_1, fmaf(a_r8_8, b1_8, fmaf(a_r8_9, b1_9, r3))));
  }}
  d0 = r0; d1 = r1; d2 = r2; d3 = r3;
#endif
}}

__device__ __forceinline__ void ptx_cp_async_16(void* smem_dst, const void* gmem_src) {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\\n" :: "r"(smem_addr), "l"(gmem_src));
#else
  *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}}

__device__ __forceinline__ void ptx_cp_async_commit() {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  asm volatile("cp.async.commit_group;\\n" ::);
#endif
}}

template <int N_WAIT>
__device__ __forceinline__ void ptx_cp_async_wait() {{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && !defined(SPINOR_PTX_PORTABLE_FALLBACK)
  asm volatile("cp.async.wait_group %0;\\n" :: "n"(N_WAIT));
#endif
}}

// Exact Register-Resident 12-FLOP S^2 Cayley SO(3) + Pade Lorentz Boost w/ Algebraic Dyadic Halving!
template <int KH>
__device__ __forceinline__ void d_s2_llg_exact(
    float s0, float s1, float s2,
    float b0, float b1, float b2,
    float c_om, float gam,
    float& o0, float& o1, float& o2) {{
  constexpr float kInvU2 = 1.0f / (1.25f * 1.25f);
  const float b2_sq = fmaf(b0, b0, fmaf(b1, b1, b2 * b2));
  const float t = rsqrtf(fmaf(c_om * c_om * kInvU2, b2_sq, 1.0f));
  float alpha = c_om * t;
  float sig   = 0.5f * gam * rsqrtf(1.0f + b2_sq);
  if constexpr (KH > 0) {{
    #pragma unroll
    for (int k = 0; k < KH; ++k) {{
      const float r2 = alpha * alpha * b2_sq;
      alpha *= ptx_rcp(1.0f + sqrtf(1.0f + r2));
      const float p2_k = sig * sig * b2_sq;
      sig *= ptx_rcp(1.0f + sqrtf(fmaxf(1e-20f, 1.0f - 0.25f * p2_k)));
    }}
  }}
  const float rx = alpha * b0, ry = alpha * b1, rz = alpha * b2;
  const float td = 2.0f * ptx_rcp(1.0f + rx * rx + ry * ry + rz * rz);
  const float ax = ry * s2 - rz * s1;
  const float ay = rz * s0 - rx * s2;
  const float az = rx * s1 - ry * s0;
  const float cx = ry * az - rz * ay;
  const float cy = rz * ax - rx * az;
  const float cz = rx * ay - ry * ax;
  const float sr0 = fmaf(td, ax + cx, s0);
  const float sr1 = fmaf(td, ay + cy, s1);
  const float sr2 = fmaf(td, az + cz, s2);

  const float px = sig * b0, py = sig * b1, pz = sig * b2;
  const float p2 = px * px + py * py + pz * pz;
  const float p0 = 1.0f + 0.25f * p2;
  const float ps = fmaf(px, sr0, fmaf(py, sr1, pz * sr2));
  const float p02 = p0 * p0;
  const float c1 = p02 - p2;
  const float c2 = 2.0f * (ps + p0);
  const float inv_den = ptx_rcp((p02 + p2) + 2.0f * p0 * ps);
  o0 = fmaf(c1, sr0, c2 * px) * inv_den;
  o1 = fmaf(c1, sr1, c2 * py) * inv_den;
  o2 = fmaf(c1, sr2, c2 * pz) * inv_den;
}}

// Load [16, 16] FP32 SMEM slice -> 4 packed FP16x2 MMA A-operand registers (0 bank conflicts!)
__device__ __forceinline__ void load_s_a_tile(
    const float* s_buf, int m0, int gid, int tg, int k0,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {{
  const int r0 = m0 + gid, r1 = m0 + gid + 8;
  const int col0 = k0 + tg * 2, col1 = col0 + 8;
  if (r0 < kN) {{
    const float2 f0 = *reinterpret_cast<const float2*>(s_buf + r0 * kDF32Stride + col0);
    const float2 f2 = *reinterpret_cast<const float2*>(s_buf + r0 * kDF32Stride + col1);
    a0 = ptx_pack_f16x2(f0.x, f0.y);
    a2 = ptx_pack_f16x2(f2.x, f2.y);
  }} else {{
    a0 = 0u; a2 = 0u;
  }}
  if (r1 < kN) {{
    const float2 f1 = *reinterpret_cast<const float2*>(s_buf + r1 * kDF32Stride + col0);
    const float2 f3 = *reinterpret_cast<const float2*>(s_buf + r1 * kDF32Stride + col1);
    a1 = ptx_pack_f16x2(f1.x, f1.y);
    a3 = ptx_pack_f16x2(f3.x, f3.y);
  }} else {{
    a1 = 0u; a3 = 0u;
  }}
}}

// Load [16, 32] unit-sphere FP32 SMEM slice -> 4 packed FP8 E4M3x4 QMMA A-operand regs (128-bit LDS.128!)
__device__ __forceinline__ void load_s_a_tile_fp8tc(
    const float* s_buf, int m0, int gid, int tg, int k0,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {{
  const int r0 = m0 + gid, r1 = m0 + gid + 8;
  const int col0 = k0 + tg * 4, col1 = col0 + 16;
  constexpr float kS = 128.0f;
  if (r0 < kN) {{
    const float4 f0 = *reinterpret_cast<const float4*>(s_buf + r0 * kDF32Stride + col0);
    const float4 f2 = *reinterpret_cast<const float4*>(s_buf + r0 * kDF32Stride + col1);
    a0 = ptx_pack_e4m3x4(f0.x * kS, f0.y * kS, f0.z * kS, f0.w * kS);
    a2 = ptx_pack_e4m3x4(f2.x * kS, f2.y * kS, f2.z * kS, f2.w * kS);
  }} else {{
    a0 = 0u; a2 = 0u;
  }}
  if (r1 < kN) {{
    const float4 f1 = *reinterpret_cast<const float4*>(s_buf + r1 * kDF32Stride + col0);
    const float4 f3 = *reinterpret_cast<const float4*>(s_buf + r1 * kDF32Stride + col1);
    a1 = ptx_pack_e4m3x4(f1.x * kS, f1.y * kS, f1.z * kS, f1.w * kS);
    a3 = ptx_pack_e4m3x4(f3.x * kS, f3.y * kS, f3.z * kS, f3.w * kS);
  }} else {{
    a1 = 0u; a3 = 0u;
  }}
}}

// Wide-range FP8 E4M3 loader (kS=32 -> +-14.0 saturation-proof range for Phase 1 T_0 = A_teth * S_0!)
__device__ __forceinline__ void load_s_a_tile_fp8tc_s32(
    const float* s_buf, int m0, int gid, int tg, int k0,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {{
  const int r0 = m0 + gid, r1 = m0 + gid + 8;
  const int col0 = k0 + tg * 4, col1 = col0 + 16;
  constexpr float kS = 32.0f;
  if (r0 < kN) {{
    const float4 f0 = *reinterpret_cast<const float4*>(s_buf + r0 * kDF32Stride + col0);
    const float4 f2 = *reinterpret_cast<const float4*>(s_buf + r0 * kDF32Stride + col1);
    a0 = ptx_pack_e4m3x4(f0.x * kS, f0.y * kS, f0.z * kS, f0.w * kS);
    a2 = ptx_pack_e4m3x4(f2.x * kS, f2.y * kS, f2.z * kS, f2.w * kS);
  }} else {{
    a0 = 0u; a2 = 0u;
  }}
  if (r1 < kN) {{
    const float4 f1 = *reinterpret_cast<const float4*>(s_buf + r1 * kDF32Stride + col0);
    const float4 f3 = *reinterpret_cast<const float4*>(s_buf + r1 * kDF32Stride + col1);
    a1 = ptx_pack_e4m3x4(f1.x * kS, f1.y * kS, f1.z * kS, f1.w * kS);
    a3 = ptx_pack_e4m3x4(f3.x * kS, f3.y * kS, f3.z * kS, f3.w * kS);
  }} else {{
    a1 = 0u; a3 = 0u;
  }}
}}

// 0-SMEM Warp-Shuffle Mix-LLG + Optional Fusion #3 In-Register Next-Tick Q Precompute + G=2 Group Support!
template <int NT_WARP, int BASE_NT, bool FUSE_Q = false, int BM_OFF = 0, int ARR_SZ = 1>
__device__ __forceinline__ void apply_mix_llg_shfl(
    const float (&bm)[ARR_SZ][4],
    const float* s_mid, float* s_out,
    const float* s_com_m, const float* s_gam_m,
    int m0, int gid, int tg,
    const float* s_qmat = nullptr, float* s_q_out = nullptr, bool write_q = false,
    int group_idx = 0) {{
  static_assert(BASE_NT % 3 == 0, "BASE_NT must align on a 24-dim (8-head) boundary");
  (void)s_qmat; (void)s_q_out; (void)write_q; (void)group_idx;
  const int base = gid * 4;
  const int l_p0 = base + ((tg * 3) & 3);
  const int l_p1 = base + ((tg * 3 + 1) & 3);
  const int l_p2 = base + ((tg * 3 + 2) & 3);
  constexpr int kGroups = (NT_WARP + 2) / 3;
  const int h_base_grp = (kG == 2) ? (group_idx * kHG) : 0;
  const int h_lim      = (kG == 2 && group_idx == 0) ? kHG : kH;

  #pragma unroll
  for (int grp = 0; grp < kGroups; ++grp) {{
    const int t0 = grp * 3 + 0;
    const int t1 = grp * 3 + 1;
    const int t2 = grp * 3 + 2;
    const int h_base = h_base_grp + ((BASE_NT / 3) + grp) * 8;
    const int ha = h_base + tg * 2;
    const int hb = ha + 1;

    #pragma unroll
    for (int r_idx = 0; r_idx < 2; ++r_idx) {{
      const int sq = m0 + gid + r_idx * 8;
      const int c_lo = r_idx * 2;
      const int c_hi = c_lo + 1;
      const int i0 = (t0 < NT_WARP) ? (BM_OFF + t0) : 0;
      const int i1 = (t1 < NT_WARP) ? (BM_OFF + t1) : 0;
      const int i2 = (t2 < NT_WARP) ? (BM_OFF + t2) : 0;
      const float v00 = (t0 < NT_WARP) ? bm[i0][c_lo] : 0.0f;
      const float v01 = (t0 < NT_WARP) ? bm[i0][c_hi] : 0.0f;
      const float v10 = (t1 < NT_WARP) ? bm[i1][c_lo] : 0.0f;
      const float v11 = (t1 < NT_WARP) ? bm[i1][c_hi] : 0.0f;
      const float v20 = (t2 < NT_WARP) ? bm[i2][c_lo] : 0.0f;
      const float v21 = (t2 < NT_WARP) ? bm[i2][c_hi] : 0.0f;

      const float t0p0_0 = __shfl_sync(0xffffffffu, v00, l_p0), t0p0_1 = __shfl_sync(0xffffffffu, v01, l_p0);
      const float t1p0_0 = __shfl_sync(0xffffffffu, v10, l_p0), t1p0_1 = __shfl_sync(0xffffffffu, v11, l_p0);
      const float t2p0_0 = __shfl_sync(0xffffffffu, v20, l_p0), t2p0_1 = __shfl_sync(0xffffffffu, v21, l_p0);

      const float t0p1_0 = __shfl_sync(0xffffffffu, v00, l_p1), t0p1_1 = __shfl_sync(0xffffffffu, v01, l_p1);
      const float t1p1_0 = __shfl_sync(0xffffffffu, v10, l_p1), t1p1_1 = __shfl_sync(0xffffffffu, v11, l_p1);
      const float t2p1_0 = __shfl_sync(0xffffffffu, v20, l_p1), t2p1_1 = __shfl_sync(0xffffffffu, v21, l_p1);

      const float t0p2_0 = __shfl_sync(0xffffffffu, v00, l_p2), t0p2_1 = __shfl_sync(0xffffffffu, v01, l_p2);
      const float t1p2_0 = __shfl_sync(0xffffffffu, v10, l_p2), t1p2_1 = __shfl_sync(0xffffffffu, v11, l_p2);
      const float t2p2_0 = __shfl_sync(0xffffffffu, v20, l_p2), t2p2_1 = __shfl_sync(0xffffffffu, v21, l_p2);

      if (sq < kN) {{
        const float ba0 = (tg <= 1) ? t0p0_0 : ((tg == 2) ? t1p0_0 : t2p0_0);
        const float ba1 = (tg <= 1) ? t0p0_1 : ((tg == 2) ? t1p0_1 : t2p0_1);
        const float ba2 = (tg == 0) ? t0p1_0 : ((tg <= 2) ? t1p1_0 : t2p1_0);
        const float bb0 = (tg == 0) ? t0p1_1 : ((tg <= 2) ? t1p1_1 : t2p1_1);
        const float bb1 = (tg == 0) ? t0p2_0 : ((tg == 1) ? t1p2_0 : t2p2_0);
        const float bb2 = (tg == 0) ? t0p2_1 : ((tg == 1) ? t1p2_1 : t2p2_1);

        if (ha < h_lim) {{
          const int ha3 = head_off(ha);
          const float* sm = s_mid + sq * kDF32Stride + ha3;
          const float sm0 = sm[0], sm1 = sm[1], sm2 = sm[2];
          float o0, o1, o2;
          d_s2_llg_exact<kKHalves>(sm0, sm1, sm2, ba0, ba1, ba2, s_com_m[ha], s_gam_m[ha], o0, o1, o2);
          float* so = s_out + sq * kDF32Stride + ha3;
          so[0] = o0; so[1] = o1; so[2] = o2;
          if constexpr (FUSE_Q) {{
            if (write_q) {{
              const float* qm = s_qmat + ha * 9;
              float* qo = s_q_out + sq * kDF32Stride + ha3;
              qo[0] = fmaf(qm[0], o0, fmaf(qm[1], o1, qm[2] * o2));
              qo[1] = fmaf(qm[3], o0, fmaf(qm[4], o1, qm[5] * o2));
              qo[2] = fmaf(qm[6], o0, fmaf(qm[7], o1, qm[8] * o2));
            }}
          }}
        }}
        if (hb < h_lim) {{
          const int hb3 = head_off(hb);
          const float* sm = s_mid + sq * kDF32Stride + hb3;
          const float sm0 = sm[0], sm1 = sm[1], sm2 = sm[2];
          float o0, o1, o2;
          d_s2_llg_exact<kKHalves>(sm0, sm1, sm2, bb0, bb1, bb2, s_com_m[hb], s_gam_m[hb], o0, o1, o2);
          float* so = s_out + sq * kDF32Stride + hb3;
          so[0] = o0; so[1] = o1; so[2] = o2;
          if constexpr (FUSE_Q) {{
            if (write_q) {{
              const float* qm = s_qmat + hb * 9;
              float* qo = s_q_out + sq * kDF32Stride + hb3;
              qo[0] = fmaf(qm[0], o0, fmaf(qm[1], o1, qm[2] * o2));
              qo[1] = fmaf(qm[3], o0, fmaf(qm[4], o1, qm[5] * o2));
              qo[2] = fmaf(qm[6], o0, fmaf(qm[7], o1, qm[8] * o2));
            }}
          }}
        }}
      }}
    }}
  }}
}}

template <typename T>
inline T* UploadArr(const T* host_src, size_t n) {{
  T* dev_ptr = nullptr;
  cudaError_t err = cudaMalloc(&dev_ptr, n * sizeof(T));
  if (err != cudaSuccess) {{
    std::fprintf(stderr, "CUDA malloc failed (%zu bytes): %s\\n", n * sizeof(T), cudaGetErrorString(err));
    std::abort();
  }}
  err = cudaMemcpy(dev_ptr, host_src, n * sizeof(T), cudaMemcpyHostToDevice);
  if (err != cudaSuccess) {{
    std::fprintf(stderr, "CUDA memcpy H2D failed: %s\\n", cudaGetErrorString(err));
    std::abort();
  }}
  return dev_ptr;
}}

// -----------------------------------------------------------------------------
// Embedded Pre-Folded & Tensor-Core Packed Weights ({",".join(prec_list)})
// -----------------------------------------------------------------------------
{weights_str}

// -----------------------------------------------------------------------------
// Compile-Time-Specialized Persistent-SMEM Tensor-Core Forward Kernels
// -----------------------------------------------------------------------------
{kernels_str}

// -----------------------------------------------------------------------------
// Model Tag Adapter for SpinorGpuEvaluator<Model>
// -----------------------------------------------------------------------------
struct Model {{
{model_methods_str}

  static constexpr bool   kChessFactorized   = {'true' if lay['chess_factorized'] else 'false'};
  static constexpr bool   kFuseEpilogue      = {'true' if lay['fuse_epilogue'] else 'false'};
  static constexpr int    kPolRank           = {g['pol_rank']};
  static constexpr int    kSplitCta          = {S};
  static constexpr int    kSplitMaxB         = {lay['split_max_b']};
  static constexpr size_t kCoopBytesPerBoard = {lay['coop_bytes']}u;

  static constexpr const char* Tag() noexcept {{ return kTag; }}
  static constexpr EvalSpec MakeEvalSpec(int max_batch) noexcept {{
    EvalSpec s{{}};
    s.game_id     = kGameId;
    s.policy_mode = kPolicyMode;
    s.promo_mode  = kPromoMode;
    s.R           = kR;
    s.C           = kC;
    s.N           = kN;
    s.C_in        = kCIn;
    s.n_actions   = kNActions;
    s.n_promo     = kNPromo;
    s.pol_rank    = (kPolicyMode == kPolicyBilinear) ? kPolRank : 0;
    s.max_batch   = max_batch;
    return s;
  }}
  static constexpr size_t Ups0FloatsPerBoard(bool use_int8) noexcept {{
    return use_int8 ? kUps0FloatsPerBoardINT8 : kUps0FloatsPerBoardFP16;
  }}
  static constexpr size_t Ups0FloatsPerBoardFP8() noexcept {{
    return kUps0FloatsPerBoardFP8;
  }}
  static constexpr size_t Ups0FloatsPerBoardFP8TC() noexcept {{
    return kUps0FloatsPerBoardFP8TC;
  }}
  static constexpr size_t SmemBytes(bool use_int8) noexcept {{
    return use_int8 ? kSmemINT8 : kSmemFP16;
  }}
  static constexpr size_t SmemBytesFP8() noexcept {{ return kSmemFP8; }}
  static constexpr size_t SmemBytesFP8TC() noexcept {{ return kSmemFP8TC; }}
  static constexpr int Tier(bool use_int8) noexcept {{
    return use_int8 ? kTierINT8 : kTierFP16;
  }}
  static constexpr int TierFP8() noexcept {{ return kTierFP8; }}
  static constexpr int TierFP8TC() noexcept {{ return kTierFP8TC; }}
}};

}}  // namespace {tag}
}}  // namespace ptx
}}  // namespace spinor_turbo
"""
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(header)

    meta = {
        "tag": tag,
        "ckpt_basename": os.path.basename(ckpt_path),
        "out_header": os.path.basename(out_path),
        "header_bytes": os.path.getsize(out_path),
        "arch": lay["arch"],
        "arch_optin_bytes": lay["arch_optin_bytes"],
        "regime": "RegimeA_SingleCtaPersistentSmem",
        "precisions": prec_list,
        "geometry": {
            "R": g["R"], "C": g["C"], "N": N,
            "Rm": g["Rm"], "Cm": g["Cm"], "Nm": g["Nm"],
            "C_in": g["C_in"], "policy_mode": g["policy_mode"],
            "promo_mode": promo_mode,
            "pol_rank": g["pol_rank"],
            "n_actions": g["n_actions"], "n_promo": g["n_promo"],
        },
        "topology": {
            "format": ir.get("format", "mgv3"),
            "H": H, "D": D, "d_hid": dh, "K": w["K"], "Km": w["Km"],
            "k_halves": kh, "use_vcycle": bool(w["use_vcycle"]),
            "n_frozen": len(ir["frozen"]), "has_cand": ir["cand"] is not None,
            "mlp_groups": G, "mlp_cross_rank": r_c,
            "tether_mode": tether_mode, "tether_rank": tether_rank,
            "erel_rank": w.get("erel_rank", 0),
            "val_head_mode": val_head_mode, "val_hid": val_hid,
            "pool_centered_sym": bool(w.get("pool_centered_sym", False)),
        },
        "fusions": {
            "split_cta": S,
            "split_max_b": lay["split_max_b"],
            "coop_bytes_per_board": lay["coop_bytes"],
            "fuse_epilogue": lay["fuse_epilogue"],
            "chess_factorized": lay["chess_factorized"],
        },
        "layout": {
            "block_threads": lay["block_threads"],
            "num_warps": lay["num_warps"],
            "warps_m": lay["warps_m"],
            "warps_n": lay["warps_n"],
            "hoist_a": lay["hoist_a"],
            "ex2_mode": lay["ex2_mode"],
            "req_min_blocks": lay["req_min_blocks"],
            "fp16": {
                "tier": lay["p2_f16"]["tier"],
                "smem_bytes": lay["smem_f16"],
                "smem_bytes_split": lay["smem_f16_sp"],
                "tier_split": lay["p2_f16_sp"]["tier"],
                "erel_in_smem": lay["p2_f16"]["erel_in_smem"],
                "ups0_floats_per_board": ups0_f16,
            },
            "int8": {
                "tier": lay["p2_i8"]["tier"],
                "smem_bytes": lay["smem_i8"],
                "smem_bytes_split": lay["smem_i8_sp"],
                "tier_split": lay["p2_i8_sp"]["tier"],
                "erel_in_smem": lay["p2_i8"]["erel_in_smem"],
                "ups0_floats_per_board": ups0_i8,
            },
            "fp8": {
                "tier": lay["p2_i8"]["tier"],
                "smem_bytes": lay["smem_i8"],
                "smem_bytes_split": lay["smem_i8_sp"],
                "tier_split": lay["p2_i8_sp"]["tier"],
                "erel_in_smem": lay["p2_i8"]["erel_in_smem"],
                "ups0_floats_per_board": ups0_i8,
            },
            "fp8_tc": {
                "tier": lay["p2_fp8tc"]["tier"],
                "smem_bytes": lay["smem_fp8tc"],
                "smem_bytes_split": lay["smem_fp8tc_sp"],
                "tier_split": lay["p2_fp8tc_sp"]["tier"],
                "erel_in_smem": lay["p2_fp8tc"]["erel_in_smem"],
                "ups0_floats_per_board": ups0_fp8tc,
            },
        },
        "roofline": roof,
    }
    if meta_json:
        mp = os.path.dirname(os.path.abspath(meta_json))
        if mp:
            os.makedirs(mp, exist_ok=True)
        with open(meta_json, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2)

    if not quiet:
        print(
            f"[spinor_codegen_ptx] Generated {out_path} ({meta['header_bytes']/1024.0:.1f} KiB) | "
            f"{tag} [{','.join(prec_list)}]: {g['R']}x{g['C']} C_in={g['C_in']} H={H} D={D} dh={dh} "
            f"K={w['K']}/kh={kh} Km={w['Km']} vc={int(w['use_vcycle'])} g={len(ir['frozen'])} | "
            f"blk={lay['block_threads']}T ({lay['warps_m']}x{lay['warps_n']}) "
            f"split={S} epil={int(lay['fuse_epilogue'])} fact={int(lay['chess_factorized'])} | "
            f"SMEM FP16={lay['smem_f16']}B(T{lay['p2_f16']['tier']}) 8bit={lay['smem_i8']}B(T{lay['p2_i8']['tier']}) "
            f"FP8TC={lay['smem_fp8tc']}B(T{lay['p2_fp8tc']['tier']})"
        )
    return meta


# =============================================================================
# 10. SpinorFlow v3 :: General Fusion Plan (`spinorflow.v3.fused_plan`) ->
#                      Zero-Spill sm_89 Inline-PTX Code Generator (`--plan`)
# =============================================================================
V3_SUPPORTED_OPS = {
    "INPUT_STEM_BUILD",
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


def _v3_c_ident(name: str) -> str:
    out = []
    for ch in str(name):
        out.append(ch if (ch.isalnum() or ch == "_") else "_")
    s = "".join(out)
    if not s or s[0].isdigit():
        s = "t_" + s
    return s


def _v3_fmt_f32(v: float) -> str:
    fv = u32_to_float(float_to_u32(float(v)))
    if fv == 0.0:
        return "0.0f"
    s = f"{fv:.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _v3_ceil16(x: int) -> int:
    return ((int(x) + 15) // 16) * 16


def _v3_ceil32(x: int) -> int:
    return ((int(x) + 31) // 32) * 32


def validate_v3_fused_plan(plan: Dict, arch: str = "sm_89") -> Dict:
    """Validate hardware bounds, DCE pruning, and IR graph references for any v3 fused plan."""
    schema = str(plan.get("schema_version", ""))
    if not schema.startswith("spinorflow.v3"):
        raise ValueError(f"Unsupported fused plan schema_version={schema!r} (expected spinorflow.v3.*)")
    if arch not in ARCH_SMEM_PROFILES:
        raise ValueError(f"Unsupported target arch={arch!r}")

    smem_info = plan.get("smem_coloring", {})
    total_smem = int(smem_info.get("total_smem_bytes", 0))
    optin_cap = int(ARCH_SMEM_PROFILES[arch]["optin_bytes"])
    if total_smem > optin_cap:
        raise ValueError(f"Planned SMEM {total_smem} B exceeds {arch} opt-in cap {optin_cap} B")

    cmem_info = plan.get("cmem_layout", {})
    total_cmem = int(cmem_info.get("total_cmem_bytes", 0))
    if total_cmem > 65536:
        raise ValueError(f"Planned cmem {total_cmem} B exceeds 65,536 B constant bank cap")

    ops_list = plan.get("graph_ir", {}).get("ops", [])
    ops_by_id: Dict[str, Dict] = {}
    for op in ops_list:
        oid = str(op["id"])
        kind = str(op["op"])
        if kind not in V3_SUPPORTED_OPS:
            raise ValueError(f"Unsupported v3 FusionOpKind {kind!r} on op {oid!r}")
        ops_by_id[oid] = op

    dce_obj = plan.get("dce", {})
    dce_ids = set(str(x) for x in dce_obj.get("removed_ops", []))
    for item in plan.get("dce_removed", []):
        dce_ids.add(str(item["id"] if isinstance(item, dict) else item))
    for oid, op in ops_by_id.items():
        if op["op"] == "AUX_DISCARD_HEAD":
            dce_ids.add(oid)

    dce_weight_names = set(str(x) for x in dce_obj.get("removed_weights", []))
    dce_weight_bytes = int(dce_obj.get("saved_bytes", 0))

    weights_by_name: Dict[str, Dict] = {}
    live_weights: List[Dict] = []
    for w in plan.get("weight_manifest", []):
        wname = str(w["name"])
        if w.get("is_aux_dce", False) or w.get("is_aux_only", False) or wname in dce_weight_names:
            continue
        weights_by_name[wname] = w
        live_weights.append(w)

    bufs_by_name: Dict[str, Dict] = {}
    for b in smem_info.get("buffers", []):
        bufs_by_name[str(b["name"])] = b

    for grp in plan.get("fusion_groups", []):
        for oid in grp.get("op_ids", []):
            if str(oid) not in ops_by_id:
                raise ValueError(f"FusionGroup op_id {oid!r} missing from graph_ir.ops")
    for op in ops_list:
        if op["op"] == "COUPLED_FIXED_POINT_LOOP":
            for st in op.get("attrs", {}).get("stages", []):
                for oid in st.get("body_op_ids", []):
                    if str(oid) not in ops_by_id:
                        raise ValueError(f"Coupled loop stage op_id {oid!r} missing from graph_ir.ops")

    return {
        "total_smem_bytes": total_smem,
        "total_cmem_bytes": total_cmem,
        "ops_by_id": ops_by_id,
        "dce_ids": dce_ids,
        "dce_weight_bytes": dce_weight_bytes,
        "weights_by_name": weights_by_name,
        "live_weights": live_weights,
        "bufs_by_name": bufs_by_name,
    }


def _v3_effective_deq_mode(w: Dict, deq_mode: str) -> str:
    """Resolve weight MMA load mode: NF3_G16_U8 | NF3_G16 | NF4_G32 | ROW_I8 | FP16."""
    quant = str(w.get("quant", "FP16")).upper()
    if deq_mode in ("fp16", "l2_fp16"):
        return "FP16"
    in_reg = bool(w.get("in_reg_dequant", False))
    if deq_mode == "in_reg" or in_reg:
        if quant in ("NF3_G16_U8", "NF3_LM_G16_U8"):
            return "NF3_G16_U8"
        if quant in ("NF3_G16", "NF4_G32", "ROW_I8"):
            return quant
    return "FP16"


def _v3_emit_mma_b_load(
    w: Dict,
    deq_mode: str,
    row_expr: str,
    k0_expr: str,
    cols_or_pad: int,
    t4_expr: str,
    b0_var: str,
    b1_var: str,
    w_prefix: str = "W.",
) -> str:
    """Emit inline-PTX register load of MMA m16n8k16 B-fragment (b0, b1) for ANY quant format."""
    fld = _v3_c_ident(w["name"])
    eff = _v3_effective_deq_mode(w, deq_mode)
    lut_id = _v3_c_ident(str(w.get("lut_id", eff.lower())))
    real_cols = int(w.get("cols", cols_or_pad))
    if eff == "NF3_G16_U8":
        return f"LoadMmaB_NF3_G16_U8<{real_cols}>({w_prefix}{fld}_q64, {w_prefix}{fld}_sT255, c_lut_{lut_id}, {row_expr}, {k0_expr}, {t4_expr}, {b0_var}, {b1_var});"
    if eff == "NF3_G16":
        return f"LoadMmaB_NF3_G16<{real_cols}>({w_prefix}{fld}_q64, c_lut_{lut_id}, {row_expr}, {k0_expr}, {t4_expr}, {b0_var}, {b1_var});"
    if eff == "NF4_G32":
        return f"LoadMmaB_NF4_G32<{real_cols}>({w_prefix}{fld}_q4, {w_prefix}{fld}_sc, c_lut_{lut_id}, {row_expr}, {k0_expr}, {t4_expr}, {b0_var}, {b1_var});"
    if eff == "ROW_I8":
        return f"LoadMmaB_ROW_I8<{real_cols}>({w_prefix}{fld}_i8, {w_prefix}{fld}_sc, {row_expr}, {k0_expr}, {t4_expr}, {b0_var}, {b1_var});"
    return f"LoadMmaB_FP16({w_prefix}{fld}_h, {row_expr}, {k0_expr}, {cols_or_pad}, {t4_expr}, {b0_var}, {b1_var});"


def _v3_f32_ref(name: str, cmem_names: set, weights_by_name: Dict[str, Dict]) -> str:
    cid = _v3_c_ident(name)
    if name in cmem_names:
        return f"c_bank.{cid}"
    if name in weights_by_name:
        return f"W.{cid}_f"
    return f"W.{cid}_f"


def _v3_emit_primitives_and_luts(tag: str, plan: Dict, val_info: Dict, arch: str, deq_mode: str) -> List[str]:
    gpu_sch = plan.get("gpu_schedule", plan.get("tile_schedule", {}).get(arch, {}))
    blk_t = int(gpu_sch.get("block_threads", 256))
    num_warps = blk_t // 32
    board = plan.get("board", plan.get("geometry", {}))
    R = int(board.get("R", 11))
    C = int(board.get("C", 11))
    N = int(board.get("N", R * C))
    pool = plan.get("pool_layout", {})
    state_ch = int(pool.get("total_state_ch", 0))
    smem_bytes = val_info["total_smem_bytes"]
    cmem_bytes = val_info["total_cmem_bytes"]
    dce_ops = len(val_info["dce_ids"])
    dce_wbytes = val_info["dce_weight_bytes"]
    live_wc = len(val_info["live_weights"])

    L: List[str] = []
    L.append("#pragma once")
    L.append("// =============================================================================")
    L.append(f"// SpinorFlow v3 :: General Fusion Plan -> Zero-Spill {arch} Inline-PTX Header")
    L.append(f"//   Namespace    : {tag}")
    L.append(f"//   Model Name   : {plan.get('model_name', tag)} (format={plan.get('format_tag', 'generic')})")
    L.append(f"//   Geometry     : {R}x{C} (N={N}) | Block={blk_t}T ({num_warps} warps) | DeqMode={deq_mode}")
    L.append(f"//   Resources    : SMEM={smem_bytes} B (<= {ARCH_SMEM_PROFILES[arch]['optin_bytes']} B) | cmem={cmem_bytes} B (<= 65536 B)")
    L.append(f"//   DCE Pruned   : {dce_ops} dead op(s), {dce_wbytes} B aux weights eliminated (0 runtime cost)")
    L.append("// =============================================================================")
    L.append("#include <cuda_fp16.h>")
    L.append("#include <cuda_runtime.h>")
    L.append("#include <algorithm>")
    L.append("#include <cmath>")
    L.append("#include <cstdint>")
    L.append("#include <cstring>")
    L.append("#include <stdexcept>")
    L.append("#include <string>")
    L.append("#include <vector>")
    L.append("")
    L.append(f"namespace {tag} {{")
    L.append("")
    L.append(f"static constexpr int kBoardR            = {R};")
    L.append(f"static constexpr int kBoardC            = {C};")
    L.append(f"static constexpr int kBoardN            = {N};")
    L.append(f"static constexpr int kBlockThreads      = {blk_t};")
    L.append(f"static constexpr int kNumWarps          = {num_warps};")
    L.append(f"static constexpr int kPlannedSmemBytes  = {smem_bytes};")
    L.append(f"static constexpr int kPlannedCmemBytes  = {cmem_bytes};")
    L.append(f"static constexpr int kDceRemovedOps     = {dce_ops};")
    L.append(f"static constexpr int kDceRemovedBytes   = {dce_wbytes};")
    L.append(f"static constexpr int kLiveWeightCount   = {live_wc};")
    L.append(f"static constexpr int kPoolStateChannels = {state_ch};")
    L.append(f"static constexpr int kMaxSmemOptin      = {ARCH_SMEM_PROFILES[arch]['optin_bytes']};")
    L.append("static constexpr float kInvSqrt2        = 0.70710678118654752440f;")
    L.append("static constexpr float kLog2E           = 1.44269504088896340736f;")
    L.append("static_assert(kPlannedSmemBytes <= kMaxSmemOptin, \"Planned SMEM exceeds target opt-in cap\");")
    L.append("static_assert(kPlannedCmemBytes <= 65536, \"Planned cmem exceeds 64 KiB hardware constant bank\");")
    L.append("")

    # Table-driven quantization LUTs directly from plan["quant_luts"]
    quant_luts = plan.get("quant_luts", {})
    for lid, entry in quant_luts.items():
        vals = entry.get("values", []) if isinstance(entry, dict) else list(entry)
        if not vals:
            continue
        cid = _v3_c_ident(lid)
        arr_s = ", ".join(_v3_fmt_f32(float(x)) for x in vals)
        L.append(f"__device__ __constant__ float c_lut_{cid}[{len(vals)}] = {{ {arr_s} }};")
        L.append(f"static constexpr float kHostLut_{cid}[{len(vals)}] = {{ {arr_s} }};")
    L.append("")

    # Architecture-guarded sm_89 inline-PTX primitives + portable fallback
    L.append("#define SPINOR_V3_CUDA_CHECK(expr) \\")
    L.append("  do { cudaError_t e__ = (expr); if (e__ != cudaSuccess) { \\")
    L.append("    throw std::runtime_error(std::string(\"CUDA error: \") + cudaGetErrorString(e__)); } } while (0)")
    L.append("")
    L.append("__device__ __forceinline__ float FastRsqrt(float x) {")
    L.append("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(SPINOR_PTX_PORTABLE_FALLBACK)")
    L.append("  float y; asm(\"rsqrt.approx.f32 %0, %1;\" : \"=f\"(y) : \"f\"(x)); return y;")
    L.append("#else")
    L.append("  return rsqrtf(x);")
    L.append("#endif")
    L.append("}")
    L.append("")
    L.append("__device__ __forceinline__ float FastTanh(float x) {")
    L.append("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(SPINOR_PTX_PORTABLE_FALLBACK)")
    L.append("  float y; asm(\"tanh.approx.f32 %0, %1;\" : \"=f\"(y) : \"f\"(x)); return y;")
    L.append("#else")
    L.append("  return tanhf(x);")
    L.append("#endif")
    L.append("}")
    L.append("")
    L.append("__device__ __forceinline__ float FastExp2(float x) {")
    L.append("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(SPINOR_PTX_PORTABLE_FALLBACK)")
    L.append("  float y; asm(\"ex2.approx.ftz.f32 %0, %1;\" : \"=f\"(y) : \"f\"(x)); return y;")
    L.append("#else")
    L.append("  return exp2f(x);")
    L.append("#endif")
    L.append("}")
    L.append("")
    L.append("__device__ __forceinline__ float SigmoidDev(float x) { return 1.0f / (1.0f + expf(-x)); }")
    L.append("__device__ __forceinline__ float SiluDev(float x) { return x / (1.0f + expf(-x)); }")
    L.append("__device__ __forceinline__ float4 LdF4(const float* p) { return *reinterpret_cast<const float4*>(p); }")
    L.append("__device__ __forceinline__ void StF4(float* p, float4 v) { *reinterpret_cast<float4*>(p) = v; }")
    L.append("__device__ __forceinline__ void Fma4(float4& a, float w, float4 x) {")
    L.append("  a.x = fmaf(w, x.x, a.x); a.y = fmaf(w, x.y, a.y); a.z = fmaf(w, x.z, a.z); a.w = fmaf(w, x.w, a.w);")
    L.append("}")
    L.append("__device__ __forceinline__ uint32_t PackH2(float lo, float hi) {")
    L.append("  const __half2 h = __floats2half2_rn(lo, hi); return *reinterpret_cast<const uint32_t*>(&h);")
    L.append("}")
    L.append("__device__ __forceinline__ uint32_t PackH2Clamp(float lo, float hi) {")
    L.append("  return PackH2(fminf(fmaxf(lo, -65000.0f), 65000.0f), fminf(fmaxf(hi, -65000.0f), 65000.0f));")
    L.append("}")
    L.append("__device__ __forceinline__ float2 UnpackH2(uint32_t u) {")
    L.append("  return __half22float2(*reinterpret_cast<const __half2*>(&u));")
    L.append("}")
    L.append("__device__ __forceinline__ uint32_t HAdd2U32(uint32_t a, uint32_t b) {")
    L.append("  const __half2 r = __hadd2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));")
    L.append("  return *reinterpret_cast<const uint32_t*>(&r);")
    L.append("}")
    L.append("__device__ __forceinline__ uint32_t HSub2U32(uint32_t a, uint32_t b) {")
    L.append("  const __half2 r = __hsub2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));")
    L.append("  return *reinterpret_cast<const uint32_t*>(&r);")
    L.append("}")
    L.append("__device__ __forceinline__ int SwizH2(int row, int col_h2) { return col_h2 ^ (row & 4); }")
    L.append("__device__ __forceinline__ int SwizH(int row, int col) { return col ^ ((row & 4) << 1); }")
    L.append("__device__ __forceinline__ int SwizVH2(int d, int j_h2) { return j_h2 ^ ((d & 7) << 2); }")
    L.append("__device__ __forceinline__ int SwizVH(int d, int j) { return j ^ ((d & 7) << 3); }")
    L.append("__device__ __forceinline__ void LoadMmaASwiz(")
    L.append("    const __half* base, int stride_h2, int sq0, int k0_h2, int gid_m, int tg_m,")
    L.append("    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {")
    L.append("  const uint32_t* u32 = reinterpret_cast<const uint32_t*>(base);")
    L.append("  const int r0 = sq0 + gid_m, r1 = r0 + 8, sw = gid_m & 4;")
    L.append("  const int c0 = k0_h2 + (tg_m ^ sw), c1 = k0_h2 + ((tg_m + 4) ^ sw);")
    L.append("  a0 = u32[r0 * stride_h2 + c0]; a1 = u32[r1 * stride_h2 + c0];")
    L.append("  a2 = u32[r0 * stride_h2 + c1]; a3 = u32[r1 * stride_h2 + c1];")
    L.append("}")
    L.append("")
    L.append("__device__ __forceinline__ void PtxMmaM16N8K16(")
    L.append("    float& d0, float& d1, float& d2, float& d3,")
    L.append("    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,")
    L.append("    uint32_t b0, uint32_t b1) {")
    L.append("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(SPINOR_PTX_PORTABLE_FALLBACK)")
    L.append("  asm volatile(")
    L.append("      \"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \"")
    L.append("      \"{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\\n\"")
    L.append("      : \"+f\"(d0), \"+f\"(d1), \"+f\"(d2), \"+f\"(d3)")
    L.append("      : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"r\"(b0), \"r\"(b1));")
    L.append("#else")
    L.append("  // Portable warp-shuffle HMMA m16n8k16 emulation (never silent no-op).")
    L.append("  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;")
    L.append("  const uint32_t mask = 0xFFFFFFFFu;")
    L.append("  for (int kq = 0; kq < 4; ++kq) {")
    L.append("    const float2 a0_f = __half22float2(*reinterpret_cast<const __half2*>(&a0));")
    L.append("    const float2 a1_f = __half22float2(*reinterpret_cast<const __half2*>(&a1));")
    L.append("    const float2 a2_f = __half22float2(*reinterpret_cast<const __half2*>(&a2));")
    L.append("    const float2 a3_f = __half22float2(*reinterpret_cast<const __half2*>(&a3));")
    L.append("    const float2 b0_f = __half22float2(*reinterpret_cast<const __half2*>(&b0));")
    L.append("    const float2 b1_f = __half22float2(*reinterpret_cast<const __half2*>(&b1));")
    L.append("    const int la = (g << 2) | kq;")
    L.append("    const float a00 = __shfl_sync(mask, a0_f.x, la), a01 = __shfl_sync(mask, a0_f.y, la);")
    L.append("    const float a10 = __shfl_sync(mask, a1_f.x, la), a11 = __shfl_sync(mask, a1_f.y, la);")
    L.append("    const float a20 = __shfl_sync(mask, a2_f.x, la), a21 = __shfl_sync(mask, a2_f.y, la);")
    L.append("    const float a30 = __shfl_sync(mask, a3_f.x, la), a31 = __shfl_sync(mask, a3_f.y, la);")
    L.append("    const int lb0 = ((2 * t) << 2) | kq, lb1 = ((2 * t + 1) << 2) | kq;")
    L.append("    const float b00 = __shfl_sync(mask, b0_f.x, lb0), b01 = __shfl_sync(mask, b0_f.y, lb0);")
    L.append("    const float b10 = __shfl_sync(mask, b1_f.x, lb0), b11 = __shfl_sync(mask, b1_f.y, lb0);")
    L.append("    const float c00 = __shfl_sync(mask, b0_f.x, lb1), c01 = __shfl_sync(mask, b0_f.y, lb1);")
    L.append("    const float c10 = __shfl_sync(mask, b1_f.x, lb1), c11 = __shfl_sync(mask, b1_f.y, lb1);")
    L.append("    d0 += a00 * b00 + a01 * b01 + a20 * b10 + a21 * b11;")
    L.append("    d1 += a00 * c00 + a01 * c01 + a20 * c10 + a21 * c11;")
    L.append("    d2 += a10 * b00 + a11 * b01 + a30 * b10 + a31 * b11;")
    L.append("    d3 += a10 * c00 + a11 * c01 + a30 * c10 + a31 * c11;")
    L.append("  }")
    L.append("#endif")
    L.append("}")
    L.append("")
    L.append("// Table-Driven In-Register Mixed-Quant MMA B-Tile Loaders (NF3_G16, NF4_G32, ROW_I8, FP16)")
    L.append("__device__ __forceinline__ void LoadMmaB_FP16(")
    L.append("    const __half* __restrict__ W, int row, int k0, int K_pad, int t4, uint32_t& b0, uint32_t& b1) {")
    L.append("  const __half* wr = W + size_t(row) * K_pad + k0;")
    L.append("  b0 = __ldg(reinterpret_cast<const uint32_t*>(wr + 2 * t4));")
    L.append("  b1 = __ldg(reinterpret_cast<const uint32_t*>(wr + 8 + 2 * t4));")
    L.append("}")
    L.append("")
    L.append("// NF3_G16_U8: double-quantized 1 uint64_t per 16 weights (bits[0..47]=16x3b LSB, bits[48..55]=u8 sub-scale) + s_T/255!")
    L.append("// Zero branches when qg==0 (0*lut==0); 1 single 64-bit __ldg per K=16 MMA tile, 0.000e+00 bit-parity!")
    L.append("template <int kCols>")
    L.append("__device__ __forceinline__ void LoadMmaB_NF3_G16_U8(")
    L.append("    const uint64_t* __restrict__ W_q64, float s_T_div255, const float* __restrict__ lut,")
    L.append("    int row, int k0, int t4, uint32_t& b0, uint32_t& b1) {")
    L.append("  if constexpr ((kCols & 15) == 0) {")
    L.append("    const uint64_t word = __ldg(W_q64 + ((size_t(row) * kCols + k0) >> 4));")
    L.append("    const float s = float(static_cast<uint32_t>(word >> 48) & 0xFFu) * s_T_div255;")
    L.append("    const int sh0 = 6 * t4;")
    L.append("    b0 = PackH2(lut[static_cast<int>((word >> sh0) & 7ULL)] * s,")
    L.append("                lut[static_cast<int>((word >> (sh0 + 3)) & 7ULL)] * s);")
    L.append("    b1 = PackH2(lut[static_cast<int>((word >> (24 + sh0)) & 7ULL)] * s,")
    L.append("                lut[static_cast<int>((word >> (27 + sh0)) & 7ULL)] * s);")
    L.append("  } else {")
    L.append("    const size_t e0 = size_t(row) * kCols + k0;")
    L.append("    const uint64_t w0 = __ldg(W_q64 + (e0 >> 4));")
    L.append("    const float s0 = float(static_cast<uint32_t>(w0 >> 48) & 0xFFu) * s_T_div255;")
    L.append("    const int sh0 = ((static_cast<int>(e0 >> 3) & 1) ? 24 : 0) + 6 * t4;")
    L.append("    b0 = PackH2(lut[static_cast<int>((w0 >> sh0) & 7ULL)] * s0,")
    L.append("                lut[static_cast<int>((w0 >> (sh0 + 3)) & 7ULL)] * s0);")
    L.append("    if (k0 + 8 < kCols) {")
    L.append("      const size_t e1 = e0 + 8;")
    L.append("      const uint64_t w1 = __ldg(W_q64 + (e1 >> 4));")
    L.append("      const float s1 = float(static_cast<uint32_t>(w1 >> 48) & 0xFFu) * s_T_div255;")
    L.append("      const int sh1 = ((static_cast<int>(e1 >> 3) & 1) ? 24 : 0) + 6 * t4;")
    L.append("      b1 = PackH2(lut[static_cast<int>((w1 >> sh1) & 7ULL)] * s1,")
    L.append("                  lut[static_cast<int>((w1 >> (sh1 + 3)) & 7ULL)] * s1);")
    L.append("    } else { b1 = 0u; }")
    L.append("  }")
    L.append("}")
    L.append("")
    L.append("// NF3_G16: 1 uint64_t per 16 weights (bits[0..47]=16x3-bit LSB indices, bits[48..63]=FP16 scale)")
    L.append("// Supports BOTH row-aligned (kCols%16==0 -> 1 __ldg) AND flat-grouped (kCols%8==0 -> 2 __ldg) with 0 bit loss!")
    L.append("template <int kCols>")
    L.append("__device__ __forceinline__ void LoadMmaB_NF3_G16(")
    L.append("    const uint64_t* __restrict__ W_q64, const float* __restrict__ lut,")
    L.append("    int row, int k0, int t4, uint32_t& b0, uint32_t& b1) {")
    L.append("  if constexpr ((kCols & 15) == 0) {")
    L.append("    const uint64_t word = __ldg(W_q64 + ((size_t(row) * kCols + k0) >> 4));")
    L.append("    const uint16_t s16 = static_cast<uint16_t>(word >> 48);")
    L.append("    const float s = __half2float(*reinterpret_cast<const __half*>(&s16));")
    L.append("    const int sh0 = 6 * t4;")
    L.append("    const int q0 = static_cast<int>((word >> sh0) & 7ULL);")
    L.append("    const int q1 = static_cast<int>((word >> (sh0 + 3)) & 7ULL);")
    L.append("    const int q2 = static_cast<int>((word >> (24 + sh0)) & 7ULL);")
    L.append("    const int q3 = static_cast<int>((word >> (27 + sh0)) & 7ULL);")
    L.append("    b0 = PackH2(lut[q0] * s, lut[q1] * s);")
    L.append("    b1 = PackH2(lut[q2] * s, lut[q3] * s);")
    L.append("  } else {")
    L.append("    const size_t e0 = size_t(row) * kCols + k0;")
    L.append("    const uint64_t w0 = __ldg(W_q64 + (e0 >> 4));")
    L.append("    const uint16_t s0_16 = static_cast<uint16_t>(w0 >> 48);")
    L.append("    const float s0 = __half2float(*reinterpret_cast<const __half*>(&s0_16));")
    L.append("    const int sh0 = ((static_cast<int>(e0 >> 3) & 1) ? 24 : 0) + 6 * t4;")
    L.append("    b0 = PackH2(lut[static_cast<int>((w0 >> sh0) & 7ULL)] * s0,")
    L.append("                lut[static_cast<int>((w0 >> (sh0 + 3)) & 7ULL)] * s0);")
    L.append("    if (k0 + 8 < kCols) {")
    L.append("      const size_t e1 = e0 + 8;")
    L.append("      const uint64_t w1 = __ldg(W_q64 + (e1 >> 4));")
    L.append("      const uint16_t s1_16 = static_cast<uint16_t>(w1 >> 48);")
    L.append("      const float s1 = __half2float(*reinterpret_cast<const __half*>(&s1_16));")
    L.append("      const int sh1 = ((static_cast<int>(e1 >> 3) & 1) ? 24 : 0) + 6 * t4;")
    L.append("      b1 = PackH2(lut[static_cast<int>((w1 >> sh1) & 7ULL)] * s1,")
    L.append("                  lut[static_cast<int>((w1 >> (sh1 + 3)) & 7ULL)] * s1);")
    L.append("    } else { b1 = 0u; }")
    L.append("  }")
    L.append("}")
    L.append("")
    L.append("// NF4_G32: 16 bytes (lo/hi nibbles) + 1 FP16 scale per 32 weights (flat-grouped, exact 0 bit loss for any kCols%8==0!)")
    L.append("template <int kCols>")
    L.append("__device__ __forceinline__ void LoadMmaB_NF4_G32(")
    L.append("    const uint8_t* __restrict__ W_q4, const __half* __restrict__ W_sc, const float* __restrict__ lut,")
    L.append("    int row, int k0, int t4, uint32_t& b0, uint32_t& b1) {")
    L.append("  if constexpr ((kCols & 31) == 0) {")
    L.append("    const size_t elem = size_t(row) * kCols + k0;")
    L.append("    const size_t g_idx = elem >> 5;")
    L.append("    const float s = __half2float(__ldg(W_sc + g_idx));")
    L.append("    const size_t boff = (elem >> 1) + t4;")
    L.append("    const uint8_t by0 = __ldg(W_q4 + boff);")
    L.append("    const uint8_t by1 = __ldg(W_q4 + boff + 4);")
    L.append("    b0 = PackH2(lut[by0 & 15] * s, lut[by0 >> 4] * s);")
    L.append("    b1 = PackH2(lut[by1 & 15] * s, lut[by1 >> 4] * s);")
    L.append("  } else {")
    L.append("    const size_t e0 = size_t(row) * kCols + k0;")
    L.append("    const float s0 = __half2float(__ldg(W_sc + (e0 >> 5)));")
    L.append("    const uint8_t by0 = __ldg(W_q4 + (e0 >> 1) + t4);")
    L.append("    b0 = PackH2(lut[by0 & 15] * s0, lut[by0 >> 4] * s0);")
    L.append("    if (k0 + 8 < kCols) {")
    L.append("      const size_t e1 = e0 + 8;")
    L.append("      const float s1 = __half2float(__ldg(W_sc + (e1 >> 5)));")
    L.append("      const uint8_t by1 = __ldg(W_q4 + (e1 >> 1) + t4);")
    L.append("      b1 = PackH2(lut[by1 & 15] * s1, lut[by1 >> 4] * s1);")
    L.append("    } else { b1 = 0u; }")
    L.append("  }")
    L.append("}")
    L.append("")
    L.append("// ROW_I8: 1 FP16 scale per row + signed int8 weights")
    L.append("template <int kCols>")
    L.append("__device__ __forceinline__ void LoadMmaB_ROW_I8(")
    L.append("    const int8_t* __restrict__ W_i8, const __half* __restrict__ W_sc,")
    L.append("    int row, int k0, int t4, uint32_t& b0, uint32_t& b1) {")
    L.append("  const float s = __half2float(__ldg(W_sc + row));")
    L.append("  const int8_t* wr = W_i8 + size_t(row) * kCols + k0;")
    L.append("  b0 = PackH2(float(__ldg(wr + 2 * t4)) * s, float(__ldg(wr + 2 * t4 + 1)) * s);")
    L.append("  if (k0 + 8 < kCols) {")
    L.append("    b1 = PackH2(float(__ldg(wr + 8 + 2 * t4)) * s, float(__ldg(wr + 8 + 2 * t4 + 1)) * s);")
    L.append("  } else { b1 = 0u; }")
    L.append("}")
    L.append("")
    L.append("// Host quantization packers (exact flat-grouped bit-parity with in-register MMA loaders)")
    L.append("inline std::vector<uint64_t> PackFp32ToNf3G16U8U64(")
    L.append("    const float* src, int numel, const float* lut8, float& s_T_div255_out, int opt_steps = 4) {")
    L.append("  const int ng = (numel + 15) / 16;")
    L.append("  std::vector<uint64_t> out(size_t(ng), 0ULL);")
    L.append("  std::vector<float> s_opt(size_t(ng), 0.0f);")
    L.append("  float mid[7]; for (int i = 0; i < 7; ++i) mid[i] = 0.5f * (lut8[i] + lut8[i + 1]);")
    L.append("  float s_max = 0.0f;")
    L.append("  for (int g = 0; g < ng; ++g) {")
    L.append("    float v[16] = {}; float s = 0.0f;")
    L.append("    for (int i = 0; i < 16; ++i) {")
    L.append("      const int idx = g * 16 + i;")
    L.append("      v[i] = (idx < numel) ? src[idx] : 0.0f;")
    L.append("      s = std::max(s, std::fabs(v[i]));")
    L.append("    }")
    L.append("    for (int it = 0; it < opt_steps; ++it) {")
    L.append("      const float inv = 1.0f / std::max(s, 1e-7f);")
    L.append("      float num = 0.0f, den = 0.0f;")
    L.append("      for (int i = 0; i < 16; ++i) {")
    L.append("        int q = 0; while (q < 7 && v[i] * inv >= mid[q]) ++q;")
    L.append("        num += v[i] * lut8[q]; den += lut8[q] * lut8[q];")
    L.append("      }")
    L.append("      s = (den > 1e-12f) ? std::max(0.0f, num / den) : 0.0f;")
    L.append("    }")
    L.append("    s_opt[g] = s;")
    L.append("    s_max = std::max(s_max, s);")
    L.append("  }")
    L.append("  const float s_T = __half2float(__float2half_rn(std::max(s_max, 1e-7f)));")
    L.append("  s_T_div255_out = s_T * (1.0f / 255.0f);")
    L.append("  for (int g = 0; g < ng; ++g) {")
    L.append("    const float rf = (s_opt[g] / std::max(s_T, 1e-12f)) * 255.0f;")
    L.append("    const int qg = std::max(0, std::min(255, int(std::nearbyint(rf))));")
    L.append("    uint64_t word = uint64_t(qg & 0xFF) << 48;")
    L.append("    if (qg > 0) {")
    L.append("      const float inv = 1.0f / std::max(s_T_div255_out * float(qg), 1e-7f);")
    L.append("      for (int i = 0; i < 16; ++i) {")
    L.append("        const int idx = g * 16 + i;")
    L.append("        const float vi = (idx < numel) ? src[idx] : 0.0f;")
    L.append("        int q = 0; while (q < 7 && vi * inv >= mid[q]) ++q;")
    L.append("        word |= (uint64_t(q & 7) << (3 * i));")
    L.append("      }")
    L.append("    }")
    L.append("    out[g] = word;")
    L.append("  }")
    L.append("  return out;")
    L.append("}")
    L.append("")
    L.append("inline std::vector<uint64_t> PackFp32ToNf3G16U64(")
    L.append("    const float* src, int numel, const float* lut8, int opt_steps = 4) {")
    L.append("  const int ng = (numel + 15) / 16;")
    L.append("  std::vector<uint64_t> out(size_t(ng), 0ULL);")
    L.append("  float mid[7]; for (int i = 0; i < 7; ++i) mid[i] = 0.5f * (lut8[i] + lut8[i + 1]);")
    L.append("  for (int g = 0; g < ng; ++g) {")
    L.append("    float v[16] = {}; float s = 0.0f;")
    L.append("    for (int i = 0; i < 16; ++i) {")
    L.append("      const int idx = g * 16 + i;")
    L.append("      v[i] = (idx < numel) ? src[idx] : 0.0f;")
    L.append("      s = std::max(s, std::fabs(v[i]));")
    L.append("    }")
    L.append("    for (int it = 0; it < opt_steps; ++it) {")
    L.append("      const float inv = 1.0f / std::max(s, 1e-7f);")
    L.append("      float num = 0.0f, den = 0.0f;")
    L.append("      for (int i = 0; i < 16; ++i) {")
    L.append("        int q = 0; while (q < 7 && v[i] * inv >= mid[q]) ++q;")
    L.append("        num += v[i] * lut8[q]; den += lut8[q] * lut8[q];")
    L.append("      }")
    L.append("      s = (den > 1e-12f) ? std::max(0.0f, num / den) : 0.0f;")
    L.append("    }")
    L.append("    const __half sh = __float2half_rn(s); const float sd = __half2float(sh);")
    L.append("    uint16_t s16 = 0; std::memcpy(&s16, &sh, 2);")
    L.append("    uint64_t word = uint64_t(s16) << 48;")
    L.append("    if (sd > 0.0f) {")
    L.append("      const float inv = 1.0f / std::max(sd, 1e-7f);")
    L.append("      for (int i = 0; i < 16; ++i) {")
    L.append("        int q = 0; while (q < 7 && v[i] * inv >= mid[q]) ++q;")
    L.append("        word |= (uint64_t(q & 7) << (3 * i));")
    L.append("      }")
    L.append("    }")
    L.append("    out[g] = word;")
    L.append("  }")
    L.append("  return out;")
    L.append("}")
    L.append("")
    L.append("inline void PackFp32ToNf4G32(")
    L.append("    const float* src, int numel, const float* lut16,")
    L.append("    std::vector<uint8_t>& q4_out, std::vector<__half>& sc_out, int opt_steps = 4) {")
    L.append("  const int ng = (numel + 31) / 32;")
    L.append("  q4_out.assign(size_t(ng) * 16, 0u);")
    L.append("  sc_out.assign(size_t(ng), __float2half_rn(0.0f));")
    L.append("  float mid[15]; for (int i = 0; i < 15; ++i) mid[i] = 0.5f * (lut16[i] + lut16[i + 1]);")
    L.append("  for (int g = 0; g < ng; ++g) {")
    L.append("    float v[32] = {}; float s = 0.0f;")
    L.append("    for (int i = 0; i < 32; ++i) {")
    L.append("      const int idx = g * 32 + i;")
    L.append("      v[i] = (idx < numel) ? src[idx] : 0.0f;")
    L.append("      s = std::max(s, std::fabs(v[i]));")
    L.append("    }")
    L.append("    for (int it = 0; it < opt_steps; ++it) {")
    L.append("      const float inv = 1.0f / std::max(s, 1e-7f);")
    L.append("      float num = 0.0f, den = 0.0f;")
    L.append("      for (int i = 0; i < 32; ++i) {")
    L.append("        int q = 0; while (q < 15 && v[i] * inv >= mid[q]) ++q;")
    L.append("        num += v[i] * lut16[q]; den += lut16[q] * lut16[q];")
    L.append("      }")
    L.append("      s = (den > 1e-12f) ? std::max(0.0f, num / den) : 0.0f;")
    L.append("    }")
    L.append("    const __half sh = __float2half_rn(s); const float sd = __half2float(sh);")
    L.append("    sc_out[g] = sh;")
    L.append("    if (sd > 0.0f) {")
    L.append("      const float inv = 1.0f / std::max(sd, 1e-7f);")
    L.append("      for (int i = 0; i < 16; ++i) {")
    L.append("        int q0 = 0; while (q0 < 15 && v[2 * i] * inv >= mid[q0]) ++q0;")
    L.append("        int q1 = 0; while (q1 < 15 && v[2 * i + 1] * inv >= mid[q1]) ++q1;")
    L.append("        q4_out[size_t(g) * 16 + i] = static_cast<uint8_t>((q0 & 15) | ((q1 & 15) << 4));")
    L.append("      }")
    L.append("    }")
    L.append("  }")
    L.append("}")
    L.append("")
    L.append("inline std::vector<__half> PackFp32ToFp16Mat(const float* src, int rows, int cols, int k_pad) {")
    L.append("  std::vector<__half> out(size_t(rows) * k_pad, __float2half_rn(0.0f));")
    L.append("  for (int r = 0; r < rows; ++r)")
    L.append("    for (int c = 0; c < cols; ++c)")
    L.append("      out[size_t(r) * k_pad + c] = __float2half_rn(src[size_t(r) * cols + c]);")
    L.append("  return out;")
    L.append("}")
    L.append("")
    return L


def _v3_emit_structs(plan: Dict, val_info: Dict, deq_mode: str) -> Tuple[List[str], set]:
    """Emit ConstBank (cmem[3]) and DevWeights (L2) purely from plan manifests."""
    L: List[str] = []
    cmem_entries = plan.get("cmem_layout", {}).get("entries", [])
    cmem_names = set()

    L.append("struct alignas(16) ConstBank {")
    if not cmem_entries:
        L.append("  float _placeholder[4];")
    else:
        for e in cmem_entries:
            nm = str(e["name"])
            cmem_names.add(nm)
            cid = _v3_c_ident(nm)
            dt = str(e.get("dtype", "f32"))
            ctype = "float" if dt in ("f32", "float") else ("int32_t" if dt in ("i32", "int") else "uint8_t")
            cnt = max(1, int(e.get("count", 1)))
            L.append(f"  {ctype} {cid}[{cnt}];")
    L.append("};")
    L.append("static_assert(sizeof(ConstBank) <= 65536, \"ConstBank exceeds 64 KiB cmem[3]\");")
    L.append("__constant__ ConstBank c_bank;")
    L.append("")

    # Also detect matrix weights that use 2D MMA vs scalar/vector FP32 readout/SE matrices
    L.append("struct alignas(16) DevWeights {")
    for w in val_info["live_weights"]:
        nm = str(w["name"])
        if nm in cmem_names:
            continue
        cid = _v3_c_ident(nm)
        rows = int(w.get("rows", 1))
        cols = int(w.get("cols", 1))
        pad_c = int(w.get("pad_cols", _v3_ceil16(cols) if rows > 1 else cols))
        eff = _v3_effective_deq_mode(w, deq_mode)
        place = str(w.get("placement", "l2_fp16"))
        if rows > 1 and eff == "NF3_G16":
            L.append(f"  const uint64_t* {cid}_q64;  // NF3_G16 [{rows} x {pad_c}]")
        elif rows > 1 and eff == "NF4_G32":
            L.append(f"  const uint8_t*  {cid}_q4;   // NF4_G32 [{rows} x {pad_c}]")
            L.append(f"  const __half*   {cid}_sc;")
        elif rows > 1 and eff == "ROW_I8":
            L.append(f"  const int8_t*   {cid}_i8;   // ROW_I8  [{rows} x {pad_c}]")
            L.append(f"  const __half*   {cid}_sc;")
        elif place == "l2_fp32" or rows == 1:
            L.append(f"  const float*    {cid}_f;    // FP32    [{rows} x {cols}]")
        else:
            L.append(f"  const __half*   {cid}_h;    // FP16    [{rows} x {pad_c}]")
        # Keep FP32 view alias for small non-MMA vector/SE/readout ops when needed
        if rows > 1 and (nm.startswith("rd_W_pg") or nm.startswith("rd_W_v1") or nm.endswith("_W_g2m") or
                         "_se_W" in nm or nm.startswith("st_W") or nm in ("p_U", "p_V")):
            L.append(f"  const float*    {cid}_f;    // FP32 vec view [{rows} x {cols}]")
    L.append("  const uint8_t*  nb_tbl;     // optional [n_dirs * 128] board neighbor table")
    L.append("  const float*    aux_lut_f;  // optional precomputed board/Yukawa FP32 LUT")
    L.append("};")
    L.append("")
    return L, cmem_names


def _v3_emit_b128_general_kernel(
    plan: Dict, val_info: Dict, cmem_names: set, deq_mode: str
) -> List[str]:
    """Emit general zero-spill sm_89 Tensor-Core kernel for ANY sequential/residual B128 FusionGraphIR
       by walking plan['fusion_groups'] and plan['graph_ir']['ops'] with exact SMEM slot coloring."""
    ops_by_id = val_info["ops_by_id"]
    dce_ids = val_info["dce_ids"]
    weights_by_name = val_info["weights_by_name"]
    gpu_sch = plan.get("gpu_schedule", {})
    blk_t = int(gpu_sch.get("block_threads", 256))
    bufs = val_info["bufs_by_name"]

    # Map SMEM colored slots directly from plan["smem_coloring"]["buffers"]
    meta_off = int(bufs.get("persistent_meta", {}).get("offset_bytes", 0))
    x_buf_meta = bufs.get("trunk.X_s", {"offset_bytes": 4976, "row_stride_elems": 64})
    mid_buf_meta = bufs.get("trunk.mid_s", {"offset_bytes": 21360, "row_stride_elems": 32})
    x_off = int(x_buf_meta["offset_bytes"])
    x_ch = int(x_buf_meta.get("row_stride_elems", 64))
    mid_off = int(mid_buf_meta["offset_bytes"])
    mid_size = int(mid_buf_meta.get("size_bytes", 32768))

    # Sub-partition trunk.mid_s (32 KiB) into non-overlapping SSA work slots:
    #   A_s [128, x_ch] (16 KiB) | M_s [128, 32] (8 KiB) | U_s [128, 32] (8 KiB)
    a_off = mid_off
    m_off = mid_off + 128 * x_ch * 2
    u_off = m_off + 128 * 32 * 2
    assert u_off + 128 * 32 * 2 <= mid_off + mid_size, "trunk.mid_s too small for A_s/M_s/U_s"

    # Build SSA value -> (smem_ptr_name, stride) binding table purely from graph op inputs/outputs
    ssa_slot: Dict[str, Tuple[str, int]] = {}
    for grp in plan.get("fusion_groups", []):
        for oid in grp.get("op_ids", []):
            if str(oid) in dce_ids:
                continue
            op = ops_by_id[str(oid)]
            kind = op["op"]
            outs = [str(x) for x in op.get("outputs", [])]
            if not outs:
                continue
            out0 = outs[0]
            if kind == "HEX_STENCIL_R1" and op.get("inputs", [""])[0] == "board_planes":
                ssa_slot[out0] = ("X_s", x_ch)
            elif kind == "MIXED_QUANT_MATMUL":
                oc = int(op.get("attrs", {}).get("out_ch", x_ch))
                ssa_slot[out0] = ("X_s", x_ch) if oc == x_ch else ("M_s", oc)
            elif kind == "HEX_STENCIL_R1":
                in0 = str(op["inputs"][0])
                in_buf, in_str = ssa_slot.get(in0, ("M_s", 32))
                res_s = str(op.get("epilogue", {}).get("residual_src", ""))
                if res_s and ssa_slot.get(res_s, ("", 0))[0] == "M_s":
                    ssa_slot[out0] = ("M_s", in_str)
                else:
                    ssa_slot[out0] = ("U_s" if in_buf == "M_s" else "M_s", in_str)
                # Bind optional saved pre-activation output (e.g. b{b}_a1 for KataGo gpool!) to A_s
                save_pa = str(op.get("attrs", {}).get("save_pre_act", ""))
                if save_pa:
                    ssa_slot[save_pa] = ("A_s", in_str)
                elif len(outs) > 1:
                    ssa_slot[outs[1]] = ("A_s", in_str)
            elif kind == "GLOBAL_POOL_SE":
                res_s = str(op.get("epilogue", {}).get("residual_src", ""))
                if res_s and res_s in ssa_slot:
                    ssa_slot[out0] = ssa_slot[res_s]
                else:
                    in0 = str(op["inputs"][-1])
                    ssa_slot[out0] = ssa_slot.get(in0, ("U_s", 32))

    L: List[str] = []
    # Compact reusable device helpers (keeps kernel I-cache tiny & 0 spills!)
    L.append("template <bool kWithSilu>")
    L.append("__device__ __forceinline__ void V3RmsNormSmem(")
    L.append("    int N_cells, int Ch, const __half* __restrict__ X,")
    L.append("    const float* __restrict__ gamma, __half* __restrict__ Y) {")
    L.append(f"  for (int row = threadIdx.x; row < 128; row += {blk_t}) {{")
    L.append("    const __half* xr = X + row * Ch; __half* yr = Y + row * Ch;")
    L.append("    if (row >= N_cells) { for (int c = 0; c < Ch; ++c) yr[c] = __float2half_rn(0.0f); continue; }")
    L.append("    float sq = 0.0f;")
    L.append("    for (int c = 0; c < Ch; ++c) { const float v = __half2float(xr[c]); sq = fmaf(v, v, sq); }")
    L.append("    const float inv = FastRsqrt(sq / float(Ch) + 1e-6f);")
    L.append("    for (int c = 0; c < Ch; ++c) {")
    L.append("      float v = __half2float(xr[c]) * inv * gamma[c];")
    L.append("      if (kWithSilu) v = SiluDev(v);")
    L.append("      yr[c] = __float2half_rn(v);")
    L.append("    }")
    L.append("  }")
    L.append("}")
    L.append("")

    # Emit exact kernel walking plan["fusion_groups"]
    L.append("template <int kS>")
    L.append(f"__global__ void __launch_bounds__({blk_t}, 1)")
    L.append("k_v3_fused(const DevWeights* __restrict__ Wp,")
    L.append("           const uint8_t* __restrict__ ct_all,")
    L.append("           float* __restrict__ logits_out,")
    L.append("           float* __restrict__ val_out,")
    L.append("           float* __restrict__ mar_out,")
    L.append("           int B, int softmax_out) {")
    L.append("  constexpr int kN = kS * kS;")
    L.append("  const int b = blockIdx.x;")
    L.append("  if (b >= B) return;")
    L.append("  const int tid   = threadIdx.x;")
    L.append("  const int warp  = tid >> 5;")
    L.append("  const int lane  = tid & 31;")
    L.append("  const int gid_m = lane >> 2;")
    L.append("  const int t4    = lane & 3;")
    L.append("  const int r0    = warp * 16;")
    L.append("  const int ra    = r0 + gid_m;")
    L.append("  const int rb    = r0 + gid_m + 8;")
    L.append("  const DevWeights& W = *Wp;")
    L.append("")
    L.append("  extern __shared__ char smem_raw[];")
    L.append(f"  uint8_t* ct_s = reinterpret_cast<uint8_t*>(smem_raw + {meta_off});         // 128 B inside persistent_meta")
    L.append(f"  float*   F_s  = reinterpret_cast<float*>(smem_raw + {meta_off + 128});      // 1152 floats inside persistent_meta")
    L.append(f"  __half*  X_s  = reinterpret_cast<__half*>(smem_raw + {x_off});             // trunk.X_s")
    L.append(f"  __half*  A_s  = reinterpret_cast<__half*>(smem_raw + {a_off});             // trunk.mid_s[0]")
    L.append(f"  __half*  M_s  = reinterpret_cast<__half*>(smem_raw + {m_off});             // trunk.mid_s[1]")
    L.append(f"  __half*  U_s  = reinterpret_cast<__half*>(smem_raw + {u_off});             // trunk.mid_s[2]")
    L.append("  if (tid < kN) ct_s[tid] = ct_all[size_t(b) * kN + tid];")
    L.append("  __syncthreads();")
    L.append("")

    # Track last pre-activated buffer so gpool_mod reuses A_s (exact KataGo bottlenest2gpool parity!)
    for grp in plan.get("fusion_groups", []):
        gid_s = _v3_c_ident(str(grp.get("group_id", "grp")))
        L.append(f"  // === FusionGroup: {gid_s} (phase={grp.get('phase','')}) ===")
        for oid in grp.get("op_ids", []):
            if str(oid) in dce_ids:
                L.append(f"  // [DCE PRUNED] {oid}")
                continue
            op = ops_by_id[str(oid)]
            kind = op["op"]
            attrs = op.get("attrs", {})
            epil = op.get("epilogue", {})
            ws = [str(x) for x in op.get("weights", [])]
            ins = [str(x) for x in op.get("inputs", [])]
            outs = [str(x) for x in op.get("outputs", [])]

            if kind == "HEX_STENCIL_R1" and ins and ins[0] == "board_planes":
                # Stem: build 7-tap hex plane columns in A_s[128, 64] -> MMA into X_s
                offsets = attrs.get("offsets", [[0, 0], [-1, 0], [-1, 1], [0, 1], [1, 0], [1, -1], [0, -1]])
                w_mat = weights_by_name[ws[0]]
                b_nm = ws[1] if len(ws) > 1 else ""
                n_out = int(w_mat["rows"])
                k_pad = int(w_mat["pad_cols"])
                b_ref = _v3_f32_ref(b_nm, cmem_names, weights_by_name) if b_nm else ""
                L.append(f"  // Op {oid}: HEX_STENCIL_R1 stem ({len(offsets)}-tap -> {n_out} ch, quant={_v3_effective_deq_mode(w_mat, deq_mode)})")
                L.append("  {")
                L.append("    constexpr int kDr[7] = { " + ", ".join(str(int(o[0])) for o in offsets) + " };")
                L.append("    constexpr int kDc[7] = { " + ", ".join(str(int(o[1])) for o in offsets) + " };")
                L.append(f"    for (int cell = tid; cell < 128; cell += {blk_t}) {{")
                L.append(f"      __half* row = A_s + cell * {k_pad};")
                L.append(f"      if (cell >= kN) {{ for (int k = 0; k < {k_pad}; ++k) row[k] = __float2half_rn(0.0f); continue; }}")
                L.append("      const int r = cell / kS, c = cell - r * kS;")
                L.append("      #pragma unroll")
                L.append("      for (int t = 0; t < 7; ++t) {")
                L.append("        const int nr = r + kDr[t], nc = c + kDc[t];")
                L.append("        const bool ok = (nr >= 0 && nr < kS && nc >= 0 && nc < kS);")
                L.append("        const uint8_t v = ok ? ct_s[nr * kS + nc] : 255;")
                L.append("        row[t * 8 + 0] = __float2half_rn((v == 0) ? 1.0f : 0.0f);")
                L.append("        row[t * 8 + 1] = __float2half_rn((v == 1) ? 1.0f : 0.0f);")
                L.append("        row[t * 8 + 2] = __float2half_rn((v == 2) ? 1.0f : 0.0f);")
                L.append("        row[t * 8 + 3] = __float2half_rn(ok ? 1.0f : 0.0f);")
                L.append("        row[t * 8 + 4] = __float2half_rn((ok && nr == 0) ? 1.0f : 0.0f);")
                L.append("        row[t * 8 + 5] = __float2half_rn((ok && nr == kS - 1) ? 1.0f : 0.0f);")
                L.append("        row[t * 8 + 6] = __float2half_rn((ok && nc == 0) ? 1.0f : 0.0f);")
                L.append("        row[t * 8 + 7] = __float2half_rn((ok && nc == kS - 1) ? 1.0f : 0.0f);")
                L.append("      }")
                L.append(f"      for (int k = 56; k < {k_pad}; ++k) row[k] = __float2half_rn(0.0f);")
                L.append("    }")
                L.append("    __syncthreads();")
                L.append("    if (r0 < kN) {")
                L.append(f"      for (int n0 = 0; n0 < {n_out}; n0 += 8) {{")
                L.append("        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;")
                L.append(f"        for (int k0 = 0; k0 < {k_pad}; k0 += 16) {{")
                L.append(f"          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(A_s + ra * {k_pad} + k0 + 2 * t4);")
                L.append(f"          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(A_s + rb * {k_pad} + k0 + 2 * t4);")
                L.append(f"          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(A_s + ra * {k_pad} + k0 + 8 + 2 * t4);")
                L.append(f"          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(A_s + rb * {k_pad} + k0 + 8 + 2 * t4);")
                L.append("          uint32_t b0, b1;")
                L.append("          " + _v3_emit_mma_b_load(w_mat, deq_mode, "n0 + gid_m", "k0", k_pad, "t4", "b0", "b1"))
                L.append("          PtxMmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);")
                L.append("        }")
                L.append("        const int c0 = n0 + 2 * t4;")
                if b_ref:
                    L.append(f"        const float bv0 = {b_ref}[c0], bv1 = {b_ref}[c0 + 1];")
                    L.append("        d0 += bv0; d1 += bv1; d2 += bv0; d3 += bv1;")
                L.append(f"        if (ra < kN) {{ X_s[ra * {x_ch} + c0] = __float2half_rn(d0); X_s[ra * {x_ch} + c0 + 1] = __float2half_rn(d1); }}")
                L.append(f"        if (rb < kN) {{ X_s[rb * {x_ch} + c0] = __float2half_rn(d2); X_s[rb * {x_ch} + c0 + 1] = __float2half_rn(d3); }}")
                L.append("      }")
                L.append("    }")
                L.append("    __syncthreads();")
                L.append("  }")

            elif kind == "MIXED_QUANT_MATMUL":
                in_buf, in_ch = ssa_slot[ins[0]]
                out_buf, out_ch = ssa_slot[outs[0]]
                # Weights: [gamma, W_mat] or [gamma, W_mat, ls]
                g_nm = ws[0] if (len(ws) >= 2 and weights_by_name[ws[0]]["rows"] == 1) else ""
                w_nm = ws[1] if g_nm else ws[0]
                ls_nm = str(epil.get("scale", ws[2] if len(ws) >= 3 else ""))
                res_nm = str(epil.get("residual_src", ""))
                w_mat = weights_by_name[w_nm]
                k_pad = int(w_mat["pad_cols"])
                src_use = in_buf
                pre_silu = "true" if str(attrs.get("pre_act", "silu")).lower() == "silu" else "false"
                L.append(f"  // Op {oid}: MIXED_QUANT_MATMUL ({in_ch} -> {out_ch}, quant={_v3_effective_deq_mode(w_mat, deq_mode)})")
                L.append("  {")
                if g_nm:
                    g_ref = _v3_f32_ref(g_nm, cmem_names, weights_by_name)
                    L.append(f"    V3RmsNormSmem<{pre_silu}>(kN, {in_ch}, {in_buf}, {g_ref}, A_s);")
                    L.append("    __syncthreads();")
                    src_use = "A_s"
                L.append("    if (r0 < kN) {")
                L.append(f"      for (int n0 = 0; n0 < {out_ch}; n0 += 8) {{")
                L.append("        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;")
                L.append(f"        for (int k0 = 0; k0 < {k_pad}; k0 += 16) {{")
                L.append(f"          const uint32_t a0 = *reinterpret_cast<const uint32_t*>({src_use} + ra * {in_ch} + k0 + 2 * t4);")
                L.append(f"          const uint32_t a1 = *reinterpret_cast<const uint32_t*>({src_use} + rb * {in_ch} + k0 + 2 * t4);")
                L.append(f"          const uint32_t a2 = *reinterpret_cast<const uint32_t*>({src_use} + ra * {in_ch} + k0 + 8 + 2 * t4);")
                L.append(f"          const uint32_t a3 = *reinterpret_cast<const uint32_t*>({src_use} + rb * {in_ch} + k0 + 8 + 2 * t4);")
                L.append("          uint32_t b0, b1;")
                L.append("          " + _v3_emit_mma_b_load(w_mat, deq_mode, "n0 + gid_m", "k0", k_pad, "t4", "b0", "b1"))
                L.append("          PtxMmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);")
                L.append("        }")
                L.append("        const int c0 = n0 + 2 * t4;")
                if ls_nm and res_nm:
                    ls_ref = _v3_f32_ref(ls_nm, cmem_names, weights_by_name)
                    res_buf, res_ch = ssa_slot[res_nm]
                    L.append(f"        const float l0 = {ls_ref}[c0], l1 = {ls_ref}[c0 + 1];")
                    L.append(f"        if (ra < kN) {{ {out_buf}[ra * {out_ch} + c0] = __float2half_rn(fmaf(d0, l0, __half2float({res_buf}[ra * {res_ch} + c0]))); {out_buf}[ra * {out_ch} + c0 + 1] = __float2half_rn(fmaf(d1, l1, __half2float({res_buf}[ra * {res_ch} + c0 + 1]))); }}")
                    L.append(f"        if (rb < kN) {{ {out_buf}[rb * {out_ch} + c0] = __float2half_rn(fmaf(d2, l0, __half2float({res_buf}[rb * {res_ch} + c0]))); {out_buf}[rb * {out_ch} + c0 + 1] = __float2half_rn(fmaf(d3, l1, __half2float({res_buf}[rb * {res_ch} + c0 + 1]))); }}")
                else:
                    L.append(f"        if (ra < kN) {{ {out_buf}[ra * {out_ch} + c0] = __float2half_rn(d0); {out_buf}[ra * {out_ch} + c0 + 1] = __float2half_rn(d1); }}")
                    L.append(f"        if (rb < kN) {{ {out_buf}[rb * {out_ch} + c0] = __float2half_rn(d2); {out_buf}[rb * {out_ch} + c0 + 1] = __float2half_rn(d3); }}")
                L.append("      }")
                L.append("    }")
                L.append("    __syncthreads();")
                L.append("  }")

            elif kind == "HEX_STENCIL_R1":
                in_buf, ch = ssa_slot[ins[0]]
                out_buf, _ = ssa_slot[outs[0]]
                g_nm, w_nm = ws[0], ws[1]
                w_mat = weights_by_name[w_nm]
                offsets = attrs.get("offsets", [[0, 0], [-1, 0], [-1, 1], [0, 1], [1, 0], [1, -1], [0, -1]])
                n_taps = len(offsets)
                k_pad = int(w_mat["pad_cols"])
                res_nm = str(epil.get("residual_src", ""))
                pre_silu = "true" if str(attrs.get("pre_act", "silu")).lower() == "silu" else "false"
                g_ref = _v3_f32_ref(g_nm, cmem_names, weights_by_name)
                L.append(f"  // Op {oid}: HEX_STENCIL_R1 ({n_taps}-tap zero-im2col MMA, ch={ch}, quant={_v3_effective_deq_mode(w_mat, deq_mode)})")
                L.append("  {")
                L.append(f"    V3RmsNormSmem<{pre_silu}>(kN, {ch}, {in_buf}, {g_ref}, A_s);")
                L.append("    __syncthreads();")
                L.append(f"    constexpr int kDr[{n_taps}] = {{ " + ", ".join(str(int(o[0])) for o in offsets) + " };")
                L.append(f"    constexpr int kDc[{n_taps}] = {{ " + ", ".join(str(int(o[1])) for o in offsets) + " };")
                L.append("    if (r0 < kN) {")
                L.append("      const int r_a = (ra < kN) ? (ra / kS) : -10, c_a = (ra < kN) ? (ra - r_a * kS) : -10;")
                L.append("      const int r_b = (rb < kN) ? (rb / kS) : -10, c_b = (rb < kN) ? (rb - r_b * kS) : -10;")
                L.append(f"      for (int n0 = 0; n0 < {ch}; n0 += 8) {{")
                L.append("        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;")
                L.append("        #pragma unroll")
                L.append(f"        for (int tap = 0; tap < {n_taps}; ++tap) {{")
                L.append("          const int nra = r_a + kDr[tap], nca = c_a + kDc[tap];")
                L.append("          const int nrb = r_b + kDr[tap], ncb = c_b + kDc[tap];")
                L.append("          const bool oka = (nra >= 0 && nra < kS && nca >= 0 && nca < kS);")
                L.append("          const bool okb = (nrb >= 0 && nrb < kS && ncb >= 0 && ncb < kS);")
                L.append(f"          const __half* pa = oka ? (A_s + (nra * kS + nca) * {ch}) : nullptr;")
                L.append(f"          const __half* pb = okb ? (A_s + (nrb * kS + ncb) * {ch}) : nullptr;")
                L.append(f"          for (int kk = 0; kk < {ch}; kk += 16) {{")
                L.append("            const uint32_t a0 = oka ? *reinterpret_cast<const uint32_t*>(pa + kk + 2 * t4) : 0u;")
                L.append("            const uint32_t a1 = okb ? *reinterpret_cast<const uint32_t*>(pb + kk + 2 * t4) : 0u;")
                L.append("            const uint32_t a2 = oka ? *reinterpret_cast<const uint32_t*>(pa + kk + 8 + 2 * t4) : 0u;")
                L.append("            const uint32_t a3 = okb ? *reinterpret_cast<const uint32_t*>(pb + kk + 8 + 2 * t4) : 0u;")
                L.append("            uint32_t b0, b1;")
                L.append("            " + _v3_emit_mma_b_load(w_mat, deq_mode, "n0 + gid_m", f"tap * {ch} + kk", k_pad, "t4", "b0", "b1"))
                L.append("            PtxMmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);")
                L.append("          }")
                L.append("        }")
                L.append("        const int col = n0 + 2 * t4;")
                if res_nm:
                    res_buf, res_ch = ssa_slot[res_nm]
                    L.append(f"        if (ra < kN) {{ {out_buf}[ra * {ch} + col] = __float2half_rn(d0 + __half2float({res_buf}[ra * {res_ch} + col])); {out_buf}[ra * {ch} + col + 1] = __float2half_rn(d1 + __half2float({res_buf}[ra * {res_ch} + col + 1])); }}")
                    L.append(f"        if (rb < kN) {{ {out_buf}[rb * {ch} + col] = __float2half_rn(d2 + __half2float({res_buf}[rb * {res_ch} + col])); {out_buf}[rb * {ch} + col + 1] = __float2half_rn(d3 + __half2float({res_buf}[rb * {res_ch} + col + 1])); }}")
                else:
                    L.append(f"        if (ra < kN) {{ {out_buf}[ra * {ch} + col] = __float2half_rn(d0); {out_buf}[ra * {ch} + col + 1] = __float2half_rn(d1); }}")
                    L.append(f"        if (rb < kN) {{ {out_buf}[rb * {ch} + col] = __float2half_rn(d2); {out_buf}[rb * {ch} + col + 1] = __float2half_rn(d3); }}")
                L.append("      }")
                L.append("    }")
                L.append("    __syncthreads();")
                L.append("  }")

            elif kind == "GLOBAL_POOL_SE":
                # KataGo bottlenest2gpool: reads pre-activated A_s[kN, C_mid], projects W_cg -> F_s -> W_g2m + b_g2m -> adds into U_s
                out_buf, c_out = ssa_slot[outs[0]]
                w_cg = weights_by_name[ws[0]]
                w_g2m_ref = _v3_f32_ref(ws[1], cmem_names, weights_by_name)
                b_g2m_ref = _v3_f32_ref(ws[2], cmem_names, weights_by_name)
                c_gp = int(attrs.get("C_gpool", w_cg["rows"]))
                c_in = int(w_cg["cols"])
                k_pad = int(w_cg["pad_cols"])
                pool_eps = _v3_fmt_f32(float(attrs.get("pool_eps", 1e-6)))
                L.append(f"  // Op {oid}: GLOBAL_POOL_SE (C_gp={c_gp} -> +{c_out}, quant={_v3_effective_deq_mode(w_cg, deq_mode)})")
                L.append("  {")
                # Reuse upper half of A_s (A_s + 128*32) for cg_s[128, 16] so A_s[0..128*32) stays intact!
                L.append("    __half* cg_s = A_s + 128 * 32;")
                L.append("    if (r0 < kN) {")
                L.append(f"      for (int n0 = 0; n0 < {c_gp}; n0 += 8) {{")
                L.append("        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;")
                L.append(f"        for (int k0 = 0; k0 < {k_pad}; k0 += 16) {{")
                L.append(f"          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(A_s + ra * {c_in} + k0 + 2 * t4);")
                L.append(f"          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(A_s + rb * {c_in} + k0 + 2 * t4);")
                L.append(f"          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(A_s + ra * {c_in} + k0 + 8 + 2 * t4);")
                L.append(f"          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(A_s + rb * {c_in} + k0 + 8 + 2 * t4);")
                L.append("          uint32_t b0, b1;")
                L.append("          " + _v3_emit_mma_b_load(w_cg, deq_mode, "n0 + gid_m", "k0", k_pad, "t4", "b0", "b1"))
                L.append("          PtxMmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);")
                L.append("        }")
                L.append("        const int col = n0 + 2 * t4;")
                L.append(f"        if (ra < kN) {{ cg_s[ra * {c_gp} + col] = __float2half_rn(d0); cg_s[ra * {c_gp} + col + 1] = __float2half_rn(d1); }}")
                L.append(f"        if (rb < kN) {{ cg_s[rb * {c_gp} + col] = __float2half_rn(d2); cg_s[rb * {c_gp} + col + 1] = __float2half_rn(d3); }}")
                L.append("      }")
                L.append("    }")
                L.append("    __syncthreads();")
                L.append(f"    if (tid < {c_gp}) {{")
                L.append("      const float invN = 1.0f / float(kN); float sm = 0.0f, mx = -1e30f;")
                L.append(f"      for (int i = 0; i < kN; ++i) {{ const float v = __half2float(cg_s[i * {c_gp} + tid]); sm += v; if (v > mx) mx = v; }}")
                L.append("      const float mu = sm * invN; float v2 = 0.0f;")
                L.append(f"      for (int i = 0; i < kN; ++i) {{ const float d = __half2float(cg_s[i * {c_gp} + tid]) - mu; v2 = fmaf(d, d, v2); }}")
                L.append(f"      F_s[tid] = mu; F_s[{c_gp} + tid] = sqrtf(v2 * invN + {pool_eps}); F_s[{2 * c_gp} + tid] = mx;")
                L.append("    }")
                L.append("    __syncthreads();")
                L.append(f"    if (tid < {c_out}) {{")
                L.append(f"      float acc = {b_g2m_ref}[tid];")
                L.append(f"      for (int j = 0; j < {3 * c_gp}; ++j) acc = fmaf(__ldg(&{w_g2m_ref}[tid * {3 * c_gp} + j]), F_s[j], acc);")
                L.append(f"      F_s[{3 * c_gp} + tid] = acc;")
                L.append("    }")
                L.append("    __syncthreads();")
                L.append(f"    for (int idx = tid; idx < kN * {c_out}; idx += {blk_t}) {{")
                L.append(f"      const int c = idx % {c_out};")
                L.append(f"      {out_buf}[idx] = __float2half_rn(__half2float({out_buf}[idx]) + F_s[{3 * c_gp} + c]);")
                L.append("    }")
                L.append("    __syncthreads();")
                L.append("  }")

            elif kind == "READOUT_HEAD":
                in_buf, ch = ssa_slot[ins[0]]
                cpol = int(attrs.get("C_pol", 32))
                cval = int(attrs.get("C_val", 48))
                g_dim = 3 * ch
                # Exact order in KataHex-128k readout weights:
                # rd_gf, rd_W_pg, rd_b_pg, rd_W_pg2, rd_W_ps, rd_b_ps, rd_w_pol, rd_b_pol,
                # rd_W_v1, rd_b_v1, rd_w_val, rd_b_val, rd_w_mar, rd_b_mar
                wmap = {nm: nm for nm in ws}
                gf    = _v3_f32_ref("rd_gf",    cmem_names, weights_by_name)
                w_pg  = _v3_f32_ref("rd_W_pg",  cmem_names, weights_by_name)
                b_pg  = _v3_f32_ref("rd_b_pg",  cmem_names, weights_by_name)
                w_pg2 = _v3_f32_ref("rd_W_pg2", cmem_names, weights_by_name)
                w_ps  = weights_by_name["rd_W_ps"]
                b_ps  = _v3_f32_ref("rd_b_ps",  cmem_names, weights_by_name)
                w_pol = _v3_f32_ref("rd_w_pol", cmem_names, weights_by_name)
                b_pol = _v3_f32_ref("rd_b_pol", cmem_names, weights_by_name)
                w_v1  = _v3_f32_ref("rd_W_v1",  cmem_names, weights_by_name)
                b_v1  = _v3_f32_ref("rd_b_v1",  cmem_names, weights_by_name)
                w_val = _v3_f32_ref("rd_w_val", cmem_names, weights_by_name)
                b_val = _v3_f32_ref("rd_b_val", cmem_names, weights_by_name)
                w_mar = _v3_f32_ref("rd_w_mar", cmem_names, weights_by_name)
                b_mar = _v3_f32_ref("rd_b_mar", cmem_names, weights_by_name)
                k_pad_ps = int(w_ps["pad_cols"])
                _ = wmap
                L.append(f"  // Op {oid}: READOUT_HEAD (ch={ch}, C_pol={cpol}, C_val={cval})")
                L.append("  {")
                L.append(f"    V3RmsNormSmem<false>(kN, {ch}, {in_buf}, {gf}, A_s);")
                L.append("    __syncthreads();")
                L.append(f"    float* s_gp = F_s; float* s_pg = s_gp + {g_dim}; float* s_bg = s_pg + {cpol}; float* s_vh = s_bg + {cpol}; float* s_lg = s_vh + {cval};")
                L.append(f"    if (tid < {ch}) {{")
                L.append("      const float invN = 1.0f / float(kN); float sm = 0.0f, mx = -1e30f;")
                L.append(f"      for (int i = 0; i < kN; ++i) {{ const float v = __half2float(A_s[i * {ch} + tid]); sm += v; if (v > mx) mx = v; }}")
                L.append("      const float mu = sm * invN; float v2 = 0.0f;")
                L.append(f"      for (int i = 0; i < kN; ++i) {{ const float d = __half2float(A_s[i * {ch} + tid]) - mu; v2 = fmaf(d, d, v2); }}")
                L.append(f"      s_gp[tid] = mu; s_gp[{ch} + tid] = sqrtf(v2 * invN + 1e-6f); s_gp[{2 * ch} + tid] = mx;")
                L.append("    }")
                L.append("    __syncthreads();")
                L.append(f"    if (tid < {cpol}) {{ float a = {b_pg}[tid]; for (int j = 0; j < {g_dim}; ++j) a = fmaf(__ldg(&{w_pg}[tid * {g_dim} + j]), s_gp[j], a); s_pg[tid] = SiluDev(a); }}")
                L.append(f"    if (tid >= 64 && tid < 64 + {cval}) {{ const int k = tid - 64; float a = {b_v1}[k]; for (int j = 0; j < {g_dim}; ++j) a = fmaf(__ldg(&{w_v1}[k * {g_dim} + j]), s_gp[j], a); s_vh[k] = SiluDev(a); }}")
                L.append("    __syncthreads();")
                L.append(f"    if (tid < {cpol}) {{ float a = {b_ps}[tid]; for (int j = 0; j < {cpol}; ++j) a = fmaf(__ldg(&{w_pg2}[tid * {cpol} + j]), s_pg[j], a); s_bg[tid] = a; }}")
                L.append(f"    if (tid == 128) {{ float sv = {b_val}[0], sm_ = {b_mar}[0]; for (int j = 0; j < {cval}; ++j) {{ sv = fmaf(s_vh[j], {w_val}[j], sv); sm_ = fmaf(s_vh[j], {w_mar}[j], sm_); }} val_out[b] = FastTanh(sv); if (mar_out) mar_out[b] = FastTanh(sm_); }}")
                L.append("    __syncthreads();")
                L.append("    if (r0 < kN) {")
                L.append(f"      for (int n0 = 0; n0 < {cpol}; n0 += 8) {{")
                L.append("        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;")
                L.append(f"        for (int k0 = 0; k0 < {k_pad_ps}; k0 += 16) {{")
                L.append(f"          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(A_s + ra * {ch} + k0 + 2 * t4);")
                L.append(f"          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(A_s + rb * {ch} + k0 + 2 * t4);")
                L.append(f"          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(A_s + ra * {ch} + k0 + 8 + 2 * t4);")
                L.append(f"          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(A_s + rb * {ch} + k0 + 8 + 2 * t4);")
                L.append("          uint32_t b0, b1;")
                L.append("          " + _v3_emit_mma_b_load(w_ps, deq_mode, "n0 + gid_m", "k0", k_pad_ps, "t4", "b0", "b1"))
                L.append("          PtxMmaM16N8K16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);")
                L.append("        }")
                L.append("        const int c0 = n0 + 2 * t4;")
                L.append(f"        if (ra < kN) {{ M_s[ra * {cpol} + c0] = __float2half_rn(d0); M_s[ra * {cpol} + c0 + 1] = __float2half_rn(d1); }}")
                L.append(f"        if (rb < kN) {{ M_s[rb * {cpol} + c0] = __float2half_rn(d2); M_s[rb * {cpol} + c0 + 1] = __float2half_rn(d3); }}")
                L.append("      }")
                L.append("    }")
                L.append("    __syncthreads();")
                L.append("    if (tid < kN) {")
                L.append(f"      float acc = {b_pol}[0];")
                L.append(f"      for (int c = 0; c < {cpol}; ++c) acc = fmaf(SiluDev(__half2float(M_s[tid * {cpol} + c]) + s_bg[c]), {w_pol}[c], acc);")
                L.append("      s_lg[tid] = acc;")
                L.append("    }")
                L.append("    __syncthreads();")
                L.append("    float* dst_lg = logits_out + size_t(b) * kN;")
                L.append("    if (!softmax_out) { if (tid < kN) dst_lg[tid] = s_lg[tid]; }")
                L.append("    else if (tid == 0) {")
                L.append("      float mx = -1e30f; bool any_emp = false;")
                L.append("      for (int i = 0; i < kN; ++i) if (ct_s[i] == 2) { any_emp = true; mx = fmaxf(mx, s_lg[i]); }")
                L.append("      if (!any_emp) for (int i = 0; i < kN; ++i) mx = fmaxf(mx, s_lg[i]);")
                L.append("      float se = 0.0f;")
                L.append("      for (int i = 0; i < kN; ++i) { const float e = (!any_emp || ct_s[i] == 2) ? expf(s_lg[i] - mx) : 0.0f; s_lg[i] = e; se += e; }")
                L.append("      const float inv = (se > 1e-12f) ? (1.0f / se) : 0.0f;")
                L.append("      for (int i = 0; i < kN; ++i) dst_lg[i] = s_lg[i] * inv;")
                L.append("    }")
                L.append("  }")

    L.append("}")
    L.append("")
    return L


def _v3_emit_spinor_coupled_kernel(
    plan: Dict, val_info: Dict, cmem_names: set, deq_mode: str
) -> List[str]:
    """Emit general zero-spill sm_89 Tensor-Core + FP32-ODE kernel for ANY SpinorFlow v3
       COUPLED_FIXED_POINT_LOOP (S2_LLG_STEP + HEX_STENCIL_R1 + optional HEX_STENCIL_R2 +
       YUKAWA_ATTN_2D + GLOBAL_POOL_SE + VARIATIONAL_HUBER_PHI4 + optional MULTI_ANCHOR_SKIP +
       READOUT_HEAD + DCE-pruned AUX_DISCARD_HEAD)."""
    ops_by_id = val_info["ops_by_id"]
    weights_by_name = val_info["weights_by_name"]
    bufs = val_info["bufs_by_name"]
    gpu_sch = plan.get("gpu_schedule", {})
    blk_t = int(gpu_sch.get("block_threads", 512))

    # Extract ALL architectural dimensions strictly from IR ops (ZERO hardcoded model numbers!)
    op_pde = next(o for o in ops_by_id.values() if o["op"] == "S2_LLG_STEP")
    op_loop = next(o for o in ops_by_id.values() if o["op"] == "COUPLED_FIXED_POINT_LOOP")
    op_ro = next(o for o in ops_by_id.values() if o["op"] == "READOUT_HEAD")
    stages = op_loop["attrs"]["stages"]
    n_stages = len(stages)

    Hs = int(op_pde["attrs"]["Hs"])
    P = int(op_pde["attrs"]["P"])
    D = int(op_pde["attrs"]["D"])
    M_on = int(op_pde["attrs"]["M_on"])
    dt_pde = float(op_pde["attrs"].get("dt", 0.18))

    # Read stage dimensions from stage 0 IR ops
    st0_ops = [ops_by_id[str(oid)] for oid in stages[0]["body_op_ids"]]
    op_r1 = next(o for o in st0_ops if o["op"] == "HEX_STENCIL_R1")
    op_r2_list = [o for o in st0_ops if o["op"] == "HEX_STENCIL_R2"]
    op_att = next(o for o in st0_ops if o["op"] == "YUKAWA_ATTN_2D")
    op_se = next(o for o in st0_ops if o["op"] == "GLOBAL_POOL_SE")
    op_phi4 = next(o for o in st0_ops if o["op"] == "VARIATIONAL_HUBER_PHI4")

    de_h = int(op_r1["attrs"]["de_h"])
    do_h = int(op_r1["attrs"]["do_h"])
    De = 2 * de_h
    Do = 2 * do_h
    Dtot = De + Do
    Me = int(op_phi4["attrs"]["Me"])
    Mo = int(op_phi4["attrs"]["Mo"])
    Moo = int(op_phi4["attrs"]["Moo"])
    Me_pad = _v3_ceil16(Me)
    Mo_pad = _v3_ceil16(Mo)
    Moo_pad = _v3_ceil16(Moo)
    SeR = int(op_se["attrs"]["se_r"])
    SePmR = int(op_se["attrs"]["se_pm_r"])
    C_pp = int(op_se["attrs"]["C_pp"])
    Hp = int(op_att["attrs"]["Hp"])
    dh = int(op_att["attrs"]["dh"])
    dve = int(op_att["attrs"]["dve"])
    Pr = int(op_ro["attrs"]["pr"])
    Z = int(op_ro["attrs"]["Z"])
    Z_val = int(op_ro["attrs"]["Z_val"])
    has_r2 = len(op_r2_list) > 0
    r2_taps = int(op_r2_list[0]["attrs"].get("r2_taps", 2)) if has_r2 else 0
    r2_offsets = op_r2_list[0]["attrs"].get("offsets", []) if has_r2 else []
    r2_orbits = op_r2_list[0]["attrs"].get("orbit_ids", []) if has_r2 else []
    has_u_skip = any(o["op"] == "MULTI_ANCHOR_SKIP" for o in ops_by_id.values()) or any(
        bool(st.get("boundary_anchor_op_id")) or bool(st.get("extra_anchors")) for st in stages
    )

    # Per-stage, per-tensor quant resolution directly from plan["weight_manifest"].
    # Original-layout matrices (native=True) use exact lossless in-register NF3_G16_U8 / NF4_G32;
    # transformed/transposed/diag-folded views (native=False) stay FP16 in L2 so 0 extra quant error occurs!
    stage_mat_specs = [
        ("pw_pp",       "pw_pp",       de_h,     Dtot,     False),
        ("pw_pm",       "pw_pm",       de_h,     Dtot,     False),
        ("pw_mp",       "pw_mp",       do_h,     Dtot,     False),
        ("pw_mm",       "pw_mm",       do_h,     Dtot,     False),
        ("att_qkv_e",   "att_Wve",     Hp * 24,  De,       False),
        ("att_Woe_pp",  "att_Woe_pp",  de_h,     Hp * dve, True),
        ("att_Woe_pm",  "att_Woe_pm",  de_h,     Hp * dve, True),
        ("cb_Wge",      "cb_Wge",      Me,       De,       True),
        ("cb_Wue",      "cb_Wue",      Me,       De,       True),
        ("cb_Wde_pp",   "cb_Wde_pp",   de_h,     Me,       True),
        ("cb_Wde_pm",   "cb_Wde_pm",   de_h,     Me,       True),
        ("phi4_Wue_pp", "cb_Wue",      de_h,     Me,       False),
        ("phi4_Wue_pm", "cb_Wue",      de_h,     Me,       False),
        ("phi4_Wge_pp", "cb_Wge",      de_h,     Me,       False),
        ("phi4_Wge_pm", "cb_Wge",      de_h,     Me,       False),
        ("cb_Wgo",      "cb_Wgo",      Mo,       De,       True),
        ("cb_Wuo",      "cb_Wuo",      Mo,       Do,       True),
        ("cb_Wdo_mp",   "cb_Wdo_mp",   do_h,     Mo,       True),
        ("cb_Wdo_mm",   "cb_Wdo_mm",   do_h,     Mo,       True),
        ("phi4_Wgo_pp", "cb_Wgo",      de_h,     Mo,       False),
        ("phi4_Wgo_pm", "cb_Wgo",      de_h,     Mo,       False),
        ("phi4_Wuo_mp", "cb_Wuo",      do_h,     Mo,       False),
        ("phi4_Wuo_mm", "cb_Wuo",      do_h,     Mo,       False),
        ("oo_W1",       "oo_W1",       Moo,      Do,       True),
        ("oo_W2",       "oo_W2",       Moo,      Do,       True),
        ("oo_Wpp",      "oo_Wpp",      de_h,     Moo,      True),
        ("oo_Wpm",      "oo_Wpm",      de_h,     Moo,      True),
    ]

    def resolve_stage_q(st_idx: int, src_wname: str, is_native: bool) -> str:
        if not is_native:
            return "FP16"
        w = weights_by_name.get(f"s{st_idx}_{src_wname}", weights_by_name.get(f"s0_{src_wname}", {}))
        return _v3_effective_deq_mode(w, deq_mode) if w else "FP16"

    stage_q_maps: List[Dict[str, str]] = [
        {fld: resolve_stage_q(st_i, src_nm, is_nat) for fld, src_nm, _, _, is_nat in stage_mat_specs}
        for st_i in range(n_stages)
    ]
    hetero_stages = any(stage_q_maps[st_i] != stage_q_maps[0] for st_i in range(1, n_stages))

    # Read exact SMEM offsets from planner's smem_coloring (Phase 1 PDE & Phase 2 Catcher union!)
    meta_off = int(bufs["persistent_meta"]["offset_bytes"])
    pde_q_off = int(bufs.get("pde.Q_s", {"offset_bytes": meta_off + 4976})["offset_bytes"])
    pde_bf_off = int(bufs.get("pde.Bf_q", {"offset_bytes": pde_q_off + D * 128 * 4})["offset_bytes"])
    pde_st_off = int(bufs.get("pde.st_buf", {"offset_bytes": pde_bf_off + D * 128 * 4})["offset_bytes"])
    x_s_off = int(bufs["catcher.X_s"]["offset_bytes"])
    u_s_off = int(bufs["catcher.u_s"]["offset_bytes"])
    scr_off = int(bufs["catcher.scr_u"]["offset_bytes"])

    def b_load_expr(st_idx: int, fld: str, row_e: str, k0_e: str, kcols: int) -> str:
        q_fmt = stage_q_maps[st_idx][fld]
        quant_luts = plan.get("quant_luts", {})
        if q_fmt == "NF3_G16_U8":
            lut_nm = "nf3_g16_u8" if "nf3_g16_u8" in quant_luts else "nf3_g16"
            return f"LoadMmaB_NF3_G16_U8<{kcols}>(stg->{fld}_q64, stg->{fld}_sT255, c_lut_{lut_nm}, {row_e}, {k0_e}, tg_m, b0, b1);"
        lut_nm = "nf3_g16" if q_fmt == "NF3_G16" else "nf4_g32"
        kpad = _v3_ceil16(kcols)
        if q_fmt == "NF3_G16":
            return f"LoadMmaB_NF3_G16<{kcols}>(stg->{fld}_q64, c_lut_{lut_nm}, {row_e}, {k0_e}, tg_m, b0, b1);"
        if q_fmt == "NF4_G32":
            return f"LoadMmaB_NF4_G32<{kcols}>(stg->{fld}_q4, stg->{fld}_sc, c_lut_{lut_nm}, {row_e}, {k0_e}, tg_m, b0, b1);"
        if q_fmt == "ROW_I8":
            return f"LoadMmaB_ROW_I8<{kcols}>(stg->{fld}_i8, stg->{fld}_sc, {row_e}, {k0_e}, tg_m, b0, b1);"
        return f"LoadMmaB_FP16(stg->{fld}_h, {row_e}, {k0_e}, {kpad}, tg_m, b0, b1);"

    L: List[str] = []
    L.append("// Parameterized SpinorFlow v3 Dual-Stage Constants (derived purely from fused_plan IR)")
    L.append(f"static constexpr int kHs = {Hs}, kP = {P}, kD = {D}, kMon = {M_on};")
    L.append(f"static constexpr int kFpp = {6 * P + 3}, kFpm = {6 * P + 2}, kFmp = {6 * P + 1}, kFmm = {6 * P + 1};")
    L.append(f"static constexpr int kNumStages = {n_stages}, kDeh = {de_h}, kDoh = {do_h}, kDe = {De}, kDo = {Do}, kDtot = {Dtot};")
    L.append(f"static constexpr int kMe = {Me}, kMo = {Mo}, kMoo = {Moo};")
    L.append(f"static constexpr int kMePad = {Me_pad}, kMoPad = {Mo_pad}, kMooPad = {Moo_pad};")
    L.append(f"static constexpr int kSeR = {SeR}, kSePmR = {SePmR}, kCpp = {C_pp};")
    L.append(f"static constexpr int kHp = {Hp}, kDh = {dh}, kDve = {dve}, kPr = {Pr}, kZ = {Z}, kZval = {Z_val};")
    L.append(f"static constexpr bool kHasR2Bridge = {'true' if has_r2 else 'false'};")
    L.append(f"static constexpr int  kR2Taps      = {r2_taps};")
    L.append(f"static constexpr bool kHasUSkip2B  = {'true' if has_u_skip else 'false'};")
    L.append(f"static constexpr float kDtPde      = {_v3_fmt_f32(dt_pde)};")
    L.append("")

    # Unified Constant Bank (Stage-1 PDE + Stage-2 small vectors + Readout <= 64 KiB cmem[3] -> 0 reg pressure!)
    L.append("struct IrrepWarpSpanV3 { uint8_t out_base, n_out, half, st0_beg, st0_len, st1_beg, st1_len, st2_beg, st2_len; uint16_t w0_off, w1_off, w2_off; };")
    L.append("__device__ __constant__ IrrepWarpSpanV3 c_irv3[16];")
    L.append("struct ConstStage2V3 {")
    L.append("  float dw_all[kDtot * 5];")
    L.append("  float dr_mp_all[kDtot * 3];")
    L.append("  float dr_mm_all[kDtot * 3];")
    if has_r2:
        L.append(f"  float dw2_all[kDtot * {r2_taps}];")
    L.append("  float cat_alpha[kDtot], cat_g1[kDtot], cat_g2[kDtot], cat_g3[kDe];")
    L.append("  float ls1[kDtot], ls2[kDtot], ls3[kDe];")
    L.append("  float cb_ce[kMe * 2], cb_co[kMo * 2];")
    L.append("  float cb_mke4[kMe], cb_mko4[kMo], cb_ake[kMe], cb_ako[kMo];")
    L.append("};")
    L.append("struct alignas(16) PdeConstBank {")
    L.append("  float hvec_q[kD];")
    L.append("  float Ast_q_ee[3][2 * kP][2 * kP];")
    L.append("  float Ast_q_oo[3][4 * kP][4 * kP];")
    L.append("  float4 W_ir[744];")
    L.append("  float on_Wpp[kMon][kP];")
    L.append("  float on_Wpm[kMon][kP];")
    L.append("  float on_Wmp[kMon][2 * kP];")
    L.append("  float on_Wmm[kMon][2 * kP];")
    L.append("  float on_bocc[kMon], on_bemp[kMon], on_bsgn[kMon], on_al4[kMon];")
    L.append("  float wa[kHs], ga[kHs];")
    L.append(f"  ConstStage2V3 stg[{n_stages}];")
    if has_u_skip:
        L.append("  float skip_u_beta[kDtot], skip_u_bs[kDtot];")
    L.append("  float gf[kDtot], h_wv[kZval], h_wm[kZval], p_w[kDe];")
    L.append("  float p_b, h_bv, h_bm;")
    L.append("};")
    L.append("static_assert(sizeof(PdeConstBank) <= 65536, \"PdeConstBank exceeds 64 KiB cmem\");")
    L.append("__device__ __constant__ PdeConstBank c_pde;")
    L.append("")

    # Compact inline L2-hot per-stage matrix pack (1 base pointer = 2 regs total, ZERO pointer-hoist spills!)
    L.append("struct alignas(16) StageDevPack {")
    L.append("  float bias_lut[2 * kHp * 441];")
    L.append("  float se_W1pp[kSeR * kCpp], se_W2pp[kCpp * kSeR], se_bpp[kCpp];")
    L.append("  float se_W1pm[kSePmR * kDeh], se_W2pm[kDeh * kSePmR];")
    for fld, _, rows_m, cols_m, _ in stage_mat_specs:
        q_used = {stage_q_maps[st_i][fld] for st_i in range(n_stages)}
        numel_m = rows_m * cols_m
        kpad_m = _v3_ceil16(cols_m)
        if "NF3_G16_U8" in q_used or "NF3_G16" in q_used:
            L.append(f"  uint64_t {fld}_q64[{(numel_m + 15) // 16}];")
        if "NF3_G16_U8" in q_used:
            L.append(f"  float    {fld}_sT255;")
        if "NF4_G32" in q_used:
            L.append(f"  uint8_t  {fld}_q4[{(numel_m + 1) // 2}];")
        if "ROW_I8" in q_used:
            L.append(f"  int8_t   {fld}_i8[{numel_m}];")
        if "NF4_G32" in q_used:
            L.append(f"  __half   {fld}_sc[{(numel_m + 31) // 32}];")
        elif "ROW_I8" in q_used:
            L.append(f"  __half   {fld}_sc[{rows_m}];")
        if "FP16" in q_used:
            L.append(f"  __half   {fld}_h[{rows_m * kpad_m}];")
    L.append("};")
    L.append("")

    L.append("struct alignas(16) CoupledDevRuntime {")
    L.append(f"  StageDevPack stg[{n_stages}];")
    L.append("  uint8_t nb11[12 * 128], nb9[12 * 128];")
    if has_r2:
        n_r2_off = len(r2_offsets)
        L.append(f"  uint8_t nb11_r2[{n_r2_off} * 128], nb9_r2[{n_r2_off} * 128];")
    L.append("  float Bb11_q[kD * 128], Bb9_q[kD * 128];")
    L.append("  float st_Wpp[kDeh * kFpp], st_bpp[kDeh], st_Wpm[kDeh * kFpm], st_Wmp[kDoh * kFmp], st_Wmm[kDoh * kFmm];")
    L.append("  float p_U[kPr * kDe], p_V[kPr * kZ];")
    L.append("};")
    if has_r2:
        n_r2_off = len(r2_offsets)
        dr_s = ", ".join(str(int(o[0])) for o in r2_offsets)
        dc_s = ", ".join(str(int(o[1])) for o in r2_offsets)
        L.append("inline void BuildNbR2Table(int S, uint8_t* dst_nb2) {")
        L.append(f"  constexpr int kDr[{n_r2_off}] = {{ {dr_s} }};")
        L.append(f"  constexpr int kDc[{n_r2_off}] = {{ {dc_s} }};")
        L.append("  const int N = S * S;")
        L.append(f"  for (int t = 0; t < {n_r2_off}; ++t)")
        L.append("    for (int i = 0; i < 128; ++i) dst_nb2[t * 128 + i] = static_cast<uint8_t>(N);")
        L.append("  for (int r = 0; r < S; ++r)")
        L.append("    for (int c = 0; c < S; ++c) {")
        L.append("      const int i = r * S + c;")
        L.append(f"      for (int t = 0; t < {n_r2_off}; ++t) {{")
        L.append("        const int nr = r + kDr[t], nc = c + kDc[t];")
        L.append("        if (nr >= 0 && nr < S && nc >= 0 && nc < S) dst_nb2[t * 128 + i] = static_cast<uint8_t>(nr * S + nc);")
        L.append("      }")
        L.append("    }")
        L.append("}")
    L.append("")
    L.append("struct PoolTaskV3 {")
    L.append("  int32_t parent_sid;")
    L.append("  int32_t dst_sid;")
    L.append("  uint8_t kp;")
    L.append("  uint8_t kc;")
    L.append("  uint8_t is_warm;")
    L.append("  uint8_t map_opp;")
    L.append("};")
    L.append("static_assert(sizeof(PoolTaskV3) == 12, \"PoolTaskV3 must match BatchTask binary layout\");")
    L.append("")
    # Unified phase-colored SMEM layout (1 ref + task meta => 0 ABI stack / 0 B spills!)
    scr_halfs = max(128 * Dtot + 128 * 32, 2 * Hp * (128 * dh + 128 * dh + dve * 128), 2 * 128 * 48)
    L.append(f"static constexpr int kScrHalfs = {scr_halfs};")
    L.append("struct alignas(16) SmemTaskMeta {")
    L.append("  const float* init_S;")
    L.append("  const void*  init_X;")
    L.append("  float*       out_S;")
    L.append("  void*        out_X;")
    L.append("  float*       logits_out;")
    L.append("  float*       val_out;")
    L.append("  float*       mar_out;")
    L.append("  int          b, kp_ticks, kc_pack, is_warm, map_opp, softmax_out, cur_nt;")
    L.append("  int          nt_s[kNumStages];")
    L.append("};")
    L.append("struct alignas(16) SmemLayoutV3 {")
    L.append("  SmemTaskMeta task;")
    L.append("  uint8_t ct_s[128];")
    L.append("  float   inv_rms[128];")
    L.append("  float   rms_p[4][128];")
    L.append("  float   ctx_pp[160];")
    L.append("  float   ctx_pm[48];")
    L.append("  float   se_h[32];")
    L.append("  float   se_h_pm[16];")
    L.append("  float   se_s[kDtot];")
    L.append("  float   se_b[kDe];")
    L.append("  float   p_eff[kDe];")
    L.append("  float   vz_s[32];")
    L.append("  union PhaseMem {")
    L.append("    struct PdeMem {")
    L.append("      float Q_s[kD * 128];")
    L.append("      float Bf_q[kD * 128];")
    L.append("      float st_buf[96 * 128];")
    L.append("    } pde;")
    L.append("    struct CatMem {")
    L.append("      __half X_s[128 * kDtot];")
    L.append("      __half u_s[128 * kDtot];")
    L.append(f"      __half scr_u[{scr_halfs}];")
    L.append("    } cat;")
    L.append("  } u;")
    L.append("};")
    L.append("static_assert(sizeof(SmemLayoutV3) <= kMaxSmemOptin, \"SmemLayoutV3 exceeds target opt-in SMEM cap\");")
    L.append("static constexpr int kEffectiveSmemBytes = static_cast<int>(sizeof(SmemLayoutV3));")
    L.append("")

    # Phase 1 Device Helper: Exact C2 x sigma Orbit-Factorized S^2-LLG PDE Field (2 args => 0 B stack/spills!)
    L.append("template <int kS>")
    L.append("__device__ __forceinline__ void V3DevicePdeField(")
    L.append("    const CoupledDevRuntime* __restrict__ rt, SmemLayoutV3& sm) {")
    L.append("  constexpr int kN = kS * kS;")
    L.append("  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, gid = tid >> 7, cell = tid & 127;")
    L.append("  const bool active = (cell < kN);")
    L.append("  const uint8_t* __restrict__ nb_tbl = (kS == 11) ? rt->nb11 : rt->nb9;")
    L.append("  const float* __restrict__ Bb_q_tbl = (kS == 11) ? rt->Bb11_q : rt->Bb9_q;")
    L.append("  const uint8_t* ct_s = sm.ct_s;")
    L.append("  float* Q_s = sm.u.pde.Q_s; float* Bf_q = sm.u.pde.Bf_q; float* st_buf = sm.u.pde.st_buf;")
    L.append("  const int j0 = lane * 4;")
    L.append("  if (active) {")
    L.append("    const uint8_t t = ct_s[cell];")
    L.append("    const float hs = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);")
    L.append("    if (gid == 0) {")
    L.append("      #pragma unroll 1")
    L.append("      for (int a = 0; a < 2 * kP; ++a) {")
    L.append("        float acc = fmaf(hs, c_pde.hvec_q[a], __ldg(&Bb_q_tbl[a * 128 + cell]));")
    L.append("        #pragma unroll")
    L.append("        for (int b = 0; b < 2 * kP; ++b) acc = fmaf(c_pde.Ast_q_ee[t][a][b], Q_s[b * 128 + cell], acc);")
    L.append("        Bf_q[a * 128 + cell] = acc;")
    L.append("      }")
    L.append("    } else {")
    L.append("      const int per_g = (4 * kP) / 3;")
    L.append("      const int a_beg = (gid - 1) * per_g;")
    L.append("      #pragma unroll 1")
    L.append("      for (int da = 0; da < per_g; ++da) {")
    L.append("        const int a = a_beg + da;")
    L.append("        float acc = fmaf(hs, c_pde.hvec_q[2 * kP + a], __ldg(&Bb_q_tbl[(2 * kP + a) * 128 + cell]));")
    L.append("        #pragma unroll 4")
    L.append("        for (int b = 0; b < 4 * kP; ++b) acc = fmaf(c_pde.Ast_q_oo[t][a][b], Q_s[(2 * kP + b) * 128 + cell], acc);")
    L.append("        Bf_q[(2 * kP + a) * 128 + cell] = acc;")
    L.append("      }")
    L.append("    }")
    L.append("  } else {")
    L.append("    const int c_beg = gid * (kD / 4);")
    L.append("    for (int dc = 0; dc < (kD / 4); ++dc) Bf_q[(c_beg + dc) * 128 + cell] = 0.0f;")
    L.append("  }")
    L.append("  auto wr_st = [&](int qch, int r0, int r2, int r3, int r4, int r1, int r5, int r6, int r7) {")
    L.append("    if (!active) {")
    L.append("      st_buf[r0*128+cell]=0.0f; st_buf[r2*128+cell]=0.0f; st_buf[r3*128+cell]=0.0f; st_buf[r4*128+cell]=0.0f;")
    L.append("      st_buf[r1*128+cell]=0.0f; st_buf[r5*128+cell]=0.0f; st_buf[r6*128+cell]=0.0f; st_buf[r7*128+cell]=0.0f; return;")
    L.append("    }")
    L.append("    const float* q = Q_s + qch * 128;")
    L.append("    const float a0 = q[__ldg(&nb_tbl[0*128+cell])], b0 = q[__ldg(&nb_tbl[6*128+cell])];")
    L.append("    const float a1 = q[__ldg(&nb_tbl[1*128+cell])], b1 = q[__ldg(&nb_tbl[7*128+cell])];")
    L.append("    const float E0 = a0 + b0, O0 = a0 - b0, E1 = a1 + b1, O1 = a1 - b1;")
    L.append("    st_buf[r0*128+cell] = E0 + E1; st_buf[r1*128+cell] = E0 - E1; st_buf[r6*128+cell] = O0 + O1;")
    L.append("    st_buf[r2*128+cell] = q[__ldg(&nb_tbl[2*128+cell])] + q[__ldg(&nb_tbl[8*128+cell])];")
    L.append("    st_buf[r3*128+cell] = q[__ldg(&nb_tbl[3*128+cell])] + q[__ldg(&nb_tbl[9*128+cell])];")
    L.append("    const float a4 = q[__ldg(&nb_tbl[4*128+cell])], b4 = q[__ldg(&nb_tbl[10*128+cell])];")
    L.append("    const float a5 = q[__ldg(&nb_tbl[5*128+cell])], b5 = q[__ldg(&nb_tbl[11*128+cell])];")
    L.append("    const float E4 = a4 + b4, O4 = a4 - b4, E5 = a5 + b5, O5 = a5 - b5;")
    L.append("    st_buf[r4*128+cell] = E4 + E5; st_buf[r5*128+cell] = E4 - E5; st_buf[r7*128+cell] = O4 + O5;")
    L.append("  };")
    L.append("  float4 y0 = make_float4(0,0,0,0), y1 = y0, y2 = y0, y3 = y0;")
    L.append("  const IrrepWarpSpanV3 sp = c_irv3[wid];")
    L.append("  for (int dj = 0; dj < (2 * kP) / 4; ++dj) {")
    L.append("    const int p = gid * ((2 * kP) / 4) + dj;")
    L.append("    if (p < kP) wr_st(p, p, kP+p, 2*kP+p, 3*kP+p, 10*kP+p, 11*kP+p, 12*kP+p, 15*kP+p);")
    L.append("    else { const int k = p - kP; wr_st(kP+k, 6*kP+k, 7*kP+k, 8*kP+k, 9*kP+k, 4*kP+k, 5*kP+k, 14*kP+k, 13*kP+k); }")
    L.append("  }")
    L.append("  __syncthreads();")
    L.append("  #pragma unroll 2")
    L.append("  for (int k = 0; k < int(sp.st0_len); ++k) { const float4 x4 = LdF4(&st_buf[(int(sp.st0_beg)+k)*128 + j0]); const float4 w4 = c_pde.W_ir[int(sp.w0_off)+k]; Fma4(y0,w4.x,x4); Fma4(y1,w4.y,x4); Fma4(y2,w4.z,x4); Fma4(y3,w4.w,x4); }")
    L.append("  __syncthreads();")
    L.append("  for (int dj = 0; dj < (2 * kP) / 4; ++dj) { const int k = gid * ((2 * kP) / 4) + dj; wr_st(2*kP+k, 4*kP+k, 6*kP+k, 8*kP+k, 10*kP+k, 12*kP+k, 14*kP+k, k, 2*kP+k); }")
    L.append("  __syncthreads();")
    L.append("  #pragma unroll 2")
    L.append("  for (int k = 0; k < int(sp.st1_len); ++k) { const float4 x4 = LdF4(&st_buf[(int(sp.st1_beg)+k)*128 + j0]); const float4 w4 = c_pde.W_ir[int(sp.w1_off)+k]; Fma4(y0,w4.x,x4); Fma4(y1,w4.y,x4); Fma4(y2,w4.z,x4); Fma4(y3,w4.w,x4); }")
    L.append("  __syncthreads();")
    L.append("  for (int dj = 0; dj < (2 * kP) / 4; ++dj) { const int k = gid * ((2 * kP) / 4) + dj; wr_st(4*kP+k, 8*kP+k, 10*kP+k, 12*kP+k, 14*kP+k, 4*kP+k, 6*kP+k, 2*kP+k, k); }")
    L.append("  __syncthreads();")
    L.append("  #pragma unroll 2")
    L.append("  for (int k = 0; k < int(sp.st2_len); ++k) { const float4 x4 = LdF4(&st_buf[(int(sp.st2_beg)+k)*128 + j0]); const float4 w4 = c_pde.W_ir[int(sp.w2_off)+k]; Fma4(y0,w4.x,x4); Fma4(y1,w4.y,x4); Fma4(y2,w4.z,x4); Fma4(y3,w4.w,x4); }")
    L.append("  auto add4 = [&](int ch, float4 v) { float4 b4 = LdF4(&Bf_q[ch*128 + j0]); b4.x+=v.x; b4.y+=v.y; b4.z+=v.z; b4.w+=v.w; StF4(&Bf_q[ch*128 + j0], b4); };")
    L.append("  if (sp.half == 0) { const int c0 = int(sp.out_base); add4(c0, y0); add4(c0+1, y1); add4(c0+2, y2); if (sp.n_out == 4) add4(c0+3, y3); }")
    L.append("  __syncthreads();")
    L.append("  if (sp.half == 1) { const int c0 = int(sp.out_base); add4(c0, y0); add4(c0+1, y1); add4(c0+2, y2); add4(c0+3, y3); }")
    L.append("  __syncthreads();")
    L.append("  float bpp[kP]{}, bpm[kP]{}, bmp[2*kP]{}, bmm[2*kP]{};")
    L.append("  if (active) {")
    L.append("    const uint8_t t = ct_s[cell]; const float sgn_f = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 0.0f);")
    L.append("    const int r_per = kMon / 4, r_beg = gid * r_per;")
    L.append("    #pragma unroll 1")
    L.append("    for (int dr = 0; dr < r_per; ++dr) {")
    L.append("      const int r = r_beg + dr;")
    L.append("      float v0 = (t == 2) ? c_pde.on_bemp[r] : c_pde.on_bocc[r], v1 = sgn_f * c_pde.on_bsgn[r], v2 = 0.0f, v3 = 0.0f;")
    L.append("      #pragma unroll")
    L.append("      for (int k = 0; k < kP; ++k) { v0 = fmaf(c_pde.on_Wpp[r][k], Q_s[k*128+cell], v0); v1 = fmaf(c_pde.on_Wpm[r][k], Q_s[(kP+k)*128+cell], v1); }")
    L.append("      #pragma unroll")
    L.append("      for (int k = 0; k < 2*kP; ++k) { v2 = fmaf(c_pde.on_Wmp[r][k], Q_s[(2*kP+k)*128+cell], v2); v3 = fmaf(c_pde.on_Wmm[r][k], Q_s[(4*kP+k)*128+cell], v3); }")
    L.append("      const float al4 = c_pde.on_al4[r];")
    L.append("      const float g0 = al4*FastTanh(v0+v1+v2+v3), g1 = al4*FastTanh(v0+v1-v2-v3), g2 = al4*FastTanh(v0-v1+v2-v3), g3 = al4*FastTanh(v0-v1-v2+v3);")
    L.append("      const float gpp = (g0+g1)+(g2+g3), gpm = (g0+g1)-(g2+g3), gmp = (g0-g1)+(g2-g3), gmm = (g0-g1)-(g2-g3);")
    L.append("      #pragma unroll")
    L.append("      for (int k = 0; k < kP; ++k) { bpp[k] = fmaf(c_pde.on_Wpp[r][k], gpp, bpp[k]); bpm[k] = fmaf(c_pde.on_Wpm[r][k], gpm, bpm[k]); }")
    L.append("      #pragma unroll")
    L.append("      for (int k = 0; k < 2*kP; ++k) { bmp[k] = fmaf(c_pde.on_Wmp[r][k], gmp, bmp[k]); bmm[k] = fmaf(c_pde.on_Wmm[r][k], gmm, bmm[k]); }")
    L.append("    }")
    L.append("  }")
    L.append("  for (int turn = 0; turn < 4; ++turn) {")
    L.append("    if (active && gid == turn) {")
    L.append("      #pragma unroll")
    L.append("      for (int k = 0; k < kP; ++k) { Bf_q[k*128+cell] += bpp[k]; Bf_q[(kP+k)*128+cell] += bpm[k]; }")
    L.append("      #pragma unroll")
    L.append("      for (int k = 0; k < 2*kP; ++k) { Bf_q[(2*kP+k)*128+cell] += bmp[k]; Bf_q[(4*kP+k)*128+cell] += bmm[k]; }")
    L.append("    }")
    L.append("    __syncthreads();")
    L.append("  }")
    L.append("}")
    L.append("")

    # Reusable zero-spill InvRMS helper
    L.append("template <int kS>")
    L.append("__device__ __forceinline__ void V3ComputeInvRms(SmemLayoutV3& sm, int gid, int cell, bool active) {")
    L.append("  constexpr int kH2Tot = kDtot / 2;")
    L.append("  constexpr int kPerG = (kH2Tot + 3) / 4;")
    L.append("  float s = 0.0f;")
    L.append("  if (active) {")
    L.append("    const uint32_t* row_u32 = reinterpret_cast<const uint32_t*>(sm.u.cat.X_s + cell * kDtot);")
    L.append("    #pragma unroll 2")
    L.append("    for (int i = 0; i < kPerG; ++i) {")
    L.append("      const int h2 = gid * kPerG + i;")
    L.append("      if (h2 < kH2Tot) {")
    L.append("        const float2 v = UnpackH2(row_u32[SwizH2(cell, h2)]);")
    L.append("        s = fmaf(v.x, v.x, fmaf(v.y, v.y, s));")
    L.append("      }")
    L.append("    }")
    L.append("  }")
    L.append("  sm.rms_p[gid][cell] = s;")
    L.append("  __syncthreads();")
    L.append("  if (gid == 0) {")
    L.append("    constexpr float kInvD = 1.0f / float(kDtot);")
    L.append("    const float tot = sm.rms_p[0][cell] + sm.rms_p[1][cell] + sm.rms_p[2][cell] + sm.rms_p[3][cell];")
    L.append("    sm.inv_rms[cell] = active ? FastRsqrt(fmaf(tot, kInvD, 1e-6f)) : 0.0f;")
    L.append("  }")
    L.append("  __syncthreads();")
    L.append("}")
    L.append("")

    # Split each coupled stage into 3 lean __noinline__ sub-kernels (Local / Attn / Mlp) -> 0 B stack & 0 B spills!
    mo_chunks = Mo_pad // 16

    def emit_stage_fns(sfx: str, st_i: int) -> None:
        # 1) V3StageLocal: tether + HEX_STENCIL_R1 + optional HEX_STENCIL_R2 + local_pw_mm
        L.append("template <int kS>")
        L.append(f"__device__ __forceinline__ void V3StageLocal{sfx}(")
        L.append("    const CoupledDevRuntime* __restrict__ rt, int st, SmemLayoutV3& sm, bool do_tether) {")
        L.append("  constexpr int kN = kS * kS;")
        L.append("  int tid = threadIdx.x; asm volatile(\"\" : \"+r\"(tid));")
        L.append("  const StageDevPack* stg = &rt->stg[st]; asm volatile(\"\" : \"+l\"(stg));")
        L.append("  const ConstStage2V3& cw = c_pde.stg[st];")
        L.append("  const uint8_t* __restrict__ nb_tbl = (kS == 11) ? rt->nb11 : rt->nb9;")
        L.append("  const int wid = tid >> 5, lane = tid & 31, gid = tid >> 7, cell = tid & 127;")
        L.append("  const bool active = (cell < kN);")
        L.append("  const int gid_m = lane >> 2, tg_m = lane & 3, mt = wid & 7, sq0 = mt * 16, ng = wid >> 3;")
        L.append("  const int r_lo = sq0 + gid_m, r_hi = r_lo + 8;")
        L.append("  constexpr int kNSlices = kDtot / 16, kNbE = kDeh / 8, kNbO = kDoh / 8;")
        L.append("  if (do_tether) {")
        L.append("    const int c_h2 = tid & 63, r_off = tid >> 6;")
        L.append("    if (c_h2 < kDtot / 2) {")
        L.append("      const int c0 = c_h2 * 2;")
        L.append("      const float a0 = cw.cat_alpha[c0], a1 = cw.cat_alpha[c0 + 1];")
        L.append("      #pragma unroll 1")
        L.append("      for (int r = r_off; r < kN; r += 8) {")
        L.append("        const int sw = SwizH2(r, c_h2);")
        L.append("        uint32_t* xp = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r * kDtot) + sw;")
        L.append("        const uint32_t* up = reinterpret_cast<const uint32_t*>(sm.u.cat.u_s + r * kDtot) + sw;")
        L.append("        const float2 xv = UnpackH2(*xp), uv = UnpackH2(*up);")
        L.append("        *xp = PackH2(fmaf(1.0f - a0, xv.x, a0 * uv.x), fmaf(1.0f - a1, xv.y, a1 * uv.y));")
        L.append("      }")
        L.append("    }")
        L.append("    __syncthreads();")
        L.append("  }")
        L.append("  V3ComputeInvRms<kS>(sm, gid, cell, active);")
        L.append("  const StageDevPack* wp = stg; asm volatile(\"\" : \"+l\"(wp));")
        L.append("  __half* s_v = sm.u.cat.scr_u;")
        L.append("  float acc_e[kNbE][4]{}; float acc_o[kNbO][4]{};")
        if has_r2:
            L.append("  const uint8_t* __restrict__ nb2_tbl = (kS == 11) ? rt->nb11_r2 : rt->nb9_r2;")
        L.append("  #pragma unroll 1")
        L.append("  for (int sl = 0; sl < kNSlices; ++sl) {")
        L.append("    const StageDevPack* wpl = wp; asm volatile(\"\" : \"+l\"(wpl));")
        L.append("    const int c_base = sl * 16;")
        L.append("    #pragma unroll 1")
        L.append("    for (int dc = 0; dc < 4; ++dc) {")
        L.append("      const int loc_k = gid * 4 + dc, xch = c_base + loc_k, sw_dst = SwizH(cell, loc_k);")
        L.append("      if (!active) {")
        L.append("        const __half hz = __float2half_rn(0.0f);")
        L.append("        for (int q = 0; q < 4; ++q) s_v[(q * 128 + cell) * 16 + sw_dst] = hz;")
        L.append("        continue;")
        L.append("      }")
        L.append("      const int kind = (xch < kDeh) ? 0 : (xch < kDe ? 1 : (xch < kDe + kDoh ? 2 : 3));")
        L.append("      const float g = cw.cat_g1[xch];")
        L.append("      auto ld_nx = [&](int nc) -> float { return __half2float(sm.u.cat.X_s[nc * kDtot + SwizH(nc, xch)]) * sm.inv_rms[nc]; };")
        L.append("      const float* dw = cw.dw_all + xch * 5;")
        L.append("      const float* dmp = cw.dr_mp_all + xch * 3;")
        L.append("      const float* dmm = cw.dr_mm_all + xch * 3;")
        L.append("      float ys = dw[0] * ld_nx(cell), ymp = 0.0f, ymm = 0.0f;")
        L.append("      { const float vp0 = ld_nx(int(__ldg(&nb_tbl[0 * 128 + cell]))), vm0 = ld_nx(int(__ldg(&nb_tbl[6 * 128 + cell])));")
        L.append("        const float vp1 = ld_nx(int(__ldg(&nb_tbl[1 * 128 + cell]))), vm1 = ld_nx(int(__ldg(&nb_tbl[7 * 128 + cell])));")
        L.append("        ys = fmaf(dw[1], (vp0 + vm0) + (vp1 + vm1), ys);")
        L.append("        ymp = fmaf(dmp[0], (vp0 - vm0) + (vp1 - vm1), ymp);")
        L.append("        ymm = fmaf(dmm[0], (vp0 - vm0) - (vp1 - vm1), ymm); }")
        L.append("      { const float vp2 = ld_nx(int(__ldg(&nb_tbl[2 * 128 + cell]))), vm2 = ld_nx(int(__ldg(&nb_tbl[8 * 128 + cell])));")
        L.append("        const float vp3 = ld_nx(int(__ldg(&nb_tbl[3 * 128 + cell]))), vm3 = ld_nx(int(__ldg(&nb_tbl[9 * 128 + cell])));")
        L.append("        ys = fmaf(dw[2], vp2 + vm2, fmaf(dw[3], vp3 + vm3, ys));")
        L.append("        ymp = fmaf(dmp[1], vp3 - vm3, ymp); ymm = fmaf(dmm[1], vp2 - vm2, ymm); }")
        L.append("      { const float vp4 = ld_nx(int(__ldg(&nb_tbl[4 * 128 + cell]))), vm4 = ld_nx(int(__ldg(&nb_tbl[10 * 128 + cell])));")
        L.append("        const float vp5 = ld_nx(int(__ldg(&nb_tbl[5 * 128 + cell]))), vm5 = ld_nx(int(__ldg(&nb_tbl[11 * 128 + cell])));")
        L.append("        ys = fmaf(dw[4], (vp4 + vm4) + (vp5 + vm5), ys);")
        L.append("        ymp = fmaf(dmp[2], (vp4 - vm4) - (vp5 - vm5), ymp);")
        L.append("        ymm = fmaf(dmm[2], (vp4 - vm4) + (vp5 - vm5), ymm); }")
        if has_r2:
            orb_groups: Dict[int, List[int]] = {}
            for ti_r2, orb_r2 in enumerate(r2_orbits):
                orb_groups.setdefault(int(orb_r2), []).append(ti_r2)
            L.append("      { const float* dw2 = cw.dw2_all + xch * kR2Taps;")
            for orb_id in sorted(orb_groups.keys()):
                sum_e = " + ".join(f"ld_nx(int(__ldg(&nb2_tbl[{ti_r2} * 128 + cell])))" for ti_r2 in orb_groups[orb_id])
                L.append(f"        ys = fmaf(dw2[{orb_id}], ({sum_e}), ys);")
            L.append("      }")
        L.append("      ys *= g; ymp *= g; ymm *= g;")
        L.append("      float vpp = 0.0f, vpm = 0.0f, vmp = 0.0f, vmm = 0.0f;")
        L.append("      if (kind == 0)      { vpp = ys; vmp = ymp; vmm = ymm; }")
        L.append("      else if (kind == 1) { vpm = ys; vmp = ymm; vmm = ymp; }")
        L.append("      else if (kind == 2) { vpp = ymp; vpm = ymm; vmp = ys; }")
        L.append("      else                { vpp = ymm; vpm = ymp; vmm = ys; }")
        L.append("      s_v[(0 * 128 + cell) * 16 + sw_dst] = __float2half_rn(vpp);")
        L.append("      s_v[(1 * 128 + cell) * 16 + sw_dst] = __float2half_rn(vpm);")
        L.append("      s_v[(2 * 128 + cell) * 16 + sw_dst] = __float2half_rn(vmp);")
        L.append("      s_v[(3 * 128 + cell) * 16 + sw_dst] = __float2half_rn(vmm);")
        L.append("    }")
        L.append("    __syncthreads();")
        L.append("    const bool do_e = (ng == 0) ? !(c_base >= kDeh && c_base + 16 <= kDe) : !(c_base + 16 <= kDeh);")
        L.append("    if (do_e) {")
        L.append("      uint32_t ae0, ae1, ae2, ae3;")
        L.append("      LoadMmaASwiz(s_v + ng * 128 * 16, 8, sq0, 0, gid_m, tg_m, ae0, ae1, ae2, ae3);")
        L.append("      #pragma unroll")
        L.append("      for (int nb = 0; nb < kNbE; ++nb) {")
        L.append("        uint32_t b0, b1;")
        L.append("        if (ng == 0) { " + b_load_expr(st_i, "pw_pp", "nb * 8 + gid_m", "c_base", Dtot).replace("stg->", "wpl->") + " }")
        L.append("        else         { " + b_load_expr(st_i, "pw_pm", "nb * 8 + gid_m", "c_base", Dtot).replace("stg->", "wpl->") + " }")
        L.append("        PtxMmaM16N8K16(acc_e[nb][0], acc_e[nb][1], acc_e[nb][2], acc_e[nb][3], ae0, ae1, ae2, ae3, b0, b1);")
        L.append("      }")
        L.append("    }")
        L.append("    const bool do_o = (ng == 0) ? !(c_base >= kDe + kDoh) : !(c_base >= kDe && c_base + 16 <= kDe + kDoh);")
        L.append("    if (do_o) {")
        L.append("      uint32_t ao0, ao1, ao2, ao3;")
        L.append("      LoadMmaASwiz(s_v + (2 + ng) * 128 * 16, 8, sq0, 0, gid_m, tg_m, ao0, ao1, ao2, ao3);")
        L.append("      #pragma unroll")
        L.append("      for (int nb = 0; nb < kNbO; ++nb) {")
        L.append("        uint32_t b0, b1;")
        L.append("        if (ng == 0) { " + b_load_expr(st_i, "pw_mp", "nb * 8 + gid_m", "c_base", Dtot).replace("stg->", "wpl->") + " }")
        L.append("        else         { " + b_load_expr(st_i, "pw_mm", "nb * 8 + gid_m", "c_base", Dtot).replace("stg->", "wpl->") + " }")
        L.append("        PtxMmaM16N8K16(acc_o[nb][0], acc_o[nb][1], acc_o[nb][2], acc_o[nb][3], ao0, ao1, ao2, ao3, b0, b1);")
        L.append("      }")
        L.append("    }")
        L.append("    __syncthreads();")
        L.append("  }")
        L.append("  auto add_res = [&](int h2_base, const float (&a)[4]) {")
        L.append("    const int c_h2 = h2_base + tg_m, c0 = c_h2 * 2;")
        L.append("    const float l0 = cw.ls1[c0], l1 = cw.ls1[c0 + 1];")
        L.append("    if (r_lo < kN) { uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_lo * kDtot) + SwizH2(r_lo, c_h2); const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, a[0], x.x), fmaf(l1, a[1], x.y)); }")
        L.append("    if (r_hi < kN) { uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_hi * kDtot) + SwizH2(r_hi, c_h2); const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, a[2], x.x), fmaf(l1, a[3], x.y)); }")
        L.append("  };")
        L.append("  const int e_h2 = (ng == 0) ? 0 : (kDeh / 2);")
        L.append("  const int o_h2 = (kDe / 2) + ((ng == 0) ? 0 : (kDoh / 2));")
        L.append("  #pragma unroll")
        L.append("  for (int nb = 0; nb < kNbE; ++nb) add_res(e_h2 + nb * 4, acc_e[nb]);")
        L.append("  #pragma unroll")
        L.append("  for (int nb = 0; nb < kNbO; ++nb) add_res(o_h2 + nb * 4, acc_o[nb]);")
        L.append("  __syncthreads();")
        L.append("}")
        L.append("")

        # 2) V3StageAttn: General Hp-Head Online Tensor-Core FlashAttention-2
        L.append("template <int kS>")
        L.append(f"__device__ __forceinline__ void V3StageAttn{sfx}(const CoupledDevRuntime* __restrict__ rt, int st, SmemLayoutV3& sm) {{")
        L.append("  constexpr int kN = kS * kS;")
        L.append("  int tid = threadIdx.x; asm volatile(\"\" : \"+r\"(tid));")
        L.append("  const StageDevPack* stg = &rt->stg[st]; asm volatile(\"\" : \"+l\"(stg));")
        L.append("  const ConstStage2V3& cw = c_pde.stg[st];")
        L.append("  const int wid = tid >> 5, lane = tid & 31, gid = tid >> 7, cell = tid & 127;")
        L.append("  const bool active = (cell < kN);")
        L.append("  const int gid_m = lane >> 2, tg_m = lane & 3, mt = wid & 7, sq0 = mt * 16, ng = wid >> 3;")
        L.append("  const int r_lo = sq0 + gid_m, r_hi = r_lo + 8;")
        L.append("  constexpr int kNbE = kDeh / 8, kKcE = kDe / 16;")
        L.append("  V3ComputeInvRms<kS>(sm, gid, cell, active);")
        L.append("  const StageDevPack* wa = stg; asm volatile(\"\" : \"+l\"(wa));")
        L.append("  constexpr int kTotHeads = 2 * kHp;")
        L.append("  __half* Q_s = sm.u.cat.scr_u;")
        L.append("  __half* K_s = Q_s + kTotHeads * 128 * kDh;")
        L.append("  __half* V_s = K_s + kTotHeads * 128 * kDh;")
        L.append("  const uint32_t sgn_mask = (ng == 1) ? 0x80008000u : 0u;")
        L.append("  const float ir_lo = (r_lo < kN) ? sm.inv_rms[r_lo] : 0.0f;")
        L.append("  const float ir_hi = (r_hi < kN) ? sm.inv_rms[r_hi] : 0.0f;")
        L.append("  #pragma unroll 1")
        L.append("  for (int h = 0; h < kHp; ++h) {")
        L.append("    float qkv_e[3][4]{};")
        L.append("    #pragma unroll 1")
        L.append("    for (int kc_i = 0; kc_i < kKcE; ++kc_i) {")
        L.append("      const int k0 = kc_i * 16;")
        L.append("      uint32_t a0, a1, a2, a3;")
        L.append("      LoadMmaASwiz(sm.u.cat.X_s, kDtot / 2, sq0, k0 >> 1, gid_m, tg_m, a0, a1, a2, a3);")
        L.append("      if (k0 < kDeh && k0 + 16 > kDeh) { a2 ^= sgn_mask; a3 ^= sgn_mask; }")
        L.append("      else if (k0 >= kDeh)             { a0 ^= sgn_mask; a1 ^= sgn_mask; a2 ^= sgn_mask; a3 ^= sgn_mask; }")
        L.append("      #pragma unroll")
        L.append("      for (int nb = 0; nb < 3; ++nb) {")
        L.append("        uint32_t b0, b1;")
        L.append("        " + b_load_expr(st_i, "att_qkv_e", "h * 24 + nb * 8 + gid_m", "k0", De).replace("stg->", "wa->"))
        L.append("        PtxMmaM16N8K16(qkv_e[nb][0], qkv_e[nb][1], qkv_e[nb][2], qkv_e[nb][3], a0, a1, a2, a3, b0, b1);")
        L.append("      }")
        L.append("    }")
        L.append("    const int hid = ng * kHp + h;")
        L.append("    if (tg_m < 2) {")
        L.append("      *reinterpret_cast<uint32_t*>(Q_s + (hid * 128 + r_lo) * 4 + tg_m * 2) = PackH2(qkv_e[0][0] * ir_lo, qkv_e[0][1] * ir_lo);")
        L.append("      *reinterpret_cast<uint32_t*>(Q_s + (hid * 128 + r_hi) * 4 + tg_m * 2) = PackH2(qkv_e[0][2] * ir_hi, qkv_e[0][3] * ir_hi);")
        L.append("    } else {")
        L.append("      const int kc = (tg_m - 2) * 2;")
        L.append("      *reinterpret_cast<uint32_t*>(K_s + (hid * 128 + r_lo) * 4 + kc) = PackH2(qkv_e[0][0] * ir_lo, qkv_e[0][1] * ir_lo);")
        L.append("      *reinterpret_cast<uint32_t*>(K_s + (hid * 128 + r_hi) * 4 + kc) = PackH2(qkv_e[0][2] * ir_hi, qkv_e[0][3] * ir_hi);")
        L.append("    }")
        L.append("    #pragma unroll")
        L.append("    for (int blk_v = 0; blk_v < 2; ++blk_v) {")
        L.append("      const int d0 = blk_v * 8 + tg_m * 2;")
        L.append("      V_s[(hid * 16 + d0 + 0) * 128 + SwizVH(d0 + 0, r_lo)] = __float2half_rn(qkv_e[1 + blk_v][0] * ir_lo);")
        L.append("      V_s[(hid * 16 + d0 + 1) * 128 + SwizVH(d0 + 1, r_lo)] = __float2half_rn(qkv_e[1 + blk_v][1] * ir_lo);")
        L.append("      V_s[(hid * 16 + d0 + 0) * 128 + SwizVH(d0 + 0, r_hi)] = __float2half_rn(qkv_e[1 + blk_v][2] * ir_hi);")
        L.append("      V_s[(hid * 16 + d0 + 1) * 128 + SwizVH(d0 + 1, r_hi)] = __float2half_rn(qkv_e[1 + blk_v][3] * ir_hi);")
        L.append("    }")
        L.append("  }")
        L.append("  __syncthreads();")
        L.append("  // Universal 100%-warp-utilization FlashAttention-2: 2*Hp*8 tiles / 16 warps = EXACTLY kHp tiles/warp!")
        for qii in range(Hp):
            L.append(f"  uint32_t s{qii}_0 = 0u, s{qii}_1 = 0u, s{qii}_2 = 0u, s{qii}_3 = 0u;")
        L.append("  #pragma unroll 1")
        L.append("  for (int qi = 0; qi < kHp; ++qi) {")
        L.append("    const int t_idx = qi * 16 + wid;")
        L.append("    const int head_id = t_idx >> 3, q_tile = t_idx & 7;")
        L.append("    const int br_fa = head_id / kHp, h_fa = head_id % kHp;")
        L.append("    const int q_lo = q_tile * 16 + gid_m, q_hi = q_lo + 8;")
        L.append("    const int r_ql = (q_lo < kN) ? (q_lo / kS) : 0, c_ql = (q_lo < kN) ? (q_lo % kS) : 0;")
        L.append("    const int r_qh = (q_hi < kN) ? (q_hi / kS) : 0, c_qh = (q_hi < kN) ? (q_hi % kS) : 0;")
        L.append("    const uint2 ql_u = *reinterpret_cast<const uint2*>(Q_s + (head_id * 128 + q_lo) * 4);")
        L.append("    const uint2 qh_u = *reinterpret_cast<const uint2*>(Q_s + (head_id * 128 + q_hi) * 4);")
        L.append("    const float2 ql01 = UnpackH2(ql_u.x), ql23 = UnpackH2(ql_u.y);")
        L.append("    const float2 qh01 = UnpackH2(qh_u.x), qh23 = UnpackH2(qh_u.y);")
        L.append("    float mx_lo = -1e30f, mx_hi = -1e30f, zs_lo = 0.0f, zs_hi = 0.0f, o0[4]{}, o1[4]{};")
        L.append("    const float* blut = wa->bias_lut + (br_fa * kHp + h_fa) * 441;")
        L.append("    #pragma unroll 1")
        L.append("    for (int kb = 0; kb < kN; kb += 16) {")
        L.append("      const int j0 = kb + tg_m * 2, j1 = j0 + 1, j2 = j0 + 8, j3 = j0 + 9;")
        L.append("      auto score_k = [&](int j, float& sl, float& sh) {")
        L.append("        if (j < kN) {")
        L.append("          const uint2 ku = *reinterpret_cast<const uint2*>(K_s + (head_id * 128 + j) * 4);")
        L.append("          const float2 k01 = UnpackH2(ku.x), k23 = UnpackH2(ku.y);")
        L.append("          const int jr = j / kS, jc = j - jr * kS;")
        L.append("          sl = fmaf(ql01.x, k01.x, fmaf(ql01.y, k01.y, fmaf(ql23.x, k23.x, fmaf(ql23.y, k23.y, __ldg(&blut[(r_ql - jr + 10) * 21 + (c_ql - jc + 10)])))));")
        L.append("          sh = fmaf(qh01.x, k01.x, fmaf(qh01.y, k01.y, fmaf(qh23.x, k23.x, fmaf(qh23.y, k23.y, __ldg(&blut[(r_qh - jr + 10) * 21 + (c_qh - jc + 10)])))));")
        L.append("        } else { sl = -1e30f; sh = -1e30f; }")
        L.append("      };")
        L.append("      float sl0, sh0, sl1, sh1, sl2, sh2, sl3, sh3;")
        L.append("      score_k(j0, sl0, sh0); score_k(j1, sl1, sh1); score_k(j2, sl2, sh2); score_k(j3, sl3, sh3);")
        L.append("      float bmx_lo = fmaxf(fmaxf(sl0, sl1), fmaxf(sl2, sl3));")
        L.append("      float bmx_hi = fmaxf(fmaxf(sh0, sh1), fmaxf(sh2, sh3));")
        L.append("      bmx_lo = fmaxf(bmx_lo, __shfl_xor_sync(0xFFFFFFFFu, bmx_lo, 1)); bmx_lo = fmaxf(bmx_lo, __shfl_xor_sync(0xFFFFFFFFu, bmx_lo, 2));")
        L.append("      bmx_hi = fmaxf(bmx_hi, __shfl_xor_sync(0xFFFFFFFFu, bmx_hi, 1)); bmx_hi = fmaxf(bmx_hi, __shfl_xor_sync(0xFFFFFFFFu, bmx_hi, 2));")
        L.append("      const float nmx_lo = fmaxf(mx_lo, bmx_lo), nmx_hi = fmaxf(mx_hi, bmx_hi);")
        L.append("      if (kb > 0) {")
        L.append("        const float scl = FastExp2(mx_lo - nmx_lo), sch = FastExp2(mx_hi - nmx_hi);")
        L.append("        zs_lo *= scl; zs_hi *= sch;")
        L.append("        o0[0] *= scl; o0[1] *= scl; o0[2] *= sch; o0[3] *= sch; o1[0] *= scl; o1[1] *= scl; o1[2] *= sch; o1[3] *= sch;")
        L.append("      }")
        L.append("      mx_lo = nmx_lo; mx_hi = nmx_hi;")
        L.append("      const float pl0 = (j0 < kN) ? FastExp2(sl0 - mx_lo) : 0.0f, pl1 = (j1 < kN) ? FastExp2(sl1 - mx_lo) : 0.0f;")
        L.append("      const float pl2 = (j2 < kN) ? FastExp2(sl2 - mx_lo) : 0.0f, pl3 = (j3 < kN) ? FastExp2(sl3 - mx_lo) : 0.0f;")
        L.append("      const float ph0 = (j0 < kN) ? FastExp2(sh0 - mx_hi) : 0.0f, ph1 = (j1 < kN) ? FastExp2(sh1 - mx_hi) : 0.0f;")
        L.append("      const float ph2 = (j2 < kN) ? FastExp2(sh2 - mx_hi) : 0.0f, ph3 = (j3 < kN) ? FastExp2(sh3 - mx_hi) : 0.0f;")
        L.append("      float bzl = (pl0 + pl1) + (pl2 + pl3), bzh = (ph0 + ph1) + (ph2 + ph3);")
        L.append("      bzl += __shfl_xor_sync(0xFFFFFFFFu, bzl, 1); bzl += __shfl_xor_sync(0xFFFFFFFFu, bzl, 2);")
        L.append("      bzh += __shfl_xor_sync(0xFFFFFFFFu, bzh, 1); bzh += __shfl_xor_sync(0xFFFFFFFFu, bzh, 2);")
        L.append("      zs_lo += bzl; zs_hi += bzh;")
        L.append("      const uint32_t a0 = PackH2(pl0, pl1), a1 = PackH2(ph0, ph1), a2 = PackH2(pl2, pl3), a3 = PackH2(ph2, ph3);")
        L.append("      const int jh0 = SwizVH2(gid_m, (kb >> 1) + tg_m), jh1 = SwizVH2(gid_m, (kb >> 1) + tg_m + 4);")
        L.append("      const uint32_t* vp0 = reinterpret_cast<const uint32_t*>(V_s + (head_id * 16 + gid_m) * 128);")
        L.append("      const uint32_t* vp1 = reinterpret_cast<const uint32_t*>(V_s + (head_id * 16 + 8 + gid_m) * 128);")
        L.append("      PtxMmaM16N8K16(o0[0], o0[1], o0[2], o0[3], a0, a1, a2, a3, vp0[jh0], vp0[jh1]);")
        L.append("      PtxMmaM16N8K16(o1[0], o1[1], o1[2], o1[3], a0, a1, a2, a3, vp1[jh0], vp1[jh1]);")
        L.append("    }")
        L.append("    const float il = (q_lo < kN) ? (1.0f / fmaxf(zs_lo, 1e-12f)) : 0.0f;")
        L.append("    const float ih = (q_hi < kN) ? (1.0f / fmaxf(zs_hi, 1e-12f)) : 0.0f;")
        L.append("    const uint32_t p0 = PackH2(o0[0] * il, o0[1] * il), p1 = PackH2(o0[2] * ih, o0[3] * ih);")
        L.append("    const uint32_t p2 = PackH2(o1[0] * il, o1[1] * il), p3 = PackH2(o1[2] * ih, o1[3] * ih);")
        for qii in range(Hp):
            kw = "if" if qii == 0 else "else if"
            L.append(f"    {kw} (qi == {qii}) {{ s{qii}_0 = p0; s{qii}_1 = p1; s{qii}_2 = p2; s{qii}_3 = p3; }}")
        L.append("  }")
        L.append("  __syncthreads();")
        L.append("  __half* O_e = sm.u.cat.scr_u;")
        L.append("  { auto dump_o = [&](int qi_c, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {")
        L.append("      const int t_idx = qi_c * 16 + wid, head_id = t_idx >> 3, q_tile = t_idx & 7;")
        L.append("      const int br_fa = head_id / kHp, h_fa = head_id % kHp;")
        L.append("      const int ql = q_tile * 16 + gid_m, qh = ql + 8;")
        L.append("      uint32_t* ol = reinterpret_cast<uint32_t*>(O_e + (br_fa * 128 + ql) * 48);")
        L.append("      uint32_t* oh = reinterpret_cast<uint32_t*>(O_e + (br_fa * 128 + qh) * 48);")
        L.append("      ol[SwizH2(ql, h_fa * 8 + tg_m)] = p0; oh[SwizH2(qh, h_fa * 8 + tg_m)] = p1;")
        L.append("      ol[SwizH2(ql, h_fa * 8 + 4 + tg_m)] = p2; oh[SwizH2(qh, h_fa * 8 + 4 + tg_m)] = p3;")
        L.append("    };")
        for qii in range(Hp):
            L.append(f"    dump_o({qii}, s{qii}_0, s{qii}_1, s{qii}_2, s{qii}_3);")
        L.append("  }")
        L.append("  __syncthreads();")
        L.append("  float out_e[kNbE][4]{};")
        L.append("  #pragma unroll 1")
        L.append(f"  for (int kc_i = 0; kc_i < {(Hp * dve) // 16}; ++kc_i) {{")
        L.append("    const StageDevPack* wal = wa; asm volatile(\"\" : \"+l\"(wal));")
        L.append("    uint32_t a0, a1, a2, a3, ba0, ba1, ba2, ba3;")
        L.append("    LoadMmaASwiz(O_e, 24, sq0, kc_i * 8, gid_m, tg_m, a0, a1, a2, a3);")
        L.append("    LoadMmaASwiz(O_e + 128 * 48, 24, sq0, kc_i * 8, gid_m, tg_m, ba0, ba1, ba2, ba3);")
        L.append("    if (ng == 0) { a0 = HAdd2U32(a0, ba0); a1 = HAdd2U32(a1, ba1); a2 = HAdd2U32(a2, ba2); a3 = HAdd2U32(a3, ba3); }")
        L.append("    else         { a0 = HSub2U32(a0, ba0); a1 = HSub2U32(a1, ba1); a2 = HSub2U32(a2, ba2); a3 = HSub2U32(a3, ba3); }")
        L.append("    #pragma unroll")
        L.append("    for (int nb = 0; nb < kNbE; ++nb) {")
        L.append("      uint32_t b0, b1;")
        L.append("      if (ng == 0) { " + b_load_expr(st_i, "att_Woe_pp", "nb * 8 + gid_m", "kc_i * 16", Hp * dve).replace("stg->", "wal->") + " }")
        L.append("      else         { " + b_load_expr(st_i, "att_Woe_pm", "nb * 8 + gid_m", "kc_i * 16", Hp * dve).replace("stg->", "wal->") + " }")
        L.append("      PtxMmaM16N8K16(out_e[nb][0], out_e[nb][1], out_e[nb][2], out_e[nb][3], a0, a1, a2, a3, b0, b1);")
        L.append("    }")
        L.append("  }")
        L.append("  const int e_h2 = (ng == 0) ? 0 : (kDeh / 2);")
        L.append("  #pragma unroll")
        L.append("  for (int nb = 0; nb < kNbE; ++nb) {")
        L.append("    const int c_h2 = e_h2 + nb * 4 + tg_m, c0 = c_h2 * 2;")
        L.append("    const float l0 = cw.ls3[c0], l1 = cw.ls3[c0 + 1];")
        L.append("    if (r_lo < kN) { uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_lo * kDtot) + SwizH2(r_lo, c_h2); const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, out_e[nb][0], x.x), fmaf(l1, out_e[nb][1], x.y)); }")
        L.append("    if (r_hi < kN) { uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_hi * kDtot) + SwizH2(r_hi, c_h2); const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, out_e[nb][2], x.x), fmaf(l1, out_e[nb][3], x.y)); }")
        L.append("  }")
        L.append("  __syncthreads();")
        L.append("}")
        L.append("")

        # 3) V3StageMlp: GLOBAL_POOL_SE + VARIATIONAL_HUBER_PHI4 + O*O
        L.append("template <int kS>")
        L.append(f"__device__ __forceinline__ void V3StageMlp{sfx}(const CoupledDevRuntime* __restrict__ rt, int st, SmemLayoutV3& sm) {{")
        L.append("  constexpr int kN = kS * kS;")
        L.append("  int tid = threadIdx.x; asm volatile(\"\" : \"+r\"(tid));")
        L.append("  const StageDevPack* stg = &rt->stg[st]; asm volatile(\"\" : \"+l\"(stg));")
        L.append("  const ConstStage2V3& cw = c_pde.stg[st];")
        L.append("  const int wid = tid >> 5, lane = tid & 31, gid = tid >> 7, cell = tid & 127;")
        L.append("  const bool active = (cell < kN);")
        L.append("  const int gid_m = lane >> 2, tg_m = lane & 3, mt = wid & 7, sq0 = mt * 16, ng = wid >> 3;")
        L.append("  const int r_lo = sq0 + gid_m, r_hi = r_lo + 8;")
        L.append("  constexpr int kNbE = kDeh / 8, kNbO = kDoh / 8, kKcE = kDe / 16, kKcO = kDo / 16;")
        L.append("  V3ComputeInvRms<kS>(sm, gid, cell, active);")
        L.append("  const StageDevPack* wm = stg; asm volatile(\"\" : \"+l\"(wm));")
        L.append("  constexpr float kInvN = 1.0f / float(kN);")
        L.append("  const int j0 = lane * 4;")
        L.append("  const float4 r4 = LdF4(&sm.inv_rms[j0]);")
        L.append("  #pragma unroll 1")
        L.append("  for (int c = wid; c < kDtot; c += 16) {")
        L.append("    const float g = cw.cat_g2[c];")
        L.append("    const float v0 = (j0 + 0 < kN) ? (__half2float(sm.u.cat.X_s[(j0 + 0) * kDtot + SwizH(j0 + 0, c)]) * r4.x * g) : 0.0f;")
        L.append("    const float v1 = (j0 + 1 < kN) ? (__half2float(sm.u.cat.X_s[(j0 + 1) * kDtot + SwizH(j0 + 1, c)]) * r4.y * g) : 0.0f;")
        L.append("    const float v2 = (j0 + 2 < kN) ? (__half2float(sm.u.cat.X_s[(j0 + 2) * kDtot + SwizH(j0 + 2, c)]) * r4.z * g) : 0.0f;")
        L.append("    const float v3 = (j0 + 3 < kN) ? (__half2float(sm.u.cat.X_s[(j0 + 3) * kDtot + SwizH(j0 + 3, c)]) * r4.w * g) : 0.0f;")
        L.append("    float s1 = (v0 + v1) + (v2 + v3), s2 = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;")
        L.append("    #pragma unroll")
        L.append("    for (int off = 16; off > 0; off >>= 1) { s1 += __shfl_down_sync(0xFFFFFFFFu, s1, off); s2 += __shfl_down_sync(0xFFFFFFFFu, s2, off); }")
        L.append("    if (lane == 0) {")
        L.append("      if (c < kDeh) { sm.ctx_pp[c] = s1 * kInvN; sm.ctx_pp[kDeh + c] = sqrtf(s2 * kInvN + 1e-6f); }")
        L.append("      else if (c < kDe) { sm.ctx_pm[c - kDeh] = s1 * kInvN; sm.ctx_pp[2 * kDeh + (c - kDeh)] = sqrtf(s2 * kInvN + 1e-6f); }")
        L.append("      else { sm.ctx_pp[3 * kDeh + (c - kDe)] = sqrtf(s2 * kInvN + 1e-6f); }")
        L.append("    }")
        L.append("  }")
        L.append("  __syncthreads();")
        L.append("  if (tid < kSeR) {")
        L.append("    float a = 0.0f;")
        L.append("    #pragma unroll 4")
        L.append("    for (int c = 0; c < kCpp; ++c) a = fmaf(__ldg(&wm->se_W1pp[tid * kCpp + c]), sm.ctx_pp[c], a);")
        L.append("    sm.se_h[tid] = a;")
        L.append("  } else if (tid >= 32 && tid < 32 + kSePmR) {")
        L.append("    const int r = tid - 32; float a = 0.0f;")
        L.append("    #pragma unroll 4")
        L.append("    for (int c = 0; c < kDeh; ++c) a = fmaf(__ldg(&wm->se_W1pm[r * kDeh + c]), sm.ctx_pm[c], a);")
        L.append("    sm.se_h_pm[r] = a;")
        L.append("  }")
        L.append("  __syncthreads();")
        L.append("  if (tid < kCpp) {")
        L.append("    float a = __ldg(&wm->se_bpp[tid]);")
        L.append("    #pragma unroll 4")
        L.append("    for (int c = 0; c < kSeR; ++c) a = fmaf(__ldg(&wm->se_W2pp[tid * kSeR + c]), sm.se_h[c], a);")
        L.append("    if (tid < 2 * kDeh) sm.se_s[tid] = (1.0f + a) * cw.cat_g2[tid];")
        L.append("    else if (tid < 3 * kDeh) sm.se_b[tid - 2 * kDeh] = a;")
        L.append("    else { const int xc = kDe + (tid - 3 * kDeh); sm.se_s[xc] = (1.0f + a) * cw.cat_g2[xc]; }")
        L.append("  } else if (tid >= 160 && tid < 160 + kDeh) {")
        L.append("    const int r = tid - 160; float a = 0.0f;")
        L.append("    #pragma unroll 4")
        L.append("    for (int c = 0; c < kSePmR; ++c) a = fmaf(__ldg(&wm->se_W2pm[r * kSePmR + c]), sm.se_h_pm[c], a);")
        L.append("    sm.se_b[kDeh + r] = a;")
        L.append("  }")
        L.append("  __syncthreads();")
        L.append("  __half* X_se = sm.u.cat.scr_u;")
        L.append("  float*  mrg  = reinterpret_cast<float*>(sm.u.cat.scr_u + 128 * kDtot);")
        L.append("  { const int c_h2 = tid & 63, r_off = tid >> 6;")
        L.append("    if (c_h2 < kDtot / 2) {")
        L.append("      const int c0 = c_h2 * 2;")
        L.append("      const float s0 = sm.se_s[c0], s1 = sm.se_s[c0 + 1], b0 = (c0 < kDe) ? sm.se_b[c0] : 0.0f, b1 = (c0 < kDe) ? sm.se_b[c0 + 1] : 0.0f;")
        L.append("      #pragma unroll 1")
        L.append("      for (int r = r_off; r < 128; r += 8) {")
        L.append("        const int sw = SwizH2(r, c_h2);")
        L.append("        uint32_t* dp = reinterpret_cast<uint32_t*>(X_se + r * kDtot) + sw;")
        L.append("        if (r < kN) { const float ir = sm.inv_rms[r]; const float2 xv = UnpackH2(*(reinterpret_cast<const uint32_t*>(sm.u.cat.X_s + r * kDtot) + sw)); *dp = PackH2Clamp(fmaf(xv.x * ir, s0, b0), fmaf(xv.y * ir, s1, b1)); }")
        L.append("        else *dp = 0u;")
        L.append("      }")
        L.append("    }")
        L.append("  }")
        L.append("  __syncthreads();")
        L.append("  auto merge_slab2 = [&](int c_h2_base, bool is_sub, const float (&t0)[4], const float (&t1)[4], bool has_t1) {")
        L.append("    if (ng == 0) {")
        L.append("      mrg[r_lo * 16 + tg_m * 2 + 0] = t0[0]; mrg[r_lo * 16 + tg_m * 2 + 1] = t0[1];")
        L.append("      mrg[r_hi * 16 + tg_m * 2 + 0] = t0[2]; mrg[r_hi * 16 + tg_m * 2 + 1] = t0[3];")
        L.append("      if (has_t1) {")
        L.append("        mrg[r_lo * 16 + 8 + tg_m * 2 + 0] = t1[0]; mrg[r_lo * 16 + 8 + tg_m * 2 + 1] = t1[1];")
        L.append("        mrg[r_hi * 16 + 8 + tg_m * 2 + 0] = t1[2]; mrg[r_hi * 16 + 8 + tg_m * 2 + 1] = t1[3];")
        L.append("      }")
        L.append("    }")
        L.append("    __syncthreads();")
        L.append("    if (ng == 1) {")
        L.append("      auto apply_one = [&](int slab_off, int c_h2, const float (&tb)[4]) {")
        L.append("        const int c0 = c_h2 * 2;")
        L.append("        const float l0 = cw.ls2[c0], l1 = cw.ls2[c0 + 1];")
        L.append("        if (r_lo < kN) {")
        L.append("          const float a0 = mrg[r_lo * 16 + slab_off + tg_m * 2], a1 = mrg[r_lo * 16 + slab_off + tg_m * 2 + 1];")
        L.append("          const float d0 = is_sub ? (a0 - tb[0]) : (a0 + tb[0]), d1 = is_sub ? (a1 - tb[1]) : (a1 + tb[1]);")
        L.append("          uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_lo * kDtot) + SwizH2(r_lo, c_h2);")
        L.append("          const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, d0, x.x), fmaf(l1, d1, x.y));")
        L.append("        }")
        L.append("        if (r_hi < kN) {")
        L.append("          const float a0 = mrg[r_hi * 16 + slab_off + tg_m * 2], a1 = mrg[r_hi * 16 + slab_off + tg_m * 2 + 1];")
        L.append("          const float d0 = is_sub ? (a0 - tb[2]) : (a0 + tb[2]), d1 = is_sub ? (a1 - tb[3]) : (a1 + tb[3]);")
        L.append("          uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_hi * kDtot) + SwizH2(r_hi, c_h2);")
        L.append("          const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, d0, x.x), fmaf(l1, d1, x.y));")
        L.append("        }")
        L.append("      };")
        L.append("      apply_one(0, c_h2_base + tg_m, t0);")
        L.append("      if (has_t1) apply_one(8, c_h2_base + 4 + tg_m, t1);")
        L.append("    }")
        L.append("    __syncthreads();")
        L.append("  };")
        for mc in range(mo_chunks):
            L.append(f"  uint32_t og_{mc}_0 = 0u, og_{mc}_1 = 0u, og_{mc}_2 = 0u, og_{mc}_3 = 0u;")
        L.append("  { int tid_o = threadIdx.x; asm volatile(\"\" : \"+r\"(tid_o));")
        L.append("    const int wid_o = tid_o >> 5, lane_o = tid_o & 31, gid_o = lane_o >> 2, tg_o = lane_o & 3;")
        L.append("    const int sq0_o = (wid_o & 7) * 16, ng_o = wid_o >> 3;")
        L.append("    const uint32_t sgn_o = (ng_o == 1) ? 0x80008000u : 0u;")
        L.append("    const StageDevPack* wo = &rt->stg[st]; asm volatile(\"\" : \"+l\"(wo));")
        L.append("    float res_mp[kNbO][4]{}, res_mm[kNbO][4]{};")
        L.append("    #pragma unroll 1")
        L.append(f"    for (int mc = 0; mc < {mo_chunks}; ++mc) {{")
        L.append("      const StageDevPack* wol = wo; asm volatile(\"\" : \"+l\"(wol));")
        L.append("      const int m0 = mc * 16;")
        L.append("      auto eval_o8 = [&](int m_off, uint32_t& ho_lo, uint32_t& ho_hi, uint32_t& ou_lo, uint32_t& ou_hi, uint32_t& og_lo, uint32_t& og_hi) {")
        L.append("        if (m_off >= kMo) { ho_lo = ho_hi = ou_lo = ou_hi = og_lo = og_hi = 0u; return; }")
        L.append("        float gv[4]{}, uv[4]{};")
        L.append("        #pragma unroll 1")
        L.append("        for (int kc_i = 0; kc_i < kKcE; ++kc_i) {")
        L.append("          const int k0 = kc_i * 16; uint32_t a0, a1, a2, a3, b0, b1;")
        L.append("          LoadMmaASwiz(X_se, kDtot / 2, sq0_o, k0 >> 1, gid_o, tg_o, a0, a1, a2, a3);")
        L.append("          if (k0 < kDeh && k0 + 16 > kDeh) { a2 ^= sgn_o; a3 ^= sgn_o; }")
        L.append("          else if (k0 >= kDeh)             { a0 ^= sgn_o; a1 ^= sgn_o; a2 ^= sgn_o; a3 ^= sgn_o; }")
        L.append("          " + b_load_expr(st_i, "cb_Wgo", "m_off + gid_o", "k0", De).replace("stg->", "wol->").replace("tg_m", "tg_o"))
        L.append("          PtxMmaM16N8K16(gv[0], gv[1], gv[2], gv[3], a0, a1, a2, a3, b0, b1);")
        L.append("        }")
        L.append("        #pragma unroll 1")
        L.append("        for (int kc_i = 0; kc_i < kKcO; ++kc_i) {")
        L.append("          const int k0 = kc_i * 16; uint32_t a0, a1, a2, a3, b0, b1;")
        L.append("          LoadMmaASwiz(X_se, kDtot / 2, sq0_o, (kDe + k0) >> 1, gid_o, tg_o, a0, a1, a2, a3);")
        L.append("          if (k0 < kDoh && k0 + 16 > kDoh) { a2 ^= sgn_o; a3 ^= sgn_o; }")
        L.append("          else if (k0 >= kDoh)             { a0 ^= sgn_o; a1 ^= sgn_o; a2 ^= sgn_o; a3 ^= sgn_o; }")
        L.append("          " + b_load_expr(st_i, "cb_Wuo", "m_off + gid_o", "k0", Do).replace("stg->", "wol->").replace("tg_m", "tg_o"))
        L.append("          PtxMmaM16N8K16(uv[0], uv[1], uv[2], uv[3], a0, a1, a2, a3, b0, b1);")
        L.append("        }")
        L.append("        const int ma = m_off + tg_o * 2, mb = ma + 1;")
        L.append("        const float ca1 = cw.cb_co[ma * 2], ca2 = cw.cb_co[ma * 2 + 1];")
        L.append("        const float cb1 = cw.cb_co[mb * 2], cb2 = cw.cb_co[mb * 2 + 1];")
        L.append("        const float ka = cw.cb_mko4[ma], kb = cw.cb_mko4[mb];")
        L.append("        const float aka = cw.cb_ako[ma], akb = cw.cb_ako[mb];")
        L.append("        const float g02 = gv[0]*gv[0], g12 = gv[1]*gv[1], g22 = gv[2]*gv[2], g32 = gv[3]*gv[3];")
        L.append("        const float u02 = uv[0]*uv[0], u12 = uv[1]*uv[1], u22 = uv[2]*uv[2], u32 = uv[3]*uv[3];")
        L.append("        const float w0 = ka * FastRsqrt(fmaf(aka, g02*u02, 1.0f)), w1 = kb * FastRsqrt(fmaf(akb, g12*u12, 1.0f));")
        L.append("        const float w2 = ka * FastRsqrt(fmaf(aka, g22*u22, 1.0f)), w3 = kb * FastRsqrt(fmaf(akb, g32*u32, 1.0f));")
        L.append("        ho_lo = PackH2Clamp((gv[0]*fmaf(ca2, gv[0], ca1))*uv[0], (gv[1]*fmaf(cb2, gv[1], cb1))*uv[1]);")
        L.append("        ho_hi = PackH2Clamp((gv[2]*fmaf(ca2, gv[2], ca1))*uv[2], (gv[3]*fmaf(cb2, gv[3], cb1))*uv[3]);")
        L.append("        ou_lo = PackH2Clamp((w0*g02)*uv[0], (w1*g12)*uv[1]); ou_hi = PackH2Clamp((w2*g22)*uv[2], (w3*g32)*uv[3]);")
        L.append("        og_lo = PackH2Clamp((w0*u02)*gv[0], (w1*u12)*gv[1]); og_hi = PackH2Clamp((w2*u22)*gv[2], (w3*u32)*gv[3]);")
        L.append("      };")
        L.append("      uint32_t ha0, ha1, ha2, ha3, ou0, ou1, ou2, ou3, g0, g1, g2, g3;")
        L.append("      eval_o8(m0, ha0, ha1, ou0, ou1, g0, g1); eval_o8(m0 + 8, ha2, ha3, ou2, ou3, g2, g3);")
        for mc in range(mo_chunks):
            kw = "if" if mc == 0 else "else if"
            L.append(f"      {kw} (mc == {mc}) {{ og_{mc}_0 = g0; og_{mc}_1 = g1; og_{mc}_2 = g2; og_{mc}_3 = g3; }}")
        L.append("      asm volatile(\"\" : \"+l\"(wol));")
        L.append("      #pragma unroll")
        L.append("      for (int nb = 0; nb < kNbO; ++nb) {")
        L.append("        uint32_t b0, b1;")
        L.append("        " + b_load_expr(st_i, "cb_Wdo_mp", "nb * 8 + gid_o", "m0", Mo).replace("stg->", "wol->").replace("tg_m", "tg_o") + " PtxMmaM16N8K16(res_mp[nb][0], res_mp[nb][1], res_mp[nb][2], res_mp[nb][3], ha0, ha1, ha2, ha3, b0, b1);")
        L.append("        " + b_load_expr(st_i, "cb_Wdo_mm", "nb * 8 + gid_o", "m0", Mo).replace("stg->", "wol->").replace("tg_m", "tg_o") + " PtxMmaM16N8K16(res_mm[nb][0], res_mm[nb][1], res_mm[nb][2], res_mm[nb][3], ha0, ha1, ha2, ha3, b0, b1);")
        L.append("      }")
        L.append("      asm volatile(\"\" : \"+l\"(wol));")
        L.append("      #pragma unroll")
        L.append("      for (int nb = 0; nb < kNbO; ++nb) {")
        L.append("        uint32_t b0, b1;")
        L.append("        " + b_load_expr(st_i, "phi4_Wuo_mp", "nb * 8 + gid_o", "m0", Mo).replace("stg->", "wol->").replace("tg_m", "tg_o") + " PtxMmaM16N8K16(res_mp[nb][0], res_mp[nb][1], res_mp[nb][2], res_mp[nb][3], ou0, ou1, ou2, ou3, b0, b1);")
        L.append("        " + b_load_expr(st_i, "phi4_Wuo_mm", "nb * 8 + gid_o", "m0", Mo).replace("stg->", "wol->").replace("tg_m", "tg_o") + " PtxMmaM16N8K16(res_mm[nb][0], res_mm[nb][1], res_mm[nb][2], res_mm[nb][3], ou0, ou1, ou2, ou3, b0, b1);")
        L.append("      }")
        L.append("    }")
        L.append("    #pragma unroll")
        L.append("    for (int nb = 0; nb < kNbO; nb += 2) merge_slab2(kDe / 2 + nb * 4, false, res_mp[nb], res_mp[(nb + 1 < kNbO) ? (nb + 1) : nb], nb + 1 < kNbO);")
        L.append("    #pragma unroll")
        L.append("    for (int nb = 0; nb < kNbO; nb += 2) merge_slab2(kDe / 2 + kDoh / 2 + nb * 4, true, res_mm[nb], res_mm[(nb + 1 < kNbO) ? (nb + 1) : nb], nb + 1 < kNbO);")
        L.append("  }")
        L.append("  { int tid_e = threadIdx.x; asm volatile(\"\" : \"+r\"(tid_e));")
        L.append("    const int wid_e = tid_e >> 5, lane_e = tid_e & 31, gid_e = lane_e >> 2, tg_e = lane_e & 3;")
        L.append("    const int sq0_e = (wid_e & 7) * 16, ng_e = wid_e >> 3;")
        L.append("    const uint32_t sgn_e = (ng_e == 1) ? 0x80008000u : 0u;")
        L.append("    const StageDevPack* wc = &rt->stg[st]; asm volatile(\"\" : \"+l\"(wc));")
        L.append("    float res_pp[kNbE][4]{}, res_pm[kNbE][4]{};")
        L.append("    auto accum_og = [&](int m0, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {")
        L.append("      #pragma unroll")
        L.append("      for (int nb = 0; nb < kNbE; ++nb) {")
        L.append("        uint32_t b0, b1;")
        L.append("        " + b_load_expr(st_i, "phi4_Wgo_pp", "nb * 8 + gid_e", "m0", Mo).replace("stg->", "wc->").replace("tg_m", "tg_e") + " PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3], a0, a1, a2, a3, b0, b1);")
        L.append("        " + b_load_expr(st_i, "phi4_Wgo_pm", "nb * 8 + gid_e", "m0", Mo).replace("stg->", "wc->").replace("tg_m", "tg_e") + " PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3], a0, a1, a2, a3, b0, b1);")
        L.append("      }")
        L.append("    };")
        for mc in range(mo_chunks):
            L.append(f"    accum_og({mc * 16}, og_{mc}_0, og_{mc}_1, og_{mc}_2, og_{mc}_3);")
        L.append("    #pragma unroll 1")
        L.append("    for (int m0 = 0; m0 < kMePad; m0 += 16) {")
        L.append("      const StageDevPack* wcl = wc; asm volatile(\"\" : \"+l\"(wcl));")
        L.append("      auto eval_e8 = [&](int m_off, uint32_t& he_lo, uint32_t& he_hi, uint32_t& eu_lo, uint32_t& eu_hi, uint32_t& eg_lo, uint32_t& eg_hi) {")
        L.append("        if (m_off >= kMe) { he_lo = he_hi = eu_lo = eu_hi = eg_lo = eg_hi = 0u; return; }")
        L.append("        float gv[4]{}, uv[4]{};")
        L.append("        #pragma unroll 1")
        L.append("        for (int kc_i = 0; kc_i < kKcE; ++kc_i) {")
        L.append("          const int k0 = kc_i * 16; uint32_t a0, a1, a2, a3, b0, b1;")
        L.append("          LoadMmaASwiz(X_se, kDtot / 2, sq0_e, k0 >> 1, gid_e, tg_e, a0, a1, a2, a3);")
        L.append("          if (k0 < kDeh && k0 + 16 > kDeh) { a2 ^= sgn_e; a3 ^= sgn_e; }")
        L.append("          else if (k0 >= kDeh)             { a0 ^= sgn_e; a1 ^= sgn_e; a2 ^= sgn_e; a3 ^= sgn_e; }")
        L.append("          " + b_load_expr(st_i, "cb_Wge", "m_off + gid_e", "k0", De).replace("stg->", "wcl->").replace("tg_m", "tg_e") + " PtxMmaM16N8K16(gv[0], gv[1], gv[2], gv[3], a0, a1, a2, a3, b0, b1);")
        L.append("          " + b_load_expr(st_i, "cb_Wue", "m_off + gid_e", "k0", De).replace("stg->", "wcl->").replace("tg_m", "tg_e") + " PtxMmaM16N8K16(uv[0], uv[1], uv[2], uv[3], a0, a1, a2, a3, b0, b1);")
        L.append("        }")
        L.append("        const int ma = m_off + tg_e * 2, mb = ma + 1;")
        L.append("        const float ca1 = cw.cb_ce[ma * 2], ca2 = cw.cb_ce[ma * 2 + 1];")
        L.append("        const float cb1 = cw.cb_ce[mb * 2], cb2 = cw.cb_ce[mb * 2 + 1];")
        L.append("        const float ka = cw.cb_mke4[ma], kb = cw.cb_mke4[mb];")
        L.append("        const float aka = cw.cb_ake[ma], akb = cw.cb_ake[mb];")
        L.append("        const float g02 = gv[0]*gv[0], g12 = gv[1]*gv[1], g22 = gv[2]*gv[2], g32 = gv[3]*gv[3];")
        L.append("        const float u02 = uv[0]*uv[0], u12 = uv[1]*uv[1], u22 = uv[2]*uv[2], u32 = uv[3]*uv[3];")
        L.append("        const float w0 = ka * FastRsqrt(fmaf(aka, g02*u02, 1.0f)), w1 = kb * FastRsqrt(fmaf(akb, g12*u12, 1.0f));")
        L.append("        const float w2 = ka * FastRsqrt(fmaf(aka, g22*u22, 1.0f)), w3 = kb * FastRsqrt(fmaf(akb, g32*u32, 1.0f));")
        L.append("        he_lo = PackH2Clamp((gv[0]*fmaf(ca2, gv[0], ca1))*uv[0], (gv[1]*fmaf(cb2, gv[1], cb1))*uv[1]);")
        L.append("        he_hi = PackH2Clamp((gv[2]*fmaf(ca2, gv[2], ca1))*uv[2], (gv[3]*fmaf(cb2, gv[3], cb1))*uv[3]);")
        L.append("        eu_lo = PackH2Clamp((w0*g02)*uv[0], (w1*g12)*uv[1]); eu_hi = PackH2Clamp((w2*g22)*uv[2], (w3*g32)*uv[3]);")
        L.append("        eg_lo = PackH2Clamp((w0*u02)*gv[0], (w1*u12)*gv[1]); eg_hi = PackH2Clamp((w2*u22)*gv[2], (w3*u32)*gv[3]);")
        L.append("      };")
        L.append("      uint32_t ha0, ha1, ha2, ha3, eu0, eu1, eu2, eu3, eg0, eg1, eg2, eg3;")
        L.append("      eval_e8(m0, ha0, ha1, eu0, eu1, eg0, eg1); eval_e8(m0 + 8, ha2, ha3, eu2, eu3, eg2, eg3);")
        L.append("      asm volatile(\"\" : \"+l\"(wcl));")
        L.append("      #pragma unroll")
        L.append("      for (int nb = 0; nb < kNbE; ++nb) {")
        L.append("        uint32_t b0, b1;")
        L.append("        " + b_load_expr(st_i, "cb_Wde_pp", "nb * 8 + gid_e", "m0", Me).replace("stg->", "wcl->").replace("tg_m", "tg_e") + " PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3], ha0, ha1, ha2, ha3, b0, b1);")
        L.append("        " + b_load_expr(st_i, "cb_Wde_pm", "nb * 8 + gid_e", "m0", Me).replace("stg->", "wcl->").replace("tg_m", "tg_e") + " PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3], ha0, ha1, ha2, ha3, b0, b1);")
        L.append("      }")
        L.append("      asm volatile(\"\" : \"+l\"(wcl));")
        L.append("      #pragma unroll")
        L.append("      for (int nb = 0; nb < kNbE; ++nb) {")
        L.append("        uint32_t b0, b1;")
        L.append("        " + b_load_expr(st_i, "phi4_Wue_pp", "nb * 8 + gid_e", "m0", Me).replace("stg->", "wcl->").replace("tg_m", "tg_e") + " PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3], eu0, eu1, eu2, eu3, b0, b1);")
        L.append("        " + b_load_expr(st_i, "phi4_Wue_pm", "nb * 8 + gid_e", "m0", Me).replace("stg->", "wcl->").replace("tg_m", "tg_e") + " PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3], eu0, eu1, eu2, eu3, b0, b1);")
        L.append("      }")
        L.append("      asm volatile(\"\" : \"+l\"(wcl));")
        L.append("      #pragma unroll")
        L.append("      for (int nb = 0; nb < kNbE; ++nb) {")
        L.append("        uint32_t b0, b1;")
        L.append("        " + b_load_expr(st_i, "phi4_Wge_pp", "nb * 8 + gid_e", "m0", Me).replace("stg->", "wcl->").replace("tg_m", "tg_e") + " PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3], eg0, eg1, eg2, eg3, b0, b1);")
        L.append("        " + b_load_expr(st_i, "phi4_Wge_pm", "nb * 8 + gid_e", "m0", Me).replace("stg->", "wcl->").replace("tg_m", "tg_e") + " PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3], eg0, eg1, eg2, eg3, b0, b1);")
        L.append("      }")
        L.append("    }")
        L.append("    #pragma unroll 1")
        L.append("    for (int m0 = 0; m0 < kMooPad; m0 += 16) {")
        L.append("      const StageDevPack* wcl = wc; asm volatile(\"\" : \"+l\"(wcl));")
        L.append("      auto eval_oo8 = [&](int m_off, uint32_t& ho_lo, uint32_t& ho_hi) {")
        L.append("        if (m_off >= kMoo) { ho_lo = ho_hi = 0u; return; }")
        L.append("        float v1[4]{}, v2[4]{};")
        L.append("        #pragma unroll 1")
        L.append("        for (int kc_i = 0; kc_i < kKcO; ++kc_i) {")
        L.append("          const int k0 = kc_i * 16; uint32_t a0, a1, a2, a3, b0, b1;")
        L.append("          LoadMmaASwiz(X_se, kDtot / 2, sq0_e, (kDe + k0) >> 1, gid_e, tg_e, a0, a1, a2, a3);")
        L.append("          if (k0 < kDoh && k0 + 16 > kDoh) { a2 ^= sgn_e; a3 ^= sgn_e; }")
        L.append("          else if (k0 >= kDoh)             { a0 ^= sgn_e; a1 ^= sgn_e; a2 ^= sgn_e; a3 ^= sgn_e; }")
        L.append("          " + b_load_expr(st_i, "oo_W1", "m_off + gid_e", "k0", Do).replace("stg->", "wcl->").replace("tg_m", "tg_e") + " PtxMmaM16N8K16(v1[0], v1[1], v1[2], v1[3], a0, a1, a2, a3, b0, b1);")
        L.append("          " + b_load_expr(st_i, "oo_W2", "m_off + gid_e", "k0", Do).replace("stg->", "wcl->").replace("tg_m", "tg_e") + " PtxMmaM16N8K16(v2[0], v2[1], v2[2], v2[3], a0, a1, a2, a3, b0, b1);")
        L.append("        }")
        L.append("        ho_lo = PackH2Clamp(v1[0]*v2[0], v1[1]*v2[1]); ho_hi = PackH2Clamp(v1[2]*v2[2], v1[3]*v2[3]);")
        L.append("      };")
        L.append("      uint32_t oo0, oo1, oo2, oo3; eval_oo8(m0, oo0, oo1); eval_oo8(m0 + 8, oo2, oo3);")
        L.append("      asm volatile(\"\" : \"+l\"(wcl));")
        L.append("      #pragma unroll")
        L.append("      for (int nb = 0; nb < kNbE; ++nb) {")
        L.append("        uint32_t b0, b1;")
        L.append("        " + b_load_expr(st_i, "oo_Wpp", "nb * 8 + gid_e", "m0", Moo).replace("stg->", "wcl->").replace("tg_m", "tg_e") + " PtxMmaM16N8K16(res_pp[nb][0], res_pp[nb][1], res_pp[nb][2], res_pp[nb][3], oo0, oo1, oo2, oo3, b0, b1);")
        L.append("        " + b_load_expr(st_i, "oo_Wpm", "nb * 8 + gid_e", "m0", Moo).replace("stg->", "wcl->").replace("tg_m", "tg_e") + " PtxMmaM16N8K16(res_pm[nb][0], res_pm[nb][1], res_pm[nb][2], res_pm[nb][3], oo0, oo1, oo2, oo3, b0, b1);")
        L.append("      }")
        L.append("    }")
        L.append("    // X_se is now dead -> reuse full scr_u (128 * kMrgBigF floats) to merge ALL kNbE tiles in 1 barrier pair per branch!")
        L.append("    __syncthreads();")
        L.append("    constexpr int kMrgBigTiles = (kScrHalfs / 256) / 8;")
        L.append("    constexpr int kMrgChunk = (kNbE < kMrgBigTiles) ? kNbE : kMrgBigTiles;")
        L.append("    constexpr int kMrgStride = kMrgChunk * 8;")
        L.append("    const int r_lo_e = sq0_e + gid_e, r_hi_e = r_lo_e + 8;")
        L.append("    float* mrg_big = reinterpret_cast<float*>(sm.u.cat.scr_u);")
        L.append("    auto merge_even_all = [&](int h2_base, bool is_sub, const float (&res)[kNbE][4]) {")
        L.append("      #pragma unroll")
        L.append("      for (int nb0 = 0; nb0 < kNbE; nb0 += kMrgChunk) {")
        L.append("        if (ng_e == 0) {")
        L.append("          #pragma unroll")
        L.append("          for (int d = 0; d < kMrgChunk; ++d) if (nb0 + d < kNbE) {")
        L.append("            mrg_big[r_lo_e * kMrgStride + d * 8 + tg_e * 2 + 0] = res[nb0 + d][0];")
        L.append("            mrg_big[r_lo_e * kMrgStride + d * 8 + tg_e * 2 + 1] = res[nb0 + d][1];")
        L.append("            mrg_big[r_hi_e * kMrgStride + d * 8 + tg_e * 2 + 0] = res[nb0 + d][2];")
        L.append("            mrg_big[r_hi_e * kMrgStride + d * 8 + tg_e * 2 + 1] = res[nb0 + d][3];")
        L.append("          }")
        L.append("        }")
        L.append("        __syncthreads();")
        L.append("        if (ng_e == 1) {")
        L.append("          #pragma unroll")
        L.append("          for (int d = 0; d < kMrgChunk; ++d) if (nb0 + d < kNbE) {")
        L.append("            const int nb = nb0 + d;")
        L.append("            const int c_h2 = h2_base + nb * 4 + tg_e, c0 = c_h2 * 2;")
        L.append("            const float l0 = cw.ls2[c0], l1 = cw.ls2[c0 + 1];")
        L.append("            if (r_lo_e < kN) {")
        L.append("              const float a0 = mrg_big[r_lo_e * kMrgStride + d * 8 + tg_e * 2 + 0];")
        L.append("              const float a1 = mrg_big[r_lo_e * kMrgStride + d * 8 + tg_e * 2 + 1];")
        L.append("              const float d0 = is_sub ? (a0 - res[nb][0]) : (a0 + res[nb][0]);")
        L.append("              const float d1 = is_sub ? (a1 - res[nb][1]) : (a1 + res[nb][1]);")
        L.append("              uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_lo_e * kDtot) + SwizH2(r_lo_e, c_h2);")
        L.append("              const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, d0, x.x), fmaf(l1, d1, x.y));")
        L.append("            }")
        L.append("            if (r_hi_e < kN) {")
        L.append("              const float a0 = mrg_big[r_hi_e * kMrgStride + d * 8 + tg_e * 2 + 0];")
        L.append("              const float a1 = mrg_big[r_hi_e * kMrgStride + d * 8 + tg_e * 2 + 1];")
        L.append("              const float d0 = is_sub ? (a0 - res[nb][2]) : (a0 + res[nb][2]);")
        L.append("              const float d1 = is_sub ? (a1 - res[nb][3]) : (a1 + res[nb][3]);")
        L.append("              uint32_t* p = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r_hi_e * kDtot) + SwizH2(r_hi_e, c_h2);")
        L.append("              const float2 x = UnpackH2(*p); *p = PackH2(fmaf(l0, d0, x.x), fmaf(l1, d1, x.y));")
        L.append("            }")
        L.append("          }")
        L.append("        }")
        L.append("        __syncthreads();")
        L.append("      }")
        L.append("    };")
        L.append("    merge_even_all(0, false, res_pp);")
        L.append("    merge_even_all(kDeh / 2, true, res_pm);")
        L.append("  }")
        L.append("}")
        L.append("")

    if hetero_stages:
        for st_i in range(n_stages):
            emit_stage_fns(f"_{st_i}", st_i)
    else:
        emit_stage_fns("", 0)

    # Phase 1 (__forceinline__): S2_LLG_STEP + stem_proj -> writes u_s (& cold/warm X_s)!
    L.append("template <int kS>")
    L.append("__device__ __forceinline__ void V3RunPhase1PdeAndStem(const CoupledDevRuntime* __restrict__ rt, SmemLayoutV3& sm) {")
    L.append("  constexpr int kN = kS * kS;")
    L.append("  int tid = threadIdx.x; asm volatile(\"\" : \"+r\"(tid));")
    L.append("  const int gid = tid >> 7, cell = tid & 127;")
    L.append("  const bool active = (cell < kN);")
    L.append("  uint8_t* ct_s = sm.ct_s;")
    L.append("  float* Q_s = sm.u.pde.Q_s; float* Bf_q = sm.u.pde.Bf_q; float* st_buf = sm.u.pde.st_buf;")
    L.append("  const int is_warm = sm.task.is_warm, map_opp = sm.task.map_opp, kp_ticks = sm.task.kp_ticks;")
    L.append("  const float* init_S = sm.task.init_S;")
    L.append("  if (active) {")
    L.append("    const int r_c = cell / kS, c_c = cell - r_c * kS;")
    L.append("    const int s_cell = (map_opp != 0) ? (c_c * kS + r_c) : cell;")
    L.append("    for (int k = gid; k < kP; k += 4) {")
    L.append("      const int a = 2 * k, bb = 2 * k + 1;")
    L.append("      float xa, ya, za, xb, yb, zb;")
    L.append("      if (is_warm == 0 || init_S == nullptr) {")
    L.append("        const uint8_t t = ct_s[cell];")
    L.append("        xa = 0.0f; ya = 0.0f; za = (t == 0) ? 1.0f : (t == 1 ? -1.0f : 1.0f);")
    L.append("        xb = 0.0f; yb = 0.0f; zb = (t == 0) ? 1.0f : (t == 1 ? -1.0f : -1.0f);")
    L.append("      } else if (map_opp == 0) {")
    L.append("        xa = __ldg(&init_S[(3*a+0)*kN+cell]); ya = __ldg(&init_S[(3*a+1)*kN+cell]); za = __ldg(&init_S[(3*a+2)*kN+cell]);")
    L.append("        xb = __ldg(&init_S[(3*bb+0)*kN+cell]); yb = __ldg(&init_S[(3*bb+1)*kN+cell]); zb = __ldg(&init_S[(3*bb+2)*kN+cell]);")
    L.append("      } else {")
    L.append("        xa =  __ldg(&init_S[(3*bb+1)*kN+s_cell]); ya =  __ldg(&init_S[(3*bb+0)*kN+s_cell]); za = -__ldg(&init_S[(3*bb+2)*kN+s_cell]);")
    L.append("        xb =  __ldg(&init_S[(3*a+1)*kN+s_cell]);  yb =  __ldg(&init_S[(3*a+0)*kN+s_cell]);  zb = -__ldg(&init_S[(3*a+2)*kN+s_cell]);")
    L.append("      }")
    L.append("      Q_s[(0+k)*128+cell] = kInvSqrt2*(za-zb); Q_s[(kP+k)*128+cell] = kInvSqrt2*(za+zb);")
    L.append("      Q_s[(2*kP+2*k)*128+cell] = kInvSqrt2*(xa+yb); Q_s[(2*kP+2*k+1)*128+cell] = kInvSqrt2*(ya+xb);")
    L.append("      Q_s[(4*kP+2*k)*128+cell] = kInvSqrt2*(xa-yb); Q_s[(4*kP+2*k+1)*128+cell] = kInvSqrt2*(ya-xb);")
    L.append("    }")
    L.append("  } else {")
    L.append("    for (int dc = 0; dc < (kD / 4); ++dc) Q_s[(gid*(kD/4)+dc)*128+cell] = 0.0f;")
    L.append("  }")
    L.append("  __syncthreads();")
    L.append("  #pragma unroll 1")
    L.append("  for (int tk = 0; tk < kp_ticks; ++tk) {")
    L.append("    V3DevicePdeField<kS>(rt, sm);")
    L.append("    if (active) {")
    L.append("      for (int k = gid; k < kP; k += 4) {")
    L.append("        const int a = 2*k, bb = 2*k+1;")
    L.append("        const float qpp=Q_s[k*128+cell], qpm=Q_s[(kP+k)*128+cell], qmp0=Q_s[(2*kP+2*k)*128+cell], qmp1=Q_s[(2*kP+2*k+1)*128+cell], qmm0=Q_s[(4*kP+2*k)*128+cell], qmm1=Q_s[(4*kP+2*k+1)*128+cell];")
    L.append("        const float bpp=Bf_q[k*128+cell], bpm=Bf_q[(kP+k)*128+cell], bmp0=Bf_q[(2*kP+2*k)*128+cell], bmp1=Bf_q[(2*kP+2*k+1)*128+cell], bmm0=Bf_q[(4*kP+2*k)*128+cell], bmm1=Bf_q[(4*kP+2*k+1)*128+cell];")
    L.append("        auto cay = [&](int sp, float x, float y, float z, float Bx, float By, float Bz, float& nx, float& ny, float& nz) {")
    L.append("          const float cx=y*Bz-z*By, cy=z*Bx-x*Bz, cz=x*By-y*Bx, wa=c_pde.wa[sp], ga=c_pde.ga[sp];")
    L.append("          const float Ox=wa*Bx+ga*cx, Oy=wa*By+ga*cy, Oz=wa*Bz+ga*cz, On2=Ox*Ox+Oy*Oy+Oz*Oz;")
    L.append("          const float inv=1.0f/(1.0f+0.25f*On2), Os=Ox*x+Oy*y+Oz*z, k1=1.0f-0.25f*On2;")
    L.append("          nx=(k1*x+(Oy*z-Oz*y)+0.5f*Os*Ox)*inv; ny=(k1*y+(Oz*x-Ox*z)+0.5f*Os*Oy)*inv; nz=(k1*z+(Ox*y-Oy*x)+0.5f*Os*Oz)*inv;")
    L.append("        };")
    L.append("        float nxa, nya, nza, nxb, nyb, nzb;")
    L.append("        cay(a,  kInvSqrt2*(qmp0+qmm0), kInvSqrt2*(qmp1+qmm1), kInvSqrt2*(qpm+qpp), kInvSqrt2*(bmp0+bmm0), kInvSqrt2*(bmp1+bmm1), kInvSqrt2*(bpm+bpp), nxa, nya, nza);")
    L.append("        cay(bb, kInvSqrt2*(qmp1-qmm1), kInvSqrt2*(qmp0-qmm0), kInvSqrt2*(qpm-qpp), kInvSqrt2*(bmp1-bmm1), kInvSqrt2*(bmp0-bmm0), kInvSqrt2*(bpm-bpp), nxb, nyb, nzb);")
    L.append("        Q_s[k*128+cell]=kInvSqrt2*(nza-nzb); Q_s[(kP+k)*128+cell]=kInvSqrt2*(nza+nzb);")
    L.append("        Q_s[(2*kP+2*k)*128+cell]=kInvSqrt2*(nxa+nyb); Q_s[(2*kP+2*k+1)*128+cell]=kInvSqrt2*(nya+nxb);")
    L.append("        Q_s[(4*kP+2*k)*128+cell]=kInvSqrt2*(nxa-nyb); Q_s[(4*kP+2*k+1)*128+cell]=kInvSqrt2*(nya-nxb);")
    L.append("      }")
    L.append("    }")
    L.append("    __syncthreads();")
    L.append("  }")
    L.append("  float* out_S = sm.task.out_S;")
    L.append("  if (out_S != nullptr && active) {")
    L.append("    for (int k = gid; k < kP; k += 4) {")
    L.append("      const int a = 2*k, bb = 2*k+1;")
    L.append("      const float qpp=Q_s[k*128+cell], qpm=Q_s[(kP+k)*128+cell], qmp0=Q_s[(2*kP+2*k)*128+cell], qmp1=Q_s[(2*kP+2*k+1)*128+cell], qmm0=Q_s[(4*kP+2*k)*128+cell], qmm1=Q_s[(4*kP+2*k+1)*128+cell];")
    L.append("      out_S[(3*a+0)*kN+cell]=kInvSqrt2*(qmp0+qmm0); out_S[(3*a+1)*kN+cell]=kInvSqrt2*(qmp1+qmm1); out_S[(3*a+2)*kN+cell]=kInvSqrt2*(qpm+qpp);")
    L.append("      out_S[(3*bb+0)*kN+cell]=kInvSqrt2*(qmp1-qmm1); out_S[(3*bb+1)*kN+cell]=kInvSqrt2*(qmp0-qmm0); out_S[(3*bb+2)*kN+cell]=kInvSqrt2*(qpm-qpp);")
    L.append("    }")
    L.append("  }")
    L.append("  V3DevicePdeField<kS>(rt, sm);")
    L.append("  constexpr int kUePerT = kDeh / 2, kUoPerT = kDoh / 2;")
    L.append("  float u_e[kUePerT]{}, u_o[kUoPerT]{};")
    L.append("  if (active && gid < 2) {")
    L.append("    const int r_c = cell / kS, c_c = cell - r_c * kS; const uint8_t t = ct_s[cell];")
    L.append("    const float e_tb = (r_c == 0 || r_c == kS - 1) ? 1.0f : 0.0f, e_lr = (c_c == 0 || c_c == kS - 1) ? 1.0f : 0.0f;")
    L.append("    const int fb = gid * kFpp;")
    L.append("    #pragma unroll 1")
    L.append("    for (int k = 0; k < kP; ++k) {")
    L.append("      const float qpp=Q_s[k*128+cell], qpm=Q_s[(kP+k)*128+cell], qmp0=Q_s[(2*kP+2*k)*128+cell], qmp1=Q_s[(2*kP+2*k+1)*128+cell], qmm0=Q_s[(4*kP+2*k)*128+cell], qmm1=Q_s[(4*kP+2*k+1)*128+cell];")
    L.append("      const float bpp=Bf_q[k*128+cell], bpm=Bf_q[(kP+k)*128+cell], bmp0=Bf_q[(2*kP+2*k)*128+cell], bmp1=Bf_q[(2*kP+2*k+1)*128+cell], bmm0=Bf_q[(4*kP+2*k)*128+cell], bmm1=Bf_q[(4*kP+2*k+1)*128+cell];")
    L.append("      const float sax=kInvSqrt2*(qmp0+qmm0), say=kInvSqrt2*(qmp1+qmm1), saz=kInvSqrt2*(qpm+qpp), sbx=kInvSqrt2*(qmp1-qmm1), sby=kInvSqrt2*(qmp0-qmm0), sbz=kInvSqrt2*(qpm-qpp);")
    L.append("      const float bax=kInvSqrt2*(bmp0+bmm0), bay=kInvSqrt2*(bmp1+bmm1), baz=kInvSqrt2*(bpm+bpp), bbx=kInvSqrt2*(bmp1-bmm1), bby=kInvSqrt2*(bmp0-bmm0), bbz=kInvSqrt2*(bpm-bpp);")
    L.append("      const float tqax=say*baz-saz*bay, tqay=saz*bax-sax*baz, tqaz=sax*bay-say*bax, tqbx=sby*bbz-sbz*bby, tqby=sbz*bbx-sbx*bbz, tqbz=sbx*bby-sby*bbx;")
    L.append("      const float sba=sax*bax+say*bay+saz*baz, sbb=sbx*bbx+sby*bby+sbz*bbz, q1a=sax*sax-say*say, q1b=sbx*sbx-sby*sby, q2a=2*sax*say, q2b=2*sbx*sby;")
    L.append("      const float tn2a=tqax*tqax+tqay*tqay+tqaz*tqaz, tn2b=tqbx*tqbx+tqby*tqby+tqbz*tqbz;")
    L.append("      if (gid == 0) { st_buf[(fb+k)*128+cell]=qpp; st_buf[(fb+kP+k)*128+cell]=bpp; st_buf[(fb+2*kP+k)*128+cell]=kInvSqrt2*(sba+sbb); st_buf[(fb+3*kP+k)*128+cell]=kInvSqrt2*(q1a-q1b); st_buf[(fb+4*kP+k)*128+cell]=kInvSqrt2*(q2a+q2b); st_buf[(fb+5*kP+k)*128+cell]=kInvSqrt2*(tn2a+tn2b); }")
    L.append("      else          { st_buf[(fb+k)*128+cell]=qpm; st_buf[(fb+kP+k)*128+cell]=bpm; st_buf[(fb+2*kP+k)*128+cell]=kInvSqrt2*(sba-sbb); st_buf[(fb+3*kP+k)*128+cell]=kInvSqrt2*(q1a+q1b); st_buf[(fb+4*kP+k)*128+cell]=kInvSqrt2*(q2a-q2b); st_buf[(fb+5*kP+k)*128+cell]=kInvSqrt2*(tn2a-tn2b); }")
    L.append("    }")
    L.append("    if (gid == 0) { st_buf[(fb+6*kP)*128+cell]=(t!=2)?1.0f:0.0f; st_buf[(fb+6*kP+1)*128+cell]=(t==2)?1.0f:0.0f; st_buf[(fb+6*kP+2)*128+cell]=e_tb+e_lr; }")
    L.append("    else          { st_buf[(fb+6*kP)*128+cell]=(t==0)?1.0f:(t==1?-1.0f:0.0f); st_buf[(fb+6*kP+1)*128+cell]=e_tb-e_lr; }")
    L.append("  }")
    L.append("  __syncthreads();")
    L.append("  if (active) {")
    L.append("    const int ob = (gid & 1) * kUePerT;")
    L.append("    if (gid < 2) {")
    L.append("      #pragma unroll")
    L.append("      for (int o = 0; o < kUePerT; ++o) u_e[o] = __ldg(&rt->st_bpp[ob + o]);")
    L.append("      #pragma unroll 1")
    L.append("      for (int k = 0; k < kFpp; ++k) { const float fk = st_buf[k*128+cell];")
    L.append("        #pragma unroll")
    L.append("        for (int o = 0; o < kUePerT; ++o) u_e[o] = fmaf(__ldg(&rt->st_Wpp[(ob+o)*kFpp+k]), fk, u_e[o]); }")
    L.append("    } else {")
    L.append("      #pragma unroll 1")
    L.append("      for (int k = 0; k < kFpm; ++k) { const float fk = st_buf[(kFpp+k)*128+cell];")
    L.append("        #pragma unroll")
    L.append("        for (int o = 0; o < kUePerT; ++o) u_e[o] = fmaf(__ldg(&rt->st_Wpm[(ob+o)*kFpm+k]), fk, u_e[o]); }")
    L.append("    }")
    L.append("  }")
    L.append("  __syncthreads();")
    L.append("  if (active && gid < 2) {")
    L.append("    const int r_c = cell / kS, c_c = cell - r_c * kS;")
    L.append("    const float o_tb = float(r_c == 0) - float(r_c == kS - 1), o_lr = float(c_c == 0) - float(c_c == kS - 1);")
    L.append("    const int fb = gid * kFmp;")
    L.append("    #pragma unroll 1")
    L.append("    for (int k = 0; k < kP; ++k) {")
    L.append("      const float qpp=Q_s[k*128+cell], qpm=Q_s[(kP+k)*128+cell], qmp0=Q_s[(2*kP+2*k)*128+cell], qmp1=Q_s[(2*kP+2*k+1)*128+cell], qmm0=Q_s[(4*kP+2*k)*128+cell], qmm1=Q_s[(4*kP+2*k+1)*128+cell];")
    L.append("      const float bpp=Bf_q[k*128+cell], bpm=Bf_q[(kP+k)*128+cell], bmp0=Bf_q[(2*kP+2*k)*128+cell], bmp1=Bf_q[(2*kP+2*k+1)*128+cell], bmm0=Bf_q[(4*kP+2*k)*128+cell], bmm1=Bf_q[(4*kP+2*k+1)*128+cell];")
    L.append("      const float sax=kInvSqrt2*(qmp0+qmm0), say=kInvSqrt2*(qmp1+qmm1), saz=kInvSqrt2*(qpm+qpp), sbx=kInvSqrt2*(qmp1-qmm1), sby=kInvSqrt2*(qmp0-qmm0), sbz=kInvSqrt2*(qpm-qpp);")
    L.append("      const float bax=kInvSqrt2*(bmp0+bmm0), bay=kInvSqrt2*(bmp1+bmm1), baz=kInvSqrt2*(bpm+bpp), bbx=kInvSqrt2*(bmp1-bmm1), bby=kInvSqrt2*(bmp0-bmm0), bbz=kInvSqrt2*(bpm-bpp);")
    L.append("      const float tqax=say*baz-saz*bay, tqay=saz*bax-sax*baz, tqbx=sby*bbz-sbz*bby, tqby=sbz*bbx-sbx*bbz;")
    L.append("      if (gid == 0) { st_buf[(fb+k)*128+cell]=qmp0; st_buf[(fb+kP+k)*128+cell]=qmp1; st_buf[(fb+2*kP+k)*128+cell]=bmp0; st_buf[(fb+3*kP+k)*128+cell]=bmp1; st_buf[(fb+4*kP+k)*128+cell]=kInvSqrt2*(tqax+tqby); st_buf[(fb+5*kP+k)*128+cell]=kInvSqrt2*(tqay+tqbx); }")
    L.append("      else          { st_buf[(fb+k)*128+cell]=qmm0; st_buf[(fb+kP+k)*128+cell]=qmm1; st_buf[(fb+2*kP+k)*128+cell]=bmm0; st_buf[(fb+3*kP+k)*128+cell]=bmm1; st_buf[(fb+4*kP+k)*128+cell]=kInvSqrt2*(tqax-tqby); st_buf[(fb+5*kP+k)*128+cell]=kInvSqrt2*(tqay-tqbx); }")
    L.append("    }")
    L.append("    st_buf[(fb+6*kP)*128+cell] = (gid == 0) ? (o_tb + o_lr) : (o_tb - o_lr);")
    L.append("  }")
    L.append("  __syncthreads();")
    L.append("  if (active) {")
    L.append("    const int ob = (gid & 1) * kUoPerT;")
    L.append("    if (gid < 2) {")
    L.append("      #pragma unroll 1")
    L.append("      for (int k = 0; k < kFmp; ++k) { const float fk = st_buf[k*128+cell];")
    L.append("        #pragma unroll")
    L.append("        for (int o = 0; o < kUoPerT; ++o) u_o[o] = fmaf(__ldg(&rt->st_Wmp[(ob+o)*kFmp+k]), fk, u_o[o]); }")
    L.append("    } else {")
    L.append("      #pragma unroll 1")
    L.append("      for (int k = 0; k < kFmm; ++k) { const float fk = st_buf[(kFmp+k)*128+cell];")
    L.append("        #pragma unroll")
    L.append("        for (int o = 0; o < kUoPerT; ++o) u_o[o] = fmaf(__ldg(&rt->st_Wmm[(ob+o)*kFmm+k]), fk, u_o[o]); }")
    L.append("    }")
    L.append("  }")
    L.append("  __syncthreads();")
    L.append("  __half* X_s = sm.u.cat.X_s; __half* u_s = sm.u.cat.u_s;")
    L.append("  const int br_g = gid >> 1, hg = gid & 1, e_ch = br_g*kDeh + hg*kUePerT, o_ch = kDe + br_g*kDoh + hg*kUoPerT;")
    L.append("  if (active) {")
    L.append("    #pragma unroll")
    L.append("    for (int i = 0; i < kUePerT; ++i) { const __half hv = __float2half_rn(u_e[i]); const int sw = SwizH(cell, e_ch+i); u_s[cell*kDtot+sw] = hv; X_s[cell*kDtot+sw] = hv; }")
    L.append("    #pragma unroll")
    L.append("    for (int i = 0; i < kUoPerT; ++i) { const __half hv = __float2half_rn(u_o[i]); const int sw = SwizH(cell, o_ch+i); u_s[cell*kDtot+sw] = hv; X_s[cell*kDtot+sw] = hv; }")
    L.append("  } else {")
    L.append("    const int h2_per = (kDtot / 2) / 4;")
    L.append("    #pragma unroll")
    L.append("    for (int i = 0; i < h2_per; ++i) { reinterpret_cast<uint32_t*>(X_s + cell*kDtot)[gid*h2_per+i] = 0u; reinterpret_cast<uint32_t*>(u_s + cell*kDtot)[gid*h2_per+i] = 0u; }")
    L.append("  }")
    L.append("  __syncthreads();")
    L.append("}")
    L.append("")

    # Phase 3 (__forceinline__): Readout Head + Masked Softmax
    L.append("template <int kS>")
    L.append("__device__ __forceinline__ void V3RunReadout(const CoupledDevRuntime* __restrict__ rt, SmemLayoutV3& sm) {")
    L.append("  constexpr int kN = kS * kS;")
    L.append("  int tid = threadIdx.x; asm volatile(\"\" : \"+r\"(tid));")
    L.append("  const int wid = tid >> 5, lane = tid & 31, gid = tid >> 7, cell = tid & 127;")
    L.append("  const bool active = (cell < kN);")
    L.append("  V3ComputeInvRms<kS>(sm, gid, cell, active);")
    L.append("  __half* X_s = sm.u.cat.X_s; float* z_s = reinterpret_cast<float*>(sm.u.cat.scr_u); float* pol_p = z_s + 208;")
    L.append("  constexpr float kInvN = 1.0f / float(kN);")
    L.append("  const int j0 = lane * 4;")
    L.append("  const float4 r4 = LdF4(&sm.inv_rms[j0]);")
    L.append("  for (int c = wid; c < kDtot; c += 16) {")
    L.append("    const float g = c_pde.gf[c];")
    L.append("    const float v0 = (j0+0 < kN) ? (__half2float(X_s[(j0+0)*kDtot + SwizH(j0+0, c)]) * r4.x * g) : 0.0f;")
    L.append("    const float v1 = (j0+1 < kN) ? (__half2float(X_s[(j0+1)*kDtot + SwizH(j0+1, c)]) * r4.y * g) : 0.0f;")
    L.append("    const float v2 = (j0+2 < kN) ? (__half2float(X_s[(j0+2)*kDtot + SwizH(j0+2, c)]) * r4.z * g) : 0.0f;")
    L.append("    const float v3 = (j0+3 < kN) ? (__half2float(X_s[(j0+3)*kDtot + SwizH(j0+3, c)]) * r4.w * g) : 0.0f;")
    L.append("    float s1 = (v0+v1)+(v2+v3), s2 = v0*v0+v1*v1+v2*v2+v3*v3;")
    L.append("    for (int off = 16; off > 0; off >>= 1) { s1 += __shfl_down_sync(0xFFFFFFFFu, s1, off); s2 += __shfl_down_sync(0xFFFFFFFFu, s2, off); }")
    L.append("    if (lane == 0) { if (c < kDe) { z_s[c] = s1 * kInvN; z_s[kDe + c] = sqrtf(s2 * kInvN + 1e-6f); } else z_s[2*kDe + (c - kDe)] = sqrtf(s2 * kInvN + 1e-6f); }")
    L.append("  }")
    L.append("  if (wid == 15) {")
    L.append("    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;")
    L.append("    for (int s = 0; s < 4; ++s) if (j0 + s < kN) { const uint8_t t = sm.ct_s[j0 + s]; c0 += (t == 0); c1 += (t == 1); c2 += (t == 2); }")
    L.append("    for (int off = 16; off > 0; off >>= 1) { c0 += __shfl_down_sync(0xFFFFFFFFu, c0, off); c1 += __shfl_down_sync(0xFFFFFFFFu, c1, off); c2 += __shfl_down_sync(0xFFFFFFFFu, c2, off); }")
    L.append("    if (lane == 0) { z_s[2*kDe + kDo + 0] = c0 * kInvN; z_s[2*kDe + kDo + 1] = c1 * kInvN; z_s[2*kDe + kDo + 2] = c2 * kInvN; }")
    L.append("  }")
    L.append("  __syncthreads();")
    L.append("  if (tid < kPr) { float a = 0.0f; for (int c = 0; c < kZ; ++c) a = fmaf(__ldg(&rt->p_V[tid * kZ + c]), z_s[c], a); sm.vz_s[tid] = a; }")
    L.append("  __syncthreads();")
    L.append("  if (tid < kDe) { float a = c_pde.p_w[tid]; for (int r = 0; r < kPr; ++r) a = fmaf(sm.vz_s[r], __ldg(&rt->p_U[r * kDe + tid]), a); sm.p_eff[tid] = a * c_pde.gf[tid]; }")
    L.append("  __syncthreads();")
    L.append("  const int b = sm.task.b, softmax_out = sm.task.softmax_out;")
    L.append("  if (gid == 0) {")
    L.append("    float lg = 0.0f;")
    L.append("    if (active) {")
    L.append("      const uint32_t* xu = reinterpret_cast<const uint32_t*>(X_s + cell * kDtot);")
    L.append("      for (int h2 = 0; h2 < kDe / 2; ++h2) { const float2 xv = UnpackH2(xu[SwizH2(cell, h2)]); lg = fmaf(sm.p_eff[h2*2], xv.x, fmaf(sm.p_eff[h2*2+1], xv.y, lg)); }")
    L.append("      lg = fmaf(lg, sm.inv_rms[cell], c_pde.p_b);")
    L.append("      if (!softmax_out) sm.task.logits_out[size_t(b) * kN + cell] = lg;")
    L.append("    }")
    L.append("    pol_p[cell] = lg;")
    L.append("  }")
    L.append("  __syncthreads();")
    L.append("  if (wid == 0) {")
    L.append("    const float4 lg4 = LdF4(&pol_p[j0]);")
    L.append("    const bool any_emp = (z_s[2*kDe + kDo + 2] > 0.0f);")
    L.append("    const bool e0 = (j0+0 < kN) && (!any_emp || sm.ct_s[j0+0] == 2), e1 = (j0+1 < kN) && (!any_emp || sm.ct_s[j0+1] == 2);")
    L.append("    const bool e2 = (j0+2 < kN) && (!any_emp || sm.ct_s[j0+2] == 2), e3 = (j0+3 < kN) && (!any_emp || sm.ct_s[j0+3] == 2);")
    L.append("    float mx = -1e30f; if (e0) mx = fmaxf(mx, lg4.x); if (e1) mx = fmaxf(mx, lg4.y); if (e2) mx = fmaxf(mx, lg4.z); if (e3) mx = fmaxf(mx, lg4.w);")
    L.append("    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));")
    L.append("    const float p0 = e0 ? FastExp2((lg4.x - mx) * kLog2E) : 0.0f, p1 = e1 ? FastExp2((lg4.y - mx) * kLog2E) : 0.0f;")
    L.append("    const float p2 = e2 ? FastExp2((lg4.z - mx) * kLog2E) : 0.0f, p3 = e3 ? FastExp2((lg4.w - mx) * kLog2E) : 0.0f;")
    L.append("    float zs = (p0 + p1) + (p2 + p3); for (int off = 16; off > 0; off >>= 1) zs += __shfl_xor_sync(0xFFFFFFFFu, zs, off);")
    L.append("    const float inv = 1.0f / fmaxf(zs, 1e-12f);")
    L.append("    const float n0 = p0 * inv, n1 = p1 * inv, n2 = p2 * inv, n3 = p3 * inv;")
    L.append("    if (softmax_out) { float* lo = sm.task.logits_out + size_t(b) * kN; if (j0+0 < kN) lo[j0+0] = n0; if (j0+1 < kN) lo[j0+1] = n1; if (j0+2 < kN) lo[j0+2] = n2; if (j0+3 < kN) lo[j0+3] = n3; }")
    L.append("    StF4(&pol_p[j0], make_float4(n0, n1, n2, n3));")
    L.append("  }")
    L.append("  __syncthreads();")
    L.append("  { const float4 p4 = LdF4(&pol_p[j0]), r4p = LdF4(&sm.inv_rms[j0]);")
    L.append("    const float pr0 = p4.x*r4p.x, pr1 = p4.y*r4p.y, pr2 = p4.z*r4p.z, pr3 = p4.w*r4p.w;")
    L.append("    for (int c = wid; c < kDe; c += 16) {")
    L.append("      const float x0 = (j0+0 < kN) ? __half2float(X_s[(j0+0)*kDtot + SwizH(j0+0, c)]) : 0.0f;")
    L.append("      const float x1 = (j0+1 < kN) ? __half2float(X_s[(j0+1)*kDtot + SwizH(j0+1, c)]) : 0.0f;")
    L.append("      const float x2 = (j0+2 < kN) ? __half2float(X_s[(j0+2)*kDtot + SwizH(j0+2, c)]) : 0.0f;")
    L.append("      const float x3 = (j0+3 < kN) ? __half2float(X_s[(j0+3)*kDtot + SwizH(j0+3, c)]) : 0.0f;")
    L.append("      float s = c_pde.gf[c] * (pr0*x0 + pr1*x1 + pr2*x2 + pr3*x3);")
    L.append("      for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);")
    L.append("      if (lane == 0) z_s[kDe + c] = s;")
    L.append("    }")
    L.append("  }")
    L.append("  __syncthreads();")
    L.append("  if (tid == 32) { float sv = c_pde.h_bv; for (int c = 0; c < kZval; ++c) sv = fmaf(c_pde.h_wv[c], z_s[c], sv); sm.task.val_out[b] = FastTanh(sv); }")
    L.append("  else if (tid == 64 && sm.task.mar_out) { float sm_ = c_pde.h_bm; for (int c = 0; c < kZval; ++c) sm_ = fmaf(c_pde.h_wm[c], z_s[c], sm_); sm.task.mar_out[b] = FastTanh(sm_); }")
    L.append("}")
    L.append("")

    # Ultra-lean top-level body shared by flat `k_v3_coupled_cascade<kS>` and direct-pool `k_v3_coupled_cascade_pool<kS, PoolX>`!
    L.append("template <int kS, typename PoolX>")
    L.append("__device__ __forceinline__ void V3CoupledCascadeBody(")
    L.append("    const CoupledDevRuntime* __restrict__ rt,")
    L.append("    const uint8_t* __restrict__ ct_all,")
    L.append("    const PoolTaskV3* __restrict__ tasks,")
    L.append("    uint8_t* __restrict__ pool_base,")
    L.append("    size_t pool_slot_bytes,")
    L.append("    const float* __restrict__ init_S_all,")
    L.append("    const PoolX* __restrict__ init_X_all,")
    L.append("    float* __restrict__ out_S_all,")
    L.append("    PoolX* __restrict__ out_X_all,")
    L.append("    float* __restrict__ logits_out,")
    L.append("    float* __restrict__ val_out,")
    L.append("    float* __restrict__ mar_out,")
    L.append("    int B, int kp_ticks, int kc_pack, int is_warm, int map_opp, int softmax_out) {")
    L.append("  constexpr int kN = kS * kS;")
    L.append("  constexpr size_t kSBytes = size_t(kD) * kN * sizeof(float);")
    L.append("  const int b = blockIdx.x; if (b >= B) return;")
    L.append("  extern __shared__ char smem_raw[];")
    L.append("  SmemLayoutV3& sm = *reinterpret_cast<SmemLayoutV3*>(smem_raw);")
    L.append("  { int tid = threadIdx.x; asm volatile(\"\" : \"+r\"(tid));")
    L.append("    const int gid = tid >> 7, cell = tid & 127;")
    L.append("    if (tid == 0) {")
    L.append("      sm.task.logits_out  = logits_out;")
    L.append("      sm.task.val_out     = val_out;")
    L.append("      sm.task.mar_out     = mar_out;")
    L.append("      sm.task.b           = b;")
    L.append("      sm.task.softmax_out = softmax_out;")
    L.append("      if (tasks != nullptr) {")
    L.append("        const PoolTaskV3 tk = tasks[b];")
    L.append("        const int warm_l = (tk.is_warm != 0 && tk.parent_sid >= 0 && pool_base != nullptr) ? 1 : 0;")
    L.append("        sm.task.kp_ticks = int(tk.kp);")
    L.append("        sm.task.kc_pack  = int(tk.kc);")
    L.append("        sm.task.is_warm  = warm_l;")
    L.append("        sm.task.map_opp  = (tk.map_opp != 0) ? 1 : 0;")
    L.append("        if (warm_l) {")
    L.append("          const uint8_t* p = pool_base + size_t(tk.parent_sid) * pool_slot_bytes;")
    L.append("          sm.task.init_S = reinterpret_cast<const float*>(p);")
    L.append("          sm.task.init_X = p + kSBytes;")
    L.append("        } else {")
    L.append("          sm.task.init_S = nullptr; sm.task.init_X = nullptr;")
    L.append("        }")
    L.append("        if (tk.dst_sid >= 0 && pool_base != nullptr) {")
    L.append("          uint8_t* p = pool_base + size_t(tk.dst_sid) * pool_slot_bytes;")
    L.append("          sm.task.out_S = reinterpret_cast<float*>(p);")
    L.append("          sm.task.out_X = p + kSBytes;")
    L.append("        } else {")
    L.append("          sm.task.out_S = nullptr; sm.task.out_X = nullptr;")
    L.append("        }")
    L.append("        int rem = int(tk.kc);")
    L.append("        for (int si = 0; si < kNumStages; ++si) { const int sh = rem / (kNumStages - si); sm.task.nt_s[si] = sh; rem -= sh; }")
    L.append("      } else {")
    L.append("        sm.task.init_S   = (init_S_all != nullptr) ? (init_S_all + size_t(b) * kD * kN) : nullptr;")
    L.append("        sm.task.init_X   = (init_X_all != nullptr) ? static_cast<const void*>(init_X_all + size_t(b) * (kNumStages * kDtot) * kN) : nullptr;")
    L.append("        sm.task.out_S    = (out_S_all  != nullptr) ? (out_S_all  + size_t(b) * kD * kN) : nullptr;")
    L.append("        sm.task.out_X    = (out_X_all  != nullptr) ? static_cast<void*>(out_X_all  + size_t(b) * (kNumStages * kDtot) * kN) : nullptr;")
    L.append("        sm.task.kp_ticks = kp_ticks; sm.task.kc_pack = kc_pack;")
    L.append("        sm.task.is_warm  = is_warm; sm.task.map_opp = map_opp;")
    for si in range(n_stages):
        kd = int(stages[si].get("k_cold", 4))
        L.append(f"        sm.task.nt_s[{si}] = (kc_pack == 0) ? {kd} : ((kc_pack >> {8 * si}) & 0xFF);")
    L.append("      }")
    L.append("    }")
    L.append("    if (gid == 0) sm.ct_s[cell] = (cell < kN) ? __ldg(&ct_all[size_t(b) * kN + cell]) : uint8_t(2);")
    L.append("  }")
    L.append("  __syncthreads();")
    L.append("  V3RunPhase1PdeAndStem<kS>(rt, sm);")
    L.append("  auto load_warm_X = [&](int x_off) {")
    L.append("    int tid_l = threadIdx.x; asm volatile(\"\" : \"+r\"(tid_l));")
    L.append("    const int gid_l = tid_l >> 7, cell_l = tid_l & 127;")
    L.append("    const PoolX* ix = reinterpret_cast<const PoolX*>(sm.task.init_X);")
    L.append("    if (sm.task.is_warm == 0 || ix == nullptr || cell_l >= kN) return;")
    L.append("    const int r_c = cell_l / kS, c_c = cell_l - r_c * kS, s_cell = (sm.task.map_opp != 0) ? (c_c*kS+r_c) : cell_l;")
    L.append("    const int c_per = kDtot / 4, c_beg = gid_l * c_per;")
    L.append("    const PoolX* src = ix + size_t(x_off) * kN;")
    L.append("    #pragma unroll 1")
    L.append("    for (int dc = 0; dc < c_per; ++dc) {")
    L.append("      const int ch = c_beg + dc;")
    L.append("      const bool neg = (sm.task.map_opp != 0) && ((ch >= kDeh && ch < kDe) || (ch >= kDe + kDoh));")
    L.append("      float v;")
    L.append("      if constexpr (sizeof(PoolX) == 2) { v = __half2float(__ldg(&src[size_t(ch)*kN + s_cell])); }")
    L.append("      else                              { v = __ldg(&src[size_t(ch)*kN + s_cell]); }")
    L.append("      sm.u.cat.X_s[cell_l*kDtot + SwizH(cell_l, ch)] = __float2half_rn(neg ? -v : v);")
    L.append("    }")
    L.append("  };")
    L.append("  auto save_out_X = [&](int x_off) {")
    L.append("    int tid_s = threadIdx.x; asm volatile(\"\" : \"+r\"(tid_s));")
    L.append("    const int gid_s = tid_s >> 7, cell_s = tid_s & 127;")
    L.append("    PoolX* ox = reinterpret_cast<PoolX*>(sm.task.out_X);")
    L.append("    if (ox == nullptr || cell_s >= kN) return;")
    L.append("    PoolX* dst = ox + size_t(x_off) * kN;")
    L.append("    const int c_per = kDtot / 4, c_beg = gid_s * c_per;")
    L.append("    #pragma unroll 1")
    L.append("    for (int dc = 0; dc < c_per; ++dc) {")
    L.append("      const int ch = c_beg + dc;")
    L.append("      const __half hv = sm.u.cat.X_s[cell_s*kDtot + SwizH(cell_s, ch)];")
    L.append("      if constexpr (sizeof(PoolX) == 2) { dst[size_t(ch)*kN + cell_s] = hv; }")
    L.append("      else                              { dst[size_t(ch)*kN + cell_s] = __half2float(hv); }")
    L.append("    }")
    L.append("  };")
    L.append("  if (sm.task.nt_s[0] > 0) load_warm_X(0);")
    L.append("  __syncthreads();")
    if not hetero_stages:
        k_def_expr = "4"
        for si in range(n_stages - 1, -1, -1):
            kd = int(stages[si].get("k_cold", 4))
            k_def_expr = f"{kd}" if si == n_stages - 1 else f"((st == {si}) ? {kd} : {k_def_expr})"
        L.append("  #pragma unroll 1")
        L.append("  for (int st = 0; st < kNumStages; ++st) {")
        L.append("    if (st > 0) {")
        L.append("      int tid_a = threadIdx.x; asm volatile(\"\" : \"+r\"(tid_a));")
        L.append("      const int c_h2 = tid_a & 63, r_off = tid_a >> 6;")
        L.append("      if (c_h2 < kDtot / 2) {")
        if has_u_skip:
            L.append("        const int c0 = c_h2 * 2;")
            L.append("        const float omb0 = 1.0f - c_pde.skip_u_beta[c0], omb1 = 1.0f - c_pde.skip_u_beta[c0 + 1];")
            L.append("        const float bs0  = c_pde.skip_u_bs[c0], bs1 = c_pde.skip_u_bs[c0 + 1];")
            L.append("        const bool is_cold = (sm.task.is_warm == 0);")
            L.append("        #pragma unroll 1")
            L.append("        for (int r = r_off; r < kN; r += 8) {")
            L.append("          const int sw = SwizH2(r, c_h2);")
            L.append("          uint32_t* xp = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r*kDtot) + sw;")
            L.append("          uint32_t* up = reinterpret_cast<uint32_t*>(sm.u.cat.u_s + r*kDtot) + sw;")
            L.append("          const float2 xa = UnpackH2(*xp), us = UnpackH2(*up);")
            L.append("          const uint32_t anc = PackH2(fmaf(omb0, xa.x, bs0 * us.x), fmaf(omb1, xa.y, bs1 * us.y));")
            L.append("          *up = anc; if (is_cold) *xp = anc;")
            L.append("        }")
        else:
            L.append("        #pragma unroll 1")
            L.append("        for (int r = r_off; r < kN; r += 8) {")
            L.append("          const int sw = SwizH2(r, c_h2);")
            L.append("          *(reinterpret_cast<uint32_t*>(sm.u.cat.u_s + r*kDtot) + sw) = *(reinterpret_cast<const uint32_t*>(sm.u.cat.X_s + r*kDtot) + sw);")
            L.append("        }")
        L.append("      }")
        L.append("      __syncthreads();")
        L.append("      load_warm_X(st * kDtot);")
        L.append("      __syncthreads();")
        L.append("    }")
        L.append("    if (threadIdx.x == 0) sm.task.cur_nt = sm.task.nt_s[st];")
        L.append("    __syncthreads();")
        L.append("    #pragma unroll 1")
        L.append("    for (int tk = 0; tk < *(const volatile int*)&sm.task.cur_nt; ++tk) {")
        L.append("      V3StageLocal<kS>(rt, st, sm, (sm.task.is_warm != 0) || (tk > 0));")
        L.append("      V3StageAttn<kS>(rt, st, sm);")
        L.append("      V3StageMlp<kS>(rt, st, sm);")
        L.append("    }")
        L.append("    save_out_X(st * kDtot);")
        L.append("    __syncthreads();")
        L.append("  }")
    else:
        for st_i in range(n_stages):
            k_def = int(stages[st_i].get("k_cold", 4))
            sfx_i = f"_{st_i}"
            if st_i > 0:
                L.append("  { int tid_a = threadIdx.x; asm volatile(\"\" : \"+r\"(tid_a));")
                L.append("    const int c_h2 = tid_a & 63, r_off = tid_a >> 6;")
                L.append("    if (c_h2 < kDtot / 2) {")
                if has_u_skip:
                    L.append("      const int c0 = c_h2 * 2;")
                    L.append("      const float omb0 = 1.0f - c_pde.skip_u_beta[c0], omb1 = 1.0f - c_pde.skip_u_beta[c0 + 1];")
                    L.append("      const float bs0  = c_pde.skip_u_bs[c0], bs1 = c_pde.skip_u_bs[c0 + 1];")
                    L.append("      const bool is_cold = (sm.task.is_warm == 0);")
                    L.append("      #pragma unroll 1")
                    L.append("      for (int r = r_off; r < kN; r += 8) {")
                    L.append("        const int sw = SwizH2(r, c_h2);")
                    L.append("        uint32_t* xp = reinterpret_cast<uint32_t*>(sm.u.cat.X_s + r*kDtot) + sw;")
                    L.append("        uint32_t* up = reinterpret_cast<uint32_t*>(sm.u.cat.u_s + r*kDtot) + sw;")
                    L.append("        const float2 xa = UnpackH2(*xp), us = UnpackH2(*up);")
                    L.append("        const uint32_t anc = PackH2(fmaf(omb0, xa.x, bs0 * us.x), fmaf(omb1, xa.y, bs1 * us.y));")
                    L.append("        *up = anc; if (is_cold) *xp = anc;")
                    L.append("      }")
                else:
                    L.append("      #pragma unroll 1")
                    L.append("      for (int r = r_off; r < kN; r += 8) {")
                    L.append("        const int sw = SwizH2(r, c_h2);")
                    L.append("        *(reinterpret_cast<uint32_t*>(sm.u.cat.u_s + r*kDtot) + sw) = *(reinterpret_cast<const uint32_t*>(sm.u.cat.X_s + r*kDtot) + sw);")
                    L.append("      }")
                L.append("    }")
                L.append("  }")
                L.append("  __syncthreads();")
                L.append(f"  load_warm_X({st_i} * kDtot);")
                L.append("  __syncthreads();")
            L.append("  { #pragma unroll 1")
            L.append(f"    for (int tk = 0; tk < *(const volatile int*)&sm.task.nt_s[{st_i}]; ++tk) {{")
            L.append(f"      V3StageLocal{sfx_i}<kS>(rt, {st_i}, sm, (sm.task.is_warm != 0) || (tk > 0));")
            L.append(f"      V3StageAttn{sfx_i}<kS>(rt, {st_i}, sm);")
            L.append(f"      V3StageMlp{sfx_i}<kS>(rt, {st_i}, sm);")
            L.append("    }")
            L.append(f"    save_out_X({st_i} * kDtot);")
            L.append("    __syncthreads();")
            L.append("  }")
    L.append("  V3RunReadout<kS>(rt, sm);")
    L.append("}")
    L.append("")
    L.append("template <int kS>")
    L.append(f"__global__ void __launch_bounds__({blk_t}, 1)")
    L.append("k_v3_coupled_cascade(const CoupledDevRuntime* __restrict__ rt,")
    L.append("                     const uint8_t* __restrict__ ct_all,")
    L.append("                     const float* __restrict__ init_S_all,")
    L.append("                     const __half* __restrict__ init_X_all,")
    L.append("                     float* __restrict__ out_S_all,")
    L.append("                     __half* __restrict__ out_X_all,")
    L.append("                     __half* __restrict__ u_stem_scratch,")
    L.append("                     float* __restrict__ logits_out,")
    L.append("                     float* __restrict__ val_out,")
    L.append("                     float* __restrict__ mar_out,")
    L.append("                     int B, int kp_ticks, int kc_pack, int is_warm, int map_opp, int softmax_out) {")
    L.append("  (void)u_stem_scratch;")
    L.append("  V3CoupledCascadeBody<kS, __half>(rt, ct_all, nullptr, nullptr, 0, init_S_all, init_X_all, out_S_all, out_X_all, logits_out, val_out, mar_out, B, kp_ticks, kc_pack, is_warm, map_opp, softmax_out);")
    L.append("}")
    L.append("")
    L.append("template <int kS, typename PoolX>")
    L.append(f"__global__ void __launch_bounds__({blk_t}, 1)")
    L.append("k_v3_coupled_cascade_pool(const CoupledDevRuntime* __restrict__ rt,")
    L.append("                          const uint8_t* __restrict__ ct_all,")
    L.append("                          const PoolTaskV3* __restrict__ tasks,")
    L.append("                          uint8_t* __restrict__ pool_base,")
    L.append("                          size_t pool_slot_bytes,")
    L.append("                          float* __restrict__ logits_out,")
    L.append("                          float* __restrict__ val_out,")
    L.append("                          int B, int softmax_out) {")
    L.append("  V3CoupledCascadeBody<kS, PoolX>(rt, ct_all, tasks, pool_base, pool_slot_bytes, nullptr, nullptr, nullptr, nullptr, logits_out, val_out, nullptr, B, 0, 0, 0, 0, softmax_out);")
    L.append("}")
    L.append("")
    return L


def generate_from_fused_plan(
    plan_path: str,
    out_path: str,
    name: Optional[str] = None,
    arch: str = "sm_89",
    deq_mode: str = "auto",
    meta_json: Optional[str] = None,
    quiet: bool = False,
) -> Dict:
    """Compile ANY `spinorflow.v3.fused_plan` JSON into a zero-spill sm_89 CUDA/PTX header."""
    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)

    val_info = validate_v3_fused_plan(plan, arch=arch)
    tag = _v3_c_ident(name if name else str(plan.get("model_name", "spinor_v3")))
    gpu_sch = plan.get("gpu_schedule", plan.get("tile_schedule", {}).get(arch, {}))
    blk_t = int(gpu_sch.get("block_threads", 256))
    has_coupled_loop = any(o["op"] == "COUPLED_FIXED_POINT_LOOP" for o in val_info["ops_by_id"].values())

    L: List[str] = []
    L.extend(_v3_emit_primitives_and_luts(tag, plan, val_info, arch, deq_mode))

    if has_coupled_loop:
        L.extend(_v3_emit_spinor_coupled_kernel(plan, val_info, set(), deq_mode))
        L.append("inline void UploadPdeConstBank(const PdeConstBank& host_pde, const IrrepWarpSpanV3 host_ir[16]) {")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaMemcpyToSymbol(c_pde, &host_pde, sizeof(PdeConstBank)));")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaMemcpyToSymbol(c_irv3, host_ir, 16 * sizeof(IrrepWarpSpanV3)));")
        L.append("}")
        L.append("template <int kS>")
        L.append("inline void ConfigureKernelSmem() {")
        L.append("  int dev = 0, max_optin = 0;")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaGetDevice(&dev));")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));")
        L.append("  if (kEffectiveSmemBytes > max_optin) throw std::runtime_error(\"GPU opt-in SMEM insufficient\");")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaFuncSetAttribute(k_v3_coupled_cascade<kS>, cudaFuncAttributeMaxDynamicSharedMemorySize, kEffectiveSmemBytes));")
        L.append("}")
        L.append("template <int kS, typename PoolX>")
        L.append("inline void ConfigureKernelSmemPool() {")
        L.append("  int dev = 0, max_optin = 0;")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaGetDevice(&dev));")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));")
        L.append("  if (kEffectiveSmemBytes > max_optin) throw std::runtime_error(\"GPU opt-in SMEM insufficient\");")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaFuncSetAttribute(k_v3_coupled_cascade_pool<kS, PoolX>, cudaFuncAttributeMaxDynamicSharedMemorySize, kEffectiveSmemBytes));")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaFuncSetAttribute(k_v3_coupled_cascade_pool<kS, PoolX>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));")
        L.append("}")
        L.append("template <int kS>")
        L.append("inline void LaunchCoupled(const CoupledDevRuntime* d_rt, const uint8_t* d_ct, const float* d_init_S, const __half* d_init_X, float* d_out_S, __half* d_out_X, __half* d_u_scratch, float* d_logits, float* d_val, float* d_mar, int B, int kp_ticks, int kc_pack, bool is_warm, bool map_opp, bool softmax_out, cudaStream_t stream = nullptr) {")
        L.append("  k_v3_coupled_cascade<kS><<<B, kBlockThreads, kEffectiveSmemBytes, stream>>>(d_rt, d_ct, d_init_S, d_init_X, d_out_S, d_out_X, d_u_scratch, d_logits, d_val, d_mar, B, kp_ticks, kc_pack, is_warm ? 1 : 0, map_opp ? 1 : 0, softmax_out ? 1 : 0);")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaGetLastError());")
        L.append("}")
        L.append("template <int kS, typename PoolX>")
        L.append("inline void LaunchCoupledPool(const CoupledDevRuntime* d_rt, const uint8_t* d_ct, const PoolTaskV3* d_tasks, uint8_t* d_pool, size_t pool_slot_bytes, float* d_logits, float* d_val, int B, bool softmax_out, cudaStream_t stream = nullptr) {")
        L.append("  k_v3_coupled_cascade_pool<kS, PoolX><<<B, kBlockThreads, kEffectiveSmemBytes, stream>>>(d_rt, d_ct, d_tasks, d_pool, pool_slot_bytes, d_logits, d_val, B, softmax_out ? 1 : 0);")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaGetLastError());")
        L.append("}")
    else:
        struct_lines, cmem_names = _v3_emit_structs(plan, val_info, deq_mode)
        L.extend(struct_lines)
        L.extend(_v3_emit_b128_general_kernel(plan, val_info, cmem_names, deq_mode))
        L.append("inline void UploadConstBank(const ConstBank& host_bank) {")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaMemcpyToSymbol(c_bank, &host_bank, sizeof(ConstBank)));")
        L.append("}")
        L.append("template <int kS>")
        L.append("inline void ConfigureKernelSmem() {")
        L.append("  int dev = 0, max_optin = 0;")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaGetDevice(&dev));")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));")
        L.append("  if (kPlannedSmemBytes > max_optin) throw std::runtime_error(\"GPU opt-in SMEM insufficient\");")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaFuncSetAttribute(k_v3_fused<kS>, cudaFuncAttributeMaxDynamicSharedMemorySize, kPlannedSmemBytes));")
        L.append("}")
        L.append("template <int kS>")
        L.append("inline void LaunchFused(const DevWeights* d_W, const uint8_t* d_ct, float* d_logits, float* d_val, float* d_mar, int B, bool softmax_out, cudaStream_t stream = nullptr) {")
        L.append("  k_v3_fused<kS><<<B, kBlockThreads, kPlannedSmemBytes, stream>>>(d_W, d_ct, d_logits, d_val, d_mar, B, softmax_out ? 1 : 0);")
        L.append("  SPINOR_V3_CUDA_CHECK(cudaGetLastError());")
        L.append("}")
    L.append("")
    L.append(f"}}  // namespace {tag}")
    L.append("")

    text = "\n".join(L)
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)

    meta = {
        "schema_version": "spinorflow.v3.ptx_codegen_meta",
        "tag": tag,
        "arch": arch,
        "deq_mode": deq_mode,
        "has_coupled_loop": has_coupled_loop,
        "out_path": os.path.basename(out_path),
        "header_bytes": len(text.encode("utf-8")),
        "smem_bytes": val_info["total_smem_bytes"],
        "cmem_bytes": val_info["total_cmem_bytes"],
        "live_weights": len(val_info["live_weights"]),
        "dce_removed_ops": len(val_info["dce_ids"]),
        "dce_removed_bytes": val_info["dce_weight_bytes"],
        "block_threads": blk_t,
    }
    if meta_json:
        mp = os.path.dirname(os.path.abspath(meta_json))
        if mp:
            os.makedirs(mp, exist_ok=True)
        with open(meta_json, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2)

    if not quiet:
        print(
            f"[spinor_codegen_ptx:v3] Generated {out_path} ({meta['header_bytes']/1024.0:.1f} KiB) | "
            f"{tag} ({arch}, deq={deq_mode}): SMEM={meta['smem_bytes']}B cmem={meta['cmem_bytes']}B "
            f"blk={blk_t}T weights={meta['live_weights']} dce_ops={meta['dce_removed_ops']} ({meta['dce_removed_bytes']}B pruned)"
        )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Generic ExecutionGraphIR / SpinorFlow v3 FusedPlan -> sm_89 PTX Codegen")
    ap.add_argument("--ckpt", default="", help="Path to input .mgv3/.mgv4 checkpoint (v1/v2 mode)")
    ap.add_argument("--plan", default="", help="Path to input spinorflow.v3.fused_plan JSON (v3 general fusion mode)")
    ap.add_argument("--name", default="", help="C++ namespace tag (e.g. s8_spinorflow_128k or katahex_128k)")
    ap.add_argument("--out", required=True, help="Output .cuh header path")
    ap.add_argument(
        "--arch",
        default="sm_89",
        choices=sorted(ARCH_SMEM_PROFILES.keys()),
        help="Target CUDA architecture for SMEM budget & instruction guard selection (default: sm_89)",
    )
    ap.add_argument(
        "--deq-mode",
        default="auto",
        choices=["auto", "in_reg", "fp16", "l2_fp16"],
        help="SpinorFlow v3 MMA dequant mode: auto (from manifest in_reg_dequant), in_reg (NF3/NF4/I8), or fp16/l2_fp16",
    )
    ap.add_argument(
        "--precision",
        default="fp16,w8a16",
        help="Precision modes: fp16, w8a16 (int8), fp8_e4m3, fp8_tc (m16n8k32), all, or comma list",
    )
    ap.add_argument("--smem-tier", default="auto", choices=["auto", "1", "2", "3"], help="SMEM placement tier override")
    ap.add_argument("--warps-n", default="auto", choices=["auto", "1", "2"], help="Split-D warp factor override")
    ap.add_argument("--num-warps", default="auto", choices=["auto", "4", "6", "8", "12"], help="Block warps override")
    ap.add_argument("--hoist-a", default="auto", choices=["auto", "0", "1"], help="Hoist MMA A-tile registers out of ch loop")
    ap.add_argument("--erel-smem", default="auto", choices=["auto", "0", "1"], help="Place E_rel_log2 in SMEM (1) or L1/L2 (0)")
    ap.add_argument("--ex2-mode", default="pair", choices=["pair", "scalar"], help="Attention exp2 mode (pair=f16x2, scalar=f32)")
    ap.add_argument(
        "--launch-bounds-min-blocks",
        default="auto",
        choices=["auto", "1", "2"],
        help="Override __launch_bounds__(T, minBlocks)",
    )
    ap.add_argument("--split-cta", type=int, default=1, choices=[1, 2, 4], help="Fusion #2: Multi-CTA Split-H/Split-d factor (1, 2, 4)")
    ap.add_argument("--fuse-epilogue", type=int, default=0, choices=[0, 1], help="Fusion #3: Cross-tick Q precompute + double-buffered hact")
    ap.add_argument("--chess-factorized", type=int, default=0, choices=[0, 1], help="Fusion #4: Factorized FP16 [qf,kt,bf,bt] Chess readout")
    ap.add_argument("--meta-json", default="", help="Optional output JSON path for model topology/layout/roofline metadata")
    ap.add_argument("--quiet", action="store_true", help="Suppress stdout banner")
    args = ap.parse_args()

    if args.plan:
        generate_from_fused_plan(
            args.plan,
            args.out,
            name=args.name or None,
            arch=args.arch,
            deq_mode=args.deq_mode,
            meta_json=args.meta_json or None,
            quiet=args.quiet,
        )
        return

    if not args.ckpt or not args.name:
        raise SystemExit("error: either --plan <fused_plan.json> OR (--ckpt <file.mgv3> --name <tag>) is required.")

    prec_list = parse_precision_list(args.precision)
    if args.arch in ("sm_80", "sm_86") and "fp8_tc" in prec_list:
        raise SystemExit(
            f"error: --precision includes fp8_tc (QMMA m16n8k32 e4m3) which requires sm_89 or sm_90, "
            f"not --arch={args.arch}. Use --precision fp16,w8a16 on {args.arch}."
        )
    knobs = {
        "arch": args.arch,
        "smem_tier": args.smem_tier,
        "warps_n": args.warps_n,
        "num_warps": args.num_warps,
        "hoist_a": args.hoist_a,
        "erel_smem": args.erel_smem,
        "ex2_mode": args.ex2_mode,
        "launch_bounds_min_blocks": args.launch_bounds_min_blocks,
        "split_cta": args.split_cta,
        "fuse_epilogue": args.fuse_epilogue,
        "chess_factorized": args.chess_factorized,
    }
    generate_header(
        args.ckpt,
        args.name,
        args.out,
        precisions=prec_list,
        knobs=knobs,
        meta_json=args.meta_json or None,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    main()
