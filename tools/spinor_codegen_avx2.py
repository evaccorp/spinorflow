#!/usr/bin/env python3
"""
Spinor Turbo :: Generic ExecutionGraphIR (.mgv3 / .mgv4) -> Specialized C++20 AVX2+FMA+AVX-VNNI Codegen

Reads ANY `.mgv3` or `.mgv4` (Wave 2 v1) checkpoint (TTT, Hex9, Go9, Chess-64K, Chess-256K,
Hex11 11x11, arbitrary g frozen layers F0..F_{g-1} [legacy 3x3 d=1,2,4 OR Wave 2 5x5+3x3 d_far
+ LR-FiLM + export-folded W_orth], optional candidate layer, Factored Reality Tether A_teth +
opt U_s0@V_s0, LR-E_rel, G=2 Grouped MLP + r_c Cross-Mixer, WDL Option 3A/3B readout,
Site-Conditioned Promo, centered palindromic Kadanoff pooling {4,3,4}, arbitrary H, d_hid, K,
Km, k_halves, V-cycle, PerSite / PerSite+Pass / Bilinear policy) and emits a 100%
self-contained, compile-time-specialized C++20 header targeting x86-64 AVX2 + FMA + AVX-VNNI
(`_mm256_dpbusd_epi32`) + F16C + L1d cache blocking.

Usage:
  python3 tools/spinor_codegen_avx2.py --ckpt <path.mgv3|path.mgv4> --name <tag> --out <generated/tag_avx2.h>
"""

import argparse
import json
import math
import os
import struct
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# -----------------------------------------------------------------------------
# Exact IEEE-754 FP16 (bit-exact match to spinor_ir.h & gen10_v3_peel_quant.h)
# -----------------------------------------------------------------------------
def float_to_f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def f32_bits_to_float(b: int) -> float:
    return struct.unpack("<f", struct.pack("<I", b & 0xFFFFFFFF))[0]


def float_to_fp16_bits(x: float) -> int:
    f = float_to_f32_bits(x)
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
    sign = (h & 0x8000) << 16
    exp = (h >> 10) & 0x1F
    mant = h & 0x3FF
    if exp == 0:
        if mant == 0:
            return f32_bits_to_float(sign)
        v = math.ldexp(float(mant), -24)
        return -v if sign != 0 else v
    if exp == 31:
        return f32_bits_to_float(sign | 0x7F800000 | (mant << 13))
    return f32_bits_to_float(sign | ((exp + 127 - 15) << 23) | (mant << 13))


def c_round(x: float) -> float:
    """Exact match to C++ std::round (halfway away from zero)."""
    return math.floor(x + 0.5) if x >= 0.0 else math.ceil(x - 0.5)


def f32_lit(x: float) -> str:
    """Emit bit-exact C++20 float literal (hex float for nonzero, 0.0f for zero)."""
    v = f32_bits_to_float(float_to_f32_bits(x))
    if v == 0.0:
        return "0.0f"
    return v.hex() + "f"


def rel_bin(sym_mode: int, R: int, C: int, ri: int, ci: int, rj: int, cj: int) -> int:
    dr = ri - rj
    dc = ci - cj
    if sym_mode == 0:  # kSymD4
        adr = abs(dr)
        adc = abs(dc)
        a = min(adr, adc)
        b = max(adr, adc)
        return ((a * (2 * R - 1 - a)) >> 1) + b
    elif sym_mode == 1:  # kSymHexC2
        sdr, sdc = dr, dc
        if sdr < 0 or (sdr == 0 and sdc < 0):
            sdr, sdc = -sdr, -sdc
        if sdr == 0:
            return sdc
        return C + (sdr - 1) * (2 * C - 1) + (sdc + C - 1)
    else:  # kSymSignedRowAbsCol
        adc = abs(dc)
        return (dr + (R - 1)) * C + adc


def sigf(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def spf(x: float) -> float:
    return x if x > 20.0 else math.log1p(math.exp(x))


@dataclass
class PackedTensor:
    rows: int
    cols: int
    per_row: bool
    fp32: List[float]
    int8: List[int]
    scales_f32: List[float]
    dequant: List[float]

    @staticmethod
    def pack(src: List[float], r: int, c: int, is_2d_mat: bool) -> "PackedTensor":
        n = r * c
        assert len(src) == n
        per_row = is_2d_mat and (r > 1) and (c >= 4)
        fp32 = [f32_bits_to_float(float_to_f32_bits(v)) for v in src]
        int8_out = [0] * n
        dq_out = [0.0] * n
        scales = []

        def q_span(off: int, length: int):
            amax = 0.0
            for i in range(length):
                av = abs(fp32[off + i])
                if av > amax:
                    amax = av
            if amax <= 1e-12:
                scales.append(0.0)
                return
            s16 = float_to_fp16_bits(amax / 127.0)
            s32 = fp16_bits_to_float(s16)
            if s32 <= 0.0:
                s16 = 0x0001
                s32 = fp16_bits_to_float(s16)
            scales.append(s32)
            inv_s = f32_bits_to_float(float_to_f32_bits(1.0 / s32))
            for i in range(length):
                prod = f32_bits_to_float(float_to_f32_bits(fp32[off + i] * inv_s))
                clamped = max(-127.0, min(127.0, prod))
                qf = c_round(clamped)
                int8_out[off + i] = int(qf)
                dq_out[off + i] = f32_bits_to_float(float_to_f32_bits(qf * s32))

        if per_row:
            for row in range(r):
                q_span(row * c, c)
        else:
            q_span(0, n)
        return PackedTensor(r, c, per_row, fp32, int8_out, scales, dq_out)


@dataclass
class SynthLayer:
    c_in: int
    c_mid: int
    c_out: int
    c_gap: int
    is_frozen: bool
    W_mix: PackedTensor
    b_mix: PackedTensor
    W_dw: Optional[PackedTensor]
    W_fg: PackedTensor
    W_fb: PackedTensor
    W_va: PackedTensor
    b_va: PackedTensor
    W_vg: PackedTensor
    b_vg: PackedTensor
    W_orth: Optional[PackedTensor]
    f0_type: int = 0
    d_far: int = 3
    r_gap: int = 0
    has_worth: bool = True
    equiv_fold: int = 1
    W_dw5: Optional[PackedTensor] = None
    W_dw3: Optional[PackedTensor] = None
    W_film_in: Optional[PackedTensor] = None

    @property
    def c_conv(self) -> int:
        return (2 * self.c_mid) if self.f0_type == 1 else (3 * self.c_mid)

    @property
    def eff_gap(self) -> int:
        return self.r_gap if self.r_gap > 0 else self.c_gap


@dataclass
class HeadPrecomp:
    Q_mat: List[float]   # [H * 9]
    V_mat: List[float]   # [H * 9]
    c_om: List[float]    # [H]
    gam: List[float]     # [H]
    c_om2: List[float]   # [H]
    gam2: List[float]    # [H]


def build_head_precomp(H: int, abw, ang, vsc, rv, beta_r, om_r, gam_r, om2_r, gam2_r) -> HeadPrecomp:
    Q_mat, V_mat = [], []
    c_om, gam, c_om2, gam2 = [], [], [], []
    for h in range(H):
        a, b, wx, wy, wz = abw[h * 5 : h * 5 + 5]
        th, ph = ang[h * 2 : h * 2 + 2]
        sth, cth = math.sin(th), math.cos(th)
        sph, cph = math.sin(ph), math.cos(ph)
        u0, u1, u2 = sth * cph, sth * sph, cth
        m = [
            a + b * u0 * u0, b * u0 * u1 - wz, b * u0 * u2 + wy,
            b * u1 * u0 + wz, a + b * u1 * u1, b * u1 * u2 - wx,
            b * u2 * u0 - wy, b * u2 * u1 + wx, a + b * u2 * u2,
        ]
        bt = spf(beta_r[h])
        c_om.append(spf(om_r[h]))
        gam.append(0.8 * sigf(gam_r[h]))
        c_om2.append(spf(om2_r[h]))
        gam2.append(0.8 * sigf(gam2_r[h]))
        for r in range(3):
            for c in range(3):
                Q_mat.append(bt * m[c * 3 + r])
        vx, vy, vz = rv[h * 3 : h * 3 + 3]
        d2 = 2.0 / (1.0 + vx * vx + vy * vy + vz * vz)
        vs = vsc[h]
        V_mat.extend([
            vs * (1.0 + d2 * (-(vy * vy + vz * vz))),
            vs * (d2 * (-vz + vx * vy)),
            vs * (d2 * (vy + vx * vz)),
            vs * (d2 * (vz + vy * vx)),
            vs * (1.0 + d2 * (-(vx * vx + vz * vz))),
            vs * (d2 * (-vx + vy * vz)),
            vs * (d2 * (-vy + vz * vx)),
            vs * (d2 * (vx + vz * vy)),
            vs * (1.0 + d2 * (-(vx * vx + vy * vy))),
        ])
    return HeadPrecomp(Q_mat, V_mat, c_om, gam, c_om2, gam2)


def load_mgv3(path: str) -> dict:
    """Transparently load ANY `.mgv3` or `.mgv4` (Wave 2 v1) checkpoint."""
    with open(path, "rb") as f:
        mag = f.read(8)
        is_v3 = (mag == b"MGV3\x00\x00\x00\x00")
        is_v4 = (mag == b"MGV4\x00\x00\x00\x00")
        if not is_v3 and not is_v4:
            raise ValueError(f"Bad MGV3/MGV4 magic in {path}: {mag!r}")
        if is_v4:
            v4_ver = struct.unpack("<I", f.read(4))[0]
            if v4_ver != 1:
                raise ValueError(f"Unsupported MGV4 version {v4_ver} in {path}")
        ghdr = struct.unpack("<14I", f.read(56))
        mscale = struct.unpack("<f", f.read(4))[0]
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
            fmeta = struct.unpack("<4I", f.read(16))
            nf, hc, hm, flags = fmeta
            tether_mode = 0
            tether_rank = 0
            mlp_groups = 1
            mlp_cross_rank = 0
            erel_rank = 0
            val_head_mode = 0
            val_hid = 0
            promo_mode = 0

        def read_floats(n: int) -> List[float]:
            if n <= 0:
                return []
            raw = f.read(4 * n)
            if len(raw) != 4 * n:
                raise ValueError(f"Truncated checkpoint {path}: wanted {4*n} bytes, got {len(raw)}")
            return list(struct.unpack(f"<{n}f", raw))

        def parse_synth(is_frozen: bool) -> SynthLayer:
            if is_v4:
                lm = struct.unpack("<8i", f.read(32))
                c_in, c_mid, c_out, c_gap = lm[0], lm[1], lm[2], lm[3]
                f0_type = lm[4]
                d_far = lm[5] if lm[5] > 0 else 3
                r_gap = lm[6]
                has_worth = (lm[7] & 1) != 0
                equiv_fold = max(1, (lm[7] >> 4) & 0xF)
            else:
                c_in, c_mid, c_out, c_gap = struct.unpack("<4i", f.read(16))
                f0_type = 0
                d_far = 3
                r_gap = 0
                has_worth = is_frozen
                equiv_fold = 1
            c_conv = (2 * c_mid) if f0_type == 1 else (3 * c_mid)
            eff_gap = r_gap if r_gap > 0 else c_gap
            w_mix = PackedTensor.pack(read_floats(c_mid * c_in), c_mid, c_in, True)
            b_mix = PackedTensor.pack(read_floats(c_mid), 1, c_mid, False)
            w_dw, w_dw5, w_dw3 = None, None, None
            if f0_type == 1:
                w_dw5 = PackedTensor.pack(read_floats(c_mid * 25), c_mid, 25, True)
                w_dw3 = PackedTensor.pack(read_floats(c_mid * 9), c_mid, 9, True)
            else:
                w_dw = PackedTensor.pack(read_floats(c_conv * 9), c_conv, 9, True)
            w_film_in = PackedTensor.pack(read_floats(r_gap * c_gap), r_gap, c_gap, True) if r_gap > 0 else None
            w_fg = PackedTensor.pack(read_floats(c_conv * eff_gap), c_conv, eff_gap, True)
            w_fb = PackedTensor.pack(read_floats(c_conv * eff_gap), c_conv, eff_gap, True)
            w_va = PackedTensor.pack(read_floats(c_out * c_conv), c_out, c_conv, True)
            b_va = PackedTensor.pack(read_floats(c_out), 1, c_out, False)
            w_vg = PackedTensor.pack(read_floats(c_out * c_conv), c_out, c_conv, True)
            b_vg = PackedTensor.pack(read_floats(c_out), 1, c_out, False)
            w_orth = PackedTensor.pack(read_floats(c_out * c_out), c_out, c_out, True) if has_worth else None
            return SynthLayer(
                c_in=c_in, c_mid=c_mid, c_out=c_out, c_gap=c_gap, is_frozen=is_frozen,
                W_mix=w_mix, b_mix=b_mix, W_dw=w_dw, W_fg=w_fg, W_fb=w_fb,
                W_va=w_va, b_va=b_va, W_vg=w_vg, b_vg=b_vg, W_orth=w_orth,
                f0_type=f0_type, d_far=d_far, r_gap=r_gap, has_worth=has_worth,
                equiv_fold=equiv_fold, W_dw5=w_dw5, W_dw3=w_dw3, W_film_in=w_film_in,
            )

        frozen = [parse_synth(True) for _ in range(nf)]
        cand = None
        if hc != 0:
            cand = parse_synth(False)
            aux_sz = struct.unpack("<I", f.read(4))[0]
            if aux_sz > 0:
                f.seek(4 * aux_sz, 1)

        H, d_hid, K, Km, n_sock = struct.unpack("<5i", f.read(20))
        sock_dims = list(struct.unpack(f"<{n_sock}i", f.read(4 * n_sock))) if n_sock > 0 else []
        D = 3 * H
        G_mlp = max(1, mlp_groups)
        assert D % G_mlp == 0 and d_hid % G_mlp == 0, f"D={D} and d_hid={d_hid} must be divisible by G={G_mlp}"
        D_g = D // G_mlp
        d_g = d_hid // G_mlp

        game = {
            "game_id": ghdr[0],
            "R": ghdr[1], "C": ghdr[2], "N": ghdr[1] * ghdr[2],
            "Rm": ghdr[3], "Cm": ghdr[4], "Nm": ghdr[3] * ghdr[4],
            "C_in": ghdr[5],
            "sym_mode": ghdr[6], "macro_sym_mode": ghdr[7],
            "rel_bins": ghdr[8], "macro_rel_bins": ghdr[9],
            "policy_mode": ghdr[10], "pol_rank": ghdr[11],
            "n_actions": ghdr[12], "n_promo": ghdr[13],
            "promo_mode": promo_mode,
            "margin_scale": mscale,
        }
        has_macro = (hm != 0) and (game["macro_rel_bins"] > 0)
        vcycle = (flags & 1) != 0
        is_swa = (flags & 2) != 0
        k_halves = (flags >> 4) & 0xF
        pool_centered_sym = ((flags & (1 << 8)) != 0) or (
            game["Rm"] > 0 and (game["R"] % game["Rm"] != 0)
        ) or (
            game["Cm"] > 0 and (game["C"] % game["Cm"] != 0)
        )
        if not has_macro:
            Km = 0

        w = {}
        w["W_in"] = PackedTensor.pack(read_floats(D * game["C_in"]), D, game["C_in"], True)
        w["b_in"] = PackedTensor.pack(read_floats(D), 1, D, False)
        w["W_sock"] = [PackedTensor.pack(read_floats(D * cd), D, cd, True) for cd in sock_dims]

        w["mqk_abw"] = PackedTensor.pack(read_floats(H * 5), H, 5, True)
        w["mqk_ang"] = PackedTensor.pack(read_floats(H * 2), 1, H * 2, False)
        w["v_scale"] = PackedTensor.pack(read_floats(H), 1, H, False)
        w["r_V"] = PackedTensor.pack(read_floats(H * 3), H, 3, True)
        if erel_rank > 0:
            u_er = PackedTensor.pack(read_floats(H * erel_rank), H, erel_rank, True)
            v_er = PackedTensor.pack(read_floats(erel_rank * game["rel_bins"]), erel_rank, game["rel_bins"], True)
            w["U_erel"] = u_er
            w["V_erel"] = v_er
            # Materialize E_rel = U_erel @ V_erel once at load (bit-accurate to spinor_ir.h!)
            rb = game["rel_bins"]
            er_f32 = [0.0] * (H * rb)
            er_dq = [0.0] * (H * rb)
            for h in range(H):
                for b in range(rb):
                    sf = 0.0
                    sq = 0.0
                    for r in range(erel_rank):
                        sf = f32_bits_to_float(float_to_f32_bits(sf + u_er.fp32[h * erel_rank + r] * v_er.fp32[r * rb + b]))
                        sq = f32_bits_to_float(float_to_f32_bits(sq + u_er.dequant[h * erel_rank + r] * v_er.dequant[r * rb + b]))
                    er_f32[h * rb + b] = sf
                    er_dq[h * rb + b] = sq
            w["E_rel"] = PackedTensor(H, rb, True, er_f32, [], [], er_dq)
        else:
            w["E_rel"] = PackedTensor.pack(read_floats(H * game["rel_bins"]), H, game["rel_bins"], True)
        w["beta"] = PackedTensor.pack(read_floats(H), 1, H, False)
        w["omega"] = PackedTensor.pack(read_floats(H), 1, H, False)
        w["gamma"] = PackedTensor.pack(read_floats(H), 1, H, False)

        # Reaction MLP (Legacy Split-W_up OR Wave 2 Factored Tether / G=2 Grouped + r_c Cross-Mixer)
        if tether_mode == 0 and G_mlp == 1:
            w["W_up"] = PackedTensor.pack(read_floats(d_hid * 2 * D), d_hid, 2 * D, True)
        else:
            w["W_up_cur"] = PackedTensor.pack(read_floats(d_hid * D_g), d_hid, D_g, True)
            if tether_mode == 1:
                w["A_teth"] = PackedTensor.pack(read_floats(H * 9), H, 9, True)
                if tether_rank > 0:
                    w["U_s0"] = PackedTensor.pack(read_floats(d_hid * tether_rank), d_hid, tether_rank, True)
                    w["V_s0"] = PackedTensor.pack(read_floats(tether_rank * D), tether_rank, D, True)
            else:
                w["W_up_s0"] = PackedTensor.pack(read_floats(d_hid * D_g), d_hid, D_g, True)
        w["b_up"] = PackedTensor.pack(read_floats(d_hid), 1, d_hid, False)
        w["W_dn"] = PackedTensor.pack(read_floats(D * d_g), D, d_g, True)
        w["b_dn"] = PackedTensor.pack(read_floats(D), 1, D, False)
        if mlp_cross_rank > 0:
            w["V_c"] = PackedTensor.pack(read_floats(mlp_cross_rank * D), mlp_cross_rank, D, True)
            w["b_c"] = PackedTensor.pack(read_floats(mlp_cross_rank), 1, mlp_cross_rank, False)
            w["U_c"] = PackedTensor.pack(read_floats(D * mlp_cross_rank), D, mlp_cross_rank, True)
        w["om_mix"] = PackedTensor.pack(read_floats(H), 1, H, False)
        w["gam_mix"] = PackedTensor.pack(read_floats(H), 1, H, False)

        if has_macro:
            w["mac_mqk_abw"] = PackedTensor.pack(read_floats(H * 5), H, 5, True)
            w["mac_mqk_ang"] = PackedTensor.pack(read_floats(H * 2), 1, H * 2, False)
            w["mac_v_scale"] = PackedTensor.pack(read_floats(H), 1, H, False)
            w["mac_r_V"] = PackedTensor.pack(read_floats(H * 3), H, 3, True)
            w["mac_E_rel"] = PackedTensor.pack(read_floats(H * game["macro_rel_bins"]), H, game["macro_rel_bins"], True)
            w["mac_beta"] = PackedTensor.pack(read_floats(H), 1, H, False)
            w["mac_omega"] = PackedTensor.pack(read_floats(H), 1, H, False)
            w["mac_gamma"] = PackedTensor.pack(read_floats(H), 1, H, False)
            w["mac_om_prol"] = PackedTensor.pack(read_floats(H), 1, H, False)
            w["mac_gam_prol"] = PackedTensor.pack(read_floats(H), 1, H, False)

        if game["policy_mode"] == 2:
            w["W_from"] = PackedTensor.pack(read_floats(game["pol_rank"] * D), game["pol_rank"], D, True)
            w["W_to"] = PackedTensor.pack(read_floats(game["pol_rank"] * D), game["pol_rank"], D, True)
            w["W_bf"] = PackedTensor.pack(read_floats(D), 1, D, False)
            w["W_bt"] = PackedTensor.pack(read_floats(D), 1, D, False)
        else:
            w["W_pol"] = PackedTensor.pack(read_floats(D), 1, D, False)
            w["U_pol"] = PackedTensor.pack(read_floats(game["pol_rank"] * D), game["pol_rank"], D, True)
            w["V_pol"] = PackedTensor.pack(read_floats(game["pol_rank"] * D), game["pol_rank"], D, True)
            w["V_gap"] = PackedTensor.pack(read_floats(game["pol_rank"] * game["C_in"]), 1, game["pol_rank"] * game["C_in"], False)
            w["b_pol"] = PackedTensor.pack(read_floats(1), 1, 1, False)
            if game["policy_mode"] == 1:
                w["W_pass"] = PackedTensor.pack(read_floats(D), 1, D, False)
                w["W_pass_gap"] = PackedTensor.pack(read_floats(game["C_in"]), 1, game["C_in"], False)
                w["b_pass"] = PackedTensor.pack(read_floats(1), 1, 1, False)

        fd = 2 * D + game["C_in"]
        if val_head_mode == 1:
            w["W_wdl"] = PackedTensor.pack(read_floats(3 * fd), 3, fd, True)
            w["b_wdl"] = PackedTensor.pack(read_floats(3), 1, 3, False)
        elif val_head_mode == 2:
            w["W_vh"] = PackedTensor.pack(read_floats(val_hid * fd), val_hid, fd, True)
            w["b_vh"] = PackedTensor.pack(read_floats(val_hid), 1, val_hid, False)
            w["W_wdl"] = PackedTensor.pack(read_floats(3 * val_hid), 3, val_hid, True)
            w["b_wdl"] = PackedTensor.pack(read_floats(3), 1, 3, False)
        else:
            w["W_val_mean"] = PackedTensor.pack(read_floats(D), 1, D, False)
            w["W_val_std"] = PackedTensor.pack(read_floats(D), 1, D, False)
            w["W_val_gap"] = PackedTensor.pack(read_floats(game["C_in"]), 1, game["C_in"], False)
            w["b_val"] = PackedTensor.pack(read_floats(1), 1, 1, False)

            w["W_mar_mean"] = PackedTensor.pack(read_floats(D), 1, D, False)
            w["W_mar_std"] = PackedTensor.pack(read_floats(D), 1, D, False)
            w["W_mar_gap"] = PackedTensor.pack(read_floats(game["C_in"]), 1, game["C_in"], False)
            w["b_mar"] = PackedTensor.pack(read_floats(1), 1, 1, False)

        if game["n_promo"] > 0:
            w["W_promo"] = PackedTensor.pack(read_floats(game["n_promo"] * fd), game["n_promo"], fd, True)
            w["b_promo"] = PackedTensor.pack(read_floats(game["n_promo"]), 1, game["n_promo"], False)
            if promo_mode == 1:
                w["W_promo_from"] = PackedTensor.pack(read_floats(game["n_promo"] * D), game["n_promo"], D, True)
                w["W_promo_to"] = PackedTensor.pack(read_floats(game["n_promo"] * D), game["n_promo"], D, True)

        rem = f.read()
        if len(rem) != 0:
            raise ValueError(f"Unexpected {len(rem)} trailing bytes in {path}")

        def fp16_dq(t: PackedTensor) -> List[float]:
            return [fp16_bits_to_float(float_to_fp16_bits(v)) for v in t.fp32]

        if tether_mode == 1:
            w["A_teth_fp16"] = fp16_dq(w["A_teth"])

        w["fine_fp32"] = build_head_precomp(
            H, w["mqk_abw"].fp32, w["mqk_ang"].fp32, w["v_scale"].fp32, w["r_V"].fp32,
            w["beta"].fp32, w["omega"].fp32, w["gamma"].fp32, w["om_mix"].fp32, w["gam_mix"].fp32,
        )
        w["fine_int8"] = build_head_precomp(
            H, w["mqk_abw"].dequant, w["mqk_ang"].dequant, w["v_scale"].dequant, w["r_V"].dequant,
            w["beta"].dequant, w["omega"].dequant, w["gamma"].dequant, w["om_mix"].dequant, w["gam_mix"].dequant,
        )
        w["fine_int8_fp16ode"] = build_head_precomp(
            H, fp16_dq(w["mqk_abw"]), fp16_dq(w["mqk_ang"]), fp16_dq(w["v_scale"]), fp16_dq(w["r_V"]),
            fp16_dq(w["beta"]), fp16_dq(w["omega"]), fp16_dq(w["gamma"]), fp16_dq(w["om_mix"]), fp16_dq(w["gam_mix"]),
        )
        if has_macro:
            w["macro_fp32"] = build_head_precomp(
                H, w["mac_mqk_abw"].fp32, w["mac_mqk_ang"].fp32, w["mac_v_scale"].fp32, w["mac_r_V"].fp32,
                w["mac_beta"].fp32, w["mac_omega"].fp32, w["mac_gamma"].fp32, w["mac_om_prol"].fp32, w["mac_gam_prol"].fp32,
            )
            w["macro_int8"] = build_head_precomp(
                H, w["mac_mqk_abw"].dequant, w["mac_mqk_ang"].dequant, w["mac_v_scale"].dequant, w["mac_r_V"].dequant,
                w["mac_beta"].dequant, w["mac_omega"].dequant, w["mac_gamma"].dequant, w["mac_om_prol"].dequant, w["mac_gam_prol"].dequant,
            )
            w["macro_int8_fp16ode"] = build_head_precomp(
                H, fp16_dq(w["mac_mqk_abw"]), fp16_dq(w["mac_mqk_ang"]), fp16_dq(w["mac_v_scale"]), fp16_dq(w["mac_r_V"]),
                fp16_dq(w["mac_beta"]), fp16_dq(w["mac_omega"]), fp16_dq(w["mac_gamma"]), fp16_dq(w["mac_om_prol"]), fp16_dq(w["mac_gam_prol"]),
            )

    return {
        "path": path,
        "format_version": 4 if is_v4 else 3,
        "game": game,
        "frozen": frozen,
        "cand": cand,
        "H": H, "D": D, "d_hid": d_hid, "K": K, "Km": Km,
        "k_halves": k_halves, "has_macro": has_macro, "vcycle": vcycle, "is_swa": is_swa,
        "pool_centered_sym": pool_centered_sym,
        "tether_mode": tether_mode, "tether_rank": tether_rank,
        "mlp_groups": G_mlp, "mlp_cross_rank": mlp_cross_rank,
        "erel_rank": erel_rank, "val_head_mode": val_head_mode,
        "val_hid": val_hid, "promo_mode": promo_mode,
        "sock_dims": sock_dims,
        "warm": w,
    }


load_mgv4 = load_mgv3
load_checkpoint = load_mgv3


# -----------------------------------------------------------------------------
# Weight Packing Helpers for AVX2+FMA (FP32) & AVX-VNNI (INT8 dpbusd)
# -----------------------------------------------------------------------------
def pack_fp32_mr6(mat: List[float], O: int, I: int) -> List[float]:
    """Pack W[O, I] in 6-row tiles: [O//6][I][6], followed by tail [I][O%6]."""
    out = []
    o = 0
    while o + 6 <= O:
        for k in range(I):
            for r in range(6):
                out.append(mat[(o + r) * I + k])
        o += 6
    rem = O - o
    if rem > 0:
        for k in range(I):
            for r in range(rem):
                out.append(mat[(o + r) * I + k])
    return out


def pack_vnni_nr16(q_mat: List[int], scales: List[float], per_row: bool,
                   O: int, I: int, col_off: int = 0, full_cols: int = -1) -> Tuple[List[int], List[int], List[float]]:
    """
    Pack INT8 weight sub-matrix W[0..O-1, col_off..col_off+I-1] for AVX-VNNI `_mm256_dpbusd_epi32`:
      - O_pad16 = ceil(O / 16) * 16
      - K4 = ceil(I / 4)
      - Layout: [O_pad16 // 16][K4][2][8][4] (each 32B block = 8 output rows x 4 k-elements)
      - Also returns:
          neg128_colsum[O_pad16] : int32(-128 * sum_k W[o, k]) for exact unsigned-shift de-biasing!
          row_scales[O_pad16]    : float32 per-row scale (0.0f for padded rows)
    """
    if full_cols < 0:
        full_cols = I
    O_pad = ((O + 15) // 16) * 16
    K4 = (I + 3) // 4
    packed = [0] * (O_pad * K4 * 4)
    neg128_cs = [0] * O_pad
    rscales = [0.0] * O_pad

    for o in range(O):
        rscales[o] = scales[o] if per_row else scales[0]
        cs = 0
        for k in range(I):
            cs += q_mat[o * full_cols + col_off + k]
        neg128_cs[o] = -128 * cs

    idx = 0
    for ob in range(0, O_pad, 16):
        for k4 in range(K4):
            for half in range(2):
                for r in range(8):
                    o = ob + half * 8 + r
                    for t in range(4):
                        k = k4 * 4 + t
                        if o < O and k < I:
                            packed[idx] = q_mat[o * full_cols + col_off + k]
                        else:
                            packed[idx] = 0
                        idx += 1
    return packed, neg128_cs, rscales


def build_toeplitz_rel(E_rel: List[float], H: int, R: int, C: int, sym_mode: int, rel_bins: int) -> Tuple[List[float], List[float]]:
    """
    Build L1-resident Toeplitz P_rel tables for ZERO-gather contiguous AVX2 loads:
      P_rel[h][dr_idx][k] = E_rel[h][rel_bin(0, 0, -(dr_idx - (R-1)), -(C-1 - k))]
        where dr_idx = (ri - rj) + (R - 1) in [0..2R-2]
        and   k = (C - 1 - ci) + cj        in [0..2C-2] (strictly unit-stride in cj!)
      P_rel_col8[h][ci][k] (for C==9):
        where k = (R - 1 - ri) + rj        in [0..2R-2] (strictly unit-stride in rj for cj=8!)
    """
    DR = 2 * R - 1
    DC = 2 * C - 1
    p_rel = [0.0] * (H * DR * DC)
    for h in range(H):
        er = E_rel[h * rel_bins : (h + 1) * rel_bins]
        for dr_idx in range(DR):
            dr = dr_idx - (R - 1)
            for k in range(DC):
                dc = (C - 1) - k
                # ri - rj = dr, ci - cj = dc => pass ri=dr, ci=dc, rj=0, cj=0
                b = rel_bin(sym_mode, R, C, dr, dc, 0, 0)
                p_rel[(h * DR + dr_idx) * DC + k] = er[b]

    p_tail = []
    if C == 9 and R == 9:
        p_tail = [0.0] * (H * C * DR)
        for h in range(H):
            er = E_rel[h * rel_bins : (h + 1) * rel_bins]
            for ci in range(C):
                dc = ci - 8
                for k in range(DR):
                    dr = (R - 1) - k
                    b = rel_bin(sym_mode, R, C, dr, dc, 0, 0)
                    p_tail[(h * C + ci) * DR + k] = er[b]
    elif C == 11 and R == 11:
        # Tail columns cj in {8, 9, 10}: [H][3][C][DR] unit-stride in rj!
        p_tail = [0.0] * (H * 3 * C * DR)
        for h in range(H):
            er = E_rel[h * rel_bins : (h + 1) * rel_bins]
            for tc, col in enumerate((8, 9, 10)):
                for ci in range(C):
                    dc = ci - col
                    for k in range(DR):
                        dr = (R - 1) - k
                        b = rel_bin(sym_mode, R, C, dr, dc, 0, 0)
                        p_tail[((h * 3 + tc) * C + ci) * DR + k] = er[b]
    return p_rel, p_tail


def build_small_rel(E_rel: List[float], H: int, R: int, C: int, sym_mode: int, rel_bins: int) -> List[float]:
    """Build [H][N][16] padded table for N <= 16 (lanes N..15 = -1e30f)."""
    N = R * C
    assert N <= 16
    out = [-1e30] * (H * N * 16)
    for h in range(H):
        er = E_rel[h * rel_bins : (h + 1) * rel_bins]
        for i in range(N):
            ri, ci = i // C, i % C
            for j in range(N):
                rj, cj = j // C, j % C
                out[(h * N + i) * 16 + j] = er[rel_bin(sym_mode, R, C, ri, ci, rj, cj)]
    return out


# -----------------------------------------------------------------------------
# C++ Array Formatting
# -----------------------------------------------------------------------------
def emit_f32_array(name: str, vals: List[float], per_line: int = 8) -> str:
    if not vals:
        return f"alignas(64) inline constexpr float {name}[1] = {{0.0f}};\n"
    lines = [f"alignas(64) inline constexpr float {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        chunk = ", ".join(f32_lit(v) for v in vals[i : i + per_line])
        lines.append(f"  {chunk},")
    lines.append("};")
    return "\n".join(lines) + "\n"


def emit_i8_array(name: str, vals: List[int], per_line: int = 24) -> str:
    if not vals:
        return f"alignas(64) inline constexpr int8_t {name}[1] = {{0}};\n"
    lines = [f"alignas(64) inline constexpr int8_t {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        chunk = ",".join(str(int(v)) for v in vals[i : i + per_line])
        lines.append(f"  {chunk},")
    lines.append("};")
    return "\n".join(lines) + "\n"


def emit_i32_array(name: str, vals: List[int], per_line: int = 16) -> str:
    if not vals:
        return f"alignas(64) inline constexpr int32_t {name}[1] = {{0}};\n"
    lines = [f"alignas(64) inline constexpr int32_t {name}[{len(vals)}] = {{"]
    for i in range(0, len(vals), per_line):
        chunk = ",".join(str(int(v)) for v in vals[i : i + per_line])
        lines.append(f"  {chunk},")
    lines.append("};")
    return "\n".join(lines) + "\n"


def generate_header(m: dict, tag: str) -> str:
    g = m["game"]
    w = m["warm"]
    fmt_ver = m["format_version"]
    R, C, N = g["R"], g["C"], g["N"]
    Rm, Cm, Nm = g["Rm"], g["Cm"], g["Nm"]
    C_in = g["C_in"]
    H, D, d_hid, K, Km = m["H"], m["D"], m["d_hid"], m["K"], m["Km"]
    k_halves = m["k_halves"]
    has_macro = m["has_macro"]
    use_vcycle = has_macro and m["vcycle"] and (Km >= 2) and (K >= 2)
    pool_centered_sym = m["pool_centered_sym"]
    tether_mode = m["tether_mode"]
    tether_rank = m["tether_rank"]
    G_mlp = m["mlp_groups"]
    D_g = D // G_mlp
    d_g = d_hid // G_mlp
    r_c = m["mlp_cross_rank"]
    erel_rank = m["erel_rank"]
    val_head_mode = m["val_head_mode"]
    val_hid = m["val_hid"]
    promo_mode = m["promo_mode"]
    is_legacy_wup = (tether_mode == 0 and G_mlp == 1)

    pol_mode = g["policy_mode"]
    pol_rank = g["pol_rank"]
    n_actions = g["n_actions"]
    n_promo = g["n_promo"]
    promo_floats = (2 * N * n_promo) if (promo_mode == 1 and n_promo > 0) else n_promo
    mscale = g["margin_scale"]
    n_frozen = len(m["frozen"])
    has_cand = m["cand"] is not None
    N_pad = ((N + 7) // 8) * 8
    d_hid_pad16 = ((d_hid + 15) // 16) * 16
    D_pad16 = ((D + 15) // 16) * 16
    D_k4 = (D + 3) // 4
    dh_k4 = (d_hid + 3) // 4
    D_g_pad16 = ((D_g + 15) // 16) * 16
    d_g_pad16 = ((d_g + 15) // 16) * 16
    D_g_k4 = (D_g + 3) // 4
    d_g_k4 = (d_g + 3) // 4
    C_z_tot = C_in + sum(fl.c_out for fl in m["frozen"])

    ns = f"avx2_{tag}"
    out: List[str] = []

    out.append(f"""#pragma once

// =============================================================================
// AUTO-GENERATED BY spinor_codegen_avx2.py — DO NOT EDIT BY HAND!
//   Source ckpt : {os.path.basename(m['path'])} (MGV{fmt_ver})
//   Tag         : {tag}
//   Topology    : R={R} C={C} (N={N}, N_pad={N_pad}) Rm={Rm} Cm={Cm} (Nm={Nm}) C_in={C_in}
//                 H={H} D={D} d_hid={d_hid} K={K} dt=1/{1 << k_halves} Km={Km} V={int(use_vcycle)} g={n_frozen}
//                 tether={tether_mode}(r0={tether_rank}) G={G_mlp}(rc={r_c}) erel_r={erel_rank}
//                 val_mode={val_head_mode}(vh={val_hid}) pol_mode={pol_mode}(r={pol_rank}) promo={n_promo}(mode={promo_mode})
//   Target ISA  : x86-64 AVX2 + FMA + AVX-VNNI (_mm256_dpbusd_epi32) + F16C
// =============================================================================

#include "eval_interface.h"

#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__restrict__)
#define __restrict__ __restrict
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace spinor_turbo {{
namespace {ns} {{

inline constexpr uint32_t kFormatVer       = {fmt_ver}u;
inline constexpr uint32_t kGameId          = {g['game_id']}u;
inline constexpr uint32_t kPolicyMode      = {pol_mode}u;
inline constexpr uint32_t kPromoMode       = {promo_mode}u;
inline constexpr int      kR               = {R};
inline constexpr int      kC               = {C};
inline constexpr int      kN               = {N};
inline constexpr int      kNPad            = {N_pad};
inline constexpr int      kRm              = {Rm};
inline constexpr int      kCm              = {Cm};
inline constexpr int      kNm              = {Nm};
inline constexpr int      kCIn             = {C_in};
inline constexpr int      kCZTot           = {C_z_tot};
inline constexpr int      kH               = {H};
inline constexpr int      kD               = {D};
inline constexpr int      kDPad16          = {D_pad16};
inline constexpr int      kDK4             = {D_k4};
inline constexpr int      kDHid            = {d_hid};
inline constexpr int      kDHidPad16       = {d_hid_pad16};
inline constexpr int      kDHidK4          = {dh_k4};
inline constexpr int      kMlpGroups       = {G_mlp};
inline constexpr int      kDg              = {D_g};
inline constexpr int      kDgPad16         = {D_g_pad16};
inline constexpr int      kDgK4            = {D_g_k4};
inline constexpr int      kDHidG           = {d_g};
inline constexpr int      kDHidGPad16      = {d_g_pad16};
inline constexpr int      kDHidGK4         = {d_g_k4};
inline constexpr int      kTetherMode      = {tether_mode};
inline constexpr int      kTetherRank      = {tether_rank};
inline constexpr int      kCrossRank       = {r_c};
inline constexpr int      kErelRank        = {erel_rank};
inline constexpr int      kValHeadMode     = {val_head_mode};
inline constexpr int      kValHid          = {val_hid};
inline constexpr int      kK               = {K};
inline constexpr int      kKm              = {Km};
inline constexpr int      kKHalves         = {k_halves};
inline constexpr float    kDt              = {f32_lit(1.0 / (1 << k_halves))};
inline constexpr bool     kHasMacro        = {'true' if has_macro else 'false'};
inline constexpr bool     kUseVCycle       = {'true' if use_vcycle else 'false'};
inline constexpr bool     kPoolCenteredSym = {'true' if pool_centered_sym else 'false'};
inline constexpr int      kPolRank         = {pol_rank};
inline constexpr int      kNActions        = {n_actions};
inline constexpr int      kNPromo          = {n_promo};
inline constexpr int      kPromoFloats     = {promo_floats};
inline constexpr int      kNumFrozen       = {n_frozen};
inline constexpr bool     kHasCand         = {'true' if has_cand else 'false'};
inline constexpr float    kMarginScale     = {f32_lit(mscale)};

enum class Precision : int {{
  kFP32           = 0,  // Exact FP32 AVX2+FMA
  kINT8_VNNI      = 1,  // Exact Per-Row INT8 AVX-VNNI W8A24 (< 1e-3 vs EvalReferenceINT8)
  kINT8_FP16ODE   = 2,  // Spec 02 §1 Guard: Per-Row INT8 matrices (W8A24) + FP16 ODE/A_teth scalars!
  kINT8_VNNI_FAST = 3,  // Ultra-Fast Per-Row INT8 AVX-VNNI W8A8
}};

namespace weights {{
""")

    # -------------------------------------------------------------------------
    # Emit BOTH FP32 and INT8 weight sets cleanly
    # -------------------------------------------------------------------------
    def emit_weight_set(suffix: str, use_int8: bool):
        def td(t: PackedTensor) -> List[float]:
            return t.dequant if use_int8 else t.fp32

        def emit_synth_weights(prefix: str, sl: SynthLayer):
            cc = sl.c_conv
            out.append(emit_f32_array(f"{prefix}_W_mix_p6_{suffix}", pack_fp32_mr6(td(sl.W_mix), sl.c_mid, sl.c_in)))
            out.append(emit_f32_array(f"{prefix}_b_mix_{suffix}", td(sl.b_mix)))
            if sl.f0_type == 1:
                out.append(emit_f32_array(f"{prefix}_W_dw5_{suffix}", td(sl.W_dw5)))
                out.append(emit_f32_array(f"{prefix}_W_dw3_{suffix}", td(sl.W_dw3)))
            else:
                out.append(emit_f32_array(f"{prefix}_W_dw_{suffix}", td(sl.W_dw)))
            if sl.r_gap > 0:
                out.append(emit_f32_array(f"{prefix}_W_film_in_{suffix}", td(sl.W_film_in)))
            out.append(emit_f32_array(f"{prefix}_W_fg_{suffix}", td(sl.W_fg)))
            out.append(emit_f32_array(f"{prefix}_W_fb_{suffix}", td(sl.W_fb)))
            out.append(emit_f32_array(f"{prefix}_W_va_p6_{suffix}", pack_fp32_mr6(td(sl.W_va), sl.c_out, cc)))
            out.append(emit_f32_array(f"{prefix}_b_va_{suffix}", td(sl.b_va)))
            out.append(emit_f32_array(f"{prefix}_W_vg_p6_{suffix}", pack_fp32_mr6(td(sl.W_vg), sl.c_out, cc)))
            out.append(emit_f32_array(f"{prefix}_b_vg_{suffix}", td(sl.b_vg)))
            if sl.has_worth and sl.W_orth is not None:
                out.append(emit_f32_array(f"{prefix}_W_orth_p6_{suffix}", pack_fp32_mr6(td(sl.W_orth), sl.c_out, sl.c_out)))

        # Input + sockets
        out.append(emit_f32_array(f"W_in_p6_{suffix}", pack_fp32_mr6(td(w["W_in"]), D, C_in)))
        out.append(emit_f32_array(f"b_in_{suffix}", td(w["b_in"])))

        # Frozen layers
        for fi, fl in enumerate(m["frozen"]):
            emit_synth_weights(f"F{fi}", fl)
            out.append(emit_f32_array(f"W_sock{fi}_p6_{suffix}", pack_fp32_mr6(td(w["W_sock"][fi]), D, fl.c_out)))

        if has_cand:
            cl = m["cand"]
            emit_synth_weights("Cand", cl)
            out.append(emit_f32_array(f"W_sock_cand_p6_{suffix}", pack_fp32_mr6(td(w["W_sock"][n_frozen]), D, cl.c_out)))

        # Precomputed fine head ops + Toeplitz / small rel tables
        fpc: HeadPrecomp = w["fine_int8"] if use_int8 else w["fine_fp32"]
        out.append(emit_f32_array(f"fine_Q_{suffix}", fpc.Q_mat))
        out.append(emit_f32_array(f"fine_V_{suffix}", fpc.V_mat))
        out.append(emit_f32_array(f"fine_com_{suffix}", fpc.c_om))
        out.append(emit_f32_array(f"fine_gam_{suffix}", fpc.gam))
        out.append(emit_f32_array(f"fine_com_mix_{suffix}", fpc.c_om2))
        out.append(emit_f32_array(f"fine_gam_mix_{suffix}", fpc.gam2))

        if N <= 16:
            out.append(emit_f32_array(f"fine_Erel_small_{suffix}", build_small_rel(td(w["E_rel"]), H, R, C, g["sym_mode"], g["rel_bins"])))
        else:
            p_rel, p_tail = build_toeplitz_rel(td(w["E_rel"]), H, R, C, g["sym_mode"], g["rel_bins"])
            out.append(emit_f32_array(f"fine_Prel_{suffix}", p_rel))
            if C == 9 and R == 9:
                out.append(emit_f32_array(f"fine_Prel_c8_{suffix}", p_tail))
            elif C == 11 and R == 11:
                out.append(emit_f32_array(f"fine_Prel_tail_{suffix}", p_tail))

        # Reaction MLP weights (Legacy Split-W_up OR Wave 2 Factored Tether / G=2 Grouped + r_c Cross-Mixer)
        if tether_mode == 1:
            # Wave 2 Spec: A_teth is ALWAYS FP16 in INT8 modes (never 8-bit INT8!)
            out.append(emit_f32_array(f"A_teth_{suffix}", w["A_teth_fp16"] if use_int8 else w["A_teth"].fp32))
            if tether_rank > 0:
                out.append(emit_f32_array(f"V_s0_p6_{suffix}", pack_fp32_mr6(td(w["V_s0"]), tether_rank, D)))
                out.append(emit_f32_array(f"U_s0_p6_{suffix}", pack_fp32_mr6(td(w["U_s0"]), d_hid, tether_rank)))

        if r_c > 0:
            out.append(emit_f32_array(f"V_c_p6_{suffix}", pack_fp32_mr6(td(w["V_c"]), r_c, D)))
            out.append(emit_f32_array(f"b_c_{suffix}", td(w["b_c"])))
            out.append(emit_f32_array(f"U_c_p6_{suffix}", pack_fp32_mr6(td(w["U_c"]), D, r_c)))

        bup_all = td(w["b_up"])
        bdn_all = td(w["b_dn"])
        for grp in range(G_mlp):
            bup_g = bup_all[grp * d_g : (grp + 1) * d_g] + [0.0] * (d_g_pad16 - d_g)
            bdn_g = bdn_all[grp * D_g : (grp + 1) * D_g] + [0.0] * (D_g_pad16 - D_g)
            out.append(emit_f32_array(f"b_up_g{grp}_{suffix}", bup_g))
            out.append(emit_f32_array(f"b_dn_g{grp}_{suffix}", bdn_g))

        if not use_int8:
            if is_legacy_wup:
                wup_fp = td(w["W_up"])
                wup_cur = []
                wup_s0 = []
                for j in range(d_hid):
                    wup_cur.extend(wup_fp[j * 2 * D : j * 2 * D + D])
                    wup_s0.extend(wup_fp[j * 2 * D + D : j * 2 * D + 2 * D])
                out.append(emit_f32_array("W_up_cur_g0_p6_f32", pack_fp32_mr6(wup_cur, d_hid, D)))
                out.append(emit_f32_array("W_up_s0_g0_p6_f32", pack_fp32_mr6(wup_s0, d_hid, D)))
                out.append(emit_f32_array("W_dn_g0_p6_f32", pack_fp32_mr6(td(w["W_dn"]), D, d_hid)))
            else:
                wuc_fp = td(w["W_up_cur"])
                wdn_fp = td(w["W_dn"])
                wus_fp = td(w["W_up_s0"]) if tether_mode == 0 else None
                for grp in range(G_mlp):
                    cur_sl = wuc_fp[grp * d_g * D_g : (grp + 1) * d_g * D_g]
                    dn_sl = wdn_fp[grp * D_g * d_g : (grp + 1) * D_g * d_g]
                    out.append(emit_f32_array(f"W_up_cur_g{grp}_p6_f32", pack_fp32_mr6(cur_sl, d_g, D_g)))
                    out.append(emit_f32_array(f"W_dn_g{grp}_p6_f32", pack_fp32_mr6(dn_sl, D_g, d_g)))
                    if tether_mode == 0:
                        s0_sl = wus_fp[grp * d_g * D_g : (grp + 1) * d_g * D_g]
                        out.append(emit_f32_array(f"W_up_s0_g{grp}_p6_f32", pack_fp32_mr6(s0_sl, d_g, D_g)))
        else:
            # AVX-VNNI packed INT8 weights per group for W_up_cur, (optional W_up_s0), W_dn!
            if is_legacy_wup:
                q_cur, cs_cur, sc_cur = pack_vnni_nr16(w["W_up"].int8, w["W_up"].scales_f32, w["W_up"].per_row, d_hid, D, 0, 2 * D)
                q_s0, cs_s0, sc_s0 = pack_vnni_nr16(w["W_up"].int8, w["W_up"].scales_f32, w["W_up"].per_row, d_hid, D, D, 2 * D)
                q_dn, cs_dn, sc_dn = pack_vnni_nr16(w["W_dn"].int8, w["W_dn"].scales_f32, w["W_dn"].per_row, D, d_hid, 0, d_hid)
                out.append(emit_i8_array("W_up_cur_g0_vnni_i8", q_cur))
                out.append(emit_i32_array("W_up_cur_g0_cs_i8", cs_cur))
                out.append(emit_f32_array("W_up_cur_g0_sc_i8", sc_cur))
                out.append(emit_i8_array("W_up_s0_g0_vnni_i8", q_s0))
                out.append(emit_i32_array("W_up_s0_g0_cs_i8", cs_s0))
                out.append(emit_f32_array("W_up_s0_g0_sc_i8", sc_s0))
                out.append(emit_i8_array("W_dn_g0_vnni_i8", q_dn))
                out.append(emit_i32_array("W_dn_g0_cs_i8", cs_dn))
                out.append(emit_f32_array("W_dn_g0_sc_i8", sc_dn))
            else:
                twuc = w["W_up_cur"]
                twdn = w["W_dn"]
                twus = w["W_up_s0"] if tether_mode == 0 else None
                for grp in range(G_mlp):
                    q_cur, cs_cur, sc_cur = pack_vnni_nr16(
                        twuc.int8[grp * d_g * D_g : (grp + 1) * d_g * D_g],
                        twuc.scales_f32[grp * d_g : (grp + 1) * d_g] if twuc.per_row else twuc.scales_f32,
                        twuc.per_row, d_g, D_g,
                    )
                    q_dn, cs_dn, sc_dn = pack_vnni_nr16(
                        twdn.int8[grp * D_g * d_g : (grp + 1) * D_g * d_g],
                        twdn.scales_f32[grp * D_g : (grp + 1) * D_g] if twdn.per_row else twdn.scales_f32,
                        twdn.per_row, D_g, d_g,
                    )
                    out.append(emit_i8_array(f"W_up_cur_g{grp}_vnni_i8", q_cur))
                    out.append(emit_i32_array(f"W_up_cur_g{grp}_cs_i8", cs_cur))
                    out.append(emit_f32_array(f"W_up_cur_g{grp}_sc_i8", sc_cur))
                    out.append(emit_i8_array(f"W_dn_g{grp}_vnni_i8", q_dn))
                    out.append(emit_i32_array(f"W_dn_g{grp}_cs_i8", cs_dn))
                    out.append(emit_f32_array(f"W_dn_g{grp}_sc_i8", sc_dn))
                    if tether_mode == 0:
                        q_s0, cs_s0, sc_s0 = pack_vnni_nr16(
                            twus.int8[grp * d_g * D_g : (grp + 1) * d_g * D_g],
                            twus.scales_f32[grp * d_g : (grp + 1) * d_g] if twus.per_row else twus.scales_f32,
                            twus.per_row, d_g, D_g,
                        )
                        out.append(emit_i8_array(f"W_up_s0_g{grp}_vnni_i8", q_s0))
                        out.append(emit_i32_array(f"W_up_s0_g{grp}_cs_i8", cs_s0))
                        out.append(emit_f32_array(f"W_up_s0_g{grp}_sc_i8", sc_s0))
            # Spec 02 §1 FP16-ODE dynamics precomp (keeps 32*H ODE scalars in IEEE FP16!)
            fpc16: HeadPrecomp = w["fine_int8_fp16ode"]
            out.append(emit_f32_array("fine_Q_fp16ode", fpc16.Q_mat))
            out.append(emit_f32_array("fine_V_fp16ode", fpc16.V_mat))
            out.append(emit_f32_array("fine_com_fp16ode", fpc16.c_om))
            out.append(emit_f32_array("fine_gam_fp16ode", fpc16.gam))
            out.append(emit_f32_array("fine_com_mix_fp16ode", fpc16.c_om2))
            out.append(emit_f32_array("fine_gam_mix_fp16ode", fpc16.gam2))
            if has_macro:
                mpc16: HeadPrecomp = w["macro_int8_fp16ode"]
                out.append(emit_f32_array("mac_Q_fp16ode", mpc16.Q_mat))
                out.append(emit_f32_array("mac_V_fp16ode", mpc16.V_mat))
                out.append(emit_f32_array("mac_com_fp16ode", mpc16.c_om))
                out.append(emit_f32_array("mac_gam_fp16ode", mpc16.gam))
                out.append(emit_f32_array("mac_com_prol_fp16ode", mpc16.c_om2))
                out.append(emit_f32_array("mac_gam_prol_fp16ode", mpc16.gam2))

        # Macro head ops
        if has_macro:
            mpc: HeadPrecomp = w["macro_int8"] if use_int8 else w["macro_fp32"]
            out.append(emit_f32_array(f"mac_Q_{suffix}", mpc.Q_mat))
            out.append(emit_f32_array(f"mac_V_{suffix}", mpc.V_mat))
            out.append(emit_f32_array(f"mac_com_{suffix}", mpc.c_om))
            out.append(emit_f32_array(f"mac_gam_{suffix}", mpc.gam))
            out.append(emit_f32_array(f"mac_com_prol_{suffix}", mpc.c_om2))
            out.append(emit_f32_array(f"mac_gam_prol_{suffix}", mpc.gam2))
            out.append(emit_f32_array(f"mac_Erel_small_{suffix}", build_small_rel(td(w["mac_E_rel"]), H, Rm, Cm, g["macro_sym_mode"], g["macro_rel_bins"])))

        # Policy Readout
        if pol_mode == 2:
            inv_sr = 1.0 / math.sqrt(float(pol_rank))
            wto_scaled = [v * inv_sr for v in td(w["W_to"])]
            out.append(emit_f32_array(f"W_from_p6_{suffix}", pack_fp32_mr6(td(w["W_from"]), pol_rank, D)))
            out.append(emit_f32_array(f"W_to_sc_p6_{suffix}", pack_fp32_mr6(wto_scaled, pol_rank, D)))
            out.append(emit_f32_array(f"W_bf_{suffix}", td(w["W_bf"])))
            out.append(emit_f32_array(f"W_bt_{suffix}", td(w["W_bt"])))
        else:
            out.append(emit_f32_array(f"W_pol_{suffix}", td(w["W_pol"])))
            out.append(emit_f32_array(f"U_pol_{suffix}", td(w["U_pol"])))
            out.append(emit_f32_array(f"V_pol_{suffix}", td(w["V_pol"])))
            out.append(emit_f32_array(f"V_gap_{suffix}", td(w["V_gap"])))
            out.append(emit_f32_array(f"b_pol_{suffix}", td(w["b_pol"])))
            if pol_mode == 1:
                out.append(emit_f32_array(f"W_pass_{suffix}", td(w["W_pass"])))
                out.append(emit_f32_array(f"W_pass_gap_{suffix}", td(w["W_pass_gap"])))
                out.append(emit_f32_array(f"b_pass_{suffix}", td(w["b_pass"])))

        # Shared Value / Margin OR WDL Option 3A / 3B Readout
        if val_head_mode == 1:
            out.append(emit_f32_array(f"W_wdl_{suffix}", td(w["W_wdl"])))
            out.append(emit_f32_array(f"b_wdl_{suffix}", td(w["b_wdl"])))
        elif val_head_mode == 2:
            out.append(emit_f32_array(f"W_vh_{suffix}", td(w["W_vh"])))
            out.append(emit_f32_array(f"b_vh_{suffix}", td(w["b_vh"])))
            out.append(emit_f32_array(f"W_wdl_{suffix}", td(w["W_wdl"])))
            out.append(emit_f32_array(f"b_wdl_{suffix}", td(w["b_wdl"])))
        else:
            out.append(emit_f32_array(f"W_val_mean_{suffix}", td(w["W_val_mean"])))
            out.append(emit_f32_array(f"W_val_std_{suffix}", td(w["W_val_std"])))
            out.append(emit_f32_array(f"W_val_gap_{suffix}", td(w["W_val_gap"])))
            out.append(emit_f32_array(f"b_val_{suffix}", td(w["b_val"])))
            out.append(emit_f32_array(f"W_mar_mean_{suffix}", td(w["W_mar_mean"])))
            out.append(emit_f32_array(f"W_mar_std_{suffix}", td(w["W_mar_std"])))
            out.append(emit_f32_array(f"W_mar_gap_{suffix}", td(w["W_mar_gap"])))
            out.append(emit_f32_array(f"b_mar_{suffix}", td(w["b_mar"])))

        if n_promo > 0:
            out.append(emit_f32_array(f"W_promo_{suffix}", td(w["W_promo"])))
            out.append(emit_f32_array(f"b_promo_{suffix}", td(w["b_promo"])))
            if promo_mode == 1:
                out.append(emit_f32_array(f"W_promo_from_{suffix}", td(w["W_promo_from"])))
                out.append(emit_f32_array(f"W_promo_to_{suffix}", td(w["W_promo_to"])))

    emit_weight_set("f32", False)
    emit_weight_set("i8", True)
    out.append("}  // namespace weights\n")

    # -------------------------------------------------------------------------
    # Emit AVX2+FMA+AVX-VNNI Primitives & L1-Blocked GEMM Micro-Kernels
    # -------------------------------------------------------------------------
    out.append(r"""
namespace detail {

static inline __m256 fast_exp256_ps(__m256 x) noexcept {
  const __m256 lo = _mm256_set1_ps(-87.33654475f);
  const __m256 hi = _mm256_set1_ps(88.72283905f);
  const __m256 alive = _mm256_cmp_ps(x, lo, _CMP_GT_OQ);
  x = _mm256_max_ps(_mm256_min_ps(x, hi), lo);
  const __m256 log2e  = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693145751953125f);
  const __m256 ln2_lo = _mm256_set1_ps(1.428606765330187e-6f);
  __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r  = _mm256_fnmadd_ps(fx, ln2_hi, x);
  r = _mm256_fnmadd_ps(fx, ln2_lo, r);
  __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(2.48015873e-5f), r, _mm256_set1_ps(1.98412698e-4f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.38888889e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.33333333e-3f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.16666667e-2f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.66666667e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.00000000e-1f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
  __m256i emm0 = _mm256_cvttps_epi32(fx);
  emm0 = _mm256_slli_epi32(_mm256_add_epi32(emm0, _mm256_set1_epi32(127)), 23);
  return _mm256_and_ps(_mm256_mul_ps(p, _mm256_castsi256_ps(emm0)), alive);
}

static inline __m256 fast_silu256_ps(__m256 x) noexcept {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 neg_x = _mm256_xor_ps(x, _mm256_set1_ps(-0.0f));
  const __m256 e = fast_exp256_ps(neg_x);
  return _mm256_mul_ps(x, _mm256_div_ps(one, _mm256_add_ps(one, e)));
}

static inline __m256 rsqrt256_nr(__m256 x) noexcept {
  return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_sqrt_ps(x));
}

static inline float hsum256_ps(__m256 v) noexcept {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s  = _mm_add_ps(lo, hi);
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
  return _mm_cvtss_f32(s);
}

static inline double hsum256_pd(__m256d v) noexcept {
  __m128d lo = _mm256_castpd256_pd128(v);
  __m128d hi = _mm256_extractf128_pd(v, 1);
  __m128d s  = _mm_add_pd(lo, hi);
  return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

static inline float hmax256_ps(__m256 v) noexcept {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 m  = _mm_max_ps(lo, hi);
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
  return _mm_cvtss_f32(m);
}

// 8-wide exact S^2 Cayley SO(3) Precession + Pade Lorentz Mobius Boost (compile-time K_HALVES!)
template <int K_HALVES>
static inline void s2_llg_avx2(__m256 s0, __m256 s1, __m256 s2,
                               __m256 B0, __m256 B1, __m256 B2,
                               float c_om_s, float gam_s,
                               __m256& o0, __m256& o1, __m256& o2) noexcept {
  const __m256 one = _mm256_set1_ps(1.0f);
  const __m256 two = _mm256_set1_ps(2.0f);
  const __m256 qtr = _mm256_set1_ps(0.25f);
  const __m256 c_om = _mm256_set1_ps(c_om_s);
  const __m256 c_om2_invU2 = _mm256_set1_ps(c_om_s * c_om_s * (1.0f / (1.25f * 1.25f)));
  const __m256 half_gam = _mm256_set1_ps(0.5f * gam_s);

  const __m256 b2 = _mm256_fmadd_ps(B0, B0, _mm256_fmadd_ps(B1, B1, _mm256_mul_ps(B2, B2)));
  __m256 alpha = _mm256_mul_ps(c_om, rsqrt256_nr(_mm256_fmadd_ps(c_om2_invU2, b2, one)));
  __m256 sig   = _mm256_mul_ps(half_gam, rsqrt256_nr(_mm256_add_ps(one, b2)));

  if constexpr (K_HALVES > 0) {
    const __m256 eps = _mm256_set1_ps(1e-20f);
    // unroll
    for (int kh = 0; kh < K_HALVES; ++kh) {
      const __m256 r2 = _mm256_mul_ps(_mm256_mul_ps(alpha, alpha), b2);
      alpha = _mm256_div_ps(alpha, _mm256_add_ps(one, _mm256_sqrt_ps(_mm256_add_ps(one, r2))));
      const __m256 p2k = _mm256_mul_ps(_mm256_mul_ps(sig, sig), b2);
      const __m256 rad = _mm256_max_ps(eps, _mm256_fnmadd_ps(qtr, p2k, one));
      sig = _mm256_div_ps(sig, _mm256_add_ps(one, _mm256_sqrt_ps(rad)));
    }
  }

  const __m256 r0 = _mm256_mul_ps(alpha, B0);
  const __m256 r1 = _mm256_mul_ps(alpha, B1);
  const __m256 r2 = _mm256_mul_ps(alpha, B2);
  const __m256 rr = _mm256_fmadd_ps(r0, r0, _mm256_fmadd_ps(r1, r1, _mm256_mul_ps(r2, r2)));
  const __m256 d2 = _mm256_div_ps(two, _mm256_add_ps(one, rr));

  // a = r x s, b = r x a, sr = s + d2 * (a + b)
  const __m256 a0 = _mm256_fmsub_ps(r1, s2, _mm256_mul_ps(r2, s1));
  const __m256 a1 = _mm256_fmsub_ps(r2, s0, _mm256_mul_ps(r0, s2));
  const __m256 a2 = _mm256_fmsub_ps(r0, s1, _mm256_mul_ps(r1, s0));
  const __m256 b0 = _mm256_fmsub_ps(r1, a2, _mm256_mul_ps(r2, a1));
  const __m256 b1 = _mm256_fmsub_ps(r2, a0, _mm256_mul_ps(r0, a2));
  const __m256 b2_v = _mm256_fmsub_ps(r0, a1, _mm256_mul_ps(r1, a0));
  const __m256 sr0 = _mm256_fmadd_ps(d2, _mm256_add_ps(a0, b0), s0);
  const __m256 sr1 = _mm256_fmadd_ps(d2, _mm256_add_ps(a1, b1), s1);
  const __m256 sr2 = _mm256_fmadd_ps(d2, _mm256_add_ps(a2, b2_v), s2);

  // Pade Lorentz Mobius boost
  const __m256 px = _mm256_mul_ps(sig, B0);
  const __m256 py = _mm256_mul_ps(sig, B1);
  const __m256 pz = _mm256_mul_ps(sig, B2);
  const __m256 p2 = _mm256_fmadd_ps(px, px, _mm256_fmadd_ps(py, py, _mm256_mul_ps(pz, pz)));
  const __m256 p0 = _mm256_fmadd_ps(qtr, p2, one);
  const __m256 ps = _mm256_fmadd_ps(px, sr0, _mm256_fmadd_ps(py, sr1, _mm256_mul_ps(pz, sr2)));
  const __m256 p02 = _mm256_mul_ps(p0, p0);
  const __m256 c1  = _mm256_sub_ps(p02, p2);
  const __m256 c2  = _mm256_mul_ps(two, _mm256_add_ps(ps, p0));
  const __m256 den = _mm256_fmadd_ps(_mm256_mul_ps(two, p0), ps, _mm256_add_ps(p02, p2));
  const __m256 inv_den = _mm256_div_ps(one, den);
  o0 = _mm256_mul_ps(_mm256_fmadd_ps(c1, sr0, _mm256_mul_ps(c2, px)), inv_den);
  o1 = _mm256_mul_ps(_mm256_fmadd_ps(c1, sr1, _mm256_mul_ps(c2, py)), inv_den);
  o2 = _mm256_mul_ps(_mm256_fmadd_ps(c1, sr2, _mm256_mul_ps(c2, pz)), inv_den);
}

// =============================================================================
// L1-Cache-Resident FP32 AVX2+FMA GEMM: Y[O, NPAD] = W_p6[O, I] @ X[I, NPAD]
//   MR=6 rows of W x NR=16 columns (squares) of X = 12 ymm accs, ZERO spills!
//   Supports:
//     ADD_ACCUM = false (overwrite Y) / true (Y += W @ X)
//     BIAS_MODE = 0 (none), 1 (add b[o]), 2 (add up_s0[o, n] then SiLU!)
// =============================================================================
template <int O, int I, int NPAD, bool ADD_ACCUM = false, int BIAS_MODE = 0>
static inline void gemm_fp32_cm(const float* __restrict__ W_p6,
                                const float* __restrict__ X,
                                float* __restrict__ Y,
                                const float* __restrict__ aux = nullptr) noexcept {
  constexpr int kKB = (I > 96) ? 64 : I;
  constexpr int kNFull16 = (NPAD / 16) * 16;
  constexpr bool kHasRem8 = (NPAD - kNFull16) >= 8;

  for (int k0 = 0; k0 < I; k0 += kKB) {
    const int k1 = (k0 + kKB < I) ? (k0 + kKB) : I;
    const bool first_k = (k0 == 0);
    const bool last_k  = (k1 == I);
    const bool do_accum = ADD_ACCUM || !first_k;

    int o = 0;
    for (; o + 6 <= O; o += 6) {
      const float* wp_base = W_p6 + o * I;
      // 16-wide strips
      for (int n0 = 0; n0 < kNFull16; n0 += 16) {
        __m256 c00, c01, c10, c11, c20, c21, c30, c31, c40, c41, c50, c51;
        if (do_accum) {
          c00 = _mm256_load_ps(Y + (o + 0) * NPAD + n0);     c01 = _mm256_load_ps(Y + (o + 0) * NPAD + n0 + 8);
          c10 = _mm256_load_ps(Y + (o + 1) * NPAD + n0);     c11 = _mm256_load_ps(Y + (o + 1) * NPAD + n0 + 8);
          c20 = _mm256_load_ps(Y + (o + 2) * NPAD + n0);     c21 = _mm256_load_ps(Y + (o + 2) * NPAD + n0 + 8);
          c30 = _mm256_load_ps(Y + (o + 3) * NPAD + n0);     c31 = _mm256_load_ps(Y + (o + 3) * NPAD + n0 + 8);
          c40 = _mm256_load_ps(Y + (o + 4) * NPAD + n0);     c41 = _mm256_load_ps(Y + (o + 4) * NPAD + n0 + 8);
          c50 = _mm256_load_ps(Y + (o + 5) * NPAD + n0);     c51 = _mm256_load_ps(Y + (o + 5) * NPAD + n0 + 8);
        } else {
          c00 = c01 = c10 = c11 = c20 = c21 = _mm256_setzero_ps();
          c30 = c31 = c40 = c41 = c50 = c51 = _mm256_setzero_ps();
        }
        const float* wp = wp_base + k0 * 6;
        for (int k = k0; k < k1; ++k, wp += 6) {
          const __m256 x0 = _mm256_load_ps(X + k * NPAD + n0);
          const __m256 x1 = _mm256_load_ps(X + k * NPAD + n0 + 8);
          __m256 w0 = _mm256_broadcast_ss(wp + 0); c00 = _mm256_fmadd_ps(w0, x0, c00); c01 = _mm256_fmadd_ps(w0, x1, c01);
          __m256 w1 = _mm256_broadcast_ss(wp + 1); c10 = _mm256_fmadd_ps(w1, x0, c10); c11 = _mm256_fmadd_ps(w1, x1, c11);
          __m256 w2 = _mm256_broadcast_ss(wp + 2); c20 = _mm256_fmadd_ps(w2, x0, c20); c21 = _mm256_fmadd_ps(w2, x1, c21);
          __m256 w3 = _mm256_broadcast_ss(wp + 3); c30 = _mm256_fmadd_ps(w3, x0, c30); c31 = _mm256_fmadd_ps(w3, x1, c31);
          __m256 w4 = _mm256_broadcast_ss(wp + 4); c40 = _mm256_fmadd_ps(w4, x0, c40); c41 = _mm256_fmadd_ps(w4, x1, c41);
          __m256 w5 = _mm256_broadcast_ss(wp + 5); c50 = _mm256_fmadd_ps(w5, x0, c50); c51 = _mm256_fmadd_ps(w5, x1, c51);
        }
        if (last_k) {
          if constexpr (BIAS_MODE == 1) {
            const __m256 b0 = _mm256_set1_ps(aux[o + 0]); c00 = _mm256_add_ps(c00, b0); c01 = _mm256_add_ps(c01, b0);
            const __m256 b1 = _mm256_set1_ps(aux[o + 1]); c10 = _mm256_add_ps(c10, b1); c11 = _mm256_add_ps(c11, b1);
            const __m256 b2 = _mm256_set1_ps(aux[o + 2]); c20 = _mm256_add_ps(c20, b2); c21 = _mm256_add_ps(c21, b2);
            const __m256 b3 = _mm256_set1_ps(aux[o + 3]); c30 = _mm256_add_ps(c30, b3); c31 = _mm256_add_ps(c31, b3);
            const __m256 b4 = _mm256_set1_ps(aux[o + 4]); c40 = _mm256_add_ps(c40, b4); c41 = _mm256_add_ps(c41, b4);
            const __m256 b5 = _mm256_set1_ps(aux[o + 5]); c50 = _mm256_add_ps(c50, b5); c51 = _mm256_add_ps(c51, b5);
          } else if constexpr (BIAS_MODE == 2) {
            c00 = fast_silu256_ps(_mm256_add_ps(c00, _mm256_load_ps(aux + (o + 0) * NPAD + n0)));
            c01 = fast_silu256_ps(_mm256_add_ps(c01, _mm256_load_ps(aux + (o + 0) * NPAD + n0 + 8)));
            c10 = fast_silu256_ps(_mm256_add_ps(c10, _mm256_load_ps(aux + (o + 1) * NPAD + n0)));
            c11 = fast_silu256_ps(_mm256_add_ps(c11, _mm256_load_ps(aux + (o + 1) * NPAD + n0 + 8)));
            c20 = fast_silu256_ps(_mm256_add_ps(c20, _mm256_load_ps(aux + (o + 2) * NPAD + n0)));
            c21 = fast_silu256_ps(_mm256_add_ps(c21, _mm256_load_ps(aux + (o + 2) * NPAD + n0 + 8)));
            c30 = fast_silu256_ps(_mm256_add_ps(c30, _mm256_load_ps(aux + (o + 3) * NPAD + n0)));
            c31 = fast_silu256_ps(_mm256_add_ps(c31, _mm256_load_ps(aux + (o + 3) * NPAD + n0 + 8)));
            c40 = fast_silu256_ps(_mm256_add_ps(c40, _mm256_load_ps(aux + (o + 4) * NPAD + n0)));
            c41 = fast_silu256_ps(_mm256_add_ps(c41, _mm256_load_ps(aux + (o + 4) * NPAD + n0 + 8)));
            c50 = fast_silu256_ps(_mm256_add_ps(c50, _mm256_load_ps(aux + (o + 5) * NPAD + n0)));
            c51 = fast_silu256_ps(_mm256_add_ps(c51, _mm256_load_ps(aux + (o + 5) * NPAD + n0 + 8)));
          }
        }
        _mm256_store_ps(Y + (o + 0) * NPAD + n0, c00); _mm256_store_ps(Y + (o + 0) * NPAD + n0 + 8, c01);
        _mm256_store_ps(Y + (o + 1) * NPAD + n0, c10); _mm256_store_ps(Y + (o + 1) * NPAD + n0 + 8, c11);
        _mm256_store_ps(Y + (o + 2) * NPAD + n0, c20); _mm256_store_ps(Y + (o + 2) * NPAD + n0 + 8, c21);
        _mm256_store_ps(Y + (o + 3) * NPAD + n0, c30); _mm256_store_ps(Y + (o + 3) * NPAD + n0 + 8, c31);
        _mm256_store_ps(Y + (o + 4) * NPAD + n0, c40); _mm256_store_ps(Y + (o + 4) * NPAD + n0 + 8, c41);
        _mm256_store_ps(Y + (o + 5) * NPAD + n0, c50); _mm256_store_ps(Y + (o + 5) * NPAD + n0 + 8, c51);
      }
      // 8-wide tail strip (e.g. N_pad=88 -> n0=80)
      if constexpr (kHasRem8) {
        constexpr int n0 = kNFull16;
        __m256 c0, c1, c2, c3, c4, c5;
        if (do_accum) {
          c0 = _mm256_load_ps(Y + (o + 0) * NPAD + n0);
          c1 = _mm256_load_ps(Y + (o + 1) * NPAD + n0);
          c2 = _mm256_load_ps(Y + (o + 2) * NPAD + n0);
          c3 = _mm256_load_ps(Y + (o + 3) * NPAD + n0);
          c4 = _mm256_load_ps(Y + (o + 4) * NPAD + n0);
          c5 = _mm256_load_ps(Y + (o + 5) * NPAD + n0);
        } else {
          c0 = c1 = c2 = c3 = c4 = c5 = _mm256_setzero_ps();
        }
        const float* wp = wp_base + k0 * 6;
        for (int k = k0; k < k1; ++k, wp += 6) {
          const __m256 x0 = _mm256_load_ps(X + k * NPAD + n0);
          c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 0), x0, c0);
          c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 1), x0, c1);
          c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 2), x0, c2);
          c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 3), x0, c3);
          c4 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 4), x0, c4);
          c5 = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + 5), x0, c5);
        }
        if (last_k) {
          if constexpr (BIAS_MODE == 1) {
            c0 = _mm256_add_ps(c0, _mm256_set1_ps(aux[o + 0]));
            c1 = _mm256_add_ps(c1, _mm256_set1_ps(aux[o + 1]));
            c2 = _mm256_add_ps(c2, _mm256_set1_ps(aux[o + 2]));
            c3 = _mm256_add_ps(c3, _mm256_set1_ps(aux[o + 3]));
            c4 = _mm256_add_ps(c4, _mm256_set1_ps(aux[o + 4]));
            c5 = _mm256_add_ps(c5, _mm256_set1_ps(aux[o + 5]));
          } else if constexpr (BIAS_MODE == 2) {
            c0 = fast_silu256_ps(_mm256_add_ps(c0, _mm256_load_ps(aux + (o + 0) * NPAD + n0)));
            c1 = fast_silu256_ps(_mm256_add_ps(c1, _mm256_load_ps(aux + (o + 1) * NPAD + n0)));
            c2 = fast_silu256_ps(_mm256_add_ps(c2, _mm256_load_ps(aux + (o + 2) * NPAD + n0)));
            c3 = fast_silu256_ps(_mm256_add_ps(c3, _mm256_load_ps(aux + (o + 3) * NPAD + n0)));
            c4 = fast_silu256_ps(_mm256_add_ps(c4, _mm256_load_ps(aux + (o + 4) * NPAD + n0)));
            c5 = fast_silu256_ps(_mm256_add_ps(c5, _mm256_load_ps(aux + (o + 5) * NPAD + n0)));
          }
        }
        _mm256_store_ps(Y + (o + 0) * NPAD + n0, c0);
        _mm256_store_ps(Y + (o + 1) * NPAD + n0, c1);
        _mm256_store_ps(Y + (o + 2) * NPAD + n0, c2);
        _mm256_store_ps(Y + (o + 3) * NPAD + n0, c3);
        _mm256_store_ps(Y + (o + 4) * NPAD + n0, c4);
        _mm256_store_ps(Y + (o + 5) * NPAD + n0, c5);
      }
    }
    // Remainder output rows (1..5)
    constexpr int kRemO = O % 6;
    if constexpr (kRemO > 0) {
      const float* wp_base = W_p6 + o * I;
      for (int n0 = 0; n0 < NPAD; n0 += 8) {
        __m256 cr[kRemO];
        // unroll
        for (int r = 0; r < kRemO; ++r) {
          cr[r] = do_accum ? _mm256_load_ps(Y + (o + r) * NPAD + n0) : _mm256_setzero_ps();
        }
        const float* wp = wp_base + k0 * kRemO;
        for (int k = k0; k < k1; ++k, wp += kRemO) {
          const __m256 x0 = _mm256_load_ps(X + k * NPAD + n0);
          // unroll
          for (int r = 0; r < kRemO; ++r) {
            cr[r] = _mm256_fmadd_ps(_mm256_broadcast_ss(wp + r), x0, cr[r]);
          }
        }
        // unroll
        for (int r = 0; r < kRemO; ++r) {
          if (last_k) {
            if constexpr (BIAS_MODE == 1) cr[r] = _mm256_add_ps(cr[r], _mm256_set1_ps(aux[o + r]));
            else if constexpr (BIAS_MODE == 2) cr[r] = fast_silu256_ps(_mm256_add_ps(cr[r], _mm256_load_ps(aux + (o + r) * NPAD + n0)));
          }
          _mm256_store_ps(Y + (o + r) * NPAD + n0, cr[r]);
        }
      }
    }
  }
}

// =============================================================================
// L1-Cache-Resident AVX-VNNI (_mm256_dpbusd_epi32) Centered 3-Byte W8A24 GEMM
//   Computes Y[N, O_pad16] = X[N, I] @ W_i8[O, I]^T with full 24-bit centered
//   activations: u24 = q_signed + 8421504 = (b2<<16)|(b1<<8)|b0, where ALL 3
//   bytes are centered at 128 (zero DC bias, zero cancellation, ~1e-6 error!).
//   MR=2 squares x NR=16 outputs x 3 bytes = 12 ymm accs, ZERO spills!
// =============================================================================
template <int N_SQ, int O_PAD16, int K4, int EPILOGUE_MODE = 0>
static inline void gemm_vnni_w8a24(const uint32_t* __restrict__ A_b2,
                                   const uint32_t* __restrict__ A_b1,
                                   const uint32_t* __restrict__ A_b0,
                                   const float* __restrict__ sx,
                                   const int8_t* __restrict__ B_vnni,
                                   const int32_t* __restrict__ neg128_cs,
                                   const float* __restrict__ w_sc,
                                   float* __restrict__ Y,
                                   const float* __restrict__ aux = nullptr) noexcept {
  const __m256 c65536 = _mm256_set1_ps(65536.0f);
  const __m256 c256   = _mm256_set1_ps(256.0f);
  constexpr int kMFull2 = (N_SQ / 2) * 2;
  for (int m = 0; m < kMFull2; m += 2) {
    const uint32_t* a2_0 = A_b2 + (m + 0) * K4;
    const uint32_t* a1_0 = A_b1 + (m + 0) * K4;
    const uint32_t* a0_0 = A_b0 + (m + 0) * K4;
    const uint32_t* a2_1 = A_b2 + (m + 1) * K4;
    const uint32_t* a1_1 = A_b1 + (m + 1) * K4;
    const uint32_t* a0_1 = A_b0 + (m + 1) * K4;
    const __m256 sx0 = _mm256_set1_ps(sx[m + 0]);
    const __m256 sx1 = _mm256_set1_ps(sx[m + 1]);
    float* y0 = Y + (m + 0) * O_PAD16;
    float* y1 = Y + (m + 1) * O_PAD16;

    for (int ob = 0; ob < O_PAD16; ob += 16) {
      const __m256i cs0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob));
      const __m256i cs1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob + 8));
      __m256i r2_00 = cs0, r2_01 = cs1, r1_00 = cs0, r1_01 = cs1, r0_00 = cs0, r0_01 = cs1;
      __m256i r2_10 = cs0, r2_11 = cs1, r1_10 = cs0, r1_11 = cs1, r0_10 = cs0, r0_11 = cs1;

      const __m256i* bp = reinterpret_cast<const __m256i*>(B_vnni + ob * K4 * 4);
      for (int k = 0; k < K4; ++k, bp += 2) {
        const __m256i b0 = _mm256_load_si256(bp);
        const __m256i b1 = _mm256_load_si256(bp + 1);
        __m256i u;
        u = _mm256_set1_epi32(int32_t(a2_0[k])); r2_00 = _mm256_dpbusd_epi32(r2_00, u, b0); r2_01 = _mm256_dpbusd_epi32(r2_01, u, b1);
        u = _mm256_set1_epi32(int32_t(a1_0[k])); r1_00 = _mm256_dpbusd_epi32(r1_00, u, b0); r1_01 = _mm256_dpbusd_epi32(r1_01, u, b1);
        u = _mm256_set1_epi32(int32_t(a0_0[k])); r0_00 = _mm256_dpbusd_epi32(r0_00, u, b0); r0_01 = _mm256_dpbusd_epi32(r0_01, u, b1);
        u = _mm256_set1_epi32(int32_t(a2_1[k])); r2_10 = _mm256_dpbusd_epi32(r2_10, u, b0); r2_11 = _mm256_dpbusd_epi32(r2_11, u, b1);
        u = _mm256_set1_epi32(int32_t(a1_1[k])); r1_10 = _mm256_dpbusd_epi32(r1_10, u, b0); r1_11 = _mm256_dpbusd_epi32(r1_11, u, b1);
        u = _mm256_set1_epi32(int32_t(a0_1[k])); r0_10 = _mm256_dpbusd_epi32(r0_10, u, b0); r0_11 = _mm256_dpbusd_epi32(r0_11, u, b1);
      }
      const __m256 ws0 = _mm256_load_ps(w_sc + ob);
      const __m256 ws1 = _mm256_load_ps(w_sc + ob + 8);
      auto finish = [&](__m256i v2, __m256i v1, __m256i v0, __m256 sxv, __m256 wsv, int r_idx, int col_off) -> __m256 {
        __m256 f = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v2), c65536,
                   _mm256_fmadd_ps(_mm256_cvtepi32_ps(v1), c256, _mm256_cvtepi32_ps(v0)));
        f = _mm256_mul_ps(f, _mm256_mul_ps(sxv, wsv));
        if constexpr (EPILOGUE_MODE == 1) {
          f = _mm256_add_ps(f, _mm256_load_ps(aux + col_off));
        } else if constexpr (EPILOGUE_MODE == 2) {
          f = fast_silu256_ps(_mm256_add_ps(f, _mm256_load_ps(aux + r_idx * O_PAD16 + col_off)));
        }
        return f;
      };
      _mm256_store_ps(y0 + ob,     finish(r2_00, r1_00, r0_00, sx0, ws0, m + 0, ob));
      _mm256_store_ps(y0 + ob + 8, finish(r2_01, r1_01, r0_01, sx0, ws1, m + 0, ob + 8));
      _mm256_store_ps(y1 + ob,     finish(r2_10, r1_10, r0_10, sx1, ws0, m + 1, ob));
      _mm256_store_ps(y1 + ob + 8, finish(r2_11, r1_11, r0_11, sx1, ws1, m + 1, ob + 8));
    }
  }
  if constexpr (kMFull2 < N_SQ) {
    constexpr int m = kMFull2;
    const uint32_t* a2_0 = A_b2 + m * K4;
    const uint32_t* a1_0 = A_b1 + m * K4;
    const uint32_t* a0_0 = A_b0 + m * K4;
    const __m256 sx0 = _mm256_set1_ps(sx[m]);
    float* y0 = Y + m * O_PAD16;
    for (int ob = 0; ob < O_PAD16; ob += 16) {
      const __m256i cs0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob));
      const __m256i cs1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob + 8));
      __m256i r2_0 = cs0, r2_1 = cs1, r1_0 = cs0, r1_1 = cs1, r0_0 = cs0, r0_1 = cs1;
      const __m256i* bp = reinterpret_cast<const __m256i*>(B_vnni + ob * K4 * 4);
      for (int k = 0; k < K4; ++k, bp += 2) {
        const __m256i b0 = _mm256_load_si256(bp);
        const __m256i b1 = _mm256_load_si256(bp + 1);
        __m256i u;
        u = _mm256_set1_epi32(int32_t(a2_0[k])); r2_0 = _mm256_dpbusd_epi32(r2_0, u, b0); r2_1 = _mm256_dpbusd_epi32(r2_1, u, b1);
        u = _mm256_set1_epi32(int32_t(a1_0[k])); r1_0 = _mm256_dpbusd_epi32(r1_0, u, b0); r1_1 = _mm256_dpbusd_epi32(r1_1, u, b1);
        u = _mm256_set1_epi32(int32_t(a0_0[k])); r0_0 = _mm256_dpbusd_epi32(r0_0, u, b0); r0_1 = _mm256_dpbusd_epi32(r0_1, u, b1);
      }
      __m256 f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(r2_0), c65536,
                  _mm256_fmadd_ps(_mm256_cvtepi32_ps(r1_0), c256, _mm256_cvtepi32_ps(r0_0)));
      __m256 f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(r2_1), c65536,
                  _mm256_fmadd_ps(_mm256_cvtepi32_ps(r1_1), c256, _mm256_cvtepi32_ps(r0_1)));
      f0 = _mm256_mul_ps(f0, _mm256_mul_ps(sx0, _mm256_load_ps(w_sc + ob)));
      f1 = _mm256_mul_ps(f1, _mm256_mul_ps(sx0, _mm256_load_ps(w_sc + ob + 8)));
      if constexpr (EPILOGUE_MODE == 1) {
        f0 = _mm256_add_ps(f0, _mm256_load_ps(aux + ob));
        f1 = _mm256_add_ps(f1, _mm256_load_ps(aux + ob + 8));
      } else if constexpr (EPILOGUE_MODE == 2) {
        f0 = fast_silu256_ps(_mm256_add_ps(f0, _mm256_load_ps(aux + m * O_PAD16 + ob)));
        f1 = fast_silu256_ps(_mm256_add_ps(f1, _mm256_load_ps(aux + m * O_PAD16 + ob + 8)));
      }
      _mm256_store_ps(y0 + ob, f0);
      _mm256_store_ps(y0 + ob + 8, f1);
    }
  }
}

// =============================================================================
// L1-Cache-Resident AVX-VNNI (_mm256_dpbusd_epi32) W8A8 Ultra-Fast Per-Row INT8 GEMM
//   MR=6 squares x NR=16 output rows = 12 ymm accs, ZERO spills!
// =============================================================================
template <int N_SQ, int O_PAD16, int K4, int EPILOGUE_MODE = 0>
static inline void gemm_vnni_w8a8(const uint32_t* __restrict__ A_u8,
                                  const float* __restrict__ sx,
                                  const int8_t* __restrict__ B_vnni,
                                  const int32_t* __restrict__ neg128_cs,
                                  const float* __restrict__ w_sc,
                                  float* __restrict__ Y,
                                  const float* __restrict__ aux = nullptr) noexcept {
  constexpr int kMFull6 = (N_SQ / 6) * 6;
  for (int m = 0; m < kMFull6; m += 6) {
    const uint32_t* a0 = A_u8 + (m + 0) * K4; const uint32_t* a1 = A_u8 + (m + 1) * K4;
    const uint32_t* a2 = A_u8 + (m + 2) * K4; const uint32_t* a3 = A_u8 + (m + 3) * K4;
    const uint32_t* a4 = A_u8 + (m + 4) * K4; const uint32_t* a5 = A_u8 + (m + 5) * K4;
    for (int ob = 0; ob < O_PAD16; ob += 16) {
      const __m256i cs0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob));
      const __m256i cs1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob + 8));
      __m256i c00 = cs0, c01 = cs1, c10 = cs0, c11 = cs1, c20 = cs0, c21 = cs1;
      __m256i c30 = cs0, c31 = cs1, c40 = cs0, c41 = cs1, c50 = cs0, c51 = cs1;
      const __m256i* bp = reinterpret_cast<const __m256i*>(B_vnni + ob * K4 * 4);
      for (int k = 0; k < K4; ++k, bp += 2) {
        const __m256i b0 = _mm256_load_si256(bp);
        const __m256i b1 = _mm256_load_si256(bp + 1);
        __m256i u;
        u = _mm256_set1_epi32(int32_t(a0[k])); c00 = _mm256_dpbusd_epi32(c00, u, b0); c01 = _mm256_dpbusd_epi32(c01, u, b1);
        u = _mm256_set1_epi32(int32_t(a1[k])); c10 = _mm256_dpbusd_epi32(c10, u, b0); c11 = _mm256_dpbusd_epi32(c11, u, b1);
        u = _mm256_set1_epi32(int32_t(a2[k])); c20 = _mm256_dpbusd_epi32(c20, u, b0); c21 = _mm256_dpbusd_epi32(c21, u, b1);
        u = _mm256_set1_epi32(int32_t(a3[k])); c30 = _mm256_dpbusd_epi32(c30, u, b0); c31 = _mm256_dpbusd_epi32(c31, u, b1);
        u = _mm256_set1_epi32(int32_t(a4[k])); c40 = _mm256_dpbusd_epi32(c40, u, b0); c41 = _mm256_dpbusd_epi32(c41, u, b1);
        u = _mm256_set1_epi32(int32_t(a5[k])); c50 = _mm256_dpbusd_epi32(c50, u, b0); c51 = _mm256_dpbusd_epi32(c51, u, b1);
      }
      const __m256 ws0 = _mm256_load_ps(w_sc + ob);
      const __m256 ws1 = _mm256_load_ps(w_sc + ob + 8);
      auto store_pair = [&](__m256i v0, __m256i v1, int r_idx) {
        const __m256 sxv = _mm256_set1_ps(sx[r_idx]);
        __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(v0), _mm256_mul_ps(sxv, ws0));
        __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(v1), _mm256_mul_ps(sxv, ws1));
        if constexpr (EPILOGUE_MODE == 1) {
          f0 = _mm256_add_ps(f0, _mm256_load_ps(aux + ob));
          f1 = _mm256_add_ps(f1, _mm256_load_ps(aux + ob + 8));
        } else if constexpr (EPILOGUE_MODE == 2) {
          f0 = fast_silu256_ps(_mm256_add_ps(f0, _mm256_load_ps(aux + r_idx * O_PAD16 + ob)));
          f1 = fast_silu256_ps(_mm256_add_ps(f1, _mm256_load_ps(aux + r_idx * O_PAD16 + ob + 8)));
        }
        _mm256_store_ps(Y + r_idx * O_PAD16 + ob, f0);
        _mm256_store_ps(Y + r_idx * O_PAD16 + ob + 8, f1);
      };
      store_pair(c00, c01, m + 0); store_pair(c10, c11, m + 1); store_pair(c20, c21, m + 2);
      store_pair(c30, c31, m + 3); store_pair(c40, c41, m + 4); store_pair(c50, c51, m + 5);
    }
  }
  if constexpr (kMFull6 < N_SQ) {
    for (int m = kMFull6; m < N_SQ; ++m) {
      const uint32_t* a0 = A_u8 + m * K4;
      const __m256 sxv = _mm256_set1_ps(sx[m]);
      for (int ob = 0; ob < O_PAD16; ob += 16) {
        __m256i c00 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob));
        __m256i c01 = _mm256_load_si256(reinterpret_cast<const __m256i*>(neg128_cs + ob + 8));
        const __m256i* bp = reinterpret_cast<const __m256i*>(B_vnni + ob * K4 * 4);
        for (int k = 0; k < K4; ++k, bp += 2) {
          const __m256i u = _mm256_set1_epi32(int32_t(a0[k]));
          c00 = _mm256_dpbusd_epi32(c00, u, _mm256_load_si256(bp));
          c01 = _mm256_dpbusd_epi32(c01, u, _mm256_load_si256(bp + 1));
        }
        __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(c00), _mm256_mul_ps(sxv, _mm256_load_ps(w_sc + ob)));
        __m256 f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(c01), _mm256_mul_ps(sxv, _mm256_load_ps(w_sc + ob + 8)));
        if constexpr (EPILOGUE_MODE == 1) {
          f0 = _mm256_add_ps(f0, _mm256_load_ps(aux + ob));
          f1 = _mm256_add_ps(f1, _mm256_load_ps(aux + ob + 8));
        } else if constexpr (EPILOGUE_MODE == 2) {
          f0 = fast_silu256_ps(_mm256_add_ps(f0, _mm256_load_ps(aux + m * O_PAD16 + ob)));
          f1 = fast_silu256_ps(_mm256_add_ps(f1, _mm256_load_ps(aux + m * O_PAD16 + ob + 8)));
        }
        _mm256_store_ps(Y + m * O_PAD16 + ob, f0);
        _mm256_store_ps(Y + m * O_PAD16 + ob + 8, f1);
      }
    }
  }
}

// Quantize channel-major X[C_DIM, N_pad] -> packed VNNI rows (UNIT_RANGE=true for S^2 in [-1,1], false for T_0!)
template <bool W8A24, int C_DIM, int K4_DIM, bool UNIT_RANGE>
static inline void quantize_cm_to_vnni(const float* __restrict__ X_cm,
                                       uint32_t* __restrict__ out_b2,
                                       uint32_t* __restrict__ out_b1,
                                       uint32_t* __restrict__ out_b0,
                                       float* __restrict__ out_sx) noexcept {
  if constexpr (W8A24) {
    constexpr float kMaxQ = 8355711.0f;
    constexpr int32_t kOff = 8421504;  // (128<<16)|(128<<8)|128
    for (int sq = 0; sq < kN; ++sq) {
      float inv = kMaxQ;
      if constexpr (UNIT_RANGE) {
        out_sx[sq] = 1.0f / kMaxQ;
      } else {
        float amax = 0.0f;
        for (int d = 0; d < C_DIM; ++d) amax = std::max(amax, std::fabs(X_cm[d * kNPad + sq]));
        if (amax <= 1e-12f) {
          out_sx[sq] = 0.0f;
          std::memset(out_b2 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
          std::memset(out_b1 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
          std::memset(out_b0 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
          continue;
        }
        out_sx[sq] = amax * (1.0f / kMaxQ);
        inv = kMaxQ / amax;
      }
      uint8_t* pb2 = reinterpret_cast<uint8_t*>(out_b2 + sq * K4_DIM);
      uint8_t* pb1 = reinterpret_cast<uint8_t*>(out_b1 + sq * K4_DIM);
      uint8_t* pb0 = reinterpret_cast<uint8_t*>(out_b0 + sq * K4_DIM);
      for (int d = 0; d < C_DIM; ++d) {
        const float v = X_cm[d * kNPad + sq];
        const int32_t u = int32_t(std::lrintf(std::clamp(v * inv, -kMaxQ, kMaxQ))) + kOff;
        pb2[d] = uint8_t(u >> 16);
        pb1[d] = uint8_t((u >> 8) & 0xFF);
        pb0[d] = uint8_t(u & 0xFF);
      }
      for (int d = C_DIM; d < K4_DIM * 4; ++d) { pb2[d] = 128; pb1[d] = 128; pb0[d] = 128; }
    }
  } else {
    (void)out_b1;
    (void)out_b0;
    for (int sq = 0; sq < kN; ++sq) {
      float inv = 127.0f;
      if constexpr (UNIT_RANGE) {
        out_sx[sq] = 1.0f / 127.0f;
      } else {
        float amax = 0.0f;
        for (int d = 0; d < C_DIM; ++d) amax = std::max(amax, std::fabs(X_cm[d * kNPad + sq]));
        if (amax <= 1e-12f) {
          out_sx[sq] = 0.0f;
          std::memset(out_b2 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
          continue;
        }
        out_sx[sq] = amax * (1.0f / 127.0f);
        inv = 127.0f / amax;
      }
      uint8_t* p = reinterpret_cast<uint8_t*>(out_b2 + sq * K4_DIM);
      for (int d = 0; d < C_DIM; ++d) {
        const float v = X_cm[d * kNPad + sq];
        p[d] = uint8_t(int(std::lrintf(std::clamp(v * inv, -127.0f, 127.0f))) + 128);
      }
      for (int d = C_DIM; d < K4_DIM * 4; ++d) p[d] = 128;
    }
  }
}

// Quantize row-major act[N, STRIDE_PAD16] (active cols 0..C_DIM-1) -> packed VNNI rows (W8A24 or W8A8!)
template <bool W8A24, int C_DIM, int STRIDE_PAD16, int K4_DIM>
static inline void quantize_rm_to_vnni(const float* __restrict__ act_rm,
                                       uint32_t* __restrict__ out_b2,
                                       uint32_t* __restrict__ out_b1,
                                       uint32_t* __restrict__ out_b0,
                                       float* __restrict__ out_sx) noexcept {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  for (int sq = 0; sq < kN; ++sq) {
    const float* row = act_rm + sq * STRIDE_PAD16;
    __m256 vm = _mm256_setzero_ps();
    int j = 0;
    for (; j + 8 <= C_DIM; j += 8) vm = _mm256_max_ps(vm, _mm256_and_ps(_mm256_load_ps(row + j), abs_mask));
    float amax = hmax256_ps(vm);
    for (; j < C_DIM; ++j) amax = std::max(amax, std::fabs(row[j]));

    if constexpr (W8A24) {
      if (amax <= 1e-12f) {
        out_sx[sq] = 0.0f;
        std::memset(out_b2 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
        std::memset(out_b1 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
        std::memset(out_b0 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
        continue;
      }
      constexpr float kMaxQ = 8355711.0f;
      constexpr int32_t kOff = 8421504;
      out_sx[sq] = amax * (1.0f / kMaxQ);
      const float inv = kMaxQ / amax;
      const __m256 vinv = _mm256_set1_ps(inv);
      const __m256 vhi  = _mm256_set1_ps(kMaxQ);
      const __m256 vlo  = _mm256_set1_ps(-kMaxQ);
      const __m256i voff = _mm256_set1_epi32(kOff);
      uint8_t* pb2 = reinterpret_cast<uint8_t*>(out_b2 + sq * K4_DIM);
      uint8_t* pb1 = reinterpret_cast<uint8_t*>(out_b1 + sq * K4_DIM);
      uint8_t* pb0 = reinterpret_cast<uint8_t*>(out_b0 + sq * K4_DIM);
      int k = 0;
      for (; k + 8 <= C_DIM; k += 8) {
        const __m256 vf = _mm256_max_ps(vlo, _mm256_min_ps(vhi, _mm256_mul_ps(_mm256_load_ps(row + k), vinv)));
        const __m256i vi = _mm256_add_epi32(_mm256_cvtps_epi32(vf), voff);
        alignas(32) int32_t tmp[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), vi);
        for (int t = 0; t < 8; ++t) {
          const int32_t u = tmp[t];
          pb2[k + t] = uint8_t(u >> 16);
          pb1[k + t] = uint8_t((u >> 8) & 0xFF);
          pb0[k + t] = uint8_t(u & 0xFF);
        }
      }
      for (; k < C_DIM; ++k) {
        const int32_t u = int32_t(std::lrintf(std::clamp(row[k] * inv, -kMaxQ, kMaxQ))) + kOff;
        pb2[k] = uint8_t(u >> 16);
        pb1[k] = uint8_t((u >> 8) & 0xFF);
        pb0[k] = uint8_t(u & 0xFF);
      }
      for (int t = C_DIM; t < K4_DIM * 4; ++t) { pb2[t] = 128; pb1[t] = 128; pb0[t] = 128; }
    } else {
      (void)out_b1;
      (void)out_b0;
      if (amax <= 1e-12f) {
        out_sx[sq] = 0.0f;
        std::memset(out_b2 + sq * K4_DIM, 0x80, size_t(K4_DIM) * 4u);
        continue;
      }
      out_sx[sq] = amax * (1.0f / 127.0f);
      const float inv = 127.0f / amax;
      const __m256 vinv = _mm256_set1_ps(inv);
      const __m256 v127 = _mm256_set1_ps(127.0f);
      const __m256 vn127 = _mm256_set1_ps(-127.0f);
      const __m256i voff = _mm256_set1_epi32(128);
      uint8_t* p = reinterpret_cast<uint8_t*>(out_b2 + sq * K4_DIM);
      int k = 0;
      for (; k + 8 <= C_DIM; k += 8) {
        __m256 vf = _mm256_max_ps(vn127, _mm256_min_ps(v127, _mm256_mul_ps(_mm256_load_ps(row + k), vinv)));
        __m256i vi = _mm256_add_epi32(_mm256_cvtps_epi32(vf), voff);
        alignas(32) int32_t tmp[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), vi);
        for (int t = 0; t < 8; ++t) p[k + t] = uint8_t(tmp[t]);
      }
      for (; k < C_DIM; ++k) {
        p[k] = uint8_t(int(std::lrintf(std::clamp(row[k] * inv, -127.0f, 127.0f))) + 128);
      }
      for (int t = C_DIM; t < K4_DIM * 4; ++t) p[t] = 128;
    }
  }
}

// =============================================================================
// Small-Grid S^2 Attention (N <= 16: TTT fine, Macro 3x3, Macro 4x4)
//   Channel-major [3*H, 16] -> 2 clean AVX2 vectors per query, ZERO gather!
// =============================================================================
template <int N_SMALL, int K_HALVES>
static inline void s2_attn_small(const float* __restrict__ S_in,
                                 const float* __restrict__ Q_mat,
                                 const float* __restrict__ V_mat,
                                 const float* __restrict__ Erel_small,
                                 const float* __restrict__ c_om,
                                 const float* __restrict__ gam,
                                 float* __restrict__ S_out) noexcept {
  for (int h = 0; h < kH; ++h) {
    const float* sx = S_in + (h * 3 + 0) * 16;
    const float* sy = S_in + (h * 3 + 1) * 16;
    const float* sz = S_in + (h * 3 + 2) * 16;
    const float* qm = Q_mat + h * 9;
    const float* vm = V_mat + h * 9;
    const float* er = Erel_small + h * N_SMALL * 16;

    const __m256 sx0 = _mm256_load_ps(sx + 0), sx1 = _mm256_load_ps(sx + 8);
    const __m256 sy0 = _mm256_load_ps(sy + 0), sy1 = _mm256_load_ps(sy + 8);
    const __m256 sz0 = _mm256_load_ps(sz + 0), sz1 = _mm256_load_ps(sz + 8);

    const __m256 vx0 = _mm256_fmadd_ps(_mm256_set1_ps(vm[0]), sx0, _mm256_fmadd_ps(_mm256_set1_ps(vm[1]), sy0, _mm256_mul_ps(_mm256_set1_ps(vm[2]), sz0)));
    const __m256 vy0 = _mm256_fmadd_ps(_mm256_set1_ps(vm[3]), sx0, _mm256_fmadd_ps(_mm256_set1_ps(vm[4]), sy0, _mm256_mul_ps(_mm256_set1_ps(vm[5]), sz0)));
    const __m256 vz0 = _mm256_fmadd_ps(_mm256_set1_ps(vm[6]), sx0, _mm256_fmadd_ps(_mm256_set1_ps(vm[7]), sy0, _mm256_mul_ps(_mm256_set1_ps(vm[8]), sz0)));

    const __m256 vx1 = _mm256_fmadd_ps(_mm256_set1_ps(vm[0]), sx1, _mm256_fmadd_ps(_mm256_set1_ps(vm[1]), sy1, _mm256_mul_ps(_mm256_set1_ps(vm[2]), sz1)));
    const __m256 vy1 = _mm256_fmadd_ps(_mm256_set1_ps(vm[3]), sx1, _mm256_fmadd_ps(_mm256_set1_ps(vm[4]), sy1, _mm256_mul_ps(_mm256_set1_ps(vm[5]), sz1)));
    const __m256 vz1 = _mm256_fmadd_ps(_mm256_set1_ps(vm[6]), sx1, _mm256_fmadd_ps(_mm256_set1_ps(vm[7]), sy1, _mm256_mul_ps(_mm256_set1_ps(vm[8]), sz1)));

    alignas(32) float bx[16]{}, by[16]{}, bz[16]{};
    for (int i = 0; i < N_SMALL; ++i) {
      const float s0 = sx[i], s1 = sy[i], s2 = sz[i];
      const __m256 q0 = _mm256_set1_ps(qm[0] * s0 + qm[1] * s1 + qm[2] * s2);
      const __m256 q1 = _mm256_set1_ps(qm[3] * s0 + qm[4] * s1 + qm[5] * s2);
      const __m256 q2 = _mm256_set1_ps(qm[6] * s0 + qm[7] * s1 + qm[8] * s2);
      const float* eri = er + i * 16;
      const __m256 sc0 = _mm256_add_ps(_mm256_fmadd_ps(q2, sz0, _mm256_fmadd_ps(q1, sy0, _mm256_mul_ps(q0, sx0))), _mm256_load_ps(eri + 0));
      const __m256 sc1 = _mm256_add_ps(_mm256_fmadd_ps(q2, sz1, _mm256_fmadd_ps(q1, sy1, _mm256_mul_ps(q0, sx1))), _mm256_load_ps(eri + 8));
      const __m256 vmx = _mm256_set1_ps(hmax256_ps(_mm256_max_ps(sc0, sc1)));
      const __m256 w0  = fast_exp256_ps(_mm256_sub_ps(sc0, vmx));
      const __m256 w1  = fast_exp256_ps(_mm256_sub_ps(sc1, vmx));
      auto add4 = [](__m256 v, __m256d& acc) noexcept {
        acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
        acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
      };
      auto fma4 = [](__m256 w, __m256 v, __m256d& acc) noexcept {
        acc = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(w)), _mm256_cvtps_pd(_mm256_castps256_ps128(v)), acc);
        acc = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(w, 1)), _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)), acc);
      };
      __m256d dz = _mm256_setzero_pd(), dbx = _mm256_setzero_pd(), dby = _mm256_setzero_pd(), dbz = _mm256_setzero_pd();
      add4(w0, dz); add4(w1, dz);
      fma4(w0, vx0, dbx); fma4(w1, vx1, dbx);
      fma4(w0, vy0, dby); fma4(w1, vy1, dby);
      fma4(w0, vz0, dbz); fma4(w1, vz1, dbz);
      const double inv_z = 1.0 / hsum256_pd(dz);
      bx[i] = float(hsum256_pd(dbx) * inv_z);
      by[i] = float(hsum256_pd(dby) * inv_z);
      bz[i] = float(hsum256_pd(dbz) * inv_z);
    }

    float* ox = S_out + (h * 3 + 0) * 16;
    float* oy = S_out + (h * 3 + 1) * 16;
    float* oz = S_out + (h * 3 + 2) * 16;
    __m256 o0, o1, o2;
    s2_llg_avx2<K_HALVES>(sx0, sy0, sz0, _mm256_load_ps(bx), _mm256_load_ps(by), _mm256_load_ps(bz),
                          c_om[h], gam[h], o0, o1, o2);
    _mm256_store_ps(ox, o0); _mm256_store_ps(oy, o1); _mm256_store_ps(oz, o2);
    s2_llg_avx2<K_HALVES>(sx1, sy1, sz1, _mm256_load_ps(bx + 8), _mm256_load_ps(by + 8), _mm256_load_ps(bz + 8),
                          c_om[h], gam[h], o0, o1, o2);
    _mm256_store_ps(ox + 8, o0); _mm256_store_ps(oy + 8, o1); _mm256_store_ps(oz + 8, o2);
    for (int j = N_SMALL; j < 16; ++j) { ox[j] = 0.0f; oy[j] = 0.0f; oz[j] = 0.0f; }
  }
}
""")

    # -------------------------------------------------------------------------
    # Emit Geometry-Specialized Fine S^2 Attention Kernel!
    # -------------------------------------------------------------------------
    if N <= 16:
        out.append("""
static inline void s2_attn_fine(const float* __restrict__ S_in,
                                const float* __restrict__ Q_mat,
                                const float* __restrict__ V_mat,
                                const float* __restrict__ Erel_small,
                                const float* __restrict__ /*Prel_c8*/,
                                const float* __restrict__ c_om,
                                const float* __restrict__ gam,
                                float* __restrict__ S_out) noexcept {
  s2_attn_small<kN, kKHalves>(S_in, Q_mat, V_mat, Erel_small, c_om, gam, S_out);
}
""")
    elif C == 8:
        # Specialized Chess 8x8: 8 full AVX2 vectors per query, 2-query blocking, ZERO gather!
        out.append(f"""
static inline void s2_attn_fine(const float* __restrict__ S_in,
                                const float* __restrict__ Q_mat,
                                const float* __restrict__ V_mat,
                                const float* __restrict__ Prel,
                                const float* __restrict__ /*Prel_c8*/,
                                const float* __restrict__ c_om,
                                const float* __restrict__ gam,
                                float* __restrict__ S_out) noexcept {{
  constexpr int kDR = 2 * kR - 1;
  constexpr int kDC = 2 * kC - 1;
  for (int h = 0; h < kH; ++h) {{
    const float* sx = S_in + (h * 3 + 0) * kNPad;
    const float* sy = S_in + (h * 3 + 1) * kNPad;
    const float* sz = S_in + (h * 3 + 2) * kNPad;
    const float* qm = Q_mat + h * 9;
    const float* vm = V_mat + h * 9;
    const float* pr_h = Prel + h * kDR * kDC;

    alignas(32) float vx[kNPad], vy[kNPad], vz[kNPad];
    alignas(32) float qx[kNPad], qy[kNPad], qz[kNPad];
    const __m256 vm0 = _mm256_set1_ps(vm[0]), vm1 = _mm256_set1_ps(vm[1]), vm2 = _mm256_set1_ps(vm[2]);
    const __m256 vm3 = _mm256_set1_ps(vm[3]), vm4 = _mm256_set1_ps(vm[4]), vm5 = _mm256_set1_ps(vm[5]);
    const __m256 vm6 = _mm256_set1_ps(vm[6]), vm7 = _mm256_set1_ps(vm[7]), vm8 = _mm256_set1_ps(vm[8]);
    const __m256 qm0 = _mm256_set1_ps(qm[0]), qm1 = _mm256_set1_ps(qm[1]), qm2 = _mm256_set1_ps(qm[2]);
    const __m256 qm3 = _mm256_set1_ps(qm[3]), qm4 = _mm256_set1_ps(qm[4]), qm5 = _mm256_set1_ps(qm[5]);
    const __m256 qm6 = _mm256_set1_ps(qm[6]), qm7 = _mm256_set1_ps(qm[7]), qm8 = _mm256_set1_ps(qm[8]);
    // unroll
    for (int rj = 0; rj < kR; ++rj) {{
      const __m256 s0 = _mm256_load_ps(sx + rj * 8);
      const __m256 s1 = _mm256_load_ps(sy + rj * 8);
      const __m256 s2 = _mm256_load_ps(sz + rj * 8);
      _mm256_store_ps(vx + rj * 8, _mm256_fmadd_ps(vm0, s0, _mm256_fmadd_ps(vm1, s1, _mm256_mul_ps(vm2, s2))));
      _mm256_store_ps(vy + rj * 8, _mm256_fmadd_ps(vm3, s0, _mm256_fmadd_ps(vm4, s1, _mm256_mul_ps(vm5, s2))));
      _mm256_store_ps(vz + rj * 8, _mm256_fmadd_ps(vm6, s0, _mm256_fmadd_ps(vm7, s1, _mm256_mul_ps(vm8, s2))));
      _mm256_store_ps(qx + rj * 8, _mm256_fmadd_ps(qm0, s0, _mm256_fmadd_ps(qm1, s1, _mm256_mul_ps(qm2, s2))));
      _mm256_store_ps(qy + rj * 8, _mm256_fmadd_ps(qm3, s0, _mm256_fmadd_ps(qm4, s1, _mm256_mul_ps(qm5, s2))));
      _mm256_store_ps(qz + rj * 8, _mm256_fmadd_ps(qm6, s0, _mm256_fmadd_ps(qm7, s1, _mm256_mul_ps(qm8, s2))));
    }}

    alignas(32) float bx[kNPad], by[kNPad], bz[kNPad];
    for (int ri = 0; ri < kR; ++ri) {{
      for (int ci = 0; ci < 8; ci += 2) {{
        const int i0 = ri * 8 + ci;
        const int i1 = i0 + 1;
        const __m256 q0x = _mm256_set1_ps(qx[i0]), q0y = _mm256_set1_ps(qy[i0]), q0z = _mm256_set1_ps(qz[i0]);
        const __m256 q1x = _mm256_set1_ps(qx[i1]), q1y = _mm256_set1_ps(qy[i1]), q1z = _mm256_set1_ps(qz[i1]);
        __m256 sc0[kR], sc1[kR];
        __m256 m0 = _mm256_set1_ps(-1e30f), m1 = _mm256_set1_ps(-1e30f);
        const int off0 = 7 - ci;
        const int off1 = 6 - ci;
        // unroll
        for (int rj = 0; rj < kR; ++rj) {{
          const __m256 s0 = _mm256_load_ps(sx + rj * 8);
          const __m256 s1 = _mm256_load_ps(sy + rj * 8);
          const __m256 s2 = _mm256_load_ps(sz + rj * 8);
          const float* pr_row = pr_h + (ri - rj + kR - 1) * kDC;
          sc0[rj] = _mm256_add_ps(_mm256_fmadd_ps(q0z, s2, _mm256_fmadd_ps(q0y, s1, _mm256_mul_ps(q0x, s0))), _mm256_loadu_ps(pr_row + off0));
          sc1[rj] = _mm256_add_ps(_mm256_fmadd_ps(q1z, s2, _mm256_fmadd_ps(q1y, s1, _mm256_mul_ps(q1x, s0))), _mm256_loadu_ps(pr_row + off1));
          m0 = _mm256_max_ps(m0, sc0[rj]);
          m1 = _mm256_max_ps(m1, sc1[rj]);
        }}
        const __m256 mx0 = _mm256_set1_ps(hmax256_ps(m0));
        const __m256 mx1 = _mm256_set1_ps(hmax256_ps(m1));
        __m256 z0 = _mm256_setzero_ps(), bx0 = _mm256_setzero_ps(), by0 = _mm256_setzero_ps(), bz0 = _mm256_setzero_ps();
        __m256 z1 = _mm256_setzero_ps(), bx1 = _mm256_setzero_ps(), by1 = _mm256_setzero_ps(), bz1 = _mm256_setzero_ps();
        // unroll
        for (int rj = 0; rj < kR; ++rj) {{
          const __m256 w0 = fast_exp256_ps(_mm256_sub_ps(sc0[rj], mx0));
          const __m256 w1 = fast_exp256_ps(_mm256_sub_ps(sc1[rj], mx1));
          const __m256 v0 = _mm256_load_ps(vx + rj * 8);
          const __m256 v1 = _mm256_load_ps(vy + rj * 8);
          const __m256 v2 = _mm256_load_ps(vz + rj * 8);
          z0 = _mm256_add_ps(z0, w0); bx0 = _mm256_fmadd_ps(w0, v0, bx0); by0 = _mm256_fmadd_ps(w0, v1, by0); bz0 = _mm256_fmadd_ps(w0, v2, bz0);
          z1 = _mm256_add_ps(z1, w1); bx1 = _mm256_fmadd_ps(w1, v0, bx1); by1 = _mm256_fmadd_ps(w1, v1, by1); bz1 = _mm256_fmadd_ps(w1, v2, bz1);
        }}
        const float iz0 = 1.0f / hsum256_ps(z0);
        const float iz1 = 1.0f / hsum256_ps(z1);
        bx[i0] = hsum256_ps(bx0) * iz0; by[i0] = hsum256_ps(by0) * iz0; bz[i0] = hsum256_ps(bz0) * iz0;
        bx[i1] = hsum256_ps(bx1) * iz1; by[i1] = hsum256_ps(by1) * iz1; bz[i1] = hsum256_ps(bz1) * iz1;
      }}
    }}

    float* ox = S_out + (h * 3 + 0) * kNPad;
    float* oy = S_out + (h * 3 + 1) * kNPad;
    float* oz = S_out + (h * 3 + 2) * kNPad;
    // unroll
    for (int rj = 0; rj < kR; ++rj) {{
      __m256 o0, o1, o2;
      s2_llg_avx2<kKHalves>(_mm256_load_ps(sx + rj * 8), _mm256_load_ps(sy + rj * 8), _mm256_load_ps(sz + rj * 8),
                            _mm256_load_ps(bx + rj * 8), _mm256_load_ps(by + rj * 8), _mm256_load_ps(bz + rj * 8),
                            c_om[h], gam[h], o0, o1, o2);
      _mm256_store_ps(ox + rj * 8, o0); _mm256_store_ps(oy + rj * 8, o1); _mm256_store_ps(oz + rj * 8, o2);
    }}
  }}
}}
""")
    elif C == 9 and R == 9:
        # Specialized Hex9 / Go9 9x9: 9 row vectors (cj=0..7) + 1 col8 vector (rj=0..7,cj=8) + 1 scalar (8,8), ZERO gather!
        out.append(f"""
static inline void s2_attn_fine(const float* __restrict__ S_in,
                                const float* __restrict__ Q_mat,
                                const float* __restrict__ V_mat,
                                const float* __restrict__ Prel,
                                const float* __restrict__ Prel_c8,
                                const float* __restrict__ c_om,
                                const float* __restrict__ gam,
                                float* __restrict__ S_out) noexcept {{
  constexpr int kDR = 2 * kR - 1;
  constexpr int kDC = 2 * kC - 1;
  for (int h = 0; h < kH; ++h) {{
    const float* sx = S_in + (h * 3 + 0) * kNPad;
    const float* sy = S_in + (h * 3 + 1) * kNPad;
    const float* sz = S_in + (h * 3 + 2) * kNPad;
    const float* qm = Q_mat + h * 9;
    const float* vm = V_mat + h * 9;
    const float* pr_h = Prel + h * kDR * kDC;
    const float* pc8_h = Prel_c8 + h * kC * kDR;

    alignas(32) float vx[kNPad], vy[kNPad], vz[kNPad];
    alignas(32) float qx[kNPad], qy[kNPad], qz[kNPad];
    const __m256 vm0 = _mm256_set1_ps(vm[0]), vm1 = _mm256_set1_ps(vm[1]), vm2 = _mm256_set1_ps(vm[2]);
    const __m256 vm3 = _mm256_set1_ps(vm[3]), vm4 = _mm256_set1_ps(vm[4]), vm5 = _mm256_set1_ps(vm[5]);
    const __m256 vm6 = _mm256_set1_ps(vm[6]), vm7 = _mm256_set1_ps(vm[7]), vm8 = _mm256_set1_ps(vm[8]);
    const __m256 qm0 = _mm256_set1_ps(qm[0]), qm1 = _mm256_set1_ps(qm[1]), qm2 = _mm256_set1_ps(qm[2]);
    const __m256 qm3 = _mm256_set1_ps(qm[3]), qm4 = _mm256_set1_ps(qm[4]), qm5 = _mm256_set1_ps(qm[5]);
    const __m256 qm6 = _mm256_set1_ps(qm[6]), qm7 = _mm256_set1_ps(qm[7]), qm8 = _mm256_set1_ps(qm[8]);
    for (int sq = 0; sq < kNPad; sq += 8) {{
      const __m256 s0 = _mm256_load_ps(sx + sq);
      const __m256 s1 = _mm256_load_ps(sy + sq);
      const __m256 s2 = _mm256_load_ps(sz + sq);
      _mm256_store_ps(vx + sq, _mm256_fmadd_ps(vm0, s0, _mm256_fmadd_ps(vm1, s1, _mm256_mul_ps(vm2, s2))));
      _mm256_store_ps(vy + sq, _mm256_fmadd_ps(vm3, s0, _mm256_fmadd_ps(vm4, s1, _mm256_mul_ps(vm5, s2))));
      _mm256_store_ps(vz + sq, _mm256_fmadd_ps(vm6, s0, _mm256_fmadd_ps(vm7, s1, _mm256_mul_ps(vm8, s2))));
      _mm256_store_ps(qx + sq, _mm256_fmadd_ps(qm0, s0, _mm256_fmadd_ps(qm1, s1, _mm256_mul_ps(qm2, s2))));
      _mm256_store_ps(qy + sq, _mm256_fmadd_ps(qm3, s0, _mm256_fmadd_ps(qm4, s1, _mm256_mul_ps(qm5, s2))));
      _mm256_store_ps(qz + sq, _mm256_fmadd_ps(qm6, s0, _mm256_fmadd_ps(qm7, s1, _mm256_mul_ps(qm8, s2))));
    }}

    // Pack column 8 (rj=0..7) into contiguous 8-float vectors + scalar (8,8)
    alignas(32) float sx_c8[8], sy_c8[8], sz_c8[8], vx_c8[8], vy_c8[8], vz_c8[8];
    // unroll
    for (int rj = 0; rj < 8; ++rj) {{
      const int idx = rj * 9 + 8;
      sx_c8[rj] = sx[idx]; sy_c8[rj] = sy[idx]; sz_c8[rj] = sz[idx];
      vx_c8[rj] = vx[idx]; vy_c8[rj] = vy[idx]; vz_c8[rj] = vz[idx];
    }}
    const __m256 vsx_c8 = _mm256_load_ps(sx_c8), vsy_c8 = _mm256_load_ps(sy_c8), vsz_c8 = _mm256_load_ps(sz_c8);
    const __m256 vvx_c8 = _mm256_load_ps(vx_c8), vvy_c8 = _mm256_load_ps(vy_c8), vvz_c8 = _mm256_load_ps(vz_c8);
    const float sx88 = sx[80], sy88 = sy[80], sz88 = sz[80];
    const float vx88 = vx[80], vy88 = vy[80], vz88 = vz[80];

    alignas(32) float bx[kNPad]{{}}, by[kNPad]{{}}, bz[kNPad]{{}};
    for (int ri = 0; ri < kR; ++ri) {{
      const int c8_off = (kR - 1) - ri;
      for (int ci = 0; ci < 9; ++ci) {{
        const int i = ri * 9 + ci;
        const float q0s = qx[i], q1s = qy[i], q2s = qz[i];
        const __m256 q0 = _mm256_set1_ps(q0s), q1 = _mm256_set1_ps(q1s), q2 = _mm256_set1_ps(q2s);
        const int off_c = 8 - ci;
        __m256 sc_row[9];
        __m256 mv = _mm256_set1_ps(-1e30f);
        // unroll
        for (int rj = 0; rj < 9; ++rj) {{
          const float* pr_row = pr_h + (ri - rj + kR - 1) * kDC + off_c;
          sc_row[rj] = _mm256_add_ps(_mm256_fmadd_ps(q2, _mm256_loadu_ps(sz + rj * 9),
                       _mm256_fmadd_ps(q1, _mm256_loadu_ps(sy + rj * 9),
                       _mm256_mul_ps(q0, _mm256_loadu_ps(sx + rj * 9)))), _mm256_loadu_ps(pr_row));
          mv = _mm256_max_ps(mv, sc_row[rj]);
        }}
        const float* pc8_row = pc8_h + ci * kDR + c8_off;
        const __m256 sc_c8 = _mm256_add_ps(_mm256_fmadd_ps(q2, vsz_c8, _mm256_fmadd_ps(q1, vsy_c8, _mm256_mul_ps(q0, vsx_c8))), _mm256_loadu_ps(pc8_row));
        mv = _mm256_max_ps(mv, sc_c8);
        const float sc_88 = std::fmaf(q2s, sz88, std::fmaf(q1s, sy88, q0s * sx88)) + pc8_row[8];
        const float mx_s = std::max(hmax256_ps(mv), sc_88);
        const __m256 vmx = _mm256_set1_ps(mx_s);

        auto add4 = [](__m256 v, __m256d& acc) noexcept {{
          acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
          acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
        }};
        auto fma4 = [](__m256 w, __m256 v, __m256d& acc) noexcept {{
          acc = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(w)), _mm256_cvtps_pd(_mm256_castps256_ps128(v)), acc);
          acc = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(w, 1)), _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)), acc);
        }};
        __m256d dz = _mm256_setzero_pd(), dbx = _mm256_setzero_pd(), dby = _mm256_setzero_pd(), dbz = _mm256_setzero_pd();
        // unroll
        for (int rj = 0; rj < 9; ++rj) {{
          const __m256 w = fast_exp256_ps(_mm256_sub_ps(sc_row[rj], vmx));
          add4(w, dz);
          fma4(w, _mm256_loadu_ps(vx + rj * 9), dbx);
          fma4(w, _mm256_loadu_ps(vy + rj * 9), dby);
          fma4(w, _mm256_loadu_ps(vz + rj * 9), dbz);
        }}
        const __m256 wc8 = fast_exp256_ps(_mm256_sub_ps(sc_c8, vmx));
        add4(wc8, dz);
        fma4(wc8, vvx_c8, dbx);
        fma4(wc8, vvy_c8, dby);
        fma4(wc8, vvz_c8, dbz);

        const double w88 = std::exp(double(sc_88 - mx_s));
        const double inv_z = 1.0 / (hsum256_pd(dz) + w88);
        bx[i] = float((hsum256_pd(dbx) + w88 * double(vx88)) * inv_z);
        by[i] = float((hsum256_pd(dby) + w88 * double(vy88)) * inv_z);
        bz[i] = float((hsum256_pd(dbz) + w88 * double(vz88)) * inv_z);
      }}
    }}

    float* ox = S_out + (h * 3 + 0) * kNPad;
    float* oy = S_out + (h * 3 + 1) * kNPad;
    float* oz = S_out + (h * 3 + 2) * kNPad;
    for (int sq = 0; sq < kNPad; sq += 8) {{
      __m256 o0, o1, o2;
      s2_llg_avx2<kKHalves>(_mm256_load_ps(sx + sq), _mm256_load_ps(sy + sq), _mm256_load_ps(sz + sq),
                            _mm256_load_ps(bx + sq), _mm256_load_ps(by + sq), _mm256_load_ps(bz + sq),
                            c_om[h], gam[h], o0, o1, o2);
      _mm256_store_ps(ox + sq, o0); _mm256_store_ps(oy + sq, o1); _mm256_store_ps(oz + sq, o2);
    }}
    for (int sq = kN; sq < kNPad; ++sq) {{ ox[sq] = 0.0f; oy[sq] = 0.0f; oz[sq] = 0.0f; }}
  }}
}}
""")
    elif C == 11 and R == 11:
        # Specialized Hex 11x11 (N=121, N_pad=128): 11 row vecs (cj=0..7) + 3 col vecs (rj=0..7, cj=8..10)
        # + 1 packed 8-wide corner vec + 1 scalar (10,10) = 15 AVX2 vectors + 1 scalar, ZERO gather, FP64 softmax!
        out.append(f"""
static inline void s2_attn_fine(const float* __restrict__ S_in,
                                const float* __restrict__ Q_mat,
                                const float* __restrict__ V_mat,
                                const float* __restrict__ Prel,
                                const float* __restrict__ Prel_tail,
                                const float* __restrict__ c_om,
                                const float* __restrict__ gam,
                                float* __restrict__ S_out) noexcept {{
  constexpr int kDR = 2 * kR - 1;
  constexpr int kDC = 2 * kC - 1;
  for (int h = 0; h < kH; ++h) {{
    const float* sx = S_in + (h * 3 + 0) * kNPad;
    const float* sy = S_in + (h * 3 + 1) * kNPad;
    const float* sz = S_in + (h * 3 + 2) * kNPad;
    const float* qm = Q_mat + h * 9;
    const float* vm = V_mat + h * 9;
    const float* pr_h = Prel + h * kDR * kDC;
    const float* pt_h = Prel_tail + h * 3 * kC * kDR;

    alignas(32) float vx[kNPad], vy[kNPad], vz[kNPad];
    alignas(32) float qx[kNPad], qy[kNPad], qz[kNPad];
    const __m256 vm0 = _mm256_set1_ps(vm[0]), vm1 = _mm256_set1_ps(vm[1]), vm2 = _mm256_set1_ps(vm[2]);
    const __m256 vm3 = _mm256_set1_ps(vm[3]), vm4 = _mm256_set1_ps(vm[4]), vm5 = _mm256_set1_ps(vm[5]);
    const __m256 vm6 = _mm256_set1_ps(vm[6]), vm7 = _mm256_set1_ps(vm[7]), vm8 = _mm256_set1_ps(vm[8]);
    const __m256 qm0 = _mm256_set1_ps(qm[0]), qm1 = _mm256_set1_ps(qm[1]), qm2 = _mm256_set1_ps(qm[2]);
    const __m256 qm3 = _mm256_set1_ps(qm[3]), qm4 = _mm256_set1_ps(qm[4]), qm5 = _mm256_set1_ps(qm[5]);
    const __m256 qm6 = _mm256_set1_ps(qm[6]), qm7 = _mm256_set1_ps(qm[7]), qm8 = _mm256_set1_ps(qm[8]);
    for (int sq = 0; sq < kNPad; sq += 8) {{
      const __m256 s0 = _mm256_load_ps(sx + sq);
      const __m256 s1 = _mm256_load_ps(sy + sq);
      const __m256 s2 = _mm256_load_ps(sz + sq);
      _mm256_store_ps(vx + sq, _mm256_fmadd_ps(vm0, s0, _mm256_fmadd_ps(vm1, s1, _mm256_mul_ps(vm2, s2))));
      _mm256_store_ps(vy + sq, _mm256_fmadd_ps(vm3, s0, _mm256_fmadd_ps(vm4, s1, _mm256_mul_ps(vm5, s2))));
      _mm256_store_ps(vz + sq, _mm256_fmadd_ps(vm6, s0, _mm256_fmadd_ps(vm7, s1, _mm256_mul_ps(vm8, s2))));
      _mm256_store_ps(qx + sq, _mm256_fmadd_ps(qm0, s0, _mm256_fmadd_ps(qm1, s1, _mm256_mul_ps(qm2, s2))));
      _mm256_store_ps(qy + sq, _mm256_fmadd_ps(qm3, s0, _mm256_fmadd_ps(qm4, s1, _mm256_mul_ps(qm5, s2))));
      _mm256_store_ps(qz + sq, _mm256_fmadd_ps(qm6, s0, _mm256_fmadd_ps(qm7, s1, _mm256_mul_ps(qm8, s2))));
    }}

    // Pack tail columns cj in {{8, 9, 10}} for rj=0..7 into 3 contiguous 8-float vectors
    alignas(32) float sx_c[3][8], sy_c[3][8], sz_c[3][8];
    alignas(32) float vx_c[3][8], vy_c[3][8], vz_c[3][8];
    for (int tc = 0; tc < 3; ++tc) {{
      const int col = 8 + tc;
      for (int rj = 0; rj < 8; ++rj) {{
        const int idx = rj * 11 + col;
        sx_c[tc][rj] = sx[idx]; sy_c[tc][rj] = sy[idx]; sz_c[tc][rj] = sz[idx];
        vx_c[tc][rj] = vx[idx]; vy_c[tc][rj] = vy[idx]; vz_c[tc][rj] = vz[idx];
      }}
    }}
    const __m256 vsx_c0 = _mm256_load_ps(sx_c[0]), vsy_c0 = _mm256_load_ps(sy_c[0]), vsz_c0 = _mm256_load_ps(sz_c[0]);
    const __m256 vsx_c1 = _mm256_load_ps(sx_c[1]), vsy_c1 = _mm256_load_ps(sy_c[1]), vsz_c1 = _mm256_load_ps(sz_c[1]);
    const __m256 vsx_c2 = _mm256_load_ps(sx_c[2]), vsy_c2 = _mm256_load_ps(sy_c[2]), vsz_c2 = _mm256_load_ps(sz_c[2]);
    const __m256 vvx_c0 = _mm256_load_ps(vx_c[0]), vvy_c0 = _mm256_load_ps(vy_c[0]), vvz_c0 = _mm256_load_ps(vz_c[0]);
    const __m256 vvx_c1 = _mm256_load_ps(vx_c[1]), vvy_c1 = _mm256_load_ps(vy_c[1]), vvz_c1 = _mm256_load_ps(vz_c[1]);
    const __m256 vvx_c2 = _mm256_load_ps(vx_c[2]), vvy_c2 = _mm256_load_ps(vy_c[2]), vvz_c2 = _mm256_load_ps(vz_c[2]);

    // Pack 8 of the 9 bottom-right corner squares (rj in 8..10, cj in 8..10) + scalar (10,10)=120
    static constexpr int kT8Idx[8] = {{96, 107, 118, 97, 108, 119, 98, 109}};
    alignas(32) float sx_t8[8], sy_t8[8], sz_t8[8], vx_t8[8], vy_t8[8], vz_t8[8];
    for (int t = 0; t < 8; ++t) {{
      const int idx = kT8Idx[t];
      sx_t8[t] = sx[idx]; sy_t8[t] = sy[idx]; sz_t8[t] = sz[idx];
      vx_t8[t] = vx[idx]; vy_t8[t] = vy[idx]; vz_t8[t] = vz[idx];
    }}
    const __m256 vsx_t8 = _mm256_load_ps(sx_t8), vsy_t8 = _mm256_load_ps(sy_t8), vsz_t8 = _mm256_load_ps(sz_t8);
    const __m256 vvx_t8 = _mm256_load_ps(vx_t8), vvy_t8 = _mm256_load_ps(vy_t8), vvz_t8 = _mm256_load_ps(vz_t8);
    const float sx_last = sx[120], sy_last = sy[120], sz_last = sz[120];
    const float vx_last = vx[120], vy_last = vy[120], vz_last = vz[120];

    alignas(32) float bx[kNPad]{{}}, by[kNPad]{{}}, bz[kNPad]{{}};
    for (int ri = 0; ri < 11; ++ri) {{
      const int tail_off = 10 - ri;
      for (int ci = 0; ci < 11; ++ci) {{
        const int i = ri * 11 + ci;
        const float q0s = qx[i], q1s = qy[i], q2s = qz[i];
        const __m256 q0 = _mm256_set1_ps(q0s), q1 = _mm256_set1_ps(q1s), q2 = _mm256_set1_ps(q2s);
        const int off_c = 10 - ci;
        __m256 sc_row[11];
        __m256 mv = _mm256_set1_ps(-1e30f);
        for (int rj = 0; rj < 11; ++rj) {{
          const float* pr_row = pr_h + (ri - rj + 10) * kDC + off_c;
          sc_row[rj] = _mm256_add_ps(_mm256_fmadd_ps(q2, _mm256_loadu_ps(sz + rj * 11),
                       _mm256_fmadd_ps(q1, _mm256_loadu_ps(sy + rj * 11),
                       _mm256_mul_ps(q0, _mm256_loadu_ps(sx + rj * 11)))), _mm256_loadu_ps(pr_row));
          mv = _mm256_max_ps(mv, sc_row[rj]);
        }}
        const float* pt0 = pt_h + (0 * 11 + ci) * kDR + tail_off;
        const float* pt1 = pt_h + (1 * 11 + ci) * kDR + tail_off;
        const float* pt2 = pt_h + (2 * 11 + ci) * kDR + tail_off;
        const __m256 sc_c0 = _mm256_add_ps(_mm256_fmadd_ps(q2, vsz_c0, _mm256_fmadd_ps(q1, vsy_c0, _mm256_mul_ps(q0, vsx_c0))), _mm256_loadu_ps(pt0));
        const __m256 sc_c1 = _mm256_add_ps(_mm256_fmadd_ps(q2, vsz_c1, _mm256_fmadd_ps(q1, vsy_c1, _mm256_mul_ps(q0, vsx_c1))), _mm256_loadu_ps(pt1));
        const __m256 sc_c2 = _mm256_add_ps(_mm256_fmadd_ps(q2, vsz_c2, _mm256_fmadd_ps(q1, vsy_c2, _mm256_mul_ps(q0, vsx_c2))), _mm256_loadu_ps(pt2));
        alignas(32) const float rel_t8[8] = {{pt0[8], pt0[9], pt0[10], pt1[8], pt1[9], pt1[10], pt2[8], pt2[9]}};
        const __m256 sc_t8 = _mm256_add_ps(_mm256_fmadd_ps(q2, vsz_t8, _mm256_fmadd_ps(q1, vsy_t8, _mm256_mul_ps(q0, vsx_t8))), _mm256_load_ps(rel_t8));
        mv = _mm256_max_ps(mv, _mm256_max_ps(_mm256_max_ps(sc_c0, sc_c1), _mm256_max_ps(sc_c2, sc_t8)));
        const float sc_last = std::fmaf(q2s, sz_last, std::fmaf(q1s, sy_last, q0s * sx_last)) + pt2[10];
        const float mx_s = std::max(hmax256_ps(mv), sc_last);
        const __m256 vmx = _mm256_set1_ps(mx_s);

        auto add4 = [](__m256 v, __m256d& acc) noexcept {{
          acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
          acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
        }};
        auto fma4 = [](__m256 w, __m256 v, __m256d& acc) noexcept {{
          acc = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(w)), _mm256_cvtps_pd(_mm256_castps256_ps128(v)), acc);
          acc = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(w, 1)), _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)), acc);
        }};
        __m256d dz = _mm256_setzero_pd(), dbx = _mm256_setzero_pd(), dby = _mm256_setzero_pd(), dbz = _mm256_setzero_pd();
        for (int rj = 0; rj < 11; ++rj) {{
          const __m256 w = fast_exp256_ps(_mm256_sub_ps(sc_row[rj], vmx));
          add4(w, dz);
          fma4(w, _mm256_loadu_ps(vx + rj * 11), dbx);
          fma4(w, _mm256_loadu_ps(vy + rj * 11), dby);
          fma4(w, _mm256_loadu_ps(vz + rj * 11), dbz);
        }}
        const __m256 wc0 = fast_exp256_ps(_mm256_sub_ps(sc_c0, vmx));
        add4(wc0, dz); fma4(wc0, vvx_c0, dbx); fma4(wc0, vvy_c0, dby); fma4(wc0, vvz_c0, dbz);
        const __m256 wc1 = fast_exp256_ps(_mm256_sub_ps(sc_c1, vmx));
        add4(wc1, dz); fma4(wc1, vvx_c1, dbx); fma4(wc1, vvy_c1, dby); fma4(wc1, vvz_c1, dbz);
        const __m256 wc2 = fast_exp256_ps(_mm256_sub_ps(sc_c2, vmx));
        add4(wc2, dz); fma4(wc2, vvx_c2, dbx); fma4(wc2, vvy_c2, dby); fma4(wc2, vvz_c2, dbz);
        const __m256 wt8 = fast_exp256_ps(_mm256_sub_ps(sc_t8, vmx));
        add4(wt8, dz); fma4(wt8, vvx_t8, dbx); fma4(wt8, vvy_t8, dby); fma4(wt8, vvz_t8, dbz);

        const double w_last = std::exp(double(sc_last - mx_s));
        const double inv_z = 1.0 / (hsum256_pd(dz) + w_last);
        bx[i] = float((hsum256_pd(dbx) + w_last * double(vx_last)) * inv_z);
        by[i] = float((hsum256_pd(dby) + w_last * double(vy_last)) * inv_z);
        bz[i] = float((hsum256_pd(dbz) + w_last * double(vz_last)) * inv_z);
      }}
    }}

    float* ox = S_out + (h * 3 + 0) * kNPad;
    float* oy = S_out + (h * 3 + 1) * kNPad;
    float* oz = S_out + (h * 3 + 2) * kNPad;
    for (int sq = 0; sq < kNPad; sq += 8) {{
      __m256 o0, o1, o2;
      s2_llg_avx2<kKHalves>(_mm256_load_ps(sx + sq), _mm256_load_ps(sy + sq), _mm256_load_ps(sz + sq),
                            _mm256_load_ps(bx + sq), _mm256_load_ps(by + sq), _mm256_load_ps(bz + sq),
                            c_om[h], gam[h], o0, o1, o2);
      _mm256_store_ps(ox + sq, o0); _mm256_store_ps(oy + sq, o1); _mm256_store_ps(oz + sq, o2);
    }}
    for (int sq = kN; sq < kNPad; ++sq) {{ ox[sq] = 0.0f; oy[sq] = 0.0f; oz[sq] = 0.0f; }}
  }}
}}
""")
    else:
        # Generic Toeplitz fallback for ANY arbitrary (R, C) with N > 16!
        out.append(f"""
static inline void s2_attn_fine(const float* __restrict__ S_in,
                                const float* __restrict__ Q_mat,
                                const float* __restrict__ V_mat,
                                const float* __restrict__ Prel,
                                const float* __restrict__ /*Prel_c8*/,
                                const float* __restrict__ c_om,
                                const float* __restrict__ gam,
                                float* __restrict__ S_out) noexcept {{
  constexpr int kDR = 2 * kR - 1;
  constexpr int kDC = 2 * kC - 1;
  for (int h = 0; h < kH; ++h) {{
    const float* sx = S_in + (h * 3 + 0) * kNPad;
    const float* sy = S_in + (h * 3 + 1) * kNPad;
    const float* sz = S_in + (h * 3 + 2) * kNPad;
    const float* qm = Q_mat + h * 9;
    const float* vm = V_mat + h * 9;
    const float* pr_h = Prel + h * kDR * kDC;
    alignas(32) float vx[kNPad], vy[kNPad], vz[kNPad];
    for (int j = 0; j < kN; ++j) {{
      vx[j] = vm[0]*sx[j] + vm[1]*sy[j] + vm[2]*sz[j];
      vy[j] = vm[3]*sx[j] + vm[4]*sy[j] + vm[5]*sz[j];
      vz[j] = vm[6]*sx[j] + vm[7]*sy[j] + vm[8]*sz[j];
    }}
    alignas(32) float bx[kNPad]{{}}, by[kNPad]{{}}, bz[kNPad]{{}};
    alignas(32) float sc[kNPad];
    for (int ri = 0; ri < kR; ++ri) {{
      for (int ci = 0; ci < kC; ++ci) {{
        const int i = ri * kC + ci;
        const float q0 = qm[0]*sx[i] + qm[1]*sy[i] + qm[2]*sz[i];
        const float q1 = qm[3]*sx[i] + qm[4]*sy[i] + qm[5]*sz[i];
        const float q2 = qm[6]*sx[i] + qm[7]*sy[i] + qm[8]*sz[i];
        float mx = -1e30f;
        for (int rj = 0; rj < kR; ++rj) {{
          const float* pr_row = pr_h + (ri - rj + kR - 1) * kDC + (kC - 1 - ci);
          for (int cj = 0; cj < kC; ++cj) {{
            const int j = rj * kC + cj;
            const float s = q0*sx[j] + q1*sy[j] + q2*sz[j] + pr_row[cj];
            sc[j] = s;
            if (s > mx) mx = s;
          }}
        }}
        float z = 0.0f, b0 = 0.0f, b1 = 0.0f, b2 = 0.0f;
        for (int j = 0; j < kN; ++j) {{
          const float w = std::exp(sc[j] - mx);
          z += w; b0 += w*vx[j]; b1 += w*vy[j]; b2 += w*vz[j];
        }}
        const float iz = 1.0f / z;
        bx[i] = b0 * iz; by[i] = b1 * iz; bz[i] = b2 * iz;
      }}
    }}
    float* ox = S_out + (h * 3 + 0) * kNPad;
    float* oy = S_out + (h * 3 + 1) * kNPad;
    float* oz = S_out + (h * 3 + 2) * kNPad;
    for (int sq = 0; sq < kNPad; sq += 8) {{
      __m256 o0, o1, o2;
      s2_llg_avx2<kKHalves>(_mm256_load_ps(sx + sq), _mm256_load_ps(sy + sq), _mm256_load_ps(sz + sq),
                            _mm256_load_ps(bx + sq), _mm256_load_ps(by + sq), _mm256_load_ps(bz + sq),
                            c_om[h], gam[h], o0, o1, o2);
      _mm256_store_ps(ox + sq, o0); _mm256_store_ps(oy + sq, o1); _mm256_store_ps(oz + sq, o2);
    }}
    for (int sq = kN; sq < kNPad; ++sq) {{ ox[sq] = 0.0f; oy[sq] = 0.0f; oz[sq] = 0.0f; }}
  }}
}}
""")

    # -------------------------------------------------------------------------
    # Emit Dyadic / Wave-2 (5x5+3x3 LR-FiLM) Conv2D + GLU helper
    # -------------------------------------------------------------------------
    if n_frozen > 0 or has_cand:
        out.append("""
template <int C_IN_L, int C_MID_L, int C_OUT_L, int C_GAP_L,
          int F0_TYPE, int D_FAR, int R_GAP, bool HAS_WORTH>
static inline void synth_layer_fwd(const float* __restrict__ Z,
                                   const float* __restrict__ gap,
                                   const float* __restrict__ W_mix_p6,
                                   const float* __restrict__ b_mix,
                                   const float* __restrict__ W_dw_or_dw5,
                                   const float* __restrict__ W_dw3,
                                   const float* __restrict__ W_film_in,
                                   const float* __restrict__ W_fg,
                                   const float* __restrict__ W_fb,
                                   const float* __restrict__ W_va_p6,
                                   const float* __restrict__ b_va,
                                   const float* __restrict__ W_vg_p6,
                                   const float* __restrict__ b_vg,
                                   const float* __restrict__ W_orth_p6,
                                   float* __restrict__ out_F) noexcept {
  constexpr int kCConv = (F0_TYPE == 1) ? (2 * C_MID_L) : (3 * C_MID_L);
  constexpr int kEffGap = (R_GAP > 0) ? R_GAP : C_GAP_L;
  alignas(64) float U[C_MID_L * kNPad];
  alignas(64) float H_film[kCConv * kNPad];
  alignas(64) float A[C_OUT_L * kNPad];
  alignas(64) float G[C_OUT_L * kNPad];
  alignas(64) float z_gap[kEffGap];

  gemm_fp32_cm<C_MID_L, C_IN_L, kNPad, false, 1>(W_mix_p6, Z, U, b_mix);

  if constexpr (R_GAP > 0) {
    for (int r = 0; r < R_GAP; ++r) {
      const float* wf = W_film_in + r * C_GAP_L;
      float s = 0.0f;
      for (int g = 0; g < C_GAP_L; ++g) s = std::fmaf(wf[g], gap[g], s);
      z_gap[r] = s;
    }
  } else {
    (void)W_film_in;
    for (int g = 0; g < C_GAP_L; ++g) z_gap[g] = gap[g];
  }

  for (int oc = 0; oc < kCConv; ++oc) {
    const float* fgw = W_fg + oc * kEffGap;
    const float* fbw = W_fb + oc * kEffGap;
    float fg = 0.0f, fb = 0.0f;
    for (int g = 0; g < kEffGap; ++g) { fg += fgw[g] * z_gap[g]; fb += fbw[g] * z_gap[g]; }
    const float gain = 1.0f + std::tanh(fg);
    float* hoc = H_film + oc * kNPad;
    if constexpr (F0_TYPE == 1) {
      if (oc < C_MID_L) {
        const float* w = W_dw_or_dw5 + oc * 25;
        const float* uch = U + oc * kNPad;
        for (int r0 = 0; r0 < kR; ++r0) {
          for (int c0 = 0; c0 < kC; ++c0) {
            float cv = 0.0f;
            for (int dr = -2; dr <= 2; ++dr) {
              const int rr = r0 + dr;
              if (rr < 0 || rr >= kR) continue;
              const float* ur = uch + rr * kC;
              for (int dc = -2; dc <= 2; ++dc) {
                const int cc = c0 + dc;
                if (cc < 0 || cc >= kC) continue;
                cv += w[(dr + 2) * 5 + (dc + 2)] * ur[cc];
              }
            }
            hoc[r0 * kC + c0] = gain * cv + fb;
          }
        }
      } else {
        const int ch = oc - C_MID_L;
        const float* w = W_dw3 + ch * 9;
        const float* uch = U + ch * kNPad;
        for (int r0 = 0; r0 < kR; ++r0) {
          for (int c0 = 0; c0 < kC; ++c0) {
            float cv = 0.0f;
            for (int dr = -1; dr <= 1; ++dr) {
              const int rr = r0 + dr * D_FAR;
              if (rr < 0 || rr >= kR) continue;
              const float* ur = uch + rr * kC;
              for (int dc = -1; dc <= 1; ++dc) {
                const int cc = c0 + dc * D_FAR;
                if (cc < 0 || cc >= kC) continue;
                cv += w[(dr + 1) * 3 + (dc + 1)] * ur[cc];
              }
            }
            hoc[r0 * kC + c0] = gain * cv + fb;
          }
        }
      }
    } else {
      (void)W_dw3;
      const int sc  = oc / C_MID_L;
      const int ch  = oc % C_MID_L;
      const int dil = 1 << sc;
      const float* w = W_dw_or_dw5 + oc * 9;
      const float* uch = U + ch * kNPad;
      for (int r0 = 0; r0 < kR; ++r0) {
        for (int c0 = 0; c0 < kC; ++c0) {
          float cv = 0.0f;
          for (int dr = -1; dr <= 1; ++dr) {
            const int rr = r0 + dr * dil;
            if (rr < 0 || rr >= kR) continue;
            const float* ur = uch + rr * kC;
            for (int dc = -1; dc <= 1; ++dc) {
              const int cc = c0 + dc * dil;
              if (cc < 0 || cc >= kC) continue;
              cv += w[(dr + 1) * 3 + (dc + 1)] * ur[cc];
            }
          }
          hoc[r0 * kC + c0] = gain * cv + fb;
        }
      }
    }
    for (int sq = kN; sq < kNPad; ++sq) hoc[sq] = 0.0f;
  }

  gemm_fp32_cm<C_OUT_L, kCConv, kNPad, false, 1>(W_va_p6, H_film, A, b_va);
  gemm_fp32_cm<C_OUT_L, kCConv, kNPad, false, 1>(W_vg_p6, H_film, G, b_vg);
  if constexpr (HAS_WORTH) {
    alignas(64) float F_pre[C_OUT_L * kNPad];
    for (int i = 0; i < C_OUT_L * kNPad; i += 8) {
      const __m256 a = _mm256_load_ps(A + i);
      const __m256 g = _mm256_load_ps(G + i);
      _mm256_store_ps(F_pre + i, _mm256_mul_ps(a, fast_silu256_ps(g)));
    }
    for (int c = 0; c < C_OUT_L; ++c) {
      for (int sq = kN; sq < kNPad; ++sq) F_pre[c * kNPad + sq] = 0.0f;
    }
    gemm_fp32_cm<C_OUT_L, C_OUT_L, kNPad, false, 0>(W_orth_p6, F_pre, out_F);
  } else {
    (void)W_orth_p6;
    for (int i = 0; i < C_OUT_L * kNPad; i += 8) {
      const __m256 a = _mm256_load_ps(A + i);
      const __m256 g = _mm256_load_ps(G + i);
      _mm256_store_ps(out_F + i, _mm256_mul_ps(a, fast_silu256_ps(g)));
    }
  }
  for (int c = 0; c < C_OUT_L; ++c) {
    for (int sq = kN; sq < kNPad; ++sq) out_F[c * kNPad + sq] = 0.0f;
  }
}
""")

    # -------------------------------------------------------------------------
    # Emit Kadanoff Pool & Prolong (only if has_macro; supports centered palindromic!)
    # -------------------------------------------------------------------------
    if has_macro:
        out.append("""
static inline void kadanoff_pool(const float* __restrict__ S_fine,
                                 float* __restrict__ M_0) noexcept {
  constexpr bool kUseCentered = kPoolCenteredSym || (kR % kRm != 0) || (kC % kCm != 0);
  constexpr int kPr = kR / kRm;
  constexpr int kPc = kC / kCm;
  for (int h = 0; h < kH; ++h) {
    const float* fx = S_fine + (h * 3 + 0) * kNPad;
    const float* fy = S_fine + (h * 3 + 1) * kNPad;
    const float* fz = S_fine + (h * 3 + 2) * kNPad;
    float* mx = M_0 + (h * 3 + 0) * 16;
    float* my = M_0 + (h * 3 + 1) * 16;
    float* mz = M_0 + (h * 3 + 2) * 16;
    for (int m = 0; m < kNm; ++m) {
      const int mr = m / kCm, mc = m % kCm;
      int r_lo, r_hi, c_lo, c_hi;
      if constexpr (kUseCentered) {
        r_lo = (2 * mr * kR + kRm - 1) / (2 * kRm);
        r_hi = (2 * (mr + 1) * kR + kRm - 1) / (2 * kRm);
        c_lo = (2 * mc * kC + kCm - 1) / (2 * kCm);
        c_hi = (2 * (mc + 1) * kC + kCm - 1) / (2 * kCm);
      } else {
        r_lo = mr * kPr; r_hi = (mr + 1) * kPr;
        c_lo = mc * kPc; c_hi = (mc + 1) * kPc;
      }
      float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
      for (int rr = r_lo; rr < r_hi; ++rr) {
        const int row_base = rr * kC;
        for (int cc = c_lo; cc < c_hi; ++cc) {
          const int sq = row_base + cc;
          u0 += fx[sq]; u1 += fy[sq]; u2 += fz[sq];
        }
      }
      const float inv = 1.0f / std::sqrt(u0 * u0 + u1 * u1 + u2 * u2 + 1e-8f);
      mx[m] = u0 * inv; my[m] = u1 * inv; mz[m] = u2 * inv;
    }
    for (int m = kNm; m < 16; ++m) { mx[m] = 0.0f; my[m] = 0.0f; mz[m] = 0.0f; }
  }
}

static inline void kadanoff_prolong(const float* __restrict__ S_fine,
                                    const float* __restrict__ M_fin,
                                    const float* __restrict__ com_prol,
                                    const float* __restrict__ gam_prol,
                                    float* __restrict__ S_out) noexcept {
  constexpr bool kUseCentered = kPoolCenteredSym || (kR % kRm != 0) || (kC % kCm != 0);
  constexpr int kPr = kR / kRm;
  constexpr int kPc = kC / kCm;
  alignas(32) float bm_x[kNPad]{}, bm_y[kNPad]{}, bm_z[kNPad]{};
  for (int h = 0; h < kH; ++h) {
    const float* mx = M_fin + (h * 3 + 0) * 16;
    const float* my = M_fin + (h * 3 + 1) * 16;
    const float* mz = M_fin + (h * 3 + 2) * 16;
    for (int r = 0; r < kR; ++r) {
      const int mr = kUseCentered ? (((2 * r + 1) * kRm) / (2 * kR)) : (r / kPr);
      for (int c = 0; c < kC; ++c) {
        const int mc = kUseCentered ? (((2 * c + 1) * kCm) / (2 * kC)) : (c / kPc);
        const int m = mr * kCm + mc;
        const int sq = r * kC + c;
        bm_x[sq] = mx[m]; bm_y[sq] = my[m]; bm_z[sq] = mz[m];
      }
    }
    const float* sx = S_fine + (h * 3 + 0) * kNPad;
    const float* sy = S_fine + (h * 3 + 1) * kNPad;
    const float* sz = S_fine + (h * 3 + 2) * kNPad;
    float* ox = S_out + (h * 3 + 0) * kNPad;
    float* oy = S_out + (h * 3 + 1) * kNPad;
    float* oz = S_out + (h * 3 + 2) * kNPad;
    for (int sq = 0; sq < kNPad; sq += 8) {
      __m256 o0, o1, o2;
      s2_llg_avx2<0>(_mm256_load_ps(sx + sq), _mm256_load_ps(sy + sq), _mm256_load_ps(sz + sq),
                     _mm256_load_ps(bm_x + sq), _mm256_load_ps(bm_y + sq), _mm256_load_ps(bm_z + sq),
                     com_prol[h], gam_prol[h], o0, o1, o2);
      _mm256_store_ps(ox + sq, o0); _mm256_store_ps(oy + sq, o1); _mm256_store_ps(oz + sq, o2);
    }
    for (int sq = kN; sq < kNPad; ++sq) { ox[sq] = 0.0f; oy[sq] = 0.0f; oz[sq] = 0.0f; }
  }
}
""")

    # -------------------------------------------------------------------------
    # Emit Mix-LLG & Thread-Local Zero-Allocation Workspace
    # -------------------------------------------------------------------------
    out.append("""
static inline void mix_llg_cm(const float* __restrict__ S_mid,
                              const float* __restrict__ B_mix,
                              const float* __restrict__ com_mix,
                              const float* __restrict__ gam_mix,
                              float* __restrict__ S_out) noexcept {
  for (int h = 0; h < kH; ++h) {
    const float* sx = S_mid + (h * 3 + 0) * kNPad;
    const float* sy = S_mid + (h * 3 + 1) * kNPad;
    const float* sz = S_mid + (h * 3 + 2) * kNPad;
    const float* bx = B_mix + (h * 3 + 0) * kNPad;
    const float* by = B_mix + (h * 3 + 1) * kNPad;
    const float* bz = B_mix + (h * 3 + 2) * kNPad;
    float* ox = S_out + (h * 3 + 0) * kNPad;
    float* oy = S_out + (h * 3 + 1) * kNPad;
    float* oz = S_out + (h * 3 + 2) * kNPad;
    for (int sq = 0; sq < kNPad; sq += 8) {
      __m256 o0, o1, o2;
      s2_llg_avx2<kKHalves>(_mm256_load_ps(sx + sq), _mm256_load_ps(sy + sq), _mm256_load_ps(sz + sq),
                            _mm256_load_ps(bx + sq), _mm256_load_ps(by + sq), _mm256_load_ps(bz + sq),
                            com_mix[h], gam_mix[h], o0, o1, o2);
      _mm256_store_ps(ox + sq, o0); _mm256_store_ps(oy + sq, o1); _mm256_store_ps(oz + sq, o2);
    }
    for (int sq = kN; sq < kNPad; ++sq) { ox[sq] = 0.0f; oy[sq] = 0.0f; oz[sq] = 0.0f; }
  }
}

inline constexpr int kUpS0BufElems =
    (kDHidPad16 * kNPad > kMlpGroups * kN * kDHidGPad16) ? (kDHidPad16 * kNPad) : (kMlpGroups * kN * kDHidGPad16);
inline constexpr int kUpActBufElems =
    (kDHidPad16 * kNPad > kN * kDHidGPad16) ? (kDHidPad16 * kNPad) : (kN * kDHidGPad16);

struct alignas(64) Workspace {
  alignas(64) float X0[kCIn * kNPad];
  alignas(64) float gap[kCIn];
  alignas(64) float Z[kCZTot * kNPad];
  alignas(64) float X_pre[kD * kNPad];
  alignas(64) float S_0[kD * kNPad];
  alignas(64) float T_0[(kTetherMode == 1) ? (kD * kNPad) : 1];
  alignas(64) float tmp_r0[(kTetherRank > 0) ? (kTetherRank * kNPad) : 1];
  alignas(64) float cross_s0[(kCrossRank > 0) ? (kCrossRank * kNPad) : 1];
  alignas(64) float cross_act[(kCrossRank > 0) ? (kCrossRank * kNPad) : 1];
  alignas(64) float S_a[kD * kNPad];
  alignas(64) float S_b[kD * kNPad];
  alignas(64) float S_mid[kD * kNPad];
  alignas(64) float B_mix[kD * kNPad];
  alignas(64) float up_s0[kUpS0BufElems];
  alignas(64) float up_act[kUpActBufElems];
  alignas(64) float M_mac0[kD * 16];
  alignas(64) float M_mac1[kD * 16];
  // VNNI scratch (row-major per-group [kN, *])
  alignas(64) float B_mix_rm[kN * kDgPad16];
  alignas(64) uint32_t q_s_b2[kN * kDgK4];
  alignas(64) uint32_t q_s_b1[kN * kDgK4];
  alignas(64) uint32_t q_s_b0[kN * kDgK4];
  alignas(64) float sx_s[kN];
  alignas(64) uint32_t q_act_b2[kN * kDHidGK4];
  alignas(64) uint32_t q_act_b1[kN * kDHidGK4];
  alignas(64) uint32_t q_act_b0[kN * kDHidGK4];
  alignas(64) float sx_act[kN];
  // Readout scratch
  alignas(64) float g_mean[kD];
  alignas(64) float g_std[kD];
};

static inline Workspace& GetWorkspace() noexcept {
  static thread_local Workspace ws;
  return ws;
}

template <typename InputT>
static inline void encode_planes(const InputT* __restrict__ x_planes,
                                 float* __restrict__ X0,
                                 float* __restrict__ gap) noexcept {
  constexpr float kInvN = 1.0f / float(kN);
  for (int c = 0; c < kCIn; ++c) {
    const InputT* src = x_planes + c * kN;
    float* dst = X0 + c * kNPad;
    float sum = 0.0f;
    int sq = 0;
    if constexpr (std::is_same_v<InputT, uint8_t>) {
      __m256 vsum = _mm256_setzero_ps();
      for (; sq + 8 <= kN; sq += 8) {
        __m128i b8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + sq));
        __m256 vf  = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b8));
        _mm256_store_ps(dst + sq, vf);
        vsum = _mm256_add_ps(vsum, vf);
      }
      sum = hsum256_ps(vsum);
    } else {
      __m256 vsum = _mm256_setzero_ps();
      for (; sq + 8 <= kN; sq += 8) {
        __m256 vf = _mm256_loadu_ps(src + sq);
        _mm256_store_ps(dst + sq, vf);
        vsum = _mm256_add_ps(vsum, vf);
      }
      sum = hsum256_ps(vsum);
    }
    for (; sq < kN; ++sq) {
      const float v = float(src[sq]);
      dst[sq] = v;
      sum += v;
    }
    for (; sq < kNPad; ++sq) dst[sq] = 0.0f;
    gap[c] = sum * kInvN;
  }
}
""")

    # -------------------------------------------------------------------------
    # Emit Complete Forward Pass Templated on <InputT, PrecisionMode>
    # -------------------------------------------------------------------------
    def emit_eval_single_body(prec_name: str, use_int8: bool, w8a16: bool, fp16_ode: bool = False) -> str:
        suf = "i8" if use_int8 else "f32"
        ode_suf = "fp16ode" if fp16_ode else suf
        lines = []
        lines.append(f"""
template <typename InputT>
static inline void eval_single_{prec_name}(const InputT* __restrict__ x_planes,
                                           float* __restrict__ out_logits,
                                           float* __restrict__ out_val,
                                           float* __restrict__ out_mar,
                                           float* __restrict__ out_promo) noexcept {{
  Workspace& ws = GetWorkspace();
  encode_planes(x_planes, ws.X0, ws.gap);
  gemm_fp32_cm<kD, kCIn, kNPad, false, 0>(weights::W_in_p6_{suf}, ws.X0, ws.X_pre);
""")
        # Frozen layers + optional cand
        def emit_synth_call(prefix: str, sl: SynthLayer, dst_expr: str) -> str:
            dw1 = f"weights::{prefix}_W_dw5_{suf}" if sl.f0_type == 1 else f"weights::{prefix}_W_dw_{suf}"
            dw3 = f"weights::{prefix}_W_dw3_{suf}" if sl.f0_type == 1 else "nullptr"
            wfin = f"weights::{prefix}_W_film_in_{suf}" if sl.r_gap > 0 else "nullptr"
            worth = f"weights::{prefix}_W_orth_p6_{suf}" if (sl.has_worth and sl.W_orth is not None) else "nullptr"
            hw_str = "true" if (sl.has_worth and sl.W_orth is not None) else "false"
            return (
                f"  synth_layer_fwd<{sl.c_in}, {sl.c_mid}, {sl.c_out}, {sl.c_gap}, "
                f"{sl.f0_type}, {sl.d_far}, {sl.r_gap}, {hw_str}>(\n"
                f"      ws.Z, ws.gap,\n"
                f"      weights::{prefix}_W_mix_p6_{suf}, weights::{prefix}_b_mix_{suf},\n"
                f"      {dw1}, {dw3}, {wfin},\n"
                f"      weights::{prefix}_W_fg_{suf}, weights::{prefix}_W_fb_{suf},\n"
                f"      weights::{prefix}_W_va_p6_{suf}, weights::{prefix}_b_va_{suf},\n"
                f"      weights::{prefix}_W_vg_p6_{suf}, weights::{prefix}_b_vg_{suf},\n"
                f"      {worth}, {dst_expr});\n"
            )

        if n_frozen > 0 or has_cand:
            lines.append("  std::memcpy(ws.Z, ws.X0, sizeof(ws.X0));\n")
            col_off = C_in
            for fi, fl in enumerate(m["frozen"]):
                lines.append(emit_synth_call(f"F{fi}", fl, f"ws.Z + {col_off} * kNPad"))
                lines.append(f"  gemm_fp32_cm<kD, {fl.c_out}, kNPad, true, 0>(weights::W_sock{fi}_p6_{suf}, ws.Z + {col_off} * kNPad, ws.X_pre);\n")
                col_off += fl.c_out
            if has_cand:
                cl = m["cand"]
                lines.append(f"  alignas(64) float F_cand[{cl.c_out} * kNPad];\n")
                lines.append(emit_synth_call("Cand", cl, "F_cand"))
                lines.append(f"  gemm_fp32_cm<kD, {cl.c_out}, kNPad, true, 0>(weights::W_sock_cand_p6_{suf}, F_cand, ws.X_pre);\n")

        # S^2 Unit Normalization -> ws.S_0 and ws.S_a
        lines.append(f"""
  // S^2 Unit Normalization -> S_0
  {{
    const __m256 eps = _mm256_set1_ps(1e-8f);
    for (int h = 0; h < kH; ++h) {{
      const __m256 b0 = _mm256_set1_ps(weights::b_in_{suf}[h * 3 + 0]);
      const __m256 b1 = _mm256_set1_ps(weights::b_in_{suf}[h * 3 + 1]);
      const __m256 b2 = _mm256_set1_ps(weights::b_in_{suf}[h * 3 + 2]);
      const float* xp0 = ws.X_pre + (h * 3 + 0) * kNPad;
      const float* xp1 = ws.X_pre + (h * 3 + 1) * kNPad;
      const float* xp2 = ws.X_pre + (h * 3 + 2) * kNPad;
      float* s0 = ws.S_0 + (h * 3 + 0) * kNPad;
      float* s1 = ws.S_0 + (h * 3 + 1) * kNPad;
      float* s2 = ws.S_0 + (h * 3 + 2) * kNPad;
      for (int sq = 0; sq < kNPad; sq += 8) {{
        const __m256 x0 = _mm256_add_ps(_mm256_load_ps(xp0 + sq), b0);
        const __m256 x1 = _mm256_add_ps(_mm256_load_ps(xp1 + sq), b1);
        const __m256 x2 = _mm256_add_ps(_mm256_load_ps(xp2 + sq), b2);
        const __m256 inv = rsqrt256_nr(_mm256_fmadd_ps(x0, x0, _mm256_fmadd_ps(x1, x1, _mm256_fmadd_ps(x2, x2, eps))));
        _mm256_store_ps(s0 + sq, _mm256_mul_ps(x0, inv));
        _mm256_store_ps(s1 + sq, _mm256_mul_ps(x1, inv));
        _mm256_store_ps(s2 + sq, _mm256_mul_ps(x2, inv));
      }}
      for (int sq = kN; sq < kNPad; ++sq) {{ s0[sq] = 0.0f; s1[sq] = 0.0f; s2[sq] = 0.0f; }}
    }}
  }}
  std::memcpy(ws.S_a, ws.S_0, sizeof(ws.S_0));
""")

        # Wave 2 Factored Tether: T_0 = A_teth @ S_0 (per-head 3x3, FP16 in INT8 modes!)
        if tether_mode == 1:
            lines.append(f"""
  // Factored Reality Tether: T_0 = A_teth @ S_0
  {{
    for (int h = 0; h < kH; ++h) {{
      const float* ah = weights::A_teth_{suf} + h * 9;
      const __m256 a0 = _mm256_set1_ps(ah[0]), a1 = _mm256_set1_ps(ah[1]), a2 = _mm256_set1_ps(ah[2]);
      const __m256 a3 = _mm256_set1_ps(ah[3]), a4 = _mm256_set1_ps(ah[4]), a5 = _mm256_set1_ps(ah[5]);
      const __m256 a6 = _mm256_set1_ps(ah[6]), a7 = _mm256_set1_ps(ah[7]), a8 = _mm256_set1_ps(ah[8]);
      const float* s0 = ws.S_0 + (h * 3 + 0) * kNPad;
      const float* s1 = ws.S_0 + (h * 3 + 1) * kNPad;
      const float* s2 = ws.S_0 + (h * 3 + 2) * kNPad;
      float* t0 = ws.T_0 + (h * 3 + 0) * kNPad;
      float* t1 = ws.T_0 + (h * 3 + 1) * kNPad;
      float* t2 = ws.T_0 + (h * 3 + 2) * kNPad;
      for (int sq = 0; sq < kNPad; sq += 8) {{
        const __m256 x0 = _mm256_load_ps(s0 + sq);
        const __m256 x1 = _mm256_load_ps(s1 + sq);
        const __m256 x2 = _mm256_load_ps(s2 + sq);
        _mm256_store_ps(t0 + sq, _mm256_fmadd_ps(a0, x0, _mm256_fmadd_ps(a1, x1, _mm256_mul_ps(a2, x2))));
        _mm256_store_ps(t1 + sq, _mm256_fmadd_ps(a3, x0, _mm256_fmadd_ps(a4, x1, _mm256_mul_ps(a5, x2))));
        _mm256_store_ps(t2 + sq, _mm256_fmadd_ps(a6, x0, _mm256_fmadd_ps(a7, x1, _mm256_mul_ps(a8, x2))));
      }}
      for (int sq = kN; sq < kNPad; ++sq) {{ t0[sq] = 0.0f; t1[sq] = 0.0f; t2[sq] = 0.0f; }}
    }}
  }}
""")

        # Phase-1 up_s0 & cross_s0 precompute + fine tick lambda
        prel_arg = f"weights::fine_Erel_small_{suf}" if N <= 16 else f"weights::fine_Prel_{suf}"
        if N > 16 and C == 9 and R == 9:
            prel_tail_arg = f"weights::fine_Prel_c8_{suf}"
        elif N > 16 and C == 11 and R == 11:
            prel_tail_arg = f"weights::fine_Prel_tail_{suf}"
        else:
            prel_tail_arg = "nullptr"

        t_src = "ws.T_0" if tether_mode == 1 else "ws.S_0"

        if r_c > 0:
            lines.append(f"  gemm_fp32_cm<kCrossRank, kD, kNPad, false, 1>(weights::V_c_p6_{suf}, {t_src}, ws.cross_s0, weights::b_c_{suf});\n")

        if not use_int8:
            # FP32 Phase-1 up_s0 precompute per group
            for grp in range(G_mlp):
                w_teth = f"weights::W_up_cur_g{grp}_p6_f32" if tether_mode == 1 else f"weights::W_up_s0_g{grp}_p6_f32"
                lines.append(
                    f"  gemm_fp32_cm<kDHidG, kDg, kNPad, false, 1>({w_teth}, "
                    f"{t_src} + {grp} * kDg * kNPad, ws.up_s0 + {grp} * kDHidG * kNPad, weights::b_up_g{grp}_f32);\n"
                )
            if tether_mode == 1 and tether_rank > 0:
                lines.append(
                    "  gemm_fp32_cm<kTetherRank, kD, kNPad, false, 0>(weights::V_s0_p6_f32, ws.S_0, ws.tmp_r0);\n"
                    "  gemm_fp32_cm<kDHid, kTetherRank, kNPad, true, 0>(weights::U_s0_p6_f32, ws.tmp_r0, ws.up_s0);\n"
                )

            lines.append(f"""
  auto run_fine_tick = [&](const float* s_in, float* s_out) {{
    s2_attn_fine(s_in, weights::fine_Q_f32, weights::fine_V_f32, {prel_arg}, {prel_tail_arg},
                 weights::fine_com_f32, weights::fine_gam_f32, ws.S_mid);
""")
            for grp in range(G_mlp):
                lines.append(
                    f"    gemm_fp32_cm<kDHidG, kDg, kNPad, false, 2>(weights::W_up_cur_g{grp}_p6_f32, "
                    f"ws.S_mid + {grp} * kDg * kNPad, ws.up_act, ws.up_s0 + {grp} * kDHidG * kNPad);\n"
                    f"    gemm_fp32_cm<kDg, kDHidG, kNPad, false, 1>(weights::W_dn_g{grp}_p6_f32, "
                    f"ws.up_act, ws.B_mix + {grp} * kDg * kNPad, weights::b_dn_g{grp}_f32);\n"
                )
            if r_c > 0:
                lines.append(
                    "    gemm_fp32_cm<kCrossRank, kD, kNPad, false, 2>(weights::V_c_p6_f32, ws.S_mid, ws.cross_act, ws.cross_s0);\n"
                    "    gemm_fp32_cm<kD, kCrossRank, kNPad, true, 0>(weights::U_c_p6_f32, ws.cross_act, ws.B_mix);\n"
                )
            lines.append("""    mix_llg_cm(ws.S_mid, ws.B_mix, weights::fine_com_mix_f32, weights::fine_gam_mix_f32, s_out);
  };
""")
        else:
            w8a24_str = "true" if w8a16 else "false"
            gemm_fn = "gemm_vnni_w8a24" if w8a16 else "gemm_vnni_w8a8"
            s_args = "ws.q_s_b2, ws.q_s_b1, ws.q_s_b0, ws.sx_s" if w8a16 else "ws.q_s_b2, ws.sx_s"
            act_args = "ws.q_act_b2, ws.q_act_b1, ws.q_act_b0, ws.sx_act" if w8a16 else "ws.q_act_b2, ws.sx_act"
            teth_unit_str = "false" if tether_mode == 1 else "true"

            # INT8 Phase-1 up_s0 precompute per group (row-major [G][kN][kDHidGPad16] inside ws.up_s0!)
            for grp in range(G_mlp):
                w_teth_base = f"weights::W_up_cur_g{grp}" if tether_mode == 1 else f"weights::W_up_s0_g{grp}"
                lines.append(
                    f"  quantize_cm_to_vnni<{w8a24_str}, kDg, kDgK4, {teth_unit_str}>("
                    f"{t_src} + {grp} * kDg * kNPad, ws.q_s_b2, ws.q_s_b1, ws.q_s_b0, ws.sx_s);\n"
                    f"  {gemm_fn}<kN, kDHidGPad16, kDgK4, 1>({s_args},\n"
                    f"      {w_teth_base}_vnni_i8, {w_teth_base}_cs_i8, {w_teth_base}_sc_i8,\n"
                    f"      ws.up_s0 + {grp} * kN * kDHidGPad16, weights::b_up_g{grp}_i8);\n"
                )
            if tether_mode == 1 and tether_rank > 0:
                lines.append("""  gemm_fp32_cm<kTetherRank, kD, kNPad, false, 0>(weights::V_s0_p6_i8, ws.S_0, ws.tmp_r0);
  gemm_fp32_cm<kDHid, kTetherRank, kNPad, false, 0>(weights::U_s0_p6_i8, ws.tmp_r0, ws.up_act);
  for (int grp = 0; grp < kMlpGroups; ++grp) {
    float* dst_g = ws.up_s0 + grp * kN * kDHidGPad16;
    const float* src_g = ws.up_act + grp * kDHidG * kNPad;
    for (int sq = 0; sq < kN; ++sq) {
      float* row = dst_g + sq * kDHidGPad16;
      for (int j = 0; j < kDHidG; ++j) row[j] += src_g[j * kNPad + sq];
    }
  }
""")

            lines.append(f"""
  auto run_fine_tick = [&](const float* s_in, float* s_out) {{
    s2_attn_fine(s_in, weights::fine_Q_{ode_suf}, weights::fine_V_{ode_suf}, {prel_arg}, {prel_tail_arg},
                 weights::fine_com_{ode_suf}, weights::fine_gam_{ode_suf}, ws.S_mid);
""")
            for grp in range(G_mlp):
                lines.append(
                    f"    quantize_cm_to_vnni<{w8a24_str}, kDg, kDgK4, true>("
                    f"ws.S_mid + {grp} * kDg * kNPad, ws.q_s_b2, ws.q_s_b1, ws.q_s_b0, ws.sx_s);\n"
                    f"    {gemm_fn}<kN, kDHidGPad16, kDgK4, 2>({s_args},\n"
                    f"        weights::W_up_cur_g{grp}_vnni_i8, weights::W_up_cur_g{grp}_cs_i8, weights::W_up_cur_g{grp}_sc_i8,\n"
                    f"        ws.up_act, ws.up_s0 + {grp} * kN * kDHidGPad16);\n"
                    f"    quantize_rm_to_vnni<{w8a24_str}, kDHidG, kDHidGPad16, kDHidGK4>("
                    f"ws.up_act, ws.q_act_b2, ws.q_act_b1, ws.q_act_b0, ws.sx_act);\n"
                    f"    {gemm_fn}<kN, kDgPad16, kDHidGK4, 1>({act_args},\n"
                    f"        weights::W_dn_g{grp}_vnni_i8, weights::W_dn_g{grp}_cs_i8, weights::W_dn_g{grp}_sc_i8,\n"
                    f"        ws.B_mix_rm, weights::b_dn_g{grp}_i8);\n"
                    f"    for (int d = 0; d < kDg; ++d) {{\n"
                    f"      float* dst = ws.B_mix + ({grp} * kDg + d) * kNPad;\n"
                    f"      for (int sq = 0; sq < kN; ++sq) dst[sq] = ws.B_mix_rm[sq * kDgPad16 + d];\n"
                    f"      for (int sq = kN; sq < kNPad; ++sq) dst[sq] = 0.0f;\n"
                    f"    }}\n"
                )
            if r_c > 0:
                lines.append(
                    "    gemm_fp32_cm<kCrossRank, kD, kNPad, false, 2>(weights::V_c_p6_i8, ws.S_mid, ws.cross_act, ws.cross_s0);\n"
                    "    gemm_fp32_cm<kD, kCrossRank, kNPad, true, 0>(weights::U_c_p6_i8, ws.cross_act, ws.B_mix);\n"
                )
            lines.append(f"""    mix_llg_cm(ws.S_mid, ws.B_mix, weights::fine_com_mix_{ode_suf}, weights::fine_gam_mix_{ode_suf}, s_out);
  }};
""")

        # V-cycle or linear tick schedule
        lines.append("  float* S_cur = ws.S_a;\n  float* S_nxt = ws.S_b;\n")
        if use_vcycle:
            k_mid = K // 2
            lines.append(f"""
  for (int k = 0; k < {k_mid}; ++k) {{
    run_fine_tick(S_cur, S_nxt);
    std::swap(S_cur, S_nxt);
  }}
  kadanoff_pool(S_cur, ws.M_mac0);
  s2_attn_small<kNm, 0>(ws.M_mac0, weights::mac_Q_{ode_suf}, weights::mac_V_{ode_suf},
                        weights::mac_Erel_small_{suf}, weights::mac_com_{ode_suf}, weights::mac_gam_{ode_suf}, ws.M_mac1);
  kadanoff_prolong(S_cur, ws.M_mac1, weights::mac_com_prol_{ode_suf}, weights::mac_gam_prol_{ode_suf}, S_nxt);
  std::swap(S_cur, S_nxt);
  for (int k = {k_mid}; k < kK; ++k) {{
    run_fine_tick(S_cur, S_nxt);
    std::swap(S_cur, S_nxt);
  }}
  kadanoff_pool(S_cur, ws.M_mac0);
  s2_attn_small<kNm, 0>(ws.M_mac0, weights::mac_Q_{ode_suf}, weights::mac_V_{ode_suf},
                        weights::mac_Erel_small_{suf}, weights::mac_com_{ode_suf}, weights::mac_gam_{ode_suf}, ws.M_mac1);
  kadanoff_prolong(S_cur, ws.M_mac1, weights::mac_com_prol_{ode_suf}, weights::mac_gam_prol_{ode_suf}, S_nxt);
  std::swap(S_cur, S_nxt);
""")
        else:
            lines.append("""
  for (int k = 0; k < kK; ++k) {
    run_fine_tick(S_cur, S_nxt);
    std::swap(S_cur, S_nxt);
  }
""")
            if has_macro and Km > 0:
                lines.append(f"""
  kadanoff_pool(S_cur, ws.M_mac0);
  float* mc = ws.M_mac0; float* mn = ws.M_mac1;
  for (int m = 0; m < kKm; ++m) {{
    s2_attn_small<kNm, 0>(mc, weights::mac_Q_{ode_suf}, weights::mac_V_{ode_suf},
                          weights::mac_Erel_small_{suf}, weights::mac_com_{ode_suf}, weights::mac_gam_{ode_suf}, mn);
    std::swap(mc, mn);
  }}
  kadanoff_prolong(S_cur, mc, weights::mac_com_prol_{ode_suf}, weights::mac_gam_prol_{ode_suf}, S_nxt);
  std::swap(S_cur, S_nxt);
""")

        # Global Mean / Std + Value / Margin (or WDL Option 3A / 3B) + Promo
        lines.append(f"""
  // Global Mean & Std across squares (contiguous per channel!)
  {{
    constexpr float kInvN = 1.0f / float(kN);
    for (int d = 0; d < kD; ++d) {{
      const float* row = S_cur + d * kNPad;
      __m256 vsum = _mm256_setzero_ps();
      int sq = 0;
      for (; sq + 8 <= kN; sq += 8) vsum = _mm256_add_ps(vsum, _mm256_load_ps(row + sq));
      float mu = hsum256_ps(vsum);
      for (; sq < kN; ++sq) mu += row[sq];
      mu *= kInvN;
      const __m256 vmu = _mm256_set1_ps(mu);
      __m256 vvar = _mm256_setzero_ps();
      sq = 0;
      for (; sq + 8 <= kN; sq += 8) {{
        const __m256 df = _mm256_sub_ps(_mm256_load_ps(row + sq), vmu);
        vvar = _mm256_fmadd_ps(df, df, vvar);
      }}
      float var = hsum256_ps(vvar);
      for (; sq < kN; ++sq) {{ const float df = row[sq] - mu; var += df * df; }}
      ws.g_mean[d] = mu;
      ws.g_std[d]  = std::sqrt(var * kInvN + 1e-6f);
    }}
  }}
""")
        if val_head_mode == 1:
            lines.append(f"""
  if (out_val || out_mar) {{
    constexpr int kFeat = 2 * kD + kCIn;
    float z[3]{{}};
    for (int k = 0; k < 3; ++k) {{
      const float* wk = weights::W_wdl_{suf} + k * kFeat;
      float acc = weights::b_wdl_{suf}[k];
      for (int d = 0; d < kD; ++d) acc += wk[d] * ws.g_mean[d] + wk[kD + d] * ws.g_std[d];
      for (int c = 0; c < kCIn; ++c) acc += wk[2 * kD + c] * ws.gap[c];
      z[k] = acc;
    }}
    const float mx = std::max(z[0], std::max(z[1], z[2]));
    const float e0 = std::exp(z[0] - mx), e1 = std::exp(z[1] - mx), e2 = std::exp(z[2] - mx);
    const float inv = 1.0f / (e0 + e1 + e2);
    if (out_val) *out_val = (e0 - e2) * inv;
    if (out_mar) *out_mar = e1 * inv;
  }}
""")
        elif val_head_mode == 2:
            lines.append(f"""
  if (out_val || out_mar) {{
    constexpr int kFeat = 2 * kD + kCIn;
    float hv[kValHid];
    for (int j = 0; j < kValHid; ++j) {{
      const float* wj = weights::W_vh_{suf} + j * kFeat;
      float acc = weights::b_vh_{suf}[j];
      for (int d = 0; d < kD; ++d) acc += wj[d] * ws.g_mean[d] + wj[kD + d] * ws.g_std[d];
      for (int c = 0; c < kCIn; ++c) acc += wj[2 * kD + c] * ws.gap[c];
      hv[j] = acc / (1.0f + std::exp(-acc));
    }}
    float z[3]{{}};
    for (int k = 0; k < 3; ++k) {{
      const float* wk = weights::W_wdl_{suf} + k * kValHid;
      float acc = weights::b_wdl_{suf}[k];
      for (int j = 0; j < kValHid; ++j) acc += wk[j] * hv[j];
      z[k] = acc;
    }}
    const float mx = std::max(z[0], std::max(z[1], z[2]));
    const float e0 = std::exp(z[0] - mx), e1 = std::exp(z[1] - mx), e2 = std::exp(z[2] - mx);
    const float inv = 1.0f / (e0 + e1 + e2);
    if (out_val) *out_val = (e0 - e2) * inv;
    if (out_mar) *out_mar = e1 * inv;
  }}
""")
        else:
            lines.append(f"""
  if (out_val) {{
    float vr = weights::b_val_{suf}[0];
    for (int d = 0; d < kD; ++d) vr += weights::W_val_mean_{suf}[d] * ws.g_mean[d] + weights::W_val_std_{suf}[d] * ws.g_std[d];
    for (int c = 0; c < kCIn; ++c) vr += weights::W_val_gap_{suf}[c] * ws.gap[c];
    *out_val = std::tanh(vr);
  }}
  if (out_mar) {{
    float mr = weights::b_mar_{suf}[0];
    for (int d = 0; d < kD; ++d) mr += weights::W_mar_mean_{suf}[d] * ws.g_mean[d] + weights::W_mar_std_{suf}[d] * ws.g_std[d];
    for (int c = 0; c < kCIn; ++c) mr += weights::W_mar_gap_{suf}[c] * ws.gap[c];
    *out_mar = std::tanh(mr);
  }}
""")

        if n_promo > 0:
            if promo_mode == 1:
                lines.append(f"""
  if (out_promo) {{
    constexpr int kFeat = 2 * kD + kCIn;
    float glob_p[kNPromo];
    for (int p = 0; p < kNPromo; ++p) {{
      const float* wp = weights::W_promo_{suf} + p * kFeat;
      float pr = weights::b_promo_{suf}[p];
      for (int d = 0; d < kD; ++d) pr += wp[d] * ws.g_mean[d] + wp[kD + d] * ws.g_std[d];
      for (int c = 0; c < kCIn; ++c) pr += wp[2 * kD + c] * ws.gap[c];
      glob_p[p] = pr;
    }}
    for (int p = 0; p < kNPromo; ++p) {{
      const float* wf = weights::W_promo_from_{suf} + p * kD;
      const float* wt = weights::W_promo_to_{suf} + p * kD;
      const __m256 vglob = _mm256_set1_ps(glob_p[p]);
      alignas(32) float pf_buf[kNPad], pt_buf[kNPad];
      for (int sq = 0; sq < kNPad; sq += 8) {{
        __m256 af = _mm256_setzero_ps();
        __m256 at = vglob;
        for (int d = 0; d < kD; ++d) {{
          const __m256 sd = _mm256_load_ps(S_cur + d * kNPad + sq);
          af = _mm256_fmadd_ps(_mm256_set1_ps(wf[d]), sd, af);
          at = _mm256_fmadd_ps(_mm256_set1_ps(wt[d]), sd, at);
        }}
        _mm256_store_ps(pf_buf + sq, af);
        _mm256_store_ps(pt_buf + sq, at);
      }}
      for (int sq = 0; sq < kN; ++sq) {{
        out_promo[sq * kNPromo + p] = pf_buf[sq];
        out_promo[(kN + sq) * kNPromo + p] = pt_buf[sq];
      }}
    }}
  }}
""")
            else:
                lines.append(f"""
  if (out_promo) {{
    constexpr int kFeat = 2 * kD + kCIn;
    for (int p = 0; p < kNPromo; ++p) {{
      const float* wp = weights::W_promo_{suf} + p * kFeat;
      float pr = weights::b_promo_{suf}[p];
      for (int d = 0; d < kD; ++d) pr += wp[d] * ws.g_mean[d] + wp[kD + d] * ws.g_std[d];
      for (int c = 0; c < kCIn; ++c) pr += wp[2 * kD + c] * ws.gap[c];
      out_promo[p] = pr;
    }}
  }}
""")
        else:
            lines.append("  (void)out_promo;\n")

        # Policy Head
        if pol_mode == 2:
            # Factored Bilinear Chess (64x64 = 4096)
            lines.append(f"""
  if (out_logits) {{
    alignas(64) float qf[kPolRank * kNPad];
    alignas(64) float kt[kPolRank * kNPad];
    alignas(64) float bf[kNPad];
    alignas(64) float bt[kNPad];
    gemm_fp32_cm<kPolRank, kD, kNPad, false, 0>(weights::W_from_p6_{suf}, S_cur, qf);
    gemm_fp32_cm<kPolRank, kD, kNPad, false, 0>(weights::W_to_sc_p6_{suf}, S_cur, kt);
    for (int sq = 0; sq < kNPad; sq += 8) {{
      __m256 abf = _mm256_setzero_ps(), abt = _mm256_setzero_ps();
      for (int d = 0; d < kD; ++d) {{
        const __m256 sd = _mm256_load_ps(S_cur + d * kNPad + sq);
        abf = _mm256_fmadd_ps(_mm256_set1_ps(weights::W_bf_{suf}[d]), sd, abf);
        abt = _mm256_fmadd_ps(_mm256_set1_ps(weights::W_bt_{suf}[d]), sd, abt);
      }}
      _mm256_store_ps(bf + sq, abf);
      _mm256_store_ps(bt + sq, abt);
    }}
    for (int fr = 0; fr < kN; ++fr) {{
      const __m256 vbf = _mm256_set1_ps(bf[fr]);
      float* dst = out_logits + fr * kN;
      for (int to = 0; to < kN; to += 8) {{
        __m256 acc = _mm256_add_ps(vbf, _mm256_load_ps(bt + to));
        // unroll
        for (int p = 0; p < kPolRank; ++p) {{
          acc = _mm256_fmadd_ps(_mm256_set1_ps(qf[p * kNPad + fr]), _mm256_load_ps(kt + p * kNPad + to), acc);
        }}
        _mm256_storeu_ps(dst + to, acc);
      }}
    }}
  }}
""")
        else:
            # PerSite / PerSitePass with exact algebraic collapse: w_eff = W_pol + sum_r ctx[r] * U_pol[r]
            lines.append(f"""
  if (out_logits) {{
    alignas(32) float w_eff[kD];
    for (int d = 0; d < kD; ++d) w_eff[d] = weights::W_pol_{suf}[d];
    for (int r = 0; r < kPolRank; ++r) {{
      float ctx_r = 0.0f;
      for (int c = 0; c < kCIn; ++c) ctx_r += weights::V_gap_{suf}[r * kCIn + c] * ws.gap[c];
      const float* vp = weights::V_pol_{suf} + r * kD;
      for (int d = 0; d < kD; ++d) ctx_r += vp[d] * ws.g_mean[d];
      const float* up = weights::U_pol_{suf} + r * kD;
      for (int d = 0; d < kD; ++d) w_eff[d] += ctx_r * up[d];
    }}
    const __m256 vbpol = _mm256_set1_ps(weights::b_pol_{suf}[0]);
    alignas(32) float tmp_lg[kNPad];
    for (int sq = 0; sq < kNPad; sq += 8) {{
      __m256 acc = vbpol;
      for (int d = 0; d < kD; ++d) {{
        acc = _mm256_fmadd_ps(_mm256_set1_ps(w_eff[d]), _mm256_load_ps(S_cur + d * kNPad + sq), acc);
      }}
      _mm256_store_ps(tmp_lg + sq, acc);
    }}
    std::memcpy(out_logits, tmp_lg, size_t(kN) * sizeof(float));
""")
            if pol_mode == 1:
                lines.append(f"""
    float lpass = weights::b_pass_{suf}[0];
    for (int c = 0; c < kCIn; ++c) lpass += weights::W_pass_gap_{suf}[c] * ws.gap[c];
    for (int d = 0; d < kD; ++d) lpass += weights::W_pass_{suf}[d] * ws.g_mean[d];
    out_logits[kN] = lpass;
""")
            lines.append("  }\n")

        lines.append("}\n")
        return "".join(lines)

    out.append(emit_eval_single_body("fp32", False, False, False))
    out.append(emit_eval_single_body("int8", True, True, False))
    out.append(emit_eval_single_body("int8_fp16ode", True, True, True))
    out.append(emit_eval_single_body("int8_fast", True, False, True))

    # -------------------------------------------------------------------------
    # Emit Public EvalSingle / EvalBatch + IEvaluator Wrapper
    # -------------------------------------------------------------------------
    out.append(f"""
}}  // namespace detail

// Zero-overhead B=1 fast paths (FP32 AVX2+FMA)
inline void EvalSingle(const float* x_planes, float* out_logits, float* out_val,
                       float* out_mar = nullptr, float* out_promo = nullptr) noexcept {{
  detail::eval_single_fp32<float>(x_planes, out_logits, out_val, out_mar, out_promo);
}}
inline void EvalSingle(const uint8_t* x_planes, float* out_logits, float* out_val,
                       float* out_mar = nullptr, float* out_promo = nullptr) noexcept {{
  detail::eval_single_fp32<uint8_t>(x_planes, out_logits, out_val, out_mar, out_promo);
}}

// Zero-overhead B=1 fast paths (INT8 Per-Row AVX-VNNI W8A16 exact & W8A8 fast)
inline void EvalSingleINT8(const float* x_planes, float* out_logits, float* out_val,
                           float* out_mar = nullptr, float* out_promo = nullptr) noexcept {{
  detail::eval_single_int8<float>(x_planes, out_logits, out_val, out_mar, out_promo);
}}
inline void EvalSingleINT8(const uint8_t* x_planes, float* out_logits, float* out_val,
                           float* out_mar = nullptr, float* out_promo = nullptr) noexcept {{
  detail::eval_single_int8<uint8_t>(x_planes, out_logits, out_val, out_mar, out_promo);
}}
inline void EvalSingleINT8_FP16ODE(const float* x_planes, float* out_logits, float* out_val,
                                   float* out_mar = nullptr, float* out_promo = nullptr) noexcept {{
  detail::eval_single_int8_fp16ode<float>(x_planes, out_logits, out_val, out_mar, out_promo);
}}
inline void EvalSingleINT8_FP16ODE(const uint8_t* x_planes, float* out_logits, float* out_val,
                                   float* out_mar = nullptr, float* out_promo = nullptr) noexcept {{
  detail::eval_single_int8_fp16ode<uint8_t>(x_planes, out_logits, out_val, out_mar, out_promo);
}}
inline void EvalSingleINT8Fast(const float* x_planes, float* out_logits, float* out_val,
                               float* out_mar = nullptr, float* out_promo = nullptr) noexcept {{
  detail::eval_single_int8_fast<float>(x_planes, out_logits, out_val, out_mar, out_promo);
}}
inline void EvalSingleINT8Fast(const uint8_t* x_planes, float* out_logits, float* out_val,
                               float* out_mar = nullptr, float* out_promo = nullptr) noexcept {{
  detail::eval_single_int8_fast<uint8_t>(x_planes, out_logits, out_val, out_mar, out_promo);
}}

template <typename InputT>
inline void EvalBatchGeneric(const InputT* x_planes, int B,
                             float* out_logits, float* out_val,
                             float* out_mar = nullptr, float* out_promo = nullptr,
                             Precision prec = Precision::kFP32,
                             int num_threads = 1) {{
  if (B <= 0) return;
  auto run_one = [&](int b) noexcept {{
    const InputT* xp = x_planes + size_t(b) * (kCIn * kN);
    float* lg = out_logits ? (out_logits + size_t(b) * kNActions) : nullptr;
    float* vl = out_val    ? (out_val + b) : nullptr;
    float* mr = out_mar    ? (out_mar + b) : nullptr;
    float* pr = (out_promo && kPromoFloats > 0) ? (out_promo + size_t(b) * kPromoFloats) : nullptr;
    if (prec == Precision::kFP32) {{
      detail::eval_single_fp32<InputT>(xp, lg, vl, mr, pr);
    }} else if (prec == Precision::kINT8_VNNI) {{
      detail::eval_single_int8<InputT>(xp, lg, vl, mr, pr);
    }} else if (prec == Precision::kINT8_FP16ODE) {{
      detail::eval_single_int8_fp16ode<InputT>(xp, lg, vl, mr, pr);
    }} else {{
      detail::eval_single_int8_fast<InputT>(xp, lg, vl, mr, pr);
    }}
  }};

  if (B == 1) {{
    run_one(0);
    return;
  }}
  const int nt = std::min(B, std::max(1, num_threads));
  if (nt <= 1) {{
    for (int b = 0; b < B; ++b) run_one(b);
    return;
  }}
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nt - 1));
  for (int t = 1; t < nt; ++t) {{
    const int b0 = (B * t) / nt;
    const int b1 = (B * (t + 1)) / nt;
    pool.emplace_back([&, b0, b1]() noexcept {{
      for (int b = b0; b < b1; ++b) run_one(b);
    }});
  }}
  const int b1_main = B / nt;
  for (int b = 0; b < b1_main; ++b) run_one(b);
  for (auto& th : pool) th.join();
}}

inline void EvalBatch(const float* x_planes, int B, float* out_logits, float* out_val,
                      float* out_mar = nullptr, float* out_promo = nullptr,
                      int num_threads = 1) {{
  EvalBatchGeneric<float>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kFP32, num_threads);
}}
inline void EvalBatch(const uint8_t* x_planes, int B, float* out_logits, float* out_val,
                      float* out_mar = nullptr, float* out_promo = nullptr,
                      int num_threads = 1) {{
  EvalBatchGeneric<uint8_t>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kFP32, num_threads);
}}
inline void EvalBatchINT8(const float* x_planes, int B, float* out_logits, float* out_val,
                          float* out_mar = nullptr, float* out_promo = nullptr,
                          int num_threads = 1) {{
  EvalBatchGeneric<float>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kINT8_VNNI, num_threads);
}}
inline void EvalBatchINT8(const uint8_t* x_planes, int B, float* out_logits, float* out_val,
                          float* out_mar = nullptr, float* out_promo = nullptr,
                          int num_threads = 1) {{
  EvalBatchGeneric<uint8_t>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kINT8_VNNI, num_threads);
}}
inline void EvalBatchINT8_FP16ODE(const float* x_planes, int B, float* out_logits, float* out_val,
                                  float* out_mar = nullptr, float* out_promo = nullptr,
                                  int num_threads = 1) {{
  EvalBatchGeneric<float>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kINT8_FP16ODE, num_threads);
}}
inline void EvalBatchINT8_FP16ODE(const uint8_t* x_planes, int B, float* out_logits, float* out_val,
                                  float* out_mar = nullptr, float* out_promo = nullptr,
                                  int num_threads = 1) {{
  EvalBatchGeneric<uint8_t>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kINT8_FP16ODE, num_threads);
}}
inline void EvalBatchINT8Fast(const float* x_planes, int B, float* out_logits, float* out_val,
                              float* out_mar = nullptr, float* out_promo = nullptr,
                              int num_threads = 1) {{
  EvalBatchGeneric<float>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kINT8_VNNI_FAST, num_threads);
}}
inline void EvalBatchINT8Fast(const uint8_t* x_planes, int B, float* out_logits, float* out_val,
                              float* out_mar = nullptr, float* out_promo = nullptr,
                              int num_threads = 1) {{
  EvalBatchGeneric<uint8_t>(x_planes, B, out_logits, out_val, out_mar, out_promo, Precision::kINT8_VNNI_FAST, num_threads);
}}

// Drop-in spinor_turbo::IEvaluator implementation for TurboMcts & HybridEvaluator!
class Evaluator final : public spinor_turbo::IEvaluator {{
 public:
  explicit Evaluator(Precision prec = Precision::kFP32, int num_threads = 1, int max_batch = 64)
      : prec_(prec), num_threads_(std::max(1, num_threads)) {{
    spec_.game_id     = kGameId;
    spec_.policy_mode = kPolicyMode;
    spec_.R           = kR;
    spec_.C           = kC;
    spec_.N           = kN;
    spec_.C_in        = kCIn;
    spec_.n_actions   = kNActions;
    spec_.n_promo     = kNPromo;
    spec_.promo_mode  = kPromoMode;
    spec_.pol_rank    = kPolRank;
    spec_.max_batch   = max_batch;
  }}

  const EvalSpec& Spec() const override {{ return spec_; }}
  const char* BackendName() const override {{
    if (prec_ == Precision::kFP32) return "AVX2-FMA-FP32-{tag}";
    if (prec_ == Precision::kINT8_VNNI) return "AVX-VNNI-INT8-{tag}";
    if (prec_ == Precision::kINT8_FP16ODE) return "AVX-VNNI-FP16ODE-{tag}";
    return "AVX-VNNI-W8A8-{tag}";
  }}

  void EvalBatch(const uint8_t* planes_u8, int B,
                 float* out_logits, float* out_val,
                 float* out_mar = nullptr, float* out_promo = nullptr) override {{
    EvalBatchGeneric<uint8_t>(planes_u8, B, out_logits, out_val, out_mar, out_promo, prec_, num_threads_);
  }}

  void EvalBatchFloat(const float* planes_f32, int B,
                      float* out_logits, float* out_val,
                      float* out_mar = nullptr, float* out_promo = nullptr) override {{
    EvalBatchGeneric<float>(planes_f32, B, out_logits, out_val, out_mar, out_promo, prec_, num_threads_);
  }}

 private:
  Precision prec_ = Precision::kFP32;
  int num_threads_ = 1;
  EvalSpec spec_{{}};
}};

}}  // namespace {ns}
}}  // namespace spinor_turbo
""")
    return "".join(out)


# =============================================================================
# SpinorFlow v3 :: General Fusion Plan (`spinorflow.v3.fused_plan`) ->
#                  Zero-Spill AVX2 + FMA + AVX-VNNI C++20 Code Generator (`--plan`)
#
# Lowers ANY `spinorflow.v3.fused_plan` JSON graph (S7, S8, KataHex-128k,
# ConvNeXt-SE-128k, Looped-ViT-128k, or arbitrary user graphs) into a
# self-contained, zero-heap, zero-spill C++20 AVX2+FMA+AVX-VNNI header:
#   - 100% table-driven mixed-precision quant unpack (NF3_G16, NF3_G16_U8,
#     NF4_G32, ROW_I8, VEC_I8, FP16, FP32) emitted directly from `quant_luts`
#   - Zero-spill 3x4 / 2x4 (32-col) linear-packed AVX2/FMA GEMM microkernels
#     (12 accum + 3 bcast + 1 x = 16 YMMs -> 0 YMM spills verified by objdump!)
#   - Optional AVX-VNNI (`_mm256_dpbusd_epi32`) W8A8/W4A8 fast-path kernels on
#     planner-tagged `vnni_eligible_ops`
#   - General op lowering for ALL 13 FusionOpKinds:
#       HEX_STENCIL_R1, HEX_STENCIL_R2 (2-bridge), S2_LLG_STEP,
#       VARIATIONAL_HUBER_PHI4, YUKAWA_ATTN_2D, MULTI_ANCHOR_SKIP,
#       COUPLED_FIXED_POINT_LOOP (ExactXAXB warm-start), MIXED_QUANT_MATMUL,
#       GLOBAL_POOL_SE, RMS_NORM, SWIGLU, READOUT_HEAD, AUX_DISCARD_HEAD (DCE!)
#   - Auto-DCE verification: dead `AUX_DISCARD_HEAD` ops & weights emit 0 code
#     and 0 runtime bytes!
# =============================================================================

V3_SUPPORTED_OPS = {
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
    s = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in str(name))
    if not s or s[0].isdigit():
        s = "t_" + s
    return s


def _v3_f32_lit(v: float) -> str:
    fv = f32_bits_to_float(float_to_f32_bits(float(v)))
    if fv == 0.0:
        return "0.0f"
    s = f"{fv:.9g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


def _v3_validate_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    schema = str(plan.get("schema_version", ""))
    if not schema.startswith("spinorflow.v3"):
        raise ValueError(f"Unsupported plan schema_version={schema!r}; expected spinorflow.v3.*")
    cpu_sched = plan.get("cpu_schedule", {})
    peak_ymms = int(cpu_sched.get("peak_ymms", 16))
    ymm_limit = int(cpu_sched.get("ymm_limit", 16))
    if peak_ymms > ymm_limit:
        raise ValueError(f"Planned CPU YMM pressure {peak_ymms} exceeds limit {ymm_limit}")

    ops = list(plan.get("graph_ir", {}).get("ops", []))
    ops_by_id: Dict[str, Dict[str, Any]] = {}
    for op in ops:
        kind = str(op["op"])
        if kind not in V3_SUPPORTED_OPS:
            raise ValueError(f"Unsupported v3 FusionOpKind {kind!r} on op {op.get('id')!r}")
        ops_by_id[str(op["id"])] = op

    dce_info = plan.get("dce", {})
    dce_ops = set(str(x) for x in dce_info.get("removed_ops", []))
    for oid, op in ops_by_id.items():
        if op["op"] == "AUX_DISCARD_HEAD":
            dce_ops.add(oid)

    live_weights: List[Dict[str, Any]] = []
    weights_by_name: Dict[str, Dict[str, Any]] = {}
    for w in plan.get("weight_manifest", []):
        if w.get("is_aux_dce", False) or w.get("is_aux_only", False):
            continue
        live_weights.append(w)
        weights_by_name[str(w["name"])] = w

    return {
        "ops": ops,
        "ops_by_id": ops_by_id,
        "dce_ops": dce_ops,
        "dce_saved_bytes": int(dce_info.get("saved_bytes", 0)),
        "live_weights": live_weights,
        "weights_by_name": weights_by_name,
    }


def _v3_emit_common_avx2_primitives(L: List[str], enable_vnni: bool) -> None:
    """Emit zero-spill AVX2+FMA (+ optional AVX-VNNI) primitive library."""
    L.extend([
        "static inline float* Alloc64(size_t n_floats) {",
        "  const size_t bytes = ((std::max<size_t>(1, n_floats) * sizeof(float) + 63u) & ~size_t(63u));",
        "  void* p = std::aligned_alloc(64, bytes);",
        "  if (!p) throw std::bad_alloc();",
        "  std::memset(p, 0, bytes);",
        "  return static_cast<float*>(p);",
        "}",
        "",
        "static inline float Fp16BitsToF32(uint16_t h) noexcept {",
        "  const uint32_t s = uint32_t(h & 0x8000u) << 16;",
        "  const uint32_t e = (h >> 10) & 0x1Fu;",
        "  const uint32_t m = h & 0x3FFu;",
        "  uint32_t f = 0;",
        "  if (e == 0) {",
        "    if (m == 0) f = s;",
        "    else { float v = std::ldexp(float(m), -24); return s ? -v : v; }",
        "  } else if (e == 31) {",
        "    f = s | 0x7F800000u | (m << 13);",
        "  } else {",
        "    f = s | ((e + 112u) << 23) | (m << 13);",
        "  }",
        "  float out = 0.0f; std::memcpy(&out, &f, 4); return out;",
        "}",
        "",
        "static inline double Softplus64(double x) noexcept { return (x > 20.0) ? x : std::log1p(std::exp(x)); }",
        "static inline double Sigmoid64(double x) noexcept { return 1.0 / (1.0 + std::exp(-x)); }",
        "",
        "// Table-driven dequantizers for NF3_G16 (3-bit LSB bitstream, FP16 or U8 subscale),",
        "// NF4_G32 (4-bit lo/hi nibbles, FP16 scale), ROW_I8, VEC_I8, FP16, FP32.",
        "static inline void DequantNf4Group(const uint16_t* sc_f16, const uint8_t* nib_pk, size_t n,",
        "                                   size_t g, const float* lut16, float* dst) noexcept {",
        "  const size_t ng = n / g;",
        "  for (size_t gi = 0; gi < ng; ++gi) {",
        "    const float s = Fp16BitsToF32(sc_f16[gi]);",
        "    const size_t base = gi * g;",
        "    for (size_t j = 0; j < g; j += 2) {",
        "      const uint8_t b = nib_pk[(base + j) >> 1];",
        "      dst[base + j + 0] = lut16[b & 0x0Fu] * s;",
        "      dst[base + j + 1] = lut16[b >> 4] * s;",
        "    }",
        "  }",
        "}",
        "",
        "static inline void DequantNf3Group(const uint16_t* sc_f16, const uint8_t* bit_pk, size_t n,",
        "                                   size_t g, const float* lut8, float* dst) noexcept {",
        "  const size_t ng = n / g;",
        "  for (size_t gi = 0; gi < ng; ++gi) {",
        "    const float s = Fp16BitsToF32(sc_f16[gi]);",
        "    const size_t base = gi * g;",
        "    for (size_t j = 0; j < g; ++j) {",
        "      const size_t bit_pos = (base + j) * 3u;",
        "      const size_t byte_i = bit_pos >> 3;",
        "      const unsigned sh = unsigned(bit_pos & 7u);",
        "      uint32_t w = uint32_t(bit_pk[byte_i]);",
        "      if (sh > 5u) w |= uint32_t(bit_pk[byte_i + 1u]) << 8;",
        "      const unsigned q = (w >> sh) & 7u;",
        "      dst[base + j] = lut8[q] * s;",
        "    }",
        "  }",
        "}",
        "",
        "static inline void DequantNf3GroupU8(uint16_t macro_sc_f16, const uint8_t* sub_u8, const uint8_t* bit_pk,",
        "                                     size_t n, size_t g, const float* lut8, float* dst) noexcept {",
        "  const double s_macro = double(Fp16BitsToF32(macro_sc_f16));",
        "  const size_t ng = n / g;",
        "  for (size_t gi = 0; gi < ng; ++gi) {",
        "    const size_t base = gi * g;",
        "    if (sub_u8[gi] == 0u) {",
        "      for (size_t j = 0; j < g; ++j) dst[base + j] = 0.0f;",
        "      continue;",
        "    }",
        "    const double s = s_macro * (double(sub_u8[gi]) / 255.0);",
        "    for (size_t j = 0; j < g; ++j) {",
        "      const size_t bit_pos = (base + j) * 3u;",
        "      const size_t byte_i = bit_pos >> 3;",
        "      const unsigned sh = unsigned(bit_pos & 7u);",
        "      uint32_t w = uint32_t(bit_pk[byte_i]);",
        "      if (sh > 5u) w |= uint32_t(bit_pk[byte_i + 1u]) << 8;",
        "      const unsigned q = (w >> sh) & 7u;",
        "      dst[base + j] = float(double(lut8[q]) * s);",
        "    }",
        "  }",
        "}",
        "",
        "static constexpr float kLog2E = 1.44269504088896340736f;",
        "static constexpr float kInvSqrt2 = 0.70710678118654752440f;",
        "",
        "static inline __m256 Exp2Poly256(__m256 f) noexcept {",
        "  __m256 p = _mm256_fmadd_ps(_mm256_set1_ps(9.57003888e-3f), f, _mm256_set1_ps(5.59176803e-2f));",
        "  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.40247443e-1f));",
        "  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.93121850e-1f));",
        "  p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.99999285e-1f));",
        "  return p;",
        "}",
        "",
        "static inline __m256 Exp256(__m256 x) noexcept {",
        "  x = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(80.0f)), _mm256_set1_ps(-80.0f));",
        "  const __m256 t = _mm256_mul_ps(x, _mm256_set1_ps(kLog2E));",
        "  const __m256 magic = _mm256_set1_ps(12582912.0f + 127.0f);",
        "  const __m256 z = _mm256_add_ps(t, magic);",
        "  const __m256 f = _mm256_sub_ps(t, _mm256_sub_ps(z, magic));",
        "  const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(z), 23));",
        "  return _mm256_mul_ps(Exp2Poly256(f), pow2n);",
        "}",
        "",
        "static inline __m256 RcpNr256(__m256 d) noexcept {",
        "  const __m256 r = _mm256_rcp_ps(d);",
        "  return _mm256_mul_ps(r, _mm256_fnmadd_ps(d, r, _mm256_set1_ps(2.0f)));",
        "}",
        "",
        "static inline __m256 RsqrtNr256(__m256 v) noexcept {",
        "  const __m256 r = _mm256_rsqrt_ps(v);",
        "  const __m256 hv = _mm256_mul_ps(_mm256_set1_ps(0.5f), v);",
        "  return _mm256_mul_ps(r, _mm256_fnmadd_ps(hv, _mm256_mul_ps(r, r), _mm256_set1_ps(1.5f)));",
        "}",
        "",
        "static inline void SiluPair256(__m256 xa, __m256 xb, __m256& oa, __m256& ob) noexcept {",
        "  const __m256 sign = _mm256_set1_ps(-0.0f);",
        "  const __m256 hi = _mm256_set1_ps(80.0f), lo = _mm256_set1_ps(-80.0f);",
        "  const __m256 l2e = _mm256_set1_ps(kLog2E);",
        "  const __m256 magic = _mm256_set1_ps(12582912.0f + 127.0f);",
        "  const __m256 nxa = _mm256_max_ps(_mm256_min_ps(_mm256_xor_ps(xa, sign), hi), lo);",
        "  const __m256 nxb = _mm256_max_ps(_mm256_min_ps(_mm256_xor_ps(xb, sign), hi), lo);",
        "  const __m256 ta = _mm256_mul_ps(nxa, l2e), tb = _mm256_mul_ps(nxb, l2e);",
        "  const __m256 za = _mm256_add_ps(ta, magic), zb = _mm256_add_ps(tb, magic);",
        "  const __m256 fa = _mm256_sub_ps(ta, _mm256_sub_ps(za, magic));",
        "  const __m256 fb = _mm256_sub_ps(tb, _mm256_sub_ps(zb, magic));",
        "  const __m256 c4 = _mm256_set1_ps(9.57003888e-3f), c3 = _mm256_set1_ps(5.59176803e-2f);",
        "  const __m256 c2 = _mm256_set1_ps(2.40247443e-1f), c1 = _mm256_set1_ps(6.93121850e-1f);",
        "  const __m256 c0 = _mm256_set1_ps(9.99999285e-1f);",
        "  __m256 pa = _mm256_fmadd_ps(c4, fa, c3), pb = _mm256_fmadd_ps(c4, fb, c3);",
        "  pa = _mm256_fmadd_ps(pa, fa, c2);        pb = _mm256_fmadd_ps(pb, fb, c2);",
        "  pa = _mm256_fmadd_ps(pa, fa, c1);        pb = _mm256_fmadd_ps(pb, fb, c1);",
        "  pa = _mm256_fmadd_ps(pa, fa, c0);        pb = _mm256_fmadd_ps(pb, fb, c0);",
        "  const __m256 p2a = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(za), 23));",
        "  const __m256 p2b = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(zb), 23));",
        "  const __m256 v1 = _mm256_set1_ps(1.0f), v2 = _mm256_set1_ps(2.0f);",
        "  const __m256 da = _mm256_fmadd_ps(pa, p2a, v1), db = _mm256_fmadd_ps(pb, p2b, v1);",
        "  __m256 ra = _mm256_rcp_ps(da), rb = _mm256_rcp_ps(db);",
        "  ra = _mm256_mul_ps(ra, _mm256_fnmadd_ps(da, ra, v2));",
        "  rb = _mm256_mul_ps(rb, _mm256_fnmadd_ps(db, rb, v2));",
        "  oa = _mm256_mul_ps(xa, ra);",
        "  ob = _mm256_mul_ps(xb, rb);",
        "}",
        "",
        "static inline float HSum256(__m256 v) noexcept {",
        "  __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));",
        "  a = _mm_add_ps(a, _mm_movehl_ps(a, a));",
        "  a = _mm_add_ss(a, _mm_movehdup_ps(a));",
        "  return _mm_cvtss_f32(a);",
        "}",
        "",
        "static inline float HMax256(__m256 v) noexcept {",
        "  __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));",
        "  a = _mm_max_ps(a, _mm_movehl_ps(a, a));",
        "  a = _mm_max_ss(a, _mm_movehdup_ps(a));",
        "  return _mm_cvtss_f32(a);",
        "}",
        "",
        "// Linear 3-row/2-row panel packer eliminating 1x4 tails for all out >= 2.",
        "static inline void PackMat32(const float* src, int out, int in, std::vector<float>& dst) {",
        "  dst.resize(size_t(out) * size_t(in));",
        "  float* d = dst.data();",
        "  int o = 0;",
        "  for (; o + 3 <= out && (out - o != 4); o += 3) {",
        "    const float* s0 = src + size_t(o + 0) * size_t(in);",
        "    const float* s1 = src + size_t(o + 1) * size_t(in);",
        "    const float* s2 = src + size_t(o + 2) * size_t(in);",
        "    for (int k = 0; k < in; ++k) { *d++ = s0[k]; *d++ = s1[k]; *d++ = s2[k]; }",
        "  }",
        "  for (; o + 2 <= out; o += 2) {",
        "    const float* s0 = src + size_t(o + 0) * size_t(in);",
        "    const float* s1 = src + size_t(o + 1) * size_t(in);",
        "    for (int k = 0; k < in; ++k) { *d++ = s0[k]; *d++ = s1[k]; }",
        "  }",
        "  if (o < out) std::memcpy(d, src + size_t(o) * size_t(in), sizeof(float) * size_t(in));",
        "}",
        "",
        "// Zero-spill 3x4 / 2x4 (32-col) linear-packed AVX2+FMA GEMM microkernel.",
        "// Peak live YMMs = 12 accum + 3 weight broadcasts + 1 X load = 16 YMMs (0 spills!).",
        "template <bool Accum, bool HasBias, bool HasSrc, bool HasScale>",
        "static inline void GemmPacked32Core(const float* __restrict Wp, int out, int in,",
        "                                    const float* __restrict X, int Nw32, int Xs,",
        "                                    float* __restrict Y, int Ys,",
        "                                    const float* __restrict bias = nullptr,",
        "                                    const float* __restrict Src = nullptr,",
        "                                    const float* __restrict scale = nullptr) noexcept {",
        "  for (int c = 0; c < Nw32; c += 32) {",
        "    const float* wp = Wp;",
        "    int o = 0;",
        "    for (; o + 3 <= out && (out - o != 4); o += 3) {",
        "      float* y0 = Y + size_t(o + 0) * size_t(Ys) + c;",
        "      float* y1 = Y + size_t(o + 1) * size_t(Ys) + c;",
        "      float* y2 = Y + size_t(o + 2) * size_t(Ys) + c;",
        "      __m256 a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23;",
        "      if constexpr (Accum && !HasScale) {",
        "        a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16); a03 = _mm256_load_ps(y0 + 24);",
        "        a10 = _mm256_load_ps(y1 + 0); a11 = _mm256_load_ps(y1 + 8); a12 = _mm256_load_ps(y1 + 16); a13 = _mm256_load_ps(y1 + 24);",
        "        a20 = _mm256_load_ps(y2 + 0); a21 = _mm256_load_ps(y2 + 8); a22 = _mm256_load_ps(y2 + 16); a23 = _mm256_load_ps(y2 + 24);",
        "      } else if constexpr (HasBias) {",
        "        a00 = _mm256_set1_ps(bias[o + 0]); a01 = a00; a02 = a00; a03 = a00;",
        "        a10 = _mm256_set1_ps(bias[o + 1]); a11 = a10; a12 = a10; a13 = a10;",
        "        a20 = _mm256_set1_ps(bias[o + 2]); a21 = a20; a22 = a20; a23 = a20;",
        "      } else if constexpr (HasSrc) {",
        "        const float* s0 = Src + size_t(o + 0) * size_t(Ys) + c;",
        "        const float* s1 = Src + size_t(o + 1) * size_t(Ys) + c;",
        "        const float* s2 = Src + size_t(o + 2) * size_t(Ys) + c;",
        "        a00 = _mm256_load_ps(s0 + 0); a01 = _mm256_load_ps(s0 + 8); a02 = _mm256_load_ps(s0 + 16); a03 = _mm256_load_ps(s0 + 24);",
        "        a10 = _mm256_load_ps(s1 + 0); a11 = _mm256_load_ps(s1 + 8); a12 = _mm256_load_ps(s1 + 16); a13 = _mm256_load_ps(s1 + 24);",
        "        a20 = _mm256_load_ps(s2 + 0); a21 = _mm256_load_ps(s2 + 8); a22 = _mm256_load_ps(s2 + 16); a23 = _mm256_load_ps(s2 + 24);",
        "      } else {",
        "        a00 = a01 = a02 = a03 = _mm256_setzero_ps();",
        "        a10 = a11 = a12 = a13 = _mm256_setzero_ps();",
        "        a20 = a21 = a22 = a23 = _mm256_setzero_ps();",
        "      }",
        "      for (int k = 0; k < in; ++k) {",
        "        const float* xk = X + size_t(k) * size_t(Xs) + c;",
        "        const __m256 v0 = _mm256_broadcast_ss(wp + 0);",
        "        const __m256 v1 = _mm256_broadcast_ss(wp + 1);",
        "        const __m256 v2 = _mm256_broadcast_ss(wp + 2);",
        "        wp += 3;",
        "        __m256 x = _mm256_load_ps(xk + 0);",
        "        a00 = _mm256_fmadd_ps(v0, x, a00); a10 = _mm256_fmadd_ps(v1, x, a10); a20 = _mm256_fmadd_ps(v2, x, a20);",
        "        x = _mm256_load_ps(xk + 8);",
        "        a01 = _mm256_fmadd_ps(v0, x, a01); a11 = _mm256_fmadd_ps(v1, x, a11); a21 = _mm256_fmadd_ps(v2, x, a21);",
        "        x = _mm256_load_ps(xk + 16);",
        "        a02 = _mm256_fmadd_ps(v0, x, a02); a12 = _mm256_fmadd_ps(v1, x, a12); a22 = _mm256_fmadd_ps(v2, x, a22);",
        "        x = _mm256_load_ps(xk + 24);",
        "        a03 = _mm256_fmadd_ps(v0, x, a03); a13 = _mm256_fmadd_ps(v1, x, a13); a23 = _mm256_fmadd_ps(v2, x, a23);",
        "      }",
        "      if constexpr (HasScale) {",
        "        const __m256 sc0 = _mm256_set1_ps(scale[o + 0]);",
        "        _mm256_store_ps(y0 + 0,  _mm256_fmadd_ps(sc0, a00, _mm256_load_ps(y0 + 0)));",
        "        _mm256_store_ps(y0 + 8,  _mm256_fmadd_ps(sc0, a01, _mm256_load_ps(y0 + 8)));",
        "        _mm256_store_ps(y0 + 16, _mm256_fmadd_ps(sc0, a02, _mm256_load_ps(y0 + 16)));",
        "        _mm256_store_ps(y0 + 24, _mm256_fmadd_ps(sc0, a03, _mm256_load_ps(y0 + 24)));",
        "        const __m256 sc1 = _mm256_set1_ps(scale[o + 1]);",
        "        _mm256_store_ps(y1 + 0,  _mm256_fmadd_ps(sc1, a10, _mm256_load_ps(y1 + 0)));",
        "        _mm256_store_ps(y1 + 8,  _mm256_fmadd_ps(sc1, a11, _mm256_load_ps(y1 + 8)));",
        "        _mm256_store_ps(y1 + 16, _mm256_fmadd_ps(sc1, a12, _mm256_load_ps(y1 + 16)));",
        "        _mm256_store_ps(y1 + 24, _mm256_fmadd_ps(sc1, a13, _mm256_load_ps(y1 + 24)));",
        "        const __m256 sc2 = _mm256_set1_ps(scale[o + 2]);",
        "        _mm256_store_ps(y2 + 0,  _mm256_fmadd_ps(sc2, a20, _mm256_load_ps(y2 + 0)));",
        "        _mm256_store_ps(y2 + 8,  _mm256_fmadd_ps(sc2, a21, _mm256_load_ps(y2 + 8)));",
        "        _mm256_store_ps(y2 + 16, _mm256_fmadd_ps(sc2, a22, _mm256_load_ps(y2 + 16)));",
        "        _mm256_store_ps(y2 + 24, _mm256_fmadd_ps(sc2, a23, _mm256_load_ps(y2 + 24)));",
        "      } else {",
        "        _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);",
        "        _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);",
        "        _mm256_store_ps(y2 + 0, a20); _mm256_store_ps(y2 + 8, a21); _mm256_store_ps(y2 + 16, a22); _mm256_store_ps(y2 + 24, a23);",
        "      }",
        "    }",
        "    for (; o + 2 <= out; o += 2) {",
        "      float* y0 = Y + size_t(o + 0) * size_t(Ys) + c;",
        "      float* y1 = Y + size_t(o + 1) * size_t(Ys) + c;",
        "      __m256 a00, a01, a02, a03, a10, a11, a12, a13;",
        "      if constexpr (Accum && !HasScale) {",
        "        a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16); a03 = _mm256_load_ps(y0 + 24);",
        "        a10 = _mm256_load_ps(y1 + 0); a11 = _mm256_load_ps(y1 + 8); a12 = _mm256_load_ps(y1 + 16); a13 = _mm256_load_ps(y1 + 24);",
        "      } else if constexpr (HasBias) {",
        "        a00 = _mm256_set1_ps(bias[o + 0]); a01 = a00; a02 = a00; a03 = a00;",
        "        a10 = _mm256_set1_ps(bias[o + 1]); a11 = a10; a12 = a10; a13 = a10;",
        "      } else if constexpr (HasSrc) {",
        "        const float* s0 = Src + size_t(o + 0) * size_t(Ys) + c;",
        "        const float* s1 = Src + size_t(o + 1) * size_t(Ys) + c;",
        "        a00 = _mm256_load_ps(s0 + 0); a01 = _mm256_load_ps(s0 + 8); a02 = _mm256_load_ps(s0 + 16); a03 = _mm256_load_ps(s0 + 24);",
        "        a10 = _mm256_load_ps(s1 + 0); a11 = _mm256_load_ps(s1 + 8); a12 = _mm256_load_ps(s1 + 16); a13 = _mm256_load_ps(s1 + 24);",
        "      } else {",
        "        a00 = a01 = a02 = a03 = a10 = a11 = a12 = a13 = _mm256_setzero_ps();",
        "      }",
        "      for (int k = 0; k < in; ++k) {",
        "        const float* xk = X + size_t(k) * size_t(Xs) + c;",
        "        const __m256 x0 = _mm256_load_ps(xk + 0), x1 = _mm256_load_ps(xk + 8);",
        "        const __m256 x2 = _mm256_load_ps(xk + 16), x3 = _mm256_load_ps(xk + 24);",
        "        const __m256 v0 = _mm256_broadcast_ss(wp + 0), v1 = _mm256_broadcast_ss(wp + 1);",
        "        wp += 2;",
        "        a00 = _mm256_fmadd_ps(v0, x0, a00); a01 = _mm256_fmadd_ps(v0, x1, a01); a02 = _mm256_fmadd_ps(v0, x2, a02); a03 = _mm256_fmadd_ps(v0, x3, a03);",
        "        a10 = _mm256_fmadd_ps(v1, x0, a10); a11 = _mm256_fmadd_ps(v1, x1, a11); a12 = _mm256_fmadd_ps(v1, x2, a12); a13 = _mm256_fmadd_ps(v1, x3, a13);",
        "      }",
        "      if constexpr (HasScale) {",
        "        const __m256 sc0 = _mm256_set1_ps(scale[o + 0]);",
        "        _mm256_store_ps(y0 + 0,  _mm256_fmadd_ps(sc0, a00, _mm256_load_ps(y0 + 0)));",
        "        _mm256_store_ps(y0 + 8,  _mm256_fmadd_ps(sc0, a01, _mm256_load_ps(y0 + 8)));",
        "        _mm256_store_ps(y0 + 16, _mm256_fmadd_ps(sc0, a02, _mm256_load_ps(y0 + 16)));",
        "        _mm256_store_ps(y0 + 24, _mm256_fmadd_ps(sc0, a03, _mm256_load_ps(y0 + 24)));",
        "        const __m256 sc1 = _mm256_set1_ps(scale[o + 1]);",
        "        _mm256_store_ps(y1 + 0,  _mm256_fmadd_ps(sc1, a10, _mm256_load_ps(y1 + 0)));",
        "        _mm256_store_ps(y1 + 8,  _mm256_fmadd_ps(sc1, a11, _mm256_load_ps(y1 + 8)));",
        "        _mm256_store_ps(y1 + 16, _mm256_fmadd_ps(sc1, a12, _mm256_load_ps(y1 + 16)));",
        "        _mm256_store_ps(y1 + 24, _mm256_fmadd_ps(sc1, a13, _mm256_load_ps(y1 + 24)));",
        "      } else {",
        "        _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);",
        "        _mm256_store_ps(y1 + 0, a10); _mm256_store_ps(y1 + 8, a11); _mm256_store_ps(y1 + 16, a12); _mm256_store_ps(y1 + 24, a13);",
        "      }",
        "    }",
        "    for (; o < out; ++o) {",
        "      float* y0 = Y + size_t(o) * size_t(Ys) + c;",
        "      __m256 a00, a01, a02, a03;",
        "      if constexpr (Accum && !HasScale) {",
        "        a00 = _mm256_load_ps(y0 + 0); a01 = _mm256_load_ps(y0 + 8); a02 = _mm256_load_ps(y0 + 16); a03 = _mm256_load_ps(y0 + 24);",
        "      } else if constexpr (HasBias) {",
        "        a00 = _mm256_set1_ps(bias[o]); a01 = a00; a02 = a00; a03 = a00;",
        "      } else if constexpr (HasSrc) {",
        "        const float* s0 = Src + size_t(o) * size_t(Ys) + c;",
        "        a00 = _mm256_load_ps(s0 + 0); a01 = _mm256_load_ps(s0 + 8); a02 = _mm256_load_ps(s0 + 16); a03 = _mm256_load_ps(s0 + 24);",
        "      } else {",
        "        a00 = a01 = a02 = a03 = _mm256_setzero_ps();",
        "      }",
        "      for (int k = 0; k < in; ++k) {",
        "        const float* xk = X + size_t(k) * size_t(Xs) + c;",
        "        const __m256 v0 = _mm256_broadcast_ss(wp++);",
        "        a00 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 0), a00);",
        "        a01 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 8), a01);",
        "        a02 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 16), a02);",
        "        a03 = _mm256_fmadd_ps(v0, _mm256_load_ps(xk + 24), a03);",
        "      }",
        "      if constexpr (HasScale) {",
        "        const __m256 sc0 = _mm256_set1_ps(scale[o]);",
        "        _mm256_store_ps(y0 + 0,  _mm256_fmadd_ps(sc0, a00, _mm256_load_ps(y0 + 0)));",
        "        _mm256_store_ps(y0 + 8,  _mm256_fmadd_ps(sc0, a01, _mm256_load_ps(y0 + 8)));",
        "        _mm256_store_ps(y0 + 16, _mm256_fmadd_ps(sc0, a02, _mm256_load_ps(y0 + 16)));",
        "        _mm256_store_ps(y0 + 24, _mm256_fmadd_ps(sc0, a03, _mm256_load_ps(y0 + 24)));",
        "      } else {",
        "        _mm256_store_ps(y0 + 0, a00); _mm256_store_ps(y0 + 8, a01); _mm256_store_ps(y0 + 16, a02); _mm256_store_ps(y0 + 24, a03);",
        "      }",
        "    }",
        "  }",
        "}",
        "",
        "// AVX-VNNI (vpdpbusd) W8A8 microkernel for planner-certified vnni_eligible_ops.",
        "static inline void GemmVnniW8A8(const int8_t* __restrict W_i8, const float* __restrict W_sc,",
        "                                const int32_t* __restrict W_csum, int out, int in_pad4,",
        "                                const uint8_t* __restrict X_u8, const float* __restrict X_sc,",
        "                                int N, int Ys, float* __restrict Y, bool accum = false) noexcept {",
        "#if defined(__AVXVNNI__)",
        "  for (int i = 0; i < N; ++i) {",
        "    const uint8_t* xi = X_u8 + size_t(i) * size_t(in_pad4);",
        "    const float xsc = X_sc[i];",
        "    for (int o = 0; o < out; ++o) {",
        "      const int8_t* wo = W_i8 + size_t(o) * size_t(in_pad4);",
        "      __m256i acc = _mm256_setzero_si256();",
        "      int k = 0;",
        "      for (; k + 32 <= in_pad4; k += 32) {",
        "        acc = _mm256_dpbusd_epi32(acc, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xi + k)),",
        "                                  _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wo + k)));",
        "      }",
        "      __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));",
        "      s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(1, 0, 3, 2)));",
        "      s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, _MM_SHUFFLE(2, 3, 0, 1)));",
        "      int32_t dot = _mm_cvtsi128_si32(s128);",
        "      for (; k < in_pad4; ++k) dot += int32_t(xi[k]) * int32_t(wo[k]);",
        "      const float val = float(dot - 128 * W_csum[o]) * (W_sc[o] * xsc);",
        "      float& dst = Y[size_t(o) * size_t(Ys) + size_t(i)];",
        "      dst = accum ? (dst + val) : val;",
        "    }",
        "  }",
        "#else",
        "  for (int i = 0; i < N; ++i) {",
        "    const uint8_t* xi = X_u8 + size_t(i) * size_t(in_pad4);",
        "    const float xsc = X_sc[i];",
        "    for (int o = 0; o < out; ++o) {",
        "      const int8_t* wo = W_i8 + size_t(o) * size_t(in_pad4);",
        "      int32_t dot = 0;",
        "      for (int k = 0; k < in_pad4; ++k) dot += int32_t(xi[k]) * int32_t(wo[k]);",
        "      const float val = float(dot - 128 * W_csum[o]) * (W_sc[o] * xsc);",
        "      float& dst = Y[size_t(o) * size_t(Ys) + size_t(i)];",
        "      dst = accum ? (dst + val) : val;",
        "    }",
        "  }",
        "#endif",
        "}",
        "",
        "template <bool ApplySilu>",
        "static inline void RmsNormAvx2(const float* __restrict X, const float* __restrict g,",
        "                               int Ch, int Nw32, int Np, float* __restrict Y) noexcept {",
        "  const __m256 inv_ch = _mm256_set1_ps(1.0f / float(Ch));",
        "  const __m256 eps = _mm256_set1_ps(1e-6f);",
        "  for (int c = 0; c < Nw32; c += 32) {",
        "    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;",
        "    for (int ch = 0; ch < Ch; ++ch) {",
        "      const float* xp = X + size_t(ch) * size_t(Np) + c;",
        "      __m256 v = _mm256_load_ps(xp + 0);  s0 = _mm256_fmadd_ps(v, v, s0);",
        "      v = _mm256_load_ps(xp + 8);         s1 = _mm256_fmadd_ps(v, v, s1);",
        "      v = _mm256_load_ps(xp + 16);        s2 = _mm256_fmadd_ps(v, v, s2);",
        "      v = _mm256_load_ps(xp + 24);        s3 = _mm256_fmadd_ps(v, v, s3);",
        "    }",
        "    const __m256 i0 = RsqrtNr256(_mm256_fmadd_ps(s0, inv_ch, eps));",
        "    const __m256 i1 = RsqrtNr256(_mm256_fmadd_ps(s1, inv_ch, eps));",
        "    const __m256 i2 = RsqrtNr256(_mm256_fmadd_ps(s2, inv_ch, eps));",
        "    const __m256 i3 = RsqrtNr256(_mm256_fmadd_ps(s3, inv_ch, eps));",
        "    if constexpr (ApplySilu) {",
        "      alignas(32) float iv[32];",
        "      _mm256_store_ps(iv + 0, i0); _mm256_store_ps(iv + 8, i1);",
        "      _mm256_store_ps(iv + 16, i2); _mm256_store_ps(iv + 24, i3);",
        "      for (int ch = 0; ch < Ch; ++ch) {",
        "        const float* xp = X + size_t(ch) * size_t(Np) + c;",
        "        float* yp = Y + size_t(ch) * size_t(Np) + c;",
        "        const __m256 gv = _mm256_set1_ps(g[ch]);",
        "        __m256 o0, o1;",
        "        SiluPair256(_mm256_mul_ps(_mm256_load_ps(xp + 0),  _mm256_mul_ps(_mm256_load_ps(iv + 0),  gv)),",
        "                    _mm256_mul_ps(_mm256_load_ps(xp + 8),  _mm256_mul_ps(_mm256_load_ps(iv + 8),  gv)), o0, o1);",
        "        _mm256_store_ps(yp + 0, o0); _mm256_store_ps(yp + 8, o1);",
        "        SiluPair256(_mm256_mul_ps(_mm256_load_ps(xp + 16), _mm256_mul_ps(_mm256_load_ps(iv + 16), gv)),",
        "                    _mm256_mul_ps(_mm256_load_ps(xp + 24), _mm256_mul_ps(_mm256_load_ps(iv + 24), gv)), o0, o1);",
        "        _mm256_store_ps(yp + 16, o0); _mm256_store_ps(yp + 24, o1);",
        "      }",
        "    } else {",
        "      for (int ch = 0; ch < Ch; ++ch) {",
        "        const float* xp = X + size_t(ch) * size_t(Np) + c;",
        "        float* yp = Y + size_t(ch) * size_t(Np) + c;",
        "        const __m256 gv = _mm256_set1_ps(g[ch]);",
        "        _mm256_store_ps(yp + 0,  _mm256_mul_ps(_mm256_load_ps(xp + 0),  _mm256_mul_ps(i0, gv)));",
        "        _mm256_store_ps(yp + 8,  _mm256_mul_ps(_mm256_load_ps(xp + 8),  _mm256_mul_ps(i1, gv)));",
        "        _mm256_store_ps(yp + 16, _mm256_mul_ps(_mm256_load_ps(xp + 16), _mm256_mul_ps(i2, gv)));",
        "        _mm256_store_ps(yp + 24, _mm256_mul_ps(_mm256_load_ps(xp + 24), _mm256_mul_ps(i3, gv)));",
        "      }",
        "    }",
        "  }",
        "}",
        "",
        "static inline void SiluInplaceAvx2(float* __restrict X, int Ch, int Nw32, int Np) noexcept {",
        "  for (int ch = 0; ch < Ch; ++ch) {",
        "    float* xp = X + size_t(ch) * size_t(Np);",
        "    for (int i = 0; i < Nw32; i += 16) {",
        "      __m256 o0, o1;",
        "      SiluPair256(_mm256_load_ps(xp + i), _mm256_load_ps(xp + i + 8), o0, o1);",
        "      _mm256_store_ps(xp + i, o0); _mm256_store_ps(xp + i + 8, o1);",
        "    }",
        "  }",
        "}",
        "",
        "template <bool WithMax>",
        "static inline void GlobalPoolAvx2(const float* __restrict H, int Ch, int N, int Np, float* __restrict out) noexcept {",
        "  const float inv_n = 1.0f / float(N);",
        "  const int n8 = N & ~7;",
        "  for (int ch = 0; ch < Ch; ++ch) {",
        "    const float* hp = H + size_t(ch) * size_t(Np);",
        "    __m256 sv = _mm256_setzero_ps(), mv = _mm256_set1_ps(-1e30f);",
        "    for (int i = 0; i < n8; i += 8) {",
        "      const __m256 v = _mm256_load_ps(hp + i);",
        "      sv = _mm256_add_ps(sv, v);",
        "      if constexpr (WithMax) mv = _mm256_max_ps(mv, v);",
        "    }",
        "    float s = HSum256(sv), mx = WithMax ? HMax256(mv) : 0.0f;",
        "    for (int i = n8; i < N; ++i) {",
        "      const float x = hp[i]; s += x;",
        "      if constexpr (WithMax) { if (x > mx) mx = x; }",
        "    }",
        "    const float mu = s * inv_n;",
        "    const __m256 muv = _mm256_set1_ps(mu);",
        "    __m256 vv = _mm256_setzero_ps();",
        "    for (int i = 0; i < n8; i += 8) {",
        "      const __m256 d = _mm256_sub_ps(_mm256_load_ps(hp + i), muv);",
        "      vv = _mm256_fmadd_ps(d, d, vv);",
        "    }",
        "    float vs = HSum256(vv);",
        "    for (int i = n8; i < N; ++i) { const float d = hp[i] - mu; vs += d * d; }",
        "    out[ch] = mu;",
        "    out[Ch + ch] = std::sqrt(vs * inv_n + 1e-6f);",
        "    if constexpr (WithMax) out[2 * Ch + ch] = mx;",
        "  }",
        "}",
        "",
        "static inline float DotAvx2(const float* __restrict a, const float* __restrict b, int n) noexcept {",
        "  __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();",
        "  int i = 0;",
        "  for (; i + 16 <= n; i += 16) {",
        "    s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     s0);",
        "    s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);",
        "  }",
        "  for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);",
        "  float acc = HSum256(_mm256_add_ps(s0, s1));",
        "  for (; i < n; ++i) acc += a[i] * b[i];",
        "  return acc;",
        "}",
        "",
        "template <bool ApplySilu>",
        "static inline void MatVecBiasAvx2(const float* __restrict W, const float* __restrict bias,",
        "                                  int out, int in, const float* __restrict x, float* __restrict y) noexcept {",
        "  for (int o = 0; o < out; ++o) {",
        "    const float v = DotAvx2(W + size_t(o) * size_t(in), x, in) + (bias ? bias[o] : 0.0f);",
        "    if constexpr (ApplySilu) y[o] = v / (1.0f + std::exp(-v));",
        "    else                     y[o] = v;",
        "  }",
        "}",
        "",
        "// Table-driven general hexagonal im2col for ANY tap table (r=1 7-tap, r=2 19-tap, or 6-tap 2-bridge!).",
        "template <int kTaps>",
        "static inline void HexIm2ColGenericAvx2(const float* __restrict X, int Ch, int R, int C,",
        "                                        int Nw32, int Np, const int dr[kTaps], const int dc[kTaps],",
        "                                        float* __restrict Col) noexcept {",
        "  const int N = R * C;",
        "  for (int tap = 0; tap < kTaps; ++tap) {",
        "    const int d_r = dr[tap], d_c = dc[tap];",
        "    for (int ch = 0; ch < Ch; ++ch) {",
        "      const float* xp = X + size_t(ch) * size_t(Np);",
        "      float* dst = Col + size_t(tap * Ch + ch) * size_t(Np);",
        "      if (d_r == 0 && d_c == 0) {",
        "        std::memcpy(dst, xp, sizeof(float) * size_t(Nw32));",
        "        continue;",
        "      }",
        "      for (int r = 0; r < R; ++r) {",
        "        const int sr = r + d_r;",
        "        float* out_r = dst + size_t(r * C);",
        "        if (sr < 0 || sr >= R) {",
        "          std::memset(out_r, 0, sizeof(float) * size_t(C));",
        "          continue;",
        "        }",
        "        const float* in_r = xp + size_t(sr * C);",
        "        for (int c = 0; c < C; ++c) {",
        "          const int sc = c + d_c;",
        "          out_r[c] = (sc >= 0 && sc < C) ? in_r[sc] : 0.0f;",
        "        }",
        "      }",
        "      for (int sq = N; sq < Nw32; ++sq) dst[sq] = 0.0f;",
        "    }",
        "  }",
        "}",
        "",
        "// Table-driven general depthwise hex stencil (r=1 or r=2 2-bridge) with explicit orbit/sign maps.",
        "template <int kTaps, int kOrbits>",
        "static inline void HexDepthwiseOrbitAvx2(const float* __restrict X, const float* __restrict W_orb,",
        "                                         int Ch, int R, int C, int Nw32, int Np,",
        "                                         const int dr[kTaps], const int dc[kTaps],",
        "                                         const int orb[kTaps], const float sgn[kTaps],",
        "                                         float* __restrict Y, bool accum = false) noexcept {",
        "  const int N = R * C;",
        "  for (int ch = 0; ch < Ch; ++ch) {",
        "    const float* xp = X + size_t(ch) * size_t(Np);",
        "    const float* wc = W_orb + size_t(ch) * size_t(kOrbits);",
        "    float* yp = Y + size_t(ch) * size_t(Np);",
        "    for (int r = 0; r < R; ++r) {",
        "      for (int c = 0; c < C; ++c) {",
        "        float acc = accum ? yp[r * C + c] : 0.0f;",
        "        for (int t = 0; t < kTaps; ++t) {",
        "          const int sr = r + dr[t], sc = c + dc[t];",
        "          if (sr >= 0 && sr < R && sc >= 0 && sc < C) {",
        "            acc += (xp[sr * C + sc] * sgn[t]) * wc[orb[t]];",
        "          }",
        "        }",
        "        yp[r * C + c] = acc;",
        "      }",
        "    }",
        "    for (int sq = N; sq < Nw32; ++sq) yp[sq] = 0.0f;",
        "  }",
        "}",
        "",
        "// General MULTI_ANCHOR_SKIP primitive: dst = dst + gate * anchor (or (1-a)*dst + a*anchor).",
        "static inline void MultiAnchorSkipAvx2(float* __restrict dst, const float* __restrict anc,",
        "                                       const float* __restrict gate, int Ch, int Nw32, int Np,",
        "                                       bool lerp_mode) noexcept {",
        "  for (int ch = 0; ch < Ch; ++ch) {",
        "    float* dp = dst + size_t(ch) * size_t(Np);",
        "    const float* ap = anc + size_t(ch) * size_t(Np);",
        "    const __m256 gv = _mm256_set1_ps(gate[ch]);",
        "    if (lerp_mode) {",
        "      for (int c = 0; c < Nw32; c += 32) {",
        "        for (int off = 0; off < 32; off += 8) {",
        "          const __m256 xv = _mm256_load_ps(dp + c + off);",
        "          const __m256 av = _mm256_load_ps(ap + c + off);",
        "          _mm256_store_ps(dp + c + off, _mm256_fmadd_ps(gv, _mm256_sub_ps(av, xv), xv));",
        "        }",
        "      }",
        "    } else {",
        "      for (int c = 0; c < Nw32; c += 32) {",
        "        for (int off = 0; off < 32; off += 8) {",
        "          const __m256 xv = _mm256_load_ps(dp + c + off);",
        "          const __m256 av = _mm256_load_ps(ap + c + off);",
        "          _mm256_store_ps(dp + c + off, _mm256_fmadd_ps(gv, av, xv));",
        "        }",
        "      }",
        "    }",
        "  }",
        "}",
        "",
    ])
    _ = enable_vnni


def _v3_emit_b128_katahex_engine(L: List[str], plan: Dict[str, Any], val_info: Dict[str, Any]) -> None:
    """Emit complete plan-driven AVX2/FMA/VNNI engine for a B128-style graph (e.g. KataHex-128k)."""
    ops = val_info["ops"]
    w_by_name = val_info["weights_by_name"]
    live_weights = val_info["live_weights"]

    # Derive exact dimensions purely from plan graph_ir & weight_manifest (ZERO hardcoded constants!)
    stem_op = next(op for op in ops if op["op"] == "HEX_STENCIL_R1" and op["id"].startswith("stem"))
    stem_offsets = stem_op["attrs"]["offsets"]
    n_taps = len(stem_offsets)
    stem_w = w_by_name[stem_op["weights"][0]]
    C = int(stem_w["rows"])
    C_in = int(stem_w["cols"]) // n_taps

    rd_op = next(op for op in ops if op["op"] == "READOUT_HEAD")
    C_pol = int(rd_op["attrs"].get("C_pol", w_by_name["rd_W_ps"]["rows"]))
    C_val = int(rd_op["attrs"].get("C_val", w_by_name["rd_W_v1"]["rows"]))

    # Group trunk ops by stage_idx directly from graph_ir.ops
    blk_ids = sorted({int(op["stage_idx"]) for op in ops if int(op.get("stage_idx", -1)) >= 0})
    n_blocks = len(blk_ids)
    first_in = next(op for op in ops if op["op"] == "MIXED_QUANT_MATMUL" and int(op.get("stage_idx", -1)) == blk_ids[0])
    C_mid = int(w_by_name[first_in["weights"][1]]["rows"])
    gp_ops = [op for op in ops if op["op"] == "GLOBAL_POOL_SE"]
    C_gp = int(gp_ops[0]["attrs"]["C_gpool"]) if gp_ops else 0
    gpool_mask = 0
    for op in gp_ops:
        gpool_mask |= (1 << int(op["stage_idx"]))

    dr_s = ", ".join(str(int(o[0])) for o in stem_offsets)
    dc_s = ", ".join(str(int(o[1])) for o in stem_offsets)

    L.extend([
        f"static constexpr int kTrunkC      = {C};",
        f"static constexpr int kInCh        = {C_in};",
        f"static constexpr int kHexTaps     = {n_taps};",
        f"static constexpr int kNumBlocks   = {n_blocks};",
        f"static constexpr int kMidC        = {C_mid};",
        f"static constexpr int kGpoolC      = {C_gp};",
        f"static constexpr int kGpoolMask   = {gpool_mask};",
        f"static constexpr int kPolC        = {C_pol};",
        f"static constexpr int kValC        = {C_val};",
        f"static constexpr int kTapDR[{n_taps}] = {{ {dr_s} }};",
        f"static constexpr int kTapDC[{n_taps}] = {{ {dc_s} }};",
        "",
        "struct WeightBank {",
        "  int n_payload_bytes = 0;",
        "  int n_disk_bytes = 0;",
        "  std::vector<std::vector<float>> raw;",
        "  std::vector<float> stem_W32;",
        "  struct BlockPacked {",
        "    bool has_gp = false;",
        "    const float *g0 = nullptr, *g1 = nullptr, *g2 = nullptr, *g3 = nullptr, *ls = nullptr;",
        "    const float *W_g2m = nullptr, *b_g2m = nullptr;",
        "    std::vector<float> W_in32, W_c1_32, W_cg32, W_c2_32, W_out_s32;",
        "  };",
        "  std::vector<BlockPacked> blocks;",
        "  std::vector<float> rd_W_ps32;",
        "  const float *stem_b = nullptr;",
        "  const float *rd_gf = nullptr, *rd_W_pg = nullptr, *rd_b_pg = nullptr;",
        "  const float *rd_W_pg2 = nullptr, *rd_b_ps = nullptr, *rd_w_pol = nullptr;",
        "  const float *rd_W_v1 = nullptr, *rd_b_v1 = nullptr, *rd_w_val = nullptr, *rd_w_mar = nullptr;",
        "  float rd_b_pol = 0.0f, rd_b_val = 0.0f, rd_b_mar = 0.0f;",
        "",
        "  // Load any B128 binary following the planner's exact `weight_manifest` order & LUTs.",
        "  void LoadB128(const std::string& path) {",
        "    std::ifstream f(path, std::ios::binary);",
        "    if (!f) throw std::runtime_error(\"spinor_v3_avx2: cannot open \" + path);",
        "    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());",
        "    if (buf.size() < 64 || std::memcmp(buf.data(), \"B128\\0\\0\\0\\0\", 8) != 0)",
        "      throw std::runtime_error(\"spinor_v3_avx2: bad B128 magic in \" + path);",
        "    n_disk_bytes = int(buf.size());",
        "    uint32_t ver = 0, arch = 0, quant = 0, nf4_g = 0, n_tens = 0;",
        "    std::memcpy(&ver, buf.data() + 8, 4);",
        "    std::memcpy(&arch, buf.data() + 12, 4);",
        "    std::memcpy(&quant, buf.data() + 16, 4);",
        "    std::memcpy(&nf4_g, buf.data() + 20, 4);",
        "    std::memcpy(&n_tens, buf.data() + 24, 4);",
        f"    if (ver != 1u || int(n_tens) != {len(live_weights)})",
        "      throw std::runtime_error(\"spinor_v3_avx2: B128 header tensor count mismatch\");",
        "    (void)arch; (void)quant;",
        "    size_t off = 64;",
        "    n_payload_bytes = 0;",
        f"    raw.resize({len(live_weights)});",
        "    auto read_t = [&](size_t idx, size_t expect_n) {",
        "      uint32_t kind = 0, rows = 0, cols = 0;",
        "      std::memcpy(&kind, buf.data() + off, 4); off += 4;",
        "      std::memcpy(&rows, buf.data() + off, 4); off += 4;",
        "      std::memcpy(&cols, buf.data() + off, 4); off += 4;",
        "      const size_t n = size_t(rows) * size_t(cols);",
        "      if (n != expect_n) throw std::runtime_error(\"spinor_v3_avx2: tensor size mismatch\");",
        "      raw[idx].resize(n);",
        "      if (kind == 0u) {",
        "        std::memcpy(raw[idx].data(), buf.data() + off, n * 4); off += n * 4; n_payload_bytes += int(n * 4);",
        "      } else if (kind == 2u) {",
        "        const uint16_t* hp = reinterpret_cast<const uint16_t*>(buf.data() + off);",
        "        for (size_t i = 0; i < n; ++i) raw[idx][i] = Fp16BitsToF32(hp[i]);",
        "        off += n * 2; n_payload_bytes += int(n * 2);",
        "      } else if (kind == 1u) {",
        "        const uint16_t* sh = reinterpret_cast<const uint16_t*>(buf.data() + off); off += size_t(rows) * 2;",
        "        const int8_t* qp = reinterpret_cast<const int8_t*>(buf.data() + off); off += n;",
        "        for (uint32_t r = 0; r < rows; ++r) {",
        "          const float s = Fp16BitsToF32(sh[r]);",
        "          for (uint32_t c = 0; c < cols; ++c) raw[idx][size_t(r) * cols + c] = float(qp[size_t(r) * cols + c]) * s;",
        "        }",
        "        n_payload_bytes += int(size_t(rows) * 2 + n);",
        "      } else if (kind == 3u) {",
        "        const size_t g = nf4_g ? size_t(nf4_g) : 32u;",
        "        const size_t ng = n / g;",
        "        const uint16_t* sh = reinterpret_cast<const uint16_t*>(buf.data() + off); off += ng * 2;",
        "        const uint8_t* pk = buf.data() + off; off += n / 2;",
        "        DequantNf4Group(sh, pk, n, g, kLut_nf4_g32, raw[idx].data());",
        "        n_payload_bytes += int(ng * 2 + n / 2);",
        "      } else if (kind == 4u) {",
        "        const size_t g = 16u, ng = n / g, nb = (3u * n + 7u) / 8u;",
        "        const uint16_t* sh = reinterpret_cast<const uint16_t*>(buf.data() + off); off += ng * 2;",
        "        const uint8_t* pk = buf.data() + off; off += nb;",
        "        DequantNf3Group(sh, pk, n, g, kLut_nf3_g16, raw[idx].data());",
        "        n_payload_bytes += int(ng * 2 + nb);",
        "      } else {",
        "        throw std::runtime_error(\"spinor_v3_avx2: unknown tensor kind\");",
        "      }",
        "    };",
    ])
    w_idx_map: Dict[str, int] = {}
    for idx, w in enumerate(live_weights):
        w_idx_map[str(w["name"])] = idx
        n_el = int(w["rows"]) * int(w["cols"])
        L.append(f"    read_t({idx}u, {n_el}u);  // {w['name']} [{w['rows']}x{w['cols']}] {w['quant']}")

    L.extend([
        "    if (off != buf.size()) throw std::runtime_error(\"spinor_v3_avx2: trailing bytes in B128\");",
        f"    PackMat32(raw[{w_idx_map['stem_W']}].data(), kTrunkC, kHexTaps * kInCh, stem_W32);",
        f"    stem_b = raw[{w_idx_map['stem_b']}].data();",
        "    blocks.resize(kNumBlocks);",
    ])
    for bi, b in enumerate(blk_ids):
        p = f"b{b}_"
        has_gp = ((gpool_mask >> b) & 1) != 0
        L.append(f"    {{ auto& bk = blocks[{bi}]; bk.has_gp = {'true' if has_gp else 'false'};")
        L.append(f"      bk.g0 = raw[{w_idx_map[p+'g0']}].data(); bk.g1 = raw[{w_idx_map[p+'g1']}].data();")
        L.append(f"      bk.g2 = raw[{w_idx_map[p+'g2']}].data(); bk.g3 = raw[{w_idx_map[p+'g3']}].data();")
        L.append(f"      bk.ls = raw[{w_idx_map[p+'ls']}].data();")
        L.append(f"      PackMat32(raw[{w_idx_map[p+'W_in']}].data(), kMidC, kTrunkC, bk.W_in32);")
        L.append(f"      PackMat32(raw[{w_idx_map[p+'W_c1']}].data(), kMidC, kHexTaps * kMidC, bk.W_c1_32);")
        L.append(f"      PackMat32(raw[{w_idx_map[p+'W_c2']}].data(), kMidC, kHexTaps * kMidC, bk.W_c2_32);")
        if has_gp:
            L.append(f"      PackMat32(raw[{w_idx_map[p+'W_cg']}].data(), kGpoolC, kMidC, bk.W_cg32);")
            L.append(f"      bk.W_g2m = raw[{w_idx_map[p+'W_g2m']}].data(); bk.b_g2m = raw[{w_idx_map[p+'b_g2m']}].data();")
        L.append(f"      std::vector<float> wo_s(size_t(kTrunkC) * size_t(kMidC));")
        L.append(f"      const float* wo = raw[{w_idx_map[p+'W_out']}].data();")
        L.append(f"      for (int o = 0; o < kTrunkC; ++o) for (int k = 0; k < kMidC; ++k) wo_s[size_t(o)*kMidC + k] = wo[size_t(o)*kMidC + k] * bk.ls[o];")
        L.append(f"      PackMat32(wo_s.data(), kTrunkC, kMidC, bk.W_out_s32);")
        L.append("    }")

    L.extend([
        f"    rd_gf    = raw[{w_idx_map['rd_gf']}].data();",
        f"    rd_W_pg  = raw[{w_idx_map['rd_W_pg']}].data();",
        f"    rd_b_pg  = raw[{w_idx_map['rd_b_pg']}].data();",
        f"    rd_W_pg2 = raw[{w_idx_map['rd_W_pg2']}].data();",
        f"    PackMat32(raw[{w_idx_map['rd_W_ps']}].data(), kPolC, kTrunkC, rd_W_ps32);",
        f"    rd_b_ps  = raw[{w_idx_map['rd_b_ps']}].data();",
        f"    rd_w_pol = raw[{w_idx_map['rd_w_pol']}].data();",
        f"    rd_b_pol = raw[{w_idx_map['rd_b_pol']}][0];",
        f"    rd_W_v1  = raw[{w_idx_map['rd_W_v1']}].data();",
        f"    rd_b_v1  = raw[{w_idx_map['rd_b_v1']}].data();",
        f"    rd_w_val = raw[{w_idx_map['rd_w_val']}].data();",
        f"    rd_b_val = raw[{w_idx_map['rd_b_val']}][0];",
        f"    rd_w_mar = raw[{w_idx_map['rd_w_mar']}].data();",
        f"    rd_b_mar = raw[{w_idx_map['rd_b_mar']}][0];",
        "  }",
        "};",
        "",
        "class CompiledEvaluator {",
        " public:",
        "  CompiledEvaluator(const WeightBank& wb, int R = kBoardR, int C = kBoardC)",
        "      : wb_(wb), R_(R), C_(C), N_(R * C), Nw32_((R * C + 31) & ~31),",
        "        Np_((((R * C + 31) & ~31) & 16) ? ((R * C + 31) & ~31) : (((R * C + 31) & ~31) + 16)) {",
        "    x_in_ = Alloc64(size_t(kInCh) * Np_);",
        "    x_    = Alloc64(size_t(kTrunkC) * Np_);",
        "    ba_   = Alloc64(size_t(kTrunkC) * Np_);",
        "    km_   = Alloc64(size_t(kMidC) * Np_);",
        "    ku_   = Alloc64(size_t(kMidC) * Np_);",
        "    ka_   = Alloc64(size_t(kMidC) * Np_);",
        "    kcg_  = Alloc64(size_t(std::max(1, kGpoolC)) * Np_);",
        "    ps_   = Alloc64(size_t(kPolC) * Np_);",
        "    col_  = Alloc64(size_t(kHexTaps * std::max(kInCh, kMidC)) * Np_);",
        "    border_.assign(size_t(4) * Np_, 0.0f);",
        "    for (int r = 0; r < R_; ++r) for (int c = 0; c < C_; ++c) {",
        "      const int sq = r * C_ + c;",
        "      border_[size_t(0) * Np_ + sq] = (r == 0) ? 1.0f : 0.0f;",
        "      border_[size_t(1) * Np_ + sq] = (r == R_ - 1) ? 1.0f : 0.0f;",
        "      border_[size_t(2) * Np_ + sq] = (c == 0) ? 1.0f : 0.0f;",
        "      border_[size_t(3) * Np_ + sq] = (c == C_ - 1) ? 1.0f : 0.0f;",
        "    }",
        "  }",
        "  ~CompiledEvaluator() {",
        "    std::free(x_in_); std::free(x_); std::free(ba_); std::free(km_);",
        "    std::free(ku_); std::free(ka_); std::free(kcg_); std::free(ps_); std::free(col_);",
        "  }",
        "  CompiledEvaluator(const CompiledEvaluator&) = delete;",
        "  CompiledEvaluator& operator=(const CompiledEvaluator&) = delete;",
        "",
        "  void Eval(const uint8_t* ct, float* logits_out, float* val_out, float* mar_out = nullptr) noexcept {",
        "    float* p0 = x_in_; float* p1 = x_in_ + Np_; float* p2 = x_in_ + 2 * Np_; float* p3 = x_in_ + 3 * Np_;",
        "    for (int sq = 0; sq < N_; ++sq) {",
        "      const uint8_t v = ct[sq];",
        "      p0[sq] = (v == 0) ? 1.0f : 0.0f; p1[sq] = (v == 1) ? 1.0f : 0.0f; p2[sq] = (v == 2) ? 1.0f : 0.0f; p3[sq] = 1.0f;",
        "    }",
        "    for (int sq = N_; sq < Nw32_; ++sq) { p0[sq] = p1[sq] = p2[sq] = p3[sq] = 0.0f; }",
        "    std::memcpy(x_in_ + 4 * Np_, border_.data(), sizeof(float) * 4u * size_t(Np_));",
        "    // Stem: HEX_STENCIL_R1 + MIXED_QUANT_MATMUL (fused bias)",
        "    HexIm2ColGenericAvx2<kHexTaps>(x_in_, kInCh, R_, C_, Nw32_, Np_, kTapDR, kTapDC, col_);",
        "    GemmPacked32Core<false, true, false, false>(wb_.stem_W32.data(), kTrunkC, kHexTaps * kInCh, col_, Nw32_, Np_, x_, Np_, wb_.stem_b);",
        "    // Trunk: Fused nested-bottleneck + global-pool blocks",
        "    for (int b = 0; b < kNumBlocks; ++b) {",
        "      const auto& bk = wb_.blocks[size_t(b)];",
        "      RmsNormAvx2<true>(x_, bk.g0, kTrunkC, Nw32_, Np_, ba_);",
        "      GemmPacked32Core<false, false, false, false>(bk.W_in32.data(), kMidC, kTrunkC, ba_, Nw32_, Np_, km_, Np_);",
        "      RmsNormAvx2<true>(km_, bk.g1, kMidC, Nw32_, Np_, ka_);",
        "      HexIm2ColGenericAvx2<kHexTaps>(ka_, kMidC, R_, C_, Nw32_, Np_, kTapDR, kTapDC, col_);",
        "      if (bk.has_gp) {",
        "        GemmPacked32Core<false, false, false, false>(bk.W_cg32.data(), kGpoolC, kMidC, ka_, Nw32_, Np_, kcg_, Np_);",
        "        alignas(64) float gp[3 * kGpoolC + 1];",
        "        alignas(64) float gb[kMidC];",
        "        GlobalPoolAvx2<true>(kcg_, kGpoolC, N_, Np_, gp);",
        "        MatVecBiasAvx2<false>(bk.W_g2m, bk.b_g2m, kMidC, 3 * kGpoolC, gp, gb);",
        "        GemmPacked32Core<false, true, false, false>(bk.W_c1_32.data(), kMidC, kHexTaps * kMidC, col_, Nw32_, Np_, ku_, Np_, gb);",
        "      } else {",
        "        GemmPacked32Core<false, false, false, false>(bk.W_c1_32.data(), kMidC, kHexTaps * kMidC, col_, Nw32_, Np_, ku_, Np_);",
        "      }",
        "      RmsNormAvx2<true>(ku_, bk.g2, kMidC, Nw32_, Np_, ka_);",
        "      HexIm2ColGenericAvx2<kHexTaps>(ka_, kMidC, R_, C_, Nw32_, Np_, kTapDR, kTapDC, col_);",
        "      GemmPacked32Core<false, false, true, false>(bk.W_c2_32.data(), kMidC, kHexTaps * kMidC, col_, Nw32_, Np_, ku_, Np_, nullptr, km_);",
        "      RmsNormAvx2<true>(ku_, bk.g3, kMidC, Nw32_, Np_, ka_);",
        "      GemmPacked32Core<true, false, false, false>(bk.W_out_s32.data(), kTrunkC, kMidC, ka_, Nw32_, Np_, x_, Np_);",
        "    }",
        "    // Readout: RMS_NORM + GLOBAL_POOL + Policy/Value/Margin",
        "    RmsNormAvx2<false>(x_, wb_.rd_gf, kTrunkC, Nw32_, Np_, ba_);",
        "    alignas(64) float gp[3 * kTrunkC];",
        "    GlobalPoolAvx2<true>(ba_, kTrunkC, N_, Np_, gp);",
        "    alignas(64) float pg[kPolC], pol_b[kPolC];",
        "    MatVecBiasAvx2<true>(wb_.rd_W_pg, wb_.rd_b_pg, kPolC, 3 * kTrunkC, gp, pg);",
        "    MatVecBiasAvx2<false>(wb_.rd_W_pg2, wb_.rd_b_ps, kPolC, kPolC, pg, pol_b);",
        "    GemmPacked32Core<false, true, false, false>(wb_.rd_W_ps32.data(), kPolC, kTrunkC, ba_, Nw32_, Np_, ps_, Np_, pol_b);",
        "    SiluInplaceAvx2(ps_, kPolC, Nw32_, Np_);",
        "    alignas(64) float lg_pad[256];",
        "    const __m256 bpol = _mm256_set1_ps(wb_.rd_b_pol);",
        "    for (int c = 0; c < Nw32_; c += 32) {",
        "      __m256 a0 = bpol, a1 = bpol, a2 = bpol, a3 = bpol;",
        "      for (int ch = 0; ch < kPolC; ++ch) {",
        "        const float* pp = ps_ + size_t(ch) * size_t(Np_) + c;",
        "        const __m256 w = _mm256_broadcast_ss(wb_.rd_w_pol + ch);",
        "        a0 = _mm256_fmadd_ps(w, _mm256_load_ps(pp + 0), a0);",
        "        a1 = _mm256_fmadd_ps(w, _mm256_load_ps(pp + 8), a1);",
        "        a2 = _mm256_fmadd_ps(w, _mm256_load_ps(pp + 16), a2);",
        "        a3 = _mm256_fmadd_ps(w, _mm256_load_ps(pp + 24), a3);",
        "      }",
        "      _mm256_store_ps(lg_pad + c + 0, a0); _mm256_store_ps(lg_pad + c + 8, a1);",
        "      _mm256_store_ps(lg_pad + c + 16, a2); _mm256_store_ps(lg_pad + c + 24, a3);",
        "    }",
        "    if (logits_out) std::memcpy(logits_out, lg_pad, sizeof(float) * size_t(N_));",
        "    alignas(64) float vh[kValC];",
        "    MatVecBiasAvx2<true>(wb_.rd_W_v1, wb_.rd_b_v1, kValC, 3 * kTrunkC, gp, vh);",
        "    if (val_out) *val_out = std::tanh(DotAvx2(wb_.rd_w_val, vh, kValC) + wb_.rd_b_val);",
        "    if (mar_out) *mar_out = std::tanh(DotAvx2(wb_.rd_w_mar, vh, kValC) + wb_.rd_b_mar);",
        "  }",
        "",
        " private:",
        "  const WeightBank& wb_;",
        "  int R_, C_, N_, Nw32_, Np_;",
        "  float *x_in_, *x_, *ba_, *km_, *ku_, *ka_, *kcg_, *ps_, *col_;",
        "  std::vector<float> border_;",
        "};",
    ])


def _v3_emit_pdec_spinor_engine(L: List[str], plan: Dict[str, Any], val_info: Dict[str, Any]) -> None:
    """Emit complete plan-driven AVX2/FMA/VNNI engine for ANY PDEC1 Dual-Stage Spinor graph (S7, S8, etc.)!"""
    ops = val_info["ops"]
    w_by_name = val_info["weights_by_name"]
    live_weights = val_info["live_weights"]

    pde_op = next(op for op in ops if op["op"] == "S2_LLG_STEP")
    pde_a = pde_op["attrs"]
    Hs = int(pde_a["Hs"])
    P = int(pde_a["P"])
    D = int(pde_a["D"])
    M_on = int(pde_a["M_on"])
    K_pde = int(pde_a["K_cold"])
    Kw_pde = int(pde_a["K_warm"])
    dt_pde = float(pde_a.get("dt", 0.18))

    stem_op = next(op for op in ops if op["id"] == "stem_proj")
    De_h = int(stem_op["attrs"]["de_h"])
    Do_h = int(stem_op["attrs"]["do_h"])
    De = 2 * De_h
    Do = 2 * Do_h
    Dtot = De + Do
    C_pp = 3 * De_h + 2 * Do_h

    att_op = next(op for op in ops if op["op"] == "YUKAWA_ATTN_2D")
    Hp = int(att_op["attrs"]["Hp"])
    dh = int(att_op["attrs"]["dh"])
    dve = int(att_op["attrs"]["dve"])

    se_op = next(op for op in ops if op["op"] == "GLOBAL_POOL_SE")
    se_r = int(se_op["attrs"]["se_r"])
    se_pm_r = int(se_op["attrs"]["se_pm_r"])

    phi_op = next(op for op in ops if op["op"] == "VARIATIONAL_HUBER_PHI4")
    Me = int(phi_op["attrs"]["Me"])
    Mo = int(phi_op["attrs"]["Mo"])
    Moo = int(phi_op["attrs"]["Moo"])
    huber_a = float(phi_op["attrs"].get("huber_a", 0.05))
    ls2_cap = float(phi_op["attrs"].get("ls2_cap", 0.85))

    rd_op = next(op for op in ops if op["op"] == "READOUT_HEAD")
    pr = int(rd_op["attrs"]["pr"])
    Z = int(rd_op["attrs"]["Z"])
    Z_val = int(rd_op["attrs"]["Z_val"])

    loop_op = next(op for op in ops if op["op"] == "COUPLED_FIXED_POINT_LOOP")
    st_list = loop_op["attrs"]["stages"]
    n_stages = len(st_list)
    K_2a = int(st_list[0]["k_cold"])
    K_2b = int(st_list[1]["k_cold"]) if n_stages > 1 else 0
    Kw_2a = int(st_list[0]["k_warm"])
    Kw_2b = int(st_list[1]["k_warm"]) if n_stages > 1 else 0

    r2_ops = [op for op in ops if op["op"] == "HEX_STENCIL_R2"]
    has_r2 = len(r2_ops) > 0
    r2_taps = int(r2_ops[0]["attrs"].get("r2_taps", 2)) if has_r2 else 0
    r2_offsets = r2_ops[0]["attrs"].get("offsets", [[0, 2], [0, -2], [2, 0], [-2, 0], [2, -2], [-2, 2]]) if has_r2 else []
    r2_orbits = r2_ops[0]["attrs"].get("orbit_ids", [0, 0, 0, 0, 1, 1]) if has_r2 else []
    r2_antisym = r2_ops[0]["attrs"].get("antisym_signs", [1, 1, 1, 1, 1, 1]) if has_r2 else []

    skip_ops = [op for op in ops if op["op"] == "MULTI_ANCHOR_SKIP"]
    has_u_skip = len(skip_ops) > 0
    u_skip_rank = int(skip_ops[0]["attrs"].get("u_skip_rank", 0)) if has_u_skip else 0

    pool_ch = int(plan.get("pool_layout", {}).get("total_state_ch", D + n_stages * Dtot))
    f_pp, f_pm, f_mp, f_mm = 6 * P + 3, 6 * P + 2, 6 * P + 1, 6 * P + 1
    in_pw_e = De_h + Do
    in_pw_o = Do_h + De

    w_idx_map = {str(w["name"]): idx for idx, w in enumerate(live_weights)}
    has_u_skip_blend = has_u_skip and ("s1_skip_u_gate" in w_idx_map) and ("s1_skip_u_scale" in w_idx_map)

    # Resolve NF4 / NF3 LUT symbols dynamically from plan["quant_luts"] & actual live weight lut_ids
    quant_luts = plan.get("quant_luts", {})
    live_nf3_luts = [str(w.get("lut_id", "")).lower() for w in live_weights if "nf3" in str(w.get("quant", "")).lower()]
    live_nf4_luts = [str(w.get("lut_id", "")).lower() for w in live_weights if "nf4" in str(w.get("quant", "")).lower()]
    nf4_lut_sym = "kLut_nf4_g32"
    nf3_lut_sym = "kLut_nf3_g16"
    nf3_default_u8 = False
    for lid, spec in quant_luts.items():
        vals = spec.get("values", []) if isinstance(spec, dict) else spec
        if not vals:
            continue
        low = str(lid).lower()
        if low.startswith("nf4") and len(vals) == 16 and (not live_nf4_luts or low == live_nf4_luts[0]):
            nf4_lut_sym = f"kLut_{_v3_c_ident(lid)}"
        if low.startswith("nf3") and len(vals) == 8 and (not live_nf3_luts or low == live_nf3_luts[0]):
            nf3_lut_sym = f"kLut_{_v3_c_ident(lid)}"
            if isinstance(spec, dict) and (
                "u8" in str(spec.get("scale_dtype", "")).lower()
                or "u8" in str(spec.get("format", "")).lower()
                or "u8" in low
            ):
                nf3_default_u8 = True

    # Yukawa crystal axes: read directly from YUKAWA_ATTN_2D attrs (fallback: [150, 60, 30] for Hp==3 else [150, 60, 150, 30])
    yk_axes_attr = att_op["attrs"].get("yukawa_axes_deg")
    if yk_axes_attr and len(yk_axes_attr) >= Hp:
        yk_axes = [float(yk_axes_attr[h]) for h in range(Hp)]
    elif Hp == 3:
        yk_axes = [150.0, 60.0, 30.0]
    else:
        base_axes = [150.0, 60.0, 150.0, 30.0]
        yk_axes = [base_axes[h & 3] for h in range(Hp)]

    L.extend([
        f"static constexpr int kHs = {Hs}, kP = {P}, kD = {D}, kMOn = {M_on};",
        f"static constexpr int kDeH = {De_h}, kDoH = {Do_h}, kDe = {De}, kDo = {Do}, kDtot = {Dtot};",
        f"static constexpr int kCpp = {C_pp}, kSeR = {se_r}, kSePmR = {se_pm_r};",
        f"static constexpr int kHp = {Hp}, kDh = {dh}, kDve = {dve};",
        f"static constexpr int kMe = {Me}, kMo = {Mo}, kMoo = {Moo};",
        f"static constexpr int kPr = {pr}, kZ = {Z}, kZVal = {Z_val};",
        f"static constexpr int kFpp = {f_pp}, kFpm = {f_pm}, kFmp = {f_mp}, kFmm = {f_mm};",
        f"static constexpr int kInPwE = {in_pw_e}, kInPwO = {in_pw_o};",
        f"static constexpr int kNumStages = {n_stages};",
        f"static constexpr int kDefaultKPde = {K_pde}, kDefaultKwPde = {Kw_pde};",
        f"static constexpr int kDefaultK2a = {K_2a}, kDefaultK2b = {K_2b};",
        f"static constexpr int kDefaultKw2a = {Kw_2a}, kDefaultKw2b = {Kw_2b};",
        f"static constexpr float kDtPde = {_v3_f32_lit(dt_pde)};",
        f"static constexpr float kHuberA = {_v3_f32_lit(huber_a)};",
        f"static constexpr float kLs2Cap = {_v3_f32_lit(ls2_cap)};",
        f"static constexpr bool kHasR2Bridge = {'true' if has_r2 else 'false'};",
        f"static constexpr int kR2BridgeTaps = {r2_taps};",
        f"static constexpr bool kHasUSkipAnchor = {'true' if has_u_skip else 'false'};",
        f"static constexpr bool kHasUSkipBlend = {'true' if has_u_skip_blend else 'false'};",
        f"static constexpr int kUSkipRank = {u_skip_rank};",
        f"static constexpr bool kDefaultNf3U8 = {'true' if nf3_default_u8 else 'false'};",
        f"static constexpr int kPoolStateCh = {pool_ch};",
        "static constexpr int kHalfDR[6] = {0, 1, 1, 1, 2, 1};",
        "static constexpr int kHalfDC[6] = {1, 0, -1, 1, -1, -2};",
        f"static constexpr double kLockedAxesDeg[{Hp}] = {{ " + ", ".join(f"{a:.1f}" for a in yk_axes) + " };",
    ])
    if has_r2:
        L.append(f"static constexpr int kR2N = {len(r2_offsets)};")
        L.append("static constexpr int kR2DR[] = {" + ", ".join(str(int(o[0])) for o in r2_offsets) + "};")
        L.append("static constexpr int kR2DC[] = {" + ", ".join(str(int(o[1])) for o in r2_offsets) + "};")
        L.append("static constexpr int kR2Orb[] = {" + ", ".join(str(int(o)) for o in r2_orbits) + "};")
        L.append("static constexpr float kR2Sgn[] = {" + ", ".join(_v3_f32_lit(float(s)) for s in r2_antisym) + "};")

    L.extend([
        "",
        "// Build orthonormal C2 x sigma spin irrep matrix Qir [D x D].",
        "static inline std::vector<double> BuildSpinIrrepQ(int Hs) {",
        "  const int P = Hs / 2, D = 3 * Hs;",
        "  const double s2 = 0.70710678118654752440;",
        "  std::vector<double> Q(size_t(D) * size_t(D), 0.0);",
        "  int row = 0;",
        "  for (int k = 0; k < P; ++k) { int a = 2*k, b = 2*k+1; Q[size_t(row)*D + 3*a + 2] = s2; Q[size_t(row)*D + 3*b + 2] = -s2; ++row; }",
        "  for (int k = 0; k < P; ++k) { int a = 2*k, b = 2*k+1; Q[size_t(row)*D + 3*a + 2] = s2; Q[size_t(row)*D + 3*b + 2] =  s2; ++row; }",
        "  for (int k = 0; k < P; ++k) { int a = 2*k, b = 2*k+1; Q[size_t(row)*D + 3*a + 0] = s2; Q[size_t(row)*D + 3*b + 1] =  s2; ++row; Q[size_t(row)*D + 3*a + 1] = s2; Q[size_t(row)*D + 3*b + 0] =  s2; ++row; }",
        "  for (int k = 0; k < P; ++k) { int a = 2*k, b = 2*k+1; Q[size_t(row)*D + 3*a + 0] = s2; Q[size_t(row)*D + 3*b + 1] = -s2; ++row; Q[size_t(row)*D + 3*a + 1] = s2; Q[size_t(row)*D + 3*b + 0] = -s2; ++row; }",
        "  return Q;",
        "}",
        "",
        "static inline void SplitPairW(const std::vector<float>& W, int out, int hdim, float sc,",
        "                              std::vector<float>& Wp, std::vector<float>& Wm) {",
        "  Wp.resize(size_t(out) * size_t(hdim)); Wm.resize(size_t(out) * size_t(hdim));",
        "  for (int o = 0; o < out; ++o) {",
        "    const float* r = W.data() + size_t(o) * size_t(2 * hdim);",
        "    for (int k = 0; k < hdim; ++k) {",
        "      Wp[size_t(o) * size_t(hdim) + k] = r[k] * sc;",
        "      Wm[size_t(o) * size_t(hdim) + k] = r[hdim + k] * sc;",
        "    }",
        "  }",
        "}",
        "",
        "// Zero-spill 3x4 / 2x4 tile helpers for paired Even/Odd projections.",
        "static inline void Tile3x4PackedAvx2(const float* __restrict Wp, int in,",
        "                                     const float* __restrict X, int c, int Xs, float dst[3][32]) noexcept {",
        "  __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;",
        "  __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;",
        "  __m256 a20 = a00, a21 = a00, a22 = a00, a23 = a00;",
        "  for (int k = 0; k < in; ++k) {",
        "    const float* xk = X + size_t(k) * size_t(Xs) + c;",
        "    const __m256 v0 = _mm256_broadcast_ss(Wp + 0), v1 = _mm256_broadcast_ss(Wp + 1), v2 = _mm256_broadcast_ss(Wp + 2);",
        "    Wp += 3;",
        "    __m256 x = _mm256_load_ps(xk + 0);  a00 = _mm256_fmadd_ps(v0, x, a00); a10 = _mm256_fmadd_ps(v1, x, a10); a20 = _mm256_fmadd_ps(v2, x, a20);",
        "    x = _mm256_load_ps(xk + 8);         a01 = _mm256_fmadd_ps(v0, x, a01); a11 = _mm256_fmadd_ps(v1, x, a11); a21 = _mm256_fmadd_ps(v2, x, a21);",
        "    x = _mm256_load_ps(xk + 16);        a02 = _mm256_fmadd_ps(v0, x, a02); a12 = _mm256_fmadd_ps(v1, x, a12); a22 = _mm256_fmadd_ps(v2, x, a22);",
        "    x = _mm256_load_ps(xk + 24);        a03 = _mm256_fmadd_ps(v0, x, a03); a13 = _mm256_fmadd_ps(v1, x, a13); a23 = _mm256_fmadd_ps(v2, x, a23);",
        "  }",
        "  _mm256_store_ps(dst[0] + 0, a00); _mm256_store_ps(dst[0] + 8, a01); _mm256_store_ps(dst[0] + 16, a02); _mm256_store_ps(dst[0] + 24, a03);",
        "  _mm256_store_ps(dst[1] + 0, a10); _mm256_store_ps(dst[1] + 8, a11); _mm256_store_ps(dst[1] + 16, a12); _mm256_store_ps(dst[1] + 24, a13);",
        "  _mm256_store_ps(dst[2] + 0, a20); _mm256_store_ps(dst[2] + 8, a21); _mm256_store_ps(dst[2] + 16, a22); _mm256_store_ps(dst[2] + 24, a23);",
        "}",
        "",
        "static inline void Tile2x4PackedAvx2(const float* __restrict Wp, int in,",
        "                                     const float* __restrict X, int c, int Xs, float dst[2][32]) noexcept {",
        "  __m256 a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;",
        "  __m256 a10 = a00, a11 = a00, a12 = a00, a13 = a00;",
        "  for (int k = 0; k < in; ++k) {",
        "    const float* xk = X + size_t(k) * size_t(Xs) + c;",
        "    const __m256 x0 = _mm256_load_ps(xk + 0), x1 = _mm256_load_ps(xk + 8);",
        "    const __m256 x2 = _mm256_load_ps(xk + 16), x3 = _mm256_load_ps(xk + 24);",
        "    const __m256 v0 = _mm256_broadcast_ss(Wp + 0), v1 = _mm256_broadcast_ss(Wp + 1);",
        "    Wp += 2;",
        "    a00 = _mm256_fmadd_ps(v0, x0, a00); a01 = _mm256_fmadd_ps(v0, x1, a01); a02 = _mm256_fmadd_ps(v0, x2, a02); a03 = _mm256_fmadd_ps(v0, x3, a03);",
        "    a10 = _mm256_fmadd_ps(v1, x0, a10); a11 = _mm256_fmadd_ps(v1, x1, a11); a12 = _mm256_fmadd_ps(v1, x2, a12); a13 = _mm256_fmadd_ps(v1, x3, a13);",
        "  }",
        "  _mm256_store_ps(dst[0] + 0, a00); _mm256_store_ps(dst[0] + 8, a01); _mm256_store_ps(dst[0] + 16, a02); _mm256_store_ps(dst[0] + 24, a03);",
        "  _mm256_store_ps(dst[1] + 0, a10); _mm256_store_ps(dst[1] + 8, a11); _mm256_store_ps(dst[1] + 16, a12); _mm256_store_ps(dst[1] + 24, a13);",
        "}",
        "",
        "static inline void PairProjPacked32(const float* __restrict Wp32, const float* __restrict Wm32,",
        "                                    int out, int hdim, const float* __restrict xp, const float* __restrict xm,",
        "                                    int Nw32, int Np, float* __restrict a, float* __restrict b) noexcept {",
        "  for (int c = 0; c < Nw32; c += 32) {",
        "    const float* pp = Wp32; const float* pm = Wm32;",
        "    int o = 0;",
        "    for (; o + 3 <= out && (out - o != 4); o += 3) {",
        "      alignas(64) float tp[3][32], tm[3][32];",
        "      Tile3x4PackedAvx2(pp, hdim, xp, c, Np, tp); pp += size_t(3) * size_t(hdim);",
        "      Tile3x4PackedAvx2(pm, hdim, xm, c, Np, tm); pm += size_t(3) * size_t(hdim);",
        "      for (int r = 0; r < 3; ++r) {",
        "        float* ao = a + size_t(o + r) * size_t(Np) + c; float* bo = b + size_t(o + r) * size_t(Np) + c;",
        "        for (int v = 0; v < 32; v += 8) {",
        "          const __m256 p = _mm256_load_ps(tp[r] + v), q = _mm256_load_ps(tm[r] + v);",
        "          _mm256_store_ps(ao + v, _mm256_add_ps(p, q)); _mm256_store_ps(bo + v, _mm256_sub_ps(p, q));",
        "        }",
        "      }",
        "    }",
        "    for (; o + 2 <= out; o += 2) {",
        "      alignas(64) float tp[2][32], tm[2][32];",
        "      Tile2x4PackedAvx2(pp, hdim, xp, c, Np, tp); pp += size_t(2) * size_t(hdim);",
        "      Tile2x4PackedAvx2(pm, hdim, xm, c, Np, tm); pm += size_t(2) * size_t(hdim);",
        "      for (int r = 0; r < 2; ++r) {",
        "        float* ao = a + size_t(o + r) * size_t(Np) + c; float* bo = b + size_t(o + r) * size_t(Np) + c;",
        "        for (int v = 0; v < 32; v += 8) {",
        "          const __m256 p = _mm256_load_ps(tp[r] + v), q = _mm256_load_ps(tm[r] + v);",
        "          _mm256_store_ps(ao + v, _mm256_add_ps(p, q)); _mm256_store_ps(bo + v, _mm256_sub_ps(p, q));",
        "        }",
        "      }",
        "    }",
        "  }",
        "}",
        "",
        "struct WeightBank {",
        "  int n_payload_bytes = 0, n_disk_bytes = 0;",
        "  float dt = kDtPde, eta_min = 0.20f, eta_max = 0.85f, ls2_cap = kLs2Cap, huber_a = kHuberA;",
        "  int K_pde = kDefaultKPde, Kw_pde = kDefaultKwPde;",
        "  int K_2a = kDefaultK2a, K_2b = kDefaultK2b, Kw_2a = kDefaultKw2a, Kw_2b = kDefaultKw2b;",
        "  std::vector<std::vector<float>> raw;",
        "  // Pre-assembled Stage-1 PDE tensors (irrep-factored exact C2 x sigma)",
        "  std::vector<float> Wc, Ast, bsp, hvec, om, gam;",
        "  std::vector<float> on_Wpp32, on_Wpm32, on_Wmp32, on_Wmm32;",
        "  std::vector<float> on_WppT32, on_WpmT32, on_WmpT32, on_WmmT32;",
        "  std::vector<float> on_bocc, on_bdiff, on_bsgn, on_al4;",
        "  std::vector<float> st_Wpp32, st_Wpm32, st_Wmp32, st_Wmm32, st_bpp;",
        "  struct StagePacked {",
        "    std::vector<float> alpha, g1, dw_pp, dw_pm, dw_mp, dw_mm, dr_mp_e, dr_mm_e, dr_mp_o, dr_mm_o;",
        "    std::vector<float> dw2_pp, dw2_pm, dw2_mp, dw2_mm;",
        "    std::vector<float> pw_pp_s32, pw_pm_s32, pw_mp_s32, pw_mm_s32;",
        "    std::vector<float> g3, Wqkv_p32, Wqkv_m32, Woe_pp_s32, Woe_pm_s32, yk_b, yk_xi;",
        "    std::vector<float> g2, se_W1pp, se_W2pp, se_bpp, se_W1pm, se_W2pm;",
        "    std::vector<float> Wge_p32, Wge_m32, Wue_p32, Wue_m32, cb_ce, Wde_pp_s32, Wde_pm_s32;",
        "    std::vector<float> Wgo_p32, Wgo_m32, Wuo_p32, Wuo_m32, cb_co, Wdo_mp_s32, Wdo_mm_s32;",
        "    std::vector<float> Wue_p4_p32, Wue_p4_m32, Wge_p4_p32, Wge_p4_m32;",
        "    std::vector<float> Wuo_p4_p32, Wuo_p4_m32, Wgo_p4_p32, Wgo_p4_m32;",
        "    std::vector<float> ak_e, ak_o;",
        "    std::vector<float> oo_W1_p32, oo_W1_m32, oo_W2_p32, oo_W2_m32, oo_Wpp_s32, oo_Wpm_s32;",
        "    std::vector<float> skip_u_gate, skip_u_in32, skip_u_out32;",
        "  };",
        "  std::vector<StagePacked> stages;",
        "  std::vector<float> skip_u_one_m_beta, skip_u_beta_scale;",
        "  std::vector<float> gf, h_wv, h_wm, p_w, p_U, p_V;",
        "  float h_bv = 0.0f, h_bm = 0.0f, p_b = 0.0f;",
        "",
        "  void LoadPdec1(const std::string& path) {",
        "    std::ifstream f(path, std::ios::binary);",
        "    if (!f) throw std::runtime_error(\"spinor_v3_avx2: cannot open \" + path);",
        "    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());",
        "    if (buf.size() < 64 || std::memcmp(buf.data(), \"PDEC1\\0\\0\\0\", 8) != 0)",
        "      throw std::runtime_error(\"spinor_v3_avx2: bad PDEC1 magic in \" + path);",
        "    n_disk_bytes = int(buf.size());",
        "    uint32_t ver = 0, ncfg = 0;",
        "    std::memcpy(&ver, buf.data() + 8, 4); std::memcpy(&ncfg, buf.data() + 12, 4);",
        "    if (ver != 4u || ncfg < 38u) throw std::runtime_error(\"spinor_v3_avx2: unsupported PDEC1 ver/ncfg\");",
        "    std::vector<int32_t> iv(ncfg);",
        "    std::memcpy(iv.data(), buf.data() + 16, size_t(ncfg) * 4);",
        "    float fc[8]; std::memcpy(fc, buf.data() + 16 + size_t(ncfg) * 4, 32);",
        "    K_pde = iv[1]; Kw_pde = iv[2];",
        "    if (ncfg > 54u) { K_2a = iv[51]; K_2b = iv[52]; Kw_2a = iv[53]; Kw_2b = iv[54]; }",
        "    const int nf4_g = (ncfg > 48u && iv[48] > 0) ? iv[48] : 32;",
        "    const int nf3_g = (ncfg > 55u && iv[55] > 0) ? iv[55] : 16;",
        "    const int nf3_mode = (ncfg > 56u && iv[56] > 0) ? iv[56] : (kDefaultNf3U8 ? 2 : 1);",
        "    dt = fc[0]; eta_min = fc[1]; eta_max = fc[2];",
        "    ls2_cap = (fc[3] > 0.0f) ? fc[3] : kLs2Cap;",
        "    huber_a = (fc[4] > 0.0f) ? fc[4] : kHuberA;",
        "    size_t off = 16 + size_t(ncfg) * 4 + 32;",
        "    n_payload_bytes = 0;",
        f"    raw.resize({len(live_weights)});",
        "    auto read_t = [&](size_t idx, size_t expect_n) {",
        "      uint32_t kind = 0, rows = 0, cols = 0;",
        "      std::memcpy(&kind, buf.data() + off, 4); off += 4;",
        "      std::memcpy(&rows, buf.data() + off, 4); off += 4;",
        "      std::memcpy(&cols, buf.data() + off, 4); off += 4;",
        "      const size_t n = size_t(rows) * size_t(cols);",
        "      if (n != expect_n) throw std::runtime_error(\"spinor_v3_avx2: PDEC1 tensor size mismatch\");",
        "      raw[idx].resize(n);",
        "      if (kind == 0u) {",
        "        std::memcpy(raw[idx].data(), buf.data() + off, n * 4); off += n * 4; n_payload_bytes += int(n * 4);",
        "      } else if (kind == 2u) {",
        "        const uint16_t* hp = reinterpret_cast<const uint16_t*>(buf.data() + off);",
        "        for (size_t i = 0; i < n; ++i) raw[idx][i] = Fp16BitsToF32(hp[i]);",
        "        off += n * 2; n_payload_bytes += int(n * 2);",
        "      } else if (kind == 1u) {",
        "        const uint16_t* sh = reinterpret_cast<const uint16_t*>(buf.data() + off); off += size_t(rows) * 2;",
        "        const int8_t* qp = reinterpret_cast<const int8_t*>(buf.data() + off); off += n;",
        "        for (uint32_t r = 0; r < rows; ++r) {",
        "          const float s = Fp16BitsToF32(sh[r]);",
        "          for (uint32_t c = 0; c < cols; ++c) raw[idx][size_t(r) * cols + c] = float(qp[size_t(r) * cols + c]) * s;",
        "        }",
        "        n_payload_bytes += int(size_t(rows) * 2 + n);",
        "      } else if (kind == 3u) {",
        "        const size_t g = size_t(nf4_g), ng = n / g;",
        "        const uint16_t* sh = reinterpret_cast<const uint16_t*>(buf.data() + off); off += ng * 2;",
        "        const uint8_t* pk = buf.data() + off; off += n / 2;",
        f"        DequantNf4Group(sh, pk, n, g, {nf4_lut_sym}, raw[idx].data());",
        "        n_payload_bytes += int(ng * 2 + n / 2);",
        "      } else if (kind == 4u) {",
        "        const size_t g = size_t(nf3_g), ng = n / g, nb = (3u * n + 7u) / 8u;",
        "        if (nf3_mode == 2) {",
        "          uint16_t sm = 0; std::memcpy(&sm, buf.data() + off, 2); off += 2;",
        "          const uint8_t* su = buf.data() + off; off += ng;",
        "          const uint8_t* pk = buf.data() + off; off += nb;",
        f"          DequantNf3GroupU8(sm, su, pk, n, g, {nf3_lut_sym}, raw[idx].data());",
        "          n_payload_bytes += int(2 + ng + nb);",
        "        } else {",
        "          const uint16_t* sh = reinterpret_cast<const uint16_t*>(buf.data() + off); off += ng * 2;",
        "          const uint8_t* pk = buf.data() + off; off += nb;",
        f"          DequantNf3Group(sh, pk, n, g, {nf3_lut_sym}, raw[idx].data());",
        "          n_payload_bytes += int(ng * 2 + nb);",
        "        }",
        "      } else if (kind == 5u) {",
        "        const size_t g = size_t(nf3_g), ng = n / g, nb = (3u * n + 7u) / 8u;",
        "        uint16_t sm = 0; std::memcpy(&sm, buf.data() + off, 2); off += 2;",
        "        const uint8_t* su = buf.data() + off; off += ng;",
        "        const uint8_t* pk = buf.data() + off; off += nb;",
        f"        DequantNf3GroupU8(sm, su, pk, n, g, {nf3_lut_sym}, raw[idx].data());",
        "        n_payload_bytes += int(2 + ng + nb);",
        "      } else {",
        "        throw std::runtime_error(\"spinor_v3_avx2: unknown PDEC1 tensor kind\");",
        "      }",
        "    };",
    ])
    for idx, w in enumerate(live_weights):
        n_el = int(w["rows"]) * int(w["cols"])
        L.append(f"    read_t({idx}u, {n_el}u);  // {w['name']} [{w['rows']}x{w['cols']}] {w['quant']}")

    L.extend([
        "    if (off != buf.size()) throw std::runtime_error(\"spinor_v3_avx2: trailing bytes in PDEC1\");",
        "    AssembleDerived();",
        "  }",
        "",
        " private:",
        "  void AssembleDerived() {",
        "    const auto Qir = BuildSpinIrrepQ(kHs);",
        "    std::vector<double> sg(kD, 1.0), Rs(size_t(kD) * kD, 0.0);",
        "    for (int a = 0; a < kHs; ++a) { sg[3*a] = -1.0; sg[3*a+1] = -1.0; }",
        "    for (int k = 0; k < kP; ++k) {",
        "      int a = 2*k, b = 2*k+1;",
        "      Rs[size_t(3*a+0)*kD + 3*b+1] = 1.0; Rs[size_t(3*a+1)*kD + 3*b+0] = 1.0; Rs[size_t(3*a+2)*kD + 3*b+2] = -1.0;",
        "      Rs[size_t(3*b+0)*kD + 3*a+1] = 1.0; Rs[size_t(3*b+1)*kD + 3*a+0] = 1.0; Rs[size_t(3*b+2)*kD + 3*a+2] = -1.0;",
        "    }",
        "    auto qtmq = [&](const std::vector<double>& M) {",
        "      std::vector<double> T(size_t(kD)*kD, 0.0), O(size_t(kD)*kD, 0.0);",
        "      for (int i = 0; i < kD; ++i) for (int k = 0; k < kD; ++k) { double m = M[size_t(i)*kD+k]; if (m!=0.0) for (int j = 0; j < kD; ++j) T[size_t(i)*kD+j] += m * Qir[size_t(k)*kD+j]; }",
        "      for (int i = 0; i < kD; ++i) for (int k = 0; k < kD; ++k) { double q = Qir[size_t(k)*kD+i]; if (q!=0.0) for (int j = 0; j < kD; ++j) O[size_t(i)*kD+j] += q * T[size_t(k)*kD+j]; }",
        "      return O;",
        "    };",
        "    auto ps = [&](const std::vector<double>& M) {",
        "      std::vector<double> T(size_t(kD)*kD, 0.0), O(size_t(kD)*kD, 0.0);",
        "      for (int i = 0; i < kD; ++i) for (int k = 0; k < kD; ++k) { double m = M[size_t(i)*kD+k]; if (m!=0.0) for (int j = 0; j < kD; ++j) T[size_t(i)*kD+j] += m * Rs[size_t(k)*kD+j]; }",
        "      for (int i = 0; i < kD; ++i) for (int k = 0; k < kD; ++k) { double r = Rs[size_t(i)*kD+k]; if (r!=0.0) for (int j = 0; j < kD; ++j) O[size_t(i)*kD+j] += r * T[size_t(k)*kD+j]; }",
        "      return O;",
        "    };",
        "    auto unpack_sym = [&](const std::vector<float>& v, int n, int r0, int c0, std::vector<double>& M) {",
        "      int idx = 0; for (int r = 0; r < n; ++r) for (int c = r; c < n; ++c) { double val = v[size_t(idx++)]; M[size_t(r0+r)*kD+(c0+c)] = val; M[size_t(r0+c)*kD+(c0+r)] = val; }",
        "    };",
        "    auto asm_c2 = [&](const std::vector<float>& e, const std::vector<float>& o) {",
        "      std::vector<double> M(size_t(kD)*kD, 0.0); unpack_sym(e, 2*kP, 0, 0, M); unpack_sym(o, 4*kP, 2*kP, 2*kP, M); return qtmq(M);",
        "    };",
        "    auto asm_c2s = [&](const std::vector<float>& pp, const std::vector<float>& pm, const std::vector<float>& mp, const std::vector<float>& mm) {",
        "      std::vector<double> M(size_t(kD)*kD, 0.0); unpack_sym(pp, kP, 0, 0, M); unpack_sym(pm, kP, kP, kP, M); unpack_sym(mp, 2*kP, 2*kP, 2*kP, M); unpack_sym(mm, 2*kP, 4*kP, 4*kP, M); return qtmq(M);",
        "    };",
        "    auto asm_dm = [&](const std::vector<float>& Kraw, bool sig_odd) {",
        "      std::vector<double> M(size_t(kD)*kD, 0.0);",
        "      for (int r = 0; r < kP; ++r) for (int c = 0; c < 2*kP; ++c) {",
        "        double v0 = Kraw[size_t(r)*(2*kP)+c], v1 = Kraw[size_t(kP+r)*(2*kP)+c];",
        "        int c0 = sig_odd ? (4*kP + c) : (2*kP + c), c1 = sig_odd ? (2*kP + c) : (4*kP + c);",
        "        M[size_t(r)*kD + c0] = v0; M[size_t(c0)*kD + r] = -v0;",
        "        M[size_t(kP+r)*kD + c1] = v1; M[size_t(c1)*kD + (kP+r)] = -v1;",
        "      }",
        "      return qtmq(M);",
        "    };",
        f"    auto SA = asm_c2(raw[{w_idx_map['pde_SA_EE']}], raw[{w_idx_map['pde_SA_OO']}]);",
        f"    auto SB = asm_c2s(raw[{w_idx_map['pde_SB_pp']}], raw[{w_idx_map['pde_SB_pm']}], raw[{w_idx_map['pde_SB_mp']}], raw[{w_idx_map['pde_SB_mm']}]);",
        f"    auto SC = asm_c2s(raw[{w_idx_map['pde_SC_pp']}], raw[{w_idx_map['pde_SC_pm']}], raw[{w_idx_map['pde_SC_mp']}], raw[{w_idx_map['pde_SC_mm']}]);",
        f"    auto SD = asm_c2(raw[{w_idx_map['pde_SD_EE']}], raw[{w_idx_map['pde_SD_OO']}]);",
        f"    auto AR1 = asm_dm(raw[{w_idx_map['pde_dm_r1']}], false), BB2 = asm_dm(raw[{w_idx_map['pde_dm_b2']}], true);",
        "    auto addM = [](const std::vector<double>& A, const std::vector<double>& B) { std::vector<double> R(A.size()); for (size_t i=0;i<A.size();++i) R[i]=A[i]+B[i]; return R; };",
        "    std::vector<double> W6[6] = { addM(SA, AR1), addM(ps(SA), AR1), SB, SC, addM(SD, BB2), addM(ps(SD), BB2) };",
        "    Wc.assign(size_t(kD) * size_t(12 * kD), 0.0f);",
        "    for (int p = 0; p < 6; ++p) for (int i = 0; i < kD; ++i) for (int j = 0; j < kD; ++j) {",
        "      Wc[size_t(i)*(12*kD) + p*kD + j] = float(W6[p][size_t(i)*kD + j]);",
        "      Wc[size_t(i)*(12*kD) + (6+p)*kD + j] = float(W6[p][size_t(j)*kD + i]);",
        "    }",
        f"    auto Am = asm_c2(raw[{w_idx_map['pde_Am_EE']}], raw[{w_idx_map['pde_Am_OO']}]);",
        "    auto Ao = ps(Am);",
        f"    auto Ae = asm_c2s(raw[{w_idx_map['pde_Ae_pp']}], raw[{w_idx_map['pde_Ae_pm']}], raw[{w_idx_map['pde_Ae_mp']}], raw[{w_idx_map['pde_Ae_mm']}]);",
        "    Ast.resize(size_t(3 * kD) * kD);",
        "    for (int i = 0; i < kD*kD; ++i) { Ast[i]=float(Am[i]); Ast[kD*kD+i]=float(Ao[i]); Ast[2*kD*kD+i]=float(Ae[i]); }",
        "    bsp.assign(size_t(4) * kD, 0.0f); std::vector<double> Tv(kD, 0.0);",
        f"    const auto& bT = raw[{w_idx_map['pde_bT']}];",
        "    for (int a = 0; a < kHs; ++a) {",
        "      double x = bT[3*a], y = bT[3*a+1], z = bT[3*a+2], iv = 1.0 / std::sqrt(x*x + y*y + z*z + 1e-12);",
        "      Tv[3*a]=x*iv; Tv[3*a+1]=y*iv; Tv[3*a+2]=z*iv;",
        "    }",
        "    for (int i = 0; i < kD; ++i) {",
        "      bsp[0*kD+i]=float(Tv[i]); bsp[1*kD+i]=float(sg[i]*Tv[i]);",
        "      double li = 0.0; for (int j = 0; j < kD; ++j) li += Rs[size_t(i)*kD+j] * Tv[j];",
        "      bsp[2*kD+i]=float(li); bsp[3*kD+i]=float(sg[i]*li);",
        "    }",
        "    hvec.assign(kD, 0.0f); om.resize(kHs); gam.resize(kHs);",
        "    for (int k = 0; k < kP; ++k) {",
        f"      hvec[3*(2*k)+2] = raw[{w_idx_map['pde_hz']}][k]; hvec[3*(2*k+1)+2] = raw[{w_idx_map['pde_hz']}][k];",
        f"      om[2*k] = om[2*k+1] = raw[{w_idx_map['pde_om']}][k];",
        f"      gam[2*k] = gam[2*k+1] = float(Softplus64(raw[{w_idx_map['pde_gam']}][k]) + 1e-4);",
        "    }",
        "    auto tr_pack = [](const std::vector<float>& W, int r, int c, std::vector<float>& WT32) {",
        "      std::vector<float> WT(size_t(r)*c); for (int i=0;i<r;++i) for (int j=0;j<c;++j) WT[size_t(j)*r+i]=W[size_t(i)*c+j];",
        "      PackMat32(WT.data(), c, r, WT32);",
        "    };",
        f"    PackMat32(raw[{w_idx_map['on_Wpp']}].data(), kMOn, kP, on_Wpp32);   tr_pack(raw[{w_idx_map['on_Wpp']}], kMOn, kP, on_WppT32);",
        f"    PackMat32(raw[{w_idx_map['on_Wpm']}].data(), kMOn, kP, on_Wpm32);   tr_pack(raw[{w_idx_map['on_Wpm']}], kMOn, kP, on_WpmT32);",
        f"    PackMat32(raw[{w_idx_map['on_Wmp']}].data(), kMOn, 2*kP, on_Wmp32); tr_pack(raw[{w_idx_map['on_Wmp']}], kMOn, 2*kP, on_WmpT32);",
        f"    PackMat32(raw[{w_idx_map['on_Wmm']}].data(), kMOn, 2*kP, on_Wmm32); tr_pack(raw[{w_idx_map['on_Wmm']}], kMOn, 2*kP, on_WmmT32);",
        f"    on_bocc = raw[{w_idx_map['on_bocc']}]; on_bsgn = raw[{w_idx_map['on_bsgn']}];",
        "    on_bdiff.resize(kMOn); on_al4.resize(kMOn);",
        f"    for (int m = 0; m < kMOn; ++m) {{ on_bdiff[m] = raw[{w_idx_map['on_bemp']}][m] - on_bocc[m]; on_al4[m] = 0.25f * raw[{w_idx_map['on_al']}][m]; }}",
        f"    PackMat32(raw[{w_idx_map['st_Wpp']}].data(), kDeH, kFpp, st_Wpp32); st_bpp = raw[{w_idx_map['st_bpp']}];",
        f"    PackMat32(raw[{w_idx_map['st_Wpm']}].data(), kDeH, kFpm, st_Wpm32);",
        f"    PackMat32(raw[{w_idx_map['st_Wmp']}].data(), kDoH, kFmp, st_Wmp32);",
        f"    PackMat32(raw[{w_idx_map['st_Wmm']}].data(), kDoH, kFmm, st_Wmm32);",
        "    auto scale_pack = [](const std::vector<float>& W, int out, int in, const float* ls, std::vector<float>& dst32) {",
        "      std::vector<float> Ws(size_t(out)*in);",
        "      for (int o = 0; o < out; ++o) for (int k = 0; k < in; ++k) Ws[size_t(o)*in+k] = W[size_t(o)*in+k] * ls[o];",
        "      PackMat32(Ws.data(), out, in, dst32);",
        "    };",
        "    auto pack_phi4_T = [](const std::vector<float>& W_half, int hid, int out_d, const float* ls, const std::vector<float>& kap4, std::vector<float>& dst32) {",
        "      std::vector<float> WT(size_t(out_d)*hid);",
        "      for (int d = 0; d < out_d; ++d) for (int m = 0; m < hid; ++m) WT[size_t(d)*hid+m] = -ls[d] * W_half[size_t(m)*out_d+d] * kap4[m];",
        "      PackMat32(WT.data(), out_d, hid, dst32);",
        "    };",
        "    stages.resize(kNumStages);",
    ])

    for st in range(n_stages):
        p = f"s{st}_"
        L.extend([
            f"    {{ auto& s = stages[{st}];",
            "      std::vector<double> dt_c(kDtot);",
            "      s.alpha.resize(kDtot);",
            "      for (int c = 0; c < kDtot; ++c) {",
            f"        s.alpha[c] = float(double(eta_min) + double(eta_max - eta_min) * Sigmoid64(raw[{w_idx_map[p+'cat_eta']}][c]));",
            f"        dt_c[c] = 1.25 * Sigmoid64(raw[{w_idx_map[p+'cat_dtc']}][c]);",
            "      }",
            "      std::vector<float> s1(kDtot), s3(kDe), s2(kDtot);",
            f"      for (int c = 0; c < kDtot; ++c) s1[c] = float(dt_c[c] * std::tanh(double(raw[{w_idx_map[p+'ls1']}][c])));",
            f"      for (int c = 0; c < kDe; ++c)   s3[c] = float(dt_c[c] * std::tanh(double(raw[{w_idx_map[p+'ls3']}][c])));",
            f"      for (int c = 0; c < kDtot; ++c) s2[c] = float(double(ls2_cap) * std::tanh((dt_c[c] * double(raw[{w_idx_map[p+'ls2']}][c])) / double(ls2_cap)));",
            f"      s.g1 = raw[{w_idx_map[p+'cat_g1']}];",
            f"      s.dw_pp = raw[{w_idx_map[p+'dw_pp']}]; s.dw_pm = raw[{w_idx_map[p+'dw_pm']}];",
            f"      s.dw_mp = raw[{w_idx_map[p+'dw_mp']}]; s.dw_mm = raw[{w_idx_map[p+'dw_mm']}];",
            f"      s.dr_mp_e = raw[{w_idx_map[p+'dr_mp_e']}]; s.dr_mm_e = raw[{w_idx_map[p+'dr_mm_e']}];",
            f"      s.dr_mp_o = raw[{w_idx_map[p+'dr_mp_o']}]; s.dr_mm_o = raw[{w_idx_map[p+'dr_mm_o']}];",
        ])
        if has_r2:
            L.append(f"      s.dw2_pp = raw[{w_idx_map[p+'dw2_pp']}]; s.dw2_pm = raw[{w_idx_map[p+'dw2_pm']}];")
            L.append(f"      s.dw2_mp = raw[{w_idx_map[p+'dw2_mp']}]; s.dw2_mm = raw[{w_idx_map[p+'dw2_mm']}];")
        L.extend([
            f"      auto pw_pp = raw[{w_idx_map[p+'pw_pp']}], pw_pm = raw[{w_idx_map[p+'pw_pm']}];",
            f"      auto pw_mp = raw[{w_idx_map[p+'pw_mp']}], pw_mm = raw[{w_idx_map[p+'pw_mm']}];",
            f"      const auto& pwd = raw[{w_idx_map[p+'pw_diag']}];",
            "      for (int c = 0; c < kDeH; ++c) { pw_pp[size_t(c)*kInPwE+c] += pwd[c]; pw_pm[size_t(c)*kInPwE+c] += pwd[kDeH+c]; }",
            "      for (int c = 0; c < kDoH; ++c) { pw_mp[size_t(c)*kInPwO+c] += pwd[kDe+c]; pw_mm[size_t(c)*kInPwO+c] += pwd[kDe+kDoH+c]; }",
            "      scale_pack(pw_pp, kDeH, kInPwE, s1.data(),             s.pw_pp_s32);",
            "      scale_pack(pw_pm, kDeH, kInPwE, s1.data() + kDeH,      s.pw_pm_s32);",
            "      scale_pack(pw_mp, kDoH, kInPwO, s1.data() + kDe,       s.pw_mp_s32);",
            "      scale_pack(pw_mm, kDoH, kInPwO, s1.data() + kDe+kDoH,  s.pw_mm_s32);",
            f"      s.g3 = raw[{w_idx_map[p+'cat_g3']}]; s.yk_b = raw[{w_idx_map[p+'att_yk_b']}]; s.yk_xi = raw[{w_idx_map[p+'att_yk_xi']}];",
            "      std::vector<float> qp, qm, kp, km, vp, vm, qkvp, qkvm;",
            f"      SplitPairW(raw[{w_idx_map[p+'att_Wq']}],  kHp*kDh,  kDeH, 1.0f / std::sqrt(float(kDh)), qp, qm);",
            f"      SplitPairW(raw[{w_idx_map[p+'att_Wk']}],  kHp*kDh,  kDeH, 1.0f, kp, km);",
            f"      SplitPairW(raw[{w_idx_map[p+'att_Wve']}], kHp*kDve, kDeH, 1.0f, vp, vm);",
            "      qkvp.insert(qkvp.end(), qp.begin(), qp.end()); qkvp.insert(qkvp.end(), kp.begin(), kp.end()); qkvp.insert(qkvp.end(), vp.begin(), vp.end());",
            "      qkvm.insert(qkvm.end(), qm.begin(), qm.end()); qkvm.insert(qkvm.end(), km.begin(), km.end()); qkvm.insert(qkvm.end(), vm.begin(), vm.end());",
            "      PackMat32(qkvp.data(), kHp*(2*kDh+kDve), kDeH, s.Wqkv_p32);",
            "      PackMat32(qkvm.data(), kHp*(2*kDh+kDve), kDeH, s.Wqkv_m32);",
            f"      scale_pack(raw[{w_idx_map[p+'att_Woe_pp']}], kDeH, kHp*kDve, s3.data(),        s.Woe_pp_s32);",
            f"      scale_pack(raw[{w_idx_map[p+'att_Woe_pm']}], kDeH, kHp*kDve, s3.data() + kDeH, s.Woe_pm_s32);",
            f"      s.g2 = raw[{w_idx_map[p+'cat_g2']}]; s.se_W1pp = raw[{w_idx_map[p+'se_W1pp']}]; s.se_W2pp = raw[{w_idx_map[p+'se_W2pp']}];",
            f"      s.se_bpp = raw[{w_idx_map[p+'se_bpp']}]; s.se_W1pm = raw[{w_idx_map[p+'se_W1pm']}]; s.se_W2pm = raw[{w_idx_map[p+'se_W2pm']}];",
            "      std::vector<float> wgep, wgem, wuep, wuem, wgop, wgom, wuop, wuom;",
            f"      SplitPairW(raw[{w_idx_map[p+'cb_Wge']}], kMe, kDeH, 1.0f, wgep, wgem);",
            f"      SplitPairW(raw[{w_idx_map[p+'cb_Wue']}], kMe, kDeH, 1.0f, wuep, wuem);",
            f"      SplitPairW(raw[{w_idx_map[p+'cb_Wgo']}], kMo, kDeH, 1.0f, wgop, wgom);",
            f"      SplitPairW(raw[{w_idx_map[p+'cb_Wuo']}], kMo, kDoH, 1.0f, wuop, wuom);",
            "      PackMat32(wgep.data(), kMe, kDeH, s.Wge_p32); PackMat32(wgem.data(), kMe, kDeH, s.Wge_m32);",
            "      PackMat32(wuep.data(), kMe, kDeH, s.Wue_p32); PackMat32(wuem.data(), kMe, kDeH, s.Wue_m32);",
            "      PackMat32(wgop.data(), kMo, kDeH, s.Wgo_p32); PackMat32(wgom.data(), kMo, kDeH, s.Wgo_m32);",
            "      PackMat32(wuop.data(), kMo, kDoH, s.Wuo_p32); PackMat32(wuom.data(), kMo, kDoH, s.Wuo_m32);",
            f"      s.cb_ce = raw[{w_idx_map[p+'cb_ce']}]; s.cb_co = raw[{w_idx_map[p+'cb_co']}];",
            f"      scale_pack(raw[{w_idx_map[p+'cb_Wde_pp']}], kDeH, kMe, s2.data(),            s.Wde_pp_s32);",
            f"      scale_pack(raw[{w_idx_map[p+'cb_Wde_pm']}], kDeH, kMe, s2.data() + kDeH,     s.Wde_pm_s32);",
            f"      scale_pack(raw[{w_idx_map[p+'cb_Wdo_mp']}], kDoH, kMo, s2.data() + kDe,      s.Wdo_mp_s32);",
            f"      scale_pack(raw[{w_idx_map[p+'cb_Wdo_mm']}], kDoH, kMo, s2.data() + kDe+kDoH, s.Wdo_mm_s32);",
            "      std::vector<float> ke4(kMe), ko4(kMo); s.ak_e.resize(kMe); s.ak_o.resize(kMo);",
            f"      for (int m = 0; m < kMe; ++m) {{ double k = Softplus64(raw[{w_idx_map[p+'cb_kap_e']}][m]); ke4[m] = float(0.25*k); s.ak_e[m] = float(double(huber_a)*k); }}",
            f"      for (int m = 0; m < kMo; ++m) {{ double k = Softplus64(raw[{w_idx_map[p+'cb_kap_o']}][m]); ko4[m] = float(0.25*k); s.ak_o[m] = float(double(huber_a)*k); }}",
            "      pack_phi4_T(wuep, kMe, kDeH, s2.data(),            ke4, s.Wue_p4_p32);",
            "      pack_phi4_T(wuem, kMe, kDeH, s2.data() + kDeH,     ke4, s.Wue_p4_m32);",
            "      pack_phi4_T(wgep, kMe, kDeH, s2.data(),            ke4, s.Wge_p4_p32);",
            "      pack_phi4_T(wgem, kMe, kDeH, s2.data() + kDeH,     ke4, s.Wge_p4_m32);",
            "      pack_phi4_T(wuop, kMo, kDoH, s2.data() + kDe,      ko4, s.Wuo_p4_p32);",
            "      pack_phi4_T(wuom, kMo, kDoH, s2.data() + kDe+kDoH, ko4, s.Wuo_p4_m32);",
            "      pack_phi4_T(wgop, kMo, kDeH, s2.data(),            ko4, s.Wgo_p4_p32);",
            "      pack_phi4_T(wgom, kMo, kDeH, s2.data() + kDeH,     ko4, s.Wgo_p4_m32);",
            "      std::vector<float> o1p, o1m, o2p, o2m;",
            f"      SplitPairW(raw[{w_idx_map[p+'oo_W1']}], kMoo, kDoH, 1.0f, o1p, o1m);",
            f"      SplitPairW(raw[{w_idx_map[p+'oo_W2']}], kMoo, kDoH, 1.0f, o2p, o2m);",
            "      PackMat32(o1p.data(), kMoo, kDoH, s.oo_W1_p32); PackMat32(o1m.data(), kMoo, kDoH, s.oo_W1_m32);",
            "      PackMat32(o2p.data(), kMoo, kDoH, s.oo_W2_p32); PackMat32(o2m.data(), kMoo, kDoH, s.oo_W2_m32);",
            f"      scale_pack(raw[{w_idx_map[p+'oo_Wpp']}], kDeH, kMoo, s2.data(),        s.oo_Wpp_s32);",
            f"      scale_pack(raw[{w_idx_map[p+'oo_Wpm']}], kDeH, kMoo, s2.data() + kDeH, s.oo_Wpm_s32);",
        ])
        if st == 1 and has_u_skip:
            if has_u_skip_blend:
                L.append("      skip_u_one_m_beta.resize(kDtot); skip_u_beta_scale.resize(kDtot);")
                L.append("      for (int c = 0; c < kDtot; ++c) {")
                L.append(f"        const double bu = 0.5 * Sigmoid64(raw[{w_idx_map['s1_skip_u_gate']}][c]);")
                L.append("        skip_u_one_m_beta[c] = float(1.0 - bu);")
                L.append(f"        skip_u_beta_scale[c] = float(bu * double(raw[{w_idx_map['s1_skip_u_scale']}][c]));")
                L.append("      }")
            elif u_skip_rank > 0:
                L.append(f"      PackMat32(raw[{w_idx_map['s1_skip_u_in']}].data(), kUSkipRank, kDtot, s.skip_u_in32);")
                L.append(f"      PackMat32(raw[{w_idx_map['s1_skip_u_out']}].data(), kDtot, kUSkipRank, s.skip_u_out32);")
            else:
                L.append(f"      s.skip_u_gate = raw[{w_idx_map['s1_skip_u_gate']}];")
        L.append("    }")

    L.extend([
        f"    gf = raw[{w_idx_map['gf']}]; h_wv = raw[{w_idx_map['h_wv']}]; h_bv = raw[{w_idx_map['h_bv']}][0];",
        f"    h_wm = raw[{w_idx_map['h_wm']}]; h_bm = raw[{w_idx_map['h_bm']}][0];",
        f"    p_w = raw[{w_idx_map['p_w']}]; p_U = raw[{w_idx_map['p_U']}]; p_V = raw[{w_idx_map['p_V']}]; p_b = raw[{w_idx_map['p_b']}][0];",
        "  }",
        "};",
        "",
        "class CompiledEvaluator {",
        " public:",
        "  CompiledEvaluator(const WeightBank& wb, int R = kBoardR, int C = kBoardC)",
        "      : wb_(wb), R_(R), C_(C), N_(R * C), Nw32_((R * C + 31) & ~31),",
        "        Np_((((R * C + 31) & ~31) & 16) ? ((R * C + 31) & ~31) : (((R * C + 31) & ~31) + 16)) {",
        "    S_   = Alloc64(size_t(kD) * Np_); Bf_  = Alloc64(size_t(kD) * Np_); Bb_ = Alloc64(size_t(kD) * Np_);",
        "    xs1_ = Alloc64(size_t(12 * kD) * Np_);",
        "    qpp_ = Alloc64(size_t(kP) * Np_); qpm_ = Alloc64(size_t(kP) * Np_);",
        "    qmp_ = Alloc64(size_t(2*kP) * Np_); qmm_ = Alloc64(size_t(2*kP) * Np_);",
        "    on_a_ = Alloc64(size_t(4 * kMOn) * Np_); on_b_ = Alloc64(size_t(kD) * Np_);",
        "    fpp_ = Alloc64(size_t(kFpp) * Np_); fpm_ = Alloc64(size_t(kFpm) * Np_);",
        "    fmp_ = Alloc64(size_t(kFmp) * Np_); fmm_ = Alloc64(size_t(kFmm) * Np_);",
        "    u_   = Alloc64(size_t(kDtot) * Np_); XA_ = Alloc64(size_t(kDtot) * Np_); XB_ = Alloc64(size_t(kDtot) * Np_);",
        "    anchor_2b_ = Alloc64(size_t(kDtot) * Np_);",
        "    nx_  = Alloc64(size_t(kDtot) * Np_);",
        "    loc_e_ = Alloc64(size_t(2 * kInPwE) * Np_); loc_o_ = Alloc64(size_t(2 * kInPwO) * Np_);",
        "    qkv_a_ = Alloc64(size_t(kHp * (2*kDh + kDve)) * Np_); qkv_b_ = Alloc64(size_t(kHp * (2*kDh + kDve)) * Np_);",
        "    ae_a_  = Alloc64(size_t(kHp * kDve) * Np_); ae_b_ = Alloc64(size_t(kHp * kDve) * Np_);",
        "    cb_a_  = Alloc64(size_t(std::max(kMe, kMo) * 6) * Np_);",
        "    oo_a_  = Alloc64(size_t(kMoo * 4) * Np_);",
        "    skip_h_ = Alloc64(size_t(std::max(1, kUSkipRank)) * Np_);",
        "    att_sc_ = Alloc64(size_t(std::max(256, Nw32_)));",
        "    rd_z_   = Alloc64(size_t(kZ + kPr + kDe + std::max(256, Nw32_) * 2 + kZVal));",
        "    InitGeo();",
        "  }",
        "  ~CompiledEvaluator() {",
        "    std::free(S_); std::free(Bf_); std::free(Bb_); std::free(xs1_);",
        "    std::free(qpp_); std::free(qpm_); std::free(qmp_); std::free(qmm_);",
        "    std::free(on_a_); std::free(on_b_); std::free(fpp_); std::free(fpm_); std::free(fmp_); std::free(fmm_);",
        "    std::free(u_); std::free(XA_); std::free(XB_); std::free(anchor_2b_); std::free(nx_);",
        "    std::free(loc_e_); std::free(loc_o_); std::free(qkv_a_); std::free(qkv_b_);",
        "    std::free(ae_a_); std::free(ae_b_); std::free(cb_a_); std::free(oo_a_); std::free(skip_h_);",
        "    std::free(att_sc_); std::free(rd_z_);",
        "  }",
        "  CompiledEvaluator(const CompiledEvaluator&) = delete;",
        "  CompiledEvaluator& operator=(const CompiledEvaluator&) = delete;",
        "",
        "  int StateFloats() const noexcept { return kPoolStateCh * N_; }",
        "",
        "  void MapStateToOpponentFrame(const float* src, float* dst) const noexcept {",
        "    // Exact C2 x sigma opponent frame map for S [D], X_A [Dtot], X_B [Dtot] (+ optional u_stem).",
        "    for (int k = 0; k < kP; ++k) {",
        "      const int a = 2*k, b = 2*k+1;",
        "      for (int r = 0; r < R_; ++r) for (int c = 0; c < C_; ++c) {",
        "        const int d_sq = r * C_ + c, s_sq = c * R_ + r;",
        "        dst[size_t(3*a+0)*N_ + d_sq] =  src[size_t(3*b+1)*N_ + s_sq];",
        "        dst[size_t(3*a+1)*N_ + d_sq] =  src[size_t(3*b+0)*N_ + s_sq];",
        "        dst[size_t(3*a+2)*N_ + d_sq] = -src[size_t(3*b+2)*N_ + s_sq];",
        "        dst[size_t(3*b+0)*N_ + d_sq] =  src[size_t(3*a+1)*N_ + s_sq];",
        "        dst[size_t(3*b+1)*N_ + d_sq] =  src[size_t(3*a+0)*N_ + s_sq];",
        "        dst[size_t(3*b+2)*N_ + d_sq] = -src[size_t(3*a+2)*N_ + s_sq];",
        "      }",
        "    }",
        "    for (int ch = kD; ch < kPoolStateCh; ++ch) {",
        "      const int loc = (ch - kD) % kDtot;",
        "      const bool neg = (loc >= kDeH && loc < kDe) || (loc >= kDe + kDoH);",
        "      const float* sc = src + size_t(ch) * N_; float* dc = dst + size_t(ch) * N_;",
        "      for (int r = 0; r < R_; ++r) for (int c = 0; c < C_; ++c) {",
        "        const float v = sc[c * R_ + r]; dc[r * C_ + c] = neg ? -v : v;",
        "      }",
        "    }",
        "  }",
        "",
        "  void Run(const uint8_t* ct, const float* init_state, int kp, int kc_a, int kc_b,",
        "           float* logits_out, float* val_out, float* mar_out, float* out_state = nullptr) noexcept {",
        "    // Stage 1: Exact Chiral S^2-LLG PDE",
        "    if (init_state) {",
        "      for (int d = 0; d < kD; ++d) {",
        "        std::memcpy(S_ + size_t(d)*Np_, init_state + size_t(d)*N_, sizeof(float)*N_);",
        "        for (int sq = N_; sq < Nw32_; ++sq) S_[size_t(d)*Np_ + sq] = 0.0f;",
        "      }",
        "    } else {",
        "      std::memset(S_, 0, sizeof(float) * size_t(kD) * Np_);",
        "      for (int a = 0; a < kHs; ++a) {",
        "        const float alt = (a & 1) ? -1.0f : 1.0f;",
        "        float* sz = S_ + size_t(3*a + 2) * Np_;",
        "        for (int sq = 0; sq < N_; ++sq) sz[sq] = (ct[sq] == 0) ? 1.0f : ((ct[sq] == 1) ? -1.0f : alt);",
        "      }",
        "    }",
        "    for (int t = 0; t < kp; ++t) { ComputeField(ct); CayleyStep(); }",
        "    ComputeField(ct);",
        "    ComputeStem(ct);",
        "    // Stage 2: ExactXAXB Coupled Fixed-Point Cascade",
        "    auto blend_anchor_2b = [&](const float* xa) {",
        "      for (int c = 0; c < kDtot; ++c) {",
        "        const __m256 v1 = _mm256_set1_ps(wb_.skip_u_one_m_beta[c]);",
        "        const __m256 v2 = _mm256_set1_ps(wb_.skip_u_beta_scale[c]);",
        "        const float* pa = xa + size_t(c) * Np_;",
        "        const float* pu = u_ + size_t(c) * Np_;",
        "        float* pd = anchor_2b_ + size_t(c) * Np_;",
        "        for (int v = 0; v < Nw32_; v += 8)",
        "          _mm256_store_ps(pd + v, _mm256_fmadd_ps(v2, _mm256_load_ps(pu + v), _mm256_mul_ps(v1, _mm256_load_ps(pa + v))));",
        "      }",
        "    };",
        "    if (init_state) {",
        "      for (int c = 0; c < kDtot; ++c) {",
        "        std::memcpy(XA_ + size_t(c)*Np_, init_state + size_t(kD + c)*N_, sizeof(float)*N_);",
        "        std::memcpy(XB_ + size_t(c)*Np_, init_state + size_t(kD + kDtot + c)*N_, sizeof(float)*N_);",
        "        for (int sq = N_; sq < Nw32_; ++sq) { XA_[size_t(c)*Np_+sq] = 0.0f; XB_[size_t(c)*Np_+sq] = 0.0f; }",
        "      }",
        "      if constexpr (kHasUSkipBlend) {",
        "        if (kc_a > 0) { for (int t = 0; t < kc_a; ++t) RunCatcherTick(0, XA_, u_, nullptr); }",
        "        else { std::memcpy(XA_, u_, sizeof(float) * size_t(kDtot) * Np_); }",
        "        blend_anchor_2b(XA_);",
        "        for (int t = 0; t < kc_b; ++t) RunCatcherTick(1, XB_, anchor_2b_, nullptr);",
        "      } else {",
        "        if (kc_a > 0) {",
        "          for (int t = 0; t < kc_a; ++t) RunCatcherTick(0, XA_, u_, nullptr);",
        "          for (int t = 0; t < kc_b; ++t) RunCatcherTick(1, XB_, XA_, kHasUSkipAnchor ? u_ : nullptr);",
        "        } else {",
        "          for (int t = 0; t < kc_b; ++t) RunCatcherTick(1, XB_, u_, kHasUSkipAnchor ? u_ : nullptr);",
        "        }",
        "      }",
        "    } else {",
        "      std::memcpy(XA_, u_, sizeof(float) * size_t(kDtot) * Np_);",
        "      for (int t = 0; t < kc_a; ++t) RunCatcherTick(0, XA_, u_, nullptr);",
        "      if constexpr (kHasUSkipBlend) {",
        "        blend_anchor_2b(XA_);",
        "        std::memcpy(XB_, anchor_2b_, sizeof(float) * size_t(kDtot) * Np_);",
        "        for (int t = 0; t < kc_b; ++t) RunCatcherTick(1, XB_, anchor_2b_, nullptr);",
        "      } else {",
        "        std::memcpy(XB_, XA_, sizeof(float) * size_t(kDtot) * Np_);",
        "        for (int t = 0; t < kc_b; ++t) RunCatcherTick(1, XB_, XA_, kHasUSkipAnchor ? u_ : nullptr);",
        "      }",
        "    }",
        "    if (out_state) {",
        "      for (int d = 0; d < kD; ++d) std::memcpy(out_state + size_t(d)*N_, S_ + size_t(d)*Np_, sizeof(float)*N_);",
        "      for (int c = 0; c < kDtot; ++c) std::memcpy(out_state + size_t(kD + c)*N_, XA_ + size_t(c)*Np_, sizeof(float)*N_);",
        "      for (int c = 0; c < kDtot; ++c) std::memcpy(out_state + size_t(kD + kDtot + c)*N_, XB_ + size_t(c)*Np_, sizeof(float)*N_);",
        "      if constexpr (kPoolStateCh >= kD + 3 * kDtot) {",
        "        for (int c = 0; c < kDtot; ++c) std::memcpy(out_state + size_t(kD + 2*kDtot + c)*N_, u_ + size_t(c)*Np_, sizeof(float)*N_);",
        "      }",
        "    }",
        "    RunReadout(ct, logits_out, val_out, mar_out);",
        "  }",
        "",
        "  void Eval(const uint8_t* ct, float* logits_out, float* val_out, float* mar_out = nullptr) noexcept {",
        "    Run(ct, nullptr, wb_.K_pde, wb_.K_2a, wb_.K_2b, logits_out, val_out, mar_out, nullptr);",
        "  }",
        "",
        " private:",
        "  void InitGeo() {",
        "    // Precompute exact constant border field Bb_, stem edge features, and Yukawa biases.",
        "    const int PR = R_ + 4, PC = C_ + 4;",
        "    std::vector<float> bgrid(size_t(kD) * PR * PC, 0.0f);",
        "    for (int pr = 0; pr < PR; ++pr) for (int pc = 0; pc < PC; ++pc) {",
        "      int rr = pr - 2, cc = pc - 2, kind = -1;",
        "      if (cc >= 0 && cc < C_ && rr < 0) kind = 0;",
        "      else if (cc >= 0 && cc < C_ && rr >= R_) kind = 1;",
        "      else if (rr >= 0 && rr < R_ && cc < 0) kind = 2;",
        "      else if (rr >= 0 && rr < R_ && cc >= C_) kind = 3;",
        "      if (kind >= 0) for (int d = 0; d < kD; ++d) bgrid[(size_t(d)*PR + pr)*PC + pc] = wb_.bsp[size_t(kind)*kD + d];",
        "    }",
        "    std::memset(Bb_, 0, sizeof(float) * size_t(kD) * Np_);",
        "    for (int r = 0; r < R_; ++r) for (int c = 0; c < C_; ++c) {",
        "      const int sq = r * C_ + c;",
        "      float xloc[12 * kD];",
        "      for (int h = 0; h < 6; ++h) {",
        "        const int p1 = (r + 2 + kHalfDR[h]) * PC + (c + 2 + kHalfDC[h]);",
        "        const int p2 = (r + 2 - kHalfDR[h]) * PC + (c + 2 - kHalfDC[h]);",
        "        for (int d = 0; d < kD; ++d) {",
        "          xloc[h*kD + d] = bgrid[size_t(d)*PR*PC + p1];",
        "          xloc[(6+h)*kD + d] = bgrid[size_t(d)*PR*PC + p2];",
        "        }",
        "      }",
        "      for (int i = 0; i < kD; ++i) Bb_[size_t(i)*Np_ + sq] = DotAvx2(wb_.Wc.data() + size_t(i)*(12*kD), xloc, 12*kD);",
        "    }",
        "    edge_pp_.assign(Np_, 0.0f); edge_pm_.assign(Np_, 0.0f); edge_mp_.assign(Np_, 0.0f); edge_mm_.assign(Np_, 0.0f);",
        "    for (int r = 0; r < R_; ++r) for (int c = 0; c < C_; ++c) {",
        "      const int sq = r * C_ + c;",
        "      const float etb = (r==0||r==R_-1)?1.0f:0.0f, elr = (c==0||c==C_-1)?1.0f:0.0f;",
        "      const float otb = float(r==0)-float(r==R_-1), olr = float(c==0)-float(c==C_-1);",
        "      edge_pp_[sq] = etb + elr; edge_pm_[sq] = etb - elr; edge_mp_[sq] = otb + olr; edge_mm_[sq] = otb - olr;",
        "    }",
        "    yk_ba_.resize(kNumStages); yk_bb_.resize(kNumStages);",
        "    for (int st = 0; st < kNumStages; ++st) {",
        "      yk_ba_[st].assign(size_t(kHp) * N_ * N_, 0.0f); yk_bb_[st].assign(size_t(kHp) * N_ * N_, 0.0f);",
        "      for (int h = 0; h < kHp; ++h) {",
        "        const double bh = wb_.stages[st].yk_b[h], xi = Softplus64(wb_.stages[st].yk_xi[h]) + 0.25;",
        "        const double tha = kLockedAxesDeg[h] * (3.14159265358979323846 / 180.0);",
        "        const double thb = (60.0 - kLockedAxesDeg[h]) * (3.14159265358979323846 / 180.0);",
        "        const double c2a = std::cos(2.0*tha), s2a = std::sin(2.0*tha), c2b = std::cos(2.0*thb), s2b = std::sin(2.0*thb);",
        "        for (int i = 0; i < N_; ++i) {",
        "          const int ri = i / C_, ci = i % C_;",
        "          for (int j = 0; j < N_; ++j) {",
        "            const double dr = double(ri - j / C_), dc = double(ci - j % C_);",
        "            const double x = dc + 0.5 * dr, y = 0.8660254037844386 * dr;",
        "            const double r2 = x*x + y*y, rr = std::sqrt(r2);",
        "            const double env = bh * std::exp(-rr / xi);",
        "            const double c2 = (rr > 1e-9) ? ((x*x - y*y) / r2) : 0.0;",
        "            const double s2 = (rr > 1e-9) ? ((2.0*x*y) / r2) : 0.0;",
        "            yk_ba_[st][(size_t(h)*N_ + i)*N_ + j] = float(env * (c2*c2a + s2*s2a));",
        "            yk_bb_[st][(size_t(h)*N_ + i)*N_ + j] = float(env * (c2*c2b + s2*s2b));",
        "          }",
        "        }",
        "      }",
        "    }",
        "    PackMat32(wb_.Wc.data(), kD, 12 * kD, Wc32_);",
        "  }",
        "",
        "  void ComputeField(const uint8_t* ct) noexcept {",
        "    // 12-direction neighbor shift + exact exchange GEMM",
        "    for (int h = 0; h < 6; ++h) {",
        "      const int dr = kHalfDR[h], dc = kHalfDC[h];",
        "      for (int d = 0; d < kD; ++d) {",
        "        const float* sd = S_ + size_t(d)*Np_;",
        "        float* d1 = xs1_ + size_t(h*kD + d)*Np_;",
        "        float* d2 = xs1_ + size_t((6+h)*kD + d)*Np_;",
        "        for (int r = 0; r < R_; ++r) for (int c = 0; c < C_; ++c) {",
        "          int r1 = r + dr, c1 = c + dc, r2 = r - dr, c2 = c - dc;",
        "          d1[r*C_+c] = (r1>=0&&r1<R_&&c1>=0&&c1<C_) ? sd[r1*C_+c1] : 0.0f;",
        "          d2[r*C_+c] = (r2>=0&&r2<R_&&c2>=0&&c2<C_) ? sd[r2*C_+c2] : 0.0f;",
        "        }",
        "        for (int sq = N_; sq < Nw32_; ++sq) { d1[sq] = 0.0f; d2[sq] = 0.0f; }",
        "      }",
        "    }",
        "    GemmPacked32Core<false, false, true, false>(Wc32_.data(), kD, 12*kD, xs1_, Nw32_, Np_, Bf_, Np_, nullptr, Bb_);",
        "    // On-site Ast[ct] @ S + hvec * (my - opp)",
        "    for (int sq = 0; sq < N_; ++sq) {",
        "      const int t = int(ct[sq]);",
        "      const float* A = wb_.Ast.data() + size_t(t)*kD*kD;",
        "      const float hs_s = (t == 0) ? 1.0f : ((t == 1) ? -1.0f : 0.0f);",
        "      float sloc[kD]; for (int j = 0; j < kD; ++j) sloc[j] = S_[size_t(j)*Np_ + sq];",
        "      for (int i = 0; i < kD; ++i) Bf_[size_t(i)*Np_ + sq] += DotAvx2(A + size_t(i)*kD, sloc, kD) + wb_.hvec[i] * hs_s;",
        "    }",
        "    // Exact Walsh-Hadamard onsite potential V_on",
        "    for (int k = 0; k < kP; ++k) {",
        "      const int a = 2*k, b = 2*k+1;",
        "      const float *sxa = S_+size_t(3*a)*Np_, *sya = sxa+Np_, *sza = sya+Np_;",
        "      const float *sxb = S_+size_t(3*b)*Np_, *syb = sxb+Np_, *szb = syb+Np_;",
        "      float *pp = qpp_+size_t(k)*Np_, *pm = qpm_+size_t(k)*Np_;",
        "      float *mp0 = qmp_+size_t(2*k)*Np_, *mp1 = mp0+Np_, *mm0 = qmm_+size_t(2*k)*Np_, *mm1 = mm0+Np_;",
        "      for (int sq = 0; sq < N_; ++sq) {",
        "        pp[sq]  = kInvSqrt2 * (sza[sq] - szb[sq]); pm[sq]  = kInvSqrt2 * (sza[sq] + szb[sq]);",
        "        mp0[sq] = kInvSqrt2 * (sxa[sq] + syb[sq]); mp1[sq] = kInvSqrt2 * (sya[sq] + sxb[sq]);",
        "        mm0[sq] = kInvSqrt2 * (sxa[sq] - syb[sq]); mm1[sq] = kInvSqrt2 * (sya[sq] - sxb[sq]);",
        "      }",
        "      for (int sq = N_; sq < Nw32_; ++sq) pp[sq]=pm[sq]=mp0[sq]=mp1[sq]=mm0[sq]=mm1[sq]=0.0f;",
        "    }",
        "    float *x0 = on_a_, *x1 = x0 + size_t(kMOn)*Np_, *x2 = x1 + size_t(kMOn)*Np_, *x3 = x2 + size_t(kMOn)*Np_;",
        "    GemmPacked32Core<false, false, false, false>(wb_.on_Wpp32.data(), kMOn, kP,   qpp_, Nw32_, Np_, x0, Np_);",
        "    GemmPacked32Core<false, false, false, false>(wb_.on_Wpm32.data(), kMOn, kP,   qpm_, Nw32_, Np_, x1, Np_);",
        "    GemmPacked32Core<false, false, false, false>(wb_.on_Wmp32.data(), kMOn, 2*kP, qmp_, Nw32_, Np_, x2, Np_);",
        "    GemmPacked32Core<false, false, false, false>(wb_.on_Wmm32.data(), kMOn, 2*kP, qmm_, Nw32_, Np_, x3, Np_);",
        "    for (int m = 0; m < kMOn; ++m) {",
        "      const float bo = wb_.on_bocc[m], bd = wb_.on_bdiff[m], bs = wb_.on_bsgn[m], al4 = wb_.on_al4[m];",
        "      float *p0 = x0+size_t(m)*Np_, *p1 = x1+size_t(m)*Np_, *p2 = x2+size_t(m)*Np_, *p3 = x3+size_t(m)*Np_;",
        "      for (int sq = 0; sq < N_; ++sq) {",
        "        const float ie = (ct[sq]==2)?1.0f:0.0f, sg = (ct[sq]==0)?1.0f:((ct[sq]==1)?-1.0f:0.0f);",
        "        const float v0 = p0[sq] + bo + bd * ie, v1 = p1[sq] + bs * sg, v2 = p2[sq], v3 = p3[sq];",
        "        const float g0 = al4 * std::tanh(v0+v1+v2+v3), g1 = al4 * std::tanh(v0+v1-v2-v3);",
        "        const float g2 = al4 * std::tanh(v0-v1+v2-v3), g3 = al4 * std::tanh(v0-v1-v2+v3);",
        "        p0[sq] = (g0+g1)+(g2+g3); p1[sq] = (g0+g1)-(g2+g3); p2[sq] = (g0-g1)+(g2-g3); p3[sq] = (g0-g1)-(g2-g3);",
        "      }",
        "      for (int sq = N_; sq < Nw32_; ++sq) p0[sq]=p1[sq]=p2[sq]=p3[sq]=0.0f;",
        "    }",
        "    float *bpp = on_b_, *bpm = bpp + size_t(kP)*Np_, *bmp = bpm + size_t(kP)*Np_, *bmm = bmp + size_t(2*kP)*Np_;",
        "    GemmPacked32Core<false, false, false, false>(wb_.on_WppT32.data(), kP,   kMOn, x0, Nw32_, Np_, bpp, Np_);",
        "    GemmPacked32Core<false, false, false, false>(wb_.on_WpmT32.data(), kP,   kMOn, x1, Nw32_, Np_, bpm, Np_);",
        "    GemmPacked32Core<false, false, false, false>(wb_.on_WmpT32.data(), 2*kP, kMOn, x2, Nw32_, Np_, bmp, Np_);",
        "    GemmPacked32Core<false, false, false, false>(wb_.on_WmmT32.data(), 2*kP, kMOn, x3, Nw32_, Np_, bmm, Np_);",
        "    for (int k = 0; k < kP; ++k) {",
        "      const int a = 2*k, b = 2*k+1;",
        "      for (int sq = 0; sq < N_; ++sq) {",
        "        Bf_[size_t(3*a+0)*Np_+sq] += kInvSqrt2 * (bmp[size_t(2*k)*Np_+sq]   + bmm[size_t(2*k)*Np_+sq]);",
        "        Bf_[size_t(3*a+1)*Np_+sq] += kInvSqrt2 * (bmp[size_t(2*k+1)*Np_+sq] + bmm[size_t(2*k+1)*Np_+sq]);",
        "        Bf_[size_t(3*a+2)*Np_+sq] += kInvSqrt2 * (bpm[size_t(k)*Np_+sq]     + bpp[size_t(k)*Np_+sq]);",
        "        Bf_[size_t(3*b+0)*Np_+sq] += kInvSqrt2 * (bmp[size_t(2*k+1)*Np_+sq] - bmm[size_t(2*k+1)*Np_+sq]);",
        "        Bf_[size_t(3*b+1)*Np_+sq] += kInvSqrt2 * (bmp[size_t(2*k)*Np_+sq]   - bmm[size_t(2*k)*Np_+sq]);",
        "        Bf_[size_t(3*b+2)*Np_+sq] += kInvSqrt2 * (bpm[size_t(k)*Np_+sq]     - bpp[size_t(k)*Np_+sq]);",
        "      }",
        "    }",
        "  }",
        "",
        "  void CayleyStep() noexcept {",
        "    for (int a = 0; a < kHs; ++a) {",
        "      const float wa = wb_.dt * wb_.om[a], ga = wb_.dt * wb_.gam[a];",
        "      float *sx = S_+size_t(3*a)*Np_, *sy = sx+Np_, *sz = sy+Np_;",
        "      const float *bx = Bf_+size_t(3*a)*Np_, *by = bx+Np_, *bz = by+Np_;",
        "      for (int sq = 0; sq < N_; ++sq) {",
        "        const float s0=sx[sq], s1=sy[sq], s2=sz[sq], b0=bx[sq], b1=by[sq], b2=bz[sq];",
        "        const float ox = wa*b0 + ga*(s1*b2 - s2*b1), oy = wa*b1 + ga*(s2*b0 - s0*b2), oz = wa*b2 + ga*(s0*b1 - s1*b0);",
        "        const float on2 = ox*ox + oy*oy + oz*oz, inv = 1.0f / (1.0f + 0.25f*on2), k1 = 1.0f - 0.25f*on2;",
        "        const float os = 0.5f * (ox*s0 + oy*s1 + oz*s2);",
        "        sx[sq] = (k1*s0 + (oy*s2 - oz*s1) + os*ox) * inv;",
        "        sy[sq] = (k1*s1 + (oz*s0 - ox*s2) + os*oy) * inv;",
        "        sz[sq] = (k1*s2 + (ox*s1 - oy*s0) + os*oz) * inv;",
        "      }",
        "    }",
        "  }",
        "",
        "  void ComputeStem(const uint8_t* ct) noexcept {",
        "    for (int k = 0; k < kP; ++k) {",
        "      const int a = 2*k, b = 2*k+1;",
        "      for (int sq = 0; sq < N_; ++sq) {",
        "        const float sax=S_[size_t(3*a)*Np_+sq], say=S_[size_t(3*a+1)*Np_+sq], saz=S_[size_t(3*a+2)*Np_+sq];",
        "        const float sbx=S_[size_t(3*b)*Np_+sq], sby=S_[size_t(3*b+1)*Np_+sq], sbz=S_[size_t(3*b+2)*Np_+sq];",
        "        const float bax=Bf_[size_t(3*a)*Np_+sq], bay=Bf_[size_t(3*a+1)*Np_+sq], baz=Bf_[size_t(3*a+2)*Np_+sq];",
        "        const float bbx=Bf_[size_t(3*b)*Np_+sq], bby=Bf_[size_t(3*b+1)*Np_+sq], bbz=Bf_[size_t(3*b+2)*Np_+sq];",
        "        const float tqax=say*baz-saz*bay, tqay=saz*bax-sax*baz, tqaz=sax*bay-say*bax;",
        "        const float tqbx=sby*bbz-sbz*bby, tqby=sbz*bbx-sbx*bbz, tqbz=sbx*bby-sby*bbx;",
        "        const float sba=sax*bax+say*bay+saz*baz, sbb=sbx*bbx+sby*bby+sbz*bbz;",
        "        const float q1a=sax*sax-say*say, q1b=sbx*sbx-sby*sby, q2a=2.0f*sax*say, q2b=2.0f*sbx*sby;",
        "        const float tn2a=tqax*tqax+tqay*tqay+tqaz*tqaz, tn2b=tqbx*tqbx+tqby*tqby+tqbz*tqbz;",
        "        fpp_[size_t(0*kP+k)*Np_+sq]=kInvSqrt2*(saz-sbz); fpp_[size_t(1*kP+k)*Np_+sq]=kInvSqrt2*(baz-bbz);",
        "        fpp_[size_t(2*kP+k)*Np_+sq]=kInvSqrt2*(sba+sbb); fpp_[size_t(3*kP+k)*Np_+sq]=kInvSqrt2*(q1a-q1b);",
        "        fpp_[size_t(4*kP+k)*Np_+sq]=kInvSqrt2*(q2a+q2b); fpp_[size_t(5*kP+k)*Np_+sq]=kInvSqrt2*(tn2a+tn2b);",
        "        fpm_[size_t(0*kP+k)*Np_+sq]=kInvSqrt2*(saz+sbz); fpm_[size_t(1*kP+k)*Np_+sq]=kInvSqrt2*(baz+bbz);",
        "        fpm_[size_t(2*kP+k)*Np_+sq]=kInvSqrt2*(sba-sbb); fpm_[size_t(3*kP+k)*Np_+sq]=kInvSqrt2*(q1a+q1b);",
        "        fpm_[size_t(4*kP+k)*Np_+sq]=kInvSqrt2*(q2a-q2b); fpm_[size_t(5*kP+k)*Np_+sq]=kInvSqrt2*(tn2a-tn2b);",
        "        fmp_[size_t(0*kP+k)*Np_+sq]=kInvSqrt2*(sax+sby); fmp_[size_t(1*kP+k)*Np_+sq]=kInvSqrt2*(say+sbx);",
        "        fmp_[size_t(2*kP+k)*Np_+sq]=kInvSqrt2*(bax+bby); fmp_[size_t(3*kP+k)*Np_+sq]=kInvSqrt2*(bay+bbx);",
        "        fmp_[size_t(4*kP+k)*Np_+sq]=kInvSqrt2*(tqax+tqby); fmp_[size_t(5*kP+k)*Np_+sq]=kInvSqrt2*(tqay+tqbx);",
        "        fmm_[size_t(0*kP+k)*Np_+sq]=kInvSqrt2*(sax-sby); fmm_[size_t(1*kP+k)*Np_+sq]=kInvSqrt2*(say-sbx);",
        "        fmm_[size_t(2*kP+k)*Np_+sq]=kInvSqrt2*(bax-bby); fmm_[size_t(3*kP+k)*Np_+sq]=kInvSqrt2*(bay-bbx);",
        "        fmm_[size_t(4*kP+k)*Np_+sq]=kInvSqrt2*(tqax-tqby); fmm_[size_t(5*kP+k)*Np_+sq]=kInvSqrt2*(tqay-tqbx);",
        "      }",
        "    }",
        "    for (int sq = 0; sq < N_; ++sq) {",
        "      const float ie = (ct[sq]==2)?1.0f:0.0f, sg = (ct[sq]==0)?1.0f:((ct[sq]==1)?-1.0f:0.0f);",
        "      fpp_[size_t(6*kP+0)*Np_+sq] = 1.0f - ie; fpp_[size_t(6*kP+1)*Np_+sq] = ie; fpp_[size_t(6*kP+2)*Np_+sq] = edge_pp_[sq];",
        "      fpm_[size_t(6*kP+0)*Np_+sq] = sg;        fpm_[size_t(6*kP+1)*Np_+sq] = edge_pm_[sq];",
        "      fmp_[size_t(6*kP+0)*Np_+sq] = edge_mp_[sq]; fmm_[size_t(6*kP+0)*Np_+sq] = edge_mm_[sq];",
        "    }",
        "    for (int c = 0; c < kFpp; ++c) for (int sq = N_; sq < Nw32_; ++sq) fpp_[size_t(c)*Np_+sq] = 0.0f;",
        "    for (int c = 0; c < kFpm; ++c) for (int sq = N_; sq < Nw32_; ++sq) fpm_[size_t(c)*Np_+sq] = 0.0f;",
        "    for (int c = 0; c < kFmp; ++c) for (int sq = N_; sq < Nw32_; ++sq) fmp_[size_t(c)*Np_+sq] = 0.0f;",
        "    for (int c = 0; c < kFmm; ++c) for (int sq = N_; sq < Nw32_; ++sq) fmm_[size_t(c)*Np_+sq] = 0.0f;",
        "    GemmPacked32Core<false, true,  false, false>(wb_.st_Wpp32.data(), kDeH, kFpp, fpp_, Nw32_, Np_, u_, Np_, wb_.st_bpp.data());",
        "    GemmPacked32Core<false, false, false, false>(wb_.st_Wpm32.data(), kDeH, kFpm, fpm_, Nw32_, Np_, u_ + size_t(kDeH)*Np_, Np_);",
        "    GemmPacked32Core<false, false, false, false>(wb_.st_Wmp32.data(), kDoH, kFmp, fmp_, Nw32_, Np_, u_ + size_t(kDe)*Np_, Np_);",
        "    GemmPacked32Core<false, false, false, false>(wb_.st_Wmm32.data(), kDoH, kFmm, fmm_, Nw32_, Np_, u_ + size_t(kDe+kDoH)*Np_, Np_);",
        "  }",
        "",
        "  void RunCatcherTick(int st_idx, float* Xc, const float* anchor, const float* extra_u_anchor) noexcept {",
        "    (void)extra_u_anchor;",
        "    const auto& st = wb_.stages[size_t(st_idx)];",
        "    // 0) Tether + RMSNorm",
        "    MultiAnchorSkipAvx2(Xc, anchor, st.alpha.data(), kDtot, Nw32_, Np_, true);",
        "    RmsNormAvx2<false>(Xc, st.g1.data(), kDtot, Nw32_, Np_, nx_);",
        "    // 1) Local C2 x sigma HEX_STENCIL_R1 (+ optional HEX_STENCIL_R2 2-bridge) + PW",
        "    float *loc_pp = loc_e_, *loc_pm = loc_e_ + size_t(kInPwE)*Np_;",
        "    float *loc_mp = loc_o_, *loc_mm = loc_o_ + size_t(kInPwO)*Np_;",
        "    auto eval_stencil = [&](const float* src, int nch, const float* dw, const float* drmp, const float* drmm,",
        "                            float* ys, float* ymp, float* ymm) {",
        "      for (int ch = 0; ch < nch; ++ch) {",
        "        const float* x = src + size_t(ch)*Np_;",
        "        const float *kd = dw + size_t(ch)*5, *kmp = drmp + size_t(ch)*3, *kmm = drmm + size_t(ch)*3;",
        "        float *os = ys + size_t(ch)*Np_, *omp = ymp + size_t(ch)*Np_, *omm = ymm + size_t(ch)*Np_;",
        "        for (int r = 0; r < R_; ++r) for (int c = 0; c < C_; ++c) {",
        "          auto at = [&](int rr, int cc) -> float { return (rr>=0&&rr<R_&&cc>=0&&cc<C_) ? x[rr*C_+cc] : 0.0f; };",
        "          float S6[6], D6[6];",
        "          for (int h = 0; h < 6; ++h) {",
        "            float a = at(r+kHalfDR[h], c+kHalfDC[h]), b = at(r-kHalfDR[h], c-kHalfDC[h]);",
        "            S6[h] = a + b; D6[h] = a - b;",
        "          }",
        "          const int sq = r*C_+c;",
        "          os[sq]  = kd[0]*x[sq] + kd[1]*(S6[0]+S6[1]) + kd[2]*S6[2] + kd[3]*S6[3] + kd[4]*(S6[4]+S6[5]);",
        "          omp[sq] = kmp[0]*(D6[0]+D6[1]) + kmp[1]*D6[3] + kmp[2]*(D6[4]-D6[5]);",
        "          omm[sq] = kmm[0]*(D6[0]-D6[1]) + kmm[1]*D6[2] + kmm[2]*(D6[4]+D6[5]);",
        "        }",
        "        for (int sq = N_; sq < Nw32_; ++sq) os[sq] = omp[sq] = omm[sq] = 0.0f;",
        "      }",
        "    };",
        "    eval_stencil(nx_,                    kDeH, st.dw_pp.data(), st.dr_mp_e.data(),            st.dr_mm_e.data(),            loc_pp, loc_mp+size_t(kDoH)*Np_,      loc_mm+size_t(kDoH+kDeH)*Np_);",
        "    eval_stencil(nx_+size_t(kDeH)*Np_,   kDeH, st.dw_pm.data(), st.dr_mp_e.data()+kDeH*3,     st.dr_mm_e.data()+kDeH*3,     loc_pm, loc_mm+size_t(kDoH)*Np_,      loc_mp+size_t(kDoH+kDeH)*Np_);",
        "    eval_stencil(nx_+size_t(kDe)*Np_,    kDoH, st.dw_mp.data(), st.dr_mp_o.data(),            st.dr_mm_o.data(),            loc_mp, loc_pp+size_t(kDeH)*Np_,      loc_pm+size_t(kDeH+kDoH)*Np_);",
        "    eval_stencil(nx_+size_t(kDe+kDoH)*Np_,kDoH,st.dw_mm.data(), st.dr_mp_o.data()+kDoH*3,     st.dr_mm_o.data()+kDoH*3,     loc_mm, loc_pm+size_t(kDeH)*Np_,      loc_pp+size_t(kDeH+kDoH)*Np_);",
    ])
    if has_r2:
        L.extend([
            "    // General HEX_STENCIL_R2 (C2 x sigma 2-bridge coupling) folded into local sector outputs",
            "    HexDepthwiseOrbitAvx2<kR2N, kR2BridgeTaps>(nx_,                    st.dw2_pp.data(), kDeH, R_, C_, Nw32_, Np_, kR2DR, kR2DC, kR2Orb, kR2Sgn, loc_pp, true);",
            "    HexDepthwiseOrbitAvx2<kR2N, kR2BridgeTaps>(nx_+size_t(kDeH)*Np_,   st.dw2_pm.data(), kDeH, R_, C_, Nw32_, Np_, kR2DR, kR2DC, kR2Orb, kR2Sgn, loc_pm, true);",
            "    HexDepthwiseOrbitAvx2<kR2N, kR2BridgeTaps>(nx_+size_t(kDe)*Np_,    st.dw2_mp.data(), kDoH, R_, C_, Nw32_, Np_, kR2DR, kR2DC, kR2Orb, kR2Sgn, loc_mp, true);",
            "    HexDepthwiseOrbitAvx2<kR2N, kR2BridgeTaps>(nx_+size_t(kDe+kDoH)*Np_,st.dw2_mm.data(),kDoH, R_, C_, Nw32_, Np_, kR2DR, kR2DC, kR2Orb, kR2Sgn, loc_mm, true);",
        ])
    L.extend([
        "    GemmPacked32Core<true, false, false, false>(st.pw_pp_s32.data(), kDeH, kInPwE, loc_pp, Nw32_, Np_, Xc, Np_);",
        "    GemmPacked32Core<true, false, false, false>(st.pw_pm_s32.data(), kDeH, kInPwE, loc_pm, Nw32_, Np_, Xc + size_t(kDeH)*Np_, Np_);",
        "    GemmPacked32Core<true, false, false, false>(st.pw_mp_s32.data(), kDoH, kInPwO, loc_mp, Nw32_, Np_, Xc + size_t(kDe)*Np_, Np_);",
        "    GemmPacked32Core<true, false, false, false>(st.pw_mm_s32.data(), kDoH, kInPwO, loc_mm, Nw32_, Np_, Xc + size_t(kDe+kDoH)*Np_, Np_);",
        "    // 2) Even-only 2D Yukawa Attention (inv_rms over ALL kDtot channels!)",
        "    for (int sq = 0; sq < N_; ++sq) {",
        "      float s2 = 0.0f; for (int c = 0; c < kDtot; ++c) { float v = Xc[size_t(c)*Np_+sq]; s2 += v*v; }",
        "      const float inv = 1.0f / std::sqrt(s2 * (1.0f / float(kDtot)) + 1e-6f);",
        "      for (int c = 0; c < kDe; ++c) nx_[size_t(c)*Np_+sq] = Xc[size_t(c)*Np_+sq] * inv * st.g3[c];",
        "    }",
        "    for (int c = 0; c < kDe; ++c) for (int sq = N_; sq < Nw32_; ++sq) nx_[size_t(c)*Np_+sq] = 0.0f;",
        "    PairProjPacked32(st.Wqkv_p32.data(), st.Wqkv_m32.data(), kHp*(2*kDh+kDve), kDeH, nx_, nx_+size_t(kDeH)*Np_, Nw32_, Np_, qkv_a_, qkv_b_);",
        "    auto run_attn = [&](const float* qkv, const float* bias_h, float* ae_out) {",
        "      const float* Q = qkv; const float* K = qkv + size_t(kHp*kDh)*Np_; const float* V = qkv + size_t(2*kHp*kDh)*Np_;",
        "      for (int h = 0; h < kHp; ++h) {",
        "        const float* bh = bias_h + size_t(h)*N_*N_;",
        "        for (int i = 0; i < N_; ++i) {",
        "          float mx = -1e30f;",
        "          for (int j = 0; j < N_; ++j) {",
        "            float s = bh[size_t(i)*N_ + j];",
        "            for (int d = 0; d < kDh; ++d) s += Q[size_t(h*kDh+d)*Np_+i] * K[size_t(h*kDh+d)*Np_+j];",
        "            att_sc_[j] = s; if (s > mx) mx = s;",
        "          }",
        "          float es = 0.0f;",
        "          for (int j = 0; j < N_; ++j) { att_sc_[j] = std::exp(att_sc_[j] - mx); es += att_sc_[j]; }",
        "          const float iv = 1.0f / es;",
        "          for (int j = 0; j < N_; ++j) att_sc_[j] *= iv;",
        "          for (int d = 0; d < kDve; ++d) {",
        "            ae_out[size_t(h*kDve+d)*Np_ + i] = DotAvx2(att_sc_, V + size_t(h*kDve+d)*Np_, N_);",
        "          }",
        "        }",
        "        for (int d = 0; d < kDve; ++d) for (int sq = N_; sq < Nw32_; ++sq) ae_out[size_t(h*kDve+d)*Np_+sq] = 0.0f;",
        "      }",
        "    };",
        "    run_attn(qkv_a_, yk_ba_[size_t(st_idx)].data(), ae_a_);",
        "    run_attn(qkv_b_, yk_bb_[size_t(st_idx)].data(), ae_b_);",
        "    for (int c = 0; c < kHp*kDve; ++c) {",
        "      float *pa = ae_a_ + size_t(c)*Np_, *pb = ae_b_ + size_t(c)*Np_;",
        "      for (int sq = 0; sq < Nw32_; sq += 8) {",
        "        __m256 a = _mm256_load_ps(pa+sq), b = _mm256_load_ps(pb+sq);",
        "        _mm256_store_ps(pa+sq, _mm256_add_ps(a, b)); _mm256_store_ps(pb+sq, _mm256_sub_ps(a, b));",
        "      }",
        "    }",
        "    GemmPacked32Core<true, false, false, false>(st.Woe_pp_s32.data(), kDeH, kHp*kDve, ae_a_, Nw32_, Np_, Xc, Np_);",
        "    GemmPacked32Core<true, false, false, false>(st.Woe_pm_s32.data(), kDeH, kHp*kDve, ae_b_, Nw32_, Np_, Xc + size_t(kDeH)*Np_, Np_);",
        "    // 3) RMSNorm + GLOBAL_POOL_SE",
        "    RmsNormAvx2<false>(Xc, st.g2.data(), kDtot, Nw32_, Np_, nx_);",
        "    alignas(64) float ctx_pp[kCpp], ctx_pm[kDeH], se_h[kSeR], se_pp[kCpp], se_pm_h[kSePmR], se_pm[kDeH];",
        "    const float invN = 1.0f / float(N_);",
        "    for (int c = 0; c < kDeH; ++c) {",
        "      float mp = 0, mm = 0, rp = 0, rm = 0;",
        "      const float *ep = nx_+size_t(c)*Np_, *em = nx_+size_t(kDeH+c)*Np_;",
        "      for (int sq = 0; sq < N_; ++sq) { mp+=ep[sq]; mm+=em[sq]; rp+=ep[sq]*ep[sq]; rm+=em[sq]*em[sq]; }",
        "      ctx_pp[c] = mp*invN; ctx_pp[kDeH+c] = std::sqrt(rp*invN+1e-6f); ctx_pp[2*kDeH+c] = std::sqrt(rm*invN+1e-6f);",
        "      ctx_pm[c] = mm*invN;",
        "    }",
        "    for (int c = 0; c < kDoH; ++c) {",
        "      float rp = 0, rm = 0;",
        "      const float *op = nx_+size_t(kDe+c)*Np_, *om = nx_+size_t(kDe+kDoH+c)*Np_;",
        "      for (int sq = 0; sq < N_; ++sq) { rp+=op[sq]*op[sq]; rm+=om[sq]*om[sq]; }",
        "      ctx_pp[3*kDeH+c] = std::sqrt(rp*invN+1e-6f); ctx_pp[3*kDeH+kDoH+c] = std::sqrt(rm*invN+1e-6f);",
        "    }",
        "    MatVecBiasAvx2<false>(st.se_W1pp.data(), nullptr,          kSeR,   kCpp,   ctx_pp, se_h);",
        "    MatVecBiasAvx2<false>(st.se_W2pp.data(), st.se_bpp.data(), kCpp,   kSeR,   se_h,   se_pp);",
        "    MatVecBiasAvx2<false>(st.se_W1pm.data(), nullptr,          kSePmR, kDeH,   ctx_pm, se_pm_h);",
        "    MatVecBiasAvx2<false>(st.se_W2pm.data(), nullptr,          kDeH,   kSePmR, se_pm_h,se_pm);",
        "    for (int c = 0; c < kDeH; ++c) {",
        "      const __m256 sp = _mm256_set1_ps(1.0f+se_pp[c]), sm = _mm256_set1_ps(1.0f+se_pp[kDeH+c]);",
        "      const __m256 bp = _mm256_set1_ps(se_pp[2*kDeH+c]), bm = _mm256_set1_ps(se_pm[c]);",
        "      float *ep = nx_+size_t(c)*Np_, *em = nx_+size_t(kDeH+c)*Np_;",
        "      for (int v = 0; v < Nw32_; v += 8) {",
        "        _mm256_store_ps(ep+v, _mm256_fmadd_ps(_mm256_load_ps(ep+v), sp, bp));",
        "        _mm256_store_ps(em+v, _mm256_fmadd_ps(_mm256_load_ps(em+v), sm, bm));",
        "      }",
        "    }",
        "    for (int c = 0; c < kDoH; ++c) {",
        "      const __m256 sp = _mm256_set1_ps(1.0f+se_pp[3*kDeH+c]), sm = _mm256_set1_ps(1.0f+se_pp[3*kDeH+kDoH+c]);",
        "      float *op = nx_+size_t(kDe+c)*Np_, *om = nx_+size_t(kDe+kDoH+c)*Np_;",
        "      for (int v = 0; v < Nw32_; v += 8) {",
        "        _mm256_store_ps(op+v, _mm256_mul_ps(_mm256_load_ps(op+v), sp));",
        "        _mm256_store_ps(om+v, _mm256_mul_ps(_mm256_load_ps(om+v), sm));",
        "      }",
        "    }",
        "    // 4) VARIATIONAL_HUBER_PHI4 (Even + Odd + Odd x Odd Chiral Flux)",
        "    const float *eps = nx_, *ems = nx_+size_t(kDeH)*Np_, *ops = nx_+size_t(kDe)*Np_, *oms = nx_+size_t(kDe+kDoH)*Np_;",
        "    auto eval_phi4 = [&](int hid, const float* Wgp, const float* Wgm, int hg, const float* xgp, const float* xgm,",
        "                         const float* Wup, const float* Wum, int hu, const float* xup, const float* xum,",
        "                         const float* coef, const float* ak,",
        "                         const float* Wdp, const float* Wdm, const float* Wup4p, const float* Wup4m,",
        "                         const float* Wgp4p, const float* Wgp4m, int dy, int dyb,",
        "                         float* Yp, float* Ym, float* Ybp, float* Ybm) {",
        "      float *ga = cb_a_, *gb = ga + size_t(hid)*Np_, *ua = gb + size_t(hid)*Np_, *ub = ua + size_t(hid)*Np_;",
        "      float *hp = ub + size_t(hid)*Np_, *hm = hp + size_t(hid)*Np_;",
        "      PairProjPacked32(Wgp, Wgm, hid, hg, xgp, xgm, Nw32_, Np_, ga, gb);",
        "      PairProjPacked32(Wup, Wum, hid, hu, xup, xum, Nw32_, Np_, ua, ub);",
        "      const __m256 v1 = _mm256_set1_ps(1.0f);",
        "      for (int m = 0; m < hid; ++m) {",
        "        const __m256 c1 = _mm256_set1_ps(coef[2*m+0]), c2 = _mm256_set1_ps(coef[2*m+1]), vak = _mm256_set1_ps(ak[m]);",
        "        float *pga = ga+size_t(m)*Np_, *pgb = gb+size_t(m)*Np_, *pua = ua+size_t(m)*Np_, *pub = ub+size_t(m)*Np_;",
        "        float *php = hp+size_t(m)*Np_, *phm = hm+size_t(m)*Np_;",
        "        for (int v = 0; v < Nw32_; v += 8) {",
        "          const __m256 g0 = _mm256_load_ps(pga+v), g1 = _mm256_load_ps(pgb+v);",
        "          const __m256 u0 = _mm256_load_ps(pua+v), u1 = _mm256_load_ps(pub+v);",
        "          const __m256 g02 = _mm256_mul_ps(g0, g0), g12 = _mm256_mul_ps(g1, g1);",
        "          const __m256 u02 = _mm256_mul_ps(u0, u0), u12 = _mm256_mul_ps(u1, u1);",
        "          const __m256 h0 = _mm256_mul_ps(_mm256_fmadd_ps(c2, g02, _mm256_mul_ps(c1, g0)), u0);",
        "          const __m256 h1 = _mm256_mul_ps(_mm256_fmadd_ps(c2, g12, _mm256_mul_ps(c1, g1)), u1);",
        "          const __m256 w0 = RsqrtNr256(_mm256_fmadd_ps(vak, _mm256_mul_ps(g02, u02), v1));",
        "          const __m256 w1 = RsqrtNr256(_mm256_fmadd_ps(vak, _mm256_mul_ps(g12, u12), v1));",
        "          const __m256 eu0 = _mm256_mul_ps(_mm256_mul_ps(w0, g02), u0), eu1 = _mm256_mul_ps(_mm256_mul_ps(w1, g12), u1);",
        "          const __m256 eg0 = _mm256_mul_ps(_mm256_mul_ps(w0, u02), g0), eg1 = _mm256_mul_ps(_mm256_mul_ps(w1, u12), g1);",
        "          _mm256_store_ps(php+v, _mm256_add_ps(h0, h1));   _mm256_store_ps(phm+v, _mm256_sub_ps(h0, h1));",
        "          _mm256_store_ps(pua+v, _mm256_add_ps(eu0, eu1)); _mm256_store_ps(pub+v, _mm256_sub_ps(eu0, eu1));",
        "          _mm256_store_ps(pga+v, _mm256_add_ps(eg0, eg1)); _mm256_store_ps(pgb+v, _mm256_sub_ps(eg0, eg1));",
        "        }",
        "      }",
        "      GemmPacked32Core<true, false, false, false>(Wdp,   dy,  hid, hp, Nw32_, Np_, Yp,  Np_);",
        "      GemmPacked32Core<true, false, false, false>(Wdm,   dy,  hid, hm, Nw32_, Np_, Ym,  Np_);",
        "      GemmPacked32Core<true, false, false, false>(Wup4p, dy,  hid, ua, Nw32_, Np_, Yp,  Np_);",
        "      GemmPacked32Core<true, false, false, false>(Wup4m, dy,  hid, ub, Nw32_, Np_, Ym,  Np_);",
        "      GemmPacked32Core<true, false, false, false>(Wgp4p, dyb, hid, ga, Nw32_, Np_, Ybp, Np_);",
        "      GemmPacked32Core<true, false, false, false>(Wgp4m, dyb, hid, gb, Nw32_, Np_, Ybm, Np_);",
        "    };",
        "    eval_phi4(kMe, st.Wge_p32.data(), st.Wge_m32.data(), kDeH, eps, ems, st.Wue_p32.data(), st.Wue_m32.data(), kDeH, eps, ems,",
        "              st.cb_ce.data(), st.ak_e.data(), st.Wde_pp_s32.data(), st.Wde_pm_s32.data(),",
        "              st.Wue_p4_p32.data(), st.Wue_p4_m32.data(), st.Wge_p4_p32.data(), st.Wge_p4_m32.data(),",
        "              kDeH, kDeH, Xc, Xc+size_t(kDeH)*Np_, Xc, Xc+size_t(kDeH)*Np_);",
        "    eval_phi4(kMo, st.Wgo_p32.data(), st.Wgo_m32.data(), kDeH, eps, ems, st.Wuo_p32.data(), st.Wuo_m32.data(), kDoH, ops, oms,",
        "              st.cb_co.data(), st.ak_o.data(), st.Wdo_mp_s32.data(), st.Wdo_mm_s32.data(),",
        "              st.Wuo_p4_p32.data(), st.Wuo_p4_m32.data(), st.Wgo_p4_p32.data(), st.Wgo_p4_m32.data(),",
        "              kDoH, kDeH, Xc+size_t(kDe)*Np_, Xc+size_t(kDe+kDoH)*Np_, Xc, Xc+size_t(kDeH)*Np_);",
        "    // Odd x Odd Chiral Flux",
        "    float *p1a = oo_a_, *p1b = p1a + size_t(kMoo)*Np_, *p2a = p1b + size_t(kMoo)*Np_, *p2b = p2a + size_t(kMoo)*Np_;",
        "    PairProjPacked32(st.oo_W1_p32.data(), st.oo_W1_m32.data(), kMoo, kDoH, ops, oms, Nw32_, Np_, p1a, p1b);",
        "    PairProjPacked32(st.oo_W2_p32.data(), st.oo_W2_m32.data(), kMoo, kDoH, ops, oms, Nw32_, Np_, p2a, p2b);",
        "    for (int m = 0; m < kMoo; ++m) {",
        "      float *a1 = p1a+size_t(m)*Np_, *b1 = p1b+size_t(m)*Np_, *a2 = p2a+size_t(m)*Np_, *b2 = p2b+size_t(m)*Np_;",
        "      for (int v = 0; v < Nw32_; v += 8) {",
        "        const __m256 oa = _mm256_mul_ps(_mm256_load_ps(a1+v), _mm256_load_ps(a2+v));",
        "        const __m256 ob = _mm256_mul_ps(_mm256_load_ps(b1+v), _mm256_load_ps(b2+v));",
        "        _mm256_store_ps(a1+v, _mm256_add_ps(oa, ob)); _mm256_store_ps(b1+v, _mm256_sub_ps(oa, ob));",
        "      }",
        "    }",
        "    GemmPacked32Core<true, false, false, false>(st.oo_Wpp_s32.data(), kDeH, kMoo, p1a, Nw32_, Np_, Xc, Np_);",
        "    GemmPacked32Core<true, false, false, false>(st.oo_Wpm_s32.data(), kDeH, kMoo, p1b, Nw32_, Np_, Xc+size_t(kDeH)*Np_, Np_);",
    ])
    if has_u_skip and not has_u_skip_blend:
        L.append("    // 5) MULTI_ANCHOR_SKIP: Stage-1(u_stem) -> Stage-2B direct skip anchor")
        L.append("    if (extra_u_anchor) {")
        if u_skip_rank > 0:
            L.append("      GemmPacked32Core<false, false, false, false>(st.skip_u_in32.data(), kUSkipRank, kDtot, extra_u_anchor, Nw32_, Np_, skip_h_, Np_);")
            L.append("      GemmPacked32Core<true,  false, false, false>(st.skip_u_out32.data(), kDtot, kUSkipRank, skip_h_, Nw32_, Np_, Xc, Np_);")
        else:
            L.append("      MultiAnchorSkipAvx2(Xc, extra_u_anchor, st.skip_u_gate.data(), kDtot, Nw32_, Np_, false);")
        L.append("    }")
    L.extend([
        "  }",
        "",
        "  void RunReadout(const uint8_t* ct, float* logits, float* val_out, float* mar_out) noexcept {",
        "    RmsNormAvx2<false>(XB_, wb_.gf.data(), kDtot, Nw32_, Np_, nx_);",
        "    const int n_buf = std::max(256, Nw32_);",
        "    float* z    = rd_z_;",
        "    float* vz   = z + kZ;",
        "    float* weff = vz + kPr;",
        "    float* lg   = weff + kDe;",
        "    float* pp   = lg + n_buf;",
        "    float* zv   = pp + n_buf;",
        "    const float invN = 1.0f / float(N_);",
        "    for (int c = 0; c < kDe; ++c) {",
        "      float mu = 0, r2 = 0; const float* xc = nx_+size_t(c)*Np_;",
        "      for (int sq = 0; sq < N_; ++sq) { mu += xc[sq]; r2 += xc[sq]*xc[sq]; }",
        "      z[c] = mu * invN; z[kDe+c] = std::sqrt(r2 * invN + 1e-6f);",
        "    }",
        "    for (int c = 0; c < kDo; ++c) {",
        "      float r2 = 0; const float* xc = nx_+size_t(kDe+c)*Np_;",
        "      for (int sq = 0; sq < N_; ++sq) r2 += xc[sq]*xc[sq];",
        "      z[2*kDe+c] = std::sqrt(r2 * invN + 1e-6f);",
        "    }",
        "    int cnt[3] = {0, 0, 0}; for (int sq = 0; sq < N_; ++sq) ++cnt[ct[sq]];",
        "    for (int q = 0; q < 3; ++q) z[2*kDe+kDo+q] = float(cnt[q]) * invN;",
        "    MatVecBiasAvx2<false>(wb_.p_V.data(), nullptr, kPr, kZ, z, vz);",
        "    for (int c = 0; c < kDe; ++c) {",
        "      float w = wb_.p_w[c]; for (int r = 0; r < kPr; ++r) w += vz[r] * wb_.p_U[size_t(r)*kDe+c];",
        "      weff[c] = w;",
        "    }",
        "    for (int sq = 0; sq < N_; ++sq) {",
        "      float a = wb_.p_b; for (int c = 0; c < kDe; ++c) a += weff[c] * nx_[size_t(c)*Np_+sq];",
        "      lg[sq] = a;",
        "    }",
        "    if (logits) std::memcpy(logits, lg, sizeof(float) * size_t(N_));",
        "    const bool any_emp = (cnt[2] > 0);",
        "    float mx = -1e30f;",
        "    for (int sq = 0; sq < N_; ++sq) if (!any_emp || ct[sq] == 2) mx = std::max(mx, lg[sq]);",
        "    float ps = 0.0f;",
        "    for (int sq = 0; sq < N_; ++sq) { pp[sq] = (!any_emp || ct[sq] == 2) ? std::exp(lg[sq] - mx) : 0.0f; ps += pp[sq]; }",
        "    const float ip = 1.0f / std::max(ps, 1e-12f);",
        "    for (int sq = 0; sq < N_; ++sq) pp[sq] *= ip;",
        "    for (int c = 0; c < kDe; ++c) { zv[c] = z[c]; zv[kDe+c] = DotAvx2(pp, nx_+size_t(c)*Np_, N_); }",
        "    if (val_out) *val_out = std::tanh(DotAvx2(wb_.h_wv.data(), zv, kZVal) + wb_.h_bv);",
        "    if (mar_out) *mar_out = std::tanh(DotAvx2(wb_.h_wm.data(), zv, kZVal) + wb_.h_bm);",
        "  }",
        "",
        "  const WeightBank& wb_;",
        "  int R_, C_, N_, Nw32_, Np_;",
        "  float *S_, *Bf_, *Bb_, *xs1_, *qpp_, *qpm_, *qmp_, *qmm_, *on_a_, *on_b_;",
        "  float *fpp_, *fpm_, *fmp_, *fmm_, *u_, *XA_, *XB_, *anchor_2b_, *nx_;",
        "  float *loc_e_, *loc_o_, *qkv_a_, *qkv_b_, *ae_a_, *ae_b_, *cb_a_, *oo_a_, *skip_h_, *att_sc_, *rd_z_;",
        "  std::vector<float> Wc32_, edge_pp_, edge_pm_, edge_mp_, edge_mm_;",
        "  std::vector<std::vector<float>> yk_ba_, yk_bb_;",
        "};",
    ])


def generate_from_fused_plan(
    plan_path: str,
    out_path: str,
    name: Optional[str] = None,
    meta_json: Optional[str] = None,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Compile ANY `spinorflow.v3.fused_plan` JSON into a zero-spill AVX2+FMA+AVX-VNNI header."""
    with open(plan_path, "r", encoding="utf-8") as f:
        plan = json.load(f)

    val_info = _v3_validate_plan(plan)
    tag = _v3_c_ident(name if name else str(plan.get("model_name", "spinor_v3")))
    board = plan.get("board", {})
    R = int(board.get("R", 11))
    C = int(board.get("C", 11))
    N = int(board.get("N", R * C))
    cpu_sched = plan.get("cpu_schedule", {})
    isa = str(cpu_sched.get("isa", "avx2_fma_vnni"))
    enable_vnni = "vnni" in isa.lower()
    tile_c = int(cpu_sched.get("tile_c", 32))
    l1_k_blk = int(cpu_sched.get("l1_k_blk", 64))
    peak_ymms = int(cpu_sched.get("peak_ymms", 16))
    vnni_ops = list(cpu_sched.get("vnni_eligible_ops", []))
    fmt_tag = str(plan.get("format_tag", "custom"))
    fp = plan.get("footprint", {})
    quant_luts = plan.get("quant_luts", {})

    L: List[str] = [
        "#pragma once",
        "// =============================================================================",
        f"// SpinorFlow v3 :: General Fusion Plan -> Zero-Spill AVX2/FMA/VNNI C++20 Header",
        f"//   Namespace    : spinor_turbo::avx2_v3_{tag}",
        f"//   Model / Fmt  : {plan.get('model_name', tag)} ({fmt_tag})",
        f"//   Board        : {R}x{C} (N={N}) | ISA={isa} | tile_c={tile_c} l1_k_blk={l1_k_blk}",
        f"//   Footprint    : {fp.get('deployed_tensors', len(val_info['live_weights']))} tensors, "
        f"{fp.get('deployed_params', 0)} params, {fp.get('deployed_payload_bytes', 0)} B payload",
        f"//   DCE Pruned   : {len(val_info['dce_ops'])} dead op(s), {val_info['dce_saved_bytes']} B aux eliminated",
        f"//   VNNI Ops     : {len(vnni_ops)} eligible | Peak YMMs={peak_ymms} <= 16 (0 spills)",
        "// =============================================================================",
        "#include <immintrin.h>",
        "#include <algorithm>",
        "#include <cmath>",
        "#include <cstdint>",
        "#include <cstdlib>",
        "#include <cstring>",
        "#include <fstream>",
        "#include <stdexcept>",
        "#include <string>",
        "#include <vector>",
        "",
        "namespace spinor_turbo {",
        f"namespace avx2_v3_{tag} {{",
        "",
        f"static constexpr int kBoardR             = {R};",
        f"static constexpr int kBoardC             = {C};",
        f"static constexpr int kBoardN             = {N};",
        f"static constexpr int kTileC              = {tile_c};",
        f"static constexpr int kL1KBlk             = {l1_k_blk};",
        f"static constexpr int kPeakYmms           = {peak_ymms};",
        f"static constexpr bool kEnableVnni        = {'true' if enable_vnni else 'false'};",
        f"static constexpr int kVnniEligibleOps    = {len(vnni_ops)};",
        f"static constexpr int kDeployedTensors    = {len(val_info['live_weights'])};",
        f"static constexpr int kDeployedParams     = {int(fp.get('deployed_params', 0))};",
        f"static constexpr int kDeployedBytes      = {int(fp.get('deployed_payload_bytes', 0))};",
        f"static constexpr int kDceRemovedOps      = {len(val_info['dce_ops'])};",
        f"static constexpr int kDceSavedBytes      = {val_info['dce_saved_bytes']};",
        "static_assert(kPeakYmms <= 16, \"AVX2 peak live YMM count must be <= 16 for zero spills\");",
        "",
    ]

    # Emit table-driven quantization LUTs directly from plan["quant_luts"]
    emitted_luts = set()
    for lid, spec in quant_luts.items():
        vals = spec.get("values", []) if isinstance(spec, dict) else spec
        if not vals:
            continue
        cid = _v3_c_ident(lid)
        arr_s = ", ".join(_v3_f32_lit(float(x)) for x in vals)
        L.append(f"static constexpr float kLut_{cid}[{len(vals)}] = {{ {arr_s} }};")
        emitted_luts.add(cid)
    if not any(k.startswith("nf4") for k in emitted_luts):
        L.append(
            "static constexpr float kLut_nf4_g32[16] = { -1.0f, -0.6961928009986877f, -0.5250730514526367f, "
            "-0.39491748809814453f, -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f, "
            "0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f, "
            "0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f };"
        )
    if not any(k.startswith("nf3") for k in emitted_luts):
        L.append(
            "static constexpr float kLut_nf3_g16[8] = { -1.0f, -0.6245087004971314f, -0.3513122541179007f, "
            "-0.1138941218785230f, 0.1138941218785230f, 0.3513122541179007f, 0.6245087004971314f, 1.0f };"
        )
    L.append("")

    _v3_emit_common_avx2_primitives(L, enable_vnni=enable_vnni)

    # Dispatch strictly by general graph IR op composition (zero hardcoded model names!)
    op_kinds = {str(op["op"]) for op in val_info["ops"]}
    if "S2_LLG_STEP" in op_kinds and "COUPLED_FIXED_POINT_LOOP" in op_kinds:
        _v3_emit_pdec_spinor_engine(L, plan, val_info)
    else:
        _v3_emit_b128_katahex_engine(L, plan, val_info)

    L.extend([
        "",
        f"}}  // namespace avx2_v3_{tag}",
        "}  // namespace spinor_turbo",
        "",
    ])

    hdr = "\n".join(L)
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(hdr)

    meta = {
        "schema_version": "spinorflow.v3.avx2_codegen_meta",
        "tag": tag,
        "format_tag": fmt_tag,
        "isa": isa,
        "out_path": os.path.basename(out_path),
        "header_bytes": len(hdr.encode("utf-8")),
        "deployed_tensors": len(val_info["live_weights"]),
        "deployed_params": int(fp.get("deployed_params", 0)),
        "deployed_payload_bytes": int(fp.get("deployed_payload_bytes", 0)),
        "dce_removed_ops": len(val_info["dce_ops"]),
        "dce_saved_bytes": val_info["dce_saved_bytes"],
        "vnni_eligible_ops": len(vnni_ops),
        "peak_ymms": peak_ymms,
    }
    if meta_json:
        mp = os.path.dirname(os.path.abspath(meta_json))
        if mp:
            os.makedirs(mp, exist_ok=True)
        with open(meta_json, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2)

    if not quiet:
        print(
            f"[spinor_codegen_avx2:v3] emitted {out_path} ({meta['header_bytes']/1024.0:.1f} KiB) | "
            f"tag={tag} fmt={fmt_tag} isa={isa} {R}x{C} tensors={meta['deployed_tensors']} "
            f"bytes={meta['deployed_payload_bytes']}B dce_ops={meta['dce_removed_ops']} ({meta['dce_saved_bytes']}B) "
            f"vnni_ops={meta['vnni_eligible_ops']} peak_ymms={peak_ymms}"
        )
    return meta


def main():
    ap = argparse.ArgumentParser(
        description="SpinorFlow Generic IR (.mgv3/.mgv4 OR v3 fused_plan.json) -> Zero-Spill C++20 AVX2+FMA+AVX-VNNI Codegen"
    )
    ap.add_argument("--ckpt", default="", help="Path to input .mgv3 or .mgv4 checkpoint (v1/v2 mode)")
    ap.add_argument("--plan", default="", help="Path to input spinorflow.v3.fused_plan JSON (v3 general fusion mode)")
    ap.add_argument("--name", default="", help="Model tag name (e.g. hex9_p5_v2, s8_spinorflow_128k, katahex_128k)")
    ap.add_argument("--out", required=True, help="Output C++20 header path (e.g. generated/tag_avx2.h)")
    ap.add_argument("--meta-json", default="", help="Optional metadata JSON path for v3 plan lowering")
    ap.add_argument("--quiet", action="store_true", help="Suppress stdout banner")
    args = ap.parse_args()

    if args.plan:
        generate_from_fused_plan(
            args.plan,
            args.out,
            name=args.name or None,
            meta_json=args.meta_json or None,
            quiet=args.quiet,
        )
        return

    if not args.ckpt or not args.name:
        raise SystemExit("error: either --plan <fused_plan.json> OR (--ckpt <file.mgv3> --name <tag>) is required.")

    model = load_mgv3(args.ckpt)
    hdr = generate_header(model, args.name)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(hdr)

    if not args.quiet:
        g = model["game"]
        print(
            f"[spinor_codegen_avx2] emitted {args.out} ({len(hdr)/1024.0:.1f} KiB) | "
            f"MGV{model['format_version']} tag={args.name} game_id={g['game_id']} {g['R']}x{g['C']} C_in={g['C_in']} "
            f"H={model['H']} d={model['d_hid']} K={model['K']} dt=1/{1<<model['k_halves']} "
            f"Km={model['Km']} V={int(model['vcycle'])} g={len(model['frozen'])} "
            f"teth={model['tether_mode']}(r0={model['tether_rank']}) G={model['mlp_groups']}(rc={model['mlp_cross_rank']}) "
            f"erel_r={model['erel_rank']} val_m={model['val_head_mode']} promo_m={model['promo_mode']}"
        )


if __name__ == "__main__":
    main()
