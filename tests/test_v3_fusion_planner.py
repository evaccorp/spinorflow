#!/usr/bin/env python3
"""End-to-end CPU-only test of SpinorFlow v3 General Fusion Planner (`spinor_v3_fusion.py`).
   Verifies schema contract, exact byte accounting, AUX_DISCARD_HEAD DCE, SMEM coloring,
   cmem[3] packing, and 3-family generality (S7_xaxb_128k, S8_spinorflow_128k, KataHex-128k).
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile


def _write_synthetic_s8_pdec1(path: str, plan: dict) -> None:
    """Emit a byte-exact synthetic PDEC1 ver=4 ncfg=60 binary matching the frozen S8 plan."""
    q_to_kind = {"FP32": 0, "ROW_I8": 1, "VEC_I8": 1, "FP16": 2, "NF4_G32": 3, "NF3_G16_U8": 4}
    iv = [0] * 60
    iv[0], iv[1], iv[2], iv[3] = 12, 24, 4, 48
    iv[4], iv[5], iv[6], iv[7], iv[8], iv[10] = 40, 16, 224, 64, 48, 32
    iv[11], iv[12], iv[13], iv[14], iv[15], iv[16], iv[17] = 8, 2, 3, 4, 16, 0, 32
    iv[36], iv[37], iv[42] = 1, 154, 16
    iv[46], iv[48], iv[49] = 122, 32, 1
    iv[50], iv[51], iv[52], iv[53], iv[54] = 2, 4, 4, 1, 1
    iv[55], iv[56], iv[57], iv[58], iv[59] = 16, 2, 2, 1, 1
    fc = [0.18, 0.20, 0.85, 0.85, 0.05, 0.0, 0.0, 0.0]
    with open(path, "wb") as f:
        f.write(b"PDEC1\x00\x00\x00")
        f.write(struct.pack("<II", 4, 60))
        f.write(struct.pack("<60i", *iv))
        f.write(struct.pack("<8f", *fc))
        for w in plan["weight_manifest"]:
            q = w["quant"]
            k = q_to_kind[q]
            is_row_mat = q in ("ROW_I8", "NF4_G32", "NF3_G16_U8")
            rows = int(w["rows"]) if is_row_mat else 1
            cols = (int(w["rows"]) * int(w["cols"])) // rows
            f.write(struct.pack("<III", k, rows, cols))
            f.write(b"\x00" * int(w["packed_bytes"]))


def main() -> None:
    repo = os.getcwd()
    planner = os.path.join(repo, "tools", "spinor_v3_fusion.py")
    assert os.path.isfile(planner), f"Missing {planner}"

    with tempfile.TemporaryDirectory() as tmp:
        for preset, exp_tensors, exp_params, exp_bytes, exp_dce in [
            ("s7_xaxb_128k", 144, 175841, 127390, 0),
            ("s8_spinorflow_128k", 154, 223333, 126726, 2),
            ("katahex_128k", 121, 219347, 124846, 0),
        ]:
            out_p = os.path.join(tmp, f"{preset}.json")
            subprocess.run(
                [sys.executable, planner, "--preset", preset, "--gpu-arch", "sm_89", "--out", out_p],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            p = json.loads(open(out_p, "r", encoding="utf-8").read())
            assert p["schema_version"] == "spinorflow.v3.fused_plan"
            assert p["resource_verdict"]["passed"] is True, p["resource_verdict"]
            assert p["footprint"]["deployed_tensors"] == exp_tensors
            assert p["footprint"]["deployed_params"] == exp_params
            assert p["footprint"]["deployed_payload_bytes"] == exp_bytes
            assert p["footprint"]["within_byte_cap"] is True
            assert len(p["dce"]["removed_ops"]) == exp_dce
            assert p["smem_coloring"]["total_smem_bytes"] <= 101376
            assert p["cmem_layout"]["total_cmem_bytes"] <= 65536
            assert p["gpu_schedule"]["zero_spill_verified"] is True
            assert p["cpu_schedule"]["zero_spill_verified"] is True
            assert "nf3_g16_u8" in p["quant_luts"] and len(p["quant_luts"]["nf3_g16_u8"]["values"]) == 8
            assert "nf3_g16" in p["quant_luts"] and len(p["quant_luts"]["nf3_g16"]["values"]) == 8
            assert "nf4_g32" in p["quant_luts"] and len(p["quant_luts"]["nf4_g32"]["values"]) == 16
            # Verify PTX + AVX2 required fields on every weight manifest entry
            for w in p["weight_manifest"]:
                assert "pad_cols" in w and "placement" in w and "pack_layout" in w
                assert w["placement"] in ("cmem", "l2_qpack", "l2_fp16", "l2_fp32")
            if preset == "s8_spinorflow_128k":
                qh = p["footprint"]["quant_histogram"]
                assert qh["NF3_G16_U8"] == 24
                assert qh["NF4_G32"] == 23
                assert qh["ROW_I8"] + qh["VEC_I8"] == 57
                assert qh["FP16"] == 50
                assert p["smem_coloring"]["total_smem_bytes"] == 99184
                assert p["pool_layout"]["total_state_ch"] == 260
                assert p["dce"]["removed_ops"] == ["aux_pde_head", "aux_ownership_121_head"]
                assert len(p["dce"]["removed_weights"]) == 9 and p["dce"]["saved_bytes"] == 25910
                wm = p["weight_manifest"]
                assert wm[143]["name"] == "s1_skip_u_gate" and wm[144]["name"] == "s1_skip_u_scale"
                assert wm[145]["name"] == "gf" and wm[151]["name"] == "p_U" and wm[151]["quant"] == "NF4_G32"
                ops_by_id = {op["id"]: op for op in p["graph_ir"]["ops"]}
                assert ops_by_id["s0_hex_stencil_r2_collinear"]["attrs"]["half_offsets"] == [[0, 2], [2, 0], [2, -2]]
                assert ops_by_id["s0_yukawa_attn_2d"]["attrs"]["Hp"] == 3
                assert ops_by_id["s0_yukawa_attn_2d"]["attrs"]["yukawa_axes_deg"] == [150.0, 60.0, 30.0]
                assert ops_by_id["exact_xaxb_cascade"]["attrs"]["stages"][1]["boundary_anchor_op_id"] == "s1_u_stem_direct_skip_anchor"
            if preset == "katahex_128k":
                ops_by_id = {op["id"]: op for op in p["graph_ir"]["ops"]}
                assert ops_by_id["stem_hex_conv7"]["attrs"]["offsets"] == [
                    [0, 0], [-1, 0], [-1, 1], [0, 1], [1, 0], [1, -1], [0, -1],
                ]
                assert ops_by_id["b0_bottleneck_in"]["attrs"]["pre_act"] == "silu"
                assert ops_by_id["b0_bottleneck_in"]["epilogue"]["act"] == ""
                assert ops_by_id["b1_hex_conv1"]["outputs"] == ["b1_m1", "b1_a1"]
                assert ops_by_id["b1_gpool_mod"]["inputs"] == ["b1_a1", "b1_m1"]
                assert ops_by_id["b1_gpool_mod"]["epilogue"]["residual_src"] == "b1_m1"
                w_q = {w["name"]: w["quant"] for w in p["weight_manifest"]}
                assert w_q["stem_b"] == "ROW_I8" and w_q["b1_g1"] == "ROW_I8" and w_q["b1_b_g2m"] == "ROW_I8"
                assert w_q["rd_w_pol"] == "FP16" and w_q["rd_b_val"] == "FP16"
            print(
                f"[PASS] {preset:24s}: params={exp_params} bytes={exp_bytes}/127390 "
                f"SMEM={p['smem_coloring']['total_smem_bytes']}B "
                f"cmem={p['cmem_layout']['total_cmem_bytes']}B dce={exp_dce}"
            )
            if preset == "s8_spinorflow_128k":
                s8_bin = os.path.join(tmp, "s8_syn_test.bin")
                s8_imp = os.path.join(tmp, "s8_imp_plan.json")
                _write_synthetic_s8_pdec1(s8_bin, p)
                assert os.path.getsize(s8_bin) == 128862
                subprocess.run(
                    [sys.executable, planner, "--pdec1", s8_bin, "--gpu-arch", "sm_89", "--out", s8_imp],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                pi = json.loads(open(s8_imp, "r", encoding="utf-8").read())
                assert pi["resource_verdict"]["passed"] is True
                assert pi["footprint"]["deployed_tensors"] == 154
                assert pi["footprint"]["deployed_params"] == 223333
                assert pi["footprint"]["deployed_payload_bytes"] == 126726
                assert pi["footprint"]["quant_histogram"] == p["footprint"]["quant_histogram"]
                assert pi["smem_coloring"]["total_smem_bytes"] == 99184
                print("[PASS] --pdec1 S8 binary import roundtrip: 128,862 B disk / 126,726 B payload exact!")

    print("[ALL SPINORFLOW v3 GENERAL FUSION PLANNER TESTS PASSED!]")


if __name__ == "__main__":
    main()
