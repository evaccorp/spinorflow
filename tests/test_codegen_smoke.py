#!/usr/bin/env python3
"""Smoke test verifying BOTH AVX2/VNNI and sm_89 PTX codegens (+ all 4 post-compile fusions) on synthetic .mgv3 models."""

import json
import os
import subprocess
import sys
import tempfile


def run_cmd(cmd: list[str]) -> str:
    res = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return res.stdout + res.stderr


def main() -> None:
    tools_dir = os.path.join(os.getcwd(), "tools")
    mk_ckpt = os.path.join(tools_dir, "make_synthetic_mgv3.py")
    avx2_gen = os.path.join(tools_dir, "spinor_codegen_avx2.py")
    ptx_gen = os.path.join(tools_dir, "spinor_codegen_ptx.py")

    for p in (mk_ckpt, avx2_gen, ptx_gen):
        assert os.path.isfile(p), f"Missing tool: {p}"

    with tempfile.TemporaryDirectory() as tmp:
        for preset in ("hex9_f0", "go9_pass", "chess_bil"):
            ckpt = os.path.join(tmp, f"{preset}.mgv3")
            out_avx2 = os.path.join(tmp, f"{preset}_avx2.h")
            out_ptx = os.path.join(tmp, f"{preset}_ptx.cuh")

            run_cmd([sys.executable, mk_ckpt, "--preset", preset, "--out", ckpt])
            assert os.path.getsize(ckpt) > 256, f"Synthetic ckpt too small: {preset}"

            log_a = run_cmd([sys.executable, avx2_gen, "--ckpt", ckpt, "--name", preset, "--out", out_avx2])
            assert os.path.getsize(out_avx2) > 4096, f"AVX2 header too small: {preset}"
            with open(out_avx2, "r", encoding="utf-8") as f:
                txt_a = f.read()
            assert f"namespace avx2_{preset}" in txt_a
            assert "kINT8_FP16ODE" in txt_a

            log_p = run_cmd([sys.executable, ptx_gen, "--ckpt", ckpt, "--name", preset, "--out", out_ptx])
            assert os.path.getsize(out_ptx) > 4096, f"PTX header too small: {preset}"
            with open(out_ptx, "r", encoding="utf-8") as f:
                txt_p = f.read()
            assert f"namespace {preset}" in txt_p
            assert "mma.sync.aligned.m16n8k16" in txt_p
            assert "LaunchKernelFP16" in txt_p and "LaunchKernelINT8" in txt_p

            out_fp8 = os.path.join(tmp, f"{preset}_fp8.cuh")
            run_cmd([sys.executable, ptx_gen, "--ckpt", ckpt, "--name", preset, "--precision", "fp8_e4m3", "--out", out_fp8])
            with open(out_fp8, "r", encoding="utf-8") as f:
                txt_f8 = f.read()
            assert "cvt.rn.f16x2.e4m3x2" in txt_f8 and "LaunchKernelFP8" in txt_f8

            # Verify all 4 post-compile fusions:
            #   #1 Native sm_89 QMMA FP8 TC (m16n8k32), #2 Split-CTA (2),
            #   #3 Fused Epilogue (Q precompute + double-buffered hact),
            #   #4 Factorized FP16 Chess Readout (enabled on bilinear policy models).
            out_f4 = os.path.join(tmp, f"{preset}_f4.cuh")
            meta_f4 = os.path.join(tmp, f"{preset}_f4.json")
            is_chess = (preset == "chess_bil")
            run_cmd([
                sys.executable, ptx_gen,
                "--ckpt", ckpt,
                "--name", f"{preset}_f4",
                "--precision", "fp8_tc",
                "--split-cta", "2",
                "--fuse-epilogue", "1",
                "--chess-factorized", "1" if is_chess else "0",
                "--meta-json", meta_f4,
                "--out", out_f4,
            ])
            with open(out_f4, "r", encoding="utf-8") as f:
                txt_f4 = f.read()
            with open(meta_f4, "r", encoding="utf-8") as f:
                meta = json.load(f)
            assert "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32" in txt_f4
            assert "cvt.rn.satfinite.e4m3x2.f32" in txt_f4
            assert "LaunchKernelFP8TC" in txt_f4 and "UploadFP8TC" in txt_f4
            assert "k_spinor_fwd_FP8TC_split2" in txt_f4
            assert "kSplitCta" in txt_f4 and "= 2;" in txt_f4
            assert "kFuseEpilogue" in txt_f4
            assert meta["fusions"]["split_cta"] == 2
            assert meta["fusions"]["fuse_epilogue"] is True
            assert meta["fusions"]["chess_factorized"] is is_chess
            if is_chess:
                assert "kChessFactorized   = true;" in txt_f4
            else:
                assert "kChessFactorized   = false;" in txt_f4

            print(
                f"[PASS] {preset}: avx2={os.path.getsize(out_avx2)}B "
                f"ptx={os.path.getsize(out_ptx)}B fp8={os.path.getsize(out_fp8)}B "
                f"fp8tc_f4={os.path.getsize(out_f4)}B"
            )
            _ = (log_a, log_p)

    print("[ALL SPINORFLOW CODEGEN SMOKE TESTS PASSED!]")


if __name__ == "__main__":
    main()
