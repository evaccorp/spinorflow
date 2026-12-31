#!/usr/bin/env python3
"""End-to-end CPU-only test of SpinorFlow v2 6-step Agentic Optimizer CLI:
   inspect -> plan -> propose -> verify -> bench -> commit
   across v2 `.ctrl1` (`type 15` W-Cycle L2, `1 MB L=4` multi-scale),
   hand-edited `.cuh` static audit, and v1 `.mgv3` (when available).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile


def run_json(cmd: list[str]) -> dict:
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return json.loads(proc.stdout)


def main() -> None:
    repo = os.getcwd()
    mk_ctrl = os.path.join(repo, "tools", "make_synthetic_ctrl1.py")
    autotune = os.path.join(repo, "tools", "spinor_autotune.py")
    inc_dir = os.path.join(repo, "include")

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_w2 = os.path.join(tmp, "go9_wcycle_l2.ctrl1")
        ckpt_1m = os.path.join(tmp, "multiscale_1mb_l4.ctrl1")
        subprocess.run([sys.executable, mk_ctrl, "--preset", "go9_wcycle_l2", "--out", ckpt_w2], check=True)
        subprocess.run([sys.executable, mk_ctrl, "--preset", "multiscale_1mb_l4", "--out", ckpt_1m], check=True)

        # 1. INSPECT
        ins = run_json([sys.executable, autotune, "--mode", "inspect", "--ckpt", ckpt_w2, "--json"])
        assert ins["mode"] == "inspect"
        assert ins["model"]["format"] == "ctrl1"
        assert ins["model"]["ctrl_type"] == 15
        assert ins["model"]["arch_name"] == "poincare_wcycle_l2"
        assert ins["model"]["shape"]["dw5_st_k"] == 9
        assert ins["model"]["shape"]["M"] == 9

        # 2. PLAN (Regime A for 32K W-Cycle L2, Regime B for 1MB L=4)
        pl_w2 = run_json([sys.executable, autotune, "--mode", "plan", "--ckpt", ckpt_w2, "--gpu-arch", "sm_89", "--json"])
        assert pl_w2["plan"]["gpu_regime"] == "RegimeA_SingleCtaPersistentSmem"
        assert pl_w2["plan"]["cpu_regime"] == "Regime1_L1L2EmbeddedCodegen"
        assert pl_w2["plan"]["has_compiled_sm89_kernel"] is True

        pl_1m = run_json([sys.executable, autotune, "--mode", "plan", "--ckpt", ckpt_1m, "--gpu-arch", "sm_89", "--json"])
        assert pl_1m["plan"]["gpu_regime"] == "RegimeB_MultiCtaTiledFlash"
        assert pl_1m["plan"]["cpu_regime"] == "Regime2_L2CacheBlockedRuntime"
        assert pl_1m["model"]["shape"]["L"] == 4

        # 3. PROPOSE
        prop = run_json([sys.executable, autotune, "--mode", "propose", "--ckpt", ckpt_w2, "--cpu-only", "--json"])
        assert len(prop["candidates"]) >= 2
        cand_tiled = next(c for c in prop["candidates"] if c.get("engine") == "CpuTiledEngine")

        # 4. VERIFY (CPU-only parity on type 15 W-Cycle L2)
        ver_path = os.path.join(tmp, "verify_w2.json")
        ver = run_json([
            sys.executable, autotune, "--mode", "verify", "--cpu-only",
            "--ckpt", ckpt_w2, "--candidate", json.dumps(cand_tiled),
            "--include-dir", inc_dir, "--work-dir", os.path.join(tmp, "work_v"),
            "--n-verify", "4", "--batches", "1,4", "--out", ver_path, "--json",
        ])
        assert ver["passed"] is True, f"verify failed: {ver}"
        assert ver["result"]["parity"]["val_mae"] < 1e-4
        assert ver["result"]["parity"]["top1_pct"] == 100.0

        # 5. BENCH (CPU microbenchmark on type 15)
        bn = run_json([
            sys.executable, autotune, "--mode", "bench", "--cpu-only",
            "--ckpt", ckpt_w2, "--candidate", json.dumps(cand_tiled),
            "--include-dir", inc_dir, "--work-dir", os.path.join(tmp, "work_b"),
            "--n-verify", "4", "--batches", "1,4", "--bench-iters", "3", "--json",
        ])
        assert bn["passed"] is True
        assert "1" in bn["result"]["bench"] and "4" in bn["result"]["bench"]
        assert bn["result"]["bench"]["1"]["samples_per_sec"] > 0.0

        # 6. Static audit of a hand-edited `.cuh` kernel (0 GPU calls!)
        ptx_hdr = os.path.join(repo, "include", "spinorflow", "mobius_fused_ptx.cuh")
        if os.path.isfile(ptx_hdr):
            aud = run_json([
                sys.executable, autotune, "--mode", "verify", "--cpu-only",
                "--ckpt", ckpt_w2, "--candidate", ptx_hdr, "--json",
            ])
            assert aud["passed"] is True, f"static audit failed: {aud}"
            assert aud["static_audit"]["has_cuda_arch_guard"] is True
            assert aud["static_audit"]["has_portable_fallback"] is True

        # 7. COMMIT verified schedule lock
        lock_path = os.path.join(tmp, "schedule_lock.json")
        com = run_json([
            sys.executable, autotune, "--mode", "commit",
            "--ckpt", ckpt_w2, "--verify-report", ver_path,
            "--out", lock_path, "--json",
        ])
        assert com["committed"] is True
        assert os.path.isfile(lock_path)
        loaded_lock = json.loads(open(lock_path, "r", encoding="utf-8").read())
        assert loaded_lock["ckpt_basename"] == "go9_wcycle_l2.ctrl1"
        assert loaded_lock["verified_parity"]["top1_pct"] == 100.0

        # 8. Also inspect + plan v1 `.mgv3` if generator is present
        mk_v1 = os.path.join(repo, "tools", "make_synthetic_mgv3.py")
        if os.path.isfile(mk_v1):
            ckpt_v1 = os.path.join(tmp, "go9_v1.mgv3")
            subprocess.run([sys.executable, mk_v1, "--preset", "go9_pass", "--out", ckpt_v1], check=True)
            pl_v1 = run_json([sys.executable, autotune, "--mode", "plan", "--ckpt", ckpt_v1, "--json"])
            assert pl_v1["model"]["format"] == "mgv3"
            assert pl_v1["plan"]["gpu_regime"] == "RegimeA_SingleCtaPersistentSmem"

        print(
            f"[PASS] SpinorFlow v2 Agentic 6-Step CLI: inspect -> plan -> propose -> "
            f"verify (val_mae={ver['result']['parity']['val_mae']:.2e}, top1=100%) -> "
            f"bench (B1={bn['result']['bench']['1']['us_per_batch']:.1f}us) -> commit OK!"
        )


if __name__ == "__main__":
    main()
