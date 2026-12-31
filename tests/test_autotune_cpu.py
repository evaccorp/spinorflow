#!/usr/bin/env python3
"""End-to-end CPU-only Bazel test of `spinor_autotune.py` Mode 2 JSON CLI."""

import json
import os
import subprocess
import sys
import tempfile


def main() -> None:
    repo = os.getcwd()
    mk_ckpt = os.path.join(repo, "tools", "make_synthetic_mgv3.py")
    autotune = os.path.join(repo, "tools", "spinor_autotune.py")
    inc_dir = os.path.join(repo, "include", "spinorflow")

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = os.path.join(tmp, "synth_go9.mgv3")
        subprocess.run(
            [sys.executable, mk_ckpt, "--preset", "go9_pass", "--out", ckpt],
            check=True,
        )
        cand = json.dumps({"precision": "vnni_w8a24_fp16ode", "threads": 2, "batch": 4})
        proc = subprocess.run(
            [
                sys.executable,
                autotune,
                "--mode",
                "eval-candidate",
                "--cpu-only",
                "--ckpt",
                ckpt,
                "--candidate",
                cand,
                "--include-dir",
                inc_dir,
                "--work-dir",
                os.path.join(tmp, "work"),
                "--n-verify",
                "8",
                "--cpu-bench-sec",
                "0.05",
                "--json",
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        data = json.loads(proc.stdout)
        assert data.get("passed") is True, f"Autotune candidate failed: {data}"
        assert data.get("mode") == "eval-candidate"
        assert data.get("backend") == "cpu"
        res = data.get("result", {})
        parity = res.get("parity", {})
        assert parity.get("top1_pct", 0.0) >= 98.0, f"Low top1_pct: {parity}"
        assert parity.get("val_mae", 1.0) < 1e-3, f"High val_mae: {parity}"
        print(
            f"[PASS] spinor_autotune --cpu-only --mode eval-candidate --json: "
            f"passed={data['passed']} top1={parity.get('top1_pct')}% val_mae={parity.get('val_mae'):.2e}"
        )


if __name__ == "__main__":
    main()
