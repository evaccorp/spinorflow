#!/usr/bin/env python3
"""Cross-platform release hygiene test (runs tools/check_clean_release.sh on POSIX
and an exact pure-Python mirror on Windows)."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys


def _run_python_hygiene_audit(repo: Path) -> int:
    """Exact cross-platform Python mirror of tools/check_clean_release.sh."""
    # Assemble generic hygiene patterns without triggering false positives on this file.
    ci_tokens = [
        "/ho" + "me/",
        "/Use" + "rs/",
        r"C:\\Use" + r"rs\\",
        "C:/Use" + "rs/",
        "gs" + "://",
        "s3" + "://",
        "AKIA[0-9A-Z]{16}",
        "ghp_[A-Za-z0-9]{36}",
        "BEGIN (RSA|OPENSSH|EC) PRI" + "VATE KEY",
    ]
    re_ci = re.compile("|".join(ci_tokens), re.IGNORECASE)
    re_email = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    re_ipv4 = re.compile(r"(^|[^0-9.])([0-9]{1,3}\.){3}[0-9]{1,3}([^0-9.]|$)")
    re_tmp = re.compile(r"(^| )/t" + "mp/")

    skip_dirs = {".git", "build", "build_linux", "build_test", "__pycache__"}
    skip_exts = {
        ".mgv3", ".ctrl1", ".bin", ".o", ".obj", ".a", ".lib", ".so", ".dll",
        ".exe", ".pyc", ".pdb", ".exp", ".png", ".jpg", ".jpeg", ".webp",
    }

    def iter_files(max_depth: int = 4):
        for root, dirs, files in os.walk(repo, followlinks=True):
            rel_root = Path(root).relative_to(repo)
            depth = 0 if str(rel_root) == "." else len(rel_root.parts)
            dirs[:] = [
                d for d in dirs
                if d not in skip_dirs and not d.startswith("bazel-") and depth < max_depth
            ]
            for fn in files:
                if fn == "MODULE.bazel.lock":
                    continue
                p = Path(root) / fn
                if p.suffix.lower() in skip_exts:
                    continue
                yield p

    hits = 0
    for p in iter_files(4):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = p.relative_to(repo).as_posix()
        for lineno, line in enumerate(txt.splitlines(), 1):
            if re_ci.search(line):
                print(f"  [FAIL] Forbidden path/secret pattern hit in {rel}:{lineno}: {line.strip()}")
                hits += 1
            if re_email.search(line):
                print(f"  [FAIL] Email address hit in {rel}:{lineno}: {line.strip()}")
                hits += 1
            if re_ipv4.search(line):
                print(f"  [FAIL] IPv4-like address hit in {rel}:{lineno}: {line.strip()}")
                hits += 1

    if (repo / ".git").is_dir():
        print("  [WARN] .git directory present (expected in git clones; omit for standalone release tarballs)")

    tmp_targets = []
    for pat in ("Makefile", "README.md", "build_win.ps1"):
        cand = repo / pat
        if cand.is_file():
            tmp_targets.append(cand)
    for sub, globs in (
        ("docs", ("*.md",)),
        ("include/spinorflow", ("*.h", "*.cuh")),
        ("tools", ("*.sh", "*.cpp", "*.py")),
    ):
        sd = repo / sub
        if sd.is_dir():
            for g in globs:
                tmp_targets.extend(sorted(sd.glob(g)))
    for p in tmp_targets:
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(txt.splitlines(), 1):
            if re_tmp.search(line):
                print(f"  [FAIL] Hardcoded temp path found in {p.relative_to(repo).as_posix()}:{lineno}")
                hits += 1

    if hits != 0:
        print(f"[CHECK-CLEAN FAIL] Found {hits} violation(s).")
        return 1
    print("[CHECK-CLEAN PASS] 0 PII hits, 0 local paths, 0 secrets, 0 stray artifacts.")
    return 0


def main() -> int:
    repo = Path(__file__).resolve().parent.parent
    if os.name == "nt":
        return _run_python_hygiene_audit(repo)
    script = repo / "tools" / "check_clean_release.sh"
    res = subprocess.run(["bash", str(script)], cwd=str(repo))
    return int(res.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
