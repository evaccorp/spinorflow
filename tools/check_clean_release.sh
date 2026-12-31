#!/usr/bin/env bash
# Publication-grade zero-PII, relocatability, and repository hygiene gate.
# Scans all text files, sources, docs, build scripts, and manifests.
# Exits non-zero on any violation.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Assemble generic hygiene patterns without triggering false positives on this file.
P_HOME="/ho""me/"
P_MAC="/Use""rs/"
P_WIN="C:\\\\Use""rs\\\\|C:/Use""rs/"
P_CLOUD="gs""://|s3""://"
P_KEY="AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{36}|BEGIN (RSA|OPENSSH|EC) PRI""VATE KEY"
P_EMAIL="[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}"
P_TMP="/t""mp/"

PATTERN="${P_HOME}|${P_MAC}|${P_WIN}|${P_CLOUD}|${P_KEY}"

hits=0

echo "=== [1/4] Scanning all text files, sources, docs, and manifests for PII/paths/secrets ==="
while IFS= read -r -d '' f; do
    if grep -niE "$PATTERN" "$f"; then
        echo "  [FAIL] Forbidden path/secret pattern hit in: $f"
        hits=$((hits + 1))
    fi
    if grep -nE "$P_EMAIL" "$f"; then
        echo "  [FAIL] Email address hit in: $f"
        hits=$((hits + 1))
    fi
done < <(find -L . -maxdepth 4 -type f \
    ! -path './.git/*' \
    ! -path './bazel-*' \
    ! -path './build/*' \
    ! -path './build_linux/*' \
    ! -path './build_test/*' \
    ! -name 'MODULE.bazel.lock' \
    ! -name '*.mgv3' \
    ! -name '*.ctrl1' \
    ! -name '*.bin' \
    ! -name '*.o' \
    ! -name '*.obj' \
    ! -name '*.a' \
    ! -name '*.lib' \
    ! -name '*.so' \
    ! -name '*.dll' \
    ! -name '*.exe' \
    ! -name '*.pyc' \
    ! -name '*.png' \
    ! -name '*.jpg' \
    ! -name '*.jpeg' \
    ! -name '*.webp' \
    -print0)

echo "=== [2/4] Checking for hardcoded IPv4 addresses ==="
while IFS= read -r -d '' f; do
    if grep -nE '(^|[^0-9.])([0-9]{1,3}\.){3}[0-9]{1,3}([^0-9.]|$)' "$f"; then
        echo "  [FAIL] IPv4-like address hit in: $f"
        hits=$((hits + 1))
    fi
done < <(find . -maxdepth 4 -type f \
    ! -path './.git/*' \
    ! -path './bazel-*' \
    ! -path './build/*' \
    ! -path './build_linux/*' \
    ! -path './build_test/*' \
    ! -name 'MODULE.bazel.lock' \
    ! -name '*.mgv3' \
    ! -name '*.ctrl1' \
    ! -name '*.bin' \
    ! -name '*.o' \
    ! -name '*.obj' \
    ! -name '*.exe' \
    ! -name '*.png' \
    ! -name '*.jpg' \
    ! -name '*.jpeg' \
    ! -name '*.webp' \
    -print0)

echo "=== [3/4] Checking for stray VCS or bytecode files ==="
if [ -d .git ]; then
    echo "  [WARN] .git directory present (expected in git clones; omit for standalone release tarballs)"
fi
if find . -maxdepth 4 -name '*.pyc' ! -path './bazel-*' | grep -q .; then
    echo "  [FAIL] Stray .pyc bytecode files found (embed local paths)"
    hits=$((hits + 1))
fi

echo "=== [4/4] Checking for hardcoded temp paths ==="
if grep -nE "(^| )${P_TMP}" Makefile README.md build_win.ps1 docs/*.md include/spinorflow/*.h include/spinorflow/*.cuh tools/*.sh tools/*.cpp tools/*.py 2>/dev/null; then
    echo "  [FAIL] Hardcoded temp path found"
    hits=$((hits + 1))
fi

if [ "$hits" -ne 0 ]; then
    echo "[CHECK-CLEAN FAIL] Found $hits violation(s)."
    exit 1
fi

echo "[CHECK-CLEAN PASS] 0 PII hits, 0 local paths, 0 secrets, 0 stray artifacts."
