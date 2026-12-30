#!/usr/bin/env bash
set -euo pipefail

# Refuse optimized Python explicitly (literal exit 2)
if [[ -n "${PYTHONOPTIMIZE:-}" ]]; then
  echo "ERROR: PYTHONOPTIMIZE is forbidden." >&2
  exit 2
fi
for arg in "$@"; do
  if [[ "$arg" == "-O" || "$arg" == "-OO" ]]; then
    echo "ERROR: -O/-OO is forbidden." >&2
    exit 2
  fi
done

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export BLIS_NUM_THREADS="${BLIS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
export FLINT_NUM_THREADS="${FLINT_NUM_THREADS:-1}"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

MODE="${1:-verify}"
TMP_BIN="$(mktemp /tmp/pc2261_cc_XXXXXX)"
trap 'rm -f "$TMP_BIN"' EXIT

if [[ "$MODE" == "regen" ]]; then
  python3 -B scripts/prove_theorem_1.py
  python3 -B scripts/prove_theorem_2.py
  python3 -B scripts/prove_theorem_3.py
  python3 -B scripts/prove_theorem_4.py
  python3 -B scripts/audit_literature.py
  g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck.cpp -o "$TMP_BIN" -lm
  python3 -B scripts/check_crosscheck.py "$TMP_BIN"
  python3 -B scripts/make_manifest.py write
else
  # Full reproduction check against committed data/*.json (double-run determinism!)
  python3 -B scripts/prove_theorem_1.py
  python3 -B scripts/prove_theorem_2.py
  python3 -B scripts/prove_theorem_3.py
  python3 -B scripts/prove_theorem_4.py
  python3 -B scripts/audit_literature.py
  g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck.cpp -o "$TMP_BIN" -lm
  python3 -B scripts/check_crosscheck.py "$TMP_BIN"
  python3 -B scripts/make_manifest.py verify
fi

python3 -B scripts/tamper_test.py

PYC_COUNT="$(find "$REPO_DIR" -name '*.pyc' -o -name '*.pyo' | wc -l)"
echo "PYC_COUNT=$PYC_COUNT"
test "$PYC_COUNT" -eq 0

# Scan for accidental leaks (local scratch paths, emails, tokens, private dirs)
LEAK_HITS="$(grep -rnE '/pscratch/|/global/homes/|ghp_|github_pat_|sk-[A-Za-z0-9]{20,}|answer_keys|private_cache' \
  "$REPO_DIR" --exclude-dir=.git --exclude=verify.sh | wc -l || true)"
echo "LEAK_HITS=$LEAK_HITS"
test "$LEAK_HITS" -eq 0

echo "VERIFY_ALL_PASS"
