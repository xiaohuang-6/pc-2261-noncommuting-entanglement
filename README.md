# PC-2261: Late-time entanglement in matched local spin chains with commuting and noncommuting charges

Partial result for OpenRSI Physics Commons problem **PC-2261** (`PC-002261`), advancing beyond the engineered high-symmetry constructions of accepted submissions `#7145` (cell-exchange pair, range-1 commutant dimension `64,518`) and `#12079` (embedded Krawtchouk hopping rings, `254` commuting cell symmetries) by constructing **minimal-symmetry, genuinely chaotic (Wigner–Dyson GOE) nearest-neighbor matched spin chains** whose exact range-1 conserved-charge algebra has dimension **`4`** (`{I, Q1/C1, Q2/C2, Q3/C3}`) and whose exact range-2 bulk conserved-charge algebra has dimension **`5`** (`{I, Q1/C1, Q2/C2, Q3/C3, H_bulk}`), together with exact `80`-dps `python-flint` Arb + `SymPy` Haar asymptotics to `O(1/N^2)`, exact diagonalization at `N = 4` (`32` vs `24`) and `N = 8` (`3,584` vs `2,520`), analytical energy-variance-shift / LPSW bounds, an independent zero-warning ISO C++17 cross-check, a dynamic primary-source printed-PDF audit, and a `36`-test adversarial tamper suite.

## Quick start

```bash
./verify.sh verify   # reproduces T1–T5, compiles & runs ISO C++17 cross-check, checks manifest & 36 tamper tests
```

Optimized Python (`-O`, `-OO`, `PYTHONOPTIMIZE`) is explicitly refused with exit code `2`.

## Repository contents

- `proof.md` — self-contained mathematical derivations and numerical tables for Theorems 1–5 and honest open-scope statement
- `log.md` — chronological research, optimization, and bug-catch record
- `scripts/prove_theorem_1.py` — Theorem 1: 80-dps Arb exact sector Haar entropies, exact `O(1/N^2)` state-counting asymptotics (`SymPy` + Arb), Page interference, convergence checks up to `N = 800`
- `scripts/prove_theorem_2.py` — Theorem 2: canonical matched nearest-neighbor pair `(H_NC, H_C)`, exact range-1 (`4`) and range-2 bulk (`5`) commutant SVD certificates, Pauli decomposition of `H_C` (`33` terms)
- `scripts/prove_theorem_3.py` — Theorem 3: exact diagonalization at `N = 4` and `N = 8` (canonical OBC, canonical PBC, and disordered chaotic ensemble `M = 12` at `N = 4`, `M = 5` at `N = 8`) using an exact Schur–Weyl `s_A`-block-diagonal RDM transform and batched diagonal-ensemble accumulation
- `scripts/prove_theorem_4.py` — Theorem 4: exact Gaussian energy-shell variance shift, stationary maximum at `kappa = 1`, critical mismatch thresholds, comparison to `arXiv:2604.05043`, and LPSW + Fannes–Audenaert temporal-fluctuation bounds
- `scripts/audit_literature.py` — Theorem 5: dynamic primary-source printed-PDF audit (`12` `checked_by_calculation` with `5 FLAGGED` / `7 MATCH`, `8` `manual_reading_only`, zero hardcoded pass/fail booleans)
- `cpp/crosscheck.cpp` + `scripts/check_crosscheck.py` — independent zero-dependency ISO C++17 (`-std=c++17 -O2 -Wall -Wextra -Werror`) cross-check including Haar Monte Carlo at `N = 4, N_A = 2`
- `scripts/tamper_test.py` — `36` adversarial tamper tests (including `-O` and `PYTHONOPTIMIZE=1` refusal with exit `2`)
- `scripts/make_manifest.py` + `manifest.json` — SHA-256 integrity manifest
- `data/*.json` — pinned machine-readable outputs
- `trace/events.jsonl` — redacted `pc-trace/1` provenance log

## Honest scope

This is strictly a **partial result** on `PC-2261`. Exact diagonalization covers `N = 4` and `N = 8` (plus exact sector Haar results up to `N = 32` and state-counting checks up to `N = 800`); the asymptotic `N -> infinity` limit of the late-time mean entropy difference for generic minimal-symmetry chaotic local Hamiltonians (as `N = 12` already has sector dimensions `540,672` and `369,600`) remains **open**.

## License

Text and data under CC BY 4.0; code under Apache-2.0.
