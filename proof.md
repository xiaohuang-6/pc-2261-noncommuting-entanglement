# Proof and Verification Record for PC-2261

**Problem:** [PC-2261 · Late-time entanglement in matched local spin chains with commuting and noncommuting charges](https://openrsi.foundation/openrsi-physics/commons/p/PC-002261/)

We consider a chain of `N` two-qubit sites (`N` divisible by `4`), comparing:
- the **noncommuting** singlet sector $\mathcal{N}_0 = \{S_a^{\mathrm{tot}} = 0\}$ for $Q_\alpha^{\mathrm{tot}} = \sum_{j=1}^N \sigma_{j,a}^\alpha \otimes I_{j,b}$ ($\alpha \in \{x,y,z\}$), of dimension $D_{\mathcal{N}_0}(N) = C_{N/2} 2^N = \frac{1}{N/2+1}\binom{N}{N/2} 2^N$, and
- the **commuting** joint-zero sector $\mathcal{C}_0 = \{C_1^{\mathrm{tot}} = C_2^{\mathrm{tot}} = C_3^{\mathrm{tot}} = 0\}$ for $C_\alpha^{\mathrm{tot}} = \sum_{j=1}^N \sigma_{j,a}^\alpha \otimes \sigma_{j,b}^\alpha$, spanned by Bell-product strings with equal counts $n_1 = n_2 = n_3 = n_4 = N/4$, of dimension $D_{\mathcal{C}_0}(N) = N! / ((N/4)!)^4$.

---

## Theorem 1 — Exact sector Haar entropies and exact $O(1/N^2)$ state-counting asymptotics (`scripts/prove_theorem_1.py`, `data/results_t1.json`)

For any $N \equiv 0 \pmod 4$ and contiguous subsystem $A$ of size $N_A = f N$ ($N_B = N - N_A = (1-f)N$):

1. **Exact block-digamma Haar formulas.** By orthogonal direct-sum decomposition of $\mathcal{C}_0$ over subsystem-$A$ Bell-count vectors $\mathbf{a} = (A_1,A_2,A_3,A_4)$ (dimensions $d_A(\mathbf{a}) d_B(\mathbf{a})$) and Schur–Weyl decomposition of $\mathcal{N}_0$ over subsystem-$A$ spin $s_A$ (internal dimensions $d_A(s_A) = m_{N_A}(s_A) 2^{N_A}$, $d_B(s_A) = m_{N_B}(s_A) 2^{N_B}$, singlet multiplicity $r = 2s_A + 1$), the exact Haar-averaged von Neumann entropies follow from Bianchi–Donà / Bianchi–Donà–Muiño (`arXiv:2604.26141`):
   $$\langle S_A \rangle_{\mathcal{C}_0} = \sum_{\mathbf{a}} \frac{d_A d_B}{D_{\mathcal{C}_0}} \left[\psi(D_{\mathcal{C}_0}+1) - \psi(\max(d_A,d_B)+1) - \frac{\min(d_A,d_B)-1}{2\max(d_A,d_B)}\right],$$
   $$\langle S_A \rangle_{\mathcal{N}_0} = \sum_{s_A} \frac{d_A d_B}{D_{\mathcal{N}_0}} \left[\psi(D_{\mathcal{N}_0}+1) - \psi(\max(d_A,d_B)+1) - \frac{\min(d_A,d_B)-1}{2\max(d_A,d_B)} + \ln(2s_A+1)\right].$$
   Evaluated in 80-dps `python-flint` Arb balls (with `110`-dps `mpmath.digamma`), exact gaps $\Delta S_{\mathrm{Haar}} = \langle S_A \rangle_{\mathcal{N}_0} - \langle S_A \rangle_{\mathcal{C}_0}$ are strictly positive at every checked $(N, N_A)$ for $N \in \{4, 8, 12, 16, 20, 24, 32\}$:
   - $N=4, N_A=1$: `0.0137052050` nats (`1.028%` of mean; pure Page interference since $\Delta S_{\mathrm{cnt}} = 0$);
   - $N=4, N_A=2$: `0.1235098287` nats (`5.916%` of mean, `18.034%` of deficit $N_A \ln 4 - \text{mean}$);
   - $N=8, N_A=1,2,3,4$: `0.0001765339`, `0.0072524744`, `0.0345219145`, `0.0798607088` nats (`0.0127%`, `0.265%`, `0.863%`, `1.668%` of mean).
   Independent zero-dependency ISO C++17 digamma agrees to `8.88e-16` and direct complex Haar Monte Carlo at $N=4, N_A=2$ agrees to `0.00052` (C, `10^5` samples) and `0.00144` (NC, `2.5e4` samples).

2. **Exact $O(1/N^2)$ state-counting expansion (extending Majidy et al. `arXiv:2209.14303v2` Eqs. (9)–(11)).** Expanding $S(\langle\rho_A\rangle_S)$ with SymPy using exact power-sum Gaussian moments for $\mathcal{C}_0$ (normalization checks `[Z_0, Z_2, Z_4] = [1, 0, 0]`) and the symmetric shifted variable $u = s_A + 1/2$ for $\mathcal{N}_0$ (eliminating all odd $N^{-1/2}$ powers identically; normalization checks `[Z_2, Z_4] = [0, 0]`):
   $$S(\langle\rho_A\rangle_{\mathcal{C}_0}) = N_A \ln 4 + \frac{3}{2}[\ln(1-f)+f] + \frac{3f}{4N} - \frac{f^2}{2(1-f)N} + \frac{f(2-5f)}{2(1-f)^2 N^2} + O(N^{-3}),$$
   $$S(\langle\rho_A\rangle_{\mathcal{N}_0}) = N_A \ln 4 + \frac{3}{2}[\ln(1-f)+f] + \frac{3f}{4N} + \frac{f^2}{2(1-f)N} - \frac{f^2}{2(1-f)^2 N^2} + O(N^{-3}).$$
   Hence $c_2^{\mathrm{C}}(f)$ changes sign at $f = 2/5$, and the state-counting difference is:
   $$\Delta S_{\mathrm{cnt}}(N, f) = \frac{f^2}{(1-f)N} - \frac{f(1-2f)}{(1-f)^2 N^2} + O(N^{-3}).$$
   For every $0 < f < 1/2$, the $O(1/N^2)$ term is strictly negative (vanishing identically at $f = 1/2$), explaining why the leading $O(1/N)$ formula systematically overpredicts $\Delta S_{\mathrm{Haar}}$ at small $N$ and fixed $f = 1/4$:
   - $N=8, N_A=2$: `O(1/N)` error `-43.63%` vs `O(1/N)+O(1/N^2)` error `+4.25%` (`10x` improvement);
   - $N=24, N_A=6$: `-12.78%` vs `-0.25%` (`51x` improvement);
   - $N=32, N_A=8$: `-9.21%` vs `-0.11%` (`82x` improvement).
   Direct 80-dps Arb checks confirm $N^2(S_{\mathrm{cnt}}^{\mathrm{NC}} - L - c_1^{\mathrm{NC}}/N) \to -1/18 = -0.055556$ at $f=1/4$ (`-0.055202` at $N=800$) and $\to -1/2$ at $f=1/2$ (`-0.498205` at $N=800$).

---

## Theorem 2 — Matched minimal-symmetry nearest-neighbor Hamiltonians (`scripts/prove_theorem_2.py`, `data/results_t2.json`)

Both prior accepted submissions (`#7145`, `#12079`) carry large hidden one-cell symmetry algebras (`254^2+2 = 64,518` in `#7145`; `254` commuting cell occupations in `#12079`). We construct an explicit rational, uniform-bulk, time-independent, strictly nearest-neighbor (range `2` sites = `4` qubits) pair $(H_{\mathrm{NC}}, H_{\mathrm{C}})$:
- **NC chain:** $J_1 = 1.0$, $J_{2z} = 0.7$, $J_{2x} = 0.4$, $J_{bz} = 0.8$, $J_{bx} = 0.5$, $h_x = 0.6$, $h_z = 0.45$, boundary parity-breaking field $\delta_b (Z_{1,b} - Z_{N,b})$ with $\delta_b = 0.3$ (`11` two-site Pauli terms).
- **C chain:** unequal asymmetric Bell-basis hopping $T_0$ and zero-mean diagonal interaction $V_0$ (breaking $S_4$ permutation symmetry and spatial reflection in the bulk), plus boundary fields $f_1, f_N$ (`33` real two-site Pauli terms in the original computational basis, reconstruction error `4.52e-16`).

Both Hamiltonians are normalized identically in their respective sectors to $\mathrm{Tr}_S(H_S)/d_S = 0$ and $\mathrm{Tr}_S(H_S^2)/d_S = N$ (intensive variance $\sigma_E^2/N = 1$). Exact linear-system SVD on the **full** Hilbert space certifies:
- **Charge commutation:** $\max \|[H, Q_\alpha]\|_F = 0.0$ (NC), `7.36e-16` (C).
- **Range-1 conserved-charge algebra dimension:** **`4`** (`{I, Q1, Q2, Q3}` / `{I, C1, C2, C3}`) at both $N=4$ and $N=8$ (min nonzero singular values: `3.31, 1.22, 2.84, 0.623`) — reducing `#7145`'s `64,518` to the theoretical minimum `4`.
- **Range-2 bulk conserved-charge algebra dimension:** **`5`** (`{I, Q1, Q2, Q3, H_bulk}` / `{I, C1, C2, C3, H_bulk}`) on the full `3840 x 240` 3-site Pauli commutator system, with a **15-decade singular-value gap** (smallest nonzero SVs `3.674` NC / `1.315` C vs zero modes `<= 3.62e-15`).

---

## Theorem 3 — Exact diagonalization at `N = 4` and `N = 8` (`scripts/prove_theorem_3.py`, `data/results_t3.json`)

Using an exact Yamanouchi singlet basis (verified annihilated by all three total spins), exact Schur–Weyl $s_A$-block-diagonal RDM projection (verified to `<= 3.55e-15` vs dense `256 x 256` SVD at $N=8, N_A=4$), single-pass batched diagonal-ensemble accumulation, and long-time evolution over $T, 2T, 4T$ ($t \in [50, 850]$ at $N=8$, $[50, 1650]$ at $N=4$) starting from adjacent-dimer-singlet product states ($\mathcal{N}_0$) and Bell-product states ($\mathcal{C}_0$):

1. **Pure Wigner–Dyson GOE chaos (no hidden blocks, nondegenerate spectra):**
   - $N=8$ canonical OBC: $\langle r \rangle = (0.5379, 0.5369)$, $\min\Delta E = (2.72\times 10^{-5}, 4.65\times 10^{-5})$;
   - $N=8$ canonical PBC: $\langle r \rangle = (0.5276, 0.5507)$, $\min\Delta E = (1.20\times 10^{-5}, 1.31\times 10^{-4})$;
   - $N=8$ disordered ensemble ($M=5$, PCG64 seed `20262269`): $\langle r \rangle = (0.5335, 0.5287)$ (GOE = `0.5307`, Poisson = `0.3863`).

2. **$N = 8$ comparison of $\Delta \overline{S_A}^{4T}$, $\Delta S_{\mathrm{DE}}$, $\Delta S_{\mathrm{eig}}^{\mathrm{mid}}$, and $\Delta S_{\mathrm{Haar}}$ (nats):**
   - **Canonical OBC (`matched_kappa_hi`, $\kappa=(0.666, 0.663)$, $d_{\mathrm{eff}}=(990,460)$):**
     - $N_A=1$: Haar `+0.00018`, eig `+0.01977`, DE `+0.00218`, mean4T `+0.00281` (`minE0` with unmatched $\kappa=(0.666,0.505)$ flips to `-0.00032`!)
     - $N_A=2$: Haar `+0.00725`, eig `+0.06554`, DE `+0.00151`, mean4T `+0.00321` (`minE0` flips to `-0.00025`!)
     - $N_A=3$: Haar `+0.03452`, eig `+0.14106`, DE `-0.00255`, mean4T `+0.00568` (`minE0` `+0.00421`)
     - $N_A=4$: Haar `+0.07986`, eig `+0.21581`, DE `+0.02896`, mean4T `+0.03254` (`minE0` `+0.03330`)
   - **Canonical PBC (`matched_kappa_hi`, $\kappa=(0.757, 0.748)$, $d_{\mathrm{eff}}=(920,685)$):**
     - $N_A=1$: Haar `+0.00018`, eig `+0.00305`, DE `+0.00003`, mean4T `+0.00033`, $S_{\mathrm{DE}} - \overline{S}^{4T} = (+0.0004, +0.0007)$ vs exact Page interference `(+0.0004, +0.0006)`
     - $N_A=2$: Haar `+0.00725`, eig `+0.02147`, DE `+0.01577`, mean4T `+0.01626`, $S_{\mathrm{DE}} - \overline{S}^{4T} = (+0.0045, +0.0050)$ vs exact `(+0.0043, +0.0054)`
     - $N_A=3$: Haar `+0.03452`, eig `+0.05814`, DE `+0.03816`, mean4T `+0.04303`, $S_{\mathrm{DE}} - \overline{S}^{4T} = (+0.0447, +0.0495)$ vs exact `(+0.0445, +0.0497)`
     - $N_A=4$: Haar `+0.07986`, eig `+0.11133`, DE `+0.08618`, mean4T `+0.08492`, $S_{\mathrm{DE}} - \overline{S}^{4T} = (+0.5004, +0.4992)$ vs exact `(+0.4998, +0.4992)`
   - **Disordered ensemble ($M=5$, OBC):**
     - Mid-spectrum eigenstate gap is **`5/5` positive at every cut** yet systematically `2.2x–62x` above $\Delta S_{\mathrm{Haar}}$ (`+0.01092 +/- 0.0048`, `+0.04362 +/- 0.0192`, `+0.10786 +/- 0.0367`, `+0.17284 +/- 0.0667`), because commuting-charge eigenstates sit further below sector Haar (`dS_eig = -0.0497` vs `-0.0134` at $N_A=2$; `-0.1533` vs `-0.0800` at $N_A=3$; `-0.2944` vs `-0.2014` at $N_A=4$).
     - Matched-$\kappa$ diagonal-ensemble gap flips across zero at $N_A=2$ (`-0.00271 +/- 0.0064`, `2/5` positive) and $N_A=3$ (`-0.00342 +/- 0.0173`, `2/5` positive) and is `5/5` positive at $N_A=4$ (`+0.03277 +/- 0.0241` vs Haar `+0.07986`).

Independent ISO C++17 Jacobi ED at $N=4, N_A=2$ matches Python to `7.11e-15` (C) and `1.12e-13` (NC).

---

## Theorem 4 — Energy-variance shift, critical mismatch thresholds, and LPSW bounds (`scripts/prove_theorem_4.py`, `data/results_t4.json`)

In PC-2261's exact zero-charge sectors $\mathcal{N}_0$ and $\mathcal{C}_0$, all charge moments vanish identically, eliminating the full-space spin-variance deficit $\sigma_x^2+\sigma_y^2+\sigma_z^2 = L/2 < 3L/4$ identified in `arXiv:2604.05043`. However, energy conservation imposes the direct analogue via $\kappa = \sigma_{E,\psi_0}^2 / \sigma_{E,S}^2$:

1. For a Gaussian energy density of states with $E_0 = 0$ and $\mathrm{Var}(E_A) = f[1-f(1-\kappa)]\sigma_S^2$, exact SymPy integration of $-D_{\mathrm{KL}}(\mathcal{N}(0, v_1) \| \mathcal{N}(0, v_0))$ yields:
   $$\delta S_{\mathrm{DE}-\mathrm{Haar}}(f, \kappa) = \frac{1}{2}\big[\ln(1 - f(1-\kappa)) + f(1-\kappa)\big] \le 0,$$
   strictly negative for all $\kappa \neq 1$, with stationary maximum $\partial_\kappa \delta S|_{\kappa=1} = 0$, $\partial_\kappa^2 \delta S|_{\kappa=1} = -f^2/2$, and Taylor expansion $-\frac{f^2}{4}\delta^2 - \frac{f^3}{6}\delta^3 - \frac{f^4}{8}\delta^4 + \dots$ ($\delta = 1-\kappa$).
2. Equating $|\Delta S_E|$ to the leading Haar advantage $f^2/[(1-f)N]$ yields:
   - **Quadratic regime near $\kappa = 1$:** $f^2$ cancels identically, giving $|\delta_{\mathrm{C}}^2 - \delta_{\mathrm{NC}}^2|_{\mathrm{crit}} = \frac{4}{(1-f)N}$ (exact Arb solve at $N=8, f=1/4$: $\delta_{\mathrm{crit}} = 0.7619$; at $N=100, f=1/4$: `0.2265`).
   - **Linear subtypical regime ($\delta_0 = 1-\kappa_0 > 0$):** $|\kappa_{\mathrm{NC}}-\kappa_{\mathrm{C}}|_{\mathrm{crit}} = \frac{2(1-f\delta_0)}{(1-f)\delta_0 N}$ (`0.5833` at $N=8, f=1/4, \kappa_0=0.5$; `0.0467` at $N=100$).
3. Combined LPSW + Fannes–Audenaert bounds certify $0 \le S(\bar{\rho}_A) - \overline{S_A}^\infty \le \bar{T}\ln(d_A-1) + h_2(\bar{T})$ with $\bar{T} = \min(1, d_A/(2\sqrt{d_{\mathrm{eff}}}))$.

---

## Theorem 5 — Dynamic primary-source printed-PDF audit (`scripts/audit_literature.py`, `data/audit_report.json`)

Strictly separating `12` `checked_by_calculation` entries (**`5 FLAGGED`, `7 MATCH`**, zero hardcoded pass/fail booleans) from `8` `manual_reading_only` entries, verified against rendered PDF PNGs of `arXiv:2209.14303v2` (pp. 3, 4, 8, 10), `arXiv:2306.00054` (pp. 8, 9), and `arXiv:2604.05043v1` (p. 9):
- `AUD-04 [FLAGGED]`: `arXiv:2209.14303v2` p. 3 states the $N=4, N_A=2$ gap is `17.8% of the average of the two Page curves`; exact is **`5.916%`** (`18.034%` divides by the deficit $N_A\ln 4 - \text{mean}$).
- `AUD-05 [FLAGGED]`: `arXiv:2209.14303v2` p. 3 states `10.5%` at $N=8, N_A=4$; exact is **`1.668%`** (`10.559%` divides by $N_A\ln 4 - \text{mean}$).
- `AUD-06 [FLAGGED]`: `arXiv:2209.14303v2` Eq. (A18) p. 8 prints `+3 N_A / N` (factor-of-2 typo for `+3 N_A / (2N)`).
- `AUD-07 [FLAGGED]`: `arXiv:2209.14303v2` Eqs. (10)–(11) `O(1/N)` gap at $N=8, N_A=2$ (`0.010417`) deviates from exact Haar (`0.007252`) by `30.4%` (`-43.6%` relative to exact).
- `AUD-08 [FLAGGED]`: `arXiv:2209.14303v2` Eqs. (10)–(11) `O(1/N)` gap at $N=8, N_A=3$ (`0.028125`) deviates from exact Haar (`0.034522`) by `22.7%`. Note also Eq. (A35) p. 10 prints $\langle S_E\rangle_S$ on the LHS instead of $S(\langle\rho_A\rangle_{\mathcal{N}_0})$.
- Unflagged matches verify sector dimensions (`6160`), MC midpoints (`0.124` vs `0.12351`, `0.0797` vs `0.07986`), `#7145` commutant dimension (`64518`), `#12079` `F(1/2) = 1/4` (`log(2)/64`), `arXiv:2604.05043` ratio (`2/3`), and `#7145` reviewer note (`0.08` vs `0.08333`).

---

## Honest limitations & open part

This submission solves the exact finite-$N$ sector Haar asymptotics to $O(1/N^2)$, constructs genuinely chaotic minimal-symmetry matched local spin chains (eliminating the `64,518`-dim / `254`-dim extra symmetries of `#7145` and `#12079`), evaluates exact infinite-time mean entropies at $N = 4$ and $N = 8$, and quantifies the energy-variance-mismatch and finite-size eigenstate mechanisms controlling deviations from $\Delta S_{\mathrm{Haar}}$. The asymptotic $N \to \infty$ thermodynamic limit of $\Delta \overline{S_A}^\infty$ for generic minimal-symmetry chaotic local dynamics (beyond $N=8$; $N=12$ sectors have dimensions `540,672` and `369,600`) remains **open**.
