# Proof and Verification Record for PC-2261 (Revision 1)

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

2. **Exact $O(1/N^2)$ state-counting expansion (extending Majidy et al. `arXiv:2209.14303v2` Eqs. (9)–(11)).** Using exact power-sum Gaussian moments for $\mathcal{C}_0$ (normalization checks `[1, 0, 0]`) and the symmetric shifted variable $u = s_A + 1/2$ for $\mathcal{N}_0$ (eliminating all odd $N^{-1/2}$ powers identically; normalization checks `[0, 0]`):
   $$S(\langle\rho_A\rangle_{\mathcal{C}_0}) = N_A \ln 4 + \frac{3}{2}[\ln(1-f)+f] + \frac{3f}{4N} - \frac{f^2}{2(1-f)N} + \frac{f(2-5f)}{2(1-f)^2 N^2} + O(N^{-3}),$$
   $$S(\langle\rho_A\rangle_{\mathcal{N}_0}) = N_A \ln 4 + \frac{3}{2}[\ln(1-f)+f] + \frac{3f}{4N} + \frac{f^2}{2(1-f)N} - \frac{f^2}{2(1-f)^2 N^2} + O(N^{-3}).$$
   Hence $c_2^{\mathrm{C}}(f)$ changes sign at $f = 2/5$, and
   $$\Delta S_{\mathrm{cnt}}(N, f) = \frac{f^2}{(1-f)N} - \frac{f(1-2f)}{(1-f)^2 N^2} + O(N^{-3}).$$
   The $O(1/N^2)$ gap correction vanishes at $f = 1/2$ and is strictly negative for all $0 < f < 1/2$, reducing finite-$N$ relative error at $f = 1/4$ from `-43.63%` to `+4.25%` (`N=8`, `10x`), `-12.78%` to `-0.25%` (`N=24`, `51x`), and `-9.21%` to `-0.11%` (`N=32`, `82x`). Direct 80-dps Arb checks confirm convergence to `-1/18 = -0.055556` (`-0.055202` at `N=800`, `f=1/4`) and `-1/2` (`-0.498205` at `N=800`, `f=1/2`).

---

## Theorem 2 — Matched minimal-symmetry nearest-neighbor Hamiltonians (`scripts/prove_theorem_2.py`, `data/results_t2.json`)

Both prior accepted submissions (`#7145`, `#12079`) carry large hidden one-cell symmetry algebras (`254^2+2 = 64,518` in `#7145`; `254` commuting cell occupations in `#12079`). We construct an explicit rational, uniform-bulk, time-independent, strictly nearest-neighbor (range `2` sites = `4` qubits) pair $(H_{\mathrm{NC}}, H_{\mathrm{C}})$:
- **NC chain:** $J_1 = 1.0$, $J_{2z} = 0.7$, $J_{2x} = 0.4$, $J_{bz} = 0.8$, $J_{bx} = 0.5$, $h_x = 0.6$, $h_z = 0.45$, boundary parity-breaking field $\delta_b (Z_{1,b} - Z_{N,b})$ with $\delta_b = 0.3$ (`11` two-site Pauli terms).
- **C chain:** unequal asymmetric Bell-basis hopping $T_0$ and zero-mean diagonal interaction $V_0$ (breaking $S_4$ permutation symmetry and spatial reflection in the bulk), plus boundary fields $f_1, f_N$ (`33` real two-site Pauli terms in the original computational basis, reconstruction error `4.52e-16`).

Both Hamiltonians are normalized identically in their target sectors to $\mathrm{Tr}_S(H_S)/d_S = 0$ and $\mathrm{Tr}_S(H_S^2)/d_S = N$. Exact full-Hilbert-space SVD certifies:
- **Charge commutation:** $\max \|[H, Q_\alpha]\|_F = 0.0$ (NC), `7.36e-16` (C).
- **Range-1 conserved-charge algebra dimension:** **`4`** (`{I, Q1, Q2, Q3}` / `{I, C1, C2, C3}`) at both $N=4$ and $N=8$ (min nonzero singular values: `3.31, 1.22, 2.84, 0.623`) vs `64,518` in `#7145`.
- **Range-2 bulk conserved-charge algebra dimension:** **`5`** (`{I, Q1, Q2, Q3, H_bulk}` / `{I, C1, C2, C3, H_bulk}`) on the full `3840 x 240` 3-site Pauli commutator system (15-decade singular-value gap: nonzero SVs `>= 3.674` NC / `1.315` C vs zero modes `<= 3.62e-15`).

---

## Theorem 3 — Exact diagonalization with exact zero-energy-density singlet family and deterministic matched/tied sets (`scripts/prove_theorem_3.py`, `data/results_t3.json`)

### 3.1 Exact zero-energy-density noncommuting initial family (addressing review point 1)

As noted in review `#issuecomment-8213500660`, adjacent dimer singlets $|e_0\rangle^{\otimes (N/2)} \otimes |\mathbf{b}\rangle$ fail to stay mid-spectrum as $N$ grows: $\langle e_0 | \vec{\sigma}_1\cdot\vec{\sigma}_2 | e_0 \rangle = -3$ gives raw shifted energy at most $-0.45 N + 2.20$ for $Z$-basis $\mathbf{b}$ (`-1.4` at $N=8$, `-15.8` at $N=40$, `-42.8` at $N=100$; exact sector mean is $-3 J_1 = -3.0$ OBC and $-3 J_1 N/(N-1)$ PBC).

We replace dimer singlets with the **4-site triplet-pair singlet block family**:
$$|\Phi_{\mathrm{NC}}(N; \mathbf{b})\rangle = |e_1\rangle^{\otimes (N/4)} \otimes |\mathbf{b}\rangle \in \mathcal{N}_0, \qquad |e_1\rangle = \big(|T\rangle_{12} \otimes |T\rangle_{34}\big)\big|_{S=0}.$$
Exact properties for **all** $N \equiv 0 \pmod 4$:
- **Exact singlet sector & area-law entanglement:** $S_{\mathrm{tot}} = 0$ identically; intra-block cut entropies are $(\ln 2, \ln 3, \ln 2)$ and inter-block cuts are `0`, so $S_A(0) \le \ln 3 \approx 1.0986$ nats for every cut $N_A$, independent of $N$.
- **Exact zero Heisenberg energy density:** $\langle e_1 | (\vec{\sigma}_1\cdot\vec{\sigma}_2, \vec{\sigma}_2\cdot\vec{\sigma}_3, \vec{\sigma}_3\cdot\vec{\sigma}_4) | e_1 \rangle = (+1, -2, +1)$ (sum **`0`**) and inter-block bond **`0`**.
- **Exact zero shifted energy for all $N = 8, 12, 16, \dots$ (OBC):** Choosing $\mathbf{b} = \texttt{0110} + (\texttt{+0-1})^{N/4 - 1}$ gives block 1 energy $0.7(-1-2-1) + 0.8(-1+1-1) = -3.6$, inter-block bond $(4,5) = (0,+)$ energy `0`, blocks $2\dots N/4$ energy `0` on every term (adjacent $Z$/$X$ eigenstates; balanced $X, Z$), and boundary field $\delta_b(Z_1 - Z_N) = 0.3(1 - (-1)) = +0.6$, yielding raw $E_0 = -3.000$ = **exact raw sector mean** ($E_0^{\mathrm{shifted}} \equiv 0$ for all $N = 8, 12, 16, \dots$ OBC; numerically `-2.89e-15` at $N=8$). In PBC, the wrap bond $(N,1) = (1,0)$ adds $-0.8$, so $E_0^{\mathrm{shifted}} = -0.8 + 3/(N-1) = O(1)$, giving energy density $O(1/N) \to 0$ and $E_0/\sigma_E = O(N^{-1/2}) \to 0$. At $N=4$ (single block), $\mathbf{b} = \texttt{10+-}$ gives rescaled $E_0 = +0.1271$ (OBC) and $\mathbf{b} = \texttt{01+-}$ gives $-0.0372$ (PBC).

### 3.2 Deterministic matched-set selection & `1101`/`1131` tie audit (addressing review point 2)

Every state selection uses an explicit total-order tuple key: `(round(|E0|, 10), -round(kappa, 10), list_idx)` for $\mathcal{N}_0$, and `(round(|kappa - kappa_NC|, 10), round(|E0 - E0_NC|, 10), c_idx)` for $\mathcal{C}_0$. Rather than selecting a single tie-broken $\mathcal{C}_0$ representative, we select the **entire matched set** satisfying $|E_0^{\mathrm{C}} - E_0^{\mathrm{NC}}| \le 0.25$ and $|\kappa^{\mathrm{C}} - \kappa^{\mathrm{NC}}| \le 0.02$ (nearest-4 fallback only at $N=4$), reporting `n`, `mean`, `std`, `min`, `max`, and `n_positive` for both $S_{\mathrm{DE}}$ gaps (all matched states) and `4T` infinite-time mean gaps (top 8 deterministically ordered matched states).

We also explicitly audit the exact 8-state tie group in $\mathcal{C}_0$ at $N=8$ canonical OBC sharing $\kappa = 0.66273105760384$ to 14 digits (`771, 1101, 1131, 1149, 1633, 1639, 1642, 1645`; `5` in $|E_0| < 0.25\sqrt{8}$):

| `c_idx` | Bell string | `mid` | $E_0$ | $S_{\mathrm{DE}}$ ($N_A=2$) | $\overline{S}^{4T}$ ($N_A=2$) | $S_{\mathrm{DE}}$ ($N_A=3$) | $\overline{S}^{4T}$ ($N_A=3$) |
|---:|:---:|:---:|---:|---:|---:|---:|---:|
| `771` | `10313022` | Yes | `+0.241465` | `2.72034` | `2.71598` | `4.01585` | `3.96452` |
| `1101` | `13013022` | Yes | `+0.000000` | `2.72411` | `2.71760` | `4.02018` | `3.96564` |
| `1131` | `13031022` | Yes | `+0.241465` | `2.72932` | `2.72384` | `4.02601` | `3.97131` |
| `1149` | `13103022` | Yes | `+0.241465` | `2.72524` | `2.71798` | `4.02231` | `3.96567` |
| `1642` | `22031031` | Yes | `-0.482930` | `2.71955` | `2.71368` | `4.00576` | `3.95373` |
| `1633, 1639, 1645` | `22013031`, `22030131`, `22031301` | No | `-0.724395` | `2.71226–2.71614` | — | `3.99191–3.99676` | — |

This reproduces the exact `0.00624` nat ($N_A=2$) and `0.00567` nat ($N_A=3$) shift between `1101` and `1131` highlighted by the reviewer (confirming that single-representative comparisons must not be used to claim a sign).

### 3.3 Revised ED results (`N = 4` and `N = 8`, zero-energy-density `e_1` family + full matched sets)

- **Pure Wigner–Dyson GOE chaos:** $N=8$ canonical OBC $\langle r \rangle = (0.5379, 0.5369)$, canonical PBC `(0.5276, 0.5507)`, disordered ensemble $M=5$ `(0.5335, 0.5287)` (GOE `0.5307`, Poisson `0.3863`; all spectra nondegenerate).
- **`N = 8` canonical OBC** (`b='0110+0-1'`, $E_0 = -2.89\times 10^{-15}$, $\kappa = 0.7390$, $d_{\mathrm{eff}} = 1031.0$, `n_match = 25` $\mathcal{C}_0$ states):
  - $N_A=1$: Haar `+0.00018`, eig `+0.01977`, `DE` `+0.00313 +/- 0.0029` (`25/25 > 0`), `mean4T` `+0.00299 +/- 0.0026` (`8/8 > 0`).
  - $N_A=2$: Haar `+0.00725`, eig `+0.06554`, `DE` `+0.02300 +/- 0.0036` (`25/25 > 0`), `mean4T` `+0.02323 +/- 0.0018` (`8/8 > 0`).
  - $N_A=3$: Haar `+0.03452`, eig `+0.14106`, `DE` `+0.04680 +/- 0.0072` (`25/25 > 0`), `mean4T` `+0.04935 +/- 0.0030` (`8/8 > 0`).
  - $N_A=4$: Haar `+0.07986`, eig `+0.21581`, `DE` `+0.10221 +/- 0.0120` (`25/25 > 0`), `mean4T` `+0.09658 +/- 0.0050` (`8/8 > 0`).
- **`N = 8` canonical PBC** (`b='01011010'`, $E_0 = +0.0864$, $\kappa = 0.6123$, $d_{\mathrm{eff}} = 815.6$, `n_match = 81` $\mathcal{C}_0$ states):
  - $N_A=1$: Haar `+0.00018`, eig `+0.00305`, `DE` `+0.00014 +/- 0.0001` (`78/81 > 0`), `mean4T` `+0.00017 +/- 0.0001` (`8/8 > 0`; `fluct_deficit = (+0.0005, +0.0006)` vs exact Page `(+0.0004, +0.0006)`).
  - $N_A=2$: Haar `+0.00725`, eig `+0.02147`, `DE` `+0.01128 +/- 0.0022` (`81/81 > 0`), `mean4T` `+0.01201 +/- 0.0009` (`8/8 > 0`; `fluct = (+0.0043, +0.0054)` vs exact `(+0.0043, +0.0054)`).
  - $N_A=3$: Haar `+0.03452`, eig `+0.05814`, `DE` `+0.03101 +/- 0.0036` (`81/81 > 0`), `mean4T` `+0.03605 +/- 0.0010` (`8/8 > 0`; `fluct = (+0.0452, +0.0508)` vs exact `(+0.0445, +0.0497)`).
  - $N_A=4$: Haar `+0.07986`, eig `+0.11133`, `DE` `+0.07487 +/- 0.0043` (`81/81 > 0`), `mean4T` `+0.07276 +/- 0.0015` (`8/8 > 0`; `fluct = (+0.5005, +0.5005)` vs exact `(+0.4998, +0.4992)`).
- **`N = 8` disordered GOE ensemble ($M=5$, OBC):**
  - $N_A=1$: Haar `+0.00018`, eig `+0.01092 +/- 0.0048` (`5/5`), matched `DE` `+0.00094 +/- 0.0002` (`5/5`).
  - $N_A=2$: Haar `+0.00725`, eig `+0.04362 +/- 0.0192` (`5/5`), matched `DE` `+0.00772 +/- 0.0041` (`5/5`; `+6.5%` vs Haar).
  - $N_A=3$: Haar `+0.03452`, eig `+0.10786 +/- 0.0367` (`5/5`), matched `DE` `+0.02243 +/- 0.0088` (`5/5`).
  - $N_A=4$: Haar `+0.07986`, eig `+0.17284 +/- 0.0667` (`5/5`), matched `DE` `+0.06619 +/- 0.0130` (`5/5`).
- **`N = 4` finite-size note:** Small-size discrete fluctuations remain substantial (`OBC`: `NA=1` `DE` `-0.00430 +/- 0.0468`, `2/4 > 0`; `mean4T` `+0.01801 +/- 0.0414`, `2/4 > 0`; `NA=2` `mean4T` `+0.26873 +/- 0.0738`, `4/4 > 0`; `PBC`: `NA=1` `mean4T` `+0.01431 +/- 0.0099`, `4/4 > 0`; `M=12` ensemble `NA=1` `DE` `+0.06834 +/- 0.0498`, `10/12 > 0`).

Independent ISO C++17 Jacobi ED at $N=4, N_A=2$ (`|e_1> x |10+->` vs `c_idx=5` `0321`) matches Python to `2.66e-14` (C) and `8.17e-14` (NC).

---

## Theorem 4 — Energy-variance shift, critical mismatch thresholds, and exact piecewise Audenaert (2007) LPSW bounds (`scripts/prove_theorem_4.py`, `data/results_t4.json`)

In PC-2261's exact zero-charge sectors $\mathcal{N}_0$ and $\mathcal{C}_0$, all charge moments vanish identically, eliminating the full-space spin-variance deficit $\sigma_x^2+\sigma_y^2+\sigma_z^2 = L/2 < 3L/4$ identified in `arXiv:2604.05043`. However, energy conservation imposes the direct analogue via $\kappa = \sigma_{E,\psi_0}^2 / \sigma_{E,S}^2$:

1. Exact SymPy integration of $-D_{\mathrm{KL}}(\mathcal{N}(0, v_1) \| \mathcal{N}(0, v_0))$ yields
   $$\delta S_{\mathrm{DE}-\mathrm{Haar}}(f, \kappa) = \frac{1}{2}\big[\ln(1 - f(1-\kappa)) + f(1-\kappa)\big] \le 0,$$
   strictly negative for all $\kappa \neq 1$, with stationary maximum $\partial_\kappa \delta S|_1 = 0$, $\partial_\kappa^2 \delta S|_1 = -f^2/2$, and Taylor series $-\frac{f^2}{4}\delta^2 - \frac{f^3}{6}\delta^3 - \frac{f^4}{8}\delta^4$ ($\delta = 1-\kappa$).
2. Equating $|\Delta S_E|$ to $f^2/[(1-f)N]$ gives the $f$-leading-independent quadratic threshold $|\delta_{\mathrm{C}}^2 - \delta_{\mathrm{NC}}^2|_{\mathrm{crit}} = 4/[(1-f)N]$ (exact Arb solve `0.7619` at $N=8, f=1/4$; `0.2265` at $N=100$) and subtypical linear threshold $2(1-f\delta_0)/[(1-f)\delta_0 N]$ (`0.5833` at $N=8, f=1/4, \kappa_0=0.5$; `0.0467` at $N=100$).
3. **Exact piecewise LPSW + Fannes–Audenaert bound (addressing review point 3; Audenaert 2007):** With $\bar{T} = \min(1, d_A/(2\sqrt{d_{\mathrm{eff}}}))$, the entropy gap obeys $0 \le S(\bar{\rho}_A) - \overline{S_A}^\infty \le g_{d_A}(\bar{T})$ where
   $$g_{d_A}(T) = \begin{cases} T \ln(d_A - 1) + h_2(T), & 0 \le T \le 1 - 1/d_A, \\ \ln d_A, & 1 - 1/d_A < T \le 1. \end{cases}$$
   Because $T\ln(d_A-1)+h_2(T)$ attains its maximum $\ln d_A$ at $T = 1 - 1/d_A$ and decreases to $\ln(d_A-1)$ at $T=1$, values above $1-1/d_A$ must use $\ln d_A$ (never clamped at $T=1$). For `dA=256, d_eff=1500` (`T_raw = 3.305 > 255/256 = 0.996094`), `FA_regime = "trivial_log_dA"`, `FA_entropy_gap_bound = 5.545177` ($= \ln 256$), `nontrivial = False`.

---

## Theorem 5 — Dynamic primary-source printed-PDF audit (`scripts/audit_literature.py`, `data/audit_report.json`)

Strictly separating `12` `checked_by_calculation` entries (**`5 FLAGGED`, `7 MATCH`**, zero hardcoded booleans) from `8` `manual_reading_only` entries, visually verified against rendered PDF PNGs of `arXiv:2209.14303v2` (pp. 3, 4, 8, 10), `arXiv:2306.00054` (pp. 8, 9), and `arXiv:2604.05043v1` (p. 9):
- `AUD-04 [FLAGGED]`: `arXiv:2209.14303v2` p. 3 states `17.8% of the average of the two Page curves` (`N=4, N_A=2`) vs exact **`5.916%`** (`18.034%` divides by $N_A\ln 4 - \text{mean}$).
- `AUD-05 [FLAGGED]`: `arXiv:2209.14303v2` p. 3 states `10.5%` (`N=8, N_A=4`) vs exact **`1.668%`** (`10.559%` divides by the deficit).
- `AUD-06 [FLAGGED]`: `arXiv:2209.14303v2` Eq. (A18) p. 8 prints `+3 N_A / N` (typo for `+3 N_A / (2N)`).
- `AUD-07 [FLAGGED]`: `arXiv:2209.14303v2` Eqs. (10)–(11) `O(1/N)` gap at `N=8, N_A=2` (`0.010417`) deviates `30.4%` from exact Haar (`0.007252`; Eq. (A35) p. 10 also prints $\langle S_E\rangle_S$ on LHS).
- `AUD-08 [FLAGGED]`: `arXiv:2209.14303v2` Eqs. (10)–(11) `O(1/N)` gap at `N=8, N_A=3` (`0.028125`) deviates `22.7%` from exact Haar (`0.034522`).
- Unflagged matches (`AUD-01..03, 09..12`) confirm sector dimensions (`6160`), MC midpoints, `#7145` commutant (`64518`), `#12079` `F(1/2) = 1/4`, `arXiv:2604.05043` ratio (`2/3`), and `#7145` reviewer note (`0.08` vs `0.08333`).

---

## Honest limitations & open part

Exact diagonalization covers `N = 4` and `N = 8` (exact sector Haar to `N = 32`, state-counting to `N = 800`); the asymptotic $N \to \infty$ limit of $\Delta \overline{S_A}^\infty$ for generic minimal-symmetry chaotic local dynamics (`N=12` sector dimensions `540,672` and `369,600`) remains **open**.
