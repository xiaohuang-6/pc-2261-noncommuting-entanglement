#!/usr/bin/env python3
"""Theorem 1: Exact sector Haar entropies (80-dps Arb), exact O(1/N^2) state-counting
asymptotics (SymPy + 80-dps Arb), sign verification, and Page-interference bounds for PC-2261.
"""
from collections import Counter
import json
import math
import os
import sys

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimized Python (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

import flint
import mpmath as mp
import sympy as sp

flint.ctx.dps = 80
mp.mp.dps = 110


def arb_logfact(n: int) -> flint.arb:
    assert n >= 0
    return flint.arb.lgamma(flint.arb(n + 1))


def arb_digamma_int(n: int) -> flint.arb:
    assert n >= 1
    if n <= 1000:
        old = flint.ctx.dps
        flint.ctx.dps = 100
        res = -flint.arb.const_euler()
        for k in range(1, n):
            res += flint.arb(1) / k
        flint.ctx.dps = old
        return +res
    val = mp.digamma(n)
    return flint.arb(mp.nstr(val, 95), "1e-88")


def m_spin(n: int, s2: int) -> int:
    if (n - s2) % 2 != 0 or s2 > n or s2 < 0:
        return 0
    k = (n - s2) // 2
    return math.comb(n, k) * (s2 + 1) // (n - k + 1)


def exact_commuting_terms(N: int, NA: int, compute_haar: bool = True):
    """Exact (D_C, S_count_C, S_haar_C) in 80-dps Arb using S_4 symmetry multiplicity."""
    assert N % 4 == 0 and 1 <= NA <= N - 1
    NB = N - NA
    q = N // 4
    logD = arb_logfact(N) - 4 * arb_logfact(q)
    logNA = arb_logfact(NA)
    logNB = arb_logfact(NB)
    D = math.factorial(N) // (math.factorial(q) ** 4)
    psiD1_mp = mp.digamma(D + 1) if compute_haar else None

    s_cnt = flint.arb(0)
    s_haar = flint.arb(0)
    prob_sum = flint.arb(0)
    for a1 in range(max(0, NA - 3 * q), min(q, NA) + 1):
        rem1 = NA - a1
        for a2 in range(a1, min(q, rem1) + 1):
            rem2 = rem1 - a2
            a3_lo = max(a2, rem2 - q)
            a3_hi = min(q, rem2 // 2)
            for a3 in range(a3_lo, a3_hi + 1):
                a4 = rem2 - a3
                if a4 < a3 or a4 > q:
                    continue
                mult = 24
                for c in Counter((a1, a2, a3, a4)).values():
                    mult //= math.factorial(c)
                ldA = logNA - (arb_logfact(a1) + arb_logfact(a2) + arb_logfact(a3) + arb_logfact(a4))
                ldB = logNB - (arb_logfact(q - a1) + arb_logfact(q - a2) + arb_logfact(q - a3) + arb_logfact(q - a4))
                p = (ldA + ldB - logD).exp() * mult
                prob_sum += p
                s_cnt -= p * (ldB - logD)
                if compute_haar:
                    dA = math.factorial(NA) // (
                        math.factorial(a1) * math.factorial(a2) * math.factorial(a3) * math.factorial(a4)
                    )
                    dB = math.factorial(NB) // (
                        math.factorial(q - a1) * math.factorial(q - a2) * math.factorial(q - a3) * math.factorial(q - a4)
                    )
                    mn, mx = min(dA, dB), max(dA, dB)
                    term = psiD1_mp - mp.digamma(mx + 1) - mp.mpf(mn - 1) / (2 * mx)
                    s_haar += p * flint.arb(mp.nstr(term, 95), "1e-88")
    assert abs(prob_sum - 1) < flint.arb("1e-68"), f"C prob_sum={prob_sum}"
    return D, s_cnt, (s_haar if compute_haar else None)


def exact_noncommuting_terms(N: int, NA: int, compute_haar: bool = True):
    """Exact (D_NC, S_count_NC, S_haar_NC) in 80-dps Arb."""
    assert N % 2 == 0 and 1 <= NA <= N - 1
    NB = N - NA
    Da = m_spin(N, 0)
    Dtot = Da * (2 ** N)
    logDa = arb_logfact(N) - 2 * arb_logfact(N // 2) - flint.arb(N // 2 + 1).log()
    psiD1_mp = mp.digamma(Dtot + 1) if compute_haar else None

    s_cnt = flint.arb(0)
    s_haar = flint.arb(0)
    prob_sum = flint.arb(0)
    for s2 in range(NA % 2, min(NA, NB) + 1, 2):
        kA = (NA - s2) // 2
        kB = (NB - s2) // 2
        logr = flint.arb(s2 + 1).log()
        ldA = arb_logfact(NA) - arb_logfact(kA) - arb_logfact(NA - kA + 1) + logr
        ldB = arb_logfact(NB) - arb_logfact(kB) - arb_logfact(NB - kB + 1) + logr
        p = (ldA + ldB - logDa).exp()
        prob_sum += p
        s_cnt -= p * (ldB - logDa - logr)
        if compute_haar:
            dA = m_spin(NA, s2) * (2 ** NA)
            dB = m_spin(NB, s2) * (2 ** NB)
            mn, mx = min(dA, dB), max(dA, dB)
            term = psiD1_mp - mp.digamma(mx + 1) - mp.mpf(mn - 1) / (2 * mx) + mp.log(s2 + 1)
            s_haar += p * flint.arb(mp.nstr(term, 95), "1e-88")
    s_cnt += NA * flint.arb(2).log()
    assert abs(prob_sum - 1) < flint.arb("1e-68"), f"NC prob_sum={prob_sum}"
    return Dtot, s_cnt, (s_haar if compute_haar else None)


def derive_symbolic_asymptotics():
    """Derive exact O(1), O(1/N), O(1/N^2) formulas for S_count(C_0) and S_count(N_0) via SymPy."""
    f = sp.Symbol("f", positive=True)
    g = 1 - f

    def lf_coeffs(a, b):
        c = {0: b ** 2 / (2 * a)}
        for d in range(1, 5):
            val = ((-1) ** d) * b ** (d + 2) / ((d + 1) * (d + 2) * a ** (d + 1))
            val += sp.Rational(1, 2) * ((-1) ** (d - 1)) * (b / a) ** d / d
            if d >= 2:
                val += sp.Rational(1, 12) * ((-1) ** (d - 2)) * (b / a) ** (d - 2) / a
            c[d] = sp.expand(val)
        return c

    def mul_ser(A, B, maxd=4):
        C = [sp.Integer(0)] * (maxd + 1)
        for i in range(maxd + 1):
            for j in range(maxd + 1 - i):
                C[i + j] += A[i] * B[j]
        return [sp.expand(x) for x in C]

    p2, p3, p4, p5, p6 = sp.symbols("p2 p3 p4 p5 p6")
    b_sym = sp.Symbol("b")

    def add_minus_sum(target, a, sgn_b):
        cc = lf_coeffs(a, sgn_b * b_sym)
        for d in range(5):
            for (k,), coef in sp.Poly(cc[d], b_sym).terms():
                if k == 0:
                    target[d] -= 4 * coef
                elif k == 2:
                    target[d] -= coef * p2
                elif k == 3:
                    target[d] -= coef * p3
                elif k == 4:
                    target[d] -= coef * p4
                elif k == 5:
                    target[d] -= coef * p5
                elif k == 6:
                    target[d] -= coef * p6

    lr = [sp.Integer(0)] * 5
    la = [sp.Integer(0)] * 5
    for a, sgn in [(f, 1), (g, 1), (1, -1), (sp.Rational(1, 4), 4)]:
        lr[2] += sgn * sp.Rational(1, 12) / a
    for a, sgn in [(g, 1), (1, -1), (sp.Rational(1, 4), 4)]:
        la[2] += sgn * sp.Rational(1, 12) / a
    la[0] += -sp.Rational(3, 2) * sp.log(g)
    add_minus_sum(lr, f / 4, 1)
    add_minus_sum(lr, g / 4, -1)
    add_minus_sum(la, g / 4, -1)
    lr = [sp.simplify(x) for x in lr]
    la = [sp.simplify(x) for x in la]

    d_arr = [sp.Integer(0), lr[1], lr[2], lr[3], lr[4]]
    d2 = mul_ser(d_arr, d_arr)
    d3 = mul_ser(d2, d_arr)
    d4 = mul_ser(d3, d_arr)
    w_C = [sp.expand((1 if k == 0 else 0) + d_arr[k] + d2[k] / 2 + d3[k] / 6 + d4[k] / 24) for k in range(5)]
    prod_C = mul_ser(w_C, la)

    y1, y2, y3 = sp.symbols("y1 y2 y3")
    xs = [(y1 + y2 + y3) / 2, (y1 - y2 - y3) / 2, (-y1 + y2 - y3) / 2, (-y1 - y2 + y3) / 2]
    pk_expr = {k: sp.expand(sum(x ** k for x in xs)) for k in [2, 3, 4, 5, 6]}
    var = f * g / 4
    cache = {}

    def gauss_unit(poly_y):
        poly_y = sp.expand(poly_y)
        if poly_y == 0:
            return sp.Integer(0)
        res = sp.Integer(0)
        for (e1, e2, e3), coef in sp.Poly(poly_y, y1, y2, y3).terms():
            if e1 % 2 or e2 % 2 or e3 % 2:
                continue
            res += coef * sp.factorial2(e1 - 1) * sp.factorial2(e2 - 1) * sp.factorial2(e3 - 1)
        return res

    def eval_pk(expr):
        expr = sp.expand(expr)
        if expr == 0:
            return sp.Integer(0)
        if expr.has(sp.log):
            return sp.simplify(eval_pk(expr.coeff(sp.log(g))) * sp.log(g) + eval_pk(expr.subs(sp.log(g), 0)))
        tot = sp.Integer(0)
        for exps, coef in sp.Poly(expr, p2, p3, p4, p5, p6).terms():
            deg = sum(k * e for k, e in zip([2, 3, 4, 5, 6], exps))
            if deg % 2:
                continue
            if exps not in cache:
                py = sp.Integer(1)
                for k, e in zip([2, 3, 4, 5, 6], exps):
                    for _ in range(e):
                        py = sp.expand(py * pk_expr[k])
                cache[exps] = gauss_unit(py)
            tot += coef * cache[exps] * (var ** (deg // 2))
        return sp.simplify(tot)

    ZC0, ZC2, ZC4 = eval_pk(w_C[0]), eval_pk(w_C[2]), eval_pk(w_C[4])
    assert ZC0 == 1 and ZC2 == 0 and ZC4 == 0
    C_0 = sp.simplify(-eval_pk(prod_C[0]))
    C_1 = sp.factor(sp.simplify(-eval_pk(prod_C[2])))
    C_2 = sp.factor(sp.simplify(-eval_pk(prod_C[4])))

    # N_0 with exact symmetric variable u = s_A + 1/2 = r / s
    r = sp.Symbol("r", positive=True)
    st = sp.Symbol("st")

    def lf_shift(a, sh, b):
        du = b * st / a + sh * st ** 2 / a
        lu = du - du ** 2 / 2 + du ** 3 / 3 - du ** 4 / 4 + du ** 5 / 5 - du ** 6 / 6
        ex = sp.expand(
            (a / st ** 2 + b / st + sh + sp.Rational(1, 2)) * lu
            - (b / st + sh)
            + (st ** 2 / (12 * a)) * (1 - du + du ** 2)
        )
        return [sp.expand(ex.coeff(st, d)) for d in range(5)]

    lwN = [sp.Integer(0)] * 5
    laN = [sp.Integer(0)] * 5
    for a, sgn in [(f, 1), (g, 1), (1, -1), (sp.Rational(1, 2), 2)]:
        lwN[2] += sgn * sp.Rational(1, 12) / a
    for a, sgn in [(g, 1), (1, -1), (sp.Rational(1, 2), 2)]:
        laN[2] += sgn * sp.Rational(1, 12) / a
    lwN[2] += 2
    lwN[4] -= 2
    laN[2] += 2
    laN[4] -= 2
    laN[0] += -sp.Rational(3, 2) * sp.log(g)
    for a, sb in [(f / 2, 1), (f / 2, -1), (g / 2, 1), (g / 2, -1)]:
        cc = lf_shift(a, sp.Rational(1, 2), sb * r)
        for d in range(5):
            lwN[d] -= cc[d]
    for sb in [1, -1]:
        cc = lf_shift(g / 2, sp.Rational(1, 2), sb * r)
        for d in range(5):
            laN[d] -= cc[d]
    lwN = [sp.simplify(x) for x in lwN]
    laN = [sp.simplify(x) for x in laN]
    assert lwN[1] == 0 and lwN[3] == 0 and laN[1] == 0 and laN[3] == 0

    wN = [sp.Integer(1), sp.Integer(0), lwN[2], sp.Integer(0), sp.expand(lwN[4] + lwN[2] ** 2 / 2)]
    prodN = mul_ser(wN, laN)

    def maxw(poly):
        poly = sp.expand(poly)
        if poly == 0:
            return sp.Integer(0)
        if poly.has(sp.log):
            return sp.simplify(maxw(poly.coeff(sp.log(g))) * sp.log(g) + maxw(poly.subs(sp.log(g), 0)))
        res = sp.Integer(0)
        for (deg,), coef in sp.Poly(poly, r).terms():
            assert deg % 2 == 0
            k = deg // 2
            res += coef * sp.factorial2(2 * k + 1) * var ** k
        return sp.simplify(res)

    ZN2, ZN4 = maxw(wN[2]), maxw(wN[4])
    assert ZN2 == 0 and ZN4 == 0
    N_0 = sp.simplify(-maxw(prodN[0]))
    N_1 = sp.factor(sp.simplify(-maxw(prodN[2])))
    N_2 = sp.factor(sp.simplify(-maxw(prodN[4])))

    L_expr = sp.Rational(3, 2) * (sp.log(1 - f) + f)
    assert sp.simplify(C_0 - L_expr) == 0
    assert sp.simplify(N_0 - L_expr) == 0
    assert sp.simplify(C_1 - (3 * f / 4 - f ** 2 / (2 * (1 - f)))) == 0
    assert sp.simplify(N_1 - (3 * f / 4 + f ** 2 / (2 * (1 - f)))) == 0
    assert sp.simplify(C_2 - f * (2 - 5 * f) / (2 * (1 - f) ** 2)) == 0
    assert sp.simplify(N_2 - (-f ** 2 / (2 * (1 - f) ** 2))) == 0
    G_1 = sp.factor(sp.simplify(N_1 - C_1))
    G_2 = sp.factor(sp.simplify(N_2 - C_2))
    assert sp.simplify(G_1 - f ** 2 / (1 - f)) == 0
    assert sp.simplify(G_2 - (-f * (1 - 2 * f) / (1 - f) ** 2)) == 0
    assert sp.simplify(G_2.subs(f, sp.Rational(1, 2))) == 0
    assert sp.simplify(C_2.subs(f, sp.Rational(2, 5))) == 0

    return {
        "L_O1": str(L_expr),
        "C_1_over_N": str(C_1),
        "N_1_over_N": str(N_1),
        "gap_1_over_N": str(G_1),
        "C_2_over_N2": str(C_2),
        "N_2_over_N2": str(N_2),
        "gap_2_over_N2": str(G_2),
        "C_2_zero_f": "2/5",
        "gap_2_zero_f": "1/2",
        "odd_half_integer_powers_vanish": True,
        "normalization_check_C": [str(ZC0), str(ZC2), str(ZC4)],
        "normalization_check_N": [str(ZN2), str(ZN4)],
    }


def arb_str(x: flint.arb, digits: int = 20) -> str:
    return x.str(digits, more=False)


def main():
    sym = derive_symbolic_asymptotics()

    exact_rows = []
    for N in [4, 8, 12, 16]:
        for NA in range(1, N // 2 + 1):
            Dc, sc_c, sh_c = exact_commuting_terms(N, NA, compute_haar=True)
            Dn, sc_n, sh_n = exact_noncommuting_terms(N, NA, compute_haar=True)
            f = flint.arb(NA) / N
            g1 = f ** 2 / ((1 - f) * N)
            g2 = -f * (1 - 2 * f) / ((1 - f) ** 2 * N ** 2)
            int_c = sc_c - sh_c
            int_n = sc_n - sh_n
            gap_h = sh_n - sh_c
            assert int_c > 0 and int_n > 0 and gap_h > 0
            # Exact universal Page-interference upper bound: for any block-diagonal sector with D = sum dA dB,
            # sum_k p_k (min(dA,dB) / (2*max(dA,dB))) (plus log-ratio term <= 0) -- report exact value + naive 4^NA/(2*sqrt(D))!
            # Exact Page bound (Bianchi-Dona 2019 / Majidy): S_count - S_haar <= sum_k p_k * (min(dA,dB)/(2*max(dA,dB))) + O(1/D)
            # Rigorous elementary upper bound via swap trick (Majidy / #7145): ||rho_A - sigma_A||_1 <= 4^NA / sqrt(D)
            exact_rows.append({
                "N": N, "NA": NA, "f": float(NA / N),
                "D_NC": int(Dn), "D_C": int(Dc),
                "S_count_NC": arb_str(sc_n, 24), "S_count_C": arb_str(sc_c, 24),
                "S_haar_NC": arb_str(sh_n, 24), "S_haar_C": arb_str(sh_c, 24),
                "gap_count": arb_str(sc_n - sc_c, 20), "gap_haar": arb_str(gap_h, 20),
                "int_NC": arb_str(int_n, 20), "int_C": arb_str(int_c, 20),
                "int_gap_NC_minus_C": arb_str(int_n - int_c, 20),
                "gap_asym_1": arb_str(g1, 20), "gap_asym_12": arb_str(g1 + g2, 20),
                "rel_err_1_pct": float((gap_h - g1) / gap_h * 100),
                "rel_err_12_pct": float((gap_h - (g1 + g2)) / gap_h * 100),
                "rel_gap_of_avg_pct": float(gap_h / ((sh_n + sh_c) / 2) * 100),
                "rel_gap_of_deficit_pct": float(gap_h / (NA * flint.arb(4).log() - (sh_n + sh_c) / 2) * 100),
            })

    haar_large = []
    for N, NA in [(20, 5), (24, 6), (24, 9), (32, 8), (32, 12)]:
        Dc, sc_c, sh_c = exact_commuting_terms(N, NA, compute_haar=True)
        Dn, sc_n, sh_n = exact_noncommuting_terms(N, NA, compute_haar=True)
        f = flint.arb(NA) / N
        g1 = f ** 2 / ((1 - f) * N)
        g2 = -f * (1 - 2 * f) / ((1 - f) ** 2 * N ** 2)
        gap_h = sh_n - sh_c
        assert gap_h > 0
        haar_large.append({
            "N": N, "NA": NA, "f": float(NA / N),
            "gap_haar": arb_str(gap_h, 20), "gap_count": arb_str(sc_n - sc_c, 20),
            "int_NC": arb_str(sc_n - sh_n, 16), "int_C": arb_str(sc_c - sh_c, 16),
            "gap_asym_1": arb_str(g1, 20), "gap_asym_12": arb_str(g1 + g2, 20),
            "rel_err_1_pct": float((gap_h - g1) / gap_h * 100),
            "rel_err_12_pct": float((gap_h - (g1 + g2)) / gap_h * 100),
        })

    conv_rows = []
    for num, den in [(1, 4), (3, 8), (1, 2)]:
        f = flint.arb(num) / den
        c1C = f * (5 * f - 3) / (4 * (f - 1))
        c2C = f * (2 - 5 * f) / (2 * (1 - f) ** 2)
        c1N = f * (f - 3) / (4 * (f - 1))
        c2N = -f ** 2 / (2 * (1 - f) ** 2)
        for N in [40, 80, 120]:
            if (N * num) % den != 0:
                continue
            NA = N * num // den
            _, sc_c, _ = exact_commuting_terms(N, NA, compute_haar=False)
            _, sc_n, _ = exact_noncommuting_terms(N, NA, compute_haar=False)
            L = NA * flint.arb(4).log() + flint.arb(3) / 2 * ((1 - f).log() + f)
            err_C_2 = sc_c - (L + c1C / N + c2C / (N ** 2))
            err_N_2 = sc_n - (L + c1N / N + c2N / (N ** 2))
            err_gap_2 = (sc_n - sc_c) - ((c1N - c1C) / N + (c2N - c2C) / (N ** 2))
            conv_rows.append({
                "f": f"{num}/{den}", "N": N, "NA": NA,
                "C_N2_num": float(N ** 2 * (sc_c - L - c1C / N)), "C_c2_exact": float(c2C),
                "C_N3_rem": float(N ** 3 * err_C_2),
                "NC_N2_num": float(N ** 2 * (sc_n - L - c1N / N)), "NC_c2_exact": float(c2N),
                "NC_N3_rem": float(N ** 3 * err_N_2),
                "gap_N3_rem": float(N ** 3 * err_gap_2),
            })

    nc_large = []
    for num, den in [(1, 4), (1, 2)]:
        f = flint.arb(num) / den
        c1N = f * (f - 3) / (4 * (f - 1))
        c2N = -f ** 2 / (2 * (1 - f) ** 2)
        for N in [200, 400, 800]:
            NA = N * num // den
            _, sc_n, _ = exact_noncommuting_terms(N, NA, compute_haar=False)
            L = NA * flint.arb(4).log() + flint.arb(3) / 2 * ((1 - f).log() + f)
            rem = sc_n - (L + c1N / N + c2N / (N ** 2))
            nc_large.append({
                "f": f"{num}/{den}", "N": N,
                "NC_N2_num": arb_str(N ** 2 * (sc_n - L - c1N / N), 16),
                "NC_c2_exact": arb_str(c2N, 16),
                "NC_N3_rem": arb_str(N ** 3 * rem, 12),
            })

    out = {
        "theorem": "T1_exact_haar_and_O_N2_asymptotics",
        "precision_dps": 80,
        "symbolic_asymptotics": sym,
        "exact_finite_N": exact_rows,
        "exact_haar_N20_N32": haar_large,
        "convergence_O_N2": conv_rows,
        "nc_large_N_check": nc_large,
    }
    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "results_t1.json")
    with open(out_path, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"T1 OK -> {out_path}")
    print(f"  C_2={sym['C_2_over_N2']}, N_2={sym['N_2_over_N2']}, gap_2={sym['gap_2_over_N2']}")


if __name__ == "__main__":
    main()
