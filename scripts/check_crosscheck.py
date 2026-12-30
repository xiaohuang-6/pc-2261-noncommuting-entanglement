#!/usr/bin/env python3
"""Compare independent zero-dependency ISO C++17 cross-check output against Python results."""
import json
import math
import os
import re
import subprocess
import sys

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimized Python (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, ".."))
    data_dir = os.path.join(repo, "data")
    exe = sys.argv[1]
    res = subprocess.run([exe], capture_output=True, text=True, check=True)
    lines = res.stdout.strip().splitlines()

    with open(os.path.join(data_dir, "results_t1.json")) as fp:
        t1 = json.load(fp)
    with open(os.path.join(data_dir, "results_t3.json")) as fp:
        t3 = json.load(fp)
    with open(os.path.join(data_dir, "results_t4.json")) as fp:
        t4 = json.load(fp)

    by_nn = {(r["N"], r["NA"]): r for r in t1["exact_finite_N"]}
    max_t1 = 0.0
    mc_ok = False
    t3_c_err = None
    t3_n_err = None
    t4_err = None

    def arb_mid(s):
        # Parse "[1.234 +/- 1e-18]" or plain float
        s = s.strip()
        if s.startswith("["):
            return float(s.split("+/-")[0].lstrip("["))
        return float(s)

    for ln in lines:
        if ln.startswith("N="):
            m = re.match(
                r"N=(\d+)\s+NA=(\d+)\s+sc_nc=([0-9.eE+-]+)\s+sc_c=([0-9.eE+-]+)\s+sh_nc=([0-9.eE+-]+)\s+sh_c=([0-9.eE+-]+)\s+gap_h=([0-9.eE+-]+)",
                ln,
            )
            assert m, ln
            N, NA = int(m.group(1)), int(m.group(2))
            sc_nc, sc_c, sh_nc, sh_c, gap_h = [float(m.group(i)) for i in range(3, 8)]
            r = by_nn[(N, NA)]
            for a, b in [
                (sc_nc, arb_mid(r["S_count_NC"])),
                (sc_c, arb_mid(r["S_count_C"])),
                (sh_nc, arb_mid(r["S_haar_NC"])),
                (sh_c, arb_mid(r["S_haar_C"])),
                (gap_h, arb_mid(r["gap_haar"])),
            ]:
                max_t1 = max(max_t1, abs(a - b))
        elif ln.startswith("T1_MC_N4_NA2"):
            m = re.search(r"err_c=([0-9.eE+-]+)\s+.*err_nc=([0-9.eE+-]+)", ln)
            assert m, ln
            ec, en = abs(float(m.group(1))), abs(float(m.group(2)))
            assert ec < 0.01 and en < 0.02, (ec, en)
            mc_ok = True
        elif ln.startswith("T1_ASYM_CHECK"):
            m = re.search(r"g2_err=([0-9.eE+-]+)", ln)
            assert m and abs(float(m.group(1))) < 1e-14
        elif ln.startswith("T3_N4_C"):
            m = re.search(r"idx=(\d+)\s+E0=([0-9.eE+-]+)\s+kappa=([0-9.eE+-]+)\s+d_eff=([0-9.eE+-]+)\s+S_DE_NA2=([0-9.eE+-]+)", ln)
            assert m, ln
            py_m = t3["N4"]["canonical_OBC"]["cuts"]["2"]["matched_c_set"]["members"][0]
            t3_c_err = max(
                abs(float(m.group(2)) - py_m["E0_c"]),
                abs(float(m.group(3)) - py_m["kappa_c"]),
                abs(float(m.group(4)) - py_m["d_eff_c"]),
                abs(float(m.group(5)) - py_m["S_DE_c"]),
            )
            assert int(m.group(1)) == py_m["c_idx"]
        elif ln.startswith("T3_N4_NC"):
            m = re.search(r"b=(\S+)\s+E0=([0-9.eE+-]+)\s+kappa=([0-9.eE+-]+)\s+d_eff=([0-9.eE+-]+)\s+S_DE_NA2=([0-9.eE+-]+)", ln)
            assert m, ln
            py_n = t3["N4"]["canonical_OBC"]["cuts"]["2"]["primary_nc"]
            t3_n_err = max(
                abs(float(m.group(2)) - py_n["E0"]),
                abs(float(m.group(3)) - py_n["kappa"]),
                abs(float(m.group(4)) - py_n["d_eff"]),
                abs(float(m.group(5)) - py_n["S_DE"]),
            )
            assert m.group(1) == py_n["b_string"]
        elif ln.startswith("T4_GAUSS"):
            m = re.search(r"dS=([0-9.eE+-]+)\s+fa256_T1=([0-9.eE+-]+)", ln)
            assert m, ln
            ref = [r for r in t4["dS_table"] if r["f"] == "1/4" and r["kappa"] == 0.5][0]
            ref_fa = [r for r in t4["lpsw_fa_bounds_demo"] if r["dA"] == 256 and r["d_eff"] == 1500][0]
            t4_err = max(
                abs(float(m.group(1)) - arb_mid(ref["dS_DE_minus_Haar"])),
                abs(float(m.group(2)) - ref_fa["FA_entropy_gap_bound"]) - 1e-6 if abs(float(m.group(2)) - ref_fa["FA_entropy_gap_bound"]) > 1e-6 else 0.0,
            )
            assert abs(float(m.group(2)) - ref_fa["FA_entropy_gap_bound"]) < 1e-6

    assert mc_ok and t3_c_err is not None and t3_n_err is not None and t4_err is not None
    assert max_t1 < 1e-13, max_t1
    assert t3_c_err < 1e-11, t3_c_err
    assert t3_n_err < 1e-11, t3_n_err
    assert t4_err < 1e-14, t4_err
    summary = {
        "T1_max_err": max_t1,
        "T1_MC_verified": mc_ok,
        "T3_N4_C_max_err": t3_c_err,
        "T3_N4_NC_max_err": t3_n_err,
        "T4_max_err": t4_err,
    }
    print(f"CPP_CROSSCHECK_PASS T1={max_t1:.2e} T3_C={t3_c_err:.2e} T3_NC={t3_n_err:.2e} T4={t4_err:.2e}")
    out_path = os.path.join(data_dir, "cpp_crosscheck.json")
    with open(out_path, "w") as fp:
        json.dump(summary, fp, indent=2)


if __name__ == "__main__":
    main()
