#!/usr/bin/env python3
"""Adversarial tamper suite (>= 32 tests) verifying math invariants, data integrity,
manifest SHA-256 verification, -O/PYTHONOPTIMIZE refusal, and zero hardcoded audit booleans.
"""
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimized Python (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)


def arb_mid(s):
    s = str(s).strip()
    if s.startswith("["):
        return float(s.split("+/-")[0].lstrip("["))
    return float(s)


def validate_all(repo_dir):
    """Strict validator that must PASS on authentic repo and FAIL on every tampered copy."""
    data = {}
    for name in ["results_t1.json", "results_t2.json", "results_t3.json", "results_t4.json", "audit_report.json", "cpp_crosscheck.json"]:
        p = os.path.join(repo_dir, "data", name)
        if not os.path.exists(p):
            raise ValueError(f"Missing {name}")
        with open(p) as fp:
            data[name] = json.load(fp)

    t1 = data["results_t1.json"]
    t2 = data["results_t2.json"]
    t3 = data["results_t3.json"]
    t4 = data["results_t4.json"]
    au = data["audit_report.json"]
    cc = data["cpp_crosscheck.json"]

    # T1 checks
    sym = t1["symbolic_asymptotics"]
    if sym["gap_1_over_N"] != "f**2/(1 - f)" and sym["gap_1_over_N"] != "-f**2/(f - 1)":
        raise ValueError("Bad gap_1_over_N")
    if sym["gap_2_over_N2"] not in ("f*(2*f - 1)/(f - 1)**2", "-f*(1 - 2*f)/(1 - f)**2", "f*(2*f - 1)/(1 - f)**2"):
        raise ValueError("Bad gap_2_over_N2")
    if sym["normalization_check_C"] != ["1", "0", "0"]:
        raise ValueError("Bad C normalization")
    if sym["normalization_check_N"] != ["0", "0"]:
        raise ValueError("Bad N normalization")
    if sym["C_2_zero_f"] != "2/5" or sym["gap_2_zero_f"] != "1/2":
        raise ValueError("Bad zero locations")
    if len(t1["exact_finite_N"]) != 20:
        raise ValueError(f"Unexpected exact_finite_N len {len(t1['exact_finite_N'])}")
    for row in t1["exact_finite_N"]:
        scn, scc = arb_mid(row["S_count_NC"]), arb_mid(row["S_count_C"])
        shn, shc = arb_mid(row["S_haar_NC"]), arb_mid(row["S_haar_C"])
        gh = arb_mid(row["gap_haar"])
        in_n, in_c = arb_mid(row["int_NC"]), arb_mid(row["int_C"])
        if gh <= 0 or abs((shn - shc) - gh) > 1e-10:
            raise ValueError("Bad gap_haar sign or consistency")
        if in_n <= 0 or in_c <= 0 or abs((scn - shn) - in_n) > 1e-10 or abs((scc - shc) - in_c) > 1e-10:
            raise ValueError("Bad Page interference positivity/consistency")
        if row["D_NC"] <= row["D_C"]:
            raise ValueError("D_NC must exceed D_C")
        f = row["NA"] / row["N"]
        g1 = f * f / ((1 - f) * row["N"])
        if abs(arb_mid(row["gap_asym_1"]) - g1) > 1e-10:
            raise ValueError("Bad gap_asym_1")
        g2 = -f * (1 - 2 * f) / ((1 - f) ** 2 * row["N"] ** 2)
        if abs(arb_mid(row["gap_asym_12"]) - (g1 + g2)) > 1e-10:
            raise ValueError("Bad gap_asym_12")
    if len(t1["nc_large_N_check"]) != 6:
        raise ValueError("Missing nc_large_N_check")

    # T2 checks
    if t2["charge_comm_err_NC"] > 1e-12 or t2["charge_comm_err_C"] > 1e-12:
        raise ValueError("Charge commutation broken")
    r1 = t2["range1_commutant_dim"]
    if any(r1[k] != 4 for k in ("N4_NC", "N4_C", "N8_NC", "N8_C")):
        raise ValueError("Range-1 commutant dim != 4")
    r2 = t2["range2_bulk_commutant_dim"]
    if r2["NC"] != 5 or r2["C"] != 5:
        raise ValueError("Range-2 bulk commutant dim != 5")
    if t2["H_C_pauli_recon_err"] > 1e-12:
        raise ValueError("H_C Pauli reconstruction error")
    if t2["comparison_with_prior_accepted"]["issue_7145_range1_commutant_dim"] != 64518:
        raise ValueError("Bad #7145 dim")

    # T3 v2 checks (zero-energy-density e1 family + deterministic matched set + 1101/1131 tie report)
    e1_rows = t3.get("analytic_e1_vs_dimer_scaling", [])
    if len(e1_rows) < 6:
        raise ValueError("Missing analytic_e1_vs_dimer_scaling")
    for er in e1_rows:
        if er["N"] >= 8 and abs(er["e1_shifted_OBC"]) > 1e-9:
            raise ValueError(f"e1 shifted OBC energy nonzero at N={er['N']}: {er['e1_shifted_OBC']}")
        if er["N"] >= 8 and er["dimer_max_Z_shifted_OBC"] > -1.0:
            raise ValueError("Expected negative linear dimer scaling")
    for nk, exp_dnc, exp_dc in [("N4", 32, 24), ("N8", 3584, 2520)]:
        sec = t3[nk]["canonical_OBC"]
        if sec["d_nc"] != exp_dnc or sec["d_c"] != exp_dc:
            raise ValueError(f"Bad sector dim in {nk}")
        if sec["min_gap_nc"] <= 0 or sec["min_gap_c"] <= 0:
            raise ValueError(f"Degenerate spectrum in {nk}")
        if not (0.35 < sec["r_nc"] < 0.70 and 0.35 < sec["r_c"] < 0.70):
            raise ValueError(f"Bad gap ratio in {nk}")
        for na_s, cd in sec["cuts"].items():
            if cd["gap_haar"] <= 0:
                raise ValueError("Negative Haar gap in T3")
            pn = cd["primary_nc"]
            mc = cd["matched_c_set"]
            if pn["d_eff"] < 1.0 or pn["S_DE"] < 0:
                raise ValueError("Invalid primary NC metrics")
            if mc["n_matched_DE"] < 1 or len(mc["members"]) < 1:
                raise ValueError("Empty matched C set")
            for mem in mc["members"]:
                if abs((pn["S_DE"] - mem["S_DE_c"]) - mem["gap_DE"]) > 1e-10:
                    raise ValueError("DE gap mismatch in matched_c_set")
                if mem["d_eff_c"] < 1.0 or mem["S_DE_c"] < 0:
                    raise ValueError("Invalid matched C member")
            if nk == "N8":
                tg = cd.get("tie_group_1101_1131")
                if not tg or tg["n_total_tied"] != 8 or tg["n_mid_spectrum"] != 5:
                    raise ValueError("Incomplete 1101/1131 tie group")
                t_ids = {m["c_idx"] for m in tg["members"]}
                if 1101 not in t_ids or 1131 not in t_ids:
                    raise ValueError("Missing 1101 or 1131 in tie group")
            if pn["time_avg"] is not None:
                if pn["time_avg"]["4T"] - pn["S_DE"] > 0.05:
                    raise ValueError("Concavity severely violated")
    if t3["N8"]["ensemble_r_nc_mean"] < 0.48 or t3["N8"]["ensemble_r_c_mean"] < 0.48:
        raise ValueError("N=8 ensemble not chaotic")

    # T4 checks
    if t4["symbolic"]["dS_dkappa_at_1"] != "0":
        raise ValueError("dS/dkappa at 1 must be 0")
    if t4["symbolic"]["d2S_dkappa2_at_1"] not in ("-f**2/2",):
        raise ValueError("Bad d2S/dkappa2 at 1")
    for row in t4["dS_table"]:
        val = arb_mid(row["dS_DE_minus_Haar"])
        if row["kappa"] == 1.0 and abs(val) > 1e-14:
            raise ValueError("dS at kappa=1 must be 0")
        if row["kappa"] != 1.0 and val >= 0:
            raise ValueError("dS at kappa!=1 must be < 0")
    for row in t4["critical_thresholds"]:
        if arb_mid(row["delta_crit_quad_exact"]) <= 0 or arb_mid(row["dkappa_crit_lin_k0_0p5"]) <= 0:
            raise ValueError("Bad critical threshold")
    # Exact piecewise Audenaert (2007) bound check (T <= 1 - 1/dA vs log(dA))
    for row in t4["lpsw_fa_bounds_demo"]:
        dA = row["dA"]
        cutoff = 1.0 - 1.0 / dA
        if row["T_bar_LPSW"] > cutoff:
            if row["FA_regime"] != "trivial_log_dA" or abs(row["FA_entropy_gap_bound"] - math.log(dA)) > 1e-5 or row["nontrivial"]:
                raise ValueError(f"Bad Audenaert trivial branch for dA={dA}")
        else:
            T = row["T_bar_LPSW"]
            h2 = -(T * math.log(T) + (1 - T) * math.log(1 - T)) if T > 0 else 0.0
            exp = T * math.log(dA - 1) + h2
            if row["FA_regime"] != "audenaert" or abs(row["FA_entropy_gap_bound"] - exp) > 1e-5:
                raise ValueError(f"Bad Audenaert branch for dA={dA}")

    # T5 audit checks (strict dynamic recomputation!)
    if au["n_checked_by_calculation"] != len(au["checked_by_calculation"]):
        raise ValueError("Audit calc count mismatch")
    if au["n_manual_reading_only"] != len(au["manual_reading_only"]):
        raise ValueError("Audit manual count mismatch")
    nf = sum(1 for c in au["checked_by_calculation"] if c["status"] == "FLAGGED")
    nm = sum(1 for c in au["checked_by_calculation"] if c["status"] == "MATCH")
    if nf != au["n_flagged"] or nm != au["n_match"] or nf == 0:
        raise ValueError("Audit flagged/match mismatch or zero flags")
    for c in au["checked_by_calculation"]:
        for forbidden in ("verified", "confirmed"):
            if forbidden in c:
                raise ValueError(f"Hardcoded boolean key {forbidden}")
        if c["status"] not in ("FLAGGED", "MATCH"):
            raise ValueError("Bad audit status")
        # Recompute status dynamically!
        diff = abs(c["computed"] - c["reported"])
        rel_pct = (100.0 * diff / abs(c["reported"])) if c["reported"] != 0 else 100.0 * diff
        exp_flag = (rel_pct > c["tol_rel_pct"]) and (diff > (0.001 if c["id"] in ("AUD-02", "AUD-03") else 0.0))
        if (c["status"] == "FLAGGED") != exp_flag:
            raise ValueError(f"Audit status mismatch on {c['id']}")

    # C++ cross-check error ceilings
    if cc["T1_max_err"] >= 1e-13 or cc["T3_N4_C_max_err"] >= 1e-11 or cc["T3_N4_NC_max_err"] >= 1e-11 or cc["T4_max_err"] >= 1e-14:
        raise ValueError("C++ cross-check tolerance exceeded")
    if not cc["T1_MC_verified"]:
        raise ValueError("C++ Haar MC unverified")

    # Manifest SHA-256 verification
    man_path = os.path.join(repo_dir, "manifest.json")
    if not os.path.exists(man_path):
        raise ValueError("Missing manifest.json")
    with open(man_path) as fp:
        man = json.load(fp)
    for rel, expected_sha in man["files"].items():
        fp_full = os.path.join(repo_dir, rel)
        if not os.path.exists(fp_full):
            raise ValueError(f"Manifest file missing: {rel}")
        h = hashlib.sha256()
        with open(fp_full, "rb") as f:
            h.update(f.read())
        if h.hexdigest() != expected_sha:
            raise ValueError(f"SHA mismatch on {rel}")


def copy_repo(src, dst):
    import shutil
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git", "__pycache__"))


def mutate_json(repo, fname, fn):
    p = os.path.join(repo, "data", fname)
    with open(p) as fp:
        obj = json.load(fp)
    fn(obj)
    with open(p, "w") as fp:
        json.dump(obj, fp, indent=2)
    # Re-pin manifest so validator catches the semantic/math bug, NOT just SHA-256!
    man_p = os.path.join(repo, "manifest.json")
    with open(man_p) as fp:
        man = json.load(fp)
    h = hashlib.sha256()
    with open(p, "rb") as fp:
        h.update(fp.read())
    man["files"][f"data/{fname}"] = h.hexdigest()
    with open(man_p, "w") as fp:
        json.dump(man, fp, indent=2)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, ".."))

    # Authentic repo must pass!
    validate_all(repo)

    tests = [
        ("T01_bad_gap1_formula", lambda d: mutate_json(d, "results_t1.json", lambda o: o["symbolic_asymptotics"].__setitem__("gap_1_over_N", "f/(1-f)"))),
        ("T02_bad_gap2_formula", lambda d: mutate_json(d, "results_t1.json", lambda o: o["symbolic_asymptotics"].__setitem__("gap_2_over_N2", "0"))),
        ("T03_bad_C_norm", lambda d: mutate_json(d, "results_t1.json", lambda o: o["symbolic_asymptotics"].__setitem__("normalization_check_C", ["1", "1", "0"]))),
        ("T04_bad_N_norm", lambda d: mutate_json(d, "results_t1.json", lambda o: o["symbolic_asymptotics"].__setitem__("normalization_check_N", ["1", "0"]))),
        ("T05_bad_C2_zero", lambda d: mutate_json(d, "results_t1.json", lambda o: o["symbolic_asymptotics"].__setitem__("C_2_zero_f", "1/2"))),
        ("T06_bad_gap2_zero", lambda d: mutate_json(d, "results_t1.json", lambda o: o["symbolic_asymptotics"].__setitem__("gap_2_zero_f", "1/4"))),
        ("T07_flip_haar_gap_sign", lambda d: mutate_json(d, "results_t1.json", lambda o: o["exact_finite_N"][0].__setitem__("gap_haar", "-0.01"))),
        ("T08_corrupt_gap_haar", lambda d: mutate_json(d, "results_t1.json", lambda o: o["exact_finite_N"][0].__setitem__("gap_haar", "0.999"))),
        ("T09_negative_interference", lambda d: mutate_json(d, "results_t1.json", lambda o: o["exact_finite_N"][1].__setitem__("int_NC", "-0.01"))),
        ("T10_swap_D_NC_D_C", lambda d: mutate_json(d, "results_t1.json", lambda o: o["exact_finite_N"][0].__setitem__("D_NC", 10))),
        ("T11_corrupt_gap_asym1", lambda d: mutate_json(d, "results_t1.json", lambda o: o["exact_finite_N"][5].__setitem__("gap_asym_1", "0.5"))),
        ("T12_corrupt_gap_asym12", lambda d: mutate_json(d, "results_t1.json", lambda o: o["exact_finite_N"][5].__setitem__("gap_asym_12", "0.5"))),
        ("T13_truncate_t1_rows", lambda d: mutate_json(d, "results_t1.json", lambda o: o["exact_finite_N"].pop())),
        ("T14_charge_comm_break", lambda d: mutate_json(d, "results_t2.json", lambda o: o.__setitem__("charge_comm_err_NC", 1e-3))),
        ("T15_range1_comm_5", lambda d: mutate_json(d, "results_t2.json", lambda o: o["range1_commutant_dim"].__setitem__("N8_C", 5))),
        ("T16_range2_comm_6", lambda d: mutate_json(d, "results_t2.json", lambda o: o["range2_bulk_commutant_dim"].__setitem__("NC", 6))),
        ("T17_pauli_recon_err", lambda d: mutate_json(d, "results_t2.json", lambda o: o.__setitem__("H_C_pauli_recon_err", 1e-4))),
        ("T18_bad_7145_dim", lambda d: mutate_json(d, "results_t2.json", lambda o: o["comparison_with_prior_accepted"].__setitem__("issue_7145_range1_commutant_dim", 100))),
        ("T19_bad_N8_dim", lambda d: mutate_json(d, "results_t3.json", lambda o: o["N8"]["canonical_OBC"].__setitem__("d_nc", 2520))),
        ("T20_degenerate_spectrum", lambda d: mutate_json(d, "results_t3.json", lambda o: o["N4"]["canonical_OBC"].__setitem__("min_gap_c", 0.0))),
        ("T21_integrable_gap_ratio", lambda d: mutate_json(d, "results_t3.json", lambda o: o["N8"].__setitem__("ensemble_r_c_mean", 0.386))),
        ("T22_corrupt_DE_gap", lambda d: mutate_json(d, "results_t3.json", lambda o: o["N8"]["canonical_OBC"]["cuts"]["2"]["matched_c_set"]["members"][0].__setitem__("gap_DE", 9.9))),
        ("T23_bad_deff", lambda d: mutate_json(d, "results_t3.json", lambda o: o["N4"]["canonical_OBC"]["cuts"]["1"]["primary_nc"].__setitem__("d_eff", 0.5))),
        ("T24_concavity_violation", lambda d: mutate_json(d, "results_t3.json", lambda o: o["N8"]["canonical_OBC"]["cuts"]["2"]["primary_nc"]["time_avg"].__setitem__("4T", 9.0))),
        ("T25_nonzero_dS_dkappa_1", lambda d: mutate_json(d, "results_t4.json", lambda o: o["symbolic"].__setitem__("dS_dkappa_at_1", "f"))),
        ("T26_bad_d2S_dkappa2", lambda d: mutate_json(d, "results_t4.json", lambda o: o["symbolic"].__setitem__("d2S_dkappa2_at_1", "f**2/2"))),
        ("T27_positive_dS_off_1", lambda d: mutate_json(d, "results_t4.json", lambda o: o["dS_table"][0].__setitem__("dS_DE_minus_Haar", "0.1"))),
        ("T28_nonzero_dS_at_1", lambda d: mutate_json(d, "results_t4.json", lambda o: o["dS_table"][4].__setitem__("dS_DE_minus_Haar", "-0.1"))),
        ("T29_bad_crit_threshold", lambda d: mutate_json(d, "results_t4.json", lambda o: o["critical_thresholds"][0].__setitem__("dkappa_crit_lin_k0_0p5", "-0.1"))),
        ("T30_audit_hardcoded_bool", lambda d: mutate_json(d, "audit_report.json", lambda o: o["checked_by_calculation"][0].__setitem__("verified", True))),
        ("T31_audit_flip_status", lambda d: mutate_json(d, "audit_report.json", lambda o: o["checked_by_calculation"][3].__setitem__("status", "MATCH"))),
        ("T32_audit_count_mismatch", lambda d: mutate_json(d, "audit_report.json", lambda o: o.__setitem__("n_flagged", 99))),
        ("T33_cpp_tol_fail", lambda d: mutate_json(d, "cpp_crosscheck.json", lambda o: o.__setitem__("T1_max_err", 1e-6))),
        ("T34_manifest_sha_tamper", lambda d: open(os.path.join(d, "data", "results_t1.json"), "a").write(" ")),
        ("T35_old_dimer_linear_drift", lambda d: mutate_json(d, "results_t3.json", lambda o: o["analytic_e1_vs_dimer_scaling"][4].__setitem__("e1_shifted_OBC", -15.8))),
        ("T36_drop_tied_1131_state", lambda d: mutate_json(d, "results_t3.json", lambda o: o["N8"]["canonical_OBC"]["cuts"]["2"]["tie_group_1101_1131"]["members"].pop(2))),
        ("T37_fa_clamp_at_1_bug", lambda d: mutate_json(d, "results_t4.json", lambda o: o["lpsw_fa_bounds_demo"][4].__setitem__("FA_entropy_gap_bound", 5.541264))),
        ("T38_fa_nontrivial_flag_lie", lambda d: mutate_json(d, "results_t4.json", lambda o: o["lpsw_fa_bounds_demo"][4].__setitem__("nontrivial", True))),
    ]

    # Plus 2 live CLI refusal tests for -O and PYTHONOPTIMIZE=1!
    rejected = 0
    for name, mut in tests:
        with tempfile.TemporaryDirectory() as td:
            dst = os.path.join(td, "repo")
            copy_repo(repo, dst)
            mut(dst)
            try:
                validate_all(dst)
                sys.stderr.write(f"FAIL: Tamper test {name} was NOT rejected!\n")
                sys.exit(1)
            except Exception:
                rejected += 1

    # CLI refusal tests (-O and PYTHONOPTIMIZE=1 must exit 2!)
    r_opt1 = subprocess.run([sys.executable, "-O", os.path.join(repo, "scripts", "prove_theorem_4.py")], capture_output=True)
    assert r_opt1.returncode == 2, f"-O returned {r_opt1.returncode}"
    rejected += 1
    env2 = os.environ.copy()
    env2["PYTHONOPTIMIZE"] = "1"
    r_opt2 = subprocess.run([sys.executable, os.path.join(repo, "scripts", "prove_theorem_4.py")], capture_output=True, env=env2)
    assert r_opt2.returncode == 2, f"PYTHONOPTIMIZE=1 returned {r_opt2.returncode}"
    rejected += 1

    total = len(tests) + 2
    assert rejected == total
    print(f"TAMPER_SUITE_PASS {rejected}/{total} adversarial tests rejected (incl. -O & PYTHONOPTIMIZE=1 exit 2)")


if __name__ == "__main__":
    main()
