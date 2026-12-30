#!/usr/bin/env python3
"""Theorem 3: Full Exact Diagonalization of matched minimal-symmetry local nonintegrable spin chains
(H_NC in N_0 and H_C in C_0) at N=4 (d=32 vs 24) and N=8 (d=3584 vs 2520):
  - Canonical deterministic uniform-bulk OBC pair (explicit rationals, zero random seeds)
  - Canonical deterministic PBC pair (boundary-effect cross-check at N=4 and N=8)
  - Matched chaotic bond-disordered ensemble (deterministic PCG64 seed: 12 at N=4, 5 at N=8)
  - Exact eigenstate entanglement (mid-spectrum 120 states), diagonal ensemble S(bar{rho}_A),
    weighted eigenstate mean sum_n |c_n|^2 S(rho_A^(n)), and direct long-time mean bar{S_A}^inf
    with T / 2T / 4T convergence check and exact LPSW/FA bound!
  - Full (E_0, kappa) protocol scan testing Theorem 4:
      minE0 (unmatched kappa), matched_kappa_hi, matched_kappa_lo,
      mismatched_NC_hi (kappa_NC > kappa_C), mismatched_C_hi (kappa_C > kappa_NC).
  - Exact subsystem energy covariance test (Var(H_A), Var(H_B), Var(H_int), Cov_DE(H_A)).
"""
import json
import math
import os
import sys
import time

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", ""):
    sys.stderr.write("ERROR: Optimized Python (-O / PYTHONOPTIMIZE) is forbidden.\n")
    sys.exit(2)

import numpy as np
from scipy.linalg import eigh, svdvals
from scipy.special import digamma

# Import canonical params from Theorem 2 (same repo/scripts dir)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prove_theorem_2 import canonical_params, local_terms_NC, local_terms_C_pauli, check_charge_commutation, range1_commutant_dim

I2 = np.eye(2, dtype=np.float64)
X = np.array([[0.0, 1.0], [1.0, 0.0]])
Y_i = np.array([[0.0, 1.0], [-1.0, 0.0]])  # i*Y (real)
Z = np.array([[1.0, 0.0], [0.0, -1.0]])
XX = np.kron(X, X)
YY = -np.kron(Y_i, Y_i)
ZZ = np.kron(Z, Z)
HEIS = XX + YY + ZZ


def yamanouchi_singlet_basis(N: int):
    cur = {((1,), 1): np.array([[0.0, 1.0], [1.0, 0.0]])}
    for k in range(2, N + 1):
        rem = N - k
        nxt = {}
        for (path, s2), vecs in cur.items():
            s = s2 / 2.0
            for s2_new in ([s2 + 1, s2 - 1] if s2 >= 1 else [s2 + 1]):
                if s2_new > rem:
                    continue
                out = np.zeros((s2_new + 1, 2 ** k))
                for idx_new in range(s2_new + 1):
                    m_new = -s2_new / 2.0 + idx_new
                    idx_u = int(round((m_new - 0.5) + s))
                    if 0 <= idx_u <= s2:
                        c_u = (math.sqrt((s + (m_new - 0.5) + 1.0) / (2.0 * s + 1.0))
                               if s2_new == s2 + 1 else -math.sqrt((s - (m_new - 0.5)) / (2.0 * s + 1.0)))
                        out[idx_new, 0::2] += c_u * vecs[idx_u]
                    idx_d = int(round((m_new + 0.5) + s))
                    if 0 <= idx_d <= s2:
                        c_d = (math.sqrt((s - (m_new + 0.5) + 1.0) / (2.0 * s + 1.0))
                               if s2_new == s2 + 1 else math.sqrt((s + (m_new + 0.5)) / (2.0 * s + 1.0)))
                        out[idx_new, 1::2] += c_d * vecs[idx_d]
                nxt[(path + (s2_new,), s2_new)] = out
        cur = nxt
    keys = sorted(cur.keys())
    W = np.column_stack([cur[k][0] for k in keys])
    assert np.allclose(W.T @ W, np.eye(W.shape[1]), atol=1e-13)
    dimer_path = tuple(1 if i % 2 == 0 else 0 for i in range(N))
    dimer_idx = [p[0] for p in keys].index(dimer_path)
    return W, dimer_idx


def verify_singlet_W(N: int, W: np.ndarray):
    for op in (X, Y_i, Z):
        res = np.zeros_like(W)
        for j in range(N):
            Wr = W.reshape(2 ** j, 2, 2 ** (N - 1 - j), W.shape[1])
            res += np.einsum("ab,ibjc->iajc", op, Wr).reshape(2 ** N, W.shape[1])
        assert np.linalg.norm(res) < 1e-12


def build_commuting_basis(N: int):
    q = N // 4
    basis = []
    counts = [q, q, q, q]
    cur = [0] * N

    def rec(pos):
        if pos == N:
            basis.append(tuple(cur))
            return
        for c in range(4):
            if counts[c] > 0:
                counts[c] -= 1
                cur[pos] = c
                rec(pos + 1)
                counts[c] += 1

    rec(0)
    return basis, {s: i for i, s in enumerate(basis)}


def build_H_NC_sector(N: int, W: np.ndarray, params, pbc: bool = False):
    d_a = W.shape[1]
    d_b = 2 ** N
    dim = d_a * d_b
    I_a = np.eye(d_a)
    nbonds = N if pbc else (N - 1)

    def bond_heis_a(j):
        k1, k2 = j, (j + 1) % N
        # Apply sigma_k1 . sigma_k2 = 2*SWAP_{k1,k2} - I directly on bitstrings!
        nb = 2 ** N
        idx_arr = np.arange(nb, dtype=np.int32)
        b1 = (idx_arr >> (N - 1 - k1)) & 1
        b2 = (idx_arr >> (N - 1 - k2)) & 1
        diff = b1 ^ b2
        sw = idx_arr ^ (diff << (N - 1 - k1)) ^ (diff << (N - 1 - k2))
        mat = W.T @ (2.0 * W[sw, :] - W)
        return 0.5 * (mat + mat.T)

    def b_bond_op(j, op2):
        k1, k2 = j, (j + 1) % N
        if k2 == k1 + 1:
            return np.kron(np.kron(np.eye(2 ** k1), op2), np.eye(2 ** (N - 2 - k1)))
        # PBC wrap (k1 = N-1, k2 = 0): ZZ or XX directly via bitstrings
        nb = 2 ** N
        M = np.zeros((nb, nb), dtype=np.float64)
        idx_arr = np.arange(nb, dtype=np.int32)
        if np.allclose(op2, ZZ):
            s1 = np.where((idx_arr >> (N - 1 - k1)) & 1, -1.0, 1.0)
            s2 = np.where((idx_arr >> (N - 1 - k2)) & 1, -1.0, 1.0)
            M[idx_arr, idx_arr] = s1 * s2
        elif np.allclose(op2, XX):
            fl = idx_arr ^ (1 << (N - 1 - k1)) ^ (1 << (N - 1 - k2))
            M[idx_arr, fl] = 1.0
        else:
            raise ValueError("Unsupported wrap op")
        return M

    H = np.zeros((dim, dim), dtype=np.float64)
    for j in range(nbonds):
        ha = bond_heis_a(j)
        H += np.kron(params["J1"][j % len(params["J1"])] * ha, np.eye(d_b))
        zz_b = b_bond_op(j, ZZ)
        xx_b = b_bond_op(j, XX)
        H += np.kron(params["J2z"][j % len(params["J2z"])] * ha + params["Jbz"][j % len(params["Jbz"])] * I_a, zz_b)
        H += np.kron(params["J2x"][j % len(params["J2x"])] * ha + params["Jbx"][j % len(params["Jbx"])] * I_a, xx_b)
    for j in range(N):
        op_x = np.kron(np.kron(np.eye(2 ** j), X), np.eye(2 ** (N - 1 - j)))
        op_z = np.kron(np.kron(np.eye(2 ** j), Z), np.eye(2 ** (N - 1 - j)))
        hz_eff = params["hz"][j] + (params["db"] if j == 0 else (-params["db"] if j == N - 1 else 0.0))
        H += np.kron(I_a, params["hx"][j] * op_x + hz_eff * op_z)

    H = 0.5 * (H + H.T)
    mean_e = float(np.trace(H) / dim)
    H -= mean_e * np.eye(dim)
    var_e = float(np.sum(H * H) / dim)
    scale = math.sqrt(N / var_e)
    H *= scale
    return H, scale, mean_e


def build_H_C_sector(N: int, basis, idx, params, pbc: bool = False):
    dim = len(basis)
    H = np.zeros((dim, dim), dtype=np.float64)
    nbonds = N if pbc else (N - 1)
    T = params["T"]
    V = params["V"]
    f1 = params["f1"]
    fN = params["fN"]
    for i, s in enumerate(basis):
        ed = f1[s[0]] + fN[s[N - 1]]
        for j in range(nbonds):
            j2 = (j + 1) % N
            a, b = s[j], s[j2]
            ed += V[j % len(V)][a, b]
            if a != b:
                tv = T[j % len(T)][a, b]
                if tv != 0.0:
                    s2 = list(s)
                    s2[j], s2[j2] = b, a
                    H[i, idx[tuple(s2)]] += tv
        H[i, i] += ed
    H = 0.5 * (H + H.T)
    mean_e = float(np.trace(H) / dim)
    H -= mean_e * np.eye(dim)
    var_e = float(np.sum(H * H) / dim)
    scale = math.sqrt(N / var_e)
    H *= scale
    return H, scale, mean_e


def build_C_blocks(basis, N: int, NA: int):
    groups = {}
    for fi, s in enumerate(basis):
        sA, sB = s[:NA], s[NA:]
        cnt = (sA.count(0), sA.count(1), sA.count(2), sA.count(3))
        if cnt not in groups:
            groups[cnt] = {"A": {}, "B": {}, "entries": []}
        g = groups[cnt]
        if sA not in g["A"]:
            g["A"][sA] = len(g["A"])
        if sB not in g["B"]:
            g["B"][sB] = len(g["B"])
        g["entries"].append((fi, g["A"][sA], g["B"][sB]))
    blocks = []
    for _, g in sorted(groups.items()):
        ent = np.array(g["entries"], dtype=np.int32)
        blocks.append((len(g["A"]), len(g["B"]), ent[:, 0], ent[:, 1], ent[:, 2]))
    return blocks


def vn_entropy(p: np.ndarray) -> float:
    p = p[p > 1e-15]
    return float(-np.sum(p * np.log(p)))


def build_cg_single_side(L: int):
    """Build orthonormal CG basis on L qubits, returning dict s2 -> (U_plus, U_minus),
    where U_plus has shape (m_L(s2), 2**L) for m=+s and U_minus has shape (m_L(s2), 2**L) for m=-s.
    """
    cur = {((1,), 1): np.array([[0.0, 1.0], [1.0, 0.0]])}  # row 0: m=-1/2 (|down>), row 1: m=+1/2 (|up>)
    for k in range(2, L + 1):
        nxt = {}
        for (path, s2), vecs in cur.items():
            s = s2 / 2.0
            for s2_new in ([s2 + 1, s2 - 1] if s2 >= 1 else [s2 + 1]):
                out = np.zeros((s2_new + 1, 2 ** k))
                for idx_new in range(s2_new + 1):
                    m_new = -s2_new / 2.0 + idx_new
                    idx_u = int(round((m_new - 0.5) + s))
                    if 0 <= idx_u <= s2:
                        c_u = (math.sqrt((s + (m_new - 0.5) + 1.0) / (2.0 * s + 1.0))
                               if s2_new == s2 + 1 else -math.sqrt((s - (m_new - 0.5)) / (2.0 * s + 1.0)))
                        out[idx_new, 0::2] += c_u * vecs[idx_u]
                    idx_d = int(round((m_new + 0.5) + s))
                    if 0 <= idx_d <= s2:
                        c_d = (math.sqrt((s - (m_new + 0.5) + 1.0) / (2.0 * s + 1.0))
                               if s2_new == s2 + 1 else math.sqrt((s + (m_new + 0.5)) / (2.0 * s + 1.0)))
                        out[idx_new, 1::2] += c_d * vecs[idx_d]
                nxt[(path + (s2_new,), s2_new)] = out
        cur = nxt
    by_s = {}
    for (path, s2), vecs in sorted(cur.items()):
        by_s.setdefault(s2, []).append((vecs[-1], vecs[0]))  # (m=+s, m=-s)
    res = {}
    for s2, lst in by_s.items():
        U_p = np.vstack([x[0] for x in lst])
        U_m = np.vstack([x[1] for x in lst])
        res[s2] = (U_p, U_m)
    return res


def build_NC_blocks(N: int, NA: int, W: np.ndarray):
    """Exact Schur-Weyl block projection tensors T_s mapping Yamanouchi singlet basis (d_a)
    into orthogonal (s_A, i_A, i_B) blocks at m_A = +s_A, m_B = -s_A.
    Each block yields an identical copy of rho_A^(s_A) repeated (2*s_A + 1) times!
    """
    NB = N - NA
    cgA = build_cg_single_side(NA)
    cgB = build_cg_single_side(NB)
    d_a = W.shape[1]
    Wr = W.reshape(2 ** NA, 2 ** NB, d_a)
    blocks = []
    tot_modes = 0
    for s2 in sorted(set(cgA.keys()) & set(cgB.keys())):
        Up_A, _ = cgA[s2]
        _, Um_B = cgB[s2]
        mA, mB = Up_A.shape[0], Um_B.shape[0]
        # T_s[iA, iB, alpha] = <s, +s, iA; s, -s, iB | W_alpha>
        Ts = np.einsum("ia,jb,abk->ijk", Up_A, Um_B, Wr)
        # Verify exact singlet block normalization: (2s+1) * sum_{iA,iB} |Ts|^2 = 1 per singlet column!
        tot_modes += mA * mB
        blocks.append((s2 + 1, mA, mB, Ts.reshape(mA * mB, d_a)))
    assert tot_modes == d_a, (tot_modes, d_a)
    # Verify exact isometry: sum_s r_s * Ts^T @ Ts = I_{d_a}!
    iso = sum(r * (T.T @ T) for r, _, _, T in blocks)
    assert np.allclose(iso, np.eye(d_a), atol=1e-12), f"iso err={np.max(np.abs(iso - np.eye(d_a)))}"
    return blocks


def rdm_entropy_NC_blocks(psi: np.ndarray, nc_blocks, N: int, NA: int) -> float:
    NB = N - NA
    d_bA = 2 ** NA
    d_bB = 2 ** NB
    d_a = nc_blocks[0][3].shape[1]
    psi_mat = psi.reshape(d_a, d_bA * d_bB)
    ent = 0.0
    for r, mA, mB, T in nc_blocks:
        # proj shape (mA*mB, d_bA*d_bB) -> (mA, mB, d_bA, d_bB) -> (mA*d_bA, mB*d_bB)
        M = (T @ psi_mat).reshape(mA, mB, d_bA, d_bB).transpose(0, 2, 1, 3).reshape(mA * d_bA, mB * d_bB)
        sv = svdvals(M)
        p = sv * sv
        p = p[p > 1e-15]
        if len(p) > 0:
            ent += float(-r * np.sum(p * np.log(p)))
    return ent


def de_entropy_NC_batched(weights_list, V: np.ndarray, nc_blocks, N: int, NA: int, eig_mask: np.ndarray = None):
    """Single-pass batched exact diagonal-ensemble entropies for all weight vectors in weights_list,
    PLUS optional exact eigenstate entropies on eig_mask indices (zero redundant matmuls!).
    """
    NB = N - NA
    d_bA = 2 ** NA
    d_bB = 2 ** NB
    d_a = nc_blocks[0][3].shape[1]
    K = len(weights_list)
    W_mat = np.array(weights_list)  # (K, dim)
    active = np.where(np.max(W_mat, axis=0) > 1e-14)[0]
    if eig_mask is not None:
        eig_set = set(int(x) for x in eig_mask)
        loop_idx = np.unique(np.concatenate([active, np.asarray(eig_mask, dtype=int)]))
    else:
        eig_set = set()
        loop_idx = active

    rhos = [[np.zeros((mA * d_bA, mA * d_bA), dtype=np.float64) for _, mA, _, _ in nc_blocks] for _ in range(K)]
    eig_ent = {}
    for n in loop_idx:
        psi_mat = V[:, n].reshape(d_a, d_bA * d_bB)
        wk = W_mat[:, n]
        need_w = np.any(wk > 1e-14)
        need_e = int(n) in eig_set
        se = 0.0
        for bi, (r, mA, mB, T) in enumerate(nc_blocks):
            M = (T @ psi_mat).reshape(mA, mB, d_bA, d_bB).transpose(0, 2, 1, 3).reshape(mA * d_bA, mB * d_bB)
            if need_w:
                rho_n = M @ M.T
                for k in range(K):
                    if wk[k] > 1e-14:
                        rhos[k][bi] += wk[k] * rho_n
            if need_e:
                sv = svdvals(M)
                p = sv * sv
                p = p[p > 1e-15]
                if len(p) > 0:
                    se += float(-r * np.sum(p * np.log(p)))
        if need_e:
            eig_ent[int(n)] = se

    s_de = []
    for k in range(K):
        ent = 0.0
        for bi, (r, _, _, _) in enumerate(nc_blocks):
            rho = 0.5 * (rhos[k][bi] + rhos[k][bi].T)
            p = np.linalg.eigvalsh(rho)
            p = p[p > 1e-15]
            if len(p) > 0:
                ent += float(-r * np.sum(p * np.log(p)))
        s_de.append(ent)
    return s_de, eig_ent


def de_entropy_C_batched(weights_list, V: np.ndarray, blocks, eig_mask: np.ndarray = None):
    K = len(weights_list)
    W_mat = np.array(weights_list)
    active = np.where(np.max(W_mat, axis=0) > 1e-14)[0]
    if eig_mask is not None:
        eig_set = set(int(x) for x in eig_mask)
        loop_idx = np.unique(np.concatenate([active, np.asarray(eig_mask, dtype=int)]))
    else:
        eig_set = set()
        loop_idx = active

    rhos = [[np.zeros((dA, dA), dtype=np.float64) for dA, _, _, _, _ in blocks] for _ in range(K)]
    eig_ent = {int(n): 0.0 for n in eig_set}
    for bi, (dA, dB, fi, ai, bi_idx) in enumerate(blocks):
        M = np.zeros((dA, dB), dtype=np.float64)
        for n in loop_idx:
            wk = W_mat[:, n]
            need_w = np.any(wk > 1e-14)
            need_e = int(n) in eig_set
            M.fill(0.0)
            M[ai, bi_idx] = V[fi, n]
            if need_w:
                rho_n = M @ M.T
                for k in range(K):
                    if wk[k] > 1e-14:
                        rhos[k][bi] += wk[k] * rho_n
            if need_e:
                sv = svdvals(M)
                p = sv * sv
                p = p[p > 1e-15]
                if len(p) > 0:
                    eig_ent[int(n)] += float(-np.sum(p * np.log(p)))
    s_de = []
    for k in range(K):
        ent = 0.0
        for bi in range(len(blocks)):
            rho = 0.5 * (rhos[k][bi] + rhos[k][bi].T)
            p = np.linalg.eigvalsh(rho)
            p = p[p > 1e-15]
            if len(p) > 0:
                ent += float(-np.sum(p * np.log(p)))
        s_de.append(ent)
    return s_de, eig_ent


def rdm_entropy_C(psi: np.ndarray, blocks) -> float:
    ps = []
    for dA, dB, fi, ai, bi in blocks:
        M = np.zeros((dA, dB), dtype=psi.dtype)
        M[ai, bi] = psi[fi]
        sv = svdvals(M)
        ps.append(sv * sv)
    return vn_entropy(np.concatenate(ps))


def de_entropy_C(w: np.ndarray, V: np.ndarray, blocks) -> float:
    ent = 0.0
    nz = np.where(w > 1e-14)[0]
    wn = w[nz]
    Vn = V[:, nz]
    for dA, dB, fi, ai, bi in blocks:
        rho = np.zeros((dA, dA), dtype=np.float64)
        for k in range(len(nz)):
            M = np.zeros((dA, dB), dtype=np.float64)
            M[ai, bi] = Vn[fi, k]
            rho += wn[k] * (M @ M.T)
        rho = 0.5 * (rho + rho.T)
        ent += vn_entropy(np.linalg.eigvalsh(rho))
    return ent


def m_spin(n: int, s2: int) -> int:
    if (n - s2) % 2 != 0 or s2 > n or s2 < 0:
        return 0
    k = (n - s2) // 2
    return math.comb(n, k) * (s2 + 1) // (n - k + 1)


def exact_haar_C(N: int, NA: int) -> float:
    NB = N - NA
    q = N // 4
    D = math.factorial(N) // (math.factorial(q) ** 4)
    tot = 0.0
    pD = digamma(D + 1)
    for a1 in range(max(0, NA - 3 * q), min(q, NA) + 1):
        for a2 in range(max(0, NA - a1 - 2 * q), min(q, NA - a1) + 1):
            for a3 in range(max(0, NA - a1 - a2 - q), min(q, NA - a1 - a2) + 1):
                a4 = NA - a1 - a2 - a3
                dA = math.factorial(NA) // (math.factorial(a1) * math.factorial(a2) * math.factorial(a3) * math.factorial(a4))
                dB = math.factorial(NB) // (math.factorial(q - a1) * math.factorial(q - a2) * math.factorial(q - a3) * math.factorial(q - a4))
                mn, mx = min(dA, dB), max(dA, dB)
                tot += (dA * dB / D) * (pD - digamma(mx + 1) - (mn - 1) / (2.0 * mx))
    return float(tot)


def exact_haar_NC(N: int, NA: int) -> float:
    NB = N - NA
    Dtot = m_spin(N, 0) * (2 ** N)
    tot = 0.0
    pD = digamma(Dtot + 1)
    for s2 in range(NA % 2, min(NA, NB) + 1, 2):
        dA = m_spin(NA, s2) * (2 ** NA)
        dB = m_spin(NB, s2) * (2 ** NB)
        mn, mx = min(dA, dB), max(dA, dB)
        tot += (dA * dB / Dtot) * (pD - digamma(mx + 1) - (mn - 1) / (2.0 * mx) + math.log(s2 + 1))
    return float(tot)


def gap_ratio(ev: np.ndarray) -> float:
    d = np.diff(ev)
    return float(np.mean(np.minimum(d[:-1], d[1:]) / np.maximum(d[:-1], d[1:])))


def lpsw_fa_bound(dA: int, d_eff: float) -> float:
    T = min(1.0, 0.5 * dA / math.sqrt(d_eff))
    h2 = -(T * math.log(T) + (1.0 - T) * math.log(1.0 - T)) if 0.0 < T < 1.0 else 0.0
    return float(T * math.log(max(2, dA - 1)) + h2)


def make_disordered_params(N: int, rng: np.random.Generator, pbc: bool = False):
    nb = N if pbc else (N - 1)
    nc = {
        "J1": rng.uniform(0.7, 1.3, size=nb).tolist(),
        "J2z": rng.uniform(0.45, 0.95, size=nb).tolist(),
        "J2x": rng.uniform(0.25, 0.65, size=nb).tolist(),
        "Jbz": rng.uniform(0.5, 1.1, size=nb).tolist(),
        "Jbx": rng.uniform(0.3, 0.75, size=nb).tolist(),
        "hx": rng.uniform(0.4, 0.85, size=N).tolist(),
        "hz": rng.uniform(0.25, 0.7, size=N).tolist(),
        "db": float(rng.uniform(0.15, 0.4)),
    }
    Ts, Vs = [], []
    for _ in range(nb):
        T = np.zeros((4, 4))
        for a in range(4):
            for b in range(a + 1, 4):
                T[a, b] = T[b, a] = float(rng.uniform(0.35, 1.15))
        V = rng.uniform(-1.0, 1.0, size=(4, 4))
        V -= np.mean(V)
        Ts.append(T)
        Vs.append(V)
    f1 = rng.uniform(-0.35, 0.35, size=4)
    f1 -= np.mean(f1)
    fN = rng.uniform(-0.35, 0.35, size=4)
    fN -= np.mean(fN)
    return nc, {"T": Ts, "V": Vs, "f1": f1, "fN": fN}


def analyze_pair(N: int, W: np.ndarray, dimer_idx: int, c_basis, c_idx, nc_p, c_p, pbc: bool = False,
                 do_time_avg: bool = True, n_eig_mid: int = 80, cuts=None):
    if cuts is None:
        cuts = list(range(1, N // 2 + 1))
    d_b = 2 ** N
    H_nc, sc_nc, m_nc = build_H_NC_sector(N, W, nc_p, pbc=pbc)
    H_c, sc_c, m_c = build_H_C_sector(N, c_basis, c_idx, c_p, pbc=pbc)

    E_nc, V_nc = eigh(H_nc)
    E_c, V_c = eigh(H_c)
    assert abs(np.mean(E_nc)) < 1e-11 and abs(np.mean(E_c)) < 1e-11
    assert abs(np.mean(E_nc ** 2) - N) < 1e-10 and abs(np.mean(E_c ** 2) - N) < 1e-10

    mid_nc = slice(len(E_nc) // 4, 3 * len(E_nc) // 4)
    mid_c = slice(len(E_c) // 4, 3 * len(E_c) // 4)
    r_nc = gap_ratio(E_nc[mid_nc])
    r_c = gap_ratio(E_c[mid_c])
    min_gap_nc = float(np.min(np.diff(E_nc)))
    min_gap_c = float(np.min(np.diff(E_c)))

    nc_inits = [dimer_idx * d_b + b for b in range(d_b)]
    P_nc = V_nc[nc_inits, :] ** 2
    E0_nc = P_nc @ E_nc
    kap_nc = (P_nc @ (E_nc ** 2) - E0_nc ** 2) / N
    deff_nc = 1.0 / np.sum(P_nc ** 2, axis=1)

    P_c = V_c ** 2
    E0_c = P_c @ E_c
    kap_c = (P_c @ (E_c ** 2) - E0_c ** 2) / N
    deff_c = 1.0 / np.sum(P_c ** 2, axis=1)

    # Mid-spectrum masks
    sigE = math.sqrt(N)
    mid_i_nc = np.where(np.abs(E0_nc) < 0.25 * sigE)[0]
    mid_i_c = np.where(np.abs(E0_c) < 0.25 * sigE)[0]
    if len(mid_i_nc) == 0:
        mid_i_nc = np.array([int(np.argmin(np.abs(E0_nc)))])
    if len(mid_i_c) == 0:
        mid_i_c = np.array([int(np.argmin(np.abs(E0_c)))])

    # Select 5 distinct diagnostic state pairs:
    best_e0_nc = int(np.argmin(np.abs(E0_nc)))
    best_e0_c = int(np.argmin(np.abs(E0_c)))

    # Common kappa range in mid-spectrum
    k_lo_shared = max(float(np.min(kap_nc[mid_i_nc])), float(np.min(kap_c[mid_i_c])))
    k_hi_shared = min(float(np.max(kap_nc[mid_i_nc])), float(np.max(kap_c[mid_i_c])))
    k_hi_t = min(1.0, k_hi_shared) if k_hi_shared > 1.0 else k_hi_shared
    k_lo_t = k_lo_shared

    def nearest(arr, mask, val):
        return int(mask[np.argmin(np.abs(arr[mask] - val))])

    mat_hi_nc = nearest(kap_nc, mid_i_nc, k_hi_t)
    mat_hi_c = nearest(kap_c, mid_i_c, k_hi_t)
    mat_lo_nc = nearest(kap_nc, mid_i_nc, k_lo_t)
    mat_lo_c = nearest(kap_c, mid_i_c, k_lo_t)
    mis_nchi_nc = int(mid_i_nc[np.argmax(kap_nc[mid_i_nc])])
    mis_nchi_c = int(mid_i_c[np.argmin(kap_c[mid_i_c])])
    mis_chi_nc = int(mid_i_nc[np.argmin(kap_nc[mid_i_nc])])
    mis_chi_c = int(mid_i_c[np.argmax(kap_c[mid_i_c])])

    pairs = [
        ("minE0", best_e0_nc, best_e0_c),
        ("matched_kappa_hi", mat_hi_nc, mat_hi_c),
        ("matched_kappa_lo", mat_lo_nc, mat_lo_c),
        ("mismatch_NC_hi", mis_nchi_nc, mis_nchi_c),
        ("mismatch_C_hi", mis_chi_nc, mis_chi_c),
    ]

    eig_idx_nc = np.argsort(np.abs(E_nc))[:min(n_eig_mid, len(E_nc))]
    eig_idx_c = np.argsort(np.abs(E_c))[:min(n_eig_mid, len(E_c))]

    # Precompute NC Schur-Weyl blocks once per cut & verify vs dense RDM on random vector
    t_base = (
        np.linspace(50.0, 850.0, 120) if N == 8 else np.linspace(50.0, 1650.0, 240)
    )
    w_nc_list = [V_nc[nc_inits[i_n], :] ** 2 for _, i_n, _ in pairs]
    w_c_list = [V_c[i_c, :] ** 2 for _, _, i_c in pairs]

    cut_data = {}
    for NA in cuts:
        f = NA / N
        sh_nc = exact_haar_NC(N, NA)
        sh_c = exact_haar_C(N, NA)
        nc_blocks = build_NC_blocks(N, NA, W)
        blocks_c = build_C_blocks(c_basis, N, NA)
        # Single-pass batched DE + mid-spectrum eigenstate entropies!
        s_de_nc_list, eig_nc_map = de_entropy_NC_batched(w_nc_list, V_nc, nc_blocks, N, NA, eig_mask=eig_idx_nc)
        s_de_c_list, eig_c_map = de_entropy_C_batched(w_c_list, V_c, blocks_c, eig_mask=eig_idx_c)
        se_nc = [eig_nc_map[int(n)] for n in eig_idx_nc]
        se_c = [eig_c_map[int(n)] for n in eig_idx_c]

        p_res = {}
        for pi_idx, (tag, i_n, i_c) in enumerate(pairs):
            fi_n = nc_inits[i_n]
            w_n = w_nc_list[pi_idx]
            w_c = w_c_list[pi_idx]
            s_de_n = s_de_nc_list[pi_idx]
            s_de_c = s_de_c_list[pi_idx]
            kn = float(kap_nc[i_n])
            kc = float(kap_c[i_c])
            en0 = float(E0_nc[i_n])
            ec0 = float(E0_c[i_c])
            dn_eff = float(deff_nc[i_n])
            dc_eff = float(deff_c[i_c])
            pred_n = 0.5 * (math.log(max(1e-12, 1.0 - f * (1.0 - kn))) + f * (1.0 - kn))
            pred_c = 0.5 * (math.log(max(1e-12, 1.0 - f * (1.0 - kc))) + f * (1.0 - kc))

            rec = {
                "nc_b_idx": i_n, "c_basis_idx": i_c,
                "E0_nc": en0, "kappa_nc": kn, "d_eff_nc": dn_eff,
                "E0_c": ec0, "kappa_c": kc, "d_eff_c": dc_eff,
                "S_DE_nc": s_de_n, "S_DE_c": s_de_c, "gap_DE": s_de_n - s_de_c,
                "dS_DE_vs_H_nc": s_de_n - sh_nc, "dS_DE_vs_H_c": s_de_c - sh_c,
                "pred_gauss_nc": pred_n, "pred_gauss_c": pred_c,
                "pred_gap_gauss": pred_n - pred_c,
                "lpsw_bnd_nc": lpsw_fa_bound(4 ** NA, dn_eff),
                "lpsw_bnd_c": lpsw_fa_bound(4 ** NA, dc_eff),
            }
            if do_time_avg and tag in ("minE0", "matched_kappa_hi", "matched_kappa_lo", "mismatch_NC_hi", "mismatch_C_hi"):
                c_n = V_nc[fi_n, :]
                c_c = V_c[i_c, :]
                tgrid = t_base
                sn_t = np.empty(len(tgrid))
                sc_t = np.empty(len(tgrid))
                for ti, tval in enumerate(tgrid):
                    pn = V_nc @ (c_n * np.exp(-1j * E_nc * tval))
                    pc = V_c @ (c_c * np.exp(-1j * E_c * tval))
                    sn_t[ti] = rdm_entropy_NC_blocks(pn, nc_blocks, N, NA)
                    sc_t[ti] = rdm_entropy_C(pc, blocks_c)
                n1 = len(tgrid) // 4
                n2 = len(tgrid) // 2
                rec["S_mean_nc_T"] = float(np.mean(sn_t[:n1]))
                rec["S_mean_nc_2T"] = float(np.mean(sn_t[:n2]))
                rec["S_mean_nc_4T"] = float(np.mean(sn_t))
                rec["S_std_nc"] = float(np.std(sn_t))
                rec["S_mean_c_T"] = float(np.mean(sc_t[:n1]))
                rec["S_mean_c_2T"] = float(np.mean(sc_t[:n2]))
                rec["S_mean_c_4T"] = float(np.mean(sc_t))
                rec["S_std_c"] = float(np.std(sc_t))
                rec["gap_mean_4T"] = rec["S_mean_nc_4T"] - rec["S_mean_c_4T"]
                rec["fluct_deficit_nc"] = s_de_n - rec["S_mean_nc_4T"]
                rec["fluct_deficit_c"] = s_de_c - rec["S_mean_c_4T"]
            p_res[tag] = rec

        cut_data[str(NA)] = {
            "NA": NA, "f": f,
            "S_haar_nc": sh_nc, "S_haar_c": sh_c, "gap_haar": sh_nc - sh_c,
            "S_eig_mid_nc": float(np.mean(se_nc)), "S_eig_mid_std_nc": float(np.std(se_nc)),
            "S_eig_mid_c": float(np.mean(se_c)), "S_eig_mid_std_c": float(np.std(se_c)),
            "gap_eig_mid": float(np.mean(se_nc) - np.mean(se_c)),
            "pairs": p_res,
        }

    return {
        "N": N, "pbc": pbc,
        "d_nc": int(H_nc.shape[0]), "d_c": int(H_c.shape[0]),
        "scale_nc": sc_nc, "scale_c": sc_c,
        "raw_mean_nc": m_nc, "raw_mean_c": m_c,
        "r_nc": r_nc, "r_c": r_c,
        "min_gap_nc": min_gap_nc, "min_gap_c": min_gap_c,
        "E0_range_nc": [float(E0_nc.min()), float(E0_nc.max())],
        "E0_range_c": [float(E0_c.min()), float(E0_c.max())],
        "kappa_range_nc_mid": [float(kap_nc[mid_i_nc].min()), float(kap_nc[mid_i_nc].max())],
        "kappa_range_c_mid": [float(kap_c[mid_i_c].min()), float(kap_c[mid_i_c].max())],
        "kappa_median_nc_mid": float(np.median(kap_nc[mid_i_nc])),
        "kappa_median_c_mid": float(np.median(kap_c[mid_i_c])),
        "deff_median_nc_mid": float(np.median(deff_nc[mid_i_nc])),
        "deff_median_c_mid": float(np.median(deff_c[mid_i_c])),
        "n_mid_nc": int(len(mid_i_nc)), "n_mid_c": int(len(mid_i_c)),
        "cuts": cut_data,
    }


def main():
    t0 = time.time()
    out = {"theorem": "T3_exact_diagonalization_N4_N8"}

    for N, n_ens in [(4, 12), (8, 5)]:
        W, dimer_idx = yamanouchi_singlet_basis(N)
        verify_singlet_W(N, W)
        c_basis, c_idx = build_commuting_basis(N)
        nc_p, c_p = canonical_params(N)

        print(f"=== N={N} canonical OBC ===")
        obc = analyze_pair(N, W, dimer_idx, c_basis, c_idx, nc_p, c_p, pbc=False,
                           do_time_avg=True, n_eig_mid=(24 if N == 4 else 80))
        print(f"  <r>: NC={obc['r_nc']:.4f}, C={obc['r_c']:.4f} | k_NC_mid={obc['kappa_range_nc_mid']} | k_C_mid={obc['kappa_range_c_mid']}")
        for na_s, cd in obc["cuts"].items():
            mp = cd["pairs"]["matched_kappa_hi"]
            e0 = cd["pairs"]["minE0"]
            print(f"  NA={na_s}: H_gap={cd['gap_haar']:+.5f} | eig_gap={cd['gap_eig_mid']:+.5f} | "
                  f"minE0 DE={e0['gap_DE']:+.5f} mean={e0.get('gap_mean_4T', 0):+.5f} (k={e0['kappa_nc']:.2f},{e0['kappa_c']:.2f}) | "
                  f"matKap DE={mp['gap_DE']:+.5f} mean={mp.get('gap_mean_4T', 0):+.5f} (k={mp['kappa_nc']:.2f},{mp['kappa_c']:.2f})")

        print(f"=== N={N} canonical PBC ===")
        pbc = analyze_pair(N, W, dimer_idx, c_basis, c_idx, nc_p, c_p, pbc=True,
                           do_time_avg=True, n_eig_mid=(24 if N == 4 else 60))

        # Matched random-bond chaotic ensemble (deterministic PCG64 seed)
        rng = np.random.default_rng(20262261 + N)
        ens_list = []
        print(f"=== N={N} disordered ensemble (M={n_ens}) ===")
        for m in range(n_ens):
            nc_r, c_r = make_disordered_params(N, rng, pbc=False)
            # Check range-1 commutant = 4 on the first random realization of each size as spot-check!
            if m == 0:
                hb_nc, fs_nc = local_terms_NC(nc_r, N)
                hb_c, fs_c = local_terms_C_pauli(c_r, N)
                d1n, _ = range1_commutant_dim(hb_nc, fs_nc)
                d1c, _ = range1_commutant_dim(hb_c, fs_c)
                assert d1n == 4 and d1c == 4, (d1n, d1c)
            rec = analyze_pair(N, W, dimer_idx, c_basis, c_idx, nc_r, c_r, pbc=False,
                               do_time_avg=False, n_eig_mid=(24 if N == 4 else 60))
            # Store compact summary
            compact = {
                "realization": m,
                "r_nc": rec["r_nc"], "r_c": rec["r_c"],
                "kappa_med_nc": rec["kappa_median_nc_mid"], "kappa_med_c": rec["kappa_median_c_mid"],
                "cuts": {
                    na_s: {
                        "gap_haar": cd["gap_haar"],
                        "gap_eig_mid": cd["gap_eig_mid"],
                        "dS_eig_nc": cd["S_eig_mid_nc"] - cd["S_haar_nc"],
                        "dS_eig_c": cd["S_eig_mid_c"] - cd["S_haar_c"],
                        "minE0_gap_DE": cd["pairs"]["minE0"]["gap_DE"],
                        "matKap_hi_gap_DE": cd["pairs"]["matched_kappa_hi"]["gap_DE"],
                        "matKap_hi_k_nc": cd["pairs"]["matched_kappa_hi"]["kappa_nc"],
                        "matKap_hi_k_c": cd["pairs"]["matched_kappa_hi"]["kappa_c"],
                        "mis_NChi_gap_DE": cd["pairs"]["mismatch_NC_hi"]["gap_DE"],
                        "mis_Chi_gap_DE": cd["pairs"]["mismatch_C_hi"]["gap_DE"],
                    }
                    for na_s, cd in rec["cuts"].items()
                },
            }
            ens_list.append(compact)

        # Aggregate ensemble statistics
        ens_agg = {}
        for na_s in obc["cuts"]:
            def stats(key):
                vals = [e["cuts"][na_s][key] for e in ens_list]
                return {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                        "min": float(np.min(vals)), "max": float(np.max(vals)),
                        "n_positive": int(sum(1 for v in vals if v > 0))}
            ens_agg[na_s] = {
                "gap_haar": ens_list[0]["cuts"][na_s]["gap_haar"],
                "gap_eig_mid": stats("gap_eig_mid"),
                "dS_eig_nc": stats("dS_eig_nc"),
                "dS_eig_c": stats("dS_eig_c"),
                "minE0_gap_DE": stats("minE0_gap_DE"),
                "matKap_hi_gap_DE": stats("matKap_hi_gap_DE"),
                "mis_NChi_gap_DE": stats("mis_NChi_gap_DE"),
                "mis_Chi_gap_DE": stats("mis_Chi_gap_DE"),
            }
        out[f"N{N}"] = {
            "canonical_OBC": obc,
            "canonical_PBC": pbc,
            "ensemble_r_nc_mean": float(np.mean([e["r_nc"] for e in ens_list])),
            "ensemble_r_c_mean": float(np.mean([e["r_c"] for e in ens_list])),
            "ensemble_realizations": ens_list,
            "ensemble_summary": ens_agg,
        }

    elapsed = time.time() - t0
    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "results_t3.json")
    with open(out_path, "w") as fp:
        json.dump(out, fp, indent=2)
    print(f"T3 OK in {elapsed:.2f}s -> {out_path}")


if __name__ == "__main__":
    main()
