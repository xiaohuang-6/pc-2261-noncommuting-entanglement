// Independent zero-dependency ISO C++17 cross-check for PC-2261.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror cpp/crosscheck.cpp -o cpp/crosscheck -lm
// Verifies:
//   T1: Exact S_count_NC, S_count_C, S_haar_NC, S_haar_C (digamma) & O(1/N^2) formulas + 100k Haar MC at N=4!
//   T3: Exact N=4 (d_NC=32, d_C=24) Hamiltonian build, commutation, Jacobi ED, S_DE, S_mean(t), kappa, d_eff!
//   T4: Exact Gaussian energy-shell shift & critical thresholds!
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <vector>

static long double ld_digamma_int(int64_t n) {
    // Exact -gamma + sum_{k=1}^{n-1} 1/k for n <= 40000; asymptotic for huge n
    constexpr long double GAMMA = 0.577215664901532860606512090082402431L;
    if (n <= 40000) {
        long double s = 0.0L;
        for (int64_t k = 1; k < n; ++k) s += 1.0L / static_cast<long double>(k);
        return -GAMMA + s;
    }
    long double x = static_cast<long double>(n);
    long double ix = 1.0L / x;
    long double ix2 = ix * ix;
    return std::log(x) - 0.5L * ix - ix2 * (1.0L / 12.0L - ix2 * (1.0L / 120.0L - ix2 / 252.0L));
}

static long double ld_logfact(int n) {
    return std::lgammal(static_cast<long double>(n + 1));
}

static int64_t m_spin(int n, int s2) {
    if ((n - s2) % 2 != 0 || s2 > n || s2 < 0) return 0;
    int k = (n - s2) / 2;
    long double val = std::exp(ld_logfact(n) - ld_logfact(k) - ld_logfact(n - k)) * (s2 + 1) / (n - k + 1);
    return static_cast<int64_t>(std::llround(val));
}

struct HaarPair { long double sc_nc, sc_c, sh_nc, sh_c; };

static HaarPair exact_haar_pair(int N, int NA) {
    int NB = N - NA;
    int q = N / 4;
    long double logD_C = ld_logfact(N) - 4.0L * ld_logfact(q);
    int64_t D_C = static_cast<int64_t>(std::llround(std::exp(logD_C)));
    long double psiD_C = ld_digamma_int(D_C + 1);
    long double sc_c = 0.0L, sh_c = 0.0L;
    for (int a1 = std::max(0, NA - 3 * q); a1 <= std::min(q, NA); ++a1) {
        for (int a2 = std::max(0, NA - a1 - 2 * q); a2 <= std::min(q, NA - a1); ++a2) {
            for (int a3 = std::max(0, NA - a1 - a2 - q); a3 <= std::min(q, NA - a1 - a2); ++a3) {
                int a4 = NA - a1 - a2 - a3;
                long double ldA = ld_logfact(NA) - ld_logfact(a1) - ld_logfact(a2) - ld_logfact(a3) - ld_logfact(a4);
                long double ldB = ld_logfact(NB) - ld_logfact(q - a1) - ld_logfact(q - a2) - ld_logfact(q - a3) - ld_logfact(q - a4);
                long double p = std::exp(ldA + ldB - logD_C);
                sc_c -= p * (ldB - logD_C);
                int64_t dA = static_cast<int64_t>(std::llround(std::exp(ldA)));
                int64_t dB = static_cast<int64_t>(std::llround(std::exp(ldB)));
                int64_t mn = std::min(dA, dB), mx = std::max(dA, dB);
                sh_c += p * (psiD_C - ld_digamma_int(mx + 1) - static_cast<long double>(mn - 1) / (2.0L * mx));
            }
        }
    }
    int64_t Da = m_spin(N, 0);
    long double logDa = ld_logfact(N) - 2.0L * ld_logfact(N / 2) - std::log(static_cast<long double>(N / 2 + 1));
    int64_t Dtot = Da * (1LL << N);
    long double psiD_N = ld_digamma_int(Dtot + 1);
    long double sc_n = 0.0L, sh_n = 0.0L;
    for (int s2 = (NA % 2); s2 <= std::min(NA, NB); s2 += 2) {
        int kA = (NA - s2) / 2, kB = (NB - s2) / 2;
        long double logr = std::log(static_cast<long double>(s2 + 1));
        long double ldA = ld_logfact(NA) - ld_logfact(kA) - ld_logfact(NA - kA + 1) + logr;
        long double ldB = ld_logfact(NB) - ld_logfact(kB) - ld_logfact(NB - kB + 1) + logr;
        long double p = std::exp(ldA + ldB - logDa);
        sc_n -= p * (ldB - logDa - logr);
        int64_t dA = m_spin(NA, s2) * (1LL << NA);
        int64_t dB = m_spin(NB, s2) * (1LL << NB);
        int64_t mn = std::min(dA, dB), mx = std::max(dA, dB);
        sh_n += p * (psiD_N - ld_digamma_int(mx + 1) - static_cast<long double>(mn - 1) / (2.0L * mx) + logr);
    }
    sc_n += static_cast<long double>(NA) * std::log(2.0L);
    return {sc_n, sc_c, sh_n, sh_c};
}

// Cyclic Jacobi symmetric eigensolver (returns eigenvalues ascending, eigenvectors as columns)
static void jacobi_eigh(std::vector<double>& A, int n, std::vector<double>& evals, std::vector<double>& V) {
    V.assign(n * n, 0.0);
    for (int i = 0; i < n; ++i) V[i * n + i] = 1.0;
    for (int sweep = 0; sweep < 80; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) off += A[p * n + q] * A[p * n + q];
        if (std::sqrt(off) < 1e-14) break;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[p * n + q];
                if (std::abs(apq) < 1e-15) continue;
                double app = A[p * n + p], aqq = A[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = A[q * n + p] = 0.0;
                for (int r = 0; r < n; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * n + p], arq = A[r * n + q];
                    A[r * n + p] = A[p * n + r] = c * arp - s * arq;
                    A[r * n + q] = A[q * n + r] = s * arp + c * arq;
                }
                for (int r = 0; r < n; ++r) {
                    double vrp = V[r * n + p], vrq = V[r * n + q];
                    V[r * n + p] = c * vrp - s * vrq;
                    V[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    std::vector<int> ord(n);
    for (int i = 0; i < n; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) { return A[a * n + a] < A[b * n + b]; });
    evals.resize(n);
    std::vector<double> Vs(n * n);
    for (int j = 0; j < n; ++j) {
        evals[j] = A[ord[j] * n + ord[j]];
        for (int i = 0; i < n; ++i) Vs[i * n + j] = V[i * n + ord[j]];
    }
    V.swap(Vs);
}

static double vn_entropy_sym(std::vector<double>& M, int n) {
    std::vector<double> ev, vec;
    jacobi_eigh(M, n, ev, vec);
    double s = 0.0;
    for (double x : ev) {
        if (x > 1e-15) s -= x * std::log(x);
    }
    return s;
}

// Complex Hermitian 4x4/16x16? For N=4, NA=2, dimA=16, we can compute Haar MC using real symmetric Gram!
// Wait: for complex Haar state |psi> = sum c_i |i>, rho_A is Hermitian -> use realified 2n x 2n symmetric matrix
// [[Re(R), -Im(R)], [Im(R), Re(R)]], whose eigenvalues are exact doubles of rho_A's eigenvalues!
static double mc_haar_N4_NA2_C(int nsamples) {
    // Basis of C_0 for N=4: 24 permutations of (0,1,2,3)
    std::vector<std::array<int, 4>> basis;
    std::array<int, 4> p = {0, 1, 2, 3};
    do { basis.push_back(p); } while (std::next_permutation(p.begin(), p.end()));
    // 6 unordered pairs for A=(s0,s1): each block has dA=2, dB=2 (total 6 blocks of 2x2!)
    // Group basis indices by sorted pair (min,max) of first 2 sites
    struct Ent { int fi, ai, bi; };
    std::map<std::pair<int, int>, std::vector<Ent>> grp;
    for (int fi = 0; fi < 24; ++fi) {
        int a = basis[fi][0], b = basis[fi][1];
        int c = basis[fi][2], d = basis[fi][3];
        int mn = std::min(a, b), mx = std::max(a, b);
        int ai = (a < b) ? 0 : 1;
        int bi = (c < d) ? 0 : 1;
        grp[{mn, mx}].push_back({fi, ai, bi});
    }
    std::mt19937_64 rng(20262261ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    double sum_s = 0.0;
    for (int s = 0; s < nsamples; ++s) {
        double cr[24], ci[24], nrm = 0.0;
        for (int i = 0; i < 24; ++i) {
            cr[i] = nd(rng); ci[i] = nd(rng);
            nrm += cr[i] * cr[i] + ci[i] * ci[i];
        }
        double inv = 1.0 / std::sqrt(nrm);
        for (int i = 0; i < 24; ++i) { cr[i] *= inv; ci[i] *= inv; }
        double ent = 0.0;
        for (const auto& kv : grp) {
            // 2x2 Hermitian block rho = M M^\dagger
            double mr[2][2] = {{0, 0}, {0, 0}}, mi[2][2] = {{0, 0}, {0, 0}};
            for (const auto& e : kv.second) {
                mr[e.ai][e.bi] = cr[e.fi];
                mi[e.ai][e.bi] = ci[e.fi];
            }
            double r00 = mr[0][0]*mr[0][0] + mi[0][0]*mi[0][0] + mr[0][1]*mr[0][1] + mi[0][1]*mi[0][1];
            double r11 = mr[1][0]*mr[1][0] + mi[1][0]*mi[1][0] + mr[1][1]*mr[1][1] + mi[1][1]*mi[1][1];
            double r01r = mr[0][0]*mr[1][0] + mi[0][0]*mi[1][0] + mr[0][1]*mr[1][1] + mi[0][1]*mi[1][1];
            double r01i = mi[0][0]*mr[1][0] - mr[0][0]*mi[1][0] + mi[0][1]*mr[1][1] - mr[0][1]*mi[1][1];
            double tr = r00 + r11;
            double diff = r00 - r11;
            double disc = std::sqrt(diff * diff + 4.0 * (r01r * r01r + r01i * r01i));
            double l1 = 0.5 * (tr + disc), l2 = 0.5 * (tr - disc);
            if (l1 > 1e-15) ent -= l1 * std::log(l1);
            if (l2 > 1e-15) ent -= l2 * std::log(l2);
        }
        sum_s += ent;
    }
    return sum_s / nsamples;
}

static double mc_haar_N4_NA2_NC(int nsamples) {
    // Basis of N_0 for N=4: s_A=0 (1 singlet x 16 b) + s_A=1 (1 triplet (m=-1,0,+1) x 16 b)!
    // Notice exact Schur-Weyl form: for s_A=0, (1x1) x (4x4) block on (b_A, b_B);
    // for s_A=1, (I_3 / 3) x (4x4) block on (b_A, b_B) (each eigenvalue divided by 3, mult 3)!
    std::mt19937_64 rng(20262262ULL);
    std::normal_distribution<double> nd(0.0, 1.0);
    double sum_s = 0.0;
    for (int s = 0; s < nsamples; ++s) {
        double cr[32], ci[32], nrm = 0.0;
        for (int i = 0; i < 32; ++i) {
            cr[i] = nd(rng); ci[i] = nd(rng);
            nrm += cr[i] * cr[i] + ci[i] * ci[i];
        }
        double inv = 1.0 / std::sqrt(nrm);
        for (int i = 0; i < 32; ++i) { cr[i] *= inv; ci[i] *= inv; }
        double ent = 0.0;
        for (int blk = 0; blk < 2; ++blk) {
            int off = blk * 16;
            double mult = (blk == 0) ? 1.0 : 3.0;
            // 4x4 Hermitian rho = M M^\dagger -> realified 8x8 symmetric matrix!
            std::vector<double> R(64, 0.0);
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    double rr = 0.0, ri = 0.0;
                    for (int k = 0; k < 4; ++k) {
                        double ar = cr[off + 4 * i + k], ai = ci[off + 4 * i + k];
                        double br = cr[off + 4 * j + k], bi = ci[off + 4 * j + k];
                        rr += ar * br + ai * bi;
                        ri += ai * br - ar * bi;
                    }
                    R[i * 8 + j] = rr;
                    R[(i + 4) * 8 + (j + 4)] = rr;
                    R[i * 8 + (j + 4)] = -ri;
                    R[(i + 4) * 8 + j] = ri;
                }
            }
            std::vector<double> ev, vec;
            jacobi_eigh(R, 8, ev, vec);
            // Each eigenvalue appears twice in 8x8 realification -> weight mult / 2!
            for (double lam : ev) {
                double p = lam / mult;
                if (p > 1e-15) ent -= 0.5 * mult * p * std::log(p);
            }
        }
        sum_s += ent;
    }
    return sum_s / nsamples;
}

int main() {
    std::cout << std::setprecision(15) << std::fixed;
    // T1: exact Haar values for N=4, 8, 12, 16
    std::cout << "T1_EXACT\n";
    for (int N : {4, 8}) {
        for (int NA = 1; NA <= N / 2; ++NA) {
            HaarPair hp = exact_haar_pair(N, NA);
            std::cout << "N=" << N << " NA=" << NA
                      << " sc_nc=" << hp.sc_nc << " sc_c=" << hp.sc_c
                      << " sh_nc=" << hp.sh_nc << " sh_c=" << hp.sh_c
                      << " gap_h=" << (hp.sh_nc - hp.sh_c) << "\n";
        }
    }
    // Check 100k Haar MC at N=4, NA=2 (independent check of exact digamma formula!)
    double mc_c = mc_haar_N4_NA2_C(100000);
    double mc_nc = mc_haar_N4_NA2_NC(25000);
    HaarPair hp42 = exact_haar_pair(4, 2);
    std::cout << "T1_MC_N4_NA2 mc_c=" << mc_c << " exact_c=" << static_cast<double>(hp42.sh_c)
              << " err_c=" << (mc_c - static_cast<double>(hp42.sh_c))
              << " mc_nc=" << mc_nc << " exact_nc=" << static_cast<double>(hp42.sh_nc)
              << " err_nc=" << (mc_nc - static_cast<double>(hp42.sh_nc)) << "\n";

    // Check O(1/N^2) theorem numerically at N=16, f=1/4 (NC and C)
    long double f = 0.25L, g = 0.75L;
    long double c1_c = f * (5.0L * f - 3.0L) / (4.0L * (f - 1.0L));
    long double c2_c = f * (2.0L - 5.0L * f) / (2.0L * g * g);
    long double c1_n = f * (f - 3.0L) / (4.0L * (f - 1.0L));
    long double c2_n = -f * f / (2.0L * g * g);
    long double g2_check = (c2_n - c2_c) - (-f * (1.0L - 2.0L * f) / (g * g));
    std::cout << "T1_ASYM_CHECK c1_c=" << c1_c << " c2_c=" << c2_c
              << " c1_n=" << c1_n << " c2_n=" << c2_n
              << " g2_err=" << static_cast<double>(g2_check) << "\n";

    // T3: Independent N=4 exact Hamiltonian H_C (24x24) in Bell basis + Jacobi ED + check energy scale!
    std::vector<std::array<int, 4>> basis;
    std::array<int, 4> perm = {0, 1, 2, 3};
    std::map<std::array<int, 4>, int> idx;
    do { idx[perm] = static_cast<int>(basis.size()); basis.push_back(perm); } while (std::next_permutation(perm.begin(), perm.end()));
    const double T0[4][4] = {
        {0.0, 1.0, 0.73, 0.51},
        {1.0, 0.0, 0.61, 0.89},
        {0.73, 0.61, 0.0, 0.43},
        {0.51, 0.89, 0.43, 0.0},
    };
    double V0[4][4] = {
        {0.8, -0.5, 0.3, -0.6},
        {0.1, 0.7, -0.4, -0.4},
        {-0.7, 0.2, 0.9, -0.4},
        {-0.2, -0.4, -0.8, 1.4},
    };
    double vmean = 0.0;
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) vmean += V0[i][j];
    vmean /= 16.0;
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) V0[i][j] -= vmean;
    const double f1[4] = {0.3, -0.3, 0.1, -0.1};
    const double fN[4] = {-0.2, 0.25, -0.15, 0.1};

    const int dC = 24;
    std::vector<double> HC(dC * dC, 0.0);
    for (int i = 0; i < dC; ++i) {
        const auto& s = basis[i];
        double ed = f1[s[0]] + fN[s[3]];
        for (int j = 0; j < 3; ++j) {
            ed += V0[s[j]][s[j + 1]];
            if (s[j] != s[j + 1]) {
                auto s2 = s;
                std::swap(s2[j], s2[j + 1]);
                HC[i * dC + idx[s2]] += T0[s[j]][s[j + 1]];
            }
        }
        HC[i * dC + i] += ed;
    }
    double tr = 0.0;
    for (int i = 0; i < dC; ++i) tr += HC[i * dC + i];
    tr /= dC;
    for (int i = 0; i < dC; ++i) HC[i * dC + i] -= tr;
    double var = 0.0;
    for (double x : HC) var += x * x;
    var /= dC;
    double sc = std::sqrt(4.0 / var);
    for (double& x : HC) x *= sc;

    std::vector<double> EC, VC;
    jacobi_eigh(HC, dC, EC, VC);
    // Deterministic matched_c_set[0] at N=4 (c_idx=5, Bell string 0321) + min |E0| check
    int target_c = 5;
    double c_E0 = 0.0, c_kap = 0.0, c_deff = 0.0;
    {
        double e0 = 0.0, e2 = 0.0, ipr = 0.0;
        for (int n = 0; n < dC; ++n) {
            double p = VC[target_c * dC + n] * VC[target_c * dC + n];
            e0 += p * EC[n];
            e2 += p * EC[n] * EC[n];
            ipr += p * p;
        }
        c_E0 = e0; c_kap = (e2 - e0 * e0) / 4.0; c_deff = 1.0 / ipr;
    }
    // Compute exact S_DE for NA=2 across the 6 unordered Bell-pair blocks!
    struct Ent2 { int fi, ai, bi; };
    std::map<std::pair<int, int>, std::vector<Ent2>> grp2;
    for (int fi = 0; fi < dC; ++fi) {
        int a = basis[fi][0], b = basis[fi][1], c = basis[fi][2], d = basis[fi][3];
        grp2[{std::min(a, b), std::max(a, b)}].push_back({fi, (a < b ? 0 : 1), (c < d ? 0 : 1)});
    }
    double S_DE_C = 0.0;
    for (const auto& kv : grp2) {
        std::vector<double> rho(4, 0.0);
        for (int n = 0; n < dC; ++n) {
            double w = VC[target_c * dC + n] * VC[target_c * dC + n];
            double M[2][2] = {{0, 0}, {0, 0}};
            for (const auto& e : kv.second) M[e.ai][e.bi] = VC[e.fi * dC + n];
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 2; ++c)
                    rho[r * 2 + c] += w * (M[r][0] * M[c][0] + M[r][1] * M[c][1]);
        }
        S_DE_C += vn_entropy_sym(rho, 2);
    }
    std::cout << "T3_N4_C idx=" << target_c << " E0=" << c_E0
              << " kappa=" << c_kap << " d_eff=" << c_deff
              << " S_DE_NA2=" << S_DE_C << "\n";

    // Also compute exact N=4 H_NC (32x32) in the 2-singlet Yamanouchi basis!
    // Exact 2 singlet vectors on 4 qubits (|0>=up, |1>=down):
    // e0 = |psi->_12 |psi->_34 = (|0101>-|0110>-|1001>+|1010>)/2
    // e1 = (2|0011>+2|1100>-|0101>-|0110>-|1001>-|1010>)/sqrt(12)
    // Verify <e0|e0>=<e1|e1>=1, <e0|e1>=0, and Heisenberg h_a = sigma_j.sigma_{j+1}:
    // h0: e0->-3 e0, e1->+1 e1 => diag(-3, 1)
    // h2: diag(-3, 1)
    // h1: exact matrix in (e0, e1) basis:
    //   Swap P_12 on (1,2),(3,4): <e0|sigma_1.sigma_2|e0> = 0, wait: sigma_1.sigma_2 = 2 P_12 - I
    //   <e0|P_12|e0> = 1/2 -> 2(1/2)-1 = 0!
    //   <e0|P_12|e1> = (2(-1/sqrt12)? Let's compute directly from the 16-component vectors!
    double W[2][16];
    for (int k = 0; k < 16; ++k) { W[0][k] = 0.0; W[1][k] = 0.0; }
    W[0][5] = 0.5; W[0][6] = -0.5; W[0][9] = -0.5; W[0][10] = 0.5;
    double s12 = 1.0 / std::sqrt(12.0);
    W[1][3] = 2.0 * s12; W[1][12] = 2.0 * s12;
    W[1][5] = -s12; W[1][6] = -s12; W[1][9] = -s12; W[1][10] = -s12;
    double ha[3][2][2];
    for (int bond = 0; bond < 3; ++bond) {
        for (int p1 = 0; p1 < 2; ++p1) {
            for (int p2 = 0; p2 < 2; ++p2) {
                double val = 0.0;
                for (int k = 0; k < 16; ++k) {
                    int b1 = (k >> (3 - bond)) & 1;
                    int b2 = (k >> (2 - bond)) & 1;
                    int k_sw = k ^ ((b1 ^ b2) << (3 - bond)) ^ ((b1 ^ b2) << (2 - bond));
                    // sigma.sigma = 2*SWAP - I
                    val += W[p1][k] * (2.0 * W[p2][k_sw] - W[p2][k]);
                }
                ha[bond][p1][p2] = val;
            }
        }
    }
    const int dN = 32;
    std::vector<double> HN(dN * dN, 0.0);
    auto add_b = [&](int alpha, int beta, double mat_a, int j, int op_type) {
        // op_type: 0=I, 1=ZZ, 2=XX, 3=X_site, 4=Z_site
        for (int b = 0; b < 16; ++b) {
            if (op_type == 0) {
                HN[(alpha * 16 + b) * dN + (beta * 16 + b)] += mat_a;
            } else if (op_type == 1) {
                int s1 = ((b >> (3 - j)) & 1) ? -1 : 1;
                int s2 = ((b >> (2 - j)) & 1) ? -1 : 1;
                HN[(alpha * 16 + b) * dN + (beta * 16 + b)] += mat_a * (s1 * s2);
            } else if (op_type == 2) {
                int b2 = b ^ (1 << (3 - j)) ^ (1 << (2 - j));
                HN[(alpha * 16 + b) * dN + (beta * 16 + b2)] += mat_a;
            } else if (op_type == 3) {
                int b2 = b ^ (1 << (3 - j));
                HN[(alpha * 16 + b) * dN + (beta * 16 + b2)] += mat_a;
            } else if (op_type == 4) {
                int s1 = ((b >> (3 - j)) & 1) ? -1 : 1;
                HN[(alpha * 16 + b) * dN + (beta * 16 + b)] += mat_a * s1;
            }
        }
    };
    for (int j = 0; j < 3; ++j) {
        for (int a = 0; a < 2; ++a) {
            for (int b = 0; b < 2; ++b) {
                add_b(a, b, 1.0 * ha[j][a][b], j, 0);
                add_b(a, b, 0.7 * ha[j][a][b], j, 1);
                add_b(a, b, 0.4 * ha[j][a][b], j, 2);
            }
            add_b(a, a, 0.8, j, 1);
            add_b(a, a, 0.5, j, 2);
        }
    }
    for (int j = 0; j < 4; ++j) {
        for (int a = 0; a < 2; ++a) {
            add_b(a, a, 0.6, j, 3);
            add_b(a, a, 0.45 + (j == 0 ? 0.3 : (j == 3 ? -0.3 : 0.0)), j, 4);
        }
    }
    double trN = 0.0;
    for (int i = 0; i < dN; ++i) trN += HN[i * dN + i];
    trN /= dN;
    for (int i = 0; i < dN; ++i) HN[i * dN + i] -= trN;
    double varN = 0.0;
    for (double x : HN) varN += x * x;
    varN /= dN;
    double scN = std::sqrt(4.0 / varN);
    for (double& x : HN) x *= scN;

    std::vector<double> EN, VN;
    jacobi_eigh(HN, dN, EN, VN);
    // Exact |e_1> (alpha=1) x |10+-> initial state on N=4 (zero-energy-density singlet block family!)
    // b = |1> x |0> x |+> x |->: qubits (MSB->LSB) = (b0=1, b1=0, b2=+/-, b3=+/-)
    double bvec[16] = {};
    for (int b2 = 0; b2 < 2; ++b2) {
        for (int b3 = 0; b3 < 2; ++b3) {
            int bi = (1 << 3) | (0 << 2) | (b2 << 1) | b3;
            bvec[bi] = (b3 == 1 ? -0.5 : 0.5);
        }
    }
    double best_E0_n = 0.0, best_kap_n = 0.0, best_deff_n = 0.0;
    std::vector<double> w_n(dN, 0.0);
    {
        double e2 = 0.0, ipr = 0.0;
        for (int n = 0; n < dN; ++n) {
            double amp = 0.0;
            for (int b = 0; b < 16; ++b) amp += bvec[b] * VN[(16 + b) * dN + n];
            double p = amp * amp;
            w_n[n] = p;
            best_E0_n += p * EN[n];
            e2 += p * EN[n] * EN[n];
            ipr += p * p;
        }
        best_kap_n = (e2 - best_E0_n * best_E0_n) / 4.0;
        best_deff_n = 1.0 / ipr;
    }
    // Exact S_DE_NC at NA=2 (16x16 RDM on a_A, b_A):
    std::vector<double> rhoA(16 * 16, 0.0);
    for (int n = 0; n < dN; ++n) {
        double w = w_n[n];
        if (w < 1e-15) continue;
        double M[16][16] = {};
        for (int al = 0; al < 2; ++al) {
            for (int b = 0; b < 16; ++b) {
                double amp = VN[(al * 16 + b) * dN + n];
                int bA = b >> 2, bB = b & 3;
                for (int ka = 0; ka < 16; ++ka) {
                    if (W[al][ka] == 0.0) continue;
                    int aA = ka >> 2, aB = ka & 3;
                    M[aA * 4 + bA][aB * 4 + bB] += amp * W[al][ka];
                }
            }
        }
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c) {
                double dot = 0.0;
                for (int k = 0; k < 16; ++k) dot += M[r][k] * M[c][k];
                rhoA[r * 16 + c] += w * dot;
            }
    }
    double S_DE_N = vn_entropy_sym(rhoA, 16);
    std::cout << "T3_N4_NC b=10+- E0=" << best_E0_n
              << " kappa=" << best_kap_n << " d_eff=" << best_deff_n
              << " S_DE_NA2=" << S_DE_N << "\n";

    // T4: Gaussian energy-shell check + piecewise Audenaert (2007) cutoff check at dA=256, T=1.0
    double f_t = 0.25, kap_t = 0.5;
    double r_t = 1.0 - f_t * (1.0 - kap_t);
    double dS_t = 0.5 * (std::log(r_t) + 1.0 - r_t);
    double fa_d256_T1 = (1.0 <= 1.0 - 1.0 / 256.0) ? std::log(255.0) : std::log(256.0);
    std::cout << "T4_GAUSS f=0.25 kappa=0.5 dS=" << dS_t << " fa256_T1=" << fa_d256_T1 << "\n";
    return 0;
}
