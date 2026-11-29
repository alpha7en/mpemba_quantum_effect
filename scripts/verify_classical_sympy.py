#!/usr/bin/env python3
"""Symbolic and numerical verification suite for Section 9 and Appendix A.

Independently verifies every analytical identity, perturbation expansion,
closed-form benchmark (N=2 dimer, N=3 open trimer P_3, N=3 complete triangle K_3),
no-go theorem, and stochastic waveguide isomorphism in the manuscript.

Physical convention: hopping J = 1/2, working point gamma = 0.1 (gamma/J = 0.2);
code parameter J_code = 2 * J_phys = 1.0 in qdyn_research.liouvillian.

Run from repository root:
    python scripts/verify_classical_sympy.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import sympy as sp
from scipy.linalg import eig, eigh, expm
from scipy.optimize import brentq
from scipy.special import xlogy


# ---------------------------------------------------------------------------
# Standalone analytical helpers (pure numpy/scipy/sympy)
# ---------------------------------------------------------------------------

def build_liouvillian_col(tau: np.ndarray, J_phys: float, gamma: float) -> np.ndarray:
    """Build column-major Liouvillian L = i J (I x tau - tau x I) - gamma Q (main.tex Eq. 6)."""
    tau = np.asarray(tau, dtype=np.complex128)
    N = tau.shape[0]
    I_N = np.eye(N, dtype=np.complex128)
    L_coh = 1j * J_phys * (np.kron(I_N, tau) - np.kron(tau, I_N))
    q_diag = np.ones(N * N, dtype=np.float64)
    q_diag[np.arange(N) * (N + 1)] = 0.0
    L_D = -gamma * np.diag(q_diag)
    return L_coh + L_D


def graph_laplacian(tau: np.ndarray) -> np.ndarray:
    """Combinatorial graph Laplacian L_G = Z - tau."""
    tau = np.asarray(tau, dtype=np.float64)
    return np.diag(tau.sum(axis=1)) - tau


def vn_entropy(rho: np.ndarray) -> float:
    """von Neumann entropy S_vN(rho) = -Tr(rho log rho) using natural log."""
    rho_h = 0.5 * (rho + rho.conj().T)
    evals = np.linalg.eigvalsh(rho_h)
    evals = np.clip(evals, 0.0, None)
    evals = evals[evals > 1e-15]
    return float(-np.sum(evals * np.log(evals)))


def shannon_entropy(p: np.ndarray) -> float:
    """Shannon entropy H_Sh(P) = -sum_i P_i log P_i."""
    p = np.asarray(p, dtype=np.float64)
    p = np.clip(p, 0.0, None)
    return float(-np.sum(xlogy(p, p)))


def rel_entropy_uniform(rho: np.ndarray) -> float:
    """D(rho) = log(N) - S_vN(rho)."""
    return float(np.log(rho.shape[0]) - vn_entropy(rho))


def kl_uniform(p: np.ndarray) -> float:
    """D_pop(P) = D_cl(P) = log(N) - H_Sh(P)."""
    p = np.asarray(p, dtype=np.float64)
    return float(np.log(len(p)) - shannon_entropy(p))


def rel_entropy_pair(rho: np.ndarray, eta: np.ndarray) -> float:
    """S_rel(rho || eta) = Tr(rho (log rho - log eta)) for full-rank Hermitian states."""
    rho_h = 0.5 * (rho + rho.conj().T)
    eta_h = 0.5 * (eta + eta.conj().T)
    er, vr = np.linalg.eigh(rho_h)
    ee, ve = np.linalg.eigh(eta_h)
    assert np.all(er > 1e-14) and np.all(ee > 1e-14), "States must be full-rank"
    log_rho = (vr * np.log(er)) @ vr.conj().T
    log_eta = (ve * np.log(ee)) @ ve.conj().T
    return float(np.trace(rho_h @ (log_rho - log_eta)).real)


def sym_liouvillian(tau: sp.Matrix, J: sp.Symbol, gamma: sp.Symbol) -> sp.Matrix:
    """Symbolic column-major Liouvillian L = i J (I x tau - tau x I) - gamma Q."""
    N = tau.shape[0]
    I_N = sp.eye(N)
    L_coh = sp.I * J * (sp.kronecker_product(I_N, tau) - sp.kronecker_product(tau, I_N))
    q_diag = [sp.Integer(0) if i == j else -gamma for j in range(N) for i in range(N)]
    return L_coh + sp.diag(*q_diag)


# ---------------------------------------------------------------------------
# Test 1: Single-photon Hamiltonian, Lindblad form, trace/positivity, purity,
#         and exact parity with qdyn_research (`J_code = 2 * J_phys`)
# ---------------------------------------------------------------------------

def test_01_single_photon_lindblad_and_code_parity() -> None:
    J, gamma = sp.symbols("J gamma", positive=True)
    N = 3
    # Generic 3x3 symmetric adjacency matrix
    t12, t13, t23 = sp.symbols("t12 t13 t23", real=True)
    tau = sp.Matrix([[0, t12, t13], [t12, 0, t23], [t13, t23, 0]])
    # Eq. (1): H = -(J/2) sum_{i,j} tau_{ij} (|i><j| + |j><i|) in single-photon basis
    H_from_eq1 = sp.zeros(N, N)
    for i in range(N):
        for j in range(N):
            E_ij = sp.zeros(N, N)
            E_ij[i, j] = 1
            H_from_eq1 += -J / 2 * tau[i, j] * (E_ij + E_ij.T)
    assert sp.simplify(H_from_eq1 - (-J * tau)) == sp.zeros(N, N)

    # Generic 3x3 Hermitian density matrix
    p1, p2, p3 = sp.symbols("p1 p2 p3", real=True)
    a12, b12, a13, b13, a23, b23 = sp.symbols("a12 b12 a13 b13 a23 b23", real=True)
    rho = sp.Matrix([
        [p1, a12 + sp.I * b12, a13 + sp.I * b13],
        [a12 - sp.I * b12, p2, a23 + sp.I * b23],
        [a13 - sp.I * b13, a23 - sp.I * b23, p3],
    ])
    # Full Lindblad RHS from Eq. (2)
    rhs_eq2 = -sp.I * (H_from_eq1 * rho - rho * H_from_eq1)
    for k in range(N):
        P_k = sp.zeros(N, N)
        P_k[k, k] = 1
        rhs_eq2 += gamma * (P_k * rho * P_k - sp.Rational(1, 2) * (P_k * rho + rho * P_k))

    # Element-wise Eq. (3)
    rhs_eq3 = sp.zeros(N, N)
    for k in range(N):
        for l in range(N):
            coh = sp.I * J * sum(tau[k, m] * rho[m, l] - rho[k, m] * tau[m, l] for m in range(N))
            diss = -gamma * (0 if k == l else 1) * rho[k, l]
            rhs_eq3[k, l] = coh + diss

    assert sp.simplify(rhs_eq2 - rhs_eq3) == sp.zeros(N, N)
    # Trace preservation
    assert sp.simplify(rhs_eq3.trace()) == 0
    # Hermiticity preservation
    assert sp.simplify(rhs_eq3 - rhs_eq3.H) == sp.zeros(N, N)
    # Exact purity decay: d/dt Tr(rho^2) = 2 Tr(rho * drho/dt) = -2 gamma sum_{k!=l} |rho_{kl}|^2
    d_purity = sp.simplify(2 * (rho * rhs_eq3).trace())
    expected_d_purity = -2 * gamma * sum(
        sp.Abs(rho[k, l]) ** 2 for k in range(N) for l in range(N) if k != l
    )
    assert sp.simplify(sp.expand(d_purity - expected_d_purity)) == 0
    # Maximally mixed state is stationary
    rho_S = sp.eye(N) / N
    rhs_S = sp.I * J * (tau * rho_S - rho_S * tau) - gamma * (rho_S - sp.diag(*[rho_S[i, i] for i in range(N)]))
    assert sp.simplify(rhs_S) == sp.zeros(N, N)

    # Parity with src/qdyn_research/liouvillian.py (J_code = 2 * J_phys)
    code_src = Path(__file__).resolve().parent.parent / "src"
    if code_src.exists():
        sys.path.insert(0, str(code_src))
        from qdyn_research.liouvillian import build_liouvillian_dense

        tau_num = np.array([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 0]], dtype=float)
        L_phys = build_liouvillian_col(tau_num, J_phys=0.5, gamma=0.1)
        L_code = build_liouvillian_dense(tau_num, J=1.0, gamma=0.1)
        assert np.max(np.abs(L_phys - L_code)) < 1e-15, "qdyn_research J_code=2*J_phys parity failed"

    # Positivity & trace preservation numerical check across times
    tau_paw = np.array([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 0]], dtype=float)
    L_paw = build_liouvillian_col(tau_paw, J_phys=0.5, gamma=0.1)
    psi0 = np.array([0.5, 0.5j, -0.5, 0.5 * np.exp(0.3j)], dtype=np.complex128)
    psi0 /= np.linalg.norm(psi0)
    rho0 = np.outer(psi0, psi0.conj())
    for t in [0.1, 1.0, 5.0, 25.0]:
        rho_t = (expm(L_paw * t) @ rho0.reshape(-1, order="F")).reshape((4, 4), order="F")
        assert abs(np.trace(rho_t) - 1.0) < 1e-13
        assert np.max(np.abs(rho_t - rho_t.conj().T)) < 1e-13
        assert np.min(np.linalg.eigvalsh(0.5 * (rho_t + rho_t.conj().T))) > -1e-13

    print("[PASS] test_01_single_photon_lindblad_and_code_parity")


# ---------------------------------------------------------------------------
# Test 2: Vectorization conventions (Column-major Eq. 6 vs Row-major)
# ---------------------------------------------------------------------------

def test_02_vectorization_parity_col_vs_row() -> None:
    J, gamma = sp.symbols("J gamma", positive=True)
    t12, t13, t23 = sp.symbols("t12 t13 t23", real=True)
    tau = sp.Matrix([[0, t12, t13], [t12, 0, t23], [t13, t23, 0]])
    L_col = sym_liouvillian(tau, J, gamma)

    X = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"x{i}{j}"))
    # Column-major vec_F(X)
    vec_F = sp.Matrix([X[i, j] for j in range(3) for i in range(3)])
    LX_mat = sp.I * J * (tau * X - X * tau) - gamma * (X - sp.diag(X[0, 0], X[1, 1], X[2, 2]))
    vec_F_LX = sp.Matrix([LX_mat[i, j] for j in range(3) for i in range(3)])
    assert sp.simplify(L_col * vec_F - vec_F_LX) == sp.zeros(9, 1)

    # Row-major vec_C(X) = vec_F(X^T); check Mat_C(L_col * vec_C(X)) = (L(X^T))^T = L_{-J}(X)
    vec_C = sp.Matrix([X[i, j] for i in range(3) for j in range(3)])
    res_C = L_col * vec_C
    mat_C_res = sp.Matrix(3, 3, lambda i, j: res_C[3 * i + j])
    L_minusJ_X = -sp.I * J * (tau * X - X * tau) - gamma * (X - sp.diag(X[0, 0], X[1, 1], X[2, 2]))
    assert sp.simplify(mat_C_res - L_minusJ_X) == sp.zeros(3, 3)

    # Numerical check: identical D(t) and populations for real-symmetric rho(0),
    # but potentially DIFFERENT rho(t) and D(t) for complex rho(0) on non-bipartite graph!
    tau_paw = np.array([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 0]], dtype=float)
    L_num = build_liouvillian_col(tau_paw, J_phys=0.5, gamma=0.1)
    U = expm(L_num * 2.0)

    # Real symmetric coherent state (like Manuscript State 5)
    psi_real = np.array([1.0, 1.0, 0.0, 1.0]) / np.sqrt(3.0)
    rho_real = np.outer(psi_real, psi_real)
    rho_F = (U @ rho_real.reshape(-1, order="F")).reshape((4, 4), order="F")
    rho_C = (U @ rho_real.reshape(-1, order="C")).reshape((4, 4), order="C")
    assert np.max(np.abs(rho_C - rho_F.conj())) < 1e-14
    assert np.max(np.abs(np.diag(rho_C).real - np.diag(rho_F).real)) < 1e-14
    assert abs(rel_entropy_uniform(rho_C) - rel_entropy_uniform(rho_F)) < 1e-14

    # Complex initial state on non-bipartite Paw graph (broken time-reversal on triangle!)
    psi_cplx = np.array([1.0, np.exp(1j * 1.1), np.exp(-1j * 0.4), 0.3])
    psi_cplx /= np.linalg.norm(psi_cplx)
    rho_cplx = np.outer(psi_cplx, psi_cplx.conj())
    rho_cF = (U @ rho_cplx.reshape(-1, order="F")).reshape((4, 4), order="F")
    rho_cC = (U @ rho_cplx.reshape(-1, order="C")).reshape((4, 4), order="C")
    pop_diff = np.max(np.abs(np.diag(rho_cC).real - np.diag(rho_cF).real))
    assert pop_diff > 1e-2, f"Expected population difference for complex state on non-bipartite graph, got {pop_diff}"

    print(f"[PASS] test_02_vectorization_parity_col_vs_row (complex non-bipartite pop diff = {pop_diff:.4f})")


# ---------------------------------------------------------------------------
# Test 3: Tier 1 Stochastic Coupled-Waveguide Isomorphism (Stratonovich -> Ito
#         and Bosonic Heisenberg-Adjoint One-Body Correlation Matrix)
# ---------------------------------------------------------------------------

def test_03_tier1_stochastic_waveguide_isomorphism() -> None:
    # 1. Exact Stratonovich-to-Ito algebra for d alpha_k = i J sum_m tau_{km} alpha_m dt - i sigma alpha_k o dW_k
    sigma, gamma, J = sp.symbols("sigma gamma J", positive=True)
    # Stratonovich drift: (1/2) b_k (d b_k / d alpha_k) with b_k = -i sigma alpha_k
    alpha_k, alpha_l_conj = sp.symbols("alpha_k alpha_l_conj")
    b_k = -sp.I * sigma * alpha_k
    drift_k = sp.Rational(1, 2) * b_k * sp.diff(b_k, alpha_k)
    assert sp.simplify(drift_k - (-sigma**2 / 2 * alpha_k)) == 0

    # Ito product rule for d(alpha_k alpha_l^*) noise terms:
    # drift_k * alpha_l^* + alpha_k * drift_l^* + (b_k)(b_l^*) delta_{kl}
    delta_kl = sp.Symbol("delta_kl")
    noise_rate = (-sigma**2 / 2) + (-sigma**2 / 2) + (-sp.I * sigma) * (sp.I * sigma) * delta_kl
    assert sp.simplify(noise_rate - (-sigma**2 * (1 - delta_kl))) == 0
    # Matching Manuscript Eq. (3) requires sigma^2 = gamma (i.e. E[xi_k(t) xi_l(t')] = gamma delta_{kl} delta(t-t'))!
    assert sp.simplify(noise_rate.subs(sigma**2, gamma) - (-gamma * (1 - delta_kl))) == 0
    # Single-realization norm conservation: for k=l (delta_kl=1), noise_rate = 0 and linear noise vanishes!
    assert sp.simplify(noise_rate.subs(delta_kl, 1)) == 0

    # 2. Exact Bosonic Heisenberg-adjoint one-body correlation check on truncated 2-photon Fock space (N=2 sites)
    # Basis for N_phot=2 on 2 sites: |2,0>, |1,1>, |0,2> (dim 3)
    # a_1^\dagger a_1 = diag(2,1,0), a_2^\dagger a_2 = diag(0,1,2)
    # a_1^\dagger a_2 = [[0, sqrt(2), 0], [0, 0, sqrt(2)], [0, 0, 0]]
    n1 = sp.diag(2, 1, 0)
    n2 = sp.diag(0, 1, 2)
    a1d_a2 = sp.Matrix([[0, sp.sqrt(2), 0], [0, 0, sp.sqrt(2)], [0, 0, 0]])
    a2d_a1 = a1d_a2.T
    H_2ph = -J * (a1d_a2 + a2d_a1)
    ops = {(0, 0): n1, (0, 1): a2d_a1, (1, 0): a1d_a2, (1, 1): n2}  # g_{kl} = <a_l^\dagger a_k>
    tau_2 = sp.Matrix([[0, 1], [1, 0]])
    for k in range(2):
        for l in range(2):
            O_kl = ops[(k, l)]
            # Adjoint Lindbladian: i[H, O] - (gamma/2) sum_r [n_r, [n_r, O]]
            adj_L = sp.I * (H_2ph * O_kl - O_kl * H_2ph)
            for n_r in (n1, n2):
                comm1 = n_r * O_kl - O_kl * n_r
                comm2 = n_r * comm1 - comm1 * n_r
                adj_L += -gamma / 2 * comm2
            expected_adj = (
                sp.I * J * sum(
                    (tau_2[k, m] * ops[(m, l)] - ops[(k, m)] * tau_2[m, l] for m in range(2)),
                    sp.zeros(3, 3),
                )
                - gamma * (0 if k == l else 1) * ops[(k, l)]
            )
            assert sp.simplify(adj_L - expected_adj) == sp.zeros(3, 3)

    # 3. Numerical Monte Carlo verification of Stratonovich waveguide SDE on 3-site P_3
    tau_p3 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
    J_val, gamma_val, T = 0.5, 0.35, 1.5
    L_p3 = build_liouvillian_col(tau_p3, J_val, gamma_val)
    alpha0 = np.array([np.sqrt(0.5), np.sqrt(0.3) * np.exp(0.7j), np.sqrt(0.2) * np.exp(-0.4j)])
    rho0 = np.outer(alpha0, alpha0.conj())
    rho_exact = (expm(L_p3 * T) @ rho0.reshape(-1, order="F")).reshape((3, 3), order="F")

    rng = np.random.default_rng(20261129)
    n_traj, n_steps = 25000, 200
    dt = T / n_steps
    U_half = expm(1j * J_val * tau_p3 * (dt / 2.0))

    def run_mc(D_noise: float) -> tuple[np.ndarray, float]:
        psi = np.tile(alpha0, (n_traj, 1))
        sig = math.sqrt(D_noise * dt)
        for _ in range(n_steps):
            psi = psi @ U_half.T
            dphi = rng.normal(0.0, sig, size=(n_traj, 3))
            psi *= np.exp(-1j * dphi)
            psi = psi @ U_half.T
        # Check exact single-realization norm conservation
        norm_err = float(np.max(np.abs(np.sum(np.abs(psi) ** 2, axis=1) - 1.0)))
        C_mat = (psi.T @ psi.conj()) / n_traj
        return C_mat, norm_err

    C_gamma, norm_err = run_mc(gamma_val)
    C_2gamma, _ = run_mc(2.0 * gamma_val)
    err_gamma = float(np.max(np.abs(C_gamma - rho_exact)))
    err_2gamma = float(np.max(np.abs(C_2gamma - rho_exact)))
    assert norm_err < 1e-13
    assert err_gamma < 0.012, f"MC mismatch for D_noise=gamma: {err_gamma}"
    assert err_2gamma > 0.05, f"Expected D_noise=2*gamma to fail clearly, got {err_2gamma}"

    print(
        f"[PASS] test_03_tier1_stochastic_waveguide_isomorphism "
        f"(MC err[gamma]={err_gamma:.4f} vs err[2*gamma]={err_2gamma:.4f}, norm_err={norm_err:.1e})"
    )


# ---------------------------------------------------------------------------
# Test 4: Tier 2 Strong-Dephasing Reduction, Schur Complement (2nd, 3rd, 4th
#         order), General Detuned Rate W_kl, Regular Square Lattice & B1/B3
# ---------------------------------------------------------------------------

def test_04_tier2_strong_dephasing_schur_complement() -> None:
    J, gamma = sp.symbols("J gamma", positive=True)
    # 1. General detuned + weighted transition rate W_{kl}
    eps_k, eps_l, H_r, H_i = sp.symbols("eps_k eps_l H_r H_i", real=True)
    H_kl = H_r + sp.I * H_i
    H_lk = H_r - sp.I * H_i
    # Quasi-steady off-diagonal: rho_{lk} = -i H_{lk} (P_k - P_l) / (gamma + i (eps_l - eps_k))
    # Contribution to dP_k/dt: -i (H_{kl} rho_{lk} - rho_{kl} H_{lk}) = 2 Im(H_{kl} rho_{lk})
    term = H_kl * (-sp.I * H_lk) / (gamma + sp.I * (eps_l - eps_k))
    # Multiply by (P_k - P_l) = -(P_l - P_k), so rate multiplying (P_l - P_k) is -2 Im(term)
    W_kl = sp.simplify(-2 * sp.im(term))
    W_expected = 2 * gamma * (H_r**2 + H_i**2) / (gamma**2 + (eps_k - eps_l) ** 2)
    assert sp.simplify(W_kl - W_expected) == 0
    # Specialize to manuscript: eps_k = eps_l = 0, H_kl = -J tau_{kl}
    assert sp.simplify(W_expected.subs({eps_k: 0, eps_l: 0, H_i: 0, H_r: -J}) - 2 * J**2 / gamma) == 0

    # 2. Symbolic Schur complement through O(J^4 / gamma^3) on generic 3-node weighted symmetric graph
    t12, t13, t23 = sp.symbols("t12 t13 t23", real=True)
    tau = sp.Matrix([[0, t12, t13], [t12, 0, t23], [t13, t23, 0]])
    N = 3
    I_N = sp.eye(N)
    L_coh = sp.I * J * (sp.kronecker_product(I_N, tau) - sp.kronecker_product(tau, I_N))
    P_emb = sp.zeros(N * N, N)
    for i in range(N):
        P_emb[i * (N + 1), i] = 1
    P_proj = P_emb * P_emb.T
    Q_proj = sp.eye(N * N) - P_proj
    A = Q_proj * L_coh * Q_proj

    # Block identities: P L_coh P = 0, M_2 = -2 J^2 L_G^{(w)}, M_3 = 0, M_5 = 0
    assert sp.simplify(P_emb.T * L_coh * P_emb) == sp.zeros(N, N)
    M2 = sp.simplify(P_emb.T * L_coh * Q_proj * L_coh * P_emb)
    tau_sq = sp.Matrix(N, N, lambda i, j: tau[i, j] ** 2)
    L_G_w = sp.diag(*[sum(tau_sq[i, j] for j in range(N)) for i in range(N)]) - tau_sq
    assert sp.simplify(M2 - (-2 * J**2 * L_G_w)) == sp.zeros(N, N)

    M3 = sp.simplify(P_emb.T * L_coh * A * L_coh * P_emb)
    assert M3 == sp.zeros(N, N), "O(J^3/gamma^2) term must vanish identically!"

    M5 = sp.simplify(P_emb.T * L_coh * (A**3) * L_coh * P_emb)
    assert M5 == sp.zeros(N, N), "O(J^5/gamma^4) term must vanish identically!"

    # Positive semi-definiteness identity M4 = (A L_coh P)^H (A L_coh P)
    M4 = sp.simplify(P_emb.T * L_coh * (A**2) * L_coh * P_emb)
    B_op = A * L_coh * P_emb
    assert sp.simplify(M4 - B_op.H * B_op) == sp.zeros(N, N)
    # Detailed balance / uniform equilibrium preserved at 4th order: M4 * 1 = 0
    ones = sp.ones(N, 1)
    assert sp.simplify(M4 * ones) == sp.zeros(N, 1)

    # 3. Numerical O(gamma^-5) convergence check on graphs with BOTH signs of 4th-order shift!
    test_graphs = {
        "K2": np.array([[0, 1], [1, 0]], float),
        "P3": np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float),
        "K3": np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float),
        "Paw": np.array([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 0]], float),
        "P6": np.diag(np.ones(5), 1) + np.diag(np.ones(5), -1),
        "PawTail6": np.array([
            [0, 1, 1, 0, 0, 0],
            [1, 0, 1, 0, 0, 0],
            [1, 1, 0, 1, 0, 0],
            [0, 0, 1, 0, 1, 0],
            [0, 0, 0, 1, 0, 1],
            [0, 0, 0, 0, 1, 0],
        ], float),
    }
    J_val, gamma_large = 0.5, 60.0
    signs_seen = set()
    for name, tau_g in test_graphs.items():
        Ng = tau_g.shape[0]
        I_g = np.eye(Ng)
        Lcoh_g = 1j * J_val * (np.kron(I_g, tau_g) - np.kron(tau_g, I_g))
        P_e = np.zeros((Ng * Ng, Ng))
        for i in range(Ng):
            P_e[i * (Ng + 1), i] = 1.0
        Q_g = np.eye(Ng * Ng) - P_e @ P_e.T
        A_g = Q_g @ Lcoh_g @ Q_g
        M4_g = (P_e.T @ Lcoh_g @ A_g @ A_g @ Lcoh_g @ P_e).real
        LG_g = graph_laplacian(tau_g)
        mus, phis = eigh(LG_g)
        mu1, phi1 = mus[1], phis[:, 1]
        c4_tot = float(phi1 @ M4_g @ phi1 - 4.0 * J_val**4 * mu1**2)
        signs_seen.add("pos" if c4_tot > 0 else "neg")

        errs_4th = []
        for g_test in (60.0, 120.0):
            ev = eig(Lcoh_g - g_test * Q_g, right=False)
            ev = ev[np.argsort(-ev.real)]
            lam1_ex = float(ev[1].real)
            lam1_2 = -2.0 * J_val**2 * mu1 / g_test
            lam1_4 = lam1_2 + c4_tot / g_test**3
            err2 = abs(lam1_ex - lam1_2)
            err4 = abs(lam1_ex - lam1_4)
            assert err4 < 1e-2 * err2, f"4th order failed on {name}: err2={err2}, err4={err4}"
            errs_4th.append(err4)
        # Doubling gamma must reduce O(gamma^-5) residual by ~2^5 = 32x
        assert errs_4th[0] / errs_4th[1] > 30.0, f"Expected O(gamma^-5) scaling on {name}: {errs_4th}"
    assert signs_seen == {"pos", "neg"}, "Expected both signs of 4th-order Schur correction"

    # 4. Regular square lattice Laplacian spectrum & even vs odd center darkening
    for n in (5, 6):
        L_path = graph_laplacian(np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1))
        L_grid = np.kron(L_path, np.eye(n)) + np.kron(np.eye(n), L_path)
        mus, phis = eigh(L_grid)
        analytic_mus = sorted(
            2.0 - 2.0 * math.cos(math.pi * a / n) + 2.0 - 2.0 * math.cos(math.pi * b / n)
            for a in range(n) for b in range(n)
        )
        assert np.allclose(mus, analytic_mus, atol=1e-12)
        # First nonzero eigenvalue is 2-fold degenerate
        slow_mask = np.isclose(mus, mus[1], atol=1e-10)
        assert int(np.sum(slow_mask)) == 2
        U_slow = phis[:, slow_mask]
        B_slow = np.sum(U_slow**2, axis=1).reshape(n, n)
        if n == 5:
            # Odd n: exact center node (2,2) is completely dark to entire slow sector
            assert B_slow[2, 2] < 1e-25
        else:
            # Even n: single central node (2,2) is NOT dark, but equal 4-center mixture IS dark
            assert B_slow[2, 2] > 1e-3
            P_4center = np.zeros((n, n))
            P_4center[2:4, 2:4] = 0.25
            A_slow = float(np.linalg.norm(U_slow.T @ P_4center.ravel()) ** 2)
            assert A_slow < 1e-25

    # 5. Fiedler degree bound & B1 rewiring non-monotonicity counterexample (K_{1,3} -> P_4)
    tau_star = np.array([[0, 1, 1, 1], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], float)
    tau_p4 = np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0]], float)
    mu1_star = float(eigh(graph_laplacian(tau_star), eigvals_only=True)[1])
    mu1_p4 = float(eigh(graph_laplacian(tau_p4), eigvals_only=True)[1])
    assert abs(mu1_star - 1.0) < 1e-13
    assert abs(mu1_p4 - (2.0 - math.sqrt(2.0))) < 1e-13
    assert mu1_p4 < mu1_star  # Single valid rewiring strictly lowers algebraic connectivity (B1!)
    # Fiedler bound mu1 <= N/(N-1) * z_min
    for tau_g in test_graphs.values():
        Ng = tau_g.shape[0]
        z_min = float(np.min(tau_g.sum(axis=1)))
        mu1_g = float(eigh(graph_laplacian(tau_g), eigvals_only=True)[1])
        assert mu1_g <= (Ng / (Ng - 1.0)) * z_min + 1e-12

    # 6. Strict gamma-invariance of t*_cl / t_cl = mu_1 * s* (enforcing B3)
    LG_p3 = graph_laplacian(test_graphs["P3"])
    mus_p3, phis_p3 = eigh(LG_p3)
    P_hot = np.array([0.0, 1.0, 0.0])
    P_cold = np.array([0.5, 0.5, 0.0])

    def diff_kl(s_val: float) -> float:
        p_h = phis_p3 @ (np.exp(-mus_p3 * s_val) * (phis_p3.T @ P_hot))
        p_c = phis_p3 @ (np.exp(-mus_p3 * s_val) * (phis_p3.T @ P_cold))
        return kl_uniform(p_h) - kl_uniform(p_c)

    s_star = brentq(diff_kl, 1e-9, 5.0, xtol=1e-14)
    ratios = []
    for gamma_t in [0.1, 1.0, 10.0, 50.0]:
        kappa = 2.0 * J_val**2 / gamma_t
        t_cl = 1.0 / (kappa * mus_p3[1])
        t_star_cl = s_star / kappa
        ratios.append(t_star_cl / t_cl)
    assert max(ratios) - min(ratios) < 1e-14

    print(
        f"[PASS] test_04_tier2_strong_dephasing_schur_complement "
        f"(K1,3->P4: mu1 {mu1_star:.3f}->{mu1_p4:.4f}; P3 classical s*={s_star:.6f})"
    )


# ---------------------------------------------------------------------------
# Test 5: Exact Structural Identities of L (L^T=L, Rate Ceiling, Trace Sum
#         Rule, Petermann K_k, Real-Mode Decomposition, B(k,i) & Oblique Pi)
# ---------------------------------------------------------------------------

def test_05_structural_identities_complex_symmetry_petermann() -> None:
    J, gamma = sp.symbols("J gamma", positive=True)
    t12, t13, t23 = sp.symbols("t12 t13 t23", real=True)
    tau_sym = sp.Matrix([[0, t12, t13], [t12, 0, t23], [t13, t23, 0]])
    L_sym = sym_liouvillian(tau_sym, J, gamma)

    # Complex symmetry L^T = L (yet non-Hermitian for J != 0)
    assert sp.simplify(L_sym.T - L_sym) == sp.zeros(9, 9)
    assert sp.simplify(L_sym.H - L_sym) != sp.zeros(9, 9)
    # Exact trace sum rule: Tr(L) = -gamma * N * (N - 1)
    assert sp.simplify(L_sym.trace() - (-gamma * 3 * 2)) == 0

    # Numerical checks on 5-node asymmetric connected graph (simple non-degenerate spectrum)
    tau_5 = np.array([
        [0, 1, 1, 0, 0],
        [1, 0, 1, 1, 0],
        [1, 1, 0, 0, 1],
        [0, 1, 0, 0, 1],
        [0, 0, 1, 1, 0],
    ], float)
    N = 5
    J_val, gamma_val = 0.5, 0.25
    L = build_liouvillian_col(tau_5, J_val, gamma_val)
    assert np.max(np.abs(L.T - L)) == 0.0

    # Trace sum rule check
    evals, lvecs, rvecs = eig(L, left=True, right=True)
    mean_rate = -np.sum(evals.real) / (N * N - 1)
    assert abs(mean_rate - gamma_val * N / (N + 1)) < 1e-13

    # Numerical range bounds: Re(lam) = -gamma ||Q v||^2 in [-gamma, 0], |Im(lam)| <= J (theta_max - theta_min)
    thetas = eigh(tau_5, eigvals_only=True)
    im_bound = J_val * (thetas[-1] - thetas[0])
    q_mask = np.ones(N * N)
    diag_idx = np.arange(N) * (N + 1)
    q_mask[diag_idx] = 0.0

    max_rate_err = 0.0
    max_im_err = 0.0
    max_B_err = 0.0
    max_real_K_err = 0.0
    for k, lam in enumerate(evals):
        v = rvecs[:, k]
        v = v / np.linalg.norm(v)
        R = v.reshape((N, N), order="F")
        # Exact rate-coherence identity
        re_pred = -gamma_val * float(np.sum(q_mask * np.abs(v) ** 2))
        max_rate_err = max(max_rate_err, abs(lam.real - re_pred))
        assert -gamma_val - 1e-12 <= lam.real <= 1e-12
        # Exact imaginary identity
        im_pred = float((J_val * np.trace(R.conj().T @ (tau_5 @ R - R @ tau_5))).real)
        max_im_err = max(max_im_err, abs(lam.imag - im_pred))
        assert abs(lam.imag) <= im_bound + 1e-12

        # Simple non-stationary mode checks
        if abs(lam) < 1e-10:
            continue
        if np.sum(np.isclose(evals, lam, rtol=1e-7, atol=1e-9)) != 1:
            continue
        w = lvecs[:, k]
        # Generic biorthogonal excitability vs complex-symmetric Petermann formula
        B_generic = np.abs(w[diag_idx].conj() / np.vdot(w, v)) ** 2
        vTv = np.dot(v, v)
        K_k = 1.0 / (abs(vTv) ** 2)
        assert K_k >= 1.0 - 1e-12
        B_sym = K_k * (np.abs(v[diag_idx]) ** 2)
        max_B_err = max(max_B_err, float(np.max(np.abs(B_generic - B_sym))))

        # Real-mode Hermitian decomposition R = A + i B => v^T v = 1 - 2 ||B||_F^2
        if abs(lam.imag) < 1e-10:
            # Make R Hermitian by fixing global phase from a nonzero diagonal or max-abs entry
            idx_max = int(np.argmax(np.abs(np.diag(R))))
            if abs(R[idx_max, idx_max]) > 1e-8:
                phase = R[idx_max, idx_max] / abs(R[idx_max, idx_max])
                R_h = R / phase
                assert np.max(np.abs(R_h - R_h.conj().T)) < 1e-10
                A_part = R_h.real
                B_part = R_h.imag
                v_h = R_h.reshape(-1, order="F")
                vTv_h = np.dot(v_h, v_h)
                expected_vTv = 1.0 - 2.0 * float(np.sum(B_part**2))
                max_real_K_err = max(max_real_K_err, abs(vTv_h - expected_vTv))
                # Projection coefficients c_k(|i><i|) must be strictly real!
                c_diag = np.diag(R_h) / vTv_h
                assert np.max(np.abs(c_diag.imag)) < 1e-10

    assert max_rate_err < 1e-13
    assert max_im_err < 1e-13
    assert max_B_err < 1e-12
    assert max_real_K_err < 1e-12

    # Basis-invariant oblique spectral projector Pi_lam = V (V^T V)^{-1} V^T on degenerate K_3
    tau_k3 = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)
    L_k3 = build_liouvillian_col(tau_k3, J_phys=0.5, gamma=0.5)
    ev3, rv3 = eig(L_k3)
    # Pick the 2-fold degenerate slowest real eigenvalue
    real_non0 = [i for i, z in enumerate(ev3) if abs(z) > 1e-8 and abs(z.imag) < 1e-8]
    slow_val = max(ev3[i].real for i in real_non0)
    deg_idx = [i for i in real_non0 if abs(ev3[i].real - slow_val) < 1e-7]
    assert len(deg_idx) == 2
    V = rv3[:, deg_idx]
    Pi_1 = V @ np.linalg.inv(V.T @ V) @ V.T
    # Random invertible complex basis rotation S
    S = np.array([[1.2 + 0.3j, -0.7 + 0.5j], [0.4 - 0.8j, 1.5 + 0.2j]])
    V2 = V @ S
    Pi_2 = V2 @ np.linalg.inv(V2.T @ V2) @ V2.T
    assert np.max(np.abs(Pi_1 - Pi_2)) < 1e-13
    assert np.max(np.abs(Pi_1 @ Pi_1 - Pi_1)) < 1e-13  # idempotent
    assert np.max(np.abs(Pi_1 @ L_k3 - L_k3 @ Pi_1)) < 1e-13  # commutes with L

    print(
        f"[PASS] test_05_structural_identities_complex_symmetry_petermann "
        f"(rate_err={max_rate_err:.1e}, B_err={max_B_err:.1e}, real_K_err={max_real_K_err:.1e})"
    )


# ---------------------------------------------------------------------------
# Test 6: Weak-Dephasing First-Order Perturbation Theory & Bohr Degeneracies
# ---------------------------------------------------------------------------

def test_06_weak_dephasing_perturbation_theory() -> None:
    def first_order_weak_dephasing(tau: np.ndarray, J_phys: float, gamma: float) -> np.ndarray:
        N = tau.shape[0]
        thetas, U = eigh(tau)
        # Check doubly stochastic T_{ab} = sum_i u_a(i)^2 u_b(i)^2
        T_mat = (U**2).T @ (U**2)
        assert np.allclose(T_mat, T_mat.T, atol=1e-14)
        assert np.allclose(T_mat.sum(axis=1), 1.0, atol=1e-14)

        # Group all (a, b) pairs by Bohr frequency omega = J * (theta_a - theta_b)
        pairs = [(a, b, J_phys * (thetas[a] - thetas[b])) for a in range(N) for b in range(N)]
        used = [False] * len(pairs)
        pred_eigs = []
        for idx, (a, b, om) in enumerate(pairs):
            if used[idx]:
                continue
            group = []
            for jdx, (c, d, om2) in enumerate(pairs):
                if not used[jdx] and abs(om2 - om) < 1e-9:
                    used[jdx] = True
                    group.append((c, d))
            # Build Gram matrix M^(omega)
            W_cols = np.column_stack([U[:, c] * U[:, d] for (c, d) in group])
            M_om = W_cols.T @ W_cols
            g_vals = eigh(M_om, eigvals_only=True)
            assert np.all(g_vals >= -1e-12) and np.all(g_vals <= 1.0 + 1e-12)
            for g in g_vals:
                pred_eigs.append(1j * om - gamma * (1.0 - g))
        return np.array(pred_eigs)

    # 1. Asymmetric 4-node Paw graph: verify O(gamma^2) scaling of error
    tau_paw = np.array([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 0]], float)
    J_val = 0.5
    errs = []
    for gamma_val in [0.02, 0.005]:
        L = build_liouvillian_col(tau_paw, J_val, gamma_val)
        ev_ex = eig(L, right=False)
        ev_pt = first_order_weak_dephasing(tau_paw, J_val, gamma_val)
        # Match eigenvalues by nearest neighbor
        e_max = max(float(np.min(np.abs(ev_ex - z))) for z in ev_pt)
        errs.append(e_max)
    # Scaling with gamma^2: reducing gamma by 4x should reduce error by ~16x
    ratio = errs[0] / errs[1]
    assert ratio > 14.0, f"Expected O(gamma^2) ratio ~16, got {ratio:.2f}"

    # 2. Bohr-frequency degeneracy warning on P_3 (non-degenerate tau, degenerate Bohr frequency sqrt(2)*J!)
    tau_p3 = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
    p3_errs = []
    for g_small in (0.02, 0.005):
        ev_p3_ex = eig(build_liouvillian_col(tau_p3, J_val, g_small), right=False)
        ev_p3_pt = first_order_weak_dephasing(tau_p3, J_val, g_small)
        p3_errs.append(max(float(np.min(np.abs(ev_p3_ex - z))) for z in ev_p3_pt))
    assert p3_errs[0] / p3_errs[1] > 15.0 and p3_errs[1] < 1e-5
    gamma_small = 0.005
    ev_p3_ex = eig(build_liouvillian_col(tau_p3, J_val, gamma_small), right=False)
    # Verify naive non-degenerate formula (1 - T_{12}) = 3/4 is WRONG while Gram gives g=1/2 => rate 1/2!
    _, U_p3 = eigh(tau_p3)
    T_p3 = (U_p3**2).T @ (U_p3**2)
    naive_rate = gamma_small * (1.0 - T_p3[0, 1])  # 0.75 * gamma
    exact_odd_rate = 0.5 * gamma_small
    assert abs(naive_rate - 0.75 * gamma_small) < 1e-14
    # Confirm slowest oscillating mode of P3 has rate 0.5*gamma, NOT 0.75*gamma!
    osc_eigs = [z for z in ev_p3_ex if abs(abs(z.imag) - J_val * math.sqrt(2.0)) < 0.05]
    slowest_osc_rate = min(-z.real for z in osc_eigs)
    assert abs(slowest_osc_rate - exact_odd_rate) < 1e-10

    print(
        f"[PASS] test_06_weak_dephasing_perturbation_theory "
        f"(O(gamma^2) 4x-step ratio={ratio:.2f}; P3 Bohr-deg rate={slowest_osc_rate/gamma_small:.3f}*gamma vs naive 0.750)"
    )


# ---------------------------------------------------------------------------
# Test 7: Exact Closed-Form Benchmarks (Dimer K_2, Open Trimer P_3,
#         Triangle K_3) + No-Go Theorems + All-gamma Routh-Hurwitz Proof
# ---------------------------------------------------------------------------

def test_07_exact_dimer_trimer_benchmarks_and_nogo() -> None:
    J, gamma, r = sp.symbols("J gamma r", positive=True)
    lam, s = sp.symbols("lambda s")

    # ===== A. EXACT DIMER (N=2, K_2) =====
    tau_k2 = sp.Matrix([[0, 1], [1, 0]])
    L_k2 = sym_liouvillian(tau_k2, J, gamma)
    cp_k2 = sp.factor(L_k2.charpoly(lam).as_expr())
    assert sp.simplify(cp_k2 - lam * (lam + gamma) * (lam**2 + gamma * lam + 4 * J**2)) == 0

    # EP at gamma = 4J: defective Jordan block, self-orthogonal eigenvector v^T v = 0, ||A||^2 = ||B||^2 = 1/2
    L_ep = L_k2.subs(gamma, 4 * J)
    v_ep = sp.Matrix([1, sp.I, -sp.I, -1]) / 2
    assert sp.simplify(L_ep * v_ep - (-2 * J) * v_ep) == sp.zeros(4, 1)
    assert sp.simplify((v_ep.H * v_ep)[0]) == 1
    assert sp.simplify((v_ep.T * v_ep)[0]) == 0  # self-orthogonal => K = infinity!
    R_ep = sp.Matrix([[1, -sp.I], [sp.I, -1]]) / 2  # column-major Mat(v_ep)
    assert sp.simplify((R_ep.applyfunc(sp.re)).norm() ** 2 - sp.Rational(1, 2)) == 0
    assert sp.simplify((R_ep.applyfunc(sp.im)).norm() ** 2 - sp.Rational(1, 2)) == 0

    # Exact Petermann factor K_pm = 1 / |1 - (gamma / 4J)^{+-2}|
    # Verify symbolically in orthonormal (z/sqrt(2), sqrt(2)*y) block A_dim = [[0, 2J], [-2J, -gamma]]
    # Underdamped: gamma = 4 J sin(theta), Omega = 2 J cos(theta), theta in (0, pi/2)
    th = sp.Symbol("theta", real=True)
    g_u = 4 * J * sp.sin(th)
    Om_u = 2 * J * sp.cos(th)
    A_dim_u = sp.Matrix([[0, 2 * J], [-2 * J, -g_u]])
    lam_u = -g_u / 2 + sp.I * Om_u
    v_u = sp.Matrix([2 * J, lam_u])
    w_u = sp.Matrix([-2 * J, lam_u.conjugate()])  # w^H A = lam w^H
    assert sp.simplify(A_dim_u * v_u - lam_u * v_u) == sp.zeros(2, 1)
    assert sp.simplify(w_u.H * A_dim_u - lam_u * w_u.H) == sp.zeros(1, 2)
    K_u = sp.trigsimp(sp.simplify(
        (v_u.H * v_u)[0] * (w_u.H * w_u)[0] / ((w_u.H * v_u)[0] * (v_u.H * w_u)[0])
    ))
    assert sp.trigsimp(K_u - 1 / (1 - (g_u / (4 * J)) ** 2)) == 0

    # Overdamped: gamma = 4 J cosh(eta) > 4J, sqrt(gamma^2 - 16 J^2) = 4 J sinh(eta)
    eta = sp.Symbol("eta", positive=True)
    g_sub = 4 * J * sp.cosh(eta)
    sq_od = 4 * J * sp.sinh(eta)
    A_dim_o = sp.Matrix([[0, 2 * J], [-2 * J, -g_sub]])
    lam_o = (-g_sub + sq_od) / 2
    v_o = sp.Matrix([2 * J, lam_o])
    w_o = sp.Matrix([-2 * J, lam_o])
    assert sp.simplify(A_dim_o * v_o - lam_o * v_o) == sp.zeros(2, 1)
    assert sp.simplify(w_o.T * A_dim_o - lam_o * w_o.T) == sp.zeros(1, 2)
    K_o = sp.simplify((v_o.T * v_o)[0] * (w_o.T * w_o)[0] / ((w_o.T * v_o)[0] ** 2))
    assert sp.simplify(K_o - 1 / (1 - (4 * J / g_sub) ** 2)) == 0

    # Exact Dimer Strong Coherent Mpemba (|+><+| vs diagonal) & Diagonal No-Go check
    tau_k2_num = np.array([[0, 1], [1, 0]], float)
    rho_plus = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    z0 = 0.6
    rho_diag_B = np.array([[0.5 * (1 + z0), 0.0], [0.0, 0.5 * (1 - z0)]], dtype=np.complex128)
    rho_diag_A = np.array([[0.9, 0.0], [0.0, 0.1]], dtype=np.complex128)  # z_A = 0.8 > z_B = 0.6
    for g_over_J in [0.2, 1.0, 4.0, 10.0, 40.0]:
        g_v = g_over_J * 0.5
        L2 = build_liouvillian_col(tau_k2_num, 0.5, g_v)
        # Check diagonal No-Go: D(rho_diag_A(t)) > D(rho_diag_B(t)) at all sampled times
        for t in np.linspace(0.0, 20.0 / min(g_v, 1.0), 40):
            U_t = expm(L2 * t)
            rA = (U_t @ rho_diag_A.reshape(-1, order="F")).reshape((2, 2), order="F")
            rB = (U_t @ rho_diag_B.reshape(-1, order="F")).reshape((2, 2), order="F")
            assert rel_entropy_uniform(rA) >= rel_entropy_uniform(rB) - 1e-14
        # Check exact coherent solution rho_plus(t) = (I + e^{-gamma t} sigma_x)/2 and crossing with rho_diag_B
        t_late = 5.0 / g_v
        U_late = expm(L2 * t_late)
        rp = (U_late @ rho_plus.reshape(-1, order="F")).reshape((2, 2), order="F")
        rp_exact = 0.5 * (np.eye(2) + np.exp(-g_v * t_late) * np.array([[0, 1], [1, 0]]))
        assert np.max(np.abs(rp - rp_exact)) < 1e-14
        rb = (U_late @ rho_diag_B.reshape(-1, order="F")).reshape((2, 2), order="F")
        assert rel_entropy_uniform(rho_plus) > rel_entropy_uniform(rho_diag_B)
        assert rel_entropy_uniform(rp) < rel_entropy_uniform(rb)

    # ===== B. EXACT OPEN TRIMER (N=3, P_3) =====
    tau_p3 = sp.Matrix([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    L_p3 = sym_liouvillian(tau_p3, J, gamma)
    cp_p3 = sp.factor(L_p3.charpoly(lam).as_expr())
    p_odd = lam**2 + gamma * lam + 2 * J**2
    p_coh = (lam + gamma) ** 2 + 2 * J**2
    p_even = lam**3 + 2 * gamma * lam**2 + (gamma**2 + 8 * J**2) * lam + 6 * J**2 * gamma
    assert sp.simplify(cp_p3 - lam * (lam + gamma) * p_odd * p_coh * p_even) == 0

    # Discriminant of p_even is strictly negative for all gamma > 0, J > 0 (NO EP in mirror-even block!)
    disc_even = sp.factor(sp.discriminant(p_even, lam))
    # disc_even = -4 J^2 (2 gamma^4 - 61 J^2 gamma^2 + 512 J^4); complete the square in gamma^2:
    # 2 (gamma^2 - 61/4 J^2)^2 + 375/8 J^4 > 0!
    inner_even = sp.simplify(-disc_even / (4 * J**2))
    assert sp.simplify(inner_even - (2 * (gamma**2 - sp.Rational(61, 4) * J**2) ** 2 + sp.Rational(375, 8) * J**4)) == 0

    # Exact triple real-part alignment at gamma = 3 J: roots are -2J and -2J +- i sqrt(5) J
    assert sp.simplify(p_even.subs(gamma, 3 * J) - (lam + 2 * J) * ((lam + 2 * J) ** 2 + 5 * J**2)) == 0

    # Exact Routh-Hurwitz All-gamma Proof: Re(lam_even) < Re(lam_odd,+) for ALL gamma > 0, J > 0!
    # Case A: gamma <= 2 sqrt(2) J => Re(lam_odd,+) = -gamma/2
    poly_A = sp.Poly(sp.expand(p_even.subs(lam, s - gamma / 2)), s)
    a3, a2, a1, a0 = [sp.factor(c) for c in poly_A.all_coeffs()]
    assert sp.simplify(a3 - 1) == 0
    assert sp.simplify(a2 - gamma / 2) == 0
    assert sp.simplify(a1 - (32 * J**2 - gamma**2) / 4) == 0
    assert sp.simplify(a0 - gamma * (16 * J**2 - gamma**2) / 8) == 0
    assert sp.simplify(a2 * a1 - a3 * a0 - 2 * J**2 * gamma) == 0  # strictly > 0 for all gamma <= 2 sqrt(2) J!

    # Case B: gamma > 2 sqrt(2) J => r = -lam_odd,+ in (0, sqrt(2) J), gamma = r + 2 J^2 / r
    poly_B = sp.Poly(sp.expand(p_even.subs({lam: s - r, gamma: r + 2 * J**2 / r}) * r**2), s)
    b3, b2, b1, b0 = [sp.factor(c) for c in poly_B.all_coeffs()]
    assert sp.simplify(b3 - r**2) == 0
    assert sp.simplify(b2 - r * (4 * J**2 - r**2)) == 0
    assert sp.simplify(b1 - 4 * J**2 * (J**2 + r**2)) == 0
    assert sp.simplify(b0 - 2 * J**2 * r * (4 * J**2 - r**2)) == 0
    assert sp.simplify(b2 * b1 - b3 * b0 - 2 * J**2 * r * (4 * J**2 - r**2) * (2 * J**2 + r**2)) == 0
    # All b_i > 0 and b2*b1 - b3*b0 > 0 since 0 < r < sqrt(2) J < 2 J!

    # Numerical confirmation of Strong Diagonal Mpemba on P_3 across entire crossover
    tau_p3_num = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
    rho_center = np.diag([0.0, 1.0, 0.0]).astype(np.complex128)
    rho_side = np.diag([0.5, 0.5, 0.0]).astype(np.complex128)
    for g_over_J in [0.1, 0.2, 1.0, 2.0 * math.sqrt(2.0), 5.0, 20.0]:
        g_v = g_over_J * 0.5
        L3 = build_liouvillian_col(tau_p3_num, 0.5, g_v)
        # Asymptotic gap scale
        r_odd = max(np.roots([1, g_v, 2 * 0.5**2]).real)
        t_late = 6.0 / abs(r_odd)
        U_l = expm(L3 * t_late)
        rH = (U_l @ rho_center.reshape(-1, order="F")).reshape((3, 3), order="F")
        rC = (U_l @ rho_side.reshape(-1, order="F")).reshape((3, 3), order="F")
        assert rel_entropy_uniform(rho_center) > rel_entropy_uniform(rho_side)
        assert rel_entropy_uniform(rH) < rel_entropy_uniform(rC)

    # ===== C. EXACT COMPLETE TRIANGLE (N=3, K_3) & METRIC-SENSITIVITY CHECK =====
    tau_k3 = sp.Matrix([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    L_k3 = sym_liouvillian(tau_k3, J, gamma)
    cp_k3 = sp.factor(L_k3.charpoly(lam).as_expr())
    p_k3 = lam**3 + 2 * gamma * lam**2 + (gamma**2 + 9 * J**2) * lam + 6 * J**2 * gamma
    assert sp.simplify(cp_k3 - lam * (lam + gamma) ** 2 * p_k3**2) == 0
    disc_k3 = sp.factor(sp.discriminant(p_k3, lam))
    inner_k3 = sp.simplify(-disc_k3 / (12 * J**2))
    assert sp.simplify(inner_k3 - ((gamma**2 - sp.Rational(27, 2) * J**2) ** 2 + sp.Rational(243, 4) * J**4)) == 0

    # Non-spectral KL crossing on K_3 under pure depolarizing classical walk (while L1/L2 NEVER cross!)
    u3 = np.full(3, 1.0 / 3.0)
    pA = np.array([0.5, 0.5, 0.0])
    pB = np.array([0.67, 0.165, 0.165])
    assert kl_uniform(pA) > kl_uniform(pB)
    assert np.linalg.norm(pA - u3) < np.linalg.norm(pB - u3)
    # Check homogeneous norm non-crossing vs KL crossing along P(s) = u + e^{-3s} (P(0) - u)
    for s_val in [0.0, 0.2, 1.0]:
        alpha = math.exp(-3.0 * s_val)
        pA_s = u3 + alpha * (pA - u3)
        pB_s = u3 + alpha * (pB - u3)
        assert np.linalg.norm(pA_s - u3) < np.linalg.norm(pB_s - u3)  # L2 never crosses
        assert np.linalg.norm(pA_s - u3, 1) < np.linalg.norm(pB_s - u3, 1)  # L1 never crosses
    pA_late = u3 + math.exp(-3.0) * (pA - u3)
    pB_late = u3 + math.exp(-3.0) * (pB - u3)
    assert kl_uniform(pA_late) < kl_uniform(pB_late)  # KL DOES cross purely from entropy-vs-chi2 geometry!

    print("[PASS] test_07_exact_dimer_trimer_benchmarks_and_nogo")


# ---------------------------------------------------------------------------
# Test 8: Site-Basis Entropy Decomposition, Entropy Production Bound,
#         Non-Commutativity [L_coh, L_D] != 0, and Exact Fast-Layer Root u*
# ---------------------------------------------------------------------------

def test_08_entropy_split_commutator_and_fast_layer() -> None:
    J, gamma = sp.symbols("J gamma", positive=True)
    # 1. Exact commutator [L_coh, L_D] X = +gamma L_coh X for diagonal X (contrast with Moroder Davies maps!)
    t12, t13, t23 = sp.symbols("t12 t13 t23", real=True)
    p1, p2, p3 = sp.symbols("p1 p2 p3", real=True)
    tau = sp.Matrix([[0, t12, t13], [t12, 0, t23], [t13, t23, 0]])
    X_diag = sp.diag(p1, p2, p3)
    I3 = sp.eye(3)
    L_coh = sp.I * J * (sp.kronecker_product(I3, tau) - sp.kronecker_product(tau, I3))
    q_diag = [sp.Integer(0) if i == j else -gamma for j in range(3) for i in range(3)]
    L_D = sp.diag(*q_diag)
    x_vec = sp.Matrix([X_diag[i, j] for j in range(3) for i in range(3)])
    comm_val = sp.simplify((L_coh * L_D - L_D * L_coh) * x_vec)
    expected_comm = sp.simplify(gamma * L_coh * x_vec)
    assert comm_val == expected_comm
    assert comm_val != sp.zeros(9, 1)

    # 2. Numerical verification of D = D_pop + C_coh, exact dD/dt = -gamma [S_rel(rho||D_diag) + S_rel(D_diag||rho)],
    #    and explicit non-monotonicity of D_pop(P(t)) at weak dephasing!
    tau_paw = np.array([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 1], [0, 0, 1, 0]], float)
    J_val, gamma_val = 0.5, 0.1
    L_paw = build_liouvillian_col(tau_paw, J_val, gamma_val)
    # Start from a full-rank coherent state so S_rel(D_diag || rho) is finite at t > 0
    psi0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    rho0 = 0.9 * np.outer(psi0, psi0.conj()) + 0.1 * np.eye(4) / 4.0

    ts = np.linspace(0.2, 6.0, 60)
    dt_fd = 1e-6
    max_split_err = 0.0
    max_dD_err = 0.0
    D_vals = []
    Dpop_vals = []
    for t in ts:
        rho_t = (expm(L_paw * t) @ rho0.reshape(-1, order="F")).reshape((4, 4), order="F")
        rho_p = (expm(L_paw * (t + dt_fd)) @ rho0.reshape(-1, order="F")).reshape((4, 4), order="F")
        rho_m = (expm(L_paw * (t - dt_fd)) @ rho0.reshape(-1, order="F")).reshape((4, 4), order="F")

        P_t = np.diag(rho_t).real
        D_t = rel_entropy_uniform(rho_t)
        Dpop_t = kl_uniform(P_t)
        C_t = shannon_entropy(P_t) - vn_entropy(rho_t)
        assert C_t >= -1e-14
        max_split_err = max(max_split_err, abs(D_t - (Dpop_t + C_t)))

        dD_num = (rel_entropy_uniform(rho_p) - rel_entropy_uniform(rho_m)) / (2.0 * dt_fd)
        diag_rho = np.diag(P_t).astype(np.complex128)
        dD_exact = -gamma_val * (rel_entropy_pair(rho_t, diag_rho) + rel_entropy_pair(diag_rho, rho_t))
        max_dD_err = max(max_dD_err, abs(dD_num - dD_exact))
        assert dD_exact <= -gamma_val * C_t + 1e-12
        D_vals.append(D_t)
        Dpop_vals.append(Dpop_t)

    assert max_split_err < 1e-13
    assert max_dD_err < 1e-8
    assert np.all(np.diff(D_vals) <= 1e-12), "Total D(t) must be monotonically non-increasing!"
    # Check that D_pop(P(t)) actually oscillates UPWARD at weak dephasing (proving it is NOT an autonomous classical walk!)
    max_dpop_increase = float(np.max(np.diff(Dpop_vals)))
    assert max_dpop_increase > 1e-3, f"Expected coherent revival in D_pop(t), got {max_dpop_increase}"

    # 3. Exact Fast-Layer Pure-Dephasing Crossing (u = gamma * t = O(1))
    u_sym = sp.Symbol("u", positive=True)
    M_sym = sp.Symbol("M", positive=True)
    r_plus = sp.exp(-u_sym) + (1 - sp.exp(-u_sym)) / M_sym
    r_minus = (1 - sp.exp(-u_sym)) / M_sym
    S_fast_sym = -r_plus * sp.log(r_plus) - (M_sym - 1) * r_minus * sp.log(r_minus)
    # Verify exact small-u asymptotic expansion: ((M-1)/M) * u * (1 + log(M/u)) + O(u^2 log u)
    S_series = sp.series(S_fast_sym, u_sym, 0, 2).removeO()
    S_expected_lead = (M_sym - 1) / M_sym * u_sym * (1 + sp.log(M_sym / u_sym))
    assert sp.simplify(S_series - S_expected_lead) == 0

    def S_fast(u_val: float, M_val: int) -> float:
        ex = math.exp(-u_val)
        rp = ex + (1.0 - ex) / M_val
        rm = (1.0 - ex) / M_val
        return float(-xlogy(rp, rp) - (M_val - 1) * xlogy(rm, rm))

    # Manuscript regular 10x10 pair (2, 5): N=100, M=10, M_B=2
    u_star = brentq(lambda u_v: S_fast(u_v, 10) - math.log(2.0), 1e-12, 2.0, xtol=1e-15)
    u_star_sym = float(sp.nsolve(S_fast_sym.subs(M_sym, 10) - sp.log(2), u_sym, 0.16, prec=30))
    D_star = math.log(100.0) - math.log(2.0)
    assert abs(u_star - u_star_sym) < 1e-14
    assert abs(S_fast(u_star, 10) - math.log(2.0)) < 1e-14
    assert abs(D_star - math.log(50.0)) < 1e-15
    # Verify no-go when M <= M_B (e.g. M=2, M_B=2 => S_fast(u) < log 2 for all finite u > 0)
    assert S_fast(10.0, 2) < math.log(2.0)

    print(
        f"[PASS] test_08_entropy_split_commutator_and_fast_layer "
        f"(dD_err={max_dD_err:.1e}, max_Dpop_revival=+{max_dpop_increase:.4f}, u*={u_star:.10f})"
    )


# ---------------------------------------------------------------------------
# Test 9: Asymptotic Near-Equilibrium Distance (Simple Real Mode vs
#         Complex-Conjugate Pair — Exact Prefactor N|c|^2 refuting B4!)
# ---------------------------------------------------------------------------

def test_09_asymptotic_distance_real_vs_oscillating() -> None:
    # 1. Symbolic quadratic expansion D(I/N + eps * X) = (N/2) eps^2 Tr(X^2) + O(eps^3)
    eps, x1, x2 = sp.symbols("eps x1 x2", real=True)
    N_sym = sp.Integer(3)
    x3 = -(x1 + x2)  # traceless X
    D_eps = sp.log(N_sym) + sum((1 / N_sym + eps * x) * sp.log(1 / N_sym + eps * x) for x in (x1, x2, x3))
    D_ser = sp.series(D_eps, eps, 0, 3).removeO()
    assert sp.simplify(D_ser - (N_sym / 2) * eps**2 * (x1**2 + x2**2 + x3**2)) == 0

    # 2. Symbolic check of complex-conjugate pair norm:
    #    delta_rho = c e^{(a+iw)t} R + c^* e^{(a-iw)t} R^H, with ||R||_F = 1
    #    (N/2) Tr(delta_rho^2) = N e^{2at} [ |c|^2 + Re(c^2 e^{2iwt} Tr(R^2)) ]
    c_r, c_i, a_r, w_r, t_r, tr_r, tr_i = sp.symbols("c_r c_i a_r w_r t_r tr_r tr_i", real=True)
    c = c_r + sp.I * c_i
    trR2 = tr_r + sp.I * tr_i
    # Tr((z R + z^* R^H)^2) = z^2 Tr(R^2) + (z^*)^2 Tr(R^2)^* + 2 |z|^2 Tr(R R^H)
    z = c * sp.exp((a_r + sp.I * w_r) * t_r)
    zb = c.conjugate() * sp.exp((a_r - sp.I * w_r) * t_r)
    tr_sq = z**2 * trR2 + zb**2 * trR2.conjugate() + 2 * z * zb * 1  # ||R||_F^2 = 1
    D_pair = sp.simplify(sp.Rational(1, 2) * N_sym * tr_sq)
    D_pair_expected = N_sym * sp.exp(2 * a_r * t_r) * (
        (c_r**2 + c_i**2) + sp.re(c**2 * sp.exp(2 * sp.I * w_r * t_r) * trR2)
    )
    assert sp.simplify(sp.expand_complex(D_pair - D_pair_expected)) == 0

    # 3. Numerical late-time check on BOTH simple real mode (N/2 |c|^2) AND complex-conjugate pair (N |c|^2)
    # 3a. Simple real slow mode (overdamped dimer, gamma/J = 10 => gamma = 5.0)
    tau_k2_num = np.array([[0, 1], [1, 0]], float)
    L_od = build_liouvillian_col(tau_k2_num, J_phys=0.5, gamma=5.0)
    ev_od, rv_od = eig(L_od)
    non0_od = [i for i, z in enumerate(ev_od) if abs(z) > 1e-8]
    idx_r = max(non0_od, key=lambda i: ev_od[i].real)
    lam_r = ev_od[idx_r].real
    v_r = rv_od[:, idx_r] / np.linalg.norm(rv_od[:, idx_r])
    rho0_od = np.diag([1.0, 0.0]).astype(np.complex128)
    c_r = complex(np.dot(v_r, rho0_od.reshape(-1, order="F")) / np.dot(v_r, v_r))
    rho_t_od = (expm(L_od * 25.0) @ rho0_od.reshape(-1, order="F")).reshape((2, 2), order="F")
    D_ex_od = rel_entropy_uniform(rho_t_od)
    D_asymp_od = 0.5 * 2 * (abs(c_r) ** 2) * math.exp(2.0 * lam_r * 25.0)
    assert abs(D_ex_od - D_asymp_od) / D_ex_od < 1e-5

    # 3b. Complex-conjugate slow pair on underdamped dimer (gamma/J=0.2) AND underdamped P_3 (gamma/J=0.2)
    for name, tau_g, rho0, t_lo, t_hi in [
        (
            "Dimer (underdamped)",
            tau_k2_num,
            np.diag([1.0, 0.0]).astype(np.complex128),
            80.0,
            95.0,
        ),
        (
            "Trimer P3 (underdamped)",
            np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float),
            np.diag([0.8, 0.2, 0.0]).astype(np.complex128),
            135.0,
            150.0,
        ),
    ]:
        N = tau_g.shape[0]
        L = build_liouvillian_col(tau_g, J_phys=0.5, gamma=0.1)
        evals, rvecs = eig(L)
        # Identify isolated complex-conjugate slowest pair (alpha + i omega, omega > 0)
        non0 = [i for i, z in enumerate(evals) if abs(z) > 1e-8]
        alpha = max(evals[i].real for i in non0)
        cand = [i for i in non0 if abs(evals[i].real - alpha) < 1e-8 and evals[i].imag > 1e-8]
        assert len(cand) == 1, f"Expected unique slowest complex-conjugate pair on {name}"
        idx1 = cand[0]
        lam1 = evals[idx1]
        v1 = rvecs[:, idx1] / np.linalg.norm(rvecs[:, idx1])
        R1 = v1.reshape((N, N), order="F")
        # Exact projection via L^T = L
        c1 = complex(np.dot(v1, rho0.reshape(-1, order="F")) / np.dot(v1, v1))
        tr_R1_sq = complex(np.trace(R1 @ R1))
        assert abs(tr_R1_sq) < 1.0 - 1e-6, "Strict |Tr(R1^2)| < 1 must hold for non-Hermitian R1"

        # Test at late times where faster modes have decayed
        rel_errs_correct = []
        rel_errs_buggy_half = []
        for t in np.linspace(t_lo, t_hi, 16):
            rho_t = (expm(L * t) @ rho0.reshape(-1, order="F")).reshape((N, N), order="F")
            D_ex = rel_entropy_uniform(rho_t)
            D_asymp = (
                N
                * math.exp(2.0 * lam1.real * t)
                * (abs(c1) ** 2 + (c1**2 * np.exp(2j * lam1.imag * t) * tr_R1_sq).real)
            )
            D_buggy = 0.5 * N * math.exp(2.0 * lam1.real * t) * abs(c1) ** 2
            rel_errs_correct.append(abs(D_ex - D_asymp) / D_ex)
            rel_errs_buggy_half.append(abs(D_ex - D_buggy) / D_ex)
        assert max(rel_errs_correct) < 3e-3, f"Asymptotic formula mismatch on {name}: {max(rel_errs_correct)}"
        assert np.mean(rel_errs_buggy_half) > 0.35, f"Buggy N/2 formula should fail by ~50% on {name}"

    print("[PASS] test_09_asymptotic_distance_real_vs_oscillating (exact N|c|^2 prefactor verified on K2 & P3)")


def main() -> int:
    tests = [
        test_01_single_photon_lindblad_and_code_parity,
        test_02_vectorization_parity_col_vs_row,
        test_03_tier1_stochastic_waveguide_isomorphism,
        test_04_tier2_strong_dephasing_schur_complement,
        test_05_structural_identities_complex_symmetry_petermann,
        test_06_weak_dephasing_perturbation_theory,
        test_07_exact_dimer_trimer_benchmarks_and_nogo,
        test_08_entropy_split_commutator_and_fast_layer,
        test_09_asymptotic_distance_real_vs_oscillating,
    ]
    print("=" * 72)
    print("Manuscript Classical Limit Analytical Verification Suite (SymPy + SciPy)")
    print("=" * 72)
    for fn in tests:
        fn()
    print("=" * 72)
    print(f"ALL {len(tests)}/{len(tests)} VERIFICATION MODULES PASSED (EXIT 0)")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
