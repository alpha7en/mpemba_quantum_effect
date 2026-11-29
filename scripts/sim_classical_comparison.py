#!/usr/bin/env python3
"""Reproducible numerical comparison of the single-photon Lindblad lattice
model against its classical counterparts (phase-noisy coupled waveguides,
strong-dephasing combinatorial-Laplacian Markov walk, and weak-dephasing
first-order perturbation theory) for Section 9, Appendix A, Figs. 14-15,
and Tables 1-2.

Physical convention: J = 1/2, gamma = 0.1 (gamma/J = 0.2), J_code = 2*J = 1.0.

Run from repository root:
    python scripts/sim_classical_comparison.py

Writes:
    scripts/precalc/classical_comparison.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import community as community_louvain
import networkx as nx
import numpy as np
from scipy.linalg import eigh, eigvalsh, lu_factor, lu_solve
from scipy.optimize import brentq, minimize_scalar
from scipy.sparse.linalg import expm_multiply
from scipy.special import xlogy
from scipy.stats import binomtest

# ---------------------------------------------------------------------------
# Paths and fixed model constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER1_SRC = REPO_ROOT / "src"
PRECALC_DIR = REPO_ROOT / "scripts" / "precalc"
OUT_JSON = PRECALC_DIR / "classical_comparison.json"

sys.path.insert(0, str(PAPER1_SRC))

from qdyn_research.liouvillian import build_liouvillian_dense, build_liouvillian_sparse
from qdyn_research.spectral import (
    analyze_liouvillian_modes_dense,
    analyze_liouvillian_modes_rightmost,
    analyze_liouvillian_modes_sparse_robust,
)
from qdyn_research.states import (
    create_checkerboard_state,
    create_entangled_diagonal_state,
    create_four_corners_state,
    create_inner_corners_state,
    create_localized_state,
    create_mixed_diagonal_state,
    create_opposite_corners_state,
    create_top_bottom_edges_state,
)
from qdyn_research.topology import (
    generate_grid_tau,
    generate_rewired_grid_tau_guaranteed_connectivity,
)

# Physical conventions (Sec. 2 & Sec. 9)
J_PHYS = 0.5
J_CODE = 2.0 * J_PHYS  # 1.0 in qdyn_research.liouvillian
GAMMA_WORK = 0.1
GAMMA_OVER_J_WORK = GAMMA_WORK / J_PHYS  # 0.2
KAPPA_WORK = 2.0 * J_PHYS ** 2 / GAMMA_WORK  # 5.0

# Deterministic RNG seeds
SEED_WAVEGUIDE_MC = 2026
SEED_6X6_ENSEMBLE_BASE = 1000
LOUVAIN_SEED = 42


# ---------------------------------------------------------------------------
# Exact information-theoretic and spectral helpers (all order="F", natural log)
# ---------------------------------------------------------------------------
def vn_entropy(rho: np.ndarray) -> float:
    rho_h = 0.5 * (rho + rho.conj().T)
    ev = np.linalg.eigvalsh(rho_h).real
    ev = np.clip(ev, 0.0, None)
    s = ev.sum()
    if s > 0:
        ev = ev / s
    ev = ev[ev > 1e-15]
    return float(-np.sum(ev * np.log(ev)))


def shannon_entropy(probs: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, None)
    s = p.sum()
    if s > 0:
        p = p / s
    return float(-np.sum(xlogy(p, p)))


def kl_uniform_exact(probs: np.ndarray) -> np.ndarray | float:
    """Cancellation-free KL divergence D_cl(P || U) = sum_i P_i log(N P_i)
    using (1 + x) log(1 + x) - x with x = N P_i - 1, preserving accuracy down to D ~ 1e-30.
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, None)
    is_1d = p.ndim == 1
    if is_1d:
        p = p[None, :]
    p = p / np.sum(p, axis=-1, keepdims=True)
    n = p.shape[-1]
    x = n * p - 1.0
    term = np.empty_like(x)
    small = np.abs(x) < 1e-4
    xs = x[small]
    term[small] = xs * xs * (0.5 - xs / 6.0 + (xs * xs) / 12.0 - (xs ** 3) / 20.0 + (xs ** 4) / 30.0)
    other = ~small
    po = p[other]
    npo = n * po
    to = np.empty_like(po)
    zero = npo <= 0.0
    to[zero] = 1.0
    nz = ~zero
    to[nz] = npo[nz] * np.log(npo[nz]) - (npo[nz] - 1.0)
    term[other] = to
    out = np.sum(term, axis=-1) / n
    return float(out[0]) if is_1d else out


def metrics_from_rho(rho: np.ndarray) -> dict[str, float]:
    """Compute D, D_pop, C_coh, trace distance, and Hilbert-Schmidt distance to I/N."""
    n = rho.shape[0]
    rho_h = 0.5 * (rho + rho.conj().T)
    ev = np.linalg.eigvalsh(rho_h).real
    ev_pos = np.clip(ev, 0.0, None)
    ev_pos /= ev_pos.sum()
    d_qre = float(kl_uniform_exact(ev_pos))

    diag = np.clip(np.diag(rho_h).real, 0.0, None)
    diag /= diag.sum()
    d_pop = float(kl_uniform_exact(diag))
    c_coh = d_qre - d_pop
    if c_coh < -1e-11:
        raise ValueError(f"Negative coherence C_coh = {c_coh}")
    c_coh = max(0.0, c_coh)

    # Trace distance T(rho, I/N) = 0.5 ||rho - I/N||_1 and HS distance ||rho - I/N||_F
    diff_ev = ev_pos - (1.0 / n)
    t_dist = float(0.5 * np.sum(np.abs(diff_ev)))
    hs_dist = float(np.sqrt(np.sum(diff_ev ** 2)))
    return {
        "D": d_qre,
        "D_pop": d_pop,
        "C_coh": float(c_coh),
        "trace": t_dist,
        "hs": hs_dist,
    }


def classical_metrics_from_probs(probs: np.ndarray) -> dict[str, float]:
    n = len(probs)
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, None)
    p /= p.sum()
    d_cl = float(kl_uniform_exact(p))
    u = 1.0 / n
    l1 = float(0.5 * np.sum(np.abs(p - u)))
    l2 = float(np.sqrt(np.sum((p - u) ** 2)))
    return {"D_cl": d_cl, "l1": l1, "l2": l2}


def graph_laplacian_eig(tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lap = np.diag(tau.sum(axis=1)) - tau
    mu, phi = eigh(lap)
    mu[0] = 0.0
    return mu, phi


def classical_slow_sector_profile(mu: np.ndarray, phi: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Basis-invariant normalized diagonal weight of the Fiedler (mu_1) eigenspace."""
    sel = np.abs(mu - mu[1]) < tol
    sel[0] = False
    vecs = phi[:, sel]
    w = np.sum(vecs ** 2, axis=1)
    return w / np.sum(w)


def profile_cosine_overlap(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def first_order_weak_dephasing_rates(
    tau: np.ndarray, j_phys: float = J_PHYS, gamma: float = GAMMA_WORK, tol_deg: float = 1e-6
) -> tuple[float, float, float]:
    """Exact first-order degenerate perturbation theory in gamma for L = L_coh - gamma Q.

    Returns (rate_min, rate_nonosc, rate_osc) using the N x N dual-Gram identity
    spec_{!=0}(Phi^T Phi) = spec_{!=0}(Phi Phi^T).
    """
    evals, U = eigh(tau)
    n = len(evals)

    # Non-oscillating (omega = 0) degenerate subspace
    idx_a, idx_b = np.where(np.abs(evals[:, None] - evals[None, :]) < tol_deg)
    Phi0 = U[:, idx_a] * U[:, idx_b]
    G0 = Phi0 @ Phi0.T
    ev0 = eigvalsh(G0)
    g2_nonosc = float(ev0[-2])
    rate_nonosc = float(gamma * (1.0 - g2_nonosc))

    # Oscillating (omega > 0) subspaces grouped by Bohr frequency
    ia, ib = np.where(evals[:, None] - evals[None, :] >= tol_deg)
    diffs = j_phys * (evals[ia] - evals[ib])
    order = np.argsort(diffs)
    ia, ib, diffs = ia[order], ib[order], diffs[order]
    breaks = np.where(np.diff(diffs) > tol_deg)[0] + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [len(diffs)]))
    max_g_osc = 0.0
    for s, e in zip(starts, ends):
        if e - s == 1:
            g_val = float(np.sum((U[:, ia[s]] * U[:, ib[s]]) ** 2))
        else:
            Phi = U[:, ia[s:e]] * U[:, ib[s:e]]
            if e - s <= n:
                g_val = float(eigvalsh(Phi.T @ Phi)[-1])
            else:
                g_val = float(eigvalsh(Phi @ Phi.T)[-1])
        if g_val > max_g_osc:
            max_g_osc = g_val
    rate_osc = float(gamma * (1.0 - max_g_osc))
    return min(rate_nonosc, rate_osc), rate_nonosc, rate_osc


# ---------------------------------------------------------------------------
# 1. Exact N=2 dimer benchmark (Fig. 14a, 14b, CL-05)
# ---------------------------------------------------------------------------
def compute_dimer_exact() -> dict[str, Any]:
    grid_log = np.logspace(np.log10(0.05), np.log10(50.0), 220)
    near_ep = np.array([3.5, 3.7, 3.8, 3.9, 3.95, 3.98, 3.995, 4.0, 4.005, 4.02, 4.05, 4.1, 4.2, 4.3, 4.5])
    ratios = np.unique(np.concatenate([grid_log, near_ep]))
    ratios.sort()

    abs_re_plus: list[float] = []
    abs_re_minus: list[float] = []
    omega_im: list[float] = []
    weak_rate: list[float] = []
    cl_rate: list[float] = []
    petermann_K: list[float | None] = []

    for r in ratios:
        g = float(r * J_PHYS)
        weak_rate.append(0.5 * g)
        cl_rate.append(4.0 * J_PHYS ** 2 / g)
        disc = g ** 2 - 16.0 * J_PHYS ** 2
        if abs(r - 4.0) < 1e-12:
            abs_re_plus.append(0.5 * g)
            abs_re_minus.append(0.5 * g)
            omega_im.append(0.0)
            petermann_K.append(None)
        elif disc < 0.0:
            abs_re_plus.append(0.5 * g)
            abs_re_minus.append(0.5 * g)
            omega_im.append(float(0.5 * np.sqrt(-disc)))
            petermann_K.append(float(1.0 / (1.0 - (r / 4.0) ** 2)))
        else:
            sq = float(np.sqrt(disc))
            abs_re_plus.append(0.5 * (g - sq))
            abs_re_minus.append(0.5 * (g + sq))
            omega_im.append(0.0)
            petermann_K.append(float(1.0 / (1.0 - (4.0 / r) ** 2)))

    # Independent numerical spot-check against full 4x4 Liouvillian
    tau2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    max_num_err = 0.0
    for r in [0.2, 2.0, 3.8, 4.2, 6.0, 40.0]:
        g = r * J_PHYS
        L2 = build_liouvillian_dense(tau2, J_CODE, g)
        ev, vr = analyze_liouvillian_modes_dense(L2)
        nz = np.abs(ev) > 1e-12
        l1 = ev[nz][0]
        disc = g ** 2 - 16.0 * J_PHYS ** 2
        expected_re = -0.5 * g if disc < 0 else 0.5 * (-g + np.sqrt(disc))
        max_num_err = max(max_num_err, abs(l1.real - expected_re))

    return {
        "N": 2,
        "J_phys": J_PHYS,
        "gamma_ep_over_J": 4.0,
        "gamma_ep": 4.0 * J_PHYS,
        "max_rate_at_ep": 2.0 * J_PHYS,
        "laplacian_mu1": 2.0,
        "numeric_crosscheck_max_err": float(max_num_err),
        "gamma_over_J": [float(x) for x in ratios],
        "abs_re_lambda_plus": abs_re_plus,
        "abs_re_lambda_minus": abs_re_minus,
        "omega_im": omega_im,
        "weak_dephasing_rate": weak_rate,
        "classical_markov_rate": cl_rate,
        "petermann_K": petermann_K,
    }


# ---------------------------------------------------------------------------
# 2. Canonical 6x6 p=0.15 spectral crossover, frozen Sec. 8 pair, trajectories
# ---------------------------------------------------------------------------
def compute_sec8_suite() -> dict[str, Any]:
    z = np.load(PRECALC_DIR / "paper_graph_6x6_p015.npz")
    tau = z["tau"].astype(np.float64)
    n = tau.shape[0]
    hot_node = int(z["hot_idx_expected"])  # 1
    cold_nodes = [int(i) for i in z["cold_idx_expected"]]  # [17, 22, 23]
    mu, phi = graph_laplacian_eig(tau)
    mu1 = float(mu[1])
    mu_max = float(mu[-1])
    phi1 = phi[:, 1]
    fiedler_prof = phi1 ** 2

    # First-order weak-dephasing slope (1 - g) on the canonical 6x6 graph
    r_w1_unit, r_w1_no_unit, r_w1_os_unit = first_order_weak_dephasing_rates(tau, j_phys=J_PHYS, gamma=1.0)

    # Initial states (F-order)
    p_hot_0 = np.zeros(n, dtype=np.float64)
    p_hot_0[hot_node] = 1.0
    p_cold_0 = np.zeros(n, dtype=np.float64)
    for idx in cold_nodes:
        p_cold_0[idx] = 1.0 / len(cold_nodes)
    v_hot_0 = np.diag(p_hot_0).astype(np.complex128).flatten(order="F")
    v_cold_0 = np.diag(p_cold_0).astype(np.complex128).flatten(order="F")

    # 2A. Exact autonomous classical Markov walk on dimensionless time s = kappa * t
    coeff_h_cl = phi.T @ p_hot_0
    coeff_c_cl = phi.T @ p_cold_0

    def p_cl_at_s(coeff: np.ndarray, s: float) -> np.ndarray:
        p = (np.exp(-mu * s) * coeff) @ phi.T
        p = np.clip(p, 0.0, None)
        return p / p.sum()

    def d_cl_diff(s: float) -> float:
        return (
            classical_metrics_from_probs(p_cl_at_s(coeff_c_cl, s))["D_cl"]
            - classical_metrics_from_probs(p_cl_at_s(coeff_h_cl, s))["D_cl"]
        )

    def l1_cl_diff(s: float) -> float:
        return (
            classical_metrics_from_probs(p_cl_at_s(coeff_c_cl, s))["l1"]
            - classical_metrics_from_probs(p_cl_at_s(coeff_h_cl, s))["l1"]
        )

    def l2_cl_diff(s: float) -> float:
        return (
            classical_metrics_from_probs(p_cl_at_s(coeff_c_cl, s))["l2"]
            - classical_metrics_from_probs(p_cl_at_s(coeff_h_cl, s))["l2"]
        )

    s_star_cl = float(brentq(d_cl_diff, 0.05, 5.0, xtol=1e-13))
    mu1_s_star_cl = float(mu1 * s_star_cl)
    d_star_cl = classical_metrics_from_probs(p_cl_at_s(coeff_h_cl, s_star_cl))["D_cl"]
    opt_cl = minimize_scalar(lambda s: -d_cl_diff(s), bounds=(s_star_cl, 15.0 / mu1), method="bounded", options={"xatol": 1e-13})
    s_at_adv_cl = float(opt_cl.x)
    delta_d_max_cl = float(-opt_cl.fun)

    s_star_l1 = float(brentq(l1_cl_diff, 0.05, 5.0, xtol=1e-13))
    s_star_l2 = float(brentq(l2_cl_diff, 0.05, 5.0, xtol=1e-13))

    # Explicitly verify gamma-invariance of mu1 * s* = t*_cl / t_cl across 5 gamma/J values (B3 guardrail)
    gamma_inv_errs = []
    for r_chk in [0.1, 0.2, 1.0, 5.0, 50.0]:
        g_chk = r_chk * J_PHYS
        kap_chk = 2.0 * J_PHYS ** 2 / g_chk
        tcl_chk = 1.0 / (kap_chk * mu1)
        t_star_chk = float(brentq(lambda t: d_cl_diff(kap_chk * t), 0.05 / kap_chk, 5.0 / kap_chk, xtol=1e-13))
        gamma_inv_errs.append(abs((t_star_chk / tcl_chk) - mu1_s_star_cl))
    gamma_invariance_max_err = float(max(gamma_inv_errs))
    assert gamma_invariance_max_err < 1e-11, f"B3 violation: gamma_inv_err = {gamma_invariance_max_err}"

    c1_hot_cl = float(abs(phi1[hot_node]))
    c1_cold_cl = float(abs(np.mean(phi1[cold_nodes])))
    contrast_cl = float((c1_cold_cl / c1_hot_cl) ** 2)

    sec8_classical_exact = {
        "N": n,
        "edges": int(tau.sum()) // 2,
        "p": float(z["p"]),
        "hot_node": hot_node,
        "cold_nodes": cold_nodes,
        "laplacian_mu1": mu1,
        "laplacian_mu_max": mu_max,
        "laplacian_rate_spread": float(mu_max / mu1),
        "s_star": s_star_cl,
        "mu1_s_star": mu1_s_star_cl,
        "D_star_cl": float(d_star_cl),
        "delta_D_max_cl": delta_d_max_cl,
        "s_at_delta_D_max_cl": s_at_adv_cl,
        "mu1_s_at_delta_D_max_cl": float(mu1 * s_at_adv_cl),
        "contrast_c1_sq_cl": contrast_cl,
        "s_star_l1": s_star_l1,
        "mu1_s_star_l1": float(mu1 * s_star_l1),
        "s_star_l2": s_star_l2,
        "mu1_s_star_l2": float(mu1 * s_star_l2),
        "gamma_invariance_max_err": gamma_invariance_max_err,
    }

    # 2B. Dense 6x6 spectral scan across 35 log-spaced points in [0.05, 50] via fast shift-invert
    # (verified against dense eig on all 13 trajectory points below!)
    scan_ratios = np.unique(np.concatenate([
        np.logspace(np.log10(0.05), np.log10(50.0), 27),
        np.array([0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.63, 0.8, 1.0, 1.5, 2.0, 5.0, 10.0, 20.0, 50.0]),
    ]))
    scan_ratios.sort()

    coh_mask = (1.0 - np.eye(n)).reshape(-1, order="F")
    sp_abs_re1, sp_im1, sp_trel, sp_w1, sp_cl, sp_coh, sp_K1, sp_oprof = [], [], [], [], [], [], [], []
    for r in scan_ratios:
        g = float(r * J_PHYS)
        Ls = build_liouvillian_sparse(tau, J_CODE, g)
        lams, vecs = analyze_liouvillian_modes_sparse_robust(Ls, num_modes=8)
        nz = np.abs(lams) > 1e-10
        l1 = lams[nz][0]
        v1 = vecs[:, nz][:, 0]
        v1 = v1 / np.linalg.norm(v1)
        sp_abs_re1.append(float(-l1.real))
        sp_im1.append(float(abs(l1.imag)))
        sp_trel.append(float(-1.0 / l1.real))
        sp_w1.append(float(r_w1_unit * g))
        sp_cl.append(float((2.0 * J_PHYS ** 2 / g) * mu1))
        sp_coh.append(float(np.sum(np.abs(v1) ** 2 * coh_mask)))
        sp_K1.append(float(1.0 / abs(np.dot(v1, v1)) ** 2))
        v1_diag_sq = np.abs(np.diag(v1.reshape(n, n, order="F"))) ** 2
        sp_oprof.append(profile_cosine_overlap(v1_diag_sq, fiedler_prof))

    peak_rate_idx = int(np.argmax(sp_abs_re1))
    peak_K_idx = int(np.argmax(sp_K1))
    sec8_spectral_scan = {
        "N": n,
        "p": float(z["p"]),
        "J_phys": J_PHYS,
        "laplacian_mu1": mu1,
        "weak_1st_order_slope_1_minus_g": float(r_w1_unit),
        "weak_1st_order_nonosc_slope": float(r_w1_no_unit),
        "weak_1st_order_osc_slope": float(r_w1_os_unit),
        "peak_abs_re_lambda1": float(sp_abs_re1[peak_rate_idx]),
        "peak_rate_gamma_over_J": float(scan_ratios[peak_rate_idx]),
        "peak_K1": float(sp_K1[peak_K_idx]),
        "peak_K1_gamma_over_J": float(scan_ratios[peak_K_idx]),
        "gamma_over_J": [float(x) for x in scan_ratios],
        "gamma": [float(x * J_PHYS) for x in scan_ratios],
        "abs_re_lambda1": sp_abs_re1,
        "im_lambda1": sp_im1,
        "t_rel": sp_trel,
        "weak_1st_order": sp_w1,
        "classical_kappa_mu1": sp_cl,
        "rate_ratio_to_classical": [a / b for a, b in zip(sp_abs_re1, sp_cl)],
        "rate_ratio_to_1st_order": [a / b for a, b in zip(sp_abs_re1, sp_w1)],
        "coh_norm_fraction": sp_coh,
        "petermann_K1": sp_K1,
        "profile_overlap_O_prof": sp_oprof,
    }

    # 2C. Full dense 6x6 pair scan across 13 gamma/J values + high-res trajectories at 0.2, 2.0, 20.0
    pair_ratios = [0.1, 0.15, 0.2, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 5.0, 10.0, 20.0, 50.0]
    traj_targets = {0.2, 2.0, 20.0}
    sec8_pair_trajectories: dict[str, Any] = {}
    sparse_vs_dense_max_err = 0.0

    scan_cols: dict[str, list[Any]] = {
        "gamma_over_J": [],
        "gamma": [],
        "re_lambda1": [],
        "abs_re_lambda1": [],
        "t_rel": [],
        "coh_norm_fraction": [],
        "petermann_K1": [],
        "max_K_6slow": [],
        "profile_overlap_O_prof": [],
        "contrast_c1_sq": [],
        "rate_spread_max_over_min": [],
        "t_star": [],
        "t_star_over_trel": [],
        "D_star": [],
        "delta_D_max": [],
        "t_at_delta_D_max": [],
        "D_pop_hot_at_cross": [],
        "D_pop_cold_at_cross": [],
        "C_coh_hot_at_cross": [],
        "C_coh_cold_at_cross": [],
        "coherence_share_hot": [],
        "coherence_share_cold": [],
        "max_C_coh_hot": [],
        "max_C_coh_cold": [],
        "t_star_Dpop": [],
        "t_star_Dpop_over_trel": [],
        "t_star_trace": [],
        "t_star_trace_over_trel": [],
        "t_star_hs": [],
        "t_star_hs_over_trel": [],
        "t_cl": [],
        "t_star_cl": [],
        "t_star_cl_over_tcl": [],
    }

    # Store full working-point dense modes for selection comparison below
    working_point_v1_c1: np.ndarray | None = None
    working_point_evals: np.ndarray | None = None
    working_point_vr: np.ndarray | None = None
    working_point_lu: Any = None

    for r in pair_ratios:
        g = float(r * J_PHYS)
        kap = 2.0 * J_PHYS ** 2 / g
        t_cl = 1.0 / (kap * mu1)

        L = build_liouvillian_dense(tau, J_CODE, g)
        evals, vr = analyze_liouvillian_modes_dense(L)
        # Cross-verify against sparse shift-invert value
        sp_idx = int(np.argmin(np.abs(scan_ratios - r)))
        sparse_vs_dense_max_err = max(sparse_vs_dense_max_err, abs(-evals[1].real - sp_abs_re1[sp_idx]))

        lu_piv = lu_factor(vr)
        c_hot = lu_solve(lu_piv, v_hot_0)
        c_cold = lu_solve(lu_piv, v_cold_0)

        lam1 = evals[1]
        t_rel = float(-1.0 / lam1.real)
        v1 = vr[:, 1]
        coh_frac_1 = float(np.sum(np.abs(v1) ** 2 * coh_mask))
        K1 = float(1.0 / abs(np.dot(v1, v1)) ** 2)
        K_6 = [float(1.0 / abs(np.dot(vr[:, k], vr[:, k])) ** 2) for k in range(1, 7)]
        max_K6 = float(max(K_6))
        v1_diag_sq = np.abs(np.diag(v1.reshape(n, n, order="F"))) ** 2
        o_prof = profile_cosine_overlap(v1_diag_sq, fiedler_prof)

        # Rate spread among non-trivial modes: max|Re(lambda_k)| / |Re(lambda_1)|
        max_abs_re = float(np.max(-evals[1:].real))
        rate_spread = float(max_abs_re / (-lam1.real))
        contrast_q = float((abs(c_cold[1]) / abs(c_hot[1])) ** 2)

        if abs(r - GAMMA_OVER_J_WORK) < 1e-12:
            working_point_evals = evals
            working_point_vr = vr
            working_point_lu = lu_piv
            working_point_v1_c1 = np.diag(v1.reshape(n, n, order="F")) / np.dot(v1, v1)

        def eval_state(c_vec: np.ndarray, t: float) -> dict[str, float]:
            vec = vr @ (c_vec * np.exp(evals * t))
            return metrics_from_rho(vec.reshape(n, n, order="F"))

        # Search grid in dimensionless units u_rel = t / t_rel
        # Fine grid near 0 to capture early D_pop crossing & coherence peak, up to 9 t_rel for gamma/J=0.1
        u_max = 9.0 if r <= 0.15 else (6.0 if r <= 0.3 else 5.0)
        u_grid = np.unique(np.concatenate([
            np.linspace(0.0, 0.5, 61),
            np.linspace(0.5, u_max, 181),
        ]))
        t_grid = u_grid * t_rel
        decay = np.exp(np.outer(evals, t_grid))
        Vh_mat = (vr @ (c_hot[:, None] * decay)).T  # (T, n^2)
        Vc_mat = (vr @ (c_cold[:, None] * decay)).T

        dh_arr = np.empty(len(t_grid))
        dc_arr = np.empty(len(t_grid))
        dph_arr = np.empty(len(t_grid))
        dpc_arr = np.empty(len(t_grid))
        ch_arr = np.empty(len(t_grid))
        cc_arr = np.empty(len(t_grid))
        trh_arr = np.empty(len(t_grid))
        trc_arr = np.empty(len(t_grid))
        hsh_arr = np.empty(len(t_grid))
        hsc_arr = np.empty(len(t_grid))

        for k in range(len(t_grid)):
            mh = metrics_from_rho(Vh_mat[k].reshape(n, n, order="F"))
            mc = metrics_from_rho(Vc_mat[k].reshape(n, n, order="F"))
            dh_arr[k], dph_arr[k], ch_arr[k], trh_arr[k], hsh_arr[k] = mh["D"], mh["D_pop"], mh["C_coh"], mh["trace"], mh["hs"]
            dc_arr[k], dpc_arr[k], cc_arr[k], trc_arr[k], hsc_arr[k] = mc["D"], mc["D_pop"], mc["C_coh"], mc["trace"], mc["hs"]

        def refine_crossing(diff_arr: np.ndarray, key: str) -> float:
            idx = np.where((diff_arr[:-1] <= 0.0) & (diff_arr[1:] > 0.0))[0]
            assert len(idx) > 0, f"No crossing for {key} at gamma/J={r}"
            i0 = int(idx[0])
            a, b = float(t_grid[i0]), float(t_grid[i0 + 1])
            return float(brentq(lambda t: eval_state(c_cold, t)[key] - eval_state(c_hot, t)[key], a, b, xtol=1e-11))

        t_star = refine_crossing(dc_arr - dh_arr, "D")
        t_star_dpop = refine_crossing(dpc_arr - dph_arr, "D_pop")
        t_star_trace = refine_crossing(trc_arr - trh_arr, "trace")
        t_star_hs = refine_crossing(hsc_arr - hsh_arr, "hs")

        mh_star = eval_state(c_hot, t_star)
        mc_star = eval_state(c_cold, t_star)
        d_star = 0.5 * (mh_star["D"] + mc_star["D"])

        # Refine delta_D_max after t_star
        diff_D = dc_arr - dh_arr
        k_peak = int(np.argmax(diff_D))
        a_pk = float(t_grid[max(0, k_peak - 2)])
        b_pk = float(t_grid[min(len(t_grid) - 1, k_peak + 2)])
        opt_adv = minimize_scalar(
            lambda t: -(eval_state(c_cold, t)["D"] - eval_state(c_hot, t)["D"]),
            bounds=(max(t_star, a_pk), b_pk),
            method="bounded",
            options={"xatol": 1e-10},
        )
        t_adv = float(opt_adv.x)
        delta_d_max = float(-opt_adv.fun)

        scan_cols["gamma_over_J"].append(float(r))
        scan_cols["gamma"].append(g)
        scan_cols["re_lambda1"].append(float(lam1.real))
        scan_cols["abs_re_lambda1"].append(float(-lam1.real))
        scan_cols["t_rel"].append(t_rel)
        scan_cols["coh_norm_fraction"].append(coh_frac_1)
        scan_cols["petermann_K1"].append(K1)
        scan_cols["max_K_6slow"].append(max_K6)
        scan_cols["profile_overlap_O_prof"].append(o_prof)
        scan_cols["contrast_c1_sq"].append(contrast_q)
        scan_cols["rate_spread_max_over_min"].append(rate_spread)
        scan_cols["t_star"].append(t_star)
        scan_cols["t_star_over_trel"].append(float(t_star / t_rel))
        scan_cols["D_star"].append(float(d_star))
        scan_cols["delta_D_max"].append(delta_d_max)
        scan_cols["t_at_delta_D_max"].append(t_adv)
        scan_cols["D_pop_hot_at_cross"].append(mh_star["D_pop"])
        scan_cols["D_pop_cold_at_cross"].append(mc_star["D_pop"])
        scan_cols["C_coh_hot_at_cross"].append(mh_star["C_coh"])
        scan_cols["C_coh_cold_at_cross"].append(mc_star["C_coh"])
        scan_cols["coherence_share_hot"].append(float(mh_star["C_coh"] / mh_star["D"]))
        scan_cols["coherence_share_cold"].append(float(mc_star["C_coh"] / mc_star["D"]))
        scan_cols["max_C_coh_hot"].append(float(np.max(ch_arr)))
        scan_cols["max_C_coh_cold"].append(float(np.max(cc_arr)))
        scan_cols["t_star_Dpop"].append(t_star_dpop)
        scan_cols["t_star_Dpop_over_trel"].append(float(t_star_dpop / t_rel))
        scan_cols["t_star_trace"].append(t_star_trace)
        scan_cols["t_star_trace_over_trel"].append(float(t_star_trace / t_rel))
        scan_cols["t_star_hs"].append(t_star_hs)
        scan_cols["t_star_hs_over_trel"].append(float(t_star_hs / t_rel))
        scan_cols["t_cl"].append(t_cl)
        scan_cols["t_star_cl"].append(float(s_star_cl / kap))
        scan_cols["t_star_cl_over_tcl"].append(mu1_s_star_cl)

        if r in traj_targets:
            # Restrict trajectories cleanly to t/t_rel in [0, 5.0]
            mask = u_grid <= 5.0 + 1e-12
            mdpop_star = eval_state(c_hot, t_star_dpop)["D_pop"]
            sec8_pair_trajectories[f"gamma_over_J_{r:g}"] = {
                "gamma_over_J": float(r),
                "t_rel": t_rel,
                "t": [float(x) for x in t_grid[mask]],
                "t_over_trel": [float(x) for x in u_grid[mask]],
                "D_hot": [float(x) for x in dh_arr[mask]],
                "D_cold": [float(x) for x in dc_arr[mask]],
                "D_pop_hot": [float(x) for x in dph_arr[mask]],
                "D_pop_cold": [float(x) for x in dpc_arr[mask]],
                "C_coh_hot": [float(x) for x in ch_arr[mask]],
                "C_coh_cold": [float(x) for x in cc_arr[mask]],
                "trace_hot": [float(x) for x in trh_arr[mask]],
                "trace_cold": [float(x) for x in trc_arr[mask]],
                "hs_hot": [float(x) for x in hsh_arr[mask]],
                "hs_cold": [float(x) for x in hsc_arr[mask]],
                "t_star_over_trel": float(t_star / t_rel),
                "D_star": float(d_star),
                "t_star_Dpop_over_trel": float(t_star_dpop / t_rel),
                "D_pop_star": float(mdpop_star),
            }

    assert sparse_vs_dense_max_err < 1e-12, f"Sparse vs dense mismatch: {sparse_vs_dense_max_err}"

    # Autonomous classical Markov trajectory on the same rescaled time axis u_cl = mu1 * s = t / t_cl in [0, 5.0]
    u_cl_grid = np.unique(np.concatenate([np.linspace(0.0, 0.5, 61), np.linspace(0.5, 5.0, 151)]))
    s_cl_grid = u_cl_grid / mu1
    dcl_h, dcl_c, l1_h, l1_c, l2_h, l2_c = [], [], [], [], [], []
    for s_val in s_cl_grid:
        mh = classical_metrics_from_probs(p_cl_at_s(coeff_h_cl, float(s_val)))
        mc = classical_metrics_from_probs(p_cl_at_s(coeff_c_cl, float(s_val)))
        dcl_h.append(mh["D_cl"]); dcl_c.append(mc["D_cl"])
        l1_h.append(mh["l1"]); l1_c.append(mc["l1"])
        l2_h.append(mh["l2"]); l2_c.append(mc["l2"])

    sec8_pair_trajectories["classical_markov"] = {
        "s": [float(x) for x in s_cl_grid],
        "t_over_trel": [float(x) for x in u_cl_grid],  # equals t / t_cl = mu1 * s
        "D_hot": dcl_h,
        "D_cold": dcl_c,
        "D_pop_hot": dcl_h,
        "D_pop_cold": dcl_c,
        "trace_hot": l1_h,
        "trace_cold": l1_c,
        "hs_hot": l2_h,
        "hs_cold": l2_c,
        "t_star_over_trel": mu1_s_star_cl,
        "D_star": float(d_star_cl),
    }

    pk_adv_idx = int(np.argmax(scan_cols["delta_D_max"]))
    sec8_pair_gamma_scan = {
        **scan_cols,
        "sparse_vs_dense_lambda1_max_err": float(sparse_vs_dense_max_err),
        "peak_delta_D_max": float(scan_cols["delta_D_max"][pk_adv_idx]),
        "peak_delta_D_max_gamma_over_J": float(scan_cols["gamma_over_J"][pk_adv_idx]),
        "peak_exceeds_classical_limit": bool(scan_cols["delta_D_max"][pk_adv_idx] > delta_d_max_cl),
    }

    # 2D. Regular 6x6 spectral crossover (confirming oscillating->real branch crossing near gamma/J ~ 0.41)
    tau_reg6 = generate_grid_tau(6, 6).astype(np.float64)
    mu_reg6, _ = graph_laplacian_eig(tau_reg6)
    reg6_ratios = [0.1, 0.2, 0.3, 0.40, 0.405, 0.41, 0.415, 0.42, 0.5, 1.0, 1.5, 2.0, 5.0, 20.0]
    reg6_re1, reg6_im1, reg6_cl = [], [], []
    for r in reg6_ratios:
        g = float(r * J_PHYS)
        Ls = build_liouvillian_sparse(tau_reg6, J_CODE, g)
        if r <= 0.5:
            lams, _vecs, _res = analyze_liouvillian_modes_rightmost(Ls, num_modes=6, t_transform=10.0)
        else:
            lams, _vecs = analyze_liouvillian_modes_sparse_robust(Ls, num_modes=6)
        nz = np.abs(lams) > 1e-10
        l1 = lams[nz][0]
        reg6_re1.append(float(-l1.real))
        reg6_im1.append(float(abs(l1.imag)))
        reg6_cl.append(float((2.0 * J_PHYS ** 2 / g) * mu_reg6[1]))

    regular_6x6_crossover = {
        "N": 36,
        "laplacian_mu1": float(mu_reg6[1]),
        "gamma_over_J": reg6_ratios,
        "abs_re_lambda1": reg6_re1,
        "im_lambda1": reg6_im1,
        "classical_kappa_mu1": reg6_cl,
        "rate_ratio_to_classical": [a / b for a, b in zip(reg6_re1, reg6_cl)],
        "max_speedup_over_classical": float(max(a / b for a, b in zip(reg6_re1, reg6_cl))),
        "note": (
            "On the regular 6x6 lattice, the slowest mode switches from oscillating (|Im lambda_1| ~ 0.39) "
            "to purely real between gamma/J = 0.400 and 0.405 (refined: 0.402..0.403) via a branch crossing where "
            "a real mode overtakes the oscillating multiplet in Re(lambda), rather than a single-pair EP coalescence."
        ),
    }

    # 2E. Quantum B(1,i) vs Classical Fiedler selection: canonical graph + 30-graph 6x6 p=0.15 ensemble
    assert working_point_v1_c1 is not None and working_point_evals is not None and working_point_vr is not None
    b_q_canon = np.abs(working_point_v1_c1) ** 2
    b_cl_canon = phi1 ** 2
    hot_cl_canon = int(np.argmin(b_cl_canon))

    def select_greedy_pair(c_vec: np.ndarray, n_sites: int) -> tuple[int, list[int]]:
        hot = int(np.argmin(np.abs(c_vec) ** 2))
        c_hot_abs = float(abs(c_vec[hot])) + 1e-15
        chosen = [int(np.argmax(np.abs(c_vec)))]
        rem = set(range(n_sites)) - set(chosen)
        best_s, best_set = -1.0, []
        for m in range(2, n_sites // 2 + 1):
            cs = sum(c_vec[j] for j in chosen)
            nxt = max(rem, key=lambda j: abs(cs + c_vec[j]))
            chosen.append(nxt)
            rem.remove(nxt)
            cc = abs(sum(c_vec[j] for j in chosen)) / m
            sc = (cc / c_hot_abs) ** 2 * np.log(m)
            if sc > best_s:
                best_s, best_set = sc, sorted(chosen)
        return hot, best_set

    hot_cl_chk, cold_cl_canon = select_greedy_pair(phi1, n)
    assert hot_cl_chk == hot_cl_canon
    top3_q = [int(i) for i in np.argsort(b_q_canon)[::-1][:3]]
    top3_cl = [int(i) for i in np.argsort(b_cl_canon)[::-1][:3]]
    fiedler_top3_norm_frac = float(np.sum(b_cl_canon[top3_cl]))

    def score_for_set(c_vec: np.ndarray, h_idx: int, c_set: list[int]) -> float:
        ch = float(abs(c_vec[h_idx]))
        cc = float(abs(np.mean([c_vec[j] for j in c_set])))
        return float((cc / ch) ** 2 * np.log(len(c_set)))

    q_score_m2 = score_for_set(working_point_v1_c1, hot_node, [17, 23])
    q_score_m3 = score_for_set(working_point_v1_c1, hot_node, [17, 22, 23])
    cl_score_m2 = score_for_set(phi1, hot_cl_canon, [17, 23])
    cl_score_m3 = score_for_set(phi1, hot_cl_canon, [17, 22, 23])
    bq_n = b_q_canon / np.sum(b_q_canon)
    bc_n = b_cl_canon / np.sum(b_cl_canon)
    bhattacharyya_overlap_wp = float(np.sum(np.sqrt(bq_n * bc_n)))

    # Rank of canonical quantum hot site (1) in classical Fiedler squared amplitude (1 = darkest, 36 = brightest)
    fiedler_order_asc = np.argsort(b_cl_canon)
    rank_site1_in_fiedler_from_darkest = int(np.where(fiedler_order_asc == hot_node)[0][0]) + 1
    rank_site1_in_fiedler_from_brightest = int(n - rank_site1_in_fiedler_from_darkest + 1)

    # Evaluate canonical Fiedler-selected pair (hot=35, cold=[17,23]) AND hot-swap control (hot=35, cold=[17,22,23])
    p_hot_cl_canon = np.zeros(n); p_hot_cl_canon[hot_cl_canon] = 1.0
    p_cold_cl_canon = np.zeros(n)
    for j in cold_cl_canon:
        p_cold_cl_canon[j] = 1.0 / len(cold_cl_canon)
    v_h_cl_canon = np.diag(p_hot_cl_canon).astype(np.complex128).flatten("F")
    v_c_cl_canon = np.diag(p_cold_cl_canon).astype(np.complex128).flatten("F")

    # Under quantum dynamics (gamma/J=0.2)
    ch_fc = lu_solve(working_point_lu, v_h_cl_canon)
    cc_fc = lu_solve(working_point_lu, v_c_cl_canon)
    cc_q3 = lu_solve(working_point_lu, v_cold_0)
    tp_fc = np.linspace(0.0, 200.0, 401)
    dec_fc = np.exp(np.outer(working_point_evals, tp_fc))
    Vh_fc = (working_point_vr @ (ch_fc[:, None] * dec_fc)).T
    Vc_fc = (working_point_vr @ (cc_fc[:, None] * dec_fc)).T
    Vc_q3 = (working_point_vr @ (cc_q3[:, None] * dec_fc)).T

    def refine_pair_q(Vh_m: np.ndarray, Vc_m: np.ndarray, ch_v: np.ndarray, cc_v: np.ndarray) -> tuple[float | None, float]:
        diff_q = np.array([
            metrics_from_rho(Vc_m[k].reshape(n, n, order="F"))["D"]
            - metrics_from_rho(Vh_m[k].reshape(n, n, order="F"))["D"]
            for k in range(len(tp_fc))
        ])
        idx_q = np.where((diff_q[:-1] <= 0.0) & (diff_q[1:] > 0.0))[0]
        if len(idx_q) == 0:
            return None, 0.0
        i0 = int(idx_q[0])
        t_r = float(brentq(
            lambda t: (
                metrics_from_rho((working_point_vr @ (cc_v * np.exp(working_point_evals * t))).reshape(n, n, order="F"))["D"]
                - metrics_from_rho((working_point_vr @ (ch_v * np.exp(working_point_evals * t))).reshape(n, n, order="F"))["D"]
            ),
            float(tp_fc[i0]), float(tp_fc[i0 + 1]), xtol=1e-10
        ))
        return t_r, float(max(0.0, np.max(diff_q)))

    t_fc_q, adv_fc_q = refine_pair_q(Vh_fc, Vc_fc, ch_fc, cc_fc)
    t_hotswap_q, adv_hotswap_q = refine_pair_q(Vh_fc, Vc_q3, ch_fc, cc_q3)

    # Sec. 9.3: exact ratios vs Sec. 8 pair, permanent overtaking at t=100, and compressed modes 1..5
    wp_idx = int(np.argmin(np.abs(np.array(pair_ratios) - GAMMA_OVER_J_WORK)))
    t_sec8_wp = float(scan_cols["t_star"][wp_idx])
    adv_sec8_wp = float(scan_cols["delta_D_max"][wp_idx])
    d_fc_h_t100 = metrics_from_rho((working_point_vr @ (ch_fc * np.exp(working_point_evals * 100.0))).reshape(n, n, order="F"))["D"]
    d_fc_c_t100 = metrics_from_rho((working_point_vr @ (cc_fc * np.exp(working_point_evals * 100.0))).reshape(n, n, order="F"))["D"]
    ch_sec8_wp = lu_solve(working_point_lu, v_hot_0)
    slow_modes_1_to_5_re = [float(working_point_evals[k].real) for k in range(1, 6)]
    hot1_mode_weights_1_to_5 = [float(abs(ch_sec8_wp[k]) ** 2) for k in range(1, 6)]
    hot1_mode3_over_mode1_sq = float(abs(ch_sec8_wp[3]) ** 2 / abs(ch_sec8_wp[1]) ** 2)

    # Under classical Markov dynamics
    ch_fc_cl = phi.T @ p_hot_cl_canon
    cc_fc_cl = phi.T @ p_cold_cl_canon
    s_fc_cl = float(brentq(
        lambda s: (
            classical_metrics_from_probs(p_cl_at_s(cc_fc_cl, s))["D_cl"]
            - classical_metrics_from_probs(p_cl_at_s(ch_fc_cl, s))["D_cl"]
        ),
        0.02, 5.0, xtol=1e-13
    ))
    opt_fc_cl = minimize_scalar(
        lambda s: -(
            classical_metrics_from_probs(p_cl_at_s(cc_fc_cl, s))["D_cl"]
            - classical_metrics_from_probs(p_cl_at_s(ch_fc_cl, s))["D_cl"]
        ),
        bounds=(s_fc_cl, 15.0 / mu1), method="bounded", options={"xatol": 1e-13}
    )

    # 30-graph 6x6 p=0.15 ensemble check (batched 2-column expm_multiply for speed ~10s)
    n_ens_6 = 30
    ens6_oprof, ens6_jaccard = [], []
    ens6_same_hot, ens6_same_cold = 0, 0
    ens6_q_dyn_q_t, ens6_q_dyn_q_adv = [], []
    ens6_q_dyn_c_t, ens6_q_dyn_c_adv = [], []
    ens6_cl_dyn_q_mu1s, ens6_cl_dyn_q_adv = [], []
    ens6_cl_dyn_c_mu1s, ens6_cl_dyn_c_adv = [], []

    def sim_pair_quantum_batched(Ls, h_idx: int, c_list: list[int], t_max: float = 140.0, n_steps: int = 100) -> tuple[float | None, float]:
        V = np.zeros((n * n, 2), dtype=np.complex128)
        V[h_idx * (n + 1), 0] = 1.0
        for j in c_list:
            V[j * (n + 1), 1] = 1.0 / len(c_list)
        dt = t_max / n_steps
        diffs = np.empty(n_steps + 1)
        diffs[0] = np.log(n / len(c_list)) - np.log(n)
        for k in range(1, n_steps + 1):
            V = expm_multiply(Ls * dt, V)
            dh = metrics_from_rho(V[:, 0].reshape(n, n, order="F"))["D"]
            dc = metrics_from_rho(V[:, 1].reshape(n, n, order="F"))["D"]
            diffs[k] = dc - dh
        cross = np.where((diffs[:-1] <= 0.0) & (diffs[1:] > 0.0))[0]
        if len(cross) > 0:
            i0 = int(cross[0])
            tc = float((i0 + (-diffs[i0]) / (diffs[i0 + 1] - diffs[i0])) * dt)
        else:
            tc = None
        return tc, float(max(0.0, np.max(diffs)))

    def sim_pair_classical(mu_g: np.ndarray, phi_g: np.ndarray, h_idx: int, c_list: list[int]) -> tuple[float | None, float]:
        ph = np.zeros(n); ph[h_idx] = 1.0
        pc = np.zeros(n)
        for j in c_list:
            pc[j] = 1.0 / len(c_list)
        ch = phi_g.T @ ph; cc = phi_g.T @ pc
        s_grid = np.linspace(0.0, 12.0 / mu_g[1], 200)
        P_h = (np.exp(-np.outer(s_grid, mu_g)) * ch) @ phi_g.T
        P_c = (np.exp(-np.outer(s_grid, mu_g)) * cc) @ phi_g.T
        D_h = kl_uniform_exact(P_h)
        D_c = kl_uniform_exact(P_c)
        diffs = D_c - D_h
        cross = np.where((diffs[:-1] <= 0.0) & (diffs[1:] > 0.0))[0]
        if len(cross) > 0:
            i0 = int(cross[0])
            s_c = float(s_grid[i0] + (s_grid[i0 + 1] - s_grid[i0]) * (-diffs[i0]) / (diffs[i0 + 1] - diffs[i0]))
            return float(mu_g[1] * s_c), float(max(0.0, np.max(diffs)))
        return None, 0.0

    for idx_s in range(n_ens_6):
        tau_g = generate_rewired_grid_tau_guaranteed_connectivity(6, 6, 0.15, seed=SEED_6X6_ENSEMBLE_BASE + idx_s).astype(np.float64)
        Ls_g = build_liouvillian_sparse(tau_g, J_CODE, GAMMA_WORK)
        lams_g, vecs_g = analyze_liouvillian_modes_sparse_robust(Ls_g, num_modes=4)
        nz_g = np.abs(lams_g) > 1e-10
        v1_g = vecs_g[:, nz_g][:, 0]
        c1_q_g = np.diag(v1_g.reshape(n, n, order="F")) / np.dot(v1_g, v1_g)
        mu_g, phi_g = graph_laplacian_eig(tau_g)
        c1_c_g = phi_g[:, 1]
        ens6_oprof.append(profile_cosine_overlap(np.abs(c1_q_g) ** 2, c1_c_g ** 2))

        hq, cq = select_greedy_pair(c1_q_g, n)
        hc, cc = select_greedy_pair(c1_c_g, n)
        if hq == hc:
            ens6_same_hot += 1
        if cq == cc:
            ens6_same_cold += 1
        ens6_jaccard.append(len(set(cq) & set(cc)) / len(set(cq) | set(cc)))

        tq_q, aq_q = sim_pair_quantum_batched(Ls_g, hq, cq)
        tq_c, aq_c = sim_pair_quantum_batched(Ls_g, hc, cc)
        ens6_q_dyn_q_t.append(tq_q); ens6_q_dyn_q_adv.append(aq_q)
        ens6_q_dyn_c_t.append(tq_c); ens6_q_dyn_c_adv.append(aq_c)

        sc_q, ac_q = sim_pair_classical(mu_g, phi_g, hq, cq)
        sc_c, ac_c = sim_pair_classical(mu_g, phi_g, hc, cc)
        ens6_cl_dyn_q_mu1s.append(sc_q); ens6_cl_dyn_q_adv.append(ac_q)
        ens6_cl_dyn_c_mu1s.append(sc_c); ens6_cl_dyn_c_adv.append(ac_c)

    q_valid_t = [t for t in ens6_q_dyn_q_t if t is not None]
    c_valid_t = [t for t in ens6_q_dyn_c_t if t is not None]
    cl_q_valid = [s for s in ens6_cl_dyn_q_mu1s if s is not None]
    cl_c_valid = [s for s in ens6_cl_dyn_c_mu1s if s is not None]

    q_beats_c_count = int(sum(a > b for a, b in zip(ens6_q_dyn_q_adv, ens6_q_dyn_c_adv)))
    c_beats_q_count = int(sum(b > a for a, b in zip(ens6_cl_dyn_q_adv, ens6_cl_dyn_c_adv)))

    sec8_selection_comparison = {
        "canonical_6x6": {
            "quantum_hot_node": hot_node,
            "quantum_cold_nodes": cold_nodes,
            "classical_fiedler_hot_node": hot_cl_canon,
            "classical_fiedler_cold_nodes": cold_cl_canon,
            "top3_bright_nodes_quantum_desc": top3_q,
            "top3_bright_nodes_fiedler_desc": top3_cl,
            "top3_pocket_identical": sorted(top3_q) == sorted(top3_cl),
            "fiedler_top3_norm_fraction": fiedler_top3_norm_frac,
            "quantum_score_M2": q_score_m2,
            "quantum_score_M3": q_score_m3,
            "fiedler_score_M2": cl_score_m2,
            "fiedler_score_M3": cl_score_m3,
            "score_optimal_cold_sets_identical": cold_nodes == cold_cl_canon,
            "hot_nodes_identical": hot_node == hot_cl_canon,
            "quantum_B1_at_hot1": float(b_q_canon[hot_node]),
            "quantum_B1_at_hot35": float(b_q_canon[hot_cl_canon]),
            "quantum_B1_median": float(np.median(b_q_canon)),
            "fiedler_phi1_at_cold": [float(phi1[j]) for j in cold_nodes],
            "fiedler_sq_at_hot1": float(b_cl_canon[hot_node]),
            "fiedler_sq_at_hot35": float(b_cl_canon[hot_cl_canon]),
            "rank_of_site1_in_fiedler_from_darkest": rank_site1_in_fiedler_from_darkest,
            "rank_of_site1_in_fiedler_from_brightest": rank_site1_in_fiedler_from_brightest,
            "profile_overlap_O_prof_working_point": float(profile_cosine_overlap(b_q_canon, b_cl_canon)),
            "profile_bhattacharyya_overlap_working_point": bhattacharyya_overlap_wp,
            "fiedler_pair_under_quantum_gamma02": {
                "hot_node": hot_cl_canon,
                "cold_nodes": cold_cl_canon,
                "t_star": t_fc_q,
                "delta_D_max": adv_fc_q,
                "t_star_ratio_sec8_over_fiedler": float(t_sec8_wp / t_fc_q) if t_fc_q else None,
                "delta_D_max_ratio_fiedler_over_sec8": float(adv_fc_q / adv_sec8_wp),
                "D_cold_over_D_hot_at_t100": float(d_fc_c_t100 / d_fc_h_t100),
            },
            "hot_swap_35_same_cold_under_quantum_gamma02": {
                "hot_node": hot_cl_canon,
                "cold_nodes": cold_nodes,
                "contrast_c1_sq": float((abs(cc_q3[1]) / abs(ch_fc[1])) ** 2),
                "t_star": t_hotswap_q,
                "delta_D_max": adv_hotswap_q,
            },
            "compressed_slow_modes_gamma02": {
                "re_lambda_1_to_5": slow_modes_1_to_5_re,
                "hot1_mode_weights_1_to_5": hot1_mode_weights_1_to_5,
                "hot1_mode3_over_mode1_sq": hot1_mode3_over_mode1_sq,
            },
            "fiedler_pair_under_classical_markov": {
                "hot_node": hot_cl_canon,
                "cold_nodes": cold_cl_canon,
                "s_star": s_fc_cl,
                "mu1_s_star": float(mu1 * s_fc_cl),
                "D_star_cl": classical_metrics_from_probs(p_cl_at_s(ch_fc_cl, s_fc_cl))["D_cl"],
                "delta_D_max_cl": float(-opt_fc_cl.fun),
                "mu1_s_star_ratio_sec8_over_fiedler": float(mu1_s_star_cl / (mu1 * s_fc_cl)),
                "delta_D_max_ratio_fiedler_over_sec8": float((-opt_fc_cl.fun) / delta_d_max_cl),
            },
            "B1_quantum_all_sites": [float(x) for x in b_q_canon],
            "B1_fiedler_all_sites": [float(x) for x in b_cl_canon],
        },
        "ensemble_6x6_p015": {
            "n_graphs": n_ens_6,
            "seeds": f"{SEED_6X6_ENSEMBLE_BASE}..{SEED_6X6_ENSEMBLE_BASE + n_ens_6 - 1}",
            "O_prof_mean": float(np.mean(ens6_oprof)),
            "O_prof_std": float(np.std(ens6_oprof)),
            "same_hot_count": ens6_same_hot,
            "same_cold_count": ens6_same_cold,
            "cold_jaccard_mean": float(np.mean(ens6_jaccard)),
            "cold_jaccard_std": float(np.std(ens6_jaccard)),
            "under_quantum_dynamics_gamma02": {
                "quantum_sel_cross_count": len(q_valid_t),
                "fiedler_sel_cross_count": len(c_valid_t),
                "quantum_sel_median_t_star": float(np.median(q_valid_t)) if q_valid_t else None,
                "fiedler_sel_median_t_star": float(np.median(c_valid_t)) if c_valid_t else None,
                "quantum_sel_median_delta_D_max": float(np.median(ens6_q_dyn_q_adv)),
                "fiedler_sel_median_delta_D_max": float(np.median(ens6_q_dyn_c_adv)),
                "quantum_beats_fiedler_adv_count": q_beats_c_count,
                "quantum_beats_fiedler_binom_p_two_sided": float(binomtest(q_beats_c_count, n_ens_6, 0.5).pvalue),
                "quantum_beats_fiedler_binom_p_one_sided": float(binomtest(q_beats_c_count, n_ens_6, 0.5, alternative="greater").pvalue),
            },
            "under_classical_markov_dynamics": {
                "quantum_sel_cross_count": len(cl_q_valid),
                "fiedler_sel_cross_count": len(cl_c_valid),
                "quantum_sel_median_mu1_s_star": float(np.median(cl_q_valid)) if cl_q_valid else None,
                "fiedler_sel_median_mu1_s_star": float(np.median(cl_c_valid)) if cl_c_valid else None,
                "quantum_sel_median_delta_D_max": float(np.median(ens6_cl_dyn_q_adv)),
                "fiedler_sel_median_delta_D_max": float(np.median(ens6_cl_dyn_c_adv)),
                "fiedler_beats_quantum_adv_count": c_beats_q_count,
                "fiedler_beats_quantum_binom_p_two_sided": float(binomtest(c_beats_q_count, n_ens_6, 0.5).pvalue),
                "fiedler_beats_quantum_binom_p_one_sided": float(binomtest(c_beats_q_count, n_ens_6, 0.5, alternative="greater").pvalue),
            },
        },
    }

    return {
        "sec8_classical_exact": sec8_classical_exact,
        "sec8_spectral_scan": sec8_spectral_scan,
        "sec8_pair_gamma_scan": sec8_pair_gamma_scan,
        "sec8_pair_trajectories": sec8_pair_trajectories,
        "regular_6x6_crossover": regular_6x6_crossover,
        "sec8_selection_comparison": sec8_selection_comparison,
    }


# ---------------------------------------------------------------------------
# 3. Regular 10x10 lattice: pair (2,5) coherence split, fast layer, classical (2,4)
# ---------------------------------------------------------------------------
def compute_regular_10x10_suite() -> dict[str, Any]:
    n_side = 10
    n = n_side * n_side
    tau = generate_grid_tau(n_side, n_side).astype(np.float64)
    Ls_work = build_liouvillian_sparse(tau, J_CODE, GAMMA_WORK)
    mu, phi = graph_laplacian_eig(tau)

    state_factories = [
        (1, "Center", create_localized_state),
        (2, "Opp. corners", create_opposite_corners_state),
        (3, "Four corners", create_four_corners_state),
        (4, "Mixed diag.", create_mixed_diagonal_state),
        (5, "Coherent diag.", create_entangled_diagonal_state),
        (6, "Inner corners", create_inner_corners_state),
        (7, "Edges (t/b)", create_top_bottom_edges_state),
        (8, "Checkerboard", create_checkerboard_state),
    ]
    rhos = {}
    for sid, _name, fn in state_factories:
        rho, _ = fn(n_side, n_side)
        rhos[sid] = rho / np.trace(rho)

    # 3A. Fine trajectories at gamma/J = 0.2 on t in [0, 4.0] (201 pts) for states 2, 4, 5
    # Batched 3-column expm_multiply is blazingly fast (~1s)!
    t_grid = np.linspace(0.0, 4.0, 201)
    dt = float(t_grid[1] - t_grid[0])
    V = np.column_stack([rhos[2].flatten("F"), rhos[4].flatten("F"), rhos[5].flatten("F")])
    traj = {
        k: []
        for k in [
            "D_state2", "D_pop_state2", "C_coh_state2", "trace_state2", "hs_state2",
            "D_state4", "D_pop_state4", "C_coh_state4",
            "D_state5", "D_pop_state5", "C_coh_state5", "trace_state5", "hs_state5",
        ]
    }
    for step_idx in range(len(t_grid)):
        if step_idx > 0:
            V = expm_multiply(Ls_work * dt, V)
        m2 = metrics_from_rho(V[:, 0].reshape(n, n, order="F"))
        m4 = metrics_from_rho(V[:, 1].reshape(n, n, order="F"))
        m5 = metrics_from_rho(V[:, 2].reshape(n, n, order="F"))
        traj["D_state2"].append(m2["D"]); traj["D_pop_state2"].append(m2["D_pop"]); traj["C_coh_state2"].append(m2["C_coh"])
        traj["trace_state2"].append(m2["trace"]); traj["hs_state2"].append(m2["hs"])
        traj["D_state4"].append(m4["D"]); traj["D_pop_state4"].append(m4["D_pop"]); traj["C_coh_state4"].append(m4["C_coh"])
        traj["D_state5"].append(m5["D"]); traj["D_pop_state5"].append(m5["D_pop"]); traj["C_coh_state5"].append(m5["C_coh"])
        traj["trace_state5"].append(m5["trace"]); traj["hs_state5"].append(m5["hs"])

    # Exact crossing of (2,5) at gamma/J = 0.2 via Brent + extended check on [0, 10] that D_pop(5) < D_pop(2)
    v2_0 = rhos[2].flatten("F")
    v5_0 = rhos[5].flatten("F")

    def eval_pair25(Ls, t: float, key: str = "D") -> tuple[dict[str, float], dict[str, float]]:
        V2 = expm_multiply(Ls * t, np.column_stack([v2_0, v5_0]))
        return metrics_from_rho(V2[:, 0].reshape(n, n, order="F")), metrics_from_rho(V2[:, 1].reshape(n, n, order="F"))

    t_cross_25 = float(brentq(lambda t: eval_pair25(Ls_work, t)[0]["D"] - eval_pair25(Ls_work, t)[1]["D"], 1.8, 2.4, xtol=1e-11))
    m2_star, m5_star = eval_pair25(Ls_work, t_cross_25)
    d_cross_25 = 0.5 * (m2_star["D"] + m5_star["D"])

    # Alternative metrics crossing check for (2,5) on [0, 4]
    diff_tr_25 = np.array(traj["trace_state2"]) - np.array(traj["trace_state5"])
    diff_hs_25 = np.array(traj["hs_state2"]) - np.array(traj["hs_state5"])
    idx_tr = np.where((diff_tr_25[:-1] <= 0.0) & (diff_tr_25[1:] > 0.0))[0]
    idx_hs = np.where((diff_hs_25[:-1] <= 0.0) & (diff_hs_25[1:] > 0.0))[0]
    t_cross_25_trace = float(brentq(
        lambda t: eval_pair25(Ls_work, t)[0]["trace"] - eval_pair25(Ls_work, t)[1]["trace"],
        float(t_grid[idx_tr[0]]), float(t_grid[idx_tr[0] + 1]), xtol=1e-10
    )) if len(idx_tr) > 0 else None
    t_cross_25_hs = float(brentq(
        lambda t: eval_pair25(Ls_work, t)[0]["hs"] - eval_pair25(Ls_work, t)[1]["hs"],
        float(t_grid[idx_hs[0]]), float(t_grid[idx_hs[0] + 1]), xtol=1e-10
    )) if len(idx_hs) > 0 else None

    # Extend D_pop check over t in [0, 10]
    V_ext = np.column_stack([v2_0, v5_0])
    min_dpop2_minus_dpop5 = float("inf")
    for k in range(101):
        if k > 0:
            V_ext = expm_multiply(Ls_work * 0.1, V_ext)
        dpop2 = metrics_from_rho(V_ext[:, 0].reshape(n, n, order="F"))["D_pop"]
        dpop5 = metrics_from_rho(V_ext[:, 1].reshape(n, n, order="F"))["D_pop"]
        min_dpop2_minus_dpop5 = min(min_dpop2_minus_dpop5, dpop2 - dpop5)

    # Sec. 9.4: extended t in [0, 60] check for permanent (2,5) overtaking & actual HS crossing
    V_60 = np.column_stack([v2_0, v5_0])
    dt_60 = 0.5
    t_60 = np.linspace(0.0, 60.0, 121)
    d2_60 = np.empty(len(t_60))
    d5_60 = np.empty(len(t_60))
    h2_60 = np.empty(len(t_60))
    h5_60 = np.empty(len(t_60))
    V_bracket_prev = V_60.copy()
    V_hs_a: np.ndarray | None = None
    t_hs_a: float | None = None
    for k, tv in enumerate(t_60):
        if k > 0:
            V_bracket_prev = V_60
            V_60 = expm_multiply(Ls_work * dt_60, V_60)
        m2_k = metrics_from_rho(V_60[:, 0].reshape(n, n, order="F"))
        m5_k = metrics_from_rho(V_60[:, 1].reshape(n, n, order="F"))
        d2_60[k], h2_60[k] = m2_k["D"], m2_k["hs"]
        d5_60[k], h5_60[k] = m5_k["D"], m5_k["hs"]
        if k > 0 and V_hs_a is None and (h2_60[k - 1] - h5_60[k - 1] <= 0.0) and (h2_60[k] - h5_60[k] > 0.0):
            V_hs_a = V_bracket_prev.copy()
            t_hs_a = float(t_60[k - 1])
    assert V_hs_a is not None and t_hs_a is not None, "Expected HS crossing for pair (2,5) on [0, 60]"

    def hs_diff_from_bracket(tau_val: float) -> float:
        Vt = expm_multiply(Ls_work * (tau_val - t_hs_a), V_hs_a)
        return (
            metrics_from_rho(Vt[:, 0].reshape(n, n, order="F"))["hs"]
            - metrics_from_rho(Vt[:, 1].reshape(n, n, order="F"))["hs"]
        )

    t_star_hs_60 = float(brentq(hs_diff_from_bracket, t_hs_a, t_hs_a + dt_60, xtol=1e-10))
    min_d2_minus_d5_post = float(np.min(d2_60[5:] - d5_60[5:]))  # t in [2.5, 60]

    # Exact coherence gain metrics of State 5 on [0, 4]
    c5_arr = np.array(traj["C_coh_state5"])
    c5_max_idx = int(np.argmax(c5_arr))
    c5_init = float(c5_arr[0])

    reg10_pair25_trajectories = {
        "N": n,
        "gamma_over_J": GAMMA_OVER_J_WORK,
        "t": [float(x) for x in t_grid],
        **traj,
        "crossing_t_star": t_cross_25,
        "crossing_D_star": float(d_cross_25),
        "state2_at_crossing": m2_star,
        "state5_at_crossing": m5_star,
        "C_coh_state5_initial": c5_init,
        "C_coh_state5_max_on_0_to_4": float(c5_arr[c5_max_idx]),
        "t_at_C_coh_state5_max_on_0_to_4": float(t_grid[c5_max_idx]),
        "C_coh_state5_at_crossing": float(m5_star["C_coh"]),
        "C_coh_state5_gain_at_crossing": float(m5_star["C_coh"] - c5_init),
        "C_coh_state5_ratio_at_crossing": float(m5_star["C_coh"] / c5_init),
        "crossing_t_star_trace": t_cross_25_trace,
        "crossing_t_star_hs": t_cross_25_hs,
        "crossing_t_star_hs_on_0_to_4": t_cross_25_hs,
        "t_star_hs": t_star_hs_60,
        "crossing_t_star_hs_on_0_to_60": t_star_hs_60,
        "permanent_overtaking_on_tstar_to_60": bool(min_d2_minus_d5_post > 0.0),
        "min_D2_minus_D5_on_2p5_to_60": min_d2_minus_d5_post,
        "D_state2_at_t60": float(d2_60[-1]),
        "D_state5_at_t60": float(d5_60[-1]),
        "D_state2_over_D_state5_at_t60": float(d2_60[-1] / d5_60[-1]),
        "hs_state2_at_t60": float(h2_60[-1]),
        "hs_state5_at_t60": float(h5_60[-1]),
        "hs_state2_over_hs_state5_at_t60": float(h2_60[-1] / h5_60[-1]),
        "min_Dpop2_minus_Dpop5_on_0_to_10": float(min_dpop2_minus_dpop5),
        "D_pop_crosses_on_0_to_10": bool(min_dpop2_minus_dpop5 <= 0.0),
    }

    # 3B. Fast-layer pure-dephasing exact root & gamma/J scan for pair (2,5)
    def pure_deph_S(u: float, M: int = 10) -> float:
        dec = np.exp(-u)
        a = dec + (1.0 - dec) / M
        b = (1.0 - dec) / M
        return float(-xlogy(a, a) - (M - 1) * xlogy(b, b))

    u_star_exact = float(brentq(lambda u: pure_deph_S(u, 10) - np.log(2.0), 0.01, 2.0, xtol=1e-14))
    d_star_exact = float(np.log(n) - np.log(2.0))

    scan_25_ratios = [0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    s25_t, s25_u, s25_s, s25_D, s25_c5_rat, s25_dpop2, s25_dpop5 = [], [], [], [], [], [], []
    c5_0 = float(np.log(10.0))
    for r in scan_25_ratios:
        g = float(r * J_PHYS)
        kap = 2.0 * J_PHYS ** 2 / g
        Ls = build_liouvillian_sparse(tau, J_CODE, g)
        u_root = float(brentq(lambda u: eval_pair25(Ls, u / g)[0]["D"] - eval_pair25(Ls, u / g)[1]["D"], 0.05, 0.30, xtol=1e-10))
        t_root = u_root / g
        m2_r, m5_r = eval_pair25(Ls, t_root)
        s25_t.append(t_root)
        s25_u.append(u_root)
        s25_s.append(float(kap * t_root))
        s25_D.append(float(0.5 * (m2_r["D"] + m5_r["D"])))
        s25_c5_rat.append(float(m5_r["C_coh"] / c5_0))
        s25_dpop2.append(m2_r["D_pop"])
        s25_dpop5.append(m5_r["D_pop"])

    reg10_pair25_gamma_scan = {
        "N": n,
        "M_state5": 10,
        "M_state2": 2,
        "u_star_exact": u_star_exact,
        "D_star_exact": d_star_exact,
        "gamma_over_J": scan_25_ratios,
        "t_star": s25_t,
        "u_gamma_t_star": s25_u,
        "s_kappa_t_star": s25_s,
        "s_asymp_formula": [float(2.0 * u_star_exact / (r ** 2)) for r in scan_25_ratios],
        "D_star": s25_D,
        "C_coh_state5_ratio_at_cross": s25_c5_rat,
        "D_pop_state2_at_cross": s25_dpop2,
        "D_pop_state5_at_cross": s25_dpop5,
    }

    # 3C. Autonomous classical Markov check for pair (2,4=dephased 5) and all 8 diagonalized states
    s_grid_cl = np.linspace(0.0, 30.0, 301)
    s_grid_long = np.linspace(0.0, 100.0, 1001)
    cl_curves = {}
    cl_curves_long = {}
    for sid, _name, _fn in state_factories:
        p0 = np.diag(rhos[sid]).real
        coeff = phi.T @ p0
        P_s = (np.exp(-np.outer(s_grid_cl, mu)) * coeff) @ phi.T
        cl_curves[sid] = kl_uniform_exact(P_s)

        P_l = (np.exp(-np.outer(s_grid_long, mu)) * coeff) @ phi.T
        cl_curves_long[sid] = kl_uniform_exact(P_l)

    diff_cl_24_long = cl_curves_long[2] - cl_curves_long[4]  # D_2(0)=ln50 > D_4(0)=ln10; crossing needs D_2 - D_4 < 0
    min_d2_minus_d4_cl = float(np.min(diff_cl_24_long))

    # Leading active classical mode weights for states 2 & 4 (both orthogonal to odd mu_1 = mu_{1,0})
    c2_cl = phi.T @ np.diag(rhos[2]).real
    c4_cl = phi.T @ np.diag(rhos[4]).real
    sel_mu1 = (np.abs(mu - mu[1]) < 1e-9) & (np.arange(n) > 0)
    mu_11 = float(2.0 * mu[1])  # (1,1) mode eigenvalue
    sel_mu11 = np.abs(mu - mu_11) < 1e-9
    w2_mu1 = float(np.sum(c2_cl[sel_mu1] ** 2))
    w4_mu1 = float(np.sum(c4_cl[sel_mu1] ** 2))
    w2_mu11 = float(np.sum(c2_cl[sel_mu11] ** 2))
    w4_mu11 = float(np.sum(c4_cl[sel_mu11] ** 2))

    # Honest inventory of ALL resolved classical crossings among distinct diagonalized states (1,2,3,4=5,6,7,8)
    distinct_ids = [1, 2, 3, 4, 6, 7, 8]
    cl_crossings_inventory = []
    for idx_a in range(len(distinct_ids)):
        for idx_b in range(idx_a + 1, len(distinct_ids)):
            sa, sb = distinct_ids[idx_a], distinct_ids[idx_b]
            da0, db0 = float(cl_curves_long[sa][0]), float(cl_curves_long[sb][0])
            if abs(da0 - db0) < 1e-12:
                continue
            hot_id, cold_id = (sa, sb) if da0 > db0 else (sb, sa)
            diff_ab = cl_curves_long[cold_id] - cl_curves_long[hot_id]  # starts < 0, crosses to > 0
            cross = np.where((diff_ab[:-1] <= 0.0) & (diff_ab[1:] > 0.0))[0]
            if len(cross) > 0:
                i0 = int(cross[0])
                s_c = float(s_grid_long[i0] + (s_grid_long[i0 + 1] - s_grid_long[i0]) * (-diff_ab[i0]) / (diff_ab[i0 + 1] - diff_ab[i0]))
                d_c = float(cl_curves_long[hot_id][i0])
                if d_c > 1e-6:
                    cl_crossings_inventory.append({
                        "hot_state": hot_id,
                        "cold_state": cold_id,
                        "s_star": s_c,
                        "mu1_s_star": float(mu[1] * s_c),
                        "D_at_cross": d_c,
                        "delta_D_max": float(np.max(diff_ab)),
                    })

    classical_pair24_check = {
        "N": n,
        "laplacian_mu1": float(mu[1]),
        "state5_equals_state4_diag_max_err": float(np.max(np.abs(np.diag(rhos[5]).real - np.diag(rhos[4]).real))),
        "s": [float(x) for x in s_grid_cl],
        "D_cl_state2": [float(x) for x in cl_curves[2]],
        "D_cl_state4": [float(x) for x in cl_curves[4]],
        "D_cl_state2_initial": float(cl_curves[2][0]),
        "D_cl_state4_initial": float(cl_curves[4][0]),
        "min_Dcl2_minus_Dcl4_on_s_0_to_100": min_d2_minus_d4_cl,
        "ratio_Dcl2_over_Dcl4_at_s100": float(cl_curves_long[2][-1] / cl_curves_long[4][-1]),
        "mu_10_weight_state2": w2_mu1,
        "mu_10_weight_state4": w4_mu1,
        "mu_11_eigenvalue": mu_11,
        "mu_11_weight_state2": w2_mu11,
        "mu_11_weight_state4": w4_mu11,
        "asymptotic_ratio_state2_over_state4": float(w2_mu11 / w4_mu11),
        "crosses": bool(min_d2_minus_d4_cl < 0.0),
        "resolved_classical_crossings_among_8_states_D_gt_1e-6": cl_crossings_inventory,
    }

    # 3D. Regular-lattice odd vs even slow-sector symmetry diagnostic (5x5 vs 6x6 vs 10x10)
    symmetry_check = {}
    for m_side in [5, 6, 10]:
        tau_m = generate_grid_tau(m_side, m_side).astype(np.float64)
        mu_m, phi_m = graph_laplacian_eig(tau_m)
        sel = np.abs(mu_m - mu_m[1]) < 1e-10
        sel[0] = False
        U_slow = phi_m[:, sel]
        B_slow = np.sum(U_slow ** 2, axis=1)
        # Single center node vs 4-center equal mixture (for even)
        p_single_center = np.zeros(m_side * m_side)
        p_single_center[(m_side // 2) * m_side + (m_side // 2)] = 1.0
        a_single = float(np.sum((U_slow.T @ p_single_center) ** 2))
        entry: dict[str, Any] = {
            "side": m_side,
            "mu1": float(mu_m[1]),
            "slow_sector_dim": int(U_slow.shape[1]),
            "A_slow_single_center": a_single,
            "B_slow_min": float(np.min(B_slow)),
            "B_slow_max": float(np.max(B_slow)),
        }
        if m_side % 2 == 0:
            p_four_center = np.zeros(m_side * m_side)
            c0, c1 = m_side // 2 - 1, m_side // 2
            for rr in (c0, c1):
                for cc in (c0, c1):
                    p_four_center[rr * m_side + cc] = 0.25
            entry["A_slow_four_center_mix"] = float(np.sum((U_slow.T @ p_four_center) ** 2))
        symmetry_check[f"{m_side}x{m_side}"] = entry

    return {
        "reg10_pair25_trajectories": reg10_pair25_trajectories,
        "reg10_pair25_gamma_scan": reg10_pair25_gamma_scan,
        "classical_pair24_check": classical_pair24_check,
        "regular_lattice_symmetry_check": symmetry_check,
    }


# ---------------------------------------------------------------------------
# 4. Exact 1200-graph 10x10 disordered ensemble (Fig. 15c, 15d, CL-09, CL-10, B1, B7)
# ---------------------------------------------------------------------------
def compute_ensemble_10x10() -> dict[str, Any]:
    f6 = np.load(PRECALC_DIR / "fig6_rightmost.npz")
    f78 = np.load(PRECALC_DIR / "fig78_groups.npz")
    f9 = np.load(PRECALC_DIR / "fig9_representative.npz")

    p_vals = f6["p"]
    re1_q = f6["re1"]        # (40, 30), negative values
    osc_q = f6["osc"]        # (40, 30)
    ipr_q = f78["ipr"][:, :, 0]        # (40, 30) group k'=1
    overlap_q = f78["overlap"][:, :, 0]

    n_p, n_runs = re1_q.shape
    mu1_mat = np.empty((n_p, n_runs))
    rate_cl_mat = np.empty((n_p, n_runs))
    ipr_cl_mat = np.empty((n_p, n_runs))
    overlap_cl_mat = np.empty((n_p, n_runs))
    w1_tot_mat = np.empty((n_p, n_runs))
    w1_no_mat = np.empty((n_p, n_runs))
    w1_os_mat = np.empty((n_p, n_runs))
    rewired_mask = np.zeros((n_p, n_runs), dtype=bool)
    tau_reg10 = generate_grid_tau(10, 10).astype(np.float64)

    for pi in range(n_p):
        p = float(p_vals[pi])
        for r in range(n_runs):
            tau = generate_rewired_grid_tau_guaranteed_connectivity(10, 10, p, seed=r).astype(np.float64)
            rewired_mask[pi, r] = not np.array_equal(tau, tau_reg10)
            mu, phi = graph_laplacian_eig(tau)
            mu1_mat[pi, r] = float(mu[1])
            rate_cl_mat[pi, r] = float(KAPPA_WORK * mu[1])

            # Basis-invariant slow-sector profile (handles 2-fold degeneracy on regular/near-regular grid!)
            prof = classical_slow_sector_profile(mu, phi, tol=1e-8)
            ipr_cl_mat[pi, r] = float(np.sum(prof ** 2))

            # Classical Louvain community overlap (exact same random_state=42 as reduce_sweep_groups.py)
            G = nx.from_numpy_array(tau)
            part = community_louvain.best_partition(G, random_state=LOUVAIN_SEED)
            n_comm = max(part.values()) + 1
            masses = np.zeros(n_comm)
            for node, cid in part.items():
                masses[cid] += prof[node]
            overlap_cl_mat[pi, r] = float(masses.max())

            # First-order weak-dephasing perturbation theory
            rt, rn, ro = first_order_weak_dephasing_rates(tau, j_phys=J_PHYS, gamma=GAMMA_WORK, tol_deg=1e-6)
            w1_tot_mat[pi, r] = rt
            w1_no_mat[pi, r] = rn
            w1_os_mat[pi, r] = ro

    # Sec. 9.4: exact p=0 regular 10x10 baselines and common-random-numbers audit at p=1e-4
    mu_reg10, phi_reg10 = graph_laplacian_eig(tau_reg10)
    prof_reg10_cl = classical_slow_sector_profile(mu_reg10, phi_reg10, tol=1e-8)
    ipr_cl_p0_exact = float(np.sum(prof_reg10_cl ** 2))
    unrewired_p0_mask = ~rewired_mask[0]
    p1e4_rewired_seeds = [int(r) for r in np.where(rewired_mask[0])[0]]
    unrewired_ipr_q_vals = ipr_q[0, unrewired_p0_mask]
    assert np.ptp(unrewired_ipr_q_vals) < 1e-12, "Unrewired regular realizations must share exact p=0 IPR"
    ipr_q_p0_exact = float(np.mean(unrewired_ipr_q_vals))
    p1e4_expected_rewired = float(n_runs * (1.0 - (1.0 - float(p_vals[0])) ** 180))

    rate_q_abs = -re1_q
    rate_q_mean = np.mean(rate_q_abs, axis=1)
    rate_q_std = np.std(rate_q_abs, axis=1)
    rate_w1_mean = np.mean(w1_tot_mat, axis=1)
    rate_w1_std = np.std(w1_tot_mat, axis=1)
    rate_w1_no_mean = np.mean(w1_no_mat, axis=1)
    rate_w1_os_mean = np.mean(w1_os_mat, axis=1)
    rate_cl_mean = np.mean(rate_cl_mat, axis=1)
    rate_cl_std = np.std(rate_cl_mat, axis=1)

    # Normalized to weak-disorder baseline p[0] = 1e-4
    q0 = float(rate_q_mean[0])
    w0 = float(rate_w1_mean[0])
    c0 = float(rate_cl_mean[0])

    # Global 1200-graph accuracy of first-order perturbation theory vs exact quantum
    ratios_1200 = (rate_q_abs / w1_tot_mat).ravel()
    pearson_r = float(np.corrcoef(rate_q_abs.ravel(), w1_tot_mat.ravel())[0, 1])

    # Key extrema (honestly documenting B1 classical dip at p->1 and B7 non-oscillating peak!)
    q_peak_idx = int(np.argmax(rate_q_mean))
    w1_no_peak_idx = int(np.argmax(rate_w1_no_mean))
    cl_peak_idx = int(np.argmax(rate_cl_mean))
    cl_dip_pct = float(100.0 * (rate_cl_mean[cl_peak_idx] - rate_cl_mean[-1]) / rate_cl_mean[cl_peak_idx])

    # Exact star K_{1,3} -> path P_4 rewiring counterexample (B1)
    star = np.array([[0, 1, 1, 1], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=float)
    path4 = star.copy()
    path4[0, 3] = path4[3, 0] = 0.0
    path4[2, 3] = path4[3, 2] = 1.0
    mu_star = float(graph_laplacian_eig(star)[0][1])
    mu_path4 = float(graph_laplacian_eig(path4)[0][1])

    # Canonical 10x10 p=0.15 representative graph (fig9_representative.npz) spatial overlap O_prof
    tau_f9 = f9["tau"].astype(np.float64)
    maps_f9 = f9["maps"]  # (3, 100), B(k,i) = K_k |Mat(v_k)_ii|^2
    mu_f9, phi_f9 = graph_laplacian_eig(tau_f9)
    prof_f9_cl = classical_slow_sector_profile(mu_f9, phi_f9)
    o_prof_f9_k1 = profile_cosine_overlap(maps_f9[0], prof_f9_cl)
    ipr_f9_q1 = float(np.sum((maps_f9[0] / maps_f9[0].sum()) ** 2))
    ipr_f9_cl1 = float(np.sum(prof_f9_cl ** 2))

    osc_frac = np.mean(osc_q, axis=1)
    osc_se = np.sqrt(np.clip(osc_frac * (1.0 - osc_frac), 0.0, None) / n_runs)

    # Finite-sample SEM / z-score of the 30-graph classical dip from cl_peak_idx to p=1
    cl_dip_sem = float(np.sqrt((rate_cl_std[cl_peak_idx] ** 2 + rate_cl_std[-1] ** 2) / n_runs))
    cl_dip_z = float((rate_cl_mean[cl_peak_idx] - rate_cl_mean[-1]) / cl_dip_sem)

    return {
        "n_p_values": int(n_p),
        "runs_per_p": int(n_runs),
        "total_graphs": int(n_p * n_runs),
        "J_phys": J_PHYS,
        "gamma": GAMMA_WORK,
        "kappa_working_point": KAPPA_WORK,
        "p": [float(x) for x in p_vals],
        "p0_exact_baseline": {
            "quantum_ipr_p0_exact": ipr_q_p0_exact,
            "classical_ipr_p0_exact": ipr_cl_p0_exact,
            "quantum_osc_frac_p0_exact": 1.0,
            "p1e4_rewired_seeds": p1e4_rewired_seeds,
            "p1e4_rewired_count": len(p1e4_rewired_seeds),
            "p1e4_expected_rewired_count": p1e4_expected_rewired,
            "p1e4_rewired_ipr_q": [float(ipr_q[0, r]) for r in p1e4_rewired_seeds],
            "p1e4_rewired_ipr_cl": [float(ipr_cl_mat[0, r]) for r in p1e4_rewired_seeds],
            "p1e4_unrewired_ipr_q_ptp": float(np.ptp(unrewired_ipr_q_vals)),
            "ipr_q_p1e4_inflation_over_p0_pct": float(100.0 * (np.mean(ipr_q[0]) - ipr_q_p0_exact) / ipr_q_p0_exact),
            "ipr_cl_p1e4_inflation_over_p0_pct": float(100.0 * (np.mean(ipr_cl_mat[0]) - ipr_cl_p0_exact) / ipr_cl_p0_exact),
            "quantum_ipr_growth_from_p0": float(np.mean(ipr_q[-1]) / ipr_q_p0_exact),
            "classical_ipr_growth_from_p0": float(np.mean(ipr_cl_mat[-1]) / ipr_cl_p0_exact),
            "rewired_count_per_p": [int(x) for x in np.sum(rewired_mask, axis=1)],
        },
        "ipr_q_mean": [float(x) for x in np.mean(ipr_q, axis=1)],
        "ipr_q_std": [float(x) for x in np.std(ipr_q, axis=1)],
        "ipr_q_q25": [float(x) for x in np.percentile(ipr_q, 25, axis=1)],
        "ipr_q_median": [float(x) for x in np.percentile(ipr_q, 50, axis=1)],
        "ipr_q_q75": [float(x) for x in np.percentile(ipr_q, 75, axis=1)],
        "ipr_cl_mean": [float(x) for x in np.mean(ipr_cl_mat, axis=1)],
        "ipr_cl_std": [float(x) for x in np.std(ipr_cl_mat, axis=1)],
        "ipr_cl_q25": [float(x) for x in np.percentile(ipr_cl_mat, 25, axis=1)],
        "ipr_cl_median": [float(x) for x in np.percentile(ipr_cl_mat, 50, axis=1)],
        "ipr_cl_q75": [float(x) for x in np.percentile(ipr_cl_mat, 75, axis=1)],
        "ipr_ratio_q_over_cl": [float(a / b) for a, b in zip(np.mean(ipr_q, axis=1), np.mean(ipr_cl_mat, axis=1))],
        "overlap_q_mean": [float(x) for x in np.mean(overlap_q, axis=1)],
        "overlap_q_std": [float(x) for x in np.std(overlap_q, axis=1)],
        "overlap_cl_mean": [float(x) for x in np.mean(overlap_cl_mat, axis=1)],
        "overlap_cl_std": [float(x) for x in np.std(overlap_cl_mat, axis=1)],
        "osc_frac": [float(x) for x in osc_frac],
        "osc_frac_se": [float(x) for x in osc_se],
        "rate_q_mean": [float(x) for x in rate_q_mean],
        "rate_q_std": [float(x) for x in rate_q_std],
        "rate_q_q25": [float(x) for x in np.percentile(rate_q_abs, 25, axis=1)],
        "rate_q_median": [float(x) for x in np.percentile(rate_q_abs, 50, axis=1)],
        "rate_q_q75": [float(x) for x in np.percentile(rate_q_abs, 75, axis=1)],
        "rate_q_norm_mean": [float(x) for x in rate_q_mean / q0],
        "rate_q_norm_std": [float(x) for x in rate_q_std / q0],
        "rate_q_norm_q25": [float(x) for x in np.percentile(rate_q_abs, 25, axis=1) / q0],
        "rate_q_norm_median": [float(x) for x in np.percentile(rate_q_abs, 50, axis=1) / q0],
        "rate_q_norm_q75": [float(x) for x in np.percentile(rate_q_abs, 75, axis=1) / q0],
        "rate_weak1_mean": [float(x) for x in rate_w1_mean],
        "rate_weak1_std": [float(x) for x in rate_w1_std],
        "rate_weak1_norm_mean": [float(x) for x in rate_w1_mean / w0],
        "rate_weak1_norm_std": [float(x) for x in rate_w1_std / w0],
        "rate_weak1_norm_q25": [float(x) for x in np.percentile(w1_tot_mat, 25, axis=1) / w0],
        "rate_weak1_norm_median": [float(x) for x in np.percentile(w1_tot_mat, 50, axis=1) / w0],
        "rate_weak1_norm_q75": [float(x) for x in np.percentile(w1_tot_mat, 75, axis=1) / w0],
        "rate_weak1_nonosc_mean": [float(x) for x in rate_w1_no_mean],
        "rate_weak1_osc_mean": [float(x) for x in rate_w1_os_mean],
        "mu1_mean": [float(x) for x in np.mean(mu1_mat, axis=1)],
        "mu1_std": [float(x) for x in np.std(mu1_mat, axis=1)],
        "rate_cl_mu1_mean": [float(x) for x in rate_cl_mean],
        "rate_cl_mu1_std": [float(x) for x in rate_cl_std],
        "rate_cl_norm_mean": [float(x) for x in rate_cl_mean / c0],
        "rate_cl_norm_std": [float(x) for x in rate_cl_std / c0],
        "rate_cl_norm_q25": [float(x) for x in np.percentile(rate_cl_mat, 25, axis=1) / c0],
        "rate_cl_norm_median": [float(x) for x in np.percentile(rate_cl_mat, 50, axis=1) / c0],
        "rate_cl_norm_q75": [float(x) for x in np.percentile(rate_cl_mat, 75, axis=1) / c0],
        "summary": {
            "exact_to_weak1_ratio_mean": float(np.mean(ratios_1200)),
            "exact_to_weak1_ratio_std": float(np.std(ratios_1200)),
            "exact_vs_weak1_pearson_r": pearson_r,
            "quantum_peak_p": float(p_vals[q_peak_idx]),
            "quantum_peak_rate_over_gamma": float(rate_q_mean[q_peak_idx] / GAMMA_WORK),
            "weak1_nonosc_peak_p": float(p_vals[w1_no_peak_idx]),
            "weak1_nonosc_peak_rate_over_gamma": float(rate_w1_no_mean[w1_no_peak_idx] / GAMMA_WORK),
            "classical_peak_p": float(p_vals[cl_peak_idx]),
            "classical_peak_rate": float(rate_cl_mean[cl_peak_idx]),
            "classical_p0_rate": float(rate_cl_mean[0]),
            "classical_p1_rate": float(rate_cl_mean[-1]),
            "classical_max_growth_factor": float(rate_cl_mean[cl_peak_idx] / rate_cl_mean[0]),
            "classical_high_p_dip_pct": cl_dip_pct,
            "classical_high_p_dip_sem_diff": cl_dip_sem,
            "classical_high_p_dip_z_score": cl_dip_z,
            "quantum_ipr_growth_factor": float(np.mean(ipr_q[-1]) / np.mean(ipr_q[0])),
            "classical_ipr_growth_factor": float(np.mean(ipr_cl_mat[-1]) / np.mean(ipr_cl_mat[0])),
            "quantum_ipr_growth_from_p0": float(np.mean(ipr_q[-1]) / ipr_q_p0_exact),
            "classical_ipr_growth_from_p0": float(np.mean(ipr_cl_mat[-1]) / ipr_cl_p0_exact),
            "max_ipr_ratio_q_over_cl": float(np.max(np.mean(ipr_q, axis=1) / np.mean(ipr_cl_mat, axis=1))),
            "max_ipr_ratio_p": float(p_vals[int(np.argmax(np.mean(ipr_q, axis=1) / np.mean(ipr_cl_mat, axis=1)))]),
        },
        "star_to_path_counterexample": {
            "K13_mu1": mu_star,
            "P4_mu1": mu_path4,
            "P4_exact": float(2.0 - np.sqrt(2.0)),
        },
        "fig9_rep_10x10_p015": {
            "L_avg_rep": float(f9["rep_val"]),
            "laplacian_mu1": float(mu_f9[1]),
            "profile_overlap_O_prof_k1": o_prof_f9_k1,
            "ipr_quantum_k1": ipr_f9_q1,
            "ipr_fiedler": ipr_f9_cl1,
        },
    }


# ---------------------------------------------------------------------------
# 5. Stochastic Coupled-Waveguide Isomorphism MC verification (Sec. 9.1)
# ---------------------------------------------------------------------------
def compute_tier1_waveguide_mc() -> dict[str, Any]:
    """Verify exact equivalence of Stratonovich stochastic coupled waveguides
    i d(alpha_k)/dt = -J sum_m tau_{km} alpha_m + xi_k(t) alpha_k,
    E[xi_k(t) xi_l(t')] = gamma delta_{kl} delta(t - t'),
    against the exact single-photon Lindblad master equation on the dimer.
    """
    rng = np.random.default_rng(SEED_WAVEGUIDE_MC)
    n_traj = 40000
    t_final = 5.0
    n_steps = 250
    dt = t_final / n_steps

    # Asymmetric complex coherent initial state
    psi0 = np.array([np.sqrt(0.7), np.sqrt(0.3) * np.exp(1j * np.pi / 3.0)], dtype=np.complex128)
    rho0 = np.outer(psi0, psi0.conj())

    # Exact Lindblad evolution
    tau2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    L2 = build_liouvillian_dense(tau2, J_CODE, GAMMA_WORK)
    # Split-step unitary propagator for half-step: exp(-i H dt/2) where H = -J_phys sigma_x
    c_h = np.cos(J_PHYS * dt / 2.0)
    s_h = 1j * np.sin(J_PHYS * dt / 2.0)
    U_half = np.array([[c_h, s_h], [s_h, c_h]], dtype=np.complex128)

    # Exact Stratonovich phase step: exp(-i dW_k) with dW_k ~ N(0, gamma * dt)
    alpha = np.tile(psi0[:, None], (1, n_traj))  # (2, n_traj)
    sigma_phase = np.sqrt(GAMMA_WORK * dt)

    check_steps = [50, 100, 150, 200, 250]
    checkpoints = []
    max_err_gamma = 0.0
    for step in range(1, n_steps + 1):
        alpha = U_half @ alpha
        dW = rng.normal(0.0, sigma_phase, size=(2, n_traj))
        alpha *= np.exp(-1j * dW)
        alpha = U_half @ alpha
        if step in check_steps:
            t_cur = step * dt
            C_mc = (alpha @ alpha.conj().T) / n_traj
            rho_ex = expm_multiply(L2 * t_cur, rho0.flatten("F")).reshape(2, 2, order="F")
            err = float(np.max(np.abs(C_mc - rho_ex)))
            max_err_gamma = max(max_err_gamma, err)
            checkpoints.append({
                "t": float(t_cur),
                "max_abs_C_minus_rho": err,
                "C_00_mc": float(C_mc[0, 0].real),
                "rho_00_exact": float(rho_ex[0, 0].real),
                "abs_C_01_mc": float(abs(C_mc[0, 1])),
                "abs_rho_01_exact": float(abs(rho_ex[0, 1])),
            })

    return {
        "N": 2,
        "J_phys": J_PHYS,
        "gamma": GAMMA_WORK,
        "noise_correlator": "E[xi_k(t) xi_l(t')] = gamma * delta_{kl} * delta(t - t') (Stratonovich)",
        "n_trajectories": n_traj,
        "n_steps": n_steps,
        "seed": SEED_WAVEGUIDE_MC,
        "max_abs_error_over_checkpoints": float(max_err_gamma),
        "checkpoints": checkpoints,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[1/5] Computing exact N=2 dimer benchmark...")
    dimer = compute_dimer_exact()
    print(f"      -> done ({time.perf_counter() - t0:.2f}s), num err={dimer['numeric_crosscheck_max_err']:.2e}")

    t1 = time.perf_counter()
    print("[2/5] Computing canonical 6x6 spectral crossover, frozen Sec. 8 pair, trajectories & 30-graph ensemble...")
    sec8 = compute_sec8_suite()
    print(f"      -> done ({time.perf_counter() - t1:.2f}s), "
          f"mu1*s*={sec8['sec8_classical_exact']['mu1_s_star']:.6f} (B3 err={sec8['sec8_classical_exact']['gamma_invariance_max_err']:.2e}), "
          f"peak dD_max={sec8['sec8_pair_gamma_scan']['peak_delta_D_max']:.4f} at g/J={sec8['sec8_pair_gamma_scan']['peak_delta_D_max_gamma_over_J']}")

    t2 = time.perf_counter()
    print("[3/5] Computing regular 10x10 pair (2,5) coherence decomposition, fast layer & classical (2,4)...")
    reg10 = compute_regular_10x10_suite()
    print(f"      -> done ({time.perf_counter() - t2:.2f}s), "
          f"t*(0.2)={reg10['reg10_pair25_trajectories']['crossing_t_star']:.6f}, "
          f"u*_exact={reg10['reg10_pair25_gamma_scan']['u_star_exact']:.10f}, "
          f"classical (2,4) crosses={reg10['classical_pair24_check']['crosses']}")

    t3 = time.perf_counter()
    print("[4/5] Computing 1200-graph 10x10 disordered ensemble (classical Laplacian, Louvain, 1st-order weak dephasing)...")
    ens10 = compute_ensemble_10x10()
    print(f"      -> done ({time.perf_counter() - t3:.2f}s), "
          f"1st-order ratio={ens10['summary']['exact_to_weak1_ratio_mean']:.4f}+/-{ens10['summary']['exact_to_weak1_ratio_std']:.4f}, "
          f"r={ens10['summary']['exact_vs_weak1_pearson_r']:.4f}, "
          f"cl dip={ens10['summary']['classical_high_p_dip_pct']:.2f}%")

    t4 = time.perf_counter()
    print("[5/5] Computing Tier 1 stochastic coupled-waveguide Monte Carlo verification...")
    mc_t1 = compute_tier1_waveguide_mc()
    print(f"      -> done ({time.perf_counter() - t4:.2f}s), max |C - rho|={mc_t1['max_abs_error_over_checkpoints']:.4e}")

    total_sec = round(time.perf_counter() - t0, 3)

    payload: dict[str, Any] = {
        "metadata": {
            "script": "scripts/sim_classical_comparison.py",
            "python": sys.version.split()[0],
            "repository": "https://github.com/alpha7en/mpemba_quantum_effect",
            "J_phys": J_PHYS,
            "J_code": J_CODE,
            "gamma_working": GAMMA_WORK,
            "gamma_over_J_working": GAMMA_OVER_J_WORK,
            "kappa_working": KAPPA_WORK,
            "seeds": {
                "waveguide_mc": SEED_WAVEGUIDE_MC,
                "ensemble_6x6_p015": f"{SEED_6X6_ENSEMBLE_BASE}..{SEED_6X6_ENSEMBLE_BASE + 29}",
                "ensemble_10x10_p_sweep": "0..29 (identical to scripts/run_sweep_rightmost.py)",
                "louvain": LOUVAIN_SEED,
            },
            "total_runtime_sec": total_sec,
        },
        "dimer_exact": dimer,
        "sec8_classical_exact": sec8["sec8_classical_exact"],
        "sec8_spectral_scan": sec8["sec8_spectral_scan"],
        "sec8_pair_gamma_scan": sec8["sec8_pair_gamma_scan"],
        "sec8_pair_trajectories": sec8["sec8_pair_trajectories"],
        "regular_6x6_crossover": sec8["regular_6x6_crossover"],
        "sec8_selection_comparison": sec8["sec8_selection_comparison"],
        "reg10_pair25_trajectories": reg10["reg10_pair25_trajectories"],
        "reg10_pair25_gamma_scan": reg10["reg10_pair25_gamma_scan"],
        "classical_pair24_check": reg10["classical_pair24_check"],
        "regular_lattice_symmetry_check": reg10["regular_lattice_symmetry_check"],
        "ensemble10_p_sweep": ens10,
        "tier1_stochastic_waveguide_mc": mc_t1,
    }

    # Final hard assertions
    assert payload["dimer_exact"]["numeric_crosscheck_max_err"] < 1e-12
    assert payload["sec8_classical_exact"]["gamma_invariance_max_err"] < 1e-11
    assert payload["sec8_pair_gamma_scan"]["peak_exceeds_classical_limit"] is True
    assert payload["reg10_pair25_trajectories"]["D_pop_crosses_on_0_to_10"] is False
    assert payload["reg10_pair25_trajectories"]["permanent_overtaking_on_tstar_to_60"] is True
    assert 27.0 < payload["reg10_pair25_trajectories"]["t_star_hs"] < 27.2
    assert abs(payload["ensemble10_p_sweep"]["p0_exact_baseline"]["classical_ipr_p0_exact"] - 0.0125) < 1e-12
    assert payload["ensemble10_p_sweep"]["p0_exact_baseline"]["p1e4_rewired_seeds"] == [0, 14, 16]
    assert payload["classical_pair24_check"]["crosses"] is False
    assert payload["tier1_stochastic_waveguide_mc"]["max_abs_error_over_checkpoints"] < 1e-2

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nALL SIMULATIONS COMPLETE in {total_sec}s -> {OUT_JSON}")


if __name__ == "__main__":
    main()
