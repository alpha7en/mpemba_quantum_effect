"""Fast tests for the Sec. 8 Eq. (18) phase-aware heuristic and Sec. 9 / App. A classical limits."""
import json
from pathlib import Path

import numpy as np

from qdyn_research.liouvillian import build_liouvillian_dense
from qdyn_research.metrics import calculate_excitability_map
from qdyn_research.mpemba import find_guaranteed_mpemba_dense
from qdyn_research.spectral import analyze_liouvillian_modes_dense

PRECALC = Path(__file__).resolve().parent.parent / "scripts" / "precalc"
GRAPH = PRECALC / "paper_graph_6x6_p015.npz"
CLASSICAL_JSON = PRECALC / "classical_comparison.json"


def test_mpemba_eq18_phase_aware_selection_on_canonical_graph():
    """Verify Eq. (18) phase-aware greedy selection matches canonical M=3 ({17,22,23})
    and avoids opposite-sign cancellation at M=4 ({17,22,23,30}, score ~1590 vs naive ~802)."""
    z = np.load(GRAPH)
    tau = z["tau"]
    n = tau.shape[0]
    L = build_liouvillian_dense(tau, 1.0, 0.1)
    evals, right = analyze_liouvillian_modes_dense(L)
    left = np.linalg.inv(right).conj().T
    ex_map = calculate_excitability_map(left, right, 1, n)

    vec_hot, _vec_ratio, vec_score, history = find_guaranteed_mpemba_dense(
        left, right, n, ex_map, mode_idx=1, return_history=True
    )
    hot_idx = int(np.argmax(np.diag(vec_hot.reshape(n, n)).real))
    cold_diag = np.diag(vec_score.reshape(n, n)).real
    cold_nodes = sorted(np.where(cold_diag > 1e-12)[0].tolist())

    assert hot_idx == 1
    assert cold_nodes == [17, 22, 23]

    by_m = {h["m"]: h for h in history}
    assert sorted(by_m[3]["nodes"].tolist()) == [17, 22, 23]
    assert abs(by_m[3]["score"] - 1671.04) < 1.0
    # At M=4, phase-aware rule selects node 30 (same sign) rather than node 5 (opposite sign)
    assert sorted(by_m[4]["nodes"].tolist()) == [17, 22, 23, 30]
    assert by_m[4]["score"] > 1500.0


def test_dimer_ep_and_strong_dephasing_laplacian_limit():
    """Closed-form N=2 dimer EP at gamma/J = 4 (J_phys=0.5 -> gamma=2.0) and
    strong-dephasing combinatorial Laplacian rate kappa * mu_1 = 2 J^2 mu_1 / gamma."""
    tau = np.array([[0, 1], [1, 0]], dtype=float)
    # Physical J=0.5 corresponds to J_code=1.0
    L_ep = build_liouvillian_dense(tau, 1.0, 2.0)
    ev_ep = np.sort_complex(np.linalg.eigvals(L_ep))
    nonzero = ev_ep[np.abs(ev_ep) > 1e-10]
    # At EP (gamma = 4J = 2): eigenvalues are -1, -1 (defective), -2
    assert np.allclose(np.sort(nonzero.real), [-2.0, -1.0, -1.0], atol=1e-6)

    # Strong dephasing: gamma = 50 -> gamma/J = 100, kappa*mu_1 = 2*(0.25)*2/50 = 0.02
    gamma = 50.0
    L_strong = build_liouvillian_dense(tau, 1.0, gamma)
    ev_s = np.linalg.eigvals(L_strong)
    slowest = max(ev_s[np.abs(ev_s) > 1e-12].real)
    kappa_mu1 = 2.0 * (0.5 ** 2) * 2.0 / gamma
    assert abs((-slowest) - kappa_mu1) / kappa_mu1 < 1e-3


def test_classical_comparison_dataset_present_and_consistent():
    """Verify precomputed Sec. 9 / Figs. 14-15 dataset matches reported headline benchmarks."""
    assert CLASSICAL_JSON.exists(), "Run scripts/sim_classical_comparison.py to generate dataset"
    data = json.loads(CLASSICAL_JSON.read_text(encoding="utf-8"))
    cl = data["sec8_classical_exact"]
    assert abs(cl["mu1_s_star"] - 0.340561) < 1e-4
    assert abs(cl["D_star_cl"] - 1.0531) < 1e-3
    assert abs(cl["delta_D_max_cl"] - 0.1862) < 1e-3
    assert data["classical_pair24_check"]["crosses"] is False
    assert abs(data["reg10_pair25_gamma_scan"]["u_star_exact"] - 0.1627574768) < 1e-8
