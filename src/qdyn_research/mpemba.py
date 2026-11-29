import numpy as np

from .metrics import entropic_distance, get_projection_coefficient


# Mpemba search helpers used by fig_9_10_11 scripts and Sec. 8 / Eq. (18).
def find_guaranteed_mpemba_dense(left_vecs, right_vecs, n_sites, excitability_map, mode_idx=1, distance_order="C", return_history=False):
    """Select hot/cold pair via the phase-aware greedy rule (Eq. 18) and score (Eq. 19)."""
    w_vec = left_vecs[:, mode_idx]
    v_vec = right_vecs[:, mode_idx]

    dark_node = int(np.argmin(excitability_map))
    rho_hot = np.zeros((n_sites, n_sites), dtype=complex)
    rho_hot[dark_node, dark_node] = 1.0
    vec_hot = rho_hot.flatten(order=distance_order)

    c_hot = np.abs(get_projection_coefficient(w_vec, v_vec, vec_hot))
    d_hot = entropic_distance(vec_hot, n_sites, reshape_order=distance_order)

    # Complex single-site projection coefficients c_1(j) for phase-aware greedy selection (Eq. 18)
    c_sites = np.empty(n_sites, dtype=complex)
    for node in range(n_sites):
        rho_j = np.zeros((n_sites, n_sites), dtype=complex)
        rho_j[node, node] = 1.0
        c_sites[node] = get_projection_coefficient(
            w_vec, v_vec, rho_j.flatten(order=distance_order)
        )

    first_node = int(np.argmax(np.abs(c_sites)))
    selected = [first_node]
    remaining = set(range(n_sites)) - {first_node}
    accumulated = c_sites[first_node]

    best_ratio = -1.0
    best_score = -1.0
    best_ratio_vec = None
    best_score_vec = None

    history = []

    for m in range(2, int(n_sites / 2) + 1):
        # Greedily add the site maximizing |sum_{j in S_m} c_1(j)| (Eq. 18)
        next_node = max(remaining, key=lambda j: abs(accumulated + c_sites[j]))
        selected.append(next_node)
        remaining.remove(next_node)
        accumulated = accumulated + c_sites[next_node]

        chosen = np.array(selected, dtype=int)
        rho_cold = np.zeros((n_sites, n_sites), dtype=complex)
        for node in chosen:
            rho_cold[node, node] = 1.0 / m
        vec_cold = rho_cold.flatten(order=distance_order)

        c_cold = np.abs(get_projection_coefficient(w_vec, v_vec, vec_cold))
        d_cold = entropic_distance(vec_cold, n_sites, reshape_order=distance_order)

        valid = d_cold < d_hot
        if not valid:
            history.append({
                "m": m, "nodes": chosen, "vec_mix": vec_cold, "c_mix": c_cold, "d_mix": d_cold,
                "ratio": 0.0, "gap": 0.0, "score": 0.0, "valid": False
            })
            continue

        ratio = (c_cold / (c_hot + 1e-15)) ** 2
        score = ratio * np.abs(d_cold - d_hot)

        history.append({
            "m": m, "nodes": chosen, "vec_mix": vec_cold, "c_mix": c_cold, "d_mix": d_cold,
            "ratio": ratio, "gap": np.abs(d_cold - d_hot), "score": score, "valid": True
        })

        if ratio > best_ratio:
            best_ratio = ratio
            best_ratio_vec = vec_cold
        if score > best_score:
            best_score = score
            best_score_vec = vec_cold

    if best_ratio_vec is None:
        rho_def = np.zeros((n_sites, n_sites), dtype=complex)
        rho_def[first_node, first_node] = 1.0
        best_ratio_vec = rho_def.flatten(order=distance_order)

    if best_score_vec is None:
        best_score_vec = best_ratio_vec

    if return_history:
        return vec_hot, best_ratio_vec, best_score_vec, history
    return vec_hot, best_ratio_vec, best_score_vec

