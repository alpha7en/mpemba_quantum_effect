# Quantum Mpemba Effect in Disordered Lattices

[![DOI](https://zenodo.org/badge/1191862213.svg)](https://doi.org/10.5281/zenodo.24721919)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-pytest-green.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Simulation library (`qdyn_research`), symbolic verification suite, precomputed benchmark datasets, and publication figure scripts for the paper:

> **"Quantum Mpemba Effect in Disordered Lattices"**
> P. E. Chuklanov, M. A. Less, P. V. Zakharenko, D. E. Zaitsev, and A. P. Alodjants (2026).

The study investigates single-photon dissipative dynamics on regular and Watts–Strogatz-rewired 2D optical waveguide lattices governed by the Lindblad master equation with coherent nearest-neighbor hopping $`J = 1/2`$ and local site dephasing $`\gamma`$, together with its exact correspondence to phase-noisy classical waveguide arrays and its strong-dephasing classical Markov diffusion limit ($`\kappa = 2J^2/\gamma`$, combinatorial graph Laplacian $`\mathsf{L}_G = Z - \tau`$).

---

## Quick start

```bash
git clone https://github.com/alpha7en/mpemba_quantum_effect.git
cd mpemba_quantum_effect
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Run the fast verification suite and symbolic analytical checks (Sec. 9 & Appendix A):

```bash
pytest
python scripts/verify_classical_sympy.py
```

---

## Repository structure

| Path | Contents |
| :--- | :--- |
| `src/qdyn_research/` | Core scientific package: `liouvillian.py` (dense/sparse generator), `spectral.py` (dense & rightmost Arnoldi solvers), `topology.py` (2D grid & connected Watts–Strogatz rewiring), `metrics.py` (modal projections, excitability maps, IPR, relative entropy), `mpemba.py` (phase-aware greedy state engineering, Eqs. 18–19), `simulation.py`, `mpemba_validation.py`, `plot_style.py` |
| `scripts/` | Executable reproduction scripts for Figs. 1–15, Tables 1–2, heavy sweeps, and analytical verification (`verify_classical_sympy.py`, `sim_classical_comparison.py`) |
| `scripts/precalc/` | Canonical $`6 \times 6`$ ($`p = 0.15`$) graph fingerprint, precomputed figure reductions (`fig1`–`fig9`, `dirichlet_benchmark_30k.npz`), and `classical_comparison.json` (Sec. 9 & Figs. 14–15) |
| `paper/` | Springer Nature (`sn-jnl`) LaTeX manuscript (`main.tex`, `sections/classical_analysis.tex`, `sections/classical_appendix.tex`, `refs.bib`, 32 standalone vector figure PDFs, and compiled `main.pdf`) |
| `tests/` | Automated `pytest` suite (`test_kernels.py`, `test_artifacts.py`, `test_classical.py`, `test_slow.py`) |
| `docs/REPRODUCING.md` | Figure-by-figure data provenance, seeds, and model conventions |
| `CITATION.cff`, `.zenodo.json`, `LICENSE` | Machine-readable citation metadata (CFF 1.2.0 / Zenodo) and MIT license |

---

## Model conventions

- **Generator:** $`\dot{\hat{\rho}} = -i[\hat{H}, \hat{\rho}] + \gamma \sum_k (\hat{n}_k \hat{\rho} \hat{n}_k - \frac{1}{2}\{\hat{n}_k^2, \hat{\rho}\})`$ with $`\hat{H} = -J \sum_{k,l} \tau_{k,l} \hat{a}_k^\dagger \hat{a}_l`$.
- **Units:** physical hopping $`J = 1/2`$ corresponds to code parameter `J = 1.0` in `qdyn_research.liouvillian.build_liouvillian_dense` (verified to machine precision in `tests/test_kernels.py`); the main working point $`\gamma = 0.1`$ gives $`\gamma/J = 0.2`$.
- **Classical limits (Sec. 9 & Appendix A):**
  - *Phase-noisy classical waveguides:* white Stratonovich phase noise with $`\overline{\xi_k(t)\xi_l(t')} = \gamma\,\delta_{kl}\delta(t - t')`$ reproduces the exact single-excitation Lindblad equation for the coherence matrix $`\mathcal{C}_{kl} = \overline{\alpha_k \alpha_l^*}`$.
  - *Strong-dephasing Markov limit ($`\gamma \gg J z_{\max}`$):* diagonal populations obey $`\dot{\mathbf{P}}^{\mathrm{cl}} = -\kappa\,\mathsf{L}_G \mathbf{P}^{\mathrm{cl}}`$ with $`\kappa = 2J^2/\gamma`$, leading relaxation rate $`\kappa\mu_1`$, and $`\gamma`$-invariant scaled crossing time $`\mu_1 s^* = 0.340561`$ on the canonical $`6 \times 6`$ graph.

---

## Reproducing all figures, tables, and derivations

All plotting scripts read cached reductions in `scripts/precalc/` and write publication-ready vector PDFs to `paper/figures/` in seconds. See [`docs/REPRODUCING.md`](docs/REPRODUCING.md) for full recomputation instructions and RNG seeds.

| Paper item | Script | Cached data / seed |
| :--- | :--- | :--- |
| Fig. 1 (Sec. 4) | `python scripts/fig1_grouped_modes.py` | `precalc/fig1_modes.npz` (deterministic) |
| Fig. 2 (Sec. 5) | `python scripts/fig2_projection_bars_and_modes.py` | `precalc/fig2_projections.npz` (deterministic) |
| Fig. 3 (Sec. 5) | `python scripts/fig3_relaxation_dynamics.py` | `precalc/fig3_dynamics.npz` (deterministic) |
| Fig. 4 (Sec. 6) | `python scripts/fig4_average_path_length.py` | `precalc/fig4_pathlength.npz` |
| Fig. 5 (Sec. 6) | `python scripts/fig5_topology_and_spectrum.py` | `precalc/fig5_spectra.npz` |
| Fig. 6 (Sec. 7) | `python scripts/fig6_lambda_visualization.py` | `precalc/fig6_rightmost.npz` |
| Fig. 7 (Sec. 7) | `python scripts/fig7_ipr_visualization.py` | `precalc/fig78_groups.npz` |
| Fig. 8 (Sec. 7) | `python scripts/fig8_overlap.py` | `precalc/fig78_groups.npz` (Louvain seed `42`) |
| Figs. 9–10 (Sec. 7) | `python scripts/fig9_task_b_heatmap.py` | `precalc/fig9_representative.npz` |
| Figs. 11–12 (Sec. 8) | `python scripts/fig11_algorithm_visual.py` | `precalc/paper_graph_6x6_p015.npz` |
| Fig. 13 (Sec. 8) | `python scripts/fig10_random_benchmark.py` | `precalc/dirichlet_benchmark_30k.npz` (seed `7`) |
| Sec. 9 & Tables 1–2 dataset | `python scripts/sim_classical_comparison.py` | writes `precalc/classical_comparison.json` (~90 s, deterministic seeds `2026`, `1000..1029`, `0..29`, `42`) |
| Fig. 14 (Sec. 9.2–9.3) | `python scripts/fig14_classical_crossover.py` | `precalc/classical_comparison.json` |
| Fig. 15 (Sec. 9.4) | `python scripts/fig15_classical_ensemble.py` | `precalc/classical_comparison.json` |
| Sec. 9 & Appendix A proofs | `python scripts/verify_classical_sympy.py` | SymPy + SciPy (`9/9` analytical modules, deterministic) |

---

## Verification & tests

```bash
# Fast smoke, artifact, and classical-limit tests (~10 s)
pytest

# Full heavy verification suite (includes dense 1296x1296 eigensolves)
pytest -m slow

# Symbolic + numerical audit of all Sec. 9 & Appendix A identities
python scripts/verify_classical_sympy.py
```

---

## Citation

For the software and precomputed datasets, cite `mpemba_quantum_effect` 1.0.0 (2026), [doi:10.5281/zenodo.24721920](https://doi.org/10.5281/zenodo.24721920) (version 1.0.0) or [doi:10.5281/zenodo.24721919](https://doi.org/10.5281/zenodo.24721919) (all versions). Machine-readable citation metadata is provided in [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json).

Please cite the accompanying article:

```bibtex
@article{Chuklanov2026Mpemba,
  title   = {Quantum Mpemba Effect in Disordered Lattices},
  author  = {Chuklanov, P. E. and Less, M. A. and Zakharenko, P. V. and Zaitsev, D. E. and Alodjants, A. P.},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
