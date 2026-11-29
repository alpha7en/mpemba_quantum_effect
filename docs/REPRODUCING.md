# Reproducing the figures, tables, and analytical proofs

Every figure in the paper is produced by a script in `scripts/` (run from the repository root, e.g.,
`python scripts/figN_*.py`, or from `scripts/`). Heavy computations are cached in `scripts/precalc/`;
the plotting layer can always be re-run from the caches alone in seconds. This document maps each
paper item to its script, data dependency, and randomness policy.

## Randomness policy

Each stochastic artifact in this repository is in one of two states:

1. **Regenerable** — produced by a committed script with an explicit integer seed; deleting the data
   and re-running the script reproduces it (bit-exactly where stated).
2. **Stored realization** — a specific random graph realization used for the paper's illustrative
   single-graph figures is provided as a data artifact (with provenance and self-verification
   fingerprints where applicable).

## Figure and proof map

| Paper item | Output PDF(s) / artifact | Script | Data / randomness |
|---|---|---|---|
| Fig. 1 | `10x10main_without_numbers.pdf` | `fig1_grouped_modes.py` | deterministic (regular $10\times 10$ grid, dense eig); cache `fig1_modes.npz` |
| Fig. 2 | `new_tabled_10x10_bar_chart_log_ENG_new_8STATES.pdf` | `fig2_projection_bars_and_modes.py` | deterministic; cache `fig2_projections.npz` |
| Fig. 3 | `9states_modes_simulation_line_10x10_with_selection_ENG.pdf` | `fig3_relaxation_dynamics.py` | deterministic (ODE integration, $\gamma=0.1$); cache `fig3_dynamics.npz` |
| Fig. 4 | `log10x10_p_L.pdf`, `log10x10_p_L_SCALED.pdf` | `fig4_average_path_length.py` | ensemble statistics (1000 graphs/$p$, single-pass rewiring, $L_{\mathrm{avg}}$ on LCC); cache `fig4_pathlength.npz` |
| Fig. 5 | `with_examples_{1,2,3}.pdf` | `fig5_topology_and_spectrum.py` | representative connected realizations stored in `fig5_spectra.npz`; cacheless fallback uses Algorithm 1 (`generate_rewired_grid_tau_guaranteed_connectivity`) |
| Fig. 6 | `re1_p_log.pdf`, `oscfrac_p_log.pdf`, `im1_p_log.pdf`, `sep_p_log.pdf` | `fig6_lambda_visualization.py` | corrected rightmost-mode sweep (`fig6_rightmost.npz`) |
| Fig. 7 | `10x10_IPR_group_k_{1,2,3}.pdf` | `fig7_ipr_visualization.py` | group reduction `fig78_groups.npz` from corrected rightmost-mode sweep |
| Fig. 8 | `10x10_overlap_group_k_{1,2,3}.pdf` | `fig8_overlap.py` | same group reduction; Louvain seeded (`random_state=42`) |
| Figs. 9–10 | `Task_B_..._part1.pdf`, `..._part2.pdf` | `fig9_task_b_heatmap.py` | representative $10\times 10$ graph stored in `fig9_representative.npz` |
| Figs. 11–12 | `Step1_Three_Modes.pdf`, `final_hot_state.pdf`, `final_cold_state.pdf` | `fig11_algorithm_visual.py` | canonical $6\times 6$ graph (`paper_graph_6x6_p015.npz`) + phase-aware Eq. (18) rule in `qdyn_research/mpemba.py` |
| Fig. 13 | `alg_compare.pdf` | `fig10_random_benchmark.py` | benchmark data `dirichlet_benchmark_30k.npz` (`SEED=7`) |
| Sec. 9 & Tables 1–2 | `scripts/precalc/classical_comparison.json` | `sim_classical_comparison.py` | deterministic (~90 s): waveguide MC (`seed=2026`), 30-graph $6\times 6$ benchmark (`seeds=1000..1029`), 1200-graph $10\times 10$ ensemble (`seeds=0..29` matching `run_sweep_rightmost.py`), Louvain (`seed=42`) |
| Fig. 14 | `fig_classical_crossover_{rates,petermann,traj,metrics}.pdf` | `fig14_classical_crossover.py` | reads `precalc/classical_comparison.json` (~2 s) |
| Fig. 15 | `fig_classical_{reg10_decomp,reg10_fastlayer,ens10_ipr,ens10_rates}.pdf` | `fig15_classical_ensemble.py` | reads `precalc/classical_comparison.json` (~2 s) |
| Sec. 9 & App. A proofs | stdout (`9/9` modules `PASS`) | `verify_classical_sympy.py` | deterministic SymPy + SciPy verification (~15 s) |

## Key data artifacts

**`precalc/paper_graph_6x6_p015.npz`** (git-tracked, ~16 KB) — the exact $6\times 6$, $p=0.15$ disorder
realization used in Figs. 11–14, Table 1, and Sec. 8.4 / Sec. 9.3: adjacency matrix, model parameters,
and physics fingerprints (`hot=1`, `cold=[17, 22, 23]`, $t^* = 44.66$, initial entropy gap $\ln 3$).
`qdyn_research/mpemba.py` implements the exact phase-aware greedy rule of Eq. (18) maximizing
$|\sum_{j\in S_M} c_1(j)|$; on the canonical graph it yields the identical $M=3$ optimal cold state
`[17, 22, 23]` (Score `1671.04`) and avoids destructive sign cancellation at $M \ge 4$.

**`precalc/classical_comparison.json`** (git-tracked, ~530 KB) — complete dataset behind Section 9,
Tables 1–2, and Figs. 14–15: exact $N=2$ dimer EP & crossover, 40,000-trajectory Stratonovich
coupled-waveguide Monte Carlo isomorphism check, $\gamma/J \in [0.05, 50]$ spectral & Petermann scan
on the canonical $6\times 6$ graph, frozen Sec. 8 pair trajectories and crossing metrics (exact
$\gamma$-invariant $\mu_1 s^* = 0.340561$, $D_{\mathrm{cl}}^* = 1.0531$, $\Delta D_{\max}^{\mathrm{cl}} = 0.1862$),
30-graph $6\times 6$ Fiedler vs. quantum benchmark, regular $10\times 10$ $(2,5)$ coherence decomposition
and fast-layer root $u^* = 0.1627574768$, and the full 1,200-graph $10\times 10$ quantum vs. classical
Fiedler $p$-sweep. Regenerate from scratch (~90 s):

```bash
python scripts/sim_classical_comparison.py
```

**`precalc/validator_6x6_p015.pkl`** (~44 MB, not in git) — derived local cache (Liouvillian +
eigendecomposition of the canonical graph). Rebuild with:

```bash
python scripts/rebuild_validator.py
```

**`precalc/dirichlet_benchmark_30k.npz`** (git-tracked) — Fig. 13 / Sec. 8.4 Monte Carlo benchmark
(30,000 admissible $\mathrm{Dirichlet}(1,\dots,1)$ pairs, `SEED = 7`). Regenerate bit-exactly (~25 min):

```bash
python scripts/run_dirichlet_benchmark.py
```

**`precalc/sweep_rightmost_10x10.npz`** (~1.8 GB, not in git) — corrected $p$-sweep archive behind
Figs. 6–8 and Fig. 15(c–d). Small reductions (`fig6_rightmost.npz`, `fig78_groups.npz`) are git-tracked
so all figures rebuild without the large archive.

## Model conventions

- $N$ = number of graph nodes ($10\times 10$ lattice $\to N = 100$); the Liouvillian is an $N^2 \times N^2$ matrix.
- Code parameter `J = 1.0` equals physical hopping $J = 1/2$ (`L_code(J=1) == L(J_phys=1/2)` exactly);
  at $\gamma = 0.1$ this gives $\gamma/J = 0.2$ and $\kappa = 2J^2/\gamma = 5.0$.
- Eigenvalues are sorted by $\mathrm{Re}(\lambda)$ descending; mode $k = 1$ is the slowest non-trivial mode.
- Both row-major (`order="C"`, legacy Secs. 1–8 helpers) and column-major (`order="F"`, Sec. 9 scripts)
  vectorizations give identical $D(t)$ and $\operatorname{diag}(\rho)$ for all real symmetric initial
  states (`tests/test_kernels.py` & `scripts/verify_classical_sympy.py`).
