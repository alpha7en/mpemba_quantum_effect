#!/usr/bin/env python3
"""Generate Figure 15 (fig:classical_coherence_ensemble): four standalone
63.0 x 49.1 mm vector PDF panels for Section 9 (Coherence-Driven Regular-Lattice
Crossing & 1,200-Graph Disordered-Ensemble Comparison).

Panels:
  (a) fig_classical_reg10_decomp.pdf    — Regular 10x10 (2,5) & twin 4 D vs D_pop
  (b) fig_classical_reg10_fastlayer.pdf — Fast-layer scaling gamma*t* -> u* (+ s* inset)
  (c) fig_classical_ens10_ipr.pdf       — 1,200-graph slow-mode IPR vs p (mean + IQR + p=0)
  (d) fig_classical_ens10_rates.pdf     — 1,200-graph normalized rates vs p (+ unclipped SD inset)

Reads plotted data from scripts/precalc/classical_comparison.json and writes
standalone vector PDF panels to paper/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import LogFormatterMathtext, LogLocator
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATA_JSON = SCRIPT_DIR / "precalc" / "classical_comparison.json"
FIG_DIR = REPO_ROOT / "paper" / "figures"

# Exact print geometry (sn-jnl \textwidth = 372.0 pt = 131.23 mm)
MM = 1.0 / 25.4
WIDTH_FULL = 131.23 * MM
WIDTH_HALF = 0.48 * WIDTH_FULL   # 62.99 mm (2x2 subfigure panel)
HEIGHT_HALF = 49.1 * MM          # 0.78 aspect (matches Fig. 6 exact height)

# Fixed manuscript Okabe-Ito semantic palette (Okabe-Ito palette)
PALETTE = {
    "quantum":   "#0072B2",  # Full quantum Lindblad dynamics / State 5
    "classical": "#D55E00",  # Classical Markov / Fiedler / State 2
    "analytic":  "#009E73",  # 1st-order weak-dephasing / u* exact
    "ink":       "#000000",
    "grey":      "#595959",
    "light":     "#9A9A9A",
}


def apply_paper1_classical_style() -> None:
    """Apply manuscript classical-analysis visual system (Arial 9/8 pt, zero DejaVu)."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.sf": "Arial",
        "mathtext.fallback": "stixsans",
        "font.size": 9.0,
        "axes.labelsize": 9.0,
        "axes.titlesize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.3,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.25,
        "lines.markersize": 3.0,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "axes.edgecolor": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"],
        "text.color": PALETTE["ink"],
        "xtick.color": PALETTE["ink"],
        "ytick.color": PALETTE["ink"],
        "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=[
            PALETTE["quantum"], PALETTE["classical"], PALETTE["analytic"],
        ]),
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
        "savefig.bbox": None,
        "savefig.pad_inches": 0.0,
        "figure.constrained_layout.use": True,
        "figure.constrained_layout.w_pad": 0.04,
        "figure.constrained_layout.h_pad": 0.04,
    })


def new_panel():
    fig, ax = plt.subplots(figsize=(WIDTH_HALF, HEIGHT_HALF), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.05, h_pad=0.05)
    return fig, ax


def save_panel(fig: plt.Figure, filename: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / filename
    fig.savefig(out, format="pdf")
    plt.close(fig)
    return out


def build_panel_15a_reg10_decomp(data: dict) -> Path:
    """Panel 15(a): Regular 10x10 lattice (2,5) & dephased twin 4 D vs D_pop at gamma/J=0.2."""
    r = data["reg10_pair25_trajectories"]
    t = np.asarray(r["t"], dtype=float)

    fig, ax = new_panel()

    # State 4 (mixed diagonal twin of State 5, full quantum D)
    ax.plot(t, r["D_state4"], color=PALETTE["grey"], ls=":", lw=1.05, zorder=2)

    # Site-population parts D_pop (dashed)
    ax.plot(t, r["D_pop_state2"], color=PALETTE["classical"], ls="--", lw=1.05, zorder=3)
    ax.plot(t, r["D_pop_state5"], color=PALETTE["quantum"], ls="--", lw=1.05, zorder=3)

    # Full quantum distances D (solid)
    ax.plot(t, r["D_state2"], color=PALETTE["classical"], ls="-", lw=1.4, zorder=4)
    ax.plot(t, r["D_state5"], color=PALETTE["quantum"], ls="-", lw=1.4, zorder=4)

    # Crossing marker on total D only
    ax.plot([r["crossing_t_star"]], [r["crossing_D_star"]],
            marker="o", ms=3.5, color=PALETTE["ink"], mec="white", mew=0.45, zorder=5)

    ax.set_xlim(0.0, 4.15)
    ax.set_ylim(0.0, 4.85)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_yticks([0, 1, 2, 3, 4])

    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"distance $D$")

    # Direct selectable labels cleanly placed in verified white space
    ax.text(3.98, 3.05, r"2: $D$", color=PALETTE["classical"],
            fontsize=7.3, ha="right", va="bottom", zorder=6)
    ax.text(3.98, 2.38, r"5: $D$", color=PALETTE["quantum"],
            fontsize=7.3, ha="right", va="top", zorder=6)
    ax.text(3.98, 1.56, r"4: $D$", color=PALETTE["grey"],
            fontsize=7.3, ha="right", va="bottom", zorder=6)
    ax.text(3.98, 0.84, r"2: $D_{\mathrm{pop}}$", color=PALETTE["classical"],
            fontsize=7.3, ha="right", va="top", zorder=6)
    ax.text(0.85, 0.56, r"5: $D_{\mathrm{pop}}$", color=PALETTE["quantum"],
            fontsize=7.3, ha="center", va="top", zorder=6)

    return save_panel(fig, "fig_classical_reg10_decomp.pdf")


def build_panel_15b_fastlayer(data: dict) -> Path:
    """Panel 15(b): Fast-layer scaling gamma*t* -> u* (+ quantum s* inset, )."""
    r = data["reg10_pair25_gamma_scan"]
    gx = np.asarray(r["gamma_over_J"], dtype=float)
    u_vals = np.asarray(r["u_gamma_t_star"], dtype=float)
    s_vals = np.asarray(r["s_kappa_t_star"], dtype=float)
    s_asymp = np.asarray(r["s_asymp_formula"], dtype=float)
    u_exact = float(r["u_star_exact"])

    fig, ax = new_panel()

    ax.axhline(u_exact, color=PALETTE["analytic"], ls="--", lw=1.05, zorder=2)
    ax.plot(gx, u_vals, color=PALETTE["quantum"], ls="-", marker="o",
            ms=2.8, lw=1.35, zorder=3)

    ax.set_xscale("log")
    ax.set_xlim(0.15, 68.0)
    ax.set_ylim(0.140, 0.228)
    ax.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.set_yticks([0.15, 0.17, 0.19, 0.21])

    ax.set_xlabel(r"$\gamma / J$")
    ax.set_ylabel(r"$\gamma t^*$")

    # clean spacing around \approx
    ax.text(55.0, u_exact - 0.004, rf"$u^* \approx\ {u_exact:.3f}$",
            color=PALETTE["analytic"], fontsize=7.3, ha="right", va="top", zorder=6)

    # Quantum s* = kappa*t* in Okabe-Ito Blue circles over dashed green 2 u* (J/gamma)^2
    ins = ax.inset_axes([0.50, 0.47, 0.47, 0.49])
    ins.plot(gx, s_asymp, color=PALETTE["analytic"], ls="--", lw=1.05, zorder=2)
    ins.plot(gx, s_vals, color=PALETTE["quantum"], ls="none", marker="o",
             ms=2.7, mfc="white", mec=PALETTE["quantum"], mew=0.9, zorder=3)
    ins.set_xscale("log")
    ins.set_yscale("log")
    ins.set_xlim(0.13, 80.0)
    ins.set_ylim(4.0e-5, 55.0)
    ins.set_xticks([1.0, 10.0])
    ins.xaxis.set_major_formatter(LogFormatterMathtext())
    ins.set_yticks([1e-4, 1e-2, 1e0])
    ins.yaxis.set_major_formatter(LogFormatterMathtext())
    ins.set_ylabel(r"$s^*$", fontsize=7.5, labelpad=1.0)
    ins.tick_params(labelsize=7.2, length=1.8, width=0.5, pad=1.2)
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)
    for sp in ("left", "bottom"):
        ins.spines[sp].set_linewidth(0.5)

    return save_panel(fig, "fig_classical_reg10_fastlayer.pdf")


def build_panel_15c_ipr(data: dict) -> Path:
    """Panel 15(c): 1,200-graph slow-mode IPR vs p (mean + q25-q75 IQR + p=0 baselines)."""
    e = data["ensemble10_p_sweep"]
    p = np.asarray(e["p"], dtype=float)
    iq = np.asarray(e["ipr_q_mean"], dtype=float)
    iq_q25 = np.asarray(e["ipr_q_q25"], dtype=float)
    iq_q75 = np.asarray(e["ipr_q_q75"], dtype=float)
    ic = np.asarray(e["ipr_cl_mean"], dtype=float)
    ic_q25 = np.asarray(e["ipr_cl_q25"], dtype=float)
    ic_q75 = np.asarray(e["ipr_cl_q75"], dtype=float)

    p0_q = float(e["p0_exact_baseline"]["quantum_ipr_p0_exact"])
    p0_cl = float(e["p0_exact_baseline"]["classical_ipr_p0_exact"])

    # include final p=1.0 endpoint marker cleanly
    mark_idx = list(range(0, len(p) - 1, 2)) + [len(p) - 1]

    fig, ax = new_panel()

    # Non-negative q25-q75 IQR bands (strictly >= 0.0125, zero clipping needed)
    ax.fill_between(p, iq_q25, iq_q75, color=PALETTE["quantum"], alpha=0.18, lw=0, zorder=1)
    ax.fill_between(p, ic_q25, ic_q75, color=PALETTE["classical"], alpha=0.16, lw=0, zorder=1)

    ax.plot(p, ic, color=PALETTE["classical"], ls="--", marker="s",
            ms=2.2, markevery=mark_idx, lw=1.25, zorder=3, label=r"Markov ($\varphi_1$)")
    ax.plot(p, iq, color=PALETTE["quantum"], ls="-", marker="o",
            ms=2.3, markevery=mark_idx, lw=1.35, zorder=4, label=r"Quantum ($k'=1$)")

    # Exact p=0 regular-lattice baseline markers on the left y-axis (both quantum & Markov visible)
    p_left = 8.0e-5
    ax.plot([p_left], [p0_cl], marker=">", ms=4.4, mfc="none",
            mec=PALETTE["classical"], mew=0.9, clip_on=False, zorder=5)
    ax.plot([p_left], [p0_q], marker=">", ms=2.4, color=PALETTE["quantum"],
            mec="none", clip_on=False, zorder=6)
    ax.annotate(r"$p=0$", xy=(p_left, p0_q + 0.006), xytext=(2.8e-4, 0.100),
                color=PALETTE["grey"], fontsize=7.0, ha="center", va="bottom",
                arrowprops=dict(arrowstyle="->", color=PALETTE["grey"], lw=0.65,
                                shrinkA=1, shrinkB=3))

    ax.set_xscale("log")
    ax.set_xlim(p_left, 1.25)
    ax.set_ylim(0.0, 0.42)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1e0])
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])

    ax.set_xlabel(r"$p$")
    ax.set_ylabel("mean IPR")

    handles, labels = ax.get_legend_handles_labels()
    ax.legend([handles[1], handles[0]], [labels[1], labels[0]],
              loc="upper left", frameon=False, fontsize=7.3,
              handlelength=1.4, handletextpad=0.45, labelspacing=0.3)

    return save_panel(fig, "fig_classical_ens10_ipr.pdf")


def build_panel_15d_rates(data: dict) -> Path:
    """Panel 15(d): 1,200-graph normalized rates vs p (main: mean+IQR; inset: unclipped mean+/-1 SD, )."""
    e = data["ensemble10_p_sweep"]
    p = np.asarray(e["p"], dtype=float)
    rq = np.asarray(e["rate_q_norm_mean"], dtype=float)
    rq_s = np.asarray(e["rate_q_norm_std"], dtype=float)
    rq_q25 = np.asarray(e["rate_q_norm_q25"], dtype=float)
    rq_q75 = np.asarray(e["rate_q_norm_q75"], dtype=float)
    rw1 = np.asarray(e["rate_weak1_norm_mean"], dtype=float)
    rcl = np.asarray(e["rate_cl_norm_mean"], dtype=float)
    rcl_q25 = np.asarray(e["rate_cl_norm_q25"], dtype=float)
    rcl_q75 = np.asarray(e["rate_cl_norm_q75"], dtype=float)

    mark_idx = list(range(0, len(p) - 1, 2)) + [len(p) - 1]

    fig, ax = new_panel()

    # Main panel: mean + q25-q75 IQR bands (per #67 sync lock)
    ax.fill_between(p, rcl_q25, rcl_q75, color=PALETTE["classical"], alpha=0.16, lw=0, zorder=1)
    ax.fill_between(p, rq_q25, rq_q75, color=PALETTE["quantum"], alpha=0.18, lw=0, zorder=1)

    ax.plot(p, rcl, color=PALETTE["classical"], ls="--", marker="s",
            ms=2.2, markevery=mark_idx, lw=1.25, zorder=3)
    ax.plot(p, rw1, color=PALETTE["analytic"], ls="-.", lw=1.1, zorder=3)
    ax.plot(p, rq, color=PALETTE["quantum"], ls="-", marker="o",
            ms=2.1, markevery=mark_idx, lw=1.35, zorder=4)

    ax.set_xscale("log")
    ax.set_xlim(8.0e-5, 1.25)
    ax.set_ylim(0.55, 4.25)
    ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1e0])
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.set_yticks([1, 2, 3, 4])

    ax.set_xlabel(r"$p$")
    # match subcaption terminology
    ax.set_ylabel("normalized rate")

    ax.text(1.08, 3.88, r"Markov ($\mu_1$)", color=PALETTE["classical"],
            fontsize=7.3, ha="right", va="bottom", zorder=6)

    # + #67: unclipped mean +/- 1 SD band with strictly uniform ticks [0.7, 0.9, 1.1] & 10^-3..10^0
    ins = ax.inset_axes([0.16, 0.45, 0.49, 0.49])
    mask = p >= 9.0e-4
    p_ins = p[mask]
    ins_marks = list(range(0, len(p_ins) - 1, 2)) + [len(p_ins) - 1]
    ins.fill_between(p_ins, rq[mask] - rq_s[mask], rq[mask] + rq_s[mask],
                     color=PALETTE["quantum"], alpha=0.16, lw=0, zorder=1)
    ins.plot(p_ins, rw1[mask], color=PALETTE["analytic"], ls="-.", lw=1.05, zorder=3)
    ins.plot(p_ins, rq[mask], color=PALETTE["quantum"], ls="-", marker="o",
             ms=1.7, markevery=ins_marks, lw=1.2, zorder=4)
    ins.set_xscale("log")
    ins.set_xlim(8.5e-4, 1.35)
    ins.set_ylim(0.60, 1.16)
    ins.set_xticks([1e-3, 1e-2, 1e-1, 1e0])
    ins.xaxis.set_major_formatter(LogFormatterMathtext())
    ins.set_yticks([0.7, 0.9, 1.1])
    ins.tick_params(labelsize=7.1, length=1.8, width=0.5, pad=1.2)
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)
    for sp in ("left", "bottom"):
        ins.spines[sp].set_linewidth(0.5)
    ins.text(1.4e-3, 0.86, "Quantum", color=PALETTE["quantum"],
             fontsize=7.1, ha="left", va="top")
    ins.text(1.4e-3, 1.07, "1st-order", color=PALETTE["analytic"],
             fontsize=7.1, ha="left", va="bottom")

    return save_panel(fig, "fig_classical_ens10_rates.pdf")


def main() -> None:
    apply_paper1_classical_style()
    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))

    outs = [
        build_panel_15a_reg10_decomp(data),
        build_panel_15b_fastlayer(data),
        build_panel_15c_ipr(data),
        build_panel_15d_rates(data),
    ]
    for p in outs:
        print(f"Built {p.name}")


if __name__ == "__main__":
    main()
