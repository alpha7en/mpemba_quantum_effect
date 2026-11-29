#!/usr/bin/env python3
"""Generate Figure 14 (fig:classical_crossover): four standalone 63.0 x 49.1 mm
vector PDF panels for Section 9 (Coherent-to-Incoherent Crossover & Sec. 8 Control).

Panels:
  (a) fig_classical_crossover_rates.pdf     — |Re lambda_1| vs gamma/J (+ dimer EP)
  (b) fig_classical_crossover_petermann.pdf — Petermann factor K_1 vs gamma/J
  (c) fig_classical_crossover_traj.pdf      — Frozen Sec. 8 pair trajectories vs t/t_rel
  (d) fig_classical_crossover_metrics.pdf   — D(t*) and Delta D_max vs gamma/J

Reads plotted data from scripts/precalc/classical_comparison.json and writes
standalone vector PDF panels to paper/figures/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, LogLocator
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
    "quantum":   "#0072B2",  # Full quantum Lindblad dynamics
    "classical": "#D55E00",  # Classical incoherent Markov limit / Fiedler
    "analytic":  "#009E73",  # 1st-order weak-dephasing / D_pop / Delta D_max / u*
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


def build_panel_14a_rates(data: dict) -> Path:
    """Panel 14(a): Slowest relaxation rate |Re lambda_1| vs gamma/J (log-log)."""
    s = data["sec8_spectral_scan"]
    dm = data["dimer_exact"]
    wp = float(data["metadata"]["gamma_over_J_working"])

    g_s = np.asarray(s["gamma_over_J"], dtype=float)
    rate_q = np.asarray(s["abs_re_lambda1"], dtype=float)
    rate_w1 = np.asarray(s["weak_1st_order"], dtype=float)
    rate_cl = np.asarray(s["classical_kappa_mu1"], dtype=float)

    g_dm = np.asarray(dm["gamma_over_J"], dtype=float)
    rate_dm = np.asarray(dm["abs_re_lambda_plus"], dtype=float)
    g_ep = float(dm["gamma_ep_over_J"])
    rate_ep = float(dm["max_rate_at_ep"])

    fig, ax = new_panel()

    ax.axvline(wp, color=PALETTE["light"], ls=":", lw=0.75, zorder=1)
    ax.plot(g_dm, rate_dm, color=PALETTE["grey"], ls=":", lw=1.0, zorder=2)
    ax.plot([g_ep], [rate_ep], marker="D", ms=3.2, mfc="white",
            mec=PALETTE["grey"], mew=0.8, ls="none", zorder=5)
    ax.plot(g_s, rate_w1, color=PALETTE["analytic"], ls="-.", lw=1.1, zorder=3)
    ax.plot(g_s, rate_cl, color=PALETTE["classical"], ls="--", lw=1.1, zorder=3)
    ax.plot(g_s, rate_q, color=PALETTE["quantum"], ls="-", lw=1.4, zorder=4)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 50.0)
    ax.set_ylim(3.0e-3, 3.5)

    ax.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())

    ax.set_xlabel(r"$\gamma / J$")
    ax.set_ylabel(r"$|\mathrm{Re}\,\lambda_1|$")

    ax.text(0.85, 0.050, r"$6\times 6$ exact", color=PALETTE["quantum"],
            fontsize=7.3, ha="center", va="top", zorder=6)
    ax.text(2.4, 1.55, r"$\gamma(1-g)$", color=PALETTE["analytic"],
            fontsize=7.3, ha="right", va="bottom", zorder=6)
    ax.text(0.36, 0.85, r"$\kappa\mu_1$", color=PALETTE["classical"],
            fontsize=7.3, ha="left", va="bottom", zorder=6)
    ax.text(5.2, 1.05, "dimer (EP)", color=PALETTE["grey"],
            fontsize=7.2, ha="left", va="bottom", zorder=6)
    ax.text(wp * 1.24, 4.3e-3, "0.2", color=PALETTE["grey"],
            fontsize=7.2, ha="left", va="bottom", zorder=6)

    return save_panel(fig, "fig_classical_crossover_rates.pdf")


def build_panel_14b_petermann(data: dict) -> Path:
    """Panel 14(b): Slowest-mode Petermann factor K_1 vs gamma/J (log-log, )."""
    s = data["sec8_spectral_scan"]
    dm = data["dimer_exact"]
    wp = float(data["metadata"]["gamma_over_J_working"])

    g_s = np.asarray(s["gamma_over_J"], dtype=float)
    k1_s = np.asarray(s["petermann_K1"], dtype=float)

    g_dm = np.asarray(dm["gamma_over_J"], dtype=float)
    k_dm = np.array([np.nan if v is None else float(v) for v in dm["petermann_K"]], dtype=float)
    g_ep = float(dm["gamma_ep_over_J"])

    fig, ax = new_panel()

    ax.axvline(wp, color=PALETTE["light"], ls=":", lw=0.75, zorder=1)
    ax.axvline(g_ep, color=PALETTE["light"], ls="--", lw=0.65, zorder=1)
    ax.axhline(1.0, color=PALETTE["classical"], ls="--", lw=0.95, zorder=2)

    ax.plot(g_dm, k_dm, color=PALETTE["grey"], ls=":", lw=1.05, zorder=3)
    ax.plot(g_s, k1_s, color=PALETTE["quantum"], ls="-", lw=1.4, zorder=4)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.05, 50.0)
    ax.set_ylim(0.48, 115.0)

    ax.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_major_locator(FixedLocator([1.0, 10.0, 100.0]))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    # suppress unphysical minor y-ticks below K_1 = 1
    minor_y = [m * (10.0 ** e) for e in (0, 1) for m in range(2, 10)]
    ax.yaxis.set_minor_locator(FixedLocator(minor_y))

    ax.set_xlabel(r"$\gamma / J$")
    ax.set_ylabel(r"Petermann factor $K_1$")

    ax.text(0.60, 4.0, r"$6\times 6$", color=PALETTE["quantum"],
            fontsize=7.3, ha="center", va="bottom", zorder=6)
    ax.text(5.4, 15.0, "dimer", color=PALETTE["grey"],
            fontsize=7.2, ha="left", va="center", zorder=6)
    ax.text(3.3, 45.0, "EP", color=PALETTE["grey"],
            fontsize=7.2, ha="right", va="center", zorder=6)
    ax.text(46.0, 0.88, r"Markov ($K=1$)", color=PALETTE["classical"],
            fontsize=7.2, ha="right", va="top", zorder=6)
    ax.text(wp * 1.24, 45.0, "0.2", color=PALETTE["grey"],
            fontsize=7.2, ha="left", va="center", zorder=6)

    return save_panel(fig, "fig_classical_crossover_petermann.pdf")


def build_panel_14c_traj(data: dict) -> Path:
    """Panel 14(c): Frozen Sec. 8 pair trajectories vs rescaled time t/t_rel."""
    tr_q = data["sec8_pair_trajectories"]["gamma_over_J_0.2"]
    tr_cl = data["sec8_pair_trajectories"]["classical_markov"]

    tq = np.asarray(tr_q["t_over_trel"], dtype=float)
    tcl = np.asarray(tr_cl["t_over_trel"], dtype=float)

    fig, ax = new_panel()

    # slightly slimmer central-bundle linewidths for sharper separation near t/t_rel=3.30
    ax.plot(tq, tr_q["D_pop_hot"], color=PALETTE["analytic"], ls="-", lw=0.9, alpha=0.82, zorder=2)
    ax.plot(tq, tr_q["D_pop_cold"], color=PALETTE["analytic"], ls="--", lw=0.9, alpha=0.82, zorder=2)

    ax.plot(tcl, tr_cl["D_hot"], color=PALETTE["classical"], ls="-", lw=1.1, zorder=3)
    ax.plot(tcl, tr_cl["D_cold"], color=PALETTE["classical"], ls="--", lw=1.1, zorder=3)
    ax.plot([tr_cl["t_star_over_trel"]], [tr_cl["D_star"]],
            marker="o", ms=3.3, color=PALETTE["classical"], mec="white", mew=0.4, zorder=5)

    ax.plot(tq, tr_q["D_hot"], color=PALETTE["quantum"], ls="-", lw=1.15, zorder=4)
    ax.plot(tq, tr_q["D_cold"], color=PALETTE["quantum"], ls="--", lw=1.15, zorder=4)
    ax.plot([tr_q["t_star_over_trel"]], [tr_q["D_star"]],
            marker="o", ms=3.3, color=PALETTE["quantum"], mec="white", mew=0.4, zorder=5)

    ax.set_yscale("log")
    ax.set_xlim(0.0, 4.6)
    ax.set_ylim(2.0e-5, 12.0)
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=6))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())

    ax.set_xlabel(r"$t / t_{\mathrm{rel}}\ (t / t_{\mathrm{cl}})$")
    ax.set_ylabel(r"distance $D$")

    handles = [
        Line2D([], [], color=PALETTE["quantum"], lw=1.15, ls="-", label=r"$\gamma/J=0.2\ (D)$"),
        Line2D([], [], color=PALETTE["classical"], lw=1.1, ls="-", label=r"Markov ($D_{\mathrm{cl}}$)"),
        Line2D([], [], color=PALETTE["analytic"], lw=0.9, ls="-", alpha=0.85,
               label=r"$\gamma/J=0.2\ (D_{\mathrm{pop}})$"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=False,
              fontsize=7.3, handlelength=1.25, handletextpad=0.4,
              labelspacing=0.26, borderaxespad=0.12)

    ax.text(0.14, 1.3e-4, "solid: hot\ndashed: cold", color=PALETTE["grey"],
            fontsize=7.2, ha="left", va="bottom", linespacing=1.15, zorder=6)

    return save_panel(fig, "fig_classical_crossover_traj.pdf")


def build_panel_14d_metrics(data: dict) -> Path:
    """Panel 14(d): Crossing height D(t*) and peak advantage Delta D_max vs gamma/J."""
    g = data["sec8_pair_gamma_scan"]
    sc = data["sec8_classical_exact"]
    wp = float(data["metadata"]["gamma_over_J_working"])

    gx = np.asarray(g["gamma_over_J"], dtype=float)
    d_star = np.asarray(g["D_star"], dtype=float)
    dd_max = np.asarray(g["delta_D_max"], dtype=float)
    d_star_cl = float(sc["D_star_cl"])
    dd_max_cl = float(sc["delta_D_max_cl"])

    fig, ax = new_panel()

    ax.axvline(wp, color=PALETTE["light"], ls=":", lw=0.75, zorder=1)
    # BOTH classical Markov asymptotes strictly in dashed Okabe-Ito vermillion (#D55E00)
    ax.axhline(d_star_cl, color=PALETTE["classical"], ls="--", lw=0.95, alpha=0.9, zorder=2)
    ax.axhline(dd_max_cl, color=PALETTE["classical"], ls="--", lw=0.95, alpha=0.9, zorder=2)

    # Quantum D(t*) in Okabe-Ito Blue (#0072B2), quantum Delta D_max in Bluish Green (#009E73)
    ax.plot(gx, d_star, color=PALETTE["quantum"], ls="-", marker="o",
            ms=2.6, lw=1.3, zorder=4)
    ax.plot(gx, dd_max, color=PALETTE["analytic"], ls="-", marker="s",
            ms=2.5, lw=1.3, zorder=4)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.08, 65.0)
    ax.set_ylim(8.0e-8, 15.0)

    ax.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,)))
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0,), numticks=5))
    ax.yaxis.set_major_formatter(LogFormatterMathtext())

    ax.set_xlabel(r"$\gamma / J$")
    # Match manuscript relative-entropy distance notation
    ax.set_ylabel(r"distance $D(t^*),\ \Delta D_{\max}$")

    ax.text(1.7, 2.2, r"$D(t^*)$", color=PALETTE["quantum"],
            fontsize=7.3, ha="center", va="bottom", zorder=6)
    ax.text(0.32, 8.5e-3, r"$\Delta D_{\max}$", color=PALETTE["analytic"],
            fontsize=7.3, ha="left", va="top", zorder=6)
    ax.text(wp * 1.24, 1.8e-7, "0.2", color=PALETTE["grey"],
            fontsize=7.2, ha="left", va="bottom", zorder=6)

    # linear-y inset resolving quantum Delta D_max peak above dashed vermillion Markov asymptote
    ins = ax.inset_axes([0.52, 0.14, 0.45, 0.44])
    mask = gx >= 0.49
    ins.axhline(dd_max_cl, color=PALETTE["classical"], ls="--", lw=0.95, zorder=2)
    ins.plot(gx[mask], dd_max[mask], color=PALETTE["analytic"], ls="-", marker="s",
             ms=2.1, lw=1.15, zorder=3)
    ins.set_xscale("log")
    ins.set_xlim(0.40, 68.0)
    ins.set_ylim(0.105, 0.290)
    ins.set_xticks([1.0, 10.0])
    ins.xaxis.set_major_formatter(LogFormatterMathtext())
    ins.set_yticks([0.15, 0.20, 0.25])
    ins.set_ylabel(r"$\Delta D_{\max}$", fontsize=7.2, labelpad=1.0)
    ins.tick_params(labelsize=7.0, length=1.8, width=0.5, pad=1.2)
    ins.spines["top"].set_visible(False)
    ins.spines["right"].set_visible(False)
    for sp in ("left", "bottom"):
        ins.spines[sp].set_linewidth(0.5)
    # Arrow strictly from open space below onto dashed vermillion Markov line at gamma/J = 3.2
    ins.text(3.2, 0.111, "Markov", color=PALETTE["classical"],
             fontsize=7.0, ha="center", va="bottom", zorder=5)
    ins.annotate("", xy=(3.2, dd_max_cl - 0.005), xytext=(3.2, 0.145),
                 arrowprops=dict(arrowstyle="->", color=PALETTE["classical"], lw=0.75))

    return save_panel(fig, "fig_classical_crossover_metrics.pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--canary", action="store_true", help="Build only panel 14(a) canary")
    args = ap.parse_args()

    apply_paper1_classical_style()
    data = json.loads(DATA_JSON.read_text(encoding="utf-8"))

    outs = [build_panel_14a_rates(data)]
    if not args.canary:
        outs.extend([
            build_panel_14b_petermann(data),
            build_panel_14c_traj(data),
            build_panel_14d_metrics(data),
        ])
    for p in outs:
        print(f"Built {p.name}")


if __name__ == "__main__":
    main()
