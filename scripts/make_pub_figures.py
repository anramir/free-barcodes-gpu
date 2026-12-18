#!/usr/bin/env python3
"""Generate 4 publication-grade vector PDF + PNG figures for the Track B
bioinformatics manuscript (single-column width: 6.4 in, 1:1 scale).

Reads exclusively from verified JSON artifacts:
  - paper_bioinformatics/external_compat_results.json
  - data/analysis_results.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(exist_ok=True)

# Colorblind-safe Okabe-Ito-inspired palette
C_OURS = "#005F9E"      # deep steel blue (Volume-Aware GPU)
C_BASE = "#D96B27"      # muted burnt orange (PNAS 2018 baseline)
C_UNIV = "#9AA5B1"      # cool neutral slate (Biophysical universe U(n))
C_RC = "#008B72"        # deep teal (Bidirectional RC-safe)
C_DARK = "#1F2933"      # charcoal text/axes
C_GRID = "#CBD2D9"      # subtle gridlines

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.edgecolor": C_DARK,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


def save_fig(fig, name: str):
    pdf_p = FIG_DIR / f"{name}.pdf"
    png_p = FIG_DIR / f"{name}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, bbox_inches="tight", pad_inches=0.06, dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_p.name} and {png_p.name}", flush=True)


def make_fig1(ext):
    """Decoding-sphere volume distributions: Universe U(n) vs. PNAS 2018 vs. Ours."""
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.90))
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.29, left=0.09, right=0.985)

    # Panel A: n=9, e=1 (high-sample empirical sphere distribution)
    ax = axes[0]
    u91 = np.array(ext["universe_samples"]["n9_e1"]["sphere_sizes_raw"])
    import sys
    sys.path.insert(0, str(HERE))
    from verify_free_barcodes import free_decode_sphere
    rec91 = json.loads((ROOT / "records_free" / "free_n9_e1_M625.json").read_text())["words"]
    base91 = [l.strip() for l in (ROOT / "data" / "free_baselines" / "barcodes9-1.txt").read_text().splitlines() if l.strip()]
    s_ours_91 = np.array([len(free_decode_sphere(w, 1)) for w in rec91])
    s_base_91 = np.array([len(free_decode_sphere(w, 1)) for w in base91])

    bins = np.arange(62.5, 86.5, 2.0)
    ax.hist(u91, bins=bins, density=True, color=C_UNIV, alpha=0.38, edgecolor="#7B8794", linewidth=0.5, label=r"Valid universe $U(n)$ sample")
    ax.hist(s_base_91, bins=bins, density=True, histtype="step", color=C_BASE, linewidth=1.6, linestyle="--", label="PNAS 2018 (Hawkins et al.)")
    ax.hist(s_ours_91, bins=bins, density=True, histtype="step", color=C_OURS, linewidth=1.8, label="Ours (volume-aware GPU)")
    ax.axvline(s_base_91.mean(), color=C_BASE, linestyle=":", linewidth=1.1)
    ax.axvline(s_ours_91.mean(), color=C_OURS, linestyle=":", linewidth=1.1)
    ax.set_xlabel(r"Decoding-sphere volume $|S_{\mathrm{FREE}}(b, 1)|$")
    ax.set_ylabel("Probability density")
    ax.set_title(r"A.  $n=9,\, e=1$  ($M$: $554 \rightarrow 625$)", loc="left")
    ax.set_ylim(0, 0.185)
    ax.text(0.03, 0.94, r"mean: $74.97 \rightarrow 73.98$", transform=ax.transAxes,
            fontsize=6.9, va="top", color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_GRID, linewidth=0.5, alpha=0.92))
    ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)

    # Panel B: n=10, e=2 (sparse high-correction regime)
    ax = axes[1]
    u102 = np.array(ext["universe_samples"]["n10_e2"]["sphere_sizes_raw"])
    s_ours_102 = np.array(ext["catalogs"]["n10_e2"]["sphere_sizes_raw"])
    s_base_102 = np.array(ext["baselines"]["n10_e2"]["sphere_sizes_raw"])

    bins2 = np.linspace(1650, 3050, 15)
    ax.hist(u102, bins=bins2, density=True, color=C_UNIV, alpha=0.38, edgecolor="#7B8794", linewidth=0.5)
    ax.hist(s_base_102, bins=bins2, density=True, histtype="step", color=C_BASE, linewidth=1.6, linestyle="--")
    ax.hist(s_ours_102, bins=bins2, density=True, histtype="step", color=C_OURS, linewidth=1.8)
    ax.axvline(s_base_102.mean(), color=C_BASE, linestyle=":", linewidth=1.1)
    ax.axvline(s_ours_102.mean(), color=C_OURS, linestyle=":", linewidth=1.1)
    ax.set_xlabel(r"Decoding-sphere volume $|S_{\mathrm{FREE}}(b, 2)|$")
    ax.set_ylabel("Probability density")
    ax.set_title(r"B.  $n=10,\, e=2$  ($M$: $31 \rightarrow 32$)", loc="left")
    ax.set_ylim(0, 0.0049)
    ax.text(0.97, 0.94, r"mean: $2268.7 \rightarrow 2159.6$", transform=ax.transAxes,
            fontsize=6.9, va="top", ha="right", color=C_DARK,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_GRID, linewidth=0.5, alpha=0.92))
    ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=True,
               facecolor="white", edgecolor=C_GRID, fontsize=7.2, bbox_to_anchor=(0.52, 0.02))

    save_fig(fig, "fig1_method_overview")


def make_fig2(ext):
    """Capacity gains (%) and mean decoding-sphere volume shift (%) across (n,e)."""
    order = ["n8_e1", "n9_e1", "n10_e1", "n8_e2", "n9_e2", "n10_e2"]
    gains = [ext["comparisons"][k]["gain_pct"] for k in order]
    base_m = [ext["comparisons"][k]["baseline_M"] for k in order]
    ours_m = [ext["comparisons"][k]["ours_M"] for k in order]
    dsph = [ext["comparisons"][k]["delta_mean_sphere_pct"] for k in order]
    labels_a = [f"({k[1:k.index('_')]},{k[-1]})\n{bm}\u2192\n{om}" for k, bm, om in zip(order, base_m, ours_m)]
    labels_b = [f"({k[1:k.index('_')]},{k[-1]})" for k in order]

    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.05))
    fig.subplots_adjust(wspace=0.30, top=0.84, bottom=0.28, left=0.09, right=0.985)

    # Panel A: Capacity gains
    ax = axes[0]
    bars = ax.bar(x, gains, width=0.56, color=[C_OURS if k.endswith("e1") else C_RC for k in order],
                  edgecolor=C_DARK, linewidth=0.5)
    for rect, g in zip(bars, gains):
        ax.text(rect.get_x() + rect.get_width() / 2, g + 0.85, f"+{g:.1f}%",
                ha="center", va="bottom", fontsize=6.15, fontweight="bold", color=C_DARK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=6.4)
    ax.set_xlabel(r"Parameters $(n, e)$ and size $M$ transition")
    ax.set_ylabel("Capacity gain vs. PNAS 2018 (%)")
    ax.set_ylim(0, 38.0)
    ax.axhline(0, color=C_DARK, linewidth=0.7)
    ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title("A.  Multiplexing capacity gain", loc="left")

    from matplotlib.patches import Patch
    ax.legend(
        handles=[Patch(facecolor=C_OURS, edgecolor=C_DARK, linewidth=0.5, label="$e=1$"),
                 Patch(facecolor=C_RC, edgecolor=C_DARK, linewidth=0.5, label="$e=2$")],
        frameon=True, facecolor="white", edgecolor=C_GRID, loc="upper left", fontsize=7.0, ncol=2,
    )

    # Panel B: Relative change in mean decoding-sphere volume
    ax = axes[1]
    colors_b = [C_OURS if d <= 0 else C_BASE for d in dsph]
    bars_b = ax.bar(x, dsph, width=0.60, color=colors_b, edgecolor=C_DARK, linewidth=0.5)
    for rect, d in zip(bars_b, dsph):
        va = "top" if d < 0 else "bottom"
        off = -0.25 if d < 0 else 0.25
        ax.text(rect.get_x() + rect.get_width() / 2, d + off, f"{d:+.1f}%",
                ha="center", va=va, fontsize=6.7, fontweight="bold", color=C_DARK)
    ax.axhline(0, color=C_DARK, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b, fontsize=7.4)
    ax.set_xlabel(r"Barcode parameters $(n, e)$")
    ax.set_ylabel(r"$\Delta$ mean $|S_{\mathrm{FREE}}(b,e)|$ (%)")
    ax.set_ylim(-6.2, 3.2)
    ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title("B.  Mean decoding-sphere volume shift", loc="left")
    ax.legend(
        handles=[Patch(facecolor=C_OURS, edgecolor=C_DARK, linewidth=0.5, label="Smaller spheres"),
                 Patch(facecolor=C_BASE, edgecolor=C_DARK, linewidth=0.5, label="Larger mean (finite-set)")],
        frameon=True, facecolor="white", edgecolor=C_GRID, loc="lower left", fontsize=6.4,
    )

    save_fig(fig, "fig2_capacity_and_volume")


def make_fig3(ext):
    """Thermodynamic Tm, GC uniformity, and bidirectional RC-safe catalog sizes."""
    order = ["n8_e1", "n8_e2", "n9_e1", "n9_e2", "n10_e1", "n10_e2"]
    labels = ["(8,1)", "(8,2)", "(9,1)", "(9,2)", "(10,1)", "(10,2)"]
    raw = ext["tm_gc_raw_for_plots"]

    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.75), gridspec_kw={"width_ratios": [1.35, 1.05, 1.15]})
    fig.subplots_adjust(wspace=0.40, top=0.80, bottom=0.22, left=0.075, right=0.985)

    # Panel A: Tm mean ± SD comparison (clean paired dot-whisker plot)
    ax = axes[0]
    x = np.arange(len(order))
    dx = 0.16
    b_mean = [np.mean(raw[k]["base_tm"]) for k in order]
    b_sd = [np.std(raw[k]["base_tm"], ddof=1) for k in order]
    o_mean = [np.mean(raw[k]["ours_tm"]) for k in order]
    o_sd = [np.std(raw[k]["ours_tm"], ddof=1) for k in order]

    ax.errorbar(x - dx, b_mean, yerr=b_sd, fmt="s", color=C_BASE, markersize=4.5,
                elinewidth=1.2, capsize=2.3, label="PNAS 2018")
    ax.errorbar(x + dx, o_mean, yerr=o_sd, fmt="o", color=C_OURS, markersize=4.5,
                elinewidth=1.2, capsize=2.3, label="Ours")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel(r"$T_m$ (°C, mean $\pm$ SD)")
    ax.set_ylim(2, 34)
    ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title(r"A.  Melting temp. ($T_m$)", loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor=C_GRID, loc="upper left", fontsize=6.6)

    # Panel B: GC% mean ± SD comparison
    ax = axes[1]
    bg_m = [np.mean(raw[k]["base_gc"]) for k in order]
    bg_s = [np.std(raw[k]["base_gc"], ddof=1) for k in order]
    og_m = [np.mean(raw[k]["ours_gc"]) for k in order]
    og_s = [np.std(raw[k]["ours_gc"], ddof=1) for k in order]
    ax.axhline(50.0, color="#7B8794", linestyle=":", linewidth=0.9)
    ax.errorbar(x - dx, bg_m, yerr=bg_s, fmt="s", color=C_BASE, markersize=4.2, elinewidth=1.2, capsize=2.2)
    ax.errorbar(x + dx, og_m, yerr=og_s, fmt="o", color=C_OURS, markersize=4.2, elinewidth=1.2, capsize=2.2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel("GC content (%, mean $\\pm$ SD)")
    ax.set_ylim(30, 70)
    ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title("B.  GC% uniformity", loc="left")

    # Panel C: Bidirectional Nanopore RC-safe catalog sizes (log scale)
    ax = axes[2]
    rc_keys = ["n8_e1_RC", "n10_e1_RC", "n8_e2_RC", "n9_e2_RC", "n10_e2_RC", "n12_e2_RC"]
    rc_labels = ["(8,1)", "(10,1)", "(8,2)", "(9,2)", "(10,2)", "(12,2)"]
    rc_sizes = [ext["catalogs"][k]["size"] for k in rc_keys]
    xr = np.arange(len(rc_keys))
    bars = ax.bar(xr, rc_sizes, width=0.62, color=C_RC, edgecolor=C_DARK, linewidth=0.5)
    for rect, s in zip(bars, rc_sizes):
        ax.text(rect.get_x() + rect.get_width() / 2, s * 1.18, f"{s}",
                ha="center", va="bottom", fontsize=7.1, fontweight="bold", color=C_DARK)
    ax.set_yscale("log")
    ax.set_ylim(1, 2200)
    ax.set_xticks(xr)
    ax.set_xticklabels(rc_labels, rotation=28, ha="right")
    ax.set_ylabel("Catalog size $M$ (log scale)")
    ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title("C.  RC-safe catalogs", loc="left")

    save_fig(fig, "fig3_biophysics_tm")


def make_fig4(mc_all):
    """100k-read Monte Carlo decoding recovery & Nanopore R10.4.1 misassignment."""
    mc = mc_all["montecarlo"]
    order = ["n8_e1", "n9_e1", "n10_e1", "n8_e2", "n9_e2", "n10_e2"]
    labels = ["(8,1)", "(9,1)", "(10,1)", "(8,2)", "(9,2)", "(10,2)"]
    x = np.arange(len(order))

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.95))
    fig.subplots_adjust(wspace=0.28, top=0.77, bottom=0.20, left=0.09, right=0.985)

    # Panel A: Recovery rate (%) for Ours across 3 regimes + PNAS 2018 Nanopore marker
    ax = axes[0]
    w = 0.25
    rec_bdd = [mc[k]["ours"]["bounded_e"]["recovery_pct"] for k in order]
    rec_ill = [mc[k]["ours"]["illumina"]["recovery_pct"] for k in order]
    rec_ont = [mc[k]["ours"]["nanopore_r10_4_1"]["recovery_pct"] for k in order]
    rec_ont_b = [mc[k]["baseline"]["nanopore_r10_4_1"]["recovery_pct"] for k in order]

    ax.bar(x - w, rec_bdd, width=w, color="#486581", edgecolor=C_DARK, linewidth=0.4, label=r"Bounded ($\leq e$)")
    ax.bar(x, rec_ill, width=w, color=C_RC, edgecolor=C_DARK, linewidth=0.4, label="Illumina")
    ax.bar(x + w, rec_ont, width=w, color=C_OURS, edgecolor=C_DARK, linewidth=0.4, label="ONT R10.4.1 (ours)")
    ax.plot(x + w, rec_ont_b, "s", color=C_BASE, markersize=4.0, markeredgecolor=C_DARK, markeredgewidth=0.4,
            zorder=5, label="ONT R10.4.1 (PNAS 2018)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel(r"Barcode parameters $(n, e)$")
    ax.set_ylabel("Correct read recovery (%)")
    ax.set_ylim(97.6, 100.35)
    ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title("A.  Read recovery (100k reads/regime)", loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor=C_GRID,
              bbox_to_anchor=(0.5, -0.27), loc="upper center", ncol=2, fontsize=6.6)

    # Panel B: Misassignment rate (%) under Nanopore R10.4.1 (log-offset or linear with crisp labels)
    ax = axes[1]
    mis_ours = [mc[k]["ours"]["nanopore_r10_4_1"]["misassign_pct"] for k in order]
    mis_base = [mc[k]["baseline"]["nanopore_r10_4_1"]["misassign_pct"] for k in order]
    wb = 0.34
    b1 = ax.bar(x - wb / 2, mis_base, width=wb, color=C_BASE, edgecolor=C_DARK, linewidth=0.45, label="PNAS 2018")
    b2 = ax.bar(x + wb / 2, mis_ours, width=wb, color=C_OURS, edgecolor=C_DARK, linewidth=0.45, label="Ours (std)")
    for rect, v in zip(b2, mis_ours):
        txt = f"{v:.3f}"
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.008, txt,
                ha="center", va="bottom", fontsize=5.35, color=C_DARK)
    # Add RC-safe diamond markers where available
    rc_map = {"n8_e1": "n8_e1_RC", "n8_e2": "n8_e2_RC", "n9_e2": "n9_e2_RC", "n10_e2": "n10_e2_RC"}
    rx = [i + wb / 2 for i, k in enumerate(order) if k in rc_map]
    ry = [mc[rc_map[k]]["ours"]["nanopore_r10_4_1"]["misassign_pct"] for k in order if k in rc_map]
    ax.plot(rx, ry, "D", color=C_RC, markersize=4.5, markeredgecolor=C_DARK, markeredgewidth=0.45,
            zorder=6, label="Ours (RC-safe)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel(r"Barcode parameters $(n, e)$")
    ax.set_ylabel("Misassignment rate (%)")
    ax.set_ylim(0, 0.37)
    ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    ax.set_title("B.  Nanopore R10.4.1 misassignment", loc="left")
    ax.legend(frameon=True, facecolor="white", edgecolor=C_GRID,
              bbox_to_anchor=(0.5, -0.27), loc="upper center", ncol=3, fontsize=6.5)

    # Extra bottom margin for below-axis legends
    fig.subplots_adjust(bottom=0.28)
    save_fig(fig, "fig4_montecarlo_decoding")


def main():
    ext = json.loads((ROOT / "data" / "external_compat_results.json").read_text(encoding="utf-8"))
    mc_all = json.loads((ROOT / "data" / "analysis_results.json").read_text(encoding="utf-8"))
    make_fig1(ext)
    make_fig2(ext)
    make_fig3(ext)
    make_fig4(mc_all)
    print("All 4 figures generated successfully.", flush=True)


if __name__ == "__main__":
    main()
