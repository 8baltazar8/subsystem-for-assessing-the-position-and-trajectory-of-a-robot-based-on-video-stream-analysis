#!/usr/bin/env python3
"""
plot_degradation.py
===================
Generate Figure 5.3 of the thesis: per-frame inlier ratio over KITTI
sequences 01 and 08, illustrating tracking degradation.

Reads the per-frame CSV files produced by degradation_analysis.py
(``results/degradation_seq01.csv`` and ``results/degradation_seq08.csv``)
and renders a two-panel publication-quality PNG with the degradation
threshold (0.30) and the critical minimum (0.025) discussed in the text.

Usage
-----
    python plot_degradation.py
"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt        # noqa: E402
import matplotlib.ticker as mticker    # noqa: E402
import numpy as np                     # noqa: E402

# Colour-blind-safe palette (Wong 2011), consistent with plot_results.py
_RATIO_COLOR = "#56B4E9"   # sky-blue   — per-frame inlier ratio
_DEG_COLOR   = "#D55E00"   # vermillion — degradation threshold
_CRIT_COLOR  = "#CC79A7"   # mauve      — critical minimum

_DEG_THRESHOLD  = 0.30     # frames below this are "degraded"
_CRIT_THRESHOLD = 0.025    # ~50 matches / 2000 keypoints -> pose skipped

_RC = {
    "font.family":      "serif",
    "font.size":         11,
    "axes.labelsize":    12,
    "axes.linewidth":    0.8,
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "grid.linewidth":    0.5,
    "grid.alpha":        0.45,
    "grid.linestyle":    "--",
    "legend.fontsize":    9,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
}


def load_ratio(path: Path):
    """Read (frame, inlier_ratio) columns from a degradation CSV file."""
    frames, ratios = [], []
    with path.open() as fh:
        for row in csv.DictReader(fh):
            frames.append(int(row["frame"]))
            ratios.append(float(row["inlier_ratio"]))
    return np.array(frames), np.array(ratios)


def draw_panel(ax, frames, ratios, seq_label):
    ax.axhspan(0.0, _DEG_THRESHOLD, color=_DEG_COLOR, alpha=0.07, linewidth=0)
    ax.fill_between(frames, ratios, color=_RATIO_COLOR, alpha=0.25, linewidth=0)
    ax.plot(frames, ratios, color=_RATIO_COLOR, lw=0.7, alpha=0.85,
            label="Per-frame inlier ratio")
    ax.axhline(_DEG_THRESHOLD, color=_DEG_COLOR, lw=1.4, ls="--",
               label=f"Degradation threshold ({_DEG_THRESHOLD:.2f})")
    ax.axhline(_CRIT_THRESHOLD, color=_CRIT_COLOR, lw=1.4, ls="--",
               label=f"Critical minimum ({_CRIT_THRESHOLD:.3f})")
    ax.set_xlim(frames.min(), frames.max())
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Inlier Ratio")
    ax.grid(True, axis="y")
    ax.text(0.985, 0.93, seq_label, transform=ax.transAxes,
            ha="right", va="top", fontsize=11, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="white",
                      ec="#cccccc", alpha=0.9))


def main():
    results = Path("results")
    f01, r01 = load_ratio(results / "degradation_seq01.csv")
    f08, r08 = load_ratio(results / "degradation_seq08.csv")

    with matplotlib.rc_context(_RC):
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(10.0, 6.0), constrained_layout=True)
        draw_panel(ax1, f01, r01, "Sequence 01")
        draw_panel(ax2, f08, r08, "Sequence 08")
        ax2.set_xlabel("Frame Index")
        for ax in (ax1, ax2):
            ax.xaxis.set_major_locator(
                mticker.MaxNLocator(integer=True, nbins=10))
        ax1.legend(loc="upper left", framealpha=0.92)

        out = results / "degradation_plot.png"
        fig.savefig(out, dpi=300)
        plt.close(fig)
    print(f"Degradation plot -> {out}")


if __name__ == "__main__":
    main()
