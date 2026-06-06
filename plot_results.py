#!/usr/bin/env python3
"""
plot_results.py
===============
Standalone visualization module for Monocular Visual Odometry results.

Reads KITTI-format pose files exported by the VO pipeline and produces
two publication-quality figures suitable for direct inclusion in a LaTeX
thesis (via \\includegraphics).

Figures produced
----------------
``trajectory_plot.pdf``
    Top-down X/Z map comparing the estimated trajectory to the ground
    truth.  Saved as a resolution-independent vector PDF.

``error_plot.png``
    Per-frame Absolute Trajectory Error (ATE) over the sequence with a
    rolling-mean trendline and an in-plot statistics box.
    Saved at 300 DPI as a rasterized PNG.

Usage
-----
    # Auto-discover the most recent run in results/
    python plot_results.py

    # Point to a specific run directory
    python plot_results.py --run-dir results/seq_00_20260506_201501

    # Override both the source and the output location
    python plot_results.py --run-dir results/seq_00_20260506_201501 \\
                           --output-dir figures/

    # Tune the rolling-mean window
    python plot_results.py --rolling-window 30

Dependencies
------------
    pip install matplotlib numpy   (pyyaml is not required for this module)
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Use the non-interactive Agg backend so the script works on headless servers
# and in CI pipelines.  This MUST be set before importing pyplot.
# ---------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")

import matplotlib.patches as mpatches   # noqa: E402
import matplotlib.pyplot as plt         # noqa: E402
import matplotlib.ticker as mticker     # noqa: E402
import numpy as np                      # noqa: E402

# ---------------------------------------------------------------------------
# Module-level logger
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-8s]  %(message)s",
    datefmt="%H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# ============================================================================
# Colour palette — Wong (2011) colour-blind-safe set
# ============================================================================
_GT_COLOR      = "#0072B2"   # Blue       — ground truth
_EST_COLOR     = "#E69F00"   # Orange     — estimated trajectory
_ERR_FILL      = "#56B4E9"   # Sky-blue   — per-frame error fill
_TREND_COLOR   = "#0072B2"   # Blue       — rolling-mean line
_MEAN_COLOR    = "#D55E00"   # Vermillion — mean reference line / band
_START_COLOR   = "#009E73"   # Green      — start marker
_END_COLOR     = "#CC79A7"   # Mauve      — end marker


# ============================================================================
# Global Matplotlib rcParams — academic / thesis style
# ============================================================================
_RC: Dict = {
    # --- Typography ---
    "font.family":          "serif",
    "font.size":             11,
    "axes.labelsize":        12,
    "axes.titlesize":        13,
    "axes.titleweight":      "bold",
    "axes.labelweight":      "normal",
    # --- Frame & ticks ---
    "axes.linewidth":        0.8,
    "xtick.direction":       "in",
    "ytick.direction":       "in",
    "xtick.major.width":     0.8,
    "ytick.major.width":     0.8,
    "xtick.minor.width":     0.5,
    "ytick.minor.width":     0.5,
    "xtick.labelsize":       10,
    "ytick.labelsize":       10,
    # --- Grid ---
    "grid.linewidth":        0.5,
    "grid.alpha":            0.45,
    "grid.linestyle":        "--",
    # --- Lines ---
    "lines.linewidth":       1.6,
    "lines.solid_capstyle":  "round",
    # --- Legend ---
    "legend.fontsize":       10,
    "legend.framealpha":     0.92,
    "legend.edgecolor":      "#cccccc",
    "legend.borderpad":      0.5,
    # --- Output ---
    "figure.dpi":            150,
    "savefig.dpi":           300,
    "savefig.bbox":          "tight",
    "savefig.pad_inches":    0.08,
    # Embed fonts as Type 42 (TrueType) so LaTeX/PDF viewers render them
    # correctly without font substitution.
    "pdf.fonttype":          42,
    "ps.fonttype":           42,
}


# ============================================================================
# I/O helpers
# ============================================================================

def load_kitti_poses(path: Path) -> np.ndarray:
    """
    Parse a KITTI-format pose text file into a ``(N, 4, 4)`` float64 array.

    File format: one pose per line, represented as 12 space-separated floats
    encoding a 3×4 row-major transformation matrix.  A homogeneous row
    ``[0 0 0 1]`` is appended to each matrix to produce 4×4 output.

    Parameters
    ----------
    path : Path
        Path to the pose text file (e.g. ``estimated_poses.txt``).

    Returns
    -------
    np.ndarray, shape (N, 4, 4)

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If any line cannot be decoded as exactly 12 floats.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Pose file not found: '{path}'")

    matrices: List[np.ndarray] = []
    with path.open() as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            tokens = line.split()
            if len(tokens) != 12:
                raise ValueError(
                    f"'{path}' line {lineno}: expected 12 values, got {len(tokens)}."
                )
            mat34 = np.array(tokens, dtype=np.float64).reshape(3, 4)
            pose  = np.eye(4, dtype=np.float64)
            pose[:3, :] = mat34
            matrices.append(pose)

    if not matrices:
        raise ValueError(f"No valid poses found in '{path}'.")

    arr = np.stack(matrices, axis=0)   # (N, 4, 4)
    logger.info("  Loaded %d poses  ←  %s", len(arr), path.name)
    return arr


def load_summary(path: Path) -> Dict:
    """
    Load a ``summary.json`` run-statistics file.

    Returns an empty dict (and logs a warning) if the file is absent or
    malformed — the rest of the script degrades gracefully.
    """
    if not path.is_file():
        logger.warning("Summary file not found: '%s'", path)
        return {}
    try:
        with path.open() as fh:
            return json.load(fh)
    except json.JSONDecodeError as exc:
        logger.warning("Could not parse '%s': %s", path, exc)
        return {}


def find_latest_run(results_dir: Path) -> Path:
    """
    Return the path to the most-recently created run sub-directory.

    Sub-directories are expected to be named ``seq_<id>_<YYYYmmdd_HHMMSS>``,
    so a lexicographic sort yields chronological order.

    Parameters
    ----------
    results_dir : Path
        Parent directory that contains individual run sub-directories.

    Raises
    ------
    FileNotFoundError
        If *results_dir* does not exist or contains no sub-directories.
    """
    if not results_dir.is_dir():
        raise FileNotFoundError(
            f"Results directory not found: '{results_dir}'.  "
            "Run the VO pipeline first, or pass --run-dir explicitly."
        )
    candidates = sorted(d for d in results_dir.iterdir() if d.is_dir())
    if not candidates:
        raise FileNotFoundError(
            f"No run sub-directories found inside '{results_dir}'."
        )
    latest = candidates[-1]
    logger.info("Auto-selected latest run: %s", latest)
    return latest


# ============================================================================
# Numerical helpers
# ============================================================================

def extract_xz(poses: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract the X (lateral) and Z (forward/depth) translation components
    from an (N, 4, 4) pose array.

    Returns
    -------
    x : (N,) array of X world-coordinates in metres.
    z : (N,) array of Z world-coordinates in metres.
    """
    return poses[:, 0, 3].copy(), poses[:, 2, 3].copy()


def per_frame_ate(est_poses: np.ndarray, gt_poses: np.ndarray) -> np.ndarray:
    """
    Compute the per-frame 3-D Absolute Trajectory Error.

    ATE[i] = ‖ t_est[i] − t_gt[i] ‖₂

    Arrays are truncated to the shorter length if they differ.

    Returns
    -------
    errors : (N,) float64 array of per-frame position errors in metres.
    """
    n = min(len(est_poses), len(gt_poses))
    diff = est_poses[:n, :3, 3] - gt_poses[:n, :3, 3]   # (N, 3)
    return np.linalg.norm(diff, axis=1)


def rolling_mean(data: np.ndarray, window: int) -> np.ndarray:
    """
    Centred boxcar (uniform-kernel) rolling mean that preserves array length.

    Edge effects are minimised by replicating the first / last value
    ('edge' padding) before convolution.

    Parameters
    ----------
    data   : 1-D input array.
    window : Width of the averaging window (in samples).

    Returns
    -------
    1-D array of the same length as *data*.
    """
    if window < 2 or len(data) < window:
        return data.copy()
    half_l = window // 2
    half_r = window - 1 - half_l
    padded = np.pad(data, (half_l, half_r), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(padded, kernel, mode="valid")


# ============================================================================
# Figure 1 — Trajectory comparison (top-down X / Z)
# ============================================================================

def plot_trajectory(
    est_poses:   np.ndarray,
    gt_poses:    np.ndarray,
    output_path: Path,
    sequence_id: str           = "",
    ate:         Optional[float] = None,
) -> None:
    """
    Draw a top-down X/Z trajectory comparison and save as a vector PDF.

    The figure shows:

    * Solid blue line  — ground-truth path.
    * Dashed orange line — estimated (VO) path.
    * Filled circle (●) at the shared starting position (green).
    * Filled square (■) at the ending position (mauve).

    Parameters
    ----------
    est_poses   : (N, 4, 4) estimated camera poses.
    gt_poses    : (N, 4, 4) ground-truth camera poses.
    output_path : Destination file path (should end in ``.pdf``).
    sequence_id : KITTI sequence identifier shown in the figure title.
    ate         : Pre-computed RMSE ATE to embed in the title (optional).
    """
    est_x, est_z = extract_xz(est_poses)
    gt_x,  gt_z  = extract_xz(gt_poses)

    with matplotlib.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(8.0, 8.0), constrained_layout=True)

        # ── Trajectory lines ─────────────────────────────────────────
        ax.plot(
            gt_x, gt_z,
            color=_GT_COLOR, lw=2.0, linestyle="-",
            label="Ground Truth", zorder=3,
        )
        ax.plot(
            est_x, est_z,
            color=_EST_COLOR, lw=1.8, linestyle="--",
            label="Estimated (VO)", zorder=4, alpha=0.90,
        )

        # ── Start / End markers ──────────────────────────────────────
        # Both trajectories share the same starting point; use only GT to
        # define the marker location so the legend stays unambiguous.
        ax.scatter(
            gt_x[0], gt_z[0],
            s=90, c=_START_COLOR, marker="o", zorder=6,
            edgecolors="white", linewidths=1.0, label="Start",
        )
        ax.scatter(
            gt_x[-1], gt_z[-1],
            s=90, c=_END_COLOR, marker="s", zorder=6,
            edgecolors="white", linewidths=1.0, label="End",
        )

        # ── Axes properties ──────────────────────────────────────────
        # Equal aspect ratio is mandatory for a geographically correct map.
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, which="major")
        ax.grid(True, which="minor", linewidth=0.3, alpha=0.2)
        ax.minorticks_on()
        ax.tick_params(which="both", top=True, right=True)

        ax.set_xlabel("X Position (m)")
        ax.set_ylabel("Z Position (m)")

        # ── Title ────────────────────────────────────────────────────
        seq_str = f"Sequence {sequence_id}" if sequence_id else "Sequence"
        if ate is not None and ate >= 0.0:
            # $..$ triggers matplotlib's built-in mathtext renderer
            ate_str = f" — $\\mathrm{{ATE_{{RMSE}}}}$ = {ate:.3f} m"
        else:
            ate_str = ""
        ax.set_title(f"Trajectory Comparison — {seq_str}{ate_str}")

        ax.legend(loc="best", borderaxespad=1.0)

        # ── Save ─────────────────────────────────────────────────────
        fig.savefig(output_path)   # DPI from rcParams; PDF is vector
        plt.close(fig)

    logger.info("Trajectory plot  →  %s", output_path)


# ============================================================================
# Figure 2 — Per-frame ATE error over the sequence
# ============================================================================

def plot_ate_per_frame(
    est_poses:      np.ndarray,
    gt_poses:       np.ndarray,
    output_path:    Path,
    sequence_id:    str            = "",
    rolling_window: Optional[int]  = None,
) -> None:
    """
    Draw per-frame ATE over the sequence and save as a 300 DPI PNG.

    The figure layers (back → front):

    1. Light-red **mean ± 1σ band** (``axhspan``).
    2. Sky-blue **fill-to-zero** shading under the per-frame error line.
    3. Thin sky-blue **per-frame error line**.
    4. Thick blue **rolling-mean trendline**.
    5. Dashed vermillion **mean ATE** horizontal reference line.
    6. White **statistics box** (RMSE, Mean, Std, Max) — top-right corner.

    Parameters
    ----------
    est_poses      : (N, 4, 4) estimated camera poses.
    gt_poses       : (N, 4, 4) ground-truth camera poses.
    output_path    : Destination file path (should end in ``.png``).
    sequence_id    : KITTI sequence identifier shown in the figure title.
    rolling_window : Rolling-mean window width in frames.
                     Defaults to ``max(5, N // 50)`` — roughly 2 % of the
                     sequence, which smoothes noise without masking trends.
    """
    errors = per_frame_ate(est_poses, gt_poses)
    n      = len(errors)
    frames = np.arange(n, dtype=float)

    # ── Statistics ───────────────────────────────────────────────────
    mean_val = float(np.mean(errors))
    std_val  = float(np.std(errors, ddof=1) if n > 1 else 0.0)
    max_val  = float(np.max(errors))
    rmse_val = float(np.sqrt(np.mean(errors ** 2)))

    # ── Rolling mean ─────────────────────────────────────────────────
    win    = rolling_window if rolling_window is not None else max(5, n // 50)
    smooth = rolling_mean(errors, win)

    with matplotlib.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(10.0, 4.0), constrained_layout=True)

        # 1. Mean ± std band ──────────────────────────────────────────
        band_lo = max(0.0, mean_val - std_val)
        band_hi = mean_val + std_val
        ax.axhspan(
            band_lo, band_hi,
            alpha=0.12, color=_MEAN_COLOR, linewidth=0,
            label=f"Mean ± 1σ  ({mean_val:.3f} ± {std_val:.3f} m)",
        )

        # 2 & 3. Per-frame error — fill and line ──────────────────────
        ax.fill_between(
            frames, errors,
            alpha=0.22, color=_ERR_FILL, linewidth=0,
        )
        ax.plot(
            frames, errors,
            color=_ERR_FILL, lw=0.9, alpha=0.70,
            label="Per-frame ATE",
        )

        # 4. Rolling-mean trendline ───────────────────────────────────
        ax.plot(
            frames, smooth,
            color=_TREND_COLOR, lw=2.2, linestyle="-", zorder=4,
            label=f"Rolling mean  (window = {win} frames)",
        )

        # 5. Mean reference line ──────────────────────────────────────
        ax.axhline(
            mean_val,
            color=_MEAN_COLOR, lw=1.6, linestyle="--", zorder=5,
            # No label here — already covered by the axhspan legend entry.
        )

        # 6. Statistics annotation box ────────────────────────────────
        stats_lines = (
            f"RMSE  =  {rmse_val:.4f} m",
            f"Mean  =  {mean_val:.4f} m",
            f"Std   =  {std_val:.4f} m",
            f"Max   =  {max_val:.4f} m",
        )
        ax.text(
            0.985, 0.975,
            "\n".join(stats_lines),
            transform=ax.transAxes,
            fontsize=9,
            verticalalignment="top",
            horizontalalignment="right",
            family="monospace",
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor="white",
                edgecolor="#cccccc",
                alpha=0.92,
            ),
            zorder=6,
        )

        # ── Axes properties ──────────────────────────────────────────
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        ax.set_xlim(0.0, float(n - 1))
        ax.set_ylim(bottom=0.0)

        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True, nbins=10))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        ax.grid(True, axis="y")

        ax.set_xlabel("Frame Index")
        ax.set_ylabel("Position Error (m)")

        seq_str = f"Sequence {sequence_id} — " if sequence_id else ""
        ax.set_title(
            f"Per-Frame Absolute Trajectory Error — "
            f"{seq_str}$\\mathrm{{RMSE}}$ = {rmse_val:.4f} m"
        )
        ax.legend(loc="upper left", framealpha=0.92)

        # ── Save ─────────────────────────────────────────────────────
        fig.savefig(output_path, dpi=300)
        plt.close(fig)

    logger.info("ATE error plot   →  %s", output_path)


# ============================================================================
# CLI
# ============================================================================

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plot_results.py",
        description="Generate academic-grade VO visualizations from exported results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python plot_results.py\n"
            "  python plot_results.py --run-dir results/seq_00_20260506_201501\n"
            "  python plot_results.py --rolling-window 30 --output-dir figures/\n"
        ),
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Path to a specific run directory containing estimated_poses.txt, "
            "gt_poses.txt and summary.json.  "
            "If omitted, the latest sub-directory in --results-dir is used."
        ),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        metavar="DIR",
        help="Parent results directory to search for the latest run (default: results/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help=(
            "Directory where figures are saved.  "
            "Defaults to the resolved run directory so figures sit next to the data."
        ),
    )
    parser.add_argument(
        "--rolling-window",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Rolling-mean window size in frames for the ATE plot.  "
            "Defaults to max(5, total_frames // 50)."
        ),
    )
    return parser


def main() -> None:
    """Resolve paths, validate inputs, generate and save both figures."""
    args = _build_parser().parse_args()

    # ── 1. Resolve the run directory ─────────────────────────────────
    try:
        run_dir: Path = (
            args.run_dir if args.run_dir is not None
            else find_latest_run(args.results_dir)
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    est_path     = run_dir / "estimated_poses.txt"
    gt_path      = run_dir / "gt_poses.txt"
    summary_path = run_dir / "summary.json"
    output_dir   = args.output_dir if args.output_dir is not None else run_dir

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Run directory    : %s", run_dir)
    logger.info("Output directory : %s", output_dir)

    # ── 2. Load pose data ─────────────────────────────────────────────
    try:
        est_poses = load_kitti_poses(est_path)
        gt_poses  = load_kitti_poses(gt_path)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("Cannot load pose files: %s", exc)
        sys.exit(1)

    # ── 3. Load run summary ───────────────────────────────────────────
    summary    = load_summary(summary_path)
    seq_id     = str(summary.get("sequence_id", ""))
    ate_stored = summary.get("final_ate_meters")   # float or None

    # ── 4. Sanity-check alignment ─────────────────────────────────────
    if len(est_poses) != len(gt_poses):
        logger.warning(
            "Pose count mismatch — estimated: %d, GT: %d.  "
            "Truncating both to %d.",
            len(est_poses), len(gt_poses), min(len(est_poses), len(gt_poses)),
        )
        n = min(len(est_poses), len(gt_poses))
        est_poses = est_poses[:n]
        gt_poses  = gt_poses[:n]

    logger.info("Poses to visualize: %d frames", len(est_poses))

    # ── 5. Figure 1 — Trajectory (PDF) ────────────────────────────────
    traj_out = output_dir / "trajectory_plot.pdf"
    try:
        plot_trajectory(
            est_poses, gt_poses, traj_out,
            sequence_id=seq_id,
            ate=ate_stored,
        )
    except Exception as exc:               # noqa: BLE001
        logger.error("Trajectory plot failed: %s", exc, exc_info=True)

    # ── 6. Figure 2 — ATE over time (PNG) ────────────────────────────
    err_out = output_dir / "error_plot.png"
    try:
        plot_ate_per_frame(
            est_poses, gt_poses, err_out,
            sequence_id=seq_id,
            rolling_window=args.rolling_window,
        )
    except Exception as exc:               # noqa: BLE001
        logger.error("ATE error plot failed: %s", exc, exc_info=True)

    logger.info("All figures saved to: %s", output_dir)


if __name__ == "__main__":
    main()
