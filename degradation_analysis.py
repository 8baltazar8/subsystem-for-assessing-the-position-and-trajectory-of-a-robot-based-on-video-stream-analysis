"""
degradation_analysis.py
=======================
Degradation analysis for sequences 01 (highway) and 08 (complex turns).

Runs Config A (fast_klt) on each sequence, collects per-frame inlier ratios
and frame times, then reports statistics on degradation events (frames where
inlier_ratio < threshold) and identifies minimum viable inlier counts.

Output: results/degradation_seq{id}.csv  (per-frame data)
        results/degradation_summary.csv   (aggregate statistics)
"""

import csv
import logging
import sys
from dataclasses import replace
from pathlib import Path

from config_loader import load_config
from dataset_provider import KittiProvider
from evaluation import MetricsEvaluator
from exporter import ResultsExporter
from pipeline import VisualOdometryPipeline
from state import TrackingState

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s  [%(levelname)-8s]  %(name)s — %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("degradation_analysis")
log.setLevel(logging.INFO)

SEQUENCES = ["01", "08"]
FRONTEND  = "fast_klt"
DEGRADATION_THRESHOLD = 0.3   # inlier ratio below this → degraded frame


def run_one(cfg):
    provider = KittiProvider(cfg.dataset)
    pipeline = VisualOdometryPipeline(
        provider.get_camera_intrinsics(), cfg.pipeline, cfg.pose_estimation
    )
    state = TrackingState()

    while provider.has_more_frames():
        frame = provider.get_next_frame()
        if frame is None:
            break
        pipeline.process_frame(frame, state, provider.get_ground_truth())

    ate = MetricsEvaluator.compute_ate(state.trajectory, state.gt_trajectory)

    exporter = ResultsExporter(cfg.output.results_dir, cfg.dataset.sequence)
    exporter.export_all(
        pose_matrices=state.pose_matrices,
        gt_pose_matrices=state.gt_pose_matrices,
        total_frames=len(provider.image_files),
        corrupted_frames=provider.skipped_frames,
        ate=ate,
        frontend_name=pipeline.frontend_name,
        mean_frame_ms=state.mean_frame_ms,
        mean_inlier_ratio=state.mean_inlier_ratio,
    )

    return state, provider, ate


def analyse(seq: str, state: TrackingState, provider, ate: float) -> dict:
    ratios = state.inlier_ratios
    times  = state.frame_times

    n = len(ratios)
    if n == 0:
        return {}

    degraded = [r for r in ratios if r < DEGRADATION_THRESHOLD]
    near_zero = [r for r in ratios if r < 0.1]

    # Percentile-based minimum viable count (5th percentile of inlier ratios)
    sorted_r = sorted(ratios)
    p5  = sorted_r[max(0, int(0.05 * n))]
    p10 = sorted_r[max(0, int(0.10 * n))]
    p25 = sorted_r[max(0, int(0.25 * n))]

    return {
        "sequence": seq,
        "total_frames": len(provider.image_files),
        "frames_with_pose": n,
        "corrupted_skipped": provider.skipped_frames,
        "ate_rmse": round(ate, 4),
        "mean_inlier_ratio": round(sum(ratios) / n, 4),
        "min_inlier_ratio": round(min(ratios), 4),
        "max_inlier_ratio": round(max(ratios), 4),
        "p5_inlier_ratio": round(p5, 4),
        "p10_inlier_ratio": round(p10, 4),
        "p25_inlier_ratio": round(p25, 4),
        "degraded_frames_lt30pct": len(degraded),
        "degraded_pct": round(100.0 * len(degraded) / n, 2),
        "near_zero_frames_lt10pct": len(near_zero),
        "mean_frame_ms": round(state.mean_frame_ms, 2) if state.mean_frame_ms else None,
    }


def save_per_frame(seq: str, state: TrackingState):
    path = Path(f"results/degradation_seq{seq}.csv")
    ratios = state.inlier_ratios
    times  = state.frame_times

    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame", "inlier_ratio", "frame_ms", "degraded"])
        for i, (r, t) in enumerate(zip(ratios, times)):
            writer.writerow([
                i + 1,
                round(r, 4),
                round(t * 1000, 2),
                int(r < DEGRADATION_THRESHOLD),
            ])
    log.info("Per-frame data saved to %s", path)


def main():
    base_cfg = load_config("config.yaml")
    base_cfg = replace(
        base_cfg,
        pipeline=replace(base_cfg.pipeline, frontend=FRONTEND),
        video=replace(base_cfg.video, enabled=False),
    )

    summary_rows = []
    for seq in SEQUENCES:
        cfg = replace(base_cfg, dataset=replace(base_cfg.dataset, sequence=seq))
        log.info("Running degradation analysis: frontend=%s, seq=%s ...", FRONTEND, seq)
        state, provider, ate = run_one(cfg)
        stats = analyse(seq, state, provider, ate)
        summary_rows.append(stats)
        save_per_frame(seq, state)

        log.info(
            "  seq %s: ATE=%.4f m, mean_inlier=%.4f, degraded_frames=%d (%.1f%%)",
            seq, stats["ate_rmse"], stats["mean_inlier_ratio"],
            stats["degraded_frames_lt30pct"], stats["degraded_pct"],
        )

    # Save aggregate summary
    summary_path = Path("results/degradation_summary.csv")
    if summary_rows:
        with open(summary_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=summary_rows[0].keys())
            writer.writeheader()
            writer.writerows(summary_rows)

    # Print table
    print("\n=== Degradation Analysis Summary ===\n")
    for r in summary_rows:
        print(f"Sequence {r['sequence']}:")
        print(f"  Total frames:          {r['total_frames']}")
        print(f"  Frames with pose:      {r['frames_with_pose']}")
        print(f"  Corrupted (skipped):   {r['corrupted_skipped']}")
        print(f"  ATE RMSE:              {r['ate_rmse']} m")
        print(f"  Mean inlier ratio:     {r['mean_inlier_ratio']}")
        print(f"  Min inlier ratio:      {r['min_inlier_ratio']}")
        print(f"  P5  inlier ratio:      {r['p5_inlier_ratio']}")
        print(f"  P10 inlier ratio:      {r['p10_inlier_ratio']}")
        print(f"  P25 inlier ratio:      {r['p25_inlier_ratio']}")
        print(f"  Degraded (<30%):       {r['degraded_frames_lt30pct']} frames ({r['degraded_pct']}%)")
        print(f"  Near-zero  (<10%):     {r['near_zero_frames_lt10pct']} frames")
        print(f"  Mean frame time:       {r['mean_frame_ms']} ms")
        print()


if __name__ == "__main__":
    main()
