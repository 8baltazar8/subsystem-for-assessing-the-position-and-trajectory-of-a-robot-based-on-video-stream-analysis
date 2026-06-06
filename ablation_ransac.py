"""
ablation_ransac.py
==================
RANSAC threshold ablation study.

Runs Config A (fast_klt) on sequence 00 with four inlier_threshold values:
[0.5, 1.0, 2.0, 3.0] pixels.  Saves a summary CSV to results/ablation_ransac.csv.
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
log = logging.getLogger("ablation_ransac")
log.setLevel(logging.INFO)

THRESHOLDS = [0.5, 1.0, 2.0, 3.0]
SEQUENCE   = "00"
FRONTEND   = "fast_klt"
OUTPUT_CSV = Path("results/ablation_ransac.csv")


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
        frontend_name=f"{pipeline.frontend_name}_thr{cfg.pose_estimation.ransac_threshold}",
        mean_frame_ms=state.mean_frame_ms,
        mean_inlier_ratio=state.mean_inlier_ratio,
    )

    return {
        "ransac_threshold": cfg.pose_estimation.ransac_threshold,
        "ate_rmse": round(ate, 4),
        "mean_frame_ms": round(state.mean_frame_ms, 2) if state.mean_frame_ms else None,
        "mean_inlier_ratio": round(state.mean_inlier_ratio, 4) if state.mean_inlier_ratio else None,
    }


def main():
    base_cfg = load_config("config.yaml")
    base_cfg = replace(
        base_cfg,
        dataset=replace(base_cfg.dataset, sequence=SEQUENCE),
        pipeline=replace(base_cfg.pipeline, frontend=FRONTEND),
        video=replace(base_cfg.video, enabled=False),
    )

    rows = []
    for thr in THRESHOLDS:
        cfg = replace(
            base_cfg,
            pose_estimation=replace(base_cfg.pose_estimation, ransac_threshold=thr),
        )
        log.info("Running threshold=%.1f on seq %s ...", thr, SEQUENCE)
        result = run_one(cfg)
        rows.append(result)
        log.info(
            "  threshold=%.1f  ATE=%.4f m  frame_ms=%.2f  inlier_ratio=%.4f",
            thr, result["ate_rmse"],
            result["mean_frame_ms"] or 0,
            result["mean_inlier_ratio"] or 0,
        )

    OUTPUT_CSV.parent.mkdir(exist_ok=True)
    with open(OUTPUT_CSV, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nAblation results written to {OUTPUT_CSV}\n")
    print(f"{'threshold':>12}  {'ATE (m)':>10}  {'frame_ms':>10}  {'inlier_ratio':>14}")
    print("-" * 54)
    for r in rows:
        print(
            f"{r['ransac_threshold']:>12.1f}  "
            f"{r['ate_rmse']:>10.4f}  "
            f"{r['mean_frame_ms']:>10.2f}  "
            f"{r['mean_inlier_ratio']:>14.4f}"
        )


if __name__ == "__main__":
    main()
