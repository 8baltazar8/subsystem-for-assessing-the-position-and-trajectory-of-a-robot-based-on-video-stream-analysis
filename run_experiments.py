"""
run_experiments.py
==================
Batch runner for the comparative VO frontend study.

Executes 9 experiments (3 frontends × 3 sequences) by importing and
calling the pipeline directly — no subprocesses.  Results are written
via the standard ``ResultsExporter`` to ``results/``.

Usage
-----
    python run_experiments.py
"""

import logging
import sys
import time
from dataclasses import replace

import yaml

from config_loader import load_config, AppConfig
from dataset_provider import KittiProvider
from evaluation import MetricsEvaluator
from exporter import ResultsExporter
from pipeline import VisualOdometryPipeline
from state import TrackingState

# ---------------------------------------------------------------------------
# Experiment matrix
# ---------------------------------------------------------------------------

FRONTENDS = ["fast_klt", "orb_bf", "orb_flann"]
SEQUENCES = ["00", "05", "08"]

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.WARNING,          # suppress per-frame noise during batch runs
    format="%(asctime)s  [%(levelname)-8s]  %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)
# Keep the batch-runner's own messages visible
batch_log = logging.getLogger("run_experiments")
batch_log.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Headless single-experiment runner
# ---------------------------------------------------------------------------

def _run_one(cfg: AppConfig) -> dict:
    """
    Run a single VO experiment without any GUI.

    Parameters
    ----------
    cfg : fully-overridden ``AppConfig`` for this experiment cell.

    Returns
    -------
    dict with keys: ``ate``, ``mean_frame_ms``, ``mean_inlier_ratio``.
    """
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

    return {
        "ate": ate,
        "mean_frame_ms": state.mean_frame_ms,
        "mean_inlier_ratio": state.mean_inlier_ratio,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(config_path: str = "config.yaml") -> None:
    base_cfg = load_config(config_path)

    experiments = [
        (frontend, seq)
        for frontend in FRONTENDS
        for seq in SEQUENCES
    ]
    total = len(experiments)
    successes = 0

    print(f"\nStarting {total} experiments ({len(FRONTENDS)} frontends × {len(SEQUENCES)} sequences)\n")

    for idx, (frontend, seq) in enumerate(experiments, start=1):
        cfg = replace(
            base_cfg,
            dataset=replace(base_cfg.dataset, sequence=seq),
            pipeline=replace(base_cfg.pipeline, frontend=frontend),
        )

        label = f"[{idx}/{total}] {frontend} seq_{seq}"
        t_wall = time.perf_counter()

        try:
            metrics = _run_one(cfg)
        except Exception as exc:
            elapsed = time.perf_counter() - t_wall
            batch_log.error(
                "%s — FAILED after %.1fs: %s", label, elapsed, exc, exc_info=True
            )
            continue

        elapsed = time.perf_counter() - t_wall
        ate_str = f"{metrics['ate']:.4f} m" if metrics["ate"] >= 0 else "N/A"
        batch_log.info(
            "%s — ATE: %s, wall time: %.1fs", label, ate_str, elapsed
        )
        successes += 1

    print(f"\nDone: {successes}/{total} experiments completed successfully.\n")


if __name__ == "__main__":
    config_file = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    main(config_file)
