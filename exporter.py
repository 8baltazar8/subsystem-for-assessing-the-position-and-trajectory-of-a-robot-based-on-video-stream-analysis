"""
exporter.py
===========
Persistence layer for VO pipeline results.

Every run writes three artefacts into a timestamped sub-directory under
``results_dir``:

``estimated_poses.txt``
    Estimated camera poses in the KITTI odometry text format:
    one 3×4 row-major matrix per line (12 space-separated floats).

``gt_poses.txt``
    Ground-truth poses for the same frames, same format.
    Only frames that contributed a pose estimate are included, so this file
    is directly comparable to ``estimated_poses.txt`` line-by-line.

``summary.json``
    Human- and machine-readable run statistics:
    sequence ID, timestamp, frame counts, and final ATE.
"""

import json
import logging
import os
from datetime import datetime
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class ResultsExporter:
    """
    Writes VO result artefacts to ``<results_dir>/seq_<sequence>_<timestamp>/``.

    Parameters
    ----------
    results_dir : str
        Parent output directory (created if absent).
    sequence_id : str
        KITTI sequence identifier used in directory naming and summary JSON.
    """

    def __init__(self, results_dir: str, sequence_id: str) -> None:
        self.sequence_id = sequence_id
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = os.path.join(results_dir, f"seq_{sequence_id}_{timestamp}")
        os.makedirs(self.run_dir, exist_ok=True)
        logger.info("[Exporter] Output directory: %s", self.run_dir)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def save_estimated_trajectory(self, pose_matrices: List[np.ndarray]) -> str:
        """
        Writes estimated poses as a KITTI-format text file.

        Parameters
        ----------
        pose_matrices : list of (4, 4) ndarray
            One 4×4 homogeneous transformation matrix per pose estimate.

        Returns
        -------
        str
            Absolute path to the written file.
        """
        return self._write_pose_file(
            pose_matrices, "estimated_poses.txt", "estimated trajectory"
        )

    def save_gt_trajectory(self, gt_pose_matrices: List[np.ndarray]) -> str:
        """
        Writes ground-truth poses (for processed frames only) as a
        KITTI-format text file.

        Parameters
        ----------
        gt_pose_matrices : list of (4, 4) ndarray

        Returns
        -------
        str
            Absolute path to the written file.
        """
        return self._write_pose_file(
            gt_pose_matrices, "gt_poses.txt", "ground-truth trajectory"
        )

    def save_summary(
        self,
        total_frames: int,
        corrupted_frames: int,
        ate: float,
        frontend_name: Optional[str] = None,
        mean_frame_ms: Optional[float] = None,
        mean_inlier_ratio: Optional[float] = None,
    ) -> str:
        """
        Writes a JSON run-summary file.

        Parameters
        ----------
        total_frames : int
            Total number of frames in the sequence (including corrupted ones).
        corrupted_frames : int
            Number of frames skipped due to I/O or PNG integrity errors.
        ate : float
            Absolute Trajectory Error (RMSE) in metres.
            Pass a negative value if ATE could not be computed.
        frontend_name : str, optional
            Class name of the frontend used (e.g. ``FastKltFrontend``).
        mean_frame_ms : float, optional
            Mean per-frame processing time in milliseconds.
        mean_inlier_ratio : float, optional
            Mean ratio of RANSAC inliers to total tracked points.

        Returns
        -------
        str
            Absolute path to the written file.
        """
        summary = {
            "sequence_id": self.sequence_id,
            "run_timestamp": datetime.now().isoformat(),
            "frontend_name": frontend_name,
            "total_frames_in_sequence": total_frames,
            "corrupted_frames_skipped": corrupted_frames,
            "frames_with_pose_estimate": total_frames - corrupted_frames,
            "final_ate_meters": round(float(ate), 6) if ate >= 0.0 else None,
            "mean_frame_ms": round(mean_frame_ms, 4) if mean_frame_ms is not None else None,
            "mean_inlier_ratio": round(mean_inlier_ratio, 6) if mean_inlier_ratio is not None else None,
        }
        path = os.path.join(self.run_dir, "summary.json")
        with open(path, "w") as fh:
            json.dump(summary, fh, indent=4)
        logger.info("[Exporter] Summary saved: %s", path)
        self._log_summary_table(summary)
        return path

    def export_all(
        self,
        pose_matrices: List[np.ndarray],
        gt_pose_matrices: Optional[List[np.ndarray]],
        total_frames: int,
        corrupted_frames: int,
        ate: float,
        frontend_name: Optional[str] = None,
        mean_frame_ms: Optional[float] = None,
        mean_inlier_ratio: Optional[float] = None,
    ) -> None:
        """
        Convenience wrapper: saves all three artefacts in one call.

        The method is intentionally *not* atomic — partial writes are useful
        for post-mortem inspection after an unexpected crash.

        Pass ``gt_pose_matrices=None`` when no ground truth is available
        (e.g. phone camera video mode); ``gt_poses.txt`` will be skipped.
        """
        self.save_estimated_trajectory(pose_matrices)
        if gt_pose_matrices is not None:
            self.save_gt_trajectory(gt_pose_matrices)
        else:
            logger.info("[Exporter] No ground truth available — skipping gt_poses.txt.")
        self.save_summary(
            total_frames, corrupted_frames, ate,
            frontend_name=frontend_name,
            mean_frame_ms=mean_frame_ms,
            mean_inlier_ratio=mean_inlier_ratio,
        )
        logger.info("[Exporter] All artefacts written to: %s", self.run_dir)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _write_pose_file(
        self,
        pose_matrices: List[np.ndarray],
        filename: str,
        label: str,
    ) -> str:
        """
        Serialises a list of 4×4 pose matrices to KITTI text format.

        KITTI format: each line contains 12 space-separated floats
        representing a 3×4 matrix in row-major order:
            r00 r01 r02 tx  r10 r11 r12 ty  r20 r21 r22 tz
        """
        if not pose_matrices:
            logger.warning(
                "[Exporter] No poses to write for '%s' — file will be empty.", label
            )

        path = os.path.join(self.run_dir, filename)
        with open(path, "w") as fh:
            for pose in pose_matrices:
                row_major = pose[:3, :].flatten()   # 3×4 → 12 values
                fh.write(" ".join(f"{v:.6e}" for v in row_major) + "\n")

        logger.info(
            "[Exporter] %s saved — %d poses → %s",
            label.capitalize(), len(pose_matrices), path,
        )
        return path

    @staticmethod
    def _log_summary_table(summary: dict) -> None:
        """Prints a compact human-readable summary to the log."""
        ate_str = (
            f"{summary['final_ate_meters']:.4f} m"
            if summary["final_ate_meters"] is not None
            else "N/A"
        )
        frame_ms_str = (
            f"{summary['mean_frame_ms']:.2f} ms"
            if summary["mean_frame_ms"] is not None
            else "N/A"
        )
        inlier_str = (
            f"{summary['mean_inlier_ratio']:.4f}"
            if summary["mean_inlier_ratio"] is not None
            else "N/A"
        )
        logger.info(
            "[Exporter] ┌─ Run Summary ───────────────────────────────\n"
            "           │  Sequence          : %s\n"
            "           │  Frontend          : %s\n"
            "           │  Total frames      : %d\n"
            "           │  Corrupted skipped : %d\n"
            "           │  Poses estimated   : %d\n"
            "           │  Final ATE         : %s\n"
            "           │  Mean frame time   : %s\n"
            "           │  Mean inlier ratio : %s\n"
            "           └────────────────────────────────────────────",
            summary["sequence_id"],
            summary.get("frontend_name") or "N/A",
            summary["total_frames_in_sequence"],
            summary["corrupted_frames_skipped"],
            summary["frames_with_pose_estimate"],
            ate_str,
            frame_ms_str,
            inlier_str,
        )
