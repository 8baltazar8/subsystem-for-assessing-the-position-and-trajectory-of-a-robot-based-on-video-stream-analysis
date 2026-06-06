"""
state.py
========
Mutable data container shared between the VO pipeline and the export layer.

Design notes
------------
* ``trajectory`` / ``gt_trajectory`` — XYZ positions only; used for
  real-time visualisation and ATE computation (lightweight).
* ``pose_matrices`` / ``gt_pose_matrices`` — full 4×4 homogeneous matrices;
  used by ``ResultsExporter`` to write KITTI-format output files.
* Both pairs are always updated together (inside ``update_pose`` /
  ``add_gt_pose``) so their lengths stay in sync at all times.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


def _mean_or_none(values: List[float]) -> Optional[float]:
    return float(np.mean(values)) if values else None


@dataclass
class TrackingState:
    """
    Holds all mutable state of the Visual Odometry pipeline between frames.

    The object is created in ``main()`` and passed to the producer thread
    by reference.  ``threading.Thread.join()`` provides the happens-before
    guarantee needed for the main thread to safely read it after processing.
    """

    # ------------------------------------------------------------------ #
    # Pose tracking                                                        #
    # ------------------------------------------------------------------ #

    # Current estimated global pose (4×4 homogeneous, camera-to-world)
    current_pose: np.ndarray = field(default_factory=lambda: np.eye(4))

    # Estimated positions — (N,) list of (3,) arrays — for visualisation / ATE
    trajectory: List[np.ndarray] = field(default_factory=list)

    # Estimated poses — (N,) list of (4,4) arrays — for KITTI-format export
    pose_matrices: List[np.ndarray] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    # Ground truth                                                         #
    # ------------------------------------------------------------------ #

    # GT positions — kept in 1-to-1 correspondence with ``trajectory``
    gt_trajectory: List[np.ndarray] = field(default_factory=list)

    # Full GT poses — kept in 1-to-1 correspondence with ``pose_matrices``
    gt_pose_matrices: List[np.ndarray] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    # Per-frame data (updated every frame by the pipeline)                #
    # ------------------------------------------------------------------ #

    prev_frame: Optional[np.ndarray] = None
    prev_keypoints: Optional[np.ndarray] = None
    curr_keypoints: Optional[np.ndarray] = None   # For visualisation only

    # ------------------------------------------------------------------ #
    # Benchmarking accumulators (populated by pipeline per processed frame) #
    # ------------------------------------------------------------------ #

    frame_times: List[float] = field(default_factory=list)   # seconds per frame
    inlier_ratios: List[float] = field(default_factory=list) # RANSAC inlier ratio

    # ------------------------------------------------------------------ #
    # Derived metrics (read after producer thread finishes)               #
    # ------------------------------------------------------------------ #

    @property
    def mean_frame_ms(self) -> Optional[float]:
        v = _mean_or_none(self.frame_times)
        return round(v * 1000.0, 4) if v is not None else None

    @property
    def mean_inlier_ratio(self) -> Optional[float]:
        v = _mean_or_none(self.inlier_ratios)
        return round(v, 6) if v is not None else None

    # ------------------------------------------------------------------ #
    # Mutating helpers                                                     #
    # ------------------------------------------------------------------ #

    def update_pose(self, R: np.ndarray, t: np.ndarray, scale: float = 1.0) -> None:
        """
        Applies the relative transform ``[R | scale*t]`` to ``current_pose``
        and records the new position in both the lightweight and the full-matrix
        trajectory lists.

        Parameters
        ----------
        R : (3, 3) ndarray   Rotation matrix from ``cv2.recoverPose``.
        t : (3, 1) ndarray   Translation vector (unit-scale, monocular).
        scale : float        Absolute scale recovered from ground truth.
        """
        relative_transform = np.eye(4)
        relative_transform[:3, :3] = R
        relative_transform[:3, 3] = t.reshape(3) * scale

        self.current_pose = self.current_pose @ relative_transform

        # Append to both representations in the same call — they stay in sync
        self.trajectory.append(self.current_pose[:3, 3].copy())
        self.pose_matrices.append(self.current_pose.copy())

    def add_gt_pose(self, gt_pose: np.ndarray) -> None:
        """
        Records a ground-truth pose in both the position list and the
        full-matrix list.

        Must be called at the same time as ``update_pose`` to keep the
        estimated and GT trajectories aligned for ATE computation.

        Parameters
        ----------
        gt_pose : (4, 4) ndarray   KITTI ground-truth transformation matrix.
        """
        self.gt_trajectory.append(gt_pose[:3, 3].copy())
        self.gt_pose_matrices.append(gt_pose.copy())
