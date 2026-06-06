"""
pipeline.py
===========
Core Visual Odometry orchestrator.

Responsibilities
----------------
* Delegate feature detection and tracking to a ``BaseFrontend`` instance.
* Estimate the relative camera pose via the Essential Matrix (RANSAC backend).
* Recover monocular scale from KITTI ground-truth poses.
* Update ``TrackingState`` in-place; never owns mutable state itself.
* Accumulate per-frame timing and RANSAC inlier ratios into ``TrackingState``
  for benchmarking (exported to ``summary.json`` after the run).

The class is intentionally free of I/O and visualisation logic — both
concerns are handled by ``KittiProvider`` and ``main.py`` respectively.
"""

import logging
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from config_loader import PipelineConfig, PoseEstimationConfig
from frontends.fast_klt import FastKltFrontend
from frontends.orb_bf import OrbBfFrontend
from frontends.orb_flann import OrbFlannFrontend
from state import TrackingState

FRONTEND_REGISTRY = {
    "fast_klt": FastKltFrontend,
    "orb_bf": OrbBfFrontend,
    "orb_flann": OrbFlannFrontend,
}

logger = logging.getLogger(__name__)


class VisualOdometryPipeline:
    """
    Monocular VO pipeline.  Feature detection and tracking are delegated to
    an interchangeable ``BaseFrontend``; the Essential Matrix backend is fixed.

    Parameters
    ----------
    K : (3, 3) ndarray
        Camera intrinsic matrix.
    cfg_pipeline : PipelineConfig
        Frontend hyperparameters (detector, tracker, thresholds).
    cfg_pose : PoseEstimationConfig
        Backend RANSAC parameters for Essential Matrix estimation.
    """

    def __init__(
        self,
        K: np.ndarray,
        cfg_pipeline: PipelineConfig,
        cfg_pose: PoseEstimationConfig,
    ) -> None:
        self.K = K
        self.focal: float = float(K[0, 0])
        self.pp: Tuple[float, float] = (float(K[0, 2]), float(K[1, 2]))
        self._cfg = cfg_pipeline
        self._cfg_pose = cfg_pose

        frontend_cls = FRONTEND_REGISTRY.get(cfg_pipeline.frontend)
        if frontend_cls is None:
            raise ValueError(
                f"Unknown frontend '{cfg_pipeline.frontend}'. "
                f"Valid options: {list(FRONTEND_REGISTRY)}"
            )
        self._frontend = frontend_cls(cfg_pipeline)
        self.frontend_name: str = cfg_pipeline.frontend

        self.is_initialized: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_frame(
        self,
        frame: np.ndarray,
        state: TrackingState,
        gt_pose: Optional[np.ndarray] = None,
    ) -> None:
        """
        Process one greyscale frame and update *state* in-place.

        On the very first call the pipeline enters initialisation mode:
        features are detected and the starting pose (identity) is recorded.
        Subsequent calls run the full frontend → backend → scale-recovery
        → state-update pipeline.

        Parameters
        ----------
        frame   : (H, W) uint8 greyscale image.
        state   : mutable tracking state updated in-place.
        gt_pose : 4×4 KITTI ground-truth pose for this frame (or None).
        """
        if not self.is_initialized:
            self._initialize(frame, state, gt_pose)
            return

        t_start = time.perf_counter()

        # ── 1. Feature tracking via frontend ────────────────────────────
        curr_kp, prev_kp = self._frontend.track(
            state.prev_frame, frame, state.prev_keypoints
        )

        if len(curr_kp) < self._cfg.min_matches:
            logger.debug(
                "[Pipeline] Too few correspondences (%d < %d) — skipping pose.",
                len(curr_kp), self._cfg.min_matches,
            )
            state.prev_frame = frame
            state.prev_keypoints = self._frontend.initialize(frame)
            return

        # For tracking-based frontends (KLT): proactively re-detect when the
        # tracked count degrades below min_features (but still estimate pose).
        if len(curr_kp) < self._cfg.min_features:
            logger.debug(
                "[Pipeline] Feature count low (%d < %d) — scheduling re-detect.",
                len(curr_kp), self._cfg.min_features,
            )
            state.prev_keypoints = self._frontend.initialize(frame)

        # ── 2. Essential Matrix + pose recovery ──────────────────────────
        E, _ = cv2.findEssentialMat(
            curr_kp, prev_kp,
            focal=self.focal,
            pp=self.pp,
            method=cv2.RANSAC,
            prob=self._cfg_pose.ransac_prob,
            threshold=self._cfg_pose.ransac_threshold,
        )

        if E is None:
            logger.warning("[Pipeline] findEssentialMat returned None — skipping frame.")
            state.prev_frame = frame
            state.prev_keypoints = curr_kp
            return
        if E.shape != (3, 3):
            E = E[:3, :]
            logger.debug("[Pipeline] Non-standard E shape — using first hypothesis.")

        num_inliers, R, t, _ = cv2.recoverPose(
            E, curr_kp, prev_kp, focal=self.focal, pp=self.pp
        )

        # ── 3. Accumulate benchmarking stats ─────────────────────────────
        state.inlier_ratios.append(num_inliers / max(len(curr_kp), 1))

        # ── 4. Monocular scale recovery (GT-based) ───────────────────────
        if gt_pose is not None and len(state.gt_trajectory) > 0:
            scale = self._get_absolute_scale(gt_pose, state.gt_trajectory[-1])
        else:
            scale = 1.0

        # ── 5. State update ───────────────────────────────────────────────
        if scale > self._cfg.scale_threshold:
            state.update_pose(R, t, scale)
            if gt_pose is not None:
                state.add_gt_pose(gt_pose)

        state.prev_frame = frame
        state.prev_keypoints = curr_kp
        state.curr_keypoints = curr_kp

        state.frame_times.append(time.perf_counter() - t_start)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _initialize(
        self,
        frame: np.ndarray,
        state: TrackingState,
        gt_pose: Optional[np.ndarray],
    ) -> None:
        state.prev_frame = frame
        state.prev_keypoints = self._frontend.initialize(frame)

        state.trajectory.append(state.current_pose[:3, 3].copy())
        state.pose_matrices.append(state.current_pose.copy())

        if gt_pose is not None:
            state.add_gt_pose(gt_pose)

        self.is_initialized = True
        logger.info(
            "[Pipeline] Initialised with %s — %d keypoints detected.",
            self.frontend_name, len(state.prev_keypoints),
        )

    @staticmethod
    def _get_absolute_scale(
        current_gt: np.ndarray,
        prev_gt_pos: np.ndarray,
    ) -> float:
        return float(np.linalg.norm(current_gt[:3, 3] - prev_gt_pos))
