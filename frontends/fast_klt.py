"""
frontends/fast_klt.py
=====================
FAST corner detector + KLT optical-flow tracker frontend.

This is the baseline frontend (Config A in the comparative study).
Logic is transplanted verbatim from ``pipeline.py``; the pipeline now
delegates detection and tracking to this class.
"""

import logging
from typing import Tuple

import cv2
import numpy as np

from config_loader import PipelineConfig
from frontends.base import BaseFrontend

logger = logging.getLogger(__name__)


class FastKltFrontend(BaseFrontend):
    """
    FAST feature detector + KLT optical-flow tracker.

    Parameters
    ----------
    cfg : PipelineConfig
        Frontend hyperparameters shared with the pipeline config section.
    """

    def __init__(self, cfg: PipelineConfig) -> None:
        self._detector = cv2.FastFeatureDetector_create(
            threshold=cfg.fast_threshold,
            nonmaxSuppression=cfg.fast_nonmax_suppression,
        )
        self._lk_params = dict(
            winSize=cfg.lk_win_size,
            maxLevel=cfg.lk_max_level,
            criteria=(
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                cfg.lk_criteria_count,
                cfg.lk_criteria_eps,
            ),
        )

    # ------------------------------------------------------------------
    # BaseFrontend interface
    # ------------------------------------------------------------------

    def initialize(self, frame: np.ndarray) -> np.ndarray:
        """
        Detect FAST corners and return an (N, 2) float32 array of pixel
        coordinates.  Returns an empty (0, 2) array if no corners are found.
        """
        keypoints = self._detector.detect(frame, None)
        if not keypoints:
            logger.debug("[FastKltFrontend] No keypoints detected in frame.")
            return np.empty((0, 2), dtype=np.float32)
        return np.array([kp.pt for kp in keypoints], dtype=np.float32)

    def track(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        prev_pts: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Track *prev_pts* from *prev_frame* to *curr_frame* using KLT optical flow.
        """
        empty = np.empty((0, 2), dtype=np.float32)
        if prev_pts is None or len(prev_pts) == 0:
            return empty, empty

        prev_pts_input = prev_pts.reshape(-1, 1, 2).astype(np.float32)
        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_frame, curr_frame, prev_pts_input, None, **self._lk_params
        )

        if status is None or curr_pts is None:
            return empty, empty

        mask = status.reshape(-1).astype(bool)
        return curr_pts[mask].reshape(-1, 2), prev_pts_input[mask].reshape(-1, 2)
