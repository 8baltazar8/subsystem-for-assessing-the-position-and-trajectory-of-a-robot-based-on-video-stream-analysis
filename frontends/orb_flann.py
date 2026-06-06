"""
frontends/orb_flann.py
======================
ORB detector + FLANN (LSH) matcher with Lowe's ratio test frontend (Config C).

FLANN's LSH index is suited for binary descriptors produced by ORB.
Lowe's ratio test (threshold 0.75) filters ambiguous matches before
returning point pairs to the pipeline.
"""

import logging
from typing import Tuple

import cv2
import numpy as np

from config_loader import PipelineConfig
from frontends.base import BaseFrontend

logger = logging.getLogger(__name__)

# LSH index parameters for binary (ORB) descriptors
_FLANN_INDEX_LSH = 6
_INDEX_PARAMS = dict(
    algorithm=_FLANN_INDEX_LSH,
    table_number=6,
    key_size=12,
    multi_probe_level=1,
)
_SEARCH_PARAMS = dict(checks=50)

_LOWE_RATIO = 0.75


class OrbFlannFrontend(BaseFrontend):
    """
    ORB feature detector with FLANN (LSH) matcher and Lowe's ratio test.

    Parameters
    ----------
    cfg : PipelineConfig
        ``max_features`` controls the ORB detector keypoint budget.
    """

    def __init__(self, cfg: PipelineConfig) -> None:
        self._detector = cv2.ORB_create(nfeatures=cfg.max_features)
        self._matcher = cv2.FlannBasedMatcher(_INDEX_PARAMS, _SEARCH_PARAMS)

    # ------------------------------------------------------------------
    # BaseFrontend interface
    # ------------------------------------------------------------------

    def initialize(self, frame: np.ndarray) -> np.ndarray:
        """Detect ORB keypoints on *frame* and return (N, 2) float32 coords."""
        keypoints = self._detector.detect(frame, None)
        if not keypoints:
            logger.debug("[OrbFlannFrontend] No keypoints detected in frame.")
            return np.empty((0, 2), dtype=np.float32)
        return np.array([kp.pt for kp in keypoints], dtype=np.float32)

    def track(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        prev_pts: np.ndarray,  # unused — ORB detects fresh each call
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect ORB on both frames, match with FLANN-LSH, apply Lowe's ratio
        test, and return surviving matched point pairs.
        """
        empty = np.empty((0, 2), dtype=np.float32)

        kp_prev, desc_prev = self._detector.detectAndCompute(prev_frame, None)
        kp_curr, desc_curr = self._detector.detectAndCompute(curr_frame, None)

        if desc_prev is None or desc_curr is None or len(kp_prev) < 2 or len(kp_curr) < 2:
            logger.debug("[OrbFlannFrontend] Insufficient keypoints for matching.")
            return empty, empty

        raw_matches = self._matcher.knnMatch(desc_prev, desc_curr, k=2)

        good: list = []
        for pair in raw_matches:
            if len(pair) == 2:
                m, n = pair
                if m.distance < _LOWE_RATIO * n.distance:
                    good.append(m)

        if not good:
            logger.debug("[OrbFlannFrontend] No matches survived ratio test.")
            return empty, empty

        prev_matched = np.array(
            [kp_prev[m.queryIdx].pt for m in good], dtype=np.float32
        )
        curr_matched = np.array(
            [kp_curr[m.trainIdx].pt for m in good], dtype=np.float32
        )
        return curr_matched, prev_matched
