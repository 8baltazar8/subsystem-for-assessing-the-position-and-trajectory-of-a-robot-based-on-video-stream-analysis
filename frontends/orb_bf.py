"""
frontends/orb_bf.py
===================
ORB detector + Brute-Force Hamming matcher frontend (Config B).

Both frames are detected and described at track-time so that fresh
descriptors are available for matching.  The ``prev_pts`` argument
received from the pipeline is intentionally ignored — ORB does not
propagate points forward via optical flow.
"""

import logging
from typing import Tuple

import cv2
import numpy as np

from config_loader import PipelineConfig
from frontends.base import BaseFrontend

logger = logging.getLogger(__name__)


class OrbBfFrontend(BaseFrontend):
    """
    ORB feature detector with Brute-Force (Hamming) descriptor matching.

    Parameters
    ----------
    cfg : PipelineConfig
        ``max_features`` controls the ORB detector keypoint budget.
    """

    def __init__(self, cfg: PipelineConfig) -> None:
        self._max_features = cfg.max_features
        self._detector = cv2.ORB_create(nfeatures=cfg.max_features)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    # ------------------------------------------------------------------
    # BaseFrontend interface
    # ------------------------------------------------------------------

    def initialize(self, frame: np.ndarray) -> np.ndarray:
        """Detect ORB keypoints on *frame* and return (N, 2) float32 coords."""
        keypoints = self._detector.detect(frame, None)
        if not keypoints:
            logger.debug("[OrbBfFrontend] No keypoints detected in frame.")
            return np.empty((0, 2), dtype=np.float32)
        return np.array([kp.pt for kp in keypoints], dtype=np.float32)

    def track(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        prev_pts: np.ndarray,  # unused — ORB detects fresh each call
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Detect ORB on both frames, match with BF Hamming, and return the
        top-N matched point pairs sorted by descriptor distance.
        """
        empty = np.empty((0, 2), dtype=np.float32)

        kp_prev, desc_prev = self._detector.detectAndCompute(prev_frame, None)
        kp_curr, desc_curr = self._detector.detectAndCompute(curr_frame, None)

        if desc_prev is None or desc_curr is None or len(kp_prev) < 2 or len(kp_curr) < 2:
            logger.debug("[OrbBfFrontend] Insufficient keypoints for matching.")
            return empty, empty

        matches = self._matcher.match(desc_prev, desc_curr)
        if not matches:
            return empty, empty

        matches = sorted(matches, key=lambda m: m.distance)
        matches = matches[: self._max_features]

        prev_matched = np.array(
            [kp_prev[m.queryIdx].pt for m in matches], dtype=np.float32
        )
        curr_matched = np.array(
            [kp_curr[m.trainIdx].pt for m in matches], dtype=np.float32
        )
        return curr_matched, prev_matched
