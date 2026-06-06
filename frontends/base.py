"""
frontends/base.py
=================
Abstract interface that every VO frontend must implement.

A *frontend* is responsible for two operations:
1. Detecting keypoints on the very first (or re-initialisation) frame.
2. Tracking / matching keypoints between two consecutive frames and
   returning the corresponding point pairs.

Keeping detection and tracking behind this interface allows the
``VisualOdometryPipeline`` backend (Essential Matrix + pose recovery) to
remain unchanged while different detector/tracker combinations are
benchmarked.
"""

from abc import ABC, abstractmethod
from typing import Tuple

import numpy as np


class BaseFrontend(ABC):
    """
    Interface for VO feature frontends.

    Implementations are stateless with respect to the pipeline — all mutable
    frame state lives in ``TrackingState`` and is passed explicitly.
    """

    @abstractmethod
    def initialize(self, frame: np.ndarray) -> np.ndarray:
        """
        Detect keypoints on *frame* and return their pixel coordinates.

        Called on the first frame (cold-start) and after a re-detection
        triggered by feature count falling below the minimum threshold.

        Parameters
        ----------
        frame : (H, W) uint8 greyscale image.

        Returns
        -------
        np.ndarray, shape (N, 2), dtype float32
            Detected keypoint pixel coordinates.  May be empty (shape (0, 2))
            if no keypoints are found.
        """

    @abstractmethod
    def track(
        self,
        prev_frame: np.ndarray,
        curr_frame: np.ndarray,
        prev_pts: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Track *prev_pts* from *prev_frame* into *curr_frame*.

        Parameters
        ----------
        prev_frame : (H, W) uint8 greyscale image at time t-1.
        curr_frame : (H, W) uint8 greyscale image at time t.
        prev_pts   : (N, 2) float32 keypoint coordinates in *prev_frame*.

        Returns
        -------
        curr_pts : (M, 2) float32 — successfully tracked positions in *curr_frame*.
        prev_pts : (M, 2) float32 — corresponding source positions in *prev_frame*.
        Both arrays have the same length M ≥ 0.
        """
