"""
dataset_provider.py
===================
Dataset I/O abstraction layer following the Adapter pattern.

``AbstractDatasetProvider`` defines the interface consumed by the VO
pipeline.  ``KittiProvider`` is the concrete KITTI implementation.

Corrupted-frame handling
------------------------
Real-world KITTI distributions occasionally contain PNGs with CRC errors
(``libpng error: IDAT: CRC error``).  ``cv2.imread`` returns ``None``
for these files; it does not raise an exception.  ``KittiProvider``
handles this transparently inside ``get_next_frame``:

* Each candidate path is tried in a try/except block.
* If the decoded image is ``None`` **or** any other exception is raised,
  the frame is counted in ``skipped_frames``, a ``WARNING`` is emitted,
  and the method advances to the next file automatically.
* The caller (producer thread in ``main.py``) receives only valid frames
  — it never sees ``None`` unless the sequence is exhausted.
* ``get_ground_truth`` always returns the GT pose for the last frame
  successfully returned by ``get_next_frame``, so both stay in sync.
"""

import logging
import os
from abc import ABC, abstractmethod
from typing import List, Optional

import cv2
import numpy as np

from config_loader import DatasetConfig, VideoConfig

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class AbstractDatasetProvider(ABC):
    """
    Common interface for dataset-specific I/O adapters.

    Implementing this interface allows the VO pipeline to be swapped between
    KITTI, EuRoC, TUM, or any custom dataset without touching pipeline code.
    """

    @abstractmethod
    def get_next_frame(self) -> Optional[np.ndarray]:
        """Return the next valid greyscale image, or ``None`` if exhausted."""

    @abstractmethod
    def get_camera_intrinsics(self) -> np.ndarray:
        """Return the 3×3 camera intrinsic matrix K."""

    @abstractmethod
    def get_ground_truth(self) -> Optional[np.ndarray]:
        """Return the 4×4 GT pose for the frame most recently returned."""

    @abstractmethod
    def has_more_frames(self) -> bool:
        """``True`` while at least one unread frame index remains."""

    @property
    @abstractmethod
    def frame_count(self) -> int:
        """Total number of frames (including skipped) in this source."""


# ---------------------------------------------------------------------------
# KITTI implementation
# ---------------------------------------------------------------------------

class KittiProvider(AbstractDatasetProvider):
    """
    Reads a KITTI odometry sequence from disk.

    Expected directory layout::

        <path>/
          sequences/<sequence>/
            image_0/          ← greyscale left-camera PNGs
            calib.txt
          poses/<sequence>.txt

    Parameters
    ----------
    cfg : DatasetConfig
        Typed configuration carrying ``path`` and ``sequence``.

    Attributes
    ----------
    skipped_frames : int
        Running count of frames skipped due to I/O or PNG integrity errors.
        Available after processing for inclusion in the run summary.
    """

    def __init__(self, cfg: DatasetConfig) -> None:
        self._cfg = cfg
        self.frame_index: int = 0
        self.skipped_frames: int = 0

        self._image_dir = os.path.join(cfg.path, "sequences", cfg.sequence, "image_0")
        self._calib_file = os.path.join(cfg.path, "sequences", cfg.sequence, "calib.txt")
        self._poses_file = os.path.join(cfg.path, "poses", f"{cfg.sequence}.txt")

        self.image_files: List[str] = sorted(
            f for f in os.listdir(self._image_dir) if f.endswith(".png")
        )
        self._K: np.ndarray = self._load_calib()
        self._gt_poses: List[np.ndarray] = self._load_poses()

        logger.info(
            "[KittiProvider] Sequence '%s' | %d image files | %d GT poses",
            cfg.sequence, len(self.image_files), len(self._gt_poses),
        )

    # ------------------------------------------------------------------
    # AbstractDatasetProvider interface
    # ------------------------------------------------------------------

    def get_next_frame(self) -> Optional[np.ndarray]:
        """
        Return the next **valid** (non-corrupted) greyscale frame.

        Internally loops over corrupted / unreadable files, logging a
        ``WARNING`` for each one and incrementing ``skipped_frames``.
        Returns ``None`` only when the sequence is fully exhausted.
        """
        while self.has_more_frames():
            img_path = os.path.join(self._image_dir, self.image_files[self.frame_index])
            self.frame_index += 1          # advance unconditionally so the
                                           # index is always consistent with
                                           # get_ground_truth()
            try:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    # imread silently returns None for CRC-corrupt PNGs
                    raise ValueError("cv2.imread returned None (possible PNG CRC error)")
                return img
            except Exception as exc:       # noqa: BLE001
                self.skipped_frames += 1
                logger.warning(
                    "[KittiProvider] Skipping corrupt/unreadable frame "
                    "(total skipped: %d) — %s — %s",
                    self.skipped_frames, img_path, exc,
                )
        return None   # sequence exhausted

    def get_camera_intrinsics(self) -> np.ndarray:
        """Return the 3×3 camera intrinsic matrix K parsed from calib.txt."""
        return self._K

    def get_ground_truth(self) -> Optional[np.ndarray]:
        """
        Return the 4×4 GT pose for the frame most recently delivered by
        ``get_next_frame``.

        Because ``get_next_frame`` increments ``frame_index`` *before*
        returning, the matching GT index is always ``frame_index - 1``.
        Skipped (corrupted) frames also advance the index, so the GT
        is always aligned with the returned image.
        """
        idx = self.frame_index - 1
        if 0 <= idx < len(self._gt_poses):
            return self._gt_poses[idx]
        return None

    def has_more_frames(self) -> bool:
        """``True`` while ``frame_index`` has not reached the end of the list."""
        return self.frame_index < len(self.image_files)

    @property
    def frame_count(self) -> int:
        return len(self.image_files)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_calib(self) -> np.ndarray:
        """
        Parse ``calib.txt`` and extract K from the P0 projection matrix.

        KITTI P0 has the form K · [I | 0], so the leftmost 3×3 block is K.
        Falls back to the identity matrix and logs an error on failure.
        """
        try:
            with open(self._calib_file, "r") as fh:
                line = fh.readline()           # first line: P0: f_u 0 c_u 0 …
            values = [float(x) for x in line.split()[1:]]   # strip "P0:" label
            P0 = np.array(values).reshape(3, 4)
            K = P0[:, :3]                      # K is the first 3×3 block
            logger.debug(
                "[KittiProvider] K loaded — focal=%.2f pp=(%.1f, %.1f)",
                K[0, 0], K[0, 2], K[1, 2],
            )
            return K
        except Exception as exc:               # noqa: BLE001
            logger.error(
                "[KittiProvider] Failed to load calibration: %s — "
                "falling back to identity matrix.", exc,
            )
            return np.eye(3)

    def _load_poses(self) -> List[np.ndarray]:
        """
        Parse ``poses/<sequence>.txt`` into a list of 4×4 transformation
        matrices.  Returns an empty list and logs a warning if the file is
        absent or malformed (GT-free mode).
        """
        poses: List[np.ndarray] = []
        try:
            with open(self._poses_file, "r") as fh:
                for lineno, line in enumerate(fh, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        values = np.array([float(x) for x in line.split()]).reshape(3, 4)
                    except ValueError as exc:
                        logger.warning(
                            "[KittiProvider] Skipping malformed pose at line %d: %s",
                            lineno, exc,
                        )
                        continue
                    pose = np.eye(4)
                    pose[:3, :] = values
                    poses.append(pose)
        except FileNotFoundError:
            logger.warning(
                "[KittiProvider] Poses file not found: '%s'. "
                "Running without ground truth.", self._poses_file,
            )
        except Exception as exc:               # noqa: BLE001
            logger.error("[KittiProvider] Unexpected error loading poses: %s", exc)
        return poses


# ---------------------------------------------------------------------------
# Video file implementation
# ---------------------------------------------------------------------------

class VideoProvider(AbstractDatasetProvider):
    """
    Reads frames from an MP4, MOV, or AVI video file via ``cv2.VideoCapture``.

    Ground truth is never available; ``get_ground_truth`` always returns
    ``None``.  Scale recovery in the pipeline therefore defaults to 1.0
    (unscaled relative trajectory).

    Parameters
    ----------
    cfg : VideoConfig
        Typed configuration carrying the video path, intrinsics, and optional
        resize width.

    Attributes
    ----------
    skipped_frames : int
        Running count of frames that could not be decoded.
    frame_index : int
        Index of the next frame to be read (0-based).
    """

    def __init__(self, cfg: VideoConfig) -> None:
        self._cfg = cfg
        self.frame_index: int = 0
        self.skipped_frames: int = 0

        if not os.path.isfile(cfg.path):
            raise FileNotFoundError(f"Video file not found: '{cfg.path}'")

        self._cap = cv2.VideoCapture(cfg.path)
        if not self._cap.isOpened():
            raise OSError(f"OpenCV could not open video file: '{cfg.path}'")

        self._total_frames: int = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._fps: float = self._cap.get(cv2.CAP_PROP_FPS)
        src_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if cfg.resize_width is not None and cfg.resize_width > 0:
            scale = cfg.resize_width / src_w
            self._resize_dims: Optional[tuple] = (cfg.resize_width, int(src_h * scale))
        else:
            self._resize_dims = None

        self._K: np.ndarray = self._load_intrinsics(src_w, src_h)

        resize_info = (
            f" -> resize to {self._resize_dims[0]}x{self._resize_dims[1]}"
            if self._resize_dims else ""
        )
        logger.info(
            "[VideoProvider] Opened '%s' | %d frames | %.2f fps | %dx%d%s",
            cfg.path, self._total_frames, self._fps, src_w, src_h, resize_info,
        )

    # ------------------------------------------------------------------
    # AbstractDatasetProvider interface
    # ------------------------------------------------------------------

    def get_next_frame(self) -> Optional[np.ndarray]:
        """
        Return the next decoded greyscale frame.

        Handles individual decode failures by incrementing ``skipped_frames``
        and continuing to the next frame.  Returns ``None`` when exhausted.
        """
        while self._cap.isOpened() and self.has_more_frames():
            ret, bgr = self._cap.read()
            self.frame_index += 1

            if not ret or bgr is None:
                self.skipped_frames += 1
                logger.warning(
                    "[VideoProvider] Failed to decode frame %d (total skipped: %d).",
                    self.frame_index - 1, self.skipped_frames,
                )
                continue

            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            if self._resize_dims is not None:
                gray = cv2.resize(gray, self._resize_dims, interpolation=cv2.INTER_AREA)
            return gray

        return None

    def get_camera_intrinsics(self) -> np.ndarray:
        """Return the 3×3 camera intrinsic matrix K."""
        return self._K

    def get_ground_truth(self) -> Optional[np.ndarray]:
        """Always returns ``None`` — no ground truth for video input."""
        return None

    def has_more_frames(self) -> bool:
        """``True`` while the capture position has not reached the end."""
        if self._total_frames > 0:
            return self.frame_index < self._total_frames
        return self._cap.isOpened()

    @property
    def frame_count(self) -> int:
        """Total frames reported by the container (may be approximate)."""
        return self._total_frames

    def __del__(self) -> None:
        if hasattr(self, "_cap") and self._cap.isOpened():
            self._cap.release()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_intrinsics(self, src_w: int, src_h: int) -> np.ndarray:
        """
        Build the 3×3 K matrix.

        Priority: ① calibration_file YAML (node ``K``), ② manual fx/fy/cx/cy,
        ③ identity matrix with error log.  If ``resize_width`` is set, the
        matrix is rescaled to match the output resolution.
        """
        cfg = self._cfg
        K: Optional[np.ndarray] = None

        if cfg.calibration_file:
            try:
                fs = cv2.FileStorage(cfg.calibration_file, cv2.FileStorage_READ)
                mat = fs.getNode("K").mat()
                fs.release()
                if mat is not None and mat.shape == (3, 3):
                    K = mat.astype(np.float64)
                    logger.info(
                        "[VideoProvider] Intrinsics loaded from '%s' — "
                        "focal=(%.2f, %.2f) pp=(%.1f, %.1f)",
                        cfg.calibration_file, K[0, 0], K[1, 1], K[0, 2], K[1, 2],
                    )
                else:
                    logger.error(
                        "[VideoProvider] '%s' did not contain a valid 'K' node — "
                        "falling back to manual intrinsics.", cfg.calibration_file,
                    )
            except Exception as exc:           # noqa: BLE001
                logger.error(
                    "[VideoProvider] Failed to read calibration file '%s': %s — "
                    "falling back to manual intrinsics.", cfg.calibration_file, exc,
                )

        if K is None and cfg.fx > 0.0 and cfg.fy > 0.0:
            K = np.array(
                [[cfg.fx, 0.0, cfg.cx],
                 [0.0,  cfg.fy, cfg.cy],
                 [0.0,  0.0,   1.0]],
                dtype=np.float64,
            )
            logger.info(
                "[VideoProvider] Intrinsics from config — "
                "focal=(%.2f, %.2f) pp=(%.1f, %.1f)",
                cfg.fx, cfg.fy, cfg.cx, cfg.cy,
            )

        if K is None:
            logger.error(
                "[VideoProvider] No valid intrinsics — using identity matrix. "
                "Results will be incorrect."
            )
            K = np.eye(3, dtype=np.float64)

        if self._resize_dims is not None:
            scale_x = self._resize_dims[0] / src_w
            scale_y = self._resize_dims[1] / src_h
            K = K.copy()
            K[0, 0] *= scale_x
            K[0, 2] *= scale_x
            K[1, 1] *= scale_y
            K[1, 2] *= scale_y

        return K
