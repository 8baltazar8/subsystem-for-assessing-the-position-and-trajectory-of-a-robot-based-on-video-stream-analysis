"""
calibrate_camera.py
===================
Standalone chessboard camera calibration utility.

Collects corner detections from a calibration video (or a set of images),
runs ``cv2.calibrateCamera``, and writes an OpenCV YAML file containing:

  * ``K``                   — 3×3 intrinsic matrix
  * ``dist_coeffs``         — 1×5 distortion coefficients
  * ``rms_reprojection_error``
  * ``image_size_wh``       — [width, height] used during calibration

The YAML node ``K`` is directly readable by ``VideoProvider._load_intrinsics``
via ``cv2.FileStorage``.

Usage
-----
    # From a calibration video (frames sampled every second by default):
    python calibrate_camera.py --video phone_calib.mp4 \\
        --rows 6 --cols 9 --square 0.025 --out camera_intrinsics.yaml

    # From a folder of pre-extracted images:
    python calibrate_camera.py --images "calib_frames/*.jpg" \\
        --rows 6 --cols 9 --square 0.025 --out camera_intrinsics.yaml

    # Show detected corners while collecting:
    python calibrate_camera.py --video phone_calib.mp4 --preview

Arguments
---------
--video        Path to a video file; frames sampled every --sample_sec seconds.
--images       Glob pattern for image files (alternative to --video).
--rows         Inner corners along chessboard rows (default: 6).
--cols         Inner corners along chessboard columns (default: 9).
--square       Physical size of one square in metres (default: 0.025).
--sample_sec   Seconds between sampled frames when using --video (default: 1.0).
--min_frames   Minimum detections required before calibrating (default: 10).
--out          Output YAML path (default: camera_intrinsics.yaml).
--preview      Show detected corners in an OpenCV window.
"""

import argparse
import glob
import logging
import os
import sys

import cv2
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-8s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


def _build_object_points(rows: int, cols: int, square_m: float) -> np.ndarray:
    """Build the 3-D coordinates of one chessboard's inner corners."""
    obj = np.zeros((rows * cols, 3), dtype=np.float32)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj *= square_m
    return obj


def _collect_from_video(
    video_path: str,
    pattern_size: tuple,
    object_points_template: np.ndarray,
    sample_sec: float,
    preview: bool,
) -> tuple:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error("Cannot open video file: '%s'", video_path)
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_interval = max(1, int(fps * sample_sec))

    obj_pts = []
    img_pts = []
    img_size = None
    frame_idx = 0
    detected = 0

    logger.info(
        "Sampling video every %d frames (%.1f s) from '%s'.",
        frame_interval, sample_sec, video_path,
    )

    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval != 0:
            frame_idx += 1
            continue
        frame_idx += 1

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        img_size = (gray.shape[1], gray.shape[0])

        found, corners = cv2.findChessboardCorners(
            gray, pattern_size,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if found:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_pts.append(object_points_template)
            img_pts.append(corners_refined)
            detected += 1
            logger.info("  Frame %5d — detected (%d total)", frame_idx - 1, detected)

            if preview:
                vis = bgr.copy()
                cv2.drawChessboardCorners(vis, pattern_size, corners_refined, found)
                cv2.imshow("Calibration — corners", vis)
                if cv2.waitKey(100) & 0xFF == ord("q"):
                    break
        else:
            logger.debug("  Frame %5d — not detected", frame_idx - 1)

    cap.release()
    if preview:
        cv2.destroyAllWindows()

    return obj_pts, img_pts, img_size


def _collect_from_images(
    pattern: str,
    pattern_size: tuple,
    object_points_template: np.ndarray,
    preview: bool,
) -> tuple:
    paths = sorted(glob.glob(pattern))
    if not paths:
        logger.error("No files matched pattern: '%s'", pattern)
        sys.exit(1)

    obj_pts = []
    img_pts = []
    img_size = None
    detected = 0

    logger.info("Processing %d images from pattern '%s'.", len(paths), pattern)

    for path in paths:
        bgr = cv2.imread(path)
        if bgr is None:
            logger.warning("Cannot read '%s' — skipping.", path)
            continue

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        img_size = (gray.shape[1], gray.shape[0])

        found, corners = cv2.findChessboardCorners(
            gray, pattern_size,
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if found:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_pts.append(object_points_template)
            img_pts.append(corners_refined)
            detected += 1
            logger.info("  %s — detected (%d total)", os.path.basename(path), detected)

            if preview:
                vis = bgr.copy()
                cv2.drawChessboardCorners(vis, pattern_size, corners_refined, found)
                cv2.imshow("Calibration — corners", vis)
                if cv2.waitKey(500) & 0xFF == ord("q"):
                    break
        else:
            logger.debug("  %s — not detected", os.path.basename(path))

    if preview:
        cv2.destroyAllWindows()

    return obj_pts, img_pts, img_size


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chessboard camera calibration — writes OpenCV YAML with node 'K'.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", metavar="PATH", help="Calibration video file.")
    source.add_argument("--images", metavar="GLOB", help="Glob pattern for image files.")

    parser.add_argument("--rows", type=int, default=6,
                        help="Inner corner count along rows (default: 6).")
    parser.add_argument("--cols", type=int, default=9,
                        help="Inner corner count along cols (default: 9).")
    parser.add_argument("--square", type=float, default=0.025,
                        help="Square size in metres (default: 0.025).")
    parser.add_argument("--sample_sec", type=float, default=1.0,
                        help="Seconds between sampled frames for --video (default: 1.0).")
    parser.add_argument("--min_frames", type=int, default=10,
                        help="Minimum detections required (default: 10).")
    parser.add_argument("--out", default="camera_intrinsics.yaml",
                        help="Output YAML path (default: camera_intrinsics.yaml).")
    parser.add_argument("--preview", action="store_true",
                        help="Show detected corners in OpenCV window.")

    args = parser.parse_args()

    pattern_size = (args.cols, args.rows)
    obj_template = _build_object_points(args.rows, args.cols, args.square)

    if args.video:
        obj_pts, img_pts, img_size = _collect_from_video(
            args.video, pattern_size, obj_template, args.sample_sec, args.preview
        )
    else:
        obj_pts, img_pts, img_size = _collect_from_images(
            args.images, pattern_size, obj_template, args.preview
        )

    logger.info("Total frames with detections: %d", len(obj_pts))

    if len(obj_pts) < args.min_frames:
        logger.error(
            "Only %d detections — need at least %d. "
            "Record more calibration data or adjust --rows/--cols.",
            len(obj_pts), args.min_frames,
        )
        sys.exit(1)

    logger.info("Running cv2.calibrateCamera on %d frames ...", len(obj_pts))
    rms, camera_matrix, dist_coeffs, _rvecs, _tvecs = cv2.calibrateCamera(
        obj_pts, img_pts, img_size, None, None
    )

    logger.info(
        "Calibration complete — RMS reprojection error: %.4f px", rms
    )
    logger.info(
        "K =\n  fx=%.2f  fy=%.2f\n  cx=%.2f  cy=%.2f",
        camera_matrix[0, 0], camera_matrix[1, 1],
        camera_matrix[0, 2], camera_matrix[1, 2],
    )
    logger.info("dist_coeffs = %s", dist_coeffs.ravel().tolist())

    if rms > 1.0:
        logger.warning(
            "RMS error %.4f px is above 1.0 px — consider recollecting calibration data "
            "with a flatter board and more varied angles.", rms
        )

    fs = cv2.FileStorage(args.out, cv2.FileStorage_WRITE)
    fs.write("K", camera_matrix)
    fs.write("dist_coeffs", dist_coeffs)
    fs.write("rms_reprojection_error", float(rms))
    fs.write("image_size_wh", np.array([img_size[0], img_size[1]], dtype=np.int32))
    fs.release()

    logger.info("Intrinsics saved to: %s", os.path.abspath(args.out))
    logger.info(
        "Set in config.yaml:  video.calibration_file: \"%s\"", os.path.abspath(args.out)
    )


if __name__ == "__main__":
    main()
