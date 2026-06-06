"""
main.py
=======
Entry point for the Monocular Visual Odometry system.

Architecture
------------
Producer–Consumer over a bounded ``queue.Queue``:

* **Producer** (worker thread ``vo_producer``)
    Reads frames from ``KittiProvider``, runs ``VisualOdometryPipeline``,
    and pushes lightweight UI-snapshot dicts into the shared queue.

* **Consumer** (main thread ``ui_consumer``)
    Pops snapshots and renders two OpenCV windows:
    the tracked frame and the accumulating trajectory canvas.
    Must run on the main thread — macOS Cocoa and many OpenCV GUI
    back-ends are not thread-safe.

After both threads finish, ``main()`` calls ``ResultsExporter.export_all``
to persist trajectories and a run summary to ``results/``.

Usage
-----
    python main.py               # uses config.yaml in the working directory
    python main.py my_cfg.yaml   # or an explicit config path
"""

import logging
import os
import queue
import sys
import threading
import time
from typing import Optional

import cv2
import numpy as np

from config_loader import AppConfig, load_config
from dataset_provider import AbstractDatasetProvider, KittiProvider, VideoProvider
from evaluation import MetricsEvaluator
from exporter import ResultsExporter
from pipeline import VisualOdometryPipeline
from state import TrackingState

# ---------------------------------------------------------------------------
# Logging — configure once at the top of the entry-point module
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-8s]  %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Producer thread
# ---------------------------------------------------------------------------

def vo_producer(
    provider: AbstractDatasetProvider,
    pipeline: VisualOdometryPipeline,
    state: TrackingState,
    output_queue: "queue.Queue[Optional[dict]]",
    cfg: AppConfig,
) -> None:
    """
    Worker thread: drives the VO pipeline and feeds the UI queue.

    The function owns the ``provider`` / ``pipeline`` call sequence.
    ``state`` is passed by reference; the main thread reads it after
    ``Thread.join()`` provides the happens-before guarantee.

    A ``None`` sentinel is placed on the queue when the sequence ends,
    signalling ``ui_consumer`` to stop.

    Parameters
    ----------
    provider     : fully-initialised dataset provider.
    pipeline     : fully-initialised VO pipeline.
    state        : shared tracking state (written here, read in main).
    output_queue : bounded queue for UI snapshots.
    cfg          : runtime configuration.
    """
    logger.info("[Producer] Starting VO processing.")

    while provider.has_more_frames():
        frame = provider.get_next_frame()

        # get_next_frame returns None only when the sequence is exhausted
        # after skipping all remaining corrupted frames.
        if frame is None:
            break

        gt_pose = provider.get_ground_truth()
        pipeline.process_frame(frame, state, gt_pose)

        snapshot: dict = {
            "frame": frame.copy(),
            "trajectory": list(state.trajectory),
            "gt_trajectory": list(state.gt_trajectory),
            "keypoints": (
                state.curr_keypoints.copy()
                if state.curr_keypoints is not None
                else None
            ),
        }
        try:
            output_queue.put(snapshot, timeout=5.0)
        except queue.Full:
            logger.warning("[Producer] UI queue full — dropping snapshot for this frame.")

        time.sleep(cfg.output.processing_sleep_sec)

    logger.info(
        "[Producer] Finished.  Sequence frames: %d | Corrupted skipped: %d",
        provider.frame_count,
        provider.skipped_frames,
    )
    output_queue.put(None)   # sentinel → consumer exits its loop


# ---------------------------------------------------------------------------
# Consumer / UI — main thread only
# ---------------------------------------------------------------------------

def ui_consumer(input_queue: "queue.Queue[Optional[dict]]") -> None:
    """
    Main-thread consumer: visualises the running VO system via OpenCV windows.

    * Green dots  — tracked feature points in the current frame.
    * Green trace — estimated camera trajectory (bird's-eye, X–Z plane).
    * Red trace   — ground-truth trajectory.

    Press **q** to quit early; the producer thread is daemonised and will
    stop automatically.

    Parameters
    ----------
    input_queue : shared queue populated by ``vo_producer``.
    """
    logger.info("[Consumer] Starting UI.")
    cv2.namedWindow("VO — Frame", cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow("VO — Trajectory", cv2.WINDOW_AUTOSIZE)

    traj_canvas = np.zeros((600, 600, 3), dtype=np.uint8)
    traj: list = []
    gt_traj: list = []

    while True:
        data = input_queue.get()
        if data is None:
            break

        frame   = data["frame"]
        traj    = data["trajectory"]
        gt_traj = data["gt_trajectory"]
        kps     = data["keypoints"]

        # ── Frame view ────────────────────────────────────────────────
        viz_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if kps is not None:
            for pt in kps:
                cv2.circle(viz_frame, (int(pt[0]), int(pt[1])), 2, (0, 255, 0), -1)

        # ── Trajectory view (X–Z bird's-eye) ─────────────────────────
        if traj:
            ex = int(traj[-1][0]) + 300
            ez = int(traj[-1][2]) + 100
            # Clamp to canvas boundaries before drawing
            if 0 <= ex < 600 and 0 <= ez < 600:
                cv2.circle(traj_canvas, (ex, ez), 1, (0, 255, 0), 1)

        if gt_traj:
            gx = int(gt_traj[-1][0]) + 300
            gz = int(gt_traj[-1][2]) + 100
            if 0 <= gx < 600 and 0 <= gz < 600:
                cv2.circle(traj_canvas, (gx, gz), 1, (0, 0, 255), 1)

        cv2.imshow("VO — Frame", viz_frame)
        cv2.imshow("VO — Trajectory", traj_canvas)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            logger.info("[Consumer] Early exit requested by user.")
            break

    cv2.destroyAllWindows()

    # Quick ATE print from visualization data (authoritative ATE computed in main)
    if traj and gt_traj:
        ate = MetricsEvaluator.compute_ate(traj, gt_traj)
        if ate >= 0:
            logger.info("[Consumer] Inline ATE (visualised poses): %.4f m", ate)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(config_path: str = "config.yaml") -> None:
    """
    Initialise all components, run the Producer–Consumer pipeline,
    and export results on completion.

    Parameters
    ----------
    config_path : str
        Path to the YAML configuration file.
    """
    cfg = load_config(config_path)

    try:
        if cfg.video.enabled:
            provider: AbstractDatasetProvider = VideoProvider(cfg.video)
            sequence_id = os.path.splitext(os.path.basename(cfg.video.path))[0]
        else:
            provider = KittiProvider(cfg.dataset)
            sequence_id = cfg.dataset.sequence

        K        = provider.get_camera_intrinsics()
        pipeline = VisualOdometryPipeline(K, cfg.pipeline, cfg.pose_estimation)

        # State is owned by main() so it is accessible after the producer
        # thread finishes — Thread.join() supplies the happens-before barrier.
        state = TrackingState()

        data_queue: "queue.Queue[Optional[dict]]" = queue.Queue(
            maxsize=cfg.output.queue_maxsize
        )

        t_producer = threading.Thread(
            target=vo_producer,
            args=(provider, pipeline, state, data_queue, cfg),
            name="vo_producer",
            daemon=True,   # killed automatically if main exits early (q key)
        )
        t_producer.start()

        # ui_consumer blocks until sentinel or 'q'; must run on the main thread
        ui_consumer(data_queue)
        t_producer.join()

        # ------------------------------------------------------------------
        # Evaluation
        # ------------------------------------------------------------------
        ate = MetricsEvaluator.compute_ate(state.trajectory, state.gt_trajectory)
        logger.info(
            "[Evaluation] Final ATE: %s",
            f"{ate:.4f} m" if ate >= 0 else "N/A (trajectories not aligned)",
        )

        # ------------------------------------------------------------------
        # Export
        # ------------------------------------------------------------------
        exporter = ResultsExporter(cfg.output.results_dir, sequence_id)
        has_gt = bool(state.gt_pose_matrices)
        exporter.export_all(
            pose_matrices=state.pose_matrices,
            gt_pose_matrices=state.gt_pose_matrices if has_gt else None,
            total_frames=provider.frame_count,
            corrupted_frames=provider.skipped_frames,
            ate=ate,
            frontend_name=pipeline.frontend_name,
            mean_frame_ms=state.mean_frame_ms,
            mean_inlier_ratio=state.mean_inlier_ratio,
        )

    except FileNotFoundError as exc:
        logger.error("Required file not found: %s", exc)
        sys.exit(1)
    except Exception as exc:              # noqa: BLE001
        logger.exception("Unexpected fatal error: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    config_file = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    main(config_file)
