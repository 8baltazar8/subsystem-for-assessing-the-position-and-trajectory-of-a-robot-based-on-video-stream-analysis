"""
config_loader.py
================
Loads config.yaml and exposes the application configuration as a hierarchy of
frozen dataclasses.  Frozen dataclasses act as immutable value objects — any
accidental write raises FrozenInstanceError immediately rather than silently
mutating shared configuration.

Usage
-----
    from config_loader import load_config
    cfg = load_config()          # reads config.yaml in the working directory
    cfg = load_config("my.yaml") # or an explicit path
"""

import logging
import yaml
from dataclasses import dataclass
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Typed configuration sub-sections
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DatasetConfig:
    """Paths and identifiers for the KITTI dataset."""
    path: str
    sequence: str


@dataclass(frozen=True)
class PipelineConfig:
    """Frontend (feature detection / tracking) hyperparameters."""
    frontend: str
    min_features: int
    min_matches: int
    max_features: int
    fast_threshold: int
    fast_nonmax_suppression: bool
    lk_win_size: Tuple[int, int]
    lk_max_level: int
    lk_criteria_eps: float
    lk_criteria_count: int
    scale_threshold: float


@dataclass(frozen=True)
class PoseEstimationConfig:
    """Backend (Essential Matrix) RANSAC parameters."""
    ransac_prob: float
    ransac_threshold: float


@dataclass(frozen=True)
class OutputConfig:
    """I/O and runtime-control parameters."""
    results_dir: str
    queue_maxsize: int
    processing_sleep_sec: float


@dataclass(frozen=True)
class VideoConfig:
    """Configuration for phone/camera video input mode."""
    enabled: bool
    path: str
    fx: float
    fy: float
    cx: float
    cy: float
    calibration_file: str        # OpenCV YAML from calibrate_camera.py; overrides fx/fy/cx/cy
    resize_width: Optional[int]  # downscale width for performance; None = no resize


@dataclass(frozen=True)
class AppConfig:
    """Root configuration object — composed of all sub-sections."""
    dataset: DatasetConfig
    pipeline: PipelineConfig
    pose_estimation: PoseEstimationConfig
    output: OutputConfig
    video: VideoConfig


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------

def load_config(path: str = "config.yaml") -> AppConfig:
    """
    Parse *path* (YAML) and return a fully-typed, immutable ``AppConfig``.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If the YAML cannot be parsed or a required key is missing.
    """
    logger.info("Loading configuration from: %s", path)

    try:
        with open(path, "r") as fh:
            data = yaml.safe_load(fh)
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found: '{path}'")
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to parse YAML configuration: {exc}") from exc

    try:
        d  = data["dataset"]
        p  = data["pipeline"]
        pe = data["pose_estimation"]
        o  = data["output"]

        v = data.get("video", {})
        cfg = AppConfig(
            dataset=DatasetConfig(
                path=str(d["path"]),
                sequence=str(d["sequence"]),
            ),
            pipeline=PipelineConfig(
                frontend=str(p["frontend"]),
                min_features=int(p["min_features"]),
                min_matches=int(p["min_matches"]),
                max_features=int(p["max_features"]),
                fast_threshold=int(p["fast_threshold"]),
                fast_nonmax_suppression=bool(p["fast_nonmax_suppression"]),
                lk_win_size=(int(p["lk_win_size"][0]), int(p["lk_win_size"][1])),
                lk_max_level=int(p["lk_max_level"]),
                lk_criteria_eps=float(p["lk_criteria_eps"]),
                lk_criteria_count=int(p["lk_criteria_count"]),
                scale_threshold=float(p["scale_threshold"]),
            ),
            pose_estimation=PoseEstimationConfig(
                ransac_prob=float(pe["ransac_prob"]),
                ransac_threshold=float(pe["ransac_threshold"]),
            ),
            output=OutputConfig(
                results_dir=str(o["results_dir"]),
                queue_maxsize=int(o["queue_maxsize"]),
                processing_sleep_sec=float(o["processing_sleep_sec"]),
            ),
            video=VideoConfig(
                enabled=bool(v.get("enabled", False)),
                path=str(v.get("path", "")),
                fx=float(v.get("fx", 0.0)),
                fy=float(v.get("fy", 0.0)),
                cx=float(v.get("cx", 0.0)),
                cy=float(v.get("cy", 0.0)),
                calibration_file=str(v.get("calibration_file", "")),
                resize_width=int(v["resize_width"]) if v.get("resize_width") is not None else None,
            ),
        )
    except KeyError as exc:
        raise ValueError(f"Missing required configuration key: {exc}") from exc
    except (TypeError, IndexError) as exc:
        raise ValueError(f"Malformed configuration value: {exc}") from exc

    logger.info(
        "Configuration loaded — dataset: '%s/%s', results: '%s'",
        cfg.dataset.path, cfg.dataset.sequence, cfg.output.results_dir,
    )
    return cfg
