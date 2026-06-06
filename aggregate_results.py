"""
aggregate_results.py
====================
Reads all ``summary.json`` files under ``results/`` and produces a
consolidated CSV table at ``results/results_table.csv``.

The table is also printed to stdout in a fixed-width format.

Usage
-----
    python aggregate_results.py
"""

import csv
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-8s]  %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    stream=sys.stdout,
)
logger = logging.getLogger("aggregate_results")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RESULTS_DIR = Path("results")
OUTPUT_CSV  = RESULTS_DIR / "results_table.csv"

CSV_COLUMNS = ["frontend", "sequence", "ate_rmse", "mean_frame_ms", "mean_inlier_ratio"]


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def _safe_get(d: dict, key: str, default: Any = None) -> Any:
    return d.get(key, default)


def _parse_summary(path: Path) -> Optional[Dict[str, Any]]:
    """
    Parse a single ``summary.json`` file.

    Returns ``None`` if the file is missing or malformed so the caller
    can skip it without crashing the batch.
    """
    try:
        with open(path, "r") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read %s: %s", path, exc)
        return None

    return {
        "frontend":         _safe_get(data, "frontend_name"),
        "sequence":         _safe_get(data, "sequence_id"),
        "ate_rmse":         _safe_get(data, "final_ate_meters"),
        "mean_frame_ms":    _safe_get(data, "mean_frame_ms"),
        "mean_inlier_ratio": _safe_get(data, "mean_inlier_ratio"),
    }


def collect_rows(results_dir: Path) -> List[Dict[str, Any]]:
    """Recursively find all ``summary.json`` files and parse them."""
    summaries = sorted(results_dir.rglob("summary.json"))
    if not summaries:
        logger.warning("No summary.json files found under '%s'.", results_dir)
        return []

    rows = []
    for path in summaries:
        # Skip the top-level results_table itself if it were ever named summary.json
        row = _parse_summary(path)
        if row is not None:
            rows.append(row)

    logger.info("Parsed %d summary files.", len(rows))
    return rows


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def write_csv(rows: List[Dict[str, Any]], output: Path) -> None:
    with open(output, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    logger.info("CSV written to: %s", output)


def _fmt(value: Any, width: int, decimals: int = 4) -> str:
    if value is None:
        return "N/A".ljust(width)
    if isinstance(value, float):
        return f"{value:.{decimals}f}".rjust(width)
    return str(value).ljust(width)


def print_table(rows: List[Dict[str, Any]]) -> None:
    if not rows:
        print("(no data)")
        return

    header = (
        f"{'frontend':<14} {'sequence':<10} {'ate_rmse':>12} "
        f"{'mean_frame_ms':>14} {'mean_inlier_ratio':>18}"
    )
    sep = "-" * len(header)

    print()
    print(header)
    print(sep)
    for r in rows:
        frontend   = (r["frontend"]  or "N/A")[:13]
        sequence   = (r["sequence"]  or "N/A")[:9]
        ate        = _fmt(r["ate_rmse"],          12, 4)
        frame_ms   = _fmt(r["mean_frame_ms"],     14, 2)
        inlier     = _fmt(r["mean_inlier_ratio"], 18, 4)
        print(f"{frontend:<14} {sequence:<10} {ate} {frame_ms} {inlier}")
    print(sep)
    print(f"  {len(rows)} rows total")
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not RESULTS_DIR.exists():
        logger.error("Results directory '%s' does not exist.", RESULTS_DIR)
        sys.exit(1)

    rows = collect_rows(RESULTS_DIR)
    if not rows:
        sys.exit(0)

    write_csv(rows, OUTPUT_CSV)
    print_table(rows)


if __name__ == "__main__":
    main()
