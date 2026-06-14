"""
export.py
Row building and CSV writing for the cloud feature pipeline.
"""

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


# Ordered column names for the output CSV
COLUMNS: list[str] = [
    "timestamp",
    "cloud_fraction",
    "occlusion_index",
    "flow_vx",
    "flow_vy",
    "flow_speed",
    "flow_direction",
    "confidence",
]


def build_row(
    timestamp: datetime,
    cloud_fraction: float,
    occlusion_index: float,
    flow_vx: float,
    flow_vy: float,
    flow_speed: float,
    flow_direction: float,
    confidence: float,
    ts_format: str = "%Y-%m-%d %H:%M:%S",
) -> dict[str, Any]:
    """
    Build a single result row as a dictionary.

    Parameters
    ----------
    timestamp       : datetime of the *current* frame in the pair.
    cloud_fraction  : fraction of sky pixels classified as cloud [0, 1].
    occlusion_index : sun-weighted cloud occlusion index [0, 1].
    flow_vx         : mean cloud x-displacement (pixels per frame).
    flow_vy         : mean cloud y-displacement (pixels per frame).
    flow_speed      : Euclidean magnitude of mean cloud motion.
    flow_direction  : meteorological bearing of motion (degrees, 0 = N, CW).
    confidence      : flow confidence score [0, 1].
    ts_format       : strftime format for the timestamp string in the CSV.
    """
    return {
        "timestamp": timestamp.strftime(ts_format),
        "cloud_fraction": round(cloud_fraction, 6),
        "occlusion_index": round(occlusion_index, 6),
        "flow_vx": round(flow_vx, 4),
        "flow_vy": round(flow_vy, 4),
        "flow_speed": round(flow_speed, 4),
        "flow_direction": round(flow_direction, 2),
        "confidence": round(confidence, 4),
    }


def write_csv(rows: list[dict[str, Any]], output_path: str | Path) -> None:
    """
    Write a list of row dicts to a CSV file.

    Columns are ordered as COLUMNS; any extra keys in the dicts are appended
    after the standard columns.  An empty list still writes the header row so
    the output file always exists and is valid.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if rows:
        extra_cols = [k for k in rows[0] if k not in COLUMNS]
    else:
        extra_cols = []

    all_cols = COLUMNS + extra_cols
    df = pd.DataFrame(rows, columns=all_cols)
    df.to_csv(output_path, index=False)
    print(f"[INFO] Wrote {len(df)} rows to {output_path}")
