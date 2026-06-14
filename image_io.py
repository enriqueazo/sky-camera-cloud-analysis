"""
image_io.py
Functions for listing images, parsing timestamps, and loading image frames.
"""

import re
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

#  --------------------------
#
#   Quiza deberia reducir los patrones ya que no se usaran todos
#   O por lo menos justificar que es para dejarlo preparado para otros origenes de datos que tengan un formato distinto
#
#  --------------------------

# Common filename timestamp patterns (most specific first)
_TS_PATTERNS: list[tuple[str, str]] = [
    # YYYYMMDD_HHMMSS  or  YYYYMMDD_HHMMSS_xxx
    (r"(\d{4})(\d{2})(\d{2})[_\-](\d{2})(\d{2})(\d{2})", "%Y%m%d_%H%M%S"),
    # YYYY-MM-DD_HH-MM-SS
    (r"(\d{4})-(\d{2})-(\d{2})[_T](\d{2})-(\d{2})-(\d{2})", "%Y-%m-%d_%H-%M-%S"),
    # YYYY-MM-DDTHH:MM:SS  (ISO-like)
    (r"(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})", "%Y-%m-%dT%H:%M:%S"),
    # Unix timestamp (10-digit integer anywhere in name)
    (r"(?<!\d)(\d{10})(?!\d)", None),
]


def list_images(folder: str | Path) -> list[tuple[Path, datetime | None]]:
    """
    Return a sorted list of (path, timestamp_or_None) tuples for all image files
    (PNG, JPG, JPEG) inside *folder*.

    Sorting is by filename (lexicographic) which is stable for zero-padded
    timestamp-derived names.  The timestamp field is None when it cannot be
    parsed; the caller decides how to handle that (fallback to sequence index).
    """
    folder = Path(folder)
    exts = ["*.png", "*.PNG", "*.jpg", "*.JPG", "*.jpeg", "*.JPEG"]
    paths = []
    for ext in exts:
        paths.extend(folder.glob(ext))
    paths = sorted(paths)
    # De-duplicate in case the filesystem is case-insensitive
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            unique.append(p)

    result: list[tuple[Path, datetime | None]] = []
    for p in unique:
        ts = parse_timestamp(p.name)
        result.append((p, ts))
    return result


def parse_timestamp(filename: str) -> datetime | None:
    """
    Try to extract a datetime from *filename* using several common patterns.
    Returns None if no pattern matches.
    """
    for pattern, fmt in _TS_PATTERNS:
        m = re.search(pattern, filename)
        if not m:
            continue
        try:
            if fmt is None:
                # Unix timestamp branch
                return datetime.utcfromtimestamp(int(m.group(1)))
            raw = m.group(0)
            # Normalise separators so strptime matches the fmt exactly
            raw = re.sub(r"[\-T:]", lambda x: fmt[fmt.index(x.group()) if x.group() in fmt else 0], raw)
            return datetime.strptime(raw, fmt)
        except (ValueError, IndexError):
            continue
    return None


def assign_timestamps(
    entries: list[tuple[Path, datetime | None]],
    start_time: str | datetime,
    interval_seconds: float = 5.0,
) -> list[tuple[Path, datetime]]:
    """
    For each entry, use the parsed timestamp if available; otherwise assign a
    synthetic timestamp based on *start_time* + index * *interval_seconds*.

    Returns a list of (path, datetime) guaranteed to have a timestamp for every
    entry, sorted by timestamp.
    """
    if isinstance(start_time, str):
        start_dt = datetime.fromisoformat(start_time)
    else:
        start_dt = start_time

    result: list[tuple[Path, datetime]] = []
    synthetic_idx = 0
    for path, ts in entries:
        if ts is not None:
            result.append((path, ts))
        else:
            result.append((path, start_dt + timedelta(seconds=synthetic_idx * interval_seconds)))
            synthetic_idx += 1

    result.sort(key=lambda x: x[1])
    return result


def load_image(path: Path) -> np.ndarray | None:
    """
    Load an image (PNG, JPG, etc.) as a BGR numpy array (uint8).
    Returns None and prints a warning to stderr if the file cannot be read.
    """
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        print(f"[WARN] Could not read image: {path}", file=sys.stderr)
        return None
    return img


def iter_frame_pairs(
    entries: list[tuple[Path, datetime]],
) -> Iterator[tuple[Path, datetime, Path, datetime]]:
    """
    Yield consecutive (prev_path, prev_ts, curr_path, curr_ts) pairs.
    Skips pairs where either image fails to load.  Images are loaded lazily
    inside main.py so this function only yields the metadata.
    """
    for i in range(len(entries) - 1):
        prev_path, prev_ts = entries[i]
        curr_path, curr_ts = entries[i + 1]
        yield prev_path, prev_ts, curr_path, curr_ts
