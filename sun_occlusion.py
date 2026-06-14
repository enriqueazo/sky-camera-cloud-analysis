"""
sun_occlusion.py
Solar-position-aware cloud occlusion index.

The occlusion index weights cloud pixels by their proximity to the sun in the
image, giving a physically meaningful measure of how much direct irradiance is
blocked.

Solar position input
--------------------
An optional CSV can be supplied with columns:
    timestamp  – parseable by pandas (e.g. "2025-04-03 10:08:00")
    azimuth    – solar azimuth in degrees (0 = N, 90 = E, 180 = S, 270 = W)
    zenith     – solar zenith angle in degrees (0 = overhead, 90 = horizon)

If the CSV is not provided, or if the sun is below the horizon (zenith >= 90°)
or beyond the fisheye field-of-view cutoff, a uniform weight map is used and
the occlusion index equals the plain cloud fraction.

Fisheye projection placeholder
--------------------------------
We use an equidistant (equal-angle) fisheye projection:
    r_px = (zenith_deg / zenith_max_deg) * (image_dim / 2)

where the image centre maps to zenith = 0° and the circle edge to zenith_max.
Azimuth is measured clockwise from the top of the image (North = up).

This is a placeholder – replace with a calibrated pixel-to-sky LUT once
camera intrinsics and orientation are known.
"""

import sys
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd


def load_solar_positions(
    csv_path: str,
    ts_col: str = "timestamp",
    az_col: str = "azimuth",
    zen_col: str = "zenith",
) -> Optional[pd.DataFrame]:
    """
    Load a solar-position CSV into a DataFrame indexed by timestamp.

    Returns None on failure (with a warning to stderr).
    """
    try:
        df = pd.read_csv(csv_path, parse_dates=[ts_col])
        df = df[[ts_col, az_col, zen_col]].copy()
        df.columns = ["timestamp", "azimuth", "zenith"]
        df = df.sort_values("timestamp").set_index("timestamp")
        return df
    except Exception as exc:
        print(f"[WARN] Could not load solar positions from '{csv_path}': {exc}", file=sys.stderr)
        return None


def get_sun_pixel(
    timestamp: datetime,
    solar_df: pd.DataFrame,
    img_dim: int,
    zenith_max_deg: float = 80.0,
    tolerance_seconds: float = 60.0,
) -> Optional[tuple[int, int]]:
    """
    Lookup (or interpolate) the solar position at *timestamp* and return the
    corresponding pixel coordinate (px, py) in the resized image.

    Returns None if:
        - no matching entry within *tolerance_seconds*
        - zenith >= zenith_max_deg (sun below operational FoV)
        - zenith >= 90° (sun below horizon)

    NOTE: This uses an equidistant fisheye placeholder – see module docstring.
    """
    # Find closest timestamp
    idx = solar_df.index.get_indexer([timestamp], method="nearest")[0]
    if idx < 0:
        return None

    closest_ts = solar_df.index[idx]
    delta = abs((closest_ts - timestamp).total_seconds())
    if delta > tolerance_seconds:
        return None

    azimuth = float(solar_df.iloc[idx]["azimuth"])
    zenith = float(solar_df.iloc[idx]["zenith"])

    if zenith >= min(zenith_max_deg, 90.0):
        return None

    # Equidistant fisheye: zenith maps to radius in [0, dim/2]
    centre = img_dim / 2.0
    r_px = (zenith / zenith_max_deg) * centre

    # Azimuth: 0 = North (top of image, y decreases), clockwise
    az_rad = np.deg2rad(azimuth)
    px = int(round(centre + r_px * np.sin(az_rad)))
    py = int(round(centre - r_px * np.cos(az_rad)))

    # Clamp to image bounds
    px = max(0, min(img_dim - 1, px))
    py = max(0, min(img_dim - 1, py))

    return px, py


def build_sun_weight_map(
    sun_px: Optional[tuple[int, int]],
    img_dim: int,
    sigma: float = 30.0,
) -> np.ndarray:
    """
    Build a 2-D Gaussian weight map centred on *sun_px* (pixel coordinates).

    Parameters
    ----------
    sun_px  : (col, row) pixel position of the sun, or None.
    img_dim : side length of the square image.
    sigma   : Gaussian standard deviation in pixels.

    Returns
    -------
    np.ndarray  float32 (img_dim x img_dim), values in [0, 1].
    If *sun_px* is None, returns a uniform map of ones (fallback: unweighted).
    """
    if sun_px is None:
        return np.ones((img_dim, img_dim), dtype=np.float32)

    cx, cy = sun_px  # note: cx = column, cy = row
    y, x = np.ogrid[:img_dim, :img_dim]
    d2 = (x - cx) ** 2 + (y - cy) ** 2
    weight = np.exp(-d2 / (2.0 * sigma ** 2)).astype(np.float32)
    # Normalise to [0, 1]
    w_max = weight.max()
    if w_max > 0:
        weight /= w_max
    return weight


def compute_occlusion_index(
    cloud_mask: np.ndarray,
    weight_map: np.ndarray,
    sky_mask: Optional[np.ndarray] = None,
) -> float:
    """
    Compute a sun-weighted cloud occlusion index.

    Index = sum(weight[cloud_pixels]) / sum(weight[sky_pixels])

    Values close to 1 indicate the region around the sun is heavily covered;
    values close to 0 indicate a clear sun disk.

    Parameters
    ----------
    cloud_mask  : uint8 binary mask (255 = cloud).
    weight_map  : float32 weight array (same shape as cloud_mask).
    sky_mask    : optional boolean mask for valid sky pixels; if None the full
                  image area is used.

    Returns
    -------
    float in [0, 1].  Returns 0.0 if total weight is zero.
    """
    cloud_bool = cloud_mask > 0

    if sky_mask is not None:
        denom_weights = weight_map[sky_mask]
        numer_weights = weight_map[cloud_bool & sky_mask]
    else:
        denom_weights = weight_map
        numer_weights = weight_map[cloud_bool]

    total_weight = float(denom_weights.sum())
    if total_weight < 1e-9:
        return 0.0

    cloud_weight = float(numer_weights.sum())
    return min(1.0, cloud_weight / total_weight)
