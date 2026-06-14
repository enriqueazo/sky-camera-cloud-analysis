"""
optical_flow.py
Cloud motion estimation using Farneback dense optical flow with a phase-
correlation cross-check for confidence scoring.
"""

import math

import cv2
import numpy as np


# ──────────────────────────────────────────────
# Farneback dense optical flow
# ──────────────────────────────────────────────

def compute_farneback_flow(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    pyr_scale: float = 0.5,
    levels: int = 3,
    winsize: int = 15,
    iterations: int = 3,
    poly_n: int = 5,
    poly_sigma: float = 1.2,
    flags: int = 0,
) -> np.ndarray:
    """
    Compute dense optical flow using Gunnar Farneback's algorithm.

    Parameters
    ----------
    prev_gray, curr_gray : np.ndarray
        Grayscale uint8 images (same size).

    Returns
    -------
    np.ndarray  shape (H, W, 2), float32.  flow[y, x] = (dx, dy) in pixels.
    """
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale,
        levels,
        winsize,
        iterations,
        poly_n,
        poly_sigma,
        flags,
    )
    return flow  # (H, W, 2)


# ──────────────────────────────────────────────
# Phase correlation (whole-image global translation)
# ──────────────────────────────────────────────

def compute_phase_correlation(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
) -> tuple[float, float]:
    """
    Estimate a global (dx, dy) shift between two grayscale frames using
    OpenCV phase correlation.  Returns (vx, vy) in pixels.

    Phase correlation can fail or return large erroneous values when the
    scene has low texture; the result is used only as a confidence cross-check.
    """
    prev_f = prev_gray.astype(np.float32)
    curr_f = curr_gray.astype(np.float32)

    # Hanning window reduces edge artefacts
    rows, cols = prev_f.shape
    win = cv2.createHanningWindow((cols, rows), cv2.CV_32F)
    prev_f *= win
    curr_f *= win

    shift, _response = cv2.phaseCorrelate(prev_f, curr_f)
    vx, vy = float(shift[0]), float(shift[1])
    return vx, vy


# ──────────────────────────────────────────────
# Cloud-pixel motion statistics
# ──────────────────────────────────────────────

def compute_cloud_motion(
    flow: np.ndarray,
    cloud_mask: np.ndarray,
) -> tuple[float, float, float, float]:
    """
    Compute mean cloud motion from a dense flow field weighted to cloud pixels.

    Parameters
    ----------
    flow : np.ndarray
        Dense flow (H, W, 2) from compute_farneback_flow.
    cloud_mask : np.ndarray
        Binary cloud mask (uint8, 255 = cloud).

    Returns
    -------
    (vx, vy, speed, direction)
        vx, vy   – mean x and y displacement (pixels per frame)
        speed    – Euclidean magnitude (pixels per frame)
        direction – meteorological convention: angle (degrees, 0=N, CW) of the
                   direction the clouds are moving *toward*.
                   Returns 0.0 when speed is negligible.

    All values are 0.0 if no cloud pixels are found.
    """
    cloud_bool = cloud_mask > 0
    n_cloud = int(np.count_nonzero(cloud_bool))

    if n_cloud == 0:
        return 0.0, 0.0, 0.0, 0.0

    vx = float(np.mean(flow[:, :, 0][cloud_bool]))
    vy = float(np.mean(flow[:, :, 1][cloud_bool]))
    speed = math.hypot(vx, vy)

    if speed < 1e-4:
        direction = 0.0
    else:
        # Image convention: +x = right, +y = down.
        # Convert to meteorological bearing: 0° = North (up = –y in image),
        # increasing clockwise.
        angle_rad = math.atan2(vx, -vy)           # atan2(east, north)
        direction = math.degrees(angle_rad) % 360.0

    return vx, vy, speed, direction


# ──────────────────────────────────────────────
# Confidence scoring
# ──────────────────────────────────────────────

def compute_flow_confidence(
    farneback_vec: tuple[float, float],
    phase_vec: tuple[float, float],
    angle_thresh_deg: float = 30.0,
) -> float:
    """
    Return a confidence score in [0, 1] based on angular agreement between
    the Farneback cloud-mean motion and the phase-correlation estimate.

    Score is 1.0 when vectors agree perfectly and decreases linearly to 0.0
    when they disagree by *angle_thresh_deg* or more (or point opposite ways).

    Also penalises pairs where either vector has near-zero magnitude (motion
    indistinguishable from noise).

    Parameters
    ----------
    farneback_vec : (vx, vy)  – from compute_cloud_motion
    phase_vec     : (vx, vy)  – from compute_phase_correlation
    angle_thresh_deg : float  – full disagreement beyond this angle
    """
    fx, fy = farneback_vec
    px, py = phase_vec

    mag_f = math.hypot(fx, fy)
    mag_p = math.hypot(px, py)

    # If either estimate is effectively zero, we cannot assess agreement
    if mag_f < 0.1 or mag_p < 0.1:
        return 0.5  # neutral confidence

    # Cosine of the angle between the two vectors
    cos_theta = (fx * px + fy * py) / (mag_f * mag_p)
    cos_theta = max(-1.0, min(1.0, cos_theta))   # clamp for numerical safety
    angle_deg = math.degrees(math.acos(cos_theta))

    if angle_deg >= angle_thresh_deg:
        return 0.0
    # Linear interpolation: 0° → 1.0, angle_thresh_deg → 0.0
    return 1.0 - (angle_deg / angle_thresh_deg)
