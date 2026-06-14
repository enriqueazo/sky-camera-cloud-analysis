"""
preprocessing.py
Image preprocessing: resize, sky masking, and multi-channel computation.
"""

import numpy as np
import cv2


def resize(img: np.ndarray, dim: int) -> np.ndarray:
    """
    Resize *img* to a square of side *dim* using INTER_AREA (best for downsampling).
    """
    return cv2.resize(img, (dim, dim), interpolation=cv2.INTER_AREA)


def build_circular_sky_mask(dim: int, margin: float = 0.0) -> np.ndarray:
    """
    Return a boolean mask (H x W) that is True inside the inscribed circle of
    the square image.  *margin* (0..1) shrinks the radius proportionally.

    The mask is intended to exclude image corners and any horizon obstruction
    that falls outside the fisheye circle.
    """
    centre = dim / 2.0
    radius = centre * (1.0 - margin)
    y, x = np.ogrid[:dim, :dim]
    dist = np.sqrt((x - centre) ** 2 + (y - centre) ** 2)
    return dist <= radius


def apply_sky_mask(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Zero out pixels outside *mask* (in-place copy).
    *img* can be HxW or HxWxC.
    """
    out = img.copy()
    if out.ndim == 3:
        out[~mask] = 0
    else:
        out[~mask] = 0
    return out


def compute_channels(bgr: np.ndarray) -> dict:
    """
    Derive all colour-space representations and derived features from a BGR
    uint8 image.  All arrays share the same H x W spatial dimensions.

    Returns a dict with keys:
        bgr         – original BGR (uint8, HxWx3)
        rgb         – RGB (uint8, HxWx3)
        hsv         – HSV (uint8, HxWx3)
        gray        – grayscale (uint8, HxW)
        r, g, b     – individual uint8 channels
        h, s, v     – individual HSV channels (uint8)
        rb_ratio    – R / (B + 1e-6) as float32 HxW
        norm_r      – R / (R + G + B + 1e-6) as float32 HxW
        norm_g      – G / (R + G + B + 1e-6) as float32 HxW
        norm_b      – B / (R + G + B + 1e-6) as float32 HxW
    """
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    r = rgb[:, :, 0].astype(np.float32)
    g = rgb[:, :, 1].astype(np.float32)
    b = rgb[:, :, 2].astype(np.float32)

    total = r + g + b + 1e-6
    rb_ratio = r / (b + 1e-6)

    return {
        "bgr": bgr,
        "rgb": rgb,
        "hsv": hsv,
        "gray": gray,
        "r": rgb[:, :, 0],
        "g": rgb[:, :, 1],
        "b": rgb[:, :, 2],
        "h": hsv[:, :, 0],
        "s": hsv[:, :, 1],
        "v": hsv[:, :, 2],
        "rb_ratio": rb_ratio,
        "norm_r": r / total,
        "norm_g": g / total,
        "norm_b": b / total,
    }


def preprocess(bgr_raw: np.ndarray, dim: int, sky_mask: np.ndarray) -> dict:
    """
    Full preprocessing pipeline:  resize → apply sky mask → compute channels.

    Parameters
    ----------
    bgr_raw : np.ndarray
        Raw BGR image as loaded by cv2.imread.
    dim : int
        Target square size (pixels).
    sky_mask : np.ndarray
        Boolean mask (dim x dim) produced by build_circular_sky_mask.

    Returns
    -------
    dict with all channel arrays (see compute_channels) plus 'sky_mask'.
    """
    small = resize(bgr_raw, dim)
    masked_bgr = apply_sky_mask(small, sky_mask)
    channels = compute_channels(masked_bgr)
    channels["sky_mask"] = sky_mask
    return channels
