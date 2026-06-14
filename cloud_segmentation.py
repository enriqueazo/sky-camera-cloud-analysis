"""
cloud_segmentation.py
Binary cloud mask estimation using multi-criteria colour thresholding.

Rationale
---------
Clear sky pixels tend to have:
  - Low R/B ratio (strong blue channel)
  - High normalised blue (norm_b > norm_r)
  - High HSV saturation (blue sky is saturated)
  - Moderate to high brightness

Cloud pixels (white/grey) tend to have:
  - R/B ratio closer to 1
  - Low HSV saturation (near-white/grey)
  - High brightness

A voting scheme is used: a pixel is labelled "cloud" if at least
CLOUD_VOTE_MIN of the three criteria are satisfied, reducing noise from any
single noisy channel.
"""

import numpy as np


def compute_cloud_mask(
    channels: dict,
    rb_ratio_thresh: float,
    norm_r_thresh: float,
    sat_thresh: int,
    bright_thresh: int,
    vote_min: int,
    sky_mask: np.ndarray | None = None,
) -> np.ndarray:
    """
    Produce a binary cloud mask (uint8, 0 or 255) from pre-computed channels.

    Parameters
    ----------
    channels : dict
        Output of preprocessing.compute_channels().
    rb_ratio_thresh : float
        Pixels with rb_ratio > this are cloud candidates (criterion 1).
    norm_r_thresh : float
        Pixels with norm_r > this are cloud candidates (criterion 2).
    sat_thresh : int
        Pixels with HSV saturation < this are cloud candidates (criterion 3).
    bright_thresh : int
        Pixels with brightness (V) <= this are excluded from the sky entirely.
    vote_min : int
        Minimum number of criteria (1-3) that must be True to label as cloud.
    sky_mask : np.ndarray or None
        Boolean mask to restrict segmentation to sky pixels only.

    Returns
    -------
    np.ndarray  uint8 binary mask, 255 = cloud, 0 = sky/background.
    """
    v = channels["v"]                    # HSV value (brightness)
    s = channels["s"]                    # HSV saturation
    rb = channels["rb_ratio"]
    nr = channels["norm_r"]

    # Pixels that are bright enough to be considered sky or cloud
    valid = v > bright_thresh

    # Three independent cloud criteria
    crit1 = rb > rb_ratio_thresh          # high R/B → cloud-like colour
    crit2 = nr > norm_r_thresh            # high norm_R → cloud-like colour
    crit3 = s < sat_thresh                # low saturation → white/grey cloud

    votes = crit1.astype(np.uint8) + crit2.astype(np.uint8) + crit3.astype(np.uint8)
    cloud = (votes >= vote_min) & valid

    if sky_mask is not None:
        cloud = cloud & sky_mask

    return (cloud * 255).astype(np.uint8)


def cloud_fraction(mask: np.ndarray, sky_mask: np.ndarray | None = None) -> float:
    """
    Return the fraction of sky pixels classified as cloud.

    Parameters
    ----------
    mask : np.ndarray
        Binary cloud mask (uint8, 255 = cloud).
    sky_mask : np.ndarray or None
        If provided, denominator is the number of valid sky pixels; otherwise
        the full image area is used.

    Returns
    -------
    float in [0, 1].  Returns 0.0 if there are no valid sky pixels.
    """
    cloud_pixels = int(np.count_nonzero(mask))
    if sky_mask is not None:
        total_pixels = int(np.count_nonzero(sky_mask))
    else:
        total_pixels = mask.size

    if total_pixels == 0:
        return 0.0
    return cloud_pixels / total_pixels
