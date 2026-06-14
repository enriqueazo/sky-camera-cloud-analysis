"""
config.py
All configurable parameters for the sky-camera cloud feature extraction pipeline.
"""

from pathlib import Path

# ──────────────────────────────────────────────
# Paths (override via CLI args in main.py)
# ──────────────────────────────────────────────
IMAGE_DIR: str = "images"          # folder containing JPG/PNG frames
OUTPUT_CSV: str = "cloud_features.csv"
SOLAR_CSV: str | None = None       # optional CSV with solar positions
START_TIME: str = "2025-04-03 08:00:00"  # fallback if no timestamp in filename

# ──────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────
RESIZE_DIM: int = 256              # square side length (pixels) after downsampling
SKY_MASK_MARGIN: float = 0.0       # fraction to inset circular sky mask (0 = full inscribed circle)

# ──────────────────────────────────────────────
# Cloud segmentation thresholds
# All thresholds operate on the resized, masked image.
# ──────────────────────────────────────────────
# Red/Blue ratio: clear sky has high blue → low R/B; clouds are white → R/B ≈ 1
RB_RATIO_THRESH: float = 0.6       # pixels with R/B > threshold are cloud candidates
# Normalised red channel: clouds push norm_R toward 0.33
NORM_R_THRESH: float = 0.30        # pixels with norm_R > threshold are cloud candidates
# HSV saturation: white clouds have low saturation
SAT_THRESH: int = 60               # pixels with saturation < threshold (0-255) are cloud candidates
# Brightness (V channel in HSV): exclude very dark pixels (shadows, obstructions)
BRIGHT_THRESH: int = 40            # pixels with brightness > threshold are considered sky/cloud
# Any two of the three conditions must be true to label a pixel as cloud
CLOUD_VOTE_MIN: int = 2            # minimum votes (out of 3 criteria) to classify as cloud

# ──────────────────────────────────────────────
# Optical flow (Farneback)
# ──────────────────────────────────────────────
OF_PYR_SCALE: float = 0.5
OF_LEVELS: int = 3
OF_WINSIZE: int = 15
OF_ITERATIONS: int = 3
OF_POLY_N: int = 5
OF_POLY_SIGMA: float = 1.2
OF_FLAGS: int = 0

# Phase-correlation confidence: if angle between Farneback mean and phase-corr
# exceeds this threshold (degrees), confidence is reduced proportionally.
PHASE_CORR_ANGLE_THRESH: float = 30.0  # degrees

# ──────────────────────────────────────────────
# Sun occlusion
# ──────────────────────────────────────────────
# Equidistant fisheye projection placeholder: maps zenith angle to pixel radius.
# r_px = (zenith_deg / ZENITH_MAX_DEG) * (RESIZE_DIM / 2)
ZENITH_MAX_DEG: float = 80.0       # pixels beyond this zenith are masked
SUN_GAUSSIAN_SIGMA: float = 30.0   # sigma (pixels at RESIZE_DIM) for sun weight map

# Solar CSV expected column names (can override if your CSV differs)
SOLAR_COL_TIMESTAMP: str = "timestamp"
SOLAR_COL_AZIMUTH: str = "azimuth"
SOLAR_COL_ZENITH: str = "zenith"

# ──────────────────────────────────────────────
# Export
# ──────────────────────────────────────────────
# Timestamp output format in the CSV
TIMESTAMP_OUT_FORMAT: str = "%Y-%m-%d %H:%M:%S"
