"""
main.py
Sky-camera cloud feature extraction pipeline.

Reads a folder of sky-camera images (5-second intervals), segments clouds,
estimates cloud motion, computes a sun-weighted occlusion index, and writes a
CSV with one row per consecutive frame pair.

Usage
-----
    python main.py --images /path/to/frames --output cloud_features.csv

    # With solar positions (for weighted occlusion index):
    python main.py --images /path/to/frames --output cloud_features.csv \\
                   --solar-csv solar_positions.csv

    # With explicit start time when filenames contain no timestamp:
    python main.py --images /path/to/frames --output cloud_features.csv \\
                   --start-time "2025-04-03 08:00:00"

    # Override resize dimension for speed vs. quality trade-off:
    python main.py --images /path/to/frames --output cloud_features.csv \\
                   --resize 128

Expected solar CSV columns (configurable in config.py):
    timestamp, azimuth, zenith

Output CSV columns:
    timestamp, cloud_fraction, occlusion_index,
    flow_vx, flow_vy, flow_speed, flow_direction, confidence
"""

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

import config
import export
import image_io
import optical_flow as of_module
import preprocessing as pp
import sun_occlusion as so
from cloud_segmentation import cloud_fraction, compute_cloud_mask


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract cloud features from sky-camera images."
    )
    parser.add_argument(
        "--images", "-i",
        type=str,
        default=config.IMAGE_DIR,
        help=f"Folder containing images (default: {config.IMAGE_DIR!r})",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=config.OUTPUT_CSV,
        help=f"Output CSV path (default: {config.OUTPUT_CSV!r})",
    )
    parser.add_argument(
        "--solar-csv",
        type=str,
        default=config.SOLAR_CSV,
        help="Optional CSV with solar positions (timestamp, azimuth, zenith)",
    )
    parser.add_argument(
        "--start-time",
        type=str,
        default=config.START_TIME,
        help=(
            "Fallback start datetime (ISO format) used when filenames contain no "
            f"parseable timestamp (default: {config.START_TIME!r})"
        ),
    )
    parser.add_argument(
        "--resize",
        type=int,
        default=config.RESIZE_DIM,
        help=f"Resize images to this square side length in pixels (default: {config.RESIZE_DIM})",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Seconds between frames (used only for synthetic timestamps, default: 5.0)",
    )
    return parser.parse_args()


# ──────────────────────────────────────────────
# Main pipeline
# ──────────────────────────────────────────────

def run(args: argparse.Namespace) -> None:
    image_folder = Path(args.images)
    if not image_folder.is_dir():
        print(f"[ERROR] Image folder not found: {image_folder}", file=sys.stderr)
        sys.exit(1)

    # ── Discover and timestamp images ──────────────────────────────────────
    raw_entries = image_io.list_images(image_folder)
    if not raw_entries:
        print(f"[ERROR] No images found in: {image_folder}", file=sys.stderr)
        sys.exit(1)

    entries = image_io.assign_timestamps(raw_entries, args.start_time, args.interval)
    print(f"[INFO] Found {len(entries)} images in {image_folder}")

    # ── Load optional solar positions ──────────────────────────────────────
    solar_df = None
    if args.solar_csv:
        solar_df = so.load_solar_positions(
            args.solar_csv,
            ts_col=config.SOLAR_COL_TIMESTAMP,
            az_col=config.SOLAR_COL_AZIMUTH,
            zen_col=config.SOLAR_COL_ZENITH,
        )
        if solar_df is not None:
            print(f"[INFO] Loaded {len(solar_df)} solar position entries from {args.solar_csv}")

    # ── Pre-build reusable objects ─────────────────────────────────────────
    dim = args.resize
    sky_mask = pp.build_circular_sky_mask(dim, margin=config.SKY_MASK_MARGIN)

    rows: list[dict] = []

    # ── Iterate frame pairs ────────────────────────────────────────────────
    pairs = list(image_io.iter_frame_pairs(entries))
    for prev_path, prev_ts, curr_path, curr_ts in tqdm(pairs, desc="Processing frames", unit="pair"):
        try:
            # Load images
            prev_bgr = image_io.load_image(prev_path)
            curr_bgr = image_io.load_image(curr_path)

            if prev_bgr is None or curr_bgr is None:
                continue  # warning already printed inside load_image

            # Preprocess
            prev_ch = pp.preprocess(prev_bgr, dim, sky_mask)
            curr_ch = pp.preprocess(curr_bgr, dim, sky_mask)

            # Cloud segmentation on the current frame
            curr_mask = compute_cloud_mask(
                curr_ch,
                rb_ratio_thresh=config.RB_RATIO_THRESH,
                norm_r_thresh=config.NORM_R_THRESH,
                sat_thresh=config.SAT_THRESH,
                bright_thresh=config.BRIGHT_THRESH,
                vote_min=config.CLOUD_VOTE_MIN,
                sky_mask=sky_mask,
            )
            frac = cloud_fraction(curr_mask, sky_mask=sky_mask)

            # Optical flow
            flow = of_module.compute_farneback_flow(
                prev_ch["gray"],
                curr_ch["gray"],
                pyr_scale=config.OF_PYR_SCALE,
                levels=config.OF_LEVELS,
                winsize=config.OF_WINSIZE,
                iterations=config.OF_ITERATIONS,
                poly_n=config.OF_POLY_N,
                poly_sigma=config.OF_POLY_SIGMA,
                flags=config.OF_FLAGS,
            )
            vx, vy, speed, direction = of_module.compute_cloud_motion(flow, curr_mask)

            # Phase correlation (for confidence)
            pc_vx, pc_vy = of_module.compute_phase_correlation(prev_ch["gray"], curr_ch["gray"])
            confidence = of_module.compute_flow_confidence(
                (vx, vy),
                (pc_vx, pc_vy),
                angle_thresh_deg=config.PHASE_CORR_ANGLE_THRESH,
            )

            # Sun-weighted occlusion index
            sun_px = None
            if solar_df is not None:
                sun_px = so.get_sun_pixel(
                    curr_ts,
                    solar_df,
                    img_dim=dim,
                    zenith_max_deg=config.ZENITH_MAX_DEG,
                )
            weight_map = so.build_sun_weight_map(sun_px, dim, sigma=config.SUN_GAUSSIAN_SIGMA)
            occ_index = so.compute_occlusion_index(curr_mask, weight_map, sky_mask=sky_mask)

            # Build output row (keyed by current frame timestamp)
            row = export.build_row(
                timestamp=curr_ts,
                cloud_fraction=frac,
                occlusion_index=occ_index,
                flow_vx=vx,
                flow_vy=vy,
                flow_speed=speed,
                flow_direction=direction,
                confidence=confidence,
                ts_format=config.TIMESTAMP_OUT_FORMAT,
            )
            rows.append(row)

        except Exception as exc:  # noqa: BLE001
            print(
                f"[WARN] Skipped pair ({prev_path.name}, {curr_path.name}): {exc}",
                file=sys.stderr,
            )
            continue

    # ── Write output ───────────────────────────────────────────────────────
    export.write_csv(rows, args.output)


if __name__ == "__main__":
    run(parse_args())

