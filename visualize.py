"""
visualize.py
Utility to save debug visualizations of preprocessing, segmentation, and optical flow.
"""
import sys
from pathlib import Path
import cv2
import numpy as np

import config
import preprocessing as pp
import cloud_segmentation as cs
import optical_flow as of_module
import image_io

def generate_debug_image(img_path1: Path, img_path2: Path, out_path: Path):
    # Load images
    bgr1 = image_io.load_image(img_path1)
    bgr2 = image_io.load_image(img_path2)
    if bgr1 is None or bgr2 is None:
        print("[ERROR] Could not load image pair")
        return

    # Preprocess
    dim = config.RESIZE_DIM
    sky_mask = pp.build_circular_sky_mask(dim, margin=config.SKY_MASK_MARGIN)
    prep1 = pp.preprocess(bgr1, dim, sky_mask)
    prep2 = pp.preprocess(bgr2, dim, sky_mask)

    # Cloud Segmentation
    mask1 = cs.compute_cloud_mask(
        prep1,
        rb_ratio_thresh=config.RB_RATIO_THRESH,
        norm_r_thresh=config.NORM_R_THRESH,
        sat_thresh=config.SAT_THRESH,
        bright_thresh=config.BRIGHT_THRESH,
        vote_min=config.CLOUD_VOTE_MIN,
        sky_mask=sky_mask
    )
    
    # Dense Optical Flow
    flow = of_module.compute_farneback_flow(prep1['gray'], prep2['gray'])
    
    # Create Visualizations
    # 1. Original image
    view_raw = prep1['bgr'].copy()
    
    # 2. Cloud mask overlay highlighted in red/orange
    view_segmentation = prep1['bgr'].copy()
    view_segmentation[mask1 > 0] = [0, 165, 255] # Highlights clouds in orange
    
    # 3. Optical Flow Vectors Overlaid
    view_flow = prep1['bgr'].copy()
    step = 8 # Drastically reduce dense grid for drawing arrows
    for y in range(0, dim, step):
        for x in range(0, dim, step):
            if mask1[y, x] > 0: # Only draw flow vectors where there are clouds
                dx, dy = flow[y, x]
                if np.hypot(dx, dy) > 0.5: # Filter out sub-pixel noise
                    pt1 = (x, y)
                    pt2 = (int(round(x + dx * 3)), int(round(y + dy * 3))) # Scale vector by 3 for visibility
                    cv2.arrowedLine(view_flow, pt1, pt2, (0, 255, 0), 1, tipLength=0.3)

    # Combine side-by-side into a single diagnostics image
    composite = np.hstack((view_raw, view_segmentation, view_flow))
    
    # Add labels
    cv2.putText(composite, "1. Input Frame", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(composite, "2. Cloud Segmented", (dim + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(composite, "3. Flow Vectors (x3)", (2*dim + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    cv2.imwrite(str(out_path), composite)
    print(f"[SUCCESS] Visual validation frame saved to {out_path}")

if __name__ == "__main__":
    # Point to two consecutive files in your JPEG dataset
    folder = Path("/Users/enriqueazofra/Projects/TFG/data/input-test")
    images = sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.JPG"))
    if len(images) < 2:
        print("[ERROR] Point to a folder containing at least 2 images.")
        sys.exit(1)
        
    generate_debug_image(images[0], images[1], Path("debug_validation.jpg"))