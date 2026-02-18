import os
import cv2
import numpy as np
import pandas as pd
from skimage.morphology import skeletonize
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
from tqdm import tqdm
import math
import argparse


# ==========================================================
# ARGUMENTS  ⭐ NEW
# ==========================================================
parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True, help="Folder containing masks")
parser.add_argument("--output", default="vascular_features.csv", help="Output CSV file")
args = parser.parse_args()

MASK_DIR = args.input
OUT_CSV = args.output


# -----------------------------
# Fractal Dimension
# -----------------------------
def fractal_dimension(img):
    img = img > 0
    min_side = min(img.shape)
    sizes = 2 ** np.arange(int(np.log2(min_side)), 1, -1)
    counts = []

    for size in sizes:
        count = 0
        for i in range(0, img.shape[0], size):
            for j in range(0, img.shape[1], size):
                if np.any(img[i:i+size, j:j+size]):
                    count += 1
        counts.append(count)

    if len(counts) < 2 or any(c == 0 for c in counts):
        return np.nan

    coeffs = np.polyfit(np.log(sizes[:len(counts)]), np.log(counts), 1)
    return -coeffs[0]


# -----------------------------
# Vessel Width
# -----------------------------
def vessel_width(mask):
    mask = (mask > 0).astype(np.uint8)
    if mask.sum() == 0:
        return np.nan

    sk = skeletonize(mask).astype(np.uint8)
    dist = ndi.distance_transform_edt(mask)
    widths = dist[sk > 0] * 2

    if len(widths) == 0:
        return np.nan

    return float(np.mean(widths))


# -----------------------------
# Tortuosity
# -----------------------------
def tortuosity(mask):
    sk = skeletonize((mask > 0).astype(np.uint8))
    if sk.sum() == 0:
        return np.nan

    lab = label(sk)
    ratios = []

    for region in regionprops(lab):
        pts = region.coords
        if pts.shape[0] < 10:
            continue

        path = pts.shape[0]
        dists = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
        max_idx = np.unravel_index(np.argmax(dists), dists.shape)
        euclid = np.sqrt(dists[max_idx])

        if euclid > 0:
            ratios.append(path / euclid)

    if len(ratios) == 0:
        return np.nan

    return float(np.mean(ratios))


# ==========================================================
# EXTRACTION LOOP
# ==========================================================
files = sorted([
    f for f in os.listdir(MASK_DIR)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
])

rows = []

print("Extracting features from:", MASK_DIR)

for f in tqdm(files):
    path = os.path.join(MASK_DIR, f)
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    if mask is None:
        continue

    area = np.sum(mask > 0)
    area_frac = area / mask.size

    rows.append({
        "filename": f,
        "fractal_dim": fractal_dimension(mask),
        "width": vessel_width(mask),
        "tortuosity": tortuosity(mask),
        "area": area,
        "area_frac": area_frac
    })

df = pd.DataFrame(rows)
df.to_csv(OUT_CSV, index=False)

print("Saved features →", OUT_CSV)
