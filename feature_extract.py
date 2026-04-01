import os
import math
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from skimage.morphology import skeletonize, remove_small_objects, opening, disk
from scipy import ndimage as ndi
from skimage.measure import label, regionprops

# =========================================
# ⭐ CONFIGURATION
# =========================================
MASK_ROOT = "rfmid_unet_masks"
SETS = ["Training_Set", "Validation_Set", "Testing_Set"]
OUT_FEATURES = "vascular_features_unet.csv"

MIN_OBJECT_SIZE = 50
MORPH_OPEN_RADIUS = 2

# =========================================
# ⭐ FEATURE EXTRACTION MATH
# =========================================
def fractal_box_count(img_bin):
    min_side = min(img_bin.shape)
    if min_side < 4: return float('nan')
    max_pow = int(math.floor(math.log2(min_side)))
    sizes = 2 ** np.arange(max_pow, 1, -1)
    counts = []
    for S in sizes:
        if S <= 1: continue
        nX = int(np.ceil(img_bin.shape[1] / S))
        nY = int(np.ceil(img_bin.shape[0] / S))
        count = sum(1 for i in range(nY) for j in range(nX) if np.any(img_bin[i*S:(i+1)*S, j*S:(j+1)*S]))
        counts.append(count)
    if len(counts) < 2 or any(c==0 for c in counts): return float('nan')
    coeffs = np.polyfit(np.log(sizes[:len(counts)]), np.log(counts), 1)
    return -coeffs[0]

def vessel_width_metrics(mask):
    mask_bin = (mask > 0).astype(np.uint8)
    if mask_bin.sum() == 0: return {"mean_width": float('nan'), "median_width": float('nan'), "area": 0}
    
    sk = skeletonize(mask_bin > 0).astype(np.uint8)
    dist = ndi.distance_transform_edt(mask_bin)
    yx = np.where(sk > 0)
    
    widths = 2 * dist[mask_bin > 0] if len(yx[0]) == 0 else 2 * dist[yx]
    widths = widths[~np.isnan(widths)]
    
    if len(widths) == 0: return {"mean_width": float('nan'), "median_width": float('nan'), "area": int(mask_bin.sum())}
    return {"mean_width": float(np.mean(widths)), "median_width": float(np.median(widths)), "area": int(mask_bin.sum())}

def vessel_tortuosity(mask):
    sk = skeletonize((mask > 0).astype(np.uint8)).astype(np.uint8)
    if sk.sum() == 0: return float('nan')
    
    lab = label(sk)
    ratios = []
    for region in regionprops(lab):
        pts = region.coords
        if pts.shape[0] < 10: continue
        dists = np.sum((pts[:,None,:] - pts[None,:,:])**2, axis=-1)
        max_idx = np.unravel_index(np.argmax(dists), dists.shape)
        euclid = np.sqrt(dists[max_idx])
        if euclid >= 1e-3: ratios.append(pts.shape[0] / euclid)
        
    return float(np.mean(ratios)) if ratios else float('nan')

# =========================================
# ⭐ MAIN EXECUTION
# =========================================
def main():
    rows = []
    print("--- Starting Feature Extraction ---")
    
    for folder_name in SETS:
        folder_path = os.path.join(MASK_ROOT, folder_name)
        if not os.path.exists(folder_path):
            print(f"⚠️ Skipping {folder_path}, directory not found.")
            continue
            
        mask_files = sorted([f for f in os.listdir(folder_path) if f.lower().endswith((".png",".jpg",".jpeg"))])
        print(f"\nProcessing: {folder_name} ({len(mask_files)} masks)")
        
        for fname in tqdm(mask_files):
            m = cv2.imread(os.path.join(folder_path, fname), cv2.IMREAD_GRAYSCALE)
            if m is None: continue
            
            _, bm = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
            bin_img = (bm > 0).astype(np.bool_)

            if MORPH_OPEN_RADIUS > 0:
                bin_img = opening(bin_img, disk(MORPH_OPEN_RADIUS))
            if MIN_OBJECT_SIZE > 0:
                bin_img = remove_small_objects(bin_img.astype(bool), min_size=MIN_OBJECT_SIZE).astype(np.uint8)

            bin_img = (bin_img > 0).astype(np.uint8)
            vw = vessel_width_metrics(bin_img)
            
            rows.append({
                "filename": fname,
                "dataset_split": folder_name,
                "fractal_dim": fractal_box_count(bin_img),
                "mean_width": vw["mean_width"],
                "median_width": vw["median_width"],
                "vessel_area": int(vw["area"]),
                "area_frac": float(bin_img.sum()) / (bin_img.shape[0] * bin_img.shape[1]),
                "tortuosity": vessel_tortuosity(bin_img)
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_FEATURES, index=False)
    print(f"\n✅ All features successfully saved to {OUT_FEATURES}")

if __name__ == "__main__":
    main()