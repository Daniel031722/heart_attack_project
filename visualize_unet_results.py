import os
import cv2
import numpy as np
from tqdm import tqdm

# ============ CONFIG ============
IMAGES_DIR = "data/Training_Set"
MASK_DIR = "unet_masks"
OUT_DIR = "visual_results"

os.makedirs(OUT_DIR, exist_ok=True)


# ============ SHARPEN ============
def refine_mask(mask):
    """
    Clean UNet mask to look more medical.
    """

    # threshold
    mask = (mask > 127).astype(np.uint8)

    # remove tiny dots
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    sizes = stats[:, -1]
    cleaned = np.zeros_like(mask)

    for i in range(1, num_labels):
        if sizes[i] > 40:
            cleaned[labels == i] = 255

    # close small gaps
    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    return cleaned


# ============ OVERLAY ============
def overlay(img, mask):
    color = img.copy()
    color[mask > 0] = [255, 0, 0]  # red vessels
    return color


# ============ RUN ============
files = sorted(os.listdir(IMAGES_DIR))

print("Processing images...")

for f in tqdm(files):

    img_path = os.path.join(IMAGES_DIR, f)
    mask_path = os.path.join(MASK_DIR, f)

    if not os.path.exists(mask_path):
        continue

    img = cv2.imread(img_path)
    img = cv2.resize(img, (256, 256))

    raw_mask = cv2.imread(mask_path, 0)
    raw_mask = cv2.resize(raw_mask, (256, 256))

    clean_mask = refine_mask(raw_mask)
    over = overlay(img, clean_mask)

    # create side-by-side panel
    raw_mask_col = cv2.cvtColor(raw_mask, cv2.COLOR_GRAY2BGR)
    clean_mask_col = cv2.cvtColor(clean_mask, cv2.COLOR_GRAY2BGR)

    panel = np.hstack([img, raw_mask_col, clean_mask_col, over])

    cv2.imwrite(os.path.join(OUT_DIR, f), panel)


print("\nDone ✅")
print("Saved visual results in:", OUT_DIR)
