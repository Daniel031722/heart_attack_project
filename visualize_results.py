import os
import cv2
import numpy as np

IMAGE_DIR = "data/Training_Set"
MASK_DIR = "data/pred_masks"
OUT_DIR = "data/overlays"

os.makedirs(OUT_DIR, exist_ok=True)

files = os.listdir(IMAGE_DIR)

for f in files[:20]:
    img = cv2.imread(os.path.join(IMAGE_DIR, f))
    mask = cv2.imread(os.path.join(MASK_DIR, f), 0)

    mask = cv2.resize(mask, (img.shape[1], img.shape[0]))

    red = np.zeros_like(img)
    red[:,:,2] = mask

    overlay = cv2.addWeighted(img, 0.7, red, 0.3, 0)

    cv2.imwrite(os.path.join(OUT_DIR, f), overlay)

print("Saved overlays →", OUT_DIR)
