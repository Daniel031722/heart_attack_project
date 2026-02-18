import os
import cv2
import numpy as np
from tqdm import tqdm

from skimage.filters import frangi
from skimage.color import rgb2gray
from skimage.morphology import remove_small_objects, closing, disk

IMG_DIR = "data/Training_Set"
OUT_DIR = "pseudo_masks"
SIZE = 256

os.makedirs(OUT_DIR, exist_ok=True)


def preprocess(img):
    img = cv2.resize(img, (SIZE, SIZE))

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(2.0, (8, 8))
    l = clahe.apply(l)

    img = cv2.merge((l, a, b))
    img = cv2.cvtColor(img, cv2.COLOR_LAB2RGB)
    return img


print("Building masks...")

files = os.listdir(IMG_DIR)

for f in tqdm(files):
    path = os.path.join(IMG_DIR, f)

    img = cv2.imread(path)
    if img is None:
        continue

    img = preprocess(img)

    gray = rgb2gray(img)
    v = frangi(gray)

    v = (v - v.min()) / (v.max() - v.min() + 1e-8)
    mask = (v > 0.25)

    mask = remove_small_objects(mask, 40)
    mask = closing(mask, disk(1))

    mask = (mask * 255).astype(np.uint8)

    cv2.imwrite(os.path.join(OUT_DIR, f), mask)

print("Done. Masks →", OUT_DIR)
