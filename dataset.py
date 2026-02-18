import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from skimage.filters import frangi
from skimage.color import rgb2gray

IMG_SIZE = 256


# -------------------------------------------------
# Image Enhancement (same during training/inference)
# -------------------------------------------------
def preprocess(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    # CLAHE contrast enhancement
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)

    img = cv2.merge((l, a, b))
    img = cv2.cvtColor(img, cv2.COLOR_LAB2RGB)

    return img


# -------------------------------------------------
# Frangi Vessel Mask (pseudo ground truth)
# -------------------------------------------------
def make_mask(img):
    gray = rgb2gray(img)

    # Frangi vessel enhancement
    v = frangi(gray)

    # Normalize safely
    v = (v - v.min()) / (v.max() - v.min() + 1e-8)

    # Stable threshold
    mask = (v > 0.25).astype(np.float32)

    return mask


# -------------------------------------------------
# Dataset
# -------------------------------------------------
class VesselDataset(Dataset):
    def __init__(self, img_dir):
        self.img_dir = img_dir
        self.files = [
            f for f in os.listdir(img_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        fname = self.files[i]
        img_path = os.path.join(self.img_dir, fname)

        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(img_path)

        img = preprocess(img)
        mask = make_mask(img)

        # Normalize image
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))

        img = torch.tensor(img, dtype=torch.float32)
        mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

        return img, mask
