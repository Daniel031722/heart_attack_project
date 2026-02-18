import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMG_SIZE = 256


class DriveDataset(Dataset):
    def __init__(self, root, indices=None):

        self.img_dir = os.path.join(root, "training", "images")
        self.mask_dir = os.path.join(root, "training", "1st_manual")

        # images look like: 21_training.tif
        self.files = sorted([
            f for f in os.listdir(self.img_dir)
            if f.endswith(".tif")
        ])

        if indices is not None:
            self.files = [self.files[i] for i in indices]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        img_name = self.files[idx]
        img_path = os.path.join(self.img_dir, img_name)

        # =====================================
        # CORRECT MASK NAME FORMAT
        # =====================================
        # Image: 21_training.tif
        # Mask:  21_manual1.gif
        # =====================================

        base = img_name.split("_")[0]   # "21"
        mask_name = f"{base}_manual1.gif"
        mask_path = os.path.join(self.mask_dir, mask_name)

        img = cv2.imread(img_path)
        mask = cv2.imread(mask_path, 0)

        if img is None:
            raise RuntimeError(f"Image not found: {img_path}")

        if mask is None:
            raise RuntimeError(f"Mask not found: {mask_path}")

        # Resize properly
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        mask = cv2.resize(
            mask,
            (IMG_SIZE, IMG_SIZE),
            interpolation=cv2.INTER_NEAREST  # CRITICAL
        )

        img = img.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)

        img = np.transpose(img, (2, 0, 1))

        img = torch.tensor(img, dtype=torch.float32)
        mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

        return img, mask
