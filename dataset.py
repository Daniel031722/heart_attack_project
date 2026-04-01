import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from albumentations import Compose, Resize, Normalize, HorizontalFlip, VerticalFlip, ShiftScaleRotate
from albumentations.pytorch import ToTensorV2

IMG_SIZE = 384

def preprocess_raw_image_cv2(img_bgr, out_size=(IMG_SIZE, IMG_SIZE), apply_clahe=True, blur_ksize=(5,5)):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if apply_clahe:
        lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l2 = clahe.apply(l)
        lab = cv2.merge((l2,a,b))
        img_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if blur_ksize is not None:
        img_rgb = cv2.GaussianBlur(img_rgb, blur_ksize, 0)
    img_rgb = cv2.resize(img_rgb, out_size, interpolation=cv2.INTER_AREA)
    return img_rgb

def get_train_transform():
    return Compose([
        Resize(IMG_SIZE, IMG_SIZE),
        HorizontalFlip(p=0.5),
        VerticalFlip(p=0.2),
        ShiftScaleRotate(shift_limit=0.06, scale_limit=0.12, rotate_limit=20, p=0.6),
        Normalize(mean=0.5, std=0.5),
        ToTensorV2(),
    ])

def get_valid_transform():
    return Compose([
        Resize(IMG_SIZE, IMG_SIZE),
        Normalize(mean=0.5, std=0.5),
        ToTensorV2(),
    ])

class VesselDataset(Dataset):
    def __init__(self, image_paths, masks_dir, transform=None):
        self.image_paths = image_paths
        self.masks_dir = masks_dir
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        ip = self.image_paths[idx]
        name = os.path.basename(ip)
        
        im = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (IMG_SIZE, IMG_SIZE))

        mask_path = os.path.join(self.masks_dir, name)
        if os.path.exists(mask_path):
            m = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        else:
            m = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

        augmented = self.transform(image=im, mask=m) if self.transform else {"image": im, "mask": m}
        img_t = augmented['image']
        mask_t = augmented['mask']

        # Convert to float and add channel dimension
        mask_t = (mask_t > 127).float().unsqueeze(0)
        
        return img_t, mask_t