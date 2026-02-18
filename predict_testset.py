import os, cv2
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


# ================= CONFIG =================
IMAGES_DIR = "data/Testing_Set"
MASK_DIR = "unet_masks_test"
MODEL_PATH = "checkpoints/efficientnet_best.pth"

IMG_SIZE = 300
BATCH_SIZE = 8
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = [
    "Heart Attack",
    "Mild Disease",
    "Moderate Disease",
    "Severe Disease"
]

print("Device:", DEVICE)


# ================= PREPROCESS =================
def preprocess(img_bgr):
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img


def apply_mask_overlay(img_rgb, mask_gray, alpha=0.35):
    mask = cv2.resize(mask_gray, (img_rgb.shape[1], img_rgb.shape[0]))
    red = np.zeros_like(img_rgb)
    red[..., 0] = mask
    out = img_rgb * (1 - alpha) + red * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


# ================= DATASET =================
class TestDataset(Dataset):
    def __init__(self, files, transform=None):
        self.files = files
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]

        path = os.path.join(IMAGES_DIR, fname)
        bgr = cv2.imread(path)
        if bgr is None:
            raise FileNotFoundError(path)

        img = preprocess(bgr)

        mask_path = os.path.join(MASK_DIR, fname)
        if os.path.exists(mask_path):
            mask = cv2.imread(mask_path, 0)
            img = apply_mask_overlay(img, mask)

        img = Image.fromarray(img)

        if self.transform:
            img = self.transform(img)

        return img, fname


# ================= TRANSFORM =================
tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])


files = sorted([f for f in os.listdir(IMAGES_DIR)
                if f.lower().endswith((".png",".jpg",".jpeg"))])

print("Test images:", len(files))

loader = DataLoader(TestDataset(files, tf), batch_size=BATCH_SIZE, shuffle=False)


# ================= LOAD MODEL =================
model = models.efficientnet_b3(weights=None)
in_feat = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(in_feat, 4)
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

print("Model loaded.")


# ================= PREDICT =================
predictions = []

with torch.no_grad():
    for imgs, fnames in loader:
        imgs = imgs.to(DEVICE)
        outputs = model(imgs)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()

        for f, p in zip(fnames, preds):
            predictions.append([f, CLASS_NAMES[p]])


# ================= SAVE =================
out_df = pd.DataFrame(predictions, columns=["filename", "predicted_class"])
out_df.to_csv("efficientnet_test_predictions.csv", index=False)

print("\nSaved → efficientnet_test_predictions.csv")
print("Done ✅")
