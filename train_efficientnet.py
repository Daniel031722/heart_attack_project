import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import models, transforms

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight


# ================= CONFIG =================
IMAGES_DIR = "data/Training_Set"
MASK_DIR = "unet_masks"        # optional overlay
LABELS_PATH = "rfmid_predictions.csv"

MODEL_OUT = "checkpoints/efficientnet_best.pth"

USE_MASK_OVERLAY = True

IMG_SIZE = 300
BATCH_SIZE = 8
EPOCHS = 30
LR = 1e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE)


CLASS_MAP = {
    "heart attack": 0,
    "mild disease": 1,
    "moderate disease": 2,
    "severe disease": 3
}


# ================= PREPROCESS =================
def apply_mask_overlay(img_rgb, mask_gray, alpha=0.35):
    mask = cv2.resize(mask_gray, (img_rgb.shape[1], img_rgb.shape[0]))
    red = np.zeros_like(img_rgb)
    red[..., 0] = mask
    out = img_rgb * (1 - alpha) + red * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


# ================= DATASET =================
class FundusDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.loc[idx]
        fname = row["filename"]
        label = int(row["label"])

        path = os.path.join(IMAGES_DIR, fname)
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if USE_MASK_OVERLAY:
            mp = os.path.join(MASK_DIR, fname)
            if os.path.exists(mp):
                mask = cv2.imread(mp, 0)
                img = apply_mask_overlay(img, mask)

        img = Image.fromarray(img)

        if self.transform:
            img = self.transform(img)

        return img, label


# ================= LOAD LABELS =================
df = pd.read_csv(LABELS_PATH)

df = df.rename(columns={
    "Image_Name": "filename",
    "Predicted_Class": "label_text"
})

df["label"] = df["label_text"].str.lower().map(CLASS_MAP)
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)
df["filename"] = df["filename"].apply(os.path.basename)
df = df.drop_duplicates("filename")

print("Total labeled:", len(df))


# ================= SPLIT =================
train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df["label"],
    random_state=42
)

print("Train:", len(train_df), "Val:", len(val_df))


# ================= AUGMENTATION =================
train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.GaussianBlur(3),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])


train_ds = FundusDataset(train_df, train_tf)
val_ds = FundusDataset(val_df, val_tf)


# ================= CLASS WEIGHTS =================
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_df["label"]),
    y=train_df["label"]
)

weights = torch.tensor(weights, dtype=torch.float).to(DEVICE)
print("Class weights:", weights)


train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)


# ================= MODEL =================
model = models.efficientnet_b3(weights="DEFAULT")

in_feat = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(in_feat, 4)
)

model = model.to(DEVICE)


# ================= LOSS =================
criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS
)


# ================= TRAIN =================
best_acc = 0

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    scheduler.step()

    # ================= VALIDATE =================
    model.eval()
    correct, total = 0, 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = correct / total
    print(f"Epoch {epoch+1}  loss={total_loss:.4f}  val_acc={acc:.4f}")

    if acc > best_acc:
        best_acc = acc
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(model.state_dict(), MODEL_OUT)
        print("⭐ Best model saved!")


print("\nTraining complete.")
print("Best accuracy:", best_acc)
