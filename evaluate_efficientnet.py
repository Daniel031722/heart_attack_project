import os, cv2, random
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report


# ================= CONFIG =================
IMAGES_DIR = "data/Testing_Set"
MASK_DIR = "unet_masks_test"
LABELS_PATH = "rfmid_predictions.csv"
MODEL_PATH = "checkpoints/efficientnet_best.pth"

USE_MASK_OVERLAY = True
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
class FundusDataset(Dataset):
    def __init__(self, df, transform=None):
        self.transform = transform

        # ⭐ keep only existing files
        valid_rows = []
        for _, row in df.iterrows():
            fname = row["filename"]
            path = os.path.join(IMAGES_DIR, fname)
            if os.path.exists(path):
                valid_rows.append(row)

        self.df = pd.DataFrame(valid_rows).reset_index(drop=True)
        print("Usable images:", len(self.df))

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.loc[idx]
        fname = row["filename"]
        label = int(row["label"])

        path = os.path.join(IMAGES_DIR, fname)
        bgr = cv2.imread(path)

        if bgr is None:
            # ⭐ safety (should not happen now)
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        else:
            img = preprocess(bgr)

        if USE_MASK_OVERLAY:
            mp = os.path.join(MASK_DIR, fname)
            if os.path.exists(mp):
                mask = cv2.imread(mp, 0)
                img = apply_mask_overlay(img, mask)

        img = Image.fromarray(img)

        if self.transform:
            img = self.transform(img)

        return img, label, fname



# ================= LOAD LABELS =================
df = pd.read_csv(LABELS_PATH)

df = df.rename(columns={
    "Image_Name": "filename",
    "Predicted_Class": "label_text"
})

CLASS_MAP = {
    "heart attack": 0,
    "mild disease": 1,
    "moderate disease": 2,
    "severe disease": 3
}

df["label"] = df["label_text"].str.lower().map(CLASS_MAP)
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)
df["filename"] = df["filename"].apply(os.path.basename)
df = df.drop_duplicates("filename")

print("Total labeled:", len(df))


# ================= SAME SPLIT AS TRAINING =================
train_df, val_df = train_test_split(
    df, test_size=0.2,
    stratify=df["label"] if len(set(df["label"])) > 1 else None,
    random_state=42
)

print("Validation samples:", len(val_df))


# ================= TRANSFORM =================
tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

val_loader = DataLoader(FundusDataset(val_df, tf), batch_size=BATCH_SIZE, shuffle=False)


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


# ================= INFERENCE =================
y_true, y_pred, filenames = [], [], []

with torch.no_grad():
    for imgs, labels, fnames in val_loader:
        imgs = imgs.to(DEVICE)
        outputs = model(imgs)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()

        y_pred.extend(preds.tolist())
        y_true.extend(labels.numpy().tolist())
        filenames.extend(fnames)


# ================= METRICS =================
acc = accuracy_score(y_true, y_pred)
print("\nOverall Accuracy:", acc)

cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:\n", cm)

print("\nClassification Report:\n")
print(classification_report(
    y_true, y_pred,
    labels=[0,1,2,3],
    target_names=CLASS_NAMES,
    zero_division=0
))



# ================= PER CLASS ACC =================
print("\nPer-class accuracy:")
for i, name in enumerate(CLASS_NAMES):
    idx = [j for j in range(len(y_true)) if y_true[j] == i]
    if len(idx) == 0:
        print(name, ": N/A")
        continue
    correct = sum(y_pred[j] == i for j in idx)
    print(f"{name}: {correct/len(idx):.3f}")


# ================= SAVE CSV =================
out_df = pd.DataFrame({
    "filename": filenames,
    "true_label": y_true,
    "pred_label": y_pred
})

out_df.to_csv("efficientnet_val_predictions.csv", index=False)
print("\nSaved → efficientnet_val_predictions.csv")


# ================= SHOW ERRORS =================
wrong = [i for i in range(len(y_true)) if y_true[i] != y_pred[i]]

print("\nTotal wrong predictions:", len(wrong))

if len(wrong) > 0:
    samples = random.sample(wrong, min(6, len(wrong)))
    plt.figure(figsize=(12,8))

    for i, idx in enumerate(samples):
        path = os.path.join(IMAGES_DIR, filenames[idx])
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)

        plt.subplot(2,3,i+1)
        plt.imshow(img)
        plt.title(f"T:{CLASS_NAMES[y_true[idx]]}\nP:{CLASS_NAMES[y_pred[idx]]}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

print("\nDone ✅")
