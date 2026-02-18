import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import os
import random

from drive_dataset import DriveDataset
from model import UNet


# ==============================
# CONFIG
# ==============================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = "data/DRIVE"

BATCH = 2
EPOCHS = 60
LR = 3e-4
SEED = 42

os.makedirs("checkpoints", exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==============================
# LOSS
# ==============================
def soft_dice(pred, target):
    pred = torch.sigmoid(pred)

    inter = (pred * target).sum(dim=(2,3))
    union = pred.sum(dim=(2,3)) + target.sum(dim=(2,3))

    return ((2*inter + 1e-6) / (union + 1e-6)).mean()


class BalancedDiceLoss(nn.Module):
    def __init__(self):
        super().__init__()

        # Vessel weighting
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0]).to(DEVICE))

    def forward(self, pred, target):
        bce = self.bce(pred, target)
        dice = 1 - soft_dice(pred, target)
        return 0.4*bce + 0.6*dice


# ==============================
# MAIN
# ==============================
def main():

    print("Training UNet on DRIVE (balanced loss)")
    print("Device:", DEVICE)

    indices = list(range(20))
    random.shuffle(indices)

    train_idx = indices[:16]
    val_idx = indices[16:]

    train_ds = DriveDataset(ROOT, train_idx)
    val_ds = DriveDataset(ROOT, val_idx)

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH, shuffle=False, num_workers=0)

    print("Train images:", len(train_ds))
    print("Validation images:", len(val_ds))

    model = UNet().to(DEVICE)
    criterion = BalancedDiceLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_dice = 0

    for epoch in range(EPOCHS):

        # ===== TRAIN =====
        model.train()
        train_loss = 0

        for img, mask in train_loader:
            img = img.to(DEVICE)
            mask = mask.to(DEVICE)

            optimizer.zero_grad()
            out = model(img)

            loss = criterion(out, mask)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # ===== VALIDATE =====
        model.eval()
        dices = []

        with torch.no_grad():
            for img, mask in val_loader:
                img = img.to(DEVICE)
                mask = mask.to(DEVICE)

                out = model(img)
                d = soft_dice(out, mask)
                dices.append(d.item())

        val_dice = np.mean(dices)

        print(f"Epoch {epoch+1}/{EPOCHS} "
              f"loss={train_loss:.4f} "
              f"val_dice={val_dice:.4f}")

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), "checkpoints/drive_best.pth")
            print("⭐ Saved best DRIVE model")

    print("\nBest DRIVE Dice:", best_dice)


if __name__ == "__main__":
    main()
