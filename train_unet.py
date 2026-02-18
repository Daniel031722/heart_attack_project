import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import os
import numpy as np
import random

from dataset import VesselDataset
from model import UNet


# =============================
# CONFIG
# =============================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_DIR = "data/Training_Set"

BATCH = 8
EPOCHS = 40
LR = 3e-4
VAL_PERCENT = 0.15
SEED = 42
PATIENCE = 8  # early stopping patience


# =============================
# REPRODUCIBILITY
# =============================
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# =============================
# METRICS
# =============================

# Soft Dice (for loss)
def soft_dice(pred, target):
    pred = torch.sigmoid(pred)
    inter = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2 * inter + 1e-6) / (union + 1e-6)
    return dice.mean()


# Hard Dice (for reporting)
def hard_dice(pred, target):
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()
    inter = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2 * inter + 1e-6) / (union + 1e-6)
    return dice.mean()


def dice_loss(pred, target):
    return 1 - soft_dice(pred, target)


def combined_loss(pred, target, bce):
    return 0.7 * dice_loss(pred, target) + 0.3 * bce(pred, target)


# =============================
# MAIN
# =============================
def main():

    print("Device:", DEVICE)

    # =============================
    # Dataset
    # =============================
    full_ds = VesselDataset(IMAGE_DIR)

    n_val = int(len(full_ds) * VAL_PERCENT)
    n_train = len(full_ds) - n_val

    train_ds, val_ds = random_split(
        full_ds,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(SEED)
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH,
        shuffle=True,
        num_workers=0  # Windows safe
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH,
        shuffle=False,
        num_workers=0
    )

    print("Train:", len(train_ds), "Val:", len(val_ds))

    # =============================
    # Model
    # =============================
    model = UNet().to(DEVICE)

    bce = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        mode='max',
        factor=0.5,
        patience=4
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE == "cuda"))

    os.makedirs("checkpoints", exist_ok=True)

    best_dice = 0
    early_stop_counter = 0

    # =============================
    # Training loop
    # =============================
    for e in range(EPOCHS):

        # ---- TRAIN ----
        model.train()
        train_loss = 0

        for img, mask in train_loader:
            img, mask = img.to(DEVICE), mask.to(DEVICE)

            opt.zero_grad()

            with torch.cuda.amp.autocast(enabled=(DEVICE == "cuda")):
                out = model(img)
                loss = combined_loss(out, mask, bce)

            scaler.scale(loss).backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            scaler.step(opt)
            scaler.update()

            train_loss += loss.item() * img.size(0)

        train_loss /= len(train_loader.dataset)

        # ---- VALIDATE ----
        model.eval()
        dices = []

        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(DEVICE), mask.to(DEVICE)
                out = model(img)
                d = hard_dice(out, mask)
                dices.append(d.item())

        val_dice = float(np.mean(dices))

        print(f"Epoch {e+1}/{EPOCHS}  loss={train_loss:.4f}  val_dice={val_dice:.4f}")

        # ---- SAVE BEST ----
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(model.state_dict(), "checkpoints/best.pth")
            print("⭐ New best model saved!")
            early_stop_counter = 0
        else:
            early_stop_counter += 1

        scheduler.step(val_dice)

        # ---- EARLY STOP ----
        if early_stop_counter >= PATIENCE:
            print("⛔ Early stopping triggered")
            break

    print("\nTraining complete.")
    print("Best Dice:", best_dice)


# 🔥 REQUIRED FOR WINDOWS
if __name__ == "__main__":
    main()
