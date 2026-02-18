import torch
import numpy as np
from torch.utils.data import DataLoader

from dataset import VesselDataset
from model import UNet


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TRAIN_DIR = "data/Training_Set"
VAL_DIR   = "data/Validation_Set"
TEST_DIR  = "data/Testing_Set"

BATCH = 6
WEIGHTS = "checkpoints/best.pth"


def dice_coeff(pred, target):
    pred = torch.sigmoid(pred)
    pred = (pred > 0.5).float()

    inter = (pred * target).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3))

    dice = (2 * inter + 1e-6) / (union + 1e-6)
    return dice.mean()


def evaluate(loader, model):
    model.eval()
    dices = []

    with torch.no_grad():
        for img, mask in loader:
            img = img.to(DEVICE)
            mask = mask.to(DEVICE)

            out = model(img)
            d = dice_coeff(out, mask)
            dices.append(d.item())

    return float(np.mean(dices))


def main():

    print("Device:", DEVICE)

    # Load datasets
    train_ds = VesselDataset(TRAIN_DIR)
    val_ds   = VesselDataset(VAL_DIR)
    test_ds  = VesselDataset(TEST_DIR)

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=False)
    val_loader   = DataLoader(val_ds, batch_size=BATCH, shuffle=False)
    test_loader  = DataLoader(test_ds, batch_size=BATCH, shuffle=False)

    # Load model
    model = UNet().to(DEVICE)
    model.load_state_dict(torch.load(WEIGHTS, map_location=DEVICE))
    model.eval()

    print("Model loaded.")

    train_dice = evaluate(train_loader, model)
    val_dice   = evaluate(val_loader, model)
    test_dice  = evaluate(test_loader, model)

    print("\n========== RESULTS ==========")
    print(f"Train Dice: {train_dice:.4f}")
    print(f"Val   Dice: {val_dice:.4f}")
    print(f"Test  Dice: {test_dice:.4f}")
    print("=============================")


if __name__ == "__main__":
    main()
