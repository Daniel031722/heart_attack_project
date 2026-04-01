import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import VesselDataset, get_valid_transform
from model import UNetSmall

# =========================================
# ⭐ CONFIGURATION
# =========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAIN_IMG_DIR = "data/Training_Set"
TRAIN_MASK_DIR = "pseudo_masks/train"
WEIGHTS = "checkpoints/unet_pseudo_best.pth"
BATCH_SIZE = 8

# =========================================
# ⭐ METRIC CALCULATION
# =========================================
def hard_dice(pred_logits, target, eps=1e-6):
    preds = (torch.sigmoid(pred_logits) > 0.5).float()
    inter = (preds * target).sum(dim=(2,3))
    denom = (preds + target).sum(dim=(2,3))
    return ((2 * inter + eps) / (denom + eps)).mean().item()

# =========================================
# ⭐ MAIN EVALUATION LOOP
# =========================================
def main():
    print(f"Device: {DEVICE}")
    
    # 1. Load Training Data (Using valid_transform to disable random flipping during the test)
    train_paths = sorted([os.path.join(TRAIN_IMG_DIR, f) for f in os.listdir(TRAIN_IMG_DIR) if f.lower().endswith(('.png','.jpg','.jpeg'))])
    dataset = VesselDataset(train_paths, TRAIN_MASK_DIR, get_valid_transform())
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # 2. Load Your Best Model
    model = UNetSmall(n_channels=3, n_classes=1, base_c=64).to(DEVICE)
    checkpoint = torch.load(WEIGHTS, map_location=DEVICE, weights_only=True)
    if 'model_state' in checkpoint:
        model.load_state_dict(checkpoint['model_state'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    # 3. Grade the Training Set
    dices = []
    print("\n--- Grading the Training Set ---")
    with torch.no_grad():
        for imgs, masks in tqdm(loader):
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            with torch.amp.autocast(device_type="cuda" if DEVICE == "cuda" else "cpu"):
                logits = model(imgs)
            dices.append(hard_dice(logits, masks))

    train_dice = np.mean(dices)
    print(f"\n✅ Final Training Dice Score: {train_dice:.4f}")

if __name__ == "__main__":
    main()