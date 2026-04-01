import os
import random
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import skimage.filters as skf
from skimage.color import rgb2gray
from skimage.filters import frangi
from skimage import img_as_ubyte

# Import from the modular files provided earlier
from dataset import VesselDataset, get_train_transform, get_valid_transform, preprocess_raw_image_cv2
from model import UNetSmall

# =============================
# CONFIGURATION
# =============================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8       # Increased for faster processing on your GPU
EPOCHS = 40          # Increased to allow convergence on 1920 images
LR = 1e-3
SEED = 42
PATIENCE = 8         # Early stopping patience

# Folder Paths
TRAIN_IMG_DIR = "data/Training_Set"
VAL_IMG_DIR = "data/Validation_Set"

# Output Pseudo-Mask Paths (Kept separate for train and val)
TRAIN_MASK_DIR = "pseudo_masks/train"
VAL_MASK_DIR = "pseudo_masks/val"
CKPT_DIR = "checkpoints"
CKPT_PATH = os.path.join(CKPT_DIR, "unet_pseudo_best.pth")

# =============================
# REPRODUCIBILITY
# =============================
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# =============================
# METRICS & LOSS
# =============================
bce = nn.BCEWithLogitsLoss()

def soft_dice_loss(pred_logits, target, eps=1e-6):
    pred = torch.sigmoid(pred_logits)
    num = 2 * (pred * target).sum(dim=(2,3)) + eps
    den = (pred + target).sum(dim=(2,3)) + eps
    return (1 - (num/den)).mean()

def combined_loss(logits, targets, w_dice=0.7, w_bce=0.3):
    return w_dice * soft_dice_loss(logits, targets) + w_bce * bce(logits, targets)

# =============================
# PSEUDO-MASK GENERATOR
# =============================
def generate_pseudo_masks(image_files, mask_dir):
    os.makedirs(mask_dir, exist_ok=True)
    
    # Only process if masks are missing
    missing_masks = [p for p in image_files if not os.path.exists(os.path.join(mask_dir, os.path.basename(p)))]
    if not missing_masks:
        return

    print(f"--- Generating {len(missing_masks)} Frangi Pseudo-labels in {mask_dir} ---")
    for p in tqdm(missing_masks):
        name = os.path.basename(p)
        mask_path = os.path.join(mask_dir, name)

        bgr = cv2.imread(p)
        if bgr is None: continue
        
        rgb = preprocess_raw_image_cv2(bgr)
        gray = rgb2gray(rgb)
        
        try:
            v = frangi(gray, scale_range=(1,6), scale_step=0.5, beta1=0.5, beta2=15.0)
        except TypeError:
            v = frangi(gray, scale_range=(1,6), scale_step=0.5)
            
        vnorm = (v - float(np.nanmin(v))) / (float(np.nanmax(v)) - float(np.nanmin(v)) + 1e-8)
        v_ubyte = img_as_ubyte(vnorm)
        
        thresh = v_ubyte.mean() + (0.25 * v_ubyte.std() * 3.0)
        try:
            thresh = min(thresh, skf.threshold_otsu(v_ubyte))
        except: pass
        
        cv2.imwrite(mask_path, (v_ubyte >= thresh).astype('uint8') * 255)

# =============================
# MAIN
# =============================
def main():
    print(f"Device: {DEVICE}")
    os.makedirs(CKPT_DIR, exist_ok=True)

    # 1. Collect Image Paths
    train_paths = sorted([os.path.join(TRAIN_IMG_DIR, f) for f in os.listdir(TRAIN_IMG_DIR) if f.lower().endswith(('.png','.jpg','.jpeg'))])
    val_paths = sorted([os.path.join(VAL_IMG_DIR, f) for f in os.listdir(VAL_IMG_DIR) if f.lower().endswith(('.png','.jpg','.jpeg'))])

    print(f"Train images: {len(train_paths)} | Val images: {len(val_paths)}")

    # 2. Generate Frangi masks to train the UNet on (will skip if already generated)
    generate_pseudo_masks(train_paths, TRAIN_MASK_DIR)
    generate_pseudo_masks(val_paths, VAL_MASK_DIR)
    
    # 3. DataLoaders (num_workers=0 for Windows safety)
    train_loader = DataLoader(
        VesselDataset(train_paths, TRAIN_MASK_DIR, get_train_transform()), 
        batch_size=BATCH_SIZE, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        VesselDataset(val_paths, VAL_MASK_DIR, get_valid_transform()), 
        batch_size=BATCH_SIZE, shuffle=False, num_workers=0
    )

    # 4. Model Setup - Increased base_c to 64 for the larger dataset
    model = UNetSmall(n_channels=3, n_classes=1, base_c=64).to(DEVICE)
    
    # Using AdamW and AMP as per your old robust configuration
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=4)
    scaler = torch.amp.GradScaler(device="cuda" if DEVICE == "cuda" else "cpu")

    best_val_dice = 0.0
    early_stop_counter = 0

    # 5. Training Loop
    print("\n--- Starting U-Net Training ---")
    for epoch in range(1, EPOCHS+1):
        
        # ---- TRAIN ----
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Train E{epoch}/{EPOCHS}")
        
        for imgs, masks in pbar:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            opt.zero_grad()
            
            with torch.amp.autocast(device_type="cuda" if DEVICE == "cuda" else "cpu"):
                logits = model(imgs)
                loss = combined_loss(logits, masks)
                
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            
            train_loss += loss.item() * imgs.size(0)
            pbar.set_postfix({'loss': float(loss.item())})
            
        avg_train = train_loss / len(train_loader.dataset)

        # ---- VALIDATE ----
        model.eval()
        val_dices = []
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
                logits = model(imgs)
                
                # Hard Dice Calculation for reporting
                preds = (torch.sigmoid(logits) > 0.5).float()
                inter = (preds * masks).sum(dim=(2,3))
                denom = (preds + masks).sum(dim=(2,3))
                val_dices.append(((2*inter + 1e-6)/(denom + 1e-6)).mean().item())
                
        val_dice = float(np.mean(val_dices))
        
        print(f"Epoch {epoch} loss={avg_train:.4f} val_dice={val_dice:.4f} lr={opt.param_groups[0]['lr']:.6f}")
        
        # ---- SAVE BEST & EARLY STOPPING ----
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save({'epoch': epoch, 'model_state': model.state_dict(), 'val_dice': best_val_dice}, CKPT_PATH)
            print(f"⭐ New best model saved -> {CKPT_PATH}")
            early_stop_counter = 0
        else:
            early_stop_counter += 1

        scheduler.step(val_dice)
        
        if early_stop_counter >= PATIENCE:
            print("⛔ Early stopping triggered")
            break

    print("\nTraining complete.")
    print(f"Best Dice: {best_val_dice:.4f}")

if __name__ == "__main__":
    main()