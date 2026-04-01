import os
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score

# =========================================
# ⭐ CONFIGURATION
# =========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGES_ROOT = "data"
MASKS_ROOT_1 = "rfmid_unet_masks"
MASKS_ROOT_2 = "CVD_Risk_Prediction_Results"

IMG_SIZE = 300  # EfficientNet-B3 requires 300x300
BATCH_SIZE = 8  # Safe for RTX 3050 Ti
EPOCHS = 15
LR = 2e-4

os.makedirs("checkpoints", exist_ok=True)
BEST_WEIGHTS = "checkpoints/efficientnet_b3_best_fusion.pth"

# =========================================
# ⭐ DATASET & OVERLAY FUSION
# =========================================
def apply_mask_overlay(img_rgb, mask_gray, alpha=0.35):
    """Highlights the U-Net vessels in red over the original image."""
    mask_resized = cv2.resize(mask_gray, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    red_mask = np.zeros_like(img_rgb)
    red_mask[..., 0] = mask_resized  # Add to Red channel
    blended = (img_rgb.astype(np.float32) * (1.0 - alpha) + red_mask.astype(np.float32) * alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)

class DeepFundusDataset(Dataset):
    def __init__(self, split_name, transform=None):
        self.img_dir = os.path.join(IMAGES_ROOT, split_name)
        self.transform = transform
        
        # Folder 1 paths (Standard)
        self.mask_dir_1 = os.path.join(MASKS_ROOT_1, split_name)
        
        # Folder 2 paths (Requires mapping)
        folder2_map = {
            "Training_Set": "train_masks",
            "Validation_Set": "val_masks",
            "Testing_Set": "test_masks"
        }
        self.mask_dir_2 = os.path.join(MASKS_ROOT_2, folder2_map[split_name])
        
        # Safely load the EXACT label file for the current folder
        if split_name == "Training_Set":
            labels_df = pd.read_csv("a. RFMiD_Training_Labels.csv")
        elif split_name == "Validation_Set":
            labels_df = pd.read_csv("b. RFMiD_Validation_Labels.csv")
        elif split_name == "Testing_Set":
            labels_df = pd.read_csv("c. RFMiD_Testing_Labels.csv")
            
        labels_df['filename'] = labels_df['ID'].astype(str) + ".png"
        labels_df = labels_df.rename(columns={'Disease_Risk': 'label'})
        
        valid_files = [f for f in os.listdir(self.img_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        self.df = pd.DataFrame({"filename": valid_files}).merge(labels_df[['filename', 'label']], on="filename", how="inner")
        self.df['label'] = self.df['label'].astype(int)

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        fname = self.df.loc[idx, 'filename']
        label = self.df.loc[idx, 'label']
        
        # 1. Load Raw Image
        bgr = cv2.imread(os.path.join(self.img_dir, fname))
        img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        
        # 2. Load Mask 1 (RFMiD U-Net)
        mask1_path = os.path.join(self.mask_dir_1, fname)
        mask1 = cv2.imread(mask1_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(mask1_path) else np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
            
        # 3. Load Mask 2 (CVD Risk Results)
        mask2_path = os.path.join(self.mask_dir_2, fname)
        mask2 = cv2.imread(mask2_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(mask2_path) else np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

        # 4. FUSE THE MASKS (Bitwise OR takes the brightest pixels from both)
        if mask1 is not None and mask2 is not None:
            # Ensure they are the exact same size before fusing
            mask1 = cv2.resize(mask1, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
            mask2 = cv2.resize(mask2, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
            
            fused_mask = cv2.bitwise_or(mask1, mask2)
            img_rgb = apply_mask_overlay(img_rgb, fused_mask)
            
        img_pil = Image.fromarray(img_rgb)
        if self.transform:
            img_tensor = self.transform(img_pil)
            
        return img_tensor, torch.tensor(label, dtype=torch.float32)

# =========================================
# ⭐ ADVANCED LOSS FUNCTION
# =========================================
class BinaryFocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(BinaryFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        # Calculate standard BCE without reducing it
        bce_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        probs = torch.sigmoid(inputs)
        
        # Calculate the probability of the true class
        pt = torch.where(targets == 1, probs, 1 - probs)
        
        # Apply the alpha weighting for class imbalance
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        
        # Apply the focal modulating factor
        focal_loss = alpha_t * (1 - pt) ** self.gamma * bce_loss
        
        return focal_loss.mean()

# =========================================
# ⭐ MAIN TRAINING LOOP
# =========================================
def main():
    print(f"Device: {DEVICE}")
    print("🚀 Initializing Dual-Mask Fusion Pipeline...")
    
    # Transforms
    train_t = transforms.Compose([
        transforms.RandomHorizontalFlip(), transforms.RandomRotation(20),
        transforms.ToTensor(), transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    val_t = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    
    # Loaders (num_workers=0 for Windows)
    train_ds = DeepFundusDataset("Training_Set", transform=train_t)
    val_ds = DeepFundusDataset("Validation_Set", transform=val_t)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"Train images: {len(train_ds)} | Val images: {len(val_ds)}")

    # Model Setup
    model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)
    in_feat = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_feat, 1))
    model = model.to(DEVICE)
    
    # =========================================
    # ⭐ ADVANCED FOCAL LOSS ACTIVATION
    # =========================================
    train_labels = train_ds.df['label'].values
    num_zeros = np.sum(train_labels == 0)
    num_ones = np.sum(train_labels == 1)
    
    # Alpha is the weight for the positive class (1). 
    # To prioritize the rare 0s, alpha should be the ratio of 0s to the total.
    alpha_val = num_zeros / (num_zeros + num_ones)
    
    print(f"\n⚖️ Class Distribution -> Healthy (0): {num_zeros} | Diseased (1): {num_ones}")
    print(f"⚖️ Activating Focal Loss...")
    print(f"⚖️ Alpha (Imbalance Control): {alpha_val:.4f} | Gamma (Confidence Control): 2.0")
    
    criterion = BinaryFocalLoss(alpha=alpha_val, gamma=2.0).to(DEVICE)
    # =========================================

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    best_auc = 0.0
    
    print("\n--- Starting EfficientNet Training on Fused Masks ---")
    for epoch in range(1, EPOCHS+1):
        model.train()
        train_loss = 0
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type="cuda" if DEVICE == "cuda" else "cpu"):
                logits = model(imgs).squeeze(1)
                loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
            
        avg_loss = train_loss / len(train_ds)

        # Validation
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(DEVICE)
                probs = torch.sigmoid(model(imgs).squeeze(1)).cpu().numpy()
                ys.extend(labels.numpy()); ps.extend(probs)
                
        auc = roc_auc_score(ys, ps)
        preds = (np.array(ps) >= 0.5).astype(int)
        acc = accuracy_score(ys, preds)
        
        print(f"Epoch {epoch} | Loss: {avg_loss:.4f} | Val AUC: {auc:.4f} | Val Acc: {acc:.4f}")
        
        if auc > best_auc:
            best_auc = auc
            torch.save(model.state_dict(), BEST_WEIGHTS)
            print(f"⭐ New Best Fused Model Saved -> {BEST_WEIGHTS}")
            
        scheduler.step(auc)

    print(f"\n✅ Training Complete. Best Validation AUC: {best_auc:.4f}")

if __name__ == "__main__":
    main()