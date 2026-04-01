import os
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from torchvision import models, transforms
from tqdm import tqdm
from sklearn.metrics import accuracy_score, roc_auc_score

# Import your fused dataset class and settings
from train_efficientnet import DeepFundusDataset, BEST_WEIGHTS, DEVICE, BATCH_SIZE

def main():
    print(f"Device: {DEVICE}")
    print("🚀 Extracting Metrics from the Training Set...")
    
    # 1. Load the Winning Fused EfficientNet
    model = models.efficientnet_b3(weights=None)
    in_feat = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_feat, 1))
    
    if not os.path.exists(BEST_WEIGHTS):
        raise FileNotFoundError("Fused weights not found! Run training first.")
        
    model.load_state_dict(torch.load(BEST_WEIGHTS, map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE)
    model.eval()

    # Use standard validation transforms (no random augmentations for grading)
    val_t = transforms.Compose([
        transforms.ToTensor(), 
        transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    
    # Load the pure TRAINING set
    train_ds = DeepFundusDataset("Training_Set", transform=val_t)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)

    # 2. Extract Probabilities
    ys, ps = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(train_loader, desc="Grading the Training Set"):
            imgs = imgs.to(DEVICE)
            with torch.amp.autocast(device_type="cuda" if DEVICE == "cuda" else "cpu"):
                probs = torch.sigmoid(model(imgs).squeeze(1))
                
            ys.extend(labels.cpu().numpy())
            ps.extend(probs.cpu().numpy())

    y_true = np.array(ys)
    probs = np.array(ps)
    
    # Calculate AUC
    auc = roc_auc_score(y_true, probs)
    
    # Calculate Accuracy at standard threshold (0.50)
    preds_50 = (probs >= 0.50).astype(int)
    acc_50 = accuracy_score(y_true, preds_50)
    
    # Calculate Accuracy at the chosen clinical threshold (0.15)
    preds_15 = (probs >= 0.15).astype(int)
    acc_15 = accuracy_score(y_true, preds_15)

    print("\n" + "="*50)
    print("🏆 FINAL TRAINING SET METRICS")
    print("="*50)
    print(f"Training AUC: {auc:.4f}")
    print(f"Training Accuracy (at Standard 0.50): {(acc_50 * 100):.2f}%")
    print(f"Training Accuracy (at Clinical 0.15): {(acc_15 * 100):.2f}%")
    print("="*50)

if __name__ == "__main__":
    main()