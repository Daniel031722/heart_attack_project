import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from tqdm import tqdm
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score

# Import your fused dataset class and settings
from train_efficientnet import DeepFundusDataset, BEST_WEIGHTS, DEVICE, BATCH_SIZE

def main():
    print(f"Device: {DEVICE}")
    print("🚀 Extracting Weighted Probabilities...")
    
    # 1. Load the Weighted Fused EfficientNet
    model = models.efficientnet_b3(weights=None)
    in_feat = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_feat, 1))
    
    if not os.path.exists(BEST_WEIGHTS):
        raise FileNotFoundError("Fused weights not found!")
        
    model.load_state_dict(torch.load(BEST_WEIGHTS, map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE)
    model.eval()

    val_t = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    
    test_loader = DataLoader(DeepFundusDataset("Testing_Set", transform=val_t), batch_size=BATCH_SIZE, shuffle=False)

    # 2. Extract Probabilities using TTA
    ys, ps = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Scanning Patients"):
            imgs = imgs.to(DEVICE)
            
            imgs_orig = imgs
            imgs_hflip = torch.flip(imgs, dims=[3])
            imgs_vflip = torch.flip(imgs, dims=[2])
            imgs_rot = torch.rot90(imgs, k=1, dims=[2, 3])
            
            with torch.amp.autocast(device_type="cuda" if DEVICE == "cuda" else "cpu"):
                p1 = torch.sigmoid(model(imgs_orig).squeeze(1))
                p2 = torch.sigmoid(model(imgs_hflip).squeeze(1))
                p3 = torch.sigmoid(model(imgs_vflip).squeeze(1))
                p4 = torch.sigmoid(model(imgs_rot).squeeze(1))
                p_avg = (p1 + p2 + p3 + p4) / 4.0
                
            ys.extend(labels.numpy())
            ps.extend(p_avg.cpu().numpy())

    y_test = np.array(ys)
    probs_test = np.array(ps)
    
    print(f"\n✅ Base AUC: {roc_auc_score(y_test, probs_test):.4f}")
    print("\n" + "="*50)
    print("🔍 CLINICAL THRESHOLD SWEEP")
    print("="*50)

    # 3. Sweep through heavily penalized thresholds
    thresholds_to_test = [0.50, 0.40, 0.30, 0.20, 0.15, 0.10, 0.05]
    
    for t in thresholds_to_test:
        preds = (probs_test >= t).astype(int)
        acc = accuracy_score(y_test, preds)
        cm = confusion_matrix(y_test, preds)
        
        false_negatives = cm[1][0]
        false_positives = cm[0][1]
        
        print(f"\nThreshold: {t:.2f} | Accuracy: {(acc*100):.2f}%")
        print(f"False Negatives (Missed Sick): {false_negatives}")
        print(f"False Positives (False Alarms): {false_positives}")
        print(f"Matrix:\n{cm}")

if __name__ == "__main__":
    main()