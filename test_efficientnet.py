import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, mean_squared_error

# Import your corrected dataset class
from train_efficientnet import DeepFundusDataset, BEST_WEIGHTS, DEVICE, BATCH_SIZE

def main():
    print(f"Device: {DEVICE}")
    
    # 1. Load Trained EfficientNet
    model = models.efficientnet_b3(weights=None)
    in_feat = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_feat, 1))
    
    if not os.path.exists(BEST_WEIGHTS):
        raise FileNotFoundError("EfficientNet weights not found. Let train_efficientnet.py finish first!")
        
    model.load_state_dict(torch.load(BEST_WEIGHTS, map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE)
    model.eval()

    # 2. Prepare the Testing Set
    val_t = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    
    test_loader = DataLoader(DeepFundusDataset("Testing_Set", transform=val_t), batch_size=BATCH_SIZE, shuffle=False)

    # 3. Take the Final Exam with TTA (Test-Time Augmentation)
    print("\n--- Evaluating Pure EfficientNet with TTA ---")
    ys, ps = [], []
    
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Testing with TTA"):
            imgs = imgs.to(DEVICE)
            
            # Generate 4 variations of the batch in memory
            imgs_orig = imgs
            imgs_hflip = torch.flip(imgs, dims=[3])         # Horizontal flip
            imgs_vflip = torch.flip(imgs, dims=[2])         # Vertical flip
            imgs_rot = torch.rot90(imgs, k=1, dims=[2, 3])  # 90 degree rotation
            
            with torch.amp.autocast(device_type="cuda" if DEVICE == "cuda" else "cpu"):
                # Get probabilities for all 4 variations
                p1 = torch.sigmoid(model(imgs_orig).squeeze(1))
                p2 = torch.sigmoid(model(imgs_hflip).squeeze(1))
                p3 = torch.sigmoid(model(imgs_vflip).squeeze(1))
                p4 = torch.sigmoid(model(imgs_rot).squeeze(1))
                
                # Average the predictions to get the ultimate clinical consensus
                p_avg = (p1 + p2 + p3 + p4) / 4.0
                
            ys.extend(labels.numpy())
            ps.extend(p_avg.cpu().numpy())

    # 4. Calculate Final Metrics
    y_test = np.array(ys)
    probs_test = np.array(ps)
    preds_test = (probs_test >= 0.40).astype(int)

    test_acc = accuracy_score(y_test, preds_test)
    test_auc = roc_auc_score(y_test, probs_test)
    mse = mean_squared_error(y_test, probs_test)
    cm = confusion_matrix(y_test, preds_test)

    print(f"\n✅ TTA EFFICIENTNET TESTING ACCURACY: {test_acc:.4f} ({(test_acc*100):.2f}%)")
    print(f"✅ TTA EFFICIENTNET TESTING AUC:      {test_auc:.4f}")
    print(f"✅ TTA MEAN SQUARED ERROR (MSE):      {mse:.4f}")
    print("\nConfusion Matrix:\n", cm)

if __name__ == "__main__":
    main()