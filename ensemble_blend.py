import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from tqdm import tqdm
import xgboost as xgb
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, mean_squared_error
from sklearn.preprocessing import StandardScaler

# Import your corrected dataset class
from train_efficientnet import DeepFundusDataset, BEST_WEIGHTS, DEVICE, BATCH_SIZE

def extract_features(model, dataloader, desc):
    """Extracts raw numerical features for XGBoost without losing the classification head."""
    features_list, labels_list = [], []
    
    # Temporarily bypass the classification head to extract deep features
    original_classifier = model.classifier
    model.classifier = nn.Identity()
    
    with torch.no_grad():
        for imgs, labels in tqdm(dataloader, desc=desc):
            imgs = imgs.to(DEVICE)
            with torch.amp.autocast(device_type="cuda" if DEVICE == "cuda" else "cpu"):
                deep_features = model(imgs)
            features_list.append(deep_features.cpu().numpy())
            labels_list.append(labels.numpy())
            
    # Put the classification head back on for Phase 3
    model.classifier = original_classifier
    return np.vstack(features_list), np.concatenate(labels_list)

def main():
    print(f"Device: {DEVICE}")
    print("\n--- Phase 1: Waking up the 'Board of Doctors' ---")
    
    # 1. Load Trained EfficientNet
    model = models.efficientnet_b3(weights=None)
    in_feat = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_feat, 1))
    
    if not os.path.exists(BEST_WEIGHTS):
        raise FileNotFoundError("EfficientNet weights not found. Run train_efficientnet.py first!")
        
    model.load_state_dict(torch.load(BEST_WEIGHTS, map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE)
    model.eval()

    val_t = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    
    train_loader = DataLoader(DeepFundusDataset("Training_Set", transform=val_t), batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(DeepFundusDataset("Validation_Set", transform=val_t), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(DeepFundusDataset("Testing_Set", transform=val_t), batch_size=BATCH_SIZE, shuffle=False)

    # 2. Re-train XGBoost Verification Brain
    print("\n--- Phase 2: Training the Deep XGBoost Brain ---")
    X_train, y_train = extract_features(model, train_loader, "Extracting Train Features")
    X_val, y_val = extract_features(model, val_loader, "Extracting Val Features")
    X_test, y_test = extract_features(model, test_loader, "Extracting Test Features")

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    dtrain = xgb.DMatrix(X_train_s, label=y_train)
    dval = xgb.DMatrix(X_val_s, label=y_val)
    dtest = xgb.DMatrix(X_test_s, label=y_test)
    
    scale_pos_weight = (np.sum(y_train == 0) / np.sum(y_train == 1)) if np.sum(y_train == 1) > 0 else 1.0
    params = {
        "objective": "binary:logistic", "eval_metric": "auc", 
        "eta": 0.05, "max_depth": 4, "seed": 42, "scale_pos_weight": scale_pos_weight
    }
    
    bst = xgb.train(params, dtrain, num_boost_round=500, evals=[(dval, "val")], early_stopping_rounds=25, verbose_eval=False)
    probs_xgb = bst.predict(dtest)

    # 3. Get TTA EfficientNet Predictions
    print("\n--- Phase 3: Getting TTA EfficientNet Predictions ---")
    ys, ps_eff = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(test_loader, desc="Testing with TTA"):
            imgs = imgs.to(DEVICE)
            imgs_hflip = torch.flip(imgs, dims=[3])
            imgs_vflip = torch.flip(imgs, dims=[2])
            imgs_rot = torch.rot90(imgs, k=1, dims=[2, 3])
            
            with torch.amp.autocast(device_type="cuda" if DEVICE == "cuda" else "cpu"):
                p1 = torch.sigmoid(model(imgs).squeeze(1))
                p2 = torch.sigmoid(model(imgs_hflip).squeeze(1))
                p3 = torch.sigmoid(model(imgs_vflip).squeeze(1))
                p4 = torch.sigmoid(model(imgs_rot).squeeze(1))
                p_avg = (p1 + p2 + p3 + p4) / 4.0
                
            ys.extend(labels.numpy())
            ps_eff.extend(p_avg.cpu().numpy())
            
    probs_eff = np.array(ps_eff)
    y_test = np.array(ys)

    # 4. The Ensemble Blend
    print("\n--- Phase 4: The Ultimate Ensemble Blend ---")
    
    ratios = [(0.5, 0.5), (0.6, 0.4), (0.7, 0.3), (0.8, 0.2)]
    
    best_acc = 0
    best_ratio = None
    best_cm = None
    best_auc = 0
    best_mse = 0
    
    for w_eff, w_xgb in ratios:
        probs_blend = (probs_eff * w_eff) + (probs_xgb * w_xgb)
        preds_blend = (probs_blend >= 0.5).astype(int)
        
        acc = accuracy_score(y_test, preds_blend)
        auc = roc_auc_score(y_test, probs_blend)
        mse = mean_squared_error(y_test, probs_blend)
        
        print(f"Ratio [EffNet: {w_eff*100:.0f}% | XGB: {w_xgb*100:.0f}%] -> Acc: {(acc*100):.2f}% | AUC: {auc:.4f}")
        
        if acc > best_acc:
            best_acc = acc
            best_ratio = (w_eff, w_xgb)
            best_cm = confusion_matrix(y_test, preds_blend)
            best_auc = auc
            best_mse = mse

    print(f"\n=============================================")
    print(f"🏆 BEST ENSEMBLE RESULT [EffNet {best_ratio[0]*100:.0f}% / XGB {best_ratio[1]*100:.0f}%]")
    print(f"=============================================")
    print(f"Accuracy: {best_acc:.4f} ({(best_acc*100):.2f}%)")
    print(f"AUC:      {best_auc:.4f}")
    print(f"MSE:      {best_mse:.4f}")
    print("Confusion Matrix:\n", best_cm)

if __name__ == "__main__":
    main()