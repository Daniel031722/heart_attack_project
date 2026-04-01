import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from tqdm import tqdm
import xgboost as xgb
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Import the corrected dataset class from your training script
from train_efficientnet import DeepFundusDataset, BEST_WEIGHTS, DEVICE, BATCH_SIZE

# =========================================
# ⭐ FEATURE EXTRACTION
# =========================================
def extract_features(model, dataloader, desc):
    features_list, labels_list = [], []
    with torch.no_grad():
        for imgs, labels in tqdm(dataloader, desc=desc):
            imgs = imgs.to(DEVICE)
            # The Identity layer causes the model to output the raw 1536 feature vector
            deep_features = model(imgs) 
            features_list.append(deep_features.cpu().numpy())
            labels_list.append(labels.numpy())
            
    return np.vstack(features_list), np.concatenate(labels_list)

def main():
    print(f"Device: {DEVICE}")
    
    # 1. Load Trained EfficientNet
    model = models.efficientnet_b3(weights=None)
    in_feat = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_feat, 1))
    
    if not os.path.exists(BEST_WEIGHTS):
        raise FileNotFoundError("EfficientNet weights not found. Let train_efficientnet.py finish first!")
        
    model.load_state_dict(torch.load(BEST_WEIGHTS, map_location=DEVICE, weights_only=True))
    
    # Remove final classification layer to act strictly as a feature extractor
    model.classifier = nn.Identity() 
    model = model.to(DEVICE)
    model.eval()

    # 2. Extract Deep Features
    val_t = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    
    print("\n--- Extracting Deep Features ---")
    train_loader = DataLoader(DeepFundusDataset("Training_Set", transform=val_t), batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(DeepFundusDataset("Validation_Set", transform=val_t), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(DeepFundusDataset("Testing_Set", transform=val_t), batch_size=BATCH_SIZE, shuffle=False)
    
    X_train, y_train = extract_features(model, train_loader, "Training Set")
    X_val, y_val = extract_features(model, val_loader, "Validation Set")
    X_test, y_test = extract_features(model, test_loader, "Testing Set")

    # Standardize deep features (fit on training data only to prevent leakage)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # 3. Train XGBoost on Deep Features
    print("\n--- Training Final Deep-XGBoost Classifier ---")
    dtrain = xgb.DMatrix(X_train_s, label=y_train)
    dval = xgb.DMatrix(X_val_s, label=y_val)
    dtest = xgb.DMatrix(X_test_s, label=y_test)
    
    scale_pos_weight = (np.sum(y_train == 0) / np.sum(y_train == 1)) if np.sum(y_train == 1) > 0 else 1.0
    
    params = {
        "objective": "binary:logistic", "eval_metric": "auc", 
        "eta": 0.05, "max_depth": 4, "seed": 42,
        "scale_pos_weight": scale_pos_weight
    }
    
    # Train using the Validation Set to stop early if it stops learning
    bst = xgb.train(params, dtrain, num_boost_round=500, evals=[(dval, "val")], early_stopping_rounds=25, verbose_eval=False)

    # =========================================
    # ⭐ FINAL EVALUATION & GENERALIZATION GAP
    # =========================================
    print("\n--- Evaluating Deep Generalization Gap ---")
    
    # Predict on Training Set
    probs_train = bst.predict(dtrain)
    preds_train = (probs_train >= 0.5).astype(int)
    train_acc = accuracy_score(y_train, preds_train)

    # Predict on Testing Set
    probs_test = bst.predict(dtest)
    preds_test = (probs_test >= 0.5).astype(int)
    test_acc = accuracy_score(y_test, preds_test)
    test_auc = roc_auc_score(y_test, probs_test)
    cm = confusion_matrix(y_test, preds_test)
    
    # Calculate Generalization Gap
    gap = train_acc - test_acc

    print(f"Training Accuracy: {train_acc:.4f} ({(train_acc*100):.2f}%)")
    print(f"Testing Accuracy:  {test_acc:.4f} ({(test_acc*100):.2f}%)")
    print(f"Generalization Gap: {gap:.4f} ({(gap*100):.2f}%)")
    
    if gap > 0.15:
        print("⚠️ Notice: A gap larger than 15% indicates the model may be overfitting.")
    elif gap < 0:
        print("✅ Notice: Negative gap means testing performed slightly better than training.")
    else:
        print("✅ Notice: The gap is small, indicating strong generalization to unseen data.")

    print(f"\n✅ FINAL DEEP TESTING ACCURACY: {test_acc:.4f}")
    print(f"✅ FINAL DEEP TESTING AUC:      {test_auc:.4f}")
    print("\nConfusion Matrix:\n", cm)

if __name__ == "__main__":
    main()