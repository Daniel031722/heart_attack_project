import os
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# =========================================
# ⭐ CONFIGURATION
# =========================================
FEATURES_CSV = "vascular_features_unet.csv"
OUT_MODEL = "xgb_model.json"
OUT_REPORT = "xgb_testing_report.txt"

def main():
    print("--- Loading Extracted Features ---")
    df = pd.read_csv(FEATURES_CSV)
    
    # Load original labels directly to prevent ID overlap
    train_labels = pd.read_csv("a. RFMiD_Training_Labels.csv")
    val_labels = pd.read_csv("b. RFMiD_Validation_Labels.csv")
    test_labels = pd.read_csv("c. RFMiD_Testing_Labels.csv")
    
    # Helper function to safely match the exact label
    def get_correct_label(row):
        # Extract the pure number (e.g., "1.png" -> 1)
        idx = int(str(row['filename']).replace('.png', '').replace('.jpg', ''))
        split = row['dataset_split']
        
        try:
            if split == 'Training_Set':
                return train_labels[train_labels['ID'] == idx]['Disease_Risk'].values[0]
            elif split == 'Validation_Set':
                return val_labels[val_labels['ID'] == idx]['Disease_Risk'].values[0]
            elif split == 'Testing_Set':
                return test_labels[test_labels['ID'] == idx]['Disease_Risk'].values[0]
        except IndexError:
            pass
        return np.nan

    # Apply the matching logic
    df['label'] = df.apply(get_correct_label, axis=1)
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)

    # Split Data Safely
    train_df = df[df['dataset_split'] == 'Training_Set']
    val_df = df[df['dataset_split'] == 'Validation_Set']
    test_df = df[df['dataset_split'] == 'Testing_Set']
    
    print(f"Corrected Sizes -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

    # Prepare Feature Matrices
    feat_cols = [c for c in df.columns if c not in ('filename', 'dataset_split', 'label')]
    X_train, y_train = train_df[feat_cols].fillna(0).values, train_df['label'].values
    X_val, y_val = val_df[feat_cols].fillna(0).values, val_df['label'].values
    X_test, y_test = test_df[feat_cols].fillna(0).values, test_df['label'].values

    # Standardize scale
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    # Train XGBoost
    print("\n--- Training XGBoost Classifier ---")
    dtrain = xgb.DMatrix(X_train_s, label=y_train, feature_names=feat_cols)
    dval = xgb.DMatrix(X_val_s, label=y_val, feature_names=feat_cols)
    dtest = xgb.DMatrix(X_test_s, label=y_test, feature_names=feat_cols)
    
    scale_pos_weight = (np.sum(y_train == 0) / np.sum(y_train == 1)) if np.sum(y_train == 1) > 0 else 1.0
    
    params = {
        "objective": "binary:logistic", "eval_metric": "auc", 
        "eta": 0.05, "max_depth": 4, "seed": 42, "scale_pos_weight": scale_pos_weight
    }
    
    bst = xgb.train(params, dtrain, num_boost_round=500, evals=[(dval, "val")], early_stopping_rounds=25, verbose_eval=False)
    bst.save_model(OUT_MODEL)

    # Final Evaluation
    print("\n--- Evaluating on Official Testing Set ---")
    probs = bst.predict(dtest)
    preds = (probs >= 0.5).astype(int)
    
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    cm = confusion_matrix(y_test, preds)

    print(f"✅ FINAL TESTING ACCURACY: {acc:.4f} ({(acc*100):.2f}%)")
    print(f"✅ FINAL TESTING AUC:      {auc:.4f}")
    print("\nConfusion Matrix:\n", cm)

if __name__ == "__main__":
    main()