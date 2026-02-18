import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import classification_report, accuracy_score

FEATURES = "train_features.csv"
LABELS = "rfmid_predictions.csv"
MODEL = "xgb_model.json"

# ----------------------------------
# LOAD FEATURES
# ----------------------------------
df = pd.read_csv(FEATURES)
print("Feature samples:", len(df))


# ----------------------------------
# LOAD LABELS
# ----------------------------------
lab = pd.read_csv(LABELS)

lab = lab.rename(columns={
    "Image_Name": "filename",
    "Predicted_Class": "label_text"
})

CLASS_MAP = {
    "heart attack": 0,
    "mild disease": 1,
    "moderate disease": 2,
    "severe disease": 3
}

lab["label"] = lab["label_text"].str.lower().map(CLASS_MAP)

# keep only needed columns
lab = lab[["filename", "label"]]

# 🔥 IMPORTANT FIXES
lab["filename"] = lab["filename"].astype(str)
lab = lab.drop_duplicates("filename")   # remove repeated labels
lab = lab.dropna(subset=["label"])      # remove missing mappings

print("Unique labels:", len(lab))


# ----------------------------------
# MERGE
# ----------------------------------
df["filename"] = df["filename"].astype(str)

# left merge → then remove missing
df = df.merge(lab, on="filename", how="left")
df = df.dropna(subset=["label"])

print("After merge:", len(df))


# ----------------------------------
# PREPARE DATA
# ----------------------------------
feat_cols = [c for c in df.columns if c not in ("filename", "label")]

X = df[feat_cols].fillna(0).values
y = df["label"].astype(int).values


# ----------------------------------
# BUILD MATRIX
# ----------------------------------
dtrain = xgb.DMatrix(X, label=y, feature_names=feat_cols)

params = {
    "objective": "multi:softprob",
    "num_class": 4,
    "eval_metric": "mlogloss",
    "eta": 0.05,
    "max_depth": 4,
    "seed": 42,
}


# ----------------------------------
# TRAIN
# ----------------------------------
print("Training XGBoost...")

model = xgb.train(
    params,
    dtrain,
    num_boost_round=300,
)


# ----------------------------------
# TRAIN PERFORMANCE
# ----------------------------------
pred = model.predict(dtrain)
pred_class = np.argmax(pred, axis=1)

print("\nTrain Accuracy:", accuracy_score(y, pred_class))
print(classification_report(y, pred_class))


# ----------------------------------
# SAVE
# ----------------------------------
model.save_model(MODEL)
print("\nModel saved →", MODEL)
