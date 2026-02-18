import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

FEATURES = "test_features.csv"
LABELS = "rfmid_predictions.csv"
MODEL = "xgb_model.json"

CLASS_NAMES = [
    "Heart Attack",
    "Mild Disease",
    "Moderate Disease",
    "Severe Disease"
]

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
lab = lab[["filename", "label"]]
lab["filename"] = lab["filename"].astype(str).apply(lambda x: x.split("/")[-1])
lab = lab.drop_duplicates("filename")
lab = lab.dropna(subset=["label"])


# ----------------------------------
# MERGE
# ----------------------------------
df["filename"] = df["filename"].astype(str).apply(lambda x: x.split("/")[-1])

df = df.merge(lab, on="filename", how="left")
df = df.dropna(subset=["label"])

print("After merge:", len(df))


# ----------------------------------
# PREPARE DATA
# ----------------------------------
feat_cols = [c for c in df.columns if c not in ("filename", "label")]

X = df[feat_cols].fillna(0).values
y = df["label"].astype(int).values

dtest = xgb.DMatrix(X, feature_names=feat_cols)


# ----------------------------------
# LOAD MODEL
# ----------------------------------
model = xgb.Booster()
model.load_model(MODEL)


# ----------------------------------
# PREDICT
# ----------------------------------
probs = model.predict(dtest)            # [N,4]
preds = np.argmax(probs, axis=1)


# ----------------------------------
# SAVE PREDICTIONS
# ----------------------------------
df["pred"] = preds

for i in range(4):
    df[f"prob_{i}"] = probs[:, i]

df.to_csv("xgb_val_predictions.csv", index=False)

print("\nSaved → xgb_val_predictions.csv")


# ----------------------------------
# METRICS
# ----------------------------------
acc = accuracy_score(y, preds)
print("\nAccuracy:", acc)

print("\nConfusion Matrix:\n")
print(confusion_matrix(y, preds, labels=[0,1,2,3]))

print("\nClassification Report:\n")
print(classification_report(
    y,
    preds,
    labels=[0,1,2,3],           # ⭐ prevents crash
    target_names=CLASS_NAMES,
    zero_division=0
))


# ----------------------------------
# PER CLASS ACC
# ----------------------------------
print("\nPer-class accuracy:")
for i, name in enumerate(CLASS_NAMES):
    idx = np.where(y == i)[0]
    if len(idx) == 0:
        print(name, ": N/A")
    else:
        print(f"{name}: {(preds[idx] == i).mean():.3f}")

print("\nDone ✅")
