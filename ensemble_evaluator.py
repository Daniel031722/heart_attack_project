import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

print("🤝 Initializing K-Nearest Neighbors + EfficientNet Ensemble...")

# 1. Load the Tabular Features we just extracted
train_df = pd.read_csv("tabular_features_train.csv")
test_df = pd.read_csv("tabular_features_test.csv")

# ⭐ THE FIX: Replace any NaN (Not a Number) math errors with 0.0
train_df = train_df.fillna(0.0)
test_df = test_df.fillna(0.0)

# 2. Define our Feature Columns
feature_cols = ['area_frac', 'fractal_dim', 'tortuosity']

X_train = train_df[feature_cols].values
y_train = train_df['label'].values

X_test = test_df[feature_cols].values
y_test = test_df['label'].values

# Standardize the features (Crucial for KNN so distance is measured equally)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Train the KNN Classifier
print("🧠 Training KNN on Geometric Features...")
# k=5 is a standard starting point for nearest neighbors
knn = KNeighborsClassifier(n_neighbors=5, weights='distance')
knn.fit(X_train_scaled, y_train)

# Get KNN Probabilities for the test set
# [:, 1] gets the probability of the image being Class 1 (At Risk)
knn_probs = knn.predict_proba(X_test_scaled)[:, 1] 

# 4. Load the Deep Learning Predictions
print("🤖 Loading EfficientNet Predictions...")
dl_df = pd.read_csv("efficientnet_final_test_predictions.csv")

# We need to ensure the files line up perfectly
test_df = test_df.merge(dl_df, on="filename", how="inner")

# Re-align probabilities with the merged dataframe
X_test_aligned = scaler.transform(test_df[feature_cols].values)
knn_probs_aligned = knn.predict_proba(X_test_aligned)[:, 1]

# 5. THE ENSEMBLE FUSION (Averaging the brains)
# EfficientNet outputs a strict 1 or 0 in your CSV, so we use that as a 1.0 or 0.0 probability
dl_probs = test_df['pred_label'].values.astype(float)

print("⚖️ Fusing Deep Learning with Mathematical Logic...")
# We give Deep Learning 70% of the vote, and KNN 30% of the vote
final_probs = (dl_probs * 0.7) + (knn_probs_aligned * 0.3)

# If the combined vote is greater than 0.5, it is At Risk
final_preds = (final_probs > 0.5).astype(int)
true_labels = test_df['label'].values

# 6. Final Report
print("\n" + "="*50)
print("🏆 FINAL ENSEMBLE CLASSIFICATION REPORT")
print("="*50)

acc = accuracy_score(true_labels, final_preds)
print(f"Overall Ensemble Testing Accuracy: {acc:.4f}\n")
print(classification_report(true_labels, final_preds, target_names=["Healthy", "At Risk"], digits=4))

# Confusion Matrix
cm = confusion_matrix(true_labels, final_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', 
            xticklabels=["Pred Healthy", "Pred At Risk"], 
            yticklabels=["Actual Healthy", "Actual At Risk"])
plt.title('Ensemble (EfficientNet + KNN) Confusion Matrix')
plt.tight_layout()
plt.savefig('ensemble_confusion_matrix.png')
print("📸 Saved 'ensemble_confusion_matrix.png'")