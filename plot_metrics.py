import matplotlib.pyplot as plt
import seaborn as sns

# Your exact training logs extracted from your terminal!
epochs = list(range(1, 31))

# Training Data
train_loss = [0.0420, 0.0335, 0.0283, 0.0277, 0.0274, 0.0231, 0.0226, 0.0190, 0.0180, 0.0182, 0.0171, 0.0138, 0.0104, 0.0091, 0.0081, 0.0095, 0.0072, 0.0078, 0.0064, 0.0066, 0.0057, 0.0049, 0.0053, 0.0048, 0.0055, 0.0048, 0.0047, 0.0040, 0.0037, 0.0040]
train_acc = [0.7307, 0.8083, 0.8323, 0.8396, 0.8380, 0.8828, 0.8714, 0.8979, 0.9135, 0.9042, 0.9099, 0.9370, 0.9490, 0.9583, 0.9568, 0.9589, 0.9661, 0.9604, 0.9661, 0.9656, 0.9677, 0.9771, 0.9745, 0.9792, 0.9812, 0.9781, 0.9792, 0.9807, 0.9828, 0.9828]

# Validation Data
val_loss = [0.1092, 0.0272, 0.0256, 0.0342, 0.0246, 0.0276, 0.0241, 0.0267, 0.0339, 0.0300, 0.0388, 0.0377, 0.0360, 0.0409, 0.0510, 0.0433, 0.0453, 0.0429, 0.0466, 0.0457, 0.0460, 0.0486, 0.0469, 0.0530, 0.0504, 0.0537, 0.0494, 0.0498, 0.0504, 0.0555]
val_acc = [0.7937, 0.8219, 0.8625, 0.7625, 0.8438, 0.8000, 0.8609, 0.8547, 0.8688, 0.8500, 0.8562, 0.8516, 0.8703, 0.8625, 0.8781, 0.8656, 0.8781, 0.8641, 0.8672, 0.8703, 0.8719, 0.8812, 0.8781, 0.8859, 0.8766, 0.8797, 0.8734, 0.8719, 0.8703, 0.8781]

# Set professional plotting style
sns.set_style("whitegrid")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Loss Curve
ax1.plot(epochs, train_loss, label='Training Loss', color='blue', linewidth=2)
ax1.plot(epochs, val_loss, label='Validation Loss', color='red', linewidth=2)
ax1.axvline(x=7, color='grey', linestyle='--', label='Best Model Saved (Epoch 7)') # Epoch 7 had lowest Val Loss (0.0241)
ax1.set_title('Model Loss Over Epochs', fontsize=14)
ax1.set_xlabel('Epoch', fontsize=12)
ax1.set_ylabel('Binary Focal Loss', fontsize=12)
ax1.legend()

# Plot 2: Accuracy Curve
ax2.plot(epochs, train_acc, label='Training Accuracy', color='blue', linewidth=2)
ax2.plot(epochs, val_acc, label='Validation Accuracy', color='green', linewidth=2)
ax2.set_title('Model Accuracy Over Epochs', fontsize=14)
ax2.set_xlabel('Epoch', fontsize=12)
ax2.set_ylabel('Accuracy', fontsize=12)
ax2.legend()

plt.tight_layout()
plt.savefig('training_validation_curves.png', dpi=300)
print("📸 Saved 'training_validation_curves.png'")