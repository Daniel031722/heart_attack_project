import os
import sys
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import models, transforms
import torch.nn as nn

# ---------------- CONFIG ----------------
MODEL_PATH = "efficientnet_b3_best.pth"
IMAGE_PATH = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
IMG_SIZE = 300
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# class names (ORDER MUST MATCH TRAINING)
CLASSES = [
    "Heart Attack",
    "Mild Disease",
    "Moderate Disease",
    "Severe Disease"
]

print("Device:", DEVICE)
print("Image:", IMAGE_PATH)

# ---------------- LOAD MODEL ----------------
model = models.efficientnet_b3(weights=None)
in_feat = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(in_feat, len(CLASSES))
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
])

# ---------------- READ IMAGE ----------------
bgr = cv2.imread(IMAGE_PATH)
if bgr is None:
    raise FileNotFoundError(IMAGE_PATH)

rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
img = Image.fromarray(rgb)

tensor = transform(img).unsqueeze(0).to(DEVICE)

# ---------------- PREDICT ----------------
with torch.no_grad():
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

pred_class = int(np.argmax(probs))

print("\nPrediction:")
print("Class:", CLASSES[pred_class])
print("Confidence:", round(float(probs[pred_class]), 4))

print("\nAll probabilities:")
for i, name in enumerate(CLASSES):
    print(f"{name}: {probs[i]:.4f}")
