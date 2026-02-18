import os
import cv2
import numpy as np
import torch
import argparse
from tqdm import tqdm

from model import UNet


# ==========================================================
# ARGUMENTS (IMPORTANT – no more hardcoding folders)
# ==========================================================
parser = argparse.ArgumentParser()
parser.add_argument("--input", type=str, required=True, help="Input image folder")
parser.add_argument("--output", type=str, required=True, help="Output mask folder")
parser.add_argument("--weights", type=str, default="checkpoints/best.pth")
args = parser.parse_args()

IMAGES_DIR = args.input
OUT_DIR = args.output
WEIGHTS = args.weights

os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", DEVICE)
print("Input folder:", IMAGES_DIR)
print("Output folder:", OUT_DIR)
print("Loading model...")

# ==========================================================
# LOAD MODEL
# ==========================================================
model = UNet().to(DEVICE)
model.load_state_dict(torch.load(WEIGHTS, map_location=DEVICE))
model.eval()

print("Model loaded.")
print("Generating masks...")


# ==========================================================
# SAME PREPROCESSING STYLE AS TRAINING
# ==========================================================
def enhance_retina(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)

    img = cv2.merge((l, a, b))
    img = cv2.cvtColor(img, cv2.COLOR_LAB2RGB)

    # mild sharpening
    blur = cv2.GaussianBlur(img, (0, 0), 1)
    img = cv2.addWeighted(img, 1.3, blur, -0.3, 0)

    return img


# ==========================================================
# STABLE REFINEMENT (LESS AGGRESSIVE)
# ==========================================================
def refine_prediction(pred):

    prob = torch.sigmoid(pred).cpu().numpy()[0, 0]

    # light amplification only
    prob = np.power(prob, 0.85)

    # stable threshold
    mask = (prob > 0.30).astype(np.uint8)

    # remove tiny noise
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask, connectivity=8
    )

    cleaned = np.zeros_like(mask)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > 50:   # balanced noise removal
            cleaned[labels == i] = 1

    # morphology
    kernel = np.ones((2, 2), np.uint8)

    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    return cleaned * 255


# ==========================================================
# INFERENCE LOOP
# ==========================================================
files = [
    f for f in os.listdir(IMAGES_DIR)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
]

for f in tqdm(files):

    path = os.path.join(IMAGES_DIR, f)

    img = cv2.imread(path)
    if img is None:
        continue

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (256, 256))

    img = enhance_retina(img)

    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))
    img = torch.tensor(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = model(img)

    mask = refine_prediction(pred).astype("uint8")

    cv2.imwrite(os.path.join(OUT_DIR, f), mask)

print("\nDone ✅")
print("Masks saved to:", OUT_DIR)
