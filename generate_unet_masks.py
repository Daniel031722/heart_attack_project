import os
import cv2
import numpy as np
import torch
from tqdm import tqdm

# Import the exact model architecture used in your updated train_unet.py
from model import UNetSmall 

# =========================================
# ⭐ CONFIGURATION
# =========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Point to the newly trained weights
WEIGHTS = "checkpoints/unet_pseudo_best.pth"  
IMG_SIZE = 384  # Must match training size

# The folders containing your 1920 train, 640 val, and 640 test images
SETS = [
    "data/Training_Set",
    "data/Validation_Set",
    "data/Testing_Set"
]

OUT_ROOT = "rfmid_unet_masks"

# =========================================
# ⭐ PREPROCESSING (Matches Training Exactly)
# =========================================
def preprocess_raw_image_cv2(img_bgr, out_size=(IMG_SIZE, IMG_SIZE), apply_clahe=True, blur_ksize=(5,5)):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    # 1. Apply CLAHE in LAB color space
    if apply_clahe:
        lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l2 = clahe.apply(l)
        lab = cv2.merge((l2,a,b))
        img_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
    # 2. Apply Gaussian Blur
    if blur_ksize is not None:
        img_rgb = cv2.GaussianBlur(img_rgb, blur_ksize, 0)
        
    # 3. Resize to model input size
    img_rgb = cv2.resize(img_rgb, out_size, interpolation=cv2.INTER_AREA)
    return img_rgb


def main():
    print(f"Device: {DEVICE}")
    
    # Load Model with the increased capacity (base_c=64)
    model = UNetSmall(n_channels=3, n_classes=1, base_c=64).to(DEVICE)
    
    if not os.path.exists(WEIGHTS):
        raise FileNotFoundError(f"Weights not found at {WEIGHTS}. Please complete training first.")
        
    # Safely load state dict
    checkpoint = torch.load(WEIGHTS, map_location=DEVICE, weights_only=True)
    if 'model_state' in checkpoint:
        model.load_state_dict(checkpoint['model_state'])
    else:
        model.load_state_dict(checkpoint)
        
    model.eval()

    # =========================================
    # ⭐ INFERENCE LOOP
    # =========================================
    for folder in SETS:
        if not os.path.exists(folder):
            print(f"\nSkipping {folder}, directory not found.")
            continue
            
        out_dir = os.path.join(OUT_ROOT, os.path.basename(folder))
        os.makedirs(out_dir, exist_ok=True)

        files = [f for f in os.listdir(folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        print(f"\nProcessing: {folder} ({len(files)} images)")

        for f in tqdm(files):
            path = os.path.join(folder, f)
            orig = cv2.imread(path)
            if orig is None: 
                continue
                
            # Keep original dimensions for later resizing
            H, W = orig.shape[:2]

            # 1. Preprocess exactly like training
            inp = preprocess_raw_image_cv2(orig, out_size=(IMG_SIZE, IMG_SIZE))

            # 2. Normalize exactly like training (mean=0.5, std=0.5)
            inp_t = (inp.astype('float32') / 255.0 - 0.5) / 0.5
            inp_t = np.transpose(inp_t, (2, 0, 1))[None, ...]
            tensor = torch.from_numpy(inp_t).to(DEVICE).float()

            # 3. Predict using mixed precision for speed
            with torch.no_grad():
                with torch.amp.autocast(device_type="cuda" if DEVICE == "cuda" else "cpu"):
                    logits = model(tensor)
                prob = torch.sigmoid(logits).squeeze().cpu().numpy()

            # 4. Threshold (0.5) and Resize back to the original image shape
            mask = (prob > 0.5).astype('uint8') * 255
            mask_big = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)

            # 5. Refinement: Remove tiny noise (Area < 50 pixels)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_big, 8)
            clean_mask = np.zeros_like(mask_big)

            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_AREA] > 50:
                    clean_mask[labels == i] = 255

            # Save the final mask
            cv2.imwrite(os.path.join(out_dir, f), clean_mask)

    print("\n✅ All refined masks generated successfully!")

if __name__ == "__main__":
    main()