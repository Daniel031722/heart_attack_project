import os
import cv2
import numpy as np
import pandas as pd

# =========================================
# ⭐ CONFIGURATION
# =========================================
IMG_DIR = "data/Testing_Set"
MASK_DIR_1 = "rfmid_unet_masks/Testing_Set"
MASK_DIR_2 = "CVD_Risk_Prediction_Results/test_masks"
LABELS_CSV = "c. RFMiD_Testing_Labels.csv"
OUT_DIR = "presentation_images_fused"

def apply_mask_overlay(img_rgb, mask_gray, alpha=0.35):
    """Highlights the U-Net vessels in red over the original image."""
    mask_resized = cv2.resize(mask_gray, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    red_mask = np.zeros_like(img_rgb)
    red_mask[..., 0] = mask_resized  # Add U-Net mask to the Red channel
    blended = (img_rgb.astype(np.float32) * (1.0 - alpha) + red_mask.astype(np.float32) * alpha)
    return np.clip(blended, 0, 255).astype(np.uint8)

def main():
    print(f"--- Generating FUSED Presentation Overlays ---")
    os.makedirs(OUT_DIR, exist_ok=True)
    
    # 1. Load labels to find healthy vs diseased
    df = pd.read_csv(LABELS_CSV)
    healthy_ids = df[df['Disease_Risk'] == 0]['ID'].tolist()
    diseased_ids = df[df['Disease_Risk'] == 1]['ID'].tolist()
    
    # Pick the first 5 of each to generate
    selected_ids = healthy_ids[:5] + diseased_ids[:5]
    
    # 2. Process each image
    for idx in selected_ids:
        label = "Healthy" if idx in healthy_ids else "Diseased"
        fname = f"{idx}.png"
        
        img_path = os.path.join(IMG_DIR, fname)
        mask1_path = os.path.join(MASK_DIR_1, fname)
        mask2_path = os.path.join(MASK_DIR_2, fname)
        
        if not os.path.exists(img_path):
            print(f"⚠️ Skipping {fname} - Raw Image not found.")
            continue
            
        # Load raw image
        bgr = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        
        # Load Mask 1 (RFMiD U-Net)
        mask1 = cv2.imread(mask1_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(mask1_path) else np.zeros((img_rgb.shape[0], img_rgb.shape[1]), dtype=np.uint8)
        
        # Load Mask 2 (CVD Risk Results)
        mask2 = cv2.imread(mask2_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(mask2_path) else np.zeros((img_rgb.shape[0], img_rgb.shape[1]), dtype=np.uint8)
        
        # FUSE THE MASKS (Bitwise OR)
        mask1 = cv2.resize(mask1, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask2 = cv2.resize(mask2, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        fused_mask = cv2.bitwise_or(mask1, mask2)
        
        # Apply the red overlay
        overlay_rgb = apply_mask_overlay(img_rgb, fused_mask)
        
        # Convert back to BGR so OpenCV can save it correctly
        overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
        
        # Save to presentation folder
        out_name = f"{label}_Fused_Overlay_{fname}"
        out_path = os.path.join(OUT_DIR, out_name)
        cv2.imwrite(out_path, overlay_bgr)
        
        print(f"✅ Generated: {out_name}")
        
    print(f"\n🎉 Success! You can find your high-res fused images in the '{OUT_DIR}' folder.")

if __name__ == "__main__":
    main()