import os
import cv2
import torch
import numpy as np
from tqdm import tqdm
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ==========================================
# 1. Configuration & Paths
# ==========================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_WEIGHTS = "checkpoints/unet_best_advanced.pth"
THRESHOLD = 0.5  

# Raw Input Data
INPUT_DIRS = {
    "train": "data/Training_Set",
    "val": "data/Validation_Set",
    "test": "data/Testing_Set"
}

# Where the Final Binary Masks will go
OUTPUT_DIRS = {
    "train": "unet_masks/train",
    "val": "unet_masks/val",
    "test": "unet_masks/test"
}

# ==========================================
# 2. Load the Winning Model
# ==========================================
print(f"🧠 Loading the 0.8702 Dice U-Net on {DEVICE}...")
model = smp.Unet(
    encoder_name="efficientnet-b0", 
    encoder_weights=None, # Set to None because we are loading our own trained weights!
    in_channels=3, 
    classes=1
)
model.load_state_dict(torch.load(MODEL_WEIGHTS, weights_only=True))
model.to(DEVICE)
model.eval()

# We only need Resize and ToTensor for inference
transform = A.Compose([
    A.Resize(384, 384),
    ToTensorV2()
])

# ==========================================
# 3. Binary Mask Generation Processing
# ==========================================
def process_folder(input_dir, output_dir, split_name):
    os.makedirs(output_dir, exist_ok=True)
    
    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not image_files:
        return

    print(f"\n🎨 Generating pure masks for {split_name} set ({len(image_files)} images)...")
    
    with torch.no_grad():
        for img_name in tqdm(image_files):
            img_path = os.path.join(input_dir, img_name)
            
            # 1. Read Original Image
            orig_img = cv2.imread(img_path)
            if orig_img is None: continue
            
            orig_h, orig_w = orig_img.shape[:2]
            
            # 2. Preprocess for U-Net
            img_rgb = cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB)
            img_norm = img_rgb.astype(np.float32) / 255.0
            
            tensor_img = transform(image=img_norm)['image'].unsqueeze(0).to(DEVICE)
            
            # 3. Predict the Mask
            pred_logit = model(tensor_img)
            pred_prob = torch.sigmoid(pred_logit).squeeze().cpu().numpy()
            
            # 4. Resize mask back to Original Image Dimensions
            mask_resized = cv2.resize(pred_prob, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
            
            # Multiply by 255 to make the vessels pure white (255) instead of just 1
            binary_mask = (mask_resized > THRESHOLD).astype(np.uint8) * 255
            
            # 5. Save the Pure Binary Mask
            # Note: We save as .png to prevent JPEG compression from blurring the crisp vessels
            save_name = os.path.splitext(img_name)[0] + ".png"
            save_path = os.path.join(output_dir, save_name)
            cv2.imwrite(save_path, binary_mask)

# ==========================================
# Main Execution
# ==========================================
if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        if os.path.exists(INPUT_DIRS[split]):
            process_folder(INPUT_DIRS[split], OUTPUT_DIRS[split], split)
            
    print("\n🎉 masks generated successfully.")