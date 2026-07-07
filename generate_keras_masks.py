import os
import cv2
import numpy as np
import tensorflow as tf
from tqdm import tqdm

# ==========================================
# Configuration & Paths
# ==========================================
THRESHOLD = 0.08  # Updated from Notebook
PATCH_SIZE = 256  # Sliding window patch size
STEP = 128        # Sliding window step size

MODEL_PATH = "checkpoints/best_model.keras"

# Define your input directories (where your raw images are)
INPUT_DIRS = {
    "train": "data/Training_Set",
    "val": "data/Validation_Set",
    "test": "data/Testing_Set"
}

# Define where you want the generated masks to be saved
OUTPUT_DIRS = {
    "train": "pseudo_masks/train",
    "val": "pseudo_masks/val",
    "test": "pseudo_masks/test"
}

# ==========================================
# Model Loading
# ==========================================
print(f"Loading Keras model from {MODEL_PATH}...")
try:
    # compile=False added to prevent custom metric loading errors
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Failed to load model: {e}")
    exit()

# ==========================================
# Processing Functions
# ==========================================
def preprocess_image(img_path):
    """Reads image, extracts green channel, applies CLAHE, and normalizes."""
    img = cv2.imread(img_path)
    if img is None:
        return None
        
    # Extract Green Channel (optimal for retinal vessel viewing)
    green = img[:, :, 1]
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    img_proc = clahe.apply(green)
    
    # Normalize to 0-1
    img_proc = img_proc / 255.0
    
    return img_proc

def predict_full_image(model, img, patch_size=256, step=128):
    """Generates prediction mask using sliding window patches."""
    h, w = img.shape

    output = np.zeros((h, w), dtype=np.float32)
    weight = np.zeros((h, w), dtype=np.float32)

    # Slide a patch_size window across the image
    for i in range(0, h - patch_size + 1, step):
        for j in range(0, w - patch_size + 1, step):

            patch = img[i:i+patch_size, j:j+patch_size]
            
            # Expand dims to (1, patch_size, patch_size, 1) for Keras input
            patch_input = np.expand_dims(patch, axis=(0, -1))
            pred = model.predict(patch_input, verbose=0)[0].squeeze()

            # Accumulate predictions and weights for blending overlapping areas
            output[i:i+patch_size, j:j+patch_size] += pred
            weight[i:i+patch_size, j:j+patch_size] += 1

    # Average the overlapping predictions
    return output / (weight + 1e-8)

def process_folder(input_dir, output_dir, split_name):
    """Reads images from input_dir, generates masks, and saves to output_dir."""
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all image files
    valid_extensions = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')
    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)]
    
    if len(image_files) == 0:
        print(f"⚠️ No images found in {input_dir}")
        return

    print(f"\nProcessing {split_name} set ({len(image_files)} images)...")
    
    for img_name in tqdm(image_files, desc=f"Generating {split_name} masks"):
        img_path = os.path.join(input_dir, img_name)
        
        # 1. Preprocess the image (CLAHE on Green Channel)
        img_proc = preprocess_image(img_path)
        if img_proc is None:
            continue
            
        # 2. Predict the mask using sliding window patch prediction
        pred_prob = predict_full_image(model, img_proc, patch_size=PATCH_SIZE, step=STEP)
        
        # 3. Threshold to make it purely binary (0 or 1)
        pred_binary = (pred_prob > THRESHOLD).astype(np.uint8)
        
        # 4. Scale to 255 for saving as an image
        final_mask = pred_binary * 255
        
        # 5. Save the mask
        save_name = os.path.splitext(img_name)[0] + ".png" # Save as PNG to avoid compression artifacts
        save_path = os.path.join(output_dir, save_name)
        cv2.imwrite(save_path, final_mask)

# ==========================================
# Main Execution
# ==========================================
if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        in_dir = INPUT_DIRS[split]
        out_dir = OUTPUT_DIRS[split]
        
        if os.path.exists(in_dir):
            process_folder(in_dir, out_dir, split)
        else:
            print(f"⚠️ Input directory not found: {in_dir}")
            
    print("\n🎉 All RA-UNet masks generated successfully!")