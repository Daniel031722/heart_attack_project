import os
import cv2
import numpy as np
from skimage.filters import frangi
from tqdm import tqdm

# ==========================================
# Configuration & Paths
# ==========================================
# Point this to your raw testing images
INPUT_DIR = "data/Testing_Set"

# Point this to where you want the generated Frangi masks saved
OUTPUT_DIR = "pseudo_masks/test"

# ==========================================
# The Mathematical Pipeline
# ==========================================
def create_frangi_mask(img_path):
    """
    Executes the exact preprocessing pipeline from the project report:
    LAB -> CLAHE -> Gaussian Blur -> Frangi -> Otsu
    """
    # 1. Read Image
    img = cv2.imread(img_path)
    if img is None:
        return None

    # 2. Illumination Normalization (LAB Color Space + CLAHE)
    # Convert to LAB color space
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    
    # Apply CLAHE to the L (Lightness) channel to reveal hidden capillaries
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_clahe = clahe.apply(l_channel)
    
    # Merge back and convert to Grayscale for filtering
    lab_merged = cv2.merge((l_clahe, a_channel, b_channel))
    bgr_clahe = cv2.cvtColor(lab_merged, cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(bgr_clahe, cv2.COLOR_BGR2GRAY)

    # 3. Noise Suppression
    # 5x5 Gaussian Blur to kill high-frequency digital camera noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 4. Silver-Standard Generation (Frangi Filter)
    # black_ridges=True because blood vessels are darker than the retinal background
    vessels = frangi(blurred, black_ridges=True)

    # Normalize the Frangi output to standard 8-bit image scale (0-255)
    vessels_normalized = cv2.normalize(vessels, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)

    # 5. Binarization (Otsu's Method)
    # Dynamically calculates the perfect statistical threshold to separate vessels from background
    _, binary_mask = cv2.threshold(vessels_normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return binary_mask

# ==========================================
# Main Execution Loop
# ==========================================
def main():
    # Create output directory if it doesn't exist
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Get all valid image files
    valid_extensions = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')
    image_files = [f for f in os.listdir(INPUT_DIR) if f.lower().endswith(valid_extensions)]
    
    if len(image_files) == 0:
        print(f"⚠️ No images found in {INPUT_DIR}")
        return

    print(f"🔬 Bootstrapping Frangi Masks for {len(image_files)} images...")
    
    for img_name in tqdm(image_files, desc="Processing Testing Set"):
        img_path = os.path.join(INPUT_DIR, img_name)
        
        # Run the pipeline
        final_mask = create_frangi_mask(img_path)
        
        if final_mask is not None:
            # Save the binary mask (always save masks as PNG to prevent compression artifacts)
            save_name = os.path.splitext(img_name)[0] + ".png"
            save_path = os.path.join(OUTPUT_DIR, save_name)
            cv2.imwrite(save_path, final_mask)

    print("\n🎉 All Frangi pseudo-masks generated successfully!")

if __name__ == "__main__":
    main()