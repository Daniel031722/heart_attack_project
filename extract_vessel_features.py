import os
import cv2
import numpy as np
import pandas as pd
from skimage.morphology import skeletonize
from tqdm import tqdm

# Paths
MASK_DIRS = {
    "train": "unet_masks/train",
    "test": "unet_masks/test"
}
LABEL_PATHS = {
    "train": "a. RFMiD_Training_Labels.csv",
    "test": "c. RFMiD_Testing_Labels.csv"
}

def box_counting_fractal_dimension(Z):
    """Calculates the fractal dimension of a binary image using the box-counting method."""
    assert(len(Z.shape) == 2)
    def get_count(Z, k):
        S = np.add.reduceat(np.add.reduceat(Z, np.arange(0, Z.shape[0], k), axis=0),
                               np.arange(0, Z.shape[1], k), axis=1)
        return len(np.where((S > 0) & (S < k*k))[0])
    
    Z = (Z > 0)
    p = min(Z.shape)
    n = 2**np.floor(np.log(p)/np.log(2))
    n = int(np.log(n)/np.log(2))
    sizes = 2**np.arange(n, 1, -1)
    counts = [get_count(Z, size) for size in sizes]
    coeffs = np.polyfit(np.log(sizes), np.log(counts), 1)
    return -coeffs[0] # Fractal Dimension

def extract_features(mask_path):
    img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if img is None: return None
    
    img = cv2.resize(img, (300, 300))
    binary = (img > 127).astype(np.uint8)
    
    # 1. Vessel Area Fraction (Density)
    total_pixels = binary.size
    vessel_pixels = np.sum(binary)
    area_frac = vessel_pixels / total_pixels
    
    # 2. Skeletonization (reduces vessels to 1-pixel wide lines)
    skeleton = skeletonize(binary)
    
    # 3. Fractal Dimension (Complexity of the branching)
    try:
        fractal_dim = box_counting_fractal_dimension(skeleton)
    except:
        fractal_dim = 0.0
        
    # 4. Simple Tortuosity Proxy (Perimeter to Area ratio of skeleton vs thick vessels)
    # Highly tortuous vessels will have a longer skeleton relative to their total area
    skeleton_length = np.sum(skeleton)
    tortuosity = skeleton_length / (vessel_pixels + 1e-6) 
    
    return {
        "area_frac": area_frac,
        "fractal_dim": fractal_dim,
        "tortuosity": tortuosity
    }

def process_dataset(split_name):
    print(f"🧮 Extracting Mathematical Features for {split_name}...")
    labels_df = pd.read_csv(LABEL_PATHS[split_name])
    mask_dir = MASK_DIRS[split_name]
    
    features_list = []
    
    for idx, row in tqdm(labels_df.iterrows(), total=len(labels_df)):
        img_name = str(row.iloc[0])
        if not img_name.endswith('.png'):
            img_name = os.path.splitext(img_name)[0] + '.png'
            
        label = int(row.iloc[1])
        mask_path = os.path.join(mask_dir, img_name)
        
        if os.path.exists(mask_path):
            feats = extract_features(mask_path)
            if feats:
                feats['filename'] = img_name
                feats['label'] = label
                features_list.append(feats)
                
    df_out = pd.DataFrame(features_list)
    out_name = f"tabular_features_{split_name}.csv"
    df_out.to_csv(out_name, index=False)
    print(f"✅ Saved to {out_name}")

if __name__ == "__main__":
    process_dataset("train")
    process_dataset("test")