import pandas as pd
import os

# =========================================
# ⭐ CONFIGURATION (Update paths if needed)
# =========================================
TRAIN_CSV = "a. RFMiD_Training_Labels.csv"
VAL_CSV = "b. RFMiD_Validation_Labels.csv"
TEST_CSV = "c. RFMiD_Testing_Labels.csv"

OUT_CSV = "data/labels.csv"

def main():
    print("--- Merging RFMiD Label Files ---")
    
    # 1. Load the 3 CSV files
    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)
    test_df = pd.read_csv(TEST_CSV)
    
    # 2. Combine them into one large master dataframe
    combined_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    
    # 3. Convert 'ID' to 'filename' (e.g., 1 becomes 1.png)
    # Note: If your images use .jpg, change ".png" to ".jpg" below
    combined_df['filename'] = combined_df['ID'].astype(str) + ".png"
    
    # 4. Rename 'Disease_Risk' to 'label'
    combined_df['label'] = combined_df['Disease_Risk']
    
    # 5. Extract only the two columns our pipeline needs
    final_df = combined_df[['filename', 'label']]
    
    # 6. Save to the data folder
    os.makedirs("data", exist_ok=True)
    final_df.to_csv(OUT_CSV, index=False)
    
    print(f"✅ Successfully processed {len(final_df)} total labels!")
    print(f"✅ Master labels file saved to: {OUT_CSV}")

if __name__ == "__main__":
    main()