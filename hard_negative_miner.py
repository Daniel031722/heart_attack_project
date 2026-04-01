import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from torchvision import models, transforms
from tqdm import tqdm

# Import your fused dataset class and settings
from train_efficientnet import DeepFundusDataset, BEST_WEIGHTS, DEVICE, BATCH_SIZE

def main():
    print(f"Device: {DEVICE}")
    print("🚨 Initiating Hard Negative Mining on Training Set...")
    
    # 1. Load the Winning Fused EfficientNet
    model = models.efficientnet_b3(weights=None)
    in_feat = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_feat, 1))
    
    if not os.path.exists(BEST_WEIGHTS):
        raise FileNotFoundError("Fused weights not found! Run training first.")
        
    model.load_state_dict(torch.load(BEST_WEIGHTS, map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE)
    model.eval()

    # Use standard validation transforms since we are just evaluating
    val_t = transforms.Compose([
        transforms.ToTensor(), transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
    ])
    
    # Load the TRAINING set
    train_ds = DeepFundusDataset("Training_Set", transform=val_t)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)

    # 2. Extract Probabilities
    ys, ps, filenames = [], [], []
    with torch.no_grad():
        for imgs, labels in tqdm(train_loader, desc="Scanning Training Data"):
            imgs = imgs.to(DEVICE)
            with torch.amp.autocast(device_type="cuda" if DEVICE == "cuda" else "cpu"):
                probs = torch.sigmoid(model(imgs).squeeze(1))
                
            ys.extend(labels.numpy())
            ps.extend(probs.cpu().numpy())
            # We don't have filenames directly in the dataloader output, so we'll map them later using the dataset's dataframe

    y_true = np.array(ys)
    probs = np.array(ps)
    
    # Using the standard 0.50 threshold to find the ones it truly struggles with
    preds = (probs >= 0.50).astype(int)
    
    # 3. Identify the Hard Negatives (Sick patients predicted as Healthy)
    df = train_ds.df.copy()
    df['predicted'] = preds
    
    # Hard Negatives: True Label is 1, but Predicted is 0
    hard_negatives = df[(df['label'] == 1) & (df['predicted'] == 0)].copy()
    
    num_hard_negatives = len(hard_negatives)
    print(f"\n🔍 Found {num_hard_negatives} 'Hard Negatives' in the Training Set.")
    
    if num_hard_negatives == 0:
        print("✅ Your model has perfectly memorized the training set. Mining complete.")
        return

    # 4. Duplicate the Hard Negatives
    DUPLICATION_FACTOR = 5
    print(f"🧬 Duplicating these difficult images {DUPLICATION_FACTOR} times...")
    
    # Create a list of the duplicated dataframes
    duplicated_df = pd.concat([hard_negatives] * DUPLICATION_FACTOR, ignore_index=True)
    
    # Drop the 'predicted' column before merging back
    df = df.drop(columns=['predicted'])
    duplicated_df = duplicated_df.drop(columns=['predicted'])
    
    # Combine original training data with the duplicated hard negatives
    new_train_df = pd.concat([df, duplicated_df], ignore_index=True)
    
    # Shuffle the new dataframe so the duplicates are spread out
    new_train_df = new_train_df.sample(frac=1).reset_index(drop=True)
    
    # Format back to match the original CSV structure
    new_train_df['ID'] = new_train_df['filename'].str.replace('.png', '', regex=False)
    final_csv_df = new_train_df[['ID', 'label']].rename(columns={'label': 'Disease_Risk'})
    
    # 5. Save the new CSV
    output_filename = "a. RFMiD_Training_Labels_Hard_Mined.csv"
    final_csv_df.to_csv(output_filename, index=False)
    
    print(f"\n🎉 Success! New aggressive dataset saved as: {output_filename}")
    print(f"Original Training Size: {len(df)}")
    print(f"New Training Size: {len(final_csv_df)}")

if __name__ == "__main__":
    main()