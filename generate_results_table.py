import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==========================================
# 1. Final Pipeline Metrics
# ==========================================

# 🟢 U-Net Metrics (From actual Epoch 39/40 logs)
unet_metrics = {
    "Model Stage": "Stage 1: U-Net (Segmentation)",
    "Training Loss": "0.1969",
    "Validation Loss": "N/A",  
    "Primary Metric": "Dice Score",
    "Score": 0.8702,       
    "Secondary Metric": "Pixel Accuracy",
    "Secondary Score": 0.9812  
}

# 🔵 EfficientNet Metrics (From final optimized testing)
effnet_metrics = {
    "Model Stage": "Stage 2: EfficientNet (Fusion)",
    "Training Loss": "0.0037",    
    "Validation Loss": "0.0241",  
    "Primary Metric": "Accuracy (Thresh: 0.36)",
    "Score": 0.9266,       
    "Secondary Metric": "F1-Score",
    "Secondary Score": 0.9536 
}

# ==========================================
# 2. Build the Publication-Ready Graphic
# ==========================================
fig = plt.figure(figsize=(13, 6))
fig.patch.set_facecolor('#f8f9fa')

# --- SUBPLOT 1: The Formal Data Table ---
ax1 = plt.subplot(121)
ax1.axis('off')

# Structure the data for the table
table_data = [
    ["Metric Category", "U-Net (Vessel Extraction)", "EfficientNet (Early Fusion)"],
    ["Best Training Loss", unet_metrics["Training Loss"], effnet_metrics["Training Loss"]],
    [f"Primary Score", f"{unet_metrics['Score']:.4f} ({unet_metrics['Primary Metric']})", f"{effnet_metrics['Score']:.4f} (Accuracy)"],
    [f"Secondary Score", f"{unet_metrics['Secondary Score']:.4f} (Pixel Acc)", f"{effnet_metrics['Secondary Score']:.4f} (F1-Score)"]
]

# Create the table
table = ax1.table(cellText=table_data, loc='center', cellLoc='center')

# Style the table for a thesis report
table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 2.5)

# Color the headers
for j, cell in enumerate(table_data[0]):
    table[0, j].set_facecolor('#2c3e50')
    table[0, j].set_text_props(color='white', weight='bold')

# Color the first column
for i in range(1, len(table_data)):
    table[i, 0].set_facecolor('#ecf0f1')
    table[i, 0].set_text_props(weight='bold')

ax1.set_title("Dual-Stage Pipeline Optimization Results", fontsize=15, weight='bold', pad=20)


# --- SUBPLOT 2: The Visual Bar Chart ---
ax2 = plt.subplot(122)

# Metrics to plot
labels = ['Primary Score\n(Dice / Accuracy)', 'Secondary Score\n(Pixel Acc / F1-Score)']
unet_scores = [unet_metrics['Score'], unet_metrics['Secondary Score']]
effnet_scores = [effnet_metrics['Score'], effnet_metrics['Secondary Score']]

x = np.arange(len(labels))
width = 0.35

# Plot bars
rects1 = ax2.bar(x - width/2, unet_scores, width, label='Stage 1: U-Net', color='#3498db', edgecolor='black')
rects2 = ax2.bar(x + width/2, effnet_scores, width, label='Stage 2: EfficientNet-B3', color='#2ecc71', edgecolor='black')

# Add values on top of bars
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax2.annotate(f'{height:.4f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  
                    textcoords="offset points",
                    ha='center', va='bottom', weight='bold', fontsize=10)

autolabel(rects1)
autolabel(rects2)

ax2.set_ylabel('Performance Score (0.0 to 1.0)', fontsize=12, weight='bold')
ax2.set_title('Comparative Performance Metrics', fontsize=15, weight='bold', pad=20)
ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=11, weight='bold')

# Set Y-axis to zoom in on the important range to show the differences clearly
ax2.set_ylim(0.80, 1.05) 

ax2.legend(loc='upper left', fontsize=11)
ax2.grid(axis='y', linestyle='--', alpha=0.7)

# ==========================================
# 3. Save and Output
# ==========================================
plt.tight_layout()
plt.savefig('thesis_pipeline_results_final.png', dpi=300, bbox_inches='tight')
print("📸 Saved publication-ready graphic to 'thesis_pipeline_results_final.png'")
plt.show()