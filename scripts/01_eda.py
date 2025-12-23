"""
EDA: Lymph Node Count Analysis
Uses the official annotation files as ground truth
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# AstraZeneca brand colors
AZ_Mulberry = '#8a0051'
AZ_Gold = '#efab00'

# Paths
annotations_folder = Path("data/MED_ABD_LYMPH_ANNOTATIONS")

# Count lymph nodes per patient from annotation files
lymph_counts = {"ABD": [], "MED": []}

print("Analyzing lymph node counts from ANNOTATIONS...")
print("=" * 60)

for patient_folder in sorted(annotations_folder.iterdir()):
    if not patient_folder.is_dir():
        continue
    
    patient_id = patient_folder.name
    points_file = patient_folder / f"{patient_id}_lymphnodes_physicalPoints.txt"
    
    if not points_file.exists():
        continue
    
    # Count lines in physical points file
    physical_points = np.loadtxt(points_file)
    if physical_points.ndim == 1:
        physical_points = physical_points.reshape(1, -1)
    
    num_nodes = len(physical_points)
    
    # Categorize as MED or ABD
    if patient_id.startswith("MED_"):
        lymph_counts["MED"].append(num_nodes)
        category = "MED"
    else:
        lymph_counts["ABD"].append(num_nodes)
        category = "ABD"
    
    print(f"{patient_id}: {num_nodes} lymph nodes ({category})")

# Statistics
print("\n" + "=" * 60)
print("STATISTICS")
print("=" * 60)

overall_std = np.std(lymph_counts["ABD"] + lymph_counts["MED"])

for category in ["ABD", "MED"]:
    counts = lymph_counts[category]
    print(f"\n{category} (n={len(counts)} patients):")
    print(f"  Mean: {np.mean(counts):.2f}")
    print(f"  Median: {np.median(counts):.2f}")
    print(f"  Std: {np.std(counts):.2f}")
    print(f"  Min: {np.min(counts)}")
    print(f"  Max: {np.max(counts)}")
    print(f"  Total lymph nodes: {np.sum(counts)}")

all_counts = lymph_counts["ABD"] + lymph_counts["MED"]
print(f"\nOverall (n={len(all_counts)} patients):")
print(f"  Mean: {np.mean(all_counts):.2f}")
print(f"  Median: {np.median(all_counts):.2f}")
print(f"  Std: {overall_std:.2f}")
print(f"  Total lymph nodes: {np.sum(all_counts)}")

# Figure 1: Histogram (stacked)
fig1, ax1 = plt.subplots(figsize=(10, 6))
ax1.hist([lymph_counts["MED"], lymph_counts["ABD"]], bins=20, 
         label=["Mediastinal", "Abdominal"], 
         color=[AZ_Mulberry, AZ_Gold], 
         stacked=True, 
         edgecolor='white', 
         linewidth=0.5)
ax1.set_xlabel("Number of Lymph Nodes per Patient", fontsize=12)
ax1.set_ylabel("Frequency", fontsize=12)
ax1.set_title("Distribution of Lymph Node Counts", fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("lymph_node_histogram.png", dpi=150, bbox_inches='tight')
print(f"\n{'=' * 60}")
print("Histogram saved as: lymph_node_histogram.png")

# Figure 2: Boxplot
fig2, ax2 = plt.subplots(figsize=(8, 6))
bp = ax2.boxplot([lymph_counts["MED"], lymph_counts["ABD"]], 
                  tick_labels=["Mediastinal", "Abdominal"],
                  patch_artist=True,
                  widths=0.6)

# Color the boxes with AZ colors
for patch, color in zip(bp['boxes'], [AZ_Mulberry, AZ_Gold]):
    patch.set_facecolor(color)
    patch.set_alpha(0.7)

# Style the whiskers, caps, and medians
for whisker in bp['whiskers']:
    whisker.set(color='#333333', linewidth=1.5)
for cap in bp['caps']:
    cap.set(color='#333333', linewidth=1.5)
for median in bp['medians']:
    median.set(color='#333333', linewidth=2.5)

ax2.set_ylabel("Number of Lymph Nodes per Patient", fontsize=12)
ax2.set_title("Lymph Node Counts by Region", fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig("lymph_node_boxplot.png", dpi=150, bbox_inches='tight')
print("Boxplot saved as: lymph_node_boxplot.png")
print("=" * 60)

plt.show()
