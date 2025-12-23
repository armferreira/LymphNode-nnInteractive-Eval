# Analysis of Lymph Node Datasets with nnInteractive Framework

**Author:** Armando Milhais Ferreira
**Date:** December 16, 2025  
**Context:** Review of [nnInteractive (arXiv:2503.08373)](https://arxiv.org/abs/2503.08373) and exploratory analysis of the referenced "CT Lymph Nodes" dataset.

---

## 1. Summary
This report documents the acquisition and exploratory analysis of the **CT-LYMPH-NODES** dataset, as identified in Table A1 (Page 22) of the nnInteractive paper.

---

## 2. Environment Setup
Dedicated Conda environment:
<details>
<summary>View setup</summary>

```bash
conda create -n lymph_env python=3.10 -y
conda activate lymph_env
pip install matplotlib numpy SimpleITK napari[All] napari-nninteractive nninteractive
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

</details>

---

**Key Libraries:**
* **Python 3.10:** pinned for compatibility.
* **SimpleITK**
* **Napari:** plus the nnInteractive plugin.
* **PyTorch:** with CUDA 12.6 support.

---

## 3. Data Acquisition & Analysis

**Source:** The Cancer Imaging Archive (TCIA)  
**Dataset:** [CT-LYMPH-NODES](https://www.cancerimagingarchive.net/collection/ct-lymph-nodes/)  
**Total Cohort:** 176 Patients (90 Mediastinal, 86 Abdominal)
**Data format:** DICOM for CT scans, NIfTI for segmentation masks.

### 3.1 Cohort Selection & Imaging Protocols

The population was selected from patients scanned within a four-month period in 2012, showing **Lymphadenopathy** in either the mediastinum or abdomen.

* **Enlargement Criteria:** A lymph node is defined as enlarged if its short axis diameter meets specific criteria (typically $\ge 10 \text{ mm}$)
* **Imaging Statistics:**
    * **Slice Thickness:** Varies from $1.0 \text{ mm}$ to $1.25 \text{ mm}$.
    * **Axial In-plane Image Resolution:** Varies from $0.63 \text{ mm}$ to $0.97 \text{ mm}$.

### 3.2 Dataset Breakdown

<details>
<summary>View EDA Script</summary>

```python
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
```

</details>

---

![Lymph Node Count Distribution](figures/lymph_node_histogram.png)

As expected, the great majority of patients have fewer than 10 enlarged lymph nodes. However, a significant tail exists with some patients having over 30 lymph nodes.

| Statistic | Abdominal (n=86) | Mediastinal (n=90) | Overall (n=176) |
| :--- | :---: | :---: | :---: |
| **Mean (μ)** | 6.92 | 4.31 | 5.59 |
| **Median** | 5.00 | 3.00 | 3.00 |
| **Std Dev (σ)** | 6.80 | 4.33 | 5.82 |
| **Min** | 1 | 1 | 1 |
| **Max** | 34 | 25 | 34 |
| **Total Count** | 595 | 388 | 983 |


![Lymph Node Boxplot](figures/lymph_node_boxplot.png)

The distribution shows higher mean and variance in abdominal cases (μ=6.92, σ=6.80) compared to mediastinal cases (μ=4.31, σ=4.33) with similar number of outliers in both.

---

## 4. Visualization with Napari

Exploration of the CT scans and lymph node segmentations was conducted with **Napari**.

### 4.1 Implementation

<details>
<summary>View Visualization Script </summary>

```python
import SimpleITK as sitk
import napari
import numpy as np
from pathlib import Path

def view_lymph_node_study(patient_folder_path: Path, masks_folder: Path):
    """
    Loads a patient's CT DICOM series and NIfTI segmentation mask from MED_ABD_LYMPH_MASKS.
    """
    patient_id = patient_folder_path.name  # e.g., "ABD_LYMPH_002"
    
    # --- 1. Load CT Image ---
    study_folder = next(patient_folder_path.glob("*/"), None)
    if not study_folder:
        print(f"Error: Could not find study folder in {patient_folder_path}")
        return
    
    ct_folder = next((f for f in study_folder.iterdir() if "lymphnodes" in f.name and f.is_dir()), None)
    if not ct_folder:
        print("Error: Could not find CT folder")
        return
    
    print(f"Loading CT from: {ct_folder.name}")
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(str(ct_folder))
    reader.SetFileNames(dicom_names)
    ct_img = reader.Execute()
    ct_arr = sitk.GetArrayFromImage(ct_img)
    
    # --- 2. Load NIfTI Mask ---
    mask_file = masks_folder / patient_id / f"{patient_id}_mask.nii.gz"
    
    if not mask_file.exists():
        print(f"Warning: Mask not found at {mask_file}")
        mask_arr = np.zeros_like(ct_arr)
    else:
        print(f"Loading mask from: {mask_file.name}")
        mask_img = sitk.ReadImage(str(mask_file))
        mask_arr = sitk.GetArrayFromImage(mask_img)
        
        num_labels = len(np.unique(mask_arr)) - 1
        print(f"Found {num_labels} lymph node labels")
    
    # --- 3. Launch Napari ---
    print("\nLaunching Napari...")
    viewer = napari.Viewer(title=f"CT Lymph Nodes: {patient_id}")
    
    spacing_zyx = ct_img.GetSpacing()[::-1]
    
    # Add CT with soft tissue windowing
    viewer.add_image(
        ct_arr,
        name='CT',
        colormap='gray',
        contrast_limits=[-160, 240],
        scale=spacing_zyx
    )
    
    # Add mask
    if mask_arr.any():
        viewer.add_labels(
            mask_arr,
            name='Lymph_Nodes',
            opacity=0.5,
            scale=spacing_zyx
        )
    
    napari.run()

if __name__ == "__main__":
    patient_root = Path("data/CT Lymph Nodes/ABD_LYMPH_002")
    masks_root = Path("data/MED_ABD_LYMPH_MASKS")
    
    view_lymph_node_study(patient_root, masks_root)
```
</details>

---

The viewer loads a selected patient's CT DICOM series and corresponding NIfTI segmentation mask, applying appropriate windowing (Level: 40 HU, Width: 400 HU) and spatial scaling.

### 4.2 Coordinate Validation

<details> <summary>View Coordinate Validation Script</summary>

```python
"""
Coordinate System Validation Script
Verifies spatial alignment between CT DICOM images and NIfTI segmentation masks
"""
import SimpleITK as sitk
from pathlib import Path
import numpy as np

def validate_coordinates(patient_folder_path: Path, masks_folder: Path):
    """
    Validates that CT image and segmentation mask share the same coordinate system
    """
    patient_id = patient_folder_path.name
    print(f"Validating: {patient_id}")
    print("=" * 60)
    
    # Load CT Image
    study_folder = next(patient_folder_path.glob("*/"), None)
    ct_folder = next((f for f in study_folder.iterdir() if "lymphnodes" in f.name and f.is_dir()), None)
    
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(str(ct_folder))
    reader.SetFileNames(dicom_names)
    ct_img = reader.Execute()
    
    # Load NIfTI Mask
    mask_file = masks_folder / patient_id / f"{patient_id}_mask.nii.gz"
    mask_img = sitk.ReadImage(str(mask_file))
    
    # Compare Dimensions
    ct_size = ct_img.GetSize()
    mask_size = mask_img.GetSize()
    print(f"\n1. Dimensions (Z×Y×X):")
    print(f"   CT:   {ct_size[2]}×{ct_size[1]}×{ct_size[0]}")
    print(f"   Mask: {mask_size[2]}×{mask_size[1]}×{mask_size[0]}")
    print(f"   Match: {ct_size == mask_size}")
    
    # Compare Spacing
    ct_spacing = ct_img.GetSpacing()
    mask_spacing = mask_img.GetSpacing()
    print(f"\n2. Spacing (X×Y×Z mm³):")
    print(f"   CT:   {ct_spacing[0]:.2f}×{ct_spacing[1]:.2f}×{ct_spacing[2]:.2f}")
    print(f"   Mask: {mask_spacing[0]:.2f}×{mask_spacing[1]:.2f}×{mask_spacing[2]:.2f}")
    spacing_match = np.allclose(ct_spacing, mask_spacing, atol=0.01)
    print(f"   Match: {spacing_match}")
    
    # Compare Origin
    ct_origin = ct_img.GetOrigin()
    mask_origin = mask_img.GetOrigin()
    print(f"\n3. Origin (X, Y, Z mm):")
    print(f"   CT:   ({ct_origin[0]:.2f}, {ct_origin[1]:.2f}, {ct_origin[2]:.2f})")
    print(f"   Mask: ({mask_origin[0]:.2f}, {mask_origin[1]:.2f}, {mask_origin[2]:.2f})")
    origin_match = np.allclose(ct_origin, mask_origin, atol=0.01)
    print(f"   Match: {origin_match}")
    
    # Compare Direction
    ct_direction = np.array(ct_img.GetDirection()).reshape(3, 3)
    mask_direction = np.array(mask_img.GetDirection()).reshape(3, 3)
    print(f"\n4. Direction Matrix:")
    print(f"   CT:\n{ct_direction}")
    print(f"   Mask:\n{mask_direction}")
    direction_match = np.allclose(ct_direction, mask_direction, atol=0.01)
    print(f"   Match: {direction_match}")
    
    # Summary
    print("\n" + "=" * 60)
    all_valid = ct_size == mask_size and spacing_match and origin_match and direction_match
    if all_valid:
        print("✓ VALIDATION PASSED: Coordinate systems match")
    else:
        print("✗ VALIDATION FAILED: Coordinate mismatch detected")
    print("=" * 60)
    
    return all_valid

if __name__ == "__main__":
    # Replace with patient folder
    patient_root = Path("data/CT Lymph Nodes/ABD_LYMPH_002")
    masks_root = Path("data/MED_ABD_LYMPH_MASKS")
    
    validate_coordinates(patient_root, masks_root)
```
</details>

---

Coordinate systems between CT images and segmentation masks were validated for multiple patients, confirming alignment in dimensions, spacing, origin, and direction.

### 4.3 Visualization Examples

**Static View:**

![Napari Viewer - CT with Lymph Node Segmentation](figures/napari_screenshot_abd_2.png)

*Figure 1: CT image with overlaid lymph node segmentation masks (colored labels). Patient ABD_LYMPH_002*

**Interactive Navigation:**

![Napari Viewer - Interactive Slice Navigation](figures/napari_gif_med_71.gif)

*Figure 2: Interactive navigation through axial slices demonstrating real-time mask overlay and lymph node identification. Patient MED_LYMPH_071*

---

## 5. Prediction with nnInteractive

As an experimental dive into **nnInteractive**, I set up a small-scale simulation. Using a simplified version of the 'robot user' strategy from [Isensee et al., 2025](https://arxiv.org/abs/2503.08373), I tested how the model converges on a correct segmentation given positive and negative prompts using the click-based interaction.

### 5.1 Evaluation Methodology

1. **Initial Click:** Places a positive click at the centroid of the ground truth lymph node.
2. **Robot User Strategy:** For each of the 4 subsequent clicks:
   - Identifies the largest error region (false negatives or false positives)
   - Computes the distance transform within this region
   - Places the next click at the deepest point (furthest from boundary)
   - Positive clicks for false negatives, negative clicks for false positives

**Metrics:**
* **Dice Similarity Coefficient (DSC):** $\text{DSC} = \frac{2 |P \cap G|}{|P| + |G|}$ where $P$ is prediction and $G$ is ground truth

### 5.2 Implementation

<details>
<summary>View Evaluation Script</summary>

```python
import os
import torch
import SimpleITK as sitk
import numpy as np
import matplotlib.pyplot as plt
import napari
from scipy.ndimage import distance_transform_edt, label
from huggingface_hub import snapshot_download
from nnInteractive.inference.inference_session import nnInteractiveInferenceSession

# Configuration
PATIENT_IMAGE_PATH = "data/CT Lymph Nodes/ABD_LYMPH_001/09-14-2014-ABDLYMPH001-abdominallymphnodes-30274/abdominallymphnodes-26828"
GROUND_TRUTH_PATH = "data/MED_ABD_LYMPH_MASKS/ABD_LYMPH_001/ABD_LYMPH_001_mask.nii.gz"
TARGET_LABEL_ID = 1 
MAX_CLICKS = 5

# AstraZeneca brand colors
AZ_Mulberry = '#8a0051'
AZ_Gold = '#efab00'

def calculate_dice(pred, gt):
    intersection = np.sum((pred == 1) & (gt == 1))
    volume_sum = np.sum(pred) + np.sum(gt)
    if volume_sum == 0: 
        return 1.0
    return 2.0 * intersection / volume_sum

def get_next_click(pred_mask, gt_mask):
    """Robot user strategy: click at deepest point of largest error region."""
    fn_mask = (gt_mask == 1) & (pred_mask == 0)
    fp_mask = (gt_mask == 0) & (pred_mask == 1)
    
    fn_labels, fn_count = label(fn_mask)
    fp_labels, fp_count = label(fp_mask)
    
    largest_fn = 0
    largest_fp = 0
    
    if fn_count > 0:
        largest_fn = np.bincount(fn_labels.ravel())[1:].max()
    if fp_count > 0:
        largest_fp = np.bincount(fp_labels.ravel())[1:].max()
        
    if largest_fn == 0 and largest_fp == 0:
        return None, None
        
    if largest_fn >= largest_fp:
        is_positive = True
        target_label = np.argmax(np.bincount(fn_labels.ravel())[1:]) + 1
        target_region = (fn_labels == target_label)
    else:
        is_positive = False
        target_label = np.argmax(np.bincount(fp_labels.ravel())[1:]) + 1
        target_region = (fp_labels == target_label)

    dist_map = distance_transform_edt(target_region)
    coords = np.unravel_index(np.argmax(dist_map), dist_map.shape)
    
    return coords, is_positive


def run_evaluation():
    print("Loading model...")
    download_path = snapshot_download(
        repo_id="nnInteractive/nnInteractive",
        allow_patterns=["nnInteractive_v1.0/*"]
    )
    model_folder = os.path.join(download_path, "nnInteractive_v1.0")

    session = nnInteractiveInferenceSession(
        device=torch.device("cuda:0"),
        verbose=False,
        do_autozoom=True
    )
    session.initialize_from_trained_model_folder(model_folder)

    print(f"Loading {os.path.basename(PATIENT_IMAGE_PATH)}...")
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(str(PATIENT_IMAGE_PATH))
    reader.SetFileNames(dicom_names)
    sitk_img = reader.Execute()
    img_arr = sitk.GetArrayFromImage(sitk_img)[None]
    
    sitk_gt = sitk.ReadImage(GROUND_TRUTH_PATH)
    gt_arr = sitk.GetArrayFromImage(sitk_gt)
    target_gt = (gt_arr == TARGET_LABEL_ID).astype(np.uint8)

    session.set_image(img_arr)
    session.set_target_buffer(torch.zeros(img_arr.shape[1:], dtype=torch.uint8))

    dsc_history = []
    click_history = []
    
    # Initial click at center of ground truth
    gt_coords = np.argwhere(target_gt == 1)
    center_click = tuple(np.mean(gt_coords, axis=0).astype(int))
    
    print(f"Click 1: Center at {center_click}")
    session.add_point_interaction(center_click, include_interaction=True)
    click_history.append((center_click, True))
    
    current_pred = session.target_buffer.cpu().numpy()
    dsc = calculate_dice(current_pred, target_gt)
    dsc_history.append(dsc)
    print(f"  DSC: {dsc:.4f}")

    for i in range(MAX_CLICKS - 1):
        click_coords, is_positive = get_next_click(current_pred, target_gt)
        
        if click_coords is None:
            print("Converged.")
            dsc_history.extend([dsc] * (MAX_CLICKS - len(dsc_history)))
            break
            
        print(f"Click {i+2}: {'Positive' if is_positive else 'Negative'} at {click_coords}")
        session.add_point_interaction(click_coords, include_interaction=is_positive)
        click_history.append((click_coords, is_positive))
        
        current_pred = session.target_buffer.cpu().numpy()
        dsc = calculate_dice(current_pred, target_gt)
        dsc_history.append(dsc)
        print(f"  DSC: {dsc:.4f}")

    # 5. Plot Results
    # AstraZeneca brand colors
    AZ_Mulberry = '#8a0051'
    AZ_Gold = '#efab00'
    
    # Convert DSC to percentage with one decimal place
    clicks = list(range(1, len(dsc_history) + 1))
    dsc_percent = [round(dsc * 100, 1) for dsc in dsc_history]
    
    # Create plot
    plt.figure(figsize=(10, 6))
    plt.plot(clicks, dsc_percent, marker='o', linestyle='-', color=AZ_Mulberry, 
             linewidth=2.5, markersize=10, markerfacecolor=AZ_Mulberry, 
             markeredgecolor='white', markeredgewidth=2)
    
    # Formatting
    patient_id = os.path.basename(os.path.dirname(GROUND_TRUTH_PATH))
    plt.title(f'nnInteractive Performance: Single Lymph Node ({patient_id}, Label {TARGET_LABEL_ID})', 
              fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Number of Clicks', fontsize=12)
    plt.ylabel('Dice Score', fontsize=12)
    
    # Dynamic y-axis limits based on data
    min_dsc = min(dsc_percent)
    max_dsc = max(dsc_percent)
    plt.ylim(min_dsc - 2, max_dsc + 2)
    plt.xlim(0.5, MAX_CLICKS + 0.5)
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.xticks(clicks)
    
    # Add value labels on each point
    for click, dsc in zip(clicks, dsc_percent):
        plt.annotate(f'{dsc}', 
                    xy=(click, dsc), 
                    xytext=(0, 10), 
                    textcoords='offset points',
                    ha='center',
                    fontsize=10,
                    fontweight='bold',
                    color=AZ_Mulberry)
    
    plt.legend(loc='lower right', fontsize=10)
    plt.tight_layout()
    
    # Save figure
    plt.savefig("dsc_click_curve.png", dpi=300, bbox_inches='tight')
    print(f"\nPlot saved as: dsc_click_curve.png")
    print(f"\nResults Summary:")
    print(f"  Initial DSC (Click 1): {dsc_percent[0]}")
    print(f"  Final DSC (Click {MAX_CLICKS}): {dsc_percent[-1]}")
    print(f"  Improvement: +{dsc_percent[-1] - dsc_percent[0]:.1f}")
    plt.show()
    
    # 6. Visualize with Napari
    print("\nLaunching Napari visualization...")
    viewer = napari.Viewer(title=f"nnInteractive Evaluation - {os.path.basename(PATIENT_IMAGE_PATH)}")
    
    # Get spacing from original image
    spacing = sitk_img.GetSpacing()[::-1]  # Convert to (z, y, x)
    
    # Add CT image
    viewer.add_image(
        img_arr[0],  # Remove batch dimension
        name='CT',
        colormap='gray',
        contrast_limits=[-160, 240],
        scale=spacing
    )
    
    # Add ground truth mask
    viewer.add_labels(
        target_gt,
        name='Ground Truth',
        opacity=0.5,
        scale=spacing
    )
    
    # Add final prediction
    viewer.add_labels(
        current_pred.astype(np.uint8),
        name='nnInteractive Prediction',
        opacity=0.5,
        scale=spacing
    )
    
    # Add click points
    # Convert clicks to array format: [[z, y, x], ...]
    click_coords_array = np.array([click[0] for click in click_history])
    click_types = ['positive' if click[1] else 'negative' for click in click_history]
    
    # Create face colors: green for positive, red for negative
    face_colors = ['green' if is_pos else 'red' for is_pos in [click[1] for click in click_history]]
    
    viewer.add_points(
        click_coords_array * spacing,  # Apply spacing
        name='Clicks',
        size=10,
        face_color=face_colors,
        border_color='white',
        border_width=0.5
    )
    
    print("\nVisualization Controls:")
    print("- Green label = Ground Truth")
    print("- Magenta label = nnInteractive Prediction")
    print("- Green points = Positive clicks")
    print("- Red points = Negative clicks")
    
    napari.run()

if __name__ == "__main__":
    run_evaluation()
```
</details>

---

### 5.3 Results

**Test Case:** Patient ABD_LYMPH_001, Label 1 (Abdominal Lymph Node)

![DSC Performance Curve](figures/dsc_click_curve.png)

*Figure 3: Dice Score vs. Number of Clicks for nnInteractive on a single lymph node.*

As we can see, the nnInteractive model demonstrates rapid improvement in segmentation quality with user clicks and achieves high accuracy with minimal interaction (only 3 clicks to reach 90% DSC and maximum of 92.6% DSC after 5 clicks).

### 5.4 Visualization

![Napari Interactive Evaluation](figures/napari_lymph_eval.gif)

*Figure 4: Visualization showing CT volume, nnInteractive prediction (magenta), and user click locations (green = positive, red = negative). Patient ABD_LYMPH_001, Label 1.*