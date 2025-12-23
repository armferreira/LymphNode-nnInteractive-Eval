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