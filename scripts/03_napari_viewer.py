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
    patient_root = Path("data/CT Lymph Nodes/MED_LYMPH_071")
    masks_root = Path("data/MED_ABD_LYMPH_MASKS")
    
    view_lymph_node_study(patient_root, masks_root)