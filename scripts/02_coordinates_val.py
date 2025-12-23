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
    # Test with ABD_LYMPH_002
    patient_root = Path("data/CT Lymph Nodes/ABD_LYMPH_002")
    masks_root = Path("data/MED_ABD_LYMPH_MASKS")
    
    validate_coordinates(patient_root, masks_root)
