import os
import glob
import shutil
import numpy as np
import cv2
from tqdm import tqdm
import re

# ------------------------------------------------------------------
# Function Definitions
# ------------------------------------------------------------------

def compute_iou(mask1, mask2):
    """
    Compute Intersection over Union (IoU) between two masks.
    """
    mask1 = mask1.astype(bool)
    mask2 = mask2.astype(bool)
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return intersection / union if union != 0 else 0

def average_iou_for_object(gt_mask_paths, sam_mask_func, sample_indices, threshold=0.6):
    """
    Compute the average IoU over selected frame indices for an object.
    
    Parameters:
    - gt_mask_paths: Sorted list of ground truth mask file paths.
    - sam_mask_func: Function that retrieves a SAM2 mask given a frame index.
    - sample_indices: List of indices into gt_mask_paths to sample.
    - threshold: IoU threshold.
    
    Returns:
    - avg_iou: The computed average IoU.
    - match: A boolean indicating if avg_iou meets or exceeds the threshold.
    """
    ious = []
    for idx in sample_indices:
        try:
            gt_mask = cv2.imread(gt_mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        except IndexError:
            continue
        
        if gt_mask is None:
            continue
        
        # Extract frame index from ground truth file name.
        # Assumes the file name is like "00000.png"
        frame_index = int(os.path.basename(gt_mask_paths[idx]).split('.')[0])
        
        # Retrieve corresponding SAM2 mask using the provided function.
        sam_mask = sam_mask_func(frame_index)
        if sam_mask is None:
            continue
        
        iou = compute_iou(gt_mask, sam_mask)
        ious.append(iou)
    
    avg_iou = np.mean(ious) if ious else 0
    return avg_iou, avg_iou >= threshold

def get_sam_mask(frame_index, sam_object_dir):
    """
    Retrieve the SAM2 mask corresponding to a given frame index from the provided object directory.
    
    Constructs the SAM2 file path assuming the naming scheme "frame_{frame_index:05d}.png".
    """
    mask_path = os.path.join(sam_object_dir, f"frame_{frame_index:05d}.png")
    return cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

def process_video(video_dir, sam2_base_dir, sample_indices, threshold=0.6):
    """
    For a single video (ground truth directory) whose name starts with 'sav',
    iterate through all ground truth object subdirectories and compare them with
    SAM2 object directories.
    
    When a candidate SAM2 object achieves an average IoU greater than the threshold,
    its masks are cleared and replaced with the ground truth masks. After a match is found
    for a particular ground truth object, the process jumps to the next ground truth object.
    """
    video_name = os.path.basename(video_dir)
    sam2_video_dir = os.path.join(sam2_base_dir, video_name)
    
    if not os.path.exists(sam2_video_dir):
        tqdm.write(f"SAM2 directory for video '{video_name}' does not exist, skipping.")
        return

    # Get a sorted list of GT object subdirectories
    gt_object_subdirs = sorted([d for d in os.listdir(video_dir) 
                                if os.path.isdir(os.path.join(video_dir, d))])
    
    for gt_obj in tqdm(gt_object_subdirs, desc=f"Processing GT Objects for {video_name}"):
        gt_obj_dir = os.path.join(video_dir, gt_obj)
        gt_mask_paths = sorted(glob.glob(os.path.join(gt_obj_dir, "*.png")))
        
        if not gt_mask_paths:
            continue
        
        # List candidate SAM2 object directories in the corresponding SAM2 video directory.
        sam2_object_dirs = sorted([d for d in os.listdir(sam2_video_dir) 
                                   if d.startswith("object_")])
        
        match_found = False
        for sam_obj in sam2_object_dirs:
            sam_obj_dir = os.path.join(sam2_video_dir, sam_obj)
            # Lambda to fetch SAM2 mask.
            sam_mask_func = lambda frame_idx: get_sam_mask(frame_idx, sam_obj_dir)
            avg_iou, match = average_iou_for_object(gt_mask_paths, sam_mask_func, sample_indices, threshold)
            
            if match:
                tqdm.write(f"Video {video_name} -- GT Object '{gt_obj}' matches SAM2 Object '{sam_obj}' with avg IoU = {avg_iou:.2f}")
                # Clear the SAM2 object directory:
                for existing_file in os.listdir(sam_obj_dir):
                    if existing_file.endswith(".png"):
                        os.remove(os.path.join(sam_obj_dir, existing_file))
                        
                # Replace with ground truth masks:
                for gt_file in sorted(glob.glob(os.path.join(gt_obj_dir, "*.png"))):
                    base = os.path.basename(gt_file)  # e.g., "00000.png"
                    new_name = f"frame_{base}"  # becomes "frame_00000.png"
                    dst_file = os.path.join(sam_obj_dir, new_name)
                    shutil.copy(gt_file, dst_file)
                    
                match_found = True
                break  # Move to next GT object after a match.
        
        if not match_found:
            # Determine the next object index for a new folder in the SAM2 video directory.
            existing_objects = [d for d in os.listdir(sam2_video_dir) if d.startswith("object_")]
            indices = [int(re.search(r'object_(\d+)', d).group(1)) for d in existing_objects if re.search(r'object_(\d+)', d)]
            next_index = max(indices) + 1 if indices else 0
            new_obj_folder = f"object_{next_index}"
            new_obj_folder_path = os.path.join(sam2_video_dir, new_obj_folder)
            os.makedirs(new_obj_folder_path, exist_ok=True)
            
            # Copy all ground truth masks from the GT object folder to the newly created SAM2 folder.
            for gt_file in sorted(glob.glob(os.path.join(gt_obj_dir, "*.png"))):
                base = os.path.basename(gt_file)  # e.g., "00000.png"
                new_name = f"frame_{base}"  # becomes "frame_00000.png"
                dst_file = os.path.join(new_obj_folder_path, new_name)
                shutil.copy(gt_file, dst_file)
            
            tqdm.write(f"Video {video_name} -- GT Object '{gt_obj}' had no match; created new folder '{new_obj_folder}' with GT masks.")


# ------------------------------------------------------------------
# Main Execution
# ------------------------------------------------------------------

def main():
    gt_base_dir = "/home/netzone22/chenxiao/masks"
    sam2_base_dir = "/home/netzone22/chenxiao/dt-out/mask"
    sample_indices = list(range(10))
    
    for video in os.listdir(gt_base_dir):
        if not video.startswith("sav"):
            continue
        
        video_dir = os.path.join(gt_base_dir, video)
        if os.path.isdir(video_dir):
            process_video(video_dir, sam2_base_dir, sample_indices, threshold=0.6)

if __name__ == "__main__":
    main()
