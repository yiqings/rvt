import os
import cv2
import numpy as np
import re
import shutil
from tqdm import tqdm

# Set parameters
stride = 20  # The offset added to the first valid frame's number to get the target frame

bbox_root = "/home/netzone22/chenxiao/dt-out/bbox"

# Instead of deleting non-"sav" directories, we simply skip them during processing.
# (No deletion is performed here.)

mask_root = "/home/netzone22/chenxiao/dt-out/mask"
# Filter: only process video directories that start with "sav"
# video_names = sorted([v for v in os.listdir(mask_root) if v.startswith("sav")])
video_names = ["shooting","tennis","train"]

for vid_name in tqdm(video_names, desc="Processing videos"):
    mask_base = os.path.join(mask_root, vid_name)
    video_dir = os.path.join("/home/netzone22/chenxiao/video", vid_name)
    bbox_base = os.path.join(bbox_root, vid_name)

    # Create the bbox video directory if it doesn't exist
    os.makedirs(bbox_base, exist_ok=True)

    # Loop over each object folder (e.g., object_0, object_1, etc.)
    for obj_folder in os.listdir(mask_base):
        obj_folder_path = os.path.join(mask_base, obj_folder)
        if not os.path.isdir(obj_folder_path):
            continue
        bbox_obj_dir = os.path.join(bbox_base, obj_folder)
        os.makedirs(bbox_obj_dir, exist_ok=True)
        
        # Get and sort mask files to ensure correct order.
        mask_files = sorted([f for f in os.listdir(obj_folder_path) if f.lower().endswith(".png")])
        
        # --- Step 1: Find the first valid frame ---
        first_valid_file = None
        first_valid_frame_number = None
        
        for mask_filename in mask_files:
            mask_path = os.path.join(obj_folder_path, mask_filename)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                continue
            # Threshold to get a binary mask.
            _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            coords = cv2.findNonZero(binary_mask)
            if coords is not None:
                first_valid_file = mask_filename
                # Extract frame number using regex.
                match = re.search(r'frame_(\d+)\.png', mask_filename)
                if match:
                    first_valid_frame_number = int(match.group(1))
                else:
                    base = os.path.splitext(mask_filename)[0]
                    try:
                        first_valid_frame_number = int(base)
                    except ValueError:
                        first_valid_frame_number = None
                break
        
        if first_valid_file is None:
            continue

        # --- Step 2: Process the first valid frame ---
        frame_base = os.path.splitext(first_valid_file)[0]
        if frame_base.startswith("frame_"):
            original_frame_name = frame_base[len("frame_"):] + ".jpg"
        else:
            original_frame_name = frame_base + ".jpg"
        original_frame_path = os.path.join(video_dir, original_frame_name)
        if os.path.exists(original_frame_path):
            image = cv2.imread(original_frame_path)
            mask_path = os.path.join(obj_folder_path, first_valid_file)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
                coords = cv2.findNonZero(binary_mask)
                if coords is not None:
                    x, y, w, h = cv2.boundingRect(coords)
                    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), thickness=2)
                    bbox_output_path = os.path.join(bbox_obj_dir, first_valid_file)
                    cv2.imwrite(bbox_output_path, image)
        
        # --- Step 3: Process the target frame (first_valid_frame_number + stride) ---
        if first_valid_frame_number is None:
            continue
        target_frame_number = first_valid_frame_number + stride
        target_file = None
        for mask_filename in mask_files:
            match = re.search(r'frame_(\d+)\.png', mask_filename)
            if match:
                frame_num = int(match.group(1))
                if frame_num == target_frame_number:
                    target_file = mask_filename
                    break
        if target_file is None:
            continue

        frame_base = os.path.splitext(target_file)[0]
        if frame_base.startswith("frame_"):
            original_frame_name = frame_base[len("frame_"):] + ".jpg"
        else:
            original_frame_name = frame_base + ".jpg"
        original_frame_path = os.path.join(video_dir, original_frame_name)
        if os.path.exists(original_frame_path):
            image = cv2.imread(original_frame_path)
            mask_path = os.path.join(obj_folder_path, target_file)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
                coords = cv2.findNonZero(binary_mask)
                if coords is not None:
                    x, y, w, h = cv2.boundingRect(coords)
                    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), thickness=2)
                    bbox_output_path = os.path.join(bbox_obj_dir, target_file)
                    cv2.imwrite(bbox_output_path, image)
