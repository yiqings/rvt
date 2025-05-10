#!/usr/bin/env python3
import sys
import os
import cv2
import torch
import numpy as np
import json
import re
from tqdm import tqdm

# Append the path to the Depth-Anything-V2 package
sys.path.append("/home/netzone22/chenxiao/Depth-Anything-V2")

# Set CUDA device if available
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

from depth_anything_v2.dpt import DepthAnythingV2

def load_model():
    """
    Loads the DepthAnythingV2 model with the specified configuration.
    """
    DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }
    encoder = 'vitl'  # Options: 'vits', 'vitb', 'vitl', 'vitg'
    model = DepthAnythingV2(**model_configs[encoder])
    model_path = '/home/netzone22/chenxiao/Depth-Anything-V2/Depth-Anything-V2-Large/depth_anything_v2_vitl.pth'
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model = model.to(DEVICE).eval()
    return model, DEVICE

def process_frame(frame_path, model):
    """
    Loads an image frame, performs depth inference, and returns the depth map.
    """
    raw_img = cv2.imread(frame_path)
    if raw_img is None:
        raise FileNotFoundError(f"Could not load image from {frame_path}")
    depth_map = model.infer_image(raw_img)  # Returns an HxW numpy array
    return depth_map

def trimmed_mean(arr, trim_fraction=0.1):
    """
    Computes the trimmed mean of an array.
    Trims trim_fraction*100% of values from each end and returns the mean of the rest.
    """
    arr_sorted = np.sort(arr)
    n = len(arr_sorted)
    k = int(n * trim_fraction)
    if n - 2 * k <= 0:
        return np.mean(arr_sorted)
    trimmed = arr_sorted[k:n - k]
    return np.mean(trimmed)

def compute_depth_from_mask(mask_path, depth_map):
    """
    Reads the mask image, thresholds it to binary, and computes the centroid using moments.
    If the computed centroid is within the white region of the mask, returns its depth value.
    Otherwise, returns the trimmed mean (10% trimming by default) of the depth values of all white pixels.
    Returns None if the mask is missing or has no white pixels.
    """
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    # Threshold mask to binary.
    _, mask_bin = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    
    # Resize mask if necessary.
    if mask_bin.shape != depth_map.shape:
        mask_bin = cv2.resize(mask_bin, (depth_map.shape[1], depth_map.shape[0]), interpolation=cv2.INTER_NEAREST)
    
    if cv2.countNonZero(mask_bin) == 0:
        return None
    
    M = cv2.moments(mask_bin)
    if M["m00"] == 0:
        return None
    cX = int(M["m10"] / M["m00"])
    cY = int(M["m01"] / M["m00"])
    
    # If the centroid is in the white area, return that pixel's depth.
    if mask_bin[cY, cX] > 0:
        return depth_map[cY, cX]
    else:
        # Otherwise, compute the trimmed mean over all white pixels.
        white_pixels = depth_map[mask_bin > 0]
        if white_pixels.size == 0:
            return None
        return trimmed_mean(white_pixels, trim_fraction=0.1)

def collapse_depth_lists(json_str):
    """
    Collapses multi-line "depth" lists into a single line in the JSON string.
    """
    pattern = re.compile(r'("depth": )\[\s+((?:[-\d\.,\s]+))\]', re.MULTILINE)
    def repl(match):
        prefix = match.group(1)
        list_content = match.group(2)
        numbers = re.findall(r'-?\d+\.\d+|-?\d+', list_content)
        return prefix + '[' + ', '.join(numbers) + ']'
    return pattern.sub(repl, json_str)

def process_video(video_name, model):
    """
    Processes a single video by updating its JSON file with depth values.
    
    Parameters:
      video_name (str): Name of the video (and JSON file, e.g. "bike-packing").
      model: The loaded depth inference model.
    """
    video_dir = os.path.join("/home/netzone22/chenxiao/video", video_name)
    json_info_path = os.path.join("/home/netzone22/chenxiao/dt-out/info", f"{video_name}.json")
    mask_base_dir = os.path.join("/home/netzone22/chenxiao/dt-out/mask", video_name)
    
    if not os.path.isdir(video_dir):
        print(f"Video directory '{video_dir}' not found. Skipping '{video_name}'.")
        return
    if not os.path.isfile(json_info_path):
        print(f"JSON file '{json_info_path}' not found. Skipping '{video_name}'.")
        return
    
    with open(json_info_path, 'r') as f:
        data = json.load(f)
    
    # The JSON structure is assumed to have one top-level key equal to the video name.
    # If that key is not present, use the first key.
    if video_name not in data:
        video_name_in_json = list(data.keys())[0]
    else:
        video_name_in_json = video_name
    video_info = data[video_name_in_json]
    
    # Reset depth lists for each object (skip non-object fields like "summary").
    object_keys = [k for k in video_info.keys() if k.startswith("object_")]
    for obj_key in object_keys:
        video_info[obj_key]["depth"] = []
    
    # Get sorted list of JPEG frame files.
    # Stride = 4
    all_frames  = sorted([f for f in os.listdir(video_dir) if f.endswith('.jpg')])
    frame_files = all_frames[::4]
    if not frame_files:
        print(f"No JPEG frames found in '{video_dir}'. Skipping '{video_name}'.")
        return
    
    for frame_file in tqdm(frame_files, desc=f"Processing frames for {video_name}", unit="frame", leave=False):
        frame_number = os.path.splitext(frame_file)[0]
        frame_path = os.path.join(video_dir, frame_file)
        depth_map = process_frame(frame_path, model)
        
        for obj_key in object_keys:
            mask_path = os.path.join(mask_base_dir, obj_key, f"frame_{frame_number}.png")
            d = compute_depth_from_mask(mask_path, depth_map)
            if d is None:
                video_info[obj_key]["depth"].append(None)
            else:
                video_info[obj_key]["depth"].append(round(float(d), 4))
    
    json_str = json.dumps(data, indent=4)
    json_str = collapse_depth_lists(json_str)
    
    with open(json_info_path, 'w') as f:
        f.write(json_str)
    print(f"Updated depth values for '{video_name}' written to '{json_info_path}'.")

def main():
    # Base directory for JSON info files.
    info_dir = "/home/netzone22/chenxiao/dt-out/info"
    
    # List all JSON files that do not start with "sav".
    json_files = [f for f in os.listdir(info_dir) if f.endswith('.json')]
    # Extract video names (filename without extension).
    video_names = [os.path.splitext(f)[0] for f in json_files]
    
    model, device = load_model()
    
    for video in video_names:
        process_video(video, model)

if __name__ == '__main__':
    main()
