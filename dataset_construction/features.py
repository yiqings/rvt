
import os
import json
import re
import time
import math
import cv2
from tqdm import tqdm

# --- Provided functions ---

def extract_bounding_box(bin_img):
    contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        # Round values to 4 decimal places
        return [round(x,4), round(y,4), round(w,4), round(h,4)]
    else:
        return [0, 0, 0, 0]

def find_center(bin_img):
    M = cv2.moments(bin_img, binaryImage=True)
    if M["m00"] != 0:
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]
        return [round(cx,4), round(cy,4)]
    else:
        return [0, 0]

def compute_velocity(center_prev, center_curr):
    if center_prev is None or center_curr is None:
        return [0, 0]
    dx = center_curr[0] - center_prev[0]
    dy = center_curr[1] - center_prev[1]
    speed = math.sqrt(dx**2 + dy**2)
    angle = math.degrees(math.atan2(dy, dx))
    return [round(speed,4), round(angle,4)]

# --- End of provided functions ---

def compact_lists_in_json(json_str):
    """
    Post-process the JSON string to remove newlines and extra spaces within list brackets.
    This ensures lists (like center, velocity, bbox) appear on a single line.
    """
    pattern = re.compile(r'\[\s*((?:[^\[\]]|\[[^\[\]]*\])*)\s*\]')
    def repl(match):
        inner = " ".join(match.group(1).split())
        return f'[{inner}]'
    return pattern.sub(repl, json_str)

def update_json_with_mask_info(video_name: str,
                               mask_base: str = "/home/netzone22/chenxiao/dt-out/mask",
                               output_info_dir: str = "/home/netzone22/chenxiao/dt-out/info"):
    """
    Process binary mask images for the given video and update the JSON file with lists of center, velocity, and bbox.
    
    For each object folder, the following lists are computed:
      - center: a list of [cx, cy] for each frame.
      - velocity: a list of [speed, angle] for each frame (first frame gets [0, 0]).
      - bbox: a list of [x, y, w, h] for each frame.
      
    All numerical values are rounded to 4 decimal places.
    The JSON file at output_info_dir/video_name.json is updated accordingly.
    """
    json_path = os.path.join(output_info_dir, f"{video_name}.json")
    
    # Load existing JSON if available; otherwise, initialize new.
    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            data = json.load(f)
    else:
        data = {video_name: {}}
    
    video_mask_path = os.path.join(mask_base, video_name)
    
    # Process each object folder.
    object_folders = sorted(os.listdir(video_mask_path))
    for object_folder in tqdm(object_folders, desc=f"Processing mask objects in {video_name}"):
        object_path = os.path.join(video_mask_path, object_folder)
        if not os.path.isdir(object_path):
            continue
        
        centers = []
        velocities = []
        bboxes = []
        
        frame_files = sorted(os.listdir(object_path))
        prev_center = None
        for frame_file in frame_files:
            if not frame_file.lower().endswith(".png"):
                continue
            match = re.search(r'frame_(\d+)\.png', frame_file)
            if not match:
                continue
            frame_path = os.path.join(object_path, frame_file)
            bin_img = cv2.imread(frame_path, cv2.IMREAD_GRAYSCALE)
            if bin_img is None:
                print(f"Error reading mask: {frame_path}")
                continue
            
            bbox = extract_bounding_box(bin_img)
            bboxes.append(bbox)
            
            center = find_center(bin_img)
            centers.append(center)
            
            if prev_center is None:
                velocities.append([0, 0])
            else:
                vel = compute_velocity(prev_center, center)
                velocities.append(vel)
            prev_center = center
        
        # Update JSON structure for current object.
        if video_name not in data:
            data[video_name] = {}
        if object_folder not in data[video_name]:
            data[video_name][object_folder] = {}
        
        data[video_name][object_folder]["center"] = centers
        data[video_name][object_folder]["velocity"] = velocities
        data[video_name][object_folder]["bbox"] = bboxes
        
        # Write incremental update.
        with open(json_path, "w") as f:
            json_str = json.dumps(data, indent=4)
            json_str = compact_lists_in_json(json_str)
            f.write(json_str)
    
    print(f"Mask info updated in JSON: {json_path}")

def main():
    for video_name in ["sav_000425", "sav_000818", "sav_001148", "sav_001379", "sav_002636", "sav_002789", "sav_003191", "sav_003418"]:
        update_json_with_mask_info(video_name)

if __name__ == "__main__":
    main()
