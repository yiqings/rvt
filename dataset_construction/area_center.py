import cv2
import numpy as np
import json
import os
from tqdm import tqdm

def get_center(mask):
    M = cv2.moments(mask)
    if M["m00"] != 0:
        cX = M["m10"] / M["m00"]
        cY = M["m01"] / M["m00"]
    else:
        cX, cY = 0, 0
    return (cX, cY)

def get_area(mask):
    mask_area = np.sum(mask)
    h, w = mask.shape
    return mask_area / (h * w)

def main():
    video_dir = "video"
    mask_base = "dt-out/mask"
    info_dir = "dt-out/info"

    videos = sorted(os.listdir(video_dir))
    for video in tqdm(videos, desc="Videos"):
        dt_path = os.path.join(info_dir, f"{video}.json")
        try:
            with open(dt_path, "r", encoding="utf-8") as f:
                dt = json.load(f)
        except FileNotFoundError:
            tqdm.write(f"Warning: JSON not found for video '{video}', skipping")
            continue

        obj_root = os.path.join(mask_base, video)
        if not os.path.isdir(obj_root):
            tqdm.write(f"Warning: mask dir not found for video '{video}', skipping")
            continue

        for obj in sorted(os.listdir(obj_root)):
            obj_dir = os.path.join(obj_root, obj)
            if not os.path.isdir(obj_dir):
                continue

            # list only .png mask files, sorted
            masks = sorted([f for f in os.listdir(obj_dir) if f.endswith(".png")])
            # take every 4th mask
            strided = masks[::4]

            area_list = []
            center_list = []

            for mask_name in tqdm(strided, desc=f"{video}/{obj}", leave=False):
                mask_path = os.path.join(obj_dir, mask_name)
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    tqdm.write(f"Warning: could not read mask '{mask_path}'")
                    area_list.append(None)
                    center_list.append((None, None))
                    continue

                _, binary = cv2.threshold(mask, 127, 1, cv2.THRESH_BINARY)
                area_list.append(get_area(binary))
                center_list.append(get_center(binary))

            # overwrite all values
            dt.setdefault(video, {})\
              .setdefault(obj, {})\
              .update({
                  "area":   area_list,
                  "center": center_list
              })

        with open(dt_path, "w", encoding="utf-8") as f:
            json.dump(dt, f, indent=4)

if __name__ == "__main__":
    main()
