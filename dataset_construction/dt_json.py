import os
import json
import re
import shutil

def collapse_depth_lists(json_str):
    """
    Finds occurrences of a "depth" key with a list value and rewrites the list
    to be on one line by removing extra whitespace and newlines.
    """
    def replacer(match):
        key_part = match.group(1)  # e.g. "depth": 
        content = match.group(2)   # content of the list, possibly with newlines
        trailing = match.group(3)  # any trailing comma
        # Collapse all whitespace in the list's content into a single space.
        single_line_content = " ".join(content.split())
        return f'{key_part}[{single_line_content}]{trailing}'

    # This regex matches the "depth" key with its array value.
    pattern = r'("depth":\s*)\[(.*?)\](,?)'
    return re.sub(pattern, replacer, json_str, flags=re.DOTALL)

def process_video(video_name, base_bbox_dir, output_info_dir, allowed_keys):
    """
    Process the info JSON for a single video, but only for videos whose name starts with "sav".
    This function does the original functionality: updating/creating a JSON file based on the
    corresponding bbox directory for the video. Non-"sav" videos in the info folder remain untouched.
    """
    # Ensure we only process sav videos.
    # if not video_name.startswith("sav"):
    #     return

    video_bbox_path = os.path.join(base_bbox_dir, video_name)
    output_json_path = os.path.join(output_info_dir, f"{video_name}.json")

    # Load existing JSON file or create a new one with 'summary' and 'spatial_sum'.
    if os.path.exists(output_json_path):
        with open(output_json_path, "r") as json_file:
            output_data = json.load(json_file)
        print(f"JSON file exists, updating structure: {output_json_path}")
    else:
        output_data = {video_name: {"summary": "", "spatial_sum": ""}}
        print(f"Creating new JSON file structure for: {output_json_path}")

    # Ensure the top-level video key exists and has both 'summary' and 'spatial_sum'.
    if video_name not in output_data:
        output_data[video_name] = {"summary": "", "spatial_sum": ""}
    else:
        # Remove the old 'depth_sum' key if it exists.
        if "depth_sum" in output_data[video_name]:
            del output_data[video_name]["depth_sum"]
        # Ensure 'spatial_sum' key is present.
        if "spatial_sum" not in output_data[video_name]:
            output_data[video_name]["spatial_sum"] = ""
        # Reorder keys: "summary" then "spatial_sum", then others.
        video_entry = output_data[video_name]
        new_video_entry = {
            "summary": video_entry.get("summary", ""),
            "spatial_sum": video_entry.get("spatial_sum", "")
        }
        for key, value in video_entry.items():
            if key not in ("summary", "spatial_sum"):
                new_video_entry[key] = value
        output_data[video_name] = new_video_entry

    video_data = output_data[video_name]

    # Process each object folder within the video's bbox directory.
    for object_folder in sorted(os.listdir(video_bbox_path)):
        object_path = os.path.join(video_bbox_path, object_folder)
        if not os.path.isdir(object_path):
            continue

        if object_folder in video_data:
            folder_data = video_data[object_folder]
            # Remove any keys not allowed.
            for key in list(folder_data.keys()):
                if key not in allowed_keys:
                    print(f"Removing unsupported key '{key}' from object '{object_folder}'")
                    del folder_data[key]
            # Ensure allowed keys are present.
            for key, default_val in allowed_keys.items():
                if key not in folder_data:
                    folder_data[key] = default_val
        else:
            video_data[object_folder] = allowed_keys.copy()
            folder_data = video_data[object_folder]

        # Gather frame IDs from the bbox directory.
        bbox_frames = set()
        for frame_file in sorted(os.listdir(object_path)):
            if not frame_file.lower().endswith(".png"):
                continue

            # Expected filename format: "frame_00000.png"
            match = re.search(r'frame_(\d+)\.png', frame_file)
            if not match:
                continue
            frame_id = match.group(1)
            bbox_frames.add(frame_id)

            if frame_id not in folder_data["frames"]:
                folder_data["frames"][frame_id] = {
                    "description": "",
                    "description_duration": 0.0
                }
        
        # Prune frames that do not exist in the bbox directory.
        frames_to_prune = [fid for fid in list(folder_data["frames"].keys()) if fid not in bbox_frames]
        for fid in frames_to_prune:
            print(f"Pruning frame {fid} from object '{object_folder}' as it no longer exists in bbox")
            del folder_data["frames"][fid]

    # Dump JSON with indent for everything.
    json_str = json.dumps(output_data, indent=4)
    # Collapse "depth" arrays to be in one line.
    json_str = collapse_depth_lists(json_str)
    with open(output_json_path, "w") as json_file:
        json_file.write(json_str)
    
    print(f"JSON file generated/updated: {output_json_path}")

def main():
    base_bbox_dir = "/home/netzone22/chenxiao/dt-out/bbox"
    output_info_dir = "/home/netzone22/chenxiao/dt-out/info"
    os.makedirs(output_info_dir, exist_ok=True)

    # Only process video names in base_bbox_dir that start with "sav".
    # video_names = sorted([v for v in os.listdir(base_bbox_dir) if v.startswith("sav")])
    video_names = ["shooting","tennis","train"]

    allowed_keys = {
        "label": "",
        "frames": {},
        "depth": [],
        "area": [],
        "center": [],
    }

    for video_name in video_names:
        process_video(video_name, base_bbox_dir, output_info_dir, allowed_keys)

if __name__ == "__main__":
    main()
