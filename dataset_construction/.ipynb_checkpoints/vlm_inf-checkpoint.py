import os
import json
import re
import time
from PIL import Image
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForImageTextToText

# Set CUDA devices (adjust as needed)
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,3,4"

# Load the VLM model and processor
processor = AutoProcessor.from_pretrained("llava-hf/llava-v1.6-34b-hf")
model = AutoModelForImageTextToText.from_pretrained(
    "llava-hf/llava-v1.6-34b-hf",
    device_map="auto", 
    torch_dtype=torch.float16
)
model.eval()

# ----------------- VLM Inference Functions ------------------

def get_model(prompt_text, image, mnt=300):
    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt_text},
            ],
        },
    ]
    text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(
        images=[image],
        text=text_prompt,
        padding=True,
        return_tensors="pt"
    ).to(model.device, torch.float16)
    
    generate_ids = model.generate(**inputs, max_new_tokens=mnt)
    decoded_text = processor.batch_decode(generate_ids, skip_special_tokens=True)
    s = decoded_text[0].split("assistant\n")
    return s[-1]

def extract_object_from_response(answer):
    match = re.search(r"is (?:an|a) ([\w\s-]+?)[\.\!\?]?\s*$", answer, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    else:
        return answer.strip()

def get_object_name(image, mnt=300):
    prompt = "Label the object in the red bounding box using a noun word or phrase:"
    answer = get_model(prompt, image, mnt=mnt)
    object_name = extract_object_from_response(answer)
    return object_name

def get_object_description(object_name, image, mnt=300):
    prompt_description = (
        f"Now that the object in the red bounding box has been identified as '{object_name}', please focus on this object and provide a comprehensive description. "
        f"Begin your answer with 'The {object_name} is...'. "
        f"First, describe its visual attributes in detail—cover aspects such as color, texture, shape, size, material, and any patterns or distinctive features. "
        f"Second, if the object is human, provide an extensive description that includes clothing details (specify colors, styles, types of garments, pants, shoes, etc.), "
        f"as well as physical features like hair color, hairstyle, eye color, facial characteristics, and observable gestures or motions. "
        f"Deduce as many features as possible from the visible information without referencing limitations in image quality."
    )
    description = get_model(prompt_description, image, mnt=mnt)
    return description

def get_summary(image_path, mnt=300, plt_img=False):
    try:
        original_image = Image.open(image_path)
    except Exception as e:
        print(f"Failed to load original image from {image_path}: {e}")
        return None
    
    if plt_img:
        plt.imshow(original_image)
        plt.axis('off')
        plt.title("Original Frame for Summarization")
        plt.show()
    
    prompt_summary = (
        "Summarize the environment in the image in one clean, accurate paragraph. "
        "Describe the weather conditions, crowd activity, and any identifiable location features without using separate lines or extra breaks. "
        "Ensure your answer is concise and coherent."
    )
    summary = get_model(prompt_summary, original_image, mnt=mnt)
    return summary

# ----------------- JSON Update Function ------------------

def update_json_with_inference(video_name: str, 
                               bbox_base: str = "/home/netzone22/chenxiao/dt-out/bbox",
                               video_base: str = "/home/netzone22/chenxiao/video",
                               output_info_dir: str = "/home/netzone22/chenxiao/dt-out/info",
                               summary_frame: str = "00000") -> None:
    output_json_path = os.path.join(output_info_dir, f"{video_name}.json")
    
    # Load existing JSON if it exists; otherwise, create a new structure.
    if os.path.exists(output_json_path):
        with open(output_json_path, "r") as json_file:
            output_data = json.load(json_file)
    else:
        output_data = {video_name: {"summary": ""}}
    
    video_bbox_path = os.path.join(bbox_base, video_name)

    # Process each object folder with a tqdm progress bar.
    object_folders = sorted(os.listdir(video_bbox_path))
    for object_folder in tqdm(object_folders, desc=f"Processing objects in {video_name}"):
        object_path = os.path.join(video_bbox_path, object_folder)
        if not os.path.isdir(object_path):
            continue

        # Initialize object data if not already present.
        if object_folder not in output_data[video_name]:
            output_data[video_name][object_folder] = {
                "label": "",
                "frames": {},
                "velocity": [],
                "center": [],
                "depth": [],
                "bbox": []
            }
        
        frame_files = sorted(os.listdir(object_path))
        obj_label = None
        # Process the first valid frame to get the object label.
        for frame_file in frame_files:
            if not frame_file.lower().endswith(".png"):
                continue
            match = re.search(r'frame_(\d+)\.png', frame_file)
            if not match:
                continue
            frame_path = os.path.join(object_path, frame_file)
            try:
                bbox_image = Image.open(frame_path)
            except Exception as e:
                print(f"Error loading image {frame_path}: {e}")
                continue

            obj_label = get_object_name(bbox_image, mnt=128)
            # Break after processing the first valid frame for the label.
            break

        if obj_label is None:
            tqdm.write(f"No valid frames found in {object_folder}.")
            continue

        # Save the computed label at the object level.
        output_data[video_name][object_folder]["label"] = obj_label

        # For each frame, run description inference.
        for frame_file in tqdm(frame_files, desc=f"Processing frames in {object_folder}", leave=False):
            if not frame_file.lower().endswith(".png"):
                continue
            match = re.search(r'frame_(\d+)\.png', frame_file)
            if not match:
                continue
            frame_id = match.group(1)
            frame_path = os.path.join(object_path, frame_file)
            try:
                bbox_image = Image.open(frame_path)
            except Exception as e:
                print(f"Error loading image {frame_path}: {e}")
                continue

            t2 = time.time()
            obj_desc = get_object_description(obj_label, bbox_image, mnt=128*10)
            t3 = time.time()
            desc_duration = round(t3 - t2, 4)
            if '.' in obj_desc:
                obj_desc = obj_desc.split('.', 1)[1].strip()

            output_data[video_name][object_folder]["frames"][frame_id] = {
                "description": obj_desc,
                "description_duration": desc_duration
            }
            tqdm.write(f"Updated {object_folder} frame {frame_id}: label '{obj_label}', description in {desc_duration}s.")
            # Write update into JSON after each frame.
            with open(output_json_path, "w") as json_file:
                json.dump(output_data, json_file, indent=4)
    
    # Compute video-level summary using the designated frame.
    summary_frame_path = os.path.join(video_base, video_name, f"{summary_frame}.jpg")
    try:
        _ = Image.open(summary_frame_path)
    except Exception as e:
        print(f"Error loading summary frame {summary_frame_path}: {e}")
        summary_text = ""
    else:
        summary_text = get_summary(summary_frame_path, mnt=1024)
    output_data[video_name]["summary"] = summary_text

    # Final write to ensure summary is updated.
    with open(output_json_path, "w") as json_file:
        json.dump(output_data, json_file, indent=4)
    print(f"JSON file updated: {output_json_path}")

def main():
    for vid_name in ["sav_001379","sav_002636","sav_003191","sav_003418"]:
        update_json_with_inference(vid_name, summary_frame="00000")

if __name__ == "__main__":
    main()
