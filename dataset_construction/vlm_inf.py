# # import os
# # import json
# # import re
# # import time
# # from PIL import Image
# # import matplotlib.pyplot as plt
# # import torch
# # from tqdm import tqdm
# # from transformers import AutoProcessor, AutoModelForImageTextToText
# # import numpy as np

# # # Set CUDA devices (adjust as needed)
# # os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

# # # Load the VLM model and processor
# # processor = AutoProcessor.from_pretrained("llava-hf/llava-v1.6-34b-hf")
# # model = AutoModelForImageTextToText.from_pretrained(
# #     "llava-hf/llava-v1.6-34b-hf",
# #     device_map="auto", 
# #     torch_dtype=torch.float16
# # )
# # model.eval()

# # # ----------------- VLM Inference Functions ------------------

# # def get_model(prompt_text, image, mnt=300):
# #     conversation = [
# #         {
# #             "role": "user",
# #             "content": [
# #                 {"type": "image"},
# #                 {"type": "text", "text": prompt_text},
# #             ],
# #         },
# #     ]
# #     text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
# #     inputs = processor(
# #         images=[image],
# #         text=text_prompt,
# #         padding=True,
# #         return_tensors="pt"
# #     ).to(model.device, torch.float16)
    
# #     generate_ids = model.generate(**inputs, max_new_tokens=mnt)
# #     decoded_text = processor.batch_decode(generate_ids, skip_special_tokens=True)
# #     s = decoded_text[0].split("assistant\n")
# #     return s[-1]

# # def extract_object_from_response(answer):
# #     match = re.search(r"is (?:an|a) ([\w\s-]+?)[\.\!\?]?\s*$", answer, re.IGNORECASE)
# #     if match:
# #         return match.group(1).strip()
# #     else:
# #         return answer.strip()

# # def get_object_name(image, mnt=300):
# #     prompt = "Label the object in the red bounding box using a noun word or phrase:"
# #     answer = get_model(prompt, image, mnt=mnt)
# #     object_name = extract_object_from_response(answer)
# #     return object_name

# # def get_object_description(object_name, image, mnt=300):
# #     prompt_description = (
# #         f"Now that the object in the red bounding box has been identified as '{object_name}', please focus on this object and provide a comprehensive description. "
# #         f"Begin your answer with 'The {object_name} is...'. "
# #         f"First, describe its visual attributes in detail—cover aspects such as color, texture, shape, size, material, and any patterns or distinctive features. "
# #         f"Second, if the object is human, provide an extensive description that includes clothing details (specify colors, styles, types of garments, pants, shoes, etc.), "
# #         f"as well as physical features like hair color, hairstyle, eye color, facial characteristics, and observable gestures or motions. "
# #         f"Deduce as many features as possible from the visible information without referencing limitations in image quality."
# #     )
# #     description = get_model(prompt_description, image, mnt=mnt)
# #     return description

# # def get_summary(image_path, mnt=300, plt_img=False):
# #     try:
# #         original_image = Image.open(image_path)
# #     except Exception as e:
# #         print(f"Failed to load original image from {image_path}: {e}")
# #         return None
    
# #     if plt_img:
# #         plt.imshow(original_image)
# #         plt.axis('off')
# #         plt.title("Original Frame for Summarization")
# #         plt.show()
    
# #     prompt_summary = (
# #         "Summarize the environment in the image in one clean, accurate paragraph. "
# #         "Describe the weather conditions, crowd activity, and any identifiable location features without using separate lines or extra breaks. "
# #         "Ensure your answer is concise and coherent."
# #     )
# #     summary = get_model(prompt_summary, original_image, mnt=mnt)
# #     return summary

# # # ----------------- JSON Update Function ------------------

# # def update_json_with_inference(video_name: str, 
# #                                bbox_base: str = "/home/netzone22/chenxiao/dt-out/bbox",
# #                                video_base: str = "/home/netzone22/chenxiao/video",
# #                                output_info_dir: str = "/home/netzone22/chenxiao/dt-out/info",
# #                                summary_frame: str = "00000") -> None:
# #     output_json_path = os.path.join(output_info_dir, f"{video_name}.json")
    
# #     # Load existing JSON if it exists; otherwise, create a new structure.
# #     if os.path.exists(output_json_path):
# #         with open(output_json_path, "r") as json_file:
# #             output_data = json.load(json_file)
# #     else:
# #         output_data = {video_name: {"summary": ""}}
    
# #     video_bbox_path = os.path.join(bbox_base, video_name)

# #     # Process each object folder with a tqdm progress bar.
# #     object_folders = sorted(os.listdir(video_bbox_path))
# #     for object_folder in tqdm(object_folders, desc=f"Processing objects in {video_name}"):
# #         object_path = os.path.join(video_bbox_path, object_folder)
# #         if not os.path.isdir(object_path):
# #             continue

# #         # Initialize object data if not already present.
# #         if object_folder not in output_data[video_name]:
# #             output_data[video_name][object_folder] = {
# #                 "label": None,
# #                 "frames": {},
# #                 "velocity": [],
# #                 "center": [],
# #                 "depth": [],
# #                 "bbox": []
# #             }
        
# #         frame_files = sorted(os.listdir(object_path))
# #         current_label = None  # This will hold the label once we get a non-empty mask.
# #         first_frame = True  # Flag to mark the very first frame processed.
        
# #         # Process each frame in this object folder.
# #         for frame_file in tqdm(frame_files, desc=f"Processing frames in {object_folder}", leave=False):
# #             if not frame_file.lower().endswith(".png"):
# #                 continue
# #             match = re.search(r'frame_(\d+)\.png', frame_file)
# #             if not match:
# #                 continue
# #             frame_id = match.group(1)
# #             frame_path = os.path.join(object_path, frame_file)
# #             try:
# #                 bbox_image = Image.open(frame_path)
# #             except Exception as e:
# #                 print(f"Error loading image {frame_path}: {e}")
# #                 continue

# #             # Convert image to numpy array and check if the mask is all black.
# #             mask_array = np.array(bbox_image)
# #             # If color image, all channels should be zero.
# #             mask_is_empty = np.all(mask_array == 0)

# #             if mask_is_empty:
# #                 # When mask is empty, simply set description accordingly.
# #                 obj_desc = "Object not found in this frame"
# #                 desc_duration = 0
# #                 tqdm.write(f"{object_folder} frame {frame_id}: No object in this frame")
# #                 # For the first frame, keep current_label as None so that it does not propagate.
# #                 if first_frame:
# #                     current_label = None
# #             else:
# #                 # If mask is not empty, run VLM inference.
# #                 if current_label is None:
# #                     # This is the first non-empty mask encountered: get the object label.
# #                     current_label = get_object_name(bbox_image, mnt=128)
# #                 # Now get a detailed description.
# #                 t2 = time.time()
# #                 obj_desc = get_object_description(current_label, bbox_image, mnt=128*10)
# #                 t3 = time.time()
# #                 desc_duration = round(t3 - t2, 4)
# #                 # Optionally, trim the first sentence if needed.
# #                 if '.' in obj_desc:
# #                     obj_desc = obj_desc.split('.', 1)[1].strip()

# #             first_frame = False

# #             # Save the data for this frame.
# #             output_data[video_name][object_folder]["frames"][frame_id] = {
# #                 "label": current_label,  # May be None if still not found.
# #                 "description": obj_desc,
# #                 "description_duration": desc_duration
# #             }
# #             tqdm.write(f"Updated {object_folder} frame {frame_id}: label '{current_label}', description generation time: {desc_duration} seconds")
# #             # Write update into JSON after each frame.
# #             with open(output_json_path, "w") as json_file:
# #                 json.dump(output_data, json_file, indent=4)
    
# #     # Compute video-level summary using the designated frame.
# #     summary_frame_path = os.path.join(video_base, video_name, f"{summary_frame}.jpg")
# #     try:
# #         _ = Image.open(summary_frame_path)
# #     except Exception as e:
# #         print(f"Error loading summary frame {summary_frame_path}: {e}")
# #         summary_text = ""
# #     else:
# #         summary_text = get_summary(summary_frame_path, mnt=1024)
# #     output_data[video_name]["summary"] = summary_text

# #     # Final write to ensure summary is updated.
# #     with open(output_json_path, "w") as json_file:
# #         json.dump(output_data, json_file, indent=4)
# #     print(f"JSON file updated: {output_json_path}")


# # def main():
# #     for vid_name in ["bear"]:
# #         update_json_with_inference(vid_name, summary_frame="00000")

# # if __name__ == "__main__":
# #     main()



# import os
# import json
# import re
# import time
# from PIL import Image
# import matplotlib.pyplot as plt
# import torch
# from tqdm import tqdm
# from transformers import AutoProcessor, AutoModelForImageTextToText
# import numpy as np

# # Set CUDA devices (adjust as needed)
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

# # Load the VLM model and processor
# processor = AutoProcessor.from_pretrained("llava-hf/llava-v1.6-34b-hf")
# model = AutoModelForImageTextToText.from_pretrained(
#     "llava-hf/llava-v1.6-34b-hf",
#     device_map="auto", 
#     torch_dtype=torch.float16
# )
# model.eval()

# # ----------------- VLM Inference Functions ------------------

# def get_model(prompt_text, image, mnt=300):
#     conversation = [
#         {
#             "role": "user",
#             "content": [
#                 {"type": "image"},
#                 {"type": "text", "text": prompt_text},
#             ],
#         },
#     ]
#     text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
#     inputs = processor(
#         images=[image],
#         text=text_prompt,
#         padding=True,
#         return_tensors="pt"
#     ).to(model.device, torch.float16)
    
#     generate_ids = model.generate(**inputs, max_new_tokens=mnt)
#     decoded_text = processor.batch_decode(generate_ids, skip_special_tokens=True)
#     s = decoded_text[0].split("assistant\n")
#     return s[-1]

# def extract_object_from_response(answer):
#     match = re.search(r"is (?:an|a) ([\w\s-]+?)[\.\!\?]?\s*$", answer, re.IGNORECASE)
#     if match:
#         return match.group(1).strip()
#     else:
#         return answer.strip()

# def get_object_name(image, mnt=300):
#     prompt = "Label the object in the red bounding box using a noun word or phrase:"
#     answer = get_model(prompt, image, mnt=mnt)
#     object_name = extract_object_from_response(answer)
#     return object_name

# def get_object_description(object_name, image, mnt=300):
#     prompt_description = (
#         f"Now that the object in the red bounding box has been identified as '{object_name}', please focus on this object and provide a comprehensive description. "
#         f"Begin your answer with 'The {object_name} is...'. "
#         f"First, describe its visual attributes in detail—cover aspects such as color, texture, shape, size, material, and any patterns or distinctive features. "
#         f"Second, if the object is human, provide an extensive description that includes clothing details (specify colors, styles, types of garments, pants, shoes, etc.), "
#         f"as well as physical features like hair color, hairstyle, eye color, facial characteristics, and observable gestures or motions. "
#         f"Deduce as many features as possible from the visible information without referencing limitations in image quality."
#     )
#     description = get_model(prompt_description, image, mnt=mnt)
#     return description

# def get_summary(image_path, mnt=300, plt_img=False):
#     try:
#         original_image = Image.open(image_path)
#     except Exception as e:
#         tqdm.write(f"Failed to load original image from {image_path}: {e}")
#         return None
    
#     if plt_img:
#         plt.imshow(original_image)
#         plt.axis('off')
#         plt.title("Original Frame for Summarization")
#         plt.show()
    
#     prompt_summary = (
#         "Summarize the environment in the image in one clean, accurate paragraph. "
#         "Describe the weather conditions, crowd activity, and any identifiable location features without using separate lines or extra breaks. "
#         "Ensure your answer is concise and coherent."
#     )
#     summary = get_model(prompt_summary, original_image, mnt=mnt)
#     return summary

# # ----------------- JSON Update Function (Extracting from JSON) ------------------

# def update_json_with_inference(video_name: str, 
#                                bbox_base: str = "/home/netzone22/chenxiao/dt-out/bbox",
#                                video_base: str = "/home/netzone22/chenxiao/video",
#                                output_info_dir: str = "/home/netzone22/chenxiao/dt-out/info",
#                                summary_frame: str = "00000") -> None:
#     output_json_path = os.path.join(output_info_dir, f"{video_name}.json")
    
#     if not os.path.exists(output_json_path):
#         tqdm.write(f"JSON file not found for video '{video_name}' at {output_json_path}. Exiting.")
#         return
    
#     with open(output_json_path, "r") as json_file:
#         output_data = json.load(json_file)
    
#     if video_name not in output_data:
#         tqdm.write(f"Video '{video_name}' not found in JSON structure. Exiting.")
#         return

#     # Process each object folder (skip the "summary" key)
#     object_folders = [key for key in output_data[video_name].keys() if key != "summary"]
#     for object_folder in tqdm(object_folders, desc="Processing object folders", position=0):
#         obj_data = output_data[video_name][object_folder]
#         if "frames" not in obj_data:
#             tqdm.write(f"Object folder '{object_folder}' has no 'frames' key. Skipping.")
#             continue
        
#         frames_data = obj_data["frames"]
#         # Use object-level label if it exists; otherwise, set to None.
#         current_label = obj_data.get("label")
        
#         for frame_id in tqdm(list(frames_data.keys()), desc=f"Frames in {object_folder}", position=1, leave=False):
#             bbox_file = os.path.join(bbox_base, video_name, object_folder, f"frame_{frame_id}.png")
#             if not os.path.exists(bbox_file):
#                 tqdm.write(f"BBox file not found: {bbox_file} (object: {object_folder}, frame: {frame_id})")
#                 continue
#             try:
#                 bbox_image = Image.open(bbox_file)
#             except Exception as e:
#                 tqdm.write(f"Error loading bbox file {bbox_file}: {e}")
#                 continue

#             # Skip inference if description already exists.
#             if frames_data[frame_id].get("description"):
#                 continue

#             np_image = np.array(bbox_image)
#             if np.all(np_image == 0):
#                 obj_desc = "Object not found in this frame"
#                 desc_duration = 0
#             else:
#                 if not current_label:
#                     current_label = get_object_name(bbox_image, mnt=128)
#                     if current_label:
#                         output_data[video_name][object_folder]["label"] = current_label
#                     else:
#                         tqdm.write(f"Warning: Inference for label returned empty for {object_folder} frame {frame_id}")
#                 t2 = time.time()
#                 obj_desc = get_object_description(current_label, bbox_image, mnt=128*10)
#                 t3 = time.time()
#                 desc_duration = round(t3 - t2, 4)
#                 if '.' in obj_desc:
#                     obj_desc = obj_desc.split('.', 1)[1].strip()
#             frames_data[frame_id]["description"] = obj_desc
#             frames_data[frame_id]["description_duration"] = desc_duration
#             tqdm.write(f"Updated {object_folder} frame {frame_id}: label '{current_label}', description time {desc_duration}s")
#             with open(output_json_path, "w") as json_file:
#                 json.dump(output_data, json_file, indent=4)
    
#     # Update video-level summary.
#     summary_frame_path = os.path.join(video_base, video_name, f"{summary_frame}.jpg")
#     try:
#         _ = Image.open(summary_frame_path)
#     except Exception as e:
#         tqdm.write(f"Error loading summary frame {summary_frame_path}: {e}")
#         summary_text = ""
#     else:
#         summary_text = get_summary(summary_frame_path, mnt=1024)
#     output_data[video_name]["summary"] = summary_text

#     with open(output_json_path, "w") as json_file:
#         json.dump(output_data, json_file, indent=4)
#     tqdm.write(f"JSON file updated: {output_json_path}")

# # ----------------- Main Loop ------------------

# def main():
#     bbox_base = "/home/netzone22/chenxiao/dt-out/bbox"
#     # Get all video names under bbox_base.
#     all_videos = os.listdir(bbox_base)
#     # Filter out videos that start with "sav", "bear", or "bike-packing".
#     filtered_videos = sorted([v for v in all_videos if not v.startswith("sav")])
    
#     for video_name in tqdm(filtered_videos, desc="Processing videos", position=0):
#         start_time = time.time()
#         update_json_with_inference(video_name, summary_frame="00000")
#         total_time = time.time() - start_time
#         tqdm.write(f"Video '{video_name}' processed in {total_time:.2f} seconds.")

# if __name__ == "__main__":
#     main()




###########################################
# Only sav and sav[0:70] after sorted
# import os
# import json
# import re
# import time
# from PIL import Image
# import matplotlib.pyplot as plt
# import torch
# from tqdm import tqdm
# from transformers import AutoProcessor, AutoModelForImageTextToText
# import numpy as np

# # Set CUDA devices (adjust as needed)
# os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
# # os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

# # Load the VLM model and processor
# processor = AutoProcessor.from_pretrained("llava-hf/llava-v1.6-34b-hf")
# model = AutoModelForImageTextToText.from_pretrained(
#     "llava-hf/llava-v1.6-34b-hf",
#     device_map="auto", 
#     torch_dtype=torch.float16
# )
# model.eval()

# # ----------------- VLM Inference Functions ------------------

# def get_model(prompt_text, image, mnt=300):
#     conversation = [
#         {
#             "role": "user",
#             "content": [
#                 {"type": "image"},
#                 {"type": "text", "text": prompt_text},
#             ],
#         },
#     ]
#     text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
#     inputs = processor(
#         images=[image],
#         text=text_prompt,
#         padding=True,
#         return_tensors="pt"
#     ).to(model.device, torch.float16)
    
#     generate_ids = model.generate(**inputs, max_new_tokens=mnt)
#     decoded_text = processor.batch_decode(generate_ids, skip_special_tokens=True)
#     s = decoded_text[0].split("assistant\n")
#     return s[-1]

# def extract_object_from_response(answer):
#     match = re.search(r"is (?:an|a) ([\w\s-]+?)[\.\!\?]?\s*$", answer, re.IGNORECASE)
#     if match:
#         return match.group(1).strip()
#     else:
#         return answer.strip()

# def get_object_name(image, mnt=300):
#     prompt = "Label the object in the red bounding box using a noun word or phrase:"
#     answer = get_model(prompt, image, mnt=mnt)
#     object_name = extract_object_from_response(answer)
#     return object_name

# def get_object_description(object_name, image, mnt=300):
#     prompt_description = (
#         f"Now that the object in the red bounding box has been identified as '{object_name}', please focus on this object and provide a comprehensive description. "
#         f"Begin your answer with 'The {object_name} is...'. "
#         f"First, describe its visual attributes in detail—cover aspects such as color, texture, shape, size, material, and any patterns or distinctive features. "
#         f"Second, if the object is human, provide an extensive description that includes clothing details (specify colors, styles, types of garments, pants, shoes, etc.), "
#         f"as well as physical features like hair color, hairstyle, eye color, facial characteristics, and observable gestures or motions. "
#         f"Deduce as many features as possible from the visible information without referencing limitations in image quality."
#     )
#     description = get_model(prompt_description, image, mnt=mnt)
#     return description

# def get_summary(image_path, mnt=300, plt_img=False):
#     try:
#         original_image = Image.open(image_path)
#     except Exception as e:
#         tqdm.write(f"Failed to load original image from {image_path}: {e}")
#         return None
    
#     if plt_img:
#         plt.imshow(original_image)
#         plt.axis('off')
#         plt.title("Original Frame for Summarization")
#         plt.show()
    
#     prompt_summary = (
#         "Summarize the environment in the image in one clean, accurate paragraph. "
#         "Describe the weather conditions, crowd activity, and any identifiable location features without using separate lines or extra breaks. "
#         "Ensure your answer is concise and coherent."
#     )
#     summary = get_model(prompt_summary, original_image, mnt=mnt)
#     return summary

# # ----------------- JSON Update Function (Extracting from JSON) ------------------

# def collapse_depth_lists(json_str):
#     """
#     Finds occurrences of a "depth" key with a list value and rewrites the list
#     to be on one line by removing extra whitespace and newlines.
#     """
#     def replacer(match):
#         key_part = match.group(1)  # e.g. "depth": 
#         content = match.group(2)   # content of the list, possibly with newlines
#         trailing = match.group(3)  # any trailing comma
#         # Collapse all whitespace in the list's content into a single space.
#         single_line_content = " ".join(content.split())
#         return f'{key_part}[{single_line_content}]{trailing}'

#     # This regex matches the "depth" key with its array value.
#     pattern = r'("depth":\s*)\[(.*?)\](,?)'
#     return re.sub(pattern, replacer, json_str, flags=re.DOTALL)

# def process_video(video_name, base_bbox_dir, output_info_dir, allowed_keys):
#     """
#     Process the info JSON for a single video, but only for videos whose name starts with "sav".
#     This function does the original functionality: updating/creating a JSON file based on the
#     corresponding bbox directory for the video.
#     """
#     if not video_name.startswith("sav"):
#         return

#     video_bbox_path = os.path.join(base_bbox_dir, video_name)
#     output_json_path = os.path.join(output_info_dir, f"{video_name}.json")

#     if os.path.exists(output_json_path):
#         with open(output_json_path, "r") as json_file:
#             output_data = json.load(json_file)
#         tqdm.write(f"JSON file exists, updating structure: {output_json_path}")
#     else:
#         output_data = {video_name: {"summary": "", "spatial_sum": ""}}
#         tqdm.write(f"Creating new JSON file structure for: {output_json_path}")

#     if video_name not in output_data:
#         output_data[video_name] = {"summary": "", "spatial_sum": ""}
#     else:
#         if "depth_sum" in output_data[video_name]:
#             del output_data[video_name]["depth_sum"]
#         if "spatial_sum" not in output_data[video_name]:
#             output_data[video_name]["spatial_sum"] = ""
#         video_entry = output_data[video_name]
#         new_video_entry = {
#             "summary": video_entry.get("summary", ""),
#             "spatial_sum": video_entry.get("spatial_sum", "")
#         }
#         for key, value in video_entry.items():
#             if key not in ("summary", "spatial_sum"):
#                 new_video_entry[key] = value
#         output_data[video_name] = new_video_entry

#     video_data = output_data[video_name]

#     for object_folder in sorted(os.listdir(video_bbox_path)):
#         object_path = os.path.join(video_bbox_path, object_folder)
#         if not os.path.isdir(object_path):
#             continue

#         if object_folder in video_data:
#             folder_data = video_data[object_folder]
#             for key in list(folder_data.keys()):
#                 if key not in allowed_keys:
#                     tqdm.write(f"Removing unsupported key '{key}' from object '{object_folder}'")
#                     del folder_data[key]
#             for key, default_val in allowed_keys.items():
#                 if key not in folder_data:
#                     folder_data[key] = default_val
#         else:
#             video_data[object_folder] = allowed_keys.copy()
#             folder_data = video_data[object_folder]

#         bbox_frames = set()
#         for frame_file in sorted(os.listdir(object_path)):
#             if not frame_file.lower().endswith(".png"):
#                 continue

#             match = re.search(r'frame_(\d+)\.png', frame_file)
#             if not match:
#                 continue
#             frame_id = match.group(1)
#             bbox_frames.add(frame_id)

#             if frame_id not in folder_data["frames"]:
#                 folder_data["frames"][frame_id] = {
#                     "description": "",
#                     "description_duration": 0.0
#                 }
        
#         frames_to_prune = [fid for fid in list(folder_data["frames"].keys()) if fid not in bbox_frames]
#         for fid in frames_to_prune:
#             tqdm.write(f"Pruning frame {fid} from object '{object_folder}' as it no longer exists in bbox")
#             del folder_data["frames"][fid]

#     json_str = json.dumps(output_data, indent=4)
#     json_str = collapse_depth_lists(json_str)
#     with open(output_json_path, "w") as json_file:
#         json_file.write(json_str)
    
#     tqdm.write(f"JSON file generated/updated: {output_json_path}")

# def update_json_with_inference(video_name: str, 
#                                bbox_base: str = "/home/netzone22/chenxiao/dt-out/bbox",
#                                video_base: str = "/home/netzone22/chenxiao/video",
#                                output_info_dir: str = "/home/netzone22/chenxiao/dt-out/info",
#                                summary_frame: str = "00000") -> None:
#     output_json_path = os.path.join(output_info_dir, f"{video_name}.json")
    
#     if not os.path.exists(output_json_path):
#         tqdm.write(f"JSON file not found for video '{video_name}' at {output_json_path}. Exiting.")
#         return
    
#     with open(output_json_path, "r") as json_file:
#         output_data = json.load(json_file)
    
#     if video_name not in output_data:
#         tqdm.write(f"Video '{video_name}' not found in JSON structure. Exiting.")
#         return

#     object_folders = [key for key in output_data[video_name].keys() if key != "summary"]
#     for object_folder in tqdm(object_folders, desc="Processing object folders", position=0):
#         obj_data = output_data[video_name][object_folder]
#         if "frames" not in obj_data:
#             tqdm.write(f"Object folder '{object_folder}' has no 'frames' key. Skipping.")
#             continue
        
#         frames_data = obj_data["frames"]
#         current_label = obj_data.get("label")
        
#         for frame_id in tqdm(list(frames_data.keys()), desc=f"Frames in {object_folder}", position=1, leave=False):
#             bbox_file = os.path.join(bbox_base, video_name, object_folder, f"frame_{frame_id}.png")
#             if not os.path.exists(bbox_file):
#                 tqdm.write(f"BBox file not found: {bbox_file} (object: {object_folder}, frame: {frame_id})")
#                 continue
#             try:
#                 bbox_image = Image.open(bbox_file)
#             except Exception as e:
#                 tqdm.write(f"Error loading bbox file {bbox_file}: {e}")
#                 continue

#             if frames_data[frame_id].get("description"):
#                 continue

#             np_image = np.array(bbox_image)
#             if np.all(np_image == 0):
#                 obj_desc = "Object not found in this frame"
#                 desc_duration = 0
#             else:
#                 if not current_label:
#                     current_label = get_object_name(bbox_image, mnt=128)
#                     if current_label:
#                         output_data[video_name][object_folder]["label"] = current_label
#                     else:
#                         tqdm.write(f"Warning: Inference for label returned empty for {object_folder} frame {frame_id}")
#                 t2 = time.time()
#                 obj_desc = get_object_description(current_label, bbox_image, mnt=128*10)
#                 t3 = time.time()
#                 desc_duration = round(t3 - t2, 4)
#                 if '.' in obj_desc:
#                     obj_desc = obj_desc.split('.', 1)[1].strip()
#             frames_data[frame_id]["description"] = obj_desc
#             frames_data[frame_id]["description_duration"] = desc_duration
#             tqdm.write(f"Updated {object_folder} frame {frame_id}: label '{current_label}', description time {desc_duration}s")
#             with open(output_json_path, "w") as json_file:
#                 json.dump(output_data, json_file, indent=4)
    
#     summary_frame_path = os.path.join(video_base, video_name, f"{summary_frame}.jpg")
#     try:
#         _ = Image.open(summary_frame_path)
#     except Exception as e:
#         tqdm.write(f"Error loading summary frame {summary_frame_path}: {e}")
#         summary_text = ""
#     else:
#         summary_text = get_summary(summary_frame_path, mnt=1024)
#     output_data[video_name]["summary"] = summary_text

#     with open(output_json_path, "w") as json_file:
#         json.dump(output_data, json_file, indent=4)
#     tqdm.write(f"JSON file updated: {output_json_path}")

# def main():
#     base_bbox_dir = "/home/netzone22/chenxiao/dt-out/bbox"
#     output_info_dir = "/home/netzone22/chenxiao/dt-out/info"
#     os.makedirs(output_info_dir, exist_ok=True)

#     # Process only video names that start with "sav" and take only the first 70 from the sorted list.
#     video_names = sorted([v for v in os.listdir(base_bbox_dir) if v.startswith("sav")])
#     video_names = video_names[70:]

#     allowed_keys = {
#         "spatial_sum": "",
#         "label": "",
#         "frames": {},
#         "depth": [],
#         "area": [],
#         "center": [],
#     }

#     for video_name in video_names:
#         process_video(video_name, base_bbox_dir, output_info_dir, allowed_keys)
#         update_json_with_inference(video_name)
    
#     # Optionally, you could run additional processing for VLM inference on JSON info here.

# if __name__ == "__main__":
#     main()
































import os
import json
import re
import time
from PIL import Image
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForImageTextToText
import numpy as np

# Set CUDA devices (adjust as needed)
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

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
        tqdm.write(f"Failed to load original image from {image_path}: {e}")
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

# ----------------- JSON Update Function (Extracting from JSON) ------------------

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

    pattern = r'("depth":\s*)\[(.*?)\](,?)'
    return re.sub(pattern, replacer, json_str, flags=re.DOTALL)

def process_video(video_name, base_bbox_dir, output_info_dir, allowed_keys):
    """
    Process the info JSON for a single video, but only for videos whose name starts with "sav".
    Updates/creates a JSON file based on the corresponding bbox directory for the video.
    """
    # if not video_name.startswith("sav"):
    #     return

    video_bbox_path = os.path.join(base_bbox_dir, video_name)
    output_json_path = os.path.join(output_info_dir, f"{video_name}.json")

    if os.path.exists(output_json_path):
        with open(output_json_path, "r") as json_file:
            output_data = json.load(json_file)
        tqdm.write(f"JSON file exists, updating structure: {output_json_path}")
    else:
        output_data = {video_name: {"summary": "", "spatial_sum": ""}}
        tqdm.write(f"Creating new JSON file structure for: {output_json_path}")

    if video_name not in output_data:
        output_data[video_name] = {"summary": "", "spatial_sum": ""}
    else:
        if "depth_sum" in output_data[video_name]:
            del output_data[video_name]["depth_sum"]
        if "spatial_sum" not in output_data[video_name]:
            output_data[video_name]["spatial_sum"] = ""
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

    for object_folder in sorted(os.listdir(video_bbox_path)):
        object_path = os.path.join(video_bbox_path, object_folder)
        if not os.path.isdir(object_path):
            continue

        if object_folder in video_data:
            folder_data = video_data[object_folder]
            for key in list(folder_data.keys()):
                if key not in allowed_keys:
                    tqdm.write(f"Removing unsupported key '{key}' from object '{object_folder}'")
                    del folder_data[key]
            for key, default_val in allowed_keys.items():
                if key not in folder_data:
                    folder_data[key] = default_val
        else:
            video_data[object_folder] = allowed_keys.copy()
            folder_data = video_data[object_folder]

        bbox_frames = set()
        for frame_file in sorted(os.listdir(object_path)):
            if not frame_file.lower().endswith(".png"):
                continue

            match = re.search(r'frame_(\d+)\.png', frame_file)
            if not match:
                continue
            frame_id = match.group(1)
            bbox_frames.add(frame_id)

            # Only add frames that are not already filled.
            if frame_id not in folder_data["frames"]:
                folder_data["frames"][frame_id] = {
                    "description": "",
                    "description_duration": 0.0
                }
        
        # Prune frames that do not exist in the bbox directory.
        frames_to_prune = [fid for fid in list(folder_data["frames"].keys()) if fid not in bbox_frames]
        for fid in frames_to_prune:
            tqdm.write(f"Pruning frame {fid} from object '{object_folder}' as it no longer exists in bbox")
            del folder_data["frames"][fid]

    json_str = json.dumps(output_data, indent=4)
    json_str = collapse_depth_lists(json_str)
    with open(output_json_path, "w") as json_file:
        json_file.write(json_str)
    
    tqdm.write(f"JSON file generated/updated: {output_json_path}")

def update_json_with_inference(video_name: str, 
                               bbox_base: str = "/home/netzone22/chenxiao/dt-out/bbox",
                               video_base: str = "/home/netzone22/chenxiao/video",
                               output_info_dir: str = "/home/netzone22/chenxiao/dt-out/info",
                               summary_frame: str = "00000") -> None:
    output_json_path = os.path.join(output_info_dir, f"{video_name}.json")
    
    if not os.path.exists(output_json_path):
        tqdm.write(f"JSON file not found for video '{video_name}' at {output_json_path}. Exiting.")
        return
    
    with open(output_json_path, "r") as json_file:
        output_data = json.load(json_file)
    
    if video_name not in output_data:
        tqdm.write(f"Video '{video_name}' not found in JSON structure. Exiting.")
        return

    object_folders = [key for key in output_data[video_name].keys() if key != "summary"]
    for object_folder in tqdm(object_folders, desc="Processing object folders", position=0):
        obj_data = output_data[video_name][object_folder]
        if "frames" not in obj_data:
            tqdm.write(f"Object folder '{object_folder}' has no 'frames' key. Skipping.")
            continue
        
        frames_data = obj_data["frames"]
        current_label = obj_data.get("label")
        
        for frame_id in tqdm(list(frames_data.keys()), desc=f"Frames in {object_folder}", position=1, leave=False):
            # If description already exists and is non-empty, skip processing.
            if frames_data[frame_id].get("description", "").strip():
                continue
            
            bbox_file = os.path.join(bbox_base, video_name, object_folder, f"frame_{frame_id}.png")
            if not os.path.exists(bbox_file):
                tqdm.write(f"BBox file not found: {bbox_file} (object: {object_folder}, frame: {frame_id})")
                continue
            try:
                bbox_image = Image.open(bbox_file)
            except Exception as e:
                tqdm.write(f"Error loading bbox file {bbox_file}: {e}")
                continue

            np_image = np.array(bbox_image)
            if np.all(np_image == 0):
                obj_desc = "Object not found in this frame"
                desc_duration = 0
            else:
                if not current_label:
                    current_label = get_object_name(bbox_image, mnt=128)
                    if current_label:
                        output_data[video_name][object_folder]["label"] = current_label
                    else:
                        tqdm.write(f"Warning: Inference for label returned empty for {object_folder} frame {frame_id}")
                t2 = time.time()
                obj_desc = get_object_description(current_label, bbox_image, mnt=128*10)
                t3 = time.time()
                desc_duration = round(t3 - t2, 4)
                if '.' in obj_desc:
                    obj_desc = obj_desc.split('.', 1)[1].strip()
            frames_data[frame_id]["description"] = obj_desc
            frames_data[frame_id]["description_duration"] = desc_duration
            tqdm.write(f"Updated {object_folder} frame {frame_id}: label '{current_label}', description time {desc_duration}s")
            with open(output_json_path, "w") as json_file:
                json.dump(output_data, json_file, indent=4)
    
    # Check if summary already exists and is non-empty.
    if output_data[video_name].get("summary", "").strip():
        tqdm.write(f"Summary already exists for video '{video_name}', skipping summary inference.")
    else:
        summary_frame_path = os.path.join(video_base, video_name, f"{summary_frame}.jpg")
        try:
            _ = Image.open(summary_frame_path)
        except Exception as e:
            tqdm.write(f"Error loading summary frame {summary_frame_path}: {e}")
            summary_text = ""
        else:
            summary_text = get_summary(summary_frame_path, mnt=1024)
        output_data[video_name]["summary"] = summary_text
        with open(output_json_path, "w") as json_file:
            json.dump(output_data, json_file, indent=4)
        tqdm.write(f"Summary updated for video '{video_name}'.")
    
    tqdm.write(f"JSON file updated: {output_json_path}")

def main():
    base_bbox_dir = "/home/netzone22/chenxiao/dt-out/bbox"
    output_info_dir = "/home/netzone22/chenxiao/dt-out/info"
    os.makedirs(output_info_dir, exist_ok=True)

    # Process only video names that start with "sav" and take only the first 70 from the sorted list.
    # video_names = sorted([v for v in os.listdir(base_bbox_dir) if v.startswith("sav")])
    video_names = ["shooting","tennis","train"]
    # video_names = video_names[80:]

    allowed_keys = {
        "label": "",
        "frames": {},
        "depth": [],
        "area": [],
        "center": [],
    }

    for video_name in video_names:
        process_video(video_name, base_bbox_dir, output_info_dir, allowed_keys)
        update_json_with_inference(video_name)
    

if __name__ == "__main__":
    main()





# # Re-describe the object
# import os
# import json
# import re
# import time
# from PIL import Image
# import torch
# from tqdm import tqdm
# from transformers import AutoProcessor, AutoModelForImageTextToText
# import numpy as np

# # Set CUDA devices (adjust as needed)
# os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7"
# # os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"

# # Load the VLM model and processor
# processor = AutoProcessor.from_pretrained("llava-hf/llava-v1.6-34b-hf")
# model = AutoModelForImageTextToText.from_pretrained(
#     "llava-hf/llava-v1.6-34b-hf",
#     device_map="auto",
#     torch_dtype=torch.float16
# )
# model.eval()

# # ----------------- VLM Inference Functions ------------------

# def get_model(prompt_text, image, mnt=300):
#     conversation = [
#         {
#             "role": "user",
#             "content": [
#                 {"type": "image"},
#                 {"type": "text", "text": prompt_text},
#             ],
#         },
#     ]
#     text_prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
#     inputs = processor(
#         images=[image],
#         text=text_prompt,
#         padding=True,
#         return_tensors="pt"
#     ).to(model.device, torch.float16)
    
#     generate_ids = model.generate(**inputs, max_new_tokens=mnt)
#     decoded = processor.batch_decode(generate_ids, skip_special_tokens=True)
#     parts = decoded[0].split("assistant\n")
#     return parts[-1].strip()

# def get_object_description(object_name, image, mnt=300):
#     prompt = (
#         f"Now that the object in the red bounding box has been identified as '{object_name}', "
#         "please focus on this object and provide a comprehensive description. "
#         f"Begin your answer with 'The {object_name} is...'. "
#         "First, describe its visual attributes in detail—cover aspects such as color, texture, shape, size, material, "
#         "and any patterns or distinctive features. "
#         "Second, if the object is human, provide an extensive description that includes clothing details "
#         "(specify colors, styles, types of garments, pants, shoes, etc.), as well as physical features "
#         "like hair color, hairstyle, eye color, facial characteristics, and observable gestures or motions. "
#         "Deduce as many features as possible from the visible information without referencing limitations in image quality."
#     )
#     return get_model(prompt, image, mnt=mnt)

# # ----------------- JSON Depth Collapse ------------------

# def collapse_depth_lists(json_str):
#     def repl(m):
#         key, content, trailing = m.group(1), m.group(2), m.group(3)
#         one_line = " ".join(content.split())
#         return f"{key}[{one_line}]{trailing}"
#     pattern = r'("depth":\s*)\[(.*?)\](,?)'
#     return re.sub(pattern, repl, json_str, flags=re.DOTALL)

# # ----------------- JSON Processing ------------------

# def process_video(video_name, base_bbox_dir, output_info_dir, allowed_keys):
#     # if not video_name.startswith("sav"):
#     #     return
#     bbox_path = os.path.join(base_bbox_dir, video_name)
#     json_path = os.path.join(output_info_dir, f"{video_name}.json")

#     if os.path.exists(json_path):
#         with open(json_path) as jf:
#             data = json.load(jf)
#         tqdm.write(f"Updating existing JSON: {json_path}")
#     else:
#         data = {video_name: {"summary": "", "spatial_sum": ""}}
#         tqdm.write(f"Creating new JSON for: {json_path}")

#     entry = data.setdefault(video_name, {"summary": "", "spatial_sum": ""})
#     entry.pop("depth_sum", None)
#     entry.setdefault("spatial_sum", "")

#     for obj in sorted(os.listdir(bbox_path)):
#         obj_dir = os.path.join(bbox_path, obj)
#         if not os.path.isdir(obj_dir):
#             continue
#         folder_data = entry.setdefault(obj, json.loads(json.dumps(allowed_keys)))
#         # prune unsupported keys
#         for k in list(folder_data):
#             if k not in allowed_keys:
#                 tqdm.write(f" Removing key {k} from {obj}")
#                 folder_data.pop(k)
#         # fill missing keys
#         for k, dv in allowed_keys.items():
#             folder_data.setdefault(k, dv)

#         # sync frames
#         frames = set()
#         for fn in sorted(os.listdir(obj_dir)):
#             if fn.lower().endswith(".png"):
#                 m = re.match(r"frame_(\d+)\.png", fn)
#                 if m:
#                     frames.add(m.group(1))
#         fd = folder_data["frames"]
#         for fid in frames:
#             fd.setdefault(fid, {"description": "", "description_duration": 0.0})
#         for fid in list(fd):
#             if fid not in frames:
#                 tqdm.write(f" Pruning frame {fid} in {obj}")
#                 fd.pop(fid)

#     jstr = json.dumps(data, indent=4)
#     jstr = collapse_depth_lists(jstr)
#     with open(json_path, "w") as jf:
#         jf.write(jstr)
#     tqdm.write(f"Saved JSON: {json_path}")

# def update_json_with_inference(
#     video_name: str,
#     bbox_base: str = "/home/netzone22/chenxiao/dt-out/bbox",
#     output_info_dir: str = "/home/netzone22/chenxiao/dt-out/info",
# ) -> None:
#     json_path = os.path.join(output_info_dir, f"{video_name}.json")
#     if not os.path.exists(json_path):
#         tqdm.write(f"JSON not found: {json_path}")
#         return

#     with open(json_path, "r") as jf:
#         data = json.load(jf)

#     vid_entry = data.get(video_name, {})
#     if not isinstance(vid_entry, dict):
#         tqdm.write(f"Malformed entry for {video_name}, expected dict.")
#         return

#     # Iterate only over object entries (skip summary and spatial_sum)
#     for obj, obj_data in tqdm(vid_entry.items(), desc="Objects", position=0):
#         if not isinstance(obj_data, dict):
#             continue
#         if obj in ("summary", "spatial_sum"):
#             continue

#         label = obj_data.get("label", "").strip()
#         if not label:
#             tqdm.write(f"  Skipping '{obj}' (empty label)")
#             continue

#         frames = obj_data.get("frames", {})
#         for fid in tqdm(frames, desc=f"Frames in {obj}", position=1, leave=False):
#             if frames[fid].get("description", "").strip():
#                 continue

#             bbox_file = os.path.join(bbox_base, video_name, obj, f"frame_{fid}.png")
#             if not os.path.exists(bbox_file):
#                 tqdm.write(f"    Missing bbox: {bbox_file}")
#                 continue
#             try:
#                 img = Image.open(bbox_file)
#             except Exception as e:
#                 tqdm.write(f"    Error opening {bbox_file}: {e}")
#                 continue

#             t0 = time.time()
#             desc = get_object_description(label, img, mnt=1280)
#             dt = round(time.time() - t0, 4)

#             frames[fid]["description"] = desc.strip()
#             frames[fid]["description_duration"] = dt
#             tqdm.write(f"    {obj}@{fid}: {dt}s")

#             # persist immediately
#             with open(json_path, "w") as jf:
#                 json.dump(data, jf, indent=4)


# def main():
#     base_bbox_dir   = "/home/netzone22/chenxiao/dt-out/bbox"
#     output_info_dir = "/home/netzone22/chenxiao/dt-out/info"
#     os.makedirs(output_info_dir, exist_ok=True)

#     # comment out broad listing; process only sav_000425
#     # video_names = sorted([v for v in os.listdir(base_bbox_dir) if v.startswith("sav")])
#     # video_names = video_names[80:]
#     video_names = ["shooting","tennis","train"]

#     allowed_keys = {
#         "label": "",
#         "frames": {},
#         "depth": [],
#         "area": [],
#         "center": [],
#     }

#     for vid in video_names:
#         process_video(vid, base_bbox_dir, output_info_dir, allowed_keys)
#         update_json_with_inference(vid)

# if __name__ == "__main__":
#     main()

