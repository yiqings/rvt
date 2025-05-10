from chatgpt_interface import get_chatgpt
import json
import os


def main():
    depth_prompt_path = "dt/depth_prompt.txt"
    with open(depth_prompt_path, "r", encoding="utf-8") as f:
        depth_prompt = f.read()


    videos = [f for f in os.listdir("video") if f.startswith("s") or f.startswith("t")]
    for video in videos:
        try:
            with open(os.path.join("dt-out/info", f"{video}.json")) as f:
                dt = json.load(f)
        except:
            continue
        depth = {}
        for obj, value in dt[video].items():
            if not obj.startswith("obj"):
                continue
            depth[obj] = value["depth"]
        depth_description = get_chatgpt(depth_prompt, f"The depth of the objects: {depth}")
        dt[video]["spatial_sum"] = depth_description[0]
        with open(os.path.join("dt-out/info", f"{video}.json"), "w", encoding="utf-8") as f:
            json.dump(dt, f, indent=4)

if __name__ == '__main__':
    main()
