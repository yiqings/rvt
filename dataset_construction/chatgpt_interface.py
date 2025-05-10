from openai import OpenAI
import os
import base64
import time

def get_chatgpt(sys_prompt, user_prompt, json_out=False, model=None, times=1):
    #Connect to ChatGPT Api
    client = OpenAI(api_key="KEY")
    

    try:
        if json_out:
            if model is None:
                #Response from ChatGPT in json file
                completion = client.beta.chat.completions.parse(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    response_format={"type": "json_object"}
                )

            else:
                #Response from ChatGPT in json file
                completion = client.beta.chat.completions.parse(
                    model="gpt-4o",
                    messages=[{"role": "system", "content": sys_prompt},
                        {
                            "role": "user",
                            "content": user_prompt
                        }
                    ],
                    n=times,
                    response_format=model
                )

        else:

            #Response from ChatGPT in text file
            completion = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                n=times
            )
        
    except:
        time.sleep(60)
        if json_out:
            if model is None:
                #Response from ChatGPT in json file
                completion = client.beta.chat.completions.parse(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    response_format={"type": "json_object"}
                )

            else:
                #Response from ChatGPT in json file
                completion = client.beta.chat.completions.parse(
                    model="gpt-4o",
                    messages=[{"role": "system", "content": sys_prompt},
                        {
                            "role": "user",
                            "content": user_prompt
                        }
                    ],
                    n=times,
                    response_format=model
                )

        else:

            #Response from ChatGPT in text file
            completion = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                n=times
            )

            
    #Extract content
    texts = []
    for i in range(times):
        texts.append(completion.choices[i].message.content)

    return texts


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")


def make_prompt(text, image):
    return [
                { "type": "text", "text": text },
#                {
#                    "type": "image_url",
#                    "image_url": {
#                        "url": f"data:image/jpeg;base64,{image}",
#                    },
#                },
            ]

    
