import os
from function.common.gpt_models import completion_kwargs
from function.common.openai_utils import get_client, encode_image
from function.common import usage

default_prompt = "Generate a descriptive caption for the given image. Please respond only with the caption!"
default_prompt_2 = ("Generate a caption to the given image that is descriptive and precise."
                    "Focus on identifying the key elements or actions visible in the image using very simple language"
                    "without adding interpretations, subjective opinions, or unnecessary details."
                    "Please respond only with the caption!")
default_prompt_3 = ("Generate a caption to the given image that is descriptive and precise."
                    "Focus on identifying the key elements or actions visible in the image without adding interpretations, subjective opinions, or unnecessary details."
                    "Respond in simple language as if you are explaining it to a 5 year old child."
                    "Please respond only with the caption!")

default_prompt_4 = ("Generate a caption to the given image that is descriptive and precise."
                    "Focus on identifying the key elements or actions visible in the image without adding"
                    "interpretations, subjective opinions, or unnecessary details."
                    "The caption will be used to identify potential bias keywords within the miss-classified images"
                    "Please respond only with the caption!")


# Prompt used for every GPT caption. Part of the caption pool's meta.json, so changing it
# makes b2t.py refuse to mix the new captions with the ones already in the pool.
CAPTION_PROMPT = default_prompt_2
# Output token limit of a caption, the same for every prompt and high enough for a detailed description.
# Only used tokens are paid for, but a caption that hits the limit is rejected and paid for again on
# every retry. Also part of meta.json.
CAPTION_MAX_TOKENS = 1000


class CaptionError(Exception):
    """The model gave no usable caption (empty answer, refusal, cut off). Nothing is cached for the image."""


def construct_message(prompt, image_path):
    # Getting the base64 string
    base64_image = encode_image(image_path)
    message = [
        {
        "role": "user",
        "content": [
            {
            "type": "text",
            "text": prompt,
            },
            {
            "type": "image_url",
            "image_url": {
                "url":  f"data:image/jpeg;base64,{base64_image}"
            },
            },
        ],
        }
    ]
    return message


def generate_gpt_caption(img_path, prompt=CAPTION_PROMPT, model="gpt-4o-mini", max_tokens=CAPTION_MAX_TOKENS):
    message = construct_message(prompt, img_path)
    chat_completion = get_client().chat.completions.create(
        messages=message,
        model=model,
        **completion_kwargs(model, max_tokens),
    )
    usage.record(model, chat_completion, image=os.path.basename(img_path))
    choice = chat_completion.choices[0]
    caption = choice.message.content
    if choice.finish_reason == "length":
        raise CaptionError(f"cut off at the output token limit ({max_tokens}, CAPTION_MAX_TOKENS)")
    if caption is None or not caption.strip():
        refusal = getattr(choice.message, "refusal", None)
        if refusal:
            raise CaptionError(f"refused: {refusal}")
        raise CaptionError(f"empty answer (finish_reason={choice.finish_reason})")
    return caption
