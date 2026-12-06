from function.common.gpt_models import completion_kwargs
from function.common.openai_utils import get_client, extract_list_from_string
from function.common import usage

default_prompt = ("Analyse the following captions which belong to misclassified images of a single class. Please find 10 to 20 potential bias keywords!"
                  "captions = {captions}"
                  "Please respond only with the 10 to 20 bias keywords in a python list!")


def construct_message(prompt, captions):
    prompt = prompt.replace("{captions}", str(captions))
    message = [
        {
        "role": "user",
        "content": [
            {
            "type": "text",
            "text": prompt,
            },
        ],
        }
    ]
    return message


def extract_gpt_keywords(captions, prompt=default_prompt, model="gpt-4o-mini"):
    message = construct_message(prompt, captions)
    chat_completion = get_client().chat.completions.create(
        messages=message,
        model=model,
        **completion_kwargs(model),
    )
    usage.record(model, chat_completion)
    if chat_completion.choices[0].finish_reason == "length":
        # A cut-off list can't be parsed, and an empty keyword list invalidates the whole run.
        raise RuntimeError(f"{model} hit the output token limit while extracting keywords; "
                           "the response was cut off. Raise max_tokens in completion_kwargs.")
    response = chat_completion.choices[0].message.content
    #print(response)
    try:
        # Attempt to extract the list from the input string
        result = extract_list_from_string(response)
        #print("Extracted list:", result)
        return result
    except ValueError as e:
        # Handle the case where no valid list is found
        print("Error:", e)
        return []
    except Exception as e:
        # Handle any other unexpected errors
        print("Unexpected error:", e)
        return []
