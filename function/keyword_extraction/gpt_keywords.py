import random

from function.common.gpt_models import completion_kwargs
from function.common.openai_utils import get_client, extract_list_from_string
from function.common import usage

default_prompt = ("Analyse the following captions which belong to misclassified images of a single class. Please find 10 to 20 potential bias keywords!"
                  "captions = {captions}"
                  "Please respond only with the 10 to 20 bias keywords in a python list!")

# Same task and answer format as default_prompt; only the comparison with the correct captions is added.
contrast_prompt = ("Analyse the following two groups of captions which belong to images of a single class. "
                   "Group A: {n_wrong} misclassified images. Group B: {n_correct} correctly classified images. "
                   "Please find 10 to 20 potential bias keywords: what distinguishes group A from group B, "
                   "i.e. what appears in a larger share of the captions in group A than in group B? "
                   "Do not list what is equally common in both groups.\n\n"
                   "Group A (misclassified):\n{wrong}\n\n"
                   "Group B (correctly classified):\n{correct}\n\n"
                   "Please respond only with the 10 to 20 bias keywords in a python list!")
# Correct captions shown to the model: as many as wrong ones, but at least this many (all, if there are fewer).
# On CelebA a class has up to 16k correct captions, far more than needed to see what is common in it.
CONTRAST_MIN_CORRECT = 100
CONTRAST_SEED = 0


def contrast_params(model):
    """What the contrastive keywords depend on besides the captions, for the metadata of the cache."""
    return {"model": model, "prompt": contrast_prompt, "min_correct_captions": CONTRAST_MIN_CORRECT,
            "seed": CONTRAST_SEED, **completion_kwargs(model)}


def sample_correct_captions(n_wrong, correct_captions):
    """A random sample of the correct captions, the same on every run, in the order of the dataset."""
    n = min(max(n_wrong, CONTRAST_MIN_CORRECT), len(correct_captions))
    chosen = sorted(random.Random(CONTRAST_SEED).sample(range(len(correct_captions)), n))
    return [correct_captions[i] for i in chosen]


def extract_gpt_contrast_keywords(wrong_captions, correct_captions, model):
    """Keywords that tell the wrong captions of a class from the correct ones. Captions: one per line."""
    sample = sample_correct_captions(len(wrong_captions), correct_captions)
    print(f"  {model}: {len(wrong_captions)} wrong captions vs {len(sample)} of {len(correct_captions)} correct ones")
    message = [{"role": "user", "content": [{"type": "text", "text": contrast_prompt.format(
        n_wrong=len(wrong_captions), n_correct=len(sample),
        wrong="\n".join(wrong_captions), correct="\n".join(sample))}]}]
    return request_keywords(message, model)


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
    return request_keywords(construct_message(prompt, captions), model)


def request_keywords(message, model):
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
