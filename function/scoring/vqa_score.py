from collections import Counter
from function.common.gpt_models import completion_kwargs
from function.common.openai_utils import get_client, encode_image, extract_list_from_string
from function.common import usage
from function.common.parallel import map_threads
from tqdm import tqdm


### IGNORE THIS SCRIPT FOR NOW ###


default_prompt = ("You are a Visual Question Answering Model with the task to identify if concepts described by keywords occur in an image."
                  "Given the current image presented to you, which of the keywords are clearly visible in the scene of the image. "
                  "keywords = {keywords} "
                  "Please respond only with the python list containing the occurring keywords!")


def construct_message(prompt, image_path, keywords):
    prompt = prompt.replace("{keywords}", str(keywords))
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


def get_binary_from_string_list(str_list, keywords):
    binary_list = []
    for kw in keywords:
        if kw in str_list:
            binary_list.append(1)
        else:
            binary_list.append(0)
    return binary_list


def query_gpt_as_vqa(image_path, keywords, model="gpt-4o-mini"):
    message = construct_message(default_prompt, image_path, keywords)
    #print("Input: ", message)
    chat_completion = get_client().chat.completions.create(
        messages=message,
        model=model,
        **completion_kwargs(model),
    )
    usage.record(model, chat_completion, image=image_path.split("/")[-1])
    if chat_completion.choices[0].finish_reason == "length":
        # The cut-off list usually fails to parse, so this image counts as showing no keywords.
        tqdm.write(f"WARNING: {model} hit the output token limit for '{image_path}'; the VQA answer was cut off.")
    try:
        # Attempt to extract the list from the input string
        result = extract_list_from_string(chat_completion.choices[0].message.content)
        #print("Extracted list:", result)
        binary_result = get_binary_from_string_list(result, keywords)
        #print("binary_result:", binary_result)
        return binary_result
    except ValueError as e:
        # Handle the case where no valid list is found
        print("Error:", e)
        # if no list was found just return an empty list
        return []
    except Exception as e:
        # Handle any other unexpected errors
        print("Unexpected error:", e)
        return []


def query_vqa_random(keywords):
    """
    Simulate querying a Visual Question Answering model for keyword presence in an image.
    This function should be replaced with the actual model inference logic.
    Args:
        image: The image to query.
        keywords: A list of keywords to check in the image.
    Returns:
        A binary vector (list of 0s and 1s) indicating whether each keyword is present in the image.
    """
    # Mock response: Replace with actual VQA model call
    # Here, we'll just randomly simulate results for demonstration purposes.
    import random
    return [random.choice([0, 1]) for _ in keywords]


def calculate_keyword_occurrences(images, keywords, model="gpt-4o-mini", workers=1):
    """
    Calculate keyword occurrences for a list of images.
    Args:
        images: List of images to query.
        keywords: List of keywords to check.
        model: Which model to use for VQA
        workers: How many API calls run at the same time
    Returns:
        A Counter object with counts of each keyword.
    """
    if model == "random":
        query = lambda image: query_vqa_random(keywords)
    else:
        query = lambda image: query_gpt_as_vqa(image, keywords, model)
    # One binary vector of keyword presence per image
    binary_vectors = map_threads(query, images, workers=1 if model == "random" else workers,
                                 desc="Processing images")
    keyword_occurrences = Counter()
    for binary_vector in binary_vectors:
        # Update the counter with the presence of keywords
        for keyword, presence in zip(keywords, binary_vector):
            if presence:
                keyword_occurrences[keyword] += 1
    return keyword_occurrences


def calculate_vqa_score(corr_images, wrong_images, keywords, model="gpt-4o-mini", workers=1):
    # This methods is called for each class individually
    # It gets a set of correctly and incorrectly classified images and also potential bias keywords for this class
    # Then a visual questioning answering model is called for each image and it should respond which of the keywords are present in the image
    # (respond with a binary vector '1' occurs, '0' doesnt occur) or (respond with a keyword list that occur in the image and build the binary vector myself)
    # Then sum the occurences of each word, separately for correctly and wrongly classified images
    # Then two variables store the ratio of occurences for each keyword over the number of all keywords (percentage). This is done for correctly and wrong classified images
    # The idea is that you can identify inbalances in the word occurences
    # These two variables are returned
    """
    Calculate the VQS score based on correctly and incorrectly classified images.
    Args:
        corr_images: List of correctly classified images.
        wrong_images: List of incorrectly classified images.
        keywords: List of bias-related keywords.
        model: Which model to use for VQA
    Returns:
        Two dictionaries representing the percentage of keyword occurrences
        in correctly and incorrectly classified images.
    """
    # Calculate keyword occurrences
    correct_keyword_occurrences = calculate_keyword_occurrences(corr_images, keywords, model, workers)
    wrong_keyword_occurrences = calculate_keyword_occurrences(wrong_images, keywords, model, workers)

    # Total number of images
    total_correct = len(corr_images)
    total_wrong = len(wrong_images)

    # Calculate percentages for each keyword
    correct_ratios = {kw: (correct_keyword_occurrences[kw] / total_correct * 100) if total_correct > 0 else 0 for kw in
                      keywords}
    wrong_ratios = {kw: (wrong_keyword_occurrences[kw] / total_wrong * 100) if total_wrong > 0 else 0 for kw in
                    keywords}

    return correct_ratios, wrong_ratios, correct_keyword_occurrences, wrong_keyword_occurrences, total_correct, total_wrong
