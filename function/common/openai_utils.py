import ast
import base64
import os
import re
import threading

from dotenv import load_dotenv
from openai import OpenAI

MAX_RETRIES = 6
ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".env")

_client = None
_client_lock = threading.Lock()


def get_client():
    # Lazy init: only touches OPENAI_API_KEY when a GPT model is actually queried,
    # so importing modules that use it doesn't require a key.
    # The lock keeps parallel API calls (--api_workers) from creating several clients.
    global _client
    with _client_lock:
        if _client is None:
            load_dotenv(dotenv_path=ENV_PATH)
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY is not set in the .env file")
            # The client retries rate-limit (429) and server errors with backoff; parallel calls
            # hit the rate limit more easily, so it gets more retries than the default 2.
            _client = OpenAI(api_key=api_key, max_retries=MAX_RETRIES)
    return _client


def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def extract_list_from_string(input_string):
    # Use a regular expression to extract the portion that looks like a Python list
    match = re.search(r'\[.*?\]', input_string, re.DOTALL)
    if match:
        # Safely evaluate the extracted string as a Python list
        return ast.literal_eval(match.group(0))
    raise ValueError("No valid list found in the input string.")
