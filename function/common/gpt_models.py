GPT_MODELS = ("gpt-4o", "gpt-4o-mini", "gpt-5.6-luna", "gpt-6-luna")
# Captioners that differ from the plain GPT ones only in the prompt: option name -> model (gpt_captioning.py).
GPT_CONTEXT_CAPTIONERS = {"gpt-6-luna-context": "gpt-6-luna"}
GPT_CAPTIONERS = {**{model: model for model in GPT_MODELS}, **GPT_CONTEXT_CAPTIONERS}
# Keyword extractors that show the model the correct captions too: option name -> model (gpt_keywords.py).
GPT_CONTRAST_EXTRACTORS = {"gpt-6-luna-contrast": "gpt-6-luna"}
REASONING_MODELS = ("gpt-5.6-luna", "gpt-6-luna")


def completion_kwargs(model, max_tokens=300):
    """Output-length (and reasoning) arguments for chat.completions.create."""
    if model in REASONING_MODELS:
        # Reasoning models reject max_tokens. Reasoning tokens also count towards the limit,
        # so without effort "none" they can use up the whole budget and return an empty answer.
        return {"max_completion_tokens": max_tokens, "reasoning_effort": "none"}
    return {"max_tokens": max_tokens}
