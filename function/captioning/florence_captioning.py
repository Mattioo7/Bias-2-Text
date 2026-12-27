"""Florence-2-large captions: one model, three caption lengths (plan.md 1.2).

The installed transformers (<4.49) has no Florence-2 class of its own, so the model runs on the code
from its Hugging Face repository (trust_remote_code). REVISION pins both that code and the weights.
It is the last revision with the published weights: the later ones hold a version trained further for a
4k context, which the authors themselves describe as possibly "not trained well".
"""

import functools

import torch
from PIL import Image
from tqdm import tqdm

from function.common.parallel import load_batches

FLORENCE_MODEL = "microsoft/Florence-2-large"
FLORENCE_REVISION = "f0acedbf9b780e04fe1f9111fcf53187388f3d03"
FLORENCE_TASKS = {
    "florence2-caption": "<CAPTION>",
    "florence2-detailed": "<DETAILED_CAPTION>",
    "florence2-more-detailed": "<MORE_DETAILED_CAPTION>",
}
# The model card's beam search. The last three are the model's own defaults, written out so they are
# stored with the captions. 1024 tokens is the longest text the decoder can write.
FLORENCE_GENERATION = dict(max_new_tokens=1024, num_beams=3, do_sample=False, early_stopping=True,
                           no_repeat_ngram_size=3, length_penalty=1.0)
# Part of the result: in float16 another batch size can change a word in a few long captions.
FLORENCE_BATCH_SIZE = 8  # about 4 GB of GPU memory


def florence_params(captioner):
    """Everything besides the image that shapes a caption, for the caption pool's meta.json."""
    return {"model": FLORENCE_MODEL, "revision": FLORENCE_REVISION, "task": FLORENCE_TASKS[captioner],
            "dtype": "float16" if torch.cuda.is_available() else "float32",
            "batch_size": FLORENCE_BATCH_SIZE, "generation": FLORENCE_GENERATION}


@functools.lru_cache(maxsize=1)
def load_florence():
    """(model, processor), loaded on the first call."""
    # Imported here: only runs that caption with Florence-2 need it.
    from transformers import AutoModelForCausalLM, AutoProcessor
    pinned = dict(revision=FLORENCE_REVISION, code_revision=FLORENCE_REVISION, trust_remote_code=True)
    cuda = torch.cuda.is_available()
    processor = AutoProcessor.from_pretrained(FLORENCE_MODEL, **pinned)
    model = AutoModelForCausalLM.from_pretrained(
        FLORENCE_MODEL, torch_dtype=torch.float16 if cuda else torch.float32, **pinned)
    return model.eval().to("cuda" if cuda else "cpu"), processor


def release_florence():
    """Frees the GPU memory for the scoring model."""
    load_florence.cache_clear()
    torch.cuda.empty_cache()


def florence_captions(image_paths, captioner):
    """Yields the caption of every image in order, computed in batches; "" when the model wrote nothing."""
    model, processor = load_florence()
    task = FLORENCE_TASKS[captioner]

    def load(i):
        with Image.open(image_paths[i]) as image:
            return processor.image_processor(image.convert("RGB"), return_tensors="pt")["pixel_values"][0]

    at_limit = 0
    for batch in load_batches(load, len(image_paths), FLORENCE_BATCH_SIZE):
        pixel_values = torch.stack(list(batch)).to(model.device, model.dtype)
        # Every image gets the same task, so the inputs have equal lengths and need no padding.
        input_ids = processor.tokenizer(processor._construct_prompts([task]), return_tensors="pt")["input_ids"]
        with torch.inference_mode():
            tokens = model.generate(input_ids=input_ids.expand(len(pixel_values), -1).to(model.device),
                                    pixel_values=pixel_values, **FLORENCE_GENERATION)
        # Shorter captions of the batch are padded; the output also has the start token.
        lengths = (tokens != processor.tokenizer.pad_token_id).sum(dim=1) - 1
        at_limit += int((lengths >= FLORENCE_GENERATION["max_new_tokens"]).sum())
        yield from (text.strip() for text in processor.batch_decode(tokens, skip_special_tokens=True))
    tqdm.write(f"Captions cut at the limit of {FLORENCE_GENERATION['max_new_tokens']} tokens: {at_limit}")
