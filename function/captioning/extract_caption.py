#@title Imports

import clip
import os
from torch import nn
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as nnf
from torchvision import transforms
from typing import Tuple, List, Union, Optional
from transformers import GPT2Tokenizer, GPT2LMHeadModel

import functools
import hashlib
import skimage.io as io
from PIL import Image

from function.captioning.florence_captioning import FLORENCE_TASKS, florence_params
from function.captioning.gpt_captioning import CAPTION_MAX_TOKENS, CaptionError, caption_prompt, generate_gpt_caption
from function.common.gpt_models import GPT_CAPTIONERS, completion_kwargs

N = type(None)
V = np.array
ARRAY = np.ndarray
ARRAYS = Union[Tuple[ARRAY, ...], List[ARRAY]]
VS = Union[Tuple[V, ...], List[V]]
VN = Union[V, N]
VNS = Union[VS, N]
T = torch.Tensor
TS = Union[Tuple[T, ...], List[T]]
TN = Optional[T]
TNS = Union[Tuple[TN, ...], List[TN]]
TSN = Optional[TS]
TA = Union[T, ARRAY]


D = torch.device
CPU = torch.device('cpu')


def get_device(device_id: int) -> D:
    if not torch.cuda.is_available():
        return CPU
    device_id = min(torch.cuda.device_count() - 1, device_id)
    return torch.device(f'cuda:{device_id}')


CUDA = get_device

current_directory = os.getcwd()
save_path = os.path.join(os.path.dirname(current_directory), "pretrained_models")
os.makedirs(save_path, exist_ok=True)

#@title Model

class MLP(nn.Module):

    def forward(self, x: T) -> T:
        return self.model(x)

    def __init__(self, sizes: Tuple[int, ...], bias=True, act=nn.Tanh):
        super(MLP, self).__init__()
        layers = []
        for i in range(len(sizes) -1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1], bias=bias))
            if i < len(sizes) - 2:
                layers.append(act())
        self.model = nn.Sequential(*layers)


class ClipCaptionModel(nn.Module):

    #@functools.lru_cache #FIXME
    def get_dummy_token(self, batch_size: int, device: D) -> T:
        return torch.zeros(batch_size, self.prefix_length, dtype=torch.int64, device=device)

    def forward(self, tokens: T, prefix: T, mask: Optional[T] = None, labels: Optional[T] = None):
        embedding_text = self.gpt.transformer.wte(tokens)
        prefix_projections = self.clip_project(prefix).view(-1, self.prefix_length, self.gpt_embedding_size)
        #print(embedding_text.size()) #torch.Size([5, 67, 768])
        #print(prefix_projections.size()) #torch.Size([5, 1, 768])
        embedding_cat = torch.cat((prefix_projections, embedding_text), dim=1)
        if labels is not None:
            dummy_token = self.get_dummy_token(tokens.shape[0], tokens.device)
            labels = torch.cat((dummy_token, tokens), dim=1)
        out = self.gpt(inputs_embeds=embedding_cat, labels=labels, attention_mask=mask)
        return out

    def __init__(self, prefix_length: int, prefix_size: int = 512):
        super(ClipCaptionModel, self).__init__()
        self.prefix_length = prefix_length
        self.gpt = GPT2LMHeadModel.from_pretrained('gpt2')
        self.gpt_embedding_size = self.gpt.transformer.wte.weight.shape[1]
        if prefix_length > 10:  # not enough memory
            self.clip_project = nn.Linear(prefix_size, self.gpt_embedding_size * prefix_length)
        else:
            self.clip_project = MLP((prefix_size, (self.gpt_embedding_size * prefix_length) // 2, self.gpt_embedding_size * prefix_length))


class ClipCaptionPrefix(ClipCaptionModel):

    def parameters(self, recurse: bool = True):
        return self.clip_project.parameters()

    def train(self, mode: bool = True):
        super(ClipCaptionPrefix, self).train(mode)
        self.gpt.eval()
        return self

#@title Caption prediction

def generate_beam(model, tokenizer, beam_size: int = 5, prompt=None, embed=None,
                  entry_length=67, temperature=1., stop_token: str = '.'):
    # TL: stop_token is '.' why is only one sentence allowed?
    # TL: try out this beam search how dos it behaves?
    # TL: generate_beam is not used I think

    model.eval()
    stop_token_index = tokenizer.encode(stop_token)[0]
    tokens = None
    scores = None
    device = next(model.parameters()).device
    seq_lengths = torch.ones(beam_size, device=device)
    is_stopped = torch.zeros(beam_size, device=device, dtype=torch.bool)
    with torch.no_grad():
        if embed is not None:
            generated = embed
        else:
            if tokens is None:
                tokens = torch.tensor(tokenizer.encode(prompt))
                tokens = tokens.unsqueeze(0).to(device)
                generated = model.gpt.transformer.wte(tokens)
        for i in range(entry_length):
            outputs = model.gpt(inputs_embeds=generated)
            logits = outputs.logits
            logits = logits[:, -1, :] / (temperature if temperature > 0 else 1.0)
            logits = logits.softmax(-1).log()
            if scores is None:
                scores, next_tokens = logits.topk(beam_size, -1) # TL: greedy -> we dont want that
                # TL: use sampling here instead
                generated = generated.expand(beam_size, *generated.shape[1:])
                next_tokens, scores = next_tokens.permute(1, 0), scores.squeeze(0)
                if tokens is None:
                    tokens = next_tokens
                else:
                    tokens = tokens.expand(beam_size, *tokens.shape[1:])
                    tokens = torch.cat((tokens, next_tokens), dim=1)
            else:
                logits[is_stopped] = -float(np.inf)
                logits[is_stopped, 0] = 0
                scores_sum = scores[:, None] + logits
                seq_lengths[~is_stopped] += 1
                scores_sum_average = scores_sum / seq_lengths[:, None]
                scores_sum_average, next_tokens = scores_sum_average.view(-1).topk(beam_size, -1)
                next_tokens_source = next_tokens // scores_sum.shape[1]
                seq_lengths = seq_lengths[next_tokens_source]
                next_tokens = next_tokens % scores_sum.shape[1]
                next_tokens = next_tokens.unsqueeze(1)
                tokens = tokens[next_tokens_source]
                tokens = torch.cat((tokens, next_tokens), dim=1)
                generated = generated[next_tokens_source]
                scores = scores_sum_average * seq_lengths
                is_stopped = is_stopped[next_tokens_source]
            next_token_embed = model.gpt.transformer.wte(next_tokens.squeeze()).view(generated.shape[0], 1, -1)
            generated = torch.cat((generated, next_token_embed), dim=1)
            is_stopped = is_stopped + next_tokens.eq(stop_token_index).squeeze()
            if is_stopped.all():
                break
    scores = scores / seq_lengths
    output_list = tokens.cpu().numpy()
    output_texts = [tokenizer.decode(output[:int(length)]) for output, length in zip(output_list, seq_lengths)]
    order = scores.argsort(descending=True)
    output_texts = [output_texts[i] for i in order]
    return output_texts  # TL: print all output variants


def generate2(  # TL: This methode is used
        model,
        tokenizer,
        tokens=None,
        prompt=None,
        embed=None,
        entry_count=1,
        entry_length=67,  # maximum number of words
        top_p=0.8,
        temperature=1.,
        stop_token: str = '.',  # TL this stop token only allows one sentence (maybe not what we want?)
        multiple_captions=False,  # enable ensemble of multiple concatenated captions per image
        num_captions = 10  # Generate num_captions diverse captions (only active when multiple_captions=True)
):
    model.eval()
    generated_num = 0
    generated_list = []
    stop_token_index = tokenizer.encode(stop_token)[0]
    filter_value = -float("Inf")
    device = next(model.parameters()).device

    with torch.no_grad():
        if multiple_captions:
            # Use clipcap model but generate n captions that are concatenated together to form the final more robust description
            concatenated_captions = []
            for _ in range(num_captions):
                tokens = None
                generated = embed if embed is not None else None
                for i in range(entry_length):
                    outputs = model.gpt(inputs_embeds=generated) if generated is not None else model.gpt(tokens)
                    logits = outputs.logits
                    logits = logits[:, -1, :] / (temperature if temperature > 0 else 1.0)

                    # Apply top-p sampling
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(nnf.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    logits[:, indices_to_remove] = filter_value

                    # Sample the next token
                    probabilities = nnf.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probabilities, num_samples=1)  # Sample instead of greedy
                    next_token_embed = model.gpt.transformer.wte(next_token)

                    if tokens is None:
                        tokens = next_token
                    else:
                        tokens = torch.cat((tokens, next_token), dim=1)

                    generated = torch.cat((generated, next_token_embed), dim=1) if generated is not None else next_token_embed
                    if stop_token_index == next_token.item():
                        break

                output_list = list(tokens.squeeze().cpu().numpy())
                output_text = tokenizer.decode(output_list)
                concatenated_captions.append(output_text.strip())

            # Concatenate captions with a space in between
            final_output = " ".join(concatenated_captions)
            return final_output
        else:
            # Use original CLIPCap model for one caption
            for entry_idx in range(entry_count):
                if embed is not None:
                    generated = embed
                else:
                    if tokens is None:
                        tokens = torch.tensor(tokenizer.encode(prompt))
                        tokens = tokens.unsqueeze(0).to(device)

                    generated = model.gpt.transformer.wte(tokens)

                for i in range(entry_length):

                    outputs = model.gpt(inputs_embeds=generated)
                    logits = outputs.logits
                    logits = logits[:, -1, :] / (temperature if temperature > 0 else 1.0)
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(nnf.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[
                                                        ..., :-1
                                                        ].clone()
                    sorted_indices_to_remove[..., 0] = 0

                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    logits[:, indices_to_remove] = filter_value
                    next_token = torch.argmax(logits, -1).unsqueeze(0)
                    next_token_embed = model.gpt.transformer.wte(next_token)
                    if tokens is None:
                        tokens = next_token
                    else:
                        tokens = torch.cat((tokens, next_token), dim=1)
                    generated = torch.cat((generated, next_token_embed), dim=1)
                    if stop_token_index == next_token.item():
                        break

                output_list = list(tokens.squeeze().cpu().numpy())
                output_text = tokenizer.decode(output_list)
                generated_list.append(output_text)

    return generated_list[0]

#@title CLIP model + GPT2 tokenizer
clip_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
CLIP_BACKBONE = "ViT-B/32"
CLIPCAP_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'clipcap.pt')
# generate2 arguments per ClipCap mode. Part of the caption pool's meta.json, so changing them
# makes b2t.py refuse to mix the new captions with the ones already in the pool.
CLIPCAP_GENERATION = {
    "clipcap": dict(top_p=0.8, temperature=1.0, entry_length=67, stop_token='.'),
    "multicap": dict(top_p=0.8, temperature=0.4, entry_length=67, stop_token='.',
                     multiple_captions=True, num_captions=10),
}
prefix_length = 10


@functools.lru_cache(maxsize=1)
def load_clipcap():
    """(CLIP model, its image transform, GPT-2 tokenizer, ClipCap model), loaded on the first call.
    Not at import, so runs that need no ClipCap caption (GPT captioner, cached captions) skip it."""
    clip_model, preprocess = clip.load(CLIP_BACKBONE, device=clip_device, jit=False)
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    caption_model = ClipCaptionModel(prefix_length)
    caption_model.load_state_dict(torch.load(CLIPCAP_WEIGHTS, map_location=CPU), strict=False)
    return clip_model, preprocess, tokenizer, caption_model.eval().to(clip_device)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def caption_params(model):
    """Everything besides the image that shapes a caption of this model, for the caption pool's meta.json."""
    if model in GPT_CAPTIONERS:
        api_model = GPT_CAPTIONERS[model]
        params = {"prompt": caption_prompt(model), "completion_kwargs": completion_kwargs(api_model, CAPTION_MAX_TOKENS)}
        # Only where the option name is not the model name, so the meta.json of the other pools stays the same.
        return params if api_model == model else {"model": api_model, **params}
    if model in CLIPCAP_GENERATION:
        return {"weights_sha256": _sha256(CLIPCAP_WEIGHTS), "clip_backbone": CLIP_BACKBONE,
                "prefix_length": prefix_length, "generation": CLIPCAP_GENERATION[model]}
    if model in FLORENCE_TASKS:
        return florence_params(model)
    raise ValueError(f"Unknown captioning model: '{model}'")


def extract_caption(image_path, model):
    """Raises CaptionError when the model gives no usable caption.
    Florence-2 captions images in batches instead: florence_captioning.florence_captions."""
    if model in GPT_CAPTIONERS:
        return generate_gpt_caption(image_path, prompt=caption_prompt(model), model=GPT_CAPTIONERS[model],
                                    max_tokens=CAPTION_MAX_TOKENS)
    elif model in CLIPCAP_GENERATION:
        clip_model, preprocess, tokenizer, caption_model = load_clipcap()
        image = io.imread(image_path)
        pil_image = Image.fromarray(image)
        image = preprocess(pil_image).unsqueeze(0).to(clip_device)
        with torch.no_grad():
            prefix = clip_model.encode_image(image).to(clip_device, dtype=torch.float32)
            prefix_embed = caption_model.clip_project(prefix).reshape(1, prefix_length, -1)
        caption = generate2(caption_model, tokenizer, embed=prefix_embed, **CLIPCAP_GENERATION[model])
        if not caption.strip():
            raise CaptionError("empty caption")
        return caption
    else:
        raise ValueError(f"Unknown captioning model: '{model}'")
