import functools

import clip
import numpy as np
import torch
import skimage.io as io
from PIL import Image
from scipy.stats import rankdata

from function.common.parallel import load_batches
from function.scoring.clip_scorers import CLIP_SCORERS


@functools.lru_cache(maxsize=1)
def load_clip(model_name):
    """(model, image transform), loaded once for all calls of calc_similarity."""
    return clip.load(model_name, "cuda" if torch.cuda.is_available() else "cpu")


def encode_keywords(model, keywords, templates, device):
    """One normalised text embedding per keyword. With several templates: the mean of the
    normalised embeddings of all templates, normalised again."""
    embeddings = []
    for template in templates:
        text_inputs = torch.cat([clip.tokenize(template.format(c)) for c in keywords]).to(device)
        with torch.no_grad():
            text_features = model.encode_text(text_inputs)
        embeddings.append(text_features / text_features.norm(dim=-1, keepdim=True))
    if len(embeddings) == 1:
        return embeddings[0]
    mean = torch.stack(embeddings).float().mean(dim=0)
    return (mean / mean.norm(dim=-1, keepdim=True)).to(embeddings[0].dtype)


def calc_similarity(image_dir, images, keywords, scorer="clip"):
    """Similarity (x 100) of every image to every keyword, images x keywords. scorer: key of CLIP_SCORERS."""
    images = [image_dir + image for image in images]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    batch_size = CLIP_SCORERS[scorer]["batch_size"]
    model, preprocess = load_clip(CLIP_SCORERS[scorer]["model"])
    resolution = model.visual.input_resolution
    text_features = encode_keywords(model, keywords, CLIP_SCORERS[scorer]["templates"], device)

    def load(i):
        return preprocess(Image.fromarray(io.imread(images[i])))

    def stack(batch, size):
        """Writes the images straight into one tensor, so only the batch itself is held in RAM."""
        stacked = torch.empty(size, 3, resolution, resolution)
        for i, image in enumerate(batch):
            stacked[i] = image
        return stacked

    similarity_list = []

    for n, batch in enumerate(load_batches(load, len(images), batch_size)):
        image_inputs = stack(batch, min(batch_size, len(images) - n * batch_size)).to(device) # (1909, 3, 224, 224)
        with torch.no_grad():
            image_features = model.encode_image(image_inputs)
        image_features /= image_features.norm(dim=-1, keepdim=True)
        similarity_list.append(100.0 * image_features @ text_features.T) # (1909, 20)

    return torch.cat(similarity_list)


def keyword_auroc(similarity_wrong, similarity_correct):
    """Per keyword: the share of (wrong, correct) image pairs in which the wrong image is more similar
    to the keyword, ties count as half. 0.5 = no relation to the errors.

    Mann-Whitney U from ranks. Arguments: images x keywords, as returned by calc_similarity."""
    wrong, correct = (s.cpu().numpy().astype(np.float64) for s in (similarity_wrong, similarity_correct))
    ranks = rankdata(np.concatenate([wrong, correct]), axis=0)
    n_wrong, n_correct = len(wrong), len(correct)
    return (ranks[:n_wrong].sum(axis=0) - n_wrong * (n_wrong + 1) / 2) / (n_wrong * n_correct)
