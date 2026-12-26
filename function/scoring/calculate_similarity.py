import functools

import clip
import torch
import skimage.io as io
from PIL import Image

from function.common.parallel import load_batches

CLIP_SCORE_MODEL = 'ViT-B/32'
# Part of the result: scores are float16, so another batch size can shift them by a rounding step (1/64).
BATCH_SIZE = 2000


@functools.lru_cache(maxsize=1)
def load_clip():
    """(model, image transform), loaded once for all calls of calc_similarity."""
    return clip.load(CLIP_SCORE_MODEL, "cuda" if torch.cuda.is_available() else "cpu")


def calc_similarity(image_dir, images, keywords):
    images = [image_dir + image for image in images]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = load_clip()
    resolution = model.visual.input_resolution

    def load(i):
        return preprocess(Image.fromarray(io.imread(images[i])))

    def stack(batch, size):
        """Writes the images straight into one tensor, so only the batch itself is held in RAM."""
        stacked = torch.empty(size, 3, resolution, resolution)
        for i, image in enumerate(batch):
            stacked[i] = image
        return stacked

    similarity_list = []

    for n, batch in enumerate(load_batches(load, len(images), BATCH_SIZE)):
        # Prepare the inputs
        image_inputs = stack(batch, min(BATCH_SIZE, len(images) - n * BATCH_SIZE)).to(device) # (1909, 3, 224, 224)
        text_inputs = torch.cat([clip.tokenize(f"a photo of a {c}") for c in keywords]).to(device)

        # Calculate features
        with torch.no_grad():
            image_features = model.encode_image(image_inputs)
            text_features = model.encode_text(text_inputs)

        # Pick the top 5 most similar labels for the image
        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)
        similarity = (100.0 * image_features @ text_features.T) # (1909, 20)
        similarity_list.append(similarity)

    similarity = torch.cat(similarity_list).mean(dim=0)

    return similarity
