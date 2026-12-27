"""Directory layout of outputs/, shared by b2t.py and run_experiments.py.

Kept free of heavy imports (torch, CLIP), so run_experiments.py can find finished runs
without loading any model. See the b2t.py docstring for the full layout.
"""

import os

OUTPUTS_DIR = "outputs/"
TIMING_DIR = "outputs_timing/"  # runs made only to measure time (experiments.py group "timing")


def step_dirs(dataset, model, captioning_model, keyword_extraction_model, score,
              vqa_model=None, number_val_images=None, celeba_variant="align", outputs_dir=OUTPUTS_DIR):
    """Directory of each step's result. The last step adds a timestamped run directory to "score"."""
    if dataset == "celeba":
        dataset += "_" + celeba_variant
    dataset_dir = os.path.join(outputs_dir, f"dataset={dataset}").replace("\\", "/")
    images = "all" if number_val_images is None else str(number_val_images)
    predictions_dir = f"{dataset_dir}/classifier={model.split('.')[0]}/images={images}"
    captioning_dir = f"{predictions_dir}/captioner={captioning_model}"
    keywords_dir = f"{captioning_dir}/keywords={keyword_extraction_model}"
    score_dir = f"{keywords_dir}/score={score}"
    if score == "vqa":
        score_dir += f"/vqa={vqa_model}"
    return {
        "caption_pool": f"{dataset_dir}/_cache/captions/captioner={captioning_model}",
        "predictions": predictions_dir,
        "captioning": captioning_dir,
        "keywords": keywords_dir,
        "score": score_dir,
    }
