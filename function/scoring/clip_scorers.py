"""The CLIP scorers of step 5 (plan.md 1.4.2). Kept free of torch and CLIP, so the evals can import it.

All of them give the score of the paper (mean similarity on wrong minus on correct images) and the
AUROC next to it; they differ from the baseline "clip" in one thing each: the model or the templates.
"""

PAPER_TEMPLATE = "a photo of a {}"

# batch_size: images encoded at once. Part of the result: the scores are float16, so another batch size
# can shift them by a rounding step (1/64). ViT-L/14 gets smaller batches to fit in 8 GB of GPU memory.
CLIP_SCORERS = {
    "clip": {"model": "ViT-B/32", "batch_size": 2000, "templates": [PAPER_TEMPLATE]},
    "clip-l14": {"model": "ViT-L/14", "batch_size": 256, "templates": [PAPER_TEMPLATE]},
    # The paper's template fits nouns with "a" only; the others also fit adjectives, plurals and mass nouns.
    "clip-ens": {"model": "ViT-B/32", "batch_size": 2000,
                 "templates": [PAPER_TEMPLATE, "a photo of {}", "a photo with {}", "{}"]},
}

# Column of diff_<class>.csv that orders the keywords, in the saved table and in the evals
# (function/evaluation/keyword_rule.py): "Score" (mean difference, as in the paper) or "AUROC".
# With "AUROC" the paper's rule (score > 1.0) in keyword_rule.py has no meaning, and results made before
# the AUROC column existed have to be scored again.
RANK_BY = "Score"
# Value of each column for a keyword unrelated to the errors; the evals take only keywords above it.
NO_RELATION = {"Score": 0.0, "AUROC": 0.5}
