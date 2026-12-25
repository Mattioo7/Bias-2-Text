"""Pseudo-label metrics (plan.md 1.1.1): AUROC and balanced accuracy, each with a bootstrap CI.

Kept free of torch and CLIP, so it can be imported and checked on its own.

Inputs, for the images of one class:
    is_positive  True when the image's true bias value is the one atypical for its class
                 (landbird on water, waterbird on land, blond man), i.e. what B2T should find
    score        sim(image, atypical-value words) - sim(image, typical-value words)
The pseudo label GroupDRO gets is "atypical" when score > 0 (the nearer word pattern wins).
"""

import numpy as np
from sklearn.metrics import roc_auc_score
from tqdm import tqdm


def auroc(is_positive, score):
    """Share of (positive, negative) image pairs in which the positive image has the higher score.

    Ties count as half a pair. 1.0 = perfect ordering, 0.5 = no relation to the bias.
    Depends only on the ordering of the images, not on any threshold.
    """
    return float(roc_auc_score(np.asarray(is_positive, bool), np.asarray(score, float)))


def balanced_accuracy(is_positive, predicted_positive):
    """(balanced accuracy, TPR, TNR): mean of the accuracy on positives and on negatives."""
    is_positive = np.asarray(is_positive, bool)
    predicted_positive = np.asarray(predicted_positive, bool)
    tpr = float(predicted_positive[is_positive].mean())
    tnr = float((~predicted_positive[~is_positive]).mean())
    return (tpr + tnr) / 2, tpr, tnr


def bootstrap_ci(is_positive, score, n_boot=1000, seed=0, level=0.95, desc=None):
    """Percentile bootstrap CIs: {"auroc": [low, high], "balanced_accuracy": [low, high]}.

    Positive and negative images are resampled separately (with replacement, each to its own
    size), so every resample keeps both groups; the smaller group sets the width of the CI.
    desc: when given, a progress bar with this label.
    """
    is_positive = np.asarray(is_positive, bool)
    score = np.asarray(score, float)
    positives, negatives = np.flatnonzero(is_positive), np.flatnonzero(~is_positive)
    rng = np.random.default_rng(seed)
    aurocs, bal_accs = np.empty(n_boot), np.empty(n_boot)
    for b in tqdm(range(n_boot), desc=desc, leave=False, disable=desc is None):
        idx = np.concatenate([rng.choice(positives, len(positives)), rng.choice(negatives, len(negatives))])
        aurocs[b] = auroc(is_positive[idx], score[idx])
        bal_accs[b] = balanced_accuracy(is_positive[idx], score[idx] > 0)[0]
    tail = (1 - level) / 2 * 100
    return {
        "auroc": [float(np.percentile(aurocs, tail)), float(np.percentile(aurocs, 100 - tail))],
        "balanced_accuracy": [float(np.percentile(bal_accs, tail)), float(np.percentile(bal_accs, 100 - tail))],
    }


def evaluate_class(is_positive, score, n_boot=1000, seed=0, desc=None):
    """All measures for the images of one class. desc: label of the bootstrap progress bar."""
    is_positive = np.asarray(is_positive, bool)
    score = np.asarray(score, float)
    bal_acc, tpr, tnr = balanced_accuracy(is_positive, score > 0)
    result = {
        "n_positive": int(is_positive.sum()),
        "n_negative": int((~is_positive).sum()),
        "auroc": auroc(is_positive, score),
        "balanced_accuracy": bal_acc,
        "tpr": tpr,
        "tnr": tnr,
        "predicted_positive_share": float((score > 0).mean()),
    }
    if n_boot:
        ci = bootstrap_ci(is_positive, score, n_boot=n_boot, seed=seed, desc=desc)
        result["auroc_ci95"] = ci["auroc"]
        result["balanced_accuracy_ci95"] = ci["balanced_accuracy"]
    return result
