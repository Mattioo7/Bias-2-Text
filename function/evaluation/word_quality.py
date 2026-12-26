"""Precision@10 of bias words, Distinct-P@10 and the invented-word flag (plan.md 1.1.2).

Kept free of torch and of any model, so it can be imported and checked on its own. The script
eval_word_precision.py computes the image-text similarities and passes them in.

Per class c of a b2t.py run, on the top-k keywords of its ranking (k = 10):
  - Bias-AUROC of a keyword: how well its similarity to the val images separates the bias value it
    should point to (the value atypical for c: landbird errors -> water). Computed inside each class
    and averaged over the classes, so the class itself (bird species, hair colour) cannot fake it.
    A bias word is a keyword with Bias-AUROC >= threshold (0.7); <= 1 - threshold means it points
    to the other value (wrong direction).
  - P@10 = bias words / 10.
  - Distinct-P@10 = distinct concepts among the bias words / 10 (bamboo, bamboo forest = one concept:
    one contains the other's words).
  - Invented share = keywords whose content words never occur together in one caption of a
    misclassified image of class c / 10 (the extractor made them up).
"""

import re

import numpy as np

from function.evaluation.metrics import auroc

TOP_K = 10
BIAS_AUROC_THRESHOLD = 0.7

# Function words skipped when matching keywords to captions and when comparing keywords.
STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "with", "by", "for", "from", "as",
    "is", "are", "was", "were", "be", "been", "it", "its", "this", "that", "there", "these", "those",
    "some", "into", "over", "near", "next", "his", "her", "their", "has", "have", "very",
}


# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------
def singular(word):
    """Crude singular form: enough to match bird / birds, trees / tree, beaches / beach.

    Applied to keywords and captions alike, so a wrong form (leaves -> leave) still matches itself.
    """
    if len(word) <= 3:
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("sses", "ches", "shes", "xes", "zes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def content_words(text):
    """Lower-case singular content words of a text, stop words removed (as a set)."""
    return {singular(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS}


# ---------------------------------------------------------------------------
# Bias-AUROC
# ---------------------------------------------------------------------------
def bias_auroc(similarity, y, bias, value):
    """Mean over classes of the AUROC of `similarity` for images whose bias value is `value`.

    similarity: one keyword's similarity to every val image. Classes without both bias values
    are left out of the mean; None when no class has both.
    """
    similarity, y, bias = np.asarray(similarity, float), np.asarray(y), np.asarray(bias)
    per_class = []
    for c in np.unique(y):
        in_class = y == c
        is_positive = bias[in_class] == value
        if is_positive.any() and (~is_positive).any():
            per_class.append(auroc(is_positive, similarity[in_class]))
    return float(np.mean(per_class)) if per_class else None


def word_label(bias_auroc_value, threshold=BIAS_AUROC_THRESHOLD):
    """'bias' (points to the expected value), 'wrong_direction' (to the other one) or 'none'."""
    if bias_auroc_value is None:
        return "none"
    if bias_auroc_value >= threshold:
        return "bias"
    if bias_auroc_value <= 1 - threshold:
        return "wrong_direction"
    return "none"


# ---------------------------------------------------------------------------
# Concepts
# ---------------------------------------------------------------------------
def group_concepts(keywords):
    """Greedy grouping of keywords (best first) into concepts.

    A keyword joins the first earlier concept whose head (its first keyword) is "the same": one's
    content words contain the other's (bamboo / bamboo forest, tree / trees). Otherwise it starts a
    new concept. Only heads are compared, so bamboo, bamboo forest, forest gives two concepts
    (forest is not compared with bamboo forest), while bamboo forest, bamboo, forest gives one.
    Synonyms (forest / woods) stay separate: embedding similarities did not tell synonyms from
    merely related words (plan.md 1.1.2).

    Returns (concept index of every keyword, [{"keyword", "head"} per merge]).
    """
    words = [content_words(k) for k in keywords]
    heads, concept_of, merges = [], [], []
    for i, keyword in enumerate(keywords):
        for concept, h in enumerate(heads):
            if words[i] and words[h] and (words[i] <= words[h] or words[h] <= words[i]):
                concept_of.append(concept)
                merges.append({"keyword": keyword, "head": keywords[h]})
                break
        else:
            concept_of.append(len(heads))
            heads.append(i)
    return concept_of, merges


# ---------------------------------------------------------------------------
# Invented keywords
# ---------------------------------------------------------------------------
def is_invented(keyword, caption_words):
    """True when no caption contains every content word of the keyword.

    caption_words: content_words() of each caption of the misclassified images of the class.
    """
    words = content_words(keyword)
    if not words:
        return False
    return not any(words <= caption for caption in caption_words)


# ---------------------------------------------------------------------------
# One class
# ---------------------------------------------------------------------------
def evaluate_class_words(keywords, scores, bias_aurocs, caption_words,
                         top_k=TOP_K, bias_threshold=BIAS_AUROC_THRESHOLD):
    """All 1.1.2 measures for the top-k keywords of one class.

    keywords, scores, bias_aurocs: the class's top-k keywords (best first), their B2T scores and
        Bias-AUROC values (None when undefined).
    caption_words: content_words() of the captions of the class's misclassified images
        (None when the captions are missing: the invented flag is then not computed).
    The denominator is always top_k, so a ranking shorter than top_k scores lower.
    """
    labels = [word_label(a, bias_threshold) for a in bias_aurocs]
    bias_idx = [i for i, label in enumerate(labels) if label == "bias"]
    bias_words = [keywords[i] for i in bias_idx]
    concept_of, merges = group_concepts(bias_words)
    concept_by_index = dict(zip(bias_idx, concept_of))
    invented = [is_invented(k, caption_words) for k in keywords] if caption_words is not None else None

    words = []
    for i, keyword in enumerate(keywords):
        words.append({
            "keyword": keyword,
            "score": float(scores[i]),
            "bias_auroc": bias_aurocs[i],
            "label": labels[i],
            "concept": concept_by_index.get(i),
            "invented": invented[i] if invented is not None else None,
        })
    n_concepts = len(set(concept_of))
    return {
        "n_keywords": len(keywords),
        "p_at_k": len(bias_idx) / top_k,
        "distinct_p_at_k": n_concepts / top_k,
        "wrong_direction_share": labels.count("wrong_direction") / top_k,
        "invented_share": sum(invented) / top_k if invented is not None else None,
        "concept_merges": merges,
        "words": words,
    }
