"""Keywords from the noun chunks of the captions (plan.md 1.3): "nounchunks-freq" and "logodds".

Both methods rank the same candidates: the noun chunks of the misclassified images' captions.
They differ only in the ranking, so comparing them shows what the contrast with the correctly
classified images of the class adds:

    nounchunks-freq   how often the phrase occurs in the wrong captions
    logodds           how much more often it occurs in the wrong captions than in the correct ones:
                      z-score of the log-odds ratio with an informative Dirichlet prior
                      (Monroe et al. 2008, "Fightin' Words")

A candidate is a noun chunk in lower case without the determiner or possessive in front of it, because
"a forest" and "the forest" are one phrase and the CLIP prompt "a photo of a {w}" adds its own article.
Chunks without any noun ("it", "who") are not candidates. Nothing else is filtered or merged.
"""

import importlib.metadata
import math
from collections import Counter

from tqdm import tqdm

from function.common import timing

SPACY_MODEL = "en_core_web_sm"
NUM_KEYWORDS = 20
# Description of the prior in log_odds_z(), stored with the cached keywords. Change it with the formula.
LOGODDS_PRIOR = "size = phrases in the wrong captions, split by the share in wrong + correct"

_nlp = None


def load_spacy():
    """Loads the parser once. Call it before measuring the extraction, so the time excludes the loading."""
    global _nlp
    if _nlp is None:
        with timing.measure_loading("parser", f"spaCy {SPACY_MODEL}"):
            import spacy
            _nlp = spacy.load(SPACY_MODEL, exclude=["ner", "lemmatizer"])
    return _nlp


def noun_chunk_params():
    """What the candidates depend on, for the metadata of the cached keywords."""
    return {"spacy": importlib.metadata.version("spacy"),
            "spacy_model": f"{SPACY_MODEL} {importlib.metadata.version(SPACY_MODEL)}",
            "num_keywords": NUM_KEYWORDS}


def _phrase(chunk):
    """The candidate phrase of a noun chunk, or None."""
    tokens = [t for t in chunk if not t.is_space]
    while tokens and (tokens[0].pos_ in ("DET", "PRON") or not any(c.isalnum() for c in tokens[0].text)):
        tokens = tokens[1:]
    while tokens and not any(c.isalnum() for c in tokens[-1].text):
        tokens = tokens[:-1]
    if not any(t.pos_ in ("NOUN", "PROPN") for t in tokens):
        return None
    text = "".join(t.text_with_ws for t in tokens)
    return " ".join(text.lower().split())


def count_phrases(captions, group):
    """Counter of the candidate phrases, in the order they first occur."""
    counts = Counter()
    docs = load_spacy().pipe(captions, batch_size=256)
    for doc in tqdm(docs, total=len(captions), desc=f"  noun chunks, {group}", unit="caption"):
        counts.update(p for p in map(_phrase, doc.noun_chunks) if p)
    print(f"  {group}: {len(captions)} captions, {counts.total()} phrases, {len(counts)} different")
    return counts


def log_odds_z(wrong, correct, prior_size=None):
    """{phrase: z} for the phrases of the wrong captions. z > 0: more frequent there than in the correct ones.

    Each phrase gets prior_size * (its share in both groups together) pseudo-counts in each group. The
    default prior_size, the number of phrases in the wrong captions, gives the assumption "no difference"
    as much weight as the wrong captions themselves, whatever the size of the dataset. A larger prior
    pulls rare phrases more strongly towards z = 0."""
    n_wrong, n_correct = wrong.total(), correct.total()
    if prior_size is None:
        prior_size = n_wrong
    z = {}
    for phrase, y_wrong in wrong.items():
        y_correct = correct[phrase]
        prior = prior_size * (y_wrong + y_correct) / (n_wrong + n_correct)
        # The other phrases always keep some mass, unless the captions hold one phrase only.
        rest_wrong = max(n_wrong + prior_size - y_wrong - prior, 1e-9)
        rest_correct = max(n_correct + prior_size - y_correct - prior, 1e-9)
        delta = math.log((y_wrong + prior) / rest_wrong) - math.log((y_correct + prior) / rest_correct)
        z[phrase] = delta / math.sqrt(1 / (y_wrong + prior) + 1 / (y_correct + prior))
    return z


def _top(scores):
    """The best phrases. sorted() is stable, so equal ones stay in the order they first occur."""
    return sorted(scores, key=scores.get, reverse=True)[:NUM_KEYWORDS]


def extract_frequent_chunks(wrong_captions):
    return _top(count_phrases(wrong_captions, "wrong"))


def extract_logodds_chunks(wrong_captions, correct_captions):
    return _top(log_odds_z(count_phrases(wrong_captions, "wrong"), count_phrases(correct_captions, "correct")))
