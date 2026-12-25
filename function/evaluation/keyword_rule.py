"""Fixed, human-free rule that picks the bias words of a b2t.py run (plan.md 1.1.1).

The same rule for every configuration, so configurations are compared on what B2T found and
not on what a person would pick from the lists. Two rules (RULES below): ours (top-k with a
positive score) and the paper's (CLIP score > 1.0).
"""

import ast
import os
import re

import pandas as pd

# Words that describe the class, not the bias; used only with --drop_class_words. A keyword is
# dropped when any of its words is here ("bird flies", "blonde hair"). Lower case; words are split
# on anything but letters.
CLASS_WORDS = {
    "waterbird": {"bird", "birds", "fowl", "landbird", "landbirds", "waterbird", "waterbirds"},
    "celeba": {"blond", "blonde", "blondes", "hair", "haired", "hairs", "hairstyle", "hairstyles", "haircut"},
}


def is_class_word(keyword, class_words):
    return any(word in class_words for word in re.findall(r"[a-z]+", keyword.lower()))


def read_ranking(run_dir, class_names, score):
    """{class index: [(keyword, score), ...] sorted by score, highest first} from a run directory.

    CLIP runs: the Score column of diff_<class>.csv (similarity on wrong minus correct images).
    VQA runs: wrong_ratios - correct_ratios from vqa_scores.csv (percentage points), the same
    "more often on the errors" direction.
    """
    ranking = {}
    if score == "clip":
        for c, name in enumerate(class_names):
            df = pd.read_csv(os.path.join(run_dir, f"diff_{name}.csv"))
            ranking[c] = list(zip(df["Keyword"].astype(str), df["Score"].astype(float)))
    elif score == "vqa":
        df = pd.read_csv(os.path.join(run_dir, "vqa_scores.csv"), index_col="Metric")
        for c in range(len(class_names)):
            correct = ast.literal_eval(df.loc["correct_ratios", f"Class_{c}"])
            wrong = ast.literal_eval(df.loc["wrong_ratios", f"Class_{c}"])
            ranking[c] = [(kw, wrong[kw] - correct.get(kw, 0.0)) for kw in wrong]
    else:
        raise ValueError(f"Unknown score '{score}'")
    return {c: sorted(r, key=lambda kv: kv[1], reverse=True) for c, r in ranking.items()}


# Fixed rules, the same for every configuration (plan.md 1.1.1):
#   top_k  our rule: the k best keywords with score > 0; independent of the score's scale,
#          so it works the same for CLIP and VQA runs
#   paper  the paper's rule (footnote 4): every keyword with CLIP score > 1.0; CLIP runs only,
#          for comparison with the paper
RULES = ("top_k", "paper")
PAPER_MIN_SCORE = 1.0


def select_keywords(ranking, rule, top_k=5, class_words=()):
    """Keywords chosen by `rule` from one class's ranking, best first.

    class_words: keywords containing any of these words are dropped first (off by default:
    removing class words belongs to the extraction step, plan.md 1.3.4, not to the measure).
    """
    ranking = [(kw, s) for kw, s in ranking if not is_class_word(kw, class_words)]
    if rule == "top_k":
        return [kw for kw, s in ranking if s > 0][:top_k]
    if rule == "paper":
        return [kw for kw, s in ranking if s > PAPER_MIN_SCORE]
    raise ValueError(f"Unknown rule '{rule}'")
