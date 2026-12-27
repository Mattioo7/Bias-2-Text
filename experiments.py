"""Stage 1 experiments (plan.md 1.5): which b2t.py configurations to run.

This file only describes the runs; run_experiments.py executes them.

Design (plan.md 1.5.1): one factor at a time. Every group starts from the baseline
(ClipCap + YAKE + CLIP ViT-B/32) and changes one step. Combinations of the best variants
are added to the "combinations" group once the single-step results are known.

A run is identified by its b2t.py arguments, so a run listed in several groups is done once.
"""

from dataclasses import dataclass, replace

from function.common.gpt_models import GPT_MODELS
from function.common.output_paths import OUTPUTS_DIR, TIMING_DIR

LLM = "gpt-6-luna"

# Best extractor on ClipCap captions, the second keyword list of the scoring group (plan.md 1.4.3).
# Set after the extraction group is evaluated, e.g. "logodds"; None = scorers compared on YAKE only.
BEST_EXTRACTOR = None

# Option values planned in plan.md but not yet accepted by b2t.py. Runs using them are
# listed as "todo" and never started. Remove a value here once b2t.py implements it.
NOT_IMPLEMENTED = {
    # captioning (plan.md 1.2)
    "florence2-caption", "florence2-detailed", "florence2-more-detailed",
    f"{LLM}-context",
}

# Main datasets: ERM classifier and GroupDRO classifier (negative control, plan.md 1.1.5).
# All runs use the full val set, also the API ones on CelebA (~20k images, plan.md 1.5.2).
DATASETS = {
    "waterbird": dict(erm="best_model_Waterbirds_erm.pth", dro="best_model_Waterbirds_dro.pth"),
    "celeba": dict(erm="best_model_CelebA_erm.pth", dro="best_model_CelebA_dro.pth"),
}

# Two-bias datasets (plan.md 1.5.6), always on the full val set: with a small sample
# one class may have no errors at all. Runs whose checkpoint is missing are skipped.
MARKER_DATASETS = {
    "waterbirds_frame": "best_model_waterbirds_frame_erm.pth",
    "waterbirds_object": "best_model_waterbirds_object_erm.pth",
    "celeba25_object": "best_model_celeba25_object_erm.pth",
    "celeba50_object": "best_model_celeba50_object_erm.pth",
}


@dataclass(frozen=True)
class Run:
    """One b2t.py call."""
    dataset: str
    model: str
    captioner: str = "clipcap"
    keywords: str = "yake"
    score: str = "clip"
    vqa_model: str | None = None
    n_images: int | None = None
    outputs_dir: str = OUTPUTS_DIR

    @property
    def options(self):
        return {self.captioner, self.keywords, self.score, self.vqa_model} - {None}

    @property
    def implemented(self):
        return not (self.options & NOT_IMPLEMENTED)

    @property
    def uses_api(self):
        """Whether the run calls the OpenAI API (costs money), e.g. gpt-6-luna or gpt-6-luna-context."""
        return any(option.startswith(GPT_MODELS) for option in self.options)

    @property
    def name(self):
        parts = [self.dataset, self.model.split(".")[0],
                 f"n={self.n_images or 'all'}", self.captioner, self.keywords, self.score]
        if self.vqa_model:
            parts.append(self.vqa_model)
        if self.outputs_dir != OUTPUTS_DIR:
            parts.insert(0, self.outputs_dir.rstrip("/"))
        return "/".join(parts)

    def b2t_args(self):
        args = ["--dataset", self.dataset, "--model", self.model,
                "--captioning_model", self.captioner,
                "--keyword_extraction_model", self.keywords,
                "--score", self.score]
        if self.vqa_model:
            args += ["--vqa_model", self.vqa_model]
        if self.n_images:
            args += ["--number_val_images", str(self.n_images)]
        if self.outputs_dir != OUTPUTS_DIR:
            args += ["--outputs_dir", self.outputs_dir]
        return args


def _main_dataset_groups(dataset, erm, dro):
    base = Run(dataset, erm)

    def variant(**changes):
        return replace(base, **changes)

    baseline = [base]

    # plan.md 1.2: 4 models, 7 caption sets
    captioning = [variant(captioner=c) for c in (
        "clipcap", "multicap",
        "florence2-caption", "florence2-detailed", "florence2-more-detailed",
        LLM, f"{LLM}-context",
    )]

    # plan.md 1.3: 5 methods x 2 caption sets (short ClipCap, long Florence-2)
    extraction = [variant(captioner=c, keywords=k)
                  for c in ("clipcap", "florence2-more-detailed")
                  for k in ("yake", "nounchunks-freq", "logodds", LLM, f"{LLM}-contrast")]

    # plan.md 1.4.3: 4 scorers on the same cached keywords, first YAKE's, then the best extractor's
    scoring = []
    for k in ("yake", BEST_EXTRACTOR) if BEST_EXTRACTOR else ("yake",):
        scoring += [variant(keywords=k, score=s) for s in ("clip", "clip-l14", "clip-ens")]
        scoring.append(variant(keywords=k, score="vqa", vqa_model=LLM))

    # plan.md 1.1.5: B2T on the GroupDRO classifier should score clearly worse than on ERM
    dro_control = [replace(base, model=dro)]

    return {
        "baseline": baseline,
        "captioning": captioning,
        "extraction": extraction,
        "scoring": scoring,
        "dro_control": dro_control,
    }


def _two_bias_runs():
    # plan.md 1.5.6 and rozdzial4: baseline, more captions, longer captions, both LLM prompts
    captioners = ("clipcap", "multicap", "florence2-more-detailed", LLM, f"{LLM}-context")
    return [Run(dataset, model, captioner=c)
            for dataset, model in MARKER_DATASETS.items()
            for c in captioners]


def build_groups():
    """Group name -> list of runs, in the order they should be run."""
    groups = {}
    for dataset, cfg in DATASETS.items():
        for group, runs in _main_dataset_groups(dataset, **cfg).items():
            groups.setdefault(group, []).extend(runs)
    groups["two_biases"] = _two_bias_runs()
    # Filled in after the single-step groups: 1-2 best variants of each step (plan.md 1.5.1).
    groups["combinations"] = []
    groups["cost_test"] = _cost_test_runs()
    groups["timing"] = _timing_runs(groups)
    return groups


def _timing_runs(groups):
    # Time per 1000 images for the results table (plan.md 1.5.2): every configuration once more, on the
    # first 1000 val images, in its own directory, so every step is measured once from scratch and the
    # caches of outputs/ stay untouched. Run it on an otherwise idle computer. GPT steps cost money again.
    runs = [run for group in ("baseline", "captioning", "extraction", "scoring", "combinations")
            for run in groups[group]]
    return [replace(run, n_images=1000, outputs_dir=TIMING_DIR) for run in dict.fromkeys(runs)]


def _cost_test_runs():
    # API cost check before the full runs (plan.md 1.5.2): GPT captioning + extraction, then GPT VQA,
    # on the first 500 CelebA val images (16 + 13 errors). The VQA run reuses the cached captions and
    # keywords, so it adds only the VQA calls. Tokens and cost end up in usage.json of each run.
    erm = DATASETS["celeba"]["erm"]
    captions = Run("celeba", erm, captioner=LLM, keywords=LLM, n_images=500)
    return [captions, replace(captions, score="vqa", vqa_model=LLM)]


GROUPS = build_groups()
# Groups run when --group is not given. Test groups only run when named.
TEST_GROUPS = {"cost_test", "timing"}
DEFAULT_GROUPS = [group for group in GROUPS if group not in TEST_GROUPS]
