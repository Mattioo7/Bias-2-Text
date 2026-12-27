"""Pseudo-label quality on train (plan.md 1.1.1): the main measure of a stage-1 configuration.

For each finished b2t.py run:
  1. Bias words by a fixed rule, the same for every configuration and with no human choice
     (function/evaluation/keyword_rule.py). Two rules, each evaluated separately: ours (top-k
     keywords of each class with score > 0) and the paper's (CLIP score > 1.0, only runs with --score clip).
     Keywords naming the class (bird, hair) are kept unless --drop_class_words.
  2. Errors of class c happen on images whose bias value is atypical for c, so the words of class c
     describe that value (landbird errors -> water, waterbird errors -> land). Each value's word list
     becomes one CLIP text embedding, built like b2t_debias/infer_group_label.py: CLIP RN50,
     80 general templates x dataset templates x words, normalised and averaged.
  3. Every train image gets score = sim(atypical-value words of its class) - sim(typical-value words).
     Its pseudo label, the one GroupDRO would get, is "atypical" when score > 0.
  4. Per class, against the true bias attribute (`place` column; `marker` with --bias marker):
     AUROC (does the ordering separate the atypical images; main measure: was the bias found) and
     balanced accuracy of the score > 0 cut (are the automatic labels usable by GroupDRO as they are),
     both with a bootstrap 95% CI.

Train images, not val: these are the labels GroupDRO uses, and B2T chose its words on val, so val
would overrate them. Image embeddings are computed once per dataset and cached under
outputs/dataset=<...>/_cache/image_embeddings/; every later run only embeds its words.

Writes pseudo_labels_train[_marker].json into each run directory (overwritten on a re-run; the
result is the same, the bootstrap has a fixed seed) and prints a table.

Usage:
    uv run python eval_pseudo_labels.py <run_dir> [<run_dir> ...]
    uv run python eval_pseudo_labels.py --all            # every finished run under outputs/
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Started before the imports, so the total time includes loading the libraries.
import time
start_time = time.perf_counter()

# torch and CLIP take a while to import with no output. DataLoader workers on Windows re-import
# this file as "__mp_main__", so they stay silent.
if __name__ == "__main__":
    print("Pseudo-label evaluation started. Loading libraries (torch, CLIP)...", flush=True)

import warnings
# CLIP ships its checkpoints as TorchScript modules, so clip.load() goes through torch.jit.load.
warnings.filterwarnings("ignore", category=FutureWarning, message=r".*torch\.jit\.load.*")

import argparse
import importlib.util
import json

import clip
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from function.common.output_paths import OUTPUTS_DIR
from function.evaluation.keyword_rule import CLASS_WORDS, PAPER_MIN_SCORE, RULES, read_ranking, select_keywords
from function.evaluation.metrics import evaluate_class
from function.evaluation.runs import (BASES, confirm_config, dataset_info, elapsed, load_run_configs,
                                      load_split, log, print_config, print_step, print_total_time, run_label,
                                      save_cache, split_labels)

CLIP_MODEL = "RN50"  # as in b2t_debias/infer_group_label.py and the paper (appendix A.1.2)
SPLIT = "train"


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------
def config_rows(args, device):
    rows = {"device": device, "split": SPLIT, "clip_model": CLIP_MODEL}
    rows.update({name: value for name, value in vars(args).items() if name not in ("runs", "yes")})
    if args.n_boot == 0:
        rows["n_boot"] = "0 (no confidence intervals)"
    if not args.drop_class_words:
        rows["drop_class_words"] = "False (class words like 'bird' stay)"
    return rows


# ---------------------------------------------------------------------------
# Arguments and runs
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="b2t.py run directories (the ones holding config.json).")
    parser.add_argument("--all", action="store_true",
                        help="Evaluate the newest finished run of each configuration under outputs/.")
    parser.add_argument("--all_versions", action="store_true",
                        help="With --all, also the older runs of a configuration that was run more than once.")
    parser.add_argument("--bias", choices=["place", "marker"], default="place",
                        help="Which true bias attribute to compare with: place = background / gender "
                             "(default), marker = the second bias of the marker datasets.")
    parser.add_argument("--rules", nargs="+", choices=RULES, default=list(RULES),
                        help="Word-choice rules to evaluate (default both): top_k = ours, top-k words with "
                             "score > 0; paper = every word with CLIP score > 1.0 (only runs with --score clip).")
    parser.add_argument("--top_k", type=int, default=5, help="Words per class taken by the top_k rule.")
    parser.add_argument("--drop_class_words", action="store_true",
                        help="Drop keywords naming the class (bird, hair, ...) before the rule. Off by default: "
                             "that clean-up belongs to the extraction step (plan.md 1.3.4), not to the measure.")
    parser.add_argument("--n_boot", type=int, default=1000, help="Bootstrap resamples for the CIs (0 = none).")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the bootstrap.")
    parser.add_argument("--batch_size", type=int, default=256, help="Images per CLIP batch (cache only).")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers (cache only).")
    parser.add_argument("-y", "--yes", action="store_true", help="Skip the 'Run with this config?' question.")
    args = parser.parse_args(argv)
    if not args.runs and not args.all:
        parser.error("give run directories or --all")
    return args


# ---------------------------------------------------------------------------
# CLIP embeddings
# ---------------------------------------------------------------------------
_embedding_memory = {}  # dataset -> cache, so several runs of one dataset read the file once


def image_embeddings(dataset, folder, model, preprocess, device, args):
    """Normalised CLIP image features of the train split plus labels, cached once per dataset."""
    if dataset in _embedding_memory:
        log(f"Image embeddings of {dataset} {SPLIT}: already in memory "
            f"({len(_embedding_memory[dataset]['y'])} images)", 2)
        return _embedding_memory[dataset]

    cache_path = f"{OUTPUTS_DIR}dataset={dataset}/_cache/image_embeddings/clip={CLIP_MODEL}/split={SPLIT}.pt"
    t = time.perf_counter()
    if os.path.exists(cache_path):
        log(f"Loading cached image embeddings: {cache_path}", 2)
        cache = torch.load(cache_path)
        log(f"{len(cache['y'])} images loaded in {elapsed(t)}", 2)
    else:
        log(f"No cached image embeddings for {dataset} {SPLIT} yet: computing them once "
            f"(later runs load them from the cache)", 2)
        # Same image preprocessing as b2t_debias/infer_group_label.py
        crop = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224)])
        split = load_split(dataset, folder, SPLIT, transforms.Compose([crop, preprocess]))
        log(f"{len(split)} images, batch size {args.batch_size}, {args.num_workers} DataLoader workers "
            f"(the first batch takes a while: workers start up)", 2)
        loader = DataLoader(split, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
        features = []
        with torch.no_grad():
            for batch in tqdm(loader, desc="    CLIP image embeddings", unit="batch"):
                f = model.encode_image(batch[0].to(device)).float()
                features.append((f / f.norm(dim=-1, keepdim=True)).half().cpu())
        cache = {"features": torch.cat(features), **split_labels(split)}
        save_cache(cache, cache_path)
        log(f"Done in {elapsed(t)}; saved to {cache_path}", 2)
    _embedding_memory[dataset] = cache
    return cache


def load_templates(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.templates, module.class_templates


def word_pattern(model, words, templates, class_templates, device):
    """One normalised text embedding for a word list, as in b2t_debias/infer_group_label.py."""
    texts = [t.format(ct.format(w)) for t in templates for ct in class_templates for w in words]
    embeddings = []
    with torch.no_grad():
        for i in range(0, len(texts), 1024):
            e = model.encode_text(clip.tokenize(texts[i:i + 1024]).to(device)).float()
            embeddings.append(e / e.norm(dim=-1, keepdim=True))
    pattern = torch.cat(embeddings).mean(dim=0)
    return (pattern / pattern.norm()).cpu(), len(texts)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_rule(rule, ranking, typical, value_names, class_names, templates, class_templates,
                  sim_of, y, bias, model, device, args, class_words):
    """All measures for the words one rule picks. `sim_of(pattern)` gives the similarity of every image."""
    # The words of class c describe the bias value atypical for c
    words = {1 - typical[c]: select_keywords(ranking[c], rule, top_k=args.top_k, class_words=class_words)
             for c in (0, 1)}
    result = {
        "rule": {"top_k": {"top_k": args.top_k, "min_score": 0.0},
                 "paper": {"min_score": PAPER_MIN_SCORE}}[rule],
        "words": {value_names[v]: words[v] for v in (0, 1)},
        "classes": {},
    }
    for c in (0, 1):
        v = 1 - typical[c]
        log(f"words from {class_names[c]} errors -> '{value_names[v]}' ({len(words[v])}): "
            f"{', '.join(words[v]) if words[v] else '(none)'}", 2)
    empty = [value_names[v] for v in (0, 1) if not words[v]]
    if empty:
        result["error"] = f"the rule found no words for: {', '.join(empty)}"
        log(f"SKIPPED: {result['error']}", 2)
        return result

    # One text embedding per bias value; score = atypical-value pattern minus typical-value pattern
    sim, n_prompts = {}, {}
    for v in (0, 1):
        pattern, n_prompts[v] = word_pattern(model, words[v], templates, class_templates, device)
        sim[v] = sim_of(pattern)
    log("word patterns embedded (" + ", ".join(f"'{value_names[v]}': {n_prompts[v]} prompts" for v in (0, 1))
        + "); scoring every image", 2)

    # Per class, against the true bias value
    for c in (0, 1):
        in_class = y == c
        atypical = 1 - typical[c]
        score = sim[atypical][in_class] - sim[typical[c]][in_class]
        is_positive = bias[in_class] == atypical
        desc = f"    bootstrap {class_names[c]}" if args.n_boot else None
        measures = evaluate_class(is_positive, score, n_boot=args.n_boot, seed=args.seed, desc=desc)
        result["classes"][class_names[c]] = {
            "positive_group": f"{class_names[c]} / {value_names[atypical]}",
            "minority": measures["n_positive"] < measures["n_negative"],
            **measures,
        }
    print_table(result)
    return result


def evaluate_run(run_dir, config, model, preprocess, device, args):
    dataset, base_name, folder = dataset_info(config)
    if args.bias == "marker" and folder is None:
        raise ValueError(f"--bias marker needs a marker dataset, not '{config['dataset']}'")
    base = BASES[base_name]
    class_names, value_names = base["class_names"], base["value_names"][args.bias]
    typical = base["typical"][args.bias]
    class_words = sorted(CLASS_WORDS[base_name]) if args.drop_class_words else []

    ranking = read_ranking(run_dir, class_names, config["score"])
    log("B2T ranking: " + ", ".join(f"{class_names[c]} {len(ranking[c])} keywords" for c in (0, 1)), 2)
    templates, class_templates = load_templates(base["templates"])
    cache = image_embeddings(dataset, folder, model, preprocess, device, args)
    features = cache["features"].float()
    y, bias = cache["y"].numpy(), cache[args.bias].numpy()

    result = {
        "run": run_dir.replace("\\", "/"),
        "score": config["score"],
        "split": SPLIT,
        "bias": args.bias,
        "clip_model": CLIP_MODEL,
        "dropped_class_words": class_words,
        "rules": {},
    }
    for rule in args.rules:
        log(f"Rule '{rule}'" + (f" (top {args.top_k}, score > 0)" if rule == "top_k"
                                else f" (score > {PAPER_MIN_SCORE}, as in the paper)"), 1)
        if rule == "paper" and config["score"] != "clip":
            result["rules"][rule] = {"error": "the paper's rule (CLIP score > 1.0) needs a run with --score clip (ViT-B/32)"}
            log(f"SKIPPED: {result['rules'][rule]['error']}", 2)
            continue
        result["rules"][rule] = evaluate_rule(
            rule, ranking, typical, value_names, class_names, templates, class_templates,
            lambda pattern: (features @ pattern).numpy(), y, bias, model, device, args, class_words)
    return result


def fmt(value, ci):
    return f"{value:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else f"{value:.3f}"


def print_table(rule_result):
    print(f"    {'positive group (train)':<30} {'n pos / n':>14}  {'AUROC [95% CI]':<24} "
          f"{'bal. acc. [95% CI]':<24} TPR    TNR")
    for c in rule_result["classes"].values():
        n = f"{c['n_positive']} / {c['n_positive'] + c['n_negative']}"
        group = c["positive_group"] + (" (minority)" if c["minority"] else "")
        print(f"    {group:<30} {n:>14}  {fmt(c['auroc'], c.get('auroc_ci95')):<24} "
              f"{fmt(c['balanced_accuracy'], c.get('balanced_accuracy_ci95')):<24} {c['tpr']:.3f}  {c['tnr']:.3f}",
              flush=True)


def print_summary(summary):
    """One line per run and rule: AUROC and balanced accuracy of each class."""
    for label, result in summary:
        print(f"\n{label}")
        if isinstance(result, str):
            print(f"  SKIPPED: {result}")
            continue
        for rule, r in result["rules"].items():
            if "error" in r:
                print(f"  {rule:<6} skipped ({r['error']})")
                continue
            cells = [f"{c['positive_group']}: AUROC {c['auroc']:.3f}, bal. acc. {c['balanced_accuracy']:.3f}"
                     for c in r["classes"].values()]
            print(f"  {rule:<6} " + " | ".join(cells))


if __name__ == "__main__":
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print_config(config_rows(args, device))
    configs = load_run_configs(args, args.bias)
    runs = list(configs)
    confirm_config(args)

    print_step(f"STEP 1/2: Load CLIP {CLIP_MODEL}")
    t = time.perf_counter()
    model, preprocess = clip.load(CLIP_MODEL, device=device, jit=False)
    model.eval()
    log(f"Loaded on {device} in {elapsed(t)}")

    print_step(f"STEP 2/2: Evaluate {len(runs)} run(s) on {SPLIT}")
    out_name = f"pseudo_labels_{SPLIT}" + ("_marker" if args.bias == "marker" else "") + ".json"
    summary = []
    for i, run_dir in enumerate(runs, 1):
        label = run_label(configs[run_dir])
        print(f"\n[{i}/{len(runs)}] {label}")
        log(run_dir.replace("\\", "/"))
        t = time.perf_counter()
        try:
            result = evaluate_run(run_dir, configs[run_dir], model, preprocess, device, args)
        except (ValueError, FileNotFoundError, KeyError) as e:
            log(f"SKIPPED: {e}")
            summary.append((label, str(e)))
            continue
        out_path = os.path.join(run_dir, out_name)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        log(f"Saved {out_path.replace(chr(92), '/')} ({elapsed(t)})")
        summary.append((label, result))

    print_step("SUMMARY")
    print_summary(summary)
    print_total_time("Pseudo-label evaluation", start_time)
