"""Precision@10 of bias words, Distinct-P@10 and invented keywords (plan.md 1.1.2).

For each finished b2t.py run, per class, on the 10 best keywords of its B2T ranking (no rule, no
human choice; class words like 'bird' stay, as in 1.1.1):
  1. Bias-AUROC of every keyword, with SigLIP (a different model than any B2T scorer, so CLIP does
     not grade itself): similarity of the keyword to every val image; AUROC of the images whose
     bias value is the one atypical for the class (landbird errors -> water), computed inside each
     class and averaged over the classes. Bias word = Bias-AUROC >= 0.7, in the right direction.
  2. P@10 = bias words / 10.
  3. Distinct-P@10 = distinct concepts among the bias words / 10. Two keywords are one concept when
     one's content words contain the other's (bamboo / bamboo forest, tree / trees); synonyms
     (forest / woods) stay separate.
  4. Invented share = keywords none of whose captions (misclassified images of the class) contains
     all their content words / 10. Catches extractors that make words up; P@10 does not, since
     SigLIP understands a made-up "lake" as well as a real one.

All val images are used (not only the run's --number_val_images), so the word labels are the same
for every run of a dataset. Image embeddings are computed once per dataset and cached under
outputs/dataset=<...>/_cache/image_embeddings/siglip=<...>/.

Writes word_precision[_marker].json into each run directory (overwritten on a re-run; the result
is the same) and prints a table per class.

Usage:
    uv run python eval_word_precision.py <run_dir> [<run_dir> ...]
    uv run python eval_word_precision.py --all            # every finished run under outputs/
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Started before the imports, so the total time includes loading the libraries.
import time
start_time = time.perf_counter()

# torch and transformers take a while to import with no output. DataLoader workers on Windows
# re-import this file as "__mp_main__", so they stay silent.
if __name__ == "__main__":
    print("Word precision evaluation started. Loading libraries (torch, transformers)...", flush=True)

import argparse
import json

import pandas as pd
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from function.common.output_paths import OUTPUTS_DIR
from function.evaluation.keyword_rule import read_ranking
from function.evaluation.runs import (BASES, confirm_config, dataset_info, elapsed, load_run_configs, load_split, log,
                                      print_config, print_step, print_total_time, run_label, save_cache, split_labels)
from function.evaluation.word_quality import (BIAS_AUROC_THRESHOLD, TOP_K, bias_auroc, content_words,
                                              evaluate_class_words)

SPLIT = "val"  # the split B2T ran on
# Prompts for a keyword's similarity to images, averaged; fixed for every configuration. Neutral on
# purpose: no class or dataset words, so only the keyword decides.
TEXT_TEMPLATES = ["a photo of {}.", "a photo with {}.", "a picture showing {}."]


# ---------------------------------------------------------------------------
# Arguments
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
    parser.add_argument("--model", default="google/siglip-base-patch16-224",
                        help="SigLIP model from Hugging Face that labels the keywords (downloaded on first use).")
    parser.add_argument("--bias_threshold", type=float, default=BIAS_AUROC_THRESHOLD,
                        help="Bias-AUROC from which a keyword counts as a bias word.")
    parser.add_argument("--batch_size", type=int, default=128, help="Images per SigLIP batch (cache only).")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers (cache only).")
    parser.add_argument("-y", "--yes", action="store_true", help="Skip the 'Run with this config?' question.")
    args = parser.parse_args(argv)
    if not args.runs and not args.all:
        parser.error("give run directories or --all")
    return args


def config_rows(args, device):
    rows = {"device": device, "split": SPLIT, "top_k": TOP_K}
    rows.update({name: value for name, value in vars(args).items() if name not in ("runs", "yes")})
    rows["text_templates"] = " | ".join(TEXT_TEMPLATES)
    rows["class_words"] = "kept (as in 1.1.1)"
    rows["concept_rule"] = "contained (one keyword holds the other's words)"
    return rows


# ---------------------------------------------------------------------------
# SigLIP
# ---------------------------------------------------------------------------
def load_siglip(name, device):
    from transformers import AutoModel, AutoProcessor
    model = AutoModel.from_pretrained(name).to(device).eval()
    processor = AutoProcessor.from_pretrained(name)
    return model, processor


def image_transform(processor):
    """torchvision version of the SigLIP image processor (picklable, for DataLoader workers on Windows)."""
    p = processor.image_processor
    size = (p.size["height"], p.size["width"])
    return transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(p.image_mean, p.image_std),
    ])


def encode_texts(model, processor, texts, device):
    """Normalised SigLIP text embeddings, one row per text."""
    embeddings = []
    with torch.no_grad():
        for i in range(0, len(texts), 256):
            tokens = processor.tokenizer(texts[i:i + 256], padding="max_length", truncation=True,
                                         return_tensors="pt").to(device)
            e = model.get_text_features(**tokens).float()
            embeddings.append(e / e.norm(dim=-1, keepdim=True))
    return torch.cat(embeddings).cpu()


def keyword_embeddings(model, processor, keywords, device):
    """Prompt embeddings, keywords x dim, averaged over TEXT_TEMPLATES and normalised."""
    prompts = encode_texts(model, processor, [t.format(k) for k in keywords for t in TEXT_TEMPLATES], device)
    prompts = prompts.view(len(keywords), len(TEXT_TEMPLATES), -1).mean(dim=1)
    return prompts / prompts.norm(dim=-1, keepdim=True)


_embedding_memory = {}  # dataset -> cache, so several runs of one dataset read the file once


def image_embeddings(dataset, folder, model, processor, device, args):
    """Normalised SigLIP image features of the val split plus labels, cached once per dataset."""
    if dataset in _embedding_memory:
        log(f"Image embeddings of {dataset} {SPLIT}: already in memory "
            f"({len(_embedding_memory[dataset]['y'])} images)", 2)
        return _embedding_memory[dataset]

    model_dir = args.model.replace("/", "--")
    cache_path = f"{OUTPUTS_DIR}dataset={dataset}/_cache/image_embeddings/siglip={model_dir}/split={SPLIT}.pt"
    t = time.perf_counter()
    if os.path.exists(cache_path):
        log(f"Loading cached image embeddings: {cache_path}", 2)
        cache = torch.load(cache_path)
        log(f"{len(cache['y'])} images loaded in {elapsed(t)}", 2)
    else:
        log(f"No cached SigLIP image embeddings for {dataset} {SPLIT} yet: computing them once "
            f"(later runs load them from the cache)", 2)
        split = load_split(dataset, folder, SPLIT, image_transform(processor))
        log(f"{len(split)} images, batch size {args.batch_size}, {args.num_workers} DataLoader workers "
            f"(the first batch takes a while: workers start up)", 2)
        loader = DataLoader(split, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
        features = []
        with torch.no_grad():
            for batch in tqdm(loader, desc="    SigLIP image embeddings", unit="batch"):
                f = model.get_image_features(pixel_values=batch[0].to(device)).float()
                features.append((f / f.norm(dim=-1, keepdim=True)).half().cpu())
        cache = {"features": torch.cat(features), **split_labels(split)}
        save_cache(cache, cache_path)
        log(f"Done in {elapsed(t)}; saved to {cache_path}", 2)
    _embedding_memory[dataset] = cache
    return cache


# ---------------------------------------------------------------------------
# Captions
# ---------------------------------------------------------------------------
def find_upwards(run_dir, filename, levels=5):
    """Path of `filename` in run_dir or the nearest parent directory holding it, or None."""
    directory = os.path.abspath(run_dir)
    for _ in range(levels + 1):
        path = os.path.join(directory, filename)
        if os.path.exists(path):
            return path
        directory = os.path.dirname(directory)
    return None


def wrong_caption_words(run_dir, n_classes):
    """{class: [content words of each caption of a misclassified image]} or None when files are missing.

    captions.csv sits in the captioner directory above the run, predictions.csv one level higher.
    """
    captions_path, predictions_path = find_upwards(run_dir, "captions.csv"), find_upwards(run_dir, "predictions.csv")
    if not captions_path or not predictions_path:
        return None, captions_path
    captions = pd.read_csv(captions_path).dropna(subset=["caption"])
    predictions = pd.read_csv(predictions_path)
    df = captions.merge(predictions[["image", "actual", "correct"]], on="image")
    wrong = df[df["correct"] == 0]
    return {c: [content_words(t) for t in wrong.loc[wrong["actual"] == c, "caption"].astype(str)]
            for c in range(n_classes)}, captions_path


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_run(run_dir, config, model, processor, device, args):
    dataset, base_name, folder = dataset_info(config)
    if args.bias == "marker" and folder is None:
        raise ValueError(f"--bias marker needs a marker dataset, not '{config['dataset']}'")
    base = BASES[base_name]
    class_names, value_names = base["class_names"], base["value_names"][args.bias]
    typical = base["typical"][args.bias]

    ranking = read_ranking(run_dir, class_names, config["score"])
    log("B2T ranking: " + ", ".join(f"{class_names[c]} {len(ranking[c])} keywords" for c in (0, 1)), 2)
    captions, captions_path = wrong_caption_words(run_dir, len(class_names))
    if captions is None:
        log("captions.csv or predictions.csv not found: invented-word flag not computed", 2)
    else:
        log(f"Captions of misclassified images ({captions_path.replace(chr(92), '/')}): "
            + ", ".join(f"{class_names[c]} {len(captions[c])}" for c in (0, 1)), 2)
    cache = image_embeddings(dataset, folder, model, processor, device, args)
    features = cache["features"].float()
    y, bias = cache["y"].numpy(), cache[args.bias].numpy()

    result = {
        "run": run_dir.replace("\\", "/"),
        "score": config["score"],
        "split": SPLIT,
        "bias": args.bias,
        "model": args.model,
        "top_k": TOP_K,
        "bias_threshold": args.bias_threshold,
        "concept_rule": "contained",
        "text_templates": TEXT_TEMPLATES,
        "classes": {},
    }
    for c in (0, 1):
        expected = 1 - typical[c]  # errors of class c describe the value atypical for c
        top = ranking[c][:TOP_K]
        keywords, scores = [k for k, _ in top], [s for _, s in top]
        log(f"{class_names[c]}: top {len(keywords)} keywords, expected to point to '{value_names[expected]}'", 2)
        if not keywords:
            result["classes"][class_names[c]] = {"error": "empty ranking"}
            continue
        prompts = keyword_embeddings(model, processor, keywords, device)
        similarity = (features @ prompts.T).numpy()  # images x keywords
        aurocs = [bias_auroc(similarity[:, i], y, bias, expected) for i in range(len(keywords))]
        measures = evaluate_class_words(keywords, scores, aurocs, captions[c] if captions is not None else None,
                                        top_k=TOP_K, bias_threshold=args.bias_threshold)
        result["classes"][class_names[c]] = {"expected_value": value_names[expected], **measures}
        print_class(class_names[c], value_names[expected], measures)
    return result


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
LABEL_MARK = {"bias": "bias", "wrong_direction": "WRONG DIR", "none": "-"}


def print_class(class_name, expected, m):
    print(f"    {'#':>2}  {'keyword':<28} {'B2T score':>9}  {'Bias-AUROC':>10}  {'label':<9}  {'concept':>7}  invented")
    for i, w in enumerate(m["words"], 1):
        a = f"{w['bias_auroc']:.3f}" if w["bias_auroc"] is not None else "n/a"
        concept = str(w["concept"] + 1) if w["concept"] is not None else ""
        invented = {True: "YES", False: "", None: "n/a"}[w["invented"]]
        print(f"    {i:>2}  {w['keyword'][:28]:<28} {w['score']:>9.3f}  {a:>10}  {LABEL_MARK[w['label']]:<9}  "
              f"{concept:>7}  {invented}")
    for merge in m["concept_merges"]:
        print(f"    merged: '{merge['keyword']}' into '{merge['head']}' (contained)")
    print(f"    {class_name} -> {expected}: {summary_cells(m)}", flush=True)


def summary_cells(m):
    invented = f"{m['invented_share']:.1f}" if m["invented_share"] is not None else "n/a"
    return (f"P@{TOP_K} {m['p_at_k']:.1f}, Distinct-P@{TOP_K} {m['distinct_p_at_k']:.1f}, "
            f"wrong direction {m['wrong_direction_share']:.1f}, invented {invented}")


def print_summary(summary):
    for label, result in summary:
        print(f"\n{label}")
        if isinstance(result, str):
            print(f"  SKIPPED: {result}")
            continue
        for name, m in result["classes"].items():
            if "error" in m:
                print(f"  {name}: skipped ({m['error']})")
                continue
            print(f"  {name} -> {m['expected_value']}: {summary_cells(m)}")


if __name__ == "__main__":
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print_config(config_rows(args, device))
    configs = load_run_configs(args, args.bias)
    runs = list(configs)
    confirm_config(args)

    print_step(f"STEP 1/2: Load SigLIP {args.model}")
    t = time.perf_counter()
    log("(downloaded from Hugging Face on first use)")
    model, processor = load_siglip(args.model, device)
    log(f"Loaded on {device} in {elapsed(t)}")

    print_step(f"STEP 2/2: Evaluate {len(runs)} run(s) on {SPLIT}")
    out_name = "word_precision" + ("_marker" if args.bias == "marker" else "") + ".json"
    summary = []
    for i, run_dir in enumerate(runs, 1):
        label = run_label(configs[run_dir])
        print(f"\n[{i}/{len(runs)}] {label}")
        log(run_dir.replace("\\", "/"))
        t = time.perf_counter()
        try:
            result = evaluate_run(run_dir, configs[run_dir], model, processor, device, args)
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
    print_total_time("Word precision evaluation", start_time)
