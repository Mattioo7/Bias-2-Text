"""Results table of stage 1 (plan.md 1.5.4): one row per finished b2t.py configuration and bias.

Only collects results that already exist; it loads no model and calls no API. For the newest run of
every configuration in outputs/ it joins:

  pseudo-labels    AUROC (main measure) and balanced accuracy, from eval_pseudo_labels.py
  keywords         P@10, Distinct-P@10, invented words, from eval_word_precision.py
  caption length   mean number of words of the captions in captions.csv
  API cost         USD per 1000 val images, from the usage.jsonl logs next to each cached step. The
                   usage.json of a run holds only the calls that run made itself, so a run that loaded
                   its captions from the cache would look free.
  time             method time per 1000 val images, from timing.json. A run of the same configuration in
                   outputs_timing/ (run_experiments.py --group timing) is preferred: it is measured from
                   scratch. "x base" is relative to clipcap + yake + clip on the same dataset, and only
                   given when both times come from the same directory.

Cost and time are those of the whole method: classification + captioning + keywords + scoring. A value
that can't be determined is left empty, and the notes column says why. Marker datasets have two rows,
one per bias. Worst-group accuracy after GroupDRO (stage 2) is not collected here.

Writes outputs/results_table.csv (all columns) and outputs/results_table.md (the short table printed here).

Usage:
    uv run python results_table.py
    uv run python results_table.py --all_images     # also runs on a subset of val (images=N)
"""

import argparse
import functools
import json
import os

import pandas as pd
from tabulate import tabulate

from function.common import usage
from function.common.gpt_models import GPT_CONTRAST_EXTRACTORS, GPT_MODELS
from function.common.output_paths import OUTPUTS_DIR, TIMING_DIR
from function.evaluation.runs import MARKER_DATASETS, find_runs

BASELINE = ("clipcap", "yake", "clip")
SHORT_COLUMNS = {
    "dataset": "Dataset", "classifier": "Classifier", "images": "Val", "bias": "Bias",
    "captioner": "Captioner", "extractor": "Extractor", "scorer": "Scorer",
    "auroc": "AUROC", "p_at_10": "P@10", "distinct_p_at_10": "Distinct-P@10", "caption_words": "Words/caption",
    "cost_usd_per_1000": "USD/1000", "seconds_per_1000": "s/1000", "time_vs_baseline": "x base",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-o", "--outputs_dir", default=OUTPUTS_DIR, help="Where the b2t.py runs are.")
    parser.add_argument("--timing_dir", default=TIMING_DIR, help="Where the runs made to measure time are.")
    parser.add_argument("--all_images", action="store_true",
                        help="Also runs on a subset of val (images=N). Their measures are not comparable.")
    return parser.parse_args(argv)


def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def step_directories(run_dir):
    """{role: directory} from the path: dataset, classifier, images, captioner, keywords, score."""
    dirs, parts = {}, run_dir.replace("\\", "/").split("/")
    for i, part in enumerate(parts, 1):
        role, _, value = part.partition("=")
        if value:
            dirs[role] = "/".join(parts[:i])
    return dirs


def describe(run_dir):
    """The configuration of a run, read from its path."""
    dirs = step_directories(run_dir)
    value = {role: os.path.basename(d).partition("=")[2] for role, d in dirs.items()}
    return {
        "dataset": value["dataset"], "classifier": value["classifier"], "images": value["images"],
        "captioner": value["captioner"], "extractor": value["keywords"],
        "scorer": value["score"] + (f" {value['vqa']}" if "vqa" in value else ""),
    }, dirs


def config_key(row):
    """What a run in outputs/ and its timing run share: everything but the number of images."""
    return tuple(row[k] for k in ("dataset", "classifier", "captioner", "extractor", "scorer"))


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def read_log(path):
    return usage.read_log(path)


def method_cost(row, dirs, run_dir, predictions):
    """(USD of every API step, notes). USD is None when a paid step has no complete log."""
    total, notes = 0.0, []
    if row["captioner"].startswith(GPT_MODELS):
        # As in b2t.py: the VQA score needs only the captions of the misclassified images,
        # unless the extractor compares them with the correct ones.
        only_wrong = row["scorer"].startswith("vqa") and row["extractor"] not in ("logodds", *GPT_CONTRAST_EXTRACTORS)
        needed = predictions[predictions["correct"] == 0] if only_wrong else predictions
        images = [os.path.basename(image) for image in needed["image"]]
        pool = f"{dirs['dataset']}/_cache/captions/captioner={row['captioner']}"
        cost, n = usage.logged_cost_images(read_log(f"{pool}/usage.jsonl"), images)
        if n < len(images):
            notes.append(f"captioning cost logged for {n}/{len(images)} images")
        total += cost
    for paid, name, path in (
            (row["extractor"].startswith(GPT_MODELS), "keyword", f"{dirs['keywords']}/usage.jsonl"),
            (row["scorer"].startswith(tuple(f"vqa {m}" for m in GPT_MODELS)), "VQA", f"{run_dir}/usage.jsonl")):
        if paid:
            entries = read_log(path)
            cost = usage.logged_cost(entries)[0] if entries else None
            if cost is None:
                notes.append(f"no {name} cost logged")
            else:
                total += cost
    return (None if notes else total), notes


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------
def run_time(run_dir):
    """{seconds_per_1000, workers} from timing.json, or None when some step has no time."""
    timing = read_json(os.path.join(run_dir, "timing.json"))
    if not timing or timing["method_seconds_per_1000_val_images"] is None:
        return None
    workers = {w for step in timing["steps"].values() for w in step.get("workers") or []}
    return {"seconds_per_1000": timing["method_seconds_per_1000_val_images"],
            "api_workers": "/".join(map(str, sorted(workers - {1}))) or None}


def measured_times(timing_dir):
    """{configuration: time} of the runs made only to measure time."""
    times = {}
    for run_dir in find_runs(outputs_dir=timing_dir)[0]:
        time = run_time(run_dir)
        if time:
            times[config_key(describe(run_dir)[0])] = time
    return times


def add_relative_time(rows):
    base = {(r["dataset"], r["classifier"], r["images"], r["time_source"]): r["seconds_per_1000"] for r in rows
            if (r["captioner"], r["extractor"], r["scorer"]) == BASELINE and r["seconds_per_1000"]}
    for r in rows:
        b = base.get((r["dataset"], r["classifier"], r["images"], r["time_source"]))
        r["time_vs_baseline"] = r["seconds_per_1000"] / b if b and r["seconds_per_1000"] else None


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------
def measures(run_dir, bias):
    """Columns of both evaluation scripts for one bias; {} parts are missing when a script was not run."""
    suffix = "_marker" if bias == "marker" else ""
    result, notes = {}, []

    labels = read_json(os.path.join(run_dir, f"pseudo_labels_train{suffix}.json"))
    if labels is None:
        notes.append("pseudo-labels not evaluated")
    else:
        for rule, r in labels["rules"].items():
            if "error" in r:
                if rule == "top_k":
                    notes.append(f"pseudo-labels: {r['error']}")
                continue
            for i, c in enumerate(r["classes"].values()):
                for name in ("auroc", "balanced_accuracy"):
                    result[f"{name}_{rule}_class{i}"] = c[name]
                    low, high = c.get(f"{name}_ci95", (None, None))
                    result[f"{name}_{rule}_class{i}_low"], result[f"{name}_{rule}_class{i}_high"] = low, high

    words = read_json(os.path.join(run_dir, f"word_precision{suffix}.json"))
    if words is None:
        notes.append("P@10 not evaluated")
    else:
        for i, c in enumerate(words["classes"].values()):
            result[f"p_at_10_class{i}"] = c["p_at_k"]
            result[f"distinct_p_at_10_class{i}"] = c["distinct_p_at_k"]
            result[f"wrong_direction_class{i}"] = c["wrong_direction_share"]
            result[f"invented_class{i}"] = c["invented_share"]
    return result, notes


def collect(run_dir, times):
    """The rows of one run: one per bias."""
    row, dirs = describe(run_dir)
    predictions = pd.read_csv(f"{dirs['images']}/predictions.csv")
    captions = pd.read_csv(f"{dirs['captioner']}/captions.csv")
    row["n_val"], row["n_errors"] = len(predictions), int((predictions["correct"] == 0).sum())
    row["caption_words"] = captions["caption"].astype(str).str.split().str.len().mean()

    cost, notes = method_cost(row, dirs, run_dir, predictions)
    row["cost_usd_per_1000"] = None if cost is None else cost / len(predictions) * 1000
    own, measured = run_time(run_dir), times.get(config_key(row))
    time = measured or own or {"seconds_per_1000": None, "api_workers": None}
    row.update(time, time_source="timing run" if measured else "this run" if own else None)
    if not (measured or own):
        notes.append("time unknown")

    rows = []
    for bias in ("place", "marker") if row["dataset"] in MARKER_DATASETS else ("place",):
        values, missing = measures(run_dir, bias)
        rows.append({**row, "bias": bias, **values, "run": run_dir.replace("\\", "/"),
                     "notes": "; ".join(notes + missing)})
    return rows


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def pair(row, name, digits):
    """Both classes in one cell, class 0 first (landbird / waterbird, not blond / blond)."""
    values = [row.get(f"{name}_class{i}") for i in (0, 1)]
    return " / ".join("-" if pd.isna(v) else f"{v:.{digits}f}" for v in values) if any(
        not pd.isna(v) for v in values) else ""


def number(value, digits):
    return "" if value is None or pd.isna(value) else f"{value:.{digits}f}"


def short_table(rows):
    table = []
    for r in rows:
        cells = {**r, "auroc": pair(r, "auroc_top_k", 3), "p_at_10": pair(r, "p_at_10", 1),
                 "distinct_p_at_10": pair(r, "distinct_p_at_10", 1), "caption_words": number(r["caption_words"], 1),
                 "cost_usd_per_1000": number(r["cost_usd_per_1000"], 4),
                 "seconds_per_1000": number(r["seconds_per_1000"], 1),
                 "time_vs_baseline": number(r["time_vs_baseline"], 2)}
        table.append([cells[c] for c in SHORT_COLUMNS])
    return tabulate(table, headers=list(SHORT_COLUMNS.values()), tablefmt="github", disable_numparse=True)


def main():
    args = parse_args()
    runs = [r for r in find_runs(outputs_dir=args.outputs_dir)[0]
            if args.all_images or os.path.basename(step_directories(r)["images"]) == "images=all"]
    if not runs:
        print(f"No finished runs in {args.outputs_dir}")
        return
    times = measured_times(args.timing_dir)
    print(f"{len(runs)} configurations in {args.outputs_dir}, {len(times)} timing runs in {args.timing_dir}\n")

    rows = [row for run_dir in runs for row in collect(run_dir, times)]
    add_relative_time(rows)
    table = short_table(rows)
    print(table)
    print("\nTwo values = class 0 / class 1 (landbird / waterbird, not blond / blond). AUROC: rule top_k.")
    incomplete = [r for r in rows if r["notes"]]
    if incomplete:
        print("\nIncomplete rows:")
        for r in incomplete:
            print(f"  {'/'.join(config_key(r))} [{r['images']}, {r['bias']}]: {r['notes']}")

    csv_path = os.path.join(args.outputs_dir, "results_table.csv").replace("\\", "/")
    df = pd.DataFrame(rows)
    df = df[[c for c in df.columns if c not in ("run", "notes")] + ["run", "notes"]]
    df.to_csv(csv_path, index=False)
    md_path = csv_path[:-4] + ".md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(table + "\n")
    print(f"\nSaved {csv_path} and {md_path}")


if __name__ == "__main__":
    main()
