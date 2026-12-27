"""Shared by the stage-1 evaluation scripts (eval_pseudo_labels.py, eval_word_precision.py):
finding finished b2t.py runs, what each run's dataset is, loading its images, console output.
"""

import glob
import json
import os
import sys
import time

from function.common.output_paths import OUTPUTS_DIR

# Per base dataset. `typical[bias][c]` is the bias value typical for class c, i.e. the value its
# correctly classified images mostly have; errors of class c come from the other value.
BASES = {
    "waterbird": {
        "class_names": ["landbird", "waterbird"],
        "templates": "b2t_debias/waterbirds_templates.py",
        "value_names": {"place": ["land", "water"], "marker": ["marker 0", "marker 1"]},
        "typical": {"place": {0: 0, 1: 1}, "marker": {0: 0, 1: 1}},
    },
    "celeba": {
        "class_names": ["not blond", "blond"],
        "templates": "b2t_debias/celeba_templates.py",
        "value_names": {"place": ["female", "male"], "marker": ["marker 0", "marker 1"]},
        # blond is associated with female, so female is typical for blond and male for not blond
        "typical": {"place": {0: 1, 1: 0}, "marker": {0: 0, 1: 1}},
    },
}

# Same folders as b2t.py's marker_datasets (data/make_marker_dataset.py); marker value m is typical for class m.
MARKER_DATASETS = {
    "waterbirds_frame": ("data/waterbirds_frame/", "waterbird"),
    "waterbirds_object": ("data/waterbirds_object/", "waterbird"),
    "celeba25_object": ("data/celeba25_object/", "celeba"),
    "celeba50_object": ("data/celeba50_object/", "celeba"),
}


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------
def print_step(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60, flush=True)


def log(message, indent=1):
    print("  " * indent + message, flush=True)


def elapsed(since):
    seconds = int(time.perf_counter() - since)
    return f"{seconds // 60}m {seconds % 60}s" if seconds >= 60 else f"{time.perf_counter() - since:.1f}s"


def print_total_time(name, start_time):
    total = int(time.perf_counter() - start_time)
    print(f"\n{name} finished in {total // 3600}h {total % 3600 // 60}m {total % 60}s")


def print_config(rows):
    """Every setting, defaults included, as in b2t.py. rows: {name: value}."""
    print("-" * 20 + " CONFIG " + "-" * 20)
    for name, value in rows.items():
        if isinstance(value, list):
            value = " ".join(map(str, value))
        print(f"{name:<26} {value}")
    print("-" * 48, flush=True)


def confirm_config(args):
    """Asks whether to run with the printed config. Only in an interactive terminal:
    without one (piped stdin, scripts) input() would block or fail, so it runs on."""
    if args.yes or not sys.stdin.isatty():
        return
    answer = input("Run with this config? [Y/n] ").strip().lower()
    if answer not in ("", "y", "yes"):
        print("Aborted.")
        sys.exit(0)


def run_label(config):
    """Short name of a b2t.py run: dataset | captioner | extractor | score | images."""
    score = config["score"] + (f" ({config.get('vqa_model')})" if config["score"] == "vqa" else "")
    images = config.get("number_val_images") or "all"
    return (f"{config['dataset']} | {config['captioning_model']} | {config['keyword_extraction_model']} | "
            f"{score} | val images: {images}")


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------
def find_runs(all_versions=False, outputs_dir=OUTPUTS_DIR):
    """Run directories under outputs_dir with a finished result (a config.json and its score files).

    Every b2t.py run of a configuration gets a new timestamped directory, so a configuration run
    twice has two. By default only the newest one of each configuration is returned (the
    timestamps sort by time); all_versions returns every one. Returns (runs, skipped older runs)."""
    runs = []
    for config in sorted(glob.glob(os.path.join(outputs_dir, "**", "config.json"), recursive=True)):
        run_dir = os.path.dirname(config)
        if glob.glob(os.path.join(run_dir, "diff_*.csv")) or os.path.exists(os.path.join(run_dir, "vqa_scores.csv")):
            runs.append(run_dir)
    if all_versions:
        return runs, []
    newest = {}
    for run_dir in runs:  # sorted, so a later directory of the same configuration is newer
        newest[os.path.dirname(run_dir)] = run_dir
    kept = set(newest.values())
    return [r for r in runs if r in kept], [r for r in runs if r not in kept]


def load_run_configs(args, bias):
    """Prints the run list and returns {run_dir: config} of the runs to evaluate (exits if none)."""
    older = []
    if args.all:
        runs, older = find_runs(args.all_versions)
    else:
        runs = [r.rstrip("/\\") for r in args.runs]
    if bias == "marker":
        runs = [r for r in runs if any(f"dataset={d}" in r.replace("\\", "/") for d in MARKER_DATASETS)]
    configs = {}
    source = ("every finished run under outputs/" if args.all_versions else
              "newest finished run of each configuration under outputs/") if args.all else "given on the command line"
    print(f"Runs to evaluate ({source}):")
    for i, run_dir in enumerate(runs, 1):
        config_path = os.path.join(run_dir, "config.json")
        if not os.path.exists(config_path):
            log(f"[{i}/{len(runs)}] no config.json, skipped: {run_dir}")
            continue
        with open(config_path) as f:
            configs[run_dir] = json.load(f)
        log(f"[{i}/{len(runs)}] {run_label(configs[run_dir])}")
    if bias == "marker":
        older = [r for r in older if any(f"dataset={d}" in r.replace("\\", "/") for d in MARKER_DATASETS)]
    if older:
        print("Older runs of the same configurations, skipped (--all_versions evaluates them too):")
        for run_dir in older:
            log(f"  {run_dir}")
    if not configs:
        print("\nNo runs to evaluate.")
        raise SystemExit(1)
    print("-" * 48, flush=True)
    return configs


def dataset_info(config):
    """(cache name, base dataset, image folder or None) for the dataset of a run."""
    dataset = config["dataset"]
    if dataset == "waterbird":
        return "waterbird", "waterbird", None
    if dataset == "celeba":
        if config.get("celeba_variant", "align") != "align":
            raise ValueError("only the aligned CelebA images (celeba_variant=align) are supported")
        return "celeba_align", "celeba", None
    if dataset in MARKER_DATASETS:
        folder, base = MARKER_DATASETS[dataset]
        return dataset, base, folder
    raise ValueError(f"unsupported dataset '{dataset}'")


def load_split(dataset, folder, split, transform):
    """The torch Dataset of one split (imports the data classes only when needed)."""
    if dataset == "waterbird":
        from data.waterbirds import Waterbirds
        return Waterbirds(data_dir="data/cub/data/waterbird_complete95_forest2water2", split=split, transform=transform)
    if dataset == "celeba_align":
        from data.celeba import CelebA
        return CelebA(data_dir="data/celeba", split=split, transform=transform, variant="img_align_celeba")
    from data.marker import MarkerDataset
    return MarkerDataset(data_dir=folder, split=split, transform=transform)


def save_cache(cache, path):
    """torch.save through a temporary file, so an interrupted save never leaves a broken cache."""
    import torch
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = path + ".tmp"
    torch.save(cache, tmp_path)
    os.replace(tmp_path, path)


def split_labels(split):
    """Labels of a loaded split, the part of an embedding cache besides the features."""
    labels = {
        "y": split.targets.clone(),
        "place": split.targets_spurious.clone(),
        "filenames": [str(f) for f in split.filename_array],
    }
    if hasattr(split, "targets_marker"):
        labels["marker"] = split.targets_marker.clone()
    return labels
