"""Checks that a code change kept the results of b2t.py and shows how the time changed.

Compares predictions.csv, captions.csv, keywords.json and the score files byte by byte, and
timing.json step by step. Loads no models. Exit code 1 when any result differs.

BEFORE and AFTER are either run directories (the ones holding config.json) or --outputs_dir roots;
with roots, the newest run of every configuration found in both is compared.

Usage:
    uv run python compare_runs.py outputs_check_before2/ outputs_check_after/
    uv run python compare_runs.py <run_dir_before> <run_dir_after>
"""

import argparse
import csv
import glob
import json
import os
import sys

STEPS = ("classification", "captioning", "keywords", "scoring")


def find_runs(path):
    """{configuration: run directory}; the configuration is the path inside the root, without the timestamp."""
    if os.path.exists(os.path.join(path, "config.json")):
        return {"run": path}
    runs = {}
    for config in sorted(glob.glob(os.path.join(path, "**", "config.json"), recursive=True)):
        run_dir = os.path.dirname(config)
        runs[os.path.relpath(os.path.dirname(run_dir), path)] = run_dir  # sorted, so the newest one stays
    return runs


def read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def result_files(run_dir):
    """{name: path} of the results of every step, from the paths stored in config.json."""
    paths = read_json(os.path.join(run_dir, "config.json"))["paths"]
    files = {os.path.basename(paths[key]): paths[key] for key in ("predictions", "captions", "keywords")}
    for path in glob.glob(os.path.join(run_dir, "diff_*.csv")) + glob.glob(os.path.join(run_dir, "vqa_scores.csv")):
        files[os.path.basename(path)] = path
    return files


def describe_difference(before, after):
    """Number of differing lines and the first one; for diff_*.csv also the largest score change."""
    with open(before, encoding="utf-8", errors="replace") as f:
        a = f.read().splitlines()
    with open(after, encoding="utf-8", errors="replace") as f:
        b = f.read().splitlines()
    differing = [i for i in range(max(len(a), len(b))) if a[i:i + 1] != b[i:i + 1]]
    if not differing:
        return "same lines, only the line endings differ"
    i = differing[0]
    text = (f"{len(differing)} of {max(len(a), len(b))} lines differ, first is line {i + 1}:\n"
            f"        before: {''.join(a[i:i + 1])[:150]}\n        after:  {''.join(b[i:i + 1])[:150]}")
    if os.path.basename(before).startswith("diff_"):
        x, y = ({row["Keyword"]: float(row["Score"]) for row in csv.DictReader(lines)} for lines in (a, b))
        common = x.keys() & y.keys()
        if common:
            text += (f"\n        largest score change: {max(abs(x[k] - y[k]) for k in common):.4f} "
                     f"({len(common)} common keywords)")
    return text


def compare_results(before, after):
    """Prints one line per file. Returns whether all are identical."""
    a, b = result_files(before), result_files(after)
    same = True
    for name in sorted(a.keys() | b.keys()):
        missing = [side for side, files in (("before", a), ("after", b))
                   if name not in files or not os.path.exists(files[name])]
        if missing:
            print(f"  MISSING    {name} ({', '.join(missing)})")
            same = False
        elif os.path.abspath(a[name]) == os.path.abspath(b[name]):
            print(f"  shared     {name} (both runs use the same cached file, nothing to compare)")
        else:
            with open(a[name], "rb") as f, open(b[name], "rb") as g:
                identical = f.read() == g.read()
            print(f"  {'identical' if identical else 'DIFFERENT'}  {name}")
            if not identical:
                print(f"      {describe_difference(a[name], b[name])}")
                same = False
    return same


def compare_timing(before, after):
    a, b = (read_json(os.path.join(run, "timing.json")) for run in (before, after))
    if a is None or b is None:
        print("  no timing.json in: " + ", ".join(r for r, t in ((before, a), (after, b)) if t is None))
        return

    def row(name, x, y):
        cells = [f"{v:.1f} s" if v is not None else "-" for v in (x, y)]
        faster = f"{x / y:.1f}x" if x is not None and y else "-"
        print(f"  {name:<22} {cells[0]:>10} {cells[1]:>10} {faster:>9}")

    print(f"  {'':<22} {'before':>10} {'after':>10} {'speedup':>9}")
    for step in STEPS:
        row(step, *(t["steps"].get(step, {}).get("seconds") for t in (a, b)))
    row("method total", a["method_seconds"], b["method_seconds"])
    row("startup", a["startup_seconds"], b["startup_seconds"])
    row("model loading", a.get("model_loading_seconds"), b.get("model_loading_seconds"))
    row("whole run", a["run_seconds"], b["run_seconds"])
    if ("model_loading_seconds" in a) != ("model_loading_seconds" in b):
        print("  One run is older than the separate 'model loading' time: there the steps and the startup include\n"
              "  loading the models, so part of the step speedup is time moved. 'whole run' is the fair comparison.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("before")
    parser.add_argument("after")
    args = parser.parse_args()

    before, after = find_runs(args.before), find_runs(args.after)
    common = sorted(before.keys() & after.keys())
    for name in sorted(before.keys() ^ after.keys()):
        print(f"Only in {'before' if name in before else 'after'}, skipped: {name}")
    if not common:
        sys.exit("ERROR: no configuration found in both. Give two run directories or two --outputs_dir roots.")

    same = True
    for name in common:
        print(f"\nbefore: {before[name]}\nafter:  {after[name]}\n\nResults:")
        same &= compare_results(before[name], after[name])
        print("\nTime:")
        compare_timing(before[name], after[name])
    print("\nRESULTS IDENTICAL" if same else "\nRESULTS DIFFER")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
