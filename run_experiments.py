"""Runs the stage 1 experiments listed in experiments.py, one b2t.py call per run.

Each run is started as a separate b2t.py process, so its full output is shown live.
A run that already has a finished result in outputs/ is skipped, so the same command can be
repeated after a failure or after adding runs. --force runs everything again and makes b2t.py
compute every step again (b2t.py --force_since <start of this series>): a cache written before
the series is overwritten, one written by an earlier run of the series (a shared caption) is reused.

Run status:
    done      finished result in outputs/
    pending   will be run
    api       calls the OpenAI API; runs only with --allow-api
    todo      uses an option b2t.py does not implement yet (experiments.NOT_IMPLEMENTED)
    no-model  classifier checkpoint missing in model/

Examples:
    uv run python run_experiments.py --list
    uv run python run_experiments.py --group captioning --dataset waterbird --dry-run
    uv run python run_experiments.py --group baseline dro_control
    uv run python run_experiments.py --group captioning --allow-api
    uv run python run_experiments.py --group cost_test --allow-api -y
"""

import argparse
import glob
import os
import subprocess
import sys
import time

from experiments import DEFAULT_GROUPS, GROUPS
from function.common.output_paths import step_dirs

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(REPO_DIR, "model")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-g", "--group", nargs="+", choices=list(GROUPS), default=DEFAULT_GROUPS,
                        help="Groups to run (default: all except test groups such as cost_test).")
    parser.add_argument("-d", "--dataset", nargs="+", help="Only these datasets, e.g. waterbird celeba.")
    parser.add_argument("-m", "--match", help="Only runs whose name contains this text, e.g. florence2.")
    parser.add_argument("-l", "--list", action="store_true", help="Print the runs and their status, run nothing.")
    parser.add_argument("--dry-run", action="store_true", help="Print the b2t.py commands, run nothing.")
    parser.add_argument("--allow-api", action="store_true", help="Also run configurations that call the OpenAI API.")
    parser.add_argument("--force", action="store_true",
                        help="Run again even if a finished result exists, and compute steps 2-4 again instead of "
                             "loading their caches (each shared caption once per series). GPT steps cost money again.")
    parser.add_argument("--keep-going", action="store_true", help="Continue with the next run after a failure.")
    parser.add_argument("-y", "--yes", action="store_true", help="Skip the confirmation prompt.")
    return parser.parse_args(argv)


def select_runs(args):
    """Unique runs from the chosen groups, in group order; run -> names of the groups listing it."""
    runs = {}
    for group in args.group:
        for run in GROUPS[group]:
            if args.dataset and run.dataset not in args.dataset:
                continue
            if args.match and args.match not in run.name:
                continue
            runs.setdefault(run, []).append(group)
    return runs


def is_done(run):
    """Whether the outputs directory holds a finished result of the run (config.json alone is written before scoring)."""
    score_dir = step_dirs(run.dataset, run.model, run.captioner, run.keywords, run.score,
                          run.vqa_model, run.n_images, outputs_dir=run.outputs_dir)["score"]
    for run_dir in glob.glob(os.path.join(REPO_DIR, score_dir, "*", "")):
        if os.path.exists(os.path.join(run_dir, "vqa_scores.csv")):
            return True
        if len(glob.glob(os.path.join(run_dir, "diff_*.csv"))) >= 2:
            return True
    return False


def status(run, args):
    if not run.implemented:
        return "todo"
    if not os.path.exists(os.path.join(MODEL_DIR, run.model)):
        return "no-model"
    if not args.force and is_done(run):
        return "done"
    if run.uses_api and not args.allow_api:
        return "api"
    return "pending"


def command(run, force_since=None):
    force = [] if force_since is None else ["--force_since", f"{force_since:.3f}"]
    return [sys.executable, "b2t.py", *run.b2t_args(), *force, "--yes"]


def print_table(runs, statuses):
    width = max(len(run.name) for run in runs)
    for run, groups in runs.items():
        print(f"  {statuses[run]:<9} {run.name:<{width}}  [{', '.join(groups)}]")
    counts = {}
    for s in statuses.values():
        counts[s] = counts.get(s, 0) + 1
    print("\n  " + ", ".join(f"{s}: {n}" for s, n in sorted(counts.items())))


def confirm(n_runs):
    if not sys.stdin.isatty():
        return True
    answer = input(f"\nStart {n_runs} run(s)? [y/N] ").strip().lower()
    return answer in ("y", "yes")


def main():
    args = parse_args()
    runs = select_runs(args)
    if not runs:
        print("No runs match the filters.")
        return 0

    statuses = {run: status(run, args) for run in runs}
    print_table(runs, statuses)
    to_run = [run for run in runs if statuses[run] == "pending"]

    if args.list:
        return 0
    force_since = time.time() if args.force else None
    if args.dry_run:
        print()
        for run in to_run:
            print(" ".join(command(run, force_since)[1:]))
        return 0
    if not to_run:
        print("\nNothing to run.")
        return 0
    if not args.yes and not confirm(len(to_run)):
        print("Aborted.")
        return 0

    start = time.perf_counter()
    failed = []
    for i, run in enumerate(to_run, 1):
        print("\n" + "#" * 70)
        print(f"# [{i}/{len(to_run)}] {run.name}")
        print("#" * 70, flush=True)
        result = subprocess.run(command(run, force_since), cwd=REPO_DIR)
        if result.returncode != 0:
            failed.append(run)
            print(f"\nFAILED (exit code {result.returncode}): {run.name}", flush=True)
            if not args.keep_going:
                break

    elapsed = int(time.perf_counter() - start)
    finished = i - len(failed)
    print("\n" + "=" * 70)
    print(f"Finished {finished}, failed {len(failed)}, not started {len(to_run) - i} "
          f"in {elapsed // 3600}h {elapsed % 3600 // 60}m {elapsed % 60}s")
    for run in failed:
        print(f"  FAILED  {run.name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
