"""
Per-group accuracy and per-bias gaps of any whole-model checkpoint in model/ on a marker dataset
(plan.md, section 1.5.6). Uses the same metrics as model/train_erm.py and loads the model the way b2t.py does.

Bootstrap confidence intervals (--bootstrap N, default 1000; 0 turns them off): the split is resampled
with replacement N times inside every group, so each resample keeps the group sizes (stratified bootstrap;
no group goes empty), and every metric is recomputed with group_report. The CI is the percentile interval.

Run from the repo root:
    uv run python model/eval_groups.py --model best_model_waterbirds_object_erm.pth --split test
"""
import argparse
import os

import numpy as np
import torch

from train_erm import (DATASETS, MODEL_DIR, NUM_GROUPS, evaluate, format_report, group_names, group_report,
                       load_model, make_dataset, make_loader)

SCALARS = [('avg', 'average'), ('worst', 'worst-group'), ('gap_place', 'gap place'),
           ('gap_marker', 'gap marker'), ('gap_both', 'gap both')]


def bootstrap_reports(correct, groups, place_typical, n_boot, seed):
    """group_report on n_boot stratified resamples of (correct, groups)."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in range(NUM_GROUPS)]
    members = [m for m in members if len(m)]
    reports = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(m, size=len(m), replace=True) for m in members])
        reports.append(group_report(correct[idx], groups[idx], place_typical))
    return reports


def format_ci(report, boots, names, level):
    """Point estimate with the percentile CI of every group accuracy and scalar metric."""
    lo_q, hi_q = (100 - level) / 2, 100 - (100 - level) / 2

    def ci(values):
        lo, hi = np.nanpercentile(values, [lo_q, hi_q])
        return lo, hi

    width = max(max(len(n) for n in names), max(len(label) for _, label in SCALARS))
    lines = [f'  {level:g}% bootstrap CI ({len(boots)} stratified resamples):']
    for g, name in enumerate(names):
        lo, hi = ci([b['groups'][g] for b in boots])
        lines.append(f'  {name:<{width}}  {report["groups"][g]:7.2f}  [{lo:6.2f}, {hi:6.2f}]')
    for key, label in SCALARS:
        lo, hi = ci([b[key] for b in boots])
        sign = '+' if key.startswith('gap') else ''
        lines.append(f'  {label:<{width}}  {report[key]:{sign}7.2f}  [{lo:{sign}6.2f}, {hi:{sign}6.2f}]')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description='Per-group accuracy and bias gaps of a checkpoint on a marker dataset.')
    p.add_argument('--model', required=True, help='file name in model/')
    p.add_argument('--dataset', default='waterbirds_object', choices=list(DATASETS))
    p.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--amp', action='store_true', help='bfloat16 autocast + channels_last')
    p.add_argument('--bootstrap', type=int, default=1000, help='bootstrap resamples for the CIs (0 = off)')
    p.add_argument('--ci', type=float, default=95, help='confidence level of the bootstrap CIs, in %%')
    p.add_argument('--seed', type=int, default=0, help='seed of the bootstrap resampling')
    args = p.parse_args()
    if args.bootstrap < 0:
        p.error('--bootstrap must be >= 0')
    if not 0 < args.ci < 100:
        p.error('--ci must be in (0, 100)')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.amp and device.type != 'cuda':
        p.error('--amp needs CUDA')
    model = load_model(os.path.join(MODEL_DIR, args.model), device)
    if args.amp:
        model = model.to(memory_format=torch.channels_last)

    dataset = make_dataset(args.dataset, args.split)
    loader = make_loader(dataset, args.batch_size, args.num_workers, shuffle=False)
    place_typical = DATASETS[args.dataset]['place_typical']
    correct, groups = evaluate(model, loader, device, args.amp, f'eval {args.split}')
    report = group_report(correct, groups, place_typical)
    counts = np.bincount(dataset.group_array, minlength=NUM_GROUPS).tolist()
    names = group_names(args.dataset)
    print(f'{args.model} on {args.dataset} / {args.split} ({len(dataset)} images):')
    print(format_report(report, names, counts))
    if args.bootstrap:
        boots = bootstrap_reports(correct, groups, place_typical, args.bootstrap, args.seed)
        print(format_ci(report, boots, names, args.ci))


if __name__ == '__main__':
    main()
