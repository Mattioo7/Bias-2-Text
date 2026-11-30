"""
Per-group accuracy and per-bias gaps of any whole-model checkpoint in model/ on a marker dataset
(plan.md, section 1.5.6). Uses the same metrics as model/train_erm.py and loads the model the way b2t.py does.

Run from the repo root:
    uv run python model/eval_groups.py --model best_model_waterbirds_object_erm.pth --split test
"""
import argparse
import os

import numpy as np
import torch

from train_erm import (DATASETS, MODEL_DIR, NUM_GROUPS, evaluate, format_report, group_names, group_report,
                       load_model, make_dataset, make_loader)


def main():
    p = argparse.ArgumentParser(description='Per-group accuracy and bias gaps of a checkpoint on a marker dataset.')
    p.add_argument('--model', required=True, help='file name in model/')
    p.add_argument('--dataset', default='waterbirds_object', choices=list(DATASETS))
    p.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--num_workers', type=int, default=2)
    p.add_argument('--amp', action='store_true', help='bfloat16 autocast + channels_last')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.amp and device.type != 'cuda':
        p.error('--amp needs CUDA')
    model = load_model(os.path.join(MODEL_DIR, args.model), device)
    if args.amp:
        model = model.to(memory_format=torch.channels_last)

    dataset = make_dataset(args.dataset, args.split)
    loader = make_loader(dataset, args.batch_size, args.num_workers, shuffle=False)
    report = group_report(*evaluate(model, loader, device, args.amp, f'eval {args.split}'),
                          DATASETS[args.dataset]['place_typical'])
    counts = np.bincount(dataset.group_array, minlength=NUM_GROUPS).tolist()
    print(f'{args.model} on {args.dataset} / {args.split} ({len(dataset)} images):')
    print(format_report(report, group_names(args.dataset), counts))


if __name__ == '__main__':
    main()
