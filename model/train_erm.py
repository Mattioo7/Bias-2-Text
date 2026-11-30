"""
ERM ResNet-50 for the two-bias marker datasets (plan.md, section 1.5.6): waterbirds_object,
waterbirds_frame, celeba25_object, celeba50_object.

Follows the ERM used in the B2T paper (Appendix A.1.1), i.e. the ERM models from the GroupDRO
repository (Sagawa et al.): ImageNet-pretrained ResNet-50, SGD (momentum 0.9), weight decay 1e-4,
batch 128, no data augmentation, plain shuffling (no group reweighting), and model selection by
AVERAGE validation accuracy, so the bias labels never influence which model is kept.
Waterbirds: lr 1e-3, 300 epochs. CelebA: lr 1e-4, 50 epochs. These are the per-dataset defaults.

Data and transform are the ones b2t.py uses (data/marker.py, get_transform_cub / get_transform_celeba),
so training and B2T see the same crop. The best model is saved whole, as torchvision's ResNet, to
model/<--out>; b2t.py loads it with torch.load(model/<name>, weights_only=False), like the existing
checkpoints.

Run from the repo root:
    uv run python model/train_erm.py --dataset waterbirds_object --amp
"""
import argparse
import copy
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader
from tqdm import tqdm

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(MODEL_DIR)
sys.path.insert(0, REPO_DIR)

from data.marker import MarkerDataset  # noqa: E402
from data.celeba import get_transform_celeba  # noqa: E402
from data.waterbirds import get_transform_cub  # noqa: E402

# Per dataset: names of the label, the first bias (`place`) and the marker values (index = value);
# place_typical[y] = the place value typical for class y (the marker value typical for class y is y);
# the transform b2t.py uses; the ERM hyperparameters of the base dataset (Sagawa et al.).
# Groups follow data/marker.py: g = 4·y + 2·place + marker.
WATERBIRDS = dict(classes=['landbird', 'waterbird'], places=['land', 'water'], place_typical=(0, 1),
                  transform=get_transform_cub, lr=1e-3, wd=1e-4, epochs=300, batch_size=128)
# place 1 = male; not blond is mostly male, blond mostly female
CELEBA = dict(classes=['not blond', 'blond'], places=['female', 'male'], place_typical=(1, 0),
              markers=['apple', 'star'], transform=get_transform_celeba, lr=1e-4, wd=1e-4, epochs=50, batch_size=128)
DATASETS = {
    'waterbirds_object': dict(WATERBIRDS, markers=['apple', 'star']),
    'waterbirds_frame': dict(WATERBIRDS, markers=['red', 'yellow']),
    'celeba25_object': CELEBA,
    'celeba50_object': CELEBA,
}
NUM_GROUPS = 8


def parse_args(argv=None):
    p = argparse.ArgumentParser(description='ERM ResNet-50 on a two-bias marker dataset.')
    p.add_argument('--dataset', default='waterbirds_object', choices=list(DATASETS),
                   help='also sets the default lr, wd, epochs and batch size (ERM of the base dataset)')
    p.add_argument('--epochs', type=int, default=None, help='default: 300 for Waterbirds, 50 for CelebA')
    p.add_argument('--lr', type=float, default=None, help='default: 1e-3 for Waterbirds, 1e-4 for CelebA')
    p.add_argument('--wd', '--weight_decay', dest='wd', type=float, default=None, help='default: 1e-4')
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--batch_size', type=int, default=None, help='default: 128')
    p.add_argument('--amp', action='store_true', help='bfloat16 autocast + channels_last (faster on Tensor Core GPUs)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--num_workers', type=int, default=4, help='DataLoader workers for training')
    p.add_argument('--eval_workers', type=int, default=2, help='DataLoader workers for each of val and test')
    p.add_argument('--patience', type=int, default=0,
                   help='stop after this many epochs without a new best val average accuracy (0 = off)')
    p.add_argument('--test_freq', type=int, default=10,
                   help='evaluate test every N epochs (0 = never); always evaluated at a new best val accuracy')
    p.add_argument('--out', default=None, help='file name in model/ (default: best_model_<dataset>_erm.pth)')
    args = p.parse_args(argv)
    for key in ('epochs', 'lr', 'wd', 'batch_size'):
        if getattr(args, key) is None:
            setattr(args, key, DATASETS[args.dataset][key])
    if args.out is None:
        args.out = f'best_model_{args.dataset}_erm.pth'
    return args


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def make_dataset(name, split):
    transform = DATASETS[name]['transform']()
    return MarkerDataset(data_dir=os.path.join(REPO_DIR, 'data', name), split=split, transform=transform)


def make_loader(dataset, batch_size, num_workers, shuffle, seed=0):
    """persistent_workers: on Windows each worker is a fresh interpreter, restarting them every epoch is slow."""
    kwargs = dict(batch_size=batch_size, num_workers=num_workers, shuffle=shuffle,
                  pin_memory=torch.cuda.is_available(), drop_last=False)
    if num_workers > 0:
        kwargs['persistent_workers'] = True
    if shuffle:
        kwargs['generator'] = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, **kwargs)


def group_names(dataset):
    d = DATASETS[dataset]
    classes, places, markers = d['classes'], d['places'], d['markers']
    return [f'{classes[g // 4]}/{places[(g // 2) % 2]}/{markers[g % 2]}' for g in range(NUM_GROUPS)]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def group_report(correct, groups, place_typical=(0, 1)):
    """correct: bool array, groups: int array (4·y + 2·place + marker); place_typical[y] is the place
    value typical for class y (DATASETS).

    Returns average accuracy, accuracy per group, worst-group accuracy and the Whac-A-Mole gaps
    (Li et al. 2023). A bias value is "aligned" when it is the one typical for the class
    (place == place_typical[y], marker == y). Each cell is the mean of its two groups (one per class), so the classes weigh the same:
      id     = both aligned
      place  = place conflicting, marker aligned   - id
      marker = place aligned, marker conflicting   - id
      both   = both conflicting                    - id
    Negative gap = the model is worse when that bias points to the other class. All values in %."""
    correct = np.asarray(correct, dtype=bool)
    groups = np.asarray(groups, dtype=int)
    accs = []
    for g in range(NUM_GROUPS):
        mask = groups == g
        accs.append(100.0 * correct[mask].mean() if mask.any() else float('nan'))

    def cell(place_aligned, marker_aligned):
        values = []
        for y in (0, 1):
            a = place_typical[y] if place_aligned else 1 - place_typical[y]
            m = y if marker_aligned else 1 - y
            values.append(accs[4 * y + 2 * a + m])
        return float(np.mean(values))

    id_acc = cell(True, True)
    return {
        'avg': 100.0 * correct.mean(),
        'worst': float(np.nanmin(accs)),
        'groups': accs,
        'id': id_acc,
        'gap_place': cell(False, True) - id_acc,
        'gap_marker': cell(True, False) - id_acc,
        'gap_both': cell(False, False) - id_acc,
    }


def format_report(report, names, counts=None):
    width = max(len(n) for n in names)
    lines = [f'  {"group":<{width}}  {"n":>5}  acc' if counts is not None else f'  {"group":<{width}}  acc']
    for g, name in enumerate(names):
        n = f'  {counts[g]:>5}' if counts is not None else ''
        lines.append(f'  {name:<{width}}{n}  {report["groups"][g]:6.2f}')
    lines.append(f'  average {report["avg"]:.2f} | worst-group {report["worst"]:.2f}')
    lines.append(f'  gaps (class-balanced, vs both aligned = {report["id"]:.2f}): '
                 f'place {report["gap_place"]:+.2f} | marker {report["gap_marker"]:+.2f} | '
                 f'both {report["gap_both"]:+.2f}')
    return '\n'.join(lines)


def short_report(report):
    return (f'avg {report["avg"]:.2f} wg {report["worst"]:.2f} '
            f'gap p/m/b {report["gap_place"]:+.1f}/{report["gap_marker"]:+.1f}/{report["gap_both"]:+.1f}')


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model():
    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def autocast(enabled):
    """bfloat16 has float32's exponent range, so no GradScaler is needed."""
    return torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=enabled)


@torch.no_grad()
def evaluate(model, loader, device, amp, desc='eval'):
    """Returns (correct, groups) as numpy arrays, in dataset order."""
    model.eval()
    memory_format = torch.channels_last if amp else torch.contiguous_format
    corrects, groups = [], []
    for images, (targets, targets_g, _, _), _, _ in tqdm(loader, desc=f'  {desc}', leave=False, dynamic_ncols=True):
        images = images.to(device, non_blocking=True, memory_format=memory_format)
        with autocast(amp):
            logits = model(images)
        preds = logits.float().argmax(1).cpu()
        corrects.append(preds.eq(targets))
        groups.append(targets_g)
    return torch.cat(corrects).numpy(), torch.cat(groups).numpy()


def export_model(model, path, probe):
    """Saves the whole model the way the existing checkpoints are stored (torchvision ResNet, float32,
    contiguous, CPU), then loads it back as b2t.py does and checks it gives the same logits."""
    export = copy.deepcopy(model).float().to(memory_format=torch.contiguous_format).cpu().eval()
    torch.save(export, path)
    loaded = torch.load(path, weights_only=False).eval()
    with torch.no_grad():
        expected, got = export(probe), loaded(probe)
    if not torch.allclose(expected, got, atol=1e-5):
        raise RuntimeError(f'{path}: reloaded model gives different logits')


def load_model(path, device):
    """Loads a whole-model checkpoint the same way b2t.py does."""
    return torch.load(path, weights_only=False).to(device).eval()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_epoch(model, loader, optimizer, device, amp, epoch):
    model.train()
    memory_format = torch.channels_last if amp else torch.contiguous_format
    total_loss, total_correct, total = 0.0, 0, 0
    pbar = tqdm(loader, desc=f'  train ep {epoch + 1}', leave=False, dynamic_ncols=True)
    for images, (targets, _, _, _), _, _ in pbar:
        images = images.to(device, non_blocking=True, memory_format=memory_format)
        targets = targets.to(device, non_blocking=True)
        with autocast(amp):
            logits = model(images)
        loss = F.cross_entropy(logits.float(), targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        n = targets.size(0)
        total_loss += loss.item() * n
        total_correct += logits.argmax(1).eq(targets).sum().item()
        total += n
        pbar.set_postfix(loss=f'{total_loss / total:.4f}', acc=f'{100.0 * total_correct / total:.2f}')
    return total_loss / total, 100.0 * total_correct / total


def log_scalars(writer, prefix, report, epoch):
    for key in ('avg', 'worst', 'gap_place', 'gap_marker', 'gap_both'):
        writer.add_scalar(f'{prefix}/{key}', report[key], epoch)
    for g, acc in enumerate(report['groups']):
        writer.add_scalar(f'{prefix}/group{g}', acc, epoch)


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit('CUDA is not available; training ResNet-50 on the CPU is not supported by this script.')
    device = torch.device('cuda')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    out_path = os.path.join(MODEL_DIR, args.out)
    metrics_path = os.path.splitext(out_path)[0] + '_metrics.json'
    log_dir = os.path.join(MODEL_DIR, 'runs', f'{os.path.splitext(args.out)[0]}_seed{args.seed}')

    print('Parameters:')
    for key, value in vars(args).items():
        print(f'  {key:<12} : {value}')
    print(f'  {"output":<12} : {out_path}')
    print(f'  {"tensorboard":<12} : {log_dir}', flush=True)

    run_start = time.time()
    print(f'[1/4] Loading {args.dataset}...', flush=True)
    names = group_names(args.dataset)
    train_set, val_set, test_set = (make_dataset(args.dataset, s) for s in ('train', 'val', 'test'))
    counts = {s: np.bincount(d.group_array, minlength=NUM_GROUPS).tolist()
              for s, d in (('train', train_set), ('val', val_set), ('test', test_set))}
    width = max(len(n) for n in names)
    print(f'      {"group":<{width}}  {"train":>6} {"val":>6} {"test":>6}')
    for g, name in enumerate(names):
        print(f'      {name:<{width}}  {counts["train"][g]:>6} {counts["val"][g]:>6} {counts["test"][g]:>6}')
    place_typical = DATASETS[args.dataset]['place_typical']
    print(f'      sampler: shuffle (ERM, no group reweighting); transform: '
          f'{DATASETS[args.dataset]["transform"].__name__} (as in b2t.py, no augmentation)', flush=True)

    train_loader = make_loader(train_set, args.batch_size, args.num_workers, shuffle=True, seed=args.seed)
    val_loader = make_loader(val_set, args.batch_size, args.eval_workers, shuffle=False)
    test_loader = make_loader(test_set, args.batch_size, args.eval_workers, shuffle=False)
    probe = torch.stack([val_set[i][0] for i in range(4)])

    print('[2/4] Building ImageNet-pretrained ResNet-50 (torchvision)...', flush=True)
    model = build_model().to(device)
    if args.amp:
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.wd)

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(log_dir)

    print(f'[3/4] Training for {args.epochs} epochs (model selection: best val average accuracy)...', flush=True)
    best = {'epoch': -1, 'val': None, 'test': None}
    epoch_bar = tqdm(range(args.epochs), desc='Epochs', dynamic_ncols=True)
    for epoch in epoch_bar:
        start = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device, args.amp, epoch)
        writer.add_scalar('train/loss', train_loss, epoch)
        writer.add_scalar('train/acc', train_acc, epoch)

        val = group_report(*evaluate(model, val_loader, device, args.amp, 'eval val'), place_typical)
        log_scalars(writer, 'val', val, epoch)

        new_best = best['val'] is None or val['avg'] > best['val']['avg']
        periodic = args.test_freq > 0 and (epoch + 1) % args.test_freq == 0
        test = None
        if new_best or periodic:
            test = group_report(*evaluate(model, test_loader, device, args.amp, 'eval test'), place_typical)
            log_scalars(writer, 'test', test, epoch)

        saved = ''
        if new_best:
            best = {'epoch': epoch, 'val': val, 'test': test}
            export_model(model, out_path, probe)
            saved = '  * saved'

        test_log = f' | test {short_report(test)}' if test is not None else ''
        tqdm.write(f'ep {epoch + 1:3d} | {time.time() - start:4.0f}s | loss {train_loss:.4f} acc {train_acc:.2f} '
                   f'| val {short_report(val)}{test_log}{saved}')
        epoch_bar.set_postfix(best_val_avg=f'{best["val"]["avg"]:.2f}@{best["epoch"] + 1}')

        if args.patience > 0 and epoch - best['epoch'] >= args.patience:
            tqdm.write(f'Early stopping at epoch {epoch + 1}: no new best val average accuracy '
                       f'for {args.patience} epochs (best at epoch {best["epoch"] + 1}).')
            break
    writer.close()
    total_seconds = time.time() - run_start
    total_time = time.strftime('%H:%M:%S', time.gmtime(total_seconds))
    epochs_run = epoch + 1

    print(f'[4/4] Summary: best epoch {best["epoch"] + 1} (by val average accuracy)')
    print(f'Validation:\n{format_report(best["val"], names, counts["val"])}')
    print(f'Test:\n{format_report(best["test"], names, counts["test"])}')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump({'args': vars(args), 'best_epoch': best['epoch'] + 1, 'epochs_run': epochs_run,
                   'total_seconds': round(total_seconds), 'group_names': names,
                   'counts': counts, 'val': best['val'], 'test': best['test']}, f, indent=2)
    print(f'Time:    {total_time} for {epochs_run} epochs (data loading, training and evaluation)')
    print(f'Model:   {out_path}')
    print(f'Metrics: {metrics_path}')
    print(f'B2T:     uv run python b2t.py -d {args.dataset} -m {args.out}')


if __name__ == '__main__':
    main()
