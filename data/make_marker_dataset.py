"""
Generate a two-bias dataset by adding a synthetic marker to Waterbirds or a CelebA subset
(plan.md, section 1.5.6).

Every image gets one of two marker values; value m is "typical" for class m. In train the marker
agrees with the class in `--corr` of each (y, place) cell, so it is independent of the first bias.
In val/test the marker is 50/50 inside every (y, place) cell.

Markers:
- frame:  coloured ring inside the area the classifier sees (0 = red, 1 = yellow)
- object: Twemoji icon pasted in a random corner of that area (0 = apple, 1 = star)

CelebA: symmetric subset, ~25% of CelebA (51 258 of 202 599 images), hence the "celeba25" folder name.
--celeba-nb-mult 2.9 adds not-blond train images (same gender ratio, same val/test): ~48%, "celeba50".

The output folder mirrors the Waterbirds layout: images + metadata.csv with columns
img_filename, y, split, place, marker, corner, src_filename (+ young for CelebA).

Usage:
    python data/make_marker_dataset.py --dataset waterbirds --marker frame  --out data/waterbirds_frame
    python data/make_marker_dataset.py --dataset waterbirds --marker object --out data/waterbirds_object
    python data/make_marker_dataset.py --dataset celeba     --marker object --out data/celeba25_object
    python data/make_marker_dataset.py --dataset celeba     --marker object --out data/celeba50_object --celeba-nb-mult 2.9
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SRC = {
    'waterbirds': os.path.join(HERE, 'cub', 'data', 'waterbird_complete95_forest2water2'),
    'celeba': os.path.join(HERE, 'celeba'),
}
ICONS = {0: os.path.join(HERE, 'markers', 'apple.png'), 1: os.path.join(HERE, 'markers', 'star.png')}
FRAME_COLORS = {0: (220, 30, 30), 1: (250, 210, 0)}
SPLIT_NAMES = {0: 'train', 1: 'val', 2: 'test'}
NAMES = {
    'waterbirds': {'y': ['landbird', 'waterbird'], 'place': ['land', 'water']},
    'celeba': {'y': ['not blond', 'blond'], 'place': ['female', 'male']},
    'frame': ['red', 'yellow'],
    'object': ['apple', 'star'],
}
# Corners the object may go to; CelebA keeps the top corners free for hair.
CORNERS = {'waterbirds': ['tl', 'tr', 'bl', 'br'], 'celeba': ['bl', 'br']}
CELEBA_CROP = 178  # get_transform_celeba(): CenterCrop(178)


# ---------------------------------------------------------------- metadata

def load_waterbirds_meta(src):
    df = pd.read_csv(os.path.join(src, 'metadata.csv'))
    df = df[['img_filename', 'y', 'split', 'place']].copy()
    df['src_filename'] = df['img_filename']
    return df.sort_values('img_filename').reset_index(drop=True)


def _sample(df, mask, n, rng):
    idx = df.index[mask].to_numpy()
    if n > len(idx):
        raise ValueError(f'Asked for {n} images, only {len(idx)} available')
    return rng.choice(idx, size=n, replace=False)


def load_celeba_subset_meta(src, nb_per_gender, rng, nb_mult=1.0, extra_rng=None):
    """Symmetric subset: gender is ~94/6 in both classes in train, 50/50 in val/test.

    Train keeps every blond image, so the blond class cannot grow. nb_mult > 1 takes nb_mult times
    more not-blond train images with the same gender ratio (celeba50: nb_mult 2.9, at most ~2.92,
    where the not-blond men run out). The extra images come from extra_rng, so `rng` draws exactly
    what it draws for nb_mult = 1: the celeba25 train images are a subset and val/test are the same images."""
    if nb_mult < 1:
        raise ValueError('--celeba-nb-mult must be >= 1')
    attr = pd.read_csv(os.path.join(src, 'list_attr_celeba.csv'))
    part = pd.read_csv(os.path.join(src, 'list_eval_partition.csv'))
    df = attr[['image_id', 'Blond_Hair', 'Male', 'Young']].merge(part, on='image_id')
    df = df.sort_values('image_id').reset_index(drop=True)
    df = pd.DataFrame({
        'img_filename': 'img/' + df['image_id'],
        'y': (df['Blond_Hair'] == 1).astype(int),
        'split': df['partition'].astype(int),
        'place': (df['Male'] == 1).astype(int),
        'young': (df['Young'] == 1).astype(int),
        'src_filename': df['image_id'],
    })

    keep = []
    for split in (0, 1, 2):
        s = df['split'] == split
        blond_f = s & (df['y'] == 1) & (df['place'] == 0)
        blond_m = s & (df['y'] == 1) & (df['place'] == 1)
        dark_f = s & (df['y'] == 0) & (df['place'] == 0)
        dark_m = s & (df['y'] == 0) & (df['place'] == 1)
        n_bf, n_bm = int(blond_f.sum()), int(blond_m.sum())
        if split == 0:
            # Mirror the blond class: as many dark-haired women as blond men and vice versa.
            base_f, base_m = _sample(df, dark_f, n_bm, rng), _sample(df, dark_m, n_bf, rng)
            keep += [df.index[blond_f], df.index[blond_m], base_f, base_m]
            if nb_mult > 1:
                for mask, base, n_mirror in ((dark_f, base_f, n_bm), (dark_m, base_m, n_bf)):
                    rest = mask & ~df.index.isin(base)
                    n_extra = int(round(nb_mult * n_mirror)) - len(base)
                    if n_extra > int(rest.sum()):
                        raise ValueError(f'--celeba-nb-mult {nb_mult}: needs {n_extra} more not-blond train '
                                         f'images of one gender, only {int(rest.sum())} left')
                    keep.append(_sample(df, rest, n_extra, extra_rng))
        else:
            keep += [df.index[blond_m], _sample(df, blond_f, n_bm, rng),
                     _sample(df, dark_f, nb_per_gender, rng), _sample(df, dark_m, nb_per_gender, rng)]
    keep = np.sort(np.concatenate([np.asarray(k) for k in keep]))
    return df.loc[keep].reset_index(drop=True)


def assign_markers(df, corr, rng):
    """Exact, stratified marker assignment in every (split, y, place) cell."""
    marker = np.full(len(df), -1, dtype=int)
    for (split, y, _), idx in df.groupby(['split', 'y', 'place']).groups.items():
        idx = rng.permutation(np.asarray(idx))
        if split == 0:
            k = int(np.floor(corr * len(idx) + 0.5))
            marker[idx[:k]] = y
            marker[idx[k:]] = 1 - y
        else:
            k = len(idx) // 2
            marker[idx[:k]] = 0
            marker[idx[k:]] = 1
    df['marker'] = marker
    return df


# ---------------------------------------------------------------- drawing

def visible_square(w, h, dataset):
    """(left, top, side) of the region that survives the classifier transform, in original pixels."""
    if dataset == 'waterbirds':
        # get_transform_cub(): Resize(256) on the shorter side, then CenterCrop(224).
        side = int(min(w, h) * 224 / 256)
    else:
        side = min(CELEBA_CROP, w, h)
    return int(round((w - side) / 2)), int(round((h - side) / 2)), side


def draw_frame(img, square, color, width_frac):
    left, top, side = square
    width = max(1, round(width_frac * side))
    ImageDraw.Draw(img).rectangle([left, top, left + side - 1, top + side - 1], outline=color, width=width)


def paste_icon(img, square, icon, corner, size_frac, margin_frac=0.03):
    left, top, side = square
    size = max(8, round(size_frac * side))
    margin = round(margin_frac * side)
    icon = icon.resize((size, size), Image.LANCZOS)
    x = left + margin if corner[1] == 'l' else left + side - margin - size
    y = top + margin if corner[0] == 't' else top + side - margin - size
    img.paste(icon, (x, y), icon)


def render(row, args, icons):
    img = Image.open(os.path.join(args.src, src_path(row, args.dataset))).convert('RGB')
    square = visible_square(*img.size, args.dataset)
    if args.marker == 'frame':
        draw_frame(img, square, FRAME_COLORS[row.marker], args.frame_width)
    else:
        paste_icon(img, square, icons[row.marker], row.corner, args.size)
    dst = os.path.join(args.out, row.img_filename)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    img.save(dst, quality=95)


def src_path(row, dataset):
    if dataset == 'celeba':
        return os.path.join('img_align_celeba', 'data', row.src_filename)
    return row.src_filename


# ---------------------------------------------------------------- reporting

def group_label(dataset, marker, y, place, m):
    n = NAMES[dataset]
    return f"{n['y'][y]} / {n['place'][place]} / {NAMES[marker][m]}"


def group_counts(df, dataset, marker):
    counts = {}
    for split in (0, 1, 2):
        s = df[df['split'] == split]
        counts[SPLIT_NAMES[split]] = {
            group_label(dataset, marker, y, p, m): int(((s.y == y) & (s.place == p) & (s.marker == m)).sum())
            for y in (0, 1) for p in (0, 1) for m in (0, 1)
        }
    return counts


def print_group_counts(counts):
    labels = list(counts['train'].keys())
    width = max(len(l) for l in labels) + 2
    print(f"{'group (y / place / marker)':<{width}}{'train':>8}{'val':>8}{'test':>8}")
    for label in labels:
        print(f"{label:<{width}}" + ''.join(f"{counts[s][label]:>8}" for s in ('train', 'val', 'test')))
    print(f"{'total':<{width}}" + ''.join(f"{sum(counts[s].values()):>8}" for s in ('train', 'val', 'test')))


def make_preview(df, args, n_per_group, thumb=160, label_w=260):
    """Grid of 8 groups x n images from train, cropped to what the classifier sees."""
    train = df[df['split'] == 0]
    grid = Image.new('RGB', (label_w + n_per_group * thumb, 8 * thumb), 'white')
    draw = ImageDraw.Draw(grid)
    rng = np.random.default_rng(args.seed)
    for g, (y, p, m) in enumerate([(y, p, m) for y in (0, 1) for p in (0, 1) for m in (0, 1)]):
        rows = train[(train.y == y) & (train.place == p) & (train.marker == m)]
        draw.text((8, g * thumb + thumb // 2 - 6), f'{group_label(args.dataset, args.marker, y, p, m)} ({len(rows)})',
                  fill='black')
        pick = rng.choice(len(rows), size=min(n_per_group, len(rows)), replace=False)
        for j, i in enumerate(pick):
            img = Image.open(os.path.join(args.out, rows.iloc[i].img_filename)).convert('RGB')
            left, top, side = visible_square(*img.size, args.dataset)
            img = img.crop((left, top, left + side, top + side)).resize((thumb, thumb))
            grid.paste(img, (label_w + j * thumb, g * thumb))
    grid.save(os.path.join(args.out, 'preview.jpg'), quality=90)


# ---------------------------------------------------------------- main

def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True, choices=['waterbirds', 'celeba'])
    p.add_argument('--marker', required=True, choices=['frame', 'object'])
    p.add_argument('--out', required=True, help='output folder (images + metadata.csv)')
    p.add_argument('--src', default=None, help='source dataset folder (default: data/cub/... or data/celeba)')
    p.add_argument('--corr', type=float, default=0.9, help='train: share of each (y, place) cell with marker == y')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--size', type=float, default=0.18, help='object side as a fraction of the visible square')
    p.add_argument('--frame-width', type=float, default=0.05, help='frame width as a fraction of the visible square')
    p.add_argument('--celeba-nb-per-gender', type=int, default=500,
                   help='CelebA val/test: not-blond images per gender')
    p.add_argument('--celeba-nb-mult', type=float, default=1.0,
                   help='CelebA train: not-blond images = this x the mirrored blond counts, same gender ratio '
                        '(1 = celeba25, 2.9 = celeba50, max ~2.92)')
    p.add_argument('--preview', type=int, default=6, help='images per group in preview.jpg (0 = skip)')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    args.src = args.src or DEFAULT_SRC[args.dataset]
    return args


def main():
    args = parse_args()
    meta_path = os.path.join(args.out, 'metadata.csv')
    if os.path.exists(meta_path) and not args.overwrite:
        raise SystemExit(f'{meta_path} already exists; pass --overwrite to regenerate')

    rng = np.random.default_rng(args.seed)
    if args.dataset == 'waterbirds':
        df = load_waterbirds_meta(args.src)
    else:
        df = load_celeba_subset_meta(args.src, args.celeba_nb_per_gender, rng, args.celeba_nb_mult,
                                     extra_rng=np.random.default_rng([args.seed, 1]))
    df = assign_markers(df, args.corr, rng)
    df['corner'] = rng.choice(CORNERS[args.dataset], size=len(df)) if args.marker == 'object' else ''

    icons = {m: Image.open(path).convert('RGBA') for m, path in ICONS.items()}
    os.makedirs(args.out, exist_ok=True)
    rows = list(df.itertuples(index=False))
    with ThreadPoolExecutor(args.workers) as ex:
        list(tqdm(ex.map(lambda r: render(r, args, icons), rows), total=len(rows), desc='render'))

    cols = ['img_filename', 'y', 'split', 'place', 'marker', 'corner', 'src_filename']
    if 'young' in df:
        cols.append('young')
    df[cols].to_csv(meta_path, index=False)

    counts = group_counts(df, args.dataset, args.marker)
    with open(os.path.join(args.out, 'config.json'), 'w', encoding='utf-8') as f:
        json.dump({'args': vars(args), 'counts': counts}, f, indent=2, ensure_ascii=False)
    if args.preview > 0:
        make_preview(df, args, args.preview)

    print(f'\nSaved {len(df)} images to {args.out}')
    print_group_counts(counts)


if __name__ == '__main__':
    main()
