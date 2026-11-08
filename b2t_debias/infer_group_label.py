import argparse
import os
import warnings

import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

import clip

from sklearn.metrics import classification_report
from tqdm import tqdm

from data.celeba import CelebA
from data.waterbirds import Waterbirds

import celeba_templates
import waterbirds_templates

# Default --data-dir per dataset, matching the repo layout: data/cub/data/waterbird_complete95_forest2water2/
# and data/celeba/. Resolved from this file, so it does not depend on the working directory.
REPO_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')
DEFAULT_DATA_DIRS = {
    'waterbirds': os.path.join(REPO_DATA_DIR, 'cub', 'data'),
    'celeba': REPO_DATA_DIR,
}


def main(args):
    print(f'[1/5] Loading CLIP RN50 on cuda...', flush=True)
    with warnings.catch_warnings():
        # clip.load always opens the checkpoint with torch.jit.load, even with jit=False
        warnings.filterwarnings('ignore', message='.*torch.jit.load.*', category=FutureWarning)
        model, preprocess = clip.load('RN50', 'cuda', jit=False)  # RN50, RN101, RN50x4, ViT-B/32

    crop = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224)])
    transform = transforms.Compose([crop, preprocess])

    print(f'[2/5] Loading {args.dataset} train split from {args.data_dir}...', flush=True)
    if args.dataset == 'waterbirds':
        data_dir = os.path.join(args.data_dir, 'waterbird_complete95_forest2water2')
        train_dataset = Waterbirds(data_dir=data_dir, split='train', transform=transform)
        templates = waterbirds_templates.templates
        class_templates = waterbirds_templates.class_templates
        class_keywords_all = waterbirds_templates.class_keywords_all
    elif args.dataset == 'celeba':
        data_dir = os.path.join(args.data_dir, 'celeba')
        train_dataset = CelebA(data_dir=data_dir, split='train', transform=transform)
        templates = celeba_templates.templates
        class_templates = celeba_templates.class_templates
        class_keywords_all = celeba_templates.class_keywords_all
    else:
        raise NotImplementedError

    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=256, num_workers=4, drop_last=False)
    print(f'      {len(train_dataset)} images, {len(train_dataloader)} batches', flush=True)
    temperature = 0.02  # redundant parameter

    print(f'[3/5] Building zero-shot text embeddings for {len(class_keywords_all)} classes...', flush=True)
    with torch.no_grad():
        zeroshot_weights = []
        for class_keywords in class_keywords_all:
            texts = [template.format(class_template.format(class_keyword)) for template in templates for class_template in class_templates for class_keyword in class_keywords]
            print(f'      class {len(zeroshot_weights)}: {len(texts)} prompts (keywords: {class_keywords})', flush=True)
            texts = clip.tokenize(texts).cuda()

            class_embeddings = model.encode_text(texts)
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()

            zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda()

    print('[4/5] Inferring pseudo bias labels on train images...', flush=True)
    preds_minor, preds, targets_minor = [], [], []
    with torch.no_grad():
        for (image, (target, target_g, target_s), _) in tqdm(train_dataloader):
            image = image.cuda()
            image_features = model.encode_image(image)
            image_features /= image_features.norm(dim=-1, keepdim=True)

            logits = image_features @ zeroshot_weights / temperature

            probs = logits.softmax(dim=-1).cpu()
            conf, pred = torch.max(probs, dim=1)

            if args.dataset == 'waterbirds':
                # minor group if
                # (target, target_s) == (0, 1): landbird on water background
                # (target, target_s) == (1, 0): waterbird on land background
                is_minor_pred = (((target == 0) & (pred == 1)) | ((target == 1) & (pred == 0))).long()
                is_minor = (((target == 0) & (target_s == 1)) | ((target == 1) & (target_s == 0))).long()
            if args.dataset == 'celeba':
                # minor group if
                # (target, target_s) == (1, 1): blond man
                is_minor_pred = ((target == 1) & (pred == 1)).long()
                is_minor = ((target == 1) & (target_s == 1)).long()

            preds_minor.append(is_minor_pred)
            preds.append(pred)
            targets_minor.append(is_minor)

    preds_minor, preds, targets_minor = torch.cat(preds_minor), torch.cat(preds), torch.cat(targets_minor)

    print(f'      pred distribution: {torch.bincount(preds).tolist()}; predicted minority: {int(preds_minor.sum())}, true minority: {int(targets_minor.sum())}', flush=True)
    print('Minority-group detection report:')
    print(classification_report(targets_minor, preds_minor))

    # Save pseudo labels
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    print(f'[5/5] Saving pseudo labels to {args.save_path}', flush=True)
    torch.save(preds, args.save_path)
    print('Done.', flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--dataset', default='celeba', choices=['celeba', 'waterbirds'])
    parser.add_argument('--data_dir', default=None,
                        help='parent folder of the dataset folder (default: the repo data/ layout, see DEFAULT_DATA_DIRS)')
    parser.add_argument('--save_path', default=None,
                        help='default: pseudo_bias/<dataset>.pt next to this script, where gdro/scripts/*_b2t.sh look for it')

    args = parser.parse_args()
    if args.data_dir is None:
        args.data_dir = DEFAULT_DATA_DIRS[args.dataset]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # relative paths are anchored at this script's folder, not the working directory
    args.data_dir = os.path.join(script_dir, args.data_dir)
    if args.save_path is None:
        args.save_path = os.path.join('pseudo_bias', f'{args.dataset}.pt')
    args.save_path = os.path.join(script_dir, args.save_path)
    main(args)
