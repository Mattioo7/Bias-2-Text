"""
Two-bias datasets made by data/make_marker_dataset.py (plan.md, section 1.5.6):
Waterbirds + frame, Waterbirds + object, CelebA25 + object.

All three share the Waterbirds layout: images + metadata.csv with columns
img_filename, y, split, place, marker, ... where `place` is the first bias (background or gender)
and `marker` the synthetic second one. Groups: 4·y + 2·place + marker (8 groups).
"""
import os

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


class MarkerDataset(Dataset):
    def __init__(self, data_dir, split='train', transform=None):
        self.data_dir = data_dir
        self.split = split
        self.split_dict = {'train': 0, 'val': 1, 'test': 2}

        df = pd.read_csv(os.path.join(data_dir, 'metadata.csv'))
        df = df[df['split'] == self.split_dict[split]]

        self.y_array = df['y'].values
        self.confounder_array = df['place'].values
        self.marker_array = df['marker'].values
        self.group_array = (4 * self.y_array + 2 * self.confounder_array + self.marker_array).astype('int')
        self.filename_array = df['img_filename'].values

        self.targets = torch.tensor(self.y_array)
        self.targets_group = torch.tensor(self.group_array)
        self.targets_spurious = torch.tensor(self.confounder_array)
        self.targets_marker = torch.tensor(self.marker_array)

        self.transform = transform
        self.n_classes = 2
        self.n_groups = 8

    def __len__(self):
        return len(self.filename_array)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.data_dir, self.filename_array[idx])).convert('RGB')
        x = self.transform(img)
        targets = (self.targets[idx], self.targets_group[idx], self.targets_spurious[idx], self.targets_marker[idx])
        return x, targets, idx, self.filename_array[idx]
