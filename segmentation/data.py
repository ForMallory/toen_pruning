"""Disjoint tiles of one co-registered scene. Only labeled centers contribute to loss."""
import numpy as np
import torch
from torch.utils.data import Dataset
from houston import load_scene


def scene(root, tile):
    raw, train, test = load_scene(root)
    values = raw[train > 0]
    raw -= values.mean(0)
    raw /= values.std(0).clip(min=1e-6)
    if not np.isfinite(raw).all():
        raise ValueError("Input contains non-finite pixels")
    h, w = train.shape
    pad = ((0, (-h) % tile), (0, (-w) % tile))
    image = np.pad(raw, (*pad, (0, 0)), mode="reflect")
    return torch.from_numpy(image).permute(2, 0, 1), train, test


class Tiles(Dataset):
    def __init__(self, image, labels, tile, augment=False, full=False):
        self.image, self.tile, self.augment = image, tile, augment
        h, w = image.shape[-2:]
        self.target = torch.full((h, w), -1, dtype=torch.long)
        self.target[:labels.shape[0], :labels.shape[1]] = torch.tensor(labels, dtype=torch.long) - 1
        self.coords = [(r, c) for r in range(0, h, tile) for c in range(0, w, tile)
                       if full or labels[r:r+tile, c:c+tile].any()]

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx):
        r, c = self.coords[idx]
        t = self.tile
        x = self.image[:, r:r+t, c:c+t]
        y = self.target[r:r+t, c:c+t]
        if self.augment:
            for axis in (-1, -2):
                if torch.rand(()) < 0.5:
                    x, y = x.flip(axis), y.flip(axis)
        return x, y, r, c
