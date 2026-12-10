"""Datasets for semantic segmentation.

Main dataset: Oxford-IIIT Pet (torchvision downloads it automatically, ~800 MB).
Trimap labels (after subtracting 1):  0 = pet, 1 = background, 2 = border/outline.
"""
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torchvision.datasets import OxfordIIITPet

MEAN = (0.485, 0.456, 0.406)   # ImageNet statistics (all our encoders are ImageNet-pretrained)
STD = (0.229, 0.224, 0.225)
CLASS_NAMES = ["pet", "background", "border"]
NUM_CLASSES = 3
SPLIT_SEED = 42                # fixed so that EVERY model sees exactly the same train/val split


class PetSegDataset(Dataset):
    def __init__(self, root, split, indices=None, train=False, size=256, download=True):
        self.base = OxfordIIITPet(root=root, split=split, target_types="segmentation", download=download)
        self.indices = list(range(len(self.base))) if indices is None else list(indices)
        self.train = train
        self.size = size
        self.jitter = T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, mask = self.base[self.indices[i]]
        img = img.convert("RGB")
        s = self.size
        if self.train:
            # same random crop + flip applied to image and mask; colour jitter only on image
            top, left, h, w = T.RandomResizedCrop.get_params(img, scale=(0.5, 1.0), ratio=(3 / 4, 4 / 3))
            img = TF.resized_crop(img, top, left, h, w, [s, s], T.InterpolationMode.BILINEAR)
            mask = TF.resized_crop(mask, top, left, h, w, [s, s], T.InterpolationMode.NEAREST)
            if random.random() < 0.5:
                img, mask = TF.hflip(img), TF.hflip(mask)
            img = self.jitter(img)
        else:
            img = TF.resize(img, [s, s], T.InterpolationMode.BILINEAR)
            mask = TF.resize(mask, [s, s], T.InterpolationMode.NEAREST)
        x = TF.normalize(TF.to_tensor(img), MEAN, STD)
        y = torch.from_numpy(np.array(mask, dtype=np.int64) - 1).clamp_(0, NUM_CLASSES - 1)
        return x, y


class SyntheticSegDataset(Dataset):
    """Tiny fake dataset (coloured discs) used ONLY for the --smoke test."""

    def __init__(self, n, size, seed=0):
        self.n, self.size, self.seed = n, size, seed

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.RandomState(self.seed + i)
        s = self.size
        yy, xx = np.mgrid[0:s, 0:s]
        cx, cy = rng.randint(s // 4, 3 * s // 4, size=2)
        r = rng.randint(s // 8, s // 4)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        mask = np.ones((s, s), dtype=np.int64)            # background
        mask[dist < r] = 0                                  # pet
        mask[(dist < r) & (dist > r - 3)] = 2               # border ring
        img = rng.rand(3, s, s).astype(np.float32) * 0.3
        img[0][mask == 0] += 0.6
        img[2][mask == 1] += 0.4
        return torch.from_numpy(img), torch.from_numpy(mask)


def get_datasets(data_root="data", size=256, max_train=0, smoke=False, val_fraction=0.1):
    if smoke:
        return (SyntheticSegDataset(64, size, 0),
                SyntheticSegDataset(16, size, 10_000),
                SyntheticSegDataset(16, size, 20_000))
    probe = OxfordIIITPet(root=data_root, split="trainval", target_types="segmentation", download=True)
    n = len(probe)
    perm = np.random.RandomState(SPLIT_SEED).permutation(n).tolist()
    n_val = int(n * val_fraction)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    if max_train:
        train_idx = train_idx[:max_train]
    train_ds = PetSegDataset(data_root, "trainval", train_idx, train=True, size=size)
    val_ds = PetSegDataset(data_root, "trainval", val_idx, train=False, size=size)
    test_ds = PetSegDataset(data_root, "test", None, train=False, size=size)
    return train_ds, val_ds, test_ds


def get_dataloaders(data_root="data", size=256, batch_size=16, num_workers=2,
                    max_train=0, smoke=False):
    train_ds, val_ds, test_ds = get_datasets(data_root, size, max_train, smoke)
    kw = dict(num_workers=num_workers, pin_memory=False, persistent_workers=num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, **kw)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, **kw)
    return train_loader, val_loader, test_loader
