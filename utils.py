import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # safety net for ops not yet on MPS

import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync(device: torch.device):
    """Wait for queued GPU work (needed for honest timing)."""
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def count_params_m(model: nn.Module) -> float:
    return sum(p.numel() for p in model.parameters()) / 1e6


@torch.no_grad()
def measure_fps(model, device, img_size, runs=30, warmup=5) -> float:
    """Inference speed, batch size 1, images/second."""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        model(x)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    sync(device)
    return runs / (time.perf_counter() - t0)


class ConfusionMatrix:
    """Accumulates a confusion matrix (rows = ground truth, cols = prediction)
    and derives pixel accuracy, per-class IoU / Dice, mIoU and mean Dice."""

    def __init__(self, num_classes: int):
        self.n = num_classes
        self.mat = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred = pred.detach().cpu().flatten()
        target = target.detach().cpu().flatten()
        k = target * self.n + pred
        self.mat += torch.bincount(k, minlength=self.n ** 2).reshape(self.n, self.n)

    def compute(self) -> dict:
        m = self.mat.double()
        diag = m.diag()
        gt = m.sum(1)
        pr = m.sum(0)
        iou = diag / (gt + pr - diag).clamp(min=1)
        dice = 2 * diag / (gt + pr).clamp(min=1)
        return {
            "pixel_acc": (diag.sum() / m.sum().clamp(min=1)).item(),
            "miou": iou.mean().item(),
            "mean_dice": dice.mean().item(),
            "iou_per_class": iou.tolist(),
            "dice_per_class": dice.tolist(),
        }


class CEDiceLoss(nn.Module):
    """Cross-entropy + soft multi-class Dice loss."""

    def __init__(self, num_classes: int, dice_weight: float = 1.0, smooth: float = 1.0):
        super().__init__()
        self.c = num_classes
        self.w = dice_weight
        self.smooth = smooth

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target)
        probs = logits.softmax(dim=1)
        onehot = F.one_hot(target, self.c).permute(0, 3, 1, 2).contiguous().float()
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        card = probs.sum(dims) + onehot.sum(dims)
        dice = 1.0 - ((2 * inter + self.smooth) / (card + self.smooth)).mean()
        return ce + self.w * dice
