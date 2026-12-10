"""Train ONE model, then evaluate the best checkpoint on the test set.

Examples
  python train.py --model unet_resnet34 --epochs 15
  python train.py --model unet_resnet34 --no_pretrained      # ablation: no ImageNet weights
  python train.py --model segformer_b0 --smoke                # 1-minute pipeline check
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import time
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from dataset import NUM_CLASSES, CLASS_NAMES, get_dataloaders
from models import MODEL_NAMES, build_model
from utils import (CEDiceLoss, ConfusionMatrix, count_params_m, get_device,
                   measure_fps, set_seed)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=MODEL_NAMES)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--no_pretrained", action="store_true", help="random init instead of ImageNet weights")
    p.add_argument("--data_root", default="data")
    p.add_argument("--out_dir", default="runs")
    p.add_argument("--num_workers", type=int, default=2, help="set 0 if you see DataLoader errors on macOS")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_train", type=int, default=0, help="use only N training images (0 = all)")
    p.add_argument("--smoke", action="store_true", help="synthetic data, tiny settings, no downloads")
    p.add_argument("--train_device", default=None, choices=["cpu", "mps", "cuda"],
                   help="train on this device (default: best available). Test eval + FPS always use the best GPU.")
    p.add_argument("--resume", action="store_true", help="continue from runs/<name>/last.pt if it exists")
    return p.parse_args()


@torch.no_grad()
def evaluate(model, loader, device, criterion=None):
    model.eval()
    cm = ConfusionMatrix(NUM_CLASSES)
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if criterion is not None:
            total += criterion(logits, y).item() * x.size(0)
        n += x.size(0)
        cm.update(logits.argmax(dim=1), y)
    res = cm.compute()
    res["loss"] = total / max(n, 1) if criterion is not None else None
    return res, cm


def main():
    args = parse_args()
    if args.smoke:
        args.img_size, args.epochs, args.batch_size = 64, min(args.epochs, 2), 8
        args.no_pretrained, args.num_workers = True, 0
        args.out_dir = "runs_smoke"

    pretrained = (not args.no_pretrained) and args.model != "unet_scratch"
    run_name = args.model + ("" if pretrained or args.model == "unet_scratch" else "_noprt")
    out = Path(args.out_dir) / run_name
    out.mkdir(parents=True, exist_ok=True)

    eval_device = get_device()
    device = torch.device(args.train_device) if args.train_device else eval_device
    set_seed(args.seed)
    print(f"[{run_name}] device={device}  pretrained={pretrained}  epochs={args.epochs}  "
          f"bs={args.batch_size}  img={args.img_size}  lr={args.lr}")

    train_loader, val_loader, test_loader = get_dataloaders(
        args.data_root, args.img_size, args.batch_size, args.num_workers, args.max_train, args.smoke)
    print(f"train/val/test images: {len(train_loader.dataset)}/{len(val_loader.dataset)}/{len(test_loader.dataset)}")

    model = build_model(args.model, NUM_CLASSES, pretrained).to(device)
    params_m = count_params_m(model)
    print(f"parameters: {params_m:.2f} M")

    criterion = CEDiceLoss(NUM_CLASSES)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    history, best_miou, best_epoch, start_epoch, elapsed_prev = [], -1.0, 0, 1, 0.0
    last_ckpt = out / "last.pt"
    if args.resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location="cpu")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        history, best_miou, best_epoch = ck["history"], ck["best_miou"], ck["best_epoch"]
        start_epoch, elapsed_prev = ck["epoch"] + 1, ck["elapsed"]
        print(f"Resuming from epoch {ck['epoch']} (best val mIoU so far {best_miou:.4f})")
    t_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        run_loss, seen = 0.0, 0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * x.size(0)
            seen += x.size(0)
        scheduler.step()

        val, _ = evaluate(model, val_loader, device, criterion)
        rec = {"epoch": epoch, "train_loss": run_loss / seen, "val_loss": val["loss"],
               "val_miou": val["miou"], "val_pixel_acc": val["pixel_acc"],
               "lr": optimizer.param_groups[0]["lr"], "epoch_time_s": time.time() - t0}
        history.append(rec)
        print(f"  epoch {epoch:02d} | train_loss {rec['train_loss']:.4f} | val_loss {rec['val_loss']:.4f} | "
              f"val_mIoU {rec['val_miou']:.4f} | val_acc {rec['val_pixel_acc']:.4f} | {rec['epoch_time_s']:.0f}s")

        if val["miou"] > best_miou:
            best_miou, best_epoch = val["miou"], epoch
            torch.save(model.state_dict(), out / "best.pt")
        (out / "history.json").write_text(json.dumps(history, indent=2))
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "history": history,
                    "best_miou": best_miou, "best_epoch": best_epoch, "epoch": epoch,
                    "elapsed": elapsed_prev + time.time() - t_start}, last_ckpt)

    train_minutes = (elapsed_prev + time.time() - t_start) / 60

    # ---- final test evaluation with the BEST validation checkpoint
    model.load_state_dict(torch.load(out / "best.pt", map_location="cpu"))
    model.to(eval_device)
    test, cm = evaluate(model, test_loader, eval_device)
    fps = measure_fps(model, eval_device, args.img_size)

    result = {
        "run_name": run_name, "model": args.model, "pretrained": pretrained,
        "params_m": params_m, "fps": fps, "train_minutes": train_minutes,
        "best_epoch": best_epoch, "best_val_miou": best_miou,
        "test": test, "confusion": cm.mat.tolist(), "class_names": CLASS_NAMES,
    }
    (out / "test_metrics.json").write_text(json.dumps(result, indent=2))
    (out / "config.json").write_text(json.dumps({**vars(args), "run_name": run_name,
                                                 "pretrained": pretrained}, indent=2))
    print(f"[{run_name}] TEST  mIoU={test['miou']:.4f}  pixAcc={test['pixel_acc']:.4f}  "
          f"mDice={test['mean_dice']:.4f}  FPS={fps:.1f}  params={params_m:.1f}M  "
          f"train={train_minutes:.1f} min  (best epoch {best_epoch})")


if __name__ == "__main__":
    main()
