"""Aggregate every finished run into tables + figures for the report.

  python compare.py              # real runs in ./runs  -> ./results
  python compare.py --smoke      # after the smoke test (runs_smoke)
"""
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from dataset import CLASS_NAMES, MEAN, NUM_CLASSES, get_datasets
from models import build_model
from utils import get_device

PALETTE = np.array([[230, 80, 80], [40, 40, 40], [250, 210, 60]], dtype=np.uint8)  # pet / bg / border


def load_runs(runs_dir: Path):
    runs = []
    for d in sorted(runs_dir.iterdir()):
        f_test, f_hist = d / "test_metrics.json", d / "history.json"
        if f_test.exists() and f_hist.exists():
            runs.append({"dir": d, "res": json.loads(f_test.read_text()),
                         "hist": json.loads(f_hist.read_text()),
                         "cfg": json.loads((d / "config.json").read_text())})
    return runs


def label(r):
    return r["res"]["run_name"]


def make_table(runs):
    rows = []
    for r in runs:
        t = r["res"]["test"]
        rows.append({
            "Model": label(r), "Pretrained": "yes" if r["res"]["pretrained"] else "no",
            "Params (M)": r["res"]["params_m"], "mIoU": t["miou"], "Pixel Acc": t["pixel_acc"],
            "mDice": t["mean_dice"],
            **{f"IoU {n}": v for n, v in zip(CLASS_NAMES, t["iou_per_class"])},
            "FPS (bs=1)": r["res"]["fps"], "Train (min)": r["res"]["train_minutes"],
            "Best epoch": r["res"]["best_epoch"],
        })
    df = pd.DataFrame(rows).sort_values("mIoU", ascending=False).reset_index(drop=True)
    return df


def df_to_markdown(df):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda v: f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}")
    head = "| " + " | ".join(d.columns) + " |"
    sep = "| " + " | ".join("---" for _ in d.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in d.values]
    return "\n".join([head, sep] + body)


def plot_curves(runs, out):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    for r in runs:
        e = [h["epoch"] for h in r["hist"]]
        ax[0].plot(e, [h["train_loss"] for h in r["hist"]], label=label(r))
        ax[1].plot(e, [h["val_loss"] for h in r["hist"]], label=label(r))
        ax[2].plot(e, [h["val_miou"] for h in r["hist"]], label=label(r))
    for a, t in zip(ax, ["Training loss", "Validation loss", "Validation mIoU"]):
        a.set_title(t); a.set_xlabel("epoch"); a.grid(alpha=.3)
    ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_training_curves.png", dpi=200); plt.close(fig)


def plot_bar(df, out):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.bar(df["Model"], df["mIoU"], color="#3b6fb6")
    for b, v in zip(bars, df["mIoU"]):
        ax.text(b.get_x() + b.get_width() / 2, v + .003, f"{v:.3f}", ha="center", fontsize=9)
    ax.set_ylabel("test mIoU"); ax.set_ylim(max(0, df["mIoU"].min() - .1), min(1, df["mIoU"].max() + .05))
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right"); ax.grid(axis="y", alpha=.3)
    ax.set_title("Test mIoU by model")
    fig.tight_layout(); fig.savefig(out / "fig_miou_bar.png", dpi=200); plt.close(fig)


def plot_speed_accuracy(df, out):
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    ax.scatter(df["FPS (bs=1)"], df["mIoU"], s=df["Params (M)"] * 18 + 30, alpha=.6, color="#3b6fb6")
    for _, r in df.iterrows():
        ax.annotate(r["Model"], (r["FPS (bs=1)"], r["mIoU"]), fontsize=8, xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("inference speed (images/s, batch 1)"); ax.set_ylabel("test mIoU")
    ax.set_title("Accuracy vs. speed (bubble size = #parameters)"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "fig_speed_vs_accuracy.png", dpi=200); plt.close(fig)


def plot_confusion(run, out):
    cm = np.array(run["res"]["confusion"], dtype=float)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("predicted"); ax.set_ylabel("ground truth")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > .5 else "black")
    ax.set_title(f"Normalised confusion matrix\n{label(run)}")
    fig.colorbar(im, fraction=.046); fig.tight_layout()
    fig.savefig(out / "fig_confusion_best.png", dpi=200); plt.close(fig)


@torch.no_grad()
def plot_qualitative(runs, out, smoke, data_root, n_samples=5):
    size = runs[0]["cfg"]["img_size"]
    _, _, test_ds = get_datasets(data_root, size, smoke=smoke)
    idx = np.random.RandomState(0).choice(len(test_ds), n_samples, replace=False)
    xs = torch.stack([test_ds[i][0] for i in idx])
    ys = [test_ds[i][1].numpy() for i in idx]
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    imgs = [(x * std + mean).clamp(0, 1).permute(1, 2, 0).numpy() if not smoke
            else x.clamp(0, 1).permute(1, 2, 0).numpy() for x in xs]

    device = get_device()
    preds = {}
    for r in runs:
        ckpt = r["dir"] / "best.pt"
        if not ckpt.exists():
            continue
        m = build_model(r["cfg"]["model"], NUM_CLASSES, pretrained=False)
        m.load_state_dict(torch.load(ckpt, map_location="cpu"))
        m.to(device).eval()
        preds[label(r)] = m(xs.to(device)).argmax(1).cpu().numpy()

    cols = ["image", "ground truth"] + list(preds.keys())
    fig, axes = plt.subplots(n_samples, len(cols), figsize=(2.3 * len(cols), 2.3 * n_samples))
    for i in range(n_samples):
        panels = [imgs[i], PALETTE[ys[i]]] + [PALETTE[p[i]] for p in preds.values()]
        for j, pnl in enumerate(panels):
            axes[i, j].imshow(pnl); axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(cols[j], fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_qualitative.png", dpi=200); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--runs_dir", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--data_root", default="data")
    a = ap.parse_args()
    runs_dir = Path(a.runs_dir or ("runs_smoke" if a.smoke else "runs"))
    out = Path(a.out_dir or ("results_smoke" if a.smoke else "results"))
    out.mkdir(exist_ok=True)

    runs = load_runs(runs_dir)
    if not runs:
        raise SystemExit(f"No finished runs found in {runs_dir}/ (run train.py first).")

    df = make_table(runs)
    df.to_csv(out / "results.csv", index=False)
    (out / "results.md").write_text(df_to_markdown(df))
    print(df_to_markdown(df))

    best = max(runs, key=lambda r: r["res"]["test"]["miou"])
    print(f"\nBEST MODEL by test mIoU: {label(best)}  ({best['res']['test']['miou']:.4f})")

    plot_curves(runs, out)
    plot_bar(df, out)
    plot_speed_accuracy(df, out)
    plot_confusion(best, out)
    plot_qualitative(runs, out, a.smoke, a.data_root)
    print(f"\nSaved tables and figures to {out}/")


if __name__ == "__main__":
    main()
