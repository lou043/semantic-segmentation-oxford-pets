"""Mean +/- std over seeds.  Reads runs/ (seed 42) and every runs_seed*/ folder.
   python seeds_summary.py"""
import glob
import json
from pathlib import Path

import numpy as np

dirs = ["runs"] + sorted(glob.glob("runs_seed*"))
res = {}
for d in dirs:
    for f in sorted(Path(d).glob("*/test_metrics.json")):
        r = json.loads(f.read_text())
        t = r["test"]
        res.setdefault(r["run_name"], []).append(
            [t["miou"], t["pixel_acc"], t["mean_dice"], t["iou_per_class"][2]])


def ms(x):
    x = np.array(x)
    sd = x.std(ddof=1) if len(x) > 1 else float("nan")
    return f"{x.mean():.4f} ± {sd:.4f}"


rows = ["| Model | Runs | mIoU | Pixel Acc | mDice | IoU border | mIoU per run |",
        "| --- | --- | --- | --- | --- | --- | --- |"]
for name, v in sorted(res.items(), key=lambda kv: -np.mean([a[0] for a in kv[1]])):
    a = np.array(v)
    per_run = ", ".join(f"{x:.4f}" for x in a[:, 0])
    rows.append(f"| {name} | {len(v)} | {ms(a[:, 0])} | {ms(a[:, 1])} | {ms(a[:, 2])} | {ms(a[:, 3])} | {per_run} |")
out = "\n".join(rows)
print(out)
Path("results").mkdir(exist_ok=True)
Path("results/seeds_summary.md").write_text(out)
print("\nSaved results/seeds_summary.md  (std uses n-1; with few runs treat it as rough)")
