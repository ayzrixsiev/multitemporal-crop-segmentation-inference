"""Measure the baseline with fewer photos per year. Not upstream.

    uv run python tools/date_robustness.py --out "Computer Vision Final/poster_assets/data/dates_heldout.json"

Runs the trained baseline (results/Fold_1/model.pth.tar) on the held-out sample
patches (samples/group2, test fold 5). Each patch is shown all its photos, then only
K of them (K = 32, 24, 16, 8, 4, 2, 1), chosen with the same fixed-seed rule as
src/learning/temporal.py:DateSelect, so every run removes the same photos.
"""
import argparse
import sys, json, glob, os, time
sys.path.insert(0, '.')
import numpy as np, torch
from webapp import inference
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--out", required=True)
p.add_argument("--samples", default="samples/group2")
args = p.parse_args()
out = args.out
b = inference.load_bundle('results', 1, device='cuda')
files = sorted(glob.glob(os.path.join(args.samples, "*.npz")))
Ks = [None, 32, 24, 16, 8, 4, 2, 1]
N = 20
def conf(pred, t):
    m = t != 19
    return np.bincount(t[m] * N + pred[m], minlength=N * N).reshape(N, N)
res = {str(k): np.zeros((N, N), np.int64) for k in Ks}
per_patch = []
times = []
for f in files:
    s = inference.load_sample(f)
    x = torch.from_numpy(s.normalised()).float()
    d = torch.from_numpy(s.dates)
    pid = int(s.patch_id)
    row = {"patch": pid, "n_dates": s.n_dates}
    for k in Ks:
        keep = np.arange(s.n_dates)
        if k is not None and k < s.n_dates:
            rng = np.random.default_rng(0 * 1_000_003 + pid)
            keep = np.sort(rng.choice(s.n_dates, k, replace=False))
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            p = b.model(x[keep][None].cuda(), batch_positions=d[keep][None].cuda()).argmax(1)[0].cpu().numpy()
        torch.cuda.synchronize()
        if k is None: times.append(time.perf_counter() - t0)
        c = conf(p, s.target); res[str(k)] += c
        row[str(k)] = round(100 * np.trace(c) / c.sum(), 2)
    per_patch.append(row)
def summary(c):
    tp = np.diag(c); denom = c.sum(0) + c.sum(1) - tp
    present = c.sum(1) > 0
    iou = np.where(denom > 0, tp / np.maximum(denom, 1), np.nan)
    return {"OA": round(100 * tp.sum() / c.sum(), 2), "mIoU": round(100 * np.nanmean(iou[:19][present[:19]]), 2),
            "pixels": int(c.sum()), "classes_present": int(present[:19].sum())}
report = {"what": "Baseline U-TAE (results/Fold_1/model.pth.tar), 10 held-out patches from test fold 5 (samples/group2). K random dates kept per patch, seed 0. Measured on the author's laptop (GTX 1650).",
          "by_K": {("all" if k is None else str(k)): summary(res[str(k)]) for k in Ks},
          "per_patch_accuracy": per_patch,
          "model_time_s_all_dates": {"median": round(float(np.median(times)), 3), "n": len(times)}}
json.dump(report, open(out, 'w'), indent=1)
print(json.dumps(report["by_K"], indent=0)); print(report["model_time_s_all_dates"])
for r in per_patch: print(r["patch"], r["n_dates"], r["None"], r["8"], r["1"])
