"""
One table of every run: the table that goes in the thesis. Not upstream.

    python tools/collect_results.py --res_dir results            # prints Markdown
    python tools/collect_results.py --res_dir results --csv runs.csv

Finds every folder with a conf.json under --res_dir. For each fold it reads
test_metrics.json (and any test_metrics_<tag>.json robustness tests) and
trainlog.json. Columns: the flags that differ from train_semantic.py's
defaults, epochs run, best validation mIoU, test accuracy and mIoU, seconds
per epoch. Every number is read from a file a script wrote; nothing is typed.
"""

import argparse
import csv
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

IGNORED = {"dataset_folder", "res_dir", "num_workers", "device", "display_step",
           "N_params", "fold", "resume", "cache", "run_name"}


def defaults():
    from train_semantic import parser

    d = vars(parser.parse_args([]))
    for k in ("encoder_widths", "decoder_widths", "out_conv"):
        d[k] = [int(v) for v in str(d[k]).strip("[]").split(",")]
    return d


def read(path):
    with open(path) as fh:
        return json.load(fh)


def flags(conf, base):
    out = []
    for k, v in sorted(conf.items()):
        if k in IGNORED or k not in base or base[k] == v:
            continue
        if isinstance(v, str) and os.sep in v:  # a folder: its name is enough
            v = os.path.basename(v.rstrip(os.sep))
        out.append("{}={}".format(k, v if not isinstance(v, list) else ",".join(map(str, v))))
    return " ".join(out) or "(defaults)"


def rows(res_dir):
    base = defaults()
    for conf_path in sorted(glob.glob(os.path.join(res_dir, "**", "conf.json"), recursive=True)):
        run_dir = os.path.dirname(conf_path)
        conf = read(conf_path)
        name = os.path.relpath(run_dir, res_dir)
        for fold_dir in sorted(glob.glob(os.path.join(run_dir, "Fold_*"))):
            log_path = os.path.join(fold_dir, "trainlog.json")
            log = read(log_path) if os.path.exists(log_path) else {}
            vals = [e["val_IoU"] for e in log.values() if "val_IoU" in e]
            times = [e["train_epoch_time"] for e in log.values() if "train_epoch_time" in e]
            for m_path in sorted(glob.glob(os.path.join(fold_dir, "test_metrics*.json"))):
                m = read(m_path)
                tag = os.path.basename(m_path)[len("test_metrics"):-len(".json")].lstrip("_")
                yield {
                    "run": name or ".",
                    "fold": os.path.basename(fold_dir).split("_")[-1],
                    "test": tag or "full year",
                    "flags": flags(conf, base),
                    "epochs": len(log) or "",
                    "best_val_mIoU": round(max(vals), 2) if vals else "",
                    "test_acc": round(m["test_accuracy"], 2),
                    "test_mIoU": round(m["test_IoU"], 2),
                    "s_per_epoch": round(sum(times) / len(times)) if times else "",
                }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--res_dir", default="results")
    p.add_argument("--csv", default=None)
    args = p.parse_args()
    table = list(rows(args.res_dir))
    if not table:
        print("No runs found under {}".format(args.res_dir))
        return
    cols = list(table[0].keys())
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in table:
        print("| " + " | ".join(str(r[c]) for c in cols) + " |")
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(table)


if __name__ == "__main__":
    main()
