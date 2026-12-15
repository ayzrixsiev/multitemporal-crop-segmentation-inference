"""
Save a teacher's answers once, so the student can learn from them. Not upstream.

Run on Kaggle, where PASTIS is mounted:

    # Teacher = a committee of trained U-TAE runs (works today)
    python tools/export_teacher.py --dataset_folder $PASTIS --fold 1 \
        --teacher utae:results/runA utae:results/runB --out teacher/committee

    # Teacher = MAESTRO, through an adapter module (see tools/teachers/)
    python tools/export_teacher.py --dataset_folder $PASTIS --fold 1 \
        --teacher module:tools/teachers/maestro_adapter.py:/kaggle/working/maestro_exp \
        --out teacher/maestro

Writes one `<patch_id>.npy` per patch: the teacher's raw scores ("logits"),
shape 20 x 128 x 128, float16 (~0.65 MB each, under 1 GB for the training folds).

Several teachers are averaged *after* softmax and turned back into logits, so
a committee member that is very sure does not drown the others out.

**No leakage.** By default only the *training* folds are written: the student
must never learn the test labels through the teacher. `--split test` writes
the test fold to a separate folder, for evaluating the teacher itself (it is
refused if --out is the same folder as the training answers).
"""

import argparse
import importlib.util
import inspect
import json
import os
import sys

import numpy as np
import torch
import torch.utils.data as tdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import utils  # noqa: E402
from src.dataset import Pastis_Dataset  # noqa: E402

FOLD_SEQUENCE = [
    [[1, 2, 3], [4], [5]],
    [[2, 3, 4], [5], [1]],
    [[3, 4, 5], [1], [2]],
    [[4, 5, 1], [2], [3]],
    [[5, 1, 2], [3], [4]],
]
NUM_CLASSES = 20


class _WithId(tdata.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        (x, d), y = self.ds[i]
        return (x, d), torch.tensor(int(self.ds.id_patches[i]))


def utae_teacher(res_dir, fold, device):
    """A trained U-TAE run as a teacher. Returns f(x, dates) -> logits (B,20,H,W)."""
    from webapp.inference import load_bundle

    bundle = load_bundle(res_dir, fold, device=device)

    def run(x, dates):
        return bundle.model(x, batch_positions=dates)

    return run


def module_teacher(path, arg, fold, device, dataset_folder, folds):
    """Any teacher written as a small module with load(arg, fold, device, ...) -> f.

    Modules that accept them also get the dataset folder and the folds being read,
    so they can undo the normalisation (tools/teachers/maestro_adapter.py does).
    """
    spec = importlib.util.spec_from_file_location("teacher_adapter", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    params = inspect.signature(mod.load).parameters
    extra = {k: v for k, v in (("dataset_folder", dataset_folder), ("folds", folds)) if k in params}
    return mod.load(arg, fold, device, **extra)


def to_twenty(logits):
    """Some teachers (MAESTRO) predict 19 classes with no void class. Add a
    void score far below the rest, so its probability is ~0."""
    if logits.shape[1] == NUM_CLASSES:
        return logits
    if logits.shape[1] == NUM_CLASSES - 1:
        void = logits.min(dim=1, keepdim=True).values - 20.0
        return torch.cat([logits, void], dim=1)
    raise ValueError("Teacher gave {} classes, expected 19 or 20.".format(logits.shape[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_folder", required=True)
    p.add_argument("--fold", default=1, type=int)
    p.add_argument("--split", default="train", choices=["train", "test"])
    p.add_argument("--teacher", nargs="+", required=True,
                   help="utae:<res_dir> or module:<file.py>:<arg>; several = committee")
    p.add_argument("--out", required=True)
    p.add_argument("--batch_size", default=4, type=int)
    p.add_argument("--num_workers", default=4, type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--ref_date", default="2018-09-01")
    args = p.parse_args()

    train_folds, _, test_fold = FOLD_SEQUENCE[args.fold - 1]
    folds = train_folds if args.split == "train" else test_fold
    os.makedirs(args.out, exist_ok=True)

    info_path = os.path.join(args.out, "teacher.json")
    if os.path.exists(info_path):
        with open(info_path) as fh:
            old = json.load(fh)
        if old.get("split") != args.split:
            raise SystemExit("Refusing to mix train and test answers in {}.".format(args.out))

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    teachers = []
    for spec in args.teacher:
        kind, _, rest = spec.partition(":")
        if kind == "utae":
            teachers.append(utae_teacher(rest, args.fold, device))
        elif kind == "module":
            path, _, arg = rest.partition(":")
            teachers.append(module_teacher(path, arg, args.fold, device, args.dataset_folder, folds))
        else:
            raise SystemExit("Unknown teacher kind '{}'".format(kind))

    ds = Pastis_Dataset(folder=args.dataset_folder, norm=True, target="semantic",
                        folds=folds, reference_date=args.ref_date, sats=["S2"])
    loader = tdata.DataLoader(_WithId(ds), batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers,
                              collate_fn=lambda b: utils.pad_collate(b, pad_value=0))

    done = 0
    with torch.no_grad():
        for (x, dates), ids in loader:
            x, dates = x.to(device), dates.to(device)
            probs = None
            for t in teachers:
                pr = torch.softmax(to_twenty(t(x, dates).float()), dim=1)
                probs = pr if probs is None else probs + pr
            probs = probs / len(teachers)
            logits = torch.log(probs.clamp_min(1e-6)).half().cpu().numpy()
            for pid, arr in zip(ids.tolist(), logits):
                np.save(os.path.join(args.out, "{}.npy".format(pid)), arr)
            done += len(ids)
            print("  {}/{} patches".format(done, len(ds)), end="\r")

    with open(info_path, "w") as fh:
        json.dump({"split": args.split, "fold": args.fold, "folds": folds,
                   "teachers": args.teacher, "n_patches": done}, fh, indent=2)
    print("\nWrote {} teacher answers to {}".format(done, args.out))


if __name__ == "__main__":
    main()
