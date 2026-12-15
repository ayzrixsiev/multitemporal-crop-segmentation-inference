"""
MAESTRO as a teacher for tools/export_teacher.py. Not upstream.

MAESTRO (Labatie et al., WACV 2026; github.com/IGNF/MAESTRO) is fine-tuned on
PASTIS-HD with its own code. This module loads that fine-tuned checkpoint and
answers in the form export_teacher.py expects:

    load(arg, fold, device, dataset_folder, folds) -> f(x, dates) -> logits (B, 19, 128, 128)

    x:     (B, T, 10, 128, 128) our normalised Sentinel-2 stack (zero-padded)
    dates: (B, T) days after 2018-09-01
    arg:   a MAESTRO checkpoint (.ckpt), or a folder; the newest *.ckpt in it is used

Run on Kaggle, with the MAESTRO repository installed (`pip install -e MAESTRO`):

    python tools/export_teacher.py --dataset_folder $PASTIS --fold 1 \
        --teacher module:tools/teachers/maestro_adapter.py:/kaggle/working/maestro_exp \
        --out teacher/maestro

The checkpoint must come from an S2-only fine-tuning run
(`datasets.pastis_hd.filter_inputs=[s2]`), because the student sees Sentinel-2 only.

How our tensors become a MAESTRO batch. Every rule below is read from MAESTRO's code:

1. Raw reflectance. MAESTRO divides the raw PASTIS values by 10000
   (`conf/dataset/pastis_hd.py`, `norm_fac=10000.0`). We undo our mean/std
   normalisation with the same fold statistics Pastis_Dataset used, round back
   to the stored integers, and divide after the dates are chosen (as MAESTRO does).
2. 16 dates. MAESTRO reads exactly 16 dates (`num_dates=16`). Following
   `dataset/dataset.py:preprocess_raster`, the T dates are cut into 16 groups
   of T // 16 neighbours, and in each group the date closest to the group's
   median image is kept. MAESTRO starts the first group at a random offset of
   0 to T mod 16 dates; we start at 0 so the answers are repeatable.
3. Dates as (year, day of year, hour), with the reference date 2019-07-01
   (`dataset/pastis_hd.py`, `dataset/utils.py:dates_numpy`).
4. 160 m windows. MAESTRO was fine-tuned on 16 x 16-pixel windows
   (`crop_meters=160`). We slide a 16 x 16 window over the 128 x 128 patch with
   half a window of overlap and average the answers where windows overlap:

       128 px wide, window 16, step 8  ->  15 x 15 = 225 windows per patch

The output has 19 classes (no void); export_teacher.py adds the void column.
"""

import datetime
import glob
import json
import os

import numpy as np
import torch

WINDOW = 16
STEP = 8
NUM_DATES = 16
NORM_FAC = 10000.0
OUR_REF_DATE = datetime.date(2018, 9, 1)
MAESTRO_REF_DATE = datetime.date(2019, 7, 1)

FOLD_SEQUENCE = [
    [[1, 2, 3], [4], [5]],
    [[2, 3, 4], [5], [1]],
    [[3, 4, 5], [1], [2]],
    [[4, 5, 1], [2], [3]],
    [[5, 1, 2], [3], [4]],
]


def stitch(run_window, b, h, w, device):
    """Slide a WINDOW x WINDOW window over an h x w patch and average the answers.

    run_window(top, left) -> (b, n_classes, WINDOW, WINDOW) logits for that window.
    Probabilities are averaged where windows overlap, then turned back into logits.
    """
    acc = None
    hits = torch.zeros((1, 1, h, w), dtype=torch.float32, device=device)
    for top in range(0, h - WINDOW + 1, STEP):
        for left in range(0, w - WINDOW + 1, STEP):
            probs = torch.softmax(run_window(top, left).float(), dim=1)
            if acc is None:
                acc = torch.zeros((b, probs.shape[1], h, w), dtype=torch.float32, device=device)
            acc[..., top : top + WINDOW, left : left + WINDOW] += probs
            hits[..., top : top + WINDOW, left : left + WINDOW] += 1
    return torch.log((acc / hits).clamp_min(1e-6))


def find_checkpoint(arg):
    """A .ckpt file as given, or the newest .ckpt inside a folder (searched recursively)."""
    if os.path.isfile(arg):
        return arg
    found = glob.glob(os.path.join(arg, "**", "*.ckpt"), recursive=True)
    if not found:
        raise FileNotFoundError("No MAESTRO checkpoint (*.ckpt) under {}".format(arg))
    return max(found, key=os.path.getmtime)


def fold_norm(dataset_folder, folds):
    """Mean and std of Sentinel-2 over `folds`, exactly as Pastis_Dataset computes them."""
    with open(os.path.join(dataset_folder, "NORM_S2_patch.json")) as fh:
        normvals = json.load(fh)
    means = np.stack([normvals["Fold_{}".format(f)]["mean"] for f in folds]).mean(axis=0)
    stds = np.stack([normvals["Fold_{}".format(f)]["std"] for f in folds]).mean(axis=0)
    return torch.tensor(means, dtype=torch.float32), torch.tensor(stds, dtype=torch.float32)


def maestro_dates(days):
    """Days after 2018-09-01 -> (T, 3) int16 rows of (year, day of year, hour)."""
    rows = []
    for d in days.tolist():
        day = OUR_REF_DATE + datetime.timedelta(days=int(d))
        rows.append([day.year, day.timetuple().tm_yday, 0])
    return torch.tensor(rows, dtype=torch.int16)


def pick_dates(win, days):
    """Keep 16 of the T dates of one window, as MAESTRO's preprocess_raster does.

    win: (T, C, h, w) raw reflectance (integers, before MAESTRO's / 10000); days: (T,).
    The dates are cut into 16 groups of T // 16 neighbours; in each group the
    date whose image is closest (mean absolute difference) to the group's
    per-pixel median is kept. MAESTRO computes this in float64 on the raw
    integers, so with two dates per group the tie is exact and the first date
    wins; we do the same. Returns the kept images divided by 10000, and their days.
    """
    t = win.shape[0]
    if t < NUM_DATES:
        raise ValueError("MAESTRO needs at least {} dates, got {}.".format(NUM_DATES, t))
    g = t // NUM_DATES
    groups = win[: NUM_DATES * g].double().reshape(NUM_DATES, g, *win.shape[1:])
    # numpy's median (MAESTRO's) averages the two middle values; torch.median
    # would take the lower one, so use the 0.5 quantile.
    median = torch.quantile(groups, 0.5, dim=1, keepdim=True)
    diff = (groups - median).abs().mean(dim=(2, 3, 4))  # (16, g)
    pick = diff.argmin(dim=1)  # first index on ties, like numpy
    rows = torch.arange(NUM_DATES, device=win.device)
    chosen = (groups[rows, pick] / NORM_FAC).float()
    chosen_days = days[: NUM_DATES * g].reshape(NUM_DATES, g)[rows.cpu(), pick.cpu()]
    return chosen, chosen_days


def build_model(ckpt_path, device):
    """Rebuild the fine-tuned MAESTRO network from its Lightning checkpoint."""
    from maestro.conf.dataset.flair import FLAIRConfig
    from maestro.conf.dataset.pastis_hd import PASTISHDConfig
    from maestro.conf.dataset.s2_naip import S2NAIPConfig
    from maestro.conf.dataset.treesatai_ts import TreeSatAITSConfig
    from maestro.conf.datasets import DatasetsConfig
    from maestro.conf.mask import MaskConfig
    from maestro.train.model import SSLModule

    datasets = DatasetsConfig(
        root_dir="",
        name_dataset="pastis_hd",
        treesatai_ts=TreeSatAITSConfig(),
        pastis_hd=PASTISHDConfig(filter_inputs=["s2"]),
        flair=FLAIRConfig(),
        s2_naip=S2NAIPConfig(),
    )
    # MAESTRO saves its MaskConfig among the hyper-parameters; PyTorch >= 2.6 only
    # unpickles allow-listed classes, so allow exactly that one.
    with torch.serialization.safe_globals([MaskConfig]):
        module = SSLModule.load_from_checkpoint(
            ckpt_path,
            map_location=lambda storage, _: storage,
            strict=False,
            datasets=datasets,
        )
        saved = torch.load(ckpt_path, map_location="cpu")["state_dict"]
    # strict=False is MAESTRO's own setting (it lets a pre-trained encoder load into
    # a fine-tuning model). A fine-tuned teacher must have every weight, so check.
    missing = sorted(k for k in module.state_dict() if k.startswith("model.") and k not in saved)
    if missing:
        raise ValueError(
            "{} is not a complete fine-tuned MAESTRO model: {} weights missing, "
            "e.g. {}".format(ckpt_path, len(missing), missing[:3])
        )
    # MAESTRO evaluates a fine-tuned model with its weight average when it has one
    # (train/base.py:probe_or_finetune_step).
    net = module.ema_model if module.ema_model is not None else module.model
    return net.to(device).eval()


def make_teacher(net, mean, std, device):
    """Wrap a MAESTRO network (or anything with the same call) as f(x, dates)."""
    mean = mean.to(device)[None, :, None, None]
    std = std.to(device)[None, :, None, None]
    ref = maestro_dates(torch.tensor([(MAESTRO_REF_DATE - OUR_REF_DATE).days]))

    @torch.no_grad()
    def run(x, dates):
        b = x.shape[0]
        # Padded frames are all zeros in our normalised stack (src/utils.py:pad_collate).
        valid = ~(x == 0).flatten(2).all(dim=2)  # (B, T)
        raw = []
        for i in range(b):
            keep = valid[i]
            # PASTIS stores integer reflectance, so rounding recovers it exactly.
            raw.append((torch.round(x[i][keep] * std + mean), dates[i][keep].cpu()))

        def run_window(top, left):
            xs, ds = [], []
            for sample, days in raw:
                win = sample[..., top : top + WINDOW, left : left + WINDOW]
                chosen, chosen_days = pick_dates(win, days)
                xs.append(chosen)
                ds.append(maestro_dates(chosen_days))
            batch = {
                "s2": torch.stack(xs).float(),
                "s2_dates": torch.stack(ds).to(device),
                "ref_date": ref[None].expand(b, -1, -1).to(device),
            }
            _, _, _, logits = net(batch, ssl_phase="finetune")
            return logits["pastis_seg"][:, 0]  # (B, 19, WINDOW, WINDOW)

        # Each window gets its own 16 dates (the choice depends on its pixels),
        # so the windows are cut here rather than from one shared stack.
        return stitch(run_window, b, x.shape[-2], x.shape[-1], x.device)

    return run


def load(arg, fold, device, dataset_folder=None, folds=None):
    """arg = a fine-tuned MAESTRO checkpoint, or the folder of its experiment.

    `folds` are the folds whose statistics normalised x (Pastis_Dataset uses the
    folds it reads); by default the training folds of `fold`.
    """
    if dataset_folder is None:
        raise ValueError("The MAESTRO teacher needs dataset_folder for the fold statistics.")
    folds = folds or FOLD_SEQUENCE[fold - 1][0]
    mean, std = fold_norm(dataset_folder, folds)
    net = build_model(find_checkpoint(arg), device)
    return make_teacher(net, mean, std, device)
