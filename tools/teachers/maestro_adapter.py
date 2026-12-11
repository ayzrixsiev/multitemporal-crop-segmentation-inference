"""
MAESTRO as a teacher for tools/export_teacher.py. Not upstream. NOT FINISHED.

Status: interface and stitching are written and checked on a fake model;
the part that builds a MAESTRO input batch from our tensors is not, because
it must be checked against the real MAESTRO code on Kaggle (after gate G1 in
IMPROVEMENT_PLAN.md). Finish it in that session; ~1 hour of work.

What export_teacher.py expects from this module:

    load(arg, fold, device) -> f(x, dates) -> logits (B, 19 or 20, 128, 128)

    x:     (B, T, 10, 128, 128) our normalised Sentinel-2 stack (zero-padded)
    dates: (B, T) days after 2018-09-01

Why it needs a window loop. MAESTRO was fine-tuned on 160 m squares, i.e.
16 x 16 Sentinel-2 pixels (`datasets.pastis_hd.crop_meters=160`), not on the
whole 128 x 128 patch. So we slide a 16 x 16 window over the patch with half
a window of overlap and average the answers where windows overlap:

    128 px wide, window 16, step 8  ->  15 x 15 = 225 windows per patch

Facts about MAESTRO's input, read from its code (github.com/IGNF/MAESTRO):

- `maestro/conf/dataset/pastis_hd.py`: s2 has 10 bands, `norm_fac=10000.0`
  (raw reflectance / 10000, *not* our mean/std normalisation), 16 dates
  (`num_dates=16`), patch size 2. pastis_seg has 19 classes, void = 19.
- `maestro/dataset/dataset.py:preprocess_raster`: the T dates are split into
  16 groups (bins) and one date per group is used (random in training,
  fixed at test time). Reproduce the test-time rule exactly.
- The batch is a dict keyed by modality name ("s2") plus "<name>_dates".
  Copy the shape conventions from `maestro/train/model.py` and
  `maestro/train/base.py:probe_or_finetune_step`.

So: un-normalise x with the fold's mean/std (NORM_S2_patch.json), divide by
10000, pick 16 dates as MAESTRO does, cut windows, run, stitch.
"""

import torch

WINDOW = 16
STEP = 8


def stitch(run_window, x, n_classes):
    """Slide `run_window` over the patch and average overlapping answers.

    run_window(x_win) -> (B, n_classes, WINDOW, WINDOW) logits.
    Probabilities are averaged, then turned back into logits.
    """
    b, _, _, h, w = x.shape
    acc = x.new_zeros((b, n_classes, h, w), dtype=torch.float32)
    hits = x.new_zeros((1, 1, h, w), dtype=torch.float32)
    starts = list(range(0, h - WINDOW + 1, STEP))
    for top in starts:
        for left in starts:
            win = x[..., top : top + WINDOW, left : left + WINDOW]
            probs = torch.softmax(run_window(win).float(), dim=1)
            acc[..., top : top + WINDOW, left : left + WINDOW] += probs
            hits[..., top : top + WINDOW, left : left + WINDOW] += 1
    return torch.log((acc / hits).clamp_min(1e-6))


def load(arg, fold, device):
    """arg = MAESTRO experiment folder holding the fine-tuned checkpoint."""
    raise NotImplementedError(
        "The MAESTRO adapter is not finished: it must be completed against the "
        "real MAESTRO code on Kaggle. See the docstring of {}.".format(__file__)
    )
