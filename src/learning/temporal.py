"""
Choosing which dates the model sees. Not upstream.

Two jobs, one idea: a year of Sentinel-2 images is ~33-61 dates, but a model
that only works with all of them is fragile (clouds, an early-season map, a
satellite outage). So:

- `subsample_batch` (training): every sample in a batch keeps a random,
  sorted handful of its own dates. Used by `--temporal_subsample K_MIN K_MAX`.
  This is the trick shared by MAESTRO (WACV 2026, one random date per time
  bin), PTAViT3D (RSE 2026, eight random dates per pixel) and TEA (2026,
  random sub-sequences for the student).

- `DateSelect` (testing): a dataset wrapper that keeps K dates chosen
  *repeatably* from the patch id, or only the dates up to a calendar day.
  Used by `test_semantic.py --n_dates K` and `--until YYYY-MM-DD`.

Small example, one patch with 6 dates, K = 3:

    dates seen:   [ 12,  40,  71, 103, 150, 199 ]
    random pick:          ^    ^              ^
    kept, sorted: [ 40,  71, 199 ]

Padded frames (all zeros, added by `pad_collate`) are never picked, and the
output is re-padded with zeros, so `UTAE.forward`'s pad mask still works.
"""

from datetime import datetime

import numpy as np
import torch
import torch.utils.data as tdata


def valid_frames(x, pad_value=0):
    """(B, T) bool: True where a frame is real, False where it is padding.

    Same rule as `UTAE.forward`: a frame is padding when every value in it
    equals pad_value.
    """
    return ~(x == pad_value).all(dim=-1).all(dim=-1).all(dim=-1)


def subsample_batch(x, dates, k_min, k_max, pad_value=0, generator=None):
    """Keep a random, sorted subset of each sample's real dates.

    x:     (B, T, C, H, W) padded batch
    dates: (B, T) day offsets, 0 on padded frames
    Each sample independently draws K uniformly in [k_min, k_max], capped at
    the number of real dates it has. Returns (x_small, dates_small) padded to
    the largest K drawn in this batch.
    """
    valid = valid_frames(x, pad_value)
    b, _, c, h, w = x.shape
    picks = []
    for i in range(b):
        idx = torch.nonzero(valid[i], as_tuple=False).flatten()
        n = idx.numel()
        hi = min(k_max, n)
        lo = min(k_min, hi)
        k = int(torch.randint(lo, hi + 1, (1,), generator=generator).item())
        order = torch.randperm(n, generator=generator)[:k].to(idx.device)
        picks.append(torch.sort(idx[order]).values)

    t_new = max(p.numel() for p in picks)
    out = x.new_full((b, t_new, c, h, w), pad_value)
    out_dates = dates.new_zeros((b, t_new))
    for i, p in enumerate(picks):
        out[i, : p.numel()] = x[i, p]
        out_dates[i, : p.numel()] = dates[i, p]
    return out, out_dates


def day_offset(day, reference_date="2018-09-01"):
    """'2019-06-01' -> days after reference_date, the unit the dataset uses."""
    ref = datetime(*map(int, reference_date.split("-")))
    return (datetime(*map(int, day.split("-"))) - ref).days


def base_dataset(dataset):
    """Walk through wrapper datasets down to the one holding `id_patches`."""
    while not hasattr(dataset, "id_patches") and hasattr(dataset, "dataset"):
        dataset = dataset.dataset
    return dataset


class DateSelect(tdata.Dataset):
    """
    Not upstream. Test-time wrapper: show the model fewer dates.

    - n_dates=K keeps K dates, chosen from the patch id and `seed`, so the
      same patch always loses the same dates and two models can be compared
      on exactly the same reduced input.
    - until='YYYY-MM-DD' keeps only dates on or before that day ("what did
      we know on 1 June?").
    Both may be combined; `until` is applied first.
    """

    def __init__(self, dataset, n_dates=None, until=None, seed=0, reference_date="2018-09-01"):
        super(DateSelect, self).__init__()
        self.dataset = dataset
        self.n_dates = n_dates
        self.seed = seed
        self.until = day_offset(until, reference_date) if until else None
        self.id_patches = base_dataset(dataset).id_patches

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        (data, dates), target = self.dataset[item]
        if not torch.is_tensor(data):
            raise NotImplementedError("DateSelect expects a single-satellite sample.")
        keep = torch.arange(dates.shape[0])
        if self.until is not None:
            keep = keep[dates[keep] <= self.until]
            if keep.numel() == 0:  # nothing before the cut: keep the first date
                keep = torch.arange(1)
        if self.n_dates is not None and keep.numel() > self.n_dates:
            rng = np.random.default_rng(self.seed * 1_000_003 + int(self.id_patches[item]))
            chosen = np.sort(rng.choice(keep.numel(), self.n_dates, replace=False))
            keep = keep[torch.from_numpy(chosen)]
        return (data[keep], dates[keep]), target
