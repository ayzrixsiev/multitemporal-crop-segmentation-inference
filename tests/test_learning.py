"""The training additions: random dates, teacher loss, scores, traffic lights."""

import numpy as np
import torch
import torch.nn as nn

from src.learning.distill import DistillLoss
from src.learning.metrics import confusion_matrix_analysis
from src.learning.temporal import day_offset, subsample_batch
from webapp.inference import check_status
from webapp.telemetry import percentile


def _year(n_real, n_total):
    """One patch whose date i is filled with the number i + 1; the rest is padding."""
    x = torch.zeros(1, n_total, 1, 2, 2)
    for i in range(n_real):
        x[0, i] = i + 1
    dates = torch.zeros(1, n_total, dtype=torch.long)
    dates[0, :n_real] = torch.arange(n_real) * 10 + 5
    return x, dates


def test_random_dates_are_real_sorted_and_matched():
    x, dates = _year(n_real=12, n_total=20)
    small, small_dates = subsample_batch(x, dates, 4, 4, generator=torch.Generator().manual_seed(3))
    picked = small[0, :, 0, 0, 0]
    assert small.shape[1] == 4
    assert (picked > 0).all(), "a padded date was picked"
    assert (small_dates[0, 1:] > small_dates[0, :-1]).all(), "dates are out of order"
    assert torch.equal(small_dates[0], (picked.long() - 1) * 10 + 5), "image and date no longer match"


def test_random_dates_repeat_with_the_same_seed():
    x, dates = _year(12, 12)
    a = subsample_batch(x, dates, 2, 8, generator=torch.Generator().manual_seed(7))
    b = subsample_batch(x, dates, 2, 8, generator=torch.Generator().manual_seed(7))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_day_offset_counts_from_september():
    assert day_offset("2018-09-01") == 0
    assert day_offset("2018-10-01") == 30


def test_teacher_loss_is_zero_when_student_agrees():
    logits = torch.randn(2, 20, 4, 4)
    target = torch.randint(0, 19, (2, 4, 4))
    loss = DistillLoss(nn.CrossEntropyLoss(), weight=1.0, temp=2.0)
    assert loss(logits, target, logits.clone()).abs() < 1e-5
    assert loss(logits, target, torch.randn(2, 20, 4, 4)) > 0.01


def test_teacher_loss_ignores_void_pixels():
    target = torch.full((1, 4, 4), 19)
    loss = DistillLoss(nn.CrossEntropyLoss(), weight=1.0, temp=2.0)
    assert loss(torch.randn(1, 20, 4, 4), target, torch.randn(1, 20, 4, 4)) == 0


def test_iou_by_hand():
    # 10 real wheat pixels, 8 found; 2 corn pixels called wheat. IoU = 8 / 12.
    per_class, overall = confusion_matrix_analysis(np.array([[8, 2], [2, 8]]))
    assert np.isclose(per_class["0"]["IoU"], 8 / 12)
    assert np.isclose(overall["Accuracy"], 0.8)


def test_traffic_light():
    assert check_status(declared=3, top=3, plausible_list=[3]) == "green"
    assert check_status(declared=5, top=3, plausible_list=[3, 5]) == "amber"
    assert check_status(declared=7, top=3, plausible_list=[3, 5]) == "red"


def test_percentile():
    assert percentile([], 95) is None
    assert percentile([4, 1, 3, 2], 50) == 2
    assert percentile(list(range(1, 101)), 95) == 95
