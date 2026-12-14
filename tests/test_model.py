"""The network and the data path: the shape contract, padding, repeatability."""

import os

import numpy as np
import torch

from src import utils
from tests.conftest import DEMO_SAMPLES, TEST_PATCH
from webapp import inference


def test_size_matches_the_paper(bundle):
    assert utils.get_ntrainparams(bundle.model) == 1_087_260


def test_a_year_goes_in_and_one_map_comes_out(bundle):
    x = torch.randn(2, 5, 10, 64, 64)
    dates = torch.tensor([[10, 50, 90, 130, 170]] * 2)
    with torch.no_grad():
        logits, att = bundle.model(x, batch_positions=dates, return_att=True)
    assert logits.shape == (2, 20, 64, 64)
    assert att.shape[:3] == (16, 2, 5)  # heads, batch, dates


def test_collate_fills_the_shorter_year_with_zeros():
    batch = [(torch.ones(3, 10, 8, 8), torch.arange(3)), (torch.ones(5, 10, 8, 8), torch.arange(5))]
    x, dates = utils.pad_collate(batch, pad_value=0)
    assert x.shape == (2, 5, 10, 8, 8)
    assert dates.shape == (2, 5)
    assert (x[0, 3:] == 0).all() and (x[0, :3] == 1).all()


def test_empty_padding_dates_get_no_attention(bundle):
    """The padding rule: the model must never look at an all-zero date.

    The final map can still move a little when padding is added. That comes from
    upstream's LTAE2d.in_norm, a GroupNorm that averages over all dates, padded
    ones included. The published model was trained that way, so it is kept.
    """
    x = torch.randn(1, 4, 10, 64, 64)
    dates = torch.tensor([[10, 60, 110, 160]])
    x_pad = torch.cat([x, torch.zeros(1, 3, 10, 64, 64)], dim=1)
    dates_pad = torch.cat([dates, torch.zeros(1, 3, dtype=torch.long)], dim=1)
    with torch.no_grad():
        _, att = bundle.model(x_pad, batch_positions=dates_pad, return_att=True)
    assert att[:, :, 4:].abs().max() < 1e-6
    assert torch.allclose(att[:, :, :4].sum(dim=2), torch.ones(()), atol=1e-4)


def test_same_patch_gives_the_same_answer_twice(bundle):
    path = os.path.join(DEMO_SAMPLES, TEST_PATCH)
    first, maps_a = inference.predict(bundle, inference.load_sample(path))
    second, maps_b = inference.predict(bundle, inference.load_sample(path))
    assert maps_a["pred"] == maps_b["pred"]
    assert first["overall"] == second["overall"]


def test_trained_model_still_reads_the_held_out_patch(bundle):
    """Catches silent damage: wrong weights, wrong band order, wrong scaling."""
    sample = inference.load_sample(os.path.join(DEMO_SAMPLES, TEST_PATCH))
    x = torch.from_numpy(sample.normalised()).float().unsqueeze(0)
    with torch.no_grad():
        pred = bundle.model(x, batch_positions=torch.from_numpy(sample.dates)[None]).argmax(1)[0].numpy()
    scored = sample.target != 19
    assert np.mean(pred[scored] == sample.target[scored]) > 0.80
