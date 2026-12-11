"""
Script for semantic inference with pre-trained models
Author: Vivien Sainte Fare Garnot (github/VSainteuf)
License: MIT
"""

import argparse
import json
import os
import pickle as pkl
import pprint

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data

from src import utils, model_utils
from src.dataset import Pastis_Dataset
from src.learning.temporal import DateSelect

from train_semantic import iterate, overall_performance, save_results, prepare_output

parser = argparse.ArgumentParser()
# model parameters
parser.add_argument(
    "--weight_folder",
    type=str,
    default="",
    help="Path to the main folder containing the pre-trained weights",
)
parser.add_argument(
    "--dataset_folder",
    default="",
    type=str,
    help="Path to the folder where the results are saved.",
)
parser.add_argument(
    "--res_dir",
    default="./inference_utae",
    type=str,
    help="Path to directory where results are written.",
)
parser.add_argument(
    "--num_workers", default=8, type=int, help="Number of data loading workers"
)
parser.add_argument(
    "--fold",
    default=None,
    type=int,
    help="Do only one of the five fold (between 1 and 5)",
)
parser.add_argument(
    "--device",
    default="cuda",
    type=str,
    help="Name of device to use for tensor computations (cuda/cpu)",
)
parser.add_argument(
    "--display_step",
    default=50,
    type=int,
    help="Interval in batches between display of training metrics",
)
# Not upstream: robustness tests. Results go to test_metrics_<tag>.json so the
# full-year test_metrics.json is never overwritten.
parser.add_argument(
    "--n_dates", default=None, type=int,
    help="Not upstream. Keep only K dates per patch, chosen repeatably.",
)
parser.add_argument(
    "--date_seed", default=0, type=int,
    help="Not upstream. Which repeatable choice of --n_dates dates.",
)
parser.add_argument(
    "--until", default=None, type=str,
    help="Not upstream. Keep only dates on or before YYYY-MM-DD (early season).",
)


def main(config):
    fold_sequence = [
        [[1, 2, 3], [4], [5]],
        [[2, 3, 4], [5], [1]],
        [[3, 4, 5], [1], [2]],
        [[4, 5, 1], [2], [3]],
        [[5, 1, 2], [3], [4]],
    ]

    np.random.seed(config.rdm_seed)
    torch.manual_seed(config.rdm_seed)
    device = torch.device(config.device)
    prepare_output(config)

    model = model_utils.get_model(config, mode="semantic")
    model = model.to(device)

    config.N_params = utils.get_ntrainparams(model)
    print(model)
    print("TOTAL TRAINABLE PARAMETERS :", config.N_params)

    fold_sequence = (
        fold_sequence if config.fold is None else [fold_sequence[config.fold - 1]]
    )
    for fold, (train_folds, val_fold, test_fold) in enumerate(fold_sequence):
        if config.fold is not None:
            fold = config.fold - 1

        # Dataset definition
        dt_test = Pastis_Dataset(
            folder=config.dataset_folder,
            norm=True,
            reference_date=config.ref_date,
            mono_date=config.mono_date,
            target="semantic",
            sats=["S2"],
            folds=test_fold,
        )
        # Not upstream. See --n_dates / --until.
        tag = date_tag(config)
        if tag:
            dt_test = DateSelect(
                dt_test,
                n_dates=config.n_dates,
                until=config.until,
                seed=config.date_seed,
                reference_date=config.ref_date,
            )
            print("Robustness test '{}'".format(tag))
        collate_fn = lambda x: utils.pad_collate(x, pad_value=config.pad_value)
        test_loader = data.DataLoader(
            dt_test,
            batch_size=config.batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
            num_workers=config.num_workers,
        )

        # load weights
        sd = torch.load(
            os.path.join(
                config.weight_folder, "Fold_{}".format(fold + 1), "model.pth.tar"
            ),
            map_location=device,
        )
        model.load_state_dict(sd["state_dict"])

        # loss
        weights = torch.ones(config.num_classes, device=device).float()
        weights[config.ignore_index] = 0
        criterion = nn.CrossEntropyLoss(weight=weights)

        # inference
        print("Testing . . .")
        model.eval()
        test_metrics, conf_mat = iterate(
            model,
            data_loader=test_loader,
            criterion=criterion,
            config=config,
            optimizer=None,
            mode="test",
            device=device,
        )
        print(
            "Loss {:.4f},  Acc {:.2f},  IoU {:.4f}".format(
                test_metrics["test_loss"],
                test_metrics["test_accuracy"],
                test_metrics["test_IoU"],
            )
        )
        if tag:
            save_tagged(fold + 1, tag, test_metrics, conf_mat, config)
        else:
            save_results(fold + 1, test_metrics, conf_mat, config)

    if config.fold is None and not date_tag(config):
        overall_performance(config)


def date_tag(config):
    """Not upstream. 'k8_s0', 'until2019-06-01', both joined, or '' for the full year."""
    parts = []
    if config.until:
        parts.append("until{}".format(config.until))
    if config.n_dates:
        parts.append("k{}_s{}".format(config.n_dates, config.date_seed))
    return "_".join(parts)


def save_tagged(fold, tag, metrics, conf_mat, config):
    """Not upstream. Like save_results, but under a tag, so nothing is overwritten."""
    fold_dir = os.path.join(config.res_dir, "Fold_{}".format(fold))
    metrics = dict(metrics, n_dates=config.n_dates, date_seed=config.date_seed, until=config.until)
    with open(os.path.join(fold_dir, "test_metrics_{}.json".format(tag)), "w") as fh:
        json.dump(metrics, fh, indent=4)
    if torch.is_tensor(conf_mat):
        conf_mat = conf_mat.cpu().numpy()
    with open(os.path.join(fold_dir, "conf_mat_{}.pkl".format(tag)), "wb") as fh:
        pkl.dump(conf_mat, fh)


if __name__ == "__main__":
    test_config = parser.parse_args()

    with open(os.path.join(test_config.weight_folder, "conf.json")) as file:
        model_config = json.loads(file.read())

    config = {**model_config, **vars(test_config)}
    config = argparse.Namespace(**config)
    config.fold = test_config.fold

    pprint.pprint(config)
    main(config)
