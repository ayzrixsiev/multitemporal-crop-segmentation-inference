"""
Main script for panoptic experiments
Author: Vivien Sainte Fare Garnot (github/VSainteuf)
License: MIT

the second, harder task. train_semantic.py answers "which crop is this pixel?".
this script also answers "which field does this pixel belong to?", so two wheat fields
next to each other come out as two fields and not as one big wheat area:

    semantic:   W W W W        panoptic:   W1 W1 | W2 W2
                W W W W                    W1 W1 | W2 W2

how the model (U-TAE + PaPs) does it, in order:
    1. U-TAE turns the year of images into one feature map, same as in the semantic task
    2. heatmap: every field center should glow, every other pixel should stay dark
    3. each bright spot becomes one field candidate
    4. for each candidate it predicts a box size, a small 16x16 shape and the crop
    5. candidates are drawn from the most to the least confident, overlaps are dropped

what it learns from (INSTANCE_ANNOTATIONS in PASTIS, read by src/dataset.py):
    HEATMAP   the glowing centers                        -> step 2
    ZONES     which field each pixel belongs to, so one center per field is trained -> step 3
    INSTANCES the exact pixels of each field             -> step 4 (size and shape)
    TARGET    the crop                                   -> step 4 (crop)

the four losses are named after the same steps: center, size, shape, class.

Differences from upstream, each marked "not upstream" where it happens:
    - the confidence threshold is tuned on the whole validation fold (upstream overwrites
      its records every batch, so it tunes on the last batch only)
    - the last epoch is always validated (upstream first validates after epoch 65, so a
      shorter run never saves a model and crashes when it starts testing)
    - the full test fold is scored, in a fixed order
    - --num_workers is also used for the training set
    - --resume, --init_from, and results go to ./results_panoptic
"""

import argparse
import json
import os
import pprint
import time

import numpy as np
import torch
import torch.utils.data as data

from src import model_utils
from src.dataset import Pastis_Dataset
from src.learning.meters import AverageValueMeter
from src.learning.weight_init import weight_init
from src.panoptic.metrics import PanopticMeter
from src.panoptic.paps_loss import PaPsLoss
from src.utils import pad_collate, get_ntrainparams

parser = argparse.ArgumentParser()
# PaPs Parameters
## Architecture Hyperparameters
parser.add_argument("--shape_size", default=16, type=int, help="Shape size for PaPs")
parser.add_argument(
    "--no_mask_conv",
    dest="mask_conv",
    action="store_false",
    help="With this flag no residual CNN is used after combination of global saliency and local shape.",
)
parser.add_argument(
    "--backbone",
    default="utae",
    type=str,
    help="Backbone encoder for PaPs (utae or uconvlstm)",
)

## Losses & metrics
parser.add_argument(
    "--l_center", default=1, type=float, help="Coefficient for centerness loss"
)
parser.add_argument("--l_size", default=1, type=float, help="Coefficient for size loss")
parser.add_argument(
    "--l_shape", default=1, type=float, help="Coefficient for shape loss"
)
parser.add_argument(
    "--l_class", default=1, type=float, help="Coefficient for class loss"
)
parser.add_argument(
    "--beta", default=4, type=float, help="Beta parameter for centerness loss"
)
parser.add_argument(
    "--no_autotune",
    dest="autotune",
    action="store_false",
    help="If this flag is used the confidence threshold for the pseudo-nms will NOT be tuned automatically on the validation set",
)
parser.add_argument(
    "--no_supmax",
    dest="supmax",
    action="store_false",
    help="If this flag is used, ALL local maxima are supervised (and not just the more confident center per ground truth object)",
)
parser.add_argument(
    "--warmup",
    default=5,
    type=int,
    help="Number of epochs to do with only the centerness loss as supervision.",
)
parser.add_argument(
    "--val_metrics_only",
    dest="val_metrics_only",
    action="store_true",
    help="If true, panoptic metrics are computed only on validation and test epochs.",
)
parser.add_argument(
    "--val_every",
    default=5,
    type=int,
    help="Interval in epochs between two validation steps.",
)
parser.add_argument(
    "--val_after",
    default=65,
    type=int,
    help="Do validation only after that many epochs.",
)

## Thresholds
parser.add_argument(
    "--min_remain",
    default=0.5,
    type=float,
    help="Minimum remain fraction for the pseudo-nms.",
)
parser.add_argument(
    "--mask_threshold",
    default=0.4,
    type=float,
    help="Binary threshold for instancce masks.",
)
parser.add_argument(
    "--min_confidence",
    default=0.2,
    type=float,
    help="Minimum confidence for the pseudo-nms (tuned automatically by default)",
)
## U-TAE Hyperparameters
parser.add_argument("--encoder_widths", default="[64,64,64,128]", type=str)
parser.add_argument("--decoder_widths", default="[32,32,64,128]", type=str)
parser.add_argument("--out_conv", default="[32, 20]")
parser.add_argument("--str_conv_k", default=4, type=int)
parser.add_argument("--str_conv_s", default=2, type=int)
parser.add_argument("--str_conv_p", default=1, type=int)
parser.add_argument("--agg_mode", default="att_group", type=str)
parser.add_argument("--encoder_norm", default="group", type=str)
parser.add_argument("--n_head", default=16, type=int)
parser.add_argument("--d_model", default=256, type=int)
parser.add_argument("--d_k", default=4, type=int)

## Training parameters
parser.add_argument("--epochs", default=100, type=int, help="Number of epochs per fold")
parser.add_argument("--batch_size", default=4, type=int, help="Batch size")
parser.add_argument("--lr", default=0.01, type=float, help="Learning rate")
parser.add_argument(
    "--mono_date",
    default=None,
    type=str,
    help="If one date is specified, model is training on a single date.",
)
parser.add_argument("--ref_date", default="2018-09-01", type=str)
parser.add_argument(
    "--fold",
    default=None,
    type=int,
    help="Do only one of the five fold (between 1 and 5)",
)
parser.add_argument("--void_label", default=19, type=int)
parser.add_argument("--background_label", default=0, type=int)
parser.add_argument("--num_classes", default=20, type=int)
parser.add_argument("--pad_value", default=0, type=float)
parser.add_argument("--padding_mode", default="reflect", type=str)

# Set-up parameters
parser.add_argument(
    "--dataset_folder",
    default="",
    type=str,
    help="Path to the PASTIS folder.",
)
parser.add_argument(
    "--res_dir",
    # not upstream: ./results holds the semantic run, its conf.json would be overwritten
    default="./results_panoptic",
    help="Path to the folder where the results should be stored",
)
parser.add_argument(
    "--num_workers", default=4, type=int, help="Number of data loading workers"
)
parser.add_argument("--rdm_seed", default=1, type=int, help="Random seed")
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
parser.add_argument(
    "--cache",
    dest="cache",
    action="store_true",
    help="If specified, the whole dataset is kept in RAM",
)

parser.add_argument(
    "--resume",
    action="store_true",
    help="Not upstream. Continue from last.pth.tar if it exists.",
)
parser.add_argument(
    "--init_from",
    default=None,
    type=str,
    help="Not upstream. model.pth.tar of a finished semantic run. Its U-TAE weights are "
    "the starting point, so the model already knows the crops before it learns the fields.",
)

list_args = ["encoder_widths", "decoder_widths", "out_conv"]

parser.set_defaults(
    cache=False, mask_conv=True, supmax=True, autotune=True, val_metrics_only=False
)


def iterate(
    model,
    data_loader,
    criterion,
    config,
    optimizer=None,
    mode="train",
    device=None,
    compute_metrics=True,
    heatmap_only=False,
    autotune=False,
):
    loss_meter = AverageValueMeter()
    loss_center_meter = AverageValueMeter()
    loss_size_meter = AverageValueMeter()
    loss_shape_meter = AverageValueMeter()
    loss_class_meter = AverageValueMeter()

    if compute_metrics:
        pano_meter = PanopticMeter(
            num_classes=config.num_classes, void_label=config.void_label
        )

    # not upstream: keep the records of every batch, see tune_threshold below
    all_confidences, all_ious = [], []

    t_start = time.time()
    for i, batch in enumerate(data_loader):
        if device is not None:
            batch = recursive_todevice(batch, device)
        (x, dates), y = batch

        if mode != "train":
            with torch.no_grad():
                predictions = model(
                    x,
                    batch_positions=dates,
                    pseudo_nms=compute_metrics,
                    heatmap_only=heatmap_only,
                )
        else:
            zones = y[:, :, :, 2] if config.supmax else None
            optimizer.zero_grad()
            predictions = model(
                x,
                batch_positions=dates,
                pseudo_nms=compute_metrics,
                zones=zones,
                heatmap_only=heatmap_only,
            )
        loss = criterion(predictions, y, heatmap_only=heatmap_only)

        if mode == "train":
            loss.backward()
            optimizer.step()

        if autotune and criterion.predicted_confidences is not None:
            all_confidences.append(criterion.predicted_confidences.detach().cpu())
            all_ious.append(criterion.achieved_ious.detach().cpu())
            criterion.predicted_confidences = criterion.achieved_ious = None

        if compute_metrics:
            pano_meter.add(predictions, y)

        ce, si, sh, cl = criterion.value
        loss_center_meter.add(ce)
        loss_size_meter.add(si)
        loss_shape_meter.add(sh)
        loss_class_meter.add(cl)
        loss_meter.add(float(loss.item()))

        if (i + 1) % config.display_step == 0:
            if compute_metrics:
                sq, rq, pq = pano_meter.value()
                print(
                    "Step [{}/{}], Loss: {:.4f}, SQ {:.1f},  RQ {:.1f}  , PQ {:.1f}".format(
                        i + 1,
                        len(data_loader),
                        loss_meter.value()[0],
                        sq * 100,
                        rq * 100,
                        pq * 100,
                    )
                )
            else:
                print(
                    "Step [{}/{}], Loss: {:.4f} ".format(
                        i + 1, len(data_loader), loss_meter.value()[0]
                    )
                )

    if autotune and all_confidences:
        thrsh = float(tune_threshold(torch.cat(all_confidences), torch.cat(all_ious)))
        model.min_confidence = torch.tensor(
            [thrsh], device=next(model.parameters()).device
        )
        config.min_confidence = thrsh

    t_end = time.time()
    total_time = t_end - t_start
    print("Epoch time : {:.1f}s".format(total_time))

    metrics = {
        "{}_loss".format(mode): loss_meter.value()[0],
        "{}_center_loss".format(mode): loss_center_meter.value()[0],
        "{}_size_loss".format(mode): loss_size_meter.value()[0],
        "{}_shape_loss".format(mode): loss_shape_meter.value()[0],
        "{}_class_loss".format(mode): loss_class_meter.value()[0],
        "{}_epoch_time".format(mode): total_time,
    }
    if compute_metrics:
        SQ, RQ, PQ = pano_meter.value()
        metrics.update(
            {
                "{}_SQ".format(mode): float(SQ),
                "{}_RQ".format(mode): float(RQ),
                "{}_PQ".format(mode): float(PQ),
            }
        )
    if mode == "test":
        return metrics, pano_meter.get_table()
    else:
        return metrics


def recursive_todevice(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    elif isinstance(x, dict):
        return {k: recursive_todevice(v, device) for k, v in x.items()}
    else:
        return [recursive_todevice(c, device) for c in x]


def prepare_output(config):
    os.makedirs(config.res_dir, exist_ok=True)
    for fold in range(1, 6):
        os.makedirs(os.path.join(config.res_dir, "Fold_{}".format(fold)), exist_ok=True)


def checkpoint(fold, log, config):
    with open(
        os.path.join(config.res_dir, "Fold_{}".format(fold), "trainlog.json"), "w"
    ) as outfile:
        json.dump(log, outfile, indent=4)


def save_checkpoint_last(fold, epoch, best_pq, model, optimizer, scheduler, config):
    """
    Not upstream. Same idea as in train_semantic.py: model.pth.tar is the best epoch (for
    testing), last.pth.tar is the latest epoch (for continuing a stopped run).
    """
    torch.save(
        {
            "epoch": epoch,
            "best_pq": best_pq,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
        },
        os.path.join(config.res_dir, "Fold_{}".format(fold), "last.pth.tar"),
    )


def resume_from(fold, model, optimizer, scheduler, config):
    """Not upstream. Returns (last finished epoch, best PQ so far, trainlog)."""
    fold_dir = os.path.join(config.res_dir, "Fold_{}".format(fold))
    last_path = os.path.join(fold_dir, "last.pth.tar")
    log_path = os.path.join(fold_dir, "trainlog.json")
    if not (os.path.exists(last_path) and os.path.exists(log_path)):
        print("Nothing to resume in {}, starting from scratch.".format(fold_dir))
        return 0, -1.0, {}

    state = torch.load(last_path, map_location="cpu")
    model.load_state_dict(state["state_dict"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    with open(log_path) as file:
        trainlog = {int(k): v for k, v in json.load(file).items()}
    print("Resuming after epoch {}".format(state["epoch"]))
    return state["epoch"], state["best_pq"], trainlog


def save_results(fold, metrics, table, config):
    with open(
        os.path.join(config.res_dir, "Fold_{}".format(fold), "test_metrics.json"), "w"
    ) as outfile:
        json.dump(metrics, outfile, indent=4)
    np.save(os.path.join(config.res_dir, "Fold_{}".format(fold), "test_tables"), table)


def tune_threshold(confidences, target):
    t = target.squeeze()
    t = t > 0.5
    p = confidences.squeeze()
    best_score = 0
    best_threshold = 0
    print("Tuning confidence threshold . . . ")
    for ct in np.arange(0, 1, 0.01):
        TP = ((p > ct) * t).sum()
        FP = ((p > ct) * (~t)).sum()
        FN = ((p < ct) * t).sum()
        score = TP / (TP + 0.5 * (FP + FN))
        if score > best_score:
            best_threshold = ct
            best_score = score

    print(
        "Best F-Score : {:.2f} / Threshold : {:.2f}".format(best_score, best_threshold)
    )
    return best_threshold


def main(config):
    # not upstream: during the warm-up only the heatmap is trained, so a run that ends
    # inside it has no fields to score
    if config.epochs <= max(config.warmup, 0):
        raise ValueError("--epochs must be larger than --warmup.")

    np.random.seed(config.rdm_seed)
    torch.manual_seed(config.rdm_seed)
    prepare_output(config)

    device = torch.device(config.device)

    fold_sequence = [
        [[1, 2, 3], [4], [5]],
        [[2, 3, 4], [5], [1]],
        [[3, 4, 5], [1], [2]],
        [[4, 5, 1], [2], [3]],
        [[5, 1, 2], [3], [4]],
    ]

    fold_sequence = (
        fold_sequence if config.fold is None else [fold_sequence[config.fold - 1]]
    )

    for fold, (train_folds, val_fold, test_fold) in enumerate(fold_sequence):
        if config.fold is not None:
            fold = config.fold - 1  # Quick fix to launch different folds simultaneously
        dt_args = dict(
            folder=config.dataset_folder,
            norm=True,
            reference_date=config.ref_date,
            mono_date=config.mono_date,
            target="instance",
        )
        dt_train = Pastis_Dataset(**dt_args, cache=config.cache, folds=train_folds)
        dt_val = Pastis_Dataset(**dt_args, folds=val_fold)
        dt_test = Pastis_Dataset(**dt_args, folds=test_fold)

        collate_fn = lambda x: pad_collate(x, pad_value=config.pad_value)
        train_loader = data.DataLoader(
            dt_train,
            batch_size=config.batch_size,
            shuffle=True,
            drop_last=True,
            collate_fn=collate_fn,
            num_workers=config.num_workers,  # not upstream
        )
        val_loader = data.DataLoader(
            dt_val,
            batch_size=config.batch_size,
            shuffle=False,  # not upstream: every patch, always in the same order
            drop_last=False,
            collate_fn=collate_fn,
            num_workers=config.num_workers,
        )
        test_loader = data.DataLoader(
            dt_test,
            batch_size=config.batch_size,
            shuffle=False,  # not upstream: every patch, always in the same order
            drop_last=False,
            collate_fn=collate_fn,
            num_workers=config.num_workers,
        )

        print(
            "Train {}, Val {}, Test {}".format(len(dt_train), len(dt_val), len(dt_test))
        )

        model = model_utils.get_model(config, mode="panoptic")

        config.N_params = get_ntrainparams(model)
        with open(os.path.join(config.res_dir, "conf.json"), "w") as file:
            file.write(json.dumps(vars(config), indent=4))
        print(model)
        print("TOTAL TRAINABLE PARAMETERS :", config.N_params)
        print("Trainable layers:")
        for name, p in model.named_parameters():
            if p.requires_grad:
                print(name)

        model = model.to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer=optimizer, milestones=[60, 80], gamma=0.3
        )

        model.apply(weight_init)
        if config.init_from:
            # not upstream: start from the crop knowledge of the semantic run
            state = torch.load(config.init_from, map_location=device)["state_dict"]
            model.encoder.load_state_dict(state)
            print("U-TAE starts from", config.init_from)

        trainlog = {}
        start_epoch = 0
        best_pq = -1.0
        if config.resume:
            start_epoch, best_pq, trainlog = resume_from(
                fold + 1, model, optimizer, scheduler, config
            )

        criterion = PaPsLoss(
            l_center=config.l_center,
            l_size=config.l_size,
            l_shape=config.l_shape,
            l_class=config.l_class,
            beta=config.beta,
            void_label=config.void_label,
        )

        for epoch in range(start_epoch + 1, config.epochs + 1):
            print("EPOCH {}/{}".format(epoch, config.epochs))
            heatmap_only = epoch - 1 < config.warmup if config.warmup > 0 else False
            model.train()
            train_metrics = iterate(
                model,
                data_loader=train_loader,
                criterion=criterion,
                config=config,
                optimizer=optimizer,
                mode="train",
                device=device,
                compute_metrics=epoch > config.warmup and not config.val_metrics_only,
                heatmap_only=heatmap_only,
            )

            trainlog[epoch] = {**train_metrics}
            scheduler.step()
            if (
                epoch > config.warmup
                and epoch % config.val_every == 0
                and epoch > config.val_after
            ) or epoch == config.epochs:  # not upstream: always validate the last epoch
                print("Validation . . . ")
                model.eval()
                val_metrics = iterate(
                    model,
                    data_loader=val_loader,
                    criterion=criterion,
                    config=config,
                    optimizer=optimizer,
                    mode="val",
                    device=device,
                    compute_metrics=epoch > config.warmup,
                    heatmap_only=heatmap_only,
                    autotune=config.autotune,
                )
                trainlog[epoch].update(val_metrics)
                # not upstream: nan (no field at all yet) counts as 0, so a model is saved
                val_pq = float(np.nan_to_num(val_metrics["val_PQ"]))
                print("Validation PQ {:.1f}".format(100 * val_pq))
                if val_pq > best_pq:
                    torch.save(
                        {
                            "epoch": epoch,
                            "state_dict": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                        },
                        os.path.join(
                            config.res_dir, "Fold_{}".format(fold + 1), "model.pth.tar"
                        ),
                    )
                    best_pq = val_pq
            checkpoint(fold + 1, trainlog, config)
            save_checkpoint_last(
                fold + 1, epoch, best_pq, model, optimizer, scheduler, config
            )

        print("Testing best epoch . . .")
        model.load_state_dict(
            torch.load(
                os.path.join(
                    config.res_dir, "Fold_{}".format(fold + 1), "model.pth.tar"
                ),
                map_location=device,
            )["state_dict"]
        )
        model.eval()
        test_metrics, tables = iterate(
            model,
            data_loader=test_loader,
            criterion=criterion,
            config=config,
            optimizer=None,
            mode="test",
            device=device,
        )
        print(
            "Test SQ {:.1f}, RQ {:.1f}, PQ {:.1f}".format(
                *(100 * test_metrics["test_" + k] for k in ("SQ", "RQ", "PQ"))
            )
        )
        save_results(fold + 1, test_metrics, tables, config)


if __name__ == "__main__":
    config = parser.parse_args()
    for k, v in vars(config).items():
        if k in list_args and v is not None:
            v = v.replace("[", "")
            v = v.replace("]", "")
            config.__setattr__(k, list(map(int, v.split(","))))

    pprint.pprint(config)
    main(config)
