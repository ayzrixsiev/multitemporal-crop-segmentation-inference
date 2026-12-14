"""
Draws what PASTIS gives for one square, and what our model finds in it.

    python tools/show_panels.py --dataset_folder <PASTIS> --patch 10000
    python tools/show_panels.py --dataset_folder <PASTIS> --patch 10000 \\
        --weight_folder results_panoptic --fold 1

Top row, the labels:
    1 Satellite photo   one clear date out of the year
    2 Crop types        TARGET: the crop of every pixel
    3 Parcel IDs        ParcelIDs: the field's number in the farm register (drawn only,
                        the model never sees it)
    4 Fields            INSTANCES: the fields counted 1, 2, 3... inside this square
    5 Centers           HEATMAP: a glowing dot at the middle of every field
    6 Zones             ZONES: the area around each field that belongs to it

Bottom row, only with --weight_folder: the model's own crops, fields and centers.

Panels 2, 4, 5 and 6 come out of Pastis_Dataset(target="instance"), the same object
train_panoptic.py learns from, so this is also a check that the data is read correctly.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import model_utils
from src.dataset import Pastis_Dataset
from webapp.pastis_meta import CLASS_COLORS

FOLDS = [
    [1, 2, 3, 4, 5],
    [2, 3, 4, 5, 1],
    [3, 4, 5, 1, 2],
    [4, 5, 1, 2, 3],
    [5, 1, 2, 3, 4],
]
SIDE, GAP, TITLE = 384, 12, 34


def photo(raw):
    """The clearest date: many dates have clouds, and clouds are bright in blue (band 0)."""
    blue = raw[:, 0].reshape(raw.shape[0], -1)
    green_season = np.argsort(np.percentile(blue, 90, axis=1))[: max(1, len(raw) // 4)]
    ndvi = (raw[:, 6] - raw[:, 2]) / np.maximum(raw[:, 6] + raw[:, 2], 1)
    date = max(green_season, key=lambda t: ndvi[t].mean())
    rgb = raw[date][[2, 1, 0]].astype(np.float32).transpose(1, 2, 0)
    low, high = np.percentile(rgb, (1, 99))
    rgb = np.clip((rgb - low) / max(high - low, 1), 0, 1) ** 0.8
    return (255 * rgb).astype(np.uint8)


def crops(ids):
    colors = [[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in CLASS_COLORS]
    return np.array(colors, np.uint8)[ids.astype(int)]


def separate(ids):
    """A different random colour per field, so neighbours can be told apart. 0 is dark."""
    _, ids = np.unique(ids, return_inverse=True)
    ids = ids.reshape(128, 128)
    colors = np.random.default_rng(3).integers(
        70, 255, (ids.max() + 1, 3), dtype=np.uint8
    )
    return colors[ids]


def fields(ids):
    out = separate(ids)
    out[ids == 0] = (24, 28, 40)
    return out


def glow(heat):
    heat = np.clip(heat, 0, 1)[..., None]
    return (255 * np.clip(heat * np.array([1.6, 1.1, 0.5]), 0, 1)).astype(np.uint8)


def sheet(rows, path):
    width = max(len(r) for r in rows) * (SIDE + GAP) + GAP
    page = Image.new("RGB", (width, len(rows) * (SIDE + TITLE + GAP) + GAP), "white")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=20)
    for r, row in enumerate(rows):
        for c, (title, image) in enumerate(row):
            x, y = GAP + c * (SIDE + GAP), GAP + r * (SIDE + TITLE + GAP)
            draw.text((x, y), title, fill="#1F2F4D", font=font)
            picture = Image.fromarray(image).resize((SIDE, SIDE), Image.NEAREST)
            page.paste(picture, (x, y + TITLE))
    page.save(path)
    print("Saved", path)


def predict(weight_folder, fold, x, dates, device):
    with open(os.path.join(weight_folder, "conf.json")) as file:
        config = argparse.Namespace(**json.load(file))
    model = model_utils.get_model(config, mode="panoptic").to(device).eval()
    weights = os.path.join(weight_folder, "Fold_{}".format(fold), "model.pth.tar")
    model.load_state_dict(torch.load(weights, map_location=device)["state_dict"])
    with torch.no_grad():
        return model(x[None].to(device), batch_positions=dates[None].to(device))


def main(config):
    # one fold is enough to find the patch, but its normalisation must match training,
    # so with a model we normalise exactly like its test set
    test_fold = FOLDS[config.fold - 1][-1]
    dataset = Pastis_Dataset(
        config.dataset_folder, target="instance", sats=["S2"], folds=[test_fold]
    )
    ids = list(dataset.id_patches)
    patch = config.patch if config.patch is not None else ids[0]
    if patch not in ids:
        raise SystemExit(
            "Patch {} is not in test fold {}. Some that are: {}".format(
                patch, test_fold, ids[:10]
            )
        )
    (x, dates), y = dataset[ids.index(patch)]
    y = y.numpy()

    folder = config.dataset_folder
    raw = np.load(os.path.join(folder, "DATA_S2", "S2_{}.npy".format(patch)))
    row = [("1 Satellite photo", photo(raw)), ("2 Crop types", crops(y[..., 6]))]
    parcel_path = os.path.join(folder, "ANNOTATIONS", "ParcelIDs_{}.npy".format(patch))
    if os.path.exists(parcel_path):
        row.append(("3 Parcel IDs (register)", fields(np.load(parcel_path))))
    row += [
        ("4 Fields", fields(y[..., 1])),
        ("5 Centers", glow(y[..., 0])),
        ("6 Zones", separate(y[..., 2])),
    ]
    rows = [row]

    if config.weight_folder:
        out = predict(config.weight_folder, config.fold, x, dates, config.device)
        found = out["pano_instance"][0].cpu().numpy()
        crop = out["pano_semantic"][0].argmax(0).cpu().numpy()
        heat = out["heatmap"][0, 0].cpu().numpy()
        rows.append(
            [
                ("Model: crops", crops(crop)),
                (
                    "Model: {} fields".format(len(np.unique(found[found > 0]))),
                    fields(found),
                ),
                ("Model: centers", glow(heat)),
            ]
        )
    sheet(rows, config.out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset_folder", required=True, help="Path to PASTIS")
    parser.add_argument("--patch", type=int, default=None, help="Patch number")
    parser.add_argument(
        "--fold", type=int, default=1, help="Split; its test fold is used"
    )
    parser.add_argument("--weight_folder", default=None, help="A train_panoptic.py run")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out", default="panels.png")
    main(parser.parse_args())
