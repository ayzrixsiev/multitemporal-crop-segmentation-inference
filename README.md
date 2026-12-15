# CropScope

Crop-type maps from a year of Sentinel-2 images with U-TAE.

## Requirements

- Linux, macOS or Windows (WSL)
- Python 3.13
- [uv](https://docs.astral.sh/uv/)
- NVIDIA GPU with CUDA (optional; the viewer also runs on CPU)
- About 3 GB of free disk space
- For training: the [PASTIS](https://github.com/VSainteuf/pastis-benchmark) dataset

## Install

```bash
git clone https://github.com/ayzrixsiev/multitemporal-crop-segmentation-inference.git
cd multitemporal-crop-segmentation-inference
uv sync
```

## Run

Viewer, with the trained model and sample patches included in `demo/`:

```bash
uv run python webapp/server.py --res_dir demo/run --fold 1 --samples demo/samples
```

Then open http://127.0.0.1:8000

Training and testing on PASTIS:

```bash
uv run python train_semantic.py --dataset_folder /path/to/PASTIS --fold 1 --epochs 65
uv run python test_semantic.py --dataset_folder /path/to/PASTIS --weight_folder results --res_dir results --fold 1
```
