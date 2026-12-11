# CropScope

**Crop-type maps from a year of free satellite images, made by a model small enough to run on a laptop.**

CropScope takes one year of Sentinel-2 images of a 1.28 × 1.28 km area and returns:

- a crop map at 10 m per pixel,
- a confidence value for every pixel,
- the dates the model relied on, and
- a per-field check of declared crops (green / amber / red).

The model is U-TAE (Sainte Fare Garnot & Landrieu, ICCV 2021). It has 1,087,260 parameters and is trained on the public [PASTIS](https://github.com/VSainteuf/pastis-benchmark) benchmark.

![CropScope viewer](Scientific%20Research%20Final/Paper/figures/viewer_baseline.jpg)

## The research question

Large Earth-observation models now lead on PASTIS. MAESTRO (WACV 2026) reaches 68.6 mIoU, but its pre-training needed a national supercomputing centre. U-TAE reaches 63.1 and trains on one GPU. CropScope asks how much of the large model's skill can be moved into the small one.

The method is **knowledge distillation**. MAESTRO acts as a teacher, run once on the full year. U-TAE learns from the true labels together with the teacher's soft answers (a probability for every crop), while seeing only a random subset of the dates. The full argument, the protocol and the hypotheses are in the paper.

## Status

The U-TAE baseline is reproduced on PASTIS split 1 (train folds 1–3, validation fold 4, test fold 5). This split is identical to MAESTRO's published one. The viewer and field-checking tool run end to end on a laptop. The teacher–student runs are specified but not yet run. Results are presented in the project talk.

## Repository layout

```
train_semantic.py  test_semantic.py   training and evaluation (semantic segmentation)
src/
  dataset.py  utils.py  model_utils.py
  backbones/   utae.py, ltae.py, positional_encoding.py   the model
  learning/    metrics, meters, plus the CropScope additions:
               recipe.py (optimiser, warm-up, EMA, AMP), temporal.py (random date subsets),
               distill.py (teacher-student loss), augment.py, class_weights.py
tools/         export_teacher.py, reliability.py (calibration, conformal sets), collect_results.py
webapp/        the viewer and field-checking tool (FastAPI + plain HTML/CSS/JS, no build step)
notebooks/     Kaggle runner and sample export
METHODS.md     every addition explained in plain words
```

Files under `src/` that come from [utae-paps](https://github.com/VSainteuf/utae-paps) were transcribed by hand and annotated, as a way of learning the code. Every departure from the original is marked "not upstream" in the code. Every CropScope addition sits behind its own command-line switch and is off by default, so default settings reproduce the published recipe.

## Quick start

```bash
uv sync                                    # Python 3.13 environment from uv.lock

# training (on a GPU machine with PASTIS)
python train_semantic.py --dataset_folder /path/to/PASTIS --fold 1 --epochs 65
python notebooks/export_samples.py --dataset_folder /path/to/PASTIS --fold 1 --n 4

# viewer (on a laptop, after downloading results/ and webapp/samples/)
uv run python webapp/server.py --res_dir results --fold 1   # http://127.0.0.1:8000
```

## Documents

- Final paper: [`Scientific Research Final/SRC_Paper_230849.pdf`](Scientific%20Research%20Final/SRC_Paper_230849.pdf)
- AI and authorship declaration: [`Scientific Research Final/SRC_Ethics_230849.pdf`](Scientific%20Research%20Final/SRC_Ethics_230849.pdf)

## Credits

- U-TAE and PASTIS: V. Sainte Fare Garnot and L. Landrieu, *Panoptic Segmentation of Satellite Image Time Series with Convolutional Temporal Attention Networks*, ICCV 2021.
- MAESTRO: A. Labatie et al., WACV 2026.
- Sentinel-2 imagery: Copernicus programme, European Union.

AI assistance (Anthropic's Claude) was used for parts of the code and the documents, as described in the declaration above.

Aziz Rixsiev, BSc Computer Science, Central Asian University. Course project for Scientific Research and Communication (4-SRC-10-804).
