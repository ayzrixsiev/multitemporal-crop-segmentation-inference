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
tools/         export_teacher.py, reliability.py (calibration, conformal sets), collect_results.py,
               stress_test.py (many users at once)
tests/         automatic tests (pytest)
demo/          trained baseline weights and two patches, so a fresh clone runs
webapp/        the viewer and field-checking tool (FastAPI + plain HTML/CSS/JS, no build step)
notebooks/     Kaggle runner and sample export
METHODS.md     every addition explained in plain words
```

Files under `src/` that come from [utae-paps](https://github.com/VSainteuf/utae-paps) were transcribed by hand and annotated, as a way of learning the code. Every departure from the original is marked "not upstream" in the code. Every CropScope addition sits behind its own command-line switch and is off by default, so default settings reproduce the published recipe.

## Quick start

You need [uv](https://docs.astral.sh/uv/). No dataset and no graphics card are required: `demo/` holds the trained baseline weights and two sample patches.

```bash
git clone https://github.com/ayzrixsiev/multitemporal-crop-segmentation-inference.git
cd multitemporal-crop-segmentation-inference
uv sync                                                               # Python 3.13 environment from uv.lock
uv run python webapp/server.py --res_dir demo/run --samples demo/samples
```

The first `uv sync` downloads about 2.5 GB, mostly PyTorch. Then open http://127.0.0.1:8000. Add `--device cpu` if your graphics card has less than 2 GB free.

Training needs a GPU machine with PASTIS:

```bash
python train_semantic.py --dataset_folder /path/to/PASTIS --fold 1 --epochs 65
python notebooks/export_samples.py --dataset_folder /path/to/PASTIS --fold 1 --n 4
```

## Tests and telemetry

```bash
uv run pytest                          # 24 tests, about half a minute, no GPU needed
uv run python tools/stress_test.py     # many users at once, against a running server
```

The tests cover the model (size, shapes, padding, same input gives the same map), the training additions, and the server (bad input, broken files, a full graphics card, eight users at once).

While the server runs, http://127.0.0.1:8000/telemetry shows run time, waiting time, memory and errors live. The same readings are at `/api/telemetry` as JSON and in `logs/cropscope.log`.

The server answers one prediction at a time and everyone else waits in line. Measured on a laptop (GTX 1650, 4 GB), 20 requests per row:

| Users at once | Worked, before the line | Worked, now | Typical answer, now |
|---:|---:|---:|---:|
| 1 | 40 / 40 | 20 / 20 | 0.77 s |
| 4 | 18 / 40 | 20 / 20 | 3.06 s |
| 8 | 0 / 40 | 20 / 20 | 6.48 s |
| 16 | 0 / 40 | 20 / 20 | 7.84 s |

The "before" column used 40 requests per row, with another program holding part of the graphics memory.

## Data design

There is no database. Nothing is updated or searched across places, so one self-contained file per place is enough.

| `.npz` field | Shape | Meaning |
|---|---|---|
| `data` | T × 10 × 128 × 128 | the year of images: T dates, 10 colour bands |
| `dates` | T | days since 1 September 2018 |
| `mean`, `std` | 10 | the scaling used in training |
| `target` | 128 × 128 | the true crop of every pixel (optional) |
| `bounds`, `polygon` | | where the patch is on Earth (optional) |

`manifest.json` lists the patches. If an optional field is missing the viewer still runs and says what it assumed.

## Training algorithm

The planned teacher–student run, in short. `K` is a random number of dates from 8 to 32.

```
for each training patch (images x, dates d, labels y):
    teacher_answer ← MAESTRO(all dates of x)          # computed once, saved to disk

repeat for every epoch:
    for each batch (x, d, y, teacher_answer):
        keep K random dates of x and d, in order       # the student sees part of the year
        student_answer ← U-TAE(x, d)
        hard ← cross_entropy(student_answer, y)
        soft ← KL(softmax(teacher_answer / t), softmax(student_answer / t))
        loss ← (1 − w) · hard + w · t² · soft          # w = 0.5, t = 2
        update U-TAE with the gradient of loss
    keep the weights if validation mIoU improved

use only U-TAE afterwards; the teacher is not needed
```

## Documents

- Final paper: [`Scientific Research Final/SRC_Paper_230849.pdf`](Scientific%20Research%20Final/SRC_Paper_230849.pdf)
- AI and authorship declaration: [`Scientific Research Final/SRC_Ethics_230849.pdf`](Scientific%20Research%20Final/SRC_Ethics_230849.pdf)

## Credits

- U-TAE and PASTIS: V. Sainte Fare Garnot and L. Landrieu, *Panoptic Segmentation of Satellite Image Time Series with Convolutional Temporal Attention Networks*, ICCV 2021.
- MAESTRO: A. Labatie et al., WACV 2026.
- The two patches in `demo/samples` come from PASTIS (CC BY 4.0), repackaged as `.npz`.
- Sentinel-2 imagery: Copernicus programme, European Union.

AI assistance (Anthropic's Claude) was used for parts of the code and the documents, as described in the declaration above.

Aziz Rixsiev, BSc Computer Science, Central Asian University. Course project for Scientific Research and Communication (4-SRC-10-804).
