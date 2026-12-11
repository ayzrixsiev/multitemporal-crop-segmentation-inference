# CropScope: what was built, in plain words

Written 2026-11-18. This file is for **learning and presenting**. Each section says what a
method is, shows a tiny example, names the file and the flag, and gives the paper behind it.

The plan behind all of this is `IMPROVEMENT_PLAN.md`. The rules for numbers are in its
Section 3.

---

## 0. Status: what exists and what does not

| Part | State |
|---|---|
| Training recipe: few dates, AdamW, warm-up, weight averaging, 16-bit, clipping | **written and tested** on a small fake dataset |
| Teacher → student (distillation), from saved answers | **written and tested** on fake data |
| Self-teaching (TEA-style) | **written and tested** on fake data |
| Teacher exporter (committee of U-TAE runs) | **written and tested** on fake data |
| MAESTRO as the teacher | **not finished**: the adapter needs the real MAESTRO code on Kaggle (Section 7) |
| Trust tool: error detection, honest percentages, plausible-crop list | **written and tested** on fake data |
| Robustness tests: few dates, early season | **written and tested** on fake data |
| One results table for all runs | **written and tested** |
| Viewer: Fields view, Declaration check, simulation, work list, CSV/GeoJSON | **written and tested** in a browser with your real model |
| Kaggle notebook for all sessions | **written**, not yet run on Kaggle |
| **Any real result** | **nothing measured yet.** Every number below is either published by others or *expected*. |

"Tested on fake data" means: the code runs from start to end and its maths checks out on
hand-made examples. It does **not** mean the method improves accuracy. Only a real run on
PASTIS can show that.

---

## 1. The big picture

```
                  ┌───────────────────────────────┐
  a year of       │  TEACHER: MAESTRO (2026)      │   saves its answers once
  Sentinel-2  ──► │  big, pre-trained, ~68 mIoU   │ ─────────────────────────┐
  images          └───────────────────────────────┘                          │
                                                                             ▼
                  ┌───────────────────────────────┐   learns from labels   ┌──────────┐
  only a few  ──► │  STUDENT: our U-TAE           │ ◄───── AND from ────── │ teacher  │
  random dates    │  1,087,260 numbers, a laptop  │        teacher         │ answers  │
                  └───────────────────────────────┘                        └──────────┘
                                │
                                ▼
                  ┌───────────────────────────────┐
                  │  TOOL: CropScope viewer       │  field by field: does the declared
                  │  green / amber / red          │  crop match what the satellite shows?
                  └───────────────────────────────┘
```

---

## 2. Training with a random handful of dates

**What it is.** A year has about 33-61 photos of each place. During training, each sample
keeps only a random few of its own dates, a different few each time.

```
all dates:    Sep  Oct  Nov  Dec  Jan  Feb  Mar  Apr  May  Jun  Jul  Aug
this time:         Oct            Jan            Apr       Jun
next time:    Sep            Dec       Feb            May       Jul
```

**Why.** In real life photos go missing: clouds, a late season, a satellite fault. A model
that has only ever seen full years breaks when dates are missing. This one has practised.
It also trains faster, because fewer photos go through the network.

**Who does it (published).** MAESTRO (WACV 2026) keeps one random date per time bin.
PTAViT3D (Remote Sensing of Environment 2026) trains on 8 random dates. TEA (2026) gives its
student random pieces of the year.

**File / flag.** `src/learning/temporal.py:subsample_batch`, `--temporal_subsample 8 32`
(each sample keeps between 8 and 32 of its dates).

**Defence question.** *"Doesn't the model lose information?"* In each step, yes. Over many
steps it sees every date. It learns to cope when dates are missing, and that is the point.

---

## 3. A better way to take steps: AdamW, warm-up, cosine, clipping

**The idea.** Training is many small steps downhill. The learning rate is the size of a step.

```
lr
0.001 |      ______
      |     /      \___
      |    /           \___
      |   /                \____
0     |__/                      \___
       warm-up   cosine: slowly smaller steps
       (5 epochs)
```

- **Warm-up**: the first steps are small, because at the start the model is random and big
  steps throw it around.
- **Cosine**: steps shrink smoothly towards the end, so the model settles instead of shaking.
- **AdamW**: Adam with *weight decay* done properly. Weight decay pulls every number in the
  model gently towards zero, which stops it from memorising the training images. Our
  baseline memorises: 65.5 mIoU on training images, 59.6 on test images.
- **Gradient clipping**: if one batch asks for a huge jump, the jump is cut to a safe size.

**Who does it.** MAESTRO and PTAViT3D (AdamW, weight decay 0.01, warm-up, cosine).
PTAViT3D clips gradients at 1.0.

**Flags.** `--optimizer adamw --weight_decay 1e-2 --warmup_epochs 5 --lr_schedule cosine
--grad_clip 1.0`. File: `src/learning/recipe.py`.

---

## 4. Weight averaging (EMA)

**What it is.** Besides the model being trained, we keep a slow copy: after every step,

```
average = 0.999 × average + 0.001 × current model
```

So the average remembers roughly the last 1,000 steps.

**Why.** Our validation score jumps around by about 1.5 mIoU from one epoch to the next
(60.75, 59.8, 59.1, 58.0, 56.9, ... in our own log). The average does not jump like that.
We validate, save and test the average.

**Who does it.** MAESTRO and TEA. **Flag:** `--ema 0.999`.

---

## 5. 16-bit arithmetic (AMP)

**What it is.** Numbers in the GPU normally take 32 bits. *Mixed precision* does most of the
work with 16-bit numbers, which is about twice as fast on a T4. A "loss scaler" protects the
tiny numbers that 16 bits cannot hold.

**Known problem, found while testing.** On this laptop's GTX 1650, NVIDIA's own convolution
library returns NaN ("not a number") in 16-bit, even on random input. This is a known flaw
of the GTX 16xx cards, not of our code. Kaggle's T4 is a different chip. The training now
**stops with a clear message** instead of silently training a broken model. If that
happens on Kaggle, drop `--amp`.

**Who does it.** PTAViT3D. MAESTRO trains in 16-bit by default (`precision: 16-mixed`).
**Flag:** `--amp`.

---

## 6. Knowledge distillation: the teacher and the student

**What it is.** A label gives one hard answer per pixel. A teacher model gives a soft one:

```
                 wheat   barley   meadow   maize
label:           100 %     0 %      0 %     0 %
teacher:          70 %    25 %      4 %     1 %
```

The student is graded on both. The teacher's answer says something the label cannot:
*"this wheat looks like barley"*. That is extra information on every pixel.

**The temperature.** Before comparing, both answers are "softened" by dividing the scores
by a number `t`. With `t = 2`, small second and third choices become more visible:

```
teacher, t = 1:   wheat 70 %   barley 25 %   meadow  4 %   maize 1 %
teacher, t = 2:   wheat 51 %   barley 31 %   meadow 12 %   maize 6 %   (same order, softer)
```

**The grade (loss).**

```
loss = (1 − w) × [how wrong vs the label]  +  w × t² × [how far from the teacher]
```

`w = 0.5` means half label, half teacher. "How far from the teacher" is the
*Kullback-Leibler divergence*: a standard measure of how different two lists of
percentages are. It is 0 when they are identical.

**Our twist (the thesis).** The teacher saw the **whole year**. The student sees **only a
few dates** (Section 2). So the student must learn to give the full-year answer from part
of the year.

**How it runs.**
1. `tools/export_teacher.py` saves the teacher's answers once: one file per training patch.
   It refuses to mix in test patches, so the student can never see test labels through
   the teacher (*no leakage*).
2. `train_semantic.py --distill_from <folder>` reads them while training.
3. A flip or turn of the image turns the teacher's answer map too, so they always match
   (checked by a test).

**Files / flags.** `src/learning/distill.py`, `--distill_from DIR --distill_weight 0.5
--distill_temp 2`.

**Sources.** Distilling large Earth-observation models into small ones is a 2026 research
topic (NeurIPS 2026: "Generalised Distillation of Geospatial Foundation Models"; TEDI;
JEDI, arXiv:2609.07915). Check these in `IMPROVEMENT_PLAN.md` Section 15 before citing
(marked [S]).

**Self-teaching (S4).** `--self_distill` uses the weight average of Section 4 as the
teacher. The average sees all dates, the student a few. This is TEA's idea (Kang et al.,
2026) in a simpler form: TEA also matches inner features, we match only final answers.
It needs no outside model, so it is the comparison row.

---

## 7. The teacher: MAESTRO (WACV 2026)

**What it is.** A large transformer from IGN (the French mapping agency). Before ever seeing
a crop label, it learned from a huge image collection (FLAIR-HUB) by playing
fill-in-the-blanks: parts of the images are hidden and it must guess them. This is called a
*masked autoencoder*. A model trained like this is called a *foundation model*.

**Published scores on PASTIS-HD (test fold 5):** 68.6 mIoU (all sensors), 68.0 with the
weights they released. U-TAE's published score: 63.1.

**Verified today (2026-11-18), by downloading their split files:** MAESTRO's
train/validation/test split is exactly our fold 1. Train = folds 1-3 (1,455 patches),
validation = fold 4 (482), test = fold 5 (496). So our numbers compare directly with theirs.

**Sentinel-2 only.** Their code has a switch, `datasets.pastis_hd.filter_inputs=[s2]`. The
paper never reports this setting. Running it is our first new result.

**What is not finished.** `tools/teachers/maestro_adapter.py`. MAESTRO reads 16×16-pixel
squares, 16 dates, and raw values divided by 10,000. The adapter must cut our 128×128 patch
into squares, run MAESTRO on each and stitch the answers. The stitching is written. Building
MAESTRO's input exactly as its own code does must be done next to that code on Kaggle,
after the time check (gate G1). That is about one hour of work.

---

## 8. Can the model tell when it is wrong? (`tools/reliability.py`)

Three measurements. They are written to `reliability.json` and `calibration.json`.

### 8a. Error detection (AUROC)

Sort all pixels from least to most confident. If confidence means something, the mistakes
pile up at the unsure end.

```
least sure ──────────────────────────────── most sure
 ✗ ✗ ✓ ✗ ✓ ✗ ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓ ✓        good: mistakes on the left
 ✓ ✓ ✗ ✓ ✓ ✓ ✗ ✓ ✓ ✗ ✓ ✓ ✓ ✗ ✓ ✓ ✓ ✗ ✓ ✓        useless: mistakes everywhere
```

**AUROC** = take one right and one wrong prediction at random; the chance that the wrong
one was less confident. 50 % = useless, 100 % = perfect. The tool also reports *"checking
the least-confident 10 % of fields finds X % of all mistakes"*. That is the sentence an
inspector understands.

**Why it matters (research question).** A 2025 Google DeepMind study on PASTIS found
transformers better than convolutional models at flagging their own mistakes. Our teacher
is a transformer and our student is convolutional. **Does the student inherit this?**
Nobody has measured it.

### 8b. Honest percentages (temperature scaling)

When a model says "90 % sure", it is often right less than 90 % of the time. The fix is one
number `T`, found on the validation fold: divide all scores by `T` before turning them into
percentages. The gap between "how sure it says" and "how often it is right" is reported
before and after, as **ECE** (expected calibration error). The viewer uses `T` automatically
when `calibration.json` exists.

### 8c. A list of plausible crops, with a guarantee (conformal prediction)

Instead of one answer per field, give the shortest list that contains the true crop at
least 90 % of the time:

```
field A:  wheat 96 %                           →  [wheat]
field B:  wheat 62 %   barley 27 %   meadow 8 %  →  [wheat, barley]
```

How: on validation fields, look at how low the true crop's probability can go. Choose the
cut-off so that 90 % of them stay above it. On new fields of the same kind, the list then
contains the true crop about 90 % of the time. This holds *on average over fields*, and
only for data like the data it was tuned on. Say both limits aloud at the defence.

**Source.** Mossina, Dalmau, Andéol, *Conformal Semantic Image Segmentation*, CVPR
Workshops 2024.

---

## 9. The government tool (viewer)

Start it: `uv run python webapp/server.py --res_dir results --fold 1`

**New views** in the existing view switch (still one choice at a time):

- **Fields**: one colour per field (a farm parcel), not per pixel. The field's answer is the
  average of its pixels, which is steadier than any single pixel.
- **Declaration check**: each field gets a traffic light.

```
green  = the model's first choice IS the declared crop          → no visit
amber  = the declared crop is on the plausible list, not first  → look at it
red    = the declared crop is NOT on the plausible list         → send an inspector
```

**Where the "declarations" come from.** PASTIS labels *are* French farmers' declarations
(the EU's LPIS records). So in the demo the ground truth plays the declaration file. Say
this aloud: it is accurate and it sounds good.

**Simulate false declarations.** A switch swaps the declared crop of 20 % of the fields to a
wrong crop, the same way each time for a given patch. The card then reports how many swaps
turned red (caught), and how many honest fields turned red anyway (false alarms). The page
labels it "SIMULATED". Downloads always hold the real declarations.

**Work list.** Red fields first, then amber. Within each colour, big fields the model doubts
more come first. Click a row to find the field on the map.

**Field card.** Click a field: model's crop, confidence, declared crop, the light, and the
top five crops with probability bars (plausible ones highlighted).

**Exports.** CSV work list, and GeoJSON points that any map program (QGIS, Google Earth) can
open.

**Needs from Kaggle.** Re-export the samples: `notebooks/export_samples.py` now puts the real
field outlines into each bundle. Old bundles still work: fields are then guessed from
connected areas, and the page says so.

**Why the small model matters here.** Our own test log: about 490 patches in 80 seconds on
one free GPU. A country with 4 million hectares of farmland is about 24,000 patches, so
roughly one hour. That is an *estimate from our log*, not a measurement of a country.

---

## 10. Robustness tests and the results table

```bash
# Only K dates per patch, chosen the same way every time (seed s)
python test_semantic.py ... --n_dates 8 --date_seed 0     # → test_metrics_k8_s0.json
# Only dates up to a day: "what did we know on 1 June?"
python test_semantic.py ... --until 2019-06-01            # → test_metrics_until2019-06-01.json
# Every run and every test in one table (the thesis table)
python tools/collect_results.py --res_dir results --csv runs.csv
```

Each test writes its own file, so the full-year `test_metrics.json` (which the viewer's top
bar reads) is never overwritten.

---

## 11. Expected results (EXPECTED, not measured)

The rule: on slides these numbers say **"expected"** and show their basis. A measured
number replaces its expected one; nothing else changes.

| Row | Expected | Basis (published numbers) |
|---|---|---|
| S0: U-TAE, paper settings, fold 1 | about 61-63 mIoU | U-TAE paper 63.1 (five-fold mean); TEA re-ran U-TAE at 61.40 (fold 1, its own split); ours at batch 2 was 59.64 |
| S1: + modern recipe, no teacher | S0 + about 0.5-1.5 | In TEA's ablation (its own model), random date cropping alone gives 41.39 of its 44.72 mmIoU; TEA's full gain on U-TAE was +1.69 |
| Teacher: MAESTRO, Sentinel-2 only | about 67-68 mIoU | MAESTRO: released weights 68.0 (all sensors); removing radar or SPOT costs at most 0.2 (Table 25) |
| S3: student taught by MAESTRO, few dates | S1 + about 1-2 | TEA's self-teaching gave +1.69 on U-TAE; an outside teacher is stronger, but built very differently (risk) |
| S3 with only 8 dates | drops much less than S0 | PTAViT3D trained on random dates: 63.3-64.9 across 16-48 dates (Table 7); TEA at 10 % of dates: 10.96 vs 3.15 |
| Plausible-list coverage | about 90 % | by construction (conformal guarantee), if test fields resemble validation fields |
| AUROC, ECE | not estimated | no published U-TAE number on PASTIS to lean on |

---

## 12. What you need to do (I cannot do these)

1. **Push the code to GitHub.** The Kaggle notebook clones your repository, so Kaggle only
   sees what is pushed. Nothing was committed: review the changes, then commit and push.
2. **Check your weekly GPU quota** on Kaggle (Settings → Accelerator quota). It decides how
   many sessions fit before 14 December.
3. **Session A** (`notebooks/orchestration.ipynb`): start S0 and S1 on the two GPUs. After 5
   minutes, check that `S1.log` has no `FloatingPointError`.
4. **Session B, gate G1** (one hour): run the MAESTRO time-check cell. **Send me the last
   ~40 lines of `G1.log`.** I need them to decide go / shrink / fallback, and to finish the
   MAESTRO adapter against the real code.
   - Weights (downloaded by the notebook, 1.4 GB):
     https://huggingface.co/IGNF/MAESTRO_FLAIR-HUB_base
   - Code: https://github.com/IGNF/MAESTRO
   - Splits and metadata: https://huggingface.co/IGNF/MAESTRO_FLAIR-HUB_base/tree/main/dataset_splits
     and https://huggingface.co/datasets/IGNF/PASTIS-HD
5. **Session C**: run the trust and robustness cells on S1, export new samples, download
   `results/` and `samples/` to the laptop.
6. **Confirm the Uzbekistan facts** (IMPROVEMENT_PLAN.md Section 11) before they go on a
   slide. They come from news summaries.

---

## 13. Honest notes to know before the defence

- The test score that `train_semantic.py` writes at the end of training comes from
  upstream's loader, which shuffles and drops up to 3 of the 496 test patches. For the
  final table, re-run `test_semantic.py` on the best checkpoint: it tests all 496.
- One fold is one fold. Write "fold 1" next to every number. MAESTRO's published numbers
  are also fold 1 (verified), so that comparison is fair.
- Distillation may give little: the two models are built very differently. If so, that is
  the finding. The replication, the Sentinel-2-only result, the robustness curves and the
  tool still stand.
- Never call U-TAE "state of the art". The student is meant to be small, not the best.
