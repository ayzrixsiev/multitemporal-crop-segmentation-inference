# CropScope diploma plan: big teacher, small student

Version 2, written 2026-11-15. It replaces version 1 of the same day, which the author
rejected for two reasons: the sources were too old, and the ideas were small adjustments, not a
diploma project. This version is built around replicating a 2026 model that beats U-TAE by 5.5
points on the same dataset, and then improving on it.

This file is a handoff. One session did the reasoning and the literature check. A later
session (Opus 5.5) implements. Read this file and `CLAUDE.md`, then start at Section 13.

Status of everything here: **nothing measured.** The only numbers of ours are in Section 2.
Every other number is published by someone else and is labelled so.

**Implementation status, 2026-11-18:** Sections 7, 9, 10, 12 and D0, D1, D2, D6 of Section 11
are written and smoke-tested on fake data; Section 13 step 1, 2 and the code of step 5 are
done. Still open: the MAESTRO adapter (`tools/teachers/maestro_adapter.py`, after G1), D3, D4,
D5's viewer control, D7, and every Kaggle run. `METHODS.md` explains each item in plain words
and lists what the author must do next.

---

## 1. What the author is doing, and why

- **The project.** A hand-transcribed port of U-TAE trained on PASTIS: a year of Sentinel-2
  images of one 1.28 km square goes in, a map of crop types comes out. `webapp/` (CropScope) is
  the viewer. `CLAUDE.md` has the full picture.
- **The author.** Aziz Rixsiev, BSc CS student. The project is also a job task at Uzcosmos, the
  Uzbek space agency. He is learning the field from zero; English is not his first language.
- **The occasion.** A **simulated** final project defence on **14 December 2026**, in front of
  professors, staged to show newcomers (younger students) how a diploma project is built and
  defended. The author, 2026-11-18: "these are not real things, we just need to simulate it for
  newcomers man, so it has to be professional, we should at least try to use real advanced
  technique and make them interesting and may not even train the model and estimate how much
  gain we will get". So: the techniques must be real and current, the presentation must look
  professional, and a training run is optional. **Expected gains may be shown, labelled
  "expected" with their basis** (Section 3, rule 3); they are never shown as measured.
  The tool is presented as one a government could use.
- **What he asked for.** Real, advanced, modern improvements with citations; a result that is
  "very good and smart"; possibly another model; and a tool that is useful to a government.
  His words on version 1: "your sources are insanely old ... 2025, 2026, at the lowest it is
  2024", and "maybe you can find some paper that had a significant improvement using this
  dataset, maybe by using another model, try to replicate that and maybe improve that".
- **Division of work.** His usage limits are tight. He wants reasoning and a written plan from
  the stronger model and code from Opus 5.5.
- **Authorisation.** Claude may implement the items below. That covers **new, non-upstream
  code only**. The files he transcribed by hand stay his (Section 3).

---

## 2. Where the project stands (read from the files on 2026-11-15)

From `results/conf.json`, `results/Fold_1/trainlog.json`, `results/Fold_1/test_metrics.json`:

| Fact | Value |
|---|---|
| Our test score, fold 1 | 82.98 % accuracy, **59.64 mIoU** |
| Our settings | 65 epochs, **batch size 2**, Adam, constant learning rate 0.001, no augmentation |
| Best validation mIoU | 60.75 at epoch 57 |
| Last six epochs, validation mIoU | 59.8, 59.1, 58.0, 56.9, 58.8, 58.9 |
| Last six epochs, training mIoU | 64.6 rising smoothly to 65.5 |
| Time per epoch | 472 s training + 75 s validation (65 epochs = 9.9 h) |
| Time to predict the whole test fold | 79.7 s for about 490 patches |

What this tells us:

- **The score shakes by about 1.5 mIoU from epoch to epoch.** A gain smaller than that, from a
  single run, proves nothing.
- **The model fits its training data better than it generalises** (65.5 on training data, 59.6
  on test). So the small model is not simply "too small". It is being taught badly. That is
  the opening a teacher model can use (Section 7).
- **Batch size 2 probably costs accuracy** (hypothesis). The decoder in
  `src/backbones/utae.py` uses BatchNorm, which averages over the batch; two patches give a
  noisy average. The paper used four.
- **Compute is the limit.** The author has **Kaggle T4 x2** (two 16 GB GPUs) and 12 hours per
  session (confirmed 2026-11-18). Kaggle usually also caps GPU hours per week (about 30); the
  author has not confirmed that number, so check it on the Kaggle settings page. Two GPUs
  means two runs at once, one per GPU. Every step below has a time check before any long run.

Other facts: `--lr_schedule cosine`, `--augment` and `--class_weights` already exist in
`train_semantic.py` but were not used in the run on disk. The "85 % / 65 mIoU" run the author
reports has no files in this repo. `notebooks/orchestration.ipynb` is stale (it calls the
deleted `scripts/make_report.py`). The `.npz` sample bundles carry no field outlines yet.

---

## 3. Ground rules for the implementing session

**Honesty rules.**

1. Every number shown anywhere comes from a file a script wrote. Never type a result by hand.
2. Never invent a value. Not measured means "not measured yet".
3. Three kinds of numbers, always labelled: *published by others*, *measured by us*,
   *expected*.
4. One fold is not five folds. Write "fold 1" next to every single-fold number.
5. The two runs that carry the thesis (plain student, distilled student) are trained with
   3 seeds; report mean and spread. A difference inside the spread is "no effect".
6. Anything tuned is tuned on the **validation** fold. The test fold is used once per number.
7. **No leakage.** The teacher never sees test-fold labels. Its saved predictions for the
   student cover training-fold patches only.
8. A step that did not help is still reported. An honest zero makes the table believable.
9. Respect licences: MAESTRO is Apache-2.0, AnySat is MIT, PASTIS-HD is Etalab 2.0. The
   VistaFormer repository has **no licence file**; if its code is used, say so and keep it out
   of this repository (clone it at run time).

**Repo rules** (from `CLAUDE.md`).

- Never edit `docs.md` or either course proposal.
- Do not refactor the transcribed files (`src/backbones/*`, `src/dataset.py`, `src/utils.py`,
  `src/learning/{miou,metrics,weight_init}.py`). New behaviour goes in new files or in the
  existing non-upstream ones. Prefer a wrapper dataset over a change inside `src/dataset.py`.
- Every new function or flag is marked "Not upstream." and **defaults to off**.
- `model.pth.tar` keeps the deployable weights under the key `state_dict`, so
  `test_semantic.py` and the viewer load it unchanged.
- Black style, 88 columns, double quotes.
- Viewer: one radio group for map modes; uncertainty overlay drawn last; colours from CSS
  tokens; group tabs stay neutral; top-bar metrics read from `test_metrics.json`.
- After each item, explain it to the author in plain words with a small example. **He defends
  this in person.** An item he cannot explain is worse than a missing item.

---

## 4. The thesis in one page

**Working title:** *From a foundation model to a field tool: teaching a one-million-parameter
crop mapper with a self-supervised Earth-observation transformer.*

**The idea in plain words.** The best published model on this dataset (MAESTRO, 2026) is very
accurate but very large. Our model (U-TAE) is small enough for a laptop but less accurate. We
first rebuild the large model and confirm its score. Then we use it as a **teacher**: it marks
every training image with its own detailed opinion, and the small model, the **student**,
learns from those opinions as well as from the labels. The goal is a small model that knows
more than it could learn alone.

```
   year of Sentinel-2 images
          |
          +--------------------------+
          |                          |
   TEACHER: MAESTRO (2026)     STUDENT: U-TAE (ours)
   large, pre-trained           1,087,260 parameters
   published: 68.0-68.6 mIoU    published: 63.1 mIoU
          |                          ^
          |   "soft labels":         |
          +---> for every pixel, ----+   plus the normal labels,
                how likely each          plus only a random handful
                crop is                  of the dates
                                     |
                                     v
                         small model for the viewer and
                         for country-scale checking
```

**Why this is a real research question and not a recipe.**

- Nobody has published MAESTRO on PASTIS with Sentinel-2 alone. Its own tables suggest the
  extra sensors hardly matter (Section 5). Measuring it is a new result.
- Nobody has published what happens when its knowledge is pressed into a model about 80 times
  smaller on this dataset. The answer can be "most of it", "some" or "none", and all three are
  worth a defence.
- Compressing large Earth-observation models into small ones is a live 2026 topic (two NeurIPS
  2026 papers, Section 15). TEA (2026) does the single-model version on U-TAE itself.
- The student keeps U-TAE's architecture, so "1,087,260 parameters, architecture unchanged"
  stays true. Teaching with a teacher is a change in training only.

**Research questions for the diploma.**

| | Question | Figure that answers it |
|---|---|---|
| RQ-A | Can the 2026 result be reproduced on free hardware, and does it hold with Sentinel-2 only? | our MAESTRO score next to the published one |
| RQ-B | How much of the teacher's lead survives in the unchanged small model? | "share of the gap recovered", with seed spread |
| RQ-C | Does the student stay accurate with few dates, when it was taught on random handfuls? | mIoU against number of dates, three lines |
| RQ-D | Does the student inherit the teacher's skill at flagging its own mistakes? | error-detection curves, teacher vs both students |
| RQ-E | What does this buy a monitoring agency? | cost per patch, per-field checks, live demo |

These extend, and do not contradict, the questions in the two course proposals. Do not edit
the proposals without a direct instruction.

---

## 5. The evidence: who beats U-TAE on PASTIS, 2024-2026

All numbers below are **published by others**. Protocols differ; read the last column before
comparing rows.

| Model | Venue | Input | Size | mIoU | Protocol and notes |
|---|---|---|---|---|---|
| U-TAE (our base) | ICCV 2021 | Sentinel-2 | 1.09 M | 63.1 | five-fold mean |
| PTAViT3D | Remote Sens. Environ. 2026 | Sentinel-2 | not stated | 64.9 | five-fold; trains on 8 random dates |
| VistaFormer | arXiv 2024, not peer-reviewed | Sentinel-2, 32x32 crops | 1.25 M | 65.5 ± 0.1 | five-fold mean, 3 trials; 64.8 on fold 1; 7.7 GFLOPs against U-TAE's 23 |
| AnySat | CVPR 2025 | Sentinel-2 + radar + SPOT | 125 M | 66.5 | PASTIS-HD; trained on 8 H100 GPUs |
| **MAESTRO** | **WACV 2026** | Sentinel-2 + radar + SPOT | ViT-Base | **68.6** | PASTIS-HD, fold I; 69.0 with longer pre-training |
| MAESTRO, released weights | same | same | same | 68.0 | pre-trained on another dataset (FLAIR-HUB), then fine-tuned on PASTIS-HD |
| same network, no pre-training | same | same | same | 64.5 | the paper's own "ViT" row |
| MAESTRO without radar | same | Sentinel-2 + SPOT | same | 69.2 | its Table 25 |
| MAESTRO without SPOT | same | Sentinel-2 + radar | same | 68.6 | its Table 25 |
| MAESTRO without Sentinel-2 | same | radar + SPOT | same | 44.9 | its Table 25 |
| TEA applied to U-TAE | arXiv 2026 | Sentinel-2 | 1.09 M | 61.40 → 63.09 | their own split; teacher-student inside one model |

Words used above, in plain terms:

- *Pre-training*: before learning crops, the model plays "fill in the blanks". Parts of the
  images are hidden and it must guess them. No labels are needed. This is the "masked
  autoencoder" idea, and it is what makes MAESTRO a *foundation model*: one that learned from
  a great many images first.
- *ViT-Base*: a standard large transformer, roughly 90 million parameters (the paper does not
  print the exact count).
- *PASTIS-HD*: the same 2,433 patches, labels, folds and Sentinel-2 images as our PASTIS,
  plus two extra sensors: radar images (Sentinel-1, the PASTIS-R part) and one very sharp
  satellite photo per patch (SPOT 6-7, 1.5 m pixels; a satellite, not an aircraft). 86.4 GB in
  total. "HD" refers to the SPOT photo.

**What the table says (the reasoning behind the plan).**

1. **MAESTRO is the largest verified gain on this dataset: +5.5 mIoU over U-TAE.** It has
   open code (Apache-2.0) and downloadable pre-trained weights. That makes it the model to
   replicate.
2. **The gain does not come from the extra sensors.** Taking away radar or the SPOT photo
   changes the score by less than half a point. Taking away Sentinel-2 destroys it. So the
   data the author already has is the data that matters.
3. **The gain comes from pre-training.** The same network without it scores 64.5; with it,
   68.6. That is +4.1 from "fill in the blanks" alone.
4. **But there is no Sentinel-2-only row in the paper.** Point 2 is an inference from two
   ablations. Measuring it directly is our first new result (RQ-A).
5. **The price is size.** ViT-Base against 1.09 M parameters. A government that must process a
   whole country on its own machines cares. That is why the second half of the thesis presses
   the knowledge back into the small model (RQ-B).

Looked at and not chosen: AnySat (smaller gain, needs 8 large GPUs); VistaFormer (kept as the
fallback teacher, Section 8); STU-Mamba (IEEE TGRS 2026) and SITSMamba (2024), because no
PASTIS mIoU or code could be verified for the first, and the second reports only accuracy on
small crops.

---

## 6. Part A: replicate MAESTRO on PASTIS (RQ-A)

**Source.** Labatie, Vaccaro, Lardiere, Garioud, Gonthier. *MAESTRO: Masked AutoEncoders for
Multimodal, Multitemporal, and Multispectral Earth Observation Data.* WACV 2026,
arXiv:2508.10894. Code: `github.com/IGNF/MAESTRO`. Weights:
`huggingface.co/IGNF/MAESTRO_FLAIR-HUB_base`.

**What the paper did on PASTIS-HD** (published settings, for reference):

- Input is cut into small 160 m squares: 16x16 Sentinel-2 pixels each, split into 2x2-pixel
  tokens. The year is divided into 16 time bins and one date is drawn from each bin, at random
  during training.
- Fine-tuning: AdamW, learning rate 1e-5, weight decay 0.01, 50 epochs, batch 48, cosine
  schedule with warm-up, averaged weights (EMA), flips and quarter-turns.
- Hardware: a national supercomputer. Training time is not stated.

**Our version.** Start from the released FLAIR-HUB weights (so we skip the expensive
"fill in the blanks" stage), switch off radar and the SPOT photo, fine-tune on fold 1 with
Sentinel-2 only. The fair published comparison is the **68.0** row (released weights, all
sensors). Our number is a new one: same model, Sentinel-2 only.

**Steps.**

1. Read the MAESTRO repository: find the PASTIS-HD config, how to drop sensors (the paper's
   Table 25 did it, so a switch exists), which folder layout the loader expects, and whether a
   run can resume after a Kaggle session ends. ~~Check that its "fold I" means train on folds
   1-3, validate on 4, test on 5~~ **Verified 2026-11-18: its split files are exactly our fold
   1** (1,455 / 482 / 496 patches). S2-only switch: `datasets.pastis_hd.filter_inputs=[s2]`;
   resume: `run.fit_ckpt_path`. Commands are in `notebooks/orchestration.ipynb`, Session B.
2. Point the loader at the PASTIS copy already on Kaggle. PASTIS-HD's Sentinel-2 files are the
   PASTIS files; confirm by file count and one array comparison.
3. **Time check, at most one GPU hour.** Load the weights, run a few hundred training steps
   with mixed precision at the largest batch that fits a T4's memory. Record samples per
   second and what the repository counts as one epoch. Project the full 50 epochs.
4. **Decision gate G1.**
   - Projected cost up to about 30 GPU hours: go, split over sessions with resume.
   - More: shrink in this order and re-project: fewer epochs; freeze the lower half of the
     network; smaller batch with gradient accumulation.
   - Still too much: stop, record the measurement as a finding ("not reproducible on free
     hardware, projected N hours"), and switch to the fallback teacher in Section 8.
5. Fine-tune. Test on fold 5. Write `results/maestro_s2/Fold_1/test_metrics.json` in the same
   format as ours, so `tools/collect_results.py` lists it.
6. If quota remains: one more run with radar added (needs the Sentinel-1 folders of PASTIS-HD)
   to test the paper's "sensors hardly matter" reading directly.

**Done when:** a table row "MAESTRO, Sentinel-2 only, fold 1, ours" exists next to
"MAESTRO, all sensors, fold I, published 68.0", with the honest note on what differs.

**Risks to state openly.** Our batch size will be smaller than the paper's 48, which can
change the result. The released weights were pre-trained on French data (FLAIR-HUB), which is
favourable for PASTIS and says nothing yet about Uzbekistan.

---

## 7. Part B: teach U-TAE with the teacher (RQ-B, RQ-C)

**The mechanism in plain words.** A label says "this pixel is wheat". The teacher says "this
pixel is 70 % wheat, 25 % barley, 5 % meadow". The second answer carries more information: it
tells the student which crops look alike and which pixels are unclear. Learning from such
answers is called *knowledge distillation*.

**Step B1. Save the teacher's opinions once.** New script `tools/export_teacher.py`, run on
Kaggle. For every patch of the **training folds only**: slide the teacher over the 128x128
patch in 16x16 windows with half-window overlap, average where windows overlap, and save the
raw scores (before softmax) as a `20 x 128 x 128` half-precision array. About 0.65 MB per
patch, under 1 GB in total. Also save the teacher's test-fold predictions separately, for
evaluation only (RQ-D); the student never reads those.

**Step B2. A dataset wrapper that hands the opinions to the student.** In
`src/learning/distill.py`: wraps the training dataset, loads the saved array by patch id
(`dataset.id_patches`), returns it beside the label. Two details that are easy to get wrong:

- Flips and quarter-turns must be applied to the image stack, the label **and** the teacher
  array, with the same random draw. Extend `SpatialAugment` to carry one extra tensor.
- `pad_collate` must batch the extra tensor. Check that it does before training.

**Step B3. The loss.** In plain words: part of the grade comes from the labels, part from
agreeing with the teacher.

```
loss = (1 - w) * cross_entropy(student, label)
     +      w  * t*t * KL( softmax(teacher / t)  ||  softmax(student / t) )
```

`w` is how much the teacher counts (start 0.5). `t` is a "softening" number (try 1, 2, 4): a
larger `t` makes the teacher's second and third choices more visible. Pixels with the void
label are left out of the first term. Flags: `--distill_from <folder> --distill_weight 0.5
--distill_temp 2`, all off by default.

**Step B4. Few dates for the student, all dates for the teacher.** While being taught, the
student sees only a random handful of the dates (`--temporal_subsample 8 32`, a wrapper in
`src/learning/augment.py` that keeps a random sorted subset). The teacher's opinion was formed
on the whole year. So the student must reach the full-year answer from partial evidence. This
is TEA's idea (2026) with an outside teacher instead of a copy of itself. It costs nothing
extra, because the teacher's answers are already saved, and it makes each epoch faster,
because fewer images pass through the network.

**Step B5. The experiment table.** Each row is one training run of U-TAE on fold 1.

| Row | Teacher | Dates seen in training | Purpose |
|---|---|---|---|
| S0 | none | all | the paper's settings, batch size 4: the honest starting line |
| S1 | none | random handful | the supporting recipe of Section 9, no teacher |
| S2 | MAESTRO | all | teacher alone |
| **S3** | **MAESTRO** | **random handful** | **the full method** |
| S4 | itself, averaged copy | random handful | TEA-style self-teaching, for comparison |

S1 and S3 with 3 seeds each. The headline number is

```
share of the gap recovered = (S3 - S1) / (teacher - S1)
```

**Step B6. Small follow-ups, only if S3 beats S1 clearly.**

- Which `w` and `t` matter (a few short runs).
- Teach on void pixels too: there the label is missing but the teacher still has an opinion.
- A slightly wider student (for example double the channel widths) to show how the gap closes
  with size. Report it in a separate table; it is no longer 1,087,260 parameters.

**What to expect.** Unknown, and that is the point of the experiment. Reasons for hope: the
student overfits (Section 2), and soft answers are a known cure; TEA moved U-TAE by 1.7 mIoU
with self-teaching alone. Reason for caution: the two models are built very differently. If
the gain is inside the seed spread, the thesis reports that plainly and leans on RQ-A, RQ-C,
RQ-D and the tool.

---

## 8. Fallback ladder, so the thesis cannot collapse

If gate G1 fails, the method of Section 7 stays exactly the same and only the teacher changes.

1. **Teacher B: a small-model committee.** Replicate VistaFormer (2024; 1.25 M parameters;
   published 65.5 five-fold, 64.8 on fold 1; trained by its authors in 8-12 hours on two V100
   GPUs, on 32x32 crops with batch 32). Average its predictions with two or three U-TAE runs.
   A committee of different models is usually better than any member; measure it. This still
   satisfies "replicate a newer model that beats U-TAE". Notes: the paper is not
   peer-reviewed, no weights are released, the repository has no licence, and its
   "neighbourhood attention" variant needs an extra compiled package, so use the standard
   attention variant.
2. **Teacher C: the model itself.** Row S4 above. Always available, no new model.

One free check to do in any case: upstream's own trained U-TAE weights are said to be on
Zenodo (see the `utae-paps` README; verify). Running `test_semantic.py` on them shows whether
our evaluation code reproduces the published score. If it does, every later number of ours is
easier to defend.

---

## 9. Supporting recipe for the student (rows S0 and S1)

Not the thesis, but the student must be trained well or the comparison is unfair. Every item
is something the 2026 papers themselves do.

| Flag | Plain words | Who does it (published) |
|---|---|---|
| `--batch_size 4` (exists) | the paper's batch size | U-TAE |
| `--optimizer adamw --weight_decay 1e-2 --warmup_epochs 5` + `--lr_schedule cosine` (exists) | small first steps, then a smoothly shrinking step size | MAESTRO, PTAViT3D |
| `--augment` (exists) | flips and quarter-turns | MAESTRO |
| `--temporal_subsample 8 32` | a random handful of dates per sample | MAESTRO, PTAViT3D, TEA |
| `--ema 0.999` | evaluate a running average of the weights; cures the shaking of Section 2 | MAESTRO, TEA |
| `--amp` | 16-bit arithmetic on the GPU, faster on a T4 | PTAViT3D |

Notes: keep the learning rate at 0.001 for U-TAE (the 1e-5 in the papers belongs to large
pre-trained models). With `--ema`, save the averaged weights under `state_dict` in
`model.pth.tar` and keep live weights, averaged weights and optimiser state in `last.pth.tar`
for `--resume`. `--class_weights` exists; PTAViT3D reports good scores "without focal loss or
re-weighting", so treat it as a test, not an assumption. L-TAE masks padded dates with `-1e3`
(`src/backbones/ltae.py:237`), which is safe in 16-bit.

---

## 10. Part C: trust (RQ-D)

**Why it belongs in the thesis.** A 2025 Google DeepMind study on this same dataset found
that transformer models are clearly better than convolutional ones at flagging their own
mistakes. Our teacher is a transformer and our student is convolutional. So: **does a student
taught by a transformer also learn when to doubt itself?** No one has measured that.

- **C1. Error-detection curves.** For teacher, S1 and S3 on the test fold: sort pixels (and
  fields) from least to most confident and plot how many of the mistakes are found in the
  least-confident X %. Report AUROC (the chance that a wrong prediction has lower confidence
  than a right one; 50 % is useless). Script `tools/reliability.py`, output
  `reliability.json`.
- **C2. Honest percentages.** Find one number `T` on the validation fold so that
  `softmax(scores / T)` matches how often the model is really right. Save it in
  `calibration.json`; the viewer applies it. Report the gap between stated and real confidence
  before and after.
- **C3. A list of plausible crops with a guarantee** (conformal prediction; Mossina et al.,
  CVPR Workshops 2024). Per field: the shortest list of crops that contains the true one at
  least 90 % of the time. Sure fields get one crop, hard fields two or three. Tuned on
  validation fields, checked on test fields. Limits to say aloud: the promise is an average
  over fields, and it only holds for data like the data it was tuned on.

---

## 11. Part D: the government tool (RQ-E)

**Who really needs this.**

- *European Union.* Every member state must run an Area Monitoring System that checks
  satellite images against farmers' declarations (Regulation (EU) 2021/2116, Article 70). The
  rules were tightened recently: Regulation (EU) 2025/2649 added a yearly quality check
  (Article 70a) and Delegated Regulation (EU) 2026/149 sets out how.
- *Uzbekistan.* Uzcosmos runs state space monitoring of farmland, including crop types and
  areas for cotton and wheat; a presidential decree of 13 March 2026 (PD-99) and an
  Uzcosmos-Agrobank memorandum extend it; since August 2025 farmers enter their crops into a
  digital platform themselves. *(From news summaries. The author works there and must confirm
  before any of this goes on a slide.)*

Both need the same thing: compare what was declared with what the satellite shows, field by
field, and send inspectors only where it matters. PASTIS labels are French farmers'
declarations, so the dataset fits this use exactly.

**Why the small student matters here (the cost argument).** Our test log says U-TAE predicts
about 490 patches in 80 seconds on one free GPU, data loading included. Four million hectares
of farmland is about 24,000 patches, so roughly **one hour on one free GPU** (an estimate from
our own log; downloading and preparing images not counted). Measure the teacher the same way
and put both numbers on one slide.

**Items.**

- **D0. Field outlines in the sample bundles.** Extend `notebooks/export_samples.py` with
  `instances` and `parcel_ids`; re-export on Kaggle. If missing, `load_sample` falls back to
  connected regions and says so in `warnings`.
- **D1. Field view.** New entry in the existing radio group. One colour per field, from the
  averaged probabilities of its pixels. Click a field: declared crop, predicted crop,
  confidence, list of plausible crops, hectares, most important dates.
- **D2. Declaration check.** Green: first choice equals the declared crop. Yellow: declared
  crop is in the plausible list. Red: it is not in the list. Because of C3, an honest
  declaration turns red at most about 10 % of the time, and that rate is chosen in advance.
  `tools/simulate_declarations.py` swaps the declared crop of a random share of test fields
  and reports how many turn red. Always label this "simulated".
- **D3. Region table.** `notebooks/export_region.py` writes one row per field for the whole
  test fold (about 25,000 fields, a few MB). The viewer gets a "Region" page: totals per crop,
  number of red fields, and a work list sorted by area times confidence of disagreement.
- **D4. Areas with error bars.** Counting coloured pixels over-counts some crops and
  under-counts others. Correct the counts with the test fold's confusion matrix and get the
  error bar by re-drawing whole patches at random (bootstrap). A 2024 Stanford paper (Kluger
  et al.) shows why uncorrected map counts mislead and how to get valid intervals.
- **D5. "What did we know on 1 June?"** Cut the series at a date and predict. Works because
  the student was taught on partial years (Step B4). Curve of mIoU by month, computed on
  Kaggle; a control in the viewer re-runs the model on the dates up to the current frame.
- **D6. Exports.** GeoJSON of field outlines with all attributes, CSV work list, one-page
  printable report.
- **D7. Teacher versus student, live.** The server takes two result folders; a "Compare" mode
  colours the pixels where the two models differ. With saved teacher predictions in the
  bundle, the viewer can show the teacher's map without running the large model on a laptop.
- **D8. Road to Uzbekistan (a slide, not code).** A France-trained model cannot be used there
  as it is: other crops, other calendar, irrigation. The path: open field labels exist
  (Remelgado et al., thousands of polygons, 97.7 % in Uzbekistan, cotton and wheat dominant);
  a 2024 study already maps cotton across Uzbekistan from Sentinel-2 (Jaloliddinov et al.);
  unlabelled pixels become "void", which U-TAE already ignores; continue training from the
  PASTIS weights.

---

## 12. Tooling that everything above needs

- `--run_name` in `train_semantic.py` and `test_semantic.py`; results go to
  `<res_dir>/<run_name>/Fold_k/`.
- `tools/collect_results.py`: one table of all runs (flags that differ, epochs, validation
  and test mIoU, seconds per epoch). This is the thesis table.
- `test_semantic.py` switches: `--n_dates K --date_seed s` (K dates, chosen repeatably from
  the patch id), `--until YYYY-MM-DD`. Each writes `test_metrics_<tag>.json`.
- Two runs at once on Kaggle's two GPUs (`CUDA_VISIBLE_DEVICES=0` and `=1`, two workers
  each). Never split one run over both: that halves the batch per GPU.
- Refresh `notebooks/orchestration.ipynb`: drop the dead cell, batch size 4, two-GPU launch.

---

## 13. Order of work, with gates

Stop after each line and explain it to the author.

1. Tooling of Section 12 and the flags of Section 9, all off by default (laptop).
2. D0 exporter change (laptop).
3. **Kaggle, short session.** MAESTRO time check and gate G1 (Section 6, steps 1-4). In the
   same session on the second GPU: start row S0.
4. **Kaggle.** MAESTRO fine-tune (or Teacher B if G1 failed); row S1 on the second GPU.
5. `tools/export_teacher.py`, then Section 7 code: wrapper, loss, flags (laptop + Kaggle).
6. **Kaggle.** Rows S2, S3, S4; then seeds for S1 and S3.
7. Meanwhile on the laptop: C1-C3 and D1, D2, D4, D6 against the current checkpoint. They
   work with any checkpoint and get better numbers when S3 arrives.
8. **Kaggle.** Region export, date-robustness and early-season curves, teacher timing.
9. D3, D5, D7 in the viewer. Put the final student's files in `results/` so the top bar, the
   slides and the demo agree.

If time is short, the smallest set that still carries the thesis: G1 and MAESTRO fine-tune;
rows S1 and S3 (one seed, said so); C1; D0, D1, D2.

**Deadline (set 2026-11-18): the defence is 14 December 2026, 26 days away.** Training is
optional for this simulated defence (Section 1), so work in two tiers:

- **Tier 1, must exist by about 7 December** (leaves a week for slides and rehearsal): the
  tooling; the MAESTRO time check (gate G1, one GPU hour, a real measured cost); the tool
  items D0, D1, D2 against the current checkpoint; and a table of *expected* values for every
  row not yet measured, each with its basis written next to it (e.g. "expected about 68,
  basis: MAESTRO Table 25 shows removing radar or SPOT costs at most 0.2"; "expected gain for
  the student, basis: TEA lifted an unchanged U-TAE from 61.40 to 63.09"). The slides and the
  viewer say "expected" for these rows.
- **Tier 2, if G1 passes and quota allows:** MAESTRO fine-tune on GPU 0 and row S1 on GPU 1 in
  parallel, then S3. Each measured row replaces its expected row; nothing else changes.

Always keep the expected and measured columns apart. A measured number that is worse than
expected is shown as it is.

---

## 14. The story for the defence

1. Crop maps from satellites are now a legal duty in the EU and a state programme in
   Uzbekistan.
2. We rebuilt a published small model (U-TAE) and measured it honestly on our own hardware.
3. We reproduced the strongest published model on the same data (MAESTRO, 2026), on free
   hardware, and measured something its paper did not: Sentinel-2 alone.
4. We used it as a teacher for the small model, which also learned to work from few dates.
5. We measured what survived: accuracy, robustness to missing dates, and knowing when it is
   wrong.
6. The result runs on a laptop and turns a map into a checking tool with a false-alarm rate
   chosen in advance.

Hard questions and honest answers:

- *"Why not just use the big model?"* Cost and independence: the small one covers a country's
  farmland in about an hour on one GPU and runs on an agency's own machines.
- *"Your teacher saw French data in pre-training. Is that fair?"* It is the released model,
  used as published. It is a limit for transfer to other countries, and we say so.
- *"Is one fold enough?"* It is an indication. Five folds is the comparable number and is
  listed as the next step if not done.
- *"What if distillation gave nothing?"* Then that is the finding, with the seed spread to
  prove it, and the replication, the Sentinel-2-only result and the tool still stand.
- *"Would it work in Uzbekistan?"* Not as it is. Section 11 D8 is the path.
- *"Is this state of the art?"* The teacher is the best published result we could verify on
  this dataset. The student is not, and is not meant to be.

---

## 15. References

The author's rule: **2024 or newer.** Checked on 2026-11-15. **[V]** = page read or details
confirmed. **[P]** = recorded as verified in `CLAUDE.md`. **[S]** = seen only as a search
summary; open the source before citing.

The model to replicate, and its rivals
- [V] Labatie, Vaccaro, Lardiere, Garioud, Gonthier. MAESTRO: Masked AutoEncoders for
  Multimodal, Multitemporal, and Multispectral Earth Observation Data. WACV 2026.
  arXiv:2508.10894. Code github.com/IGNF/MAESTRO (Apache-2.0).
- [V] Astruc, Gonthier, Mallet, Landrieu. AnySat: One Earth Observation Model for Many
  Resolutions, Scales, and Modalities. CVPR 2025 (Highlight). arXiv:2412.14123. MIT.
- [V] MacDonald, Jacoby, Coady. VistaFormer: Scalable Vision Transformers for Satellite Image
  Time Series Segmentation. arXiv:2409.08461, 2024. Preprint.
  github.com/macdonaldezra/VistaFormer (no licence file).
- [P] Diakogiannis et al. PTAViT3D. Remote Sensing of Environment, 2026.
  doi 10.1016/j.rse.2026.115695. arXiv:2409.13568v3.
- [P] Kang et al. TEA. arXiv:2601.04956, 2026. Preprint.
- [S] Li, Wang, Wu, Tao. STU-Mamba. IEEE Trans. Geosci. Remote Sens., 2026.
- [S] Qin et al. SITSMamba for Crop Classification based on Satellite Image Time Series.
  arXiv:2409.09673, 2024.

Teaching a small model with a large one
- [S] Generalised Distillation of Geospatial Foundation Models. NeurIPS 2026
  (neurips.cc/virtual/2026/163753). Authors not yet checked.
- [S] TEDI: Unpaired Expert Distillation for Efficient GeoFMs Across Modalities. NeurIPS 2026.
- [S] JEDI: JEPA-to-Edge Distillation for Efficient Cropland Segmentation from Satellite
  Imagery. arXiv:2609.07915, 2026.
- [S] Jakubik et al. TerraMind: Large-Scale Generative Multimodality for Earth Observation.
  ICCV 2025. arXiv:2504.11171.

Trust
- [S] Rey, Mnih, Neumann, Overlan, Purves (Google DeepMind). Uncertainty evaluation of
  segmentation models for Earth observation. arXiv:2510.19586, 2025. Uses PASTIS.
- [V] Mossina, Dalmau, Andéol. Conformal Semantic Image Segmentation: Post-hoc Quantification
  of Predictive Uncertainty. CVPR Workshops 2024, pp. 3574-3584.
- [S] Marchante Arjona et al. Class-conditional robust conformal prediction for multispectral
  images. PMLR vol. 266, 2025.

Government use
- [V] Regulation (EU) 2021/2116, Article 70, as amended by Regulation (EU) 2025/2649
  (Article 70a); Commission Delegated Regulation (EU) 2026/149. EUR-Lex.
- [S] Uzbekistan: Presidential Decree PD-99 of 13 March 2026; gov.uz/en/uzspace; kun.uz,
  1 August 2025.
- [S] Kluger et al. Regression coefficient estimation from remote sensing maps.
  arXiv:2407.13659, 2024. (Bias of counting map pixels; valid intervals.)
- [S] Jaloliddinov et al. Cotton mapping across Uzbekistan from Sentinel-2. Agronomy 14(1):75,
  2024. doi 10.3390/agronomy14010075.

**Three unavoidable exceptions to the 2024 rule**, to be listed apart as "base model and
data": U-TAE and PASTIS themselves (Garnot & Landrieu, ICCV 2021), because the whole project
stands on them; the Central Asia label set (Remelgado et al., Scientific Data, 2020), because
it is the data and has no newer replacement; and Regulation 2021/2116, because it is the law
itself. The original inventors of knowledge distillation, masked autoencoders and AdamW are
older than 2024 and are **not listed here**. Whether to name them is the author's decision
(Section 16, question 4).

---

## 16. Open questions for the author

1. ~~When is the defence?~~ Answered 2026-11-18: 14 December 2026, simulated (Section 1).
2. ~~Which Kaggle GPU?~~ Answered 2026-11-18: T4 x2, 12 h per session. Weekly quota still
   unconfirmed.
3. **Do the files of the 85 % / 65 mIoU run exist?** If yes, they become a row in the table.
4. **Old inventors in the reference list.** A committee may ask "who invented distillation?".
   The safe format is the one you already use in the Computer Vision proposal: one group
   "recent work, 2024-2026" and one short group "classic methods". Say if you want that.
5. **Is the Uzbekistan part a slide, or real follow-up work at Uzcosmos?**
