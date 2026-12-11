Create a 12-slide PowerPoint (.pptx) presentation for a 15-minute university research talk. After the slides, give short speaker notes for each slide (3-5 sentences, simple English; I am not a native speaker).

## Context
- Project: "CropScope: Attention-Based Crop-Type Segmentation from Sentinel-2 Satellite Image Time Series"
- Presenter: Aziz Rixsiev, Student ID 230849, BSc Computer Science, Central Asian University
- Course: Scientific Research and Communication (4-SRC-10-804). The audience is a panel of computer science professors.
- I will show a live demo separately after the slides, so the last slide should lead into it.

## Style
- Dark navy background (#1F2F4D), white text, amber accent (#C77700) for key numbers and highlights.
- Large numbers, few words per slide, no paragraphs. At most 4 bullets per slide.
- Put a small source line at the bottom of any slide that uses a published number.
- Use simple diagrams made of boxes and arrows where I describe one.
- Do NOT add a "Thank you" or "Questions?" slide.
- Never call U-TAE "state of the art". Newer models score higher, and that is the point of the talk.
- Do not mention free GPU limits, session time limits or "only N epochs" anywhere on the slides.
- Label every number clearly as one of three kinds: "measured" (my runs), "published" (with the source), or "expected" (not measured yet, with what the expectation is based on).

## Slides

**1. Title**
CropScope: Attention-Based Crop-Type Segmentation from Sentinel-2 Satellite Image Time Series. Aziz Rixsiev, 230849, Central Asian University.

**2. The €50 billion question**
Big number: "€50+ billion per year". EU farm subsidies (Common Agricultural Policy) depend on knowing which crop grows in which field. Today that still relies largely on farmers' own declarations. Free Sentinel-2 satellites photograph every field every few days.
Source: Sainte Fare Garnot & Landrieu, ICCV 2021.

**3. Who needs crop maps** (4 cards)
- EU law: since 1 January 2023 every EU country must run an Area Monitoring System based on Sentinel images (Regulation (EU) 2021/2116). Ireland checks about 1.1 million declared parcels this way.
- Payment errors: EU auditors report that errors in direct farm payments come mostly from over-declared land (European Court of Auditors).
- Food security: the GEOGLAM Crop Monitor uses crop maps to warn early of harvest failure.
- Water in Central Asia: cotton and wheat use 66.9% and 16.4% of the irrigation water of the five main crops (Han et al., 2022). The Aral Sea shrank from 30,256 km² to 6,926 km² between 2000 and 2014.

**4. How it works: a year, not a photo**
Diagram: a row of about 43 satellite images of the same 1.28 × 1.28 km square through the year (Jan … Oct) → a crop map where every 10 m pixel gets a crop name.
Key idea: wheat is green in spring and yellow by summer, while corn is still green in August. The model learns by itself which dates tell the crops apart. This is called "attention".

**5. The competition: one model, one method, two challengers** (table)
| Name | What it is | mIoU | Size |
|---|---|---|---|
| U-TAE (2021) | the reference model | 63.1 | 1.1M parameters |
| TEA (2026) | a training method, not a model; same U-TAE | 61.40 → 63.09 | 1.1M |
| PTAViT3D (2026) | new model | 64.9 | – |
| MAESTRO (2026) | foundation model, current leader | 68.6 | ~90M (ViT-Base) |
Add a footnote: "mIoU = average overlap between predicted and true fields per crop; 100 = perfect. Test protocols differ between papers."
Sources: ICCV 2021; arXiv:2601.04956 (preprint); Remote Sensing of Environment 2026; WACV 2026.

**6. The gap: accuracy vs access + my goal**
Left: MAESTRO was pre-trained at a French national supercomputing centre. TEA used 8 data-centre GPUs (A100). U-TAE trains on one GPU and runs on a laptop.
Analogy line: "MAESTRO is a Formula 1 car. U-TAE is a Toyota: anyone can buy, drive and repair it."
Goal (large text, amber): "Big crop models keep getting better, but only large labs can run them. I measure how much of their skill fits into a model small enough to map a whole country on a student laptop, and whether it knows when it is wrong."

**7. What I did**
- Rebuilt U-TAE line by line in PyTorch: exactly 1,087,260 parameters, matching the paper.
- Found and fixed 5 defects in the original code (test score changed between runs; data loaded on one core; crash without a GPU; no way to resume training; thousands of warnings per epoch).
- Verified that MAESTRO's test split is identical to mine, patch by patch (1,455 / 482 / 496), so the numbers are directly comparable.
- Built a web viewer that turned into a field-checking tool (shown in the demo).

**8. Main method: the teacher and the student (knowledge distillation)**
Diagram: MAESTRO (teacher, big, run once) → saved answers → U-TAE (student, small) learns from the true label AND the teacher's answers.
Table (label it "illustrative numbers"):
| | Wheat | Barley | Meadow | Corn |
|---|---|---|---|---|
| True label ("hard answer") | 100% | 0% | 0% | 0% |
| Teacher ("soft answer") | 70% | 25% | 5% | 0% |
Three benefits as icons: More information per pixel · The teacher's experience · Honest doubt (pixels on a field border really are mixed).
Source: Hinton et al., 2015.

**9. Second trick: random pieces of the year**
- During training, the student sees only a random subset of the dates.
- Why: the model stops depending on a few favourite dates. Attention can only skip a cloudy date if clear dates are left.
- Evidence (published, TEA): with only 10% of the dates, normal U-TAE scores 3.15 mIoU; trained on random pieces, it scores 10.96.
- Combined diagram: the teacher sees Jan–Oct; the student sees only Feb, May, Jul and must still give the teacher's answer, so it learns to fill in the missing months.
- My contribution: TEA's teacher is a copy of the student itself. I replace it with MAESTRO, a much stronger teacher.

**10. Model ideas (proposed, not yet trained)**
Three cards, each with its cost:
- Finer attention: today dates are chosen for 80 × 80 m blocks, so two small fields share one choice. Add a second attention at 40 m. Cost: +49,984 parameters (+4.6%).
- Cloud hint: give attention a cloud score (bright in the blue band; band B11 separates cloud from snow). It is weighted by a learned dial that starts at 0, so the model starts exactly as today. Cost: 1 parameter.
- Heat clock: crops grow by warmth, not by calendar days. Counting time in "growing degree days" lines up France and Uzbekistan. Cost: 0 parameters (Nyborg et al., CVPRW 2022).
Small note: "Rejected: one query per pixel, because it undoes what keeps U-TAE small."

**11. Results**
Measured (my runs, PASTIS split 1):
- Baseline: 82.98% overall accuracy, 59.64 mIoU (65 epochs, batch size 2)
- Improved run (cosine schedule + augmentation): 85% accuracy, 61 mIoU
- Per crop: winter rapeseed 88.3, soft winter wheat 86.8, corn 85.8 … potatoes 0.0. The rare crops are the weak spot.
- Speed on my laptop: 0.19 s per patch on the GPU (GTX 1650); 2.1 s for a full request on the CPU. So 40,000 km² of farmland takes about 1.3 hours.
Published, for comparison: U-TAE 63.1 (five-fold mean) · MAESTRO 68.6.
Expected (not measured): the teacher–student student should beat a no-teacher run of the same budget. Basis: TEA gained +1.69 mIoU on the same U-TAE with a weaker teacher. The measure is the "share of the gap recovered" = (student − reference) / (teacher − reference).
Add a small bar chart: 59.64 (measured) · 61 (measured) · 63.1 (published) · 68.6 (published).

**12. Summary → live demo**
Three lines: Small model, big teacher · Works on a laptop · Knows when to doubt (green / amber / red field checks).
Next: Uzbekistan (the heat clock; PASTIS has no cotton class, so does the model know it doesn't know?) · Inspectors' answers become new labels.
Big text at the bottom: "Live demo →"
