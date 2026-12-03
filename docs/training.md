# How the two models were trained

This project trained two models:

- **The line reader** reads one printed line at a time. It is a CTC recogniser fine-tuned from `mjurukov/macedonian-ocr-v8`.
  The code is `mkgazette.train.line_data` and `mkgazette.train.line_reader`, and the settings are in `train/line_reader.json`.
- **The page reader** reads a whole page image into text. It is a LoRA fine-tune of `Qwen/Qwen3.5-2B-Base`, merged into the
  base. The code is `mkgazette.train.page_data` and `mkgazette.train.page_reader`, and the settings are in
  `train/page_reader.json`.

Neither training can be repeated bit for bit (see "What cannot be reproduced" under each model). The code here is the code that
ran, with its storage and machine handling taken out. With the settings files, the same data and a similar GPU, it trains a
similar model. The data recipes are exact: given the same inputs, the code here makes the same training sets. This was checked
against the stored sets; the numbers are under "Checked".

**Most training labels are outputs of other models.** No person checked them.

- Many line labels, and about half of the page labels, are readings by **Claude Haiku 5.5** (Anthropic).
- Other labels come from these models:
  - the project's earlier fine-tuned **Qwen3.5-0.8B** page reader;
  - **indra-ocr 1.1.2**;
  - **ABBYY FineReader**, whose OCR text layer the scanned PDFs carry.
- Only the born-digital pairs have exact labels: the publisher's own text.

The counts are below.

---

## The line reader

### Base model and licence

- **Base model:** `mjurukov/macedonian-ocr-v8` on Hugging Face, revision `145c91a9d4a30963a8584142b282383231b9b03b`.
  - It is a PaddleOCR recognition model for Macedonian Cyrillic, fine-tuned on scanned books.
  - It has a PPLCNetV3 backbone (scale 0.95), an SVTR neck and a CTC head over 172 characters, with input height 48.
  - Its model card states the licence **CC BY 4.0**. Attribution is required, and changes must be indicated.
- **Attribution, to ship with the model:** "Fine-tuned from *Macedonian OCR V8* (`mjurukov/macedonian-ocr-v8`, Hugging Face),
  licensed under CC BY 4.0. Changes: the output layer was widened from 173 to 205 classes and the whole network was trained
  further on lines of the Official Gazette of North Macedonia."
- **PaddleOCR**, whose model classes the training builds on, is Apache-2.0. It was cloned from branch `release/3.3`.
  - The training machines recorded no commit.
  - The branch's head on the training day was `c0522b89e2218741f174ec8b45588dec93fa66b3`. That commit is dated 2026-01-19, and
    the branch has not moved since. This was read from the public repository on 2026-12-02.
  - Use that commit.
- **PaddlePaddle:** 3.3.1, the CUDA 12.6 GPU build, for training.

### Data (`train.line_data`)

**Lines and labels**

- A training line is one line of Tesseract's layout on a real Gazette page, cut at 300 dpi.
- Its label is the string that two or more readers give it, character for character.
- The readers are:
  - the PDF's own text layer (the ABBYY layer on old print);
  - Claude Haiku 5.5's page read;
  - the earlier 0.8B page reader;
  - indra-ocr.
- Tesseract decides where the lines are, but never a character of a label.
- A veto drops 3,909 drawn lines. In each, indra and one other reader agree on к г з, while Tesseract shows ќ ѓ ѕ.
- Born-digital pages add exact pairs: a line crop, and the PDF's own words in that box.

**Which pages**

- Dev half only.
- No held-out group: the 1970s and one producer's issues are held out.
- No page of the truth set: 3,918 pages, whose qualifying lines (43,060) were dropped.
- One PDF in 25, by hash, gives validation lines only.

**Groups and sizes**

`train` and `val` are lines drawn. "Trained on" is what reached the trainer: vetoed lines are out, and so are lines the
widened character set cannot spell (806) or that are too wide or too short for CTC (300).

| Group | Pages | train | val | Pages (train) | PDFs (train) | Trained on |
|---|---|---|---|---|---|---|
| e45 | 1945-59, old print | 274,483 | 3,004 | 7,923 | 770 | 273,559 |
| e60 | 1960-69 | 300,015 | 3,004 | 5,129 | 465 | 298,899 |
| e80 | 1980-90 | 300,028 | 3,006 | 6,328 | 593 | 299,239 |
| e91 | 1991-2001 | 300,026 | 3,004 | 6,040 | 406 | 299,380 |
| mod | 2002-25, image pages | 300,032 | 3,011 | 14,679 | 1,753 | 299,116 |
| modx | 2002-25, born-digital (exact) | 421,669 crops | 17,122 crops | 3,600 pages | 1,302 PDFs | 421,098 |
| **all** | | | | | | **1,891,291** |

**Crops**

- 1,417,233 scan crops were cut from the PDF at 300 dpi.
- 72,379 were cut from the 200-dpi render, enlarged 1.5 times, because their PDF is over 20 MB.
- The exact pairs come from 3,600 born-digital pages: 438,791 crops.

**Who gave the label: training lines by agreeing readers**

| Readers that agree | Lines | Share |
|---|---|---|
| text layer + Haiku + indra | 523,371 | 27.7% |
| text layer only (born-digital, exact) | 421,098 | 22.3% |
| text layer + indra | 267,255 | 14.1% |
| text layer + Haiku | 258,909 | 13.7% |
| Haiku + indra | 134,509 | 7.1% |
| Haiku + 0.8B reader + indra | 72,380 | 3.8% |
| text layer + 0.8B reader | 64,642 | 3.4% |
| 0.8B reader + indra | 59,981 | 3.2% |
| text layer + 0.8B reader + indra | 52,797 | 2.8% |
| Haiku + 0.8B reader | 27,780 | 1.5% |
| text layer + Haiku + 0.8B reader + indra | 6,786 | 0.4% |
| text layer + Haiku + 0.8B reader | 1,783 | 0.1% |

**How much comes from model outputs**

- Claude Haiku 5.5 is among the agreeing readers on **1,025,518 lines (54%)**.
- On 294,650 lines (16%), every agreeing reader is a model: Haiku, the 0.8B reader or indra. No text layer is among them.
- On scanned pages the text layer is itself ABBYY FineReader's OCR, so only the 421,098 born-digital lines are free of any
  model's reading.

Per group:

| Group | Lines with Haiku among the readers | Lines with no text layer among them |
|---|---|---|
| e45 | 110,275 | 26,379 |
| e60 | 262,671 | 24,431 |
| e80 | 261,168 | 27,355 |
| e91 | 262,943 | 63,414 |
| mod | 128,461 | 153,071 |
| modx | 0 | 0 |

**Advertisement pages.** The draw did not leave out the advertisements part (Огласен дел), whose notices name private persons.
331,002 training lines (17.5%) come from pages inside an advertisements part or on the page just before one: 302,141 inside, 28,861
on the page before. 195,043 of them are born-digital exact pairs, 46% of that group. The published training list leaves those
pages out.

**Seeds and inputs.** Every choice by hash is salted with a seed string. The shipped set's seed string is not in this repository;
the shipped set itself is published as a list of lines instead. The default seed draws a different set, made the same way.

### Settings (`train/line_reader.json`)

**Starting point**

- The start is the public model, converted to a trainable graph.
- The conversion is checked against the official predictor: the largest difference was 1.1e-6.
- The head is widened to 205 classes. There are 32 new characters, each starting from a look-alike where one exists (ћ from ќ,
  ђ from ѓ, ...).

**What trains, and how**

- The whole network trains: the neck's `use_guide` is off. BatchNorm statistics stay frozen.
- Optimiser: Adam, learning rate 1.5e-4, L2 3e-5, gradient norm clipped at 5.
- Schedule: warm-up over 300 steps, then a cosine to 2% of the learning rate, over **110 minutes of training clock**.
- Seed 2.

**Batches**

- A batch is one group at random, one bin of 512 lines of like width, and as many lines as fit 16,000 columns at height 48.
- Half the batches get a contrast and brightness change; half of those also get noise.

**Validation**

- 250 validation lines per group are read every 6 minutes.

### Hardware, time, cost

**Data build**

- One 32-vCPU CPU machine (AWS c7i.8xlarge, spot), 44 minutes in all:
  - labels: 3.6 minutes;
  - draw: 2.3 minutes;
  - crops: 22 minutes;
  - exact pairs: 16 minutes.
- Cost: $0.31.

**Training**

- One NVIDIA A10G (24 GB) on AWS g5.xlarge spot machines.
- Two machines were taken back by AWS, and each next one went on from the last checkpoint:
  - steps 0-6,854 ran on the first machine;
  - steps 6,854-7,982 ran on the second;
  - steps 7,982-25,062 ran on the third.
- The three machines ran 2.79 hours in all and cost $1.56. A second training job with the same settings, from another start,
  shared the GPU, so about $0.78 of that belongs to this model.
- The training clock (110 minutes) counts only checkpointed work. It ran 25,062 steps and saw 694,875 lines, about 0.37 of an
  epoch. Peak GPU memory was 4.9 GB.

**Quality**

- Character error on the validation lines (rule-made labels, not hand-checked):
  - e45 0.30%;
  - e60 0.15%;
  - e80 0.90%;
  - e91 1.25%;
  - mod 0.68%;
  - modx 0.30%.
- Character error on the truth set's test half (the line boxes are the truth set's own, which flatters a line reader):
  - 0.56-0.59% for 1945-89;
  - 1.25% for 1990-2001;
  - 2.2-2.3% for modern image pages.

### What cannot be reproduced, and why

- **The schedule follows the wall clock.** The number of steps, and so the weights, depend on the machine's speed. Here that
  also includes the second job sharing the GPU.
- **Two resumes.** Work after a lost machine's last checkpoint was lost and done again. The batch sampler's random stream starts
  afresh at every resume. The first machine checkpointed every 10 minutes, the later ones every 5.
- **The GPU.** CTC and convolution kernels on the GPU are not bit-exact from run to run.
- The shipped weights are fixed by their SHA-256 in `mkgazette.line_reader.MODEL_FILES`.

---

## The page reader

### Base model and licence

- **Base model:** `Qwen/Qwen3.5-2B-Base` on Hugging Face, revision `b1485b2fa6dfa1287294f269f5fb618e03d52d7c`, licence
  **Apache-2.0**.
- The shipped model is the base with a LoRA adapter merged in.
- The base model's licence and notice ship with it, with this statement of change: "fine-tuned with LoRA (rank 16) on pages of
  the Official Gazette of North Macedonia and merged".

### Data (`train.page_data`)

**The draw**

- 6,000 training pages and 300 validation pages, drawn from real-scan pages.
- The pages are dev half, in no held-out group, not of 2009 or 2019, and not from an issue of an earlier evaluation.
- Every drawn page holds a label of one of three kinds (see the module text).
- The draw is balanced over series, era and page class, and inside those over page type, with at most 4 pages per PDF.
- Filters on the label (empty, truncated, repetition, dropped words, script flip, modernised spelling) dropped 390 pages, which
  left **5,610 scan pages**.

**Born-digital pairs**

- **1,870 born-digital pairs** were added, a third as many as the scan pages.
- Each is a born-digital page rendered at 200 dpi, with its PDF layer text.
- Presets: none 575, mild 350, medium 575, scan-like 370.
- Years 2002-2025, not 2009 or 2019.

The total is **7,480 examples**.

**Training examples by label source**

| Source | Examples | What it is |
|---|---|---|
| Claude Haiku 5.5 | 2,812 | Haiku's page reading, as read |
| Born-digital | 1,870 | The PDF's own text: exact |
| ABBYY layer | 1,657 | ABBYY FineReader's text layer, with near-certain corrections; both CPU readers confirm the page |
| Earlier pipeline's text: 0.8B reader | 999 | The earlier Qwen3.5-0.8B page reader's reading, corrected by a vote of indra and Tesseract |
| Earlier pipeline's text: ABBYY layer | 124 | The corrected ABBYY layer |
| Earlier pipeline's text: CPU vote | 13 | indra and Tesseract |
| Earlier pipeline's text: Haiku | 5 | Haiku, or Haiku and the 0.8B reader |

So **2,817 of 7,480 examples (38%) are Claude Haiku 5.5 outputs**. Another 1,012 (14%) are other models' readings. 1,781 (24%)
are ABBYY's OCR layer. Only the 1,870 born-digital examples (25%) are exact.

The earlier 0.8B reader was itself trained on born-digital pairs and on ABBYY pages that the CPU readers confirmed.

**Kept scan pages by era and source**

| Era | Haiku | ABBYY layer | Earlier text |
|---|---|---|---|
| 1945-49 | 352 | 4 | 63 |
| 1950s | 295 | 145 | 124 |
| 1960s | 94 | 561 | 199 |
| 1980s | 242 | 608 | 163 |
| 1990-92 | 387 | 78 | 17 |
| 1993-94 | 214 | 0 | 1 |
| 1995-2001 | 587 | 261 | 3 |
| 2002-03 | 4 | 0 | 2 |
| 2004-20 | 410 | 0 | 316 |
| 2021-25 | 227 | 0 | 253 |

**Images and targets**

- Each image is the page drawn in grey at 200 dpi, turned upright, and shrunk so that its long side is at most 1,540 px.
- Targets are cut at 3,000 tokens; 230 examples were cut.

**Advertisement pages.** 729 of the 7,480 examples (9.7%) are pages inside an advertisements part or just before one: 348 born-digital
pairs and 381 scanned pages. The published list leaves them out.

**Seeds.** As for the line reader, the shipped draw's salt strings are not in this repository.

### Settings (`train/page_reader.json`)

**LoRA**

- r 16, alpha 32, dropout 0.05, no bias.
- It sits on every attention, MLP and linear-attention projection of the language model: 16,819,200 trainable parameters.
- The vision tower and the embeddings are frozen.

**Optimiser and schedule**

- torch AdamW: learning rate 1e-4, no weight decay, gradient norm clipped at 1.0.
- Gradients are accumulated over 8 pages, one page per forward pass.
- One epoch: 935 steps.
- Warm-up over 20 steps, then linear decay to 0.
- bfloat16 weights, gradient checkpointing, seed 0.

**Loss**

- Cross-entropy over the target tokens only, in chunks of 512.

**Prompt**

> Transcribe this page of the Official Gazette of North Macedonia line by line, exactly as printed (Cyrillic and Latin as
> printed), one printed line per output line.

The assistant turn opens with an empty thinking block.

**Software:** torch 2.14.0, transformers 5.20.2, peft 0.22.0, accelerate 1.16.0, flash-linear-attention 0.6.0, Python 3.12.

### Hardware, time, cost

- One NVIDIA L4 (24 GB), on an AWS g6.xlarge spot machine.
- **5.5 hours** of training: 19,762 seconds.
- The first 220 steps ran on a machine that was taken back. The rest went on from the step-220 checkpoint.
- About **$4.86**. That covers the training and the reading of the 290 validation pages: 6.79 GPU hours at the spot price. The
  training alone was about $3.6 (estimated from the hours).

**Quality**

- Validation token loss: 0.082 at the end.
- Token-bag F1 against the 290 validation pages' labels: 0.9305.
- Word error on the 162 benchmark pages: 3.38%.

### What cannot be reproduced, and why

- **bf16 arithmetic and GPU attention kernels** are not bit-exact.
- **One resume.** The example order is fixed, so the resumed run went on with the right pages. The random state (LoRA dropout)
  was seeded afresh, not restored.
- **The born-digital images' damage presets** were made by an earlier builder. Its images are inputs here; the builder is not
  part of this repository.

---

## Checked

The ported code was run against the stored records of both trainings.

**Line labels**

- All 1,512 pages of 10 render shards, two per pixel group.
- 22,473 of 22,473 label rows are identical, field for field.
- 268 of 268 tally entries are equal.

**Draw and veto**

- All five groups were drawn again from every stored label row.
- 1,489,613 of 1,489,613 rows are identical, in order.
- 90 of 90 summary figures are equal.
- The 3,909 vetoed lines are the same set.

**Sets**

- The fingerprints of all 12 group/set crop sets are equal: 1,924,494 crops.
- The 205-class character set is equal, in order.
- The 32 new classes' look-alikes are equal.
- The training lines per group, and the 806 + 300 dropped, are equal.

**Crops**

- 4,403 scan crops and 382 exact-pair crops of the sample's pages are byte-identical PNGs.

**Model code**

- The conversion of the public base model matches its predictor to 1.1e-6.
- The shipped training weights, exported through this code's model class at the pinned PaddleOCR commit, read like the shipped
  graph: the largest difference is 1.2e-7, with identical best classes.

**Page draw**

- The 6,000, 3,000, 1,000 and 300 page lists are identical, in order.
- All 43 cells are equal.

**Page labels and filters**

- 472 training pages were checked, covering every kind of filter failure that occurred. The label text after `plain`, the failed
  filters and every measure are equal.

**Settings**

- `line_reader.json` equals the model's training record: 22 of 22 fields.
- `page_reader.json` equals the adapter config, the training log and the run settings: 31 of 31 fields.
- That includes the trainable-parameter count, computed from the base model's tensor shapes.
