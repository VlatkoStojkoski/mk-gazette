# The page reader

`mkgazette.page_reader` reads a whole page image with our fine-tuned Qwen3.5-2B and returns its text, line by line, with
a record of every request it made and why the answer was kept or the page left unread. The checks that decide this are
in `mkgazette.validators`. The module docstrings give the full rules; this page says how to run it, what it costs, and
what settings it uses.

## What it reads

The input is the page's 200-dpi grey render from `render.render_page` (turned upright by OSD). The reader shrinks it to a
long side of 1,540 px itself, so pass the render as it is: a PNG path, PNG bytes or a Pillow image.

Each page also needs its **witness**: counts from non-generative readings of the same page, which the validators compare
the answer against (`validators.witness_fields`):

| field | from |
|---|---|
| `witness_words` | the 200-dpi Tesseract text of the page (`witness.text_of` of its words): `tess_ft` for pages of 2001 and before when it found words, else stock `tesseract` |
| `script_cyr`, `script_letters` | a reading that writes both scripts: the 300-dpi Tesseract with `mkd+sqi` (`tesseract_300`); None without one |

Without a witness the reader still works, but dropout and script cannot fire and loops are judged without a word count.

Which pages to read is not the reader's business. The corpus pass read every page whose class sends it to be read from
its pixels (`read`) and that had no Haiku reading. That is a choice of the pass, not a property of the reader: any page
image can be given to it.

## Running it on one GPU

Needs a CUDA GPU (the corpus pass used NVIDIA L4 cards, 24 GB; T4 cards cannot run this vLLM), Python 3.12, and:

```
pip install vllm==0.33.0 pillow==13.0.0 rapidfuzz==3.14.7
pip install -e .            # this repository
```

vLLM 0.33.0 pulls torch 2.14.0 (CUDA 13.0) and transformers 5.20.2. The reader sets `VLLM_USE_FLASHINFER_SAMPLER=0`
unless it is already set, as the corpus pass ran.

The model is seven files (`page_reader.MODEL_FILES`, 4.4 GB in all, almost all of it `model.safetensors`). Put them in
one folder; the reader checks their sizes and SHA-256 before it loads them (`hash_weights=False` checks the weights'
size only, and skips hashing 4.4 GB).

```bash
huggingface-cli download vlatkostoj/mk-gazette-page-reader --local-dir models/page_reader
```

```python
from mkgazette import page_reader, render, validators

png, info = render.render_page("issue.pdf", 3)
witness = validators.witness_fields(tesseract_text, tesseract_300_text)

reader = page_reader.PageReader("models/page_reader", max_seqs=160)
records = reader.read_pages([{"pid": info["pid"], "image": png, "witness": witness}, ...])
```

vLLM starts its engine core in a new process with `spawn`, which imports your script again: put the code that runs in an
`if __name__ == "__main__":` block. Give `read_pages` many pages at once (thousands): requests are added as others finish,
so the card stays full.

## What it costs

Measured in the corpus pass on NVIDIA L4 machines (g6.xlarge), 160 requests in flight, over 39,936 pages of 1945-2025:

| | |
|---|---|
| pages a second per L4 | 0.63-0.67 (about 1.5 GPU-seconds a page), 1,450-1,460 output tokens a second |
| requests a page | 1.28 (p1 for all; p2, halves and their retries for the rest) |
| tokens a page | 2,118 in (49 for the prompt, the rest the image), 2,126 out |
| engine start | about 3.5 minutes: weights, graph capture, warm-up |
| read | 95.7 % (88.3 % at the first request, 3.7 % on the retry, 3.7 % as stitched halves) |
| unread | 4.3 %; last reasons: halves cut 40 %, pair dropout 26 %, pair script 23 % |

At about 0.43 GPU-hours per 1,000 pages, an on-demand g6.xlarge (about $0.80 an hour in us-east-1 when measured; check the
current price) comes to roughly $0.35 per 1,000 pages, less on spot capacity. In the pass's calibration draw the unread
pages were mostly dense tables of marks and figures, where the answer runs to the 8,192-token cap.

## Settings

| setting | value |
|---|---|
| model | Qwen/Qwen3.5-2B-Base (Apache-2.0) with a LoRA adapter (r 16, alpha 32, dropout 0.05) trained on Gazette pages, merged; architecture `Qwen3_5ForConditionalGeneration` |
| model manifest SHA-256 | `6f666b299f5050330d8f96e5939063672d6f06d7a582afdf8c0657ba451a0d75` (`model_manifest`) |
| prompt | "Transcribe this page of the Official Gazette of North Macedonia line by line, exactly as printed (Cyrillic and Latin as printed), one printed line per output line." |
| chat turn | the model's template with thinking off (an empty `<think>` block): `page_reader.TURN`, SHA-256 `31f0c16a…` |
| stop tokens | `<|im_end|>` (248046), `<|endoftext|>` (248044) |
| image | the 200-dpi render shrunk to a long side of 1,540 px (Pillow LANCZOS); halves are cut first, then shrunk; the processor's `max_pixels` 1540 x 1540 |
| decoding | greedy (temperature 0), at most 8,192 output tokens, repetition penalty 1.05 (1.15 on retries) |
| engine | vLLM 0.33.0 offline engine, bfloat16, context 12,288, seed 0, prefix caching off, multimodal cache off, one image a prompt |
| ladder | p1 page; p2 page at 1.15 after cut, loop or empty; halves 0-55 % and 45-100 % at 1.05, each retried once at 1.15 after cut, loop or empty; pair stitched and judged; else unread |
| runaway guard | every 128 tokens: abort when the last 4,000 characters hold 3 or fewer distinct characters, or the last 64 non-empty lines are one line with a letter or digit; judged as a cut |
| validators | `validators.VERSION`: empty, cut, loop, dropout, script, leak (+ the thinking signal) |

## Determinism

The prompt, the image sent, the judging, the ladder, the stitch and the guard are deterministic and tested without a GPU.
The model's answer is not reproducible bit for bit: vLLM batches requests continuously on the GPU in bfloat16, and which
requests share a batch changes the arithmetic, so the same page can decode differently after some hundreds of tokens.
Most pages come out the same; where they differ, the ladder may take another path.

The renders the corpus pass read were made on arm64. On x86-64 MuPDF's anti-aliasing differs in a few pages (see
`render.py`; 3 of the 65 pages of the stage check, all byte-identical on arm64), so to give the reader exactly the image the
pass read, render on arm64 or use the published renders.
