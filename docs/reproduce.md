# Reproduce it

Three levels, from minutes on a laptop to a few days of rented machines.

## 1. Check the numbers (CPU, minutes, exact)

Every table in `results/` and every number in the case study is computed from published data by code in this repository.

```bash
pip install -e ".[case-study]"
hf download vlatkostoj/mk-gazette --repo-type dataset --include "truth/*" --include "bench/*" --local-dir hf
python -m mkgazette.bench all --truth hf/truth --bench hf/bench --out results/bench
python case-study/build.py
git diff --stat results/            # nothing should change
```

To check the graded text itself, grade the pages again from the published tables (`readings`, `tesseract_words`,
`lines`, `pages`) and compare with `tokens` and `page_text`; no PDF or model is needed:

```bash
hf download vlatkostoj/mk-gazette --repo-type dataset --include "data/*/1995.parquet" --local-dir hf
gz verify --data hf/data --year 1995      # 1,717 pages: every token and every page text equal
```

## 2. Re-read the benchmark pages (one GPU, under an hour)

```bash
gz fetch --issues $(python -c "import json;print(' '.join(sorted({p['issue'] for p in map(json.loads, open('hf/bench/pages.jsonl'))})))") --dest work
```

- **Render and classical readers:** `mkgazette.render.render_page`, `mkgazette.witness`. For byte-identical Tesseract
  output use the containers in `reproduce/containers` (Tesseract's words depend on its exact build).
- **Line reader** (CPU, x86-64 Linux: `apt install libgomp1`, then `pip install -e ".[lines]"`; paddlepaddle 3.3.1 has no ARM wheel on PyPI): `mkgazette.line_reader.read_page` with the model
  `vlatkostoj/mk-gazette-line-reader`. Same text as published.
- **Page reader** (one GPU, `pip install -e .[page_reader]`, see `docs/page-reader.md`): same text on most pages; GPU
  batching in bf16 is not bit-exact.

Then score: `python -m mkgazette.bench all`.

## 3. Rebuild the corpus (a few days of rented machines)

```bash
gz fetch --dest root                    # 48.6 GB, from the dataset (or --source official: about 5 hours at 1.5 s a file)
gz pages --root root --jobs 16          # page table: about 2 hours on 16 CPUs
gz lexicon --root root --jobs 16
# readers: render + Tesseract (~4 CPU-seconds a page), the line reader (~13 CPU-seconds a page),
# the page reader (~1.4 L4-seconds a page); write each read page's inputs to root/work/inputs (see pipeline.py)
gz assemble --root root --jobs 16
gz compact --root root --jobs 16
gz search --root root
```

Measured costs of the corpus passes, at 2026 spot prices: line reader \$23.73 (7 hours on 18 CPU machines), page
reader about \$110 (one L4 per 0.7 pages a second), render and Tesseract about \$14. Hosted-model readings cannot be
re-bought for the same text; they are published as received.
