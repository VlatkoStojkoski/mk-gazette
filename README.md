# mk-gazette

Every free issue of the Official Gazette of North Macedonia (*Службен весник*), 1945–2025, and the pipeline that reads
its 602,311 pages and grades every word by how many independent readers agree on it.

**[Read the case study (PDF)](case-study.pdf)**: what the corpus is, how it is read, how we know how good the text is,
every reader we compared, what we tried and set aside, and what more compute would do.

| | |
|---|---|
| Issues | 10,842 (1945–2025), from the publisher's free collection, each with its SHA-256 |
| Pages | 602,311: about a third typed (copied exactly), two thirds pictures of print read by several readers |
| Text | every word of every page outside the advertisements part, with a grade (`exact`, `agreed`, `disputed`, `single`), the readers behind it and a box on the page |
| Truth set | 5,001 printed lines keyed independently by two models and settled by a third; its own error on blind controls 0.011% |
| Readers compared | 30+: classical OCR, open vision-language models on one GPU, hosted models, and the two we trained |
| Models | a CTC line reader (CPU) and a 2B page reader (one GPU), fine-tuned on this corpus |

Data and models: [huggingface.co/datasets/vlatkostoj/mk-gazette](https://huggingface.co/datasets/vlatkostoj/mk-gazette)

## Quick start

```bash
pip install -e ".[case-study]"         # Python 3.12; the extra builds the case study
gz fetch --years 1995 --dest work      # the 1995 issues, from the dataset, checked against the manifest
hf download vlatkostoj/mk-gazette --repo-type dataset --include "truth/*" --include "bench/*" --local-dir hf
python -m mkgazette.bench all --truth hf/truth --bench hf/bench --out results/bench   # every benchmark table
python case-study/build.py             # the case study from the result files
git diff --stat results/               # nothing changes
```

Reading the text without running anything: the dataset's Parquet tables (`page_text`, `tokens`, `readings`, `lines`,
`pages`, `issues`) load in DuckDB, pandas or the Hugging Face viewer; see [docs/data.md](docs/data.md).

## How it is built

| Stage | Command | Module | What it does |
|---|---|---|---|
| Manifest | `gz manifest build` | `manifest.py` | one row per listed issue, measured from the PDFs; six listings corrected from their mastheads |
| Fetch | `gz fetch` | `fetch.py` | PDFs from the dataset, or from the publisher one request every 1.5 s, kept only if their SHA-256 matches |
| Pages | `gz pages` | `pages.py`, `pdftext.py` | the PDF's text layer line by line, seven page classes, the dev/test split |
| Render | | `render.py` | picture pages at 200 dpi, turned upright |
| Classical readers | | `witness.py` | Tesseract (stock and fine-tuned per era), indra-ocr |
| Line reader | | `lines.py`, `line_reader.py` | each line cut at 300 dpi and read by our CTC model, with a confidence per character |
| Page reader | | `page_reader.py`, `validators.py` | our fine-tuned Qwen3.5-2B reads whole pages through vLLM |
| Grade | | `grade.py`, `compare.py` | every reading aligned word by word; each word graded by the families of readers that give it |
| Advertisements | | `ads.py` | the part of each issue that names private persons is left out of every derived table |
| Assemble, store | `gz assemble`, `gz compact`, `gz search` | `corpus.py`, `store.py`, `pipeline.py` | every issue's rows, Parquet tables by year, full-text search |
| Benchmarks | `python -m mkgazette.bench all` | `bench/` | every reader and the grader against the truth set |
| Training | | `train/` | the data recipes and fine-tunes of both models, as run |

Every stage was checked against the outputs of the earlier run it was ported from; the checks are summarised in
[docs/fidelity.md](docs/fidelity.md). To reproduce the results at three levels of effort, see
[docs/reproduce.md](docs/reproduce.md).

## Layout

```
data/source/        the publisher's issue lists as received on 2026-10-30
data/manifest/      issues.csv (every listing, SHA-256, pages), corrections.csv, split.csv
data/structure/     parts.csv: the parts of every issue (acts, advertisements, ...)
data/witness/       settings of the earlier 300-dpi pass, so it can be rerun exactly
src/mkgazette/      the pipeline (one module per stage), bench/, train/
results/            every table the case study quotes, made by the code from the data
case-study/         the case study's text, figures and fonts; case-study.pdf is built from them
reproduce/          container definitions for byte-identical OCR builds
docs/               data dictionary, benchmarks, training, page reader, reproduction
```

## The advertisements part

Many issues end with an advertisements part (*Огласен дел*): court notices, bankruptcies, company registrations,
changes of name and lists of lost identity documents, which name private persons. The PDFs are published as the
publisher issued them; every table derived from them leaves that part out (`src/mkgazette/ads.py`).

## Licences

Code: Apache-2.0. Truth set, readings and graded text: CC BY 4.0. The line reader is a modified version of
*Macedonian OCR V8* (`mjurukov/macedonian-ocr-v8`, CC BY 4.0); the page reader is fine-tuned from `Qwen/Qwen3.5-2B-Base`
(Apache-2.0). Part of both models' training labels are outputs of Claude Haiku 5.5 and other models
([docs/training.md](docs/training.md)). The PDFs are the publisher's, as published at
<https://slvesnik.com.mk/besplaten-pristap-do-izdanija.nspx>.

## Citation

Cite with [CITATION.cff](CITATION.cff) (GitHub's *Cite this repository* reads it).
