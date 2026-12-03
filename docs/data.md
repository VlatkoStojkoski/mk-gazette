# The data

Everything large is in the dataset `vlatkostoj/mk-gazette` on Hugging Face; this repository holds the code, the
manifest and the result tables.

## Layout of the dataset

```
pdf/<series>/<year>/<issue>.pdf     the 10,842 PDFs, byte-identical to the publisher's (SHA-256 in data/manifest/issues.csv)
data/<table>/<year>.parquet          the tables below, one file per table and year (zstd)
search/search.sqlite                 full-text search over page_text (SQLite FTS5, trigram)
truth/                               the truth set: lines.jsonl, crops/<id>.png, held_out_tokens.jsonl
bench/                               the benchmark pages and every reader's readings of them
models/tess_ft/                      Tesseract fine-tuned per print era (1945-2001), with SHA256SUMS
train/                               the lists of training lines and pages, with their labels
```

The two models we trained are model repositories of their own: `vlatkostoj/mk-gazette-line-reader` (CTC, CPU) and
`vlatkostoj/mk-gazette-page-reader` (Qwen3.5-2B, one GPU).

`<series>` is one of `fem nrm srm rm rsm` (the republic's gazette under each state's name) and `fnrj sfrj` (the
Macedonian edition of the federal Yugoslav gazette); an issue id is `<series>-<year>-<number:03d>`.

## Tables

Every table is keyed by `sha256` (the PDF) and `page` (1-based). Pages inside the advertisements part have a row in
`pages` and nothing else.

### `issues`
`issue, series, year, number, month, sha256, bytes, pages, half, held_out, url, hf_path, note, parts`.
`parts` is a JSON list of `[part, first_page, last_page]`.

### `pages`
`sha256, page, pid, issue, series, year, number, page_class, path, stratum, half, held_out, part, rotation, skew,
render_sha256, render_size, text_source, cut_at_heading, pivot, agreed_share, tokens, grade_counts`.

| Field | Values |
|---|---|
| `page_class` | `bd_layer` (typed), `abbyy_layer` (scan with the Gazette's OCR layer), `layer_raster` (text layer plus a large image), `other_layer`, `image_only_bd` (a born-digital page that is a picture), `image_only_scanned`, `blank` |
| `path` | `layer` (text copied from the PDF), `read` (read from the image), `blank` |
| `stratum` | `born_digital`, `old_1945_1989`, `old_1990_2001`, `modern_image`, `blank` |
| `half` | `dev` (rules tuned here) or `test` (accuracy reported here), per issue |
| `held_out` | `decade` (the 1970s) or `producer` (Aspose PDFs): never used to train a model |
| `part` | `main`, `ads`, `contents_closing`, `colophon`, ... (see `data/structure/README.md`) |
| `text_source` | `pdf_layer` (exact), `graded`, or empty (blank or advertisements) |
| `pivot` | the reader whose reading the page's text follows, where no vote overrides it |
| `skew` | degrees the page was turned to level its lines before the line reader cut them (the boxes of `lines` are on the levelled page) |
| `grade_counts` | JSON: tokens per grade |

### `page_text`
`sha256, page, issue, year, text`: the page's text, one printed line per line. For read pages, the grader's chosen
words with the pivot's line breaks.

### `tokens`
`sha256, page, i, text, grade, reader, basis, families, box, box_source, conf, hyphen`.

| Field | Meaning |
|---|---|
| `grade` | `exact` (typed page), `agreed` (enough independent families give it), `disputed`, `single`, `unread` |
| `reader`, `basis` | where the word's text comes from: the pivot reading, or a `vote` of other readers |
| `families` | the families of readers that give this word |
| `box` | `[x0, y0, x1, y1]` on the 200-dpi render (typed pages: the line's box) |
| `conf` | the line reader's lowest character confidence over the word, per mille, where the box came from it |
| `hyphen` | `head`, `mark`, `tail` for the pieces of a word broken at a line end, `joined` when readings differ |

### `readings`
`sha256, page, reader, n, text, status, cut_at_heading, source`: every whole-page reading of every read page. `n`
numbers several reads by one reader, oldest first. `source` is JSON naming the model and settings. Readers:
`pdf_layer`, `tesseract`, `tesseract_300`, `tess_ft`, `indra`, `haiku`, `page_reader_08b`, `page_reader`.

### `tesseract_words`
`sha256, page, i, text, conf, box, block, par, line`: stock Tesseract's words on the 200-dpi render (`box` is
`[left, top, width, height]`).

### `lines`
`sha256, page, i, id, tesseract_key, verdict, box_200, level_box_200, box_300, rect_300, source, ncc, width, height,
text, conf, start_frame, width_48, skip`: the line reader's lines, with the crop's source (`pdf300`, `render200`) and a
confidence per character.

## Loading

```python
import duckdb
duckdb.sql("""
  SELECT issue, page, text FROM 'data/page_text/1995.parquet'
  WHERE text ILIKE '%закон за%' LIMIT 5
""")
```
