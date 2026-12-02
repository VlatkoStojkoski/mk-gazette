# Benchmarks

How well does each reader read the Gazette, and how far can a token graded `agreed` be trusted? The benchmarks answer
both against a truth set of lines typed from their images. Each one is a pure function of the truth set and readings
that are stored with it: no model is called, and every figure reproduces exactly (the bootstrap seed is fixed). The
code is `mkgazette.bench`; each module's docstring gives the full rules.

## The truth set

5,001 printed lines drawn from the scanned pages, none from the advertisements part of an issue (it names private
persons), none from the page just before it, and none from the five pages named in the truth set's `exclude_pages.txt`
(they print e-mail addresses of persons or companies on sanctions or professional lists, which a benchmark does not need). Each line was cut out of its page as an image and typed by two vision
models that never saw each other's answer, and by a third where they differ (`bench.keying`: the instructions they got
and the rule are there). A line's truth is the text two of them typed alike in the comparison form (`compare.fold`:
dashes, quotation marks, apostrophes and leader dots as one each, look-alike Latin letters as the Cyrillic ones). A line
no two keyers agree on is **undecided** and scored nowhere; each table gives the share of its lines left undecided.

The lines were drawn per stratum (era and kind of page) and half (dev, test) in four sets: `random` (one line from a
random page), `hard` (a line two Tesseract models disagree on, or of lowest confidence), `page` (every line of a whole
page) and `control` (lines of born-digital pages rendered to look scanned, whose text is known exactly).

**Held-out tokens.** 39 truth words are listed in `held_out_tokens.jsonl`. They are tokens on which several readers, of
different kinds, agree against the truth. Their crops show damaged print (a speck that may be a full stop, a broken
letter), printer's typos, and words that the scorer matched to the wrong position between the truth line and a reading;
none is a plain misreading by the readers. Such a word has no single right answer to score against, so it is treated like
the lines the keyers could not agree on: **left out** of every headline figure (token scores drop the token, line scores
drop the line that holds it). Every table also gives the figure with these tokens **counted as reader errors**. The gap
between the two is large exactly where it matters most, the error of agreement on old print, and one caution goes with
it: these tokens were found because readers agreed against the truth, so leaving them out lowers that error by
construction. Read the two columns as a lower and an upper end.

## The benchmarks

| module | what it measures | output |
|---|---|---|
| `keying` | the truth set's own error: the truth (and each keyer alone) against the known text of the blind controls, character edits / characters | `keying_error.*`, `truth_undecided.*` |
| `pages` | which pages the page benchmarks read: every whole page of set `page`, and per stratum and half the first eight pages of set `random` in a seeded order; the pages of an advertisements part (and the page before one) removed | `pages.jsonl` |
| `page_score` | whole-page readers (OCR engines, the PDF's text layer, vision models, our page readers): each truth line is looked for in the page's reading and compared with the span found; character error on the lines found and on all lines, word error, digit words, words with ѓ ќ ѕ џ љ њ, lines not found | `page_readers.*`, `page_readers_by_stratum.md` |
| `panel_score` | panels of two to four readers: on what share of the truth tokens all members give the same token (coverage), and how often that agreed token is wrong (error of agreement), with digits apart | `panels.*`, `panel_readers_alone.csv` |
| `line_score` | line readers on the truth crops themselves: character and word error, digit runs, the letters ѓ ќ ѕ џ љ њ, lines read exactly | `line_readers.*` |
| `grade_score` | the grader (`grade.py`) on the benchmark pages: the share of truth tokens by grade and how often a token of each grade is wrong | `grader.*` |

Every interval is a 95% percentile bootstrap over pages, because the lines of one page are not independent. Where an
error is zero the bootstrap shows [0, 0]; the exact binomial (Clopper-Pearson) upper end is printed beside it, and the
target an `agreed` token is held to (at most 0.1% wrong, upper end at most 0.3%) is tested on the larger of the two.

## What the figures cannot tell

- The three keyers are also benchmark readers (`sonnet-4.6`, `qwen3-vl-235b`, `kimi-k3`). A truth line is by
  construction a line two of them typed alike, so their scores, and any panel holding one of them, may be flattered.
- The truth lines were cut on stock Tesseract's line boxes, and the line reader reads exactly those boxes. Its page
  reading holds every truth line as one line, which no page reader is given; its figures on pages favour it.
- Most truth tokens come from the 16 whole pages; a `random` page gives one line. The intervals stand on few pages.
- The held-out tokens: see above; the headline leaves them out, and the counted figure is the upper end.
- A line box that spans two columns cannot be one span of a reading in reading order; such a line counts as not found
  for every page reader.
- The undecided lines are the hardest ones. Leaving them out understates every error.

## Running them again

The benchmark folder holds the page list and every stored reading the scores need:

```
<bench>/pages.jsonl
<bench>/readings/<reader>.jsonl            whole-page readings (one row per page)
<bench>/readings/lines/<reader>.jsonl      line readings of the truth crops
<bench>/readings/graded_pages.jsonl.gz     the grader's output on the benchmark pages
<bench>/readings/grade_inputs.jsonl.gz     what the grader read for those pages (readings, line record, Tesseract words)
```

All of them, in order, in about a minute:

```
python -m mkgazette.bench all --truth TRUTH --bench BENCH --out OUT --jobs 8
```

Or each module alone:

```
python -m mkgazette.bench.keying      --truth TRUTH --out OUT
python -m mkgazette.bench.page_score  --truth TRUTH --bench BENCH --out OUT --jobs 8
python -m mkgazette.bench.panel_score --truth TRUTH --bench BENCH --out OUT --jobs 8
python -m mkgazette.bench.line_score  --truth TRUTH --bench BENCH --out OUT
python -m mkgazette.bench.grade_score --truth TRUTH --bench BENCH --out OUT
```

To bench a new page reader, read the pages of `pages.jsonl` (the renders are `render.render_page` of each PDF page),
write one row per page to `<bench>/readings/<name>.jsonl` (`pid`, `outcome` = ok | cut | refused | empty | error,
`text`), add its kind and family to `bench.READERS`, and run `page_score` and `panel_score`. To regrade, run
`grade.grade_page` on each row of `grade_inputs.jsonl.gz` and write the results as `graded_pages.jsonl.gz`.

## Readers

Whole-page readers, with the names used in the tables:

| name | what |
|---|---|
| `pdf_layer`, `pdf_layer_corrected` | the scanned PDF's own OCR text layer, as stored and with its character fixes |
| `tesseract`, `tesseract_300`, `tess_ft` | stock Tesseract 5 `mkd` on the 200-dpi render; the same at 300 dpi; Tesseract fine-tuned per era (1945-2001 pages) |
| `indra` | indra-ocr 1.1.2 on CPU |
| `line_reader` | our CTC line reader, every Tesseract line of the page read and joined in reading order |
| `page_reader`, `page_reader_4b`, `page_reader_08b`, `page_reader_08b_lora`, `page_reader_2b_lowres` | our fine-tuned page readers: Qwen3.5-2B (the one the corpus uses), Qwen3.5-4B, Qwen3.5-0.8B (full fine-tune and LoRA), LightOnOCR-2-1B |
| `haiku` | Claude Haiku 5.5 |
| `sonnet-4.6`, `qwen3-vl-235b`, `kimi-k3`, `kimi-k2.5`, `mistral-large-3`, `nova-lite`, `nova-2-lite`, `nova-pro`, `palmyra-vision-7b` | hosted vision models (`sonnet-4.6` and `kimi-k3` on the reference pages only) |
| `dots.mocr`, `chandra-2`, `lightonocr-3-4b`, `lightonocr-3-1b`, `lightonocr-3-0.8b`, `mineru-2.5`, `paddleocr-vl-1.6`, `ovisocr2` | open page readers run on our GPUs; `-halves` = the page read in two overlapping halves |

Line readers on the crops: `line_reader`, `macedonian-ocr-v8` (the public CTC model it was fine-tuned from),
`tesseract-psm7` / `-psm13` and `tess_ft-psm7` / `-psm13` (Tesseract on one line; the fine-tuned models end in 2001, so
later lines are read by the 1991-2001 model).
