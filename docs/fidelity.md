# Fidelity: does this code reproduce what was run?

The corpus was first read by a private research pipeline, built over five weeks with many experiments around it. This
repository is a clean rewrite of the parts that made the final outputs. Each stage was checked by running the public code
on a sample of 29 issues (548 pages, every page class and era) and comparing its output with what the private pipeline
stored, field by field.

| Stage | Compared | Result |
|---|---|---|
| Manifest | all 10,850 listings, measured from the PDFs | identical issue ids, SHA-256, page counts and statuses |
| Fetch from the publisher | 4 issues (1945, 1978, 2004, 2025) | byte-identical to the files fetched on 2026-10-30 |
| Page table | 548 pages: class, path, stratum, split | 548 / 548 on every column |
| Scanned-layer text | 278 pages | 278 / 278 byte-identical |
| Born-digital character fixes | 13,125 lines | 13,125 / 13,125 identical |
| Render (200 dpi, upright) | 405 pages | 405 / 405 PNGs byte-identical in the arm64 build (404 on x86: 10 pixels off by one grey level on one page) |
| Tesseract, stock and fine-tuned | every sample page | identical words, confidences and boxes in the builds of `reproduce/containers`; on other builds 99.96% of words match |
| indra-ocr | 377 pages | 377 / 377 identical |
| Line reader | 393 pages, 45,176 lines | every field identical; 69 of 1,591,988 character confidences differ by 1 per mille (CPU instruction set) |
| Page reader | 42,098 pages of the corpus pass | every validator verdict, retry decision, stitched text and token count identical (the model's own text needs a GPU to recompare) |
| Grading | 393 pages, 312,391 tokens | every token's text, grade, families, box and confidence identical |
| Assembly | 354 pages off advertisement and heading pages | identical to the stored grading |
| Grading again from the published tables (`gz verify`), on fresh x86-64 and ARM machines | 1948, 1962, 1977, 1995, 2001, 2009, 2015, 2024: 53,671 read pages, 24,925,184 tokens | every token and page text identical |
| The README's quick start on fresh x86-64 and ARM machines (clean clone, packages from PyPI, data from the dataset) | every benchmark table and the case study's numbers | every file in `results/` identical |
| Line reader on a fresh x86-64 machine, from the published model and tables | 40 pages of 1995, 5,106 lines | every render and every line's text identical; 2 lines' confidences differ by 1 per mille |
| Benchmarks | every published table of the private run | identical on the original truth set (one table differed only because it had been scored under an older comparison rule) |
| Training data recipes | line labels of 1,512 pages; the draw of 1.49 million lines; the page reader's 7,480 examples | identical |
| Training settings | both models | field by field identical to the stored configurations |

## Deliberate differences

- **Born-digital text is per page.** The private pipeline stored typed text per act (an act's blocks, a paragraph that
  runs over a page break placed on the page where it starts). Here a page's text is that page's own lines, in reading
  order, with the same character fixes.
- **The word lists** used to decide line-end hyphens are rebuilt from the typed pages outside the advertisements part.
  On the sample this changes 13 of 4,355 hyphen decisions.
- **One reader was dropped** from grading (a hosted model read only a few hundred law pages and was never counted).
- **The advertisements part is cut** from every derived table, and pages on its border are graded as cut, so that grading
  the published tables again gives the same text.
- **Names are plain:** reader, field and status names were renamed; values were not.

## What cannot be reproduced exactly

- **Training.** Both models' learning-rate schedules followed wall-clock time, and the machines were interrupted and
  resumed. The recipes and settings are exact; the weights are published with their checksums.
- **The page reader's text** comes from a GPU running many pages at once in bf16; re-reading gives the same text on most
  pages, not all.
- **Hosted models' readings** (Claude, Kimi, Qwen3-VL 235B and others) are published as received.
