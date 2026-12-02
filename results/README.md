# Results

Every number in the case study comes from a file here, and every file here is made by code in this repository
(`python -m mkgazette.bench all`, `gz` stages) from data in the dataset. Nothing is typed in by hand.

| File | What it holds | Made by |
|---|---|---|
| `bench/keying_error.*` | how often the truth set itself is wrong, measured on blind control lines whose text is known exactly | `mkgazette.bench.keying` |
| `bench/truth_undecided.*` | the share of drawn lines per stratum left out of the truth set because its keyers could not agree | `mkgazette.bench.keying` |
| `bench/page_readers.*`, `page_readers_by_stratum.md` | every whole-page reader against the truth lines: word and character error, dropped lines, digits | `mkgazette.bench.page_score` |
| `bench/line_readers.*` | line readers on the truth crops, by era | `mkgazette.bench.line_score` |
| `bench/panels.*`, `panel_readers_alone.csv` | how often readers that agree on a word are all wrong, for the panels the grader uses | `mkgazette.bench.panel_score` |
| `bench/grader.*` | the grader's output on the truth pages: share of tokens agreed, and how many agreed tokens are wrong, by era and half | `mkgazette.bench.grade_score` |
| `bench/speed.csv` | GPU seconds and dollars per 1,000 pages for every open page reader, on one NVIDIA L4 | measured with vLLM 0.33.0, 64 requests in flight |
| `bench/summary.json` | the headline figures of all of the above | `mkgazette.bench` |

Every error figure is given twice: leaving out the 39 truth tokens that have no single right answer (damaged print,
printer's typos, misaligned words; the headline), and counting them as reader errors (the upper end). See
`docs/benchmarks.md`.
