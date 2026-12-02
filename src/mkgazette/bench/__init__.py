"""Benchmarks: how well each reader reads the Gazette, measured against the truth set.

The truth set
  5,001 printed lines drawn at random from the scanned pages (none from the advertisements part of an issue, none from the pages
  of exclude_pages.txt), each cut out of its page as an image (a crop) and typed by two vision models that never saw each other's
  answer, a third deciding where they differ.
  A line's truth (`gold`) is the text two keyers typed alike in the comparison form (compare.fold); lines no two keyers agree on are
  `undecided` and left out of every score. Files (one row per line, JSON Lines):
    lines.jsonl          id, issue, sha256, page, pid, set, stratum, half, held_out, box, box_dpi, line_key, crop, gold, decided_by,
                         unreadable, no_text, keyers {k1, k2, k3}, layer_text (blind controls only: the PDF's own text of that line)
    held_out_tokens.jsonl   id, token, gold: words several readers agree on against the truth, under audit; every table gives each
                         figure with them counted as reader errors (the headline) and left out
    crops/<id>.png       the line images the keyers saw
  `set` says how a line was drawn: `random` (one line from a random page), `hard` (a line two Tesseract models disagree on, or of
  lowest confidence), `page` (every line of a whole page) and `control` (a line of a born-digital page whose text is known exactly,
  rendered to look scanned: it measures the keying itself).

The benchmarks (one module each; every one is a pure function of the truth set and stored readings, no model is called)
  keying       the truth set's own error, on the blind controls
  pages        which pages the page benchmarks use
  page_score   whole-page readers: each truth line located in a page reading, character and word error, digits, dropped lines
  panel_score  panels of two to four readers: on what share of the truth tokens they all agree, and how often that agreed token is wrong
  line_score   line readers on the crops: character and word error, digits, the letters ѓ ќ ѕ џ љ њ
  grade_score  the grader (grade.py) on the benchmark pages: the share of truth tokens per grade and the error of each grade

Intervals are 95% percentile bootstraps over pages (lines of one page are not independent), with the seed fixed so every figure
reproduces exactly; where an error is zero the exact binomial (Clopper-Pearson) upper end is given beside it.

This module holds what they share: reading and writing JSON Lines and CSV, the era of a page, the benchmark readers' kinds and
families, the share of truth lines left undecided, and loading a benchmark folder:
  <bench>/pages.jsonl                 the benchmark pages (pages.py)
  <bench>/readings/<reader>.jsonl     whole-page readings, one row per page: reader, pid, sha256, page, outcome, text, stop, passed,
                                      fired, refused
  <bench>/readings/lines/<reader>.jsonl   line readings of the truth crops: id, text
  <bench>/readings/graded_pages.jsonl.gz  the grader's output on the benchmark pages (grade.grade_page, plus pid)
  <bench>/readings/grade_inputs.jsonl.gz  what the grader read for each of those pages: pid, sha256, page, era, page_class,
                                      readings {reader: text or [texts]}, line (the line reader's record), tess_words
Every scorer module has run(truth_dir, bench_dir, out_dir) and a command line: `python -m mkgazette.bench.<module> --help`.
"""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ERAS = ("old_1945_1989", "old_1990_2001", "modern_2002on")
ERA_NAME = {"pooled": "all pixel pages", "old_1945_1989": "old print 1945-1989", "old_1990_2001": "old print 1990-2001",
            "modern_2002on": "modern image pages 2002 on"}
HALVES = ("dev", "test")
BOOT, BOOT_SEED = 2000, 20261202          # bootstrap resamples and their seed, the same in every benchmark

# Every reader the benchmarks name: (kind, family). Readers of one family share a model or an engine and count once in a panel.
# Kinds: classical (OCR engines and the PDF's own text layer), claude, hosted (other vision models behind an API), open (open models
# run on our GPUs, ours included), line (line readers).
READERS = {
    "pdf_layer": ("classical", "abbyy"), "pdf_layer_corrected": ("classical", "abbyy"),
    "tesseract": ("classical", "tesseract"), "tesseract_300": ("classical", "tesseract"), "tess_ft": ("classical", "tesseract"),
    "indra": ("classical", "indra"),
    "haiku": ("claude", "claude"), "sonnet-4.6": ("claude", "claude"),
    "kimi-k2.5": ("hosted", "kimi"), "kimi-k3": ("hosted", "kimi"), "qwen3-vl-235b": ("hosted", "qwen"),
    "mistral-large-3": ("hosted", "mistral"), "nova-lite": ("hosted", "nova"), "nova-2-lite": ("hosted", "nova"),
    "nova-pro": ("hosted", "nova"), "palmyra-vision-7b": ("hosted", "palmyra"),
    "page_reader": ("open", "qwen-ours"), "page_reader_4b": ("open", "qwen-ours"), "page_reader_08b": ("open", "qwen-ours"),
    "page_reader_08b_lora": ("open", "qwen-ours"), "page_reader_2b_lowres": ("open", "lighton"),
    "dots.mocr": ("open", "dots"), "chandra-2": ("open", "chandra"), "lightonocr-3-4b": ("open", "lighton"),
    "lightonocr-3-1b": ("open", "lighton"), "lightonocr-3-0.8b": ("open", "lighton"), "mineru-2.5": ("open", "mineru"),
    "paddleocr-vl-1.6": ("open", "paddle"), "ovisocr2": ("open", "ovis"),
    "line_reader": ("line", "ctc-ours"),
}
KEYED_THE_TRUTH = ("sonnet-4.6", "qwen3-vl-235b", "kimi-k3")     # their agreement with the truth may be flattered


def kind_of(reader):
    """a reader's (kind, family); a page read in two halves (`<reader>-halves`) is its reader's"""
    return READERS.get(reader) or READERS.get(reader.removesuffix("-halves")) or ("unknown", reader)


def read_jsonl(path):
    """rows of a JSON Lines file (gzip when it ends in .gz); split on newlines only, as a text may hold other line separators"""
    raw = Path(path).read_bytes()
    if str(path).endswith(".gz"):
        raw = gzip.decompress(raw)
    return [json.loads(x) for x in raw.decode("utf-8").split("\n") if x.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path, rows, columns):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})


def year_of(issue):
    """an issue id `<series>-<year>-<number>` -> its year"""
    return int(issue.split("-")[1])


def era_group(year):
    return "old_1945_1989" if year <= 1989 else "old_1990_2001" if year <= 2001 else "modern_2002on"


def load_truth(path):
    """the truth set's lines.jsonl -> rows by id"""
    return {r["id"]: r for r in read_jsonl(path)}


def load_held_out(path):
    """held_out_tokens.jsonl -> {(line id, token index)}"""
    return {(r["id"], int(r["token"])) for r in read_jsonl(path)} if path and Path(path).exists() else set()


def has_truth(row):
    """a line with a decided truth that holds text: not undecided, not [NO TEXT], no unreadable character"""
    return row.get("gold") is not None and not row.get("no_text") and not row.get("unreadable")


def load_pages(bench_dir):
    return read_jsonl(Path(bench_dir) / "pages.jsonl")


def load_readings(bench_dir):
    """{reader: page reading rows} of every <bench>/readings/<reader>.jsonl"""
    return {f.stem: read_jsonl(f) for f in sorted((Path(bench_dir) / "readings").glob("*.jsonl"))}


def parallel_map(fn, items, jobs=1):
    """fn over items, in order; in `jobs` processes when jobs > 1"""
    if jobs <= 1:
        return [fn(*x) for x in items]
    with ProcessPoolExecutor(jobs) as ex:
        return list(ex.map(fn, *zip(*items))) if items else []


def undecided_on_pages(truth, pages):
    """{pooled | era | stratum: {lines, undecided, share}} over the truth lines on the benchmark pages"""
    c = defaultdict(Counter)
    for p in pages:
        for ln in p["lines"]:
            for k in ("pooled", p["era"], p["stratum"]):
                c[k]["lines"] += 1
                c[k]["undecided"] += truth[ln["id"]]["gold"] is None
    return {k: {"lines": v["lines"], "undecided": v["undecided"], "share": round(v["undecided"] / v["lines"], 5)} for k, v in c.items()}


def undecided_table(truth):
    """{all | stratum | set <set>: {lines, undecided, share}} over the whole truth set"""
    c = defaultdict(Counter)
    for r in truth.values():
        for k in ("all", r["stratum"], f"set {r['set']}"):
            c[k]["lines"] += 1
            c[k]["undecided"] += r["gold"] is None
    return {k: {"lines": v["lines"], "undecided": v["undecided"], "share": round(v["undecided"] / v["lines"], 5)} for k, v in sorted(c.items())}


def arguments(doc, jobs=False):
    """the command line every scorer module shares"""
    ap = argparse.ArgumentParser(description=doc.split("\n")[0])
    ap.add_argument("--truth", type=Path, required=True, help="the truth set's folder (lines.jsonl, held_out_tokens.jsonl)")
    ap.add_argument("--bench", type=Path, required=True, help="the benchmark folder (pages.jsonl, readings/)")
    ap.add_argument("--out", type=Path, required=True, help="where the tables go")
    if jobs:
        ap.add_argument("--jobs", type=int, default=1, help="processes")
    return ap.parse_args()
