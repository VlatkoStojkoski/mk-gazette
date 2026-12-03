"""The corpus build, stage by stage, over a working folder. Each stage reads what the previous wrote and can be resumed.

Working folder (`root`)
  pdf/<series>/<year>/<issue>.pdf        the PDFs (gz fetch puts them here)
  work/pages/<year>/<issue>.jsonl.gz     stage `pages`: the page table rows of each issue
  work/inputs/<year>/<issue>.jsonl.gz    the readings of each read page (stage `read`, or imported; format below)
  lexicon/mk.txt, lexicon/sq.txt         stage `lexicon`
  store/...                              stages `assemble`, `compact`, `search` (see store.py)

Inputs format: one JSON object per read page: {page, render: {rotation, png_sha256, size}, readings: {reader: [{text,
status, source}]}, tesseract: {words: [...]}, line: {...}} (see corpus.PageInputs).

    gz pages    --root R [--jobs N]     page table of every issue
    gz lexicon  --root R                the word lists of the typed text (2009 on, advertisements left out)
    gz assemble --root R [--jobs N]     every issue's rows (corpus.assemble)
    gz compact  --root R [--jobs N]     Parquet tables by year
    gz search   --root R                the full-text search file
    gz summary  --root R                results/corpus: the corpus figures the case study quotes
"""
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import ads, manifest, pages, pdftext, store

LEXICON_FROM = {"mk": 2009, "sq": 2012}


def _jl_write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.rename(path)


def _jl_read(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh]


def _issues():
    return manifest.issues()


def _pdf(root, issue):
    return Path(root) / issue["hf_path"]


def _split(issue):
    return {"half": issue["half"], "held_out": issue["held_out"] or None}


def _pages_one(args):
    root, issue = args
    out = Path(root) / "work" / "pages" / issue["year"] / f"{issue['issue']}.jsonl.gz"
    if not out.exists():
        _jl_write(out, pages.issue_rows(issue, _pdf(root, issue), _split(issue)))
    return issue["issue"]


def run_pages(root, jobs=8):
    with ProcessPoolExecutor(jobs) as ex:
        for i, _ in enumerate(ex.map(_pages_one, [(root, r) for r in _issues()], chunksize=4), 1):
            if i % 500 == 0:
                print(f"pages: {i} issues", flush=True)


def page_rows(root, issue):
    return _jl_read(Path(root) / "work" / "pages" / issue["year"] / f"{issue['issue']}.jsonl.gz")


def _layer_text_of(args):
    root, issue = args
    import pymupdf
    rows = page_rows(root, issue)
    skip = ads.ads_pages(issue["issue"])
    keep = [r["page"] for r in rows if r["path"] == "layer" and r["page"] not in skip]
    if not keep:
        return int(issue["year"]), ""
    with pymupdf.open(str(_pdf(root, issue))) as doc:
        return int(issue["year"]), "".join(pdftext.layer_text(doc[p - 1]) for p in keep)


def run_lexicon(root, jobs=8):
    todo = [(root, r) for r in _issues() if int(r["year"]) >= min(LEXICON_FROM.values())]
    with ProcessPoolExecutor(jobs) as ex:
        texts = list(ex.map(_layer_text_of, todo, chunksize=4))
    mk, sq = pdftext.build_lexicon(texts)
    d = Path(root) / "lexicon"
    d.mkdir(parents=True, exist_ok=True)
    (d / "mk.txt").write_text("\n".join(sorted(mk)) + "\n", encoding="utf-8")
    (d / "sq.txt").write_text("\n".join(sorted(sq)) + "\n", encoding="utf-8")
    print(f"lexicon: {len(mk)} Macedonian, {len(sq)} Albanian words")


def load_inputs(root, issue):
    from .corpus import PageInputs
    f = Path(root) / "work" / "inputs" / issue["year"] / f"{issue['issue']}.jsonl.gz"
    if not f.exists():
        return {}
    return {r["page"]: PageInputs(render=r.get("render"), readings=r.get("readings") or {}, tesseract=r.get("tesseract"),
                                  line=r.get("line")) for r in _jl_read(f)}


_LEX = None


def _assemble_one(args):
    global _LEX
    root, issue = args
    import pymupdf
    from . import corpus
    if store.done(Path(root) / "store", issue["issue"], issue["year"]):
        return issue["issue"]
    if _LEX is None:
        _LEX = pdftext.load_lexicon(Path(root) / "lexicon" / "mk.txt", Path(root) / "lexicon" / "sq.txt")
    with pymupdf.open(str(_pdf(root, issue))) as doc:
        records, _ = pdftext.read_document(doc)
        tables = corpus.assemble(issue, page_rows(root, issue), doc, records, load_inputs(root, issue), _LEX)
    tables["issues"] = [{**{k: issue[k] for k in ("issue", "series", "number", "month", "sha256", "bytes", "pages", "half",
                                                  "held_out", "url", "hf_path", "note")},
                         "year": int(issue["year"]), "parts": json.dumps(ads.parts(issue["issue"]))}]
    store.write_issue(Path(root) / "store", issue["issue"], issue["year"], tables)
    return issue["issue"]


def run_assemble(root, jobs=8, issues=None):
    todo = [(root, r) for r in _issues() if not issues or r["issue"] in issues]
    with ProcessPoolExecutor(jobs) as ex:
        for i, _ in enumerate(ex.map(_assemble_one, todo, chunksize=2), 1):
            if i % 200 == 0:
                print(f"assemble: {i}/{len(todo)} issues", flush=True)


def _compact_one(args):
    root, year, table = args
    store.compact(Path(root) / "store", year, (table,))
    return year, table


def run_compact(root, jobs=8):
    """One process per (year, table); the token tables of the largest years go first."""
    years = sorted({r["year"] for r in _issues()})
    todo = sorted(((root, y, t) for y in years for t in store.TABLES), key=lambda a: (a[2] != "tokens", -int(a[1])))
    with ProcessPoolExecutor(jobs) as ex:
        for i, (y, t) in enumerate(ex.map(_compact_one, todo), 1):
            if i % 50 == 0:
                print(f"compact: {i}/{len(todo)}", flush=True)


def run_search(root):
    store.build_search(Path(root) / "store", Path(root) / "store" / "search.sqlite")


PAGE_KIND = {"bd_layer": "born_digital", "abbyy_layer": "ocr_layer", "layer_raster": "ocr_layer", "other_layer": "ocr_layer",
             "image_only_bd": "image_only", "image_only_scanned": "image_only", "blank": "blank"}


def run_summary(root, out=None):
    """results/corpus/pages_by_year.csv from the page table, and summary.json from the store's tables when they exist."""
    import csv
    from collections import Counter, defaultdict
    out = Path(out) if out else Path(__file__).resolve().parents[2] / "results" / "corpus"
    out.mkdir(parents=True, exist_ok=True)
    by_year = defaultdict(Counter)
    totals = Counter()
    for issue in _issues():
        ads_p = ads.ads_pages(issue["issue"])
        for r in page_rows(root, issue):
            kind = "advertisements" if r["page"] in ads_p else PAGE_KIND[r["page_class"]]
            by_year[int(r["year"])][kind] += 1
            totals[kind] += 1
            totals["class:" + r["page_class"]] += 1
            totals["stratum:" + r["stratum"]] += 1
    cols = ["born_digital", "ocr_layer", "image_only", "blank", "advertisements"]
    with (out / "pages_by_year.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["year", *cols])
        for y in sorted(by_year):
            w.writerow([y, *(by_year[y][c] for c in cols)])
    summary = {"pages": sum(totals[c] for c in cols), "pages_by_kind": {c: totals[c] for c in cols},
               "pages_by_class": {k[6:]: v for k, v in sorted(totals.items()) if k.startswith("class:")},
               "pages_by_stratum": {k[8:]: v for k, v in sorted(totals.items()) if k.startswith("stratum:")}}
    store_dir = Path(root) / "store"
    if (store_dir / "pages").exists():
        summary.update(_store_summary(store_dir))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print("summary:", summary["pages"], "pages")


def _store_summary(store_dir):
    """Grades and readings across the corpus, from the compacted tables."""
    import duckdb
    db = duckdb.connect()
    p = str(store_dir / "pages" / "*.parquet")
    t = str(store_dir / "tokens" / "*.parquet")
    r = str(store_dir / "readings" / "*.parquet")
    q = lambda sql: db.execute(sql).fetchall()  # noqa: E731
    grades = {f"{s}|{g}": n for s, g, n in q(
        f"SELECT p.stratum, t.grade, count(*) FROM '{t}' t JOIN '{p}' p USING (sha256, page) GROUP BY 1, 2")}
    readings = {k: n for k, n in q(
        f"SELECT reader, count(DISTINCT sha256 || '-' || page) FROM '{r}' WHERE status = 'read' GROUP BY 1")}
    readings["line_reader"] = q(f"SELECT count(DISTINCT sha256 || '-' || page) FROM '{store_dir / 'lines' / '*.parquet'}'"
                                f" WHERE text IS NOT NULL")[0][0]
    text_pages = q(f"SELECT text_source, count(*) FROM '{p}' GROUP BY 1")
    return {"tokens_by_stratum_and_grade": grades, "pages_read_by_reader": readings,
            "pages_by_text_source": {str(k): v for k, v in text_pages},
            "tokens": sum(grades.values())}
