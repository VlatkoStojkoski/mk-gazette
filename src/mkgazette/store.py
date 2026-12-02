"""The published tables: per-issue rows written as they are made, then compacted into Parquet, one file per table and year.

Tables (all keyed by `sha256` + `page`, the PDF's SHA-256 and the 1-based page; join to issues on `sha256`)
  issues           one row per issue: the manifest row and its parts
  pages            one row per page: class, path, stratum, split, part, render, where its text came from, grade counts
  page_text        the text of every page outside the advertisements part (born-digital: the PDF's own; read: graded)
  tokens           every token of that text, in order, with its grade, the readers that support it and a box
  readings         every whole-page reading of every read page (reader, n-th read, text, source)
  tesseract_words  stock Tesseract's words on the 200-dpi render, with boxes
  lines            the line reader's lines: Tesseract line, verdict, boxes, crop source, text, confidence per character
Layout: <root>/<table>/<year>.parquet (zstd), sorted by sha256, page and the row's order within the page.

Search: build_search() makes a SQLite FTS5 file over page_text (trigram tokenizer: finds any phrase of three or more
characters, inside words too).

Deterministic: yes; rows are sorted before writing and Parquet is written without timestamps.
"""
import gzip
import json
import sqlite3
from pathlib import Path

TABLES = ("issues", "pages", "page_text", "tokens", "readings", "tesseract_words", "lines")
ORDER = {"pages": ("sha256", "page"), "page_text": ("sha256", "page"), "tokens": ("sha256", "page", "i"),
         "readings": ("sha256", "page", "reader", "n"), "tesseract_words": ("sha256", "page", "i"),
         "lines": ("sha256", "page", "i"), "issues": ("year", "issue")}


def write_issue(root, issue, year, tables):
    """Write one issue's rows: <root>/_issues/<year>/<issue>/<table>.jsonl.gz."""
    d = Path(root) / "_issues" / str(year) / issue
    d.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with gzip.open(d / f"{name}.jsonl.gz", "wt", encoding="utf-8", compresslevel=6) as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    (d / "DONE").write_text("")


def done(root, issue, year):
    return (Path(root) / "_issues" / str(year) / issue / "DONE").exists()


def _rows(root, year, table):
    for d in sorted((Path(root) / "_issues" / str(year)).glob("*")):
        f = d / f"{table}.jsonl.gz"
        if f.exists():
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                for line in fh:
                    yield json.loads(line)


def compact(root, year, tables=TABLES):
    """Per-issue rows of one year -> <root>/<table>/<year>.parquet."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    for table in tables:
        rows = list(_rows(root, year, table))
        if not rows:
            continue
        key = ORDER[table]
        rows.sort(key=lambda r: tuple(r.get(k) for k in key))
        for r in rows:              # nested values that vary in shape are kept as JSON text
            for k, v in r.items():
                if isinstance(v, dict):
                    r[k] = json.dumps(v, ensure_ascii=False, sort_keys=True)
        out = Path(root) / table / f"{year}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), out, compression="zstd", compression_level=6,
                       row_group_size=250_000, write_statistics=True)


def build_search(root, out):
    """A SQLite FTS5 (trigram) file over page_text: SELECT issue, page FROM page_text WHERE page_text MATCH '"..."'."""
    import pyarrow.parquet as pq
    out = Path(out)
    out.unlink(missing_ok=True)
    db = sqlite3.connect(out)
    db.execute("CREATE VIRTUAL TABLE page_text USING fts5(text, issue UNINDEXED, page UNINDEXED, sha256 UNINDEXED, "
               "tokenize='trigram')")
    for f in sorted((Path(root) / "page_text").glob("*.parquet")):
        t = pq.read_table(f, columns=["text", "issue", "page", "sha256"]).to_pylist()
        db.executemany("INSERT INTO page_text VALUES (?, ?, ?, ?)",
                       [(r["text"], r["issue"], r["page"], r["sha256"]) for r in t])
        db.commit()
    db.execute("INSERT INTO page_text(page_text) VALUES ('optimize')")
    db.commit()
    db.close()
