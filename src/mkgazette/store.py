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


def _schemas():
    import pyarrow as pa
    s, i16, i32, i64, f32, f64, b = pa.string(), pa.int16(), pa.int32(), pa.int64(), pa.float32(), pa.float64(), pa.bool_()
    li, lf, ls = pa.list_(i32), pa.list_(f64), pa.list_(s)
    key = [("sha256", s), ("page", i32)]
    return {
        "issues": [("issue", s), ("series", s), ("year", i16), ("number", i32), ("month", i16), ("sha256", s), ("bytes", i64),
                   ("pages", i32), ("half", s), ("held_out", s), ("url", s), ("hf_path", s), ("note", s), ("parts", s)],
        "pages": key + [("pid", s), ("issue", s), ("series", s), ("year", i16), ("number", i32), ("page_class", s),
                        ("path", s), ("stratum", s), ("half", s), ("held_out", s), ("part", s), ("rotation", i16), ("skew", f64),
                        ("render_sha256", s), ("render_size", li), ("text_source", s), ("cut_at_heading", b),
                        ("pivot", s), ("agreed_share", f32), ("tokens", i32), ("grade_counts", s)],
        "page_text": key + [("issue", s), ("year", i16), ("text", s)],
        "tokens": key + [("i", i32), ("text", s), ("grade", s), ("reader", s), ("basis", s), ("families", ls),
                         ("box", li), ("box_source", s), ("conf", i16), ("hyphen", s)],
        "readings": key + [("reader", s), ("n", i16), ("text", s), ("status", s), ("cut_at_heading", b), ("source", s)],
        "tesseract_words": key + [("i", i32), ("text", s), ("conf", f64), ("box", li), ("block", i16), ("par", i16),
                                  ("line", i16)],
        "lines": key + [("i", i32), ("id", s), ("tesseract_key", li), ("verdict", s), ("box_200", li),
                        ("level_box_200", lf), ("box_300", lf), ("rect_300", lf), ("source", s), ("ncc", f64),
                        ("width", i32), ("height", i32), ("text", s), ("conf", pa.list_(i16)), ("start_frame", li),
                        ("width_48", i32), ("skip", s)],
    }


def schema(table):
    import pyarrow as pa
    return pa.schema(_schemas()[table])


def _coerce(r, sch):
    out = {}
    for f in sch:
        v = r.get(f.name)
        if v is None or v == "":
            out[f.name] = None if v is None or str(f.type) != "string" else v
            continue
        t = str(f.type)
        if t in ("int16", "int32", "int64"):
            v = int(v)
        elif t in ("float", "double"):
            v = float(v)
        elif t == "string" and not isinstance(v, str):
            v = json.dumps(v, ensure_ascii=False, sort_keys=True)
        elif t.startswith("list<item: int"):
            v = [int(round(x)) for x in v]
        elif t.startswith(("list<item: float", "list<item: double")):
            v = [float(x) for x in v]
        out[f.name] = v
    return out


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


def _issue_files(root, year, table):
    return [f for f in (d / f"{table}.jsonl.gz" for d in sorted((Path(root) / "_issues" / str(year)).glob("*"))) if f.exists()]


def compact(root, year, tables=TABLES):
    """Per-issue rows of one year -> <root>/<table>/<year>.parquet, sorted by the table's key (a stable sort).

    Rows are turned into Arrow one issue at a time, so a year's largest table stays a few GB in memory."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    for table in tables:
        sch = schema(table)
        parts = []
        for f in _issue_files(root, year, table):
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                rows = [_coerce(json.loads(line), sch) for line in fh]
            if rows:
                parts.append(pa.Table.from_pylist(rows, schema=sch))
        if not parts:
            continue
        t = pa.concat_tables(parts).sort_by([(k, "ascending") for k in ORDER[table]]).combine_chunks()
        out = Path(root) / table / f"{year}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, out, compression="zstd", compression_level=6, row_group_size=250_000, write_statistics=True)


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
