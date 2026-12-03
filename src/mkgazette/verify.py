"""Grade pages again from the published tables and compare with the published tokens and text.

    gz verify --data DIR --year 1995 [--limit N]

DIR holds the tables as the dataset lays them out: DIR/<table>/<year>.parquet (pages, readings, tesseract_words, lines,
tokens, page_text). For every page read from its image, the page's readings, Tesseract words and line-reader lines are
put back into the form the grader takes (corpus.PageInputs) and graded again; the tokens and the page text must equal the
published ones. Nothing is read from the PDFs or the models: this checks the grading, which is deterministic CPU code.
"""
import collections
import json
from pathlib import Path

from . import corpus

TOKEN_FIELDS = ("text", "grade", "reader", "basis", "families", "box", "box_source", "conf", "hyphen")


def _table(data, name, year, columns=None):
    import pyarrow.parquet as pq
    f = Path(data) / name / f"{year}.parquet"
    return pq.read_table(f, columns=columns).to_pylist() if f.exists() else []


def _by_page(rows):
    out = collections.defaultdict(list)
    for r in rows:
        out[(r["sha256"], r["page"])].append(r)
    return out


def page_inputs(page, readings, words, lines):
    """One page's rows of the tables -> corpus.PageInputs."""
    reads = collections.defaultdict(list)
    for r in sorted(readings, key=lambda r: (r["reader"], r["n"])):
        reads[r["reader"]].append({"text": r["text"], "status": r["status"], "source": json.loads(r["source"] or "{}")})
    tess = [{"text": w["text"], "conf": w["conf"], "box": w["box"], "block": w["block"], "par": w["par"], "line": w["line"]}
            for w in sorted(words, key=lambda w: w["i"])]
    line = None
    if lines:
        line = {"render_size": page["render_size"], "skew": page["skew"] or 0.0,
                "lines": [{k: l[k] for k in corpus.LINE_FIELDS} for l in sorted(lines, key=lambda l: l["i"])]}
    render = {"rotation": page["rotation"], "png_sha256": page["render_sha256"], "size": page["render_size"]}
    return corpus.PageInputs(render=render, readings=dict(reads), tesseract={"words": tess} if tess else None, line=line)


def _norm(v):
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    return v


def verify_year(data, year, limit=None, log=print):
    """-> {pages, tokens, pages_equal, tokens_equal, text_equal, first_differences}"""
    pages = [p for p in _table(data, "pages", year) if p["text_source"] == "graded"]
    pages.sort(key=lambda p: (p["sha256"], p["page"]))
    if limit:
        pages = pages[:limit]
    want = {(p["sha256"], p["page"]) for p in pages}
    keep = lambda rows: [r for r in rows if (r["sha256"], r["page"]) in want]  # noqa: E731
    readings = _by_page(keep(_table(data, "readings", year)))
    words = _by_page(keep(_table(data, "tesseract_words", year)))
    lines = _by_page(keep(_table(data, "lines", year)))
    tokens = _by_page(keep(_table(data, "tokens", year)))
    texts = {(r["sha256"], r["page"]): r["text"] for r in keep(_table(data, "page_text", year))}
    out = {"year": year, "pages": len(pages), "tokens": 0, "pages_equal": 0, "tokens_equal": 0, "text_equal": 0,
           "first_differences": []}
    for p in pages:
        k = (p["sha256"], p["page"])
        inp = page_inputs(p, readings.get(k, []), words.get(k, []), lines.get(k, []))
        graded = corpus.read_page(p, inp)[0]
        toks, text = corpus._cut_tokens(p["issue"], p["page"], graded)
        got = [[_norm(t.get(f) if f != "families" else list(t.get(f) or [])) for f in TOKEN_FIELDS] for t in toks]
        pub = [[_norm(r[f]) for f in TOKEN_FIELDS] for r in sorted(tokens.get(k, []), key=lambda r: r["i"])]
        same_tokens = sum(a == b for a, b in zip(got, pub))
        out["tokens"] += len(pub)
        out["tokens_equal"] += same_tokens if len(got) == len(pub) else 0
        out["text_equal"] += text == texts.get(k)
        if got == pub and text == texts.get(k):
            out["pages_equal"] += 1
        elif len(out["first_differences"]) < 5:
            i = next((i for i, (a, b) in enumerate(zip(got, pub)) if a != b), min(len(got), len(pub)))
            out["first_differences"].append({"issue": p["issue"], "page": p["page"], "tokens": [len(got), len(pub)],
                                             "at": i, "regraded": got[i] if i < len(got) else None,
                                             "published": pub[i] if i < len(pub) else None,
                                             "text_equal": text == texts.get(k)})
    log(f"verify {year}: {out['pages_equal']}/{out['pages']} pages equal, {out['tokens_equal']:,}/{out['tokens']:,} tokens,"
        f" text {out['text_equal']}/{out['pages']}")
    return out


def main(data, years, limit=None):
    res = [verify_year(data, y, limit) for y in years]
    bad = [r for r in res if r["pages_equal"] != r["pages"]]
    for r in bad:
        print(json.dumps(r["first_differences"], ensure_ascii=False, indent=1))
    return 1 if bad else 0

