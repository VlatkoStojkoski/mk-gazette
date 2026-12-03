"""Assemble one issue: from its PDF and the readings of its pages to the rows of every published table.

What it does
  For each page of an issue (see pages.py for the page table):
    - a born-digital page (path `layer`): its text is the PDF's own typed layer with the character fixes (pdftext.py);
      every token is graded `exact`;
    - a page read from its image (path `read`): every reading of it is graded token by token (grade.py);
    - a blank page: no text.
  Then the advertisements part is left out of every derived row (ads.py): pages inside an ads part get a page row and
  nothing else; on the page just before an ads part, every table keeps only what stands above the heading.

Inputs, per page read from its image (`PageInputs`)
  render      {rotation, png_sha256, size}: the 200-dpi render (render.py)
  readings    {reader: [{text, status, source}, ...]}: whole-page readings, oldest first (pdf_layer, tesseract, tess_ft,
              tesseract_300, indra, haiku, page_reader_08b, page_reader); `source` names the model and settings
  tesseract   stock Tesseract's words on the render (witness.py), {"words": [...]}; or None
  line        the line reader's record of the page (line_reader.py); or None
Output: {table: [rows]} for the tables of store.py.

Deterministic: yes, given the same inputs (grading and the born-digital text are deterministic CPU code).
"""
import json
from dataclasses import dataclass, field

from . import ads, compare, grade, pages, pdftext

STRATUM_ERA = {"old_1945_1989": "old_1945_1989", "old_1990_2001": "old_1990_2001", "modern_image": "modern_2002on"}
PAGE_LEVEL_READERS = ("pdf_layer", "tesseract", "tess_ft", "tesseract_300", "indra", "haiku", "page_reader_08b",
                      "page_reader")


@dataclass
class PageInputs:
    render: dict | None = None
    readings: dict = field(default_factory=dict)
    tesseract: dict | None = None
    line: dict | None = None


def _cut_text(issue, page, text):
    """(text kept, whether it was cut) for one whole-page reading."""
    lines = (text or "").split("\n")
    keep = ads.keep_lines(issue, page, lines)
    return "\n".join(lines[:keep]), keep < len(lines)


def _tesseract_lines(words):
    """[(key, [word index, ...]), ...] in Tesseract's order."""
    out, at = [], {}
    for i, w in enumerate(words):
        key = (w["block"], w["par"], w["line"])
        if key not in at:
            at[key] = len(out)
            out.append((key, []))
        out[at[key]][1].append(i)
    return out


def word_rows(words):
    """witness.py's word dicts -> the row form grade.py and lines.py take: [text, conf, left, top, width, height, block, par,
    line]"""
    return [[w["text"], w["conf"], *w["box"], w["block"], w["par"], w["line"]] for w in words or []]


def _cut_words(issue, page, words):
    lines = _tesseract_lines(words)
    keep = ads.keep_lines(issue, page, [" ".join(words[i]["text"] for i in idx) for _, idx in lines])
    kept = {i for _, idx in lines[:keep] for i in idx}
    return [w for i, w in enumerate(words) if i in kept]


def _cut_tokens(issue, page, graded):
    """The graded page's tokens above the advertisements heading (all of them on any other page)."""
    text, where = grade.chosen_lines(graded)
    lines = text.split("\n")
    keep = ads.keep_lines(issue, page, lines)
    if keep == len(lines):
        return graded["tokens"], text
    limit = sum(len(l) + 1 for l in lines[:keep])
    toks, last = [], None
    for t, w in zip(graded["tokens"], where):
        pos = w[0] if w else last
        if pos is not None and pos >= limit:
            break
        toks.append(t)
        last = pos
    return toks, "\n".join(lines[:keep])


def _token_rows(sha, page, toks):
    return [{"sha256": sha, "page": page, "i": i, "text": t["text"], "grade": t["grade"], "reader": t.get("reader"),
             "basis": t.get("basis"), "families": list(t.get("families") or []), "box": t.get("box"),
             "box_source": t.get("box_source"), "conf": t.get("conf"), "hyphen": t.get("hyphen")}
            for i, t in enumerate(toks)]


def born_digital(row, fixed, boxes, lex):
    """One born-digital page from its fixed lines [(line id, text)]: (page text, `exact` tokens boxed by their line, cut)."""
    issue, page = row["issue"], row["page"]
    keep = ads.keep_lines(issue, page, [t for _, t in fixed])
    cut = keep < len(fixed)
    fixed = fixed[:keep]
    text = pdftext.page_text(fixed, lex)
    toks = []
    for lid, line in fixed:
        box = boxes.get(lid)
        clean, spans = compare.tokens(line)
        for a, b in spans:
            toks.append({"text": clean[a:b], "grade": "exact", "reader": "pdf_layer", "basis": "layer", "families": ["pdf_layer"],
                         "box": box, "box_source": "pdf_line"})
    return text, toks, cut


def read_page(row, inp: PageInputs):
    """Grade one page read from its image. -> (graded page, readings, words, line record), all above the advertisements
    heading. The inputs are cut first and graded as cut, so grading the published tables again gives the same result."""
    issue, sha, page = row["issue"], row["sha256"], row["page"]
    reads_cut = {}
    for reader, reads in inp.readings.items():
        kept = []
        for r in reads:
            text, cut = _cut_text(issue, page, r.get("text") or "")
            kept.append({**r, "text": text, "cut": cut})
        reads_cut[reader] = kept
    words = _cut_words(issue, page, (inp.tesseract or {}).get("words") or [])
    line = inp.line
    if line and line.get("lines"):
        keep = ads.keep_lines(issue, page, [l.get("text") or "" for l in line["lines"]])
        line = {**line, "lines": line["lines"][:keep]}
    readings = {reader: [r["text"] for r in rs if r.get("status", "read") == "read" and r["text"]]
                for reader, rs in reads_cut.items()}
    graded = grade.grade_page({k: v for k, v in readings.items() if v}, line, word_rows(words) or None,
                              STRATUM_ERA[row["stratum"]], row["page_class"], (inp.render or {}).get("png_sha256"))
    return graded, reads_cut, words, line


def assemble(issue_row, page_rows, doc, pdf_records, inputs: dict, lex):
    """One issue -> {table: rows}. page_rows: the page table's rows (pages.rows_of); doc: the open PyMuPDF document;
    pdf_records: its page records (pdftext.read_document); inputs: {page: PageInputs} for its `read` pages."""
    enc = None
    out = {t: [] for t in ("pages", "page_text", "tokens", "readings", "tesseract_words", "lines")}
    issue = issue_row["issue"]
    for row in page_rows:
        sha, page = row["sha256"], row["page"]
        part = next((p for p, a, b in ads.parts(issue) if a <= page <= b), "main")
        prow = {**row, "part": part, "text_source": None, "cut_at_heading": False, "pivot": None, "skew": None, "agreed_share": None,
                "tokens": 0, "grade_counts": None}
        inp = inputs.get(page)
        if inp and inp.render:
            prow.update(rotation=inp.render.get("rotation"), render_sha256=inp.render.get("png_sha256"),
                        render_size=inp.render.get("size"))
        if part == "ads" or row["path"] == "blank":
            out["pages"].append(prow)
            continue
        if row["path"] == "layer":
            rec = pdf_records[page - 1]
            if enc is None:
                enc = pdftext.font_encodings(pdf_records, lex)
            fixed = pdftext.born_digital_lines(doc[page - 1], rec, pdf_records, lex, enc)
            boxes = {l["id"]: [round(v * 200 / 72) for v in (l["x0"], l["y0"], l["x1"], l["y1"])] for l in rec["lines"]}
            text, toks, cut = born_digital(row, fixed, boxes, lex)
            prow.update(text_source="pdf_layer", cut_at_heading=cut, tokens=len(toks), grade_counts=json.dumps({"exact": len(toks)}))
        else:
            graded, reads, words, line = read_page(row, inp or PageInputs())
            toks, text = _cut_tokens(issue, page, graded)
            counts = {}
            for t in toks:
                counts[t["grade"]] = counts.get(t["grade"], 0) + 1
            was_cut = len(toks) < len(graded["tokens"]) or any(r["cut"] for rs in reads.values() for r in rs)
            prow.update(text_source="graded", cut_at_heading=was_cut, pivot=graded.get("pivot"), skew=(line or {}).get("skew"),
                        agreed_share=graded.get("agreed_share"), tokens=len(toks), grade_counts=json.dumps(counts))
            for reader, rs in reads.items():
                for n, r in enumerate(rs):
                    out["readings"].append({"sha256": sha, "page": page, "reader": reader, "n": n, "text": r["text"],
                                            "status": r.get("status", "read"), "cut_at_heading": r["cut"],
                                            "source": json.dumps(r.get("source") or {}, ensure_ascii=False)})
            for i, w in enumerate(words):
                out["tesseract_words"].append({"sha256": sha, "page": page, "i": i, "text": w["text"], "conf": w["conf"],
                                               "box": w["box"], "block": w["block"], "par": w["par"], "line": w["line"]})
            for i, l in enumerate((line or {}).get("lines") or []):
                out["lines"].append({"sha256": sha, "page": page, "i": i, **{k: l.get(k) for k in LINE_FIELDS}})
        out["pages"].append(prow)
        out["page_text"].append({"sha256": sha, "page": page, "issue": issue, "year": row["year"], "text": text})
        out["tokens"].extend(_token_rows(sha, page, toks))
    return out


# the line reader's per-line fields kept in the `lines` table (line_reader.py names them)
LINE_FIELDS = ("id", "tesseract_key", "verdict", "box_200", "level_box_200", "box_300", "rect_300", "source", "ncc",
               "width", "height", "text", "conf", "start_frame", "width_48", "skip")
