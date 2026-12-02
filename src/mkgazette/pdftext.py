"""The PDF's own text layer, page by page: lines with geometry, a reading order, zones, and the text of a page.

What it does
  A page of a gazette PDF either carries a text layer that was typed (born-digital issues of 2002 onward), a text layer an
  OCR engine laid under a scan (the ABBYY layers of older issues), or no text at all. This module reads that layer.

  `read_page(page, n)` turns one PyMuPDF page into a page record:
      n, w, h            page number (1-based) and size in PDF points
      lines              the text lines in reading order, each
                           id        "p<n>l<k>", k over every line of the page (running heads included)
                           sid       the line's position in the PDF's own content stream
                           text      the line's characters (spans joined; trailing spaces dropped)
                           x0 y0 x1 y1   its box in points (padding spaces left out of x0/x1)
                           size font marks   body size, font name, [[start, end, ["bold" | "italic" | "sup" | "sub"]]]
                           segs      [{x0, x1, at}]: pieces of one visual row merged into the line (table cells, leaders)
                           col       "L" | "R" (column of a two-column page) or "F" (full width, or a one-column page)
                           zone      "body" | "running_header" | "footnote"
      columns, gutter    1 or 2, and the x of the column gutter
      body_size          the font size most characters are set in
      raster             boxes of embedded images that cover 2.5% of the page or more, below the top 8%
      images             number of images the page uses
      letters            Cyrillic and Latin letters outside running heads (the page classes use it)
      text               the lines outside running heads, one per line
  Reading order is by geometry: bands cut by full-width lines, inside a band the left column, then the right, and a row of
  pieces on one baseline is merged into one line. The same order is used for every layer (born-digital and OCR).
  `fit_page_numbers(records)` then finds the issue's printed page numbering and returns to the body a bare number at a page
  top that is not the page number (an act number); `read_pdf(path)` does both for a whole PDF.

  Born-digital page text: `born_digital_lines(records, lex)` applies the character fixes a typed layer needs, line by line:
    - legacy keyboard-map fonts (MAC C, MacedonianHelv, MacedonianTms) whose Cyrillic is typed through a Latin keyboard map;
    - fonts that a PDF uses with such a map under an ordinary name (found per PDF from its words: `font_encodings`);
    - per-font character tables (Times New Roman quote codes; the AlbanianNewRoman keyboard map for ë, Ë, ç);
    - a Latin letter inside a Cyrillic word, or the reverse, by a fixed look-alike table;
    - glyphs the layer sets apart from their word (`inset_rows`): a letter drawn as a text object of its own, or one word
      set as two touching text lines;
  and `page_text(lines, lex)` joins them, joining a word broken by a line-end hyphen when the lexicon says it is one word.
  The lexicon `lex` is a set of lower-case words (Macedonian and Albanian) of the gazette's typed text, built by
  `build_lexicon` from the typed pages outside the advertisements part; see also `load_lexicon`.

  This text is per page, not per item. It holds every line of the page outside its running heads, in reading order, one
  line per printed line, and nothing from other pages. Text built per item (an act and its blocks: title, articles,
  points, tables) is a different cut of the same characters: a paragraph that runs over a page break belongs to the page
  it starts on there, lines that are not part of any item (separator rules, the publisher's colophon, notices left out)
  are dropped, table cells are regrouped by row, and lines are joined by spaces. Line by line, the characters are the
  same, with the same fixes and the same hyphen decisions.

  Scanned-layer page text (an OCR engine's layer under a scan): `layer_text(page)`, PyMuPDF's plain `get_text()`.

Deterministic: yes, for a given PDF and PyMuPDF version. PyMuPDF 2.0 and 2.1 give the same text; 2.1 moves the box of a
few lines by under a point.
"""
import re
import unicodedata

# ---------------------------------------------------------------------------------------------------------------- page records
CYR = re.compile(r"[Ѐ-ӿ]")
LAT = re.compile(r"[A-Za-z]")

MONTHS = ("јануари|февруари|март|април|мај|јуни|јули|август|септември|октомври|ноември|декември|"
          "ЈАНУАРИ|ФЕВРУАРИ|МАРТ|АПРИЛ|МАЈ|ЈУНИ|ЈУЛИ|АВГУСТ|СЕПТЕМВРИ|ОКТОМВРИ|НОЕМВРИ|ДЕКЕМВРИ")
WEEKDAYS = "понеделник|вторник|среда|четврток|петок|сабота|недела|Понеделник|Вторник|Среда|Четврток|Петок|Сабота|Недела"
# a running head: page, issue, date, masthead
HEAD = re.compile(r"^\s*((Стр|Страна|Бр|Број)\s*\.?\s*\d+|СЛУЖБЕН\s+(ВЕСНИК|ЛИСТ)|\d{1,2}\s*\.?\s*(" + MONTHS + r")\s+\d{4}|("
                  + WEEKDAYS + r")\s*,|.*\s-\s(Бр|Број|Стр|Страна)\.?\s*\d|\d{1,4}\s*$)", re.I)

FLAG_ITALIC = 2
FLAG_BOLD = 16
MAX_RULES = 4000


def _marks_of(span, base_size, base_y):
    m = []
    name = span["font"].lower()
    if span["flags"] & FLAG_BOLD or "bold" in name or "black" in name:
        m.append("bold")
    if span["flags"] & FLAG_ITALIC or "italic" in name or "oblique" in name:
        m.append("italic")
    if span["size"] < 0.82 * base_size:
        dy = span["origin"][1] - base_y
        if dy < -1.2:
            m.append("sup")
        elif dy > 1.2:
            m.append("sub")
    return m


def _line_record(line):
    """One PyMuPDF line -> a line record, or None when it holds no visible text."""
    spans = [s for s in line["spans"] if s["text"] != ""]
    if not spans or not "".join(s["text"] for s in spans).strip():
        return None
    base = max(spans, key=lambda s: len(s["text"].strip()) * s["size"])
    base_size, base_y = base["size"], base["origin"][1]
    text, marks, pos = "", [], 0
    for s in spans:
        t = s["text"]
        ms = _marks_of(s, base_size, base_y)
        if ms and t.strip():
            marks.append([pos, pos + len(t), ms])
        text += t
        pos += len(t)
    x0, y0, x1, y1 = line["bbox"]
    # padding spaces widen a line's box (leaders, numbers aligned with spaces); the extent that matters is the ink's
    first, last = spans[0], spans[-1]
    fw = (first["bbox"][2] - first["bbox"][0]) / max(1, len(first["text"]))
    lw = (last["bbox"][2] - last["bbox"][0]) / max(1, len(last["text"]))
    x0 += fw * (len(first["text"]) - len(first["text"].lstrip()))
    x1 -= lw * (len(last["text"]) - len(last["text"].rstrip()))
    return {"x0": round(x0, 1), "y0": round(y0, 1), "x1": round(x1, 1), "y1": round(y1, 1), "text": text.rstrip(),
            "size": round(base_size, 1), "font": base["font"].split("+")[-1], "marks": marks}


def _crossing(lines, x):
    return sum(1 for l in lines if l["x0"] + 3 < x < l["x1"] - 3)


def find_gutter(lines, width):
    """x of the column gutter, or None for a one-column page: where few lines pass over, with text on both sides."""
    n = len(lines)
    if n < 12:
        return None
    lo, hi = int(0.36 * width), int(0.64 * width)
    fewest = min(_crossing(lines, x) for x in range(lo, hi))
    xs = [x for x in range(lo, hi) if _crossing(lines, x) <= fewest]
    g = (min(xs) + max(xs)) / 2
    left = sum(1 for l in lines if l["x1"] <= g + 4)
    right = sum(1 for l in lines if l["x0"] >= g - 4)
    if fewest > 0.30 * n or left < 6 or right < 6:
        return None
    return g


def _column(line, gutter):
    if gutter is None:
        return "F"
    if line["x1"] <= gutter + 4:
        return "L"
    if line["x0"] >= gutter - 4:
        return "R"
    return "F"


def _row_key(l):
    return (round(l["y0"] / 2), l["x0"])


def order_lines(lines, gutter):
    """Reading order: bands cut by full-width lines; inside a band the left column, then the right."""
    for l in lines:
        l["col"] = _column(l, gutter)
    if gutter is None:
        return sorted(lines, key=_row_key)
    # a number or short heading directly above a full-width line belongs to it (an item that starts across both columns)
    for f in [l for l in lines if l["col"] == "F"]:
        top = f
        for _ in range(2):
            h = top["y1"] - top["y0"]
            above = [l for l in lines if l["col"] != "F" and 0 <= top["y0"] - l["y1"] < 1.0 * h + 2 and l["x0"] <= top["x0"] + 10
                     and len(l["text"].strip()) <= 60]
            if not above:
                break
            top = max(above, key=lambda l: l["y1"])
            top["col"] = "F"
    full = sorted((l for l in lines if l["col"] == "F"), key=lambda l: (l["y0"] + l["y1"]))
    out, top = [], -1e9
    for f in full + [None]:
        bottom = (f["y0"] + f["y1"]) / 2 if f else 1e9
        for c in ("L", "R"):
            band = [l for l in lines if l["col"] == c and top <= (l["y0"] + l["y1"]) / 2 < bottom]
            out += sorted(band, key=_row_key)
        if f:
            out.append(f)
            top = (f["y0"] + f["y1"]) / 2
    return out


def _same_row(a, b):
    ov = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
    return ov > 0.5 * min(a["y1"] - a["y0"], b["y1"] - b["y0"])


def merge_rows(ordered):
    """Lines on one visual row of one column (the cells of a table row, a number after its leader) become one line with
    segments, left to right; a gap over 14 pt is written as a tab, a smaller one as a space."""
    out = []
    for l in ordered:
        prev = out[-1] if out else None
        if prev and prev["col"] == l["col"] and _same_row(prev["_last"], l) and l["x0"] >= prev["_last"]["x1"] - 1:
            sep = "\t" if l["x0"] - prev["_last"]["x1"] > 14 else " "
            shift = len(prev["text"]) + len(sep)
            prev["segs"].append({"x0": l["x0"], "x1": l["x1"], "at": shift})
            prev["marks"] += [[a + shift, b + shift, m] for a, b, m in l["marks"]]
            prev["text"] += sep + l["text"]
            prev["x1"] = max(prev["x1"], l["x1"])
            prev["y0"], prev["y1"] = min(prev["y0"], l["y0"]), max(prev["y1"], l["y1"])
            prev["sid"] = min(prev["sid"], l["sid"])
            prev["_last"] = l
        else:
            out.append({**l, "segs": [{"x0": l["x0"], "x1": l["x1"], "at": 0}], "_last": l})
    for l in out:
        l.pop("_last")
    return out


def _drawings(page):
    try:
        return page.get_drawings()
    except Exception:  # noqa: BLE001 - a page whose drawings cannot be read has none for our purposes
        return []


def drawn_rules(drawings, W, H):
    """Horizontal and vertical strokes of the page's vector drawings: lines, thin rectangles, and the edges of cell rectangles."""
    out = []

    def put(x0, y0, x1, y1):
        x0, x1 = min(x0, x1), max(x0, x1)
        y0, y1 = min(y0, y1), max(y0, y1)
        w, h = x1 - x0, y1 - y0
        if ((h <= 2.5 and w >= 6) or (w <= 2.5 and h >= 6)) and -5 <= x0 <= W + 5 and -5 <= y0 <= H + 5:
            out.append([round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)])
    for dr in drawings:
        for it in dr.get("items", []):
            if len(out) >= MAX_RULES:
                return out
            if it[0] == "l":
                put(it[1].x, it[1].y, it[2].x, it[2].y)
            elif it[0] == "re":
                r = it[1]
                if r.width <= 2.5 or r.height <= 2.5:
                    put(r.x0, r.y0, r.x1, r.y1)
                elif r.width < 0.98 * W or r.height < 0.98 * H:          # a cell or frame: its four edges
                    put(r.x0, r.y0, r.x1, r.y0)
                    put(r.x0, r.y1, r.x1, r.y1)
                    put(r.x0, r.y0, r.x0, r.y1)
                    put(r.x1, r.y0, r.x1, r.y1)
    return out


def _zones(lines, n, W, H, drawings):
    """Mark each line body, running_header (a head cue in the top 8.5% of a page after the first) or footnote (smaller than
    the body size, below a short horizontal rule, in the rule's column)."""
    sizes = {}
    for l in lines:
        sizes[l["size"]] = sizes.get(l["size"], 0) + len(l["text"])
    body = max(sizes, key=sizes.get) if sizes else 0
    rules = [(dr["rect"].x0, dr["rect"].x1, dr["rect"].y0) for dr in drawings
             if dr["rect"].height < 1.5 and 30 < dr["rect"].width < 0.4 * W]
    for l in lines:
        l["zone"] = "body"
        if n > 1 and l["y1"] < 0.085 * H and HEAD.match(l["text"]):
            l["zone"] = "running_header"
        elif rules and l["size"] < 0.95 * body and any(r[2] < l["y0"] and r[0] - 8 <= l["x0"] <= r[1] + 40 for r in rules):
            l["zone"] = "footnote"
    return body


def _raster(page, W, H):
    out = []
    try:
        for im in page.get_image_info():
            x0, y0, x1, y1 = im["bbox"]
            if max(0, x1 - x0) * max(0, y1 - y0) >= 0.025 * W * H and y0 > 0.08 * H:
                out.append([round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)])
    except Exception:  # noqa: BLE001 - unreadable image info: no raster boxes
        pass
    return out


def count_letters(text):
    return len(CYR.findall(text)) + len(LAT.findall(text))


def _body_text(lines):
    return "".join(l["text"] + "\n" for l in lines if l["zone"] != "running_header")


def read_page(page, n):
    """One PyMuPDF page -> its page record (see the module docstring)."""
    W, H = page.rect.width, page.rect.height
    lines = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0:
            continue
        for ln in b["lines"]:
            r = _line_record(ln)
            if r:
                r["sid"] = len(lines)
                lines.append(r)
    gutter = find_gutter(lines, W)
    ordered = merge_rows(order_lines(lines, gutter))
    drawings = _drawings(page)
    body = _zones(ordered, n, W, H, drawings)
    for k, l in enumerate(ordered):
        l["id"] = f"p{n}l{k}"
    text = _body_text(ordered)
    return {"n": n, "w": round(W), "h": round(H), "columns": 1 if gutter is None else 2,
            "gutter": None if gutter is None else round(gutter, 1), "body_size": body, "lines": ordered,
            "raster": _raster(page, W, H), "images": len(page.get_images()), "rules": drawn_rules(drawings, W, H),
            "letters": count_letters(text), "text": text}


PAGE_NO = re.compile(r"(?:Стр(?:ана)?|Страница|Str)\s*\.?\s*(\d{1,4})\b|^\s*(\d{1,4})\s*$|\b(\d{1,4})\s*$")
BARE = re.compile(r"^\s*(\d{1,4})\s*$")


def fit_page_numbers(records):
    """The printed page number of PDF page n is n + offset, one offset per issue. The offset most running-head numbers agree
    on is taken; a bare number in a running head that is not the page's printed number goes back to the body (an act number
    at a page top). Changes zones and text in place, sets `printed_page`; returns the offset or None."""
    votes = {}
    for p in records:
        for l in p.get("lines", []):
            if l.get("zone") != "running_header":
                continue
            for m in PAGE_NO.finditer(l["text"]):
                v = int(next(g for g in m.groups() if g))
                votes[v - p["n"]] = votes.get(v - p["n"], 0) + 1
    off = None
    offs = {o for o, v in votes.items() if v >= 2}       # parts of one PDF restart their numbering (ads part, supplements)
    if votes:
        best = max(votes, key=votes.get)
        if votes[best] >= 2 and votes[best] >= 0.3 * sum(1 for p in records if p.get("lines")):
            off = best
    for p in records:
        if off is not None:
            p["printed_page"] = p["n"] + off
        for l in p.get("lines", []):
            m = BARE.match(l["text"])
            if l.get("zone") == "running_header" and m and off is not None and (int(m.group(1)) - p["n"]) not in offs and p["n"] > 1:
                l["zone"] = "body"
                l["zone_note"] = "bare number at the page top is not the page number"
        p["text"] = _body_text(p.get("lines", []))
    return off


def read_document(doc):
    """An open PyMuPDF document -> (its page records, the printed page offset). A page PyMuPDF cannot read is a record
    with `error`."""
    records = []
    for n, page in enumerate(doc, 1):
        try:
            records.append(read_page(page, n))
        except Exception as e:  # noqa: BLE001 - one broken page does not stop the issue
            records.append({"n": n, "text": "", "letters": 0, "images": 0, "lines": [], "raster": [], "rules": [], "error": str(e)})
    return records, fit_page_numbers(records)


def read_pdf(path):
    """A PDF file -> (its page records, the printed page offset)."""
    import pymupdf
    with pymupdf.open(str(path)) as doc:
        return read_document(doc)


def layer_text(page):
    """The text of a scanned page's OCR layer, as PyMuPDF gives it (`page.get_text()`)."""
    return page.get_text()


# ---------------------------------------------------------------------------------------------------------------- character fixes
UP, LOW = "А-ЯЃЌЉЊЏЅЖЈЀЍ", "а-яѓќѕљњџјѐѝ"
LAT_UP, LAT_LOW = "A-ZËÇ", "a-zëç"
CYR_L = re.compile(rf"[{UP}{LOW}]")
LAT_L = re.compile(rf"[{LAT_UP}{LAT_LOW}]")
# Latin -> Cyrillic look-alikes; the reverse map repairs a Cyrillic letter in a Latin word
LAT2CYR = dict(zip("AaBCcEeHKkMOoPpTXxyJjSs", "АаВСсЕеНКкМОоРрТХхуЈјЅѕ"))
CYR2LAT = {v: k for k, v in LAT2CYR.items()}


def homoglyph_fixes(text):
    """(start, end, from, to) for each letter of a word written in the other script: a word with both scripts takes the script
    of most of its letters, and only letters of the look-alike table change. Words of one script, codes with digits and words
    with a minority letter that has no look-alike are left as printed."""
    out = []
    for m in re.finditer(r"[^\W\d_]+", text):
        w = m.group()
        cy, la = len(CYR_L.findall(w)), len(LAT_L.findall(w))
        if not cy or not la or len(w) < 2:
            continue
        to_cyr = cy >= la
        table = LAT2CYR if to_cyr else CYR2LAT
        if any(not (CYR_L.match(c) if to_cyr else LAT_L.match(c)) and c not in table for c in w):
            continue
        for k, c in enumerate(w):
            if c in table and ((to_cyr and LAT_L.match(c)) or (not to_cyr and CYR_L.match(c))):
                out.append((m.start() + k, m.start() + k + 1, c, table[c]))
    return out


# The legacy Macedonian fonts of 2001-15 layers: Cyrillic typed through a Latin keyboard map (the page shows Cyrillic).
# `‡` is drawn as an en dash. MacedonianHelv/MacedonianTms use the same map; their `#` and `&` stay as the layer has them.
MACC = dict(zip("abvgd|e`zyijklqmnwoprst}ufhc~x{" "ABVGD\\E@ZYIJKLQMNWOPRST]UFHC^X[" "‡",
                "абвгдѓежзѕијклљмнњопрстќуфхцчџш" "АБВГДЃЕЖЗЅИЈКЛЉМНЊОПРСТЌУФХЦЧЏШ" "–"))
MACC_FONT = re.compile(r"^(MAC\s?C|Macedonian\s?(Helv|Tms))", re.I)
# Fonts whose layer gives a printed character the wrong code: {font: {layer char: printed char}}, each pair checked on the
# page images. AlbanianNewRoman is an Albanian keyboard-map font: `[` `{` `]` print as ë Ë ç.
FONT_MAP = {"Times New Roman": {"―": "“", "‖": "”", "‟": "’"},
            **{f: {"[": "ë", "{": "Ë", "]": "ç"} for f in ("AlbanianNewRoman", "AlbanianNewRomanBold", "AlbanianNewRomanItalic")}}
# Albanian keyboard maps found under ordinary font names: ë Ë ç on the keys of [ { ], or ë on `
SQ_KB = {"sq_bracket": {"[": "ë", "{": "Ë", "]": "ç"}, "sq_grave": {"`": "ë"}}
KBTOK = re.compile(r"[A-Za-z`~{}|\[\]@^\\]{3,}")
KBSYM = re.compile(r"[A-Za-z][`~{}|\[\]^\\]|[`~{}|\[\]^\\][A-Za-z]")
DECTOK = re.compile(r"[A-Za-z`~{}|\[\]@^\\‡]+")
KBMARK = re.compile(r"[`~{}|\[\]^\\‡]|(?<=[A-Z])@|@(?=[A-Z])")
EMAIL = re.compile(r"[\w.-]+@[\w-]+\.[\w.]+")
ROMAN = re.compile(r"^[IVXLCM]+$")
HAS_LATIN = re.compile(r"[A-Za-z]")
HAS_CYR = re.compile(r"[Ѐ-ӿ]")


def font_decode(text):
    return "".join(MACC.get(c, c) for c in text)


def load_lexicon(*paths):
    """The union of word lists (one word per line or whitespace-separated, lower case)."""
    lex = set()
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            lex |= set(fh.read().split())
    return lex


LEX_MIN_COUNT = 3
LEX_MK_FROM, LEX_SQ_FROM = 2009, 2012          # years whose typed text the two word lists are counted from
LEX_MK_WORD = re.compile(r"[а-яѓќѕљњџјѐѝ]{3,}")
LEX_SQ_WORD = re.compile(r"[a-zëç]{3,}")
BROKEN_MK = re.compile(r"[A-Za-zА-Яа-яЀ-ӿ]+-\s*\n\s*[A-Za-zА-Яа-яЀ-ӿ]+")
BROKEN_SQ = re.compile(r"[A-Za-zËëÇçА-Яа-яЀ-ӿ]+-\s*\n\s*[A-Za-zËëÇçА-Яа-яЀ-ӿ]+")


def _latin_line(line):
    """A line of 10+ letters, 80% or more of them Latin (ASCII, ë, ç)."""
    letters = [ch for ch in line if ch.isalpha()]
    return len(letters) >= 10 and sum(ch.isascii() or ch in "ëçËÇ" for ch in letters) / len(letters) >= 0.8


def build_lexicon(texts):
    """The word lists the fixes and hyphen decisions use, from typed text: `texts` is an iterable of (year, text), one per
    issue: the plain text (`read_page(...)["text"]`) of the issue's bd_layer pages outside its advertisements part, joined
    in page order, so that a word broken over a page break is dropped like one broken over a line.
      Macedonian: Cyrillic words of 3+ letters, lower-cased, seen 3+ times in text of 2009 onward.
      Albanian:   Latin words of 3+ letters seen 3+ times in text of 2012 onward that holds ë or ç, counted only on lines
                  whose letters are mostly Latin.
    A word broken by a line-end hyphen is dropped from the count, both fragments. Returns (mk_words, sq_words), sorted."""
    import collections
    mk, sq = collections.Counter(), collections.Counter()
    for year, t in texts:
        if not t:
            continue
        if year >= LEX_MK_FROM:
            mk.update(LEX_MK_WORD.findall(BROKEN_MK.sub(" ", t).lower()))
        if year >= LEX_SQ_FROM and re.search(r"[ëç]", t):
            for line in BROKEN_SQ.sub(" ", t).split("\n"):
                if _latin_line(line):
                    sq.update(LEX_SQ_WORD.findall(line.lower()))
    return (sorted(w for w, n in mk.items() if n >= LEX_MIN_COUNT), sorted(w for w, n in sq.items() if n >= LEX_MIN_COUNT))


def font_encodings(records, lex):
    """Fonts that this PDF uses with a keyboard map under an ordinary name, decided from the words set in them, since the same
    name is an ordinary font in other PDFs: {font: "macc" | "sq_bracket" | "sq_grave"}. Read over the lines of the PDF's pages
    with a text layer (100 letters or more).
      macc   20+ words of 3+ characters in the font, 3+ with a map symbol inside a word (not an e-mail), half or more of them
             Macedonian words once decoded, 0.2 above the share that are words as they stand; a font with Unicode Cyrillic in over
             a tenth of its Latin lines has no map;
      sq_*   of its words holding the map's symbols, half or more are Albanian words through the map, 0.2 above both other readings.
    Fonts decoded by name (MACC_FONT, FONT_MAP) are left out."""
    if not lex:
        return {}
    lines = [l for p in records if p.get("letters", 0) >= 100 for l in p.get("lines", [])]
    by, cyr = {}, {}
    for l in lines:
        f, t = l.get("font") or "", l.get("text") or ""
        if f and not MACC_FONT.match(f) and f not in FONT_MAP and HAS_LATIN.search(t):
            if HAS_CYR.search(t):
                cyr[f] = cyr.get(f, 0) + 1
                by.setdefault(f, [])
            else:
                by.setdefault(f, []).extend(KBTOK.findall(t))
    out = {}
    for f, toks in by.items():
        sym = [t for t in toks if KBSYM.search(t) and "@" not in t]
        n_lines = cyr.get(f, 0) + sum(1 for l in lines if (l.get("font") or "") == f and HAS_LATIN.search(l.get("text") or "")
                                      and not HAS_CYR.search(l.get("text") or ""))
        if len(toks) < 20 or len(sym) < 3 or cyr.get(f, 0) > 0.1 * n_lines:
            continue
        mk = sum(font_decode(t).lower() in lex for t in toks) / len(toks)
        raw = sum(t.lower() in lex for t in toks) / len(toks)
        if mk >= 0.5 and mk >= raw + 0.2:
            out[f] = "macc"
            continue
        for name, m in SQ_KB.items():
            own = [t for t in sym if any(c in m for c in t)]
            if len(own) < 3:
                continue
            hit = sum("".join(m.get(c, c) for c in t).lower() in lex for t in own) / len(own)
            other = max(sum(t.lower() in lex for t in own), sum(font_decode(t).lower() in lex for t in own)) / len(own)
            if hit >= 0.5 and hit >= other + 0.2:
                out[f] = name
                break
    return out


def _kb_letter(c):
    return c.isalpha() or c in "[{]`"


def font_map_fixes(text, font, enc):
    """(offset, layer char, printed char) by the per-font table, or by an Albanian keyboard map this PDF uses for the font
    (where the symbol stands next to a letter: a bracket among digits or spaces stays a bracket)."""
    fm = FONT_MAP.get(font or "")
    if fm:
        return [(k, c, fm[c]) for k, c in enumerate(text) if c in fm]
    m = SQ_KB.get(enc.get(font or ""))
    if not m:
        return []
    return [(k, c, m[c]) for k, c in enumerate(text)
            if c in m and ((k > 0 and _kb_letter(text[k - 1])) or (k + 1 < len(text) and _kb_letter(text[k + 1])))]


def kb_words(text, lex):
    """(start, end) of the words of a line in a keyboard-map font found in this PDF that stand for Macedonian: the same font
    also draws real Latin words, so a word of 3+ characters is decoded when it holds a map symbol or decodes to a Macedonian
    word; a shorter word (or a Roman numeral) between two decoded words, or of two lower-case or capitalised letters (one
    lower-case letter) when most of the line's longer words are decoded. E-mail addresses stay."""
    mail = [(m.start(), m.end()) for m in EMAIL.finditer(text)]
    toks = [m for m in DECTOK.finditer(text) if not any(a <= m.start() < b for a, b in mail)]
    long_ = [m for m in toks if len(m.group()) > 2 and not ROMAN.match(m.group())]
    yes = {m.start() for m in long_ if KBMARK.search(m.group()) or font_decode(m.group()).lower() in lex}
    yes |= {m.start() for m in toks if len(m.group()) <= 2 and KBMARK.search(m.group())}
    most = bool(long_) and sum(m.start() in yes for m in long_) >= 0.5 * len(long_)
    out = []
    for i, m in enumerate(toks):
        t = m.group()
        if m.start() in yes:
            out.append(m)
            continue
        if len(t) > 2 and not ROMAN.match(t):
            continue
        flanked = 0 < i < len(toks) - 1 and toks[i - 1].start() in yes and toks[i + 1].start() in yes
        if flanked or (most and len(t) == 2 and (t.islower() or t.istitle())) or (most and len(t) == 1 and t.islower()):
            out.append(m)
            yes.add(m.start())
    return [(m.start(), m.end()) for m in out]


def font_decode_ok(line, lex, enc):
    """A line in a keyboard-map font (by name, or found in this PDF) whose decoded words are Macedonian at least as often as
    its raw words are words (an Albanian line in that font is not decoded)."""
    f = line.get("font") or ""
    if not (MACC_FONT.match(f) or enc.get(f) == "macc") or not re.search(r"[A-Za-z‡]", line["text"]):
        return False
    if not MACC_FONT.match(f) and HAS_CYR.search(line["text"]):
        return False
    if not lex:
        return True
    raw = [w.lower() for w in KBTOK.findall(line["text"])]
    if not raw:
        return True
    dec = [font_decode(w).lower() for w in raw]
    return sum(w in lex for w in dec) / len(dec) >= sum(w in lex for w in raw) / len(raw)


def _apply_inset_rows(text, rows):
    """Apply inset rows (descending offsets) whose `from` still reads so at their offsets."""
    for r in sorted(rows, key=lambda r: -r["start"]):
        if text[r["start"]:r["end"]] == r["from"]:
            text = text[:r["start"]] + r["to"] + text[r["end"]:]
    return text


def fix_line(line, lex, enc, rows=()):
    """The text of one born-digital line with the character fixes applied (see the module docstring). `rows`: the line's
    inset rows. A line whose glyph went into another line comes back empty."""
    text, font = line["text"], line.get("font") or ""
    if not MACC_FONT.match(font) and font_decode_ok(line, lex, enc):           # a font this PDF uses with the keyboard map
        spans = [(a, b) for a, b in kb_words(text, lex) if font_decode(text[a:b]) != text[a:b]]
        if spans:
            for a, b in reversed(spans):
                text = text[:a] + font_decode(text[a:b]) + text[b:]
            return text
    if MACC_FONT.match(font) and font_decode_ok(line, lex, enc):
        decoded = font_decode(text)
        if decoded != text:
            return decoded
    if rows:
        # an inset only moves a glyph: the line keeps its other fixes, found away from the rows' offsets, and every edit is
        # applied in descending offset order
        busy = {k for r in rows for k in range(r["start"], max(r["end"], r["start"] + 1))}
        fixes = [(k, k + 1, to) for k, c, to in font_map_fixes(text, font, enc) if k not in busy]
        t = text
        for k, e, to in fixes:
            t = t[:k] + to + t[e:]
        fixes += [(s, e, to) for s, e, _, to in homoglyph_fixes(t) if s not in busy]
        ops = [(r["start"], "row", r) for r in rows] + [(f[0], "fix", f) for f in fixes]
        for _, kind, x in sorted(ops, key=lambda o: -o[0]):
            if kind == "fix":
                text = text[:x[0]] + x[2] + text[x[1]:]
            elif text[x["start"]:x["end"]] == x["from"]:
                text = text[:x["start"]] + x["to"] + text[x["end"]:]
        return text
    for k, _, to in font_map_fixes(text, font, enc):
        text = text[:k] + to + text[k + 1:]
    for s, e, _, to in homoglyph_fixes(text):
        text = text[:s] + to + text[e:]
    return text


# ---------------------------------------------------------------------------------------------------------------- insets
INSET_WORD = re.compile(r"\w", re.U)
LETTERS = re.compile(r"[^\W\d_]+", re.U)
SHORT_WORDS = set("на да за во со од до не ни но се си ги го ја ли ме ми те ти му им ви ве па та ах ох ај".split())
THIN = 0.5          # pt: two known words this far apart or more stay apart


def _glyphs(page):
    """(x0, x1, baseline y, size, char) of every glyph on the page."""
    out = []
    for b in page.get_text("rawdict")["blocks"]:
        for ln in b.get("lines", []):
            for sp in ln["spans"]:
                for c in sp["chars"]:
                    out.append((c["bbox"][0], c["bbox"][2], round(c["origin"][1], 1), sp["size"], c["c"]))
    return out


def _joins(lines):
    """Segments of one line whose boxes touch (a gap under a fifth of an em) with a letter or digit on each side: one word the
    layer set as two text lines, joined by the row merger with a space or tab. The separator goes."""
    rows = []
    for l in lines:
        segs = l.get("segs") or []
        for a, b in zip(segs, segs[1:]):
            at = b["at"]
            if at < 2 or l["text"][at - 1] not in " \t" or not INSET_WORD.match(l["text"][at - 2]) \
                    or not INSET_WORD.match(l["text"][at:at + 1] or " "):
                continue
            gap = b["x0"] - a["x1"]
            if gap < 0.2 * (l.get("size") or 10):
                rows.append({"line": l["id"], "op": "replace", "start": at - 1, "end": at, "from": l["text"][at - 1], "to": "",
                             "gap": round(gap, 2), "kind": "join"})
    return rows


def _host_of(o, ot, lines, gl):
    """The line on the orphan's row that holds its glyph's place, and that line's glyphs; None unless exactly one fits."""
    mine = [g for g in gl if g[4] == ot[0] and g[0] < o["x1"] + 1 and g[1] > o["x0"] - 1 and o["y0"] - 1 <= g[2] <= o["y1"] + 1]
    if not mine:
        return None
    base, size = mine[0][2], mine[0][3]
    reach = 0.2 * size
    cands = [h for h in lines if h is not o and len(h["text"].strip()) > len(ot)
             and max(o["x1"], mine[0][1]) >= h["x0"] - reach and min(o["x0"], mine[0][0]) <= h["x1"] + reach
             and h["y0"] - 1 <= base <= h["y1"] + 1 and abs(h["size"] - size) <= 0.1 * size]
    hosts = []
    for h in cands:                       # the host's own glyphs lie on the orphan's baseline and spell its text
        hg = sorted((g for g in gl if abs(g[2] - base) <= 1.0 and h["x0"] - 1 <= g[0] <= h["x1"] + 1 and g[4].strip()
                     and not (abs(g[0] - mine[0][0]) < 0.05 and g[4] == ot[0])), key=lambda g: g[0])
        if "".join(g[4] for g in hg) == re.sub(r"\s+", "", h["text"]):
            hosts.append((h, hg))
    if len(hosts) != 1:
        return None
    return hosts[0][0], hosts[0][1], mine[0]


def inset_candidates(page, record):
    """Rows that put back glyphs the layer set apart (before the word test of `inset_rows`): joins of touching segments, and
    for each body line of one or two characters (an orphan) the row that inserts it into its host and the row that empties
    it. `record` is the page's record from read_page."""
    lines = record["lines"]
    rows = _joins(lines)
    orphans = [l for l in lines if 1 <= len(l["text"].strip()) <= 2 and len(l.get("segs") or [1]) == 1
               and l["zone"] == "body" and "zone_note" not in l]
    if not orphans:
        return rows
    gl = _glyphs(page)
    for o in orphans:
        ot = o["text"].strip()
        found = _host_of(o, ot, lines, gl)
        if not found:
            continue
        h, hg, g0 = found
        offs = [i for i, c in enumerate(h["text"]) if c.strip()]       # text offset of each host glyph
        left = max((i for i, g in enumerate(hg) if g[1] <= g0[0] + 0.5), default=None)
        right = min((i for i, g in enumerate(hg) if g[0] >= g0[1] - 0.5), default=None)
        sw = 0.2 * g0[3]
        touch_l = left is not None and g0[0] - hg[left][1] < sw
        touch_r = right is not None and hg[right][0] - g0[1] < sw
        if touch_l and touch_r:            # inside a word: the layer's whitespace between its neighbours is the gap it left
            start, end = offs[left] + 1, offs[right]
        elif touch_l:
            start = end = offs[left] + 1
        elif touch_r:
            start = end = offs[right]
        else:
            continue
        s = o["text"].index(ot)
        rows.append({"line": h["id"], "op": "insert" if start == end else "replace", "start": start, "end": end,
                     "from": h["text"][start:end], "to": ot, "kind": "orphan", "orphan": o["id"]})
        rows.append({"line": o["id"], "op": "replace", "start": s, "end": s + len(ot), "from": ot, "to": "", "kind": "orphan",
                     "orphan": o["id"]})
    return rows


def _script(w):
    return "cyr" if HAS_CYR.search(w) else "lat"


def _tokens_at(t, a, b):
    """Letter tokens of t that overlap [a, b] (inclusive ends)."""
    return [m.group() for m in LETTERS.finditer(t) if m.start() <= b and m.end() >= a]


def _known(w, lex):
    return w.lower() in lex or w.lower() in SHORT_WORDS


def _chained(t, s, cuts):
    """The letter token at the separator [s, s+1) once every touching join of the line is applied (a word in 3+ pieces)."""
    drop = {i for a, b in cuts for i in range(a, b)}
    new, at = [], None
    for i, c in enumerate(t):
        if i == s:
            at = len(new)
        if i not in drop:
            new.append(c)
    return _tokens_at("".join(new), at - 1, at) if at is not None else []


def _keep_inset(row, t, lex, cuts):
    """Whether a candidate row is kept: geometry says where a glyph sits, the words decide."""
    s, e, to = row["start"], row["end"], row["to"]
    new = t[:s] + to + t[e:]
    if to:                                                   # an orphan placed into its host
        if not to.isalnum():
            return False
        return any(_known(w, lex) for w in _tokens_at(new, s, s + len(to))) or not any(_known(w, lex) for w in _tokens_at(t, s, e))
    a, b = t[s - 1:s], t[e:e + 1]                            # a join: the separator goes
    if not (a.isalpha() and b.isalpha()) or _script(a) != _script(b):
        return False
    left, right = _tokens_at(t, s - 1, s - 1), _tokens_at(t, e, e)
    kl, kr = any(_known(w, lex) for w in left), any(_known(w, lex) for w in right)
    if kl and kr and row["gap"] >= THIN:
        return False
    if any(_known(w, lex) for w in _tokens_at(new, s - 1, s)):
        return True
    if len(cuts) > 1 and any(_known(w, lex) for w in _chained(t, s, cuts)):
        return True
    if _script(a) == "lat":
        return False
    if min(len(left[0]) if left else 0, len(right[0]) if right else 0) < 2:
        return False
    return not (kl or kr)


def inset_rows(page, record, lex):
    """The kept inset rows of a page: {line id: [row, ...]}. An orphan's two rows are kept or dropped together."""
    cands = inset_candidates(page, record)
    text = {l["id"]: l["text"] for l in record["lines"]}
    cuts = {}
    for r in cands:
        if r["kind"] == "join":
            cuts.setdefault(r["line"], []).append((r["start"], r["end"]))
    groups = {}
    for r in cands:
        key = ("join", r["line"], r["start"]) if r["kind"] == "join" else ("orphan", r["orphan"])
        groups.setdefault(key, []).append(r)
    out = {}
    for g in groups.values():
        main = next((r for r in g if r["to"] or r["from"] in (" ", "\t")), None)
        if main and _keep_inset(main, text[main["line"]], lex, cuts.get(main["line"], [])):
            for r in g:
                out.setdefault(r["line"], []).append(r)
    return out


# ---------------------------------------------------------------------------------------------------------------- hyphens and page text
WORD = rf"[{UP}{LOW}{LAT_UP}{LAT_LOW}]"
LINE_END_HYPHEN = re.compile(rf"({WORD}+)-$")
LINE_START_WORD = re.compile(rf"{WORD}+")
# a definite article, an ordinal ending or an Albanian case ending after an acronym or a numeral with a hyphen (ИОП-от, UE-së)
ACRO_SUFFIX = re.compile(r"(от|та|то|те|ов|ва|во|ве|он|на|но|не|ите|ата|ото|ови|иве|ава|ви|ри|ти|ми|ни|ен|ена|ено|"
                         r"së|në|të|ja|ve|it|in|un|ut|ët|ës|ën|i|e|a)")


def acronym_hyphen(a, b):
    """True when `a-b` broken at a line end is a printed hyphen after an acronym: an all-capital first part followed by a
    capitalised word that is not all capitals (АД-Скопје) or by an article or ending (ИОП-от)."""
    if not (a.isupper() and b):
        return False
    if b[0].isupper() and not b.isupper() and len(b) > 1:
        return True
    return bool(ACRO_SUFFIX.fullmatch(b))


def hyphen_decisions(texts, lex):
    """For lines in reading order, {index: "joined" | "acronym" | "kept"} of each line that ends in a hyphen before a word that
    continues it: an acronym's hyphen stays (no space after it), a broken word is joined when the joined form is a lexicon
    word or its parts are not both words, and kept (with the line break) when both parts are words and the join is not."""
    out = {}
    live = [i for i, t in enumerate(texts) if t.strip()]
    for k, i in enumerate(live[:-1]):
        m = LINE_END_HYPHEN.search(texts[i].rstrip())
        if not m:
            continue
        nxt = texts[live[k + 1]].lstrip()
        w = LINE_START_WORD.match(nxt)
        if not w or not (nxt[0].islower() or (m.group(1).isupper() and nxt[0].isupper())):
            continue
        whole = (m.group(1) + w.group()).lower()
        if acronym_hyphen(m.group(1), w.group()):
            out[i] = "acronym"
        elif whole in lex:
            out[i] = "joined"
        elif m.group(1).lower() in lex and w.group().lower() in lex:
            out[i] = "kept"
        else:
            out[i] = "joined"
    return out


def born_digital_lines(page, record, records, lex, enc=None):
    """The page's lines outside running heads, in reading order, with the character fixes applied: [(line id, text)].
    `records`: every page record of the PDF (the keyboard-map fonts are found per PDF; pass `enc` to reuse them)."""
    enc = font_encodings(records, lex) if enc is None else enc
    rows = inset_rows(page, record, lex)
    out = []
    for l in record["lines"]:
        if l["zone"] == "running_header":
            continue
        out.append((l["id"], fix_line(l, lex, enc, rows.get(l["id"], ()))))
    return out


def page_text(lines, lex):
    """Born-digital page text from fixed lines [(id, text)]: one line per line, stripped; a line a glyph left is dropped; a
    word broken by a line-end hyphen is joined (or its acronym hyphen kept) onto the line it starts, as one word. NFC."""
    texts = [t.strip() for _, t in lines if t.strip()]
    dec = hyphen_decisions(texts, lex)
    parts = []
    for i, t in enumerate(texts):
        d = dec.get(i)
        if d == "joined":
            parts.append(t[:-1])
        elif d == "acronym":
            parts.append(t)
        else:
            parts.append(t + ("\n" if i + 1 < len(texts) else ""))
    return unicodedata.normalize("NFC", "".join(parts))
