"""The line reader's training lines: line crops of real Gazette pages, each with a label that two or more readers agree on, plus
exact pairs from born-digital pages. No model is called here; the readings the labels come from are inputs.

Which pages
  Only dev-half pages (pages.py `half` = dev) that are in no held-out group (`held_out` empty), and never a page of the truth
  set (the lines the readers are scored on: their pages are passed in as `exclude`). Pages are put in groups:
    e45  1945-59    e60  1960-69    e80  1980-90    e91  1991-2001     (pixel pages of old print; the 1970s are held out)
    mod  2002-25 pixel pages (image pages)
    modx 2002-25 born-digital pages (exact pairs, below)
  A PDF whose hash puts it in validation (is_validation_pdf: about one in 25) gives validation lines only.

What a line is
  A stock-Tesseract line of the page's 200-dpi render (lines.lines_of on the page's Tesseract words, not levelled), kept when
  lines.line_verdict passes it. Tesseract gives the box and nothing else.

The readings of a line (line_readings)
  The other readers give page text without boxes, so each reader's text is laid against Tesseract's page tokens (Levenshtein over
  tokens folded by compare.loose_key: case, Latin look-alikes, quote and dash shapes) and the reader's words for one line are the
  stretch between the line's two ends. An end counts only where the alignment is clean: inside a run of equal tokens or of
  one-for-one replacements, or beside tokens only the reader has when those are punctuation (closing marks join the line before,
  opening marks the line after), or beside tokens only Tesseract has. Any other end gives that reader no reading of the line.
  At least half of the line's Tesseract tokens must equal the reader's (the anchor that says the stretch is this line), so
  Tesseract chooses which lines can be located but never a character of a label. A stretch that holds the reader's markup
  (* # | ` _ < > \\ ~ $ or an HTML tag) is dropped. A reading is the reader's own characters, NFC, white space as one space.

Families (Tesseract is none of them)
  pdf_layer        the PDF's own text layer (the ABBYY layer on old print), for pages of class abbyy_layer, layer_raster or
                   other_layer
  haiku            Claude Haiku 5.5's page read (a read that passed its validators; when a page had none, a batch read that ended
                   on its own)
  page_reader_08b  the earlier fine-tuned Qwen3.5-0.8B page reader (reads that stopped on their own, without flags)
  indra            indra-ocr 1.1.2
  So a label is either the ABBYY layer or the output of a model (Haiku, the 0.8B reader, indra), confirmed by a second one.

The rule (judge)
  base: two or more families give the line the same string, character for character (strict when three or more do). loose (two
  or more equal after folding) is counted but never trains. A label needs two or more letters or digits and at most 220
  characters. indra cannot write ќ ѓ ѕ, so a line with one of them qualifies only through other families.

The draw (draw_group), per group, of whole pages in hash order
  A page is `free` when two or more families other than indra read it: there ќ ѓ ѕ keep their natural rate. Free pages are taken
  first, a page at a time, while the group holds fewer than CAP lines; then other pages only as far as the share of lines with
  ќ ѓ ѕ stays at RARE_FLOOR of the free pages' rate or above. Validation: from validation PDFs, free pages first, at most 15 lines
  a page (by hash), until VAL_CAP lines.

The veto (vetoed)
  indra writes к г з where the print has ќ ѓ ѕ, so when the one other family of a two-family agreement misreads such a letter the
  same way, the two agree on a wrong label ("ке" for "ќе"). A drawn line whose agreement is exactly one family plus indra is
  dropped when stock Tesseract's reading of the line shows more of ќ ѓ ѕ than the label has ћ ђ (in Serbian text Tesseract's
  mkd model writes ќ ѓ for ћ ђ). Tesseract only vetoes; it never supplies a character.

The crops (crop_lines)
  Cut exactly as the line reader's own crops are (lines.cut_page): the PDF page at 300 dpi when the PDF is at most 20 MB, else
  the 200-dpi render enlarged 1.5 times, the box padded out to the white. A crop under 8 px high or 16 px wide is left out.

Exact pairs (exact_page), group modx
  EXACT_PAGES born-digital pages in hash order (not rotated ones): drawn at 200 dpi in grey, stock Tesseract (mkd, psm 3) for the
  line boxes as on real pages, the same page at 300 dpi cut the same way; the label is the PDF layer's words in the box, taken
  only when the line is whole and alone in its widest crop (exact_line_text). Clean renders: no scan-like damage is added.

Inputs     page-table rows (pages.py), Tesseract words of the 200-dpi render, each family's page text, the truth-set pages, PDFs
Outputs    label rows: line_id, pid, sha256, page, year, page_class, group, order, box (200 dpi), tesseract (its text of the
           line), families_on_page, rule (strict | base | loose), label (None for loose), families, dissent
           draw rows: the same and `set` (train | val); crops: (line_id, PNG bytes, info); write_crops packs a PDF's crops as a tar
           and index rows (offset, bytes, png_sha256 added) for train.line_reader.pack
Seeds      every choice by hash is salted with `seed`. The shipped line reader's set used another salt string (see
           docs/training.md); with the default salt the same recipe draws a different but equally made set.
Deterministic: yes. The labels, the draw and the veto are pure functions of their inputs; the crops are deterministic for one
PyMuPDF and Pillow build, and the exact pairs also depend on the Tesseract build.
"""
import collections
import hashlib
import io
import os
import re
import subprocess
import unicodedata

from .. import lines as L
from ..compare import TOKEN, loose_key

SEED = "mk-gazette/line-data"
GROUPS = ("e45", "e60", "e80", "e91", "mod")      # pixel groups; modx is made by exact_page
FAMILIES = ("pdf_layer", "haiku", "page_reader_08b", "indra")
LAYER_CLASSES = ("abbyy_layer", "layer_raster", "other_layer")   # pages whose text layer is a family
CAP = 300_000             # training lines per group at most
VAL_MOD = 25              # PDFs with hash % VAL_MOD == 0 give validation lines only
VAL_CAP = 3000            # validation lines per group (a page's lines are added whole, up to 15)
VAL_PER_PAGE = 15
ANCHOR = 0.5              # share of a line's Tesseract tokens that must equal the reader's
MAX_LABEL = 220           # characters
RARE = "ќѓѕЌЃЅ"           # what indra cannot write
SERB = "ћђЋЂ"             # Serbian letters stock Tesseract (mkd) reads as ќ ѓ
RARE_FLOOR = 0.5          # the draw keeps lines with RARE at this share of their natural rate at least
EXACT_PAGES = 3600        # born-digital pages rendered for exact pairs
TINY = (8, 16)            # a crop under this many px high or wide is left out

TAG = re.compile(r"</?[A-Za-z][^<>\n]{0,40}>")
MARK = set("*#|`_<>\\~$\x00")
CLOSING = set(".,;:!?)]}»“”’%")      # marks that end a line when only the reader has them there (no dash: it may open the next)
OPENING = set("([{«„‘")
WS = re.compile(r"\s+")


def h(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def group_of(year):
    return ("e45" if year < 1960 else "e60" if year < 1970 else "e70" if year < 1980 else "e80" if year < 1991
            else "e91" if year < 2002 else "mod")


def is_validation_pdf(sha256, seed=SEED):
    return int(h(seed, "val", sha256), 16) % VAL_MOD == 0


def line_id(pid, box, seed=SEED):
    return "L" + h(seed, "lid", pid, *box)[:15]


def fold(text):
    return loose_key(text).replace(" ", "")


def trainable_group(row):
    """a page-table row -> (group or None, why). why: in, out_test, out_held_<group name>, or out_other (not a pixel page of 1945
    on, nor a born-digital page of 2002 on). The truth set's pages are left out later (draw_group, exact_pages)."""
    y = row.get("year")
    pixel = row.get("path") == "read"
    bd = row.get("path") == "layer" and isinstance(y, int) and y >= 2002
    if not (pixel or bd) or not isinstance(y, int) or y < 1945:
        return None, "out_other"
    g = group_of(y) if pixel else "modx"
    if row.get("half") != "dev":
        return None, "out_test"
    if row.get("held_out") or g == "e70":
        return None, f"out_held_{row.get('held_out')}"
    return g, "in"


# ---------------------------------------------------------------- the readings of a line
def reader_tokens(text):
    """a reader's page text -> (text with tags blanked, [(start, end)] of its tokens without markup tokens, their folded keys)"""
    t = TAG.sub(lambda m: "\x00" * len(m.group(0)), unicodedata.normalize("NFC", text or ""))
    spans = [(m.start(), m.end()) for m in TOKEN.finditer(t) if not (set(m.group(0)) <= MARK)]
    return t, spans, [loose_key(t[a:b]) for a, b in spans]


def clean_ends(n_tess, opcodes, reader_toks):
    """Levenshtein opcodes of (Tesseract keys, reader keys) -> (start, end, equal): for a boundary p between Tesseract tokens, the
    reader token where a line starting at p starts and where a line ending at p ends (None when that end is not clean); equal[i]
    says whether Tesseract token i equals its reader token. reader_toks: the reader's tokens as written (punctuation picks the side)"""
    start, end, equal = [None] * (n_tess + 1), [None] * (n_tess + 1), [False] * n_tess
    regions = []
    for op in opcodes:
        tag = "equal" if op.tag == "equal" else "diff"
        if regions and tag == "diff" and regions[-1][0] == "diff":
            regions[-1] = ("diff", regions[-1][1], op.src_end, regions[-1][3], op.dest_end)
        else:
            regions.append((tag, op.src_start, op.src_end, op.dest_start, op.dest_end))
    late = []
    for tag, i1, i2, j1, j2 in regions:
        if tag == "equal" or i2 - i1 == j2 - j1:            # equal, or one-for-one replacements
            for p in range(i1, i2 + 1):
                start[p] = end[p] = j1 + p - i1
            if tag == "equal":
                equal[i1:i2] = [True] * (i2 - i1)
        elif j1 == j2:                                       # tokens only Tesseract has: they map to nothing
            for p in range(i1, i2 + 1):
                start[p] = end[p] = j1
        else:
            late.append((i1, i2, j1, j2))
    for i1, i2, j1, j2 in late:
        if i1 == i2:                                         # tokens only the reader has, at one boundary
            c = 0
            while j1 + c < j2 and set(reader_toks[j1 + c]) <= CLOSING:
                c += 1
            o = 0
            while j2 - o > j1 + c and set(reader_toks[j2 - 1 - o]) <= OPENING:
                o += 1
            if c + o == j2 - j1:
                end[i1], start[i1] = j1 + c, j2 - o
            else:
                end[i1] = start[i1] = None
        else:                                                # an uneven replacement: no end inside or beside it is clean
            for p in range(i1, i2 + 1):
                start[p] = end[p] = None
    return start, end, equal


def line_readings(tess_lines, text):
    """tess_lines: [[folded token, ...] per line]; text: one reader's page text -> [reading or None per line]"""
    from rapidfuzz.distance import Levenshtein
    tk, bounds = [], []
    for toks in tess_lines:
        bounds.append((len(tk), len(tk) + len(toks)))
        tk += toks
    t, spans, rk = reader_tokens(text)
    if not tk or not rk:
        return [None] * len(tess_lines)
    start, end, equal = clean_ends(len(tk), Levenshtein.opcodes(tk, rk), [t[a:b] for a, b in spans])
    out = []
    for a, b in bounds:
        ja, jb = (start[a], end[b]) if b > a else (None, None)
        if ja is None or jb is None or jb <= ja or sum(equal[a:b]) < ANCHOR * (b - a):
            out.append(None)
            continue
        s = t[spans[ja][0]:spans[jb - 1][1]]
        out.append(None if set(s) & MARK else WS.sub(" ", s).strip() or None)
    return out


def judge(readings):
    """{family: reading} of one line -> None, or {"rule": strict|base|loose, "label": the agreed string (None for loose),
    "families": the families that agree, "dissent": another family read it otherwise}"""
    exact, loose = collections.defaultdict(list), collections.defaultdict(list)
    for f in FAMILIES:
        x = readings.get(f)
        if x:
            exact[x].append(f)
            loose[fold(x)].append(f)
    if not exact:
        return None
    label, fams = max(exact.items(), key=lambda kv: (len(kv[1]), kv[0]))
    if len(fams) >= 2:
        return {"rule": "strict" if len(fams) >= 3 else "base", "label": label, "families": fams, "dissent": len(exact) > 1}
    lf = max(loose.values(), key=len)
    if len(lf) >= 2:
        return {"rule": "loose", "label": None, "families": lf, "dissent": len(loose) > 1}
    return None


def page_label_rows(page, words, readings, seed=SEED):
    """one page -> (rows of its lines that qualify under loose or better, tally).
    page: {pid, sha256, page, year, page_class, group}; words: stock Tesseract's words of the 200-dpi render
    [text, conf, left, top, width, height, block, par, line]; readings: {family: page text}"""
    tally = collections.Counter(pages=1)
    lines = [ln for ln in L.lines_of(words) if L.line_verdict(ln) is None]
    tally["lines_ok"] = len(lines)
    if not lines:
        return [], tally
    toks = [[loose_key(m.group(0)) for m in TOKEN.finditer(unicodedata.normalize("NFC", ln["text"]))] for ln in lines]
    per = {}
    for f, text in readings.items():
        if text and text.strip():
            tally["pages_" + f] += 1
            per[f] = line_readings(toks, text)
            tally["located_" + f] += sum(x is not None for x in per[f])
    tally["pages_families_%d" % len(per)] += 1
    on_page = [f for f in FAMILIES if f in per]
    out = []
    for i, ln in enumerate(lines):
        j = judge({f: v[i] for f, v in per.items()})
        if j is None:
            continue
        if j["label"] is not None and (L.alnum(j["label"]) < 2 or len(j["label"]) > MAX_LABEL):
            continue
        tally["rule_" + j["rule"]] += 1
        out.append({"line_id": line_id(page["pid"], ln["box"], seed), "pid": page["pid"], "sha256": page["sha256"], "page": page["page"],
                    "year": page["year"], "page_class": page["page_class"], "group": page["group"], "order": ln["order"], "box": ln["box"],
                    "tesseract": ln["text"], "families_on_page": on_page, **j})
    return out, tally


def page_readings(page_class, layer_text=None, haiku=None, page_reader_08b=None, indra=None):
    """the families' texts of one page (the text layer counts only on a page of a LAYER_CLASSES class)"""
    return {"pdf_layer": layer_text if page_class in LAYER_CLASSES else None, "indra": indra, "haiku": haiku,
            "page_reader_08b": page_reader_08b}


# ---------------------------------------------------------------- the draw
def drop_pages(by_page, exclude):
    """{pid: rows} less the pages in `exclude` -> (what is left, lines dropped)"""
    kept = {pid: rows for pid, rows in by_page.items() if pid not in exclude}
    return kept, sum(len(rows) for pid, rows in by_page.items() if pid in exclude)


def is_free(rows):
    """two or more families other than indra read the page"""
    return len(set(rows[0]["families_on_page"]) - {"indra"}) >= 2


def has_rare(row):
    return bool(set(row["label"]) & set(RARE))


def draw_group(by_page, seed=SEED, cap=CAP, val_cap=VAL_CAP):
    """the base-or-strict label rows of one group, {pid: rows in line order}, truth-set pages already out -> (train rows + val rows,
    each with `set`, and what the draw did). Rows are returned in (sha256, page, order) order."""
    pages = sorted(by_page.items(), key=lambda kv: h(seed, "draw", kv[0]))
    train_pages = [(pid, rows) for pid, rows in pages if not is_validation_pdf(rows[0]["sha256"], seed)]
    val_pages = [(pid, rows) for pid, rows in pages if is_validation_pdf(rows[0]["sha256"], seed)]
    free_lines = [r for pid, rows in train_pages if is_free(rows) for r in rows]
    natural = sum(map(has_rare, free_lines)) / max(1, len(free_lines))
    pick, val, n_fill = [], [], 0
    for pid, rows in train_pages:
        if is_free(rows) and len(pick) < cap:
            pick += rows
    n_free, n_rare = len(pick), sum(map(has_rare, pick))
    room = cap - n_free if natural == 0 else min(cap - n_free, int(n_rare / (natural * RARE_FLOOR)) - n_free)
    for pid, rows in train_pages:
        if not is_free(rows) and n_fill < room:
            pick += rows
            n_fill += len(rows)
    for want_free in (True, False):
        for pid, rows in val_pages:
            if is_free(rows) == want_free and len(val) < val_cap:
                val += sorted(rows, key=lambda r: h(seed, "val-line", r["line_id"]))[:VAL_PER_PAGE]
    out = [dict(r, set="train") for r in pick] + [dict(r, set="val") for r in val]
    assert not {r["sha256"] for r in pick} & {r["sha256"] for r in val}
    rare_share = lambda rows: round(sum(map(has_rare, rows)) / max(1, len(rows)), 5)
    info = {"qualifying_train": sum(len(rows) for _, rows in train_pages), "qualifying_val": sum(len(rows) for _, rows in val_pages),
            "qualifying_on_free_pages_train": len(free_lines), "train": len(pick), "val": len(val), "natural_rare_share": round(natural, 5),
            "train_from_free_pages": n_free, "train_from_other_pages": n_fill, "rare_lines_train": sum(map(has_rare, pick)),
            "rare_share_train": rare_share(pick), "rare_share_val": rare_share(val),
            "pdfs_train": len({r["sha256"] for r in pick}), "pdfs_val": len({r["sha256"] for r in val}),
            "pages_train": len({r["pid"] for r in pick}), "pages_val": len({r["pid"] for r in val}),
            "by_families": dict(collections.Counter("+".join(r["families"]) for r in pick).most_common()),
            "by_class": dict(collections.Counter(r["page_class"] for r in pick).most_common()),
            "by_year": dict(sorted(collections.Counter(r["year"] for r in pick).items()))}
    return sorted(out, key=lambda r: (r["sha256"], r["page"], r["order"])), info


def vetoed(row):
    """a drawn row is vetoed: exactly one family plus indra agree, and Tesseract's reading shows more ќ ѓ ѕ than the label has ћ ђ"""
    count = lambda text, chars: sum(c in chars for c in text or "")   
    fams = row["families"]
    return len(fams) == 2 and "indra" in fams and count(row.get("tesseract"), RARE) > count(row["label"], SERB)


# ---------------------------------------------------------------- crops
def crop_png(a):
    """a crop as PNG bytes (optimised: the stored crops were written this way)"""
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG", optimize=True)
    return b.getvalue()


def crop_lines(rows, size, render200, pdf_path=None, page=None, rotation=0, rgb=False, pdf_bytes=None):
    """the drawn rows of one page -> [(line_id, PNG bytes or None, info)]; None (info["skip"]) for a crop under TINY"""
    lines = [{"box": r["box"], "level_box": None} for r in rows]
    out = []
    for r, (c, info) in zip(rows, L.cut_page(lines, 0.0, size, render200, pdf_path, page, rotation, rgb, pdf_bytes)):
        if c is None or info.get("height", 0) < TINY[0] or info.get("width", 0) < TINY[1]:
            out.append((r["line_id"], None, {**info, "skip": "tiny"}))
        else:
            out.append((r["line_id"], crop_png(c), info))
    return out


def write_crops(tar_path, crops):
    """crops [(line_id, PNG bytes, row)] of one PDF -> an uncompressed tar of <line_id>.png in line_id order (one ranged read per
    member) and its index rows: the row with offset, bytes and png_sha256 added. The index is kept beside the tar as
    <pdf>.jsonl.gz (the layout train.line_reader.pack reads: <group>/<set>/<pdf>.tar and .jsonl.gz)."""
    import tarfile
    rows = []
    with open(tar_path, "wb") as f, tarfile.open(fileobj=f, mode="w", format=tarfile.USTAR_FORMAT) as t:
        for lid, png, row in sorted(crops, key=lambda c: c[0]):
            info = tarfile.TarInfo(lid + ".png")
            info.size, info.mtime = len(png), 0
            start = t.offset
            t.addfile(info, io.BytesIO(png))
            rows.append({**row, "line_id": lid, "offset": start + tarfile.BLOCKSIZE, "bytes": len(png),
                         "png_sha256": hashlib.sha256(png).hexdigest()})
    return rows


# ---------------------------------------------------------------- exact pairs (born-digital pages)
def parse_tsv(text):
    """Tesseract TSV -> words [text, conf, left, top, width, height, block, par, line] (word rows with text)"""
    words = []
    for line in text.split("\n")[1:]:
        f = line.split("\t")
        if len(f) == 12 and f[0] == "5" and f[11].strip():
            words.append([f[11], float(f[10]), int(f[6]), int(f[7]), int(f[8]), int(f[9]), int(f[2]), int(f[3]), int(f[4])])
    return words


def exact_line_text(box, layer, dpi=300):
    """(the exact text of a line box, None) or (None, why). layer: the page's text-layer words [[x0, y0, x1, y1, text]] in px. The
    words whose centre lies in the box are the line; it is taken only when it is whole and alone: no other layer word has its
    centre inside the widest crop of the box, no word of the line reaches past that crop, no other word on the same row reaches
    into it, and the words sit on one row."""
    x0, y0, x1, y1 = box
    mx0, my0, mx1, my1 = L.max_pad(box, dpi)
    inside, other = [], []
    for w in layer:
        cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
        (inside if x0 - 2 <= cx <= x1 + 2 and y0 - 2 <= cy <= y1 + 2 else other).append(w)
    if not inside:
        return None, "no_layer_word"
    hh = y1 - y0
    cys = [(w[1] + w[3]) / 2 for w in inside]
    if max(cys) - min(cys) > 0.5 * hh:
        return None, "two_rows"
    if any(w[0] < mx0 or w[2] > mx1 for w in inside):
        return None, "word_past_crop"
    for w in other:
        cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
        if mx0 <= cx <= mx1 and my0 <= cy <= my1:
            return None, "other_word_in_crop"
        if y0 <= cy <= y1 and min(w[2], mx1) - max(w[0], mx0) > 2:
            return None, "row_word_cut"
    return " ".join(w[4].strip() for w in sorted(inside, key=lambda w: w[0])), None


def exact_pages(pages, exclude, seed=SEED, n=EXACT_PAGES):
    """born-digital page rows ({pid, ...}) -> the n drawn for exact pairs, in hash order, truth-set pages left out"""
    return sorted((p for p in pages if p["pid"] not in exclude), key=lambda p: h(seed, "exact", p["pid"]))[:n]


def tesseract_words(png_path, timeout=180):
    """stock Tesseract (mkd, psm 3, one thread) on a PNG -> words"""
    r = subprocess.run(["tesseract", str(png_path), "stdout", "--psm", "3", "-l", "mkd", "tsv"], capture_output=True, text=True,
                       timeout=timeout, env=dict(os.environ, OMP_THREAD_LIMIT="1"))
    return parse_tsv(r.stdout)


def exact_page(doc, page, meta, work_dir, seed=SEED):
    """one born-digital page -> (crops [(line_id, PNG bytes, row)], tally). doc: an open PyMuPDF document; meta: {pid, sha256,
    year, page_class, set}; work_dir: where the 200-dpi PNG for Tesseract is written (and removed)."""
    import numpy as np
    import pymupdf
    from PIL import Image
    tally, out = collections.Counter(), []
    pg = doc[page - 1]
    if pg.rotation:
        tally["page_rotated"] += 1
        return out, tally
    pm = pg.get_pixmap(dpi=200, colorspace=pymupdf.csGRAY)
    png = os.path.join(work_dir, f"{meta['pid']}.png")
    Image.frombytes("L", (pm.width, pm.height), pm.samples).save(png)
    try:
        words = tesseract_words(png)
    finally:
        os.unlink(png)
    pm3 = pg.get_pixmap(dpi=300, colorspace=pymupdf.csGRAY)
    img = np.frombuffer(pm3.samples, dtype=np.uint8).reshape(pm3.height, pm3.width)
    sx, sy = pm3.width / pm.width, pm3.height / pm.height
    f = 300 / 72.0
    layer = [[w[0] * f, w[1] * f, w[2] * f, w[3] * f, unicodedata.normalize("NFC", w[4])] for w in pg.get_text("words") if w[4].strip()]
    tally["pages"] += 1
    for ln in L.lines_of(words):
        if L.line_verdict(ln) is not None:
            continue
        tally["lines_ok"] += 1
        b3 = [ln["box"][0] * sx, ln["box"][1] * sy, ln["box"][2] * sx, ln["box"][3] * sy]
        text, why = exact_line_text(b3, layer, 300)
        if text is None or L.alnum(text) < 2 or len(text) > MAX_LABEL or "�" in text:
            tally["out_" + str(why or "text")] += 1
            continue
        c, _ = L.cut_line(img, ln["box"], None, (sx, sy))
        if c.size == 0 or c.shape[0] < TINY[0] or c.shape[1] < TINY[1]:
            tally["no_crop"] += 1
            continue
        lid = line_id(meta["pid"], ln["box"], seed)
        out.append((lid, crop_png(c), {"line_id": lid, "pid": meta["pid"], "sha256": meta["sha256"], "page": page, "year": meta["year"],
                                       "page_class": meta["page_class"], "group": "modx", "set": meta["set"],
                                       "label": WS.sub(" ", text).strip(), "families": ["pdf_layer"], "rule": "exact",
                                       "width": int(c.shape[1]), "height": int(c.shape[0]), "source": "born_digital_300",
                                       "box": ln["box"], "tesseract": ln["text"]}))
    return out, tally


# ---------------------------------------------------------------- the set's fingerprint
def index_hash(rows):
    """one PDF's crop index (vetoed lines out) -> sha256 over 'line_id png_sha256 label' lines, in the index's order"""
    return hashlib.sha256("".join(f"{r['line_id']} {r['png_sha256']} {r['label']}\n" for r in rows).encode("utf-8")).hexdigest()


def set_hash(pdf_hashes):
    """[(pdf sha256, index_hash)] of one group and set -> sha256 over '<pdf sha256>.idx.jsonl.gz <hash>' lines in pdf order"""
    s = hashlib.sha256()
    for sha, ih in sorted(pdf_hashes):
        s.update(f"{sha}.idx.jsonl.gz {ih}\n".encode())
    return s.hexdigest()
