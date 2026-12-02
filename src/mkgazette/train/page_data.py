"""The page reader's training pages: real scanned pages with a page-long label, plus born-digital pages paired with their exact text.
No model is called here; the label texts and the reference readings are inputs.

Which pages (draw_pages)
  Real-scan pages (classes abbyy_layer, image_only_scanned, image_only_bd, layer_raster) of the dev half, in no held-out group,
  not of the years 2009 and 2019 and not of an issue used by an earlier evaluation, that hold a label of one of three kinds:
    k1  an ABBYY page that both CPU readers confirm (layer of 150+ words; bag-of-words disagreement at most 0.04 with indra and
        0.08 with Tesseract)                                            -> label source `layer`
    k3  a Claude Haiku 5.5 page read that passed a content gate (it keeps 85%+ of the words and numbers of the better other reading,
        or 95%+ of the tokens two other readers both hold)              -> label source `haiku`
    c80 at least 80% of the page's text blocks confirmed by a second engine, without k1 or k3
                                                                        -> label source `release` (the earlier pipeline's page text)
  A page is `strict` when it is k1 or c90 and over. Pages are drawn in cells of series x era x class, by water-filling (equal shares;
  a cell that holds less gives the rest to the others), inside a cell over page types the same way, at most PER_PDF pages of a PDF,
  strict before silver, each by hash. The 3,000 and 1,000 sets are prefixes of every cell of the 6,000 (the shipped model used the
  6,000). A PDF whose hash % 20 is 0 gives validation pages only (300 pages, at most 3 a PDF).

Label sources of the shipped model's 6,000 training pages (5,610 kept after the filters; see docs/training.md)
  haiku    Claude Haiku 5.5's page reading, as it was read                                              2,812 kept
  layer    the ABBYY text layer of the scanned issue (ABBYY FineReader's own OCR) with the earlier pipeline's
           near-certain corrections, every line including the running head                                1,657 kept
  release  the earlier pipeline's page text: mostly the reading of the earlier 0.8B page reader corrected by
           a vote of indra and Tesseract (999), the corrected ABBYY layer (124), a CPU-only vote (13), a Haiku or Haiku-and-0.8B reading (5)
                                                                                                          1,141 kept
  So most labels are outputs of models (Claude Haiku 5.5, the earlier Qwen3.5-0.8B fine-tune, ABBYY FineReader, indra-ocr,
  Tesseract); none was checked by a person.

Markup is made plain (plain): HTML table rows to lines and cells joined by ' | ', markdown emphasis and heading marks out.

Filters (filters), in this order; every page is tested by all and the first that fails names the drop. Thresholds were fixed by
reasoning before any score existed, on dev pages only:
  empty        no label text, or under MIN_TOKENS tokens
  truncated    the Haiku read stopped at its token limit
  repetition   a loop (an 8-gram 6+ times over a quarter of the words), a line of 3+ words 4+ times, or one token 30%+ of a page of
               50+ tokens; and the label holds EXCESS more tokens than the reference, or repeats one line RUN_N times in a row
  dropped      recall of the reference bag under RECALL (reference: tokens two of indra / Tesseract / the raw layer hold; with
               fewer than 50 such tokens, indra's bag)
  translit     the Cyrillic share of label and reference differ by over SCRIPT_FLIP
  modernised   the label repairs old spelling: 3+ reference words with ј missing while their modern form stands there (стоји ->
               стои, Београд -> Белград), and at least 20% of the reference's ј words

Born-digital pairs
  Born-digital pages (2002-2025, dev half, not held out) drawn by two earlier builders, rendered at 200 dpi with one of four presets
  (none, mild, medium: blur and noise; scan: a scan-like rendering), each paired with its PDF layer text: one third as many as the
  kept real-scan pages (1,870 for 5,610). Their images were made by those builders and are inputs here.

Images (page_image)
  The page drawn in grey at 200 dpi (PyMuPDF), turned upright by the stored rotation, shrunk with Lanczos so its long side is at
  most LONG_SIDE px, given to the model as RGB.

Examples (examples): the kept scan pages of the set and the born-digital pairs taken for it, in hash order of their ids.

Inputs   page rows {sha256, page, series, year, era, page_class, page_type, kinds, ...}; label text and stop reason per page; the
         reference readings {indra, tesseract, layer} per page
Outputs  training rows {id, text, kind (scan | born_digital), label (haiku | layer | release | born_digital)}
Seeds    every hash is salted (SALTS); the shipped model's draw used other salt strings (see docs/training.md).
Deterministic: yes, given the same inputs.
"""
import collections
import hashlib
import re

SALTS = {"train": "mk-gazette/page-data:train", "val": "mk-gazette/page-data:val", "valpick": "mk-gazette/page-data:valpick",
         "order": "mk-gazette/page-data:order", "born_digital": "mk-gazette/page-data:born-digital",
         "val_eval": "mk-gazette/page-data:val-eval"}
SCAN_CLASSES = ("abbyy_layer", "image_only_scanned", "image_only_bd", "layer_raster")
SIZES = (6000, 3000, 1000)
VAL, PER_PDF, PER_PDF_VAL = 300, 4, 3
MIN_TOKENS, RECALL, SCRIPT_FLIP, MODERN, MODERN_N, EXCESS, RUN_N = 20, 0.85, 0.25, 0.2, 3, 0.15, 4
BORN_DIGITAL_SHARE = 1 / 3
LONG_SIDE = 1540
DPI = 200
CYR = re.compile(r"[Ѐ-ӿ]")
LAT = re.compile(r"[A-Za-zÀ-ɏ]")
TAGROW, TAGCELL, TAG = re.compile(r"</tr>|<br\s*/?>", re.I), re.compile(r"</t[dh]>", re.I), re.compile(r"<[^>]{0,200}>")
MD = re.compile(r"\*\*|__|^#{1,6}\s+", re.M)


def h(*parts):
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


def scan_id(sha256, page):
    return f"s-{sha256[:16]}-{page:04d}"


# ---------------------------------------------------------------- the draw of pages
def is_validation_pdf(sha256, salt=SALTS["val"]):
    return int(h(salt, sha256)[:8], 16) % 20 == 0


def label_of(kinds):
    """a page's label kinds -> (label source, confirmation level or None, strict)"""
    lab = "layer" if "k1" in kinds else "haiku" if "k3" in kinds else "release"
    conf = next((k for k in ("c100", "c90", "c80") if k in kinds), None)
    return lab, conf, bool("k1" in kinds or conf in ("c100", "c90"))


def waterfill(cap, total):
    """{key: capacity} -> {key: quota}: sum = min(total, sum of capacities), none over its capacity, the rest as equal as can be"""
    q, left, open_ = {k: 0 for k in cap}, min(total, sum(cap.values())), sorted(k for k in cap if cap[k] > 0)
    while left > 0 and open_:
        share = left // len(open_)
        if share == 0:
            for k in open_[:left]:
                q[k] += 1
            break
        for k in open_:
            g = min(share, cap[k] - q[k])
            q[k] += g
            left -= g
        open_ = [k for k in open_ if q[k] < cap[k]]
    return q


def largest_remainder(weights, total):
    """integer shares of `total` proportional to weights, none over its weight when total <= sum(weights)"""
    s = sum(weights.values())
    if s == 0:
        return {k: 0 for k in weights}
    raw = {k: total * w / s for k, w in weights.items()}
    q = {k: min(int(v), weights[k]) for k, v in raw.items()}
    for k in sorted(weights, key=lambda k: (-(raw[k] - int(raw[k])), str(k))):
        if sum(q.values()) >= min(total, s):
            break
        if q[k] < weights[k]:
            q[k] += 1
    return q


def pick_cell(rows, quota, per_pdf, salt):
    """the rows of one cell -> the `quota` pages chosen, in nesting order (every prefix keeps the cell's mix of page types)"""
    by, seen = collections.defaultdict(list), collections.Counter()
    for r in sorted(rows, key=lambda r: h(salt, r["sha256"], r["page"])):    # the PDF cap in hash order, before the split by type
        if seen[r["sha256"]] >= per_pdf:
            continue
        seen[r["sha256"]] += 1
        by[r["page_type"]].append(r)
    q = waterfill({pt: len(v) for pt, v in by.items()}, quota)
    got = []
    for pt, v in by.items():
        v = sorted(v, key=lambda r: (not r["strict"], h(salt, r["sha256"], r["page"])))[:q[pt]]
        v = sorted(v, key=lambda r: h(salt + "-nest", r["sha256"], r["page"]))
        got += [((i + 0.5) / len(v), h(salt + "-nest", r["sha256"], r["page"]), r) for i, r in enumerate(v)]
    return [r for _, _, r in sorted(got, key=lambda x: x[:2])]


def capacity(rows, per_pdf):
    c = collections.Counter(r["sha256"] for r in rows)
    return sum(min(n, per_pdf) for n in c.values())


def candidate(row):
    """a page row that may be drawn: eligible (`ineligible` empty), a real-scan class, a label kind -> the draw row, else None"""
    if row.get("ineligible") is not None or row["page_class"] not in SCAN_CLASSES or not set(row["kinds"]) & {"k1", "c80", "k3"}:
        return None
    lab, conf, strict = label_of(row["kinds"])
    return {"sha256": row["sha256"], "page": row["page"], "series": row["series"], "year": row["year"], "number": row["number"],
            "era": row["era"], "page_class": row["page_class"], "page_type": row["page_type"], "label": lab, "confirmed": conf,
            "strict": strict, "kinds": row["kinds"]}


def draw_pages(rows, sizes=SIZES, val=VAL, salts=SALTS):
    """page rows -> (training rows with pos, in3000, in1000; validation rows; composition per cell)"""
    cells_train, cells_val = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows:
        c = candidate(r)
        if c is not None:
            (cells_val if is_validation_pdf(c["sha256"], salts["val"]) else cells_train)[(c["series"], c["era"], c["page_class"])].append(c)
    cap = {k: capacity(v, PER_PDF) for k, v in cells_train.items()}
    q6 = waterfill(cap, sizes[0])
    chosen = {k: pick_cell(cells_train[k], q6[k], PER_PDF, salts["train"]) for k in cells_train}
    q6 = {k: len(v) for k, v in chosen.items()}
    q3 = largest_remainder(q6, sizes[1])
    q1 = largest_remainder(q3, sizes[2])
    train = [{**r, "set": "train", "pos": i, "in3000": i < q3[k], "in1000": i < q1[k]} for k in sorted(chosen) for i, r in enumerate(chosen[k])]
    vq = largest_remainder({k: min(q6.get(k, 0), capacity(v, PER_PDF_VAL)) for k, v in cells_val.items()}, val)
    short = val - sum(vq.values())
    if short > 0:                                            # cells too thin for their share: the rest goes where pages remain
        room = {k: capacity(v, PER_PDF_VAL) - vq[k] for k, v in cells_val.items()}
        for k, n in waterfill(room, short).items():
            vq[k] += n
    vals = [{**r, "set": "val", "pos": i} for k in sorted(cells_val) for i, r in enumerate(pick_cell(cells_val[k], vq[k], PER_PDF_VAL, salts["valpick"]))]
    comp = {"|".join(k): {"capacity": cap[k], "n6000": q6[k], "n3000": q3[k], "n1000": q1[k], "val": vq.get(k, 0)} for k in sorted(cells_train)}
    assert not {r["sha256"] for r in train} & {r["sha256"] for r in vals}
    return train, vals, comp


# ---------------------------------------------------------------- label text and filters
def plain(text):
    """a reader's markup made plain: HTML table rows to lines and cells to ' | ', markdown emphasis and heading marks out"""
    t = TAGCELL.sub(" | ", TAGROW.sub("\n", text or ""))
    t = TAG.sub(" ", t)
    t = MD.sub("", t)
    lines = [re.sub(r"[ \t]+", " ", ln).strip().strip("|").strip() for ln in t.split("\n")]
    out, blank = [], False
    for ln in lines:
        if not ln:
            blank = bool(out)
            continue
        if blank:
            out.append("")
        out.append(ln)
        blank = False
    return "\n".join(out).strip()


def toks(text):
    """letter runs and digit runs, lower case (the unit of the filters)"""
    return re.findall(r"[^\W\d_]+|\d+", (text or "").lower())


def cyr_share(text):
    c, lat = len(CYR.findall(text or "")), len(LAT.findall(text or ""))
    return c / (c + lat) if c + lat else None


def looped(text):
    ws = text.split()
    grams = collections.Counter(tuple(ws[i:i + 8]) for i in range(max(0, len(ws) - 8)))
    if not grams:
        return False
    g, k = grams.most_common(1)[0]
    return k >= 6 and len(set(g)) > 2 and k * 8 > 0.25 * len(ws)


def repeated(text):
    lines = collections.Counter(ln.strip() for ln in text.split("\n") if len(ln.split()) >= 3)
    if lines and max(lines.values()) >= 4:
        return True
    tk = toks(text)
    return len(tk) >= 50 and collections.Counter(tk).most_common(1)[0][1] >= 0.3 * len(tk)


def run_of_lines(text):
    """the longest run of one line (3+ words) repeated in consecutive lines"""
    best = run = 0
    prev = None
    for ln in (x.strip() for x in text.split("\n")):
        if not ln:
            continue
        run = run + 1 if ln == prev and len(ln.split()) >= 3 else 1
        best = max(best, run)
        prev = ln
    return best


def lev2(a, b):
    """edit distance, capped at 3"""
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        if min(cur) > 2:
            return 3
        prev = cur
    return min(prev[-1], 3)


def reference(refs):
    """refs {reader: text} -> (Counter of tokens two readers hold (the second-highest count), how); indra's bag (else Tesseract's,
    else the layer's) when that holds under 50 tokens"""
    bags = {k: collections.Counter(toks(v)) for k, v in refs.items() if v}
    if not bags:
        return collections.Counter(), "none"
    cons = collections.Counter()
    names = sorted(bags)
    for w in set().union(*bags.values()):
        c = sorted((bags[n][w] for n in names), reverse=True)
        if len(c) >= 2 and c[1] > 0:
            cons[w] = c[1]
    if sum(cons.values()) >= 50:
        return cons, "two_of"
    for k in ("indra", "tesseract", "layer"):
        if k in bags:
            return bags[k], k
    return cons, "two_of"


def modern_forms(w):
    """the repairs a reader makes of an old-spelling word: iotation dropped (стоји -> стои), Београд -> Белград"""
    out = {w.replace("ј", ""), w.replace("ј", "и")}
    if w.startswith("београд"):
        out.add("белград" + w[7:])
    out.discard(w)
    return out


def filters(label, refs, stop=None):
    """-> (the filters the label fails, in order; its measures). label: plain text; refs: {indra, tesseract, layer: text};
    stop: the read's stop reason (max_tokens = truncated)"""
    fail, m = [], {}
    lt = toks(label)
    m["tokens"] = len(lt)
    if not label or len(lt) < MIN_TOKENS:
        fail.append("empty")
    if stop == "max_tokens":
        fail.append("truncated")
    ref, how = reference(refs)
    m["ref"], m["ref_tokens"] = how, sum(ref.values())
    if label and (looped(label) or repeated(label) or run_of_lines(label) >= RUN_N):
        # a repeat the page prints (register entries, a court's name in every notice) is not a loop: the label must also hold
        # EXCESS more tokens than the reference, or repeat one line RUN_N times in a row
        lb = collections.Counter(lt)
        m["excess"] = round(sum(max(0, c - ref.get(w, 0)) for w, c in lb.items()) / max(1, len(lt)), 4) if sum(ref.values()) >= MIN_TOKENS else None
        m["line_run"] = run_of_lines(label)
        if m["excess"] is None or m["excess"] >= EXCESS or m["line_run"] >= RUN_N:
            fail.append("repetition")
    if ref and sum(ref.values()) >= MIN_TOKENS:
        lb = collections.Counter(lt)
        held = sum(min(c, lb[w]) for w, c in ref.items())
        m["recall"] = round(held / sum(ref.values()), 4)
        if m["recall"] < RECALL:
            fail.append("dropped")
        rs, ls = cyr_share(" ".join(ref.elements())), cyr_share(label)
        if rs is not None and ls is not None:
            m["script_gap"] = round(abs(rs - ls), 3)
            if m["script_gap"] > SCRIPT_FLIP:
                fail.append("translit")
        missing = {w: c - lb[w] for w, c in ref.items() if c > lb[w] and len(w) >= 3 and not w.isdigit()}
        extra = [w for w, c in lb.items() if c > ref.get(w, 0) and len(w) >= 3 and not w.isdigit()]
        by_len = collections.defaultdict(list)
        for w in extra:
            by_len[len(w)].append(w)
        near = sum(c for w, c in missing.items() if any(lev2(w, x) <= 2 for n in range(len(w) - 2, len(w) + 3) for x in by_len.get(n, ())))
        m["near_miss"] = round(near / sum(ref.values()), 4)    # reported only: mostly the reference's own OCR errors
        jt = {w: c for w, c in ref.items() if "ј" in w and len(w) >= 3}
        mod = sum(min(c - lb[w], max(lb[x] for x in modern_forms(w))) for w, c in jt.items() if c > lb[w])
        m["modern_j"], m["j_tokens"] = mod, sum(jt.values())
        if mod >= MODERN_N and mod >= MODERN * sum(jt.values()):
            fail.append("modernised")
    return fail, m


def born_digital_quota(n_scan):
    return round(n_scan * BORN_DIGITAL_SHARE)


# ---------------------------------------------------------------- examples and images
def examples(scan, born_digital, size="6000", salt=SALTS["order"]):
    """training examples of one size: the kept scan pages (set train, no failed filter, in the nested subset) and the born-digital
    pairs taken for that size, in hash order of their ids. scan rows: {sha256, page, set, fail, text, label, in3000, in1000};
    born-digital rows: {id, text, in: [sizes]}"""
    ex = [{"id": scan_id(r["sha256"], r["page"]), "text": r["text"], "kind": "scan", "label": r["label"]} for r in scan
          if r.get("set") == "train" and not r["fail"] and (size == "6000" or r.get("in" + size))]
    ex += [{"id": "b-" + r["id"], "text": r["text"], "kind": "born_digital", "label": "born_digital"} for r in born_digital if size in r["in"]]
    return sorted(ex, key=lambda e: h(salt, e["id"]))


def take_born_digital(pairs, kept, salt=SALTS["born_digital"]):
    """born-digital pairs {id, ...} and the number of kept scan pages per size {size: n} -> the pairs, in hash order, each with
    `in`: the sizes it is taken for (a third as many as the size's kept scan pages)"""
    pairs = sorted(pairs, key=lambda r: h(salt, r["id"]))
    take = {k: min(len(pairs), born_digital_quota(v)) for k, v in kept.items()}
    out = [dict(r, **{"in": [k for k, n in take.items() if i < n]}) for i, r in enumerate(pairs)]
    return [r for r in out if r["in"]]


def validation_pages(scan, n=40, salt=SALTS["val_eval"]):
    """the validation pages the token loss is measured on before and after training"""
    val = [{"id": scan_id(r["sha256"], r["page"]), "text": r["text"]} for r in scan if r.get("set") == "val" and not r["fail"]]
    return sorted(val, key=lambda v: h(salt, v["id"]))[:n]


def shrink(im, long_side=LONG_SIDE):
    from PIL import Image
    m = max(im.size)
    if m > long_side:
        s = long_side / m
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    return im


def page_image(pdf_path, page, rotation=0, long_side=LONG_SIDE):
    """the page as the model sees it: grey at 200 dpi, turned upright by `rotation` (degrees clockwise), the long side shrunk to
    long_side -> a Pillow grey image (the trainer converts it to RGB)"""
    from ..render import draw_grey
    im = draw_grey(pdf_path, page, DPI)
    if rotation:
        im = im.rotate(-rotation, expand=True)
    return shrink(im, long_side)
