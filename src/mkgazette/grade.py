"""Grading: the chosen text of one pixel page, token by token, from every reading of it, with a grade, the readers that support each
token and a box on the page image.

What it does
  A pixel page (a scan, or a born-digital page whose text is only an image) has several readings: OCR engines, our line reader, page
  readers. grade_page() takes one reading as the PIVOT, aligns every other reading to it token by token, chooses each token's text
  (the pivot's, or an alternative enough independent readers agree on) and grades it by how many independent readers give it.
  Born-digital pages with a text layer are not graded here: their text is the PDF's own (grade `exact`).

Inputs (grade_page)
  readings     {reader: text} or {reader: [text, ...]}: every reading of the page that exists, by the public reader names below
               (absent or empty = none). A reader with several reads of the page lists them oldest first; each is aligned and
               counted under the reader's family, and the latest is the one that can be the pivot.
  line         the line reader's record of the page (line_reader.read_page): `lines` with `text`, `conf`, `start_frame`,
               `width`, `width_48`, `rect_300`, `box_200`, `level_box_200`, `box_300`; `render_size`, `skew`. Or None.
  tess_words   stock Tesseract's words on the 200-dpi render: [text, conf, left, top, width, height, block, par, line]. Or None.
  era          old_1945_1989 | old_1990_2001 | modern_2002on (or the page table's stratum: modern_image is modern_2002on)
  page_class   the page's class (abbyy_layer, image_only_scanned, image_only_bd, layer_raster, ...): picks the pivot order
  image_sha256 the render's SHA-256, passed through

Readers, kinds and families (readers of one family count once; kinds are the benchmark's)
  pdf_layer                              classical  abbyy        the scanned PDF's OCR text layer
  tesseract, tesseract_300, tess_ft      classical  tesseract
  indra                                  classical  indra
  haiku                                  claude     haiku
  page_reader_08b                        open       qwen08
  page_reader                            open       page_reader
  line_reader                            line       line_reader

Output: one dict per page (schema `graded-page/1`)
  readers, page_readers (haiku, page_reader), era, page_class, image_sha256
  pivot, pivot_family        the reader the chosen tokens come from, and its family (None on an unread page)
  text, spans                the pivot's reading (markup removed, NFC) and its tokens' [start, end]
  tokens[]                   per pivot token, in order:
      text        the chosen text ("" for the later tokens of a voted span: the vote's text stands on its first token)
      reader      the reader it comes from;  index  the pivot token's index;  basis  pivot | vote
      grade       see GRADES;  families  the families that give it;  kinds  their kinds
      box         [x0, y0, x1, y1] on the 200-dpi render, or None;  box_source  see BOXES;  conf  the line reader's lowest
                  character confidence over it (per mille) when the box came from the line reader
      hyphen      head | mark | tail for the printed pieces of a word broken at a line end, joined when the pivot holds the word
                  whole and a reading holds it broken, else None
  grade_counts, box_counts, agreed_share
  cases[]                    spans worth a look: {tokens [i1, i2], pivot_text, alternatives [{reader, text}], support,
                             families_against, why [vote_over_pivot | digits_differ | pivot_reads_differ], chosen pivot | vote}
  chosen_text                the chosen tokens joined by spaces (chosen_lines() gives it with the page's line breaks)

The rules
  TOKENS AND KEYS. Readings are cut and compared as compare.py says; words broken at a line end are one comparison token.
  PIVOT. The first reader of the frozen pivot order (grade_rules.json, per era and page class) that has a reading with a token.
  ALIGNMENT. Every other reading is aligned to the pivot on comparison tokens (longest common subsequence; the runs between equal
    runs are one replace block). An equal run supports its pivot tokens, except a run of one or two between two blocks larger than
    MAX_ALT on either side (a common word met by chance where the reader holds other text). A replace block of at most MAX_ALT
    comparison tokens on both sides is that reading's alternative for the pivot span; anything larger is coverage, not disagreement.
  CHOICE. The pivot's token, unless no family but the pivot's supports any token of a span and one alternative for the span is given
    by families that meet the era's AGREE rule: then that alternative (basis `vote`), taken whole from one reading, never a mix of
    characters. Among the readings giving it, one that keeps the printed lines first (a word broken at a line end stays broken).
  GRADES (scheme `grades/1`; the list is open, a later scheme may add values):
    exact     born-digital pages only: the PDF's own text (never given here)
    agreed    the families giving the token (the pivot's and those whose aligned token is equal) meet AGREE[era]; a voted token is
              agreed. An agreed token becomes disputed when INSERT_FAMILIES families hold a token beside it that the pivot lacks.
    settled   reserved for a later settling step: never given
    disputed  more than one kind gives it, but not enough for agreed
    single    one kind only gives it
    unread    a page with no reading at all: no tokens, grade_counts {"unread": 1}
  BOXES. A chosen token's box on the 200-dpi render, from the first source that gives one (BOXES, in order):
    line         the pivot is the line reader, or the pivot's comparison token aligns one to one with a line-reader one: x from
                 the frames where its first character and the character after it start, y the line's box
    line_part    the pivot holds a word whole that the line reader holds broken over two lines: the part on the first line
    line_char    the token stands in a replace block against the line reader (another tokenisation: `С О Д Р Ж И Н А` against
                 `СОДРЖИНА`, `1.000` against `1 . 000`): the block's characters are aligned and the token takes the line reader's
                 characters it stands against, on the line holding most of them, when at least half its characters are equal there
    line_key     a token left unpaired takes the one unpaired line-reader token of the same key, when there is exactly one each side
    line_ctx     another reading order: the token's neighbours locate it in the line reader's tokens, when the pattern occurs once
                 in each reading
    line_find    a run of tokens still without a box is searched for among the line-reader tokens not used yet (FIND_MIN
                 characters or more at a partial ratio of FIND_SCORE; a shorter run only where it occurs exactly once)
    tess_align   the stock Tesseract word it aligns with, token for token
    tess_char, tess_ctx, tess_find   as line_char, line_ctx and line_find, against the Tesseract words
    none         no reading with geometry holds it
  Every box from aligned characters, context or search must HOLD its token: the other reading's characters inside it, spaces out
  and folded, equal the token's (one or two characters) or are at least HOLD_SIM alike.

Deterministic: pure functions of the page's inputs and the frozen tables (rapidfuzz alignment). Nothing here depends on the issue
or on other pages.
"""
import collections
import json
import math
import re
import unicodedata
from pathlib import Path

from rapidfuzz import fuzz
from rapidfuzz.distance import Indel, Levenshtein

from .compare import DIGIT, HOMO, PUNCT, TOKEN, comparison_tokens, tess_tokens, token_key, tokens, words_only

SCHEMA = "graded-page/1"
VERSION = "grade@2"            # 2: words broken at a line end compared whole; boxes from aligned characters
GRADE_SCHEME = "grades/1"
GRADES = ("exact", "agreed", "settled", "disputed", "single", "unread")
BOXES = ("line", "line_part", "line_char", "line_key", "line_ctx", "line_find", "tess_align", "tess_char", "tess_ctx", "tess_find",
         "none")
MAX_ALT = 4              # a replace block up to this many comparison tokens on both sides is an alternative
CHANCE_RUN = 2           # an equal run this short between two large blocks is not support
INSERT_FAMILIES = 2      # an agreed token is disputed when this many families hold a token beside it that the pivot lacks
HOLD_SIM = 0.7           # a box from aligned characters is kept only when what it holds reads like the token
FIND_MIN = 8             # a run of unboxed tokens this long (characters) is searched for anywhere in the other reading
FIND_SCORE = 85          # ... and taken where the best-matching stretch scores at least this (partial ratio)
CHAR_ALIGN_MAX = 4e8     # characters x characters of one block: above it the block is not aligned by character (memory)

READERS = {
    "pdf_layer": ("classical", "abbyy"), "tesseract": ("classical", "tesseract"), "tesseract_300": ("classical", "tesseract"),
    "tess_ft": ("classical", "tesseract"), "indra": ("classical", "indra"), "haiku": ("claude", "haiku"),
    "page_reader_08b": ("open", "qwen08"), "page_reader": ("open", "page_reader"), "line_reader": ("line", "line_reader"),
}
FAMILY_KIND = {fam: kind for kind, fam in READERS.values()}
PAGE_READERS = ("haiku", "page_reader")          # readers of whole pages: a page read by one of them counts as read
ERAS = ("old_1945_1989", "old_1990_2001", "modern_2002on")
STRATUM_ERA = {"modern_image": "modern_2002on"}

RULES = json.loads((Path(__file__).resolve().parent / "grade_rules.json").read_text(encoding="utf-8"))
PIVOT = RULES["pivot"]
AGREE = RULES["agree"]
TIE_ORDER = {r: k for k, r in enumerate(RULES["tie_order"])}


def era_of(era):
    """an era name or the page table's stratum -> the era"""
    return STRATUM_ERA.get(era, era)


def pivot_order(era, page_class):
    return PIVOT.get(f"{era}/{page_class}") or PIVOT[era]


def agrees(families, era):
    """the families that give one token -> whether they meet AGREE[era]"""
    fams = {f for f in families if f in FAMILY_KIND}
    kinds = {FAMILY_KIND[f] for f in fams}
    return any(len(kinds) >= alt.get("kinds", 0) and len(fams) >= alt.get("families", 0) for alt in AGREE[era_of(era)])


def grade_of(families, era):
    fams = {f for f in families if f in FAMILY_KIND}
    if agrees(fams, era):
        return "agreed"
    return "single" if len({FAMILY_KIND[f] for f in fams}) <= 1 else "disputed"


def family(rid):
    return READERS[rid[0]][1]


def tie_key(rid):
    """a reading id (reader, n-th read) -> its place in the fixed tie order"""
    return TIE_ORDER[rid[0]], rid[1]


# ---------------------------------------------------------------------------------------------------- the line reader's record
def line_tokens(line):
    """the line reader's record -> (page text, [(start, end)] token spans in it, [(line index, a, b)] where each token lies in its
    line; the line index is negative when NFC changed the line's length, so its frames no longer fit and it gives no box)"""
    parts, spans, where, pos = [], [], [], 0
    for li, ln in enumerate((line or {}).get("lines") or []):
        t = ln.get("text")
        if not t or not t.strip():
            continue
        t = unicodedata.normalize("NFC", t)
        if len(t) != len(ln["text"]):
            li = -1 - li
        if parts:
            parts.append("\n")
            pos += 1
        for m in TOKEN.finditer(t):
            spans.append((pos + m.start(), pos + m.end()))
            where.append((li, m.start(), m.end()))
        parts.append(t)
        pos += len(t)
    return "".join(parts), spans, where


def _rot_point(x, y, w, h, deg):
    a = math.radians(deg)
    cx, cy = w / 2.0, h / 2.0
    dx, dy = x - cx, y - cy
    return cx + dx * math.cos(a) + dy * math.sin(a), cy - dx * math.sin(a) + dy * math.cos(a)


def char_box(ln, a, b, size=None, skew=0.0):
    """a line of the line reader's record and a character range [a, b) of its text -> [x0, y0, x1, y1] on the 200-dpi render, or
    None. x from the frames where characters a and b start (start_frame * 8 * width / width_48 in the crop, the crop's rect at
    300 dpi, turned back when the line was cut from the levelled page); y is the line's box."""
    fx, w, w48, rect = ln.get("start_frame"), ln.get("width"), ln.get("width_48"), ln.get("rect_300")
    box = ln.get("box_200")
    if not fx or not w or not w48 or not rect or not box or a >= len(fx):
        return None
    lv = ln.get("level_box_200")
    ref = lv or box                                          # the box the crop was cut around
    b300 = ln.get("box_300") or []
    sx = (b300[2] - b300[0]) / max(1e-6, ref[2] - ref[0]) if len(b300) == 4 and ref[2] > ref[0] else 1.5
    step = 8.0 * w / w48

    def x_at(k):
        return rect[0] + fx[k] * step

    xa = x_at(a)
    xb = x_at(b) if b < len(fx) else rect[2]
    x0, x1 = xa / sx, max(xa + step, xb) / sx
    if lv and skew and size:
        ym = (lv[1] + lv[3]) / 2.0
        p0, p1 = _rot_point(x0, ym, size[0], size[1], -skew), _rot_point(x1, ym, size[0], size[1], -skew)
        x0, x1 = min(p0[0], p1[0]), max(p0[0], p1[0])
    x0, x1 = max(box[0], int(math.floor(x0)) - 1), min(box[2], int(math.ceil(x1)) + 1)
    if x1 <= x0:
        return None
    return [x0, int(box[1]), x1, int(box[3])]


# ---------------------------------------------------------------------------------------------------- alignment
def opcodes(a, b):
    """LCS alignment of two key lists -> [(tag, i1, i2, j1, j2)], tag equal | replace (every run between equal runs)"""
    if a == b:
        return [("equal", 0, len(a), 0, len(b))] if a else []
    ids = {}
    ia = [ids.setdefault(x, len(ids)) for x in a]
    ib = [ids.setdefault(x, len(ids)) for x in b]
    out = []
    for op in Indel.opcodes(ia, ib):
        if op.tag == "equal":
            out.append(["equal", op.src_start, op.src_end, op.dest_start, op.dest_end])
        elif out and out[-1][0] == "replace":
            out[-1][2], out[-1][4] = op.src_end, op.dest_end
        else:
            out.append(["replace", op.src_start, op.src_end, op.dest_start, op.dest_end])
    return [tuple(o) for o in out]


def align(pk, ok):
    """pivot keys, other keys -> (support[i], alternatives {(i1, i2): (j1, j2)}, pairs {i: j} and {("ins", i): (j1, j2)} where the
    other reading holds tokens the pivot lacks before pivot token i)"""
    ops = opcodes(pk, ok)
    sup = [False] * len(pk)
    alt, pairs = {}, {}

    def big(o):
        return o is not None and o[0] == "replace" and max(o[2] - o[1], o[4] - o[3]) > MAX_ALT
    for n, (tag, i1, i2, j1, j2) in enumerate(ops):
        if tag == "equal":
            for d in range(i2 - i1):
                pairs[i1 + d] = j1 + d
            if i2 - i1 <= CHANCE_RUN and big(ops[n - 1] if n else None) and big(ops[n + 1] if n + 1 < len(ops) else None):
                continue
            for i in range(i1, i2):
                sup[i] = True
        else:
            if i2 - i1 <= MAX_ALT and j2 - j1 <= MAX_ALT:
                alt[(i1, i2)] = (j1, j2)
            if i2 == i1 and 0 < j2 - j1 <= MAX_ALT:
                pairs.setdefault(("ins", i1), (j1, j2))
            if i2 - i1 == j2 - j1:
                for d in range(i2 - i1):
                    pairs[i1 + d] = j1 + d
    return sup, alt, pairs


def align_tokens(pg, og, pck, ock, n, m):
    """align() on comparison tokens, its results in tokens. pg/og: the comparison-token groups of the pivot and the other reading,
    pck/ock their keys, n/m their token counts -> (support[i], alternatives {(i1, i2): (j1, j2, cj1, cj2)}, pairs, parts {i: [j, ...]}
    where one pivot token stands against a word the other reading holds broken over lines)"""
    csup, calt, cpairs = align(pck, ock)
    pf = [g[0] for g in pg] + [n]
    of = [g[0] for g in og] + [m]
    sup = [False] * n
    for ci, s in enumerate(csup):
        if s:
            for i in pg[ci]:
                sup[i] = True
    alt = {(pf[ci1], pf[ci2]): (of[cj1], of[cj2], cj1, cj2) for (ci1, ci2), (cj1, cj2) in calt.items()}
    pairs, parts = {}, {}
    for ci, cj in cpairs.items():
        if isinstance(ci, tuple):
            pairs[("ins", pf[ci[1]])] = (of[cj[0]], of[cj[1]])
            continue
        a, b = pg[ci], og[cj]
        if len(a) == len(b):
            for x, y in zip(a, b):
                pairs[x] = y
        elif len(a) == 1:
            pairs[a[0]] = b[0]
            parts[a[0]] = list(b)
        else:
            pairs[a[0]] = b[0]
    return sup, alt, pairs, parts


# ---------------------------------------------------------------------------------------------------- boxes from characters
def _cfold(s):
    t = s.lower()
    if len(t) != len(s):
        t = s
    return t.translate(HOMO).translate(PUNCT)


def _joined(texts):
    """token texts -> (one string with a space between tokens, per character (token, offset) or None for a separator)"""
    out, idx = [], []
    for k, t in enumerate(texts):
        if k:
            out.append(" ")
            idx.append(None)
        out.append(t)
        idx += [(k, o) for o in range(len(t))]
    return "".join(out), idx


def _stand_against(a, b, aidx, bidx, a0=0, b0=0):
    """Levenshtein alignment of folded strings a, b -> {a token: [(b token, offset in it, equal)]}: characters standing against each
    other in equal runs and in substitution runs of equal length; a0/b0 offset the indexes"""
    out = collections.defaultdict(list)
    for op in Levenshtein.opcodes(a, b):
        if op.tag == "equal" or (op.tag == "replace" and op.src_end - op.src_start == op.dest_end - op.dest_start):
            for d in range(op.src_end - op.src_start):
                x, y = aidx[a0 + op.src_start + d], bidx[b0 + op.dest_start + d]
                if x and y:
                    out[x[0]].append((y[0], y[1], a[op.src_start + d] == b[op.dest_start + d]))
    return out


def char_map(pt, ot):
    """two lists of token texts -> {p token: [(o token, offset, equal)]} (look-alike letters, case and punctuation shapes folded)"""
    ps, pidx = _joined(pt)
    os_, oidx = _joined(ot)
    if not ps or not os_ or len(ps) * len(os_) > CHAR_ALIGN_MAX:
        return {}
    return _stand_against(_cfold(ps), _cfold(os_), pidx, oidx)


def find_run(rt, ot):
    """a run of token texts, the other reading's token texts -> char_map's result for the run against the stretch of the other
    reading that matches it best: a run of FIND_MIN characters or more at a partial ratio of FIND_SCORE; a shorter run only where
    its text occurs exactly once, between token ends"""
    rs, ridx = _joined(rt)
    os_, oidx = _joined(ot)
    if not rs.strip() or not os_:
        return {}
    a, b = _cfold(rs), _cfold(os_)
    if len(rs) >= FIND_MIN:
        al = fuzz.partial_ratio_alignment(a, b, score_cutoff=FIND_SCORE)
        if al is None:
            return {}
        s0, s1, d0, d1 = al.src_start, al.src_end, al.dest_start, al.dest_end
    else:
        hits = [m.start() for m in re.finditer(r"(?:(?<= )|^)" + re.escape(a) + r"(?= |$)", b)]
        if len(hits) != 1:
            return {}
        s0, s1, d0, d1 = 0, len(a), hits[0], hits[0] + len(a)
    return _stand_against(a[s0:s1], b[d0:d1], ridx, oidx, s0, d0)


def holds(tok, seen):
    """the token and the other reading's characters inside its box (spaces out, folded): equal for a token of one or two
    characters, else at least HOLD_SIM alike. Without it a large block of another reading order lends a token scattered characters
    of a different word."""
    a, b = _cfold(tok).replace(" ", ""), _cfold(seen).replace(" ", "")
    if len(a) <= 2:
        return a == b
    return Indel.normalized_similarity(a, b) >= HOLD_SIM


def _enough(tok, eq):
    """at least half the token's characters (and at least one) are equal characters of the other reading"""
    return eq >= max(1, math.ceil(0.5 * len(tok)))


def _blocks(ops):
    """opcodes -> the replace blocks with tokens on both sides"""
    return [(i1, i2, j1, j2) for tag, i1, i2, j1, j2 in ops if tag == "replace" and i2 > i1 and j2 > j1]


def _runs(boxes):
    """maximal runs [i1, i2) of tokens without a box"""
    out, i, n = [], 0, len(boxes)
    while i < n:
        if boxes[i] is None:
            j = i
            while j < n and boxes[j] is None:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


CONTEXTS = ((-2, -1, 0), (-1, 0, 1), (0, 1, 2), (-1, 0), (0, 1), (-1, 1), (-2, -1), (1, 2))


def page_boxes(pivot, pc, psp, pk, ltok, line, line_pair, tess_words):
    """every chosen token's box, by the cascade of BOXES -> (boxes, box sources, line-reader confidence)"""
    n = len(pk)
    boxes, bsrc, conf = [None] * n, [None] * n, [None] * n
    lines = (line or {}).get("lines") or []
    size, skew = (line or {}).get("render_size"), (line or {}).get("skew") or 0.0
    ptx = [pc[a:b] for a, b in psp]

    def line_box(i, li, a, b, how):
        bx = char_box(lines[li], a, b, size, skew) if li >= 0 else None
        if bx:
            boxes[i], bsrc[i] = bx, how
            cf = lines[li].get("conf") or []
            if b <= len(cf):
                conf[i] = min(cf[a:b]) if b > a else None
        return bool(bx)

    def from_line(i, got, js, how, used):
        """a pivot token's characters against line-reader tokens js[dj] -> its box from the line holding most equal characters"""
        by_line = collections.defaultdict(list)
        for dj, off, eq in got:
            li, a, _ = ltok[3][js[dj]]
            by_line[li].append((a + off, eq, js[dj]))
        li, cs = max(by_line.items(), key=lambda kv: (sum(e for _, e, _ in kv[1]), len(kv[1])))
        if li >= 0 and _enough(ptx[i], sum(e for _, e, _ in cs)):
            a, b = min(x for x, _, _ in cs), max(x for x, _, _ in cs) + 1
            if holds(ptx[i], lines[li]["text"][a:b]) and line_box(i, li, a, b, how):
                used.update(j for _, e, j in cs if e)

    def from_tess(i, got, js, how, used):
        eq = collections.Counter(js[dj] for dj, _, e in got if e and tt[js[dj]][1])
        if not eq or not _enough(ptx[i], sum(eq.values())):
            return
        best = eq.most_common(1)[0][0]
        b0 = tt[best][1]
        bx, ws = list(b0), [best]
        for j in eq:
            b = tt[j][1]
            if j != best and min(b[3], b0[3]) - max(b[1], b0[1]) > 0.5 * min(b[3] - b[1], b0[3] - b0[1]):
                bx = [min(bx[0], b[0]), min(bx[1], b[1]), max(bx[2], b[2]), max(bx[3], b[3])]
                ws.append(j)
        if not holds(ptx[i], "".join(tt[j][0] for j in sorted(ws, key=lambda j: tt[j][1][0]))):
            return
        boxes[i], bsrc[i] = bx, how
        used.update(ws)

    def by_blocks(otx, okeys, put, how, used):
        for i1, i2, j1, j2 in _blocks(opcodes(pk, okeys)):
            if all(boxes[i] is not None for i in range(i1, i2)):
                continue
            js = list(range(j1, j2))
            for di, got in char_map(ptx[i1:i2], otx[j1:j2]).items():
                if boxes[i1 + di] is None:
                    put(i1 + di, got, js, how, used)

    def by_find(otx, put, how, used):
        for i1, i2 in _runs(boxes):
            js = [j for j in range(len(otx)) if j not in used]
            for di, got in find_run(ptx[i1:i2], [otx[j] for j in js]).items():
                if boxes[i1 + di] is None:
                    put(i1 + di, got, js, how, used)

    def by_context(okeys, otx, take, used):
        """a token still without a box, in another reading order: its place in the other reading is where its neighbours stand,
        when that pattern occurs once in each reading (the token with one or two neighbours, else its two neighbours around a token
        of any spelling). The other reading's token must hold it."""
        m = len(okeys)
        for offs in CONTEXTS:
            def at(seq, i, n_):
                if all(0 <= i + o < n_ for o in offs):
                    return tuple(seq[i + o] for o in offs)
                return None
            todo = [i for i in range(n) if boxes[i] is None]
            if not todo:
                return
            pc_ = collections.Counter(at(pk, i, n) for i in range(n))
            oc_ = collections.defaultdict(list)
            for j in range(m):
                k_ = at(okeys, j, m)
                if k_ is not None:
                    oc_[k_].append(j)
            for i in todo:
                k_ = at(pk, i, n)
                if k_ is None or pc_[k_] != 1 or len(oc_.get(k_, ())) != 1:
                    continue
                j = oc_[k_][0]
                if j in used or not holds(ptx[i], otx[j]):
                    continue
                if take(i, j):
                    used.add(j)

    if ltok:
        where = ltok[3]
        lparts = {}
        if pivot == "line_reader":
            pos = {i: i for i in range(n)}
        else:
            pos = {i: j for i, j in (line_pair[0] if line_pair else {}).items() if not isinstance(i, tuple)}
            lparts = line_pair[2] if line_pair else {}
        for i, j in pos.items():
            li, a, b = where[j]
            line_box(i, li, a, b, "line_part" if i in lparts else "line")
        lused = set(pos.values())
        if pivot != "line_reader" and None in boxes:
            lt = [ltok[0][a:b] for a, b in ltok[1]]
            by_blocks(lt, ltok[2], from_line, "line_char", lused)
            if None in boxes:
                by = collections.defaultdict(list)
                for j, k in enumerate(ltok[2]):
                    if j not in lused:
                        by[k].append(j)
                need = collections.Counter(pk[i] for i in range(n) if boxes[i] is None)
                for i in range(n):
                    if boxes[i] is None and need[pk[i]] == 1 and len(by.get(pk[i], ())) == 1:
                        li, a, b = where[by[pk[i]][0]]
                        if line_box(i, li, a, b, "line_key"):
                            lused.add(by[pk[i]][0])
            if None in boxes:
                by_context(ltok[2], lt, lambda i, j: line_box(i, *where[j], "line_ctx"), lused)
            if None in boxes:
                by_find(lt, from_line, "line_find", lused)
    tt = tess_tokens(tess_words)
    if tt and None in boxes:
        tused = set()
        for tag, i1, i2, j1, j2 in opcodes(pk, [token_key(t) for t, _ in tt]):
            if tag == "equal" or i2 - i1 == j2 - j1:
                for d in range(i2 - i1):
                    if boxes[i1 + d] is None and tt[j1 + d][1]:
                        boxes[i1 + d], bsrc[i1 + d] = tt[j1 + d][1], "tess_align"
                    tused.add(j1 + d)
        ttx = [t for t, _ in tt]
        if None in boxes:
            by_blocks(ttx, [token_key(t) for t in ttx], from_tess, "tess_char", tused)
        if None in boxes:
            def tess_take(i, j):
                if tt[j][1]:
                    boxes[i], bsrc[i] = tt[j][1], "tess_ctx"
                return bool(tt[j][1])
            by_context([token_key(t) for t in ttx], ttx, tess_take, tused)
        if None in boxes:
            by_find(ttx, from_tess, "tess_find", tused)
    return boxes, bsrc, conf


# ---------------------------------------------------------------------------------------------------- one page
def reading_tokens(readings, line=None):
    """-> {(reader, n): (text, spans, keys, where)} for every non-empty reading; n counts a reader's reads, oldest first; `where`
    only for the line reader"""
    out = {}
    for r, texts in (readings or {}).items():
        if r not in READERS:
            raise ValueError(f"unknown reader {r!r}")
        if r == "line_reader":
            continue                                     # the line reader's reading is its record, `line`
        for t in [x for x in ([texts] if isinstance(texts, str) else texts or []) if x and x.strip()]:
            c, sp = tokens(t)
            if sp:
                out[(r, sum(1 for x in out if x[0] == r))] = (c, sp, [token_key(c[a:b]) for a, b in sp], None)
    if line and line.get("lines"):
        c, sp, wh = line_tokens(line)
        if sp:
            out[("line_reader", 0)] = (c, sp, [token_key(c[a:b]) for a, b in sp], wh)
    return out


def vote_pieces(text, pc, psp, i1, i2):
    """the winning alternative's text over the pivot tokens [i1, i2) it replaces -> {token: its piece}: token for token when the
    alternative has as many tokens as the span; else, when the span runs over a line break of the pivot and the text holds one, the
    text before its first line break on the span's first token and the rest on the first token after the break; else {} (the whole
    text then stands on the first token). Tokens not named get ""."""
    c, sp = tokens(text)
    n = i2 - i1
    if len(sp) == n and n > 1:
        return {i1 + k: c[a:b] for k, (a, b) in enumerate(sp)}
    brk = next((i for i in range(i1 + 1, i2) if "\n" in pc[psp[i - 1][1]:psp[i][0]]), None)
    if brk is not None and "\n" in text:
        head, tail = text.split("\n", 1)
        if head.strip() and tail.strip():
            out = {i: "" for i in range(i1, i2)}
            out[i1], out[brk] = head.rstrip(), tail.strip()
            return out
    return {}


def unread_page(out):
    out.update(pivot=None, pivot_family=None, text="", spans=[], tokens=[], grade_counts={"unread": 1}, box_counts={},
               agreed_share=None, cases=[], chosen_text="")
    return out


def grade_page(readings, line=None, tess_words=None, era="old_1945_1989", page_class=None, image_sha256=None):
    """one pixel page's readings -> its graded tokens (see the module text)"""
    era = era_of(era)
    tok = reading_tokens(readings, line)
    have = sorted({r for r, _ in tok})
    out = {"schema": SCHEMA, "version": VERSION, "grade_scheme": GRADE_SCHEME, "readers": have, "image_sha256": image_sha256,
           "era": era, "page_class": page_class, "page_readers": [r for r in have if r in PAGE_READERS]}
    preader = next((r for r in pivot_order(era, page_class) if r in have), None)
    if preader is None:
        return unread_page(out)
    pivot = max(rid for rid in tok if rid[0] == preader)            # a reader's latest read
    pc, psp, pk, _ = tok[pivot]
    pfam = READERS[preader][1]
    n = len(pk)
    ctok = {rid: comparison_tokens(*v[:3]) for rid, v in tok.items()}
    pck, pg, hyph = ctok[pivot]
    support = [set() for _ in range(n)]
    alts = collections.defaultdict(dict)        # (i1, i2) -> {reading: (its text there, its comparison keys there)}
    line_pair = None
    inserted = collections.defaultdict(set)     # pivot position -> families holding a token there that the pivot lacks
    for rid, (oc, osp, okeys, _) in tok.items():
        if rid == pivot:
            continue
        ock, og, _ = ctok[rid]
        sup, alt, pairs, parts = align_tokens(pg, og, pck, ock, n, len(okeys))
        fam = family(rid)
        for i, s in enumerate(sup):
            if s:
                support[i].add(fam)
        for (i1, i2), (j1, j2, cj1, cj2) in alt.items():
            alts[(i1, i2)][rid] = (oc[osp[j1][0]:osp[j2 - 1][1]] if j2 > j1 else "", " ".join(ock[cj1:cj2]))
        for i in parts:
            if sup[i]:
                hyph.setdefault(i, "joined")    # the pivot holds whole a word this reading holds broken at a line end
        if rid[0] == "line_reader":
            line_pair = (pairs, sup, parts)
        if fam != pfam:
            for k in pairs:
                if isinstance(k, tuple):
                    inserted[k[1]].add(fam)
    chosen = [{"basis": "pivot"} for _ in psp]
    cases, vote_text, vote_first = [], {}, set()
    for (i1, i2), by_k in sorted(alts.items()):
        by = {rid: v[0] for rid, v in by_k.items()}
        supp = (set().union(*[support[i] for i in range(i1, i2)]) - {pfam}) if i2 > i1 else set()
        votes = collections.defaultdict(set)
        for rid, (_, vk) in by_k.items():
            if family(rid) != pfam:
                votes[vk].add(family(rid))
        best = max(votes.items(), key=lambda kv: (agrees(kv[1], era), len(kv[1]), kv[0]), default=(None, set()))
        why = []
        span_txt = pc[psp[i1][0]:psp[i2 - 1][1]] if i2 > i1 else ""
        sw = words_only(span_txt)
        if any(rid[0] == preader and words_only(a) != sw for rid, a in by.items()):
            why.append("pivot_reads_differ")
        vote = i2 > i1 and not supp and best[0] is not None and agrees(best[1], era)
        src = None
        if vote:
            src = min((rid for rid in by if family(rid) in best[1] and by_k[rid][1] == best[0]),
                      key=lambda rid: ("\n" not in by[rid], tie_key(rid)))
            for i in range(i1, i2):
                chosen[i] = {"basis": "vote", "reader": src[0], "text": by[src], "families": sorted(best[1])}
            vote_first.add(i1)
            vote_text.update(vote_pieces(by[src], pc, psp, i1, i2))
            if len(best[1]) == 2 and words_only(by[src]) != sw:
                why.append("vote_over_pivot")
        digits = re.sub(r"\D", "", span_txt)
        other_digits = {family(rid) for rid, a in by.items() if family(rid) != pfam and DIGIT.search(a)
                        and re.sub(r"\D", "", a) != digits}
        if digits and ((vote and re.sub(r"\D", "", by[src]) != digits) or len(other_digits) >= 2):
            why.append("digits_differ")
        if why:
            cases.append({"tokens": [i1, i2], "pivot_text": span_txt,
                          "alternatives": [{"reader": rid[0], "text": by[rid]} for rid in sorted(by, key=tie_key)],
                          "support": sorted(supp), "families_against": sorted({family(rid) for rid in by} - {pfam}), "why": why,
                          "chosen": "vote" if vote else "pivot"})
    boxes, bsrc, conf = page_boxes(preader, pc, psp, pk, tok.get(("line_reader", 0)), line, line_pair, tess_words)
    grades, bc, toks = collections.Counter(), collections.Counter(), []
    for i, c in enumerate(chosen):
        if c["basis"] == "vote":
            fams, gr, src = c["families"], "agreed", c["reader"]
            if i in vote_text:
                t = vote_text[i]
            else:
                t = c["text"] if i in vote_first or not toks or toks[-1]["basis"] != "vote" else ""
        else:
            fams = sorted(support[i] | {pfam})
            gr = grade_of(fams, era)
            if gr == "agreed" and len(inserted.get(i, ())) + len(inserted.get(i + 1, ())) >= INSERT_FAMILIES:
                gr = "disputed"                 # other readers hold a token beside it (a full stop, a comma) that the pivot lacks
            t, src = pc[psp[i][0]:psp[i][1]], preader
        grades[gr] += 1
        bc[bsrc[i] or "none"] += 1
        toks.append({"text": t, "reader": src, "index": i, "basis": c["basis"], "grade": gr, "families": fams,
                     "kinds": sorted({FAMILY_KIND[f] for f in fams}), "box": boxes[i], "box_source": bsrc[i], "conf": conf[i],
                     "hyphen": hyph.get(i)})
    out.update(pivot=preader, pivot_family=pfam, text=pc, spans=[list(s) for s in psp], tokens=toks, grade_counts=dict(grades),
               box_counts=dict(bc), agreed_share=round(grades["agreed"] / n, 5) if n else None, cases=cases,
               chosen_text=" ".join(t["text"] for t in toks if t["text"]))
    return out


def chosen_lines(page):
    """a graded page -> (its chosen text with the pivot's line breaks, [(start, end) of each token in it, or None for an empty
    voted token])"""
    toks, sp, txt = page["tokens"], page["spans"], page["text"]
    out, pos, where = [], 0, []
    for i, t in enumerate(toks):
        if i and not t["text"] and t["basis"] == "vote":
            where.append(None)                   # a voted span's later tokens: the vote's text on its first token holds their gaps
            continue
        if i:
            gap = txt[sp[i - 1][1]:sp[i][0]]
            g = "\n" if "\n" in gap else (" " if gap else "")
            out.append(g)
            pos += len(g)
        if t["text"]:
            where.append((pos, pos + len(t["text"])))
            out.append(t["text"])
            pos += len(t["text"])
        else:
            where.append(None)
    return "".join(out), where
