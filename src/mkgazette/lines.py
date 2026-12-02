"""Text lines of a page image, and one 300-dpi crop per line, for the line reader (line_reader.py).

What a line is
  Stock Tesseract's lines of the page's 200-dpi render: its words grouped by (block, paragraph, line), every group in Tesseract's
  reading order. Every line is kept, also those that are not one printed line of text; each carries a `verdict` (see line_verdict):
  None when the box can be one printed line, else low, narrow, tall, upright, speck, rows2 or ragged.
  A page whose lines slope 0.5 degrees or more (page_skew, from the slope of each line's word centres) is turned level first: its
  lines are judged, and cut, on the level page, and each line then also has a `level_box`.

The crop
  The page is rendered from its PDF at 300 dpi in grey (PyMuPDF), turned by the same rotation as the 200-dpi render. The line's
  200-dpi box is scaled to that image and padded out to the white (pad_box): top and bottom move to the gap between lines, left and
  right to the first white run as wide as a word space, so ascenders, descenders and a word the box cut through are inside.
  The stored 200-dpi render is used twice: every crop is compared with the same region of it (`ncc`, the correlation after resizing:
  it catches a wrong rotation or a shifted page), and it is the other source, enlarged 1.5 times with Lanczos so every crop is at a
  nominal 300 dpi. That source is used for the whole page when the PDF is larger than PDF_MAX_BYTES or cannot be rendered at the
  render's size, and for one line when its PDF crop does not match the render (ncc under NCC_MIN). Each crop records its source:
  `pdf300` or `render200`.

Inputs
  words      stock Tesseract 5 words of the 200-dpi render: [text, conf, left, top, width, height, block, par, line] (px at 200 dpi)
  size       (width, height) of the 200-dpi render
  render200  the 200-dpi render as a 2-D uint8 array (grey), or None
  pdf        the PDF's path, its 1-based page number, the rotation in degrees (0, 90, 180, 270) the render was turned by

Outputs
  page_lines   -> (lines, skew): each line {order, key [block, par, line], box [x0, y0, x1, y1] at 200 dpi, level_box (or None),
                  text (Tesseract's), conf (mean word confidence), words, word_height (median), rows2, verdict}
  cut_page     -> one (crop array or None, info) per line; info: source, rect (the crop on the 300-dpi image), box300 (the scaled
                  box), ncc, ncc_pdf (when a line fell back to the render), width, height, note (why the PDF was not used)

Deterministic: the same words, render and PDF (with the same PyMuPDF and Pillow) give the same lines and the same crop pixels.
"""
import collections
import math
import os

import numpy as np
from PIL import Image

DPI = 300
SKEW_MIN_DEG = 0.5        # a page whose lines slope at least this much is turned level before its lines are judged and cut
PDF_MAX_BYTES = 20_000_000  # a page of a larger PDF is cut from the enlarged 200-dpi render
NCC_MIN = 0.5             # a PDF crop that correlates less with the render's region is cut from the enlarged render instead
WIDE_GAP = 3.0            # a space between words wider than this many median word heights counts in `wide_gaps`

# how far a side of the box may move out, as a share of the line height (top/bottom, left/right), and the clamps in px at 300 dpi
PAD_V, PAD_H = 0.40, 0.80
PAD_V_PX, PAD_H_PX = (8, 28), (16, 48)
GAP_TOL = 2               # px of ink (at 300 dpi) a row may have over the band's least and still be the gap between lines
MIN_PAD_Y = 2             # px at 300 dpi the top and bottom always move out (the box was scaled from 200 dpi)
INTO_WHITE = (10, 6)      # at most this far into a white run, px at 300 dpi: x, y
SPACE, SPACE_PX = 0.25, (8, 14)   # a white run this wide ends a word: share of the line height, clamped (px at 300 dpi)
REACH, REACH_PX = 3.0, 160        # how far a side may go to finish a word the box cut: share of the line height, at most this many px
INWARD = 0.42             # the outer share of the box, top and bottom, in which a neighbour's print may be cut away
INWARD_TOL = 0.06         # ... and the ink a row of that gap may hold, as a share of a text row's
RULE = 0.85               # a row inked over this share of the box width is a rule, not letters


# ---------------------------------------------------------------- lines out of Tesseract's words
def alnum(s):
    return sum(ch.isalnum() for ch in s or "")


def rotate_point(x, y, w, h, deg):
    """where PIL's Image.rotate(deg) (counter-clockwise about the centre, same size) puts the point (x, y) of a w x h image"""
    a = math.radians(deg)
    cx, cy = w / 2.0, h / 2.0
    dx, dy = x - cx, y - cy
    return cx + dx * math.cos(a) + dy * math.sin(a), cy - dx * math.sin(a) + dy * math.cos(a)


def group_words(words):
    """words -> {(block, par, line): [words]} in Tesseract's order; words whose text is blank are left out"""
    by = collections.OrderedDict()
    for w in words or []:
        if (w[0] or "").strip():
            by.setdefault((w[6], w[7], w[8]), []).append(w)
    return by


def line_slope(ws):
    """slope (dy/dx, y down) of one line from its word centres: the median over pairs of words at least six word heights apart
    (Theil-Sen). None with fewer than four words of two or more letters or digits, fewer than three such pairs, or when over half
    the words share one top and height (Tesseract then gave slices of the line box as word boxes, which lie level whatever the skew)"""
    ws = [w for w in ws if alnum(w[0]) >= 2]
    if len(ws) < 4 or collections.Counter((w[3], w[5]) for w in ws).most_common(1)[0][1] > 0.5 * len(ws):
        return None
    hs = sorted(w[5] for w in ws)
    far = 6 * hs[len(hs) // 2]
    slopes = []
    for a in range(len(ws)):
        for b in range(a + 1, len(ws)):
            dx = (ws[b][2] + ws[b][4] / 2.0) - (ws[a][2] + ws[a][4] / 2.0)
            if abs(dx) >= far:
                slopes.append(((ws[b][3] + ws[b][5] / 2.0) - (ws[a][3] + ws[a][5] / 2.0)) / dx)
    slopes.sort()
    return slopes[len(slopes) // 2] if len(slopes) >= 3 else None


def page_skew(words):
    """degrees to turn the page counter-clockwise (PIL's Image.rotate) so that its lines lie level: the median line slope.
    0.0 when under SKEW_MIN_DEG or when fewer than three lines can be measured."""
    slopes = sorted(x for x in (line_slope(ws) for ws in group_words(words).values()) if x is not None)
    if len(slopes) < 3:
        return 0.0
    deg = math.degrees(math.atan(slopes[len(slopes) // 2]))
    return round(deg, 3) if abs(deg) >= SKEW_MIN_DEG else 0.0


def level_word(w, size, deg):
    """a word's box [x0, y0, x1, y1] on the page turned by deg (its centre moved, its size kept); its own box when deg is 0"""
    if not deg:
        return [w[2], w[3], w[2] + w[4], w[3] + w[5]]
    cx, cy = rotate_point(w[2] + w[4] / 2.0, w[3] + w[5] / 2.0, size[0], size[1], deg)
    return [cx - w[4] / 2.0, cy - w[5] / 2.0, cx + w[4] / 2.0, cy + w[5] / 2.0]


def lines_of(words, size=None, deg=0.0):
    """Tesseract's words -> its lines in reading order (see the module text for the fields). rows2: two words of two or more
    letters or digits share less than half the height of the smaller one on the level page (more than one row of print)."""
    out = []
    for i, (key, ws) in enumerate(group_words(words).items()):
        hs = sorted(w[5] for w in ws)
        lv = [level_word(w, size, deg) for w in ws]
        big = [b for w, b in zip(ws, lv) if alnum(w[0]) >= 2]
        rows2 = any(min(a[3], b[3]) - max(a[1], b[1]) < 0.5 * min(a[3] - a[1], b[3] - b[1])
                    for n, a in enumerate(big) for b in big[n + 1:])
        box = [min(w[2] for w in ws), min(w[3] for w in ws), max(w[2] + w[4] for w in ws), max(w[3] + w[5] for w in ws)]
        level_box = None
        if deg:
            level_box = [int(math.floor(min(b[0] for b in lv))), int(math.floor(min(b[1] for b in lv))),
                         int(math.ceil(max(b[2] for b in lv))), int(math.ceil(max(b[3] for b in lv)))]
        out.append({"order": i, "key": list(key), "box": box, "level_box": level_box, "text": " ".join(w[0].strip() for w in ws),
                    "conf": round(sum(w[1] for w in ws) / len(ws), 2), "words": len(ws), "word_height": hs[len(hs) // 2],
                    "rows2": rows2})
    return out


def line_verdict(line, dpi=200):
    """None when the box can be one printed line of text, else why not. Sizes are px at 200 dpi (scaled by dpi/200), on the level
    page when the page was skewed.
    low: under 9 px high (1.1 mm). narrow: under 14 px wide. tall: over 110 px high (a figure, a strip, a merged block).
    upright: taller than wide and 36 px or more high (text set sideways). speck: fewer than two letters or digits.
    rows2: words on more than one row. ragged: three or more words and the box over 2.2 times the median word height."""
    s = dpi / 200.0
    x0, y0, x1, y1 = line.get("level_box") or line["box"]
    w, h = x1 - x0, y1 - y0
    if h < 9 * s:
        return "low"
    if w < 14 * s:
        return "narrow"
    if h > 110 * s:
        return "tall"
    if h > w and h >= 36 * s:
        return "upright"
    if alnum(line["text"]) < 2:
        return "speck"
    if line.get("rows2"):
        return "rows2"
    if line["words"] >= 3 and h > 2.2 * max(line["word_height"], 1):
        return "ragged"
    return None


def page_lines(words, size):
    """every Tesseract line of a page with its verdict, and the page's skew in degrees (0.0 when size is unknown)"""
    deg = page_skew(words) if size else 0.0
    lines = lines_of(words, size, deg)
    for line in lines:
        line["verdict"] = line_verdict(line)
    return lines, deg


def wide_gaps(words, size=None, deg=0.0, k=WIDE_GAP):
    """the words of one line -> how many spaces between neighbouring words (by x on the level page) are wider than k median word
    heights (a table row that runs across cells has one or more)"""
    bs = sorted((level_word(w, size, deg) for w in words if (w[0] or "").strip()), key=lambda b: b[0])
    if len(bs) < 2:
        return 0
    hs = sorted(b[3] - b[1] for b in bs)
    wh = max(1.0, hs[len(hs) // 2])
    return sum(1 for a, b in zip(bs, bs[1:]) if b[0] - a[2] > k * wh)


# ---------------------------------------------------------------- the crop rect (pure)
def max_pad(box, dpi=DPI):
    """the widest rect pad_box may cut for a box: [x0, y0, x1, y1]"""
    s = dpi / 300.0
    hh = box[3] - box[1]
    pv = min(max(PAD_V * hh, PAD_V_PX[0] * s), PAD_V_PX[1] * s)
    ph = min(max(PAD_H * hh, PAD_H_PX[0] * s), PAD_H_PX[1] * s)
    return [box[0] - ph, box[1] - pv, box[2] + ph, box[3] + pv]


def otsu(a):
    """Otsu's threshold of a uint8 array; None when it has too little contrast to hold ink and paper"""
    if a.size == 0 or int(a.max()) - int(a.min()) < 40:
        return None
    hist = np.bincount(a.ravel(), minlength=256).astype(np.float64)
    w = np.cumsum(hist)
    m = np.cumsum(hist * np.arange(256))
    tot, mt = w[-1], m[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (mt * w - m * tot) ** 2 / (w * (tot - w))
    var[~np.isfinite(var)] = 0
    return int(var.argmax())


def gap(profile, start, into, tol=0):
    """profile[k]: ink at distance k outward from a box side. -> how many rows to take: up to the first row whose ink is within tol
    of the least in the band (the nearest valley, not a deeper one behind the neighbour), then at most `into` further, half-way into
    the run of rows that low; never fewer than `start`"""
    n = len(profile)
    if n == 0:
        return 0
    lo = min(profile) + tol
    k = 0
    while profile[k] > lo:
        k += 1
    e = k
    while e + 1 < n and profile[e + 1] <= lo:
        e += 1
    return min(n, max(start, k + max(1, min((e - k + 2) // 2, into))))


def word_end(profile, rows, space, into, fallback, edge=False):
    """profile[k]: ink of the column at distance k outward from the left or right side of the box, over `rows` rows. -> how many
    columns to take: to the first run of `space` white columns (a word space or the margin), a few px into that white. A column
    inked over its whole height (all rows but one in 25) is a rule and ends the walk. With no such run in the band: white that runs
    to the page's edge (edge: the band ends there) is taken as the margin, else the least-ink column of the first `fallback`."""
    n = len(profile)
    white = max(0, int(0.03 * rows))
    run = 0
    for k in range(n):
        if rows >= 8 and profile[k] >= rows - max(1, rows // 25):
            return max(1, k - run + min((run + 1) // 2, into)) if run else max(1, k)
        if profile[k] <= white:
            run += 1
            if run >= space:
                e = k
                while e + 1 < n and profile[e + 1] <= white and e + 1 - (k - run + 1) < 2 * into:
                    e += 1
                first = k - run + 1
                return first + max(1, min((e - first + 2) // 2, into))
        else:
            run = 0
    if run and edge:
        return n - run + max(1, min((run + 1) // 2, into))
    return gap(profile[:max(1, fallback)], 0, into)


def inward(profile, limit, body, into, tol, vtol=None):
    """profile[k]: ink of the box's own row at distance k inward from its top or bottom side. When the side lies in a neighbour's
    print (rows as dense as half a text row come first) and a gap begins within `limit` rows, with the line's own ink after it,
    -> how many rows of the box to give up, stopping a few px before that ink; else 0"""
    dense, n = False, len(profile)
    vtol = tol if vtol is None else vtol
    for k in range(min(limit, n)):
        if profile[k] >= 0.5 * body and body > 0:
            dense = True
        elif dense and profile[k] <= vtol:
            e = k
            while e + 1 < n and profile[e + 1] <= tol:
                e += 1
            return 0 if e + 1 >= n else e + 1 - min((e - k + 2) // 2, into)
    return 0


def pad_box(img, box, dpi=DPI, reach=None):
    """img: upright page, 2-D uint8; box [x0, y0, x1, y1] px -> the crop rect [x0, y0, x1, y1] (see the module text).
    reach: how far a left or right side may go to finish a cut word, as a share of the line height"""
    H, W = img.shape
    s = dpi / 300.0
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 <= x0 or y1 <= y0:
        return [x0, y0, x1, y1]
    hh = y1 - y0
    m = [int(round(v)) for v in max_pad([x0, y0, x1, y1], dpi)]
    pv0, pv1, ph = y0 - m[1], m[3] - y1, x0 - m[0]
    rx = ph if reach is None or reach <= PAD_H else int(round(min(reach * hh, REACH_PX * s)))
    mx0, my0, mx1, my1 = max(0, x0 - max(ph, rx)), max(0, y0 - pv0), min(W, x1 + max(ph, rx)), min(H, y1 + pv1)
    region = img[my0:my1, mx0:mx1]
    thr = otsu(region)
    sy, ix, iy = max(1, round(MIN_PAD_Y * s)), max(1, round(INTO_WHITE[0] * s)), max(1, round(INTO_WHITE[1] * s))
    if thr is None:                                        # no ink and paper to tell apart: a fixed margin
        return [max(0, x0 - 2 * ix), max(my0, y0 - sy - iy), min(W, x1 + 2 * ix), min(my1, y1 + sy + iy)]
    ink = region <= thr
    cols = slice(x0 - mx0, x1 - mx0)
    tol = max(1, round(GAP_TOL * s))
    own = ink[y0 - my0:y1 - my0, cols].sum(axis=1).tolist()
    body = sorted(own)[(3 * len(own)) // 4]                # the ink of a row through the letters
    part = max(1, int(INWARD * hh))
    vtol = max(tol, int(INWARD_TOL * body))
    t_in, b_in = inward(own, part, body, iy, tol, vtol), inward(own[::-1], part, body, iy, tol, vtol)
    up = ink[:y0 - my0, cols].sum(axis=1)[::-1].tolist()
    dn = ink[y1 - my0:, cols].sum(axis=1).tolist()
    ty = y0 + t_in if t_in else y0 - gap(up, sy, iy, tol)
    by = y1 - b_in if b_in else y1 + gap(dn, sy, iy, tol)
    band = ink[ty - my0:by - my0]
    rule = band[:, cols].sum(axis=1) >= RULE * (x1 - x0)   # an underline or a table rule is not counted
    band = band[~rule] if rule.any() and not rule.all() else band
    lf = band[:, :x0 - mx0].sum(axis=0)[::-1].tolist()
    rt = band[:, x1 - mx0:].sum(axis=0).tolist()
    space = max(3, int(round(min(max(SPACE * hh, SPACE_PX[0] * s), SPACE_PX[1] * s))))
    return [x0 - word_end(lf, band.shape[0], space, ix, ph, mx0 == 0), ty, x1 + word_end(rt, band.shape[0], space, ix, ph, mx1 == W), by]


def ncc(a, b):
    """correlation of two same-size uint8 arrays, or None when one is flat"""
    a, b = a.astype(np.float32), b.astype(np.float32)
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return round(float((a * b).sum()) / d, 4) if d > 1e-6 else None


# ---------------------------------------------------------------- page images
def use_pdf(pdf_bytes):
    """whether a page is cut from its PDF: only when the PDF's size is known and at most PDF_MAX_BYTES"""
    return bool(pdf_bytes) and 0 < pdf_bytes <= PDF_MAX_BYTES


def render_300(pdf_path, page, rotation=0, rgb=False):
    """the page (1-based) from its PDF at 300 dpi, grey, turned clockwise by `rotation` degrees as the 200-dpi render was.
    rgb: the page's 200-dpi render was made in colour and converted (a page that renders black in grey); do the same here"""
    import pymupdf
    doc = pymupdf.open(str(pdf_path))
    try:
        pg = doc[page - 1]
        if rgb:
            pm = pg.get_pixmap(dpi=DPI, colorspace=pymupdf.csRGB, alpha=False)
            im = Image.frombytes("RGB", (pm.width, pm.height), pm.samples).convert("L")
        else:
            pm = pg.get_pixmap(dpi=DPI, colorspace=pymupdf.csGRAY)
            im = Image.frombytes("L", (pm.width, pm.height), pm.samples)
    finally:
        doc.close()
    if rotation:
        im = im.rotate(-rotation, expand=True)
    return np.asarray(im)


def enlarge(render200, size):
    """the 200-dpi render enlarged 1.5 times (Lanczos): a stand-in for the 300-dpi page"""
    return np.asarray(Image.fromarray(render200).resize((round(size[0] * 1.5), round(size[1] * 1.5)), Image.LANCZOS))


def turned(a, deg):
    """the page turned level: PIL's rotate about the centre, same size, paper filled in (rotate_point is its geometry)"""
    return np.asarray(Image.fromarray(a).rotate(deg, resample=Image.BICUBIC, fillcolor=255)) if deg else a


def cut_line(img, box, low=None, scale=(1.0, 1.0), reach=REACH):
    """one crop out of a 300-dpi page; box in px of the 200-dpi render, scaled by `scale` (x, y). low: the 200-dpi render, for the
    comparison. -> (crop array, info)"""
    b = [box[0] * scale[0], box[1] * scale[1], box[2] * scale[0], box[3] * scale[1]]
    x0, y0, x1, y1 = pad_box(img, b, reach=reach)
    c = img[y0:y1, x0:x1]
    info = {"rect": [x0, y0, x1, y1], "box300": [round(v, 1) for v in b]}
    if low is not None and c.size:
        r = [int(round(x0 / scale[0])), int(round(y0 / scale[1])), int(round(x1 / scale[0])), int(round(y1 / scale[1]))]
        reg = low[max(0, r[1]):r[3], max(0, r[0]):r[2]]
        if reg.size and reg.shape[0] > 2 and reg.shape[1] > 2:
            small = np.asarray(Image.fromarray(c).resize((reg.shape[1], reg.shape[0]), Image.LANCZOS))
            info["ncc"] = ncc(small, reg)
    return c, info


def cut_level(line, deg, img, low, scale, cache):
    """cut_line on the page turned level, with the line's level box, when the page is skewed"""
    if not deg:
        return cut_line(img, line["box"], low, scale)
    key = (id(img), deg)
    if key not in cache:
        cache[key] = (turned(img, deg), turned(low, deg) if low is not None else None)
    return cut_line(cache[key][0], line["level_box"], cache[key][1], scale)


def page_300(render200, size, pdf_path=None, page=None, rotation=0, rgb=False, pdf_bytes=None):
    """the 300-dpi image the page's lines are cut from -> (image or None, source, note). The PDF when use_pdf(pdf_bytes) and its
    render is 1.5 times the 200-dpi render's size, else the enlarged render; None when neither can be had"""
    img, note = None, None
    if render200 is None:
        note = "render200: missing"
    if pdf_path is not None and use_pdf(pdf_bytes):
        try:
            img = render_300(pdf_path, page, rotation, rgb)
        except Exception as e:  # noqa: BLE001 - the enlarged render still serves
            note = f"render300: {type(e).__name__}: {str(e)[:120]}"
    else:
        note = "pdf_over_cap"
    w2, h2 = size
    if img is not None and (abs(img.shape[1] / w2 - 1.5) > 0.01 or abs(img.shape[0] / h2 - 1.5) > 0.01):
        note, img = f"size: 300-dpi page {img.shape[1]}x{img.shape[0]} against render {w2}x{h2}", None
    if img is not None:
        return img, "pdf300", note
    if render200 is None:
        return None, None, note
    return enlarge(render200, size), "render200", note


def cut_page(lines, deg, size, render200, pdf_path=None, page=None, rotation=0, rgb=False, pdf_bytes=None):
    """every line of one page (from page_lines) -> [(crop array or None, info)], in the lines' order.
    A crop is None when its rect is empty, or (with info["error"]) when no page image could be had."""
    img, src, note = page_300(render200, size, pdf_path, page, rotation, rgb, pdf_bytes)
    if img is None:
        return [(None, {"error": note}) for _ in lines]
    scale = (img.shape[1] / size[0], img.shape[0] / size[1])
    up, cache, out = None, {}, []
    for line in lines:
        c, info = cut_level(line, deg, img, render200, scale, cache)
        info["source"] = src
        if src == "pdf300" and render200 is not None and info.get("ncc") is not None and info["ncc"] < NCC_MIN:
            if up is None:
                up = enlarge(render200, size)
            c, again = cut_level(line, deg, up, render200, (up.shape[1] / size[0], up.shape[0] / size[1]), cache)
            info = {**again, "source": "render200", "ncc_pdf": info["ncc"]}
        if note:
            info["note"] = note
        info.update(width=int(c.shape[1]), height=int(c.shape[0]))
        out.append((c if c.size else None, info))
    return out


def pdf_size(path):
    """the PDF's size in bytes (the input of use_pdf)"""
    return os.path.getsize(path)
