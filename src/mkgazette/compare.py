"""The comparison form: how two readings of a page are cut into tokens and when two tokens count as the same.

What it does
  Every reading of a page (a model's answer, an OCR engine's text, the PDF's own text layer) is cut into tokens the same way, and
  every token gets a key. Two tokens are equal when their keys are. The grader (grade.py) aligns readings on these keys; the
  benchmarks score readings against the truth set in the same form, so a grade means the same thing as a benchmark figure.

  clean(text)            reader markup out: HTML tags, Markdown headings, bold and emphasis marks, the rule rows of pipe tables,
                         and the cell bar `|` (a reader may write a table as Markdown; the page prints none of it)
  tokens(text)           -> (clean text, [(start, end)] of its tokens). A token is a word (letters and digits, with inner `.,/:-–`
                         between word characters: `1.000`, `24/2`, `налив-пера`) or one character of punctuation.
  fold(s)                the form two keyings (and a reading and the truth) are compared in: Unicode NFC; white space runs one
                         space; every dash one dash `-`; every double quotation mark `"` (also `,,` and `''`); every apostrophe
                         `'`; a row of leader dots `... `; `*emphasis*` and the cell bar out; and each of the 24 Latin letters that
                         print like a Cyrillic one (A B C E H J K M O P S T X Y a c e i j o p s x y) is that Cyrillic letter, since
                         the script of such a letter cannot be read from the pixels. Digits and letters that only resemble each
                         other (0 and О, 3 and З, 6 and б) are not folded: a reader must get those right. Case counts.
  compare_form(s)        fold() plus superscript and subscript digits as plain digits and leader dots as three dots
  token_key(tok)         compare_form(tok), or the token itself when that is empty
  comparison_tokens(...) words broken at a line end (`од` `-` line break `редбите`) as one comparison token `одредбите`

  Also, for the grader's case notes and box search: loose_key (lower case, look-alike letters folded), words_only,
  tess_tokens (stock Tesseract's words cut into tokens, each with its word's box).

Words broken at a line end
  Readings that keep the printed lines (the line reader, the PDF layer, every Tesseract, often indra and the page reader) give such a
  word as three tokens; page readers told to join give one. A word token ending in a letter, a hyphen touching it (- ‐ ‑ – or a soft
  hyphen), white space holding a line break, and a token starting with a letter that is lower case or follows a capital (`ЗАМЕ-` /
  `НИК`) are one comparison token, keyed as the word joined without the hyphen. Only a line break in the reading's own text counts:
  a hyphen followed by a space in mid-line is left as it is. The truth set follows the same convention.

Inputs and outputs are plain strings and lists. Deterministic; no I/O.
"""
import functools
import re
import unicodedata

# ---------------------------------------------------------------------------------------------------- reader markup
TOKEN = re.compile(r"\w+(?:[.,/:\-–]\w+)*|[^\w\s]", re.U)
DIGIT = re.compile(r"\d")


def clean(text):
    """reader markup out (indra writes Markdown and HTML; a page reader may write Markdown tables and emphasis)"""
    t = re.sub(r"<[^>]{1,80}>", " ", text or "")
    t = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", t)
    t = re.sub(r"\*\*|__|(?<!\w)\*(?!\s)|`", "", t)
    t = re.sub(r"(?m)^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$", " ", t)
    return t.replace("|", " ")


def tokens(text):
    """-> (clean text in NFC, [(start, end)] spans of its tokens)"""
    c = unicodedata.normalize("NFC", clean(text))
    return c, [(m.start(), m.end()) for m in TOKEN.finditer(c)]


# ---------------------------------------------------------------------------------------------------- the comparison form
_DASH = dict.fromkeys(map(ord, "‐‑‒–—―−­"), "-")
_QUOTE = dict.fromkeys(map(ord, "„“”‟«»″"), '"')
_APOS = dict.fromkeys(map(ord, "’‘‚ʼ`´′"), "'")
_LOOK = dict(zip(map(ord, "ABCEHJKMOPSTXYaceijopsxy"), "АВСЕНЈКМОРЅТХУасеіјорѕху"))
_FOLD = {**_DASH, **_QUOTE, **_APOS, **_LOOK}
_DOTS = re.compile(r"(?:\.\s?){3,}|…+(?:\s?[.…])*")
_SUPSUB = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉", "01234567890123456789")


def norm(s):
    """NFC, white space runs as one space"""
    return " ".join(unicodedata.normalize("NFC", s or "").split())


def fold(s):
    """the comparison form of a line of text (see the module text)"""
    t = norm(s).translate(_FOLD)
    t = re.sub(r"(?<![*\w])\*([^*]+)\*(?![*\w])", r"\1", t)     # *emphasis*
    t = t.replace(",,", '"').replace("''", '"')                # an opening quote set as two commas, a closing one as two apostrophes
    t = re.sub(r"-{2,}", "-", t)                                # a dash typed as two hyphens
    t = re.sub(r"(\.\s*){3,}", "... ", t)                       # a row of leader dots, whatever its length
    t = t.replace("|", " ")                                     # a table cell bar is not a printed character
    return " ".join(t.split())


def compare_form(s):
    """fold(), cell bars out, superscript and subscript digits as digits, leader dots as three dots"""
    t = fold(s).replace("|", " ").translate(_SUPSUB)
    t = _DOTS.sub("... ", t)
    return " ".join(t.split())


@functools.lru_cache(maxsize=1 << 20)
def token_key(tok):
    """a token's key: its comparison form (the token itself when that is empty, e.g. a lone `|`)"""
    k = compare_form(tok)
    return k if k else tok


# ---------------------------------------------------------------------------------------------------- loose keys (case notes, boxes)
HOMO = str.maketrans("aeopcxykmthbABEKMHOPCTXY", "аеорсхукмтнвАВЕКМНОРСТХУ")
PUNCT = str.maketrans({"—": "-", "–": "-", "‒": "-", "−": "-", "„": '"', "“": '"', "”": '"', "«": '"', "»": '"', "’": "'", "‘": "'"})


def loose_key(tok):
    """NFC, soft hyphen out, lower case, look-alike Latin letters as Cyrillic, dash and quote shapes as one"""
    return unicodedata.normalize("NFC", tok).replace("­", "").lower().translate(HOMO).translate(PUNCT)


def words_only(text):
    """the loose keys of a span's word tokens (punctuation left out): two readings equal here differ only in punctuation"""
    return [loose_key(x) for x in TOKEN.findall(text or "") if re.search(r"\w", x)]


def tess_tokens(words):
    """stock Tesseract words [text, conf, left, top, width, height, ...] -> [(token, box [x0, y0, x1, y1] or None)]; a word holding
    punctuation gives each of its tokens the word's box"""
    out = []
    for w in words or []:
        if not w or not str(w[0]).strip():
            continue
        box = [int(w[2]), int(w[3]), int(w[2]) + int(w[4]), int(w[3]) + int(w[5])] if len(w) >= 6 else None
        for m in TOKEN.finditer(unicodedata.normalize("NFC", str(w[0]))):
            out.append((m.group(0), box))
    return out


# ---------------------------------------------------------------------------------------------------- words broken at a line end
HYPHENS = frozenset("-‐‑–­")       # hyphen-minus, hyphen, non-breaking hyphen, en dash, soft hyphen
LETTER = re.compile(r"[^\W\d_]")


def broken_at(text, spans, k):
    """tokens k, k+1, k+2 of a reading are a word broken at a line end: `од` `-` (touching it) line break `редбите`"""
    if k + 2 >= len(spans) or spans[k][1] != spans[k + 1][0] or text[spans[k + 1][0]:spans[k + 1][1]] not in HYPHENS:
        return False
    x, y = text[spans[k][1] - 1], text[spans[k + 2][0]]
    gap = text[spans[k + 1][1]:spans[k + 2][0]]
    return "\n" in gap and not gap.strip() and bool(LETTER.match(x)) and bool(LETTER.match(y)) and (y.islower() or x.isupper())


def comparison_tokens(text, spans, keys):
    """a reading's text, token spans and token keys -> (comparison keys, groups, flags). groups: the token indexes of each
    comparison token, contiguous and covering every token in order; flags: {token index: head | mark | tail} for the pieces of the
    words broken at a line end"""
    ck, groups, flags = [], [], {}
    n, j = len(spans), 0
    while j < n:
        k, g = j, [j]
        while broken_at(text, spans, k):
            g += [k + 1, k + 2]
            k += 2
        if len(g) == 1:
            ck.append(keys[j])
        else:
            ck.append(token_key("".join(text[spans[x][0]:spans[x][1]] for x in g[::2])))
            for x in g[::2]:
                flags[x] = "tail"
            flags[g[0]] = "head"
            for x in g[1::2]:
                flags[x] = "mark"
        groups.append(g)
        j = k + 1
    return ck, groups, flags
